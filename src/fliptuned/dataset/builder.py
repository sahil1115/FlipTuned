"""Plan a dataset build from records whose review status is already applied (pure, no I/O).

Steps: select approved ``qa_pair`` records → dedup → token-length check → near-duplicate
clusters → group → judged losses (their groups are pinned to train) → split.
Every input record ends up either in exactly one partition or in ``exclusions`` with one reason,
so the counts always reconcile. Nothing depends on input order: records are sorted by a stable
key first.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel

from fliptuned.config.models import DatasetConfig, RecordStatus
from fliptuned.dataset.grouping import GroupAssignment, assign_groups, question_key
from fliptuned.dataset.near_duplicates import clusters, near_pairs
from fliptuned.dataset.split import PARTITIONS, SplitResult, split_groups
from fliptuned.inference.prompting import with_task_instruction
from fliptuned.models.tokenizer import TokenCounter
from fliptuned.privacy.scanner import SecretScanner
from fliptuned.records.hashing import dedup_key, normalize_for_dedup, sha256_hex
from fliptuned.records.schema import Record, RecordType

LARGE_GROUP_SHARE = 0.10  # of all approved records (SPEC §9.2)
DOMINANT_GROUP_SHARE = 1 / 3  # of the valid or test partition
CATEGORY_MIN_RECORDS = 5  # the verdict counts a category from 5 reviewed test items

# Exclusion reasons, in the order they are checked.
REASON_NOT_QA = "not_qa_pair"
REASON_QUARANTINED = "quarantined"
REASON_PENDING = "pending_review"
REASON_REJECTED = "rejected"
REASON_DUPLICATE = "duplicate"
REASON_TOO_LONG = "over_max_seq_length"


class BuildWarning(BaseModel):
    code: str
    message: str


class TokenStats(BaseModel):
    p50: int
    p90: int
    p99: int
    max: int


@dataclass
class Example:
    source_id: str
    record: Record
    tokens: int
    truncated: bool
    group: GroupAssignment | None = None
    partition: str | None = None


@dataclass
class Exclusion:
    source_id: str
    record_id: str
    reason: str


@dataclass
class Duplicate:
    source_id: str
    record_id: str
    kept_source_id: str
    kept_record_id: str


@dataclass
class NearDuplicate:
    """Two included records whose questions are reworded copies (kept, same group)."""

    source_id: str
    record_id: str
    other_source_id: str
    other_record_id: str
    similarity: float


@dataclass(frozen=True)
class JudgedLoss:
    """A blind-review pair the base model won. The fine-tuned model's answer becomes a KTO
    undesirable example for that question, and the question's group goes to train."""

    evaluation_id: str
    source_id: str
    record_id: str
    question: str = field(repr=False)  # the user message the evaluation asked
    answer: str = field(repr=False)  # the fine-tuned model's losing answer


# Judged-loss outcomes, in the order they are checked.
LOSS_USED = "used"
LOSS_NOT_IN_DATASET = "record_not_in_dataset"
LOSS_QUESTION_CHANGED = "question_changed"
LOSS_SAME_AS_APPROVED = "same_as_approved_answer"
LOSS_PRIVACY = "privacy_finding"
LOSS_REPEATED = "repeated"
LOSS_TOO_LONG = "over_max_seq_length"


@dataclass
class DatasetPlan:
    input_records: int
    partitions: dict[str, list[Example]]
    exclusions: list[Exclusion]
    duplicates: list[Duplicate]
    split: SplitResult
    warnings: list[BuildWarning] = field(default_factory=list)
    undesirable: list[Example] = field(default_factory=list)
    near_duplicates: list[NearDuplicate] = field(default_factory=list)
    from_rejected: int = 0
    judged_losses: dict[str, int] = field(default_factory=dict)  # outcome -> count

    def excluded_by_reason(self) -> dict[str, int]:
        return dict(sorted(Counter(e.reason for e in self.exclusions).items()))


def stable_key(item: tuple[str, Record]) -> tuple:
    source_id, r = item
    loc = r.source_locator
    return (source_id, r.source_file, loc.sheet or "", loc.row or 0, loc.line or 0, r.id)


def canonical_messages(
    system_prompt: str, record: Record, task_instructions: Mapping[str, str] | None = None
) -> list[dict[str, str]]:
    """SPEC §10.1. Text is passed through byte for byte; provenance never enters it."""
    instruction = (task_instructions or {}).get(record.category or "")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": with_task_instruction(instruction, record.question or "")},
        {"role": "assistant", "content": record.answer or ""},
    ]


def example_order_key(seed: int, source_id: str, record_id: str) -> str:
    return sha256_hex(str(seed), source_id, record_id)


def plan_dataset(
    items: Sequence[tuple[str, Record]],
    config: DatasetConfig,
    counter: TokenCounter,
    losses: Sequence[JudgedLoss] = (),
) -> DatasetPlan:
    ordered = sorted(items, key=stable_key)
    exclusions: list[Exclusion] = []
    candidates: list[tuple[str, Record]] = []
    for source_id, record in ordered:
        reason = _exclusion_reason(record)
        if reason:
            exclusions.append(Exclusion(source_id, record.id, reason))
        else:
            candidates.append((source_id, record))

    duplicates: list[Duplicate] = []
    kept_by_key: dict[str, tuple[str, Record]] = {}
    unique: list[tuple[str, Record]] = []
    for source_id, record in candidates:
        key = dedup_key(record.question, record.answer)
        if key in kept_by_key:
            kept_source, kept = kept_by_key[key]
            duplicates.append(Duplicate(source_id, record.id, kept_source, kept.id))
            exclusions.append(Exclusion(source_id, record.id, REASON_DUPLICATE))
        else:
            kept_by_key[key] = (source_id, record)
            unique.append((source_id, record))

    examples: list[Example] = []
    for source_id, record in unique:
        tokens = counter.count(
            canonical_messages(config.system_prompt, record, config.multitask.task_instructions)
        )
        too_long = tokens > config.max_seq_length
        if too_long and not config.truncate_long_records:
            exclusions.append(Exclusion(source_id, record.id, REASON_TOO_LONG))
            continue
        examples.append(Example(source_id, record, tokens, truncated=too_long))

    near: list[NearDuplicate] = []
    near_labels = None
    if config.near_duplicate_threshold is not None:
        pairs = near_pairs(
            [e.record.question or "" for e in examples], config.near_duplicate_threshold
        )
        near_labels = clusters(len(examples), pairs)
        near = [
            NearDuplicate(
                examples[p.a].source_id,
                examples[p.a].record.id,
                examples[p.b].source_id,
                examples[p.b].record.id,
                p.similarity,
            )
            for p in pairs
            if question_key(examples[p.a].record) != question_key(examples[p.b].record)
        ]
    for example, group in zip(
        examples,
        assign_groups([(e.source_id, e.record) for e in examples], near_labels),
        strict=True,
    ):
        example.group = group
    sizes = Counter(e.group.key for e in examples if e.group)
    from_losses, loss_counts = _judged_losses(examples, losses, config, counter)
    group_of = {(e.source_id, e.record.id): e.group.key for e in examples if e.group}
    pinned = {group_of[(x.source_id, x.record.id)] for x in from_losses}
    split = split_groups(sizes, config.split.model_dump(), config.seed, pinned=pinned)

    partitions: dict[str, list[Example]] = {p: [] for p in PARTITIONS}
    for example in examples:
        assert example.group is not None
        example.partition = split.assignment[example.group.key]
        partitions[example.partition].append(example)
    for part in partitions.values():
        part.sort(key=lambda e: example_order_key(config.seed, e.source_id, e.record.id))

    plan = DatasetPlan(
        input_records=len(ordered),
        partitions=partitions,
        exclusions=exclusions,
        duplicates=duplicates,
        split=split,
        near_duplicates=near,
    )
    if config.preference.kto_undesirable_from_rejected:
        plan.undesirable = _undesirable(ordered, partitions, config, counter)
        plan.from_rejected = len(plan.undesirable)
    if config.preference.kto_undesirable_from_evaluations:
        plan.judged_losses = dict(sorted(loss_counts.items()))
        plan.undesirable = sorted(
            plan.undesirable + from_losses,
            key=lambda e: example_order_key(config.seed, e.source_id, e.record.id),
        )
    plan.warnings = _warnings(plan, sizes, config)
    return plan


def _undesirable(
    ordered: Sequence[tuple[str, Record]],
    partitions: dict[str, list[Example]],
    config: DatasetConfig,
    counter: TokenCounter,
) -> list[Example]:
    """Rejected Q&A records usable as KTO's undesirable examples: never with privacy findings,
    never a question from valid/test (no leakage), never identical to an approved record."""
    held_out = {question_key(e.record) for p in ("valid", "test") for e in partitions[p]}
    approved = {
        dedup_key(e.record.question, e.record.answer) for p in PARTITIONS for e in partitions[p]
    }
    found: list[Example] = []
    for source_id, record in ordered:
        if (
            record.record_type is not RecordType.QA_PAIR
            or record.status is not RecordStatus.REJECTED
        ):
            continue
        if record.privacy_flags or not (record.question or "").strip():
            continue
        if not (record.answer or "").strip():
            continue
        if (
            question_key(record) in held_out
            or dedup_key(record.question, record.answer) in approved
        ):
            continue
        tokens = counter.count(
            canonical_messages(config.system_prompt, record, config.multitask.task_instructions)
        )
        if tokens <= config.max_seq_length:
            found.append(Example(source_id, record, tokens, truncated=False))
    found.sort(key=lambda e: example_order_key(config.seed, e.source_id, e.record.id))
    return found


def _judged_losses(
    examples: Sequence[Example],
    losses: Sequence[JudgedLoss],
    config: DatasetConfig,
    counter: TokenCounter,
) -> tuple[list[Example], Counter[str]]:
    """KTO undesirable examples from judged losses: the record must still be in this build with
    the same question, the answer must differ from the approved one, and neither the record nor
    the generated answer may have a privacy finding (built-in patterns). The same losing answer
    from two evaluations counts once."""
    by_ref = {(e.source_id, e.record.id): e for e in examples}
    scanner = SecretScanner()
    counts: Counter[str] = Counter()
    seen: set[tuple[str, str, str]] = set()
    found: list[Example] = []
    instructions = config.multitask.task_instructions
    for loss in sorted(losses, key=lambda x: (x.source_id, x.record_id, x.evaluation_id, x.answer)):
        example = by_ref.get((loss.source_id, loss.record_id))
        if example is None:
            counts[LOSS_NOT_IN_DATASET] += 1
            continue
        record = example.record
        if canonical_messages(config.system_prompt, record, instructions)[1]["content"] != (
            loss.question
        ):
            counts[LOSS_QUESTION_CHANGED] += 1
            continue
        answer = normalize_for_dedup(loss.answer)
        if not answer or answer == normalize_for_dedup(record.answer or ""):
            counts[LOSS_SAME_AS_APPROVED] += 1
            continue
        if record.privacy_flags or scanner.scan(loss.answer, "answer"):
            counts[LOSS_PRIVACY] += 1
            continue
        key = (loss.source_id, loss.record_id, sha256_hex(answer))
        if key in seen:
            counts[LOSS_REPEATED] += 1
            continue
        bad = record.model_copy(update={"answer": loss.answer})
        tokens = counter.count(canonical_messages(config.system_prompt, bad, instructions))
        if tokens > config.max_seq_length:
            counts[LOSS_TOO_LONG] += 1
            continue
        seen.add(key)
        found.append(Example(loss.source_id, bad, tokens, truncated=False))
        counts[LOSS_USED] += 1
    return found, counts


def _exclusion_reason(record: Record) -> str | None:
    if record.record_type is not RecordType.QA_PAIR:
        return REASON_NOT_QA
    if record.status is RecordStatus.QUARANTINED:
        return REASON_QUARANTINED
    if record.status is RecordStatus.PENDING_REVIEW:
        return REASON_PENDING
    if record.status is RecordStatus.REJECTED:
        return REASON_REJECTED
    return None


def cross_partition_duplicates(partitions: dict[str, list[Example]]) -> int:
    """Records whose normalized question also appears in another partition."""
    seen: dict[str, set[str]] = {}
    for name, examples in partitions.items():
        for e in examples:
            seen.setdefault(question_key(e.record), set()).add(name)
    return sum(
        1
        for examples in partitions.values()
        for e in examples
        if len(seen[question_key(e.record)]) > 1
    )


def near_duplicates_across_partitions(plan: DatasetPlan) -> int:
    """Near-duplicate pairs whose records ended up in different partitions."""
    where = {(e.source_id, e.record.id): p for p in PARTITIONS for e in plan.partitions[p]}
    return sum(
        1
        for n in plan.near_duplicates
        if where[(n.source_id, n.record_id)] != where[(n.other_source_id, n.other_record_id)]
    )


def conflicting_answers(examples: Sequence[Example]) -> tuple[int, int]:
    """(questions that have more than one distinct answer, records holding those questions)."""
    answers: dict[str, list[str]] = {}
    for e in examples:
        answer = sha256_hex(normalize_for_dedup(e.record.answer or ""))
        answers.setdefault(question_key(e.record), []).append(answer)
    conflicting = [found for found in answers.values() if len(set(found)) > 1]
    return len(conflicting), sum(len(found) for found in conflicting)


def categories_without_test_items(partitions: dict[str, list[Example]]) -> list[str]:
    """Categories with at least CATEGORY_MIN_RECORDS included records and none in test."""
    totals = Counter(
        e.record.category for part in partitions.values() for e in part if e.record.category
    )
    in_test = {e.record.category for e in partitions["test"]}
    return sorted(c for c, n in totals.items() if n >= CATEGORY_MIN_RECORDS and c not in in_test)


def _warnings(plan: DatasetPlan, sizes: Counter[str], config: DatasetConfig) -> list[BuildWarning]:
    warnings: list[BuildWarning] = []
    included = sum(sizes.values())
    large = [s for s in sizes.values() if s / included > LARGE_GROUP_SHARE]
    if large:
        warnings.append(
            BuildWarning(
                code="large_group",
                message=(
                    f"{len(large)} group(s) hold more than {LARGE_GROUP_SHARE:.0%} of the approved "
                    f"records (largest: {max(large)} records, {max(large) / included:.1%}). Large "
                    "groups make the split lumpy; check the group/thread columns."
                ),
            )
        )
    for name in ("valid", "test"):
        part_sizes = Counter(e.group.key for e in plan.partitions[name] if e.group)
        biggest = max(part_sizes.values(), default=0)
        n = len(plan.partitions[name])
        if n and biggest / n > DOMINANT_GROUP_SHARE:
            warnings.append(
                BuildWarning(
                    code=f"{name}_dominated_by_group",
                    message=(
                        f"One group is {biggest} of the {n} {name} examples ({biggest / n:.0%}), "
                        f"so {name} results mostly reflect one topic. A different seed or more "
                        "approved records spreads it out."
                    ),
                )
            )
    near_leaks = near_duplicates_across_partitions(plan)
    if near_leaks:
        warnings.append(
            BuildWarning(
                code="near_duplicates_across_partitions",
                message=(
                    f"{near_leaks} pair(s) of near-duplicate questions are in different partitions "
                    "(their explicit groups differ). The test set may overstate quality; review "
                    "them in near_duplicates.json."
                ),
            )
        )
    leaks = cross_partition_duplicates(plan.partitions)
    if leaks:
        warnings.append(
            BuildWarning(
                code="cross_partition_duplicates",
                message=(
                    f"{leaks} record(s) share an identical normalized question with a record in "
                    "another partition (their explicit groups differ). The test set may overstate "
                    "quality."
                ),
            )
        )
    questions, records = conflicting_answers([e for p in plan.partitions.values() for e in p])
    if questions:
        warnings.append(
            BuildWarning(
                code="conflicting_answers",
                message=(
                    f"{questions} question(s) appear with different approved answers "
                    f"({records} records). Training on contradictory answers teaches the "
                    "model neither; reject all but one answer per question in Review."
                ),
            )
        )
    untested = categories_without_test_items(plan.partitions)
    if untested:
        shown = ", ".join(untested[:5]) + (", …" if len(untested) > 5 else "")
        warnings.append(
            BuildWarning(
                code="category_without_test_items",
                message=(
                    f"{len(untested)} categor{'y has' if len(untested) == 1 else 'ies have'} "
                    f"no test examples ({shown}), so the evaluation says nothing about "
                    "them. A different seed, or more approved records in those categories, "
                    "can change that."
                ),
            )
        )
    n_train, n_test = len(plan.partitions["train"]), len(plan.partitions["test"])
    t = config.thresholds
    if n_train < t.min_train_examples_warn:
        warnings.append(
            BuildWarning(
                code="small_train_set",
                message=(
                    f"Only {n_train} training examples (fewer than {t.min_train_examples_warn}). "
                    "Expect style-level gains at most."
                ),
            )
        )
    if n_test < t.min_test_examples_conclusive:
        warnings.append(
            BuildWarning(
                code="small_test_set",
                message=(
                    f"Only {n_test} test examples (fewer than {t.min_test_examples_conclusive}). "
                    "With the standard evidence level the verdict will be 'inconclusive'. "
                    "Choose a larger test share, or use the 'small dataset' evidence level "
                    "when you evaluate."
                ),
            )
        )
    instructions = config.multitask.task_instructions
    if instructions:
        present = {
            e.record.category
            for part in plan.partitions.values()
            for e in part
            if e.record.category
        }
        unused = sorted(set(instructions) - present)
        missing = sorted(present - set(instructions))
        if unused:
            warnings.append(
                BuildWarning(
                    code="unused_task_instruction",
                    message=f"{len(unused)} task instruction(s) match no category in this "
                    "dataset: " + ", ".join(unused) + ".",
                )
            )
        if missing:
            warnings.append(
                BuildWarning(
                    code="task_without_instruction",
                    message=f"{len(missing)} categor(ies) have no task instruction, so their "
                    "questions stay as written: " + ", ".join(missing) + ".",
                )
            )
    kto = config.preference
    if (kto.kto_undesirable_from_rejected or kto.kto_undesirable_from_evaluations) and len(
        plan.undesirable
    ) < 10:
        warnings.append(
            BuildWarning(
                code="few_undesirable_examples",
                message=f"Only {len(plan.undesirable)} undesirable examples (rejected answers "
                "and lost blind-review answers) can be used; KTO needs more to learn from.",
            )
        )
    if kto.kto_undesirable_from_evaluations:
        used = plan.judged_losses.get(LOSS_USED, 0)
        skipped = sum(plan.judged_losses.values()) - used
        warnings.append(
            BuildWarning(
                code="judged_losses_in_train",
                message=(
                    f"{used} answer(s) the fine-tuned model lost in blind review became KTO "
                    "undesirable examples; their questions are now in train, so this dataset's "
                    "test set is smaller and its results don't compare one to one with the "
                    "earlier evaluation."
                    + (f" {skipped} loss(es) were not used (see the manifest)." if skipped else "")
                ),
            )
        )
    too_long = sum(1 for e in plan.exclusions if e.reason == REASON_TOO_LONG)
    if too_long:
        warnings.append(
            BuildWarning(
                code="over_max_seq_length",
                message=(
                    f"{too_long} record(s) are longer than {config.max_seq_length} tokens and were "
                    "set aside. Raise max_seq_length or set truncate_long_records to keep them."
                ),
            )
        )
    truncated = sum(1 for p in plan.partitions.values() for e in p if e.truncated)
    if truncated:
        warnings.append(
            BuildWarning(
                code="truncated",
                message=(
                    f"{truncated} record(s) are longer than {config.max_seq_length} tokens and will "
                    "be truncated at training time. Truncated answers can teach bad habits."
                ),
            )
        )
    return warnings


def token_stats(values: list[int]) -> TokenStats | None:
    if not values:
        return None
    ordered = sorted(values)

    def rank(p: float) -> int:  # nearest-rank percentile
        return ordered[max(0, math.ceil(p * len(ordered)) - 1)]

    return TokenStats(p50=rank(0.5), p90=rank(0.9), p99=rank(0.99), max=ordered[-1])
