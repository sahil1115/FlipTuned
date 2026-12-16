"""Near-duplicate questions: exact search, clusters, grouping (dataset/near_duplicates.py)."""

from __future__ import annotations

import itertools
import random

import pytest

from fliptuned.dataset.grouping import assign_groups
from fliptuned.dataset.near_duplicates import (
    DEFAULT_THRESHOLD,
    NearPair,
    clusters,
    jaccard,
    near_pairs,
    shingles,
)
from fliptuned.records.schema import GroupSource
from tests.unit.test_grouping import _rec


def _brute(texts: list[str], threshold: float) -> list[tuple[int, int]]:
    sets = [shingles(t) for t in texts]
    return [
        (i, j)
        for i, j in itertools.combinations(range(len(texts)), 2)
        if sets[i] and sets[j] and jaccard(sets[i], sets[j]) >= threshold
    ]


def _corpus(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)
    words = [
        "how",
        "do",
        "I",
        "can",
        "reset",
        "my",
        "the",
        "password",
        "token",
        "cache",
        "build",
        "fails",
        "python",
        "test",
        "run",
    ]
    base = [" ".join(rng.choice(words) for _ in range(rng.randint(3, 9))) for _ in range(n // 3)]
    out = []
    for _ in range(n):
        text = rng.choice(base).split()
        for _ in range(rng.randint(0, 2)):  # reword: swap one word for another
            text[rng.randrange(len(text))] = rng.choice(words)
        out.append(" ".join(text) + rng.choice(["?", "", " ?", "!"]))
    return out + ["", "   ", "hi", "HI", "ok"]


@pytest.mark.parametrize("threshold", [0.5, 0.65, 0.8, 0.9, 1.0])
def test_search_matches_brute_force(threshold: float) -> None:
    for seed in range(3):
        texts = _corpus(seed, 150)
        got = near_pairs(texts, threshold)
        assert [(p.a, p.b) for p in got] == _brute(texts, threshold)
        assert all(p.similarity >= round(threshold, 4) and p.a < p.b for p in got)


def test_rewordings_found_unrelated_not() -> None:
    texts = [
        "How do I reset my password on the staging server?",
        "How can I reset my password on the staging server?",
        "how do i reset   my PASSWORD on the staging server?",  # same after normalization
        "Why does the build fail on Windows?",
        "",
    ]
    pairs = {(p.a, p.b): p.similarity for p in near_pairs(texts)}
    assert DEFAULT_THRESHOLD <= pairs[(0, 1)] < 1
    assert (0, 2) in pairs and (1, 2) in pairs
    assert not any(3 in key or 4 in key for key in pairs)


def test_threshold_must_be_a_share() -> None:
    for bad in (0, -0.1, 1.5):
        with pytest.raises(ValueError):
            near_pairs(["a", "b"], bad)


def test_clusters_are_transitive_and_labelled_by_smallest_index() -> None:
    pairs = [NearPair(3, 4, 0.9), NearPair(1, 3, 0.7), NearPair(0, 5, 0.8)]
    assert clusters(7, pairs) == [0, 1, 2, 1, 1, 0, 6]
    assert clusters(7, list(reversed(pairs))) == clusters(7, pairs)


def test_near_clusters_share_a_group() -> None:
    items = [
        ("s", _rec("qa_1", "How do I reset my password on the staging server?")),
        ("s", _rec("qa_2", "How can I reset my password on the staging server?")),
        ("s", _rec("qa_3", "Q three?")),
        ("s", _rec("qa_4", "Q four?")),
        ("s", _rec("qa_5", "q  FOUR?")),
        (
            "s",
            _rec(
                "qa_6",
                "Where are build logs kept on the CI runner?",
                "g1",
                GroupSource.EXPLICIT_COLUMN,
            ),
        ),
        ("s", _rec("qa_7", "Where are the build logs kept on the CI runner?")),
    ]
    labels = clusters(len(items), near_pairs([r.question or "" for _, r in items]))
    got = assign_groups(items, labels)
    assert got[0].key == got[1].key and got[0].source is GroupSource.NEAR_DUPLICATE_CLUSTER
    assert got[2].source is GroupSource.SINGLETON
    # A cluster of one question in different spellings stays an exact duplicate cluster.
    assert got[3].key == got[4].key and got[3].source is GroupSource.DUPLICATE_CLUSTER
    # An explicit group keeps its record; the reworded copy joins it.
    assert got[5].source is GroupSource.EXPLICIT_COLUMN
    assert got[6].key == got[5].key and got[6].source is GroupSource.NEAR_DUPLICATE_CLUSTER
    # Without near labels, the rewordings stay apart.
    plain = assign_groups(items)
    assert plain[0].key != plain[1].key and plain[6].source is GroupSource.SINGLETON


def test_near_grouping_does_not_depend_on_order() -> None:
    texts = _corpus(7, 60)
    items = [("s", _rec(f"qa_{i + 1}", t or "x")) for i, t in enumerate(texts)]

    def keys(seq):
        labels = clusters(len(seq), near_pairs([r.question or "" for _, r in seq]))
        return {r.id: g.key for (_, r), g in zip(seq, assign_groups(seq, labels), strict=True)}

    expected = keys(items)
    rng = random.Random(1)
    for _ in range(3):
        shuffled = items[:]
        rng.shuffle(shuffled)
        assert keys(shuffled) == expected
