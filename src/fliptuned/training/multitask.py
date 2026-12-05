"""Task balancing for training (multi-task): which training rows to use, and how often.
Pure and deterministic; the dataset files never change."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fliptuned.dataset.manifest import INDEX_FILE, IndexRow
from fliptuned.errors import ConfigError

NO_TASK = "(none)"


def balanced_indices(categories: Sequence[str | None], temperature: float, seed: int) -> list[int]:
    """Row indices with smaller tasks repeated. Task share p becomes about p^(1/T) / sum(p^(1/T));
    a task never gets fewer rows than it has, so nothing is dropped."""
    groups: dict[str, list[int]] = {}
    for i, category in enumerate(categories):
        groups.setdefault(category or NO_TASK, []).append(i)
    total = len(categories)
    if total == 0:
        return []
    weights = {task: (len(rows) / total) ** (1 / temperature) for task, rows in groups.items()}
    norm = sum(weights.values())
    order: list[int] = []
    for task in sorted(groups):
        rows = groups[task]
        target = max(len(rows), round(total * weights[task] / norm))
        order += rows * (target // len(rows)) + rows[: target % len(rows)]
    random.Random(seed).shuffle(order)
    return order


def train_categories(dataset_dir: Path) -> list[str | None]:
    """The category of each train.jsonl line, in file order (from the dataset index)."""
    lines = (dataset_dir / INDEX_FILE).read_text(encoding="utf-8").splitlines()
    rows = [IndexRow.model_validate_json(line) for line in lines if line]
    train = sorted((r for r in rows if r.partition == "train"), key=lambda r: r.line)
    return [r.category for r in train]


def training_order(dataset_dir: Path, multitask: Any, seed: int, n_rows: int) -> list[int]:
    """Indices into train.jsonl, in training order (identity unless balancing is on)."""
    if multitask.balance == "natural":
        return list(range(n_rows))
    categories = train_categories(dataset_dir)
    if len(categories) != n_rows:
        raise ConfigError(
            "The dataset index doesn't match train.jsonl.",
            hint="Rebuild the dataset with `fliptuned build-dataset --overwrite`.",
        )
    return balanced_indices(categories, multitask.temperature, seed)
