"""Task balancing at training time (multi-task): pure functions, no model."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from fliptuned.config.models import TrainMultiTask
from fliptuned.errors import ConfigError
from fliptuned.training.multitask import balanced_indices, train_categories, training_order

CATEGORIES = ["a"] * 8 + ["b"] * 2


def test_temperature_repeats_the_smaller_task_and_drops_nothing() -> None:
    order = balanced_indices(CATEGORIES, 2.0, 1)
    assert len(order) == 11 and set(order) == set(range(10))
    assert Counter(CATEGORIES[i] for i in order) == {"a": 8, "b": 3}
    assert balanced_indices(CATEGORIES, 2.0, 1) == order  # deterministic
    assert sorted(balanced_indices(CATEGORIES, 2.0, 7)) == sorted(order)


def test_temperature_one_keeps_the_natural_mix() -> None:
    assert sorted(balanced_indices(CATEGORIES, 1.0, 1)) == list(range(10))


def test_missing_categories_count_as_one_task() -> None:
    order = balanced_indices([None, None, None, "x"], 3.0, 0)
    assert set(order) == {0, 1, 2, 3} and order.count(3) >= 1
    assert balanced_indices([], 2.0, 0) == []


def _index(folder: Path, categories: list[str | None]) -> None:
    rows = [
        {
            "partition": "train",
            "line": i + 1,
            "source_id": "s",
            "record_id": f"r{i}",
            "category": c,
            "group_key": f"g{i}",
            "group_source": "record",
            "tokens": 10,
            "truncated": False,
        }
        for i, c in enumerate(categories)
    ]
    (folder / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")


def test_training_order(tmp_path: Path) -> None:
    natural = TrainMultiTask()
    assert training_order(tmp_path, natural, 1, 3) == [0, 1, 2]
    _index(tmp_path, ["a", "a", "b"])
    assert train_categories(tmp_path) == ["a", "a", "b"]
    balanced = TrainMultiTask(balance="temperature", temperature=3.0)
    assert set(training_order(tmp_path, balanced, 1, 3)) == {0, 1, 2}
    with pytest.raises(ConfigError, match="doesn't match"):
        training_order(tmp_path, balanced, 1, 5)
