"""Near-duplicate questions: reworded copies that exact dedup misses.

Two questions are near-duplicates when the Jaccard similarity of their character 5-gram sets is
at least the threshold (default 0.65), after the same normalization as exact duplicates
(whitespace, Unicode NFKC, letter case). Character n-grams catch small edits (a typo, a changed
word, punctuation) and work for any language.

The search is exact, not approximate: a prefix filter (Chaudhuri et al., 2006) gives the
candidate pairs, and each candidate's similarity is computed in full. Shingles are ordered by
rarity across the whole set; two sets with Jaccard >= t must share at least one shingle among the
first ``|A| - ceil(t * |A|) + 1`` of either set, so only pairs sharing such a shingle are
compared. Deterministic and dependency-free; fine for tens of thousands of questions.

Near-duplicates are never removed: the dataset builder puts each cluster in one group, so a
reworded copy can't sit in train while its twin is in test, and lists the pairs for review.
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from fliptuned.records.hashing import normalize_for_dedup

SHINGLE = 5
DEFAULT_THRESHOLD = 0.65


@dataclass(frozen=True)
class NearPair:
    a: int
    b: int
    similarity: float


def normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", normalize_for_dedup(text or "")).casefold()


def shingles(text: str, n: int = SHINGLE) -> frozenset[str]:
    """Character n-grams of the normalized text (the whole text if it's shorter than n)."""
    t = normalized(text)
    if len(t) <= n:
        return frozenset({t}) if t else frozenset()
    return frozenset(t[i : i + n] for i in range(len(t) - n + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def near_pairs(texts: Sequence[str], threshold: float = DEFAULT_THRESHOLD) -> list[NearPair]:
    """Every pair ``(i, j)``, ``i < j``, whose shingle sets have Jaccard >= ``threshold``,
    sorted by index."""
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    sets = [shingles(t) for t in texts]
    frequency = Counter(s for shingle_set in sets for s in shingle_set)
    rank = {s: (frequency[s], s) for s in frequency}
    prefixes: list[list[str]] = []
    for shingle_set in sets:
        ordered = sorted(shingle_set, key=rank.__getitem__)
        size = len(ordered)
        prefixes.append(ordered[: size - math.ceil(threshold * size) + 1] if size else [])

    index: dict[str, list[int]] = defaultdict(list)
    candidates: set[tuple[int, int]] = set()
    for j, prefix in enumerate(prefixes):
        for s in prefix:
            for i in index[s]:
                candidates.add((i, j))
            index[s].append(j)

    pairs = []
    for i, j in sorted(candidates):
        a, b = sets[i], sets[j]
        if not a or not b:
            continue
        if min(len(a), len(b)) < threshold * max(len(a), len(b)):
            continue  # size filter: can't reach the threshold
        similarity = jaccard(a, b)
        if similarity >= threshold:
            pairs.append(NearPair(i, j, round(similarity, 4)))
    return pairs


def clusters(count: int, pairs: Sequence[NearPair]) -> list[int]:
    """Cluster label per item (union-find over the pairs); the label is the smallest index in
    the cluster, so it doesn't depend on pair order."""
    parent = list(range(count))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pair in pairs:
        ra, rb = find(pair.a), find(pair.b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return [find(i) for i in range(count)]
