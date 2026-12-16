"""Statistics for the verdict (SPEC §12.3)."""

from __future__ import annotations

import math
from fractions import Fraction


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test on non-tied pairs (H0: wins and losses equally likely).

    p = min(1, 2 · P(X ≤ min(wins, losses))) with X ~ Binomial(wins + losses, 0.5), computed with
    exact integers. No pairs gives p = 1.
    """
    if wins < 0 or losses < 0:
        raise ValueError("wins and losses must be non-negative")
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2**n)))


_Z_95 = 1.959963984540054  # two-sided 95% normal quantile


def win_rate_interval(wins: int, losses: int) -> tuple[float, float, float] | None:
    """(win rate, low, high): the fine-tuned model's share of non-tied pairs with its 95%
    Wilson score interval. None when there are no non-tied pairs."""
    if wins < 0 or losses < 0:
        raise ValueError("wins and losses must be non-negative")
    n = wins + losses
    if n == 0:
        return None
    p = wins / n
    z2 = _Z_95 * _Z_95
    denominator = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denominator
    half = _Z_95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
    return p, max(0.0, centre - half), min(1.0, centre + half)


MAX_PAIRS_NEEDED = 1000  # above this, "more than 1000" is the honest answer


def sign_test_power(n: int, win_rate: float, alpha: float) -> float:
    """Chance that ``n`` non-tied pairs give a sign-test p-value below ``alpha`` *in the
    fine-tuned model's favour*, when it truly wins a share ``win_rate`` of them.

    Exact: the critical number of losses comes from integer binomial sums (the same test as
    :func:`sign_test`); the chance of staying at or below it uses log-space binomial terms.
    """
    if n <= 0 or not 0 < win_rate < 1:
        return 0.0
    log_p, log_q = math.log(win_rate), math.log1p(-win_rate)
    num, den = Fraction(alpha).as_integer_ratio()  # exact: 2·tail/2^n < alpha
    limit = num << n
    comb = 1  # C(n, j)
    tail = 0  # sum of C(n, i) for i <= j
    power = 0.0
    for j in range(n // 2 + 1):  # j = losses; a win in the tuned model's favour needs j < n - j
        if j > 0:
            comb = comb * (n - j + 1) // j
        tail += comb
        if j >= n - j or 2 * tail * den >= limit:
            break
        log_comb = math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
        power += math.exp(log_comb + (n - j) * log_p + j * log_q)
    return min(1.0, power)


def pairs_needed(
    win_rate: float, alpha: float, power: float = 0.8, limit: int = MAX_PAIRS_NEEDED
) -> int | None:
    """Fewest non-tied pairs with at least ``power`` chance of a clear result (see
    :func:`sign_test_power`); ``None`` if more than ``limit`` would be needed."""
    if win_rate <= 0.5:
        return None
    return next(
        (n for n in range(1, limit + 1) if sign_test_power(n, win_rate, alpha) >= power), None
    )
