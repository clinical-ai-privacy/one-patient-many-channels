"""Lower bounds ("floors") on maximal leakage from measured attacks.

Any adversary's gain g over chance satisfies g <= 2^L, hence L >= log2 g. Floors from
several channels combine by MAXIMUM, not by sum (data processing); the floor of a set of
channels is the gain of the best JOINT attack.
"""
from __future__ import annotations

import math


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def floor_from_hit_rate(hit_rate: float, chance: float, n_trials: int | None = None) -> dict:
    """Floor in bits from an identification attack with success `hit_rate` where a
    guess without the release succeeds with probability `chance` (1/N for identity).
    With n_trials, a 95 % Wilson interval on the hit rate gives an interval on the floor."""
    hit_rate = max(0.0, min(1.0, hit_rate))
    gain = hit_rate / max(chance, 1e-12)
    out = {"gain": gain, "floor_bits": math.log2(gain) if gain > 0 else float("-inf")}
    if n_trials:
        lo, hi = wilson(int(round(hit_rate * n_trials)), n_trials)
        out["floor_bits_ci"] = (math.log2(lo / chance) if lo > 0 else float("-inf"), math.log2(hi / chance))
    return out


def floor_from_identifier_rate(p_emit: float, n_subjects: int) -> dict:
    """Floor in bits for a channel that emits a subject's direct identifiers verbatim
    (e.g. an LLM answer built from retrieved notes) with probability `p_emit` per
    identifier. A direct identifier singles the subject out of N, so the adversary's
    guess succeeds with probability >= p + (1-p)/N against 1/N without the release:
    gain >= 1 + (N-1) p, hence L >= log2(1 + (N-1) p). It is the same expression as the
    pseudonymised-text cap with P_leak = p_emit, now read as a floor from a measurement."""
    p = max(0.0, min(1.0, p_emit))
    gain = 1.0 + (n_subjects - 1) * p
    return {"gain": gain, "floor_bits": math.log2(gain)}
