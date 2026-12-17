"""Upper bounds ("caps") on maximal leakage, in bits, from how a channel is built.

    L(X -> Y) = log2 sum_y max_x P(y | x)          (Issa, Wagner, Kamath 2020)

Every function returns bits. A cap is a ledger entry only if it holds uniformly over
whatever was released before (the condition of Theorem 1 of the paper).
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence


def cap_deterministic(outputs: Iterable) -> float:
    """Exact leakage of a deterministic channel: log2 of the number of distinct outputs
    that occur. Computable from the release itself."""
    return math.log2(max(1, len(set(outputs))))


def cap_partition(class_sizes: Sequence[int]) -> float:
    """A partition release (k-anonymity): log2(#classes)."""
    return math.log2(max(1, len([c for c in class_sizes if c > 0])))


def cap_k_anonymity(n: int, k: int) -> float:
    """Bound for any partition whose classes all have >= k members: log2(n / k)."""
    return math.log2(max(1.0, n / max(1, k)))


def cap_dp(eps_nats: float) -> float:
    """An eps-DP (pure, nats) mechanism leaks at most eps / ln 2 bits."""
    return max(0.0, eps_nats) / math.log(2)


def cap_isolation() -> float:
    """A per-subject isolated index crosses no subject: 0 bits about which subject."""
    return 0.0


def cap_pseudonymized_text(gamma: float, n_identifiers: int, n_subjects: int) -> float:
    """Identifier channel of pseudonymised text with detector recall gamma over
    n_identifiers occurrences: a surviving identifier reveals the subject outright,
    so the gain is at most N*P_leak + (1-P_leak)  =>  log2(1 + (N-1) P_leak),
    P_leak = 1 - gamma^n (independent misses). Covers identifiers only; content leakage
    needs a measured floor."""
    p_leak = 1.0 - (max(0.0, min(1.0, gamma)) ** max(0, n_identifiers))
    return math.log2(1.0 + (max(1, n_subjects) - 1) * p_leak)


def holders_counter(trajectories: Sequence[Sequence], s: int) -> Counter:
    """For k^m-style releases: how many trajectories contain each s-subset of codes."""
    from itertools import combinations
    c: Counter = Counter()
    for t in trajectories:
        for S in set(combinations(sorted(set(t)), s)):
            c[S] += 1
    return c
