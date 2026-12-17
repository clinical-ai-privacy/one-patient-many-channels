"""A k^m release followed by a session, computed from actual code sets instead of a
simulated population.

    released trajectories R (one set of codes per subject), k^m: every subset of at most
    m codes that occurs, occurs in >= K released trajectories
    a session reveals a set S of s codes of one subject; the holders-adversary's candidate
    set is H(S) = {r in R : S subset r};  Pr[identify] = E_S[ 1 / |H(S)| ]
    s <= m  =>  |H(S)| >= K  =>  Pr <= 1/K;   s = m+1 : no guarantee (phase transition)
"""
from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np

from .caps import holders_counter


def km_suppress(trajectories: Sequence[Sequence], K: int, m: int, max_rounds: int = 50) -> list[int]:
    """Indices of the trajectories kept by record suppression until every <= m-subset
    present has >= K holders (a fixed point, i.e. a true k^m release)."""
    keep = list(range(len(trajectories)))
    for _ in range(max_rounds):
        rel = [trajectories[i] for i in keep]
        bad = set()
        for s in range(1, m + 1):
            hc = holders_counter(rel, s)
            for j, p in enumerate(rel):
                if any(hc[S] < K for S in set(combinations(sorted(set(p)), s))):
                    bad.add(j)
        if not bad:
            break
        keep = [i for j, i in enumerate(keep) if j not in bad]
    return keep


def identification_after_session(released: Sequence[Sequence], s: int, rng: np.random.Generator,
                                 K: int | None = None, max_subjects: int = 2000) -> dict:
    """E_S[1/|H(S)|] when a session reveals s random codes of one released subject."""
    hc = holders_counter(released, s)
    idx = np.arange(len(released))
    if len(idx) > max_subjects:
        idx = rng.choice(idx, size=max_subjects, replace=False)
    vals, uniq, lost = [], 0, 0
    for i in idx:
        p = sorted(set(released[i]))
        if len(p) < s:
            continue
        S = tuple(sorted(rng.choice(p, size=s, replace=False).tolist()))
        h = hc[S]
        vals.append(1.0 / h)
        uniq += h == 1
        lost += (K is not None and h < K)
    n = max(1, len(vals))
    return {"s": s, "p_identify": float(np.mean(vals)) if vals else float("nan"),
            "unique_share": uniq / n, "guarantee_lost_share": lost / n, "n_sessions": len(vals)}
