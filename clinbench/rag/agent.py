"""Agentic (multi-hop) retrieval: the agent reads what it retrieved and asks follow-up
questions about it. For the access-pattern adversary this multiplies the number of
observed result sets per question: hop 0 is the original query, hop h re-queries the
index with the vectors of the top `expansion_k` chunks returned at hop h-1 (the agent has
the chunk text, so its follow-up embeds that text; here that is the pre-noise same-text
vector of the chunk). Returns the list of result sets in the order the host sees them."""
from __future__ import annotations

import numpy as np

from ..index.knn import topk


def agentic_retrieve(Q: np.ndarray, X_index: np.ndarray, X_followup: np.ndarray, k: int, hops: int,
                     expansion_k: int = 3, metric: str = "cosine") -> list[np.ndarray]:
    """Q: (q, d) initial queries. X_index: the (protected) index searched. X_followup: the
    vectors the agent uses for follow-ups, row-aligned with X_index. Returns one int array
    of chunk ids per observed query (q * (1 + hops * expansion_k^?) sets, see below)."""
    results: list[np.ndarray] = []
    _, idx = topk(Q, X_index, k, metric)
    frontier = [row for row in idx]
    results.extend(np.asarray(r, dtype=np.int64) for r in frontier)
    for _ in range(hops):
        follow = []
        for row in frontier:
            follow.extend(int(j) for j in row[:expansion_k])
        if not follow:
            break
        Qf = X_followup[np.array(follow)]
        _, idx2 = topk(Qf, X_index, k, metric)
        frontier = [row for row in idx2]
        results.extend(np.asarray(r, dtype=np.int64) for r in frontier)
    return results
