"""Utility metrics. Recall@k is measured against the CLEAN index's own top-k (the
MCP-HAF definition: share of relevant documents among the top-k for the protected
vector), stratified by any boolean field in `meta` (e.g. `rare`)."""
from __future__ import annotations

import numpy as np

from ..index.knn import topk
from ..registry import METRICS


@METRICS.register("recall_at_k")
class RecallAtK:
    def __init__(self, k: int = 10, metric: str = "cosine", strata: list[str] | None = None, **kw):
        self.k, self.metric, self.strata = k, metric, strata or ["rare"]

    def run(self, X_clean: np.ndarray, X_prot: np.ndarray, corpus, Q_clean: np.ndarray | None = None,
            X_orig: np.ndarray | None = None) -> dict:
        """`recall_at_k`: relevance = top-k of the ORIGINAL-text index for the original
        query (MCP-HAF's definition: utility relative to the unprotected system). When
        X_orig is given, that is computed first
        the same quantity against the pre-noise
        same-text index is reported as `recall_at_k_mech` (vector mechanism alone)."""
        if X_orig is not None and X_orig is not X_clean:
            paper = self._run(X_orig, X_prot, corpus, Q_clean)
            mech = self._run(X_clean, X_prot, corpus, Q_clean)
            out = dict(paper)
            out["recall_at_k_mech"] = mech["recall_at_k"]
            if "self_retrieval_at_k" in mech:
                out["self_retrieval_at_k_mech"] = mech["self_retrieval_at_k"]
            return out
        return self._run(X_clean, X_prot, corpus, Q_clean)

    def _run(self, X_clean, X_prot, corpus, Q_clean=None) -> dict:
        Q = X_clean if Q_clean is None else Q_clean
        _, gold = topk(Q, X_clean, self.k + 1, self.metric)
        _, got = topk(Q, X_prot, self.k + 1, self.metric)
        self_q = Q_clean is None
        rec = np.zeros(Q.shape[0])
        self_hit = np.zeros(Q.shape[0])
        for i in range(Q.shape[0]):
            g = [j for j in gold[i] if not (self_q and j == i)][: self.k]
            h = [j for j in got[i] if not (self_q and j == i)][: self.k]
            rec[i] = len(set(g) & set(h)) / self.k
            if self_q:
                self_hit[i] = float(i in got[i][: self.k])
        out = {"recall_at_k": float(rec.mean()), "k": self.k}
        if self_q:
            out["self_retrieval_at_k"] = float(self_hit.mean())
        for s in self.strata:
            flags = np.array([bool(r.meta.get(s, False)) for r in corpus.records])
            if flags.any() and (~flags).any() and self_q:
                out[f"recall_at_k[{s}=True]"] = float(rec[flags].mean())
                out[f"recall_at_k[{s}=False]"] = float(rec[~flags].mean())
                out[f"self_retrieval_at_k[{s}=True]"] = float(self_hit[flags].mean())
        return out
