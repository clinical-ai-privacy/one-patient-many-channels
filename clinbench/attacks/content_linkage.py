"""Linkability from the protected vectors' CONTENT alone:
pairwise same-subject AUC from cosine similarity, and clustering ARI against the true
subject partition. Only meaningful on corpora with multi-record subjects."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from ..registry import ATTACKS
from .base import Attack


def sample_pairs(corpus, rng, max_pairs=20000):
    subs = corpus.subjects()
    same = [(a, b) for idxs in subs.values() for i, a in enumerate(idxs) for b in idxs[i + 1:]]
    if not same:
        return None, None
    rng.shuffle(same)
    same = same[:max_pairs]
    n = len(corpus)
    sid = corpus.subject_ids
    cross = []
    while len(cross) < len(same):
        a, b = rng.integers(0, n, size=2)
        if a != b and sid[a] != sid[b]:
            cross.append((int(a), int(b)))
    return np.array(same), np.array(cross)


@ATTACKS.register("content_linkage")
class ContentLinkage(Attack):
    def __init__(self, max_pairs: int = 20000, cluster: bool = True, max_cluster: int = 5000, **kw):
        self.max_pairs, self.cluster, self.max_cluster = max_pairs, cluster, max_cluster

    def run(self, X_clean, X_prot, corpus, ctx, mech=None, embed_fn=None, rng=None):
        rng = rng or np.random.default_rng(0)
        same, cross = sample_pairs(corpus, rng, self.max_pairs)
        if same is None:
            return {"content_linkage_auc": float("nan"), "note": "no multi-record subjects"}
        Z = X_prot / (np.linalg.norm(X_prot, axis=1, keepdims=True) + 1e-12)
        s_same = np.einsum("ij,ij->i", Z[same[:, 0]], Z[same[:, 1]])
        s_cross = np.einsum("ij,ij->i", Z[cross[:, 0]], Z[cross[:, 1]])
        y = np.r_[np.ones(len(s_same)), np.zeros(len(s_cross))]
        out = {"content_linkage_auc": float(roc_auc_score(y, np.r_[s_same, s_cross])),
               "n_same_pairs": int(len(same))}
        if self.cluster:
            # average linkage holds an n x n distance matrix: beyond max_cluster records,
            # cluster whole patients drawn at random until the sample is full
            sid = np.asarray(corpus.subject_ids)
            keep = np.arange(len(sid))
            if len(sid) > self.max_cluster:
                picked, total = [], 0
                for _s, idxs in sorted(corpus.subjects().items(), key=lambda kv: rng.random()):
                    if total + len(idxs) > self.max_cluster:
                        continue
                    picked.extend(idxs)
                    total += len(idxs)
                keep = np.sort(np.asarray(picked, dtype=np.int64))
                out["content_cluster_n"] = int(len(keep))
            n_sub = len(set(sid[keep].tolist()))
            if 1 < n_sub < len(keep):
                lab = AgglomerativeClustering(n_clusters=n_sub, metric="cosine", linkage="average").fit_predict(Z[keep])
                out["content_cluster_ari"] = float(adjusted_rand_score(sid[keep], lab))
        return out
