"""The joint attack: channels that look safe alone, chained.

Game. A k^m coded release R (one row per released subject) is public. The adversary holds
one anchor chunk of a target and must find the target's row. One chunk shows few codes,
which is what k^m protects. So the adversary first LINKS chunks to the anchor through the
retrieval channels, pools their codes, and then matches the pool against R.

Link channels (each usable alone or fused):
    vector    cosine similarity in the protected index
    access    co-retrieval covariance from a query stream (ids only)
    answer    shared surrogate names: keyed surrogates are consistent within a subject, and
              a chunk's surrogate surfaces in answers with probability `surrogate_emit`
Baselines:  anchor (no linkage, the k^m world)  and  oracle (perfect linkage, the ceiling).

The adversary has no labels: fusion is an unweighted mean of rank-normalised scores, and
codes are visible with probability `code_visibility` (1 = reads the chunks; about 0.3 =
only what answers surface). Targets are assumed to be in R (known membership).
Success is top-1 row; gain = rate * |R|; floor = log2(gain).
"""
from __future__ import annotations

import numpy as np

from ..ledger.floors import wilson
from ..ledger.sessions import km_suppress
from ..rag.graph import GraphIndex
from ..registry import ATTACKS
from .base import Attack
from .coretrieval import CoRetrieval

SETS = (("anchor",), ("vector",), ("access",), ("answer",), ("vector", "access"), ("access", "answer"),
        ("vector", "answer"), ("vector", "access", "answer"), ("oracle",))


def _rank01(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(1, len(x) - 1)


@ATTACKS.register("joint_linkage")
class JointLinkage(Attack):
    def __init__(self, K: int = 5, m: int = 2, top_terms: int = 40, L: int = 5, code_visibility: float = 1.0,
                 surrogate_emit: float = 0.15, query_modes=("sentence",), queries_per_record: int = 3, k: int = 10,
                 n_targets: int = 500, metric: str = "cosine", **kw):
        self.K, self.m, self.top, self.L = int(K), int(m), int(top_terms), int(L)
        self.vis, self.emit, self.modes = float(code_visibility), float(surrogate_emit), tuple(query_modes)
        self.qpr, self.k, self.n_targets, self.metric = int(queries_per_record), int(k), int(n_targets), metric

    def _codes(self, corpus):
        g = GraphIndex(corpus, use_phi=False)
        df: dict[str, int] = {}
        subs = corpus.subjects()
        for idxs in subs.values():
            for e in set().union(*[g.chunk_entities[i] for i in idxs]):
                df[e] = df.get(e, 0) + 1
        vocab = sorted(df, key=lambda e: (-df[e], e))[: self.top]
        pos = {e: i for i, e in enumerate(vocab)}
        chunk = [{pos[e] for e in g.chunk_entities[i] if e in pos} for i in range(len(corpus))]
        return vocab, chunk

    def _access(self, X_clean, X_prot, corpus, embed_fn, rng):
        cr = CoRetrieval(k=self.k, metric=self.metric, queries_per_record=self.qpr, query_modes=self.modes, cluster=False)
        allowed = np.ones(len(corpus), dtype=bool)
        if "heldout" in self.modes:
            subj = np.array(sorted(set(corpus.subject_ids)))
            held = set(rng.permutation(subj)[: len(subj) // 2].tolist())
            is_held = np.array([s in held for s in corpus.subject_ids])
            cr._held, cr._keep = np.where(is_held)[0], np.where(~is_held)[0]
            allowed = ~is_held
        res = cr._retrieve(cr._queries(X_clean, corpus, embed_fn, rng), X_prot, corpus, rng, X_clean=X_clean)
        M = np.zeros((len(res), len(corpus)), dtype=np.float32)
        for t, S in enumerate(res):
            if len(S):
                M[t, S] = 1.0
        mean = M.mean(0)
        return (M.T @ M) / len(res) - np.outer(mean, mean), allowed

    def run(self, X_clean, X_prot, corpus, ctx, mech=None, embed_fn=None, rng=None):
        rng = rng or np.random.default_rng(0)
        n = len(corpus)
        vocab, chunk = self._codes(corpus)
        subs = corpus.subjects()
        names = list(subs)
        traj = [tuple(sorted(set().union(*[chunk[i] for i in subs[s]]))) for s in names]
        kept = [i for i in km_suppress(traj, self.K, self.m) if traj[i]]
        out = {"K": self.K, "m": self.m, "L": self.L, "code_visibility": self.vis, "surrogate_emit": self.emit,
               "n_released": len(kept), "n_subjects": len(names),
               "codes_per_chunk": float(np.mean([len(c) for c in chunk])),
               "codes_per_row": float(np.mean([len(traj[i]) for i in kept])) if kept else 0.0}
        if len(kept) < 10:
            return {**out, "note": "release too small"}
        nr, V = len(kept), len(vocab)
        R = np.zeros((nr, V), dtype=np.float32)
        for r, i in enumerate(kept):
            R[r, list(traj[i])] = 1.0
        idf = np.log((nr + 1) / (R.sum(0) + 1)) + 1e-3
        norm = np.sqrt((R * idf).sum(1)) + 1e-9
        row_of = {names[i]: r for r, i in enumerate(kept)}
        sid = corpus.subject_ids
        visible = [{c for c in cs if rng.random() < self.vis} for cs in chunk]

        Xn = X_prot / (np.linalg.norm(X_prot, axis=1, keepdims=True) + 1e-12)
        C, allowed = self._access(X_clean, X_prot, corpus, embed_fn, rng)
        share: dict[str, list[int]] = {}
        for i, r in enumerate(corpus.records):
            for v in set(r.meta.get("phi_mapping", {}).values()):
                if rng.random() < self.emit:
                    share.setdefault(v, []).append(i)
        exposed: list[list[str]] = [[] for _ in range(n)]
        for v, idx in share.items():
            for i in idx:
                exposed[i].append(v)
        has_answer = bool(share)

        # anchors the k^m guarantee really covers: at most m visible codes
        cands = np.array([i for i in range(n) if sid[i] in row_of and allowed[i] and 0 < len(visible[i]) <= self.m])
        if len(cands) == 0:
            return {**out, "note": "no usable anchors"}
        targets = rng.permutation(cands)[: self.n_targets]
        hits = {s: 0 for s in SETS}
        hits5 = {s: 0 for s in SETS}
        link_prec = {s: [] for s in SETS}
        for i in targets:
            sc: dict[str, np.ndarray] = {"vector": _rank01(Xn @ Xn[i]), "access": _rank01(C[i])}
            shared = np.zeros(n, dtype=np.float32)
            for v in exposed[i]:
                shared[share[v]] = 1.0
            for s in SETS:
                if "answer" in s and not has_answer:
                    continue
                if s[0] == "anchor":
                    linked: list[int] = []
                elif s[0] == "oracle":
                    linked = [j for j in subs[sid[i]] if j != i]
                else:
                    f = np.zeros(n, dtype=np.float32)
                    for ch in s:
                        f += sc[ch] if ch != "answer" else 0.0
                    f = f / max(1, len([c for c in s if c != "answer"]))
                    if "answer" in s:
                        f += shared * 2.0                   # an exact shared name outranks any similarity
                    f[i] = -1.0
                    if not allowed.all():
                        f[~allowed] = -1.0
                    linked = np.argsort(-f)[: self.L].tolist()
                    if s == ("answer",):
                        linked = [j for j in linked if shared[j] > 0]
                    if linked:
                        link_prec[s].append(np.mean([sid[j] == sid[i] for j in linked]))
                w = np.zeros(V, dtype=np.float32)
                for p, j in enumerate(linked):
                    for c in visible[j]:
                        w[c] = max(w[c], 1.0 / (2.0 + p))
                for c in visible[i]:
                    w[c] = 1.0
                score = (R @ (idf * w)) / norm + rng.random(nr) * 1e-6
                top = np.argsort(-score)[:5]
                hits[s] += int(top[0] == row_of[sid[i]])
                hits5[s] += int(row_of[sid[i]] in top)
        T = len(targets)
        out["n_targets"], out["chance"] = T, 1.0 / nr
        for s in SETS:
            if "answer" in s and not has_answer:
                continue
            tag = "+".join(s)
            rate = hits[s] / T
            lo, hi = wilson(hits[s], T)
            out[f"{tag}.id_rate"], out[f"{tag}.id_lo"], out[f"{tag}.id_hi"] = rate, lo, hi
            out[f"{tag}.top5"] = hits5[s] / T
            out[f"{tag}.bits"] = float(np.log2(rate * nr)) if rate > 0 else float("-inf")
            if link_prec[s]:
                out[f"{tag}.link_precision"] = float(np.mean(link_prec[s]))
        return out
