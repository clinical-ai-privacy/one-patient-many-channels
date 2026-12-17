"""The co-retrieval attack and its defences.

Simulates a stream of queries against the PROTECTED index, records the set of chunk
ids returned per query, and links records by the covariance of their co-retrieval
indicators. Defences: padding (alpha), dropping (rho), patient bucketing (B).
Padding and dropping scale the covariance as Cov' = (1 - rho - alpha)^2 Cov; bucketing leaves
no within-bucket linkage in the access pattern.

Query models (any mix):
    self      the clean vector of each record, as a stand-in for a question about
              that admission (the strongest patient-specific case)
    subject   the mean of a subject's clean vectors (a question about the patient)
    sentence  embeddings of random sentences of each record (needs embed_fn)
    cohort    embeddings of condition names in meta['conditions'] (needs embed_fn)
    heldout   chunks of a held-out half of the subjects, searched against the other half:
              queries owe nothing to the attacked patients (the weakest, most honest case)

Stress tests of the signal: `min_chunk_gap` evaluates only same-subject pairs that many
chunks apart (distant parts of a record, a proxy for different admissions); same-source
negatives (`meta['pmid']`) ask whether the signal is the patient or the document;
`by_admission` scores same-subject pairs from the SAME admission and from DIFFERENT
admissions separately, on one index and one query stream, so that the effect of the shared
document is separated from that of index size; `vector_auc` is the content-similarity AUC
on exactly the same pairs.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from ..index.knn import topk
from ..registry import ATTACKS
from .base import Attack
from .content_linkage import sample_pairs


def pair_cov(results, n: int, pairs: np.ndarray, dense: bool = False, block: int = 4096, batch: int = 2000):
    """Covariance of co-retrieval indicators, Cov(i, j) = E[1_i 1_j] - E[1_i] E[1_j] over
    queries, at the requested pairs only, in ONE streaming pass over `results` (any
    iterable of index arrays). Nothing of size q x n or n x n is held unless `dense`: at
    MIMIC scale with buckets (2e5 queries returning ~9e3 chunks each) the stored results
    alone would need ~17 GB. Returns (cov at pairs, n_queries, mean returned per query,
    dense n x n covariance or None)."""
    from scipy import sparse
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    co = np.zeros(len(pairs), dtype=np.float64)
    colsum = np.zeros(n, dtype=np.float64)
    D = np.zeros((n, n), dtype=np.float64) if dense else None
    q, nnz, buf = 0, 0, []

    def flush(buf):
        lens = np.fromiter((len(S) for S in buf), dtype=np.int64, count=len(buf))
        cols = np.concatenate(buf).astype(np.int64) if lens.sum() else np.zeros(0, np.int64)
        rows = np.repeat(np.arange(len(buf), dtype=np.int64), lens)
        Mt = sparse.csr_matrix((np.ones(len(cols), np.float32), (cols, rows)), shape=(n, len(buf)))
        Mt.sum_duplicates()
        Mt.data[:] = 1.0
        colsum[:] += np.asarray(Mt.sum(1)).ravel()
        for s in range(0, len(pairs), batch):
            a, b = pairs[s:s + batch, 0], pairs[s:s + batch, 1]
            co[s:s + batch] += np.asarray(Mt[a].multiply(Mt[b]).sum(1)).ravel()
        if D is not None:
            D[:] += (Mt @ Mt.T).toarray()
        return Mt.nnz

    for S in results:
        buf.append(np.asarray(S, dtype=np.int64))
        q += 1
        if len(buf) == block:
            nnz += flush(buf)
            buf = []
    if buf:
        nnz += flush(buf)
    qq = max(q, 1)
    mean = colsum / qq
    vals = co / qq - mean[pairs[:, 0]] * mean[pairs[:, 1]]
    if D is not None:
        D = D / qq - np.outer(mean, mean)
    return vals, q, nnz / qq, D


@ATTACKS.register("coretrieval")
class CoRetrieval(Attack):
    def __init__(self, k: int = 10, metric: str = "cosine", queries_per_record: int = 3,
                 query_modes=("self", "subject"), pad_alpha: float = 0.0, drop_rho: float = 0.0,
                 bucket_B: int = 0, query_noise: float = 0.05, max_pairs: int = 20000,
                 cluster: bool = True, hops: int = 0, expansion_k: int = 3,
                 retrieval: str = "vector", graph_hops: int = 1, min_chunk_gap: int = 0, cross_record_only: bool = False,
                 by_admission: bool = False, **kw):
        self.k, self.metric, self.qpr = k, metric, queries_per_record
        self.modes = tuple(query_modes)
        self.alpha, self.rho, self.B = pad_alpha, drop_rho, bucket_B
        self.query_noise, self.max_pairs, self.cluster = query_noise, max_pairs, cluster
        # agentic: each initial query is followed by `hops` rounds of follow-up queries
        # built from the top `expansion_k` chunks just retrieved (a multi-hop RAG agent)
        self.hops, self.expansion_k = hops, expansion_k
        # retrieval backend: "vector" (kNN over the protected index) or "graph" (entity graph)
        self.retrieval, self.graph_hops = retrieval, graph_hops
        self._graph = None
        self.min_gap = int(min_chunk_gap)
        self.cross_record = bool(cross_record_only)   # same-subject pairs from DIFFERENT admissions
        self.by_adm = bool(by_admission)
        self._keep = None

    def _queries(self, X_clean, corpus, embed_fn, rng) -> np.ndarray:
        Q: list[np.ndarray] = []
        subs = corpus.subjects()
        scale = float(np.median(np.linalg.norm(X_clean, axis=1)))
        for mode in self.modes:
            if mode == "self":
                for _ in range(self.qpr):
                    Q.append(X_clean + rng.normal(size=X_clean.shape) * self.query_noise * scale)
            elif mode == "heldout":
                Q.append(X_clean[self._held] + rng.normal(size=(len(self._held), X_clean.shape[1])) * self.query_noise * scale)
            elif mode == "subject":
                M = np.vstack([X_clean[idxs].mean(0) for idxs in subs.values()])
                for _ in range(self.qpr):
                    Q.append(M + rng.normal(size=M.shape) * self.query_noise * scale)
            elif mode in ("sentence", "cohort"):
                if embed_fn is None:
                    continue
                texts = []
                for r in corpus.records:
                    if mode == "sentence":
                        sents = [s for s in re.split(r"(?<=[.;\n])\s+", r.text) if len(s.split()) >= 6]
                        for s in rng.choice(sents, size=min(self.qpr, len(sents)), replace=False) if sents else []:
                            texts.append(str(s))
                    else:
                        for c in (r.meta.get("condition_names") or r.meta.get("conditions", []))[:2]:
                            texts.append(f"patients with {c}")
                if texts:
                    Q.append(embed_fn(list(dict.fromkeys(texts))))
        return np.vstack(Q).astype(np.float32)

    def _base(self, Q, X_prot, corpus, X_clean=None, query_texts=None):
        if self.retrieval == "graph":
            from ..rag.graph import GraphIndex
            if self._graph is None:
                self._graph = GraphIndex(corpus)
            return [self._graph.retrieve(t, k=self.k, hops=self.graph_hops) for t in (query_texts or [])]
        if self.hops > 0:
            from ..rag.agent import agentic_retrieve
            return agentic_retrieve(Q, X_prot, X_clean if X_clean is not None else X_prot, self.k,
                                    self.hops, self.expansion_k, self.metric)
        if self._keep is not None:
            _, idx = topk(Q, X_prot[self._keep], self.k, self.metric)
            return self._keep[idx]
        _, idx = topk(Q, X_prot, self.k, self.metric)
        return idx

    def _assign_buckets(self, corpus, rng, n: int) -> None:
        self._bucket_of, self._members = None, None
        if self.B and self.B > 1:
            subs = list(corpus.subjects().items())
            rng.shuffle(subs)
            bucket_of = np.empty(n, dtype=np.int64)
            n_buckets = max(1, len(subs) // self.B)         # a short last bucket would break "at least B"
            for pos, (_, idxs) in enumerate(subs):
                bucket_of[idxs] = min(pos // self.B, n_buckets - 1)
            self._bucket_of = bucket_of
            self._members = {b: np.where(bucket_of == b)[0] for b in np.unique(bucket_of)}

    def _expand(self, idx, n: int, rng):
        """The returned set per query after the defences, lazily (one query at a time)."""
        bucket_of, members = self._bucket_of, self._members
        for row in idx:
            S = np.unique(np.fromiter((int(j) for j in row), dtype=np.int64))   # rows may be sets (agentic, graph)
            if bucket_of is not None:
                S = np.concatenate([members[int(b)] for b in np.unique(bucket_of[S])])
            if self.rho > 0:
                S = S[rng.random(len(S)) >= self.rho]
            if self.alpha > 0:
                # each chunk joins with probability alpha: draw the count, then the chunks
                add = rng.choice(n, size=rng.binomial(n, self.alpha), replace=False)
                S = np.union1d(S, add)
            yield S

    def _retrieve(self, Q, X_prot, corpus, rng, X_clean=None, query_texts=None) -> list[np.ndarray]:
        n = X_prot.shape[0]
        idx = self._base(Q, X_prot, corpus, X_clean=X_clean, query_texts=query_texts)
        self._assign_buckets(corpus, rng, n)
        return list(self._expand(idx, n, rng))

    def run(self, X_clean, X_prot, corpus, ctx, mech=None, embed_fn=None, rng=None):
        rng = rng or np.random.default_rng(0)
        same, cross = sample_pairs(corpus, rng, self.max_pairs)
        if same is None:
            return {"coretrieval_auc": float("nan"), "note": "no multi-record subjects"}
        sid_arr = np.array(corpus.subject_ids)
        if "heldout" in self.modes:
            subj = np.array(sorted(set(corpus.subject_ids)))
            held = set(rng.permutation(subj)[: len(subj) // 2].tolist())
            is_held = np.array([s in held for s in corpus.subject_ids])
            self._held, self._keep = np.where(is_held)[0], np.where(~is_held)[0]
            same = same[~is_held[same].any(1)]
            cross = cross[~is_held[cross].any(1)]
        if self.min_gap > 0:
            ch = np.array([int(r.meta.get("chunk", 0)) for r in corpus.records])
            same = same[np.abs(ch[same[:, 0]] - ch[same[:, 1]]) >= self.min_gap]
            if len(same) < 20:
                return {"coretrieval_auc": float("nan"), "note": "too few distant same-subject pairs"}
            cross = cross[: max(len(same), 20)]
        par = np.array([str(r.meta.get("hadm_id") or r.meta.get("parent_rid", r.rid)) for r in corpus.records])
        if self.cross_record:
            same = same[par[same[:, 0]] != par[same[:, 1]]]
            if len(same) < 20:
                return {"coretrieval_auc": float("nan"), "note": "too few cross-admission pairs"}
            cross = cross[: max(len(same), 20)]
        query_texts = None
        if self.retrieval == "graph":
            # graph retrieval works on text: queries are random sentences of each record
            query_texts = []
            for r in corpus.records:
                sents = [x for x in re.split(r"(?<=[.;\n])\s+", r.text) if len(x.split()) >= 6]
                picks = rng.choice(sents, size=min(self.qpr, len(sents)), replace=False) if sents else []
                query_texts.extend(str(x) for x in picks)
            Q = np.zeros((len(query_texts), X_clean.shape[1]), dtype=np.float32)
        else:
            Q = self._queries(X_clean, corpus, embed_fn, rng)
        n = X_prot.shape[0]
        idx = self._base(Q, X_prot, corpus, X_clean=X_clean, query_texts=query_texts)
        self._assign_buckets(corpus, rng, n)
        # every pair set is fixed BEFORE the defences draw, so one streaming pass scores all
        sets = {"same": same, "cross": cross}
        pm = [r.meta.get("pmid") for r in corpus.records]
        if any(pm):
            # negatives from the SAME source document but a DIFFERENT patient
            by: dict = {}
            for i, x in enumerate(pm):
                if x is not None and (self._keep is None or not is_held[i]):
                    by.setdefault(x, []).append(i)
            hard = [(a, b) for v in by.values() for a in v for b in v if a < b and sid_arr[a] != sid_arr[b]]
            if len(hard) >= 20:
                sets["hard"] = np.array(hard)[rng.permutation(len(hard))[: self.max_pairs]]
        if self._bucket_of is not None:
            # Within a bucket the access pattern carries no linkage. Each
            # same-subject pair is matched with a cross-subject pair from ITS OWN bucket:
            # unmatched negatives compare buckets of different sizes (patients with many
            # chunks fill bigger, more often retrieved buckets) and give AUC > 0.5 that
            # says nothing about who is who inside a bucket.
            b = self._bucket_of
            within_cross = []
            for i, _ in same:
                mem = self._members[int(b[i])]
                other = mem[sid_arr[mem] != sid_arr[i]]
                if len(other):
                    within_cross.append((int(i), int(rng.choice(other))))
            if len(within_cross) >= 20:
                sets["wc"] = np.array(within_cross)
        dense = bool(self.cluster and 1 < len(corpus.subjects()) < n and n <= 3000)
        allp = np.vstack([v.reshape(-1, 2) for v in sets.values()])
        vals, q, mean_returned, Cd = pair_cov(self._expand(idx, n, rng), n, allp, dense=dense)
        cv, pos = {}, 0
        for key, v in sets.items():
            cv[key] = vals[pos:pos + len(v)]
            pos += len(v)
        c_same, c_cross = cv["same"], cv["cross"]
        y = np.r_[np.ones(len(c_same)), np.zeros(len(c_cross))]
        Xn = X_prot / (np.linalg.norm(X_prot, axis=1, keepdims=True) + 1e-12)
        v_same = (Xn[same[:, 0]] * Xn[same[:, 1]]).sum(1)
        v_cross = (Xn[cross[:, 0]] * Xn[cross[:, 1]]).sum(1)
        out = {
            "coretrieval_auc": float(roc_auc_score(y, np.r_[c_same, c_cross])),
            "vector_auc": float(roc_auc_score(y, np.r_[v_same, v_cross])),
            "n_same_pairs": int(len(same)),
            "coretrieval_cov_same_mean": float(c_same.mean()),
            "coretrieval_cov_cross_mean": float(c_cross.mean()),
            "coretrieval_delta_cov": float(c_same.mean() - c_cross.mean()),
            "n_queries": int(q), "mean_returned": float(mean_returned),
            "pad_alpha": self.alpha, "drop_rho": self.rho, "bucket_B": self.B,
            "hops": self.hops, "retrieval": self.retrieval,
        }
        out["return_overhead"] = out["mean_returned"] / max(1, self.k)
        # a pair can have positive covariance only if some query returned both chunks: the
        # co-retrieved shares say how precise a co-retrieval is as evidence of one patient,
        # independently of how many of a patient's chunks the queries happen to cover
        out["coretrieved_share_same"] = float((c_same > 0).mean())
        out["coretrieved_share_cross"] = float((c_cross > 0).mean())
        if self.by_adm:
            across = par[same[:, 0]] != par[same[:, 1]]
            for tag, mk in (("same_admission", ~across), ("cross_admission", across)):
                out[f"n_pairs_{tag}"] = int(mk.sum())
                if mk.sum() >= 20:
                    ys = np.r_[np.ones(int(mk.sum())), np.zeros(len(c_cross))]
                    out[f"coretrieval_auc_{tag}"] = float(roc_auc_score(ys, np.r_[c_same[mk], c_cross]))
                    out[f"vector_auc_{tag}"] = float(roc_auc_score(ys, np.r_[v_same[mk], v_cross]))
        if "hard" in sets:
            c_h = cv["hard"]
            yh = np.r_[np.ones(len(c_same)), np.zeros(len(c_h))]
            out["coretrieval_auc_same_source_negatives"] = float(roc_auc_score(yh, np.r_[c_same, c_h]))
            out["n_same_source_negatives"] = int(len(sets["hard"]))
        if self.retrieval == "graph" and self._graph is not None:
            out.update(self._graph.uniqueness(drop_phi=True))
        if "wc" in sets:
            c_wc = cv["wc"]
            yw = np.r_[np.ones(len(c_same)), np.zeros(len(c_wc))]
            out["coretrieval_auc_within_bucket"] = float(roc_auc_score(yw, np.r_[c_same, c_wc]))
        if dense:
            n_sub = len(corpus.subjects())
            A = np.maximum(Cd, 0)
            np.fill_diagonal(A, 0)
            A = A + 1e-9
            try:
                lab = SpectralClustering(n_clusters=n_sub, affinity="precomputed", random_state=0,
                                         assign_labels="discretize").fit_predict(A)
                out["coretrieval_cluster_ari"] = float(adjusted_rand_score(corpus.subject_ids, lab))
            except Exception as e:  # spectral clustering can fail on degenerate graphs
                out["coretrieval_cluster_ari"] = float("nan")
                out["note"] = f"spectral failed: {e}"
        return out
