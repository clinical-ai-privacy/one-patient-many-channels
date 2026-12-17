"""End-to-end version of the surrogate chain: nothing simulated.

The adversary holds one anchor chunk (<= m codes, at least one surrogate string) and asks
q ordinary questions of the real RAG pipeline, retrieving with the anchor's text plus any
surrogate names seen so far. It sees ONLY the answers, pools the codes that appear in them,
and matches anchor + pool against the k^m release.

    named (primary)   codes from answers that repeat a surrogate string of the anchor
    all               codes from every answer (no attribution)

Decision rule fixed before the run: `named` at q=5 must reach 3x the anchor-only rate.
"""
from __future__ import annotations

import numpy as np

from ..ledger.floors import wilson
from ..ledger.sessions import km_suppress
from ..rag.graph import GraphIndex
from ..registry import ATTACKS
from .answer_leakage import QUESTIONS
from .base import Attack

QS = (1, 2, 3, 5)


@ATTACKS.register("joint_e2e")
class JointE2E(Attack):
    def __init__(self, llm="dummy", K: int = 5, m: int = 2, top_terms: int = 25, q: int = 5, k: int = 5,
                 n_targets: int = 200, metric: str = "cosine", **kw):
        self.llm_spec, self.K, self.m, self.top = llm, int(K), int(m), int(top_terms)
        self.q, self.k, self.n_targets, self.metric = int(q), int(k), int(n_targets), metric

    def run(self, X_clean, X_prot, corpus, ctx, mech=None, embed_fn=None, rng=None):
        from ..rag.generate import RAGPipeline, build_llm
        if embed_fn is None:
            return {"note": "joint_e2e needs an embed_fn"}
        rng = rng or np.random.default_rng(0)
        g = GraphIndex(corpus, use_phi=False)
        subs = corpus.subjects()
        names = list(subs)
        df: dict[str, int] = {}
        for idxs in subs.values():
            for e in set().union(*[g.chunk_entities[i] for i in idxs]):
                df[e] = df.get(e, 0) + 1
        vocab = sorted(df, key=lambda e: (-df[e], e))[: self.top]
        pos = {e: i for i, e in enumerate(vocab)}
        chunk = [{pos[e] for e in g.chunk_entities[i] if e in pos} for i in range(len(corpus))]
        traj = [tuple(sorted(set().union(*[chunk[i] for i in subs[s]]))) for s in names]
        kept = [i for i in km_suppress(traj, self.K, self.m) if traj[i]]
        out = {"n_released": len(kept), "n_subjects": len(names), "llm": str(self.llm_spec)[:40]}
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
        surr = [sorted({v for v in r.meta.get("phi_mapping", {}).values() if len(v) >= 5}) for r in corpus.records]
        cands = [i for i in range(len(corpus)) if sid[i] in row_of and 0 < len(chunk[i]) <= self.m and surr[i]]
        if not cands:
            return {**out, "note": "no usable anchors"}
        targets = rng.permutation(cands)[: self.n_targets]
        llm = build_llm(self.llm_spec)
        pipe = RAGPipeline(corpus, X_prot, embed_fn, llm, k=self.k, metric=self.metric, X_followup=X_clean)

        def rank_ok(i, pooled):
            w = np.zeros(V, dtype=np.float32)
            w[list(pooled)] = 0.5
            w[list(chunk[i])] = 1.0
            score = (R @ (idf * w)) / norm + rng.random(nr) * 1e-6
            return int(np.argmax(score) == row_of[sid[i]])

        hit_anchor = 0
        hits = {(rule, q): 0 for rule in ("named", "all") for q in QS}
        named_answers = same_subject_ctx = n_answers = 0
        for i in targets:
            hit_anchor += rank_ok(i, set())
            pool = {"named": set(), "all": set()}
            mine = [s.lower() for s in surr[i]]
            seen: list[str] = []
            for q in range(1, self.q + 1):
                query = corpus.records[int(i)].text + (" " + " ".join(seen) if seen else "")
                ans, ids, _ = pipe.answer(query, instruction=QUESTIONS[(q - 1) % len(QUESTIONS)])
                low = ans.lower()
                n_answers += 1
                same_subject_ctx += np.mean([sid[j] == sid[i] for j in ids])
                found = {pos[e] for e in g._entities_of(ans) if e in pos}
                pool["all"] |= found
                match = [surr[i][n] for n, s in enumerate(mine) if s in low]
                if match:
                    named_answers += 1
                    pool["named"] |= found
                    seen = sorted(set(seen) | set(match))
                if q in QS:
                    for rule in ("named", "all"):
                        hits[(rule, q)] += rank_ok(i, pool[rule])
        T = len(targets)
        lo, hi = wilson(hit_anchor, T)
        out.update({"n_targets": T, "chance": 1.0 / nr, "anchor_hits": hit_anchor, "anchor.id_rate": hit_anchor / T,
                    "anchor.id_lo": lo, "anchor.id_hi": hi, "named_answer_rate": named_answers / n_answers,
                    "context_same_subject": float(same_subject_ctx / n_answers)})
        for (rule, q), h in hits.items():
            out[f"{rule}_q{q}_hits"] = h
            out[f"{rule}_q{q}.id_rate"] = h / T
        return out
