"""On benchmark data: a k^m coded release of the corpus's
subjects followed by a session that reveals s of one subject's codes. Codes are the
clinical entities of each subject (the same extraction as graph RAG), so this is the
STRUCTURE channel, independent of the vector mechanism; it is computed once per corpus
and repeated on every row for the table.

Reports, for s = 1..m+extra: Pr[identify] = E_S[1/|H(S)|], the share of sessions that
single the subject out, and the share whose anonymity set fell below K (which is 0 for
s <= m by the k^m guarantee and jumps at s = m+1)."""
from __future__ import annotations

import numpy as np

from ..ledger.sessions import identification_after_session, km_suppress
from ..rag.graph import GraphIndex
from ..registry import ATTACKS
from .base import Attack

_CACHE: dict = {}


@ATTACKS.register("session_km")
class SessionKM(Attack):
    def __init__(self, K: int = 5, m: int = 2, extra_s: int = 2, source: str = "entities", max_codes: int = 12,
                 top_terms: int = 40, meta_top_terms: int = 0, **kw):
        self.K, self.m, self.extra, self.source, self.max_codes = int(K), int(m), int(extra_s), source, int(max_codes)
        self.top_terms = int(top_terms)          # coarse coding: only the V most frequent entities are codes
        self.meta_top = int(meta_top_terms)      # the same coarsening for meta codes (0 keeps every code)

    def _trajectories(self, corpus) -> list[tuple]:
        if self.source == "meta":
            by: dict[str, set] = {}
            for r in corpus.records:
                by.setdefault(r.subject_id, set()).update(r.meta.get("condition_names", r.meta.get("conditions", [])))
            if self.meta_top:
                df: dict[str, int] = {}
                for v in by.values():
                    for e in v:
                        df[e] = df.get(e, 0) + 1
                vocab = {e for e, _ in sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))[: self.meta_top]}
                return [tuple(sorted(e for e in v if e in vocab)) for v in by.values()]
            return [tuple(sorted(v)) for v in by.values()]
        sets = GraphIndex(corpus, use_phi=False).subject_entity_sets()
        df: dict[str, int] = {}
        for v in sets.values():
            for e in v:
                df[e] = df.get(e, 0) + 1
        vocab = {e for e, _ in sorted(df.items(), key=lambda kv: -kv[1])[: self.top_terms]}
        return [tuple(sorted(e for e in v if e in vocab))[: self.max_codes] for v in sets.values()]

    def run(self, X_clean, X_prot, corpus, ctx, mech=None, embed_fn=None, rng=None):
        rng = rng or np.random.default_rng(0)
        key = (id(corpus), self.K, self.m, self.extra, self.source, self.max_codes, self.top_terms, self.meta_top)
        if key in _CACHE:
            return dict(_CACHE[key])
        traj = [t for t in self._trajectories(corpus) if t]
        keep = km_suppress(traj, self.K, self.m)
        released = [traj[i] for i in keep]
        out = {"K": self.K, "m": self.m, "n_subjects_with_codes": len(traj), "n_released": len(released),
               "released_fraction": len(released) / max(1, len(traj)),
               "codes_per_subject": float(np.mean([len(t) for t in traj])) if traj else 0.0}
        if len(released) >= 2:
            for s in range(1, self.m + self.extra + 1):
                r = identification_after_session(released, s, rng, K=self.K)
                out[f"p_identify_s{s}"] = r["p_identify"]
                out[f"unique_share_s{s}"] = r["unique_share"]
                out[f"guarantee_lost_s{s}"] = r["guarantee_lost_share"]
            out["km_bound_1_over_K"] = 1.0 / self.K
            out["phase_transition_holds"] = float(
                all(out[f"guarantee_lost_s{s}"] == 0 for s in range(1, self.m + 1))
                and out.get(f"p_identify_s{self.m + 1}", 0) > out.get(f"p_identify_s{self.m}", 0))
        _CACHE[key] = dict(out)
        return out
