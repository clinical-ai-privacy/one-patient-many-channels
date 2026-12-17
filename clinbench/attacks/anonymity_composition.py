"""How deterministic channels really compose: a holder of a k^m release who also sees the
access pattern. Buckets partition ALL N patients, since the index holds all of them; the
holder knows who was released. For each released patient, a session reveals s <= m codes and
the bucket is known, so the anonymity set is H(S) intersected with the bucket. Reported for each (K, B):
the share of patients above tau under that set, and under the exact posterior when the
session is s uniform codes of the patient's own record, where shorter records weigh more
(the k^m claim of 1/K needs equal weights)."""
from __future__ import annotations

from math import comb

import numpy as np

from ..ledger.caps import holders_counter
from ..ledger.sessions import km_suppress
from ..registry import ATTACKS
from .base import Attack
from .session_km import SessionKM

_CACHE: dict = {}


@ATTACKS.register("anonymity_composition")
class AnonymityComposition(Attack):
    def __init__(self, Ks=(5, 12), Bs=(0, 12, 20), m: int = 2, tau: float = 0.09, top_terms: int = 25,
                 source: str = "entities", meta_top_terms: int = 0, **kw):
        self.Ks, self.Bs, self.m, self.tau, self.top_terms = tuple(Ks), tuple(Bs), int(m), float(tau), int(top_terms)
        self.source = source                     # "entities" (text) or "meta" (e.g. ICD codes from the loader)
        self.meta_top = int(meta_top_terms)

    def run(self, X_clean, X_prot, corpus, ctx, mech=None, embed_fn=None, rng=None):
        key = (id(corpus), self.Ks, self.Bs, self.m, self.tau, self.top_terms, self.source, self.meta_top)
        if key in _CACHE:
            return dict(_CACHE[key])
        rng = np.random.default_rng(0) if rng is None else rng
        traj = [t for t in SessionKM(m=self.m, top_terms=self.top_terms, source=self.source,
                                       meta_top_terms=self.meta_top)._trajectories(corpus) if t]
        n_all = len(corpus.subjects())
        out = {"n_with_codes": len(traj), "n_subjects": n_all}
        for K in self.Ks:
            rel = [sorted(set(traj[i])) for i in km_suppress(traj, K, self.m)]
            out[f"K{K}.released_fraction"] = len(rel) / max(1, len(traj))
            if len(rel) < 2:
                continue
            for s in range(1, self.m + 1):
                holders = {}
                for j, t in enumerate(rel):
                    if len(t) >= s:
                        for S in holders_counter([t], s):
                            holders.setdefault(S, []).append(j)
                for B in self.Bs:
                    if B:
                        # released patients take random places among all N; no short last bucket
                        bucket = np.minimum(rng.permutation(n_all)[: len(rel)] // B, n_all // B - 1)
                    else:
                        bucket = np.zeros(len(rel), dtype=int)
                    sizes, post = [], []
                    for j, t in enumerate(rel):
                        if len(t) < s:
                            continue
                        S = tuple(sorted(rng.choice(t, size=s, replace=False).tolist()))
                        cell = [h for h in holders[S] if bucket[h] == bucket[j]]
                        w = np.array([1.0 / comb(len(rel[h]), s) for h in cell])
                        sizes.append(len(cell))
                        post.append(float(w[cell.index(j)] / w.sum()))
                    if not sizes:                         # no released record has s codes
                        continue
                    sizes, post = np.array(sizes), np.array(post)
                    tag = f"K{K}.B{B}.s{s}"
                    out[f"{tag}.min_set"] = int(sizes.min())
                    out[f"{tag}.median_set"] = float(np.median(sizes))
                    out[f"{tag}.over_tau_set"] = float((1.0 / sizes > self.tau).mean())
                    out[f"{tag}.over_tau_posterior"] = float((post > self.tau).mean())
                    out[f"{tag}.max_posterior"] = float(post.max())
        _CACHE[key] = dict(out)
        return out
