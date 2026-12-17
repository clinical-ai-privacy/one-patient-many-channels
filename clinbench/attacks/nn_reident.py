"""Singling-out / re-identification by the nearest-neighbour decoder with a clean
reference database (the strongest record-isolation adversary
it upper-bounds weaker
ones). Reports the measured success and, when the mechanism exposes sigma, the exact
prediction of Proposition B.1: P(confused with k-th neighbour) = Q(r_k / 2 sigma)."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..index.knn import topk
from ..registry import ATTACKS
from .base import Attack, strata_masks


@ATTACKS.register("nn_reident")
class NNReident(Attack):
    def __init__(self, metric: str = "l2", **kw):
        self.metric = metric

    def run(self, X_clean, X_prot, corpus, ctx, mech=None, embed_fn=None, rng=None):
        n = X_clean.shape[0]
        _, idx = topk(X_prot, X_clean, ctx.k + 1, self.metric)
        success = (idx[:, 0] == np.arange(n)).astype(float)
        sid = np.array(corpus.subject_ids)
        subj_success = (sid[idx[:, 0]] == sid).astype(float)        # the SUBJECT is the secret
        # chunks are sampled per subject here, not subjects: a subject with many chunks would
        # otherwise inflate the rate above the true chance level 1/N
        _, inv, cnt = np.unique(sid, return_inverse=True, return_counts=True)
        balanced = np.bincount(inv, weights=subj_success) / cnt
        # decoded into the record's own k-neighbourhood (hidden among its neighbours)
        within = np.array([idx[i, 0] in set(ctx.nbrs[i]) for i in range(n)], dtype=float)
        out = {
            "reident_rate": float(success.mean()),
            "reident_subject_rate": float(subj_success.mean()),
            "reident_subject_rate_balanced": float(balanced.mean()),
            "n_subjects": int(len(set(corpus.subject_ids))),
            "confused_within_k": float(within.mean()),
        }
        for s, m in strata_masks(corpus).items():
            out[f"reident_rate[{s}=True]"] = float(success[m].mean())
            out[f"reident_rate[{s}=False]"] = float(success[~m].mean())
        sig = getattr(mech, "sigma", None)
        if sig is not None and np.any(sig > 0):
            pred_k = norm.sf(ctx.r_k / (2.0 * np.maximum(sig, 1e-12)))
            pred_1 = norm.sf(ctx.r_1 / (2.0 * np.maximum(sig, 1e-12)))
            out["pred_confusion_with_kth_neighbour_mean"] = float(pred_k.mean())
            out["pred_confusion_with_nearest_mean"] = float(pred_1.mean())
            out["pred_reident_upper_bound_mean"] = float((1 - pred_1).mean())
            # the per-record quantity the EMA 0070 threshold (0.09) applies to
            out["pred_reident_upper_bound_max"] = float((1 - pred_1).max())
            out["sigma_mean"] = float(sig.mean())
            out["sigma_over_rk_mean"] = float((sig / np.maximum(ctx.r_k, 1e-12)).mean())
        X_orig = ctx.extra.get("X_orig")
        if X_orig is not None and X_orig is not X_clean:
            _, idx_o = topk(X_prot, X_orig, 1, self.metric)
            out["reident_rate_vs_original_text"] = float((idx_o[:, 0] == np.arange(n)).mean())
            hit_o = (sid[idx_o[:, 0]] == sid).astype(float)
            out["reident_subject_rate_vs_original_text"] = float(hit_o.mean())
            out["reident_subject_rate_vs_original_text_balanced"] = float((np.bincount(inv, weights=hit_o) / cnt).mean())
        out["_reident_per_record"] = success
        return out
