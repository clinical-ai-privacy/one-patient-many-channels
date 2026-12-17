"""Built-in vector mechanisms.

    identity               no protection (Baseline)
    gaussian_static        fixed sigma, or sigma from (eps, delta, sensitivity) -- "Static DP"
    gaussian_subject       patient-level (eps, delta) with clipped vectors; the only one with a cap
    isolation_calibrated   sigma = r_k / (2 Q^-1(delta)), isotropic or in the
                           m-dimensional neighbour subspace
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..registry import MECHANISMS
from .base import Mechanism


def _gaussian(n, d, sigma, rngs):
    out = np.empty((n, d), dtype=np.float32)
    for i in range(n):
        out[i] = rngs[i].normal(size=d) * sigma[i]
    return out


@MECHANISMS.register("identity")
class Identity(Mechanism):
    def _apply(self, X, ctx):
        self.sigma = np.zeros(X.shape[0], dtype=np.float32)
        return X.copy()


@MECHANISMS.register("gaussian_static")
class GaussianStatic(Mechanism):
    def __init__(self, sigma: float | None = None, sigma_rel: float | None = None, eps: float | None = None,
                 delta: float = 1e-5, sensitivity: float | None = None, **kw):
        super().__init__(**kw)
        self.sigma_value, self.sigma_rel, self.eps, self.delta, self.sensitivity = sigma, sigma_rel, eps, delta, sensitivity

    def _apply(self, X, ctx):
        n, d = X.shape
        if self.sigma_rel is not None:
            # noise level as a fraction of the median k-th neighbour distance: the same
            # setting means the same thing across embedding models and corpora
            s = float(self.sigma_rel) * float(np.median(ctx.r_k))
        elif self.sigma_value is None:
            # Gaussian mechanism, Dwork & Roth Thm 3.22: sigma >= sens * sqrt(2 ln(1.25/delta)) / eps
            sens = self.sensitivity if self.sensitivity is not None else float(np.median(ctx.r_k))
            s = sens * np.sqrt(2 * np.log(1.25 / self.delta)) / self.eps
        else:
            s = float(self.sigma_value)
        self.sigma = np.full(n, s, dtype=np.float32)
        return X + _gaussian(n, d, self.sigma, self.rng(n))


@MECHANISMS.register("gaussian_subject")
class GaussianSubject(Mechanism):
    """Patient-level Gaussian noise with a provable loss: every vector is clipped to norm C
    and a subject owns at most c_max chunks. All N subjects are present, so telling two of
    them apart means swapping two blocks: sensitivity sqrt(2) * 2 C sqrt(c_max). Sigma is set so that the privacy loss exceeds eps (nats) with
    probability at most delta for any pair of subjects (see ledger.risk). Clipping at the
    corpus's median norm stands in for a norm fixed in advance."""

    def __init__(self, eps: float = 1.0, delta: float = 1e-6, clip: float | None = None, **kw):
        super().__init__(**kw)
        self.eps, self.delta, self.clip = eps, delta, clip

    def _apply(self, X, ctx):
        from ..ledger.risk import calibrate_sigma
        sid = ctx.extra.get("subject_ids")
        if sid is None:
            raise ValueError("gaussian_subject needs ctx.extra['subject_ids']")
        c_max = int(np.unique(np.asarray(sid), return_counts=True)[1].max())
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        C = float(self.clip if self.clip is not None else np.median(norms))
        Xc = X * np.minimum(1.0, C / np.maximum(norms, 1e-12))
        self.sensitivity = np.sqrt(2.0) * 2.0 * C * np.sqrt(c_max)
        s = calibrate_sigma(self.eps, self.delta, self.sensitivity)
        n, d = X.shape
        self.sigma = np.full(n, s, dtype=np.float32)
        return Xc + _gaussian(n, d, self.sigma, self.rng(n))


@MECHANISMS.register("isolation_calibrated")
class IsolationCalibrated(Mechanism):
    """sigma_i = r_k(i) / (2 Q^{-1}(delta)) so that the nearest-neighbour decoder confuses
    record i with its k-th neighbour with probability >= delta (exact).
    With subspace_m set, noise is confined to span{x_j - x_i : j in m nearest}, which
    leaves that confusion unchanged and divides the displacement by d/m."""

    def __init__(self, delta: float = 0.10, subspace_m: int | None = None, k_target: int | None = None, **kw):
        super().__init__(**kw)
        self.delta, self.subspace_m, self.k_target = delta, subspace_m, k_target

    def _apply(self, X, ctx):
        n, d = X.shape
        kt = self.k_target or ctx.k
        r = ctx.D[:, min(kt, ctx.k) - 1]
        self.sigma = (r / (2.0 * norm.isf(self.delta))).astype(np.float32)
        rngs = self.rng(n)
        if not self.subspace_m:
            return X + _gaussian(n, d, self.sigma, rngs)
        m = min(self.subspace_m, ctx.k)
        Xp = X.copy()
        for i in range(n):
            V = X[ctx.nbrs[i, :m]] - X[i]                # (m, d) neighbour directions
            Q, _ = np.linalg.qr(V.T)                  # (d, m) orthonormal basis
            z = rngs[i].normal(size=Q.shape[1]) * self.sigma[i]
            Xp[i] = X[i] + Q @ z
        return Xp
