import numpy as np
import pytest
from scipy.stats import norm, spearmanr

from clinbench.attacks.nn_reident import NNReident
from clinbench.mechanisms.base import Context
from clinbench.registry import MECHANISMS


def test_r_k_scales_with_the_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 16)).astype(np.float32)
    a, b = Context.build(X, 20), Context.build(5.0 * X, 20)
    assert np.allclose(np.median(b.r_k), 5 * np.median(a.r_k), rtol=1e-3)


def _isolated_pairs(n_pairs=600, d=32, r=1.0, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_pairs, d)) * 200.0
    direc = rng.normal(size=(n_pairs, d))
    direc /= np.linalg.norm(direc, axis=1, keepdims=True)
    X = np.vstack([centres, centres + r * direc]).astype(np.float32)
    return X


@pytest.mark.parametrize("delta", [0.25, 0.10])
def test_isolation_calibrated_hits_target_confusion(delta):
    X = _isolated_pairs()
    ctx = Context.build(X, k=5)
    mech = MECHANISMS.build({"name": "isolation_calibrated", "delta": delta, "k_target": 1}, seed=0)
    Xp = mech.apply(X, ctx)
    assert np.allclose(mech.sigma, 1.0 / (2 * norm.isf(delta)), rtol=1e-3)
    nn = np.argmin(((Xp[:, None, :] - X[None, :, :]) ** 2).sum(-1), axis=1)
    confused = (nn != np.arange(X.shape[0])).mean()
    assert abs(confused - delta) < 0.04, (confused, delta)


def test_subspace_same_confusion_less_displacement():
    X = _isolated_pairs(d=64)
    ctx = Context.build(X, k=5)
    iso = MECHANISMS.build({"name": "isolation_calibrated", "delta": 0.2, "k_target": 1}, seed=0)
    sub = MECHANISMS.build({"name": "isolation_calibrated", "delta": 0.2, "k_target": 1, "subspace_m": 4}, seed=0)
    Xi, Xs = iso.apply(X, ctx), sub.apply(X, ctx)
    di = ((Xi - X) ** 2).sum(1).mean()
    ds = ((Xs - X) ** 2).sum(1).mean()
    assert ds < di / 8, (di, ds)                        # 64/4 = 16x predicted
    for Xp in (Xi, Xs):
        nn = np.argmin(((Xp[:, None, :] - X[None, :, :]) ** 2).sum(-1), axis=1)
        assert abs((nn != np.arange(X.shape[0])).mean() - 0.2) < 0.05


def test_isolation_calibrated_follows_r_k(hash_X):
    ctx = Context.build(hash_X, k=20)
    iso = MECHANISMS.build({"name": "isolation_calibrated", "delta": 0.1}, seed=0)
    iso.apply(hash_X, ctx)
    assert spearmanr(iso.sigma, ctx.r_k).statistic > 0.99     # by construction


def test_deterministic_noise_and_renormalize(hash_X):
    ctx = Context.build(hash_X, k=10)
    a = MECHANISMS.build({"name": "gaussian_static", "sigma": 0.05}, seed=3).apply(hash_X, ctx)
    b = MECHANISMS.build({"name": "gaussian_static", "sigma": 0.05}, seed=3).apply(hash_X, ctx)
    c = MECHANISMS.build({"name": "gaussian_static", "sigma": 0.05}, seed=4).apply(hash_X, ctx)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    r = MECHANISMS.build({"name": "gaussian_static", "sigma": 0.05, "renormalize": True}, seed=3).apply(hash_X, ctx)
    assert np.allclose(np.linalg.norm(r, axis=1), 1.0, atol=1e-5)


def test_nn_reident_prediction_matches(hash_X, corpus):
    ctx = Context.build(hash_X, k=20)
    mech = MECHANISMS.build({"name": "gaussian_static", "sigma": 0.02}, seed=0)
    Xp = mech.apply(hash_X, ctx)
    out = NNReident().run(hash_X, Xp, corpus, ctx, mech=mech)
    assert 0 <= out["reident_rate"] <= 1 and "pred_reident_upper_bound_mean" in out
    assert out["reident_rate"] <= out["pred_reident_upper_bound_mean"] + 0.1
