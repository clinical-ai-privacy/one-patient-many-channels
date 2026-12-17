"""Exact nearest-neighbour search.

FAISS (flat index) on Linux
a blocked NumPy implementation on macOS by default,
because faiss-cpu and torch each ship their own OpenMP runtime on macOS and loading
both aborts the process ("OMP: Error #15"). Force FAISS anywhere with
CLINBENCH_FAISS=1. Corpora here are at most a few hundred thousand vectors, so exact
search is right: no approximate-index recall loss contaminates the privacy numbers.
"""
from __future__ import annotations

import os
import platform

import numpy as np

_USE_FAISS = os.environ.get("CLINBENCH_FAISS", "1" if platform.system() == "Linux" else "0") == "1"


def _prep(X: np.ndarray, metric: str) -> np.ndarray:
    X = np.ascontiguousarray(X, dtype=np.float32)
    if metric == "cosine":
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return X


def _refine_l2(Qp: np.ndarray, Dp: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Exact Euclidean distances of the selected candidates, computed from direct
    differences in float64. The expansion ||q||^2 + ||d||^2 - 2 q.d loses distances of
    order 1 once norms reach ~1e3 in float32 (catastrophic cancellation), so the
    candidate set is found with the expansion and the distances are then recomputed."""
    Q64 = Qp.astype(np.float64)
    out = np.empty(idx.shape, dtype=np.float64)
    for j in range(idx.shape[1]):
        out[:, j] = np.sqrt(((Q64 - Dp[idx[:, j]].astype(np.float64)) ** 2).sum(1))
    o = np.argsort(out, axis=1)
    return np.take_along_axis(out, o, 1).astype(np.float32), np.take_along_axis(idx, o, 1)


def _numpy_topk(Qp: np.ndarray, Dp: np.ndarray, k: int, metric: str, block: int = 2048):
    n = Qp.shape[0]
    out_d = np.empty((n, k), dtype=np.float32)
    out_i = np.empty((n, k), dtype=np.int64)
    D64 = Dp.astype(np.float64)
    d2_db = (D64 ** 2).sum(1)
    # a few extra candidates absorb any residual ordering error of the expansion
    kc = min(k + 8, Dp.shape[0])
    for s in range(0, n, block):
        q = Qp[s:s + block].astype(np.float64)
        if metric == "cosine":
            S = q @ D64.T
            i = np.argpartition(-S, kc - 1, axis=1)[:, :kc]
            v = np.take_along_axis(S, i, 1)
            o = np.argsort(-v, axis=1)[:, :k]
            out_i[s:s + block] = np.take_along_axis(i, o, 1)
            out_d[s:s + block] = 1.0 - np.take_along_axis(v, o, 1)
        else:
            d2 = (q ** 2).sum(1)[:, None] + d2_db[None, :] - 2 * q @ D64.T
            i = np.argpartition(d2, kc - 1, axis=1)[:, :kc]
            d_ref, i_ref = _refine_l2(Qp[s:s + block], Dp, i)
            out_i[s:s + block] = i_ref[:, :k]
            out_d[s:s + block] = d_ref[:, :k]
    return out_d, out_i


def topk(Q: np.ndarray, D: np.ndarray, k: int, metric: str = "l2") -> tuple[np.ndarray, np.ndarray]:
    """(dist, idx) of the k nearest database rows per query row, ascending.
    cosine: dist = 1 - cos.  l2: Euclidean distance (not squared)."""
    Qp, Dp = _prep(Q, metric), _prep(D, metric)
    k = min(k, Dp.shape[0])
    if _USE_FAISS:
        try:
            import faiss
            if metric == "cosine":
                index = faiss.IndexFlatIP(Dp.shape[1])
                index.add(Dp)
                s, i = index.search(Qp, k)
                return (1.0 - s).astype(np.float32), i.astype(np.int64)
            index = faiss.IndexFlatL2(Dp.shape[1])
            index.add(Dp)
            _, i = index.search(Qp, min(k + 8, Dp.shape[0]))
            d_ref, i_ref = _refine_l2(Qp, Dp, i.astype(np.int64))
            return d_ref[:, :k], i_ref[:, :k]
        except ImportError:
            pass
    return _numpy_topk(Qp, Dp, k, metric)


def knn(X: np.ndarray, k: int, metric: str = "l2") -> tuple[np.ndarray, np.ndarray]:
    """k nearest neighbours of each row within X, excluding itself."""
    d, i = topk(X, X, k + 1, metric)
    out_d = np.empty((X.shape[0], k), dtype=np.float32)
    out_i = np.empty((X.shape[0], k), dtype=np.int64)
    for r in range(X.shape[0]):
        mask = i[r] != r
        out_d[r] = d[r][mask][:k]
        out_i[r] = i[r][mask][:k]
    return out_d, out_i
