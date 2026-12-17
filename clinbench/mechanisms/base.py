from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..index.knn import knn


@dataclass
class Context:
    """Everything a mechanism may want about the clean index: neighbour distances and
    indices (ascending, self excluded) and the metric used."""
    X: np.ndarray
    k: int
    metric: str = "l2"
    D: np.ndarray = field(default=None)
    nbrs: np.ndarray = field(default=None)
    extra: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def build(X: np.ndarray, k: int = 20, metric: str = "l2") -> Context:
        D, nbrs = knn(X, k, metric)
        return Context(X=X, k=k, metric=metric, D=D, nbrs=nbrs)

    @property
    def r_k(self) -> np.ndarray:
        return self.D[:, -1]

    @property
    def r_1(self) -> np.ndarray:
        return self.D[:, 0]


class Mechanism(ABC):
    """A vector mechanism maps the clean matrix X to a protected X'. It may expose
    `sigma` (per-record noise level) after `apply`, which lets attacks compare measured
    confusion with the exact prediction Q(r / 2 sigma)."""
    name = "mechanism"
    sigma: np.ndarray | None = None

    def __init__(self, seed: int = 0, deterministic: bool = True, renormalize: bool = False, **kw):
        self.seed, self.deterministic, self.renormalize = seed, deterministic, renormalize

    def rng(self, n: int):
        """Per-record deterministic noise: the same record always
        receives the same noise, so repeated queries cannot average it away."""
        if self.deterministic:
            return [np.random.default_rng([self.seed, i]) for i in range(n)]
        g = np.random.default_rng(self.seed)
        return [g] * n

    @abstractmethod
    def _apply(self, X: np.ndarray, ctx: Context) -> np.ndarray: ...

    def apply(self, X: np.ndarray, ctx: Context) -> np.ndarray:
        Xp = self._apply(np.asarray(X, dtype=np.float32), ctx).astype(np.float32)
        if self.renormalize:
            Xp = Xp / (np.linalg.norm(Xp, axis=1, keepdims=True) + 1e-12)
        return Xp

    def describe(self) -> dict[str, Any]:
        return {k: v for k, v in vars(self).items() if not k.startswith("_") and k != "sigma"
                and isinstance(v, (int, float, str, bool, type(None), list, tuple))}
