from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Attack(ABC):
    """An attack receives the clean and protected matrices, the corpus, the index
    context, the mechanism (for predictions) and optionally an embed function for
    generating query vectors. It returns a flat dict of numbers (plus optional arrays
    under keys starting with '_' that are saved but not tabulated)."""
    name = "attack"

    @abstractmethod
    def run(self, X_clean: np.ndarray, X_prot: np.ndarray, corpus, ctx, mech=None,
            embed_fn=None, rng: np.random.Generator | None = None) -> dict[str, Any]: ...


def strata_masks(corpus, fields=("rare",)) -> dict[str, np.ndarray]:
    out = {}
    for f in fields:
        flags = np.array([bool(r.meta.get(f, False)) for r in corpus.records])
        if flags.any() and (~flags).any():
            out[f] = flags
    return out
