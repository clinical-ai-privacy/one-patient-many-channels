"""The per-patient risk ledger.

Maximal leakage bounds an AVERAGE over patients: a channel that exposes one patient of N
costs one bit. The ledger instead tracks, for each patient x and each adversary view, the
posterior probability of x after everything that view saw:

    C(x)   the anonymity set: patients sharing x's cell in every deterministic channel
           (bucket, k^m class); the meet of partitions, computed, not added up
    eps(x) the privacy loss of randomized channels, added up
    d(x)   the probability of a failure, added up: (|C|-1) tails of the loss, leaks

Theorem. Under a uniform prior on the N candidates, with probability at least 1 - d(x) over
what the view observes when the true patient is x,

    P(x | observation) <= rho(x) = min(1, exp(eps(x)) / |C(x)|).

Partitions and the candidate set are fixed before any randomized output, the noise of each
channel is independent given x, and a release opens for everyone or no one: a per-patient
refusal would itself single out the refused patient. The rule applies to every patient not
yet exposed. An opening of a token is authorized by the custodians and recorded here, not
decided by the rule: it sets C(x) = {x}, removes x from the others' sets, since nobody stays
hidden among the exposed, and takes x out of the rule, since the views that learned of the
opening already know who x is. A channel without a bound (clear vectors, text content,
data-dependent noise) makes the entry unbounded, and unknown risk is never admitted.
In bits: log2(N rho) against the budget log2(N tau), which is the same comparison.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field

from scipy.optimize import brentq
from scipy.stats import norm


def gaussian_loss_tail(eps: float, sensitivity: float, sigma: float) -> float:
    """P[privacy loss > eps] for two Gaussians at distance `sensitivity`; the loss is
    N(s^2 / 2 sigma^2, s^2 / sigma^2) under the true one."""
    return float(norm.sf(eps * sigma / sensitivity - sensitivity / (2 * sigma)))


def calibrate_sigma(eps: float, delta: float, sensitivity: float) -> float:
    """Smallest sigma with P[privacy loss > eps] <= delta."""
    def f(log_sigma):
        return gaussian_loss_tail(eps, sensitivity, math.exp(log_sigma)) - delta

    lo, hi = math.log(sensitivity) - 20, math.log(sensitivity) + 20
    return math.exp(brentq(f, lo, hi))


@dataclass
class Event:
    channel: str
    view: str
    kind: str                         # partition | loss | leak | expose | unbounded
    cells: Mapping[str, Hashable] | None = None
    eps: float = 0.0
    delta: float = 0.0
    subjects: set[str] | None = None  # None: everyone
    condition: str = ""


@dataclass
class RiskLedger:
    subjects: list[str]
    tau: float = 0.09
    delta_max: float = 1e-3
    events: list[Event] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.subjects)

    @property
    def budget_bits(self) -> float:
        return math.log2(self.n * self.tau)

    def partition(self, channel: str, view: str, cells: Mapping[str, Hashable], condition: str = "") -> None:
        self.events.append(Event(channel, view, "partition", cells=cells, condition=condition))

    def loss(self, channel: str, view: str, eps: float, delta: float) -> None:
        self.events.append(Event(channel, view, "loss", eps=eps, delta=delta))

    def leak(self, channel: str, view: str, p: float, subjects: Iterable[str] | None = None) -> None:
        self.events.append(Event(channel, view, "leak", delta=p, subjects=set(subjects) if subjects is not None else None))

    def expose(self, channel: str, view: str, subjects: Iterable[str]) -> None:
        """An authorized, logged opening of a token (procedure Open of the paper). A channel
        that singles a patient out is a partition or a leak, never an exposure."""
        self.events.append(Event(channel, view, "expose", subjects=set(subjects)))

    def unbounded(self, channel: str, view: str, condition: str = "") -> None:
        self.events.append(Event(channel, view, "unbounded", condition=condition))

    def _events(self, views: Iterable[str] | None) -> list[Event]:
        views = None if views is None else set(views)
        return [e for e in self.events if views is None or e.view in views]

    def account(self, views: Iterable[str] | None = None) -> dict[str, dict]:
        """Per-patient bound for the union of `views` (several views = collusion)."""
        ev = self._events(views)
        unbounded = [e.channel for e in ev if e.kind == "unbounded"]
        eps = sum(e.eps for e in ev if e.kind == "loss")
        groups: dict[tuple, list[str]] = defaultdict(list)
        parts = [e.cells for e in ev if e.kind == "partition"]
        for s in self.subjects:
            groups[tuple(p.get(s, ("unique", s)) for p in parts)].append(s)
        out = {}
        opened = set().union(*[e.subjects for e in ev if e.kind == "expose"]) if any(e.kind == "expose" for e in ev) else set()
        for members in groups.values():
            hidden = [s for s in members if s not in opened]
            for s in members:
                exposed = s in opened
                size = 1 if exposed else len(hidden)
                d = sum(e.delta * (max(0, size - 1) if e.kind == "loss" else 1) for e in ev
                        if e.kind in ("loss", "leak") and (e.subjects is None or s in e.subjects))
                rho = None if unbounded else min(1.0, math.exp(eps) / size)
                out[s] = {"anonymity_set": size, "eps": eps, "delta": min(1.0, d), "rho": rho, "exposed": exposed,
                          "admitted": rho is not None and rho <= self.tau + 1e-12 and d <= self.delta_max}
        return out

    def admit(self, views: Iterable[str] | None = None) -> bool:
        """The refusal rule: admit only if no channel is unbounded and every patient not yet
        exposed has rho <= tau and delta <= delta_max."""
        if any(e.kind == "unbounded" for e in self._events(views)):
            return False
        return all(v["admitted"] for v in self.account(views).values() if not v["exposed"])

    def summary(self, views: Iterable[str] | None = None) -> dict:
        """The quantities of the rule, over the patients not yet exposed."""
        acc = list(self.account(views).values())
        hidden = [v for v in acc if not v["exposed"]]
        bounded = all(v["rho"] is not None for v in acc)
        max_rho = max((v["rho"] for v in hidden), default=None) if bounded else None
        return {"views": sorted(set(views)) if views is not None else "all",
                "unbounded": not bounded,
                "exposed": len(acc) - len(hidden),
                "max_rho": max_rho,
                "max_bits": math.log2(self.n * max_rho) if max_rho is not None else None,
                "share_admitted": sum(v["admitted"] for v in hidden) / len(hidden) if hidden else None,
                "min_anonymity_set": min((v["anonymity_set"] for v in hidden), default=None),
                "max_delta": max((v["delta"] for v in hidden), default=None)}
