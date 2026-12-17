"""A tiny plugin registry. Every extensible component kind has one.

    @MECHANISMS.register("my_mechanism")
    class MyMechanism(Mechanism): ...

    mech = MECHANISMS.build({"name": "my_mechanism", "sigma": 0.1})
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, Callable[..., Any]] = {}

    def register(self, name: str):
        def deco(obj):
            if name in self._items:
                raise KeyError(f"{self.kind} '{name}' is already registered")
            self._items[name] = obj
            obj.registry_name = name
            return obj
        return deco

    def get(self, name: str):
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"unknown {self.kind} '{name}'. Available: {sorted(self._items)}") from None

    def names(self) -> Iterable[str]:
        return sorted(self._items)

    def build(self, spec: dict[str, Any] | str, **extra):
        """Instantiate from {"name": ..., **kwargs} (or a bare name)."""
        if isinstance(spec, str):
            spec = {"name": spec}
        spec = dict(spec)
        name = spec.pop("name")
        return self.get(name)(**spec, **extra)


DATASETS = Registry("dataset")
DETECTORS = Registry("phi detector")
EMBEDDERS = Registry("embedder")
MECHANISMS = Registry("mechanism")
ATTACKS = Registry("attack")
METRICS = Registry("metric")
