"""An append-only hash chain of every opening, equality test and erasure.

The chain is public, so anyone can verify it, and entries are never changed: a result is a
new entry. A chain alone stops nobody who can recompute it, so `head()` gives a commitment to
publish outside the log's administration. `verify_chain(anchor)` then detects truncation and
any rewrite of anchored history; entries after the last anchor remain exposed to the writer.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AuditLog:
    entries: list[dict[str, Any]] = field(default_factory=list)

    @staticmethod
    def _digest(e: dict[str, Any]) -> str:
        body = {k: v for k, v in e.items() if k != "hash"}
        return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    def append(self, kind: str, requester: str, purpose: str, **fields: Any) -> dict[str, Any]:
        e = {"seq": len(self.entries), "prev": self.entries[-1]["hash"] if self.entries else "0" * 64,
             "ts": time.time(), "kind": kind, "requester": requester, "purpose": purpose, **fields}
        e["hash"] = self._digest(e)
        self.entries.append(e)
        return e

    def head(self) -> tuple[int, str]:
        """(length, last link): the commitment to publish externally."""
        return len(self.entries), self.entries[-1]["hash"] if self.entries else "0" * 64

    def verify_chain(self, anchor: tuple[int, str] | None = None) -> bool:
        if anchor is not None:
            n, h = anchor
            if len(self.entries) < n or (n > 0 and self.entries[n - 1]["hash"] != h):
                return False
        prev = "0" * 64
        for i, e in enumerate(self.entries):
            if e["seq"] != i or e["prev"] != prev or e["hash"] != self._digest(e):
                return False
            prev = e["hash"]
        return True

    def outputs(self, kind: str) -> list[Any]:
        return [e.get("output") for e in self.entries if e["kind"] == kind]

    def count(self, kind: str | None = None, **where: Any) -> int:
        return sum(1 for e in self.entries if (kind is None or e["kind"] == kind)
                   and all(e.get(k) == v for k, v in where.items()))

    def to_json(self) -> list[dict[str, Any]]:
        return list(self.entries)
