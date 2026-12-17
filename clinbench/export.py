"""Aggregate-only export of a results.json, for runs on restricted data (MIMIC).

An ALLOW-list, not a deny-list: only numbers and a fixed set of categorical fields leave.
Dropped: all `extras` (per-record arrays, generated answers, inversions, audit logs), the
log, record ids, free strings and the data path. A number is kept only if it is a scalar,
so a new per-record output cannot leak by accident. The result is re-scanned for strings
outside the allow-list and the export refuses to write if any is found.
"""
from __future__ import annotations

import json
from pathlib import Path

ALLOWED_STR = {"text_mode", "mechanism", "name"}
ALLOWED_SUFFIX = (".retrieval", ".llm")
SAFE_CORPUS = ("n_records", "n_subjects", "records_per_subject_mean", "words_per_record_mean")


def _clean_row(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if isinstance(v, bool) or isinstance(v, (int, float)):
            out[k] = v
        elif isinstance(v, str) and (k in ALLOWED_STR or k.endswith(ALLOWED_SUFFIX)) and len(v) <= 64:
            out[k] = v
    return out


def scrub(r: dict) -> dict:
    return {"name": r.get("name"), "exported": "aggregate-only",
            "corpus": {k: r["corpus"][k] for k in SAFE_CORPUS if k in r.get("corpus", {})},
            "rows": [_clean_row(x) for x in r["rows"]]}


def _check(r: dict) -> None:
    for row in r["rows"]:
        for k, v in row.items():
            if isinstance(v, str) and not (k in ALLOWED_STR or k.endswith(ALLOWED_SUFFIX)):
                raise ValueError(f"unexpected string field {k}")
            if not isinstance(v, (str, int, float, bool)) and v is not None:
                raise ValueError(f"non-scalar field {k}")


def export_safe(path: str | Path, out: str | Path | None = None) -> Path:
    p = Path(path)
    r = scrub(json.loads(p.read_text(encoding="utf-8")))
    _check(r)
    dst = Path(out) if out else p.with_name("results_safe.json")
    dst.write_text(json.dumps(r, indent=1), encoding="utf-8")
    return dst
