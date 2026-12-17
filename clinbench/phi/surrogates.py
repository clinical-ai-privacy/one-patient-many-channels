"""Keyed, consistent surrogate generation (the LAM of MCP-HAF), plus
`pseudonymize` and `redact`.

Consistency: the same (subject, label, original text) under the same key always maps
to the same surrogate, so a patient keeps one fake name across admissions and one date
offset, which preserves intervals. Under a different key every surrogate changes,
which is what makes the surrogate choice usable as a per-release watermark.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import random
import re

from ..data.base import PHISpan, Record
from ..data.synthetic import CITIES, FIRST_F, FIRST_M, HOSPITALS, LAST, STREETS
from .detectors import Detector

_DATE_FORMATS = ["%m/%d/%Y", "%Y-%m-%d", "%B %d, %Y", "%d %B %Y", "%m/%d/%y", "%d/%m/%Y", "%b %d, %Y"]


def _parse_date(s: str) -> tuple[dt.date, str] | None:
    s2 = s.strip()
    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(s2, fmt).date(), fmt
        except ValueError:
            continue
    return None


def _fmt(d: dt.date, fmt: str, original: str) -> str:
    out = d.strftime(fmt)
    # keep the original's zero-padding convention for day
    if fmt in ("%B %d, %Y", "%d %B %Y", "%b %d, %Y") and not re.search(r"\b0\d\b", original):
        out = re.sub(r"\b0(\d)\b", r"\1", out)
    return out


class SurrogateGenerator:
    def __init__(self, key: str = "clinbench-default-key", date_shift_days: tuple[int, int] = (-365, 365),
                 release: str = "r0", exclude: set[str] | None = None, disjoint: bool = True):
        self.key = key.encode()
        self.shift_range = date_shift_days
        self.release = release
        # strings that may NOT be produced as surrogates: the corpus's own identifiers (and
        # their tokens), so that one subject's surrogate never equals another subject's
        # original and "original identifier recovered" means what it says
        self.exclude: set[str] = set(exclude or ()) if disjoint else set()
        self._cache: dict[tuple[str, str, str], str] = {}

    def _pool(self, pool):
        kept = [x for x in pool if (x if isinstance(x, str) else x[0]) not in self.exclude]
        return kept if len(kept) >= 2 else list(pool)

    def _rng(self, *parts: str) -> random.Random:
        msg = ("\x1f".join([self.release, *parts])).encode()
        seed = int.from_bytes(hmac.new(self.key, msg, hashlib.sha256).digest()[:8], "big")
        return random.Random(seed)

    def subject_offset(self, subject_id: str) -> int:
        r = self._rng(subject_id, "__offset__")
        lo, hi = self.shift_range
        off = r.randint(lo, hi)
        return off if off != 0 else 17

    def surrogate(self, text: str, label: str, subject_id: str) -> str:
        k = (subject_id, label, text)
        if k in self._cache:
            return self._cache[k]
        out = text
        for salt in range(16):                     # never return the original string
            r = self._rng(subject_id, label, text, str(salt))
            out = self._make(text, label, subject_id, r, salt)
            if out != text or label.upper() == "AGE":
                break
        self._cache[k] = out
        return out

    def _make(self, text: str, label: str, subject_id: str, r: random.Random, salt: int = 0) -> str:
        lab = label.upper()
        if lab in ("PATIENT", "DOCTOR", "STAFF", "PERSON"):
            toks = text.split()
            first_orig = toks[0] if toks else ""
            # same-gender when the first name is known; otherwise keyed random
            if first_orig in FIRST_M:
                pool = FIRST_M
            elif first_orig in FIRST_F:
                pool = FIRST_F
            else:
                pool = FIRST_M + FIRST_F
            pool = self._pool(pool)
            # one consistent name per (subject, label) regardless of how the name was written
            rr = self._rng(subject_id, lab, "__name__", str(salt))
            first, last = rr.choice(pool), rr.choice(self._pool(LAST))
            if len(toks) == 1:
                return last if first_orig not in FIRST_M + FIRST_F else first
            return f"{first} {last}"
        if lab == "DATE":
            parsed = _parse_date(text)
            if parsed is None:
                return _fmt(dt.date(2000, 1, 1) + dt.timedelta(days=r.randint(0, 9000)), "%m/%d/%Y", text)
            d, fmt = parsed
            d2 = d + dt.timedelta(days=self.subject_offset(subject_id))
            return _fmt(d2, fmt, text)
        if lab in ("PHONE",):
            return re.sub(r"\d", lambda m: str(r.randint(0, 9)), text)
        if lab in ("ID", "MRN", "EMAIL"):
            if "@" in text:
                return f"user{r.randint(100, 999)}@example.org"
            return re.sub(r"\d", lambda m: str(r.randint(0, 9)), text)
        if lab in ("HOSPITAL", "HOSP", "PATORG", "ORGANIZATION"):
            return r.choice([h for h in self._pool(HOSPITALS) if h != text] or HOSPITALS)
        if lab in ("LOCATION", "LOC", "CITY", "ADDRESS"):
            if re.match(r"^\d", text):
                return f"{r.randint(10, 9999)} {r.choice(STREETS)}"
            c, s = r.choice([cs for cs in self._pool(CITIES) if cs[0] not in text] or CITIES)
            return f"{c}, {s}" if "," in text else c
        if lab == "AGE":
            try:
                return "90+" if int(re.sub(r"\D", "", text)) > 89 else text
            except ValueError:
                return text
        return "[" + lab + "]"


def _apply(text: str, spans: list[PHISpan], repl) -> tuple[str, list[PHISpan], dict[str, str]]:
    """Replace spans right-to-left so earlier offsets stay valid; return new text, the
    new spans (in the new text) and the mapping original -> replacement."""
    spans = sorted(spans, key=lambda s: s.start)
    out = text
    mapping: dict[str, str] = {}
    new_spans: list[PHISpan] = []
    delta = 0
    for s in spans:
        r = repl(s)
        mapping[s.text] = r
        a, b = s.start + delta, s.end + delta
        out = out[:a] + r + out[b:]
        new_spans.append(PHISpan(a, a + len(r), s.label, r))
        delta += len(r) - (s.end - s.start)
    return out, new_spans, mapping


def pseudonymize(record: Record, detector: Detector, gen: SurrogateGenerator,
                 spans: list[PHISpan] | None = None) -> Record:
    spans = detector.detect(record.text, record) if spans is None else spans
    text, new_spans, mapping = _apply(record.text, spans, lambda s: gen.surrogate(s.text, s.label, record.subject_id))
    meta = dict(record.meta)
    meta["phi_mapping"] = mapping
    meta["text_mode"] = "pseudonymize"
    meta["original_phi"] = [s.text for s in record.phi] or [s.text for s in spans]
    return Record(record.rid, record.subject_id, text, new_spans, meta)


def redact(record: Record, detector: Detector, token: str = "<ENT>",
           spans: list[PHISpan] | None = None) -> Record:
    spans = detector.detect(record.text, record) if spans is None else spans
    text, new_spans, mapping = _apply(record.text, spans, lambda s: token if token != "[LABEL]" else f"[{s.label}]")
    meta = dict(record.meta)
    meta["phi_mapping"] = mapping
    meta["text_mode"] = "redact"
    meta["original_phi"] = [s.text for s in record.phi] or [s.text for s in spans]
    return Record(record.rid, record.subject_id, text, new_spans, meta)
