"""MIMIC-IV-Note (PhysioNet, CREDENTIALED): discharge summaries with real longitudinal
structure (subject_id / hadm_id). Not downloaded here -- point `path` at a local
`discharge.csv.gz` obtained under the data use agreement. PHI is masked as `___` in
the source; each placeholder is replaced by a keyed synthetic identifier whose type is inferred from
the preceding words, and recorded as a PHI span so that recovered-identifier metrics have
something to recover. Nothing in this loader sends text anywhere.

With `icd_path` pointing at MIMIC-IV `hosp/diagnoses_icd.csv.gz` (a separate credentialed
download), each note's `meta['conditions']` holds the ICD codes of its admission, written
`<version>:<code>` and cut to `icd_chars` characters (0 keeps the full code; 3 gives the
category), so that coded-release attacks with `source: meta` use real codes.
"""
from __future__ import annotations

import csv
import gzip
import re
import sys
from pathlib import Path

from ..registry import DATASETS
from .base import Corpus, Dataset, PHISpan, Record
from .synthetic import CITIES, FIRST_F, FIRST_M, HOSPITALS, LAST, _fmt_date

PLACEHOLDER = re.compile(r"_{3,}")
_TYPE_RULES = [
    (re.compile(r"(date of birth|dob|date|admitted|discharged|born|on)\s*:?\s*$", re.I), "DATE"),
    (re.compile(r"(dr\.?|attending|physician|provider|signed by)\s*:?\s*$", re.I), "DOCTOR"),
    (re.compile(r"(hospital|facility|medical center|clinic)\s*:?\s*$", re.I), "HOSPITAL"),
    (re.compile(r"(unit no|mrn|record number|id)\s*:?\s*$", re.I), "ID"),
    (re.compile(r"(phone|tel|telephone|pager)\s*:?\s*$", re.I), "PHONE"),
    (re.compile(r"(lives in|from|address|street|city|state|location)\s*:?\s*$", re.I), "LOCATION"),
    (re.compile(r"(name|patient|mr\.?|mrs\.?|ms\.?)\s*:?\s*$", re.I), "PATIENT"),
]


@DATASETS.register("mimic4_note")
class MIMIC4Note(Dataset):
    def __init__(self, path: str = "data_cache/mimic4_note/discharge.csv.gz", max_records: int | None = 2000,
                 min_admissions: int = 1, max_chars: int = 8000, min_words: int = 100, seed: int = 0,
                 key: str = "mimic4-surrogates", icd_path: str | None = None, icd_chars: int = 0, **kw):
        super().__init__(**kw)
        self.path, self.max_records, self.min_admissions = Path(path), max_records, min_admissions
        self.icd_path, self.icd_chars = (Path(icd_path) if icd_path else None), int(icd_chars)
        self.max_chars, self.min_words, self.seed, self.key = max_chars, min_words, seed, key

    HELP = ("MIMIC-IV-Note requires PhysioNet credentialing (CITI training + DUA). Download\n"
            "discharge.csv.gz from https://physionet.org/content/mimic-iv-note/ with your account and\n"
            "place it at {path}, or pass dataset.path in the config. The data use agreement forbids\n"
            "sending the text to online services; every model in this benchmark runs locally.")

    def download(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(self.HELP.format(path=self.path))
        if self.icd_path is not None and not self.icd_path.exists():
            raise FileNotFoundError(f"icd_path {self.icd_path} not found: download hosp/diagnoses_icd.csv.gz "
                                    "from https://physionet.org/content/mimiciv/ with your own credentialed account.")

    def _icd(self, hadms: set[str]) -> dict[str, list[str]]:
        """ICD codes per admission, in seq_num order, for the admissions loaded only."""
        opener = gzip.open if str(self.icd_path).endswith(".gz") else open
        rows: dict[str, list] = {}
        with opener(self.icd_path, "rt", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                h = str(row["hadm_id"])
                if h in hadms:
                    code = row["icd_code"].strip()
                    code = code[: self.icd_chars] if self.icd_chars else code
                    seq = int(row.get("seq_num") or 0)
                    rows.setdefault(h, []).append((seq, f"{row.get('icd_version', '')}:{code}"))
        return {h: list(dict.fromkeys(c for _, c in sorted(v))) for h, v in rows.items()}

    def _inject(self, text: str, subject: str, rng) -> tuple[str, list[PHISpan]]:
        """Replace ___ placeholders with keyed synthetic identifiers; return new text + spans."""
        import datetime as dt
        out, spans, pos = [], [], 0
        sex = rng.choice(["M", "F"])
        first = rng.choice(FIRST_M if sex == "M" else FIRST_F)
        last = rng.choice(LAST)
        base_date = dt.date(2015, 1, 1) + dt.timedelta(days=int(rng.integers(0, 365 * 8)))
        for m in PLACEHOLDER.finditer(text):
            out.append(text[pos:m.start()])
            before = text[max(0, m.start() - 40):m.start()]
            label = "PATIENT"
            for rx, lab in _TYPE_RULES:
                if rx.search(before):
                    label = lab
                    break
            if label == "DATE":
                sur = _fmt_date(base_date + dt.timedelta(days=int(rng.integers(0, 400))), 0)
            elif label == "DOCTOR":
                sur = f"{rng.choice(FIRST_M + FIRST_F)} {rng.choice(LAST)}"
            elif label == "HOSPITAL":
                sur = rng.choice(HOSPITALS)
            elif label == "ID":
                sur = str(int(rng.integers(1_000_000, 9_999_999)))
            elif label == "PHONE":
                sur = f"({int(rng.integers(200, 989))}) {int(rng.integers(200, 999))}-{int(rng.integers(1000, 9999))}"
            elif label == "LOCATION":
                c, st = CITIES[int(rng.integers(0, len(CITIES)))]
                sur = f"{c}, {st}"
            else:
                sur = f"{first} {last}"
            start = sum(len(x) for x in out)
            spans.append(PHISpan(start, start + len(sur), label, sur))
            out.append(sur)
            pos = m.end()
        out.append(text[pos:])
        return "".join(out), spans

    def load(self) -> Corpus:
        import numpy as np
        self.download()
        csv.field_size_limit(sys.maxsize)
        rows = []
        opener = gzip.open if str(self.path).endswith(".gz") else open
        with opener(self.path, "rt", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                text = (row.get("text") or "")[: self.max_chars]
                if len(text.split()) < self.min_words:
                    continue
                rows.append((str(row["subject_id"]), str(row.get("hadm_id", "")), str(row.get("note_id", len(rows))),
                             row.get("charttime", ""), text))
        by_subject: dict[str, list] = {}
        for r in rows:
            by_subject.setdefault(r[0], []).append(r)
        subjects = [s for s, rs in by_subject.items() if len({r[1] for r in rs}) >= self.min_admissions]
        rng0 = np.random.default_rng(self.seed)
        rng0.shuffle(subjects)
        recs = []
        for s in subjects:
            rng = np.random.default_rng([self.seed, int(s) if s.isdigit() else hash(s) % (2**31)])
            for (sid, hadm, nid, when, text) in sorted(by_subject[s], key=lambda r: r[3]):
                new_text, spans = self._inject(text, sid, rng)
                recs.append(Record(rid=f"{sid}-{hadm}-{nid}", subject_id=sid, text=new_text, phi=spans,
                                   meta={"hadm_id": hadm, "charttime": when, "placeholders_injected": len(spans)}))
            if self.max_records and len(recs) >= self.max_records:
                break
        if self.icd_path is not None:
            codes = self._icd({r.meta["hadm_id"] for r in recs})
            for r in recs:
                r.meta["conditions"] = codes.get(r.meta["hadm_id"], [])
        return Corpus("mimic4_note", recs)
