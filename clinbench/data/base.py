"""The data model shared by every plugin.

A Corpus is a list of Records. A Record is one clinical document belonging to one
subject (patient). PHI spans, when known, are character offsets into `text`.
Multi-admission subjects are what make longitudinal linkability measurable, so
`subject_id` is first-class and `meta` carries anything a dataset wants to expose
(admission index, rare-condition flag, note type, ...).
"""
from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PHISpan:
    start: int
    end: int
    label: str
    text: str

    def shifted(self, delta: int) -> PHISpan:
        return PHISpan(self.start + delta, self.end + delta, self.label, self.text)


@dataclass
class Record:
    rid: str
    subject_id: str
    text: str
    phi: list[PHISpan] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @staticmethod
    def from_json(d: dict[str, Any]) -> Record:
        return Record(rid=d["rid"], subject_id=d["subject_id"], text=d["text"],
                      phi=[PHISpan(**s) for s in d.get("phi", [])], meta=d.get("meta", {}))


@dataclass
class Corpus:
    name: str
    records: list[Record]

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[Record]:
        return iter(self.records)

    def __getitem__(self, i: int) -> Record:
        return self.records[i]

    @property
    def texts(self) -> list[str]:
        return [r.text for r in self.records]

    @property
    def subject_ids(self) -> list[str]:
        return [r.subject_id for r in self.records]

    def subjects(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for i, r in enumerate(self.records):
            out.setdefault(r.subject_id, []).append(i)
        return out

    def subset(self, n: int | None = None, seed: int = 0, by_subject: bool = True) -> Corpus:
        """Take at most n records. With by_subject, whole subjects are kept together,
        which keeps multi-admission structure intact."""
        if n is None or n >= len(self.records):
            return self
        rng = random.Random(seed)
        if not by_subject:
            idx = sorted(rng.sample(range(len(self.records)), n))
            return Corpus(self.name, [self.records[i] for i in idx])
        subs = list(self.subjects().items())
        rng.shuffle(subs)
        keep: list[int] = []
        for _, idxs in subs:
            if len(keep) + len(idxs) > n:
                continue
            keep.extend(idxs)
            if len(keep) >= n:
                break
        keep.sort()
        return Corpus(self.name, [self.records[i] for i in keep])

    def chunked(self, words: int = 40, min_words: int = 8) -> Corpus:
        """Split every record into consecutive chunks of `words` words, the unit a RAG
        index actually holds. PHI spans are re-mapped to chunk offsets
        a span that
        straddles a boundary is clipped to the part inside the chunk. Chunks keep the
        subject id and inherit meta (plus chunk index), so linkage attacks and the
        harmful/harmless PHI split keep working at chunk level."""
        import re as _re
        out: list[Record] = []
        for r in self.records:
            toks = list(_re.finditer(r"\S+", r.text))
            for ci, start in enumerate(range(0, len(toks), words)):
                group = toks[start:start + words]
                if len(group) < min_words and ci > 0:
                    break
                a, b = group[0].start(), group[-1].end()
                text = r.text[a:b]
                spans = []
                for sp in r.phi:
                    lo, hi = max(sp.start, a), min(sp.end, b)
                    if hi - lo >= max(3, (sp.end - sp.start) // 2):
                        spans.append(PHISpan(lo - a, hi - a, sp.label, r.text[lo:hi]))
                meta = dict(r.meta)
                meta["chunk"] = ci
                meta["parent_rid"] = r.rid
                if "original_phi" in meta:
                    meta["original_phi"] = [t for t in meta["original_phi"] if t in text]
                if "phi_mapping" in meta:
                    meta["phi_mapping"] = {k: v for k, v in meta["phi_mapping"].items() if v in text}
                out.append(Record(rid=f"{r.rid}#c{ci}", subject_id=r.subject_id, text=text, phi=spans, meta=meta))
        return Corpus(self.name + f"_w{words}", out)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r.to_json()) + "\n")

    @staticmethod
    def load(path: str | Path, name: str | None = None) -> Corpus:
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            recs = [Record.from_json(json.loads(line)) for line in f if line.strip()]
        return Corpus(name or path.stem, recs)

    def summary(self) -> dict[str, Any]:
        subs = self.subjects()
        per = [len(v) for v in subs.values()]
        words = [len(r.text.split()) for r in self.records]
        return {
            "name": self.name, "n_records": len(self.records), "n_subjects": len(subs),
            "records_per_subject_mean": sum(per) / max(1, len(per)),
            "multi_admission_subjects": sum(1 for p in per if p > 1),
            "words_per_record_mean": sum(words) / max(1, len(words)),
            "n_phi_spans": sum(len(r.phi) for r in self.records),
        }


class Dataset(ABC):
    """A dataset plugin produces a Corpus, downloading into cache_dir if needed."""

    def __init__(self, cache_dir: str | Path = "data_cache", **kwargs):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.kwargs = kwargs

    @abstractmethod
    def load(self) -> Corpus: ...

    def download(self) -> None:
        """Fetch everything needed so that `load` works offline. Default: load once."""
        self.load()
