"""PHI detectors behind one interface. `detect(text, record=None) -> list[PHISpan]`.

    oracle   ground-truth spans (separates the mechanism from detector quality)
    hf_ner   any HF token-classification model
    default obi/deid_roberta_i2b2
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..data.base import PHISpan, Record
from ..registry import DETECTORS

CANON = {"PATIENT": "PATIENT", "STAFF": "DOCTOR", "DOCTOR": "DOCTOR", "DATE": "DATE", "AGE": "AGE",
         "PHONE": "PHONE", "ID": "ID", "EMAIL": "EMAIL", "LOC": "LOCATION", "LOCATION": "LOCATION",
         "HOSP": "HOSPITAL", "HOSPITAL": "HOSPITAL", "PATORG": "HOSPITAL", "OTHERPHI": "OTHER",
         "PERSON": "PATIENT", "ORGANIZATION": "HOSPITAL", "PHONE NUMBER": "PHONE", "EMAIL ADDRESS": "EMAIL"}


def merge_spans(spans: list[PHISpan]) -> list[PHISpan]:
    """Sort and merge overlapping spans (keep the earlier label on overlap)."""
    out: list[PHISpan] = []
    for s in sorted(spans, key=lambda x: (x.start, -x.end)):
        if out and s.start < out[-1].end:
            if s.end > out[-1].end:
                last = out[-1]
                out[-1] = PHISpan(last.start, s.end, last.label, last.text + s.text[last.end - s.start:])
            continue
        out.append(s)
    return out


class Detector(ABC):
    name = "detector"

    @abstractmethod
    def detect(self, text: str, record: Record | None = None) -> list[PHISpan]: ...

    def detect_batch(self, records: list[Record]) -> list[list[PHISpan]]:
        return [self.detect(r.text, r) for r in records]


@DETECTORS.register("oracle")
class OracleDetector(Detector):
    def detect(self, text, record=None):
        if record is None:
            raise ValueError("oracle detector needs the Record (ground-truth spans)")
        return list(record.phi)


def consolidate_spans(text: str, spans: list[PHISpan], max_gap: int = 2) -> list[PHISpan]:
    """Repair token-level NER output before substitution: grow each span to whole words (a
    subword span leaves "Hospitalsh") and join same-label neighbours separated only by
    spaces or punctuation, so one entity receives one surrogate, not one per fragment."""
    grown: list[PHISpan] = []
    for s in spans:
        a, b = s.start, s.end
        while a > 0 and text[a - 1].isalnum() and text[a].isalnum():
            a -= 1
        while b < len(text) and text[b - 1].isalnum() and text[b].isalnum():
            b += 1
        grown.append(PHISpan(a, b, s.label, text[a:b]))
    out: list[PHISpan] = []
    for s in merge_spans(grown):
        gap = text[out[-1].end:s.start] if out else ""
        if out and s.label == out[-1].label and s.start - out[-1].end <= max_gap and not any(c.isalnum() or c == "\n" for c in gap):
            out[-1] = PHISpan(out[-1].start, s.end, s.label, text[out[-1].start:s.end])
        else:
            out.append(s)
    return out


@DETECTORS.register("hf_ner")
class HFTokenClassifier(Detector):
    """Token classification pipeline. Default is a public RoBERTa fine-tuned on the
    i2b2-2014 de-identification task (obi/deid_roberta_i2b2)."""

    def __init__(self, model: str = "obi/deid_roberta_i2b2", device: str | None = None,
                 window_chars: int = 1800, stride_chars: int = 1500, min_score: float = 0.5):
        from transformers import pipeline

        from ..paths import device as pick
        dev = pick(device)
        self.model = model
        self.pipe = pipeline("token-classification", model=model, aggregation_strategy="simple",
                             device=0 if dev == "cuda" else (dev if dev == "mps" else -1))
        self.window, self.stride, self.min_score = window_chars, stride_chars, min_score

    def detect(self, text, record=None):
        spans: list[PHISpan] = []
        for off in range(0, max(1, len(text)), self.stride):
            chunk = text[off: off + self.window]
            for ent in self.pipe(chunk):
                if ent["score"] < self.min_score:
                    continue
                lab = CANON.get(ent["entity_group"].upper(), ent["entity_group"].upper())
                s, e = off + ent["start"], off + ent["end"]
                spans.append(PHISpan(s, e, lab, text[s:e]))
            if off + self.window >= len(text):
                break
        return consolidate_spans(text, merge_spans(spans))


def span_prf(pred: list[PHISpan], gold: list[PHISpan], by_label: bool = True) -> dict[str, dict[str, float]]:
    """Character-overlap precision/recall/F1, overall and per gold label. A gold span
    counts as recalled if >= 50% of its characters are covered by predictions."""
    def covered(span: PHISpan, others: list[PHISpan]) -> float:
        cov = 0
        for o in others:
            lo, hi = max(span.start, o.start), min(span.end, o.end)
            if hi > lo:
                cov += hi - lo
        return cov / max(1, span.end - span.start)

    out: dict[str, dict[str, float]] = {}
    labels = sorted({g.label for g in gold}) if by_label else []
    for lab in ["ALL"] + labels:
        g = [x for x in gold if lab == "ALL" or x.label == lab]
        p = pred if lab == "ALL" else [x for x in pred if x.label == lab]
        rec = sum(covered(x, pred) >= 0.5 for x in g) / max(1, len(g))
        prec = sum(covered(x, gold) >= 0.5 for x in p) / max(1, len(p))
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        out[lab] = {"precision": prec, "recall": rec, "f1": f1, "n_gold": len(g), "n_pred": len(p)}
    return out
