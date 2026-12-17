"""Clinical-content leakage of inversions:
exact match and ROUGE say 'nothing leaks' while disease names are recovered. A term from
the original chunk counts as recovered if ALL of its content words occur in the
reconstruction, in any order; the chance level is the same check against ANOTHER chunk's
reconstruction. The built-in vocabulary is the synthetic generator's conditions, drugs
and laboratory names; pass `vocab` for ICD titles or a scispaCy-derived list."""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import numpy as np

from ..data.synthetic import DIAG_COMMON, DIAG_RARE, LABS, MEDS

STOP = {"of", "the", "and", "with", "in", "to", "a", "an", "type", "disease", "disorder", "syndrome", "chronic", "acute"}


def default_vocab() -> list[str]:
    v = [n for _, n, _ in DIAG_COMMON] + [n for _, n in DIAG_RARE] + [m for m, _, _ in MEDS] + [lab for lab, *_ in LABS]
    return sorted(set(v))


def _words(term: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", term.lower()) if w not in STOP and len(w) > 2]


def content_leakage(originals: Sequence[str], reconstructions: Sequence[str],
                    vocab: Iterable[str] | None = None, rng: np.random.Generator | None = None) -> dict:
    vocab = list(vocab) if vocab is not None else default_vocab()
    rng = rng or np.random.default_rng(0)
    terms = [(t, _words(t)) for t in vocab if _words(t)]
    n = len(originals)
    hits = tot = chance_hits = 0
    per_chunk = np.zeros(n)
    for i in range(n):
        orig = originals[i].lower()
        present = [(t, ws) for t, ws in terms if all(w in orig for w in ws)]
        if not present:
            per_chunk[i] = np.nan
            continue
        rec = reconstructions[i].lower()
        j = int(rng.integers(0, n))
        while n > 1 and j == i:
            j = int(rng.integers(0, n))
        other = reconstructions[j].lower()
        got = sum(all(w in rec for w in ws) for _, ws in present)
        chance = sum(all(w in other for w in ws) for _, ws in present)
        hits += got
        chance_hits += chance
        tot += len(present)
        per_chunk[i] = got / len(present)
    return {
        "content_term_recall": hits / tot if tot else float("nan"),
        "content_term_chance": chance_hits / tot if tot else float("nan"),
        "content_chunks_with_any_term": float(np.mean(~np.isnan(per_chunk))),
        "content_chunks_leaking_any": float(np.nanmean(per_chunk > 0)) if tot else float("nan"),
        "n_terms_scored": int(tot),
    }
