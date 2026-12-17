"""Graph RAG: an entity--co-occurrence graph over the chunks.

Nodes are entities found in chunk text: clinical terms matched from a vocabulary
(conditions, drugs, laboratory names by default) and any PHI spans the corpus carries
(surrogates, after pseudonymisation). Edges join entities that co-occur in a chunk, with
the chunk id attached. Retrieval maps a query text to its entities, expands one hop, and
returns the chunks attached to those entities ranked by overlap. The structured leakage
channel is measured as subgraph uniqueness: how many
subjects share a subject's entity set."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable

import numpy as np

from ..attacks.content_leakage import _words, default_vocab


class GraphIndex:
    def __init__(self, corpus, vocab: Iterable[str] | None = None, use_phi: bool = True):
        self.corpus = corpus
        terms = [(t, _words(t)) for t in (list(vocab) if vocab is not None else default_vocab()) if _words(t)]
        self.terms = terms
        self.chunk_entities: list[set[str]] = []
        self.entity_chunks: dict[str, set[int]] = defaultdict(set)
        self.adj: dict[str, Counter] = defaultdict(Counter)
        for i, r in enumerate(corpus.records):
            ents = self._entities_of(r.text)
            if use_phi:
                ents |= {f"{s.label}:{s.text.lower()}" for s in r.phi if s.label not in ("AGE", "OTHER")}
            self.chunk_entities.append(ents)
            for e in ents:
                self.entity_chunks[e].add(i)
            el = sorted(ents)
            for a in el:
                for b in el:
                    if a != b:
                        self.adj[a][b] += 1

    def _entities_of(self, text: str) -> set[str]:
        low = text.lower()
        return {f"TERM:{t}" for t, ws in self.terms if all(w in low for w in ws)}

    def retrieve(self, query_text: str, k: int = 10, hops: int = 1) -> np.ndarray:
        ents = self._entities_of(query_text)
        if not ents:
            return np.zeros(0, dtype=np.int64)
        expanded = set(ents)
        for _ in range(hops):
            for e in list(expanded):
                expanded |= set(self.adj[e].keys())
        score: Counter = Counter()
        for e in ents:                                    # query entities weigh more than expansions
            for c in self.entity_chunks.get(e, ()):
                score[c] += 2.0
        for e in expanded - ents:
            for c in self.entity_chunks.get(e, ()):
                score[c] += 0.5
        ranked = [c for c, _ in score.most_common(k)]
        return np.asarray(ranked, dtype=np.int64)

    def subject_entity_sets(self) -> dict[str, frozenset]:
        out: dict[str, set[str]] = defaultdict(set)
        for i, r in enumerate(self.corpus.records):
            out[r.subject_id] |= self.chunk_entities[i]
        return {s: frozenset(v) for s, v in out.items()}

    def uniqueness(self, drop_phi: bool = True) -> dict[str, float]:
        """Share of subjects whose entity set is unique, and the mean anonymity-set size
        (number of subjects with an identical set). With drop_phi, PHI nodes are removed
        first, so the number says what the clinical structure alone reveals."""
        sets = self.subject_entity_sets()
        if drop_phi:
            sets = {s: frozenset(e for e in v if e.startswith("TERM:")) for s, v in sets.items()}
        counts = Counter(sets.values())
        n = len(sets)
        unique = sum(1 for v in sets.values() if counts[v] == 1)
        anon = [counts[v] for v in sets.values()]
        # superset uniqueness: no OTHER subject's set contains this subject's set
        vals = list(sets.items())
        sup_unique = 0
        for s, v in vals:
            if len(v) == 0:
                continue
            if not any(v <= w for t, w in vals if t != s):
                sup_unique += 1
        return {"graph_subjects": n, "graph_entity_set_unique_share": unique / max(1, n),
                "graph_anonymity_set_mean": float(np.mean(anon)) if anon else float("nan"),
                "graph_superset_unique_share": sup_unique / max(1, n),
                "graph_entities_per_subject_mean": float(np.mean([len(v) for v in sets.values()])) if sets else 0.0}
