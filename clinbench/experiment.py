"""The experiment runner: config -> corpus -> text protection -> embeddings ->
index context -> for each mechanism: attacks + metrics -> results.

A config is a grid over `text_modes` x `mechanisms`, so one run produces the whole
comparison table (and the LAM/AVD ablation falls out of it for free).
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .data.base import Corpus
from .mechanisms.base import Context
from .paths import RESULTS, device
from .phi.surrogates import SurrogateGenerator, pseudonymize, redact
from .registry import ATTACKS, DATASETS, DETECTORS, EMBEDDERS, MECHANISMS, METRICS


def _env_info() -> dict[str, Any]:
    info = {"clinbench": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
            "device": device()}
    for m in ("torch", "numpy", "transformers", "sentence_transformers", "faiss", "vec2text", "sklearn"):
        try:
            mod = __import__(m)
            info[m] = getattr(mod, "__version__", "?")
        except Exception:
            info[m] = None
    return info


def _jsonable(d: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
            v = None
        if isinstance(v, dict):
            v = {kk: (vv if isinstance(vv, (int, float, str, bool, list, type(None))) else str(vv)) for kk, vv in v.items()}
        out[k] = v
    return out


class Experiment:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.seed = int(cfg.get("seed", 0))
        self.rng = np.random.default_rng(self.seed)
        self.out_dir = Path(cfg.get("output_dir") or RESULTS / cfg["name"])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_lines: list[str] = []
        self._detectors: dict[str, Any] = {}          # spec -> instance (models load once)
        self._detections: dict[tuple, list] = {}      # (spec, corpus id) -> spans per record

    def _detector(self, spec):
        key = json.dumps(spec, sort_keys=True)
        if key not in self._detectors:
            self._detectors[key] = DETECTORS.build(spec)
        return self._detectors[key]

    def _detect_all(self, corpus: Corpus, spec) -> list:
        key = (json.dumps(spec, sort_keys=True), id(corpus))
        if key not in self._detections:
            det = self._detector(spec)
            self._detections[key] = [det.detect(r.text, r) for r in corpus.records]
        return self._detections[key]

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.log_lines.append(line)

    def load_corpus(self) -> Corpus:
        ds = DATASETS.build(self.cfg["dataset"])
        corpus = ds.load()
        n = self.cfg.get("n_records")
        if n:
            corpus = corpus.subset(int(n), seed=self.seed)
        self.log(f"corpus {corpus.name}: {corpus.summary()}")
        return corpus

    def protect_text(self, corpus: Corpus, mode_cfg: dict[str, Any]) -> Corpus:
        mode = mode_cfg.get("mode", "none")
        if mode == "none":
            recs = []
            for r in corpus.records:
                meta = dict(r.meta)
                meta["text_mode"] = "none"
                meta["original_phi"] = [s.text for s in r.phi]
                recs.append(type(r)(r.rid, r.subject_id, r.text, list(r.phi), meta))
            return Corpus(corpus.name, recs)
        spec = mode_cfg.get("detector", "oracle")
        det = self._detector(spec)
        t0 = time.time()
        spans = self._detect_all(corpus, spec)
        if mode == "pseudonymize":
            scfg = dict(mode_cfg.get("surrogate", {}))
            if scfg.get("disjoint", True) and "exclude" not in scfg:
                # the corpus's own identifiers (whole strings and name tokens) are excluded
                # from the surrogate pools, see SurrogateGenerator
                ex: set[str] = set()
                for r in corpus.records:
                    for sp in r.phi:
                        ex.add(sp.text)
                        ex.update(sp.text.replace(",", " ").split())
                scfg["exclude"] = ex
            gen = SurrogateGenerator(**scfg)
            recs = [pseudonymize(r, det, gen, spans=sp) for r, sp in zip(corpus.records, spans)]
        elif mode == "redact":
            recs = [redact(r, det, mode_cfg.get("token", "<ENT>"), spans=sp) for r, sp in zip(corpus.records, spans)]
        else:
            raise ValueError(f"unknown text mode {mode}")
        self.log(f"text protection '{mode}' with detector '{det.registry_name}' in {time.time() - t0:.1f}s")
        return Corpus(corpus.name, recs)

    def detector_quality(self, corpus: Corpus, mode_cfg: dict[str, Any]) -> dict[str, Any]:
        """If ground-truth spans exist and the detector is not the oracle, score it."""
        det_spec = mode_cfg.get("detector", "oracle")
        name = det_spec if isinstance(det_spec, str) else det_spec.get("name")
        if name == "oracle" or not any(r.phi for r in corpus.records):
            return {}
        from .phi.detectors import span_prf
        pred = self._detect_all(corpus, det_spec)
        gold = [r.phi for r in corpus.records]
        flat_p = [s for ps in pred for s in ps]
        flat_g = [s for gs in gold for s in gs]
        return span_prf(flat_p, flat_g)

    def run(self) -> dict[str, Any]:
        t_start = time.time()
        cfg = self.cfg
        corpus0 = self.load_corpus()
        chunk_words = cfg.get("chunk_words")
        if chunk_words:
            # Index units are chunks, as in a real RAG index. Chunking BEFORE text
            # protection keeps every text mode aligned with the clean reference by
            # construction; surrogates stay consistent across a record's chunks because
            # the generator is keyed by (subject, label, original string).
            corpus0 = corpus0.chunked(int(chunk_words))
            self.log(f"chunked to {chunk_words} words: {corpus0.summary()}")
        embedder = EMBEDDERS.build(cfg.get("embedder", "hash"))
        self.log(f"embedder {embedder.name} on {device()}")
        X_clean = embedder.encode(corpus0.texts)
        knn_cfg = cfg.get("knn", {})
        k, metric = int(knn_cfg.get("k", 20)), knn_cfg.get("metric", "l2")
        rows: list[dict[str, Any]] = []
        extras: dict[str, Any] = {}

        text_modes = cfg.get("text_modes") or [cfg.get("text_protection", {"mode": "none"})]
        for tm in text_modes:
            corpus = self.protect_text(corpus0, tm)
            dq = self.detector_quality(corpus0, tm)
            if dq:
                extras[f"detector_quality[{tm.get('mode')}]"] = dq
                self.log(f"detector recall ALL={dq['ALL']['recall']:.3f} precision={dq['ALL']['precision']:.3f}")
            corpus.embedder_name = embedder.name
            X_text = X_clean if tm.get("mode", "none") == "none" else embedder.encode(corpus.texts)
            ctx = Context.build(X_text, k=k, metric=metric)
            ctx.extra["subject_ids"] = corpus.subject_ids
            ctx.extra["X_orig"] = X_clean          # original-text vectors (the paper's utility reference)
            self.log(f"index context k={k} metric={metric}: median r_k={np.median(ctx.r_k):.4f}")
            for mspec in cfg.get("mechanisms", ["identity"]):
                mech = MECHANISMS.build(mspec, seed=self.seed)
                t0 = time.time()
                X_prot = mech.apply(X_text, ctx)
                row: dict[str, Any] = {"text_mode": tm.get("mode", "none"), "mechanism": mech.registry_name,
                                       "mechanism_params": mech.describe(), "mechanism_seconds": time.time() - t0}
                if mech.sigma is not None:
                    row["sigma_median"] = float(np.median(mech.sigma))
                    row["noise_norm_over_signal_norm"] = float(np.median(
                        mech.sigma * np.sqrt(X_text.shape[1]) / (np.linalg.norm(X_text, axis=1) + 1e-12)))
                seen: dict[str, int] = {}
                for aspec in cfg.get("attacks", []):
                    atk = ATTACKS.build(aspec)
                    seen[atk.registry_name] = seen.get(atk.registry_name, 0) + 1
                    # several variants of one attack (e.g. coretrieval with/without padding) must
                    # not overwrite each other's columns: the 2nd and later get an index suffix
                    tag = atk.registry_name if seen[atk.registry_name] == 1 else f"{atk.registry_name}[{seen[atk.registry_name]}]"
                    t0 = time.time()
                    self.log(f"    {mech.registry_name} / {tag} ...")
                    # attacks see the pre-noise vectors of the SAME text as their reference, so
                    # they measure the vector mechanism in isolation; X_orig is in ctx.extra
                    res = atk.run(X_text, X_prot, corpus, ctx, mech=mech,
                                  embed_fn=lambda t: embedder.encode(t, cache=False),
                                  rng=np.random.default_rng(self.seed + 1))
                    res = dict(res)
                    res["variant"] = {k: v for k, v in (aspec.items() if isinstance(aspec, dict) else {}) if k != "name"}
                    row.update({f"{tag}.{kk}": vv for kk, vv in _jsonable(res).items()})
                    for kk, vv in res.items():
                        if kk.startswith("_"):
                            extras[f"{tm.get('mode')}|{mech.registry_name}|{tag}{kk}"] = (
                                vv.tolist() if isinstance(vv, np.ndarray) else vv)
                    row[f"{tag}.seconds"] = time.time() - t0
                    self.log(f"    {mech.registry_name} / {tag} done in {row[f'{tag}.seconds']:.0f}s")
                for mspec2 in cfg.get("metrics", [{"name": "recall_at_k", "k": 10, "metric": "cosine"}]):
                    met = METRICS.build(mspec2)
                    res = met.run(X_text, X_prot, corpus, X_orig=X_clean)
                    row.update({f"{met.registry_name}.{kk}": vv for kk, vv in _jsonable(res).items()})
                rows.append(row)
                self.log(f"  {row['text_mode']:12s} {mech.registry_name:22s} " + "  ".join(
                    f"{kk.split('.')[-1]}={vv:.3f}" for kk, vv in row.items()
                    if isinstance(vv, float) and kk.split('.')[-1] in
                    ("reident_rate", "recall_at_k", "coretrieval_auc", "content_linkage_auc", "isr_text", "isr_phi_original")))

        result = {"name": cfg["name"], "config": cfg, "env": _env_info(), "corpus": corpus0.summary(),
                  "rows": rows, "extras": extras, "seconds": time.time() - t_start, "log": self.log_lines}
        with open(self.out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        self.write_table(rows)
        self.log(f"done in {result['seconds']:.1f}s -> {self.out_dir}")
        return result

    def write_table(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        keys = ["text_mode", "mechanism"] + sorted({k for r in rows for k, v in r.items()
                                                    if isinstance(v, (int, float)) and not k.endswith("seconds")
                                                    and k not in ("text_mode", "mechanism")})
        lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
        for r in rows:
            cells = []
            for k in keys:
                v = r.get(k, "")
                cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
            lines.append("| " + " | ".join(cells) + " |")
        (self.out_dir / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
