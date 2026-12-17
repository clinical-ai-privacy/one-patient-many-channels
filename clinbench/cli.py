"""Command line.

    python -m clinbench run configs/smoke_synthetic.yaml [--set key=value ...]
    python -m clinbench download [--models ...] [--datasets ...]
    python -m clinbench list
    python -m clinbench summarize results/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import paths  # noqa: F401  (sets HF_HOME before any model import)
from .config import load_config
from .registry import ATTACKS, DATASETS, DETECTORS, EMBEDDERS, MECHANISMS, METRICS

DEFAULT_MODELS = ["sentence-transformers/gtr-t5-base", "obi/deid_roberta_i2b2"]


def cmd_run(a):
    from .experiment import Experiment
    cfg = load_config(a.config, a.set or [])
    if a.output_dir:
        cfg["output_dir"] = a.output_dir
    Experiment(cfg).run()


def cmd_download(a):
    from huggingface_hub import snapshot_download
    models = a.models or DEFAULT_MODELS
    META = ["*.json", "*.txt", "*.model", "*.py", "*.md", "spiece.model", "tokenizer*", "merges.txt", "vocab*"]
    for m in models:
        print(f"[download] model {m}", flush=True)
        # safetensors first; fall back to .bin only when a repo ships no safetensors,
        # so weights are never fetched twice
        p = snapshot_download(m, allow_patterns=META + ["*.safetensors"])
        if not any(Path(p).glob("*.safetensors")):
            snapshot_download(m, allow_patterns=META + ["*.bin", "*.pt"])
    # Warm every model through the SAME code path the benchmark uses, so that the
    # cache also holds transformers' "file does not exist" markers and offline
    # loading (HF_HUB_OFFLINE=1) works without any network call.
    if not a.no_warm:
        from .registry import DETECTORS, EMBEDDERS
        print("[download] warming gtr_vec2text embedder", flush=True)
        EMBEDDERS.build("gtr_vec2text").encode(["warm up"], cache=False)
        print("[download] warming hf_ner detector", flush=True)
        DETECTORS.build("hf_ner").detect("Patient John Smith seen on 01/02/2020.")
    for d in (a.datasets or ["pmc_patients"]):
        print(f"[download] dataset {d}", flush=True)
        try:
            DATASETS.build(d).download()
        except FileNotFoundError as e:
            print(f"[download] {d}: needs a manual step --\n{e}", flush=True)
    print("[download] done")


def cmd_ledger(a):
    """A finished run as per-patient ledger reports, one per deployed configuration."""
    import json

    from .ledger import report_from_results, table
    for rj in a.results:
        n = json.load(open(rj))["corpus"]["n_subjects"]
        print(f"\n## {rj}\n")
        print(table(report_from_results(rj, tau=a.tau), n, a.tau))


def cmd_export_safe(a):
    """Aggregate-only copy of results.json, safe to leave the data-use boundary."""
    from .export import export_safe
    for rj in a.results:
        out = export_safe(rj)
        print(f"[export-safe] {rj} -> {out}")


def cmd_list(a):
    for name, reg in (("datasets", DATASETS), ("detectors", DETECTORS), ("embedders", EMBEDDERS),
                      ("mechanisms", MECHANISMS), ("attacks", ATTACKS), ("metrics", METRICS)):
        print(f"{name:12s} {', '.join(reg.names())}")


def cmd_summarize(a):
    root = Path(a.results_dir)
    rows = []
    for p in sorted(root.rglob("results.json")):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        for row in r["rows"]:
            rows.append({"experiment": r["name"], **{k: v for k, v in row.items() if isinstance(v, (int, float, str))}})
    if not rows:
        print("no results found")
        return
    keys = ["experiment", "text_mode", "mechanism"] + sorted({k for r in rows for k in r
                                                              if k not in ("experiment", "text_mode", "mechanism", "mechanism_params")
                                                              and not k.endswith("seconds")})
    if a.columns:
        keys = ["experiment", "text_mode", "mechanism"] + [k for k in keys if any(c in k for c in a.columns)]
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(f"{r.get(k, ''):.3f}" if isinstance(r.get(k), float) else str(r.get(k, "")) for k in keys) + " |")


def main(argv=None):
    p = argparse.ArgumentParser(prog="clinbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--set", action="append")
    r.add_argument("--output-dir")
    r.set_defaults(fn=cmd_run)
    d = sub.add_parser("download")
    d.add_argument("--models", nargs="*")
    d.add_argument("--datasets", nargs="*")
    d.add_argument("--no-warm", action="store_true")
    d.set_defaults(fn=cmd_download)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    ex = sub.add_parser("export-safe")
    ex.add_argument("results", nargs="+")
    ex.set_defaults(fn=cmd_export_safe)
    lg = sub.add_parser("ledger")
    lg.add_argument("results", nargs="+")
    lg.add_argument("--tau", type=float, default=0.09)
    lg.set_defaults(fn=cmd_ledger)
    s = sub.add_parser("summarize")
    s.add_argument("results_dir")
    s.add_argument("--columns", nargs="*")
    s.set_defaults(fn=cmd_summarize)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
