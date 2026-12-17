"""Compact markdown table of the columns that matter, from one results.json.

    .venv/bin/python scripts/report_table.py results/<run>/results.json
"""
import json
import sys

COLS = [("nn_reident.reident_rate", "re-ID"), ("nn_reident.reident_rate[rare=True]", "re-ID rare"),
        ("nn_reident.reident_rate_vs_original_text", "re-ID vs orig"),
        ("recall_at_k.recall_at_k", "R@10"), ("recall_at_k.recall_at_k_mech", "R@10 mech"),
        ("recall_at_k.recall_at_k[rare=True]", "R@10 rare"),
        ("content_linkage.content_linkage_auc", "link AUC"),
        ("sigma_median", "sigma")]
with open(sys.argv[1], encoding="utf-8") as _f:
    r = json.load(_f)
cols = [(k, h) for k, h in COLS if any(k in row for row in r["rows"])]
def label(row):
    p = row.get("mechanism_params", {})
    m = row["mechanism"]
    if m == "gaussian_static":
        m += f" rel={p['sigma_rel']}" if p.get("sigma_rel") is not None else f" eps={p.get('eps')}"
    if m == "isolation_calibrated":
        m = f"isolation d={p.get('delta')}" + (f" m={p['subspace_m']}" if p.get("subspace_m") else " iso")
    return m
det = {k.split("[")[1].rstrip("]"): v for k, v in r["extras"].items() if k.startswith("detector_quality")}
print("| text mode | mechanism | " + " | ".join(h for _, h in cols) + " |")
print("|---|---|" + "---|" * len(cols))
for row in r["rows"]:
    cells = []
    for k, _ in cols:
        v = row.get(k)
        cells.append("" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)))
    print(f"| {row['text_mode']} | {label(row)} | " + " | ".join(cells) + " |")
if det:
    print("\nDetector quality (recall / precision, vs ground truth):")
    for mode, q in det.items():
        print(f"- {mode}: " + ", ".join(f"{k} {v['recall']:.3f}/{v['precision']:.3f}" for k, v in q.items()))
print(f"\nCorpus: {r['corpus']}  |  runtime {r['seconds']:.0f}s  |  device {r['env'].get('device')}")
