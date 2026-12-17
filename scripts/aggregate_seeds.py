"""Mean +- sd over seeds for the columns that matter, one table per config family.

    .venv/bin/python scripts/aggregate_seeds.py paper_runs/ [--family final_pmc]
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

COLS = [("nn_reident.reident_rate", "re-ID"), ("nn_reident.reident_rate[rare=True]", "re-ID rare"),
        ("recall_at_k.recall_at_k", "R@10"), ("recall_at_k.recall_at_k[rare=True]", "R@10 rare"),
        ("content_linkage.content_linkage_auc", "link AUC"),
        ("coretrieval.coretrieval_auc", "coret AUC"), ("coretrieval.coretrieval_auc_within_bucket", "coret AUC in-bucket"),
        ("coretrieval.coretrieval_delta_cov", "coret dCov"), ("coretrieval.coretrieval_cluster_ari", "coret ARI")]

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--family", default=None)
a = ap.parse_args()
runs = defaultdict(list)
for p in sorted(Path(a.root).rglob("results.json")):
    name = p.parent.name
    fam = re.sub(r"_--set_(?:dataset\.)?seed=\d+", "", name)
    if a.family and not fam.startswith(a.family):
        continue
    seed = re.search(r"seed=(\d+)", name)
    r = json.loads(p.read_text(encoding="utf-8"))
    runs[fam].append((int(seed.group(1)) if seed else 0, r))


def label(row):
    p = row.get("mechanism_params", {}) or {}
    m = row["mechanism"]
    if m == "gaussian_static":
        m += f" rel={p['sigma_rel']}" if p.get("sigma_rel") is not None else f" eps={p.get('eps')}"
    if m == "isolation_calibrated":
        m = f"iso d={p.get('delta')}" + (f" m={p['subspace_m']}" if p.get("subspace_m") else " iso")
    return f"{row['text_mode']} | {m}"


for fam, lst in runs.items():
    seeds = sorted(s for s, _ in lst)
    print(f"\n## {fam}   seeds={seeds}   corpus: {lst[0][1]['corpus']['n_subjects']} subjects, {lst[0][1]['corpus']['n_records']} chunks")
    # group rows by (label, attack-variant index) in order
    keyed = defaultdict(list)
    order = []
    for _, r in lst:
        counts = defaultdict(int)
        for row in r["rows"]:
            lab = label(row)
            counts[lab] += 1
            key = (lab, counts[lab])
            if key not in keyed:
                order.append(key)
            keyed[key].append(row)
    cols = [(k, h) for k, h in COLS if any(k in row for rows in keyed.values() for row in rows)]
    # attack variants are namespaced (coretrieval, coretrieval[2], ...): add their columns,
    # labelled by the variant's parameters, so no variant hides another
    allkeys = {k for rows in keyed.values() for row in rows for k in row}
    for key in sorted(k for k in allkeys if re.match(r"coretrieval\[\d+\]\.coretrieval_auc$", k)):
        tag = key.split(".")[0]
        var = next((row.get(f"{tag}.variant") for rows in keyed.values() for row in rows if f"{tag}.variant" in row), {}) or {}
        label_v = ",".join(f"{k2}={v2}" for k2, v2 in var.items() if k2 in ("pad_alpha", "drop_rho", "bucket_B", "query_modes") and v2) or tag
        cols.append((key, f"coret AUC [{label_v}]"))
        if any(f"{tag}.coretrieval_auc_within_bucket" in row for rows in keyed.values() for row in rows):
            cols.append((f"{tag}.coretrieval_auc_within_bucket", f"in-bucket [{label_v}]"))
        cols.append((f"{tag}.coretrieval_delta_cov", f"dCov [{label_v}]"))
    print("| channel | " + " | ".join(h for _, h in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for key in order:
        rows = keyed[key]
        cells = []
        for k, _ in cols:
            vals = [row[k] for row in rows if isinstance(row.get(k), (int, float))]
            if not vals:
                cells.append("")
                continue
            v = np.array(vals, dtype=float)
            fmt = ".2e" if "delta_cov" in k else ".3f"
            cells.append(f"{v.mean():{fmt}}" + (f" ± {v.std(ddof=1):{fmt}}" if len(v) > 1 else ""))
        print(f"| {key[0]} | " + " | ".join(cells) + " |")
