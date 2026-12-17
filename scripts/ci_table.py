"""Table 8 of the paper: 95% Clopper-Pearson intervals of the shares of released patients above
tau in Table 7, on the counts pooled over the three seeds, from the stored runs in paper_runs/.
For MIMIC-IV it also prints the shares under the session posterior quoted in the text.

    .venv/bin/python scripts/ci_table.py

Denominators: with sessions of one code (PMC) every released patient has a session, and so does
every released synthetic patient, whose record holds at least two codes. On MIMIC-IV the number
of released patients with at least two codes is not stored, and the only number above half of
the released records that reproduces every stored share is used."""
import glob
import json
import os
import re

from scipy.stats import beta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRE = "anonymity_composition."
GROUPS = [  # label, run name pattern, codes per session
    ("Synthetic", r"final_synth_--set_seed=(\d)(_--set_dataset\.seed=\d)?$", 2),
    ("PMC", r"final_pmc_--set_seed=(\d)", 1),
    ("MIMIC-IV", r"flagship_fca_mimic4_--set_seed=(\d)", 2),
    ("MIMIC-IV ICD", r"mimic_icd_--set_seed=(\d).*icd_chars=3$", 2),
]


def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def runs(pattern):
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, "paper_runs", "*"))):
        m = re.match(pattern, os.path.basename(d))
        if m:
            f = (glob.glob(os.path.join(d, "results.json")) + glob.glob(os.path.join(d, "results_safe.json")))[0]
            out.append((m.group(1), json.load(open(f))["rows"][0]))
    return out


def denominator(label, seed, row, K, s):
    released = round(row[f"{PRE}K{K}.released_fraction"] * row[PRE + "n_with_codes"])
    if s == 1 or label == "Synthetic":
        return released
    keys = [f"{PRE}K{K}.B{b}.s{s}.{m}" for b in (0, 12, 20) for m in ("over_tau_set", "over_tau_posterior")]
    keys = [k for k in keys if k in row]
    cands = [n for n in range(released // 2 + 1, released + 1)
             if all(round(row[k] * n) / n == row[k] for k in keys)]
    assert len(cands) == 1, (label, seed, K, cands)       # the denominator must be unambiguous
    return cands[0]


for label, pattern, s in GROUPS:
    rs = runs(pattern)
    for K in (5, 12):
        dens = [denominator(label, seed, r, K, s) for seed, r in rs]
        cells = []
        for B in (0, 12, 20):
            k = sum(round(r[f"{PRE}K{K}.B{B}.s{s}.over_tau_set"] * n) for (_, r), n in zip(rs, dens))
            lo, hi = cp(k, sum(dens))
            cells.append(f"{100 * lo:.1f}--{100 * hi:.1f}")
        line = f"{label}, K={K}: patients {sum(dens)}; no buckets {cells[0]}; B=12 {cells[1]}; B=20 {cells[2]}"
        if label.startswith("MIMIC"):
            k = sum(round(r[f"{PRE}K{K}.B0.s{s}.over_tau_posterior"] * n) for (_, r), n in zip(rs, dens))
            lo, hi = cp(k, sum(dens))
            line += f"; session posterior {100 * k / sum(dens):.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
        print(line)
