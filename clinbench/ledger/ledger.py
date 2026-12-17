"""A finished run as per-patient ledger reports, one per deployed configuration.

Each (text mode, vector mechanism) row is an ALTERNATIVE deployment, never summed with the
others. For each adversary view the report gives the bound rho (ledger.risk) where a
construction provides one, the verdict at tau, and a measured floor where an attack
provides one. Floors are lower 95 % confidence limits of the attack's gain over chance on
subject-balanced rates, so a chance-level attack gives 0 bits; they bound the worst outcome
because the average gain cannot exceed it.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .floors import floor_from_hit_rate, wilson


@dataclass
class ViewRow:
    config: str
    view: str
    rho: float | None
    bits: float | None
    admitted: bool
    floor_bits: float | None
    note: str


def _floor(hit: float | None, n_trials: int, chance: float) -> float | None:
    if hit is None:
        return None
    lo = floor_from_hit_rate(float(hit), chance, n_trials=n_trials)["floor_bits_ci"][0]
    return max(0.0, lo)


def _row(cfg: str, view: str, n: int, tau: float, rho: float | None, floor: float | None, note: str, ok: bool = True) -> ViewRow:
    return ViewRow(cfg, view, rho, None if rho is None else math.log2(n * rho), bool(rho is not None and rho <= tau and ok), floor, note)


def report_from_results(results_json: str | Path, tau: float = 0.09, delta_max: float = 1e-3) -> list[ViewRow]:
    r = json.loads(Path(results_json).read_text(encoding="utf-8"))
    n = int(r["corpus"]["n_subjects"])
    out: list[ViewRow] = []
    for row in r["rows"]:
        tm, mech = row["text_mode"], row["mechanism"]
        p = row.get("mechanism_params", {}) or {}
        cfg = f"{tm}|{mech}" + (f"(eps={p['eps']})" if p.get("eps") is not None else "")
        # the host reading vectors
        key = "nn_reident.reident_subject_rate_vs_original_text_balanced" if tm != "none" else "nn_reident.reident_subject_rate_balanced"
        floor = _floor(row.get(key) if key in row else row.get("nn_reident.reident_subject_rate_balanced"), n, 1.0 / n)
        if mech == "gaussian_subject":
            e, d = float(p["eps"]), float(p.get("delta", 1e-6))
            rho = min(1.0, math.exp(e) / n)
            out.append(_row(cfg, "host: vectors", n, tau, rho, floor, f"patient-level loss, delta {d * (n - 1):.1e}", d * (n - 1) <= delta_max))
        else:
            out.append(_row(cfg, "host: vectors", n, tau, None, floor, "no bound: refused"))
        # the host seeing only the access pattern
        for tag in sorted({k.split(".")[0] for k in row if k.startswith("coretrieval") and k.endswith(".bucket_B")}):
            B = int(row.get(f"{tag}.bucket_B") or 0)
            if B > 1:
                out.append(_row(cfg, f"host: access, B={B}", n, tau, 1.0 / B, None,
                                f"within-bucket AUC {row.get(f'{tag}.coretrieval_auc_within_bucket', float('nan')):.3f}, "
                                f"x{row.get(f'{tag}.return_overhead', float('nan')):.0f} results"))
        # the reader of answers: content has no bound; identifiers give a conditional floor
        for tag in sorted({k.split(".")[0] for k in row if k.startswith("answer_leakage") and k.endswith(".n_answers")}):
            pe, m = row.get(f"{tag}.answer_phi_original_rate"), row.get(f"{tag}.answer_phi_original_n")
            fl = None
            if pe is not None and m:
                lo = wilson(int(round(pe * m)), int(m))[0]
                fl = math.log2(1 + (n - 1) * lo)
            out.append(_row(cfg, f"reader: answers ({str(row.get(f'{tag}.llm')).split('/')[-1]})", n, tau, None, fl,
                            "no bound on content; floor only if an emitted string singles a patient out"))
        # the outsider seeing tokens
        if "token_linkage.n_tokens" in row:
            opened = int(row.get("token_linkage.opened_distinct_subjects", 0) or 0)
            out.append(_row(cfg, "outsider: tokens", n, tau, 1.0 / n, None,
                            f"computational (DDH), plus negligible; {opened} opened patients are exposed"))
        # coded release plus session
        for tag in sorted({k.split(".")[0] for k in row if k.startswith("session_km") and k.endswith(".n_released")}):
            if int(row.get(f"{tag}.n_released", 0) or 0) >= 2:
                K = int(row[f"{tag}.K"])
                out.append(_row(cfg, f"holder of k^m release, K={K}, s<=m", n, tau, 1.0 / K, None,
                                "only if every holder is equally likely to produce the session"))
    return out


def table(rows: list[ViewRow], n: int, tau: float) -> str:
    def fmt(v, f):
        return "" if v is None else format(v, f)

    lines = ["| configuration | view | rho | bits | verdict | floor (bits) | note |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.config} | {r.view} | {fmt(r.rho, '.4f')} | {fmt(r.bits, '.2f')} | "
                     f"{'admit' if r.admitted else 'REFUSE'} | {fmt(r.floor_bits, '.2f')} | {r.note} |")
    lines += ["", f"budget log2(N tau) = {math.log2(n * tau):.2f} bits (N={n}, tau={tau})"]
    return "\n".join(lines)
