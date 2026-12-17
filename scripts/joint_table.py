"""Print the joint-attack table of a results.json: identification per channel set."""
import json
import sys

r = json.load(open(sys.argv[1]))
print(r["corpus"]["n_records"], r["corpus"]["n_subjects"])
for row in r["rows"]:
    tags = sorted({k.split(".")[0] for k in row if k.startswith("joint_linkage") and k.endswith(".L")})
    for t in tags:
        v = row.get(f"{t}.variant", {})
        print(f"\n{row['text_mode']} {row['mechanism']} {t} L={row.get(t + '.L')} vis={row.get(t + '.code_visibility')} {v.get('query_modes')} "
              f"rel={row.get(t + '.n_released')}/{row.get(t + '.n_subjects')} codes/chunk={row.get(t + '.codes_per_chunk', 0):.1f} "
              f"chance={row.get(t + '.chance', 0):.4f} targets={row.get(t + '.n_targets')} {row.get(t + '.note', '')}")
        for k in sorted(row):
            if k.startswith(t + ".") and k.endswith(".id_rate"):
                s = k[len(t) + 1:-8]
                print(f"  {s:22s} id={row[k]:.3f} [{row[f'{t}.{s}.id_lo']:.3f},{row[f'{t}.{s}.id_hi']:.3f}] bits={row[f'{t}.{s}.bits']:.2f} "
                      f"top5={row[f'{t}.{s}.top5']:.3f} linkprec={row.get(f'{t}.{s}.link_precision', float('nan')):.3f}")
