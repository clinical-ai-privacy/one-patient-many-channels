"""Share of PMC patients whose posterior exceeds tau at B=12 when the adversary samples a
RECORD (chunk) rather than a patient: a patient with c chunks in a bucket holding C chunks has
posterior c/C. Random buckets of B over all N patients (no short last bucket), 20 draws per
seed. Public data only (PMC-Patients); used for the limitation sentence in the paper (41 %).

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/record_sampled_posterior.py
"""
import numpy as np

import clinbench.data  # noqa: F401  (registers datasets)
from clinbench.config import load_config
from clinbench.registry import DATASETS

cfg = load_config("configs/final_pmc.yaml")
B, tau, res = 12, 0.09, []
for seed in (0, 1, 2):
    d = dict(cfg["dataset"], seed=seed)
    c = DATASETS.get(d.pop("name"))(**d).load().chunked(int(cfg["chunk_words"]))
    _, cnt = np.unique(np.array(c.subject_ids), return_counts=True)
    n, rng, fr = len(cnt), np.random.default_rng(seed), []
    for _ in range(20):
        bucket = np.empty(n, int)
        bucket[rng.permutation(n)] = np.minimum(np.arange(n) // B, n // B - 1)
        fr.append(float((cnt / np.bincount(bucket, weights=cnt)[bucket] > tau).mean()))
    res.append(np.mean(fr))
    print(f"seed {seed}: N={n}, chunks={cnt.sum()}, share above tau {np.mean(fr):.3f}")
print(f"mean {np.mean(res):.3f}")
