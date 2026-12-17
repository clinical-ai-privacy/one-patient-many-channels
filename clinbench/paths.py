"""Project-local caches, so that a copy of the project is self-contained.

CLINBENCH_HOME defaults to the directory containing this package's parent, i.e. the
project root. HF_HOME is pointed at <root>/hf_cache *before* transformers is imported
anywhere, unless the user already set it.
"""
from __future__ import annotations

import os
from pathlib import Path


def _default_root() -> Path:
    env = os.environ.get("CLINBENCH_HOME")
    if env:
        return Path(env)
    src = Path(__file__).resolve().parent.parent
    return src if (src / "configs").is_dir() else Path.cwd()   # source checkout vs installed package


ROOT = _default_root()
DATA_CACHE = Path(os.environ.get("CLINBENCH_DATA", ROOT / "data_cache"))
HF_CACHE = Path(os.environ.get("HF_HOME", ROOT / "hf_cache"))
RESULTS = Path(os.environ.get("CLINBENCH_RESULTS", ROOT / "results"))

os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
for p in (DATA_CACHE, HF_CACHE, RESULTS):
    p.mkdir(parents=True, exist_ok=True)


def device(preferred: str | None = None) -> str:
    """cuda > mps > cpu, overridable with CLINBENCH_DEVICE or an explicit argument."""
    pref = preferred or os.environ.get("CLINBENCH_DEVICE")
    try:
        import torch
    except Exception:
        return "cpu"
    if pref:
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
