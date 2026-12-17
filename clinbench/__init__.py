"""clinbench -- a benchmark for privacy-preserving clinical retrieval.

Everything is a named plugin behind a registry (datasets, PHI detectors, embedders,
vector mechanisms, attacks, metrics), and an experiment is a YAML file that names
plugins and their parameters. Adding a new idea means adding one module that
registers itself; nothing else changes.
"""
__version__ = "1.1.0"

from . import paths  # noqa: F401  # isort: skip  (first: sets HF_HOME before any model library)
from . import (  # noqa: E402
    ledger,  # noqa: F401
    rag,  # noqa: E402,F401
    registry,  # noqa: F401
    tokens,  # noqa: F401
)
from .attacks import (  # noqa: F401,E402
    anonymity_composition,
    answer_leakage,
    content_leakage,
    content_linkage,
    coretrieval,
    joint_e2e,
    joint_linkage,
    nn_reident,
    session_km,
    token_linkage,
)

# Import built-in plugins so that they register themselves on package import.
from .data import mimic4_note, pmc_patients, synthetic  # noqa: F401,E402
from .embed import embedders  # noqa: F401,E402
from .mechanisms import builtin  # noqa: F401,E402
from .metrics import retrieval  # noqa: F401,E402
from .phi import detectors, surrogates  # noqa: F401,E402
