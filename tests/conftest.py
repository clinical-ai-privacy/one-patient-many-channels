from pathlib import Path

import numpy as np
import pytest

from clinbench.data.synthetic import SyntheticClinical
from clinbench.embed.embedders import HashEmbedder

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def corpus():
    return SyntheticClinical(n_subjects=60, admissions=(2, 4), rare_fraction=0.15, seed=1).load()


@pytest.fixture(scope="session")
def hash_X(corpus):
    return HashEmbedder(dim=128).encode(corpus.texts, cache=False)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
