import pytest

from clinbench.config import apply_overrides, load_config
from clinbench.registry import MECHANISMS, Registry


def test_registry_build_and_errors():
    R = Registry("thing")

    @R.register("a")
    class A:
        def __init__(self, x=1): self.x = x
    assert R.build({"name": "a", "x": 5}).x == 5
    assert R.build("a").x == 1
    with pytest.raises(KeyError):
        R.get("nope")
    with pytest.raises(KeyError):
        R.register("a")(A)


def test_config_overrides(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("seed: 1\nknn: {k: 20}\nmechanisms: [{name: identity}]\n")
    child = tmp_path / "child.yaml"
    child.write_text("extends: base.yaml\nseed: 2\n")
    cfg = load_config(child, ["knn.k=5", "mechanisms.0.name=gaussian_static", "tag=x"])
    assert cfg["seed"] == 2 and cfg["knn"]["k"] == 5 and cfg["mechanisms"][0]["name"] == "gaussian_static"
    assert cfg["tag"] == "x" and cfg["name"] == "child"
    assert apply_overrides({}, ["a.b=1.5"])["a"]["b"] == 1.5


def test_builtin_mechanisms_registered():
    for n in ("identity", "gaussian_static", "gaussian_subject", "isolation_calibrated"):
        assert n in MECHANISMS.names()
