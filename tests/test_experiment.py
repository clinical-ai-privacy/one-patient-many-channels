import json

from clinbench.config import load_config
from clinbench.experiment import Experiment


def test_end_to_end_smoke(tmp_path, root):
    cfg = load_config(root / "configs" / "smoke_synthetic.yaml", [f"output_dir={tmp_path}", "dataset.n_subjects=40"])
    Experiment(cfg).run()
    assert (tmp_path / "results.json").exists() and (tmp_path / "table.md").exists()
    with open(tmp_path / "results.json", encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    assert len(rows) == len(cfg["text_modes"]) * len(cfg["mechanisms"])
    ident = next(r for r in rows if r["mechanism"] == "identity" and r["text_mode"] == "none")
    assert ident["nn_reident.reident_rate"] == 1.0 and ident["recall_at_k.recall_at_k"] == 1.0
    assert any(r["text_mode"] == "pseudonymize" for r in rows)
