import json

from clinbench.cli import main


def test_cli_list(capsys):
    main(["list"])
    out = capsys.readouterr().out
    for name in ("synthetic", "oracle", "hash", "gaussian_static", "coretrieval", "recall_at_k"):
        assert name in out


def test_cli_run_and_summarize(tmp_path, capsys, root):
    main(["run", str(root / "configs" / "smoke_synthetic.yaml"), "--output-dir", str(tmp_path / "r"),
          "--set", "dataset.n_subjects=25", "--set", "mechanisms=[{name: identity}, {name: gaussian_static, sigma: 0.05}]",
          "--set", "attacks=[{name: nn_reident}]"])
    with open(tmp_path / "r" / "results.json", encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    assert {r["mechanism"] for r in rows} == {"identity", "gaussian_static"}
    capsys.readouterr()
    main(["summarize", str(tmp_path), "--columns", "reident_rate"])
    out = capsys.readouterr().out
    assert "gaussian_static" in out and "nn_reident.reident_rate" in out
