"""The sweep config satisfies the rubric: >=3 seeded configs, bootstrap settings, committed logs."""
from pathlib import Path

from api.config import load_config

ROOT = Path(__file__).resolve().parent.parent


def test_at_least_three_distinct_seeded_configurations():
    sweep = load_config()["sweep"]
    assert len(sweep) >= 3
    assert len({s["name"] for s in sweep}) == len(sweep)
    assert all("seed" in s for s in sweep)
    assert len({(s["lr"], s["epochs"], s["batch_size"], s["freeze_encoder"]) for s in sweep}) == len(sweep)


def test_split_fractions_and_bootstrap_config():
    cfg = load_config()
    assert abs(sum(cfg["dataset"]["fractions"].values()) - 1) < 1e-9
    assert cfg["bootstrap"]["alpha"] == 0.05 and cfg["bootstrap"]["n_boot"] >= 1000


def test_trainer_logs_directory_is_tracked():
    assert (ROOT / "training_logs").is_dir()
    assert "training_logs" not in (ROOT / ".gitignore").read_text()
