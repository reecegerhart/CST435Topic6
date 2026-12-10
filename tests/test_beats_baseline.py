"""Behavioral test: the fine-tuned model must beat the zero-shot baseline.

Two layers:
  * A fast, always-on check that the paired-bootstrap machinery reports 'better' only when it is.
  * The REAL check against the sweep you ran: reports/sweep_results.json (written by
    training/run_sweep.py and committed). It fails if the best fine-tune does not beat zero-shot with
    an interval that excludes zero. Skipped only if you have not run the sweep yet.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from shared.metrics import macro_f1, paired_delta_ci

RESULTS = Path(__file__).resolve().parent.parent / "reports" / "sweep_results.json"


def test_machinery_flags_improvement_only_when_real():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 500)
    zs = np.where(rng.random(500) < 0.6, y, rng.integers(0, 4, 500))
    ft = np.where(rng.random(500) < 0.9, y, rng.integers(0, 4, 500))
    assert paired_delta_ci(y, ft, zs, macro_f1, 4, 300, seed=0)[1] > 0
    assert paired_delta_ci(y, zs, ft, macro_f1, 4, 300, seed=0)[2] < 0


@pytest.mark.skipif(not RESULTS.exists(), reason="run `python -m training.run_sweep` and commit reports/sweep_results.json")
def test_best_finetune_beats_zero_shot_baseline():
    rows = json.loads(RESULTS.read_text())
    zs = next(r for r in rows if r["kind"] == "zero_shot")
    fts = [r for r in rows if r["kind"] == "fine_tune"]
    assert len(fts) >= 3, "the sweep must contain at least three configurations"
    best = max(fts, key=lambda r: r["val_macro_f1"])  # same selection rule as publish_best
    assert best["test_macro_f1"] > zs["test_macro_f1"]
    assert best["delta_f1_ci_low"] > 0, "improvement over zero-shot must be statistically clear (CI excludes 0)"
