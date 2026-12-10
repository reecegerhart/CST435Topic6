"""Leaderboard presentation: sorting, interval next to every metric, 'not meaningfully different'."""
from ui.leaderboard import display_frame, prepare


def row(i, name, kind, tf1, lo, hi, vf1=0.9, delta=None, dlo=None, dhi=None, deployed=False):
    return {"id": i, "name": name, "kind": kind, "is_deployed": deployed, "val_macro_f1": vf1,
            "val_macro_f1_ci_low": vf1 - .02, "val_macro_f1_ci_high": vf1 + .02,
            "test_macro_f1": tf1, "test_macro_f1_ci_low": lo, "test_macro_f1_ci_high": hi,
            "test_accuracy": tf1, "test_accuracy_ci_low": lo, "test_accuracy_ci_high": hi,
            "delta_f1": delta, "delta_f1_ci_low": dlo, "delta_f1_ci_high": dhi, "eval_latency_ms": 10.0 + i}


ROWS = [
    row(1, "zero_shot_baseline", "zero_shot", 0.60, 0.56, 0.64, vf1=0.6),
    row(2, "A", "fine_tune", 0.91, 0.89, 0.93, vf1=0.92, delta=0.31, dlo=0.26, dhi=0.36, deployed=True),
    row(3, "B", "fine_tune", 0.90, 0.88, 0.92, vf1=0.91, delta=0.30, dlo=0.25, dhi=0.35),
    row(4, "C", "fine_tune", 0.80, 0.77, 0.83, vf1=0.80, delta=0.02, dlo=-0.03, dhi=0.07),
]


def test_sorted_best_first_by_selected_metric():
    df = prepare(ROWS, "val_macro_f1")
    assert list(df["name"]) == ["A", "B", "C", "zero_shot_baseline"] and list(df["rank"]) == [1, 2, 3, 4]
    assert prepare(ROWS, "eval_latency_ms").iloc[0]["name"] == "zero_shot_baseline"  # fastest first


def test_overlapping_intervals_are_called_not_meaningfully_different():
    df = prepare(ROWS).set_index("name")
    assert "leader" in df.loc["A", "vs_leader"]
    assert "not meaningfully different" in df.loc["B", "vs_leader"]
    assert "worse" in df.loc["C", "vs_leader"] and "worse" in df.loc["zero_shot_baseline", "vs_leader"]


def test_delta_verdict_uses_interval_not_point_estimate():
    df = prepare(ROWS).set_index("name")
    assert df.loc["A", "vs_zero_shot"] == "better than zero-shot"
    assert df.loc["C", "vs_zero_shot"] == "no clear difference from zero-shot"  # +0.02 but CI spans 0
    assert df.loc["zero_shot_baseline", "vs_zero_shot"] == "baseline"


def test_every_metric_column_has_an_interval_column():
    cols = list(display_frame(prepare(ROWS)).columns)
    for metric in ("Test macro-F1", "Test accuracy", "Val macro-F1"):
        assert cols[cols.index(metric) + 1] == f"{metric} 95% CI"
    assert cols[cols.index("Δ F1 vs zero-shot") + 1] == "Δ 95% CI"
    assert "🚀" in display_frame(prepare(ROWS))["Configuration"].iloc[0]
