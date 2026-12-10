"""Leaderboard logic: pure pandas, no Streamlit, so it is unit-tested.

Uncertainty rule: two configurations are called "not meaningfully different" when their
95% bootstrap intervals on test macro-F1 overlap. (Overlap is a conservative screen: non-overlap
means a real gap; overlap means the test set cannot tell them apart.)
"""
from __future__ import annotations

from typing import List, Optional

import pandas as pd

from shared.metrics import intervals_overlap

SORT_OPTIONS = {
    "Validation macro-F1 (selection metric)": "val_macro_f1",
    "Test macro-F1": "test_macro_f1",
    "Test accuracy": "test_accuracy",
    "Improvement over zero-shot (Δ macro-F1)": "delta_f1",
    "Speed (latency, fastest first)": "eval_latency_ms",
}


def fmt_ci(point, lo, hi, digits: int = 3) -> str:
    if point is None or pd.isna(point):
        return "—"
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
        return f"{point:.{digits}f} (no CI)"
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def verdict_vs_leader(row: pd.Series, leader: pd.Series) -> str:
    if row["id"] == leader["id"]:
        return "🥇 leader"
    if intervals_overlap(row["test_macro_f1_ci_low"], row["test_macro_f1_ci_high"],
                         leader["test_macro_f1_ci_low"], leader["test_macro_f1_ci_high"]):
        return "≈ not meaningfully different from leader"
    return "worse than leader (intervals do not overlap)"


def delta_verdict(row: pd.Series) -> str:
    if row["kind"] == "zero_shot" or pd.isna(row.get("delta_f1")):
        return "baseline"
    lo, hi = row["delta_f1_ci_low"], row["delta_f1_ci_high"]
    if lo > 0:
        return "better than zero-shot"
    if hi < 0:
        return "worse than zero-shot"
    return "no clear difference from zero-shot"


def prepare(rows: List[dict], sort_key: str = "val_macro_f1") -> pd.DataFrame:
    """Sort rows by the chosen metric (best first) and add verdict columns."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    ascending = sort_key == "eval_latency_ms"
    df = df.sort_values(sort_key, ascending=ascending, na_position="last").reset_index(drop=True)
    ranked = df.sort_values("test_macro_f1", ascending=False).iloc[0]  # the leader on held-out test
    df["vs_leader"] = df.apply(lambda r: verdict_vs_leader(r, ranked), axis=1)
    df["vs_zero_shot"] = df.apply(delta_verdict, axis=1)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df


def display_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Point estimate with its interval in the adjacent column, for every metric."""
    out = pd.DataFrame({
        "Rank": df["rank"],
        "Configuration": df["name"] + df["is_deployed"].map({True: "  🚀 deployed", False: ""}),
        "Type": df["kind"].map({"zero_shot": "zero-shot", "fine_tune": "fine-tuned"}),
        "Test macro-F1": df["test_macro_f1"],
        "Test macro-F1 95% CI": [fmt_ci(*a) for a in zip(df["test_macro_f1"], df["test_macro_f1_ci_low"], df["test_macro_f1_ci_high"])],
        "Test accuracy": df["test_accuracy"],
        "Test accuracy 95% CI": [fmt_ci(*a) for a in zip(df["test_accuracy"], df["test_accuracy_ci_low"], df["test_accuracy_ci_high"])],
        "Δ F1 vs zero-shot": df["delta_f1"],
        "Δ 95% CI": [fmt_ci(*a) for a in zip(df["delta_f1"], df["delta_f1_ci_low"], df["delta_f1_ci_high"])],
        "Val macro-F1": df["val_macro_f1"],
        "Val macro-F1 95% CI": [fmt_ci(*a) for a in zip(df["val_macro_f1"], df["val_macro_f1_ci_low"], df["val_macro_f1_ci_high"])],
        "Latency (ms/ex, CPU)": df["eval_latency_ms"],
        "Verdict vs leader": df["vs_leader"],
        "Verdict vs zero-shot": df["vs_zero_shot"],
    })
    return out


EXPERIMENT_COLUMNS = (
    "id,name,kind,base_model,dataset_name,seed,hyperparams,n_train,n_val,n_test,"
    "val_macro_f1,val_macro_f1_ci_low,val_macro_f1_ci_high,val_accuracy,val_accuracy_ci_low,val_accuracy_ci_high,"
    "test_macro_f1,test_macro_f1_ci_low,test_macro_f1_ci_high,test_accuracy,test_accuracy_ci_low,test_accuracy_ci_high,"
    "delta_f1,delta_f1_ci_low,delta_f1_ci_high,train_seconds,eval_latency_ms,n_params,is_deployed,git_sha,created_at"
)
