"""Write the full hyperparameter sweep table, sourced from the `experiments` table, to
reports/sweep_table.md (paste it into the README's sweep section).

    python -m training.export_sweep_table
"""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "reports" / "sweep_table.md"


def ci(r, m):
    p, lo, hi = r.get(m), r.get(f"{m}_ci_low"), r.get(f"{m}_ci_high")
    return "—" if p is None else f"{p:.3f} [{lo:.3f}, {hi:.3f}]"


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv()
    from api import db

    rows = sorted(db.list_experiments(), key=lambda r: r.get("val_macro_f1") or -1, reverse=True)
    head = ("| Run | Type | lr | epochs | batch | wd | warmup | frozen enc. | seed | Val macro-F1 [95% CI] | "
            "Test macro-F1 [95% CI] | Test acc [95% CI] | Δ F1 vs zero-shot [95% CI] | train s | ms/ex | deployed |")
    lines = [head, "|" + "---|" * 16]
    for r in rows:
        h = r.get("hyperparams") or {}
        d = "—" if r.get("delta_f1") is None else \
            f"{r['delta_f1']:+.3f} [{r['delta_f1_ci_low']:+.3f}, {r['delta_f1_ci_high']:+.3f}]"
        lines.append("| " + " | ".join(str(x) for x in [
            r["name"], r["kind"], h.get("lr", "—"), h.get("epochs", "—"), h.get("batch_size", "—"),
            h.get("weight_decay", "—"), h.get("warmup_ratio", "—"), h.get("freeze_encoder", "—"), r.get("seed") or "—",
            ci(r, "val_macro_f1"), ci(r, "test_macro_f1"), ci(r, "test_accuracy"), d,
            f"{r['train_seconds']:.0f}" if r.get("train_seconds") else "—",
            f"{r['eval_latency_ms']:.1f}" if r.get("eval_latency_ms") else "—",
            "🚀" if r["is_deployed"] else ""]) + " |")
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
