"""Deploy the best checkpoint: pick the top fine-tune by VALIDATION macro-F1, package, upload.

    python -m training.publish_best

Selection uses the validation split (never the test split), so test numbers stay an
unbiased report. The checkpoint is saved in fp16 (safetensors) and tarred to fit
Supabase Storage's free-tier 50 MB per-file limit; the API loads it back in fp32.
Marks exactly one experiments row as is_deployed=true and stores its checkpoint_path.
"""
from __future__ import annotations

import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIMIT_BYTES = 50 * 1000 * 1000


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from api import db

    rows = [r for r in db.list_experiments() if r["kind"] == "fine_tune" and r.get("val_macro_f1") is not None]
    if not rows:
        raise SystemExit("No fine-tune experiments found. Run training/run_sweep.py first.")
    best = max(rows, key=lambda r: (r["val_macro_f1"], -(r.get("train_seconds") or 0)))
    src = ROOT / "artifacts" / best["name"] / "best"
    if not src.is_dir():
        raise SystemExit(f"Checkpoint {src} not found locally (run the sweep on this machine).")

    stage = ROOT / "artifacts" / "_publish"
    model = AutoModelForSequenceClassification.from_pretrained(src).half()
    model.save_pretrained(stage, safe_serialization=True)
    AutoTokenizer.from_pretrained(src).save_pretrained(stage)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in sorted(stage.iterdir()):
            tar.add(f, arcname=f.name)
    blob = buf.getvalue()
    print(f"best by val macro-F1: {best['name']} (id={best['id']}, val F1={best['val_macro_f1']:.3f})")
    print(f"checkpoint size: {len(blob)/1e6:.1f} MB (free-tier Storage limit 50 MB)")
    if len(blob) > LIMIT_BYTES:
        raise SystemExit("Checkpoint exceeds 50 MB. Use a smaller base model or upgrade Storage limits.")

    path = f"experiment_{best['id']}.tar.gz"
    db.upload_checkpoint(path, blob)
    db.set_deployed(best["id"], path)
    print(f"uploaded checkpoints/{path} and marked experiment {best['id']} as deployed")


if __name__ == "__main__":
    main()
