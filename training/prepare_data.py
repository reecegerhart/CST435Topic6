"""Reproducible corpus loader: public dataset -> cleaned, de-duplicated, split -> `documents` table.

    python -m training.prepare_data            # needs SUPABASE_URL + SUPABASE_SERVICE_KEY
    python -m training.prepare_data --dry-run  # no database; just writes reports/data_stats.json

Steps (all seeded by dataset.split_seed in api/configs/default.yaml):
  1. load the Hugging Face dataset and draw a stratified sample of n_total rows
  2. clean text (HTML entities, URLs, backslash artefacts, whitespace)
  3. drop empty / very short rows and exact (normalised) duplicates BEFORE splitting
  4. stratified train/val/test split, then assert no text is in two splits
  5. compute class balance + length distributions (characters and tokens)
  6. insert rows into `documents` (text_sha256 is UNIQUE in the DB as a second leakage guard)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from api.config import load_config
from shared.data import (
    check_no_leakage, class_balance, clean_text, dedup_key, length_distribution,
    stratified_split, text_sha256,
)
from shared.scenario import CLASS_NAMES

REPORT = Path(__file__).resolve().parent.parent / "reports" / "data_stats.json"
MIN_CHARS = 20


def build_rows(cfg: dict) -> tuple[list[dict], dict]:
    from datasets import load_dataset  # training-only dependency

    d = cfg["dataset"]
    raw = load_dataset(d["hf_name"], split=d["hf_split"])
    rng = np.random.default_rng(d["split_seed"])
    labels_all = np.asarray(raw[d["label_col"]])

    # 1. stratified sample (equal share per class, seeded)
    per_class = d["n_total"] // len(CLASS_NAMES)
    picked = []
    for c in range(len(CLASS_NAMES)):
        idx = np.where(labels_all == c)[0]
        picked.extend(rng.choice(idx, size=min(per_class, len(idx)), replace=False).tolist())
    picked.sort()

    # 2-3. clean, filter, dedup
    seen, kept, dropped = set(), [], {"too_short": 0, "duplicate": 0}
    for i in picked:
        text = clean_text(raw[int(i)][d["text_col"]])
        if len(text) < MIN_CHARS:
            dropped["too_short"] += 1
            continue
        k = dedup_key(text)
        if k in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(k)
        kept.append((int(i), text, int(labels_all[i])))

    # 4. split + leakage assertion
    texts = [t for _, t, _ in kept]
    labels = [l for _, _, l in kept]
    splits = stratified_split(labels, d["fractions"], d["split_seed"])
    check_no_leakage(texts, splits)

    rows = [
        {"source_dataset": d["hf_name"], "source_index": i, "text": t, "label": l,
         "label_name": CLASS_NAMES[l], "split": s, "char_len": len(t), "text_sha256": text_sha256(t)}
        for (i, t, l), s in zip(kept, splits)
    ]

    # 5. statistics
    stats = {
        "dataset": d["hf_name"], "split_seed": d["split_seed"], "fractions": d["fractions"],
        "n_sampled": len(picked), "n_kept": len(rows), "dropped": dropped,
        "split_sizes": {s: sum(1 for r in rows if r["split"] == s) for s in d["fractions"]},
        "class_balance": class_balance(labels, splits, CLASS_NAMES),
        "char_length": {s: length_distribution([r["char_len"] for r in rows if r["split"] == s])
                        for s in d["fractions"]},
        "leakage_check": "passed: no normalised text appears in more than one split",
    }
    try:  # token lengths with the model's own tokenizer
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg["base_model"])
        stats["token_length_untruncated"] = length_distribution(
            [len(tok(r["text"], add_special_tokens=True)["input_ids"]) for r in rows])
        stats["max_len_used"] = cfg["inference"]["max_len"]
    except Exception as e:  # noqa: BLE001
        stats["token_length_untruncated"] = f"unavailable ({type(e).__name__})"
    return rows, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="do not touch Supabase")
    ap.add_argument("--replace", action="store_true", help="delete existing documents first")
    args = ap.parse_args()

    cfg = load_config()
    rows, stats = build_rows(cfg)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: stats[k] for k in ("n_kept", "dropped", "split_sizes", "class_balance")}, indent=2))
    print(f"wrote {REPORT}")

    if args.dry_run:
        return
    from dotenv import load_dotenv
    load_dotenv()
    from api import db
    if args.replace:
        db.clear_documents()
    n = db.insert_documents(rows)
    print(f"inserted {n} documents into Supabase")


if __name__ == "__main__":
    main()
