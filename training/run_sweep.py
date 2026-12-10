"""Zero-shot baseline + >=3 seeded fine-tuning configs; every run persisted to `experiments`.

    python -m training.run_sweep                 # full sweep from api/configs/default.yaml
    python -m training.run_sweep --only lr5e-5_e3_bs16

Reads train/val/test documents from Supabase (service key). For each run it:
  * seeds Python/NumPy/torch (+ Trainer seed & data_seed),
  * keeps the best epoch by validation macro-F1 (load_best_model_at_end),
  * scores val and test, adds 95% percentile-bootstrap CIs to every metric,
  * computes the PAIRED-bootstrap improvement over the zero-shot baseline (test macro-F1),
  * writes the Trainer log_history to training_logs/<name>.json (commit these),
  * saves the checkpoint under artifacts/<name>/ and inserts an `experiments` row.
Finally writes reports/sweep_results.json (used by the behavioral beat-baseline test).
Then run `python -m training.publish_best` to deploy the winner.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from api.config import load_config
from shared.metrics import accuracy, bootstrap_ci, macro_f1, paired_delta_ci
from shared.scenario import CLASS_NAMES, LABEL_DESCRIPTIONS, N_CLASSES

ROOT = Path(__file__).resolve().parent.parent
LOGS, ARTIFACTS, REPORTS = ROOT / "training_logs", ROOT / "artifacts", ROOT / "reports"


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def metric_block(prefix: str, y, pred, bcfg: dict) -> dict:
    out = {}
    for name, fn in (("macro_f1", macro_f1), ("accuracy", accuracy)):
        p, lo, hi = bootstrap_ci(y, pred, fn, N_CLASSES, bcfg["n_boot"], bcfg["alpha"], bcfg["seed"])
        out.update({f"{prefix}_{name}": p, f"{prefix}_{name}_ci_low": lo, f"{prefix}_{name}_ci_high": hi})
    return out


def mean_latency_ms(predict_fn, texts, n=100) -> float:
    sample = texts[:n]
    predict_fn(sample[0])  # warm-up
    t0 = time.perf_counter()
    for t in sample:
        predict_fn(t)
    return (time.perf_counter() - t0) / len(sample) * 1000.0


def run_zero_shot(cfg, data, db):
    from api.inference import ZeroShotPredictor

    inf = cfg["inference"]
    zs = ZeroShotPredictor(cfg["base_model"], CLASS_NAMES, LABEL_DESCRIPTIONS,
                           inf["max_len"], inf["zero_shot_temperature"])
    preds = {s: np.asarray(zs.predict_many(data[s]["texts"])) for s in ("val", "test")}
    row = {
        "name": "zero_shot_baseline", "kind": "zero_shot", "base_model": cfg["base_model"],
        "dataset_name": cfg["dataset"]["hf_name"], "seed": None,
        "hyperparams": {"method": "cosine similarity to label descriptions",
                        "temperature": inf["zero_shot_temperature"], "descriptions": LABEL_DESCRIPTIONS},
        "n_train": len(data["train"]["texts"]), "n_val": len(data["val"]["texts"]),
        "n_test": len(data["test"]["texts"]), "train_seconds": 0.0, "git_sha": git_sha(),
        "eval_latency_ms": mean_latency_ms(zs.predict, data["test"]["texts"]),
        "n_params": sum(p.numel() for p in zs.model.parameters()),
        **metric_block("val", data["val"]["labels"], preds["val"], cfg["bootstrap"]),
        **metric_block("test", data["test"]["labels"], preds["test"], cfg["bootstrap"]),
    }
    return db.insert_experiment(row), preds["test"]


def run_finetune(cfg, hp, data, zs_test_pred, db):
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    seed = hp["seed"]
    set_seed(seed)
    torch.use_deterministic_algorithms(False)  # CPU ops used here are deterministic given the seed
    max_len = cfg["inference"]["max_len"]
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["base_model"], num_labels=N_CLASSES,
        id2label=dict(enumerate(CLASS_NAMES)), label2id={n: i for i, n in enumerate(CLASS_NAMES)})
    if hp["freeze_encoder"]:
        for p in model.base_model.parameters():
            p.requires_grad = False

    class DS(torch.utils.data.Dataset):
        def __init__(self, split):
            self.enc = tok(data[split]["texts"], truncation=True, max_length=max_len)
            self.labels = data[split]["labels"]
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, i):
            item = {k: v[i] for k, v in self.enc.items()}
            item["labels"] = int(self.labels[i])
            return item

    def compute_metrics(ev):
        pred = ev.predictions.argmax(-1)
        return {"macro_f1": macro_f1(ev.label_ids, pred, N_CLASSES),
                "accuracy": accuracy(ev.label_ids, pred)}

    out_dir = ARTIFACTS / hp["name"]
    args = TrainingArguments(
        output_dir=str(out_dir / "trainer_tmp"), num_train_epochs=hp["epochs"],
        per_device_train_batch_size=hp["batch_size"], per_device_eval_batch_size=64,
        learning_rate=hp["lr"], weight_decay=hp["weight_decay"], warmup_ratio=hp["warmup_ratio"],
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
        logging_steps=20, seed=seed, data_seed=seed, report_to="none", disable_tqdm=True)
    trainer = Trainer(model=model, args=args, train_dataset=DS("train"), eval_dataset=DS("val"),
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)

    t0 = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - t0

    preds = {s: trainer.predict(DS(s)).predictions.argmax(-1) for s in ("val", "test")}
    model.save_pretrained(out_dir / "best")
    tok.save_pretrained(out_dir / "best")

    from api.inference import FineTunedPredictor
    ft = FineTunedPredictor(str(out_dir / "best"), CLASS_NAMES, max_len)
    latency = mean_latency_ms(ft.predict, data["test"]["texts"])

    d, dlo, dhi = paired_delta_ci(data["test"]["labels"], preds["test"], zs_test_pred, macro_f1,
                                  N_CLASSES, cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["alpha"],
                                  cfg["bootstrap"]["seed"])
    log = trainer.state.log_history
    (LOGS / f"{hp['name']}.json").write_text(json.dumps(
        {"config": hp, "base_model": cfg["base_model"], "log_history": log}, indent=2))
    row = {
        "name": hp["name"], "kind": "fine_tune", "base_model": cfg["base_model"],
        "dataset_name": cfg["dataset"]["hf_name"], "seed": seed, "hyperparams": hp,
        "n_train": len(data["train"]["texts"]), "n_val": len(data["val"]["texts"]),
        "n_test": len(data["test"]["texts"]),
        **metric_block("val", data["val"]["labels"], preds["val"], cfg["bootstrap"]),
        **metric_block("test", data["test"]["labels"], preds["test"], cfg["bootstrap"]),
        "delta_f1": d, "delta_f1_ci_low": dlo, "delta_f1_ci_high": dhi,
        "train_seconds": train_seconds, "eval_latency_ms": latency,
        "n_params": sum(p.numel() for p in model.parameters()),
        "trainer_log": log, "git_sha": git_sha(),
    }
    return db.insert_experiment(row)


def load_splits(db) -> dict:
    data = {}
    for s in ("train", "val", "test"):
        docs = db.fetch_documents(split=s)
        if not docs:
            raise SystemExit(f"No '{s}' documents in Supabase. Run: python -m training.prepare_data")
        data[s] = {"texts": [d["text"] for d in docs], "labels": [d["label"] for d in docs]}
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="run just this config name (plus the baseline if absent)")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    from api import db

    cfg = load_config()
    LOGS.mkdir(exist_ok=True); ARTIFACTS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    data = load_splits(db)
    print({s: len(v["texts"]) for s, v in data.items()})

    zs_row, zs_test_pred = run_zero_shot(cfg, data, db)
    print(f"zero-shot  test macro-F1 = {zs_row['test_macro_f1']:.3f}")
    results = [zs_row]
    for hp in cfg["sweep"]:
        if args.only and hp["name"] != args.only:
            continue
        row = run_finetune(cfg, hp, data, zs_test_pred, db)
        results.append(row)
        print(f"{hp['name']:<22} val F1={row['val_macro_f1']:.3f}  test F1={row['test_macro_f1']:.3f}  "
              f"Δ vs zero-shot={row['delta_f1']:+.3f} [{row['delta_f1_ci_low']:+.3f}, {row['delta_f1_ci_high']:+.3f}]")

    slim = [{k: v for k, v in r.items() if k != "trainer_log"} for r in results]
    (REPORTS / "sweep_results.json").write_text(json.dumps(slim, indent=2, default=str))
    print("wrote reports/sweep_results.json  -> next: python -m training.publish_best")


if __name__ == "__main__":
    main()
