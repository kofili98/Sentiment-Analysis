"""Step 3 & 4: Fine-tune DistilBERT on IMDB with PyTorch & Hugging Face Trainer.

Supports:
- Dynamic padding via DataCollatorWithPadding
- Mixed precision (fp16) on NVIDIA T4 GPUs (or fp32 fallback on CPU)
- Validation-based best checkpoint selection (zero test-set leakage)
- Peak GPU VRAM and wall-clock training time telemetry
- Multi-seed runs to quantify variance and reproducibility
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from datasets import Dataset
from scipy.special import softmax
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.prepare_data import load_imdb_dataframe


def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    logits, labels = eval_pred
    probs = softmax(logits, axis=-1)[:, 1]
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds)),
        "roc_auc": float(roc_auc_score(labels, probs)),
    }


def train_single_seed(
    df,
    splits: dict[str, list[int]],
    cfg: dict[str, Any],
    seed: int,
    output_dir: Path,
    max_length_override: int | None = None,
) -> dict[str, Any]:
    """Run one complete fine-tuning + test evaluation cycle for a given seed."""
    set_seed(seed)
    db_cfg = cfg["distilbert"]
    model_name = db_cfg["model_name"]
    max_length = max_length_override or int(db_cfg["max_length"])
    use_cuda = torch.cuda.is_available()
    use_fp16 = bool(db_cfg.get("fp16", True)) and use_cuda

    run_dir = output_dir / f"seed_{seed}_len_{max_length}"
    run_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_batch(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    train_ds = Dataset.from_pandas(df.iloc[splits["train"]].reset_index(drop=True))
    val_ds = Dataset.from_pandas(df.iloc[splits["val"]].reset_index(drop=True))
    test_ds = Dataset.from_pandas(df.iloc[splits["test"]].reset_index(drop=True))

    train_tok = train_ds.map(tokenize_batch, batched=True, remove_columns=["text"])
    val_tok = val_ds.map(tokenize_batch, batched=True, remove_columns=["text"])
    test_tok = test_ds.map(tokenize_batch, batched=True, remove_columns=["text"])

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
    )

    train_batch_size = int(db_cfg["train_batch_size"])
    num_epochs = float(db_cfg["num_epochs"])
    total_steps = math.ceil(len(train_tok) / train_batch_size) * num_epochs
    warmup_steps = max(1, round(float(db_cfg["warmup_ratio"]) * total_steps))

    training_args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=100,
        learning_rate=float(db_cfg["learning_rate"]),
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=int(db_cfg["eval_batch_size"]),
        num_train_epochs=num_epochs,
        weight_decay=float(db_cfg["weight_decay"]),
        warmup_steps=warmup_steps,
        fp16=use_fp16,
        load_best_model_at_end=True,
        metric_for_best_model="roc_auc",
        greater_is_better=True,
        save_total_limit=1,
        seed=seed,
        data_seed=seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = "CPU"

    t0 = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - t0

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3) if use_cuda else 0.0
    )

    # Save best model & tokenizer for Step 6 serving
    best_model_dir = run_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))

    # Evaluate on frozen 10,000-review test set
    t_eval = time.perf_counter()
    test_out = trainer.predict(test_tok)
    test_infer_seconds = time.perf_counter() - t_eval

    logits = test_out.predictions
    y_true = test_out.label_ids
    y_prob = softmax(logits, axis=-1)[:, 1]
    y_pred = np.argmax(logits, axis=-1)

    metrics = {
        "model": model_name,
        "seed": seed,
        "max_length": max_length,
        "device": gpu_name,
        "fp16": use_fp16,
        "epochs": num_epochs,
        "warmup_steps": warmup_steps,
        "train_samples": len(splits["train"]),
        "val_samples": len(splits["val"]),
        "test_samples": len(splits["test"]),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "train_time_sec": round(train_seconds, 2),
        "peak_vram_gb": peak_vram_gb,
        "test_batch_infer_sec": round(test_infer_seconds, 2),
        "test_throughput_req_per_sec": round(
            len(splits["test"]) / max(test_infer_seconds, 1e-6), 1
        ),
        "best_model_dir": str(best_model_dir),
    }

    with (run_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    np.savez(
        run_dir / "test_predictions.npz",
        indices=np.array(splits["test"]),
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
    )

    print(f"Finished seed={seed} (max_length={max_length}):")
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT on frozen IMDB split.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/distilbert"))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--max-length", type=int, default=None)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    df = load_imdb_dataframe(Path(cfg["data"]["raw_csv"]))
    with Path(cfg["data"]["splits_file"]).open("r", encoding="utf-8") as fh:
        splits = json.load(fh)["splits"]

    seeds = args.seeds if args.seeds else cfg["distilbert"]["seeds"]
    all_runs = []
    for seed in seeds:
        all_runs.append(
            train_single_seed(
                df=df,
                splits=splits,
                cfg=cfg,
                seed=seed,
                output_dir=args.output_dir,
                max_length_override=args.max_length,
            )
        )

    summary = {
        "runs": all_runs,
        "mean_accuracy": round(float(np.mean([r["accuracy"] for r in all_runs])), 4),
        "std_accuracy": round(float(np.std([r["accuracy"] for r in all_runs])), 4),
        "mean_roc_auc": round(float(np.mean([r["roc_auc"] for r in all_runs])), 4),
        "mean_f1": round(float(np.mean([r["f1"] for r in all_runs])), 4),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "multi_seed_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("Multi-seed summary saved.")


if __name__ == "__main__":
    main()
