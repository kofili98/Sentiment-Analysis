"""Step 1: Leak-free TF-IDF + Logistic Regression baseline in Python.

Fits TF-IDF strictly on the training split (fixing the full-corpus leakage present
in the legacy R scripts), evaluates on the frozen 10,000-review test set, and logs
training time, model footprint, and CPU inference latency for fair comparison.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.prepare_data import load_imdb_dataframe


def benchmark_single_request_latency(
    pipeline: Pipeline, texts: list[str], n_samples: int = 200
) -> dict[str, float]:
    """Measure single-review CPU inference latency (P50 / P95 / P99 in ms)."""
    latencies_ms = []
    for text in texts[:n_samples]:
        t0 = time.perf_counter()
        pipeline.predict_proba([text])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(latencies_ms)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train leak-free TF-IDF baseline.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/baseline"))
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_imdb_dataframe(Path(cfg["data"]["raw_csv"]))
    with Path(cfg["data"]["splits_file"]).open("r", encoding="utf-8") as fh:
        splits = json.load(fh)["splits"]

    # Combine train + val for classical linear model (or evaluate val separately if tuning C)
    train_idx = splits["train"] + splits["val"]
    test_idx = splits["test"]

    X_train, y_train = df.iloc[train_idx]["text"].tolist(), df.iloc[train_idx]["label"].to_numpy()
    X_test, y_test = df.iloc[test_idx]["text"].tolist(), df.iloc[test_idx]["label"].to_numpy()

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=cfg["baseline"]["max_features"],
                    ngram_range=tuple(cfg["baseline"]["ngram_range"]),
                    sublinear_tf=True,
                    stop_words="english",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=cfg["baseline"]["C"],
                    max_iter=cfg["baseline"]["max_iter"],
                    random_state=cfg["data"]["random_seed"],
                ),
            ),
        ]
    )

    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    t_inf = time.perf_counter()
    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    batch_infer_seconds = time.perf_counter() - t_inf

    model_path = args.output_dir / "tfidf_logreg.pkl"
    with model_path.open("wb") as fh:
        pickle.dump(pipeline, fh)

    latency = benchmark_single_request_latency(pipeline, X_test)
    cm = confusion_matrix(y_test, preds).tolist()

    metrics = {
        "model": "TF-IDF + Logistic Regression (Python, leak-free)",
        "train_samples": len(train_idx),
        "test_samples": len(test_idx),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "confusion_matrix": cm,
        "train_time_sec": round(train_seconds, 2),
        "test_batch_infer_sec": round(batch_infer_seconds, 3),
        "test_throughput_req_per_sec": round(len(test_idx) / max(batch_infer_seconds, 1e-6), 1),
        "single_request_latency_cpu": latency,
        "artifact_size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
    }

    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    np.savez(
        args.output_dir / "test_predictions.npz",
        indices=np.array(test_idx),
        y_true=y_test,
        y_pred=preds,
        y_prob=probs,
    )

    print("Baseline complete:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
