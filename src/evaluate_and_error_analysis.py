"""Step 5: Unified evaluation, confusion matrix plots, and error analysis.

Compares TF-IDF baseline against fine-tuned DistilBERT on the frozen 10,000-review
test set, exports 30 high-confidence misclassified reviews for manual pattern tagging
(sarcasm, mixed sentiment, truncation), checks accuracy by review-length bucket, and
cross-tabulates errors against 7 LDA topics to connect with the legacy R analysis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import confusion_matrix

from src.prepare_data import load_imdb_dataframe


def save_confusion_matrix_plot(
    y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_lda_topic_error_audit(
    test_df: pd.DataFrame, n_topics: int = 7, seed: int = 42
) -> tuple[pd.DataFrame, list[dict]]:
    """Fit a 7-topic LDA model on test reviews and measure error rate per topic."""
    vec = CountVectorizer(max_features=3000, stop_words="english", min_df=10)
    dtm = vec.fit_transform(test_df["text"])
    lda = LatentDirichletAllocation(
        n_components=n_topics, random_state=seed, learning_method="batch", max_iter=15
    )
    doc_topics = lda.fit_transform(dtm)
    feature_names = vec.get_feature_names_out()

    topic_words = []
    for idx, comp in enumerate(lda.components_):
        top_terms = [feature_names[i] for i in comp.argsort()[-8:][::-1]]
        topic_words.append({"topic_id": idx, "top_terms": ", ".join(top_terms)})

    audit_df = test_df.copy()
    audit_df["dominant_topic"] = doc_topics.argmax(axis=1)

    topic_stats = (
        audit_df.groupby("dominant_topic")
        .agg(
            review_count=("y_true", "size"),
            actual_pos_rate=("y_true", "mean"),
            baseline_acc=("baseline_correct", "mean"),
            distilbert_acc=("distilbert_correct", "mean"),
        )
        .reset_index()
    )
    topic_meta = pd.DataFrame(topic_words)
    merged = topic_stats.merge(
        topic_meta, left_on="dominant_topic", right_on="topic_id"
    ).drop(columns=["topic_id"])
    return merged, topic_words


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate models and run error analysis.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("results/baseline"))
    parser.add_argument(
        "--distilbert-run-dir",
        type=Path,
        default=Path("results/distilbert/seed_42_len_256"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/analysis"))
    parser.add_argument("--n-error-samples", type=int, default=30)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    df = load_imdb_dataframe(Path(cfg["data"]["raw_csv"]))
    base_npz = np.load(args.baseline_dir / "test_predictions.npz")
    db_npz = np.load(args.distilbert_run_dir / "test_predictions.npz")

    if not np.array_equal(base_npz["indices"], db_npz["indices"]):
        raise ValueError("Baseline and DistilBERT test indices do not match!")

    test_indices = base_npz["indices"]
    test_df = df.iloc[test_indices].copy().reset_index(drop=True)
    test_df["row_index"] = test_indices
    test_df["word_count"] = test_df["text"].str.split().str.len()
    test_df["y_true"] = base_npz["y_true"]
    test_df["baseline_pred"] = base_npz["y_pred"]
    test_df["baseline_prob"] = base_npz["y_prob"]
    test_df["distilbert_pred"] = db_npz["y_pred"]
    test_df["distilbert_prob"] = db_npz["y_prob"]
    test_df["baseline_correct"] = (test_df["baseline_pred"] == test_df["y_true"]).astype(int)
    test_df["distilbert_correct"] = (test_df["distilbert_pred"] == test_df["y_true"]).astype(int)
    test_df["distilbert_confidence"] = np.where(
        test_df["distilbert_pred"] == 1,
        test_df["distilbert_prob"],
        1.0 - test_df["distilbert_prob"],
    )

    # 1. Confusion matrices
    save_confusion_matrix_plot(
        test_df["y_true"],
        test_df["baseline_pred"],
        "TF-IDF + Logistic Regression (Test Set)",
        args.output_dir / "cm_baseline.png",
    )
    save_confusion_matrix_plot(
        test_df["y_true"],
        test_df["distilbert_pred"],
        "Fine-Tuned DistilBERT (Test Set)",
        args.output_dir / "cm_distilbert.png",
    )

    # 2. Agreement / Disagreement breakdown
    disagreement = {
        "both_correct": int(((test_df["baseline_correct"] == 1) & (test_df["distilbert_correct"] == 1)).sum()),
        "distilbert_fixed_baseline_error": int(((test_df["baseline_correct"] == 0) & (test_df["distilbert_correct"] == 1)).sum()),
        "baseline_beat_distilbert": int(((test_df["baseline_correct"] == 1) & (test_df["distilbert_correct"] == 0)).sum()),
        "both_wrong": int(((test_df["baseline_correct"] == 0) & (test_df["distilbert_correct"] == 0)).sum()),
    }

    # 3. Review length bucket analysis (checks 256-token truncation impact)
    test_df["length_bucket"] = pd.cut(
        test_df["word_count"],
        bins=[0, 100, 200, 350, 10000],
        labels=["<=100w", "101-200w", "201-350w", ">350w (likely truncated)"],
    )
    length_audit = (
        test_df.groupby("length_bucket", observed=False)
        .agg(
            count=("y_true", "size"),
            baseline_acc=("baseline_correct", "mean"),
            distilbert_acc=("distilbert_correct", "mean"),
        )
        .reset_index()
    )
    length_audit.to_csv(args.output_dir / "length_bucket_audit.csv", index=False)

    # 4. LDA 7-topic error audit (bridging original R project's horror/plot-criticism finding)
    topic_audit, _ = run_lda_topic_error_audit(
        test_df, n_topics=7, seed=cfg["data"]["random_seed"]
    )
    topic_audit.to_csv(args.output_dir / "lda_topic_error_audit.csv", index=False)

    # 5. Export top-N high-confidence DistilBERT errors for qualitative review
    errors = test_df[test_df["distilbert_correct"] == 0].sort_values(
        "distilbert_confidence", ascending=False
    )
    sample_errors = errors.head(args.n_error_samples)[
        [
            "row_index",
            "word_count",
            "y_true",
            "baseline_pred",
            "distilbert_pred",
            "distilbert_confidence",
            "text",
        ]
    ].copy()
    sample_errors["manual_error_tag"] = ""  # Fill: sarcasm / mixed / truncation / label_noise
    sample_errors.to_csv(args.output_dir / "distilbert_error_samples.csv", index=False)

    summary = {
        "disagreement_matrix": disagreement,
        "length_bucket_audit_csv": str(args.output_dir / "length_bucket_audit.csv"),
        "lda_topic_audit_csv": str(args.output_dir / "lda_topic_error_audit.csv"),
        "error_samples_csv": str(args.output_dir / "distilbert_error_samples.csv"),
    }
    with (args.output_dir / "error_analysis_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("Error analysis complete:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
