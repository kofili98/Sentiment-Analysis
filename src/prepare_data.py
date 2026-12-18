"""Step 1 & 3: Data preparation, frozen stratified split, and token-length audit.

Creates a reproducible 72/8/20 (train/val/test) stratified split on the 50,000 IMDB
reviews, verifies 50:50 class balance, and optionally audits DistilBERT token-length
percentiles to quantify truncation impact at 256 vs. 512 tokens.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


HTML_TAG_RE = re.compile(r"<.*?>")
WHITESPACE_RE = re.compile(r"\s+")


def clean_html(text: str) -> str:
    """Strip HTML tags (e.g., <br />) while preserving punctuation and negation."""
    text = HTML_TAG_RE.sub(" ", str(text))
    return WHITESPACE_RE.sub(" ", text).strip()


def load_imdb_dataframe(csv_path: Path) -> pd.DataFrame:
    """Load IMDB_Dataset.csv and normalize columns to text + binary label."""
    df = pd.read_csv(csv_path)
    if "review" not in df.columns or "sentiment" not in df.columns:
        raise ValueError(
            f"Expected columns ['review', 'sentiment'], found {list(df.columns)}"
        )
    df = df[["review", "sentiment"]].copy()
    df["text"] = df["review"].map(clean_html)
    df["label"] = (df["sentiment"].str.lower().str.strip() == "positive").astype(int)
    return df[["text", "label"]]


def create_frozen_splits(
    df: pd.DataFrame,
    test_size: float = 0.20,
    val_size: float = 0.10,
    seed: int = 42,
) -> dict[str, list[int]]:
    """Create stratified train/val/test index lists with zero leakage."""
    indices = np.arange(len(df))
    labels = df["label"].to_numpy()

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=labels,
        random_state=seed,
    )
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_size,
        stratify=labels[train_val_idx],
        random_state=seed,
    )

    return {
        "train": sorted(train_idx.tolist()),
        "val": sorted(val_idx.tolist()),
        "test": sorted(test_idx.tolist()),
    }


def summarize_balance(df: pd.DataFrame, splits: dict[str, list[int]]) -> dict[str, Any]:
    """Verify exact row counts and positive-class ratios across all splits."""
    summary: dict[str, Any] = {}
    for split_name, idxs in splits.items():
        subset = df.iloc[idxs]
        pos_rate = float(subset["label"].mean())
        summary[split_name] = {
            "count": int(len(subset)),
            "positive_count": int(subset["label"].sum()),
            "negative_count": int((subset["label"] == 0).sum()),
            "positive_ratio": round(pos_rate, 4),
        }
    return summary


def audit_token_lengths(
    texts: pd.Series, model_name: str, sample_size: int = 5000, seed: int = 42
) -> dict[str, Any]:
    """Measure DistilBERT token-length percentiles to quantify truncation trade-offs."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    sample = texts.sample(n=min(sample_size, len(texts)), random_state=seed).tolist()
    encoded = tokenizer(sample, add_special_tokens=True, truncation=False)
    lengths = np.array([len(ids) for ids in encoded["input_ids"]])

    return {
        "model_name": model_name,
        "sample_size": len(sample),
        "p50_tokens": int(np.percentile(lengths, 50)),
        "p75_tokens": int(np.percentile(lengths, 75)),
        "p90_tokens": int(np.percentile(lengths, 90)),
        "p95_tokens": int(np.percentile(lengths, 95)),
        "pct_truncated_at_256": round(float((lengths > 256).mean() * 100), 2),
        "pct_truncated_at_512": round(float((lengths > 512).mean() * 100), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare frozen IMDB data splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument(
        "--audit-tokens",
        action="store_true",
        help="Run tokenizer length percentile audit (requires Hugging Face model download).",
    )
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    raw_csv = Path(cfg["data"]["raw_csv"])
    splits_file = Path(cfg["data"]["splits_file"])
    splits_file.parent.mkdir(parents=True, exist_ok=True)

    df = load_imdb_dataframe(raw_csv)
    splits = create_frozen_splits(
        df,
        test_size=cfg["data"]["test_size"],
        val_size=cfg["data"]["val_size"],
        seed=cfg["data"]["random_seed"],
    )
    balance = summarize_balance(df, splits)

    payload: dict[str, Any] = {
        "metadata": {
            "source_csv": str(raw_csv),
            "total_rows": int(len(df)),
            "random_seed": int(cfg["data"]["random_seed"]),
            "balance": balance,
        },
        "splits": splits,
    }

    if args.audit_tokens:
        payload["metadata"]["token_length_audit"] = audit_token_lengths(
            df["text"],
            model_name=cfg["distilbert"]["model_name"],
            seed=cfg["data"]["random_seed"],
        )

    with splits_file.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(f"Saved frozen splits to {splits_file}")
    print(json.dumps(payload["metadata"], indent=2))


if __name__ == "__main__":
    main()
