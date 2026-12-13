#!/usr/bin/env python3
"""Prompt-grouped TF-IDF baseline for Kaggle Name That LLM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

LABELS = (
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
    "gpt-6-astra", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "claude-fable-5",
    "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "qwen3.8-max", "glm-5.3", "glm-5.3-flash",
    "kimi-k3",
)


def features(variant: str = "char-only") -> FeatureUnion:
    """Return complementary lexical and style-sensitive sparse features."""
    transformers = [
        ("word", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), min_df=2, max_df=0.995,
            sublinear_tf=True, strip_accents="unicode", max_features=120_000,
        )),
        ("char", TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=2, max_df=0.995,
            sublinear_tf=True, max_features=180_000,
        )),
    ]
    if variant == "char-only":
        return FeatureUnion([transformers[1]])
    weights = {
        "balanced": {"word": 1.0, "char": 1.0},
        "char-heavy": {"word": 0.5, "char": 1.5},
        "word-heavy": {"word": 1.5, "char": 0.5},
    }
    if variant not in weights:
        raise ValueError(f"unknown feature variant: {variant}")
    return FeatureUnion(transformers, transformer_weights=weights[variant])


def validate_frames(train: pd.DataFrame, test: pd.DataFrame) -> None:
    expected_train = {"id", "prompt_id", "text", "model"}
    expected_test = {"id", "text"}
    missing_train = expected_train - set(train.columns)
    missing_test = expected_test - set(test.columns)
    if missing_train or missing_test:
        raise ValueError(f"missing columns: train={sorted(missing_train)}, test={sorted(missing_test)}")
    if train[list(expected_train)].isna().any().any() or test[list(expected_test)].isna().any().any():
        raise ValueError("input contains null values")
    if train["id"].duplicated().any() or test["id"].duplicated().any():
        raise ValueError("input IDs must be unique")
    unknown = sorted(set(train["model"]) - set(LABELS))
    if unknown:
        raise ValueError(f"unknown training labels: {unknown}")


def grouped_cv(
    train: pd.DataFrame,
    folds: int = 5,
    variant: str = "char-only",
    c_value: float = 0.25,
) -> dict:
    """Measure generalization to unseen prompt groups."""
    groups = train["prompt_id"].astype(str)
    n_splits = min(folds, groups.nunique())
    if n_splits < 2:
        raise ValueError("at least two prompt groups are required for validation")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=20261213)
    scores: list[float] = []
    for fold, (fit_idx, val_idx) in enumerate(splitter.split(train["text"], train["model"], groups)):
        vectorizer = features(variant)
        x_fit = vectorizer.fit_transform(train.iloc[fit_idx]["text"].astype(str))
        x_val = vectorizer.transform(train.iloc[val_idx]["text"].astype(str))
        model = LinearSVC(C=c_value, class_weight="balanced")
        model.fit(x_fit, train.iloc[fit_idx]["model"])
        pred = model.predict(x_val)
        score = balanced_accuracy_score(train.iloc[val_idx]["model"], pred)
        scores.append(float(score))
        print(f"fold={fold} balanced_accuracy={score:.6f}")
    return {
        "variant": variant,
        "c": c_value,
        "fold_scores": scores,
        "mean_balanced_accuracy": float(np.mean(scores)),
        "std": float(np.std(scores)),
    }


def fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    variant: str = "char-only",
    c_value: float = 0.25,
) -> pd.DataFrame:
    vectorizer = features(variant)
    x_train = vectorizer.fit_transform(train["text"].astype(str))
    x_test = vectorizer.transform(test["text"].astype(str))
    model = LinearSVC(C=c_value, class_weight="balanced")
    model.fit(x_train, train["model"])
    return pd.DataFrame({"id": test["id"].astype(str), "model": model.predict(x_test)})


def validate_submission(submission: pd.DataFrame, test: pd.DataFrame) -> None:
    if list(submission.columns) != ["id", "model"]:
        raise ValueError("submission columns must be exactly: id, model")
    if len(submission) != len(test) or submission["id"].tolist() != test["id"].astype(str).tolist():
        raise ValueError("submission IDs must exactly match test IDs in order")
    if submission.isna().any().any() or submission["id"].duplicated().any():
        raise ValueError("submission contains nulls or duplicate IDs")
    invalid = sorted(set(submission["model"]) - set(LABELS))
    if invalid:
        raise ValueError(f"invalid predicted labels: {invalid}")


def synthetic_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for prompt in range(6):
        for index, label in enumerate(LABELS):
            rows.append({
                "id": f"train-{prompt}-{index}", "prompt_id": f"p-{prompt}",
                "text": f"Shared topic {prompt}. Signature token style_{index} repeated style_{index} conclusion.",
                "model": label,
            })
    test = pd.DataFrame([
        {"id": f"test-{index}", "text": f"New topic. Signature token style_{index} repeated style_{index} conclusion."}
        for index in range(len(LABELS))
    ])
    return pd.DataFrame(rows), test


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--variant",
        choices=("balanced", "char-only", "char-heavy", "word-heavy"),
        default="char-only",
    )
    parser.add_argument("--c", type=float, default=0.25)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    kaggle_data = Path("/kaggle/input/competitions/name-that-llm")
    data_dir = args.data_dir or (kaggle_data if kaggle_data.exists() else Path("data"))
    output_dir = args.output_dir or (Path("/kaggle/working") if Path("/kaggle").exists() else Path("outputs/baseline"))
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.self_test:
        train, test = synthetic_data()
    else:
        train, test = pd.read_csv(data_dir / "train.csv"), pd.read_csv(data_dir / "test.csv")
    validate_frames(train, test)
    if args.c <= 0:
        parser.error("--c must be positive")
    metrics = grouped_cv(train, args.folds, args.variant, args.c)
    submission = fit_predict(train, test, args.variant, args.c)
    validate_submission(submission, test)
    submission.to_parquet(output_dir / "submission.parquet", index=False)
    (output_dir / "validation_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"wrote {output_dir / 'submission.parquet'} ({len(submission)} rows)")


if __name__ == "__main__":
    # Notebook kernels inject their own command-line flags. Kaggle is detected
    # by its fixed mount point, while normal CLI execution stays strict.
    main([] if Path("/kaggle").exists() else None)

