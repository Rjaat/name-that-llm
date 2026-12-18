"""Offline honest-encoder submission: locally trained DeBERTa fold ensembles
blended with an in-kernel TF-IDF+LogReg model and Sinkhorn balancing.

Recipe validated on leave-prompt-out OOF (GroupKFold by prompt_id):
  e12 alone 0.3060 | e20 alone 0.3323 | tfidf alone 0.3278 |
  0.8*tfidf + 0.1*e12 + 0.1*e20 + Sinkhorn(20) -> 0.3805 balanced accuracy.

Dataset meraaz/ntl-deberta-folds layout:
  ntl-deberta-folds/meta.json          {"runs": {"e12": 0.1, "e20": 0.1},
                                        "tfidf_weight": 0.8, "sinkhorn_iters": 20}
  ntl-deberta-folds/<run>/fold0..N/    transformers checkpoints

Requires: Kaggle GPU, competition data. No internet.
"""

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA = Path("/kaggle/input/competitions/name-that-llm")
OUTPUT = Path("/kaggle/working/submission.parquet")
DEFAULT_TFIDF_WEIGHT = 0.8
DEFAULT_SINKHORN_ITERS = 20
MAX_LEN = 512


def sinkhorn(probs, n_iter):
    """Soft projection toward uniform class marginals (balanced-acc aligned)."""
    if n_iter <= 0:
        return probs
    n = probs.shape[0]
    p = np.clip(probs, 1e-12, None)
    p = p / p.sum(1, keepdims=True)
    for _ in range(n_iter):
        p = p / np.clip(p.sum(0), 1e-12, None)
        p = p / n
        p = p / np.clip(p.sum(1, keepdims=True), 1e-12, None)
    return p / p.sum(1, keepdims=True)


def find_dataset_root():
    """Locate the fold-checkpoint dataset; returns (root, meta) or raises."""
    candidates = []
    for meta_path in Path("/kaggle/input").rglob("meta.json"):
        root = meta_path.parent
        if any(child.is_dir() and next(child.glob("fold*"), None) for child in root.iterdir()):
            candidates.append(root)
    if len(candidates) != 1:
        raise RuntimeError(f"Expected exactly one fold-checkpoint dataset, found {len(candidates)}")
    root = candidates[0]
    meta_path = root / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    return root, meta


def load_model(path):
    try:  # transformers v5 uses dtype=, v4 uses torch_dtype=
        return AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, dtype=torch.float32,
            attn_implementation="eager",
        )
    except TypeError:
        return AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, torch_dtype=torch.float32,
            attn_implementation="eager",
        )


def checkpoint_probabilities(path, passages, labels):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = load_model(path).to("cuda").eval()
    id2label = {int(i): l for i, l in model.config.id2label.items()}
    names = [id2label[i] for i in sorted(id2label)]
    if sorted(names) != labels:
        raise ValueError(f"Unexpected label map for {path.name}")
    columns = [names.index(label) for label in labels]
    batches = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for start in range(0, len(passages), 32):
            batch = tokenizer(
                passages[start:start + 32], padding=True, truncation=True,
                max_length=MAX_LEN, return_tensors="pt",
            ).to("cuda")
            logits = model(**batch).logits.float()
            batches.append(logits.softmax(dim=-1).cpu().numpy()[:, columns])
    result = np.concatenate(batches)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run_probabilities(root, run, passages, labels):
    folds = sorted(root.joinpath(run).glob("fold*"))
    if len(folds) < 2:
        raise RuntimeError(f"Run '{run}': expected >=2 fold checkpoints, found {len(folds)}")
    probs = np.mean([checkpoint_probabilities(f, passages, labels) for f in folds], axis=0)
    if probs.shape != (len(passages), len(labels)) or not np.isfinite(probs).all():
        raise ValueError(f"Invalid probabilities for run '{run}'")
    print(f"Run '{run}': {len(folds)} folds averaged", flush=True)
    return probs


def tfidf_probabilities(train_texts, train_labels, test_texts, labels):
    """Char(2-5)+word(1-2) TF-IDF + LogReg, fit on ALL training rows."""
    le = LabelEncoder()
    y = le.fit_transform(train_labels)
    if sorted(le.classes_) != labels:
        raise ValueError("TF-IDF label set mismatch")
    char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True,
                           min_df=2, max_features=100_000)
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                           min_df=2, max_features=100_000)
    x_train = hstack([char.fit_transform(train_texts), word.fit_transform(train_texts)])
    x_test = hstack([char.transform(test_texts), word.transform(test_texts)])
    clf = LogisticRegression(C=10.0, max_iter=1500)
    clf.fit(x_train, y)
    probs = clf.predict_proba(x_test)
    columns = [list(le.classes_).index(label) for label in labels]
    return probs[:, columns]


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This inference kernel needs a Kaggle GPU")
    train = pd.read_csv(DATA / "train.csv")
    labels = sorted(train.model.unique())
    test = pd.read_csv(DATA / "test.csv", dtype={"id": str})
    if len(labels) != 18 or test.empty or test[["id", "text"]].isna().any().any():
        raise ValueError("Unexpected competition data")
    if test.id.duplicated().any():
        raise ValueError("Test IDs must be unique")

    root, meta = find_dataset_root()
    runs = meta.get("runs", {})
    if not runs:
        runs = {d.name: 1.0 / max(1, len([c for c in root.iterdir() if c.is_dir()]))
                for d in root.iterdir() if d.is_dir()}
    tfidf_weight = float(meta.get("tfidf_weight", DEFAULT_TFIDF_WEIGHT))
    sink_iters = int(meta.get("sinkhorn_iters", DEFAULT_SINKHORN_ITERS))

    passages = test.text.tolist()
    scores = np.zeros((len(test), len(labels)))
    for run, weight in runs.items():
        scores += float(weight) * run_probabilities(root, run, passages, labels)
    scores += tfidf_weight * tfidf_probabilities(
        train.text.tolist(), train.model.tolist(), passages, labels)

    total = sum(float(w) for w in runs.values()) + tfidf_weight
    if abs(total - 1.0) > 1e-6:
        scores /= total  # tolerate weights that do not sum to 1
    balanced = sinkhorn(scores, sink_iters)
    winners = np.asarray(labels)[balanced.argmax(axis=1)]

    frame = pd.DataFrame({"id": test.id, "model": winners})
    if not frame.model.isin(labels).all() or len(frame) != len(test):
        raise ValueError("Submission validation failed")
    frame.to_parquet(OUTPUT, index=False)
    print(f"Wrote {len(frame)} rows to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
