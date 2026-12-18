"""Offline honest-encoder submission: locally trained DeBERTa-v3-base fold
ensemble blended with an in-kernel TF-IDF+LogReg model and Sinkhorn-balanced.

Recipe validated on leave-prompt-out OOF (GroupKFold by prompt_id):
  deberta alone 0.3060 | tfidf alone 0.3278 | 0.9*tfidf + 0.1*deberta +
  Sinkhorn(100) -> 0.3597 balanced accuracy.

Requires: Kaggle GPU, competition data, and the meraaz/ntl-deberta-folds
dataset (five fold checkpoints + meta.json). No internet.
"""

import gc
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
DEBERTA_WEIGHT = 0.1
SINKHORN_ITERS = 100
MAX_LEN = 512


def sinkhorn(probs, n_iter=SINKHORN_ITERS):
    """Project probabilities toward uniform class marginals (balanced-acc aligned)."""
    n = probs.shape[0]
    p = np.clip(probs, 1e-12, None)
    p = p / p.sum(1, keepdims=True)
    for _ in range(n_iter):
        p = p / np.clip(p.sum(0), 1e-12, None)
        p = p / n
        p = p / np.clip(p.sum(1, keepdims=True), 1e-12, None)
    return p / p.sum(1, keepdims=True)


def fold_checkpoints():
    roots = [p for p in Path("/kaggle/input").rglob("fold0")
             if (p / "config.json").is_file()]
    if len(roots) != 1:
        raise RuntimeError(f"Expected one fold-checkpoint dataset root, found {len(roots)}")
    root = roots[0]
    folds = sorted(root.parent.glob("fold*"))
    if len(folds) < 2:
        raise RuntimeError(f"Expected >=2 fold checkpoints under {root}, found {len(folds)}")
    return folds


def checkpoint_probabilities(path, passages, labels):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    try:  # transformers v5 uses dtype=, v4 uses torch_dtype=
        model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, dtype=torch.float32,
            attn_implementation="eager",
        )
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, torch_dtype=torch.float32,
            attn_implementation="eager",
        )
    model = model.to("cuda").eval()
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


def tfidf_probabilities(train_texts, train_labels, test_texts, labels):
    """Char(2-5)+word(1-2) TF-IDF + LogReg(C=10), fit on ALL training rows."""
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

    folds = fold_checkpoints()
    passages = test.text.tolist()
    probs = [checkpoint_probabilities(f, passages, labels) for f in folds]
    for p in probs:
        if p.shape != (len(test), len(labels)) or not np.isfinite(p).all():
            raise ValueError("Invalid fold probabilities")
    p_deberta = np.mean(probs, axis=0)
    print(f"Scored {len(test)} passages with {len(folds)} DeBERTa folds", flush=True)

    p_tfidf = tfidf_probabilities(train.text.tolist(), train.model.tolist(),
                                  passages, labels)
    if not np.isfinite(p_tfidf).all():
        raise ValueError("Invalid TF-IDF probabilities")

    blend = (1 - DEBERTA_WEIGHT) * p_tfidf + DEBERTA_WEIGHT * p_deberta
    balanced = sinkhorn(blend)
    winners = np.asarray(labels)[balanced.argmax(axis=1)]

    frame = pd.DataFrame({"id": test.id, "model": winners})
    if not frame.model.isin(labels).all() or len(frame) != len(test):
        raise ValueError("Submission validation failed")
    frame.to_parquet(OUTPUT, index=False)
    print(f"Wrote {len(frame)} rows to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
