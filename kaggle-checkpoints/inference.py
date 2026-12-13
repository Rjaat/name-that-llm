"""Offline inference with two public NTL classifiers by Kaggle user nuridudak."""

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA = Path("/kaggle/input/competitions/name-that-llm")
OUTPUT = Path("/kaggle/working/submission.parquet")
CHECKPOINTS = ("modernbert", "desklib")


def checkpoint_probabilities(path, passages, labels):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        attn_implementation="eager",
    ).to("cuda").eval()
    names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    if sorted(names) != labels:
        raise ValueError(f"Unexpected label map for {path.name}")
    columns = [names.index(label) for label in labels]
    batches = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for start in range(0, len(passages), 16):
            batch = tokenizer(
                passages[start:start + 16], padding=True, truncation=True,
                max_length=384, return_tensors="pt",
            ).to("cuda")
            logits = model(**batch).logits.float()
            batches.append(logits.softmax(dim=-1).cpu().numpy()[:, columns])
    return np.concatenate(batches)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This inference notebook needs a Kaggle GPU")
    labels = sorted(pd.read_csv(DATA / "train.csv", usecols=["model"]).model.unique())
    test = pd.read_csv(DATA / "test.csv", dtype={"id": str})
    if len(labels) != 18 or test.empty or test[["id", "text"]].isna().any().any():
        raise ValueError("Unexpected competition data")
    if test.id.duplicated().any():
        raise ValueError("Test IDs must be unique")
    roots = [path for path in Path("/kaggle/input").rglob("ntl-two-stage-encoders")
             if (path / "modernbert" / "model.safetensors").is_file()]
    if len(roots) != 1:
        raise RuntimeError(f"Expected one public encoder dataset, found {len(roots)}")
    probabilities = []
    for name in CHECKPOINTS:
        scores = checkpoint_probabilities(roots[0] / name, test.text.tolist(), labels)
        if scores.shape != (len(test), len(labels)) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid probabilities from {name}")
        probabilities.append(scores)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Scored {len(test)} passages with {name}", flush=True)
    winners = np.mean(probabilities, axis=0).argmax(axis=1)
    pd.DataFrame({"id": test.id, "model": np.asarray(labels)[winners]}).to_parquet(
        OUTPUT, index=False,
    )
    print(f"Wrote {len(test)} rows to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
