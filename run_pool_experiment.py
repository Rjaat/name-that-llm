"""Evaluate a bounded, provenance-filtered sample of the public training pool."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from run_baseline import LABELS, grouped_cv

FLAGS = (
    "flag_kb_proxy_after_ruling", "flag_gemini37_routing_risk",
    "flag_near_train_prompt", "flag_train_prompt_regen",
)
TOKEN = re.compile(r"\w+")
WORD_WINDOW = 13


def tokens(text):
    return TOKEN.findall(text.casefold())


def windows(words):
    return zip(*(words[offset:] for offset in range(WORD_WINDOW)))


def sample_pool(path, train, per_label):
    columns = ["text", "model", "gen_route", "gen_served_model", "source_license", *FLAGS]
    pool = pd.read_parquet(path, columns=columns)
    licenses = {
        "Attribution 4.0 International (CC BY 4.0)", "CC BY-SA 4.0",
        "CC-BY-SA-4.0", "CC0-1.0", "CC BY 4.0",
    }
    eligible = pool.loc[
        pool.model.isin(LABELS)
        & pool.text.notna()
        & pool.source_license.isin(licenses)
        & pool.gen_route.fillna("").str.strip().ne("")
        & pool.gen_served_model.fillna("").str.rsplit("/", n=1).str[-1].eq(pool.model)
        & ~pool[list(FLAGS)].fillna(True).any(axis=1),
        ["text", "model"],
    ]
    official = [tokens(text) for text in train.text]
    official_windows = {window for words in official for window in windows(words)}
    seen = {" ".join(words) for words in official}
    selected = []
    counts = {}
    for label, group in eligible.groupby("model"):
        counts[label] = 0
        for text in group.text.sample(frac=1, random_state=20261214):
            words = tokens(text)
            normalized = " ".join(words)
            if not words or normalized in seen or any(w in official_windows for w in windows(words)):
                continue
            seen.add(normalized)
            selected.append((text, label))
            counts[label] += 1
            if counts[label] == per_label:
                break
    audit = {
        "pool_rows": len(pool),
        "eligible_rows_before_overlap_checks": len(eligible),
        "selected_by_label": {label: counts.get(label, 0) for label in LABELS},
    }
    return pd.DataFrame(selected, columns=["text", "model"]), audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--per-label", type=int, default=250)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.per_label < 1:
        parser.error("--per-label must be positive")
    train = pd.read_csv(args.train)
    external, audit = sample_pool(args.pool, train, args.per_label)
    if external.empty:
        raise ValueError("No public passages passed the pool filters")
    with args.pool.open("rb") as stream:
        audit["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    print(json.dumps(audit, indent=2))
    metrics = grouped_cv(train, external=external)
    report = json.dumps({"pool": audit, "metrics": metrics}, indent=2)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
