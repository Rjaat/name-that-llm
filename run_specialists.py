"""Test family-specific reranking on prompt-disjoint validation folds."""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from run_baseline import features

FAMILIES = {
    "Flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "GPT": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
}


def rerank(x_fit, y_fit, x_val, baseline, labels):
    """Only reconsider predictions already assigned to this family."""
    result = baseline.copy()
    train = np.isin(y_fit, labels)
    routed = np.isin(baseline, labels)
    if routed.any():
        specialist = LinearSVC(C=0.25, class_weight="balanced", random_state=42)
        specialist.fit(x_fit[train], y_fit[train])
        result[routed] = specialist.predict(x_val[routed])
    return result


def evaluate(data):
    labels = data.model.to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261213)
    for fold, (train, valid) in enumerate(splitter.split(data.text, labels, data.prompt_id.astype(str))):
        vectorizer = features("char-style")
        x = vectorizer.fit_transform(data.text.iloc[train])
        v = vectorizer.transform(data.text.iloc[valid])
        base = LinearSVC(C=0.25, class_weight="balanced", random_state=42)
        pred = base.fit(x, labels[train]).predict(v)
        truth = labels[valid]
        variants = {"base": pred}
        combined = pred.copy()
        for name, family in FAMILIES.items():
            revised = rerank(x, labels[train], v, pred, family)
            variants[name] = revised
            changed = revised != pred
            combined[changed] = revised[changed]
        variants["both"] = combined
        for name, guess in variants.items():
            yield dict(fold=fold, variant=name, score=balanced_accuracy_score(truth, guess),
                       fixes=((guess == truth) & (pred != truth)).sum(),
                       losses=((guess != truth) & (pred == truth)).sum())


if __name__ == "__main__":
    report = pd.DataFrame(evaluate(pd.read_csv("data/train.csv")))
    print(report.pivot(index="fold", columns="variant", values="score"))
    print(report.groupby("variant").agg({"score": "mean", "fixes": "sum", "losses": "sum"}))
