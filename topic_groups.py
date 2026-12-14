"""Infer shared topics from passage text for the Qwen centered head."""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer


def topic_groups(passages, threshold=0.15):
    if len(passages) < 2:
        return []
    try:
        words = TfidfVectorizer(stop_words="english", sublinear_tf=True,
                                ngram_range=(1, 2)).fit_transform(passages)
    except ValueError as exc:
        if "empty vocabulary" in str(exc):
            return []
        raise
    graph = words @ words.T
    graph.data[graph.data < threshold] = 0
    graph.eliminate_zeros()
    _, ids = connected_components(graph, directed=False)
    sizes = np.bincount(ids)
    return [np.flatnonzero(ids == i) for i in np.flatnonzero((sizes >= 2) & (sizes <= 18))]


def blend_topics(plain, projections, bias, groups):
    # Project before subtracting the group mean to avoid storing 32k features per row.
    result = plain.copy()
    for rows in groups:
        local = projections[rows]
        centered = softmax(local - local.mean(axis=0) + bias, axis=1)
        result[rows] = 0.7 * plain[rows] + 0.3 * centered
    return result
