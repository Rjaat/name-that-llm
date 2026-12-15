"""Infer shared topics from passage text for the Qwen centered head."""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer


def topic_groups(passages, threshold=0.12):
    if len(passages) < 2:
        return []
    try:
        words = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(passages)
    except ValueError as exc:
        if "empty vocabulary" in str(exc):
            return []
        raise
    # Average linkage limits the effect of a single match bridging two topics.
    distances = (words @ words.T).toarray()
    np.subtract(1, distances, out=distances)
    np.maximum(distances, 0, out=distances)
    tree = linkage(squareform(distances, checks=False), method="average")
    ids = fcluster(tree, 1 - threshold, criterion="distance")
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
