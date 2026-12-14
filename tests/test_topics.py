import unittest

import numpy as np
from scipy.special import softmax

from topic_groups import blend_topics, topic_groups


class TopicTest(unittest.TestCase):
    def test_project_after_centering_equivalence(self):
        rng = np.random.default_rng(7)
        features = rng.normal(size=(4, 8))
        weight = rng.normal(size=(8, 3))
        bias = rng.normal(size=3)
        plain = np.full((4, 3), 1/3)
        rows = np.array([0, 2, 3])
        actual = blend_topics(plain, features @ weight, bias, [rows])
        centered = features[rows] - features[rows].mean(axis=0)
        expected = softmax(centered @ weight + bias, axis=1)
        np.testing.assert_allclose(actual[rows], 0.7 * plain[rows] + 0.3 * expected)
        np.testing.assert_array_equal(actual[1], plain[1])

    def test_groups(self):
        groups = topic_groups(["blue bird", "owl", "blue bird"])
        self.assertEqual([g.tolist() for g in groups], [[0, 2]])
        self.assertEqual(topic_groups(["owl"] * 19), [])
        self.assertEqual(topic_groups(["", ""]), [])
