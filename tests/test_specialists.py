import unittest

import numpy as np

from run_specialists import rerank


class RoutingTest(unittest.TestCase):
    def test_family_gate(self):
        train = np.array([[-2], [2], [3]])
        labels = np.array(["a", "b", "c"])
        pred = np.array(["b", "c"])
        revised = rerank(train, labels, np.array([[-2], [-2]]), pred, ["a", "b"])
        self.assertEqual(revised.tolist(), ["a", "c"])
        self.assertEqual(pred.tolist(), ["b", "c"])

    def test_empty_gate(self):
        pred = np.array(["other"])
        self.assertEqual(rerank(None, np.array([]), None, pred, ["a", "b"]).tolist(), ["other"])
