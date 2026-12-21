import unittest

import numpy as np

from audit import average_precision, evaluate


class TestSamples(unittest.TestCase):
    def test_ties(self):
        y = np.array([True, False, True])
        p = np.array([0.9, 0.9, 0.1])
        self.assertAlmostEqual(average_precision(y, p), (1 / 2 + 2 / 3) / 2)
        self.assertAlmostEqual(average_precision(y, np.ones(3)), 2 / 3)
        self.assertAlmostEqual(average_precision(y, y.astype(float)), 1)

    def test_mask_and_offsets(self):
        y = np.array([[True, False, True]])
        ok = np.array([[True, True, False]])
        scores = np.array([[[0.9, 0.2, 0]], [[0.2, 0.7, 1]], [[0.4, 0.4, 0]]])
        result = evaluate(y, ok, scores)
        np.testing.assert_allclose(result, [1, 0.5, 0.5, 1, 0.6])
