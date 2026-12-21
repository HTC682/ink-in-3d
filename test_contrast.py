import unittest

import numpy as np

from field import contrast


class DepthContrastTest(unittest.TestCase):
    def test_broad_and_narrow_responses(self):
        broad = np.full((9, 2, 3), 0.75, "f")
        np.testing.assert_array_equal(contrast(broad), 0.375 * np.ones_like(broad))
        peak = np.zeros_like(broad)
        peak[4] = 1
        np.testing.assert_array_equal(contrast(peak), peak)

    def test_edges_do_not_wrap(self):
        depth = np.zeros((9, 1, 1), "f")
        depth[0] = depth[-1] = 1
        depth[2] = 0.125
        scores = contrast(depth)
        self.assertEqual(float(scores[0, 0, 0]), 0.71875)
        self.assertEqual(float(scores[2, 0, 0]), 0)
        self.assertEqual(float(scores[-1, 0, 0]), 0.75)
