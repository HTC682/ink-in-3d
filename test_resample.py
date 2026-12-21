import unittest

import numpy as np

from resample import sample


class Resampling(unittest.TestCase):
    def setUp(self):
        self.box = np.indices((32, 5, 4), dtype=np.uint8)[0]
        self.record = {
            "origin": np.array([100, 200, 300]),
            "stop": np.array([132, 205, 304]),
            "xyz": np.array([[[302.0, 201.0, 114.5]]]),
            "normal": np.array([[[0.0, 0.0, 1.0]]]),
        }

    def test_axis_order_and_interpolation(self):
        values = sample(self.box, self.record)
        np.testing.assert_allclose(values[:, 0, 0] * 255, [14.5, 2.5, 26.5])

    def test_missing_halo(self):
        self.record["xyz"][0, 0, 2] = 104
        with self.assertRaises(ValueError):
            sample(self.box, self.record)
