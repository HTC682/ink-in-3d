import unittest

import numpy as np

from volume import RADIUS, block, render


class BlendTests(unittest.TestCase):
    def setUp(self):
        self.v = np.random.default_rng(1234).integers(
            0, 256, (142, 69, 156), dtype="u1"
        )

    def test_single_crop_edges(self):
        q = block(self.v, (5, 39, 89))
        self.assertEqual(q.shape, (256,) * 3)
        np.testing.assert_array_equal(q[123:, 89:158, 39:195], self.v[:133])
        self.assertFalse(q[:123].any())
        self.assertFalse(q[:, :, 195:].any())

    def test_identity(self):
        t = np.linspace(0.01, 1, 2 * RADIUS, dtype="f")
        w = t[:, None, None] * t[None, :, None] * t[None, None, :]

        def local(a):
            b = a[(slice(128 - RADIUS, 128 + RADIUS),) * 3]
            return b.astype("f") / 255, w

        for lo, hi, group in [
            (0, len(self.v), 12),
            (27, 140, 1),
            (94, 95, 3),
            (61, 66, 2),
        ]:
            result = np.empty_like(self.v[lo:hi])
            render(self.v, local, result, lo, hi, group)
            np.testing.assert_array_equal(result, self.v[lo:hi])

    def test_thin_slab(self):
        shape = (2 * RADIUS,) * 3
        volume = np.ones((300, 4, 4), dtype="u1")
        calls = []

        def local(cube):
            calls.append(1)
            return np.ones(shape, "f"), np.ones(shape, "f")

        out = np.zeros((2, 4, 4), "u1")
        render(volume, local, out, 191, 193)
        self.assertEqual(len(calls), 1)
        self.assertTrue(np.all(out == 255))

    def test_no_weight(self):
        shape = (2 * RADIUS,) * 3
        with self.assertRaises(ArithmeticError):
            render(
                self.v,
                lambda a: (np.zeros(shape), np.zeros(shape)),
                np.empty_like(self.v[:1]),
                0,
                1,
            )


if __name__ == "__main__":
    unittest.main()
