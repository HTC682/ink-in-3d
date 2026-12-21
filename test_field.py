import unittest

import numpy as np

from field import backproject, collapse, grid


class Mapping(unittest.TestCase):
    def test_rotations(self):
        d = np.arange(-108, 109, 6, dtype="f")
        yy, xx = np.mgrid[:192, :192].astype("f") - 95.5
        bend = xx**2 * 0.0005 - 0.01 * yy
        rng = np.random.default_rng(12)
        t = grid()
        for i in range(5):
            mat = np.linalg.qr(rng.normal(size=(3, 3)))[0].astype("f")
            native = (
                mat[0, 0] * (d[:, None, None] + bend) + mat[0, 1] * yy + mat[0, 2] * xx
            )
            pred, w = backproject(mat, bend, native, d)
            ix = w.ravel() > 0
            np.testing.assert_allclose(pred.ravel()[ix], t[0, ix], atol=0.0001)
            mask = abs(t).max(0) < 48
            self.assertTrue(ix[mask].all())

    def test_reversal(self):
        d = np.arange(-108, 109, 6, dtype="f")
        p, q = np.random.default_rng(1234).random((2, len(d), 6, 6), dtype="f")
        a = collapse(p, q, d)
        b = collapse(q[::-1], p[::-1], d)
        np.testing.assert_allclose(a, b[::-1], atol=2e-6)


if __name__ == "__main__":
    unittest.main()
