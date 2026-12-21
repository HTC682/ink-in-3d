import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr

from local import curve, frame, load_model, normalize
from scan import save
from volume import RADIUS


class Native(unittest.TestCase):
    def test_wrong_checkpoint(self):
        with TemporaryDirectory() as root:
            (Path(root) / "reader-v4.pth").write_bytes(b"not the public model")
            with self.assertRaisesRegex(ValueError, "reader-v4.pth"):
                load_model(root, "cpu")

    def test_uniform(self):
        a = np.full((256,) * 3, 91, dtype="u1")
        mat, _ = frame(a)
        d = np.arange(-72, 73, 6, dtype="f")
        h = curve(a, mat, d)
        np.testing.assert_array_equal(h, np.broadcast_to(d[:, None, None], h.shape))
        self.assertFalse(normalize(a[:17, :128, :128]).any())

    def test_zarr_offset_and_no_overwrite(self):
        rng = np.random.default_rng(3)
        data = rng.integers(0, 256, (84, 64, 69), dtype="u1")
        center = (slice(128 - RADIUS, 128 + RADIUS),) * 3

        def echo(c):
            return c[center] / 255, np.ones(c[center].shape, "f")

        with TemporaryDirectory() as root:
            dest = Path(root) / "out.zarr"
            raw = zarr.open_array(
                str(Path(root) / "input"),
                mode="w",
                shape=data.shape,
                chunks=(32, 32, 32),
                dtype="u1",
            )
            raw[:] = data
            save(raw, dest, echo, 59, 78)
            with self.assertRaises(FileExistsError):
                save(raw, dest, echo, 2, 3)
            out = zarr.open_array(str(dest), mode="r")
            self.assertTrue(out.attrs["complete"])
            self.assertEqual(out.attrs["origin_zyx"], [59, 0, 0])
            np.testing.assert_array_equal(data[59:78], out[:])

    def test_partial(self):
        with TemporaryDirectory() as root:
            dest = Path(root) / "out.zarr"
            data = np.zeros((3, 2, 1), "u1")
            with self.assertRaises(ValueError):
                save(data, dest, None, -1, 3)
            self.assertFalse(dest.exists())

            def bad(cube):
                raise RuntimeError()

            with self.assertRaises(RuntimeError):
                save(data, dest, bad, 0, 3)
            self.assertFalse(zarr.open_array(str(dest), mode="r").attrs["complete"])
