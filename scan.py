"""Infer from a single 9 µm ZYX array or from a half-open z-range of it."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import zarr

from field import infer_core
from local import WEIGHTS_SHA256, load_model
from volume import render


def save(volume, destination, predict, start, stop):
    if (
        len(volume.shape) != 3
        or volume.dtype != np.uint8
        or not 0 <= start < stop <= volume.shape[0]
    ):
        raise ValueError("Expected a nonempty z interval of native ZYX uint8 CT")
    shape = (stop - start, *volume.shape[1:])
    # Reserve an empty directory atomically. Leave partial runs marked incomplete.
    destination = Path(destination)
    destination.mkdir()
    out = zarr.open_array(
        str(destination),
        mode="w-",
        shape=shape,
        chunks=(96, 192, 192),
        dtype="u1",
        zarr_format=2,
        fill_value=0,
    )
    out.attrs.update(
        {
            "axes": ["z", "y", "x"],
            "origin_zyx": [start, 0, 0],
            "source_shape": list(volume.shape),
            "score_scale": 1 / 255,
            "weights_sha256": WEIGHTS_SHA256,
            "complete": False,
        }
    )
    render(volume, predict, out, start, stop)
    out.attrs["complete"] = True
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Path to a 9 µm Zarr array, e.g. volume.zarr/0")
    parser.add_argument("destination", type=Path, help="A new Zarr array directory")
    parser.add_argument(
        "--weights", required=True, type=Path, help="Directory containing reader-v4.pth"
    )
    parser.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cpu")
    parser.add_argument("--z", type=int, nargs=2, metavar=("FIRST", "STOP"))
    arg = parser.parse_args()
    vol = zarr.open_array(arg.source, mode="r")
    start, stop = arg.z or (0, vol.shape[0])
    if arg.destination.exists():
        parser.error("Output already exists")
    predict = partial(
        infer_core, model=load_model(arg.weights, arg.device), device=arg.device
    )
    out = save(vol, arg.destination, predict, start, stop)
    print("Completed", out.shape, "at ZYX", out.attrs["origin_zyx"])


if __name__ == "__main__":
    main()
