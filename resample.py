"""Evaluate a completed scan.py output. This module never runs a model."""

import argparse
from pathlib import Path

import numpy as np
import zarr
from scipy.ndimage import map_coordinates

from audit import evaluate


def sample(box, record):
    if tuple(record["stop"] - record["origin"]) != box.shape or box.dtype != np.uint8:
        raise ValueError("Expected the uint8 evaluation box")
    rows = []
    for d in (0, -12, 12):
        xyz = record["xyz"] + d * record["normal"]
        where = xyz[..., ::-1] - record["origin"]
        if not np.all((where >= 0) & (where <= np.array(box.shape) - 1)):
            raise ValueError("Points outside the evaluation box")
        v = map_coordinates(box, np.moveaxis(where, -1, 0), output="f", order=1)
        rows.append(v / 255)
    return np.stack(rows)


def compare(output, record):
    if not output.attrs["complete"]:
        raise ValueError("Score volume is incomplete")
    offset = np.array(output.attrs["origin_zyx"])
    a, b = record["origin"] - offset, record["stop"] - offset
    if np.any(a < 0) or np.any(b > output.shape):
        raise ValueError("Score volume must contain the whole evaluation box")
    box = output[tuple(slice(i, j) for i, j in zip(a, b))]
    scores = sample(box, record)
    delta = np.abs(scores - record["contrast"])
    print("mean and max absolute difference", delta.mean(), delta.max())
    print("metrics", evaluate(record["label"], record["known"], scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with np.load(args.archive, allow_pickle=False) as row:
        compare(zarr.open_array(str(args.scores), mode="r"), row)
