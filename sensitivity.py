"""Post hoc diagnostic on the shared interior, no changes to the frozen scores."""

import csv
from pathlib import Path

import numpy as np

from audit import evaluate


def translated(label, mask, scores, step=5):
    def cropped(d):
        return np.s_[
            step + d : label.shape[0] - step + d, step + d : label.shape[1] - step + d
        ]

    keep = np.logical_and.reduce([mask[cropped(d)] for d in (-step, 0, step)])
    y = label[cropped(0)]
    for d in (-step, 0, step):
        a = scores[(slice(None), *cropped(d))]
        metrics = evaluate(y, keep, a)
        yield d, int(keep.sum()), int(y[keep].sum()), *metrics


def diagnostic():
    samples = sorted(Path(__file__).parent.glob("PHerc*.npz"))
    for path in samples:
        with np.load(path) as sample:
            for variant in ("plain", "contrast"):
                for line in translated(
                    sample["label"], sample["known"], sample[variant]
                ):
                    yield path.stem, variant, *line


if __name__ == "__main__":
    import sys

    w = csv.writer(sys.stdout)
    w.writerow(
        [
            "scroll",
            "variant",
            "offset_rc",
            "cells",
            "positive",
            "AP0",
            "APminus12",
            "APplus12",
            "higher",
            "margin",
        ]
    )
    w.writerows(diagnostic())
