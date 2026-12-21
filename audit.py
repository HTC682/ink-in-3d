"""Recompute the surface statistics from saved samples, without a model or CT scan."""

from pathlib import Path

import numpy as np


def average_precision(y, score):
    """Non-interpolated AP at each distinct threshold, including ties."""
    if not y.any():
        return float("nan")
    order = np.argsort(-score)
    ranked = score[order]
    ends = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]), len(order) - 1]
    hits = y[order].cumsum()[ends]
    precision = hits / (ends + 1)
    return float(precision @ np.diff(hits, prepend=0) / hits[-1])


def evaluate(label, known, scores):
    if label.shape != known.shape or scores.shape != (3, *label.shape):
        raise ValueError("Inconsistent grid shapes")
    y = label[known]
    planes = scores[:, known]
    if not np.isfinite(planes).all() or np.any((planes < 0) | (planes > 1)):
        raise ValueError("Expected finite scores in [0, 1]")
    center, minus, plus = planes
    side = (minus[y] + plus[y]) / 2
    return np.array(
        [
            *(average_precision(y, s) for s in planes),
            (center[y] > side).mean(),
            (center[y] - side).mean(),
        ]
    )


def main():
    samples = sorted(Path(__file__).parent.glob("PHerc*.npz"))
    if len(samples) != 3:
        raise ValueError("Expected three sample archives")
    results = {"plain": [], "contrast": []}
    print(
        "surface   eligible   ink    variant     AP0     AP-12   AP+12   higher   margin"
    )
    for path in samples:
        with np.load(path, allow_pickle=False) as record:
            y, mask = record["label"], record["known"]
            for name, rows in results.items():
                metrics = evaluate(y, mask, record[name])
                rows.append(metrics)
                print(
                    f"{path.stem:<11} {mask.sum():>6} {y[mask].sum():>6} {name:>9}",
                    *(f"{v:.5f}" for v in metrics),
                )
    for name, rows in results.items():
        print(
            f"{'Equal panel weight':24} {name:>9}",
            *(f"{x:.5f}" for x in np.mean(rows, 0)),
        )


if __name__ == "__main__":
    main()
