"""Optional chart. Run with Matplotlib installed in addition to NumPy."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from audit import evaluate


def main():
    root = Path(__file__).parent
    fig = plt.figure(figsize=(12, 8.9))
    fig.text(
        0.03,
        0.952,
        "Ink scores on three registered surfaces",
        size=18,
        weight="bold",
        color="#172f38",
    )
    fig.text(
        0.03,
        0.918,
        "Rows show complete evaluation panels. Darker means higher score. Blue masks cells outside the comparison.",
        size=10,
        color="#3d565f",
    )
    cmap = plt.get_cmap("Greys").with_extremes(bad="#c9e1ef")
    for col, title in enumerate(
        ("Reference ink", "Plain at surface", "Contrast at surface", "Contrast at +12")
    ):
        fig.text(
            0.03 + col * 0.238, 0.866, title, size=12, weight="bold", color="#172f38"
        )
    top = 0.852
    for key in ("PHerc0500P2", "PHerc0841", "PHerc0009B"):
        with np.load(root / (key + ".npz"), allow_pickle=False) as sample:
            y, mask = sample["label"], sample["known"]
            a, b = sample["plain"], sample["contrast"]
            plain = evaluate(y, mask, a)
            chosen = evaluate(y, mask, b)
            h, w = y.shape
            height = min(0.245, 0.226 * 12 / 8.9 * h / w)
            for j, (v, caption) in enumerate(
                zip(
                    (y, a[0], b[0], b[2]),
                    (
                        key,
                        f"AP {plain[0]:.3f}",
                        f"AP {chosen[0]:.3f}",
                        f"AP {chosen[2]:.3f}",
                    ),
                )
            ):
                left = 0.03 + j * 0.238
                ax = fig.add_axes([left, top - height, 0.226, height])
                ax.set_facecolor("#f1f5f7")
                ax.imshow(
                    np.ma.array(v.astype(float), mask=~mask),
                    interpolation="nearest",
                    cmap=cmap,
                    vmin=0,
                    vmax=1,
                )
                ax.set_axis_off()
                fig.text(
                    left,
                    top - height - 0.022,
                    caption,
                    size=10,
                    weight="bold" if j == 0 else "normal",
                    color="#185864",
                )
        top -= height + 0.058
    fig.text(
        0.03,
        0.018,
        "AP uses the same labels in all three score columns. On PHerc0009B the off-surface ranking is stronger.",
        size=10,
        color="#3d565f",
    )
    fig.savefig(root / "panels.png", dpi=155, facecolor="white")


if __name__ == "__main__":
    main()
