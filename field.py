"""Render a blind score back into the coordinate frame of a single input tile."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates

from local import curve, frame, run, sample
from volume import RADIUS

C = (slice(128 - RADIUS, 128 + RADIUS),) * 3


@lru_cache(maxsize=1)
def grid():
    t = np.arange(-RADIUS, RADIUS, dtype="f") + 0.5
    return np.stack(np.meshgrid(t, t, t, indexing="ij")).reshape(3, -1)


def backproject(mat, bend, planes, depths):
    z, y, x = mat.T @ grid()
    uv = np.stack([y + 95.5, x + 95.5])
    offset = map_coordinates(bend, uv, order=1, mode="nearest")
    idx = (z - offset - depths[0]) / (depths[1] - depths[0])
    score = map_coordinates(planes, [idx, *uv], order=1, mode="nearest")
    # Every point lies within sqrt(3)*48 of a center, independent of rotation.
    weight = np.clip((93 - np.maximum(abs(x), abs(y))) / 18, 0, 1) * np.clip(
        (93 - abs(z)) / 18, 0, 1
    )
    edge = np.clip((RADIUS - abs(grid()).max(0)) / 10, 0, 1)
    shape = (2 * RADIUS,) * 3
    return score.reshape(shape), (weight * edge).reshape(shape)


def collapse(p, q, depths, shift=-3.0, sigma=4.5):
    # A positive displacement in one depth order is negative in the other.
    delta = depths[None, :] - depths[:, None]

    def smooth(view, mu):
        weights = np.exp(-0.5 * ((delta - mu) / sigma) ** 2)
        weights /= weights.sum(1, keepdims=True)
        return np.tensordot(weights, view, axes=1)

    return contrast((smooth(p, shift) + smooth(q, -shift)) * 0.5)


def contrast(ribbon):
    # Neighbors two planes away are 12 voxels distant in this local frame.
    # Do this inside the prediction, before projection or overlap blending.
    k = np.arange(len(ribbon))
    left = ribbon[np.maximum(0, k - 2)]
    right = ribbon[np.minimum(len(ribbon) - 1, k + 2)]
    return np.maximum(0, ribbon - (left + right) * 0.25)


def infer_core(cube, model, device):
    if cube.shape != (256,) * 3 or cube.dtype != np.uint8:
        raise ValueError("Expected a single raw 256 x 256 x 256 uint8 crop")
    if not cube[C].any():
        return np.zeros((2 * RADIUS,) * 3, "f"), np.ones((2 * RADIUS,) * 3, "f")
    mat, _ = frame(cube)
    d = np.arange(-108, 109, 6, dtype="f")
    h = curve(cube, mat, d)
    a = sample(cube, mat, h)
    p, q = np.split(
        run(model, np.concatenate([a[:, ::-1], a[:, :, :, ::-1]]), device), 2
    )
    ribbon = collapse(p, q[:, :, ::-1], d)
    return backproject(mat, h[len(h) // 2], ribbon, d)


def full_crop(cube, model, device):
    scores, weight = infer_core(cube, model, device)
    field = np.zeros(cube.shape, "f")
    support = np.zeros_like(field)
    field[C] = scores * (weight > 0)
    support[C] = weight
    return field, support
