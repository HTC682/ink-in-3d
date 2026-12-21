"""Blockwise blending of independent scalar predictions in ZYX order."""

from itertools import product

import numpy as np

STRIDE = 96
RADIUS = 62


def block(volume, centre):
    """The only place scanner voxels are read. No wraparound outside the volume."""
    dest = np.zeros((256,) * 3, np.uint8)
    lower = np.asarray(centre) - 128
    a = np.maximum(lower, 0)
    b = np.minimum(lower + 256, volume.shape)
    dest[tuple(slice(i, j) for i, j in zip(a - lower, b - lower))] = volume[
        tuple(slice(i, j) for i, j in zip(a, b))
    ]
    return dest


def render(volume, predict, out, start, stop, group=4):
    """Write a compact z interval. At most two neighboring depth bands are resident."""
    if (
        len(volume.shape) != 3
        or volume.dtype != np.uint8
        or not 0 <= start < stop <= volume.shape[0]
    ):
        raise ValueError("Expected a nonempty z interval of native ZYX uint8 CT")
    h, w = volume.shape[1:]
    if out.shape != (stop - start, h, w) or group < 1:
        raise ValueError("Wrong output shape or block count")
    s = STRIDE
    side = group * s
    for y0, x0 in product(range(0, h, side), range(0, w, side)):
        ny, nx = min(side, h - y0), min(side, w - x0)
        for lo, hi, data in bands(volume, predict, start, stop, y0, x0, ny, nx):
            out[lo - start : hi - start, y0 : y0 + ny, x0 : x0 + nx] = data


def bands(volume, predict, start, stop, y0, x0, ny, nx):
    s, r = STRIDE, RADIUS
    shape = (2, s, ny, nx)
    prev = np.zeros(shape, np.float32)
    # Use the whole-volume lattice even when starting within a band.
    for z in range(start // s * s, stop + s, s):
        nxt = np.zeros(shape, np.float32)
        # A thin z-range can miss this center's entire valid support.
        # Still flush the previous band when the last center is skipped.
        centers = product(range(0, ny + s, s), range(0, nx + s, s))
        for y, x in centers if z + r > start and z - r < stop else ():
            a, b = max(0, y - r), min(ny, y + r)
            c, d = max(0, x - r), min(nx, x + r)
            if a >= b or c >= d:
                continue
            data = block(volume, (z, y + y0, x + x0))
            values, weights = predict(data)
            if values.shape != (r * 2,) * 3 or weights.shape != values.shape:
                raise ValueError("Wrong local dimensions")
            loc = np.s_[:, a - y + r : b - y + r, c - x + r : d - x + r]
            weight = weights[loc]
            val = values[loc] * weight
            for dest, src in ((prev[0], val), (prev[1], weight)):
                dest[-r:, a:b, c:d] += src[:r]
            for dest, src in ((nxt[0], val), (nxt[1], weight)):
                dest[:r, a:b, c:d] += src[r:]
        lo, hi = max(start, z - s), min(stop, z)
        if lo < hi:
            v, t = prev[:, lo - z + s : hi - z + s]
            if not np.all(t > 0) or not np.isfinite(v).all():
                raise ArithmeticError("Prediction left uncovered or invalid voxels")
            valid = np.clip(v / t, 0, 1)
            yield lo, hi, np.rint(255 * valid).astype("u1")
        prev = nxt
