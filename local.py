"""Image-only coordinates and inference within one volume crop."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

WEIGHTS_SHA256 = "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb"


def load_model(folder, device):
    from compact import Reader

    path = Path(folder) / "reader-v4.pth"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError(f"Unexpected checksum for {path.name}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    return Reader(state["model"], device)


def normalize(a):
    # Obtain linear-interpolated quantiles from the 8-bit histogram.
    hist = np.bincount(a.ravel(), minlength=256)
    c = hist.cumsum()
    t = np.array([0.01, 0.5, 0.99]) * (a.size - 1)
    low = t.astype(int)
    frac = t - low
    x0 = c.searchsorted(low, side="right")
    x1 = c.searchsorted(low + 1, side="right")
    lo, med, hi = x0 + (x1 - x0) * frac
    z = np.clip(np.arange(256), lo, hi) - med
    order = abs(z).argsort()
    cumulative = hist[order].cumsum()
    q = np.array([(a.size - 1) // 2, a.size // 2])
    scale = 1.4826 * abs(z[order[cumulative.searchsorted(q, side="right")]]).mean()
    if scale < 1e-6:
        scale = max(1e-6, float(z[a].std()))
    return (z / scale).astype(np.float32)[a]


def frame(cube):
    # Make a low-pass central thumbnail, gradients in ZYX array order.
    small = (
        cube[32:-32, 32:-32, 32:-32]
        .reshape(96, 2, 96, 2, 96, 2)
        .mean((1, 3, 5), dtype="f")
    )
    smooth = ndi.gaussian_filter(small, 0.85)
    g = np.stack(np.gradient(smooth), -1)
    g *= np.minimum(1, 13 / np.sqrt((g * g).sum(3) + 1e-6))[..., None]
    p = np.hanning(96).astype("f")
    wt = (p[:, None, None] * p[None, :, None] * p[None, None, :]) ** 0.35
    u = g.reshape(-1, 3)
    val, vec = np.linalg.eigh(u.T @ (u * wt.reshape(-1, 1)))
    normal = vec[:, -1]
    vertical = np.eye(3)[int(abs(normal[0]) > 0.88)]
    col = np.cross(normal, vertical)
    col /= np.linalg.norm(col)
    row = np.cross(col, normal)
    return np.stack((normal, row, col), axis=1).astype("f"), val


def curve(cube, mat, depths, scale=1.0, size=192):
    n = 48
    axis = (np.arange(n, dtype="f") - (n - 1) * 0.5) * 3
    thumb = ndi.affine_transform(
        cube, mat * 3, 127.5 - mat.sum(1) * (n - 1) * 1.5, (n,) * 3, order=1, output="f"
    )
    g, y, x = np.gradient(ndi.gaussian_filter(thumb, 0.63))
    z, r, c = np.meshgrid(axis, axis, axis, indexing="ij")
    level = g * g + x * x + y * y
    w = (1.0 / (level + 24)) * np.exp(
        -0.5 * ((z / 33) ** 2 + (r / 49) ** 2 + (c / 49) ** 2)
    )
    # Estimated slopes for H = a*y + b*x + c*y^2/2 + d*xy + e*x^2/2.
    # Gradient constraint evaluated by dot product to avoid dividing by small normals.
    Z = np.zeros_like(g)
    A = np.concatenate(
        [
            np.stack([g, Z, g * r, g * c, Z], -1).reshape(-1, 5),
            np.stack([Z, g, Z, g * r, g * c], -1).reshape(-1, 5),
        ]
    )
    b = -np.r_[y.ravel(), x.ravel()]

    def solve(wt):
        q = A.T * np.tile(wt.ravel(), 2)
        try:
            return np.linalg.solve(q @ A, q @ b)
        except np.linalg.LinAlgError:
            return np.zeros(5, dtype=np.float32)

    a = solve(w)
    for _ in range(2):
        residual = (A @ a - b).reshape(2, *w.shape)
        a = solve(w / (1 + (residual**2).sum(0) / (1 + 0.12 * level)))
    u = np.arange(size, dtype="f") - (size - 1) * 0.5
    y, x = np.meshgrid(u, u, indexing="ij")
    f = a[0] * y + a[1] * x + 0.5 * a[2] * y * y + a[3] * x * y + 0.5 * a[4] * x * x
    f = 15 * np.tanh(scale * (f - f.mean()) / 15)
    return np.asarray(depths, "f")[:, None, None] + f


def sample(cube, mat, zs, step=1):
    size = zs.shape[-1]
    y, x = np.mgrid[:size, :size].astype("f") - (size - 1) * 0.5
    out = np.empty((len(zs), 17, size, size), "u1")
    for i, z in enumerate(zs):
        dy, dx = np.gradient(z)
        normal = np.stack([np.ones_like(dy), -dy, -dx]).reshape(3, -1)
        normal = mat @ normal
        normal *= step / np.sqrt((normal**2).sum(0))
        loc = 127.5 + mat @ np.stack([z, y, x]).reshape(3, -1)
        c = loc[:, None] + normal[:, None] * np.arange(-8, 9, dtype="f")[None, :, None]
        out[i] = ndi.map_coordinates(cube, c, order=1, mode="nearest").reshape(
            17, size, size
        )
    return out


@torch.inference_mode()
def run(model, v, device="mps", batch=6):
    pred = []
    for t in range(0, len(v), batch):
        data = torch.from_numpy(
            np.stack([normalize(q) for q in v[t : t + batch]])[:, None]
        ).to(device)
        out = model(data)
        pred.append(out.float().sigmoid().cpu().numpy()[:, 0])
    return np.concatenate(pred)
