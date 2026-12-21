"""Optional numerical check against the Vesuvius implementation of Reader V4."""

import argparse
from pathlib import Path

import numpy as np
import torch

from local import curve, frame, load_model, normalize, sample


def official(folder, device):
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model

    d = torch.load(folder / "reader-v4.pth", map_location="cpu", weights_only=True)
    d["config"].pop("loss", None)
    model = make_model(InkConfig.from_mapping(d["config"]))
    model.load_state_dict(d["model"])
    return model.to(device).eval()


@torch.inference_mode()
def check(folder, device, cube=None):
    torch.manual_seed(20)
    compact = load_model(folder, device)
    reference = official(folder, device)
    inputs = [torch.randn(1, 1, 17, 64, 64), torch.randn(2, 1, 17, 96, 128)]
    if cube is None:
        inputs.append(torch.randn(3, 1, 17, 192, 192))
    else:
        raw = np.load(cube)
        assert raw.shape == (256, 256, 256) and raw.dtype == np.uint8
        mat, _ = frame(raw)
        stack = sample(raw, mat, curve(raw, mat, np.array([-3, 0, 3], dtype="f")))
        inputs.append(
            torch.from_numpy(np.stack([normalize(s) for s in stack])[:, None])
        )
    for x in inputs:
        x = x.to(device)
        out = reference(x)
        if isinstance(out, dict):
            out = out["ink"]
        if isinstance(out, list):
            out = out[0]
        a, b = out.cpu(), compact(x).cpu()
        print(
            "logits",
            device,
            tuple(a.shape),
            "max abs error",
            (a - b).abs().max().item(),
            flush=True,
        )
        torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--cube", type=Path, help="Optional 256³ uint8 ZYX NPY crop")
    args = ap.parse_args()
    torch.set_num_threads(1)
    check(args.weights, args.device, args.cube)
