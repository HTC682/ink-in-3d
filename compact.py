"""Inference graph for a specific frozen Reader V4 checkpoint, in plain PyTorch.

Implements the public Reader V4 hybrid 3D/2D architecture. No training or
configuration layer. See the checkpoint and architecture credits in README.
"""

import torch
from torch.nn import functional as F


class Reader:
    def __init__(self, state, device):
        # Skip the duplicate names of parameters also present in Sequential.
        self.weights = {
            k: v.to(device) for k, v in state.items() if ".all_modules." not in k
        }

    @torch.inference_mode()
    def __call__(self, x):
        weights = self.weights

        def params(key):
            return weights[key + ".weight"], weights.get(key + ".bias")

        def norm(x, key):
            w, b = params(key)
            return F.instance_norm(x, weight=w, bias=b)

        def block(x, key, stride=1, pad=1):
            y = F.conv2d(x, *params(key + ".conv"), stride=stride, padding=pad)
            return norm(y, key + ".norm")

        for i in (0, 3):
            y = F.conv3d(x, *params(f"depth_fusion.features.{i}"), padding=1)
            x = F.leaky_relu(norm(y, f"depth_fusion.features.{i + 1}"))
        att = F.conv3d(x, *params("depth_fusion.attention_logits"))
        w = att.float().softmax(2).to(x.dtype)
        x = torch.cat(((x * w).sum(2), x.amax(2)), dim=1)

        high = "network.shared_encoder"
        x = F.leaky_relu(block(x, high + ".stem.convs.0"))
        skips = []
        for stage, count in enumerate((1, 3, 4, 6, 6, 6)):
            for i in range(count):
                key = f"{high}.stages.{stage}.blocks.{i}"
                stride = 2 if stage and i == 0 else 1
                skip = x
                if stride == 2:
                    skip = F.avg_pool2d(x, 2)
                    if key + ".skip.1.conv.weight" in weights:
                        skip = block(skip, key + ".skip.1", pad=0)
                a = F.leaky_relu(block(x, key + ".conv1", stride))
                x = F.leaky_relu(block(a, key + ".conv2") + skip)
            skips.append(x)
        low = "network.shared_decoder"
        for i, skip in enumerate(reversed(skips[:-1])):
            y = F.conv_transpose2d(x, *params(f"{low}.transpconvs.{i}"), stride=2)
            x = F.leaky_relu(
                block(torch.cat((y, skip), 1), f"{low}.stages.{i}.convs.0")
            )
        return F.conv2d(x, *params("network.task_heads.ink"))
