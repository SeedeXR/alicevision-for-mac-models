"""Compare 'grid_sample' (exact deformable) vs 'plain' (drop deformable) modes.

Runs both PyTorch models on the same synthetic image and prints mask diff stats.
"""
from __future__ import annotations
import pathlib
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from deformable_patch import patch_deformable_conv  # noqa: E402
from convert_birefnet import load_birefnet_module, MaskOnly  # noqa: E402
from paths import birefnet_safetensors, birefnet_variant_dir  # noqa: E402


def make_demo_input(H, W):
    arr = np.full((H, W, 3), 0.1, dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    disc = ((yy - H / 2) ** 2 + (xx - W / 2) ** 2) < (min(H, W) / 3) ** 2
    arr[disc] = [0.9, 0.4, 0.4]
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(np.transpose(arr, (2, 0, 1))[None])


def run_variant(variant: str, mode: str, x: torch.Tensor):
    from safetensors.torch import load_file
    birefnet_mod, _ = load_birefnet_module(variant)
    patch_deformable_conv(birefnet_mod.DeformableConv2d, mode=mode)
    cfg = birefnet_mod.BiRefNetConfig(bb_pretrained=False)
    model = birefnet_mod.BiRefNet(bb_pretrained=False, config=cfg)
    state = load_file(str(birefnet_safetensors(variant)))
    model.load_state_dict(state, strict=False)
    model.eval()
    wrapped = MaskOnly(model).eval()
    with torch.no_grad():
        t0 = time.time()
        y = wrapped(x).numpy()
    print(f"  {variant}/{mode:11s}  pt_forward={time.time()-t0:5.2f}s  "
          f"range=[{y.min():.3f}, {y.max():.3f}]  mean={y.mean():.4f}")
    return y


def main():
    H = W = 1024
    x = make_demo_input(H, W)
    for variant in ("lite",):  # general too, but takes much longer
        y_grid = run_variant(variant, "grid_sample", x)
        y_plain = run_variant(variant, "plain", x)
        diff = np.abs(y_grid - y_plain)
        agree = ((y_grid > 0.5) == (y_plain > 0.5)).mean()
        # Intersection over union of binarized masks
        a = y_grid > 0.5
        b = y_plain > 0.5
        iou = (a & b).sum() / max(1, (a | b).sum())
        print(f"  -> diff max={diff.max():.4e}  mean={diff.mean():.4e}  "
              f"pixel_agree@0.5={agree:.4f}  IoU={iou:.4f}")
        # Save side-by-side visualisation
        canvas = np.zeros((H, W * 2 + 8), dtype=np.uint8)
        canvas[:, :W] = (y_grid[0, 0] * 255).clip(0, 255).astype(np.uint8)
        canvas[:, W + 8:] = (y_plain[0, 0] * 255).clip(0, 255).astype(np.uint8)
        Image.fromarray(canvas).save(birefnet_variant_dir(variant) / "compare_grid_vs_plain.png")
        print(f"  saved compare_grid_vs_plain.png (left=grid_sample, right=plain)")


if __name__ == "__main__":
    main()
