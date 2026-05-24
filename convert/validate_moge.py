"""PyTorch ↔ CoreML mask/points diff on MoGe-2."""
from __future__ import annotations
import argparse
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from convert_moge import MoGeWrapper, build_model  # noqa: E402
from paths import MOGE_CHECKPOINT, moge_mlpackage  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=504)
    ap.add_argument("--width",  type=int, default=672)
    ap.add_argument("--tokens", type=int, default=1728)
    ap.add_argument("--compute-units", default="CPU_AND_NE",
                    choices=["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"])
    args = ap.parse_args()

    H, W, T = args.height, args.width, args.tokens
    import math
    aspect_ratio = W / H
    base_h = round(math.sqrt(T / aspect_ratio))
    base_w = round(math.sqrt(T * aspect_ratio))

    torch.manual_seed(0)
    x = torch.rand(1, 3, H, W)  # [0,1] like a real image

    # PyTorch reference (with our patches applied).
    moge = build_model(MOGE_CHECKPOINT, base_h, base_w, aspect_ratio)
    wrapper = MoGeWrapper(moge, num_tokens=T).eval()
    with torch.no_grad():
        t0 = time.time()
        points_pt, normal_pt, mask_pt, scale_pt = (t.numpy() for t in wrapper(x))
        print(f"PyTorch: {time.time()-t0:.2f}s")

    # CoreML
    import coremltools as ct
    pkg = moge_mlpackage(H, W, T)
    unit = getattr(ct.ComputeUnit, args.compute_units)
    mlmodel = ct.models.MLModel(str(pkg), compute_units=unit)
    t0 = time.time()
    out = mlmodel.predict({"image": x.numpy().astype(np.float32)})
    print(f"CoreML ({args.compute_units}): {time.time()-t0:.2f}s")
    points_cm = out["points"]
    normal_cm = out["normal"]
    mask_cm = out["mask"]
    scale_cm = out["metric_scale"]

    def stats(name, a, b):
        a, b = np.asarray(a), np.asarray(b)
        d = np.abs(a - b)
        rel = d.mean() / (np.abs(a).mean() + 1e-9)
        print(f"  {name:14s}  shape={a.shape}  max_abs={d.max():.4e}  mean_abs={d.mean():.4e}  rel={rel:.4e}")

    stats("points", points_pt, points_cm)
    stats("normal", normal_pt, normal_cm)
    stats("mask",   mask_pt,   mask_cm)
    stats("scale",  scale_pt,  scale_cm)


if __name__ == "__main__":
    main()
