"""Compare BiRefNet CoreML mask to PyTorch mask on a synthetic image.

Run after convert_birefnet.py. Reports max/mean abs diff.
"""
from __future__ import annotations
import argparse
import pathlib
import sys
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from deformable_patch import patch_deformable_conv  # noqa: E402
from convert_birefnet import load_birefnet_module, MaskOnly  # noqa: E402
from paths import birefnet_mlpackage, birefnet_safetensors  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["lite", "general"])
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--compute-units", default="ALL",
                    choices=["ALL", "CPU_AND_GPU", "CPU_AND_NE", "CPU_ONLY"])
    args = ap.parse_args()

    H = W = args.resolution

    # --- PyTorch reference ---
    birefnet_mod, _ = load_birefnet_module(args.variant)
    patch_deformable_conv(birefnet_mod.DeformableConv2d)

    from safetensors.torch import load_file
    cfg = birefnet_mod.BiRefNetConfig(bb_pretrained=False)
    model = birefnet_mod.BiRefNet(bb_pretrained=False, config=cfg)
    state = load_file(str(birefnet_safetensors(args.variant)))
    model.load_state_dict(state, strict=False)
    model.eval()
    wrapped = MaskOnly(model).eval()

    torch.manual_seed(0)
    x = torch.randn(1, 3, H, W)
    with torch.no_grad():
        t0 = time.time()
        y_pt = wrapped(x).numpy()
        print(f"PyTorch forward: {time.time()-t0:.2f}s   shape={y_pt.shape}  "
              f"range=[{y_pt.min():.3f}, {y_pt.max():.3f}]")

    # --- CoreML ---
    import coremltools as ct
    pkg = birefnet_mlpackage(args.variant)
    compute_units = getattr(ct.ComputeUnit, args.compute_units)
    mlmodel = ct.models.MLModel(str(pkg), compute_units=compute_units)
    t0 = time.time()
    y_ml = mlmodel.predict({"input": x.numpy().astype(np.float32)})["mask"]
    print(f"CoreML ({args.compute_units}): {time.time()-t0:.2f}s   shape={y_ml.shape}  "
          f"range=[{y_ml.min():.3f}, {y_ml.max():.3f}]")

    diff = np.abs(y_pt - y_ml)
    print(f"Mask diff:  max={diff.max():.4e}  mean={diff.mean():.4e}")
    print(f"           IoU@0.5 = {(((y_pt > 0.5) & (y_ml > 0.5)).sum() / max(1, ((y_pt > 0.5) | (y_ml > 0.5)).sum())):.4f}")


if __name__ == "__main__":
    main()
