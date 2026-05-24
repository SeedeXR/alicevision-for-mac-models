"""Benchmark BiRefNet CoreML on each compute unit and produce a demo mask PNG.

Usage: python convert/bench_birefnet.py lite [image_path]
"""
from __future__ import annotations
import argparse
import pathlib
import sys
import time

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import birefnet_mlpackage, birefnet_variant_dir  # noqa: E402


def preprocess(image_path: str | None, H: int, W: int) -> np.ndarray:
    if image_path and pathlib.Path(image_path).exists():
        img = Image.open(image_path).convert("RGB").resize((W, H), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    else:
        # Synthetic image: a solid bright disc on a dark background — enough
        # signal that the model should produce a non-trivial mask.
        arr = np.full((H, W, 3), 0.1, dtype=np.float32)
        yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        disc = ((yy - H / 2) ** 2 + (xx - W / 2) ** 2) < (min(H, W) / 3) ** 2
        arr[disc] = [0.9, 0.4, 0.4]
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))[None, ...]  # NCHW


def bench(mlmodel, x, n=5):
    # warm-up
    for _ in range(2):
        mlmodel.predict({"input": x})
    t0 = time.time()
    for _ in range(n):
        y = mlmodel.predict({"input": x})["mask"]
    dt = (time.time() - t0) / n
    return dt, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["lite", "general"])
    ap.add_argument("image", nargs="?", default=None)
    ap.add_argument("--resolution", type=int, default=1024)
    args = ap.parse_args()

    pkg = birefnet_mlpackage(args.variant)

    import coremltools as ct
    x = preprocess(args.image, args.resolution, args.resolution)
    print(f"input shape: {x.shape}, dtype: {x.dtype}")

    # Skip CPU_AND_NE / ALL — the model contains grid_sample-based deformable
    # conv that ANECompile cannot lower, and the load call hangs indefinitely
    # inside com.apple.anef.p3 instead of erroring out. Force CPU/GPU only.
    for unit_name in ("CPU_ONLY", "CPU_AND_GPU"):
        try:
            unit = getattr(ct.ComputeUnit, unit_name)
            t0 = time.time()
            mlmodel = ct.models.MLModel(str(pkg), compute_units=unit)
            load_time = time.time() - t0
            dt, y = bench(mlmodel, x, n=3)
            print(f"  {unit_name:13s}  load={load_time:5.2f}s  predict={dt*1000:7.1f}ms  "
                  f"mask range=[{y.min():.3f}, {y.max():.3f}]")
        except Exception as e:
            msg = str(e).splitlines()[0][:120]
            print(f"  {unit_name:13s}  FAILED: {msg}")

    # Save the last predicted mask using CPU_AND_GPU (a known-good config).
    mlmodel = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_AND_GPU)
    mask = mlmodel.predict({"input": x})["mask"][0, 0]
    out_path = birefnet_variant_dir(args.variant) / "demo_mask.png"
    Image.fromarray((mask * 255).clip(0, 255).astype(np.uint8)).save(out_path)
    print(f"saved demo mask -> {out_path}  (max={mask.max():.3f})")


if __name__ == "__main__":
    main()
