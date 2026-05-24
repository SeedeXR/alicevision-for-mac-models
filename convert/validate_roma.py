"""PyTorch ↔ CoreML diff on TinyRoMa."""
from __future__ import annotations
import argparse, pathlib, sys, time
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from convert_roma import TinyRoMaWrapper, build_model  # noqa: E402
from paths import roma_mlpackage  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width",  type=int, default=640)
    ap.add_argument("--compute-units", default="CPU_AND_GPU",
                    choices=["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"])
    args = ap.parse_args()
    H, W = args.height, args.width

    torch.manual_seed(0)
    im_A = torch.rand(1, 3, H, W)
    im_B = torch.rand(1, 3, H, W)

    model = build_model(H, W)
    wrapper = TinyRoMaWrapper(model).eval()
    with torch.no_grad():
        t0 = time.time()
        cf_pt, cc_pt, ff_pt, fc_pt = (t.numpy() for t in wrapper(im_A, im_B))
        print(f"PyTorch: {time.time()-t0:.2f}s")

    import coremltools as ct
    pkg = roma_mlpackage(H, W)
    unit = getattr(ct.ComputeUnit, args.compute_units)
    ml = ct.models.MLModel(str(pkg), compute_units=unit)
    t0 = time.time()
    out = ml.predict({"im_A": im_A.numpy().astype(np.float32),
                       "im_B": im_B.numpy().astype(np.float32)})
    print(f"CoreML ({args.compute_units}): {time.time()-t0:.2f}s")

    def stats(name, a, b):
        a, b = np.asarray(a), np.asarray(b)
        d = np.abs(a - b)
        rel = d.mean() / (np.abs(a).mean() + 1e-9)
        print(f"  {name:18s}  shape={a.shape}  max_abs={d.max():.4e}  mean_abs={d.mean():.4e}  rel={rel:.4e}")

    stats("coarse_flow",      cf_pt, out["coarse_flow"])
    stats("coarse_certainty", cc_pt, out["coarse_certainty"])
    stats("fine_flow",        ff_pt, out["fine_flow"])
    stats("fine_certainty",   fc_pt, out["fine_certainty"])


if __name__ == "__main__":
    main()
