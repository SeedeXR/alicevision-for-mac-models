"""Benchmark each yolov8 .mlpackage on every CoreML compute unit.

For each model and each compute-unit setting, prints load time + mean predict
latency over `n` warm iterations. Cross-checks whether ANE works for YOLO
(it should — unlike BiRefNet, YOLOv8 has no deformable conv / grid_sample).
"""
from __future__ import annotations
import argparse
import os
import pathlib
import signal
import sys
import time
from multiprocessing import Process, Queue

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import YOLO_VARIANTS, yolo_mlpackage  # noqa: E402

VARIANTS = YOLO_VARIANTS
UNITS = ["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"]


def _bench_in_child(variant: str, unit_name: str, imgsz: int, n: int, q: Queue):
    """Run in a subprocess so a hang in ANECompile can't take down the whole bench."""
    try:
        import coremltools as ct
        pkg = yolo_mlpackage(variant)
        unit = getattr(ct.ComputeUnit, unit_name)
        t0 = time.time()
        mlmodel = ct.models.MLModel(str(pkg), compute_units=unit)
        load_t = time.time() - t0

        # Ultralytics-exported YOLOs take a single image input. Inspect the spec
        # to discover input name + expected dtype/shape.
        spec = mlmodel.get_spec()
        inp = spec.description.input[0]
        in_name = inp.name
        # Image-typed input — feed a PIL image; tensor-typed — feed an ndarray.
        from PIL import Image
        if inp.type.WhichOneof("Type") == "imageType":
            img = Image.new("RGB", (imgsz, imgsz), color=(127, 127, 127))
            payload = {in_name: img}
        else:
            arr = np.full((1, 3, imgsz, imgsz), 0.5, dtype=np.float32)
            payload = {in_name: arr}

        # Warm-up
        for _ in range(2):
            mlmodel.predict(payload)
        t0 = time.time()
        for _ in range(n):
            mlmodel.predict(payload)
        dt = (time.time() - t0) / n
        q.put({"ok": True, "load": load_t, "predict_ms": dt * 1000})
    except Exception as e:
        q.put({"ok": False, "err": f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"})


def bench(variant, unit_name, imgsz, n, timeout_s):
    q: Queue = Queue()
    p = Process(target=_bench_in_child, args=(variant, unit_name, imgsz, n, q))
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        # Kill the wedged subprocess (likely stuck inside com.apple.anef.p3).
        os.kill(p.pid, signal.SIGKILL)
        p.join()
        return {"ok": False, "err": f"timeout {timeout_s}s (likely ANECompile hang)"}
    if q.empty():
        return {"ok": False, "err": "subprocess died with no result"}
    return q.get()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--units", nargs="+", default=UNITS)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=120, help="Per-cell timeout, seconds.")
    args = ap.parse_args()

    print(f"{'variant':<10s} {'unit':<14s} {'load(s)':>8s} {'predict(ms)':>12s}  note")
    for variant in args.variants:
        pkg = yolo_mlpackage(variant)
        if not pkg.exists():
            print(f"{variant:<10s} (missing .mlpackage)")
            continue
        for unit in args.units:
            res = bench(variant, unit, args.imgsz, args.n, args.timeout)
            if res["ok"]:
                print(f"{variant:<10s} {unit:<14s} {res['load']:8.2f} {res['predict_ms']:12.1f}")
            else:
                print(f"{variant:<10s} {unit:<14s} {'-':>8s} {'-':>12s}  FAIL: {res['err']}")


if __name__ == "__main__":
    main()
