"""Benchmark TinyRoMa .mlpackage on every CoreML compute unit (subprocess-isolated)."""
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
from paths import ROMA_DIR  # noqa: E402

UNITS = ["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"]


def _bench(pkg_path: str, unit_name: str, n: int, q: Queue):
    try:
        import coremltools as ct
        unit = getattr(ct.ComputeUnit, unit_name)
        t0 = time.time()
        mlmodel = ct.models.MLModel(pkg_path, compute_units=unit)
        load_t = time.time() - t0
        spec = mlmodel.get_spec()
        payload = {}
        shape = None
        rs = np.random.RandomState(0)
        for inp in spec.description.input:
            s = tuple(d for d in inp.type.multiArrayType.shape)
            shape = s
            payload[inp.name] = rs.rand(*s).astype(np.float32)
        for _ in range(2):
            mlmodel.predict(payload)
        t0 = time.time()
        for _ in range(n):
            mlmodel.predict(payload)
        dt = (time.time() - t0) / n
        q.put({"ok": True, "load": load_t, "predict_ms": dt * 1000, "shape": shape})
    except Exception as e:
        q.put({"ok": False, "err": f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"})


def bench(pkg, unit_name, n, timeout_s):
    q: Queue = Queue()
    p = Process(target=_bench, args=(pkg, unit_name, n, q))
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        os.kill(p.pid, signal.SIGKILL); p.join()
        return {"ok": False, "err": f"timeout {timeout_s}s (likely ANE hang)"}
    if q.empty():
        return {"ok": False, "err": "subprocess died with no result"}
    return q.get()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default=None)
    ap.add_argument("--units", nargs="+", default=UNITS)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    if args.pkg is None:
        matches = sorted(ROMA_DIR.glob("tiny_roma_*.mlpackage"))
        if not matches:
            sys.exit(f"No tiny_roma_*.mlpackage in {ROMA_DIR}.")
        args.pkg = str(matches[0])

    print(f"package: {pathlib.Path(args.pkg).name}")
    print(f"{'unit':<14s} {'load(s)':>8s} {'predict(ms)':>12s}  note")
    for unit in args.units:
        res = bench(args.pkg, unit, args.n, args.timeout)
        if res["ok"]:
            print(f"{unit:<14s} {res['load']:8.2f} {res['predict_ms']:12.1f}  shape={res.get('shape')}")
        else:
            print(f"{unit:<14s} {'-':>8s} {'-':>12s}  FAIL: {res['err']}")


if __name__ == "__main__":
    main()
