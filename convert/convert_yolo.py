"""Convert all yolov8 .pt files in yolo/ to CoreML .mlpackage via ultralytics.

Ultralytics' .export(format='coreml') wraps coremltools and does the right thing
for detection heads (bakes NMS in via nms=True). Output ends up next to the .pt
in yolo/.
"""
from __future__ import annotations
import argparse
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import YOLO_DIR, yolo_pt  # noqa: E402


def convert_one(pt_path: pathlib.Path, half: bool = False, nms: bool = True, imgsz: int = 640):
    from ultralytics import YOLO
    print(f"[{pt_path.name}] loading...")
    model = YOLO(str(pt_path))
    t0 = time.time()
    # Ultralytics writes the .mlpackage next to the .pt with the same stem.
    out = model.export(format="coreml", nms=nms, half=half, imgsz=imgsz)
    print(f"[{pt_path.name}] exported in {time.time()-t0:.1f}s -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", nargs="?", default=None,
                    help="yolov8n | yolov8s | yolov8m | yolov8l | yolov8x. Omit to do all.")
    ap.add_argument("--half", action="store_true", help="Export FP16 weights.")
    ap.add_argument("--no-nms", action="store_true", help="Disable built-in NMS layer.")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    if args.variant:
        targets = [yolo_pt(args.variant)]
    else:
        targets = sorted(YOLO_DIR.glob("yolov8*.pt"))
    if not targets:
        sys.exit(f"No yolov8*.pt found in {YOLO_DIR}.")

    for pt in targets:
        if not pt.exists():
            print(f"skip (missing): {pt}")
            continue
        convert_one(pt, half=args.half, nms=not args.no_nms, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
