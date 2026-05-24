---
license: mit
tags:
  - coreml
  - apple-silicon
  - alicevision
  - meshroom
  - photogrammetry
  - segmentation
  - object-detection
  - monocular-depth
  - image-matching
---

# CoreML Models for alicevision-for-mac / meshroom-mac

CoreML conversions of upstream open-source AI models, packaged for use in the
[alicevision-for-mac](https://github.com/SeedeXR/alicevision-for-mac)
photogrammetry pipeline and the Meshroom-on-Mac frontend that wraps it.

Each model in this repo is converted, validated against its PyTorch
reference, and benchmarked on Apple Silicon across CPU, Metal GPU, and the
Neural Engine. The benchmarks are reproducible; the scripts are in `convert/`.

> The interesting part isn't that "we converted some models" — it's that
> across four model families we hit **four distinct ANE outcomes**, from full
> acceleration to outright compile hang. The per-model decision of what
> `MLComputeUnits` to load with matters a lot. See `docs/production_note.md`
> for the full picture.

## Models

| Family | Variant(s) | Task | Size | Best compute units | Latency |
|---|---|---|---:|---|---:|
| **BiRefNet** | `general`, `lite` | Image segmentation (matting, salient object) | 447 MB / 90 MB | **GPU** (ANE compile hangs) | 982 / 348 ms @ 1024² |
| **YOLOv8** | `n / s / m / l / x` | Object detection (COCO 80-class) | 6.2 → 130.3 MB | **ANE** (`.all`) | 2.0 → 20.1 ms @ 640² |
| **MoGe-2** | DINOv2 ViT-B/14 | Monocular 3D geometry (point + normal + mask) | 203 MB | **ANE** (`.all`, modest) | 228 ms @ 504×672 |
| **TinyRoMa** | XFeat-based | Dense pairwise image matching | 5.5 MB | **GPU** (ANE is *slower*) | 12 ms @ 480×640 |

Full per-compute-unit benchmark tables, gotchas, and Swift integration
snippets live in `docs/production_note.md` (and `docs/roma_production.md`
for the RoMa deep-dive).

## What this is for

The photogrammetry pipeline that ships with alicevision-for-mac needs
several auxiliary models that aren't part of AliceVision proper:

- **BiRefNet** — alpha-matte the subject before AliceVision's
  Structure-from-Motion stage. Removes background noise that would
  otherwise pollute the sparse point cloud.
- **YOLOv8** — detect people / vehicles / occluding objects to mask them
  out of the input frames. Useful for scene captures where moving subjects
  shouldn't enter the reconstruction.
- **MoGe-2** — monocular geometry prior. Lets a single-image reconstruction
  bootstrap with reasonable depth + normals before multi-view refinement.
- **TinyRoMa** — dense correspondence between image pairs. Useful for
  initializing AliceVision's feature-matching stage on hard scenes
  (textureless surfaces, repeating patterns) where SIFT/AKAZE struggle.

All four ship as `.mlpackage` files so the Mac app can call them with
standard CoreML / Vision API, no Python at runtime.

## Repository layout

```
.
├── README.md                  (this file)
├── LICENSE                    MIT, plus upstream model licenses
├── CONTRIBUTING.md            How to add a new model conversion
├── CODE_OF_CONDUCT.md
├── docs/
│   ├── production_note.md     Cross-family deep-dive: ANE outcomes, Swift integration, gotchas
│   └── roma_production.md     RoMa-specific extended notes
├── requirements/
│   ├── core.txt               Core conversion stack (always install)
│   ├── yolo.txt               YOLOv8-only extras
│   ├── moge.txt               MoGe-2-only extras
│   └── roma.txt               TinyRoMa-only extras
├── ai-models/                 All weights + converted .mlpackage files
│   ├── birefnet/
│   │   ├── general/           swin_v1_l, 444 MB safetensors + 447 MB mlpackage
│   │   │   ├── model.safetensors
│   │   │   ├── BiRefNet.mlpackage/
│   │   │   ├── birefnet.py    Upstream HF model code (kept verbatim)
│   │   │   ├── BiRefNet_config.py
│   │   │   ├── config.json
│   │   │   └── handler.py
│   │   └── lite/              swin_v1_t, 177 MB safetensors + 90 MB mlpackage
│   │       └── (same layout)
│   ├── moge/
│   │   ├── model.pt           MoGe-2 DINOv2-ViT-B/14 checkpoint (419 MB)
│   │   └── moge2_504x672_t1728.mlpackage    (203 MB)
│   ├── roma/
│   │   └── tiny_roma_v1_480x640.mlpackage   (5.5 MB)
│   └── yolo/
│       ├── yolov8{n,s,m,l,x}.pt
│       └── yolov8{n,s,m,l,x}.mlpackage
└── convert/
    ├── paths.py               Single source of truth for file paths
    ├── convert_birefnet.py    + bench_birefnet.py, validate_birefnet.py
    ├── convert_moge.py        + bench_moge.py, validate_moge.py
    ├── convert_roma.py        + bench_roma.py, validate_roma.py
    ├── convert_yolo.py        + bench_yolo.py
    ├── deformable_patch.py    grid_sample reimplementation of deformable conv (used by BiRefNet)
    ├── test_deformable_patch.py
    └── compare_modes.py       BiRefNet ablation (grid_sample vs. plain ASPP)
```

**Everything that's a model lives under `ai-models/`.** Conversion scripts
read source weights from `ai-models/<family>/...` and write the produced
`.mlpackage` back into the same subdirectory. When you download from
Hugging Face (see below) you target the matching `ai-models/<family>/`
subdirectory so the converters find them where they expect.

## Quick start — using the converted models

The `.mlpackage` files under `ai-models/{birefnet,moge,roma,yolo}/` are
ready to drop into a Swift / Objective-C project. Each section in
`docs/production_note.md` has a Swift integration snippet specifying the
input contract, `MLComputeUnits` setting, and gotchas for that model.

The short version:

| Model | Load with | Why |
|---|---|---|
| BiRefNet | `MLComputeUnits.cpuAndGPU` | Has deformable conv → grid_sample; ANE compile hangs |
| YOLOv8 | `MLComputeUnits.all` | Full ANE path, ~3× over GPU |
| MoGe-2 | `MLComputeUnits.all` | Partial ANE, ~1.2× over GPU |
| TinyRoMa | `MLComputeUnits.cpuAndGPU` | ANE compiles but is ~4× slower than CPU |

## Quick start — reproducing the conversions

### 1. Environment

```bash
python3.11 -m venv .venv          # 3.11 — coremltools 9 doesn't have 3.13+ wheels
.venv/bin/pip install --upgrade pip

# Core conversion stack (sufficient for BiRefNet out of the box).
.venv/bin/pip install -r requirements/core.txt

# Per-model extras — install only what you need.
.venv/bin/pip install -r requirements/yolo.txt        # for YOLOv8
.venv/bin/pip install -r requirements/moge.txt        # for MoGe-2
.venv/bin/pip install -r requirements/roma.txt        # for TinyRoMa
```

All four extras can coexist in a single venv — that's how the bench numbers
in this README were produced. The split exists so you can build a slim
environment for a single model if you want to.

### 2. Fetch the source weights

The `.pt` / `.safetensors` files are not committed (they're listed in
`.gitignore`). Fetch them from Hugging Face / upstream **directly into the
matching `ai-models/<family>/` subdirectory** — that's where the converters
look for them.

The Hugging Face CLI ships with `huggingface_hub`, which is already in
`requirements/core.txt`.

#### BiRefNet

```bash
# general (444 MB) — ZhengPeng7/BiRefNet
hf download ZhengPeng7/BiRefNet --local-dir ai-models/birefnet/general

# lite (177 MB) — ZhengPeng7/BiRefNet_lite
hf download ZhengPeng7/BiRefNet_lite --local-dir ai-models/birefnet/lite
```

Either model card lives at `https://huggingface.co/ZhengPeng7/BiRefNet[_lite]`.

#### YOLOv8

YOLOv8 weights aren't on Hugging Face; ultralytics fetches them on first use.
Run this from `ai-models/yolo/` so the `.pt` files land in the right place:

```bash
mkdir -p ai-models/yolo && cd ai-models/yolo
.venv/bin/python -c "
from ultralytics import YOLO
for v in 'n s m l x'.split():
    YOLO(f'yolov8{v}.pt')
"
cd ../..
```

#### MoGe-2

Microsoft publishes MoGe-2 on Hugging Face:

```bash
# 419 MB DINOv2 ViT-B/14 checkpoint — the downloaded file is named model.pt,
# which is exactly what our converter expects.
hf download Ruicheng/moge-2-vitb-normal --local-dir ai-models/moge
```

Other MoGe-2 variants exist on HF (`Ruicheng/moge-2-vits`,
`Ruicheng/moge-2-vitl`, etc.); update `ai-models/moge/model.pt` and re-run
conversion if you want one of those.

#### TinyRoMa

RoMa weights are not on Hugging Face. `romatch` (from `requirements/roma.txt`)
pulls them from upstream GitHub on first use:

- `tiny_roma_v1.pt` from `github.com/Parskatt/RoMa`
- `xfeat.pt` from `github.com/verlab/accelerated_features`

Both land in `~/.cache/torch/hub/` and are loaded transparently by the
converter — no file ends up in this repo's tree until the converter writes
`ai-models/roma/tiny_roma_v1_480x640.mlpackage`.

### 3. Convert

```bash
# BiRefNet — pick a variant (writes into ai-models/birefnet/<variant>/)
.venv/bin/python convert/convert_birefnet.py lite
.venv/bin/python convert/convert_birefnet.py general

# YOLOv8 — converts all five into ai-models/yolo/
.venv/bin/python convert/convert_yolo.py

# MoGe-2 — fixed-shape, writes into ai-models/moge/
.venv/bin/python convert/convert_moge.py --height 504 --width 672 --tokens 1728

# TinyRoMa — fixed-shape, writes into ai-models/roma/
.venv/bin/python convert/convert_roma.py --height 480 --width 640
```

### 4. Validate

```bash
.venv/bin/python convert/validate_birefnet.py lite
.venv/bin/python convert/validate_moge.py
.venv/bin/python convert/validate_roma.py
```

Each validator runs PyTorch and CoreML on the same input and prints max/mean
absolute diff. Expected: FP16-level noise (1e-4 to 1e-3 relative).

### 5. Benchmark

```bash
.venv/bin/python convert/bench_birefnet.py lite       # benchmarks lite across compute units
.venv/bin/python convert/bench_yolo.py                # all 5 variants × 4 compute units
.venv/bin/python convert/bench_moge.py
.venv/bin/python convert/bench_roma.py
```

The bench scripts are subprocess-isolated and have per-cell timeouts, so an
ANECompile hang (yes, it happens) can't take down the run.

## Per-model documentation

The full story for each model — performance, integration, why ANE does or
doesn't work, what had to be patched at conversion time — is in:

- **`docs/production_note.md`** — cross-family overview. Read this first.
- **`docs/roma_production.md`** — RoMa-specific deep dive.

## Performance summary

Measured on Apple Silicon (single-process, warm caches, 5-iter mean). See
`docs/production_note.md` for per-compute-unit breakdowns.

| Model | Best config | Latency | Throughput |
|---|---|---:|---:|
| yolov8n        | ANE       |  2.0 ms |  500 FPS |
| yolov8s        | ANE       |  3.5 ms |  285 FPS |
| TinyRoMa       | GPU       | 12.1 ms |   80 FPS |
| yolov8m        | ANE       |  6.9 ms |  145 FPS |
| yolov8l        | ANE       | 13.0 ms |   77 FPS |
| yolov8x        | ANE       | 20.1 ms |   50 FPS |
| MoGe-2 (504²)  | ANE       |   228 ms |   4 FPS |
| BiRefNet lite  | GPU       |   348 ms |   3 FPS |
| BiRefNet general | GPU     |   982 ms |   1 FPS |

## Contributing

We welcome new model conversions and benchmark contributions. See
[CONTRIBUTING.md](CONTRIBUTING.md) for setup, conventions, and the checklist
for adding a new model family.

For bug reports and feature requests, use the templates in
`.github/ISSUE_TEMPLATE/`.

## License

This repository's code is MIT (see [LICENSE](LICENSE)).

The converted model packages are derivative works of upstream weights and
retain their original licenses. Most are MIT; **YOLOv8 is AGPL-3.0** and is
the constraint to watch if you're redistributing or deploying. See the
"Third-Party Model Licenses" section of `LICENSE` for the full breakdown.

## Acknowledgements

- **BiRefNet** — [@ZhengPeng7](https://github.com/ZhengPeng7),
  https://huggingface.co/ZhengPeng7/BiRefNet
- **YOLOv8** — [Ultralytics](https://github.com/ultralytics/ultralytics)
- **MoGe-2** — [Microsoft Research](https://github.com/microsoft/MoGe),
  https://huggingface.co/Ruicheng/moge-2-vitb-normal
- **TinyRoMa** — [@Parskatt](https://github.com/Parskatt/RoMa) + XFeat
  encoder from [verlab](https://github.com/verlab/accelerated_features)
- **AliceVision** — https://github.com/alicevision/AliceVision
- **alicevision-for-mac** — https://github.com/SeedeXR/alicevision-for-mac
