# BiRefNet + YOLOv8 + MoGe-2 + TinyRoMa on Apple Silicon — Production Notes

How the converted CoreML models actually behave on M-series chips, and what
to do about it.

This repo holds four model families that together span **the full spectrum
of CoreML/ANE outcomes:**

| Family | Graph property | ANE outcome | Production target |
|---|---|---|---|
| **BiRefNet** (segmentation, lite + general) | grid_sample-unrolled deformable conv | **Compile hangs** — not ANE-lowerable | GPU |
| **YOLOv8** (detection, n/s/m/l/x) | pure conv/SiLU/concat | **Full ANE**, ~3× over GPU | ANE (`.all`) |
| **MoGe-2** (monocular geometry, ViT-B/14) | mixed transformer + conv decoder | **Partial ANE**, ~1.2× over GPU | ANE (`.all`, modest win) |
| **TinyRoMa** (image matching, XFeat) | conv + 2× grid_sample handoffs | **ANE compiles but is ~4× slower than CPU** | GPU (`.cpuAndGPU`, NOT `.all`) |

So "convert to CoreML and target ANE" produces four distinct outcomes here:
hang, full win, partial win, and **negative speedup**. The decision of what
`computeUnits` to load each model with is per-model and lives in each
section below. Each section is self-contained.

TinyRoMa has its own deep-dive in `roma_production.md` next to this file.

---

# Part 1 — BiRefNet (segmentation)

## TL;DR

| | Goal | Reality |
|---|---|---|
| **Apple Neural Engine (ANE)** | Run the whole model here | **Not viable.** The ASPPDeformable block requires deformable conv, which has no ANE-compatible lowering. The ANE compiler hangs trying to plan it. |
| **Metal GPU** | Primary acceleration path | **Yes — this is the production target.** ~350 ms / frame on M-series for the lite model at 1024×1024. |
| **CPU** | Fallback only | Works (~750 ms / frame), use only when GPU is unavailable. |

**Load the model with `MLComputeUnits.cpuAndGPU`. Do not use `.all` or `.cpuAndNeuralEngine` — the model will hang during compile.**

---

## What's in this repo

```
ai-models/birefnet/general/BiRefNet.mlpackage         FP16 mlpackage, swin_v1_l backbone (~447 MB)
ai-models/birefnet/lite/BiRefNet_lite.mlpackage       FP16 mlpackage, swin_v1_t backbone (~90 MB)
convert/                                              Conversion + benchmark scripts
  ├─ deformable_patch.py                              grid_sample reimplementation of deformable conv
  ├─ convert_birefnet.py                              end-to-end converter (variant arg: lite|general)
  ├─ validate_birefnet.py                             PyTorch ↔ CoreML mask diff check
  ├─ bench_birefnet.py                                per-compute-unit benchmark + demo mask render
  └─ compare_modes.py                                 grid_sample vs plain-conv ablation
```

Both `.mlpackage` files were produced from the published HuggingFace
checkpoints (`ZhengPeng7/BiRefNet`, `ZhengPeng7/BiRefNet_lite`) at fixed
**1024×1024** input resolution, FP16 weight precision, `mlprogram` format,
targeting `minimum_deployment_target=macOS14`.

### Input / output contract

- **Input** `input`: `MLMultiArray` shape `[1, 3, 1024, 1024]`, dtype `float32`,
  channel order RGB, pre-normalized with ImageNet stats
  (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Output** `mask`: `MLMultiArray` shape `[1, 1, 1024, 1024]`, dtype `float32`,
  values in `[0, 1]` (sigmoid). Resize to the source image dimensions for the
  alpha channel.

The caller does the resize + normalization. This was deliberate — folding it
into the model via `ImageType` requires per-channel scale (CoreML only allows
a single scalar `scale`), so we'd lose accuracy on either R, G, or B.

---

## Why the Neural Engine doesn't work here

BiRefNet's decoder uses `ASPPDeformable`, which is built on **deformable
convolution v2**. The trained checkpoint has small but non-zero
`offset_conv` / `modulator_conv` weights, so we can't ignore them — dropping
the deformable behavior produces visibly broken masks (holes inside objects,
edge halos), even though the binary-mask IoU is still 0.95.

CoreML has no deformable-conv op. Two options to express it:

1. **`grid_sample`-based unroll** (what this build does). One `grid_sample`
   per kernel position. Works on GPU/CPU. **ANE compiler cannot lower
   `grid_sample` at all** — `ANECCompile` produces "Error in building plan"
   and the load call hangs inside `com.apple.anef.p3` if you ask for ANE.

2. **Custom MIL op for deformable conv.** Buys nothing for ANE (there is no
   ANE op for it either), only matters for shipping a single op instead of
   ~240 small ones to CPU/GPU. Not implemented.

So the Neural Engine is simply unreachable for the published BiRefNet weights.
The only way to get full-ANE BiRefNet would be to **retrain** the dec_att
blocks as plain `ASPP` — out of scope here.

> Behavior to expect from CoreML when you target `.all`:
> CoreML's compute-plan analysis will try ANE first, see the unsupported op,
> and then *should* fall back. In practice for this model the planner hangs
> instead. **Use `.cpuAndGPU` explicitly.**

---

## Performance, measured

Apple Silicon, 1024×1024 fixed shape, FP16 weights, 3-iter mean after
2 warm-ups, single thread, no other GPU load.

**Lite (swin_v1_t backbone, 90 MB mlpackage):**

| Compute units      | Predict (ms) | Notes |
|--------------------|-------------:|-------|
| `cpuOnly`          | ~750         | Floor. Use only as fallback. |
| `cpuAndGPU`        | ~350         | **Production.** ~2.1× over CPU. |
| `cpuAndNeuralEngine` | hangs      | ANECompile cannot lower the graph. |
| `all`              | hangs        | Same; planner tries ANE first. |

**General (swin_v1_l backbone, 447 MB mlpackage):**

| Compute units      | Predict (ms) | Notes |
|--------------------|-------------:|-------|
| `cpuOnly`          | ~2150        | Heavy. |
| `cpuAndGPU`        | ~980         | **Production.** ~2.2× over CPU. |
| `cpuAndNeuralEngine` | hangs      | Same root cause. |
| `all`              | hangs        | Same. |

The GPU has plenty of headroom for batched/streamed inference because the
model is bandwidth-light per-op.

---

## How to integrate (Swift)

```swift
import CoreML
import CoreImage

let config = MLModelConfiguration()
config.computeUnits = .cpuAndGPU              // critical — do NOT use .all
let model = try BiRefNet_lite(configuration: config)

// Build the [1, 3, 1024, 1024] float32 input from your CIImage / CGImage
// after resizing to 1024×1024 and applying ImageNet normalization.
let input = try makeNormalizedTensor(image: ciImage)  // your code
let output = try model.prediction(input: input)
let mask = output.mask                                 // [1, 1, 1024, 1024]
```

If you want to give the user a "best-effort accelerated" toggle, gate
`.cpuAndGPU` vs `.cpuOnly` on `MTLCreateSystemDefaultDevice()` being
non-nil. Never expose `.all` — see above.

---

## What runs *where* on the M-series GPU

Most of the wallclock is in two places, both GPU-friendly:

1. **Swin transformer encoder** — window attention, `LayerNorm`, MLP,
   `roll`/`unroll` shuffles. All standard Metal kernels, no ANE-only paths.
2. **Deformable ASPP decoder unrolled into ~240 `grid_sample` calls.**
   `grid_sample` runs on the Metal `resample` op. This is the part that
   would have been "free" on a non-Mac NPU; on macOS it's GPU work.

Some constants from the trace get baked in (window sizes, padding asserts):
the `.mlpackage` is shape-locked to 1024×1024. To support a different
resolution, re-run `convert/convert_to_coreml.py <variant> --resolution N`
with the new fixed N. Re-tracing is **the** way — don't try a flexible-shape
range, it disables most optimizations and bloats compile time further.

---

## Conversion cost

| Model | Backbone | Trace | CoreML convert | `.mlpackage` |
|---|---|---:|---:|---:|
| lite    | swin_v1_t | ~25 s | ~45 s | 90 MB |
| general | swin_v1_l | ~80 s | ~45 s | 447 MB |

Critical: `ct.convert(..., compute_units=ct.ComputeUnit.CPU_AND_GPU, ...)`.
Without this, coremltools spends 80+ minutes per model trying (and failing)
to compile an ANE plan at save time — on the general model that attempt was
killed silently with no traceback, leaving no output. The save call must be
told not to bother with ANE since the graph isn't ANE-lowerable.

CoreML convert itself is graph-pass-bound, not weight-bound. The cost comes
from the K×K grid_sample unroll in
`convert/deformable_patch.py:deform_conv2d_traceable` producing many small
ops the MIL passes have to walk. Conversion is a one-shot offline step —
model load at runtime is ~3 s on lite, ~5 s on general; prediction is the
table above.

---

## Operational gotchas

- **Don't pass `MLComputeUnits.all`.** The compile call goes to ANE and stalls
  in `com.apple.anef.p3`. Saved process samples confirm this. Stick to
  `.cpuAndGPU`.
- **First prediction is slower.** CoreML JIT-compiles the Metal pipelines
  on first run; warm subsequent runs are what the benchmark table reports.
  Issue one warm-up `predict()` after `MLModel(contentsOf:)`.
- **Don't FP32-convert later.** The `.mlpackage` is FP16. Casting it back to
  FP32 won't recover precision; recompute from the PyTorch checkpoint with
  `compute_precision=ct.precision.FLOAT32` in the convert script.
- **Memory.** Lite peaks at ~1 GB RSS during prediction; general at ~3 GB.
  Both are fine on 8 GB unified memory, comfortable on 16 GB+. During
  *conversion* (not runtime), general peaked at ~5 GB RSS.
- **Numerical parity.** The CoreML mask matches the PyTorch mask to FP16
  precision (max abs diff ~3e-5 on a 1024² mask). Differences only show up
  near binarization edges, well within sigmoid noise.

---

## If you ever do want ANE

The only path to a fully-on-ANE BiRefNet is to **retrain or fine-tune** with
`dec_att='ASPP'` instead of `'ASPPDeformable'`. The change is one line in
`birefnet.py` Config, but the dec_att weights need to be relearned (plain
ASPP has different shapes — `_ASPPModule` instead of `_ASPPModuleDeformable`).
For our use case the GPU path is fast enough that this isn't worth doing
unless we hit a battery/thermal wall.

---

# Part 2 — YOLOv8 (object detection)

## TL;DR

| | Goal | Reality |
|---|---|---|
| **Apple Neural Engine (ANE)** | Run the whole model here | **Yes — works as intended.** ~5–6× faster than CPU, ~3× faster than GPU. No fallbacks. |
| **Metal GPU** | Secondary acceleration | Works, ~2× over CPU. Use only if ANE isn't available. |
| **CPU** | Fallback only | Real-time on nano/small, gets heavy on l/x. |

**Load YOLOv8 with `MLComputeUnits.all` (or `.cpuAndNeuralEngine`). This is the opposite of the BiRefNet recommendation** — YOLOv8 has nothing in its graph that breaks ANE.

## What's in this repo

```
ai-models/yolo/yolov8n.mlpackage        6.2 MB   nano        — 2 ms/frame on ANE
ai-models/yolo/yolov8s.mlpackage       21.5 MB   small       — 3.5 ms/frame on ANE
ai-models/yolo/yolov8m.mlpackage       49.6 MB   medium      — 7 ms/frame on ANE
ai-models/yolo/yolov8l.mlpackage       83.5 MB   large       — 13 ms/frame on ANE
ai-models/yolo/yolov8x.mlpackage      130.3 MB   extra-large — 20 ms/frame on ANE
convert/
  ├─ convert_yolo.py    wraps ultralytics.YOLO.export(format="coreml", nms=True)
  └─ bench_yolo.py      per-variant per-compute-unit benchmark (subprocess-isolated)
```

The `.mlpackage` files have **NMS baked in** (`nms=True` at export). They take a 640×640 RGB image as `imageType` input and return decoded boxes/scores/classes directly — no Python-side decoding needed.

## Conversion

Used `ultralytics.YOLO('yolov8X.pt').export(format='coreml', nms=True)`. Ultralytics' exporter calls coremltools under the hood and wires up the right pre/post-processing pipeline (input normalization, NMS layer, output reshape). Each variant exported in 1.5–5.4 seconds — no patches, no monkey-patching, just works.

Export does *not* attempt ANE compile at save time (unlike a hand-rolled coremltools call against an ANE-unsupported graph). So unlike BiRefNet, you can call `.export(format='coreml')` directly without worrying about hangs.

## Performance, measured

Apple Silicon, 640×640 image, FP32 weights (ultralytics default — set `half=True` to halve filesize), 5-iter mean after 2 warm-ups, single-process subprocess-isolated:

| Variant   | mlpackage | `cpuOnly` | `cpuAndGPU` | `cpuAndNeuralEngine` | `all` |
|-----------|----------:|----------:|------------:|---------------------:|------:|
| yolov8n   |   6.2 MB  |  10.4 ms  |    6.3 ms   |   **2.0 ms**         | 2.0 ms |
| yolov8s   |  21.5 MB  |  20.7 ms  |   10.4 ms   |   **3.5 ms**         | 3.5 ms |
| yolov8m   |  49.6 MB  |  43.8 ms  |   23.7 ms   |   **6.9 ms**         | 7.0 ms |
| yolov8l   |  83.5 MB  |  79.5 ms  |   43.8 ms   |  **13.0 ms**         | 13.1 ms |
| yolov8x   | 130.3 MB  | 118.0 ms  |   67.4 ms   |  **20.1 ms**         | 20.0 ms |

ANE speedup over CPU is ~5–6× across all sizes; over GPU is ~3×. `all` and `cpuAndNeuralEngine` are identical — confirming the whole network is being placed on ANE, no per-op fallback. ANE load time is ~3× longer than CPU/GPU (it compiles a dedicated ANE plan), but that's a one-shot cost paid at app start.

Frame rates for reference:
- yolov8n on ANE → **500 FPS** (real-time live video, ample headroom)
- yolov8s on ANE → **285 FPS**
- yolov8m on ANE → **145 FPS**
- yolov8l on ANE → **77 FPS**
- yolov8x on ANE → **50 FPS** (still real-time at 60Hz capture with a buffer)

## Why YOLOv8 works on ANE and BiRefNet doesn't

YOLOv8 is built entirely from ops the Neural Engine has hardware support for: `conv2d`, `BatchNorm`, `SiLU`, `concat`, `upsample` (nearest), `MaxPool`, and a few `Mul`/`Add`/`Reshape`. The detection head and baked-in NMS are also pure tensor ops. No `grid_sample`, no `deform_conv2d`, no irregular indexing — none of the layer types that send CoreML's ANE compiler into "Error in building plan" or `com.apple.anef.p3` purgatory.

This is why "convert to CoreML and target ANE" gives wildly different outcomes for the two model families in this repo. The Neural Engine is hardwired to specific ops; everything else falls back to GPU (best case) or hangs the compiler (worst case, what BiRefNet hits).

## Swift integration

```swift
import CoreML
import Vision

let config = MLModelConfiguration()
config.computeUnits = .all                          // ANE first, fallback as needed
let coreml = try MLModel(contentsOf: pkgURL, configuration: config)
let model = try VNCoreMLModel(for: coreml)

let request = VNCoreMLRequest(model: model) { req, _ in
    guard let results = req.results as? [VNRecognizedObjectObservation] else { return }
    for obs in results {
        // obs.boundingBox is normalized [0,1]; obs.labels[0] is the top class.
    }
}
request.imageCropAndScaleOption = .scaleFill        // YOLO expects 640×640 stretched

let handler = VNImageRequestHandler(cgImage: image)
try handler.perform([request])
```

Because NMS is baked in, you can use `VNRecognizedObjectObservation` and get decoded detections directly — no manual decode loop, no Python-side NMS, no extra dependencies.

## Operational notes

- **Variant choice.** For a live-camera use case, `yolov8n` or `yolov8s` is plenty (500/285 FPS leaves headroom for pre/post work and other models running in parallel). Pick `m` or `l` only if you have throughput headroom *and* are seeing accuracy loss on the smaller variants.
- **FP16.** Ultralytics' default export is FP32 weights. Re-export with `half=True` to halve `.mlpackage` size; ANE already runs FP16 internally, so the speed delta is small but the binary size win is real.
- **Image size.** Exported at 640×640. Re-run `convert_yolo.py --imgsz 320` (or 1280) if you want a different fixed input.
- **Bench isolation.** `bench_yolo.py` runs each cell in a subprocess with a 120s timeout so an ANE-compile hang in one variant can't poison the rest of the table. None of the YOLO variants hit this — included as defensive infrastructure that *did* matter for BiRefNet.
- **NMS.** Built-in NMS uses default thresholds (`conf=0.25`, `iou=0.45`). To override, re-export with custom thresholds via ultralytics, or strip NMS (`nms=False`) and apply your own.

---

# Part 3 — MoGe-2 (monocular 3D geometry)

## TL;DR

| | Goal | Reality |
|---|---|---|
| **Apple Neural Engine (ANE)** | Run on ANE for power/perf | **Works, but partial.** ~1.7× over CPU, only ~1.2× over GPU — most of the graph runs on ANE, some ops fall back. |
| **Metal GPU** | Solid runner-up | ~1.4× over CPU. Pick this if you don't want the long ANE compile. |
| **CPU** | Fallback | Works but slow (~380 ms / frame). |

**Load with `MLComputeUnits.all` (CoreML will route ANE-friendly ops to ANE and the rest to GPU/CPU automatically).** This is the same recommendation as YOLOv8 — MoGe-2's graph is mostly ANE-lowerable, unlike BiRefNet's.

## What's in this repo

```
ai-models/moge/model.pt                                    Source PyTorch checkpoint (MoGe-2 + ViT-B/14)
ai-models/moge/moge2_504x672_t1728.mlpackage   (~203 MB)   FP16 CoreML model, fixed 504×672 input
convert/
  ├─ convert_moge.py                                       Conversion driver — applies the patches below
  ├─ bench_moge.py                                         Per-compute-unit benchmark
  └─ validate_moge.py                                      PyTorch ↔ CoreML diff check
```

The CoreML model is shape-locked to a **fixed 504×672 RGB input** (`num_tokens=1728`, a perfect 14-pixel-patch fit so the encoder's internal resize is a no-op). For other resolutions, re-run `convert_moge.py --height H --width W --tokens T` — pick `T ≈ (H/14)·(W/14)`.

### Input / output contract

- **Input** `image`: `MLMultiArray [1, 3, 504, 672]`, float32, RGB in `[0, 1]`. The encoder applies ImageNet normalization internally — don't pre-normalize on the caller side.
- **Output**
  - `points`: `[1, 504, 672, 3]` — 3D point map in model space.
  - `normal`: `[1, 504, 672, 3]` — unit surface normals.
  - `mask`: `[1, 504, 672]` — sigmoid mask in `[0, 1]` (sky / very-far separator).
  - `metric_scale`: `[1]` — single scalar, multiplies `points` to get metric units.

Numerical match against PyTorch is within ~3e-3 abs / ~1e-3 rel — i.e. FP16 quantization noise, no semantic difference.

## Performance, measured

Apple Silicon, MoGe-2 + DINOv2 ViT-B/14, 504×672 input, FP16 weights, 5-iter mean after 2 warm-ups, subprocess-isolated:

| Compute units      | Load (s) | Predict (ms) | Speedup vs CPU |
|--------------------|---------:|-------------:|---------------:|
| `cpuOnly`          | 0.7      | 384          | 1.0× |
| `cpuAndGPU`        | 0.7      | 269          | 1.4× |
| `cpuAndNeuralEngine` | 11.1   | **228**      | **1.7×** |
| `all`              | 11.2     | 230          | 1.7× |

`cpuAndNeuralEngine` and `all` give the same predict time — ANE is being used. The 11-second load is the ANE compiler producing a dedicated plan (one-shot, paid at app start; subsequent loads of the same compiled plan are cached).

Reference points:
- ~228 ms ANE = **4.4 FPS** at 504×672 — fast enough for interactive single-shot use, but you wouldn't drive live video with the full model.
- For higher throughput, run on a lower-resolution variant (drop to e.g. 392×518, `tokens≈1024`) — ANE latency scales roughly with the ViT token count squared.

## Why ANE is only partial here (unlike YOLOv8)

MoGe-2's encoder is DINOv2 ViT-B/14: 12-layer Transformer with multi-head self-attention, LayerNorm, GELU (the SwiGLU variant is not used here). The decoder neck is res-blocks + ConvTranspose2d upsampling + a final bilinear interp. Most of those ops are ANE-supported, but:

- **`F.interpolate(..., mode='bilinear')` at non-aligned scales** in the head can fall back to GPU in some plans.
- **The `permute`/`flatten`/`unflatten` reshapes** between conv- and token-shaped tensors in the ViT often live in CPU placeholders.
- **ANE's attention path** handles standard SDPA well, but the projection-then-stack pattern MoGe uses to combine intermediate-layer features adds permutes that ANE can't always fuse.

The result is "mostly ANE with handoffs," and the handoffs cost wall-clock. You still want ANE — it's faster than GPU here — but the gain isn't the 3× we see on YOLO's all-conv graph.

## What had to be patched to make the trace work

This is the work-record for the conversion script, captured in case the same patches are needed for the next ViT-shaped model.

1. **`onnx_compatible_mode = True`** on the encoder. Drops antialiasing in the first `F.interpolate`, which coremltools can't lower.
2. **`enable_pytorch_native_sdpa()`** so DINOv2 attention uses `torch.nn.functional.scaled_dot_product_attention` (coremltools maps this to a single ANE-friendly attention op).
3. **Pre-bake the position embedding.** DINOv2 dynamically bicubic-interpolates `pos_embed` for non-default token grids. coremltools 9 has no `upsample_bicubic2d` converter. Fix: precompute the bicubic-resized `pos_embed` for our fixed token grid (36×48) in eager PyTorch and replace `interpolate_pos_encoding` with a method that returns the precomputed constant.
4. **Pre-build the UV grids.** MoGe.forward calls `normalized_view_plane_uv(...)` 5 times (one per feature level) with `aspect_ratio = img_w / img_h` from `image.shape`. Under tracing this leaves a `linspace`+`meshgrid` chain that coremltools rejects (`meshgrid received non-1d tensor`). Fix: precompute all 5 UV grids before tracing starts and swap `normalized_view_plane_uv` for a lookup that returns the relevant pre-built constant.

All four patches live in `convert/convert_moge.py`. None of them change the weights or alter outputs above FP16 noise.

## Operational gotchas

- **ANE load takes ~11 s.** This is the ANE compiler producing a specialized plan. Subsequent loads of the same compiled plan are cached on disk by CoreML. Issue one warm-up `predict()` after model load.
- **Memory.** Lite YOLO peaks at ~1 GB; MoGe-2 peaks at ~3 GB RSS during prediction. Comfortable on 16 GB unified memory.
- **`compute_units` at convert time.** Unlike BiRefNet, MoGe-2 *does* compile a valid ANE plan, so `ct.convert(..., compute_units=ct.ComputeUnit.ALL)` is safe here. We used `CPU_AND_GPU` in `convert_moge.py` only because GPU-target compile is fastest at save time; ANE-target plan gets built lazily on first `MLModel(...)` load with `.all`.
- **Output shape.** `points`/`normal` are returned in `[B, H, W, 3]` (channels-last). If you need `[B, 3, H, W]`, transpose Swift-side.
- **`metric_scale` interpretation.** MoGe-2 outputs an `exp`-mapped scale. Multiply `points * metric_scale` to get metric-space coordinates; without it, `points` is in normalized model space.

## Swift integration

```swift
import CoreML

let config = MLModelConfiguration()
config.computeUnits = .all                       // ANE for what fits, GPU/CPU for the rest
let model = try MLModel(contentsOf: pkgURL, configuration: config)

// Build 1×3×504×672 float32 input in [0,1]
let input = try MoGe2_504x672Input(image: pixelBuffer)   // generated wrapper
let output = try model.prediction(from: input)
let points = output.featureValue(for: "points")!.multiArrayValue!         // [1,504,672,3]
let normal = output.featureValue(for: "normal")!.multiArrayValue!          // [1,504,672,3]
let mask   = output.featureValue(for: "mask")!.multiArrayValue!            // [1,504,672]
let scale  = output.featureValue(for: "metric_scale")!.multiArrayValue!    // [1]
```

The first `prediction` call is slow (cold ANE plan + Metal warm-up). After that, you get the ~228 ms / frame from the table above.

## When NOT to use this

- **Live video.** 4 FPS is too slow for real-time. Either drop the input resolution or run on a smaller geometry model.
- **iOS/iPad without enough RAM.** 3 GB peak is fine on M-series Macs and recent iPad Pros; on lower-tier iPhones, monitor memory pressure.
- **Variable input resolutions.** The `.mlpackage` is shape-locked. If your pipeline genuinely needs multi-resolution, either re-convert per-resolution and dispatch to the right model, or accept always-resize-to-504×672 as a pre-processing step.

---

# Part 4 — TinyRoMa (dense image matching)

> See `roma_production.md` for the full discussion. Short version below.

## TL;DR

| | Goal | Reality |
|---|---|---|
| **Apple Neural Engine** | Run on ANE | **Worse than CPU.** ANE compiles successfully but the model has two `grid_sample` ops that force CPU↔ANE memory crossings on every forward; the handoff cost dominates. |
| **Metal GPU** | Acceleration path | **Yes — this is the production target.** ~12 ms / frame at 480×640. |
| **CPU** | Fallback | ~22 ms / frame. Acceptable. |

**Load TinyRoMa with `MLComputeUnits.cpuAndGPU`. Explicitly *do not* use `.all` — for this model ANE is a regression.**

## What's in this repo

```
ai-models/roma/tiny_roma_v1_480x640.mlpackage   (~5.5 MB)   FP16 CoreML model, fixed 480×640 input
convert/
  ├─ convert_roma.py                                        Conversion driver with static-shape patches
  ├─ bench_roma.py                                          Per-compute-unit benchmark (subprocess-isolated)
  └─ validate_roma.py                                       PyTorch ↔ CoreML diff check
docs/roma_production.md                                     Full RoMa-specific notes
```

Total weights: ~17 MB upstream (10.9 MB TinyRoMa matcher + 5.96 MB XFeat encoder),
compressed to a single **5.5 MB FP16 `.mlpackage`**. That's the smallest model
in this repo by an order of magnitude.

## Input / output contract

- **Inputs:** `im_A`, `im_B` — both `MLMultiArray [1, 3, 480, 640]`, float32, RGB in `[0, 1]`.
- **Outputs:**
  - `coarse_flow` `[1, 2, 60, 80]`, `coarse_certainty` `[1, 1, 60, 80]` — stride 8.
  - `fine_flow` `[1, 2, 120, 160]`, `fine_certainty` `[1, 1, 120, 160]` — stride 4.

Flow is normalized `[-1, 1]` over `im_B`. H, W must be multiples of 32.

## Performance, measured

Apple Silicon, 480×640 input pair, FP16 weights, 5-iter mean after 2 warm-ups, subprocess-isolated:

| Compute units      | Load (s) | Predict (ms) | vs CPU |
|--------------------|---------:|-------------:|-------:|
| `cpuOnly`          | 0.10     | 22.4         | 1.0× |
| `cpuAndGPU`        | 0.18     | **12.1**     | **1.9×** |
| `cpuAndNeuralEngine` | 0.83   | 84.3         | 0.27× *(slower)* |
| `all`              | 0.63     | 21.8         | ≈ CPU |

~12 ms on GPU = **~80 FPS at 480×640** — easily real-time for video matching.

## Why ANE is worse than CPU here

TinyRoMa has two `F.grid_sample` calls (warping `im_B` features by the
predicted flow at coarse and fine resolutions). `grid_sample` has no ANE
implementation. So CoreML's ANE plan looks like:

```
[XFeat encoder on ANE] -> handoff to CPU -> [grid_sample on CPU] -> handoff to ANE
  -> [coarse_matcher on ANE] -> handoff to CPU -> [grid_sample on CPU]
  -> handoff to ANE -> [fine_matcher on ANE]
```

For a heavyweight model the handoffs are amortized. For a 2.84M-parameter
model where the *compute* is tiny but the *handoff is fixed*, the handoff
dominates and you get a net slowdown. CPU-only avoids handoffs entirely
and ends up faster. GPU is faster still because dense conv likes Metal.

This is the third distinct ANE outcome for grid_sample-containing graphs
in this repo:

- BiRefNet: graph rejected, compile hangs → no ANE.
- TinyRoMa: graph accepted but handoffs make ANE slower → don't use ANE.
- YOLOv8: no grid_sample, full ANE acceleration.

Rule of thumb extracted from these three: **`grid_sample` in your forward
means you can't realistically target ANE.** Either rewrite to avoid it
(see BiRefNet's deformable-conv-via-grid_sample reimplementation in this
repo for an example of why that's a separate research problem), or commit
to GPU.

## Numerical fidelity

CoreML vs PyTorch on a structured synthetic image pair: ~2–5% relative diff
on flow and certainty, dominated by an `argmax` inside `pos_embed` that
amplifies FP16 quantization noise into discrete pixel-level jumps. This is
not a conversion bug; it's a property of argmax-based dense matchers.
Convert with `--precision fp32` (→ ~11 MB) if you need sub-1% diff.

## Operational gotchas

- **Don't pass `MLComputeUnits.all`.** ANE is the wrong choice for this
  model. Use `.cpuAndGPU` explicitly.
- **Resize Swift-side, no built-in preprocessing.** The mlpackage assumes
  exactly 480×640 inputs already in `[0, 1]`. Re-convert with `--height H
  --width W` for a different shape (must be /32-divisible).
- **Argmax instability on uniform inputs.** With nearly-identical inputs
  (e.g., two frames of a textureless wall), the correlation volume has
  many similar peaks and FP16 quantization can dominate the argmax,
  causing flow predictions to look noisy. Real-image inputs with texture
  do not exhibit this.

## Swift integration

```swift
let config = MLModelConfiguration()
config.computeUnits = .cpuAndGPU                     // NOT .all
let model = try TinyRoMa(configuration: config)

let result = try model.prediction(im_A: tensorA, im_B: tensorB)
let fineFlow = result.featureValue(for: "fine_flow")!.multiArrayValue!
let fineCert = result.featureValue(for: "fine_certainty")!.multiArrayValue!
// Threshold by percentile of fineCert, then read pixel correspondences from fineFlow.
```

See `roma_production.md` for: full Swift integration walkthrough, the four
trace-time patches that had to be applied, full-RoMa-vs-TinyRoMa decision
matrix, and the broader pattern of grid_sample + ANE incompatibility.
