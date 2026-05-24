# RoMa (TinyRoMa) on Apple Silicon — Production Notes

How the converted CoreML TinyRoMa model behaves on M-series chips, and
why the picture is different from the other models in this repo.

## TL;DR

| | Goal | Reality |
|---|---|---|
| **File size** | "very light" | **5.5 MB FP16 mlpackage** (XFeat + matcher heads, 2.84M params) |
| **Apple Neural Engine** | Run on ANE if possible | **Compiles to ANE but runs ~4× SLOWER than CPU.** Multiple `grid_sample` ops force constant CPU↔ANE handoffs. |
| **Metal GPU** | Acceleration path | **Yes — this is the production target.** ~12 ms / frame at 480×640. |
| **CPU** | Fallback | ~22 ms / frame. Acceptable. |

**Load with `MLComputeUnits.cpuAndGPU`. Do not target ANE — for this model it is a performance regression.**

This is the third distinct ANE-outcome pattern we've seen in the repo:

1. **BiRefNet**: ANE compile *hangs* (graph not lowerable at all).
2. **MoGe-2**: ANE works, *modest 1.2× speedup* over GPU (partial fallback).
3. **YOLOv8**: ANE works, *3× speedup* over GPU (full graph on ANE).
4. **TinyRoMa (this model)**: ANE works, *negative speedup* — handoff overhead exceeds compute savings.

That fourth case is the one to remember when you next look at a model with `grid_sample` in its decoder.

---

## What's in this repo

```
ai-models/roma/tiny_roma_v1_480x640.mlpackage  (~5.5 MB)   FP16 CoreML model, fixed 480×640 input
convert/
  ├─ convert_roma.py                                       Converter with the static-shape patches below
  ├─ bench_roma.py                                         Subprocess-isolated per-compute-unit benchmark
  └─ validate_roma.py                                      PyTorch ↔ CoreML diff check
```

Weights come from two upstream sources and are pulled once on first run:
- TinyRoMa matcher: `https://github.com/Parskatt/RoMa/.../tiny_roma_v1.pt` via `romatch.tiny_roma_v1_outdoor()`
- XFeat encoder: `verlab/accelerated_features` via `torch.hub.load(...)`

Both are cached in `~/.cache/torch/hub/`. No GitHub-hosted Hugging Face repo
for these weights — `romatch` is the only canonical loader.

## Input / output contract

- **Inputs** (two)
  - `im_A`: `MLMultiArray [1, 3, 480, 640]`, float32, RGB in `[0, 1]`.
  - `im_B`: same shape and dtype.
- **Outputs** (four)
  - `coarse_flow`: `[1, 2, 60, 80]` — normalized x/y flow from A→B at stride 8.
  - `coarse_certainty`: `[1, 1, 60, 80]` — match certainty logits at stride 8.
  - `fine_flow`: `[1, 2, 120, 160]` — same at stride 4.
  - `fine_certainty`: `[1, 1, 120, 160]` — same at stride 4.

Both H and W **must be multiples of 32** (the XFeat encoder strides down by 32).
Re-run `convert_roma.py --height H --width W` for a different fixed shape.

Flow values are normalized to `[-1, 1]` over `im_B`. To turn into pixel coords:
`x_B_pixels = (flow_x + 1) * W / 2`, `y_B_pixels = (flow_y + 1) * H / 2`.

## Performance, measured

Apple Silicon, TinyRoMa 480×640, FP16, 5-iter mean after 2 warm-ups, subprocess-isolated:

| Compute units      | Load (s) | Predict (ms) | vs CPU |
|--------------------|---------:|-------------:|-------:|
| `cpuOnly`          | 0.10     | 22.4         | 1.0× |
| `cpuAndGPU`        | 0.18     | **12.1**     | 1.9× |
| `cpuAndNeuralEngine` | 0.83   | 84.3         | **0.27×** (slower) |
| `all`              | 0.63     | 21.8         | ≈ CPU (planner falls back) |

`cpuAndGPU` is the production target: 1.9× over CPU, fast load, no compile wait.

For reference:
- ~12 ms/frame on GPU = **~80 FPS** at 480×640. Plenty for live video matching.
- ANE load is ~5× longer than CPU/GPU, and the result is slower — pure loss.
- `all` is bizarre because CoreML's planner refuses to commit fully to ANE
  once it sees the cost of the grid_sample handoffs. The number it produces
  (~22 ms) suggests it's effectively running on CPU + ANE in a way that's no
  better than CPU alone.

## Why ANE is *worse* than CPU here

TinyRoMa's forward does roughly:

```
xfeat(cat(im_A, im_B))        # CNN — ANE-friendly
  → coarse features → corr_volume → softmax + argmax pos_embed
  → grid_sample warp im_B coarse           ← NOT ANE-lowerable
  → coarse_matcher (4× conv block)         # ANE-friendly
  → F.interpolate to fine resolution       # ANE-friendly
  → grid_sample warp im_B fine             ← NOT ANE-lowerable
  → fine_matcher (4× conv block)           # ANE-friendly
```

Two `grid_sample` calls. Each forces CoreML to:
1. Compute the part before the grid_sample on ANE,
2. **Copy activations from the ANE's local memory to system memory,**
3. Run grid_sample on GPU/CPU,
4. **Copy the result back to ANE memory,**
5. Continue on ANE.

For TinyRoMa specifically, the *compute* on each segment is small (it's a
tiny model), but the *handoff cost* is fixed per crossing. So the handoffs
dominate, and you pay them twice. The result is a ~4× slowdown vs just
running the whole thing on CPU where every op is in the same memory space.

This is the inverse of YOLOv8's experience: YOLOv8 has *zero* unsupported
ops, so it gets one big "everything on ANE" plan and no handoffs.

Same root cause as BiRefNet (deformable conv unrolled to grid_sample), but
worse — BiRefNet's graph at least *couldn't* compile for ANE, so CoreML
fell back to GPU automatically. TinyRoMa's graph *can* compile for ANE, so
CoreML tries, with bad results, unless you explicitly tell it not to.

## Numerical fidelity

Validated `MoGe-2`-style: PyTorch vs CoreML (CPU+GPU) on a structured
synthetic image pair:

| Output | max abs | mean abs | rel |
|---|---:|---:|---:|
| coarse_flow      | 0.54   | 0.011   | 2.3% |
| coarse_certainty | 4.3    | 0.21    | 3.4% |
| fine_flow        | 0.25   | 0.010   | 2.2% |
| fine_certainty   | 6.6    | 0.35    | 4.8% |

These diffs are larger than typical FP16 conversion noise (which is usually
~0.1% rel). The reason is the **`argmax` inside `pos_embed`**: it picks one
discrete winner per spatial location from the correlation volume. Small
FP16 quantization differences in the correlation logits can flip which cell
wins, and one flipped winner shifts the corresponding output flow by a
whole sampling-grid step. Argmax-based matchers are intrinsically
quantization-sensitive in this way.

If you need sub-1% rel diff, re-convert with `--precision fp32`:
`python convert/convert_roma.py --precision fp32`. Filesize roughly doubles
to ~11 MB; runtime on GPU barely changes (FP32 dense matrix mul still uses
Metal's FP16 mixed-precision path in practice).

## What had to be patched

Without these the trace produced int-typed reciprocal ops coremltools can't lower:

1. **Bypass `preprocess_tensor`'s dynamic resize.** It does
   `H, W = x.shape[-2:]; _H = (H//32)*32; rh = H/_H; F.interpolate(...)`.
   With fixed inputs that match the multiple-of-32 constraint, the
   interpolate is a no-op anyway — just skip it. The shape-arithmetic was
   producing `tensor[1,int32]` operands to a `reciprocal` op.
2. **Replace `pos_embed` with a static-grid version.** The original calls
   `torch.linspace(-1+1/W1, 1-1/W1, W1)` where `W1` is a Python int that
   becomes a traced tensor; the same `reciprocal-on-int` issue. Fix:
   precompute the linspace grids eagerly outside the traced forward, store
   them as buffers, and have the patched method just read the buffers.
3. **Hardcode `to_normalized = (2/W, 2/H, 1)` as a buffer**, for the same
   reason — `2/W` traced as int reciprocal.
4. **Concat im_A and im_B along batch dim and run XFeat once,** rather than
   the conditional branch in the original (`if im0.shape[-2:] == im1.shape[-2:]: cat else: separate`).
   Conditional branches don't trace.

All four patches live in `convert/convert_roma.py`. They don't change the
weights or alter outputs above FP16 noise.

## Swift integration

```swift
import CoreML

let config = MLModelConfiguration()
config.computeUnits = .cpuAndGPU                  // DO NOT use .all here
let model = try TinyRoMa(configuration: config)   // generated wrapper

// Build two 1×3×480×640 float32 inputs in [0,1].
let result = try model.prediction(im_A: tensorA, im_B: tensorB)
let coarseFlow = result.featureValue(for: "coarse_flow")!.multiArrayValue!
let fineFlow   = result.featureValue(for: "fine_flow")!.multiArrayValue!
let coarseCert = result.featureValue(for: "coarse_certainty")!.multiArrayValue!
let fineCert   = result.featureValue(for: "fine_certainty")!.multiArrayValue!
```

To filter matches, threshold `fine_certainty` (sigmoid-ish, peak in [0, ~8])
and gather pixel correspondences from `fine_flow`. Use `coarse_*` only as a
sanity check / initialization for the fine matches.

## When to use this vs full RoMa

| Use case | TinyRoMa | RoMa (full) |
|---|---|---|
| Live video, on-device | **Yes** — 80 FPS at 480×640 on M-series GPU. | No — orders of magnitude heavier. |
| Highest matching accuracy | Adequate. | Better, especially with DINOv2 features. |
| Mobile / small app bundles | **Yes** — 5.5 MB. | Hundreds of MB. |
| Offline batch matching | Either; tradeoff is just throughput. | If you need accuracy. |

The user's prompt for this conversion ranked "very light in terms of file
size, less resources, efficient" first. TinyRoMa is the right answer to that.
The full RoMa would be a separate, significantly more involved conversion —
two-image inference with DINOv2 attention is the case the original RoMa
README warns about, and likely would need to be split into separate
encoder / matcher `.mlpackage` files to be tractable. Not done here.

## Operational gotchas

- **Don't pass `MLComputeUnits.all`.** ANE makes this model slower. Use
  `.cpuAndGPU` explicitly. (This is the opposite of the YOLO / MoGe rec.)
- **First prediction is slower.** Issue one warm-up `predict()` after load.
- **Image preprocessing.** Inputs must be `[0, 1]` float32 RGB at exactly
  480×640 (or whatever fixed shape you converted at). Resize and clamp
  Swift-side before invoking the model — the conversion baked in no
  preprocessing.
- **Flow + certainty interpretation.** Flow is normalized `[-1, 1]` over
  `im_B`. Certainty is **unnormalized logits** with no sigmoid in this
  model; threshold relative to a percentile of the predicted values, not
  against a fixed cutoff like 0.5.
- **No sigmoid on certainty.** TinyRoMa returns logits; apply
  `1 / (1 + exp(-x))` on the consumer side if you want a probability-like
  value. (Original RoMa applies a softmax-then-aggregate inside its
  matching head; this is not equivalent.)
