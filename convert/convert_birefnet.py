"""Convert a BiRefNet HuggingFace checkpoint to a CoreML .mlpackage.

Usage:
    python convert/convert_to_coreml.py lite
    python convert/convert_to_coreml.py general

Steps:
  1. Add the model directory to sys.path so its birefnet.py / BiRefNet_config.py imports.
  2. Patch DeformableConv2d.forward to use grid_sample (CoreML-compatible).
  3. Build the BiRefNet model and load weights from model.safetensors.
  4. Wrap as a sigmoid-only final-mask model, trace at fixed resolution.
  5. Convert with coremltools — FP16 mlpackage targeting ALL compute units.
"""
from __future__ import annotations
import argparse
import importlib
import pathlib
import sys
import time

import torch
import torch.nn as nn
from safetensors.torch import load_file


HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from deformable_patch import patch_deformable_conv  # noqa: E402
from paths import birefnet_variant_dir, birefnet_mlpackage, birefnet_safetensors, BIREFNET_DIR  # noqa: E402


def load_birefnet_module(variant: str):
    """Import the variant's birefnet.py + BiRefNet_config.py as a package.

    The HF model files do `from .BiRefNet_config import BiRefNetConfig`, so we
    have to treat the directory as a package. We give birefnet/<variant>/ a
    synthetic ModuleSpec and import its submodules with relative names.
    """
    model_dir = birefnet_variant_dir(variant)
    if not model_dir.exists():
        raise SystemExit(f"Model directory not found: {model_dir}")

    # Ensure BIREFNET_DIR is on sys.path so `import <variant>.birefnet` resolves.
    if str(BIREFNET_DIR) not in sys.path:
        sys.path.insert(0, str(BIREFNET_DIR))

    # Drop previously imported modules so a subsequent convert call for the
    # other variant gets a clean state.
    drop = [k for k in sys.modules if k == variant or k.startswith(f"{variant}.")]
    for k in drop:
        sys.modules.pop(k, None)
    # birefnet.py contains a module-level `config = Config()` — if it was imported
    # under the other variant it would have the wrong backbone baked in.
    for k in ("birefnet", "BiRefNet_config"):
        sys.modules.pop(k, None)

    import importlib.util as _util
    pkg_init = model_dir / "__init__.py"
    if not pkg_init.exists():
        pkg_init.write_text("")  # one-time creation; harmless empty file

    spec = _util.spec_from_file_location(
        variant, str(pkg_init),
        submodule_search_locations=[str(model_dir)],
    )
    pkg = _util.module_from_spec(spec)
    sys.modules[variant] = pkg
    spec.loader.exec_module(pkg)

    birefnet = importlib.import_module(f"{variant}.birefnet")
    cfg_mod = importlib.import_module(f"{variant}.BiRefNet_config")
    return birefnet, cfg_mod


class MaskOnly(nn.Module):
    """Wraps BiRefNet so it returns only the final-resolution sigmoid mask."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        preds = self.model(x)  # list of [B,1,H,W] tensors at inference time
        return torch.sigmoid(preds[-1])


def convert(variant: str, resolution: int = 1024) -> pathlib.Path:
    birefnet_mod, _ = load_birefnet_module(variant)

    # Patch deformable conv globally before any module is constructed.
    patch_deformable_conv(birefnet_mod.DeformableConv2d)

    # Build the BiRefNet config + model.
    config = birefnet_mod.BiRefNetConfig(bb_pretrained=False)
    model = birefnet_mod.BiRefNet(bb_pretrained=False, config=config)

    ckpt = birefnet_safetensors(variant)
    state = load_file(str(ckpt))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  warning: {len(missing)} missing keys, first 3: {missing[:3]}")
    if unexpected:
        print(f"  warning: {len(unexpected)} unexpected keys, first 3: {unexpected[:3]}")

    model.eval()
    wrapped = MaskOnly(model).eval()

    # Quick sanity forward.
    H = W = resolution
    example = torch.randn(1, 3, H, W)
    with torch.no_grad():
        y = wrapped(example)
    print(f"  forward OK — output shape {tuple(y.shape)}, range [{y.min():.3f}, {y.max():.3f}]")

    print("  tracing...")
    t0 = time.time()
    with torch.no_grad():
        traced = torch.jit.trace(wrapped, example, strict=False)
    print(f"  traced in {time.time()-t0:.1f}s")

    # Convert with coremltools.
    import coremltools as ct
    print(f"  converting with coremltools {ct.__version__}...")
    t0 = time.time()

    # ImageType lets the .mlpackage take a CGImage / NSImage directly.
    # BiRefNet preprocessing: ImageNet mean/std → bias = -mean/std, scale = 1/(255*std).
    # We expose a single (R,G,B) ImageType normalized to ImageNet stats.
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    bias = [-m / s for m, s in zip(mean, std)]
    # coremltools applies: pixel * scale + bias_channel, where pixel ∈ [0, 255].
    # We need: (pixel/255 - m) / s = pixel * (1/(255*s)) + (-m/s). Per-channel scale
    # isn't supported, so we pick a single scale and accept tiny per-channel error,
    # OR we hand-roll preprocessing with a TensorType input. We choose TensorType
    # so the caller does the (already-correct) normalization.
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="input", shape=(1, 3, H, W), dtype=float)],
        outputs=[ct.TensorType(name="mask", dtype=float)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        # Setting CPU_AND_GPU here skips the (always-failing, very slow) ANE
        # compile attempt at save time. The deformable conv unrolled to
        # grid_sample is not ANE-lowerable; without this, save spent ~80 min
        # on lite and outright killed the process on the general model.
        # Callers should also load with .cpuAndGPU at runtime.
        compute_units=ct.ComputeUnit.CPU_AND_GPU,
        minimum_deployment_target=ct.target.macOS14,
    )
    print(f"  converted in {time.time()-t0:.1f}s")

    out_path = birefnet_mlpackage(variant)
    mlmodel.short_description = (
        f"BiRefNet ({variant}) — image salient/object segmentation. "
        f"Input: NCHW {1}x3x{H}x{W}, ImageNet-normalized RGB float32. "
        f"Output: sigmoid mask, same HxW."
    )
    mlmodel.author = "ZhengPeng7/BiRefNet (converted)"
    mlmodel.license = "MIT"
    mlmodel.input_description["input"] = (
        f"RGB image normalized with ImageNet mean={mean} std={std}, "
        f"resized to {H}x{W}, NCHW float32."
    )
    mlmodel.output_description["mask"] = "Sigmoid mask in [0,1], NCHW float32 (B=1, C=1)."
    mlmodel.save(str(out_path))
    print(f"  saved {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["lite", "general"])
    ap.add_argument("--resolution", type=int, default=1024)
    args = ap.parse_args()
    convert(args.variant, args.resolution)


if __name__ == "__main__":
    main()
