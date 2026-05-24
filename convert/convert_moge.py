"""Convert MoGe-2 (moge/model.pt) to a CoreML .mlpackage.

MoGe-2 takes a variable-resolution RGB image and emits a 3D point map,
surface normal map, sky mask, and a metric-scale scalar. CoreML needs a
fixed shape, so we trace at a chosen (H, W) and num_tokens.

Default: 504×672 RGB input, num_tokens=1728 (= 36×48 patches @ 14px each,
i.e. the encoder's resize is a no-op for this exact resolution). Adjust
via --height/--width/--tokens if you need a different fixed shape.
"""
from __future__ import annotations
import argparse
import pathlib
import sys
import time

import torch
import torch.nn as nn


HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import MOGE_CHECKPOINT, moge_mlpackage  # noqa: E402


class MoGeWrapper(nn.Module):
    """Trace-friendly wrapper: takes image only, returns a flat tuple."""
    def __init__(self, moge, num_tokens: int):
        super().__init__()
        self.moge = moge
        self.num_tokens = num_tokens

    def forward(self, image):
        out = self.moge(image, num_tokens=self.num_tokens)
        # Order: points (H, W, 3), normal (H, W, 3), mask (H, W), metric_scale ()
        return out["points"], out["normal"], out["mask"], out["metric_scale"]


def freeze_pos_embed_for_shape(backbone, token_rows: int, token_cols: int):
    """Precompute the interpolated pos_embed for a fixed token grid and patch
    `interpolate_pos_encoding` to return that constant.

    Removes the dynamic bicubic upsample (which coremltools 9 can't lower) and
    is also slightly faster at inference. Pre-trained pos_embeds are smooth in
    practice so the choice of interp mode barely matters anyway.
    """
    import math
    import torch.nn.functional as F

    pos_embed = backbone.pos_embed.float()  # [1, 1+N, dim]
    class_pos = pos_embed[:, :1, :]
    patch_pos = pos_embed[:, 1:, :]
    N = patch_pos.shape[1]
    M = int(math.sqrt(N))
    assert M * M == N, f"pos_embed not square: {N}"
    dim = patch_pos.shape[-1]
    # Reshape to [1, dim, M, M], bicubic-interp to [1, dim, rows, cols], flatten.
    grid = patch_pos.reshape(1, M, M, dim).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(token_rows, token_cols),
                         mode="bicubic", antialias=False, align_corners=False)
    interp = grid.permute(0, 2, 3, 1).flatten(1, 2)
    frozen = torch.cat([class_pos, interp], dim=1).to(backbone.pos_embed.dtype)
    backbone.register_buffer("frozen_pos_embed", frozen, persistent=False)

    def interpolate_pos_encoding(self, x, w, h):
        return self.frozen_pos_embed

    import types
    backbone.interpolate_pos_encoding = types.MethodType(interpolate_pos_encoding, backbone)


def precompute_uv_grids(aspect_ratio: float, base_h: int, base_w: int):
    """Build the 5 UV grids MoGe.forward iterates over, eagerly. Returns a
    dict mapping (width, height) -> tensor of shape [H, W, 2].
    """
    grids = {}
    ar = float(aspect_ratio)
    span_x = ar / (1 + ar ** 2) ** 0.5
    span_y = 1.0 / (1 + ar ** 2) ** 0.5
    for level in range(5):
        w = base_w * 2 ** level
        h = base_h * 2 ** level
        u = torch.linspace(-span_x * (w - 1) / w, span_x * (w - 1) / w, w,
                           dtype=torch.float32)
        v = torch.linspace(-span_y * (h - 1) / h, span_y * (h - 1) / h, h,
                           dtype=torch.float32)
        uu, vv = torch.meshgrid(u, v, indexing="xy")
        grids[(w, h)] = torch.stack([uu, vv], dim=-1).contiguous()
    return grids


def patch_uv_for_trace(uv_grids):
    """Replace normalized_view_plane_uv with one that looks up a pre-built
    constant. Crucially: the constants are *created outside the traced
    forward*, so the tracer records a constant load, not linspace+meshgrid.
    """
    from moge.utils import geometry_torch
    from moge.model import v2 as moge_v2

    def patched(width, height, aspect_ratio=None, dtype=None, device=None):
        uv = uv_grids[(int(width), int(height))]
        # Note: any dtype/device casts here become traced ops, but those
        # coremltools handles fine (cast, to_device are trivial).
        if dtype is not None and uv.dtype != dtype:
            uv = uv.to(dtype=dtype)
        return uv

    geometry_torch.normalized_view_plane_uv = patched
    moge_v2.normalized_view_plane_uv = patched


def build_model(checkpoint: pathlib.Path, token_rows: int, token_cols: int,
                aspect_ratio: float):
    from moge.model.v2 import MoGeModel
    print(f"loading {checkpoint}...")
    ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    # Precompute UV grids OUTSIDE the traced forward, then install a lookup.
    uv_grids = precompute_uv_grids(aspect_ratio, token_rows, token_cols)
    patch_uv_for_trace(uv_grids)
    model = MoGeModel(**ckpt["model_config"])
    model.load_state_dict(ckpt["model"], strict=True)
    model.encoder.onnx_compatible_mode = True
    model.enable_pytorch_native_sdpa()
    freeze_pos_embed_for_shape(model.encoder.backbone, token_rows, token_cols)
    model.eval()
    return model


def convert(checkpoint, H, W, num_tokens, precision="fp16",
            compute_units="CPU_AND_NE"):
    # Derive (token_rows, token_cols) the same way MoGe's forward does, so
    # the frozen pos_embed matches what the trace produces.
    import math
    aspect_ratio = W / H
    base_h = round(math.sqrt(num_tokens / aspect_ratio))
    base_w = round(math.sqrt(num_tokens * aspect_ratio))
    print(f"token grid: rows={base_h} cols={base_w}  (encoder resizes image to "
          f"{base_h*14}x{base_w*14} before patch_embed)")
    moge = build_model(checkpoint, base_h, base_w, aspect_ratio=aspect_ratio)
    wrapper = MoGeWrapper(moge, num_tokens=num_tokens).eval()

    example = torch.randn(1, 3, H, W).clamp(0, 1)
    with torch.no_grad():
        outs = wrapper(example)
    for name, t in zip(("points", "normal", "mask", "metric_scale"), outs):
        print(f"  forward OK — {name}: shape={tuple(t.shape)}")

    print("tracing...")
    t0 = time.time()
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example, strict=False)
    print(f"traced in {time.time()-t0:.1f}s")

    import coremltools as ct
    print(f"converting with coremltools {ct.__version__}...")
    t0 = time.time()
    cu = getattr(ct.ComputeUnit, compute_units)
    prec = ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="image", shape=(1, 3, H, W), dtype=float)],
        outputs=[
            ct.TensorType(name="points", dtype=float),
            ct.TensorType(name="normal", dtype=float),
            ct.TensorType(name="mask", dtype=float),
            ct.TensorType(name="metric_scale", dtype=float),
        ],
        convert_to="mlprogram",
        compute_precision=prec,
        compute_units=cu,
        minimum_deployment_target=ct.target.macOS14,
    )
    print(f"converted in {time.time()-t0:.1f}s")

    out_path = moge_mlpackage(H, W, num_tokens)
    mlmodel.short_description = (
        f"MoGe-2 (DINOv2 ViT-B/14) — monocular 3D geometry estimation. "
        f"Input: 1x3x{H}x{W} RGB float32 in [0,1]. "
        f"Outputs: points (HxWx3), normal (HxWx3), mask (HxW), metric_scale (scalar)."
    )
    mlmodel.author = "Microsoft MoGe-2 (converted)"
    mlmodel.input_description["image"] = f"RGB float32 [0,1], NCHW 1x3x{H}x{W}."
    mlmodel.output_description["points"] = "3D point map, HxWx3, model-space coords."
    mlmodel.output_description["normal"] = "Unit surface normals, HxWx3."
    mlmodel.output_description["mask"] = "Sky/distance mask in [0,1], HxW."
    mlmodel.output_description["metric_scale"] = "Per-image metric scale, scalar."
    mlmodel.save(str(out_path))
    print(f"saved {out_path}  ({sum(p.stat().st_size for p in out_path.rglob('*') if p.is_file())/1024/1024:.1f} MB)")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(MOGE_CHECKPOINT))
    ap.add_argument("--height", type=int, default=504)
    ap.add_argument("--width",  type=int, default=672)
    ap.add_argument("--tokens", type=int, default=1728,
                    help="num_tokens for the ViT. (H/14)*(W/14) is the natural value.")
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--compute-units", default="CPU_AND_NE",
                    choices=["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"],
                    help="What CoreML compiles a plan for at save time. CPU_AND_NE / ALL "
                         "make the save try to lower to ANE — fail-fast if the graph isn't ANE-compatible.")
    args = ap.parse_args()
    convert(pathlib.Path(args.checkpoint), args.height, args.width, args.tokens,
            precision=args.precision, compute_units=args.compute_units)


if __name__ == "__main__":
    main()
