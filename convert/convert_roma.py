"""Convert TinyRoMa (romatch.tiny_roma_v1_outdoor) to a CoreML .mlpackage.

TinyRoMa is the XFeat-based, ~2.8M-parameter variant of RoMa — by far the
smallest and most ANE-friendly option in the romatch zoo.

The model takes two images and emits coarse (1/8) + fine (1/4) flow +
certainty maps describing the per-pixel correspondence from im_A to im_B.

CoreML constraints handled:
- Input dict and output dict get flattened to positional args / a tuple.
- Input shape is fixed (divisible by 32 so preprocess_tensor's resize is a no-op).
- The model contains F.grid_sample, which CoreML can run on GPU/CPU but
  cannot lower to ANE. Expect a partial-ANE plan.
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
from paths import roma_mlpackage, ROMA_DIR  # noqa: E402


def patch_tiny_roma_for_trace(model, H: int, W: int):
    """Monkey-patch TinyRoMa to use static shapes & precomputed grids.

    Removes int-typed reciprocal ops (1/W, 1/H) from the traced graph and
    drops the dynamic `preprocess_tensor` resize (we pass exactly-sized
    inputs). Also bakes the pos_embed sampling grid as a constant since it
    depends only on (H/8, W/8).
    """
    import torch
    import torch.nn.functional as F

    # Coarse feature spatial size is 1/8 of the input (XFeat block5).
    H1, W1 = H // 8, W // 8
    H0, W0 = H1, W1  # symmetric matching

    # Pre-build the grids the original pos_embed needs.
    grid_full = torch.stack(torch.meshgrid(
        torch.linspace(-1 + 1.0 / W1, 1 - 1.0 / W1, W1),
        torch.linspace(-1 + 1.0 / H1, 1 - 1.0 / H1, H1),
        indexing="xy"), dim=-1).float().reshape(H1 * W1, 2).contiguous()
    down = 4
    grid_lr = torch.stack(torch.meshgrid(
        torch.linspace(-1 + down / W1, 1 - down / W1, W1 // down),
        torch.linspace(-1 + down / H1, 1 - down / H1, H1 // down),
        indexing="xy"), dim=-1).float().reshape(H1 * W1 // down ** 2, 2).contiguous()

    # to_normalized = (2/W1_input_pixels, 2/H1_input_pixels, 1) used to scale flow deltas.
    # In the model forward, W1/H1 refer to im1.shape (the full-res input). Fix as floats.
    to_normalized_full = torch.tensor((2.0 / W, 2.0 / H, 1.0),
                                       dtype=torch.float32)[None, :, None, None]

    model.register_buffer("_static_grid_full", grid_full, persistent=False)
    model.register_buffer("_static_grid_lr", grid_lr, persistent=False)
    model.register_buffer("_static_to_normalized", to_normalized_full, persistent=False)

    def pos_embed(self, corr_volume):
        # Mirrors the inference branch of the original (not training, not exact_softmax).
        B, _, _, _, _ = corr_volume.shape
        cv = corr_volume
        best_match = cv.reshape(B, H1 * W1, H0, W0).argmax(dim=1)
        d = down
        P_lowres = torch.cat(
            (cv[:, ::d, ::d].reshape(B, H1 * W1 // d ** 2, H0, W0), best_match[:, None]),
            dim=1,
        ).softmax(dim=1)
        pos_embeddings = torch.einsum("bchw,cd->bdhw", P_lowres[:, :-1], self._static_grid_lr)
        pos_embeddings = pos_embeddings + P_lowres[:, -1:] * self._static_grid_full[best_match].permute(0, 3, 1, 2)
        return pos_embeddings

    import types
    model.pos_embed = types.MethodType(pos_embed, model)

    # Replace forward to skip the dynamic preprocess_tensor (we pass fixed-size inputs).
    def forward(self, im0, im1):
        corresps = {}
        # x = cat([im0, im1]) along batch, forward_single once.
        x = torch.cat([im0, im1], dim=0)
        feats_f, feats_c = self.forward_single(x)
        feats_x0_c, feats_x1_c = feats_c.chunk(2)
        feats_x0_f, feats_x1_f = feats_f.chunk(2)

        corr_volume = self.corr_volume(feats_x0_c, feats_x1_c)
        coarse_warp = self.pos_embed(corr_volume)
        coarse_matches = torch.cat(
            (coarse_warp, torch.zeros_like(coarse_warp[:, -1:])), dim=1)
        feats_x1_c_warped = F.grid_sample(
            feats_x1_c, coarse_matches.permute(0, 2, 3, 1)[..., :2],
            mode="bilinear", align_corners=False)
        coarse_matches_delta = self.coarse_matcher(
            torch.cat((feats_x0_c, feats_x1_c_warped, coarse_warp), dim=1))
        coarse_matches = coarse_matches + coarse_matches_delta * self._static_to_normalized

        coarse_matches_up = F.interpolate(
            coarse_matches, size=feats_x0_f.shape[-2:],
            mode="bilinear", align_corners=False)
        # NOTE: original .detach() here. Tracing follows the data path either way.
        feats_x1_f_warped = F.grid_sample(
            feats_x1_f, coarse_matches_up.permute(0, 2, 3, 1)[..., :2],
            mode="bilinear", align_corners=False)
        fine_matches_delta = self.fine_matcher(
            torch.cat((feats_x0_f, feats_x1_f_warped, coarse_matches_up[:, :2]), dim=1))
        fine_matches = coarse_matches_up + fine_matches_delta * self._static_to_normalized

        return coarse_matches[:, :2], coarse_matches[:, 2:], fine_matches[:, :2], fine_matches[:, 2:]

    model.forward = types.MethodType(forward, model)


class TinyRoMaWrapper(nn.Module):
    """Identity wrapper — model.forward has been monkey-patched to be trace-friendly."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, im_A, im_B):
        return self.model(im_A, im_B)


def build_model(H: int, W: int):
    import romatch
    print("loading tiny_roma_v1_outdoor (this may pull weights on first run)...")
    model = romatch.tiny_roma_v1_outdoor("cpu")
    model.eval()
    patch_tiny_roma_for_trace(model, H, W)
    return model


def convert(H: int, W: int, precision: str = "fp16",
            compute_units: str = "CPU_AND_GPU"):
    if H % 32 or W % 32:
        sys.exit(f"H and W must each be divisible by 32 (got {H}x{W}).")

    model = build_model(H, W)
    wrapper = TinyRoMaWrapper(model).eval()

    im_A = torch.rand(1, 3, H, W)
    im_B = torch.rand(1, 3, H, W)
    with torch.no_grad():
        cf, cc, ff, fc = wrapper(im_A, im_B)
    print(f"  forward OK — coarse flow {tuple(cf.shape)} cert {tuple(cc.shape)} | "
          f"fine flow {tuple(ff.shape)} cert {tuple(fc.shape)}")

    print("tracing...")
    t0 = time.time()
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (im_A, im_B), strict=False)
    print(f"traced in {time.time()-t0:.1f}s")

    import coremltools as ct
    print(f"converting with coremltools {ct.__version__} (compute_units={compute_units})...")
    t0 = time.time()
    cu = getattr(ct.ComputeUnit, compute_units)
    prec = ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="im_A", shape=(1, 3, H, W), dtype=float),
            ct.TensorType(name="im_B", shape=(1, 3, H, W), dtype=float),
        ],
        outputs=[
            ct.TensorType(name="coarse_flow",      dtype=float),
            ct.TensorType(name="coarse_certainty", dtype=float),
            ct.TensorType(name="fine_flow",        dtype=float),
            ct.TensorType(name="fine_certainty",   dtype=float),
        ],
        convert_to="mlprogram",
        compute_precision=prec,
        compute_units=cu,
        minimum_deployment_target=ct.target.macOS14,
    )
    print(f"converted in {time.time()-t0:.1f}s")

    ROMA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = roma_mlpackage(H, W)
    mlmodel.short_description = (
        f"TinyRoMa (XFeat-based) — dense pairwise image matching. "
        f"Inputs: two 1x3x{H}x{W} RGB float32 tensors in [0,1]. "
        f"Outputs: coarse + fine flow (1/8 and 1/4 resolution) and certainty."
    )
    mlmodel.author = "Parskatt/romatch + verlab/accelerated_features (XFeat) — converted"
    mlmodel.input_description["im_A"] = f"Image A, RGB float32 [0,1], NCHW 1x3x{H}x{W}."
    mlmodel.input_description["im_B"] = f"Image B, RGB float32 [0,1], NCHW 1x3x{H}x{W}."
    mlmodel.output_description["coarse_flow"]      = "Normalized flow A→B at stride 8, NCHW."
    mlmodel.output_description["coarse_certainty"] = "Match certainty at stride 8, NCHW."
    mlmodel.output_description["fine_flow"]        = "Normalized flow A→B at stride 4, NCHW."
    mlmodel.output_description["fine_certainty"]   = "Match certainty at stride 4, NCHW."
    mlmodel.save(str(out_path))
    sz = sum(p.stat().st_size for p in out_path.rglob("*") if p.is_file()) / 1024 / 1024
    print(f"saved {out_path}  ({sz:.1f} MB)")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=480, help="Must be a multiple of 32.")
    ap.add_argument("--width",  type=int, default=640, help="Must be a multiple of 32.")
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--compute-units", default="CPU_AND_GPU",
                    choices=["CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"])
    args = ap.parse_args()
    convert(args.height, args.width, args.precision, args.compute_units)


if __name__ == "__main__":
    main()
