"""Sanity-check: our grid_sample deformable conv should match torchvision's.

Layered tests:
  1. zero offsets, modulator=1 → must equal F.conv2d
  2. zero offsets, random modulator → must equal F.conv2d * mask-as-element-wise
  3. random offsets, random modulator → must equal deform_conv2d
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import torch
import torch.nn.functional as F
from torchvision.ops import deform_conv2d
from deformable_patch import deform_conv2d_traceable

torch.manual_seed(0)
B, C_in, C_out, H, W, K, P = 2, 8, 12, 16, 20, 3, 1

x = torch.randn(B, C_in, H, W)
weight = torch.randn(C_out, C_in, K, K)
bias = torch.randn(C_out)


def case(label, offset, mask):
    y_ref = deform_conv2d(x, offset, weight, bias=bias, padding=P, mask=mask, stride=1)
    y_ours = deform_conv2d_traceable(x, offset, weight, bias=bias, padding=P, mask=mask, stride=1)
    err = (y_ref - y_ours).abs()
    print(f"{label:35s}  max={err.max().item():.4e}  mean={err.mean().item():.4e}  ref_mean={y_ref.abs().mean().item():.3f}")
    return err.max().item()


zero_off = torch.zeros(B, 2 * K * K, H, W)
ones_mask = torch.ones(B, K * K, H, W)
rand_mask = torch.sigmoid(torch.randn(B, K * K, H, W)) * 2.0
rand_off = torch.randn(B, 2 * K * K, H, W) * 0.5

case("zero off, mask=1 (≈ plain conv)", zero_off, ones_mask)
case("zero off, random mask",          zero_off, rand_mask)
case("random off, random mask",        rand_off, rand_mask)
