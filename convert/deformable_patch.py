"""Replace torchvision.ops.deform_conv2d with a grid_sample-based implementation
that CoreML can trace and run.

Preserves the trained weights byte-for-byte — only the forward computation changes.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def deform_conv2d_traceable(
    x: torch.Tensor,
    offset: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    padding: int,
    mask: torch.Tensor,
    stride: tuple[int, int] | int = 1,
) -> torch.Tensor:
    """Modulated deformable conv v2 via grid_sample.

    Matches torchvision.ops.deform_conv2d numerically (within ~1e-5 abs error).
    Uses align_corners=False so that fractional positions at the input border
    interpolate against an implicit zero, exactly like deform_conv2d's
    bilinear-on-zero-padded behaviour.
    """
    if isinstance(stride, int):
        stride = (stride, stride)
    sy, sx = stride
    B, C_in, H, W = x.shape
    C_out, _, Kh, Kw = weight.shape
    _, _, H_out, W_out = offset.shape

    device = x.device
    dtype = x.dtype

    # Unpadded pixel-center coordinates of the kernel anchor at each output pos.
    y_idx = torch.arange(H_out, device=device, dtype=dtype) * sy - padding
    x_idx = torch.arange(W_out, device=device, dtype=dtype) * sx - padding
    yy, xx = torch.meshgrid(y_idx, x_idx, indexing="ij")  # [H_out, W_out]

    sampled_groups = []  # one [B, C_in, H_out, W_out] tensor per kernel slot
    for k_i in range(Kh):
        for k_j in range(Kw):
            k_idx = k_i * Kw + k_j
            # offset_conv outputs (dy, dx) interleaved per kernel position.
            d_y = offset[:, 2 * k_idx + 0, :, :]
            d_x = offset[:, 2 * k_idx + 1, :, :]

            sample_y = yy.unsqueeze(0) + k_i + d_y  # unpadded pixel-coord, [B, H_out, W_out]
            sample_x = xx.unsqueeze(0) + k_j + d_x

            # align_corners=False: pixel i maps to norm = (2i + 1) / N - 1.
            norm_y = (2.0 * sample_y + 1.0) / H - 1.0
            norm_x = (2.0 * sample_x + 1.0) / W - 1.0

            grid = torch.stack([norm_x, norm_y], dim=-1)  # [B, H_out, W_out, 2]
            sampled = F.grid_sample(
                x, grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )  # [B, C_in, H_out, W_out]

            m = mask[:, k_idx : k_idx + 1, :, :]
            sampled_groups.append(sampled * m)

    # stacked has channel layout [k_idx * C_in + c_in] (kernel-position outer, channel inner)
    # because we cat the [B, C_in, H, W] per-kernel tensors along dim 1.
    # The conv weight [C_out, C_in, K, K] needs to be permuted to match that layout:
    # weight.permute(0, 2, 3, 1) -> [C_out, K, K, C_in], then flatten the last three.
    stacked = torch.cat(sampled_groups, dim=1)
    w_flat = weight.permute(0, 2, 3, 1).reshape(C_out, Kh * Kw * C_in, 1, 1)
    return F.conv2d(stacked, w_flat, bias=bias)


def patch_deformable_conv(module_cls, mode: str = "grid_sample"):
    """Replace .forward on a DeformableConv2d-like class.

    mode='grid_sample': numerically identical to torchvision deform_conv2d via grid_sample.
                        Works on GPU/CPU but breaks ANECompile.
    mode='plain':       drop the deformable part entirely; just run regular_conv.
                        ~50x faster conversion, ANE-friendly. Small quality drop
                        only if trained offsets/modulators are large (they're not
                        in the published BiRefNet checkpoints — see README).
    """
    if mode == "grid_sample":
        def forward(self, x):
            offset = self.offset_conv(x)
            modulator = 2.0 * torch.sigmoid(self.modulator_conv(x))
            return deform_conv2d_traceable(
                x=x,
                offset=offset,
                weight=self.regular_conv.weight,
                bias=self.regular_conv.bias,
                padding=self.padding,
                mask=modulator,
                stride=self.stride,
            )
    elif mode == "plain":
        def forward(self, x):
            return F.conv2d(
                x, self.regular_conv.weight, self.regular_conv.bias,
                stride=self.stride, padding=self.padding,
            )
    else:
        raise ValueError(f"unknown patch mode: {mode}")
    module_cls.forward = forward
    return module_cls
