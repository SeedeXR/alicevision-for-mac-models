"""Single source of truth for where models / weights / mlpackages live.

Keeping all path knowledge here means a future directory reshuffle is a
one-file edit, and individual scripts don't carry hard-coded ``ROOT / "x"``
strings scattered through them.
"""
from __future__ import annotations
import pathlib

# Repo root = parent of convert/
ROOT = pathlib.Path(__file__).resolve().parent.parent

# All model weights + converted .mlpackage files live under ai-models/.
AI_MODELS_DIR = ROOT / "ai-models"

BIREFNET_DIR = AI_MODELS_DIR / "birefnet"
MOGE_DIR     = AI_MODELS_DIR / "moge"
ROMA_DIR     = AI_MODELS_DIR / "roma"
YOLO_DIR     = AI_MODELS_DIR / "yolo"

# Docs
DOCS_DIR = ROOT / "docs"


# ---------------------------------------------------------------------------
# BiRefNet
# ---------------------------------------------------------------------------

def birefnet_variant_dir(variant: str) -> pathlib.Path:
    """Directory containing the variant's HF code + safetensors weights."""
    if variant not in ("lite", "general"):
        raise ValueError(f"unknown BiRefNet variant: {variant}")
    return BIREFNET_DIR / variant


def birefnet_mlpackage(variant: str) -> pathlib.Path:
    return birefnet_variant_dir(variant) / (
        "BiRefNet_lite.mlpackage" if variant == "lite" else "BiRefNet.mlpackage"
    )


def birefnet_safetensors(variant: str) -> pathlib.Path:
    return birefnet_variant_dir(variant) / "model.safetensors"


# ---------------------------------------------------------------------------
# MoGe-2
# ---------------------------------------------------------------------------

MOGE_CHECKPOINT = MOGE_DIR / "model.pt"

def moge_mlpackage(H: int, W: int, tokens: int) -> pathlib.Path:
    return MOGE_DIR / f"moge2_{H}x{W}_t{tokens}.mlpackage"


# ---------------------------------------------------------------------------
# RoMa
# ---------------------------------------------------------------------------

def roma_mlpackage(H: int, W: int) -> pathlib.Path:
    return ROMA_DIR / f"tiny_roma_v1_{H}x{W}.mlpackage"


# ---------------------------------------------------------------------------
# YOLOv8
# ---------------------------------------------------------------------------

YOLO_VARIANTS = ["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"]

def yolo_pt(variant: str) -> pathlib.Path:
    return YOLO_DIR / f"{variant}.pt"


def yolo_mlpackage(variant: str) -> pathlib.Path:
    return YOLO_DIR / f"{variant}.mlpackage"
