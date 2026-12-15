"""Depth from apparent hand size, with near/far calibration. Pure Python + NumPy."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from handsandbox.config import TABLE_Z
from handsandbox.types import HandFrame


class CalibrationError(ValueError):
    """Near/far calibration samples are unusable."""


@dataclass
class Calibration:
    near_size: float  # palm size in px with the hand nearest the camera
    far_size: float  # palm size in px with the hand farthest away


def palm_size(frame: HandFrame) -> float:
    """Larger of wrist->middle-MCP and index-MCP->pinky-MCP distance, in pixels."""
    w, h = frame.image_size
    scale = np.array([w, h])
    lm = frame.image_landmarks[:, :2] * scale
    a = float(np.linalg.norm(lm[9] - lm[0]))
    b = float(np.linalg.norm(lm[17] - lm[5]))
    return max(a, b)


def make_calibration(near_samples: list[float], far_samples: list[float]) -> Calibration:
    if not len(near_samples) or not len(far_samples):
        raise CalibrationError("need samples for both near and far poses")
    near = float(np.median(near_samples))
    far = float(np.median(far_samples))
    if far <= 0 or near < far * 1.3:
        raise CalibrationError(
            f"near size ({near:.1f}px) must be at least 1.3x far size ({far:.1f}px)"
        )
    return Calibration(near_size=near, far_size=far)


def size_to_depth(size: float, cal: Calibration) -> float:
    """Map palm size to scene z; linear in 1/size, clamped to TABLE_Z."""
    z_near, z_far = TABLE_Z
    if size <= 0:
        return z_far
    inv_near = 1.0 / cal.near_size
    inv_far = 1.0 / cal.far_size
    t = (1.0 / size - inv_near) / (inv_far - inv_near)
    t = min(1.0, max(0.0, t))
    return z_near + t * (z_far - z_near)


def save_calibration(path: str, cal: Calibration) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"near_size": cal.near_size, "far_size": cal.far_size}, f)


def load_calibration(path: str) -> Calibration | None:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        near = float(data["near_size"])
        far = float(data["far_size"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not (math.isfinite(near) and math.isfinite(far)) or far <= 0 or near <= far:
        return None
    return Calibration(near_size=near, far_size=far)
