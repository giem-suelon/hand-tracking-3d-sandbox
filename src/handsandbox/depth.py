"""Depth from apparent hand size, with near/far calibration. Pure Python + NumPy."""

from __future__ import annotations

import json
import math
import os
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

    def __post_init__(self) -> None:
        if not (math.isfinite(self.near_size) and math.isfinite(self.far_size)):
            raise CalibrationError("calibration sizes must be finite")
        if self.far_size <= 0 or self.near_size <= self.far_size:
            raise CalibrationError("need near_size > far_size > 0")


def palm_size(frame: HandFrame) -> float:
    """Larger of wrist->middle-MCP and index-MCP->pinky-MCP distance, in pixels."""
    w, h = frame.image_size
    scale = np.array([w, h])
    lm = frame.image_landmarks[:, :2] * scale
    a = float(np.linalg.norm(lm[9] - lm[0]))
    b = float(np.linalg.norm(lm[17] - lm[5]))
    return max(a, b)


def _checked_calibration(near: float, far: float) -> Calibration:
    """Single validation path for make_calibration and load_calibration."""
    if not (math.isfinite(near) and math.isfinite(far)) or far <= 0:
        raise CalibrationError(f"invalid calibration sizes near={near}, far={far}")
    if near < far * 1.3:
        raise CalibrationError(
            f"near size ({near:.1f}px) must be at least 1.3x far size ({far:.1f}px)"
        )
    return Calibration(near_size=near, far_size=far)


def make_calibration(near_samples: list[float], far_samples: list[float]) -> Calibration:
    if not len(near_samples) or not len(far_samples):
        raise CalibrationError("need samples for both near and far poses")
    return _checked_calibration(
        float(np.median(near_samples)), float(np.median(far_samples))
    )


def size_to_depth(size: float, cal: Calibration) -> float:
    """Map palm size to scene z; linear in 1/size, clamped to TABLE_Z.

    A non-finite or non-positive size is meaningless; it maps to the midpoint
    of TABLE_Z (a neutral depth) rather than either extreme.
    """
    z_near, z_far = TABLE_Z
    if not math.isfinite(size) or size <= 0:
        return 0.5 * (z_near + z_far)
    inv_near = 1.0 / cal.near_size
    inv_far = 1.0 / cal.far_size
    t = (1.0 / size - inv_near) / (inv_far - inv_near)
    t = min(1.0, max(0.0, t))
    return z_near + t * (z_far - z_near)


def save_calibration(path: str, cal: Calibration) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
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
    try:
        return _checked_calibration(near, far)
    except CalibrationError:
        return None
