"""Depth from apparent knuckle width (tilt-corrected), with near/far calibration. Pure Python + NumPy."""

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


# Rigid palm points: wrist and the four finger knuckles (MCPs).
RIGID_PALM = (0, 5, 9, 13, 17)
# Typical palm length (wrist -> middle knuckle) / knuckle width (index ->
# pinky knuckle). Scales knuckle width to "palm length" pixels, the unit
# calibrations use.
KNUCKLE_TO_PALM = 1.12
# The knuckle bar's 3D angle is trusted fully up to BLEND_START (~40 deg
# turned from the screen) and not at all from MAX_FORESHORTENING (60 deg);
# in between the knuckle measure blends linearly into the on-screen span, so
# turning the hand never makes the size (and depth) jump.
BLEND_START = 1.3
MAX_FORESHORTENING = 2.0


def _span_size(frame: HandFrame) -> float:
    """Larger of wrist->middle-MCP and index-MCP->pinky-MCP distance, in pixels.
    Changes when the palm tilts and when the fingers curl."""
    w, h = frame.image_size
    lm = frame.image_landmarks[:, :2] * np.array([w, h])
    a = float(np.linalg.norm(lm[9] - lm[0]))
    b = float(np.linalg.norm(lm[17] - lm[5]))
    return max(a, b)


def palm_size(frame: HandFrame) -> float:
    """Apparent hand size in pixels (bigger = closer to the camera).

    Measured on the knuckle bar (index knuckle -> pinky knuckle), the one part
    of the hand that closing a fist does not move. Recorded open/close tests
    showed it changing ~2.5% with a fist, where wrist->knuckle lengths changed
    ~13% (knuckles fold toward the camera) and MediaPipe's 3D palm size ~8%.
    When the bar turns away from the screen it looks shorter, so it is
    lengthened by MediaPipe's 3D direction of the bar (its angle only, not its
    size, which a fist distorts). Between BLEND_START and MAX_FORESHORTENING
    it blends smoothly into the on-screen span; past that, or without usable
    3D points, it is the span. Scaled by KNUCKLE_TO_PALM so
    the units match the palm-length pixels calibrations use.
    """
    w, h = frame.image_size
    img = np.asarray(frame.image_landmarks, dtype=float)[[5, 17], :2] * np.array([w, h])
    wld = np.asarray(frame.world_landmarks, dtype=float)[[5, 17]]
    if np.all(np.isfinite(img)) and np.all(np.isfinite(wld)):
        bar_img = float(np.linalg.norm(img[1] - img[0]))
        bar_3d = float(np.linalg.norm(wld[1] - wld[0]))
        bar_3d_xy = float(np.linalg.norm(wld[1, :2] - wld[0, :2]))
        if bar_img > 0 and bar_3d > 1e-4 and bar_3d_xy > 1e-6:
            fore = bar_3d / bar_3d_xy
            if fore < MAX_FORESHORTENING:
                knuckle = bar_img * fore * KNUCKLE_TO_PALM
                w = min(1.0, (MAX_FORESHORTENING - fore) / (MAX_FORESHORTENING - BLEND_START))
                return knuckle if w >= 1.0 else w * knuckle + (1.0 - w) * _span_size(frame)
    return _span_size(frame)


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
