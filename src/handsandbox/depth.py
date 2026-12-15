"""Depth from apparent hand size (tilt-corrected), with near/far calibration. Pure Python + NumPy."""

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


# Rigid palm points: wrist and the four finger knuckles (MCPs). They do not
# move relative to each other when the fingers curl.
RIGID_PALM = (0, 5, 9, 13, 17)
REF_PALM_LEN = 0.09  # m; reports the scale as "px of a 9 cm palm" (old units)
_MIN_WORLD_SPREAD = 0.012  # m RMS; below this the 3D palm is too degenerate


def _span_size(frame: HandFrame) -> float:
    """Larger of wrist->middle-MCP and index-MCP->pinky-MCP distance, in pixels.
    Shrinks when the palm tilts away from the camera."""
    w, h = frame.image_size
    lm = frame.image_landmarks[:, :2] * np.array([w, h])
    a = float(np.linalg.norm(lm[9] - lm[0]))
    b = float(np.linalg.norm(lm[17] - lm[5]))
    return max(a, b)


def palm_size(frame: HandFrame) -> float:
    """Apparent palm size in pixels (bigger = closer to the camera).

    Compares the rigid palm points on screen with the same points in
    MediaPipe's metric 3D hand (world landmarks, which share the camera's
    orientation): pixels per metre = RMS spread on screen / RMS spread of the
    3D points seen from the camera. A tilted palm looks shorter in both, so
    the ratio, and the depth, does not change; curling the fingers moves no
    rigid point. Scaled to a 9 cm palm so the units match the old measure and
    existing calibrations stay roughly valid. Falls back to the plain on-screen
    span when the 3D points are missing or nearly collapsed.
    """
    w, h = frame.image_size
    idx = list(RIGID_PALM)
    img = np.asarray(frame.image_landmarks, dtype=float)[idx, :2] * np.array([w, h])
    wld = np.asarray(frame.world_landmarks, dtype=float)[idx, :2]
    if np.all(np.isfinite(img)) and np.all(np.isfinite(wld)):
        img = img - img.mean(axis=0)
        wld = wld - wld.mean(axis=0)
        w_rms = math.sqrt(float(np.sum(wld * wld)) / len(idx))
        i_rms = math.sqrt(float(np.sum(img * img)) / len(idx))
        if w_rms >= _MIN_WORLD_SPREAD and i_rms > 0:
            return i_rms / w_rms * REF_PALM_LEN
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
