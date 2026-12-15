"""Pose-normalised feature extraction from MediaPipe world landmarks."""

from __future__ import annotations

import numpy as np

_CHAINS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]
N_FEATURES = 21 * 3 + 15 + 1
_EPS = 1e-9


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > _EPS else v


def normalize(world_landmarks: np.ndarray, handedness: str) -> np.ndarray:
    """Mirror left hands, centre on the wrist, align palm axes and scale to palm length."""
    if handedness not in ("Left", "Right"):
        raise ValueError(f"handedness must be 'Left' or 'Right', got {handedness!r}")
    pts = np.asarray(world_landmarks, dtype=float).reshape(21, 3).copy()
    if not np.all(np.isfinite(pts)):
        raise ValueError("landmarks contain NaN or infinite values")
    if handedness == "Left":
        pts[:, 0] *= -1.0
    pts -= pts[0]
    y = _unit(pts[9])
    normal = np.cross(pts[5], pts[17])
    normal = normal - y * np.dot(normal, y)  # orthogonalise against y
    z = _unit(normal)
    if np.linalg.norm(z) < _EPS:  # degenerate palm: any perpendicular axis
        z = _unit(np.cross(y, [1.0, 0.0, 0.0]) if abs(y[0]) < 0.9 else np.cross(y, [0.0, 1.0, 0.0]))
    x = np.cross(y, z)
    rot = np.stack([x, y, z])
    scale = np.linalg.norm(pts[9])
    return (pts @ rot.T) / (scale if scale > _EPS else 1.0)


def extract_features(world_landmarks: np.ndarray, handedness: str) -> np.ndarray:
    p = normalize(world_landmarks, handedness)
    angles = []
    for chain in _CHAINS:
        segs = [_unit(p[b] - p[a]) for a, b in zip(chain[:-1], chain[1:])]
        for s0, s1 in zip(segs[:-1], segs[1:]):
            angles.append(np.arccos(np.clip(np.dot(s0, s1), -1.0, 1.0)))
    pinch = np.linalg.norm(p[4] - p[8])
    return np.concatenate([p.ravel(), angles, [pinch]])
