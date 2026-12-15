"""Hand-written baseline gesture rules."""

from __future__ import annotations

import numpy as np

_FINGERS = {"index": (6, 8), "middle": (10, 12), "ring": (14, 16), "pinky": (18, 20)}
PINCH_RATIO = 0.25


def rule_gesture(world_landmarks: np.ndarray) -> str:
    p = np.asarray(world_landmarks, dtype=float).reshape(21, 3)
    palm = np.linalg.norm(p[9] - p[0])
    if np.linalg.norm(p[4] - p[8]) < PINCH_RATIO * palm:
        return "pinch"
    extended = [
        name
        for name, (pip, tip) in _FINGERS.items()
        if np.linalg.norm(p[tip] - p[0]) > np.linalg.norm(p[pip] - p[0])
    ]
    if extended == ["index"]:
        return "point"
    if len(extended) <= 1:
        return "grab"
    return "open"
