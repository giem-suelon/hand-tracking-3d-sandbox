"""Synthetic hand skeletons (MediaPipe world-landmark layout) for tests."""

from __future__ import annotations

import numpy as np

PALM = 0.09  # wrist -> middle MCP, metres
# (x of MCP, y of MCP, segment lengths MCP->PIP, PIP->DIP, DIP->TIP). y is DOWN,
# so fingers extend toward -y.
_FINGERS = {
    "index": (0.030, -0.088, (0.040, 0.024, 0.020)),
    "middle": (0.000, -PALM, (0.045, 0.028, 0.021)),
    "ring": (-0.026, -0.085, (0.041, 0.026, 0.020)),
    "pinky": (-0.050, -0.078, (0.032, 0.018, 0.017)),
}
_EXT = (2.0, 0.0, 0.0)  # cumulative bend per joint, degrees
_CURL = (70.0, 90.0, 60.0)

POSES = ("open", "grab", "pinch", "point")


def _finger(name: str, bends, rng, noise) -> np.ndarray:
    x, y, lens = _FINGERS[name]
    p = np.array([x, y, 0.0])
    pts = [p.copy()]
    ang = 0.0
    for b, ln in zip(bends, lens):
        ang += np.radians(b + (rng.normal(0, 4.0) if noise else 0.0))
        p = p + ln * np.array([0.0, -np.cos(ang), np.sin(ang)])
        pts.append(p.copy())
    return np.array(pts)  # MCP, PIP, DIP, TIP (4 rows)


def make_pose(name: str, rng=None, noise: float = 0.0, handedness: str = "Right") -> np.ndarray:
    """Return a (21, 3) world-landmark array for 'open'|'grab'|'pinch'|'point'."""
    if name not in POSES:
        raise ValueError(name)
    rng = rng if rng is not None else np.random.default_rng(0)
    state = {
        "open": dict(index=_EXT, middle=_EXT, ring=_EXT, pinky=_EXT),
        "grab": dict(index=_CURL, middle=_CURL, ring=_CURL, pinky=_CURL),
        "point": dict(index=_EXT, middle=_CURL, ring=_CURL, pinky=_CURL),
        "pinch": dict(index=(40.0, 40.0, 30.0), middle=_EXT, ring=_EXT, pinky=_EXT),
    }[name]
    pts = np.zeros((21, 3))
    for i, f in enumerate(("index", "middle", "ring", "pinky")):
        pts[5 + 4 * i : 9 + 4 * i] = _finger(f, state[f], rng, noise)
    # Thumb: CMC, MCP, IP, TIP
    if name == "open":
        thumb = [(0.025, -0.020, 0.0), (0.050, -0.040, 0.0), (0.068, -0.055, 0.0), (0.082, -0.068, 0.0)]
    elif name == "pinch":
        tip = pts[8] + np.array([0.004, 0.003, 0.003])
        thumb = [(0.022, -0.020, 0.010), (0.034, -0.040, 0.018), None, tuple(tip)]
        thumb[2] = tuple((np.array(thumb[1]) + tip) / 2 + np.array([0.0, 0.0, 0.008]))
    else:  # grab / point: thumb tucked across the palm
        thumb = [(0.022, -0.020, 0.010), (0.030, -0.040, 0.025), (0.020, -0.052, 0.040), (0.008, -0.058, 0.048)]
    pts[1:5] = np.array(thumb)
    if noise:
        pts = pts + rng.normal(0, noise, pts.shape)
    if handedness == "Left":
        pts = pts * np.array([-1.0, 1.0, 1.0])
    return pts
