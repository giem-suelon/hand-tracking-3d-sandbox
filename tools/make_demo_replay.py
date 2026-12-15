"""Write a synthetic replay session (no camera needed) to recordings/demo_synthetic.npz.

    python tools/make_demo_replay.py [--out PATH]

Two hands: the right one circles open over the table (and drops out briefly);
the left one reaches down to a cube, closes into a fist, carries it, opens and
returns. Image landmarks are sized for the default calibration (220/90 px),
so ``python -m handsandbox --replay <file>`` places the hands on the table.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from handsandbox.config import HAND_Y, TABLE_X, TABLE_Z  # noqa: E402
from handsandbox.depth import KNUCKLE_TO_PALM  # noqa: E402
from handsandbox.tracking import save_session  # noqa: E402
from handsandbox.types import HandFrame  # noqa: E402

IMAGE_SIZE = (640, 480)
NEAR_SIZE, FAR_SIZE = 220.0, 90.0  # px; matches the app's default calibration
PALM = (0, 5, 9, 13, 17)
PALM_LEN = 0.09  # wrist -> middle MCP, metres

# MediaPipe world layout, y DOWN: (MCP x, MCP y, segment lengths)
_FINGERS = (
    (0.030, -0.088, (0.040, 0.024, 0.020)),  # index
    (0.000, -PALM_LEN, (0.045, 0.028, 0.021)),  # middle
    (-0.026, -0.085, (0.041, 0.026, 0.020)),  # ring
    (-0.050, -0.078, (0.032, 0.018, 0.017)),  # pinky
)
_OPEN_BENDS = np.array((2.0, 0.0, 0.0))
_FIST_BENDS = np.array((70.0, 90.0, 60.0))
_THUMB_OPEN = np.array([(0.025, -0.020, 0.0), (0.050, -0.040, 0.0), (0.068, -0.055, 0.0), (0.082, -0.068, 0.0)])
_THUMB_FIST = np.array([(0.022, -0.020, 0.010), (0.030, -0.040, 0.025), (0.020, -0.052, 0.040), (0.008, -0.058, 0.048)])


def hand_pose(curl: float, handedness: str) -> np.ndarray:
    """(21, 3) world landmarks; curl 0 = open hand, 1 = fist."""
    curl = float(np.clip(curl, 0.0, 1.0))
    bends = (1 - curl) * _OPEN_BENDS + curl * _FIST_BENDS
    pts = np.zeros((21, 3))
    for i, (x, y, lens) in enumerate(_FINGERS):
        p = np.array([x, y, 0.0])
        pts[5 + 4 * i] = p
        ang = 0.0
        for j, (b, ln) in enumerate(zip(bends, lens)):
            ang += np.radians(b)
            p = p + ln * np.array([0.0, -np.cos(ang), np.sin(ang)])
            pts[6 + 4 * i + j] = p
    pts[1:5] = (1 - curl) * _THUMB_OPEN + curl * _THUMB_FIST
    if handedness == "Left":
        pts[:, 0] = -pts[:, 0]
    return pts


def _size_for_depth(z: float) -> float:
    """Inverse of depth.size_to_depth for the default calibration."""
    t = (z - TABLE_Z[0]) / (TABLE_Z[1] - TABLE_Z[0])
    inv = 1.0 / NEAR_SIZE + t * (1.0 / FAR_SIZE - 1.0 / NEAR_SIZE)
    return 1.0 / inv


def make_frame(t: float, handedness: str, scene_pos, curl: float) -> HandFrame:
    """A HandFrame whose palm lands at scene_pos once run through HandStateBuilder."""
    x, y, z = scene_pos
    world = hand_pose(curl, handedness)
    w, h = IMAGE_SIZE
    bar = float(np.linalg.norm(world[17] - world[5]))  # knuckle width, m
    k = _size_for_depth(z) / (bar * KNUCKLE_TO_PALM)  # px per metre: palm_size() hits the target
    img = np.zeros((21, 3))
    img[:, 0] = world[:, 0] * k / w
    img[:, 1] = world[:, 1] * k / h
    img[:, 2] = world[:, 2] * k / w
    u = (x - TABLE_X[0]) / (TABLE_X[1] - TABLE_X[0])
    v = (HAND_Y[1] - y) / (HAND_Y[1] - HAND_Y[0])
    centre = img[list(PALM), :2].mean(axis=0)
    img[:, 0] += u - centre[0]
    img[:, 1] += v - centre[1]
    return HandFrame(
        timestamp=t,
        handedness=handedness,
        image_landmarks=img,
        world_landmarks=world,
        image_size=IMAGE_SIZE,
    )


def _lerp(a, b, s):
    s = float(np.clip(s, 0.0, 1.0))
    s = s * s * (3 - 2 * s)  # smoothstep
    return tuple((1 - s) * np.asarray(a, float) + s * np.asarray(b, float))


def _left_hand(s: float):
    """Scripted reach-grab-carry-release; s is seconds into the loop."""
    start, above, down, carry = (-0.35, 0.35, -0.05), (-0.12, 0.2, -0.15), (-0.12, 0.13, -0.15), (0.05, 0.32, -0.05)
    if s < 1.5:
        return _lerp(start, above, s / 1.5), 0.0
    if s < 2.2:
        return _lerp(above, down, (s - 1.5) / 0.7), 0.0
    if s < 2.8:
        return down, (s - 2.2) / 0.6
    if s < 4.2:
        return _lerp(down, carry, (s - 2.8) / 1.4), 1.0
    if s < 4.8:
        return carry, 1.0 - (s - 4.2) / 0.6
    return _lerp(carry, start, (s - 4.8) / 1.2), 0.0


def synth_session(seconds: float = 6.0, fps: float = 30.0, t0: float = 1000.0) -> list[list[HandFrame]]:
    frames: list[list[HandFrame]] = []
    for i in range(int(seconds * fps)):
        s = i / fps
        t = t0 + s
        hands = []
        pos, curl = _left_hand(s)
        hands.append(make_frame(t, "Left", pos, curl))
        if not 3.0 <= s < 3.5:  # right hand drops out for half a second
            a = 2 * np.pi * s / seconds
            right = (0.3 + 0.12 * np.cos(a), 0.3 + 0.08 * np.sin(2 * a), 0.1 * np.sin(a))
            hands.append(make_frame(t, "Right", right, 0.0))
        frames.append(hands)
    return frames


def write_demo(path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_session(path, synth_session())
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.path.join(_ROOT, "recordings", "demo_synthetic.npz"))
    args = p.parse_args(argv)
    print(f"wrote {os.path.normpath(write_demo(args.out))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
