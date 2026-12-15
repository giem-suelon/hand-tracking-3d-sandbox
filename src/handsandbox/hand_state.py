"""Raw HandFrames -> smoothed HandStates in scene coordinates. Pure Python + NumPy."""

from __future__ import annotations

from collections import deque

import numpy as np

from handsandbox.config import HAND_SCALE, HAND_Y, JUMP_RESET, TABLE_X, VELOCITY_WINDOW
from handsandbox.depth import Calibration, palm_size, size_to_depth
from handsandbox.filters import OneEuroFilter
from handsandbox.types import HandFrame, HandState

__all__ = ["HandFrame", "HandState", "VelocityEstimator", "HandStateBuilder"]

PALM_INDICES = (0, 5, 9, 13, 17)


class VelocityEstimator:
    """Least-squares slope of position over the most recent time window."""

    def __init__(self, window: float = VELOCITY_WINDOW):
        self.window = window
        self._samples: deque[tuple[float, np.ndarray]] = deque()

    def add(self, t: float, pos: np.ndarray) -> None:
        self._samples.append((float(t), np.asarray(pos, dtype=float).copy()))
        while self._samples and t - self._samples[0][0] > self.window:
            self._samples.popleft()

    def velocity(self) -> np.ndarray:
        if len(self._samples) < 2:
            return np.zeros(3)
        ts = np.array([s[0] for s in self._samples])
        ps = np.stack([s[1] for s in self._samples])
        dt = ts - ts.mean()
        denom = float(np.sum(dt * dt))
        if denom <= 1e-12:
            return np.zeros(3)
        v = (dt[:, None] * (ps - ps.mean(axis=0))).sum(axis=0) / denom
        return v if np.all(np.isfinite(v)) else np.zeros(3)

    def reset(self) -> None:
        self._samples.clear()


class _HandTrack:
    def __init__(self) -> None:
        self.xy = OneEuroFilter(min_cutoff=1.0, beta=0.5)
        self.z = OneEuroFilter(min_cutoff=0.5, beta=0.2)
        self.joints = OneEuroFilter(min_cutoff=1.5, beta=0.3)
        self.vel = VelocityEstimator()
        self.last_pos: np.ndarray | None = None

    def reset(self) -> None:
        self.xy.reset()
        self.z.reset()
        self.joints.reset()
        self.vel.reset()
        self.last_pos = None


class HandStateBuilder:
    def __init__(self, calibration: Calibration):
        self.calibration = calibration
        self._tracks: dict[str, _HandTrack] = {}

    def _raw_palm(self, frame: HandFrame) -> np.ndarray:
        c = frame.image_landmarks[list(PALM_INDICES), :2].mean(axis=0)
        u = float(np.clip(c[0], 0.0, 1.0))
        v = float(np.clip(c[1], 0.0, 1.0))
        x = TABLE_X[0] + u * (TABLE_X[1] - TABLE_X[0])
        y = HAND_Y[1] - v * (HAND_Y[1] - HAND_Y[0])
        z = size_to_depth(palm_size(frame), self.calibration)
        return np.array([x, y, z])

    def update(self, frames: list[HandFrame]) -> dict[str, HandState]:
        out: dict[str, HandState] = {}
        for frame in frames:
            if not (
                np.all(np.isfinite(frame.image_landmarks))
                and np.all(np.isfinite(frame.world_landmarks))
                and np.isfinite(frame.timestamp)
            ):
                continue
            label = frame.handedness
            if label in out:
                # Duplicate label in one frame: use the other hand's label if free.
                other = {"Left": "Right", "Right": "Left"}.get(label)
                if other is None or other in out:
                    continue
                label = other
            tr = self._tracks.setdefault(label, _HandTrack())
            t = frame.timestamp
            raw = self._raw_palm(frame)
            # xy only: depth from 1/size is too noisy to trigger resets.
            if tr.last_pos is not None and np.linalg.norm(raw[:2] - tr.last_pos[:2]) > JUMP_RESET:
                tr.reset()
            xy = tr.xy(t, raw[:2])
            z = tr.z(t, raw[2:])
            pos = np.concatenate([xy, z])
            tr.last_pos = pos.copy()
            tr.vel.add(t, pos)

            world = np.asarray(frame.world_landmarks, dtype=float)
            rel = world - world[list(PALM_INDICES)].mean(axis=0)
            rel[:, 1] = -rel[:, 1]  # MediaPipe y points down
            rel = tr.joints(t, rel * HAND_SCALE)
            out[label] = HandState(
                handedness=label,
                palm_pos=pos,
                joints=pos + rel,
                velocity=tr.vel.velocity(),
                world_landmarks=world,
                timestamp=t,
            )
        for name in [k for k in self._tracks if k not in out]:
            del self._tracks[name]
        return out
