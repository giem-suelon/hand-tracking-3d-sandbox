"""Raw HandFrames -> smoothed HandStates in scene coordinates. Pure Python + NumPy."""

from __future__ import annotations

from collections import deque

import numpy as np

from handsandbox.config import (
    CLUTCH_BEND_RATE,
    CLUTCH_MAX_OFFSET,
    CLUTCH_OFFSET_FADE,
    CLUTCH_SECONDS,
    CLUTCH_TURN_RATE,
    HAND_SCALE,
    HAND_Y,
    JUMP_RESET,
    LOST_HOLD_SECONDS,
    TABLE_X,
    TABLE_Z,
    VELOCITY_WINDOW,
)
from handsandbox.depth import Calibration, palm_size, size_to_depth
from handsandbox.filters import OneEuroFilter
from handsandbox.types import HandFrame, HandState

__all__ = ["HandFrame", "HandState", "VelocityEstimator", "HandStateBuilder"]

PALM_INDICES = (0, 5, 9, 13, 17)
_FINGER_CHAINS = ((0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))


def finger_bend(world: np.ndarray) -> float:
    """Mean bend of the four fingers' three joints, in degrees (0 = straight)."""
    total = 0.0
    for chain in _FINGER_CHAINS:
        pts = world[list(chain)]
        segs = np.diff(pts, axis=0)
        segs = segs / (np.linalg.norm(segs, axis=1, keepdims=True) + 1e-12)
        cos = np.clip(np.sum(segs[1:] * segs[:-1], axis=1), -1.0, 1.0)
        total += float(np.degrees(np.arccos(cos)).sum())
    return total / 12.0


def hand_rotation(joints: np.ndarray) -> np.ndarray:
    """3x3 rotation of the palm (columns: across the knuckles, wrist ->
    middle knuckle, palm normal). Uses only rigid palm points, so opening or
    closing the fingers does not turn it."""
    j = np.asarray(joints, dtype=float)
    x = j[17] - j[5]
    y = j[9] - j[0]
    x = x / (np.linalg.norm(x) + 1e-12)
    y = y - x * float(np.dot(x, y))
    y = y / (np.linalg.norm(y) + 1e-12)
    return np.column_stack([x, y, np.cross(x, y)])


def palm_normal(world: np.ndarray) -> np.ndarray:
    """Unit vector the palm faces (from the wrist and index/pinky knuckles)."""
    n = np.cross(world[5] - world[0], world[17] - world[0])
    return n / (np.linalg.norm(n) + 1e-12)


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
    def __init__(self, label: str) -> None:
        self.label = label
        self.xy = OneEuroFilter(min_cutoff=1.0, beta=0.5)
        self.z = OneEuroFilter(min_cutoff=0.5, beta=0.2)
        self.joints = OneEuroFilter(min_cutoff=1.5, beta=0.3)
        self.vel = VelocityEstimator()
        # Last RAW (unfiltered) palm xy. Jumps and track matching compare raw
        # with raw: the One Euro lag grows with speed, so raw-vs-filtered
        # would fake a jump during a fast throw.
        self.last_raw_xy: np.ndarray | None = None
        # Last emitted state and when it was detected, for holding the hand
        # over a short tracking dropout.
        self.last_state: HandState | None = None
        self.seen_t: float | None = None
        # Depth clutch state.
        self.prev_pose: tuple[float, float, np.ndarray] | None = None  # (t, bend, normal)
        self.bend_rate = 0.0
        self.turn_rate = 0.0
        self.hold_until = -np.inf
        self.held_z: np.ndarray | None = None
        self.z_offset = np.zeros(1)
        self.offset_t: float | None = None
        self.z_hist: deque[tuple[float, np.ndarray]] = deque()  # recent filtered z

    def clutch(self, t: float, world: np.ndarray, z_raw: np.ndarray) -> tuple[np.ndarray, bool]:
        """Depth input for this frame: held during a fist/turn change, then
        the raw depth plus a slowly fading offset that keeps it continuous."""
        bend, normal = finger_bend(world), palm_normal(world)
        if self.prev_pose is not None:
            pt, pb, pn = self.prev_pose
            dt = t - pt
            if 0.0 < dt < 0.2:
                turn = float(np.degrees(np.arccos(np.clip(np.dot(normal, pn), -1.0, 1.0))))
                self.bend_rate = 0.5 * self.bend_rate + 0.5 * abs(bend - pb) / dt
                self.turn_rate = 0.5 * self.turn_rate + 0.5 * turn / dt
        self.prev_pose = (t, bend, normal)
        if self.bend_rate > CLUTCH_BEND_RATE or self.turn_rate > CLUTCH_TURN_RATE:
            if t >= self.hold_until or self.held_z is None:
                # The rate shows a change only a frame or two late, so hold the
                # depth from ~0.1 s ago, before the change began.
                self.held_z = self.z_hist[0][1].copy() if self.z_hist else z_raw.copy()
            self.hold_until = t + CLUTCH_SECONDS
        if t < self.hold_until and self.held_z is not None:
            return self.held_z, True
        if self.held_z is not None:  # clutch just let go: re-anchor, no jump
            self.z_offset = np.clip(self.held_z - z_raw, -CLUTCH_MAX_OFFSET, CLUTCH_MAX_OFFSET)
            self.offset_t = t
            self.held_z = None
        elif self.offset_t is not None:
            self.z_offset = self.z_offset * float(np.exp(-max(t - self.offset_t, 0.0) / CLUTCH_OFFSET_FADE))
            self.offset_t = t
        return z_raw + self.z_offset, False

    def remember_z(self, t: float, z: np.ndarray) -> None:
        self.z_hist.append((t, z.copy()))
        while len(self.z_hist) > 1 and t - self.z_hist[0][0] > 0.1:
            self.z_hist.popleft()


_OTHER = {"Left": "Right", "Right": "Left"}


class HandStateBuilder:
    """Smoothed per-hand tracks.

    Detections are matched to the existing tracks by nearest previous raw palm
    xy (within JUMP_RESET, xy only: depth from 1/size is too noisy). A matched
    detection keeps the TRACK's label, so a one-frame handedness flip from
    MediaPipe does not swap or restart hands. An unmatched detection starts a
    fresh track under its own label, or the other label if that is taken;
    with both labels taken it is dropped.

    A track with no detection is held over for ``hold`` seconds: its hand is
    still reported (``lost_for`` > 0), drifting along its last velocity for at
    most MAX_DRIFT seconds and keeping its gesture, then deleted. Detections
    near it re-join it. Time for empty updates is estimated from the update
    rate, since an empty result carries no timestamp.
    """

    MAX_DRIFT = 0.15  # seconds of coasting along the last velocity

    def __init__(self, calibration: Calibration, first_person: bool = False, hold: float = LOST_HOLD_SECONDS):
        self.calibration = calibration
        self.hold = hold
        self._clock: float | None = None  # time of the latest update
        self._update_dt = 1 / 30  # estimated time between updates
        # Mirror view (False): moving a hand toward the webcam brings it toward
        # the viewer, like a mirror. First person (True): reaching toward the
        # screen reaches into the scene, so depth and the hand's own front-back
        # shape are reversed (with the selfie x-flip this is the hand seen
        # from behind, i.e. through your own eyes).
        self.first_person = first_person
        self._tracks: dict[str, _HandTrack] = {}

    def _tick(self, dets: list) -> float:
        """Advance the builder clock: the newest detection time, or for an
        update with no hands, one estimated update interval later."""
        if dets:
            now = max(f.timestamp for f, _ in dets)
            if self._clock is not None:
                d = now - self._clock
                if 0.0 < d < 0.5:
                    self._update_dt = 0.8 * self._update_dt + 0.2 * d
        elif self._clock is not None:
            now = self._clock + self._update_dt
        else:
            now = 0.0
        self._clock = now
        return now

    def _raw_palm(self, frame: HandFrame) -> np.ndarray:
        c = frame.image_landmarks[list(PALM_INDICES), :2].mean(axis=0)
        u = float(np.clip(c[0], 0.0, 1.0))
        v = float(np.clip(c[1], 0.0, 1.0))
        x = TABLE_X[0] + u * (TABLE_X[1] - TABLE_X[0])
        y = HAND_Y[1] - v * (HAND_Y[1] - HAND_Y[0])
        z = size_to_depth(palm_size(frame), self.calibration)
        if self.first_person:
            z = TABLE_Z[0] + TABLE_Z[1] - z
        return np.array([x, y, z])

    def _assign(self, dets: list[tuple[HandFrame, np.ndarray]]) -> list[tuple[str, HandFrame, np.ndarray, bool]]:
        """Return (label, frame, raw, matched) per kept detection."""
        pairs = []
        for i, (_, raw) in enumerate(dets):
            for label, tr in self._tracks.items():
                if tr.last_raw_xy is None:
                    continue
                d = float(np.linalg.norm(raw[:2] - tr.last_raw_xy))
                if d <= JUMP_RESET:
                    pairs.append((d, i, label))
        pairs.sort(key=lambda p: (p[0], p[1]))
        det_label: dict[int, str] = {}
        used: set[str] = set()
        for _, i, label in pairs:
            if i in det_label or label in used:
                continue
            det_label[i] = label
            used.add(label)
        matched = set(det_label)
        for i, (frame, _) in enumerate(dets):
            if i in det_label:
                continue
            for label in (frame.handedness, _OTHER.get(frame.handedness)):
                if label is not None and label not in used:
                    det_label[i] = label
                    used.add(label)
                    break
        return [
            (det_label[i], frame, raw, i in matched)
            for i, (frame, raw) in enumerate(dets)
            if i in det_label
        ]

    def update(self, frames: list[HandFrame]) -> dict[str, HandState]:
        dets: list[tuple[HandFrame, np.ndarray]] = []
        for frame in frames:
            if not (
                np.all(np.isfinite(frame.image_landmarks))
                and np.all(np.isfinite(frame.world_landmarks))
                and np.isfinite(frame.timestamp)
            ):
                continue
            dets.append((frame, self._raw_palm(frame)))

        now = self._tick(dets)
        out: dict[str, HandState] = {}
        tracks: dict[str, _HandTrack] = {}
        for label, frame, raw, matched in self._assign(dets):
            # Unmatched = new hand or a jump > JUMP_RESET: start a fresh track.
            tr = self._tracks[label] if matched else _HandTrack(label)
            tracks[label] = tr
            t = frame.timestamp
            tr.last_raw_xy = raw[:2].copy()
            xy = tr.xy(t, raw[:2])
            z_in, held = tr.clutch(t, np.asarray(frame.world_landmarks, dtype=float), raw[2:])
            z = tr.z(t, z_in)
            tr.remember_z(t, z)
            pos = np.concatenate([xy, z])
            tr.vel.add(t, pos)

            world = np.asarray(frame.world_landmarks, dtype=float)
            rel = world - world[list(PALM_INDICES)].mean(axis=0)
            rel[:, 1] = -rel[:, 1]  # MediaPipe y points down
            if self.first_person:
                rel[:, 2] = -rel[:, 2]
            rel = tr.joints(t, rel * HAND_SCALE)
            out[label] = HandState(
                handedness=label,
                palm_pos=pos,
                joints=pos + rel,
                velocity=tr.vel.velocity(),
                world_landmarks=world,
                timestamp=t,
                depth_held=held,
            )
            tr.last_state, tr.seen_t = out[label], t
        for label, tr in self._tracks.items():
            if label in tracks or tr.last_state is None or tr.seen_t is None:
                continue
            age = now - tr.seen_t
            if age > self.hold:
                continue  # gone for good: delete the track
            tracks[label] = tr
            last = tr.last_state
            drift = last.velocity * min(age, self.MAX_DRIFT)
            out[label] = HandState(
                handedness=label,
                palm_pos=last.palm_pos + drift,
                joints=last.joints + drift,
                velocity=last.velocity.copy(),
                world_landmarks=last.world_landmarks,
                gesture=last.gesture,
                confidence=last.confidence,
                timestamp=now,
                lost_for=max(age, 1e-6),
            )
        self._tracks = tracks
        return out
