"""Target selection and grab/release/throw state machine. Pure Python + NumPy."""

from __future__ import annotations

import math

import numpy as np

from handsandbox import config
from handsandbox.config import (
    GRAB_GESTURES,
    HOLD_FRAMES,
    LOST_GRACE_FRAMES,
    REACH_Z,
)
from handsandbox.types import Grab, HandState, ObjectInfo, Release

__all__ = ["Grab", "GrabController", "HandState", "ObjectInfo", "Release", "select_target"]


def _ellipsoid_dist(palm_pos: np.ndarray, o: ObjectInfo) -> float:
    d = np.asarray(o.pos, dtype=float) - np.asarray(palm_pos, dtype=float)
    rxy = config.REACH_XY + o.radius  # read live: adjustable in Settings
    rz = REACH_Z + o.radius
    return math.sqrt((d[0] / rxy) ** 2 + (d[1] / rxy) ** 2 + (d[2] / rz) ** 2)


def select_target(palm_pos: np.ndarray, objects: list[ObjectInfo], held: set[int]) -> int | None:
    """Nearest non-held object inside the (z-forgiving) reach ellipsoid.

    Ties go to the first object in `objects`. The target is re-evaluated every
    frame, so the controller grabs whichever object is nearest on the final
    frame of the hold, not the first one seen.
    """
    best_id, best = None, float("inf")
    for o in objects:
        if o.id in held:
            continue
        dist = _ellipsoid_dist(palm_pos, o)
        if dist <= 1.0 and dist < best:
            best_id, best = o.id, dist
    return best_id


class _HandSlot:
    def __init__(self) -> None:
        self.holding: int | None = None
        self.count = 0  # consecutive frames supporting a state change
        self.missing = 0  # consecutive updates without this hand
        # Fastest velocity seen during the current non-grab run while holding:
        # the release is confirmed HOLD_FRAMES later, when the hand is slowing.
        self.peak: np.ndarray | None = None


class GrabController:
    def __init__(self, hold_frames: int = HOLD_FRAMES, lost_grace: int = LOST_GRACE_FRAMES) -> None:
        self.hold_frames = hold_frames
        self.lost_grace = lost_grace
        self._slots: dict[str, _HandSlot] = {}
        self._highlight: dict[str, int | None] = {}

    def highlighted(self) -> dict[str, int | None]:
        return dict(self._highlight)

    def holding(self) -> dict[str, int]:
        """Hand name -> held object id."""
        return {n: s.holding for n, s in self._slots.items() if s.holding is not None}

    def hands(self) -> set[str]:
        """Hands the controller still tracks, including ones inside the lost-hand grace period."""
        return set(self._slots)

    def release_all(self) -> list[Release]:
        """Drop everything held (zero velocity) and forget all hands."""
        events = [Release(n, s.holding, np.zeros(3)) for n, s in self._slots.items() if s.holding is not None]
        self._slots.clear()
        self._highlight = {}
        return events

    def update(self, hands: dict[str, HandState], objects: list[ObjectInfo]) -> list[Grab | Release]:
        events: list[Grab | Release] = []
        live_ids = {o.id for o in objects}

        # Hands that vanished: after `lost_grace` consecutive missing updates,
        # drop a held object without a throw (a stale velocity must not fling it).
        for name in list(self._slots):
            if name in hands:
                continue
            slot = self._slots[name]
            slot.missing += 1
            slot.count, slot.peak = 0, None
            if slot.missing >= self.lost_grace:
                del self._slots[name]
                if slot.holding is not None:
                    events.append(Release(name, slot.holding, np.zeros(3)))

        held = {s.holding for s in self._slots.values() if s.holding is not None}
        self._highlight = {}

        for name, hand in hands.items():
            slot = self._slots.setdefault(name, _HandSlot())
            slot.missing = 0
            grabbing = hand.gesture in GRAB_GESTURES

            if slot.holding is not None:
                self._highlight[name] = None
                if slot.holding not in live_ids:  # object disappeared
                    events.append(Release(name, slot.holding, np.zeros(3)))
                    held.discard(slot.holding)
                    slot.holding, slot.count, slot.peak = None, 0, None
                    continue
                if grabbing:
                    slot.count, slot.peak = 0, None
                    continue
                slot.count += 1
                vel = np.asarray(hand.velocity, dtype=float)
                if slot.peak is None or np.linalg.norm(vel) > np.linalg.norm(slot.peak):
                    slot.peak = vel.copy()
                if slot.count >= self.hold_frames:
                    events.append(Release(name, slot.holding, slot.peak * config.THROW_GAIN))
                    held.discard(slot.holding)
                    slot.holding, slot.count, slot.peak = None, 0, None
                continue

            target = select_target(hand.palm_pos, objects, held)
            self._highlight[name] = target
            if grabbing and target is not None:
                slot.count += 1
                if slot.count >= self.hold_frames:
                    slot.holding, slot.count = target, 0
                    held.add(target)
                    events.append(Grab(name, target))
                    self._highlight[name] = None
            else:
                slot.count = 0
        return events
