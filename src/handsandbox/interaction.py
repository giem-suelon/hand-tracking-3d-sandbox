"""Target selection and grab/release/throw state machine. Pure Python + NumPy."""

from __future__ import annotations

import math

import numpy as np

from handsandbox.config import GRAB_GESTURES, HOLD_FRAMES, REACH_XY, REACH_Z, THROW_GAIN
from handsandbox.types import Grab, HandState, ObjectInfo, Release

__all__ = ["Grab", "GrabController", "HandState", "ObjectInfo", "Release", "select_target"]


def _ellipsoid_dist(palm_pos: np.ndarray, o: ObjectInfo) -> float:
    d = np.asarray(o.pos, dtype=float) - np.asarray(palm_pos, dtype=float)
    rxy = REACH_XY + o.radius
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


class GrabController:
    def __init__(self, hold_frames: int = HOLD_FRAMES) -> None:
        self.hold_frames = hold_frames
        self._slots: dict[str, _HandSlot] = {}
        self._highlight: dict[str, int | None] = {}

    def highlighted(self) -> dict[str, int | None]:
        return dict(self._highlight)

    def update(self, hands: dict[str, HandState], objects: list[ObjectInfo]) -> list[Grab | Release]:
        events: list[Grab | Release] = []
        live_ids = {o.id for o in objects}

        # Hands that vanished: drop a held object without a throw.
        for name in list(self._slots):
            if name not in hands:
                slot = self._slots.pop(name)
                if slot.holding is not None:
                    events.append(Release(name, slot.holding, np.zeros(3)))

        held = {s.holding for s in self._slots.values() if s.holding is not None}
        self._highlight = {}

        for name, hand in hands.items():
            slot = self._slots.setdefault(name, _HandSlot())
            grabbing = hand.gesture in GRAB_GESTURES

            if slot.holding is not None:
                self._highlight[name] = None
                if slot.holding not in live_ids:  # object disappeared
                    events.append(Release(name, slot.holding, np.zeros(3)))
                    held.discard(slot.holding)
                    slot.holding, slot.count = None, 0
                    continue
                slot.count = 0 if grabbing else slot.count + 1
                if slot.count >= self.hold_frames:
                    vel = np.asarray(hand.velocity, dtype=float) * THROW_GAIN
                    events.append(Release(name, slot.holding, vel))
                    held.discard(slot.holding)
                    slot.holding, slot.count = None, 0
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
