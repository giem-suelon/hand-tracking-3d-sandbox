"""Shared data types. Pure Python + NumPy: no engine imports here."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class CameraUnavailable(RuntimeError):
    """The webcam could not be opened or produced no frames."""


@dataclass(frozen=True)
class HandFrame:
    """One detected hand in one camera frame (already mirrored to selfie view)."""

    timestamp: float
    handedness: str  # "Left" | "Right"
    image_landmarks: np.ndarray  # (21, 3); x, y normalized to [0, 1]
    world_landmarks: np.ndarray  # (21, 3); metres, relative to hand centre
    image_size: tuple[int, int]  # (w, h) in pixels


@dataclass
class HandState:
    """A hand in scene coordinates, ready for interaction and rendering."""

    handedness: str
    palm_pos: np.ndarray  # (3,) scene
    joints: np.ndarray  # (21, 3) scene
    velocity: np.ndarray  # (3,) scene units / s
    world_landmarks: np.ndarray  # (21, 3) raw, for the classifier
    gesture: str = "open"
    confidence: float = 0.0
    timestamp: float = 0.0
    lost_for: float = 0.0  # > 0: not detected for this many seconds; pose is held over
    depth_held: bool = False  # depth clutch engaged (fingers closing/opening or palm turning)


@dataclass
class ObjectInfo:
    id: int
    pos: np.ndarray  # (3,)
    radius: float


@dataclass
class Grab:
    hand: str
    obj_id: int


@dataclass
class Release:
    hand: str
    obj_id: int
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
