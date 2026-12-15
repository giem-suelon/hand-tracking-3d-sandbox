"""Camera preview with the detected hand skeleton drawn on top.

Engine-free (OpenCV + numpy only): the app turns the returned image into a
texture. The image lives in memory only and is never written to disk.
"""

from __future__ import annotations

import numpy as np

from handsandbox.types import HandFrame

# MediaPipe hand skeleton: pairs of landmark indices.
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),  # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # index
    (5, 9), (9, 10), (10, 11), (11, 12),  # middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # pinky + palm
)
FINGERTIPS = (4, 8, 12, 16, 20)

# BGR colours, matching the 3D hand tints (left blue-ish, right orange-ish).
HAND_COLORS = {"Left": (255, 170, 60), "Right": (60, 160, 255)}
GRAB_COLOR = (80, 220, 80)


def draw_preview(
    frame: np.ndarray,
    hands: list[HandFrame],
    gestures: dict[str, str] | None = None,
    width: int = 320,
) -> np.ndarray:
    """Return a resized BGR copy of ``frame`` with each hand's skeleton,
    a handedness + gesture label, and a "no hands" note when none are seen.

    ``frame`` is the mirrored camera image the landmarks were detected on;
    ``gestures`` maps handedness to the current gesture label.
    """
    import cv2

    h, w = frame.shape[:2]
    height = max(1, round(width * h / w))
    img = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    gestures = gestures or {}

    for hand in hands:
        pts = np.asarray(hand.image_landmarks, dtype=float)[:, :2]
        if pts.shape != (21, 2) or not np.all(np.isfinite(pts)):
            continue
        px = np.round(pts * [width, height]).astype(int)
        gesture = gestures.get(hand.handedness)
        col = GRAB_COLOR if gesture in ("grab", "pinch") else HAND_COLORS.get(hand.handedness, (255, 255, 255))
        for a, b in CONNECTIONS:
            cv2.line(img, tuple(px[a]), tuple(px[b]), col, 2, cv2.LINE_AA)
        for i, p in enumerate(px):
            r = 4 if i in FINGERTIPS else 3
            cv2.circle(img, tuple(p), r, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(p), r, col, 1, cv2.LINE_AA)
        label = hand.handedness + (f": {gesture}" if gesture else "")
        x = int(np.clip(px[:, 0].min(), 2, width - 90))
        y = int(np.clip(px[:, 1].min() - 8, 14, height - 4))
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    if not hands:
        cv2.putText(img, "no hands detected", (8, height - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, "no hands detected", (8, height - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (80, 80, 255), 1, cv2.LINE_AA)
    return img
