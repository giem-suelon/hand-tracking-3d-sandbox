"""Record hand sessions to recordings/<timestamp>.npz while Space is held.

Shows the camera with landmarks drawn (live window only; images are never saved).
Press Space to record, Esc/q to quit.
"""

from __future__ import annotations

import os
import sys
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from handsandbox.tracking import HandTracker, save_session  # noqa: E402
from handsandbox.types import HandFrame  # noqa: E402

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]  # fmt: skip


def _draw(canvas, hands: list[HandFrame]) -> None:
    h, w = canvas.shape[:2]
    for hf in hands:
        pts = [(int(x * w), int(y * h)) for x, y, _ in hf.image_landmarks]
        for a, b in CONNECTIONS:
            cv2.line(canvas, pts[a], pts[b], (0, 255, 0), 2)
        for p in pts:
            cv2.circle(canvas, p, 3, (0, 0, 255), -1)
        cv2.putText(canvas, hf.handedness, pts[0], cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)


def main() -> None:
    import ctypes

    tracker = HandTracker()
    tracker.start()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    recorded: list[list[HandFrame]] = []
    last_stamp = None
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                continue
            img = cv2.flip(img, 1)
            hands = tracker.latest()
            _draw(img, hands)
            VK_SPACE = 0x20
            recording = bool(ctypes.windll.user32.GetAsyncKeyState(VK_SPACE) & 0x8000) if os.name == "nt" else False
            if recording:
                stamp = hands[0].timestamp if hands else None
                if hands and stamp != last_stamp:
                    recorded.append(hands)
                    last_stamp = stamp
                cv2.putText(img, f"REC {len(recorded)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("record_session (hold Space to record, Esc to quit)", img)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if os.name != "nt" and key == ord(" "):
                recorded.append(hands)
    finally:
        tracker.stop()
        cap.release()
        cv2.destroyAllWindows()
    if recorded:
        os.makedirs("recordings", exist_ok=True)
        path = os.path.join("recordings", time.strftime("%Y%m%d-%H%M%S") + ".npz")
        save_session(path, recorded)
        print(f"saved {len(recorded)} frames to {path}")


if __name__ == "__main__":
    main()
