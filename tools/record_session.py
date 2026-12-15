"""Record hand sessions to recordings/<timestamp>.npz while recording is toggled on.

Shows the camera with landmarks drawn (live window only; images are never saved).
Press Space to toggle recording on/off, Esc/q to quit.
"""

from __future__ import annotations

import os
import sys
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from handsandbox.tracking import HandTracker, save_session  # noqa: E402
from handsandbox.types import CameraUnavailable, HandFrame  # noqa: E402

RECORDINGS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "recordings")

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
    tracker = HandTracker()
    try:
        tracker.start()
    except CameraUnavailable as e:
        print(f"Camera unavailable: {e}")
        return
    recorded: list[list[HandFrame]] = []
    recording = False
    last_ts = None  # last detection timestamp already handled
    try:
        while True:
            hands = tracker.latest()
            img = tracker.latest_frame()
            if img is not None:
                img = img.copy()
                _draw(img, hands)
                if recording:
                    # new detection results, plus one empty entry when hands are lost
                    if hands and hands[0].timestamp != last_ts:
                        recorded.append(hands)
                        last_ts = hands[0].timestamp
                    elif not hands and last_ts is not None:
                        recorded.append([])
                        last_ts = None
                    cv2.putText(img, f"REC {len(recorded)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    cv2.putText(img, "Space: start/stop recording, Esc: quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.imshow("record_session", img)
            key = cv2.waitKey(15) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" "):
                recording = not recording
                last_ts = None
            if not tracker.alive:
                print(f"Tracker stopped: {tracker.error}")
                break
    finally:
        tracker.stop()
        cv2.destroyAllWindows()
    if recorded:
        os.makedirs(RECORDINGS_DIR, exist_ok=True)
        path = os.path.join(RECORDINGS_DIR, time.strftime("%Y%m%d-%H%M%S") + ".npz")
        save_session(path, recorded)
        print(f"saved {len(recorded)} frames to {path}")


if __name__ == "__main__":
    main()
