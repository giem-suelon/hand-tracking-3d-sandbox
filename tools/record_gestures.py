"""Record labelled hand-landmark samples from the webcam (one session per run).

Usage: python tools/record_gestures.py [--camera N]

Keys: 1-4 select label (open, grab, pinch, point; stops any recording first);
Space toggles recording on/off; Q quits. Only the single largest hand in frame
(by palm size) is recorded, and it is highlighted. The first and last 5 frames
of each recording burst are dropped (transition frames). The session file
data/gestures/<timestamp>.npz is rewritten after every burst.
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from handsandbox.config import GESTURES, MODEL_PATH  # noqa: E402
from handsandbox.gestures.dataset import save_samples  # noqa: E402
from handsandbox.tracking import HandTracker  # noqa: E402
from handsandbox.types import CameraUnavailable, HandFrame  # noqa: E402

TRIM = 5  # frames dropped at each end of a burst
_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
WINDOW = "record gestures (1-4 label, Space toggle, Q quit)"


def _largest(hands: list[HandFrame]) -> int | None:
    """Index of the hand with the largest wrist->middle-MCP span in pixels."""
    best, best_size = None, -1.0
    for k, hf in enumerate(hands):
        w, h = hf.image_size
        lm = hf.image_landmarks
        size = float(np.hypot((lm[9, 0] - lm[0, 0]) * w, (lm[9, 1] - lm[0, 1]) * h))
        if size > best_size:
            best, best_size = k, size
    return best


def main(camera_index: int = 0, out_dir: str | None = None) -> str | None:
    """Record one session; returns the saved file path, or None if nothing was recorded.

    Uses the app's HandTracker (same camera backend, VIDEO-mode landmarker and
    mirroring as the live app), so the training data matches what the app sees.
    """
    tracker = HandTracker(camera_index=camera_index, model_path=MODEL_PATH)
    try:
        tracker.start()
    except CameraUnavailable as e:
        sys.exit(f"Could not open the camera: {e}")
    session = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(out_dir or os.path.join(ROOT, "data", "gestures"), f"{session}.npz")
    lms, labels, hands_lbl = [], [], []  # committed bursts
    burst_lm, burst_hand = [], []  # current burst
    label_idx, recording = 0, False
    last_id = None  # detection already recorded

    def finish_burst() -> None:
        nonlocal burst_lm, burst_hand
        kept_lm, kept_hand = burst_lm[TRIM:-TRIM], burst_hand[TRIM:-TRIM]
        if kept_lm:
            lms.extend(kept_lm)
            hands_lbl.extend(kept_hand)
            labels.extend([GESTURES[label_idx]] * len(kept_lm))
            save_samples(path, np.array(lms), labels, hands_lbl, session)
        burst_lm, burst_hand = [], []

    try:
        while True:
            if not tracker.alive:
                print(f"Tracker stopped: {tracker.error}")
                break
            hands = tracker.latest()
            frame_id = tracker.frame_id
            img = tracker.latest_frame()  # mirrored BGR, memory only
            best = _largest(hands)
            # one sample per new detection (the preview loop runs faster)
            if recording and best is not None and frame_id != last_id:
                burst_lm.append(np.asarray(hands[best].world_landmarks, dtype=float).copy())
                burst_hand.append(hands[best].handedness)
            last_id = frame_id
            if img is not None:
                frame = img.copy()
                h, w = frame.shape[:2]
                for k, hf in enumerate(hands):
                    pix = [(int(x * w), int(y * h)) for x, y, _ in hf.image_landmarks]
                    chosen = k == best
                    for a, b in _CONNECTIONS:
                        cv2.line(frame, pix[a], pix[b], (0, 255, 0) if chosen else (120, 120, 120), 3 if chosen else 1)
                    if chosen:
                        cv2.putText(frame, "RECORDING THIS HAND" if recording else "target hand",
                                    (pix[0][0], pix[0][1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                color = (0, 0, 255) if recording else (255, 255, 255)
                cv2.putText(frame, f"[{label_idx + 1}] {GESTURES[label_idx]}  saved: {len(lms)}"
                            f"{'  ** REC ** (' + str(len(burst_lm)) + ')' if recording else '  (Space = start)'}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(10) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key == ord(" "):
                if recording:
                    finish_burst()
                recording = not recording
            elif ord("1") <= key < ord("1") + len(GESTURES):
                if recording:
                    finish_burst()
                    recording = False
                label_idx = key - ord("1")
    finally:
        if recording:
            finish_burst()
        tracker.stop()
        cv2.destroyAllWindows()
    print(f"saved {len(lms)} samples to {path}" if lms else "no samples recorded")
    return path if lms else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--camera", type=int, default=0, metavar="N", help="webcam index (default 0)")
    main(ap.parse_args().camera)
