"""Record labelled hand-landmark samples from the webcam (one session per run).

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

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
from mediapipe.tasks import python as mp_python  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402

from handsandbox.config import GESTURES, MODEL_PATH  # noqa: E402
from handsandbox.gestures.dataset import save_samples  # noqa: E402

TRIM = 5  # frames dropped at each end of a burst
_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def main(camera_index: int = 0) -> None:
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=os.path.join(ROOT, MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        sys.exit("Could not open the camera.")
    session = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(ROOT, "data", "gestures", f"{session}.npz")
    lms, labels, hands = [], [], []  # committed bursts
    burst_lm, burst_hand = [], []  # current burst
    label_idx, recording = 0, False

    def finish_burst() -> None:
        nonlocal burst_lm, burst_hand
        kept_lm, kept_hand = burst_lm[TRIM:-TRIM], burst_hand[TRIM:-TRIM]
        if kept_lm:
            lms.extend(kept_lm)
            hands.extend(kept_hand)
            labels.extend([GESTURES[label_idx]] * len(kept_lm))
            save_samples(path, np.array(lms), labels, hands, session)
        burst_lm, burst_hand = [], []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # selfie view, as the live tracker uses
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            h, w = frame.shape[:2]
            best, best_size = None, -1.0
            for k, lm2d in enumerate(result.hand_landmarks):
                size = np.hypot((lm2d[9].x - lm2d[0].x) * w, (lm2d[9].y - lm2d[0].y) * h)
                if size > best_size:
                    best, best_size = k, size
            for k, lm2d in enumerate(result.hand_landmarks):
                pix = [(int(p.x * w), int(p.y * h)) for p in lm2d]
                chosen = k == best
                for a, b in _CONNECTIONS:
                    cv2.line(frame, pix[a], pix[b], (0, 255, 0) if chosen else (120, 120, 120), 3 if chosen else 1)
                if chosen:
                    cv2.putText(frame, "RECORDING THIS HAND" if recording else "target hand",
                                (pix[0][0], pix[0][1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if recording and best is not None:
                burst_lm.append(np.array([[p.x, p.y, p.z] for p in result.hand_world_landmarks[best]]))
                burst_hand.append(result.handedness[best][0].category_name)
            color = (0, 0, 255) if recording else (255, 255, 255)
            cv2.putText(frame, f"[{label_idx + 1}] {GESTURES[label_idx]}  saved: {len(lms)}"
                        f"{'  ** REC ** (' + str(len(burst_lm)) + ')' if recording else '  (Space = start)'}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.imshow("record gestures (1-4 label, Space toggle, Q quit)", frame)
            key = cv2.waitKey(1) & 0xFF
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
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
    print(f"saved {len(lms)} samples to {path}" if lms else "no samples recorded")


if __name__ == "__main__":
    main()
