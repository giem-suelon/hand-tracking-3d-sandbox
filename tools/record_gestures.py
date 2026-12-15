"""Record labelled hand-landmark samples from the webcam (one session per run).

Keys: 1-4 select label (open, grab, pinch, point); hold Space to record; Q quits.
OpenCV cannot see key releases, so recording continues for a short grace period
after the last Space key-repeat event. Saves data/gestures/<timestamp>.npz.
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

GRACE_S = 0.6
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
    lms, labels, hands = [], [], []
    label_idx, record_until = 0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # selfie view, as the live tracker uses
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            recording = time.time() < record_until
            h, w = frame.shape[:2]
            for lm2d, lm3d, cats in zip(result.hand_landmarks, result.hand_world_landmarks, result.handedness):
                pix = [(int(p.x * w), int(p.y * h)) for p in lm2d]
                for a, b in _CONNECTIONS:
                    cv2.line(frame, pix[a], pix[b], (0, 255, 0), 2)
                if recording:
                    lms.append(np.array([[p.x, p.y, p.z] for p in lm3d]))
                    labels.append(GESTURES[label_idx])
                    hands.append(cats[0].category_name)
            color = (0, 0, 255) if recording else (255, 255, 255)
            cv2.putText(frame, f"[{label_idx + 1}] {GESTURES[label_idx]}  samples: {len(lms)}"
                        f"{'  REC' if recording else ''}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.imshow("record gestures (1-4 label, hold Space, Q quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                record_until = time.time() + GRACE_S
            elif ord("1") <= key < ord("1") + len(GESTURES):
                label_idx = key - ord("1")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
    if lms:
        path = os.path.join(ROOT, "data", "gestures", f"{session}.npz")
        save_samples(path, np.array(lms), labels, hands, session)
        print(f"saved {len(lms)} samples to {path}")
    else:
        print("no samples recorded")


if __name__ == "__main__":
    main()
