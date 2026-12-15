"""Find out what limits detection FPS: the webcam, or the hand detector.

    python tools/diagnose_fps.py [--camera N]

Part 1 measures how fast the webcam delivers frames under a few settings.
Part 2 measures how long MediaPipe takes per frame (keep a hand in view).
Nothing is saved to disk. Takes about 40 seconds.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from handsandbox.config import MODEL_PATH  # noqa: E402

BACKEND = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY


def fourcc_str(v: float) -> str:
    v = int(v)
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip("\0") or "?"


def open_cam(index: int, mjpg_first: bool, fps: int | None, w: int = 640, h: int = 480):
    cap = cv2.VideoCapture(index, BACKEND)
    if not cap.isOpened():
        return None
    if mjpg_first:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    if fps:
        cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not mjpg_first:  # what the tracker currently does
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    return cap


def measure_camera(cap, seconds: float = 5.0) -> float:
    for _ in range(5):  # warm-up
        cap.read()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        ok, _ = cap.read()
        n += ok
    return n / (time.perf_counter() - t0)


def _report(name: str, cap) -> None:
    got = measure_camera(cap, 4.0)
    print(
        f"  {name:34s} {got:5.1f} FPS  (format {fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))}, "
        f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}, "
        f"exposure {cap.get(cv2.CAP_PROP_EXPOSURE):.0f})"
    )


def _open_plain(index: int, backend: int, w: int, h: int, fps: int | None = 30):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    if fps:
        cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def camera_tests(index: int) -> None:
    print("\nPART 1 - webcam speed (detection not running)")
    configs = [
        ("current tracker settings", False, None),
        ("MJPG set first + ask 30 FPS", True, 30),
    ]
    for name, mjpg_first, fps in configs:
        cap = open_cam(index, mjpg_first, fps)
        if cap is None:
            print(f"  {name}: camera {index} could not be opened")
            return
        _report(name, cap)
        cap.release()

    if os.name == "nt":
        # Auto-exposure off: in dim light auto-exposure lengthens the shutter
        # and halves the frame rate. A fixed short exposure is darker but faster.
        for exp in (-6, -7):
            cap = open_cam(index, True, 30)
            if cap is not None:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # DirectShow: manual
                cap.set(cv2.CAP_PROP_EXPOSURE, exp)
                _report(f"auto-exposure OFF, exposure {exp}", cap)
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # give auto back
                cap.release()
        # The other Windows camera backend often offers different modes.
        for w, h in ((640, 480), (1280, 720)):
            cap = _open_plain(index, cv2.CAP_MSMF, w, h)
            if cap is not None:
                _report(f"Media Foundation {w}x{h} @30", cap)
                cap.release()
    for w, h in ((320, 240), (1280, 720)):
        cap = _open_plain(index, BACKEND, w, h)
        if cap is not None:
            _report(f"DirectShow {w}x{h} @30", cap)
            cap.release()


def detector_tests(index: int) -> None:
    from mediapipe import Image, ImageFormat
    from mediapipe.tasks.python import BaseOptions, vision

    print("\nPART 2 - hand detector speed (keep one or two hands in view)")
    cap = open_cam(index, True, 30)
    if cap is None:
        print("  camera could not be opened")
        return
    frames = []
    t0 = time.perf_counter()
    while len(frames) < 90 and time.perf_counter() - t0 < 10:
        ok, img = cap.read()
        if ok:
            frames.append(cv2.flip(img, 1))
    cap.release()
    if not frames:
        print("  no frames captured")
        return

    for hands in (2, 1):
        for size in ((640, 480), (480, 360)):
            opts = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=hands,
            )
            lm = vision.HandLandmarker.create_from_options(opts)
            times, found = [], 0
            for i, img in enumerate(frames):
                if size != (img.shape[1], img.shape[0]):
                    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                t = time.perf_counter()
                res = lm.detect_for_video(Image(image_format=ImageFormat.SRGB, data=rgb), i * 33)
                times.append((time.perf_counter() - t) * 1000)
                found += bool(res.hand_landmarks)
            lm.close()
            ms = float(np.mean(times[5:])) if len(times) > 5 else float(np.mean(times))
            print(
                f"  hands={hands} {size[0]}x{size[1]}: {ms:5.1f} ms/frame "
                f"(max {1000 / ms:4.0f} FPS), hand found in {found}/{len(frames)} frames"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--camera-only", action="store_true", help="skip the detector test")
    ap.add_argument(
        "--settings",
        action="store_true",
        help="open the webcam driver's own settings window (look for 'low light compensation')",
    )
    args = ap.parse_args()
    if args.settings:
        cap = cv2.VideoCapture(args.camera, BACKEND)
        cap.set(cv2.CAP_PROP_SETTINGS, 1)
        print("Settings window opened. Change settings, close it, then press Enter here.")
        input()
        cap.release()
        return
    if not Path(MODEL_PATH).exists():
        sys.exit("Model missing: run  python tools/download_model.py")
    camera_tests(args.camera)
    if not args.camera_only:
        detector_tests(args.camera)
    print("\nCopy everything above and send it back.")


if __name__ == "__main__":
    main()
