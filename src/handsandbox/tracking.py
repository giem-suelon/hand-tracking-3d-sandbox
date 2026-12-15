"""Hand tracking: webcam thread + MediaPipe HandLandmarker, plus session replay.

No engine (ursina/panda3d) imports here. Camera images are never written to disk.

Clock: HandTracker stamps each HandFrame with ``time.perf_counter()`` at
capture. ReplaySource keeps the recorded stamps and exposes ``time_offset`` so
``timestamp + time_offset`` is the ``perf_counter()`` time the frame was
published. The app measures camera-to-screen latency on the same clock.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np

from handsandbox.config import MODEL_PATH, TRACK_CONFIDENCE
from handsandbox.types import CameraUnavailable, HandFrame

__all__ = [
    "CameraUnavailable",
    "HandFrame",
    "HandTracker",
    "ReplaySource",
    "save_session",
    "load_session",
]

_FIRST_FRAME_TIMEOUT = 3.0
_READ_FAIL_CLEAR = 0.5


class HandTracker:
    """Reads the webcam on a thread and publishes the latest detected hands."""

    def __init__(
        self,
        camera_index: int = 0,
        model_path: str = MODEL_PATH,
        num_hands: int = 2,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self.camera_index = camera_index
        self.model_path = model_path
        self.num_hands = num_hands
        self.width = width
        self.height = height
        self.fps = 0.0
        self.error: Exception | None = None
        self.frame_id = 0  # +1 per published result (also when no hands are seen)
        self.time_offset = 0.0  # timestamps are already on perf_counter
        self._fail_since: float | None = None
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._latest: list[HandFrame] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap = None
        self._landmarker = None

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def stalled(self) -> bool:
        """True while the camera has failed to deliver frames for over 0.5 s."""
        since = self._fail_since
        return since is not None and time.monotonic() - since > _READ_FAIL_CLEAR

    def start(self) -> None:
        if self.alive:
            return
        import cv2

        # Windows: Media Foundation first. Measured on a laptop webcam it gave
        # 30 FPS with auto-exposure on, where DirectShow gave 14-20 FPS.
        # DirectShow stays as the fallback (some drivers only work there).
        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW] if os.name == "nt" else [cv2.CAP_ANY]
        cap = first = None
        for backend in backends:
            cap, first = self._open_camera(cv2, backend)
            if first is not None:
                break
        if cap is None:
            raise CameraUnavailable(f"cannot open camera {self.camera_index}")
        if first is None:
            raise CameraUnavailable(f"camera {self.camera_index} returned no frame")

        try:
            self._landmarker = self._make_landmarker()
        except Exception:
            cap.release()
            raise
        self._cap = cap
        self.error = None
        self._fail_since = None
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(first,), name="HandTracker", daemon=True
        )
        self._thread.start()

    def _open_camera(self, cv2, backend):
        """Open one backend. Returns (cap, first_frame); cap is None if it
        would not open, first_frame is None (and cap released) if no frame came."""
        cap = cv2.VideoCapture(self.camera_index, backend)
        if not cap.isOpened():
            cap.release()
            return None, None
        settings = [
            (cv2.CAP_PROP_FRAME_WIDTH, self.width),
            (cv2.CAP_PROP_FRAME_HEIGHT, self.height),
            (cv2.CAP_PROP_FPS, 30),
            (cv2.CAP_PROP_BUFFERSIZE, 1),  # latency: at most one queued frame
        ]
        if backend != getattr(cv2, "CAP_MSMF", None):
            # DirectShow/others: MJPG is a cheaper USB transfer. Media
            # Foundation picks its own format; forcing one there can slow it.
            settings.append((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")))
        for prop, value in settings:
            try:
                cap.set(prop, value)  # drivers may refuse; that is fine
            except Exception:
                pass

        deadline = time.monotonic() + _FIRST_FRAME_TIMEOUT
        while time.monotonic() < deadline:
            ok, img = cap.read()
            if ok and img is not None:
                return cap, img
            time.sleep(0.01)
        cap.release()
        return cap, None

    def _make_landmarker(self):
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.num_hands,
            min_hand_detection_confidence=TRACK_CONFIDENCE,
            min_hand_presence_confidence=TRACK_CONFIDENCE,
            min_tracking_confidence=TRACK_CONFIDENCE,
        )
        return vision.HandLandmarker.create_from_options(options)

    def _publish(self, hands: list[HandFrame], frame=None) -> None:
        with self._lock:
            self._latest = hands
            if frame is not None:
                self._frame = frame
            self.frame_id += 1

    def _run(self, first) -> None:
        try:
            self._loop(first)
        except Exception as e:  # thread death must not leave stale hands
            self.error = e
        finally:
            self.fps = 0.0
            self._fail_since = None
            self._publish([])

    def _loop(self, first) -> None:
        import cv2
        import mediapipe as mp

        last_ms = -1
        ema = 0.0
        last_t = None
        img = first
        while not self._stop.is_set():
            if img is None:
                ok, img = self._cap.read()
                if not ok or img is None:
                    img = None
                    now = time.monotonic()
                    if self._fail_since is None:
                        self._fail_since = now
                    elif now - self._fail_since > _READ_FAIL_CLEAR:
                        self._publish([])
                        self.fps = 0.0
                    time.sleep(0.005)
                    continue
            self._fail_since = None
            frame = cv2.flip(img, 1)  # selfie view
            img = None
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Stamped after the read returns: the capture-to-screen latency
            # the app reports excludes time spent inside the driver.
            now = time.perf_counter()
            ms = max(int(now * 1000), last_ms + 1)
            last_ms = ms
            result = self._landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms
            )
            hands = []
            for i, lms in enumerate(result.hand_landmarks):
                world = result.hand_world_landmarks[i]
                hands.append(
                    HandFrame(
                        timestamp=now,
                        # Image was mirrored before detection, which is the
                        # input MediaPipe's handedness label assumes, so the
                        # label is used as-is.
                        handedness=result.handedness[i][0].category_name,
                        image_landmarks=np.array(
                            [[p.x, p.y, p.z] for p in lms], dtype=np.float64
                        ),
                        world_landmarks=np.array(
                            [[p.x, p.y, p.z] for p in world], dtype=np.float64
                        ),
                        image_size=(w, h),
                    )
                )
            self._publish(hands, frame)
            if last_t is not None:
                dt = now - last_t
                if dt > 0:
                    inst = 1.0 / dt
                    ema = inst if ema == 0.0 else 0.9 * ema + 0.1 * inst
                    self.fps = ema
            last_t = now

    def latest(self) -> list[HandFrame]:
        with self._lock:
            return list(self._latest)

    def latest_frame(self) -> np.ndarray | None:
        """Mirrored BGR frame last run through detection (memory only)."""
        with self._lock:
            return self._frame

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=5.0)
            if t.is_alive():
                return  # never free resources the thread is still using
            self._thread = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def save_session(path: str, frames: list[list[HandFrame]]) -> None:
    n = len(frames)
    t = np.zeros(n)
    count = np.zeros(n, dtype=np.int64)
    handed = np.full((n, 2), "", dtype="<U5")
    image = np.zeros((n, 2, 21, 3))
    world = np.zeros((n, 2, 21, 3))
    size = (0, 0)
    for i, hands in enumerate(frames):
        hands = hands[:2]
        count[i] = len(hands)
        if hands:
            t[i] = hands[0].timestamp
            size = hands[0].image_size
        for j, hf in enumerate(hands):
            handed[i, j] = hf.handedness
            image[i, j] = hf.image_landmarks
            world[i, j] = hf.world_landmarks
    # frames with no hands carry no timestamp of their own: interpolate
    has = count > 0
    if n and has.any() and not has.all():
        idx = np.arange(n)
        t = np.interp(idx, idx[has], t[has])
    np.savez(
        path,
        t=t,
        hand_count=count,
        handedness=handed,
        image=image,
        world=world,
        image_size=np.array(size, dtype=np.int64),
    )


def load_session(path: str) -> list[list[HandFrame]]:
    with np.load(path, allow_pickle=False) as d:
        t, count = d["t"], d["hand_count"]
        handed, image, world = d["handedness"], d["image"], d["world"]
        size = (int(d["image_size"][0]), int(d["image_size"][1]))
    out: list[list[HandFrame]] = []
    for i in range(len(t)):
        out.append(
            [
                HandFrame(
                    timestamp=float(t[i]),
                    handedness=str(handed[i, j]),
                    image_landmarks=image[i, j].copy(),
                    world_landmarks=world[i, j].copy(),
                    image_size=size,
                )
                for j in range(int(count[i]))
            ]
        )
    return out


class ReplaySource:
    """Plays a recorded session in real time; same interface as HandTracker."""

    def __init__(self, path: str, loop: bool = True) -> None:
        self.path = path
        self.loop = loop
        self._frames = load_session(path)
        with np.load(path, allow_pickle=False) as d:
            self._t = np.asarray(d["t"], dtype=np.float64)
        n = len(self._t)
        span = float(self._t[-1] - self._t[0]) if n > 1 else 0.0
        self.fps = (n - 1) / span if span > 0 else 30.0
        self.frame_id = 0  # +1 per published frame
        self.time_offset = 0.0  # recorded t + time_offset = perf_counter() at publish
        self._lock = threading.Lock()
        self._latest: list[HandFrame] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="ReplaySource", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        n = len(self._frames)
        if n == 0:
            return
        while not self._stop.is_set():
            t0 = time.perf_counter()
            base = self._t[0]
            for i in range(n):
                wait = (self._t[i] - base) - (time.perf_counter() - t0)
                if wait > 0 and self._stop.wait(wait):
                    return
                if self._stop.is_set():
                    return
                with self._lock:
                    self._latest = self._frames[i]
                    self.time_offset = time.perf_counter() - float(self._t[i])
                    self.frame_id += 1
            if not self.loop:
                return

    def latest(self) -> list[HandFrame]:
        with self._lock:
            return list(self._latest)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
