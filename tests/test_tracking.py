import os
import time

import numpy as np
import pytest

from handsandbox.tracking import (
    CameraUnavailable,
    HandFrame,
    HandTracker,
    ReplaySource,
    load_session,
    save_session,
)


def _hand(seed: int, hand: str, t: float) -> HandFrame:
    rng = np.random.default_rng(seed)
    return HandFrame(
        timestamp=t,
        handedness=hand,
        image_landmarks=rng.random((21, 3)),
        world_landmarks=rng.random((21, 3)) * 0.1,
        image_size=(640, 480),
    )


def _frames():
    return [
        [],
        [_hand(1, "Left", 0.1)],
        [_hand(2, "Left", 0.2), _hand(3, "Right", 0.2)],
    ]


def _assert_equal(a, b):
    assert len(a) == len(b)
    for fa, fb in zip(a, b):
        assert len(fa) == len(fb)
        for ha, hb in zip(fa, fb):
            assert ha.handedness == hb.handedness
            assert ha.timestamp == pytest.approx(hb.timestamp)
            assert ha.image_size == hb.image_size
            np.testing.assert_allclose(ha.image_landmarks, hb.image_landmarks)
            np.testing.assert_allclose(ha.world_landmarks, hb.world_landmarks)


def test_session_roundtrip(tmp_path):
    path = str(tmp_path / "s.npz")
    frames = _frames()
    save_session(path, frames)
    _assert_equal(load_session(path), frames)


def test_replay_source_yields_frames_in_order(tmp_path):
    path = str(tmp_path / "s.npz")
    frames = _frames()
    save_session(path, frames)
    src = ReplaySource(path, loop=False)
    src.start()
    try:
        assert src.fps > 0
        seen = []
        deadline = time.time() + 3
        while time.time() < deadline and len(seen) < 3:
            cur = src.latest()
            if cur and (not seen or cur[0].timestamp != seen[-1][0].timestamp or len(cur) != len(seen[-1])):
                seen.append(cur)
            time.sleep(0.005)
        # frames with hands appear in order
        stamps = [f[0].timestamp for f in seen]
        assert stamps == sorted(stamps)
        assert [len(f) for f in seen] == [1, 2]
        for got, want in zip(seen, [frames[1], frames[2]]):
            _assert_equal([got], [want])
    finally:
        t0 = time.time()
        src.stop()
        assert time.time() - t0 < 1.0


def test_replay_stop_mid_playback_is_prompt(tmp_path):
    path = str(tmp_path / "long.npz")
    save_session(path, [[_hand(i, "Left", float(i))] for i in range(10)])  # 1 s apart
    src = ReplaySource(path, loop=True)
    src.start()
    time.sleep(0.1)
    t0 = time.time()
    src.stop()
    assert time.time() - t0 < 1.0


def test_tracker_reports_camera_unavailable():
    tracker = HandTracker(camera_index=99)
    t0 = time.time()
    with pytest.raises(CameraUnavailable):
        tracker.start()
    assert time.time() - t0 < 5
    tracker.stop()


class _FakeCap:
    def isOpened(self):
        return True

    def set(self, *a):
        pass

    def read(self):
        time.sleep(0.005)
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        pass


class _P:
    x = y = z = 0.5


class _FailingLandmarker:
    """Returns one hand twice, then raises."""

    def __init__(self):
        self.calls = 0

    def detect_for_video(self, image, ms):
        from types import SimpleNamespace as NS

        self.calls += 1
        if self.calls > 2:
            raise RuntimeError("boom")
        cat = NS(category_name="Left")
        return NS(
            hand_landmarks=[[_P()] * 21],
            hand_world_landmarks=[[_P()] * 21],
            handedness=[[cat]],
        )

    def close(self):
        pass


def test_detection_failure_clears_hands_and_sets_error(monkeypatch):
    import cv2

    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: _FakeCap())
    monkeypatch.setattr(HandTracker, "_make_landmarker", lambda self: _FailingLandmarker())
    tracker = HandTracker()
    tracker.start()
    try:
        deadline = time.time() + 3
        while time.time() < deadline and tracker.alive:
            time.sleep(0.01)
        assert not tracker.alive
        assert isinstance(tracker.error, RuntimeError)
        assert tracker.latest() == []
        assert tracker.fps == 0.0
        assert tracker.latest_frame() is not None
    finally:
        tracker.stop()


class _RecordingCap(_FakeCap):
    def __init__(self, fail_after=None):
        self.calls = []
        self.reads = 0
        self.fail_after = fail_after

    def set(self, prop, value):
        self.calls.append((prop, value))
        return False  # many drivers refuse: must be ignored

    def read(self):
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            time.sleep(0.005)
            return False, None
        return super().read()


class _NoHands:
    def detect_for_video(self, image, ms):
        from types import SimpleNamespace as NS

        return NS(hand_landmarks=[], hand_world_landmarks=[], handedness=[])

    def close(self):
        pass


def test_tracker_requests_small_buffer_and_30fps(monkeypatch):
    import cv2

    cap = _RecordingCap()
    opened = []
    monkeypatch.setattr(cv2, "VideoCapture", lambda i, b: opened.append(b) or cap)
    monkeypatch.setattr(HandTracker, "_make_landmarker", lambda self: _NoHands())
    tracker = HandTracker()
    tracker.start()
    try:
        assert opened[0] == (cv2.CAP_MSMF if os.name == "nt" else cv2.CAP_ANY)
        assert (cv2.CAP_PROP_BUFFERSIZE, 1) in cap.calls
        assert (cv2.CAP_PROP_FPS, 30) in cap.calls
        deadline = time.time() + 2
        while time.time() < deadline and tracker.frame_id < 3:
            time.sleep(0.01)
        assert tracker.frame_id >= 3  # counts detections, even with no hands
        assert not tracker.stalled
    finally:
        tracker.stop()


@pytest.mark.skipif(os.name != "nt", reason="backend fallback is Windows-only")
def test_tracker_falls_back_to_directshow_with_mjpg(monkeypatch):
    import cv2

    import handsandbox.tracking as tracking

    dead = _RecordingCap(fail_after=0)  # Media Foundation opens but gives no frames
    good = _RecordingCap()
    caps = {cv2.CAP_MSMF: dead, cv2.CAP_DSHOW: good}
    monkeypatch.setattr(tracking, "_FIRST_FRAME_TIMEOUT", 0.2)
    monkeypatch.setattr(cv2, "VideoCapture", lambda i, b: caps[b])
    monkeypatch.setattr(HandTracker, "_make_landmarker", lambda self: _NoHands())
    tracker = HandTracker()
    tracker.start()
    try:
        assert tracker._cap is good
        assert (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")) in good.calls
        assert not any(p == cv2.CAP_PROP_FOURCC for p, _ in dead.calls)
    finally:
        tracker.stop()


def test_tracker_flags_stalled_camera(monkeypatch):
    import cv2

    cap = _RecordingCap(fail_after=3)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: cap)
    monkeypatch.setattr(HandTracker, "_make_landmarker", lambda self: _NoHands())
    tracker = HandTracker()
    tracker.start()
    try:
        deadline = time.time() + 3
        while time.time() < deadline and not tracker.stalled:
            time.sleep(0.02)
        assert tracker.stalled and tracker.alive
    finally:
        tracker.stop()


def test_tracker_timestamps_use_perf_counter(monkeypatch):
    import cv2

    class OneHand(_FailingLandmarker):
        def detect_for_video(self, image, ms):
            self.calls = 0
            return super().detect_for_video(image, ms)

    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: _FakeCap())
    monkeypatch.setattr(HandTracker, "_make_landmarker", lambda self: OneHand())
    tracker = HandTracker()
    tracker.start()
    try:
        deadline = time.time() + 2
        while time.time() < deadline and not tracker.latest():
            time.sleep(0.01)
        age = time.perf_counter() - tracker.latest()[0].timestamp
        assert 0 <= age < 0.5
    finally:
        tracker.stop()


def test_replay_time_offset_maps_to_perf_counter(tmp_path):
    path = str(tmp_path / "s.npz")
    save_session(path, [[_hand(i, "Left", 100.0 + i * 0.05)] for i in range(20)])
    src = ReplaySource(path, loop=False)
    src.start()
    try:
        deadline = time.time() + 2
        while time.time() < deadline and src.frame_id < 5:
            time.sleep(0.005)
        f = src.latest()[0]
        age = time.perf_counter() - (f.timestamp + src.time_offset)
        assert 0 <= age < 0.1
    finally:
        src.stop()
