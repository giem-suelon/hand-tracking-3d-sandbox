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
