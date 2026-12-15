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
    finally:
        src.stop()


def test_tracker_reports_camera_unavailable():
    tracker = HandTracker(camera_index=99)
    t0 = time.time()
    with pytest.raises(CameraUnavailable):
        tracker.start()
    assert time.time() - t0 < 5
    tracker.stop()
