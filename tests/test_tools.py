"""Small checks for the command-line tools (no webcam, no network)."""

import os
from pathlib import Path

import numpy as np
import pytest

from handsandbox import config

ROOT = Path(__file__).resolve().parents[1]


# ---- M2: paths resolve against the repo root, not the cwd ------------------
def test_config_paths_are_absolute_under_repo_root():
    for p in (config.MODEL_PATH, config.CALIBRATION_PATH, config.GESTURE_MODEL_PATH):
        assert isinstance(p, str) and os.path.isabs(p)
        assert Path(p).resolve().is_relative_to(ROOT)
    assert Path(config.MODEL_PATH) == ROOT / "models" / "hand_landmarker.task"
    assert Path(config.CALIBRATION_PATH) == ROOT / "calibration.json"
    assert Path(config.GESTURE_MODEL_PATH) == ROOT / "models" / "gestures.joblib"


def test_record_session_writes_under_repo_root():
    from tools import record_session

    assert Path(record_session.RECORDINGS_DIR) == ROOT / "recordings"


# ---- M1: download to .part, rename; small files are corrupt -----------------
def _fake_retrieve(size, calls):
    def retrieve(url, dest):
        calls.append(Path(dest))
        Path(dest).write_bytes(b"x" * size)

    return retrieve


def test_download_replaces_corrupt_small_file(tmp_path, monkeypatch):
    from tools import download_model as dm

    dest = tmp_path / "models" / "hand_landmarker.task"
    dest.parent.mkdir()
    dest.write_bytes(b"truncated")
    calls = []
    monkeypatch.setattr(dm.urllib.request, "urlretrieve", _fake_retrieve(2_000_000, calls))
    dm.main(str(dest))
    assert calls and calls[0].name.endswith(".part")  # never written in place
    assert dest.stat().st_size == 2_000_000
    assert not calls[0].exists()


def test_download_skips_good_file(tmp_path, monkeypatch):
    from tools import download_model as dm

    dest = tmp_path / "hand_landmarker.task"
    dest.write_bytes(b"x" * 1_500_000)
    calls = []
    monkeypatch.setattr(dm.urllib.request, "urlretrieve", _fake_retrieve(2_000_000, calls))
    dm.main(str(dest))
    assert calls == []


def test_download_rejects_too_small_result(tmp_path, monkeypatch):
    from tools import download_model as dm

    dest = tmp_path / "hand_landmarker.task"
    calls = []
    monkeypatch.setattr(dm.urllib.request, "urlretrieve", _fake_retrieve(1000, calls))
    with pytest.raises(SystemExit):
        dm.main(str(dest))
    assert not dest.exists() and not calls[0].exists()


def test_failed_download_leaves_no_model(tmp_path, monkeypatch):
    from tools import download_model as dm

    dest = tmp_path / "hand_landmarker.task"

    def boom(url, path):
        Path(path).write_bytes(b"partial")
        raise OSError("network down")

    monkeypatch.setattr(dm.urllib.request, "urlretrieve", boom)
    with pytest.raises(OSError):
        dm.main(str(dest))
    assert not dest.exists() and not (tmp_path / "hand_landmarker.task.part").exists()


# ---- M3: record_gestures uses HandTracker ------------------------------------
def test_record_gestures_uses_hand_tracker(tmp_path, monkeypatch):
    import cv2

    from handsandbox.gestures.dataset import load_raw
    from handsandbox.types import HandFrame
    from tools import record_gestures as rg

    def hand(label, scale, seed):
        lm = np.zeros((21, 3))
        lm[0] = (0.5, 0.5, 0)
        lm[9] = (0.5, 0.5 - scale, 0)
        world = np.random.default_rng(seed).normal(0, 0.03, (21, 3))
        return HandFrame(0.0, label, lm, world, (640, 480))

    small, big = hand("Left", 0.05, 1), hand("Right", 0.2, 2)
    made = {}

    class FakeTracker:
        error = None

        def __init__(self, camera_index=0, model_path=None):
            made["camera"] = camera_index
            self.frame_id = 0
            self.stopped = False

        alive = property(lambda self: not self.stopped)

        def start(self):
            pass

        def latest(self):
            self.frame_id += 1  # a new detection every loop
            return [small, big]

        def latest_frame(self):
            return np.zeros((48, 64, 3), np.uint8)

        def stop(self):
            self.stopped = True

    # label 2 (grab), record 20 detections, stop, quit
    keys = [ord("2"), ord(" ")] + [255] * 19 + [ord(" "), ord("q")]
    monkeypatch.setattr(rg, "HandTracker", FakeTracker)
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a: keys.pop(0))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    path = rg.main(camera_index=3, out_dir=str(tmp_path))
    assert made["camera"] == 3 and path is not None
    lms, y, hands, groups = load_raw(str(tmp_path))
    n = 20 - 2 * rg.TRIM
    assert len(y) == n and set(y) == {"grab"}
    assert set(hands) == {"Right"}  # the largest hand only
    np.testing.assert_allclose(lms[0], big.world_landmarks, atol=1e-6)
