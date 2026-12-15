"""App-level checks: calibration screen logic, the camera error path, and a
windowed replay smoke run in a subprocess. The real webcam is never opened."""

import os
import re
import subprocess
import sys

import pytest

from handsandbox import app, config
from handsandbox.depth import palm_size
from handsandbox.types import CameraUnavailable
from tools.make_demo_replay import make_frame, synth_session, write_demo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env():
    src = os.path.join(ROOT, "src")
    old = os.environ.get("PYTHONPATH")
    return dict(os.environ, PYTHONPATH=src + (os.pathsep + old if old else ""))


# ---- synthetic replay ---------------------------------------------------
def test_synthetic_frame_palm_size_matches_requested_depth():
    near = make_frame(0.0, "Right", (0.0, 0.3, -0.3), 0.0)
    far = make_frame(0.0, "Right", (0.0, 0.3, 0.3), 0.0)
    assert palm_size(near) == pytest.approx(220.0, rel=1e-6)
    assert palm_size(far) == pytest.approx(90.0, rel=1e-6)


def test_synth_session_has_two_hands_and_a_dropout():
    frames = synth_session()
    counts = {len(f) for f in frames}
    assert counts == {1, 2}


# ---- calibration screen -------------------------------------------------
def _run_screen(screen, frames, seconds, dt=1 / 30):
    cal = None
    for _ in range(int(round(seconds / dt))):
        cal = screen.update(frames, dt) or cal
        if cal is not None:
            break
    return cal


def test_calibration_screen_near_then_far():
    s = app.CalibrationScreen(seconds=0.5, settle=0.2)
    near = [make_frame(0.0, "Right", (0.0, 0.3, -0.3), 0.0)]
    far = [make_frame(0.0, "Right", (0.0, 0.3, 0.3), 0.0)]
    assert "close to the camera" in s.message
    assert _run_screen(s, near, 1.0) is None
    assert s.phase == "far" and "far back" in s.message
    cal = _run_screen(s, far, 1.0)
    assert cal is not None
    assert cal.near_size == pytest.approx(220.0, rel=1e-3)
    assert cal.far_size == pytest.approx(90.0, rel=1e-3)


def test_calibration_screen_only_counts_time_with_a_hand():
    s = app.CalibrationScreen(seconds=0.5, settle=0.0)
    _run_screen(s, [], 2.0)
    assert s.phase == "near" and "no hand" in s.message


def test_calibration_screen_shows_error_then_retries():
    s = app.CalibrationScreen(seconds=0.3, settle=0.0, error_seconds=0.5)
    same = [make_frame(0.0, "Right", (0.0, 0.3, 0.0), 0.0)]
    assert _run_screen(s, same, 1.0) is None  # near == far -> CalibrationError
    assert s.error is not None and "failed" in s.message
    _run_screen(s, [], 0.6)
    assert s.error is None and s.phase == "near"


# ---- camera error path --------------------------------------------------
def test_camera_unavailable_prints_message_and_exits_1(monkeypatch, capsys, tmp_path):
    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"stub")
    monkeypatch.setattr(config, "MODEL_PATH", str(model))

    class NoCamera:
        def __init__(self, camera_index=0, model_path=None):
            pass

        def start(self):
            raise CameraUnavailable("cannot open camera 7")

        def stop(self):
            pass

    monkeypatch.setattr(app, "HandTracker", NoCamera)
    assert app.main(["--camera", "7"]) == 1
    assert capsys.readouterr().out.strip() == (
        "No webcam found or it is in use by another app. "
        "Close other camera apps or pass --camera N."
    )


class _MustNotOpen:
    def __init__(self, *a, **k):
        raise AssertionError("the camera must not be opened")


def test_missing_model_tells_user_to_download_it(monkeypatch, capsys, tmp_path):
    missing = str(tmp_path / "nope" / "hand_landmarker.task")
    monkeypatch.setattr(config, "MODEL_PATH", missing)
    monkeypatch.setattr(app, "HandTracker", _MustNotOpen)
    assert app.main([]) == 1
    out = capsys.readouterr().out
    assert missing in out and "python tools/download_model.py" in out


def test_other_start_failure_is_friendly(monkeypatch, capsys, tmp_path):
    missing = str(tmp_path / "missing.npz")
    assert app.main(["--replay", missing]) == 1
    out = capsys.readouterr().out
    assert out.startswith("Could not start replay") and "missing.npz" in out


# ---- Sandbox wiring (no window: SceneView is stubbed) -------------------
class _StubView:
    def __init__(self, world):
        self.messages = []

    def sync_objects(self, world):
        pass

    def draw_hands(self, hands):
        pass

    def draw_shadows(self, hands, world):
        pass

    def set_highlight(self, ids):
        pass

    def show_message(self, text):
        self.messages.append(text)

    def set_hud(self, *a):
        pass


class _ListSource:
    fps = 30.0

    def __init__(self, frames):
        self.frames, self.i = frames, 0

    def latest(self):
        return self.frames[self.i % len(self.frames)]


@pytest.fixture
def sandbox(monkeypatch):
    import types

    from handsandbox.gestures.classifier import RuleClassifier

    monkeypatch.setitem(sys.modules, "handsandbox.scene", types.SimpleNamespace(SceneView=_StubView))
    monkeypatch.setattr(app, "load_predictor", RuleClassifier)  # independent of any trained model
    src = _ListSource(synth_session())
    sb = app.Sandbox(src, app.Calibration(*app.DEFAULT_CALIBRATION), can_calibrate=True)
    return sb, src


def _play(sb, src, n):
    for _ in range(n):
        sb.tick(1 / 30)
        src.i += 1


def test_first_tick_does_not_spike_fps(sandbox):
    sb, _ = sandbox
    sb.tick(0.0)
    assert sb.fps == 0.0


def test_scripted_grab_then_calibration_drops_everything(sandbox):
    sb, src = sandbox
    _play(sb, src, 100)  # left fist closes on the cube at ~2.2-2.8 s
    assert sb.grabs == 1 and sb.releases == 0
    sb.start_calibration()
    assert sb.releases == 1 and sb.hands == {}
    assert sb.grab.highlighted() == {}


def test_replay_loop_wrap_resets_hands_and_grabs(sandbox):
    sb, src = sandbox
    n = len(src.frames)
    _play(sb, src, n)
    builder, grab = sb.builder, sb.grab
    _play(sb, src, 1)  # first frame of the next loop
    assert sb.builder is not builder and sb.grab is not grab
    assert set(sb.hands) == {"Left", "Right"}


def test_calibration_save_failure_keeps_calibration(sandbox, monkeypatch):
    sb, src = sandbox
    cal = app.Calibration(300.0, 100.0)

    class Done:
        message = ""

        def update(self, frames, dt):
            return cal

    def fail(path, c):
        raise OSError("disk full")

    monkeypatch.setattr(app, "save_calibration", fail)
    sb.calib_screen = Done()
    sb.tick(1 / 30)
    assert sb.calibration is cal and sb.calib_screen is None
    assert sb.builder.calibration is cal
    assert any(m and "Could not save calibration" in m for m in sb.view.messages)


# ---- windowed smoke runs (subprocess) -----------------------------------
@pytest.fixture(scope="module")
def replay_file(tmp_path_factory):
    return write_demo(str(tmp_path_factory.mktemp("replay") / "demo.npz"))


@pytest.mark.slow
def test_replay_smoke_exits_0(replay_file):
    r = subprocess.run(
        [sys.executable, "-m", "handsandbox", "--replay", replay_file, "--smoke", "8"],
        cwd=ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith("smoke:"))
    print(line)  # FPS is reported, not asserted (machine dependent)
    m = re.search(r"grabs (\d+), releases (\d+)\) -> exit 0", line)
    assert m, line
    assert int(m.group(1)) >= 1 and int(m.group(2)) >= 1, line


@pytest.mark.slow
def test_smoke_exits_1_when_the_loop_raises(replay_file):
    script = (
        "import sys\n"
        "import handsandbox.physics as P\n"
        "def boom(self, dt):\n"
        "    raise RuntimeError('injected failure')\n"
        "P.PhysicsWorld.step = boom\n"
        "from handsandbox.app import main\n"
        f"sys.exit(main(['--replay', {replay_file!r}, '--smoke', '3']))\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode == 1, r.stdout[-2000:] + r.stderr[-4000:]
    assert "injected failure" in r.stderr
