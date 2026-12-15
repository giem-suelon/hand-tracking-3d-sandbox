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
        self.drawn = []
        self.hud = None
        self.previews = []

    def set_view(self, first_person):
        self.first_person = first_person

    def set_preview(self, image):
        self.previews.append(None if image is None else image.shape)

    def sync_objects(self, world):
        pass

    def draw_hands(self, hands):
        self.drawn.append(dict(hands))

    def draw_shadows(self, hands, world):
        pass

    def set_highlight(self, ids):
        pass

    def show_message(self, text, warn=False):
        self.messages.append(text)

    def show_calibration(self, card):
        self.calibration = card

    def toggle_stats(self):
        pass

    def set_stats_visible(self, on):
        self.stats_visible = on

    def show_menu(self, menu, state, on_change):
        self.menu_open = menu.open

    def show_hints(self):
        pass

    def update_ui(self, dt):
        pass

    def set_hud(self, *a, **k):
        self.hud = (a, k)


class _ListSource:
    fps = 30.0

    def __init__(self, frames):
        self.frames, self.i = frames, 0

    def latest(self):
        return self.frames[self.i % len(self.frames)]


class _IdSource:
    """Publishes a new result (frame_id + 1) on every call to push()."""

    fps = 30.0
    time_offset = 0.0
    stalled = False

    def __init__(self):
        self.frames, self.frame_id = [], 0

    def push(self, frames):
        self.frames, self.frame_id = frames, self.frame_id + 1

    def latest(self):
        return list(self.frames)


@pytest.fixture
def sandbox(monkeypatch):
    import types

    from handsandbox.gestures.classifier import RuleClassifier

    monkeypatch.setitem(sys.modules, "handsandbox.scene", types.SimpleNamespace(SceneView=_StubView))
    monkeypatch.setattr(app, "load_predictor", lambda *a, **k: RuleClassifier())  # independent of any trained model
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


def test_lost_hand_keeps_object_and_palm_during_grace(sandbox):
    from handsandbox.config import LOST_GRACE_FRAMES

    sb, src = sandbox
    _play(sb, src, 90)  # holding the cube
    assert sb.grabs == 1 and sb.grab.holding().get("Left") is not None
    ids = _IdSource()
    sb.source = ids
    # 1) hold-over: the hand is still shown (faded) and keeps the object
    held_updates = 0
    while True:
        ids.push([])
        sb.tick(1 / 30)
        sb.tick(1 / 30)  # same frame_id again: not a new update
        if "Left" not in sb.hands:
            break
        held_updates += 1
        assert sb.hands["Left"].lost_for > 0
        assert sb.releases == 0 and sb.world._held
        assert held_updates < 30
    assert held_updates >= 10  # ~0.4 s at 30 updates/s
    # 2) then GrabController's own grace period before the drop
    for k in range(2, LOST_GRACE_FRAMES):
        ids.push([])
        sb.tick(1 / 30)
        assert sb.releases == 0, k
        assert "Left" in sb.world._palms and sb.world._held
    ids.push([])
    sb.tick(1 / 30)
    assert sb.releases == 1
    assert sb.world._palms == {} and sb.world._held == {}


def test_rules_flag_forces_rule_classifier(monkeypatch):
    import types

    from handsandbox.gestures.classifier import RuleClassifier

    monkeypatch.setitem(sys.modules, "handsandbox.scene", types.SimpleNamespace(SceneView=_StubView))

    def must_not_load(*a, **k):
        raise AssertionError("trained model must not be loaded with --rules")

    monkeypatch.setattr(app, "load_predictor", must_not_load)
    sb = app.Sandbox(_IdSource(), app.Calibration(*app.DEFAULT_CALIBRATION), can_calibrate=False, use_rules=True)
    assert isinstance(sb.predictor, RuleClassifier) and sb.predictor_name == "rules"


def test_choose_calibration_flags(monkeypatch, tmp_path, capsys):
    from handsandbox.depth import save_calibration

    decoy = tmp_path / "calibration.json"
    save_calibration(str(decoy), app.Calibration(3000.0, 1500.0))
    monkeypatch.setattr(config, "CALIBRATION_PATH", str(decoy))
    got = app.choose_calibration(app.parse_args(["--replay", "x.npz"]))
    assert (got.near_size, got.far_size) == (3000.0, 1500.0)
    got = app.choose_calibration(app.parse_args(["--replay", "x.npz", "--default-calibration"]))
    assert (got.near_size, got.far_size) == app.DEFAULT_CALIBRATION
    assert app.choose_calibration(app.parse_args([])) is None  # webcam: always calibrate at launch
    assert app.choose_calibration(app.parse_args(["--recalibrate"])) is None
    with pytest.raises(SystemExit):  # no way around it
        app.parse_args(["--skip-calibration"])
    capsys.readouterr()
    got = app.choose_calibration(app.parse_args(["--replay", "x.npz", "--recalibrate"]))
    assert got is not None
    out = capsys.readouterr().out.strip()
    assert len(out.splitlines()) == 1 and "--recalibrate" in out and "ignored" in out


def test_latency_measured_camera_to_screen(sandbox):
    import time

    sb, _ = sandbox
    ids = _IdSource()
    sb.source = ids
    f = make_frame(time.perf_counter() - 0.040, "Right", (0.0, 0.3, 0.0), 0.0)
    ids.push([f])
    sb.tick(1 / 30)
    sb.frame_presented()
    assert 40.0 <= sb.latency_ms < 1000.0
    sb.tick(1 / 30)  # same frame: no new sample
    before = sb.latency_ms
    sb.frame_presented()
    assert sb.latency_ms == before
    sb._hud_timer = 0.0
    sb.tick(1 / 30)
    assert sb.view.hud[1].get("latency_ms") == pytest.approx(sb.latency_ms)


def test_stalled_camera_shows_message(sandbox):
    sb, _ = sandbox
    ids = _IdSource()
    sb.source = ids
    ids.stalled = True
    sb.tick(1 / 30)
    assert sb.view.messages[-1] and "camera stopped delivering frames" in sb.view.messages[-1].lower()
    ids.stalled = False
    sb.tick(1 / 30)
    assert not sb.view.messages[-1]


def test_calibration_draws_tracked_hands(sandbox):
    sb, src = sandbox
    sb.start_calibration()
    sb.tick(1 / 30)
    assert sb.calib_screen is not None
    assert set(sb.view.drawn[-1]) == {"Left", "Right"}


# ---- windowed smoke runs (subprocess) -----------------------------------
@pytest.fixture(scope="module")
def replay_file(tmp_path_factory):
    return write_demo(str(tmp_path_factory.mktemp("replay") / "demo.npz"))


def _decoys(tmp_path):
    """A calibration and a gesture model that would make grabbing impossible."""
    import joblib
    import numpy as np
    from sklearn.dummy import DummyClassifier

    from handsandbox.depth import save_calibration
    from handsandbox.gestures.features import N_FEATURES

    cal = tmp_path / "calibration.json"
    save_calibration(str(cal), app.Calibration(3000.0, 1500.0))  # every hand far back
    model = tmp_path / "gestures.joblib"
    joblib.dump(DummyClassifier(strategy="constant", constant="open").fit(
        np.zeros((4, N_FEATURES)), ["open"] * 4), model)  # never grabs
    return str(cal), str(model)


def test_decoys_would_be_used_without_flags(tmp_path, monkeypatch):
    from handsandbox.gestures.classifier import TrainedClassifier, load_predictor

    cal, model = _decoys(tmp_path)
    assert isinstance(load_predictor(model), TrainedClassifier)
    monkeypatch.setattr(config, "CALIBRATION_PATH", cal)
    assert app.choose_calibration(app.parse_args(["--replay", "x.npz"])).near_size == 3000.0


def test_check_all_smoke_is_independent_of_local_files():
    from pathlib import Path

    from tools.check_all import smoke_cmd

    cmd = smoke_cmd(Path("recordings/x.npz"))
    assert "--rules" in cmd and "--default-calibration" in cmd and "--smoke" in cmd


@pytest.mark.slow
def test_replay_smoke_exits_0(replay_file, tmp_path):
    # Decoy local files must not matter: the smoke run passes --rules and
    # --default-calibration, exactly as tools/check_all.py does.
    cal, model = _decoys(tmp_path)
    script = (
        "import sys\n"
        "from handsandbox import config\n"
        f"config.CALIBRATION_PATH = {cal!r}\n"
        f"config.GESTURE_MODEL_PATH = {model!r}\n"
        "from handsandbox.app import main\n"
        f"sys.exit(main(['--replay', {replay_file!r}, '--smoke', '8', '--rules', '--default-calibration']))\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith("smoke:"))
    print(line)  # FPS and latency are reported, not asserted (machine dependent)
    assert re.search(r"latency_ms=\d+(\.\d+)?", line), line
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


def test_camera_preview_shows_frames_and_v_toggles_it(sandbox):
    import numpy as np

    sb, src = sandbox
    src.frame_id = 0
    src.latest_frame = lambda: np.zeros((480, 640, 3), np.uint8)
    sb.tick(1 / 30)
    assert sb.view.previews[-1] == (240, 320, 3)
    sb.tick(1 / 30)  # same frame_id: no redundant redraw
    assert len(sb.view.previews) == 1
    sb.on_key("v")
    sb.tick(1 / 30)
    assert sb.view.previews[-1] is None
    sb.on_key("v")
    sb.tick(1 / 30)
    assert sb.view.previews[-1] == (240, 320, 3)


def test_replay_without_camera_image_hides_preview(sandbox):
    sb, _ = sandbox  # _ListSource has no latest_frame
    sb.tick(1 / 30)
    assert sb.view.previews[-1] is None


def test_f_switches_view_and_depth_direction_and_lets_go(sandbox):
    sb, src = sandbox
    assert sb.first_person and sb.builder.first_person  # default
    for _ in range(300):  # play the scripted session until something is held
        _play(sb, src, 1)
        if sb.world._held:
            break
    assert sb.world._held, "scripted session never grabbed in first person"
    sb.on_key("f")
    assert not sb.first_person
    assert sb.view.first_person is False
    assert sb.builder.first_person is False
    assert not sb.world._held  # switching must not carry (or fling) objects
    sb.on_key("f")
    assert sb.first_person and sb.view.first_person and sb.builder.first_person


def _stub_sandbox(monkeypatch, calibration):
    import types

    monkeypatch.setitem(sys.modules, "handsandbox.scene", types.SimpleNamespace(SceneView=_StubView))
    return app.Sandbox(_IdSource(), calibration, can_calibrate=True, use_rules=True)


def test_escape_opens_settings_instead_of_quitting(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    sb = _stub_sandbox(monkeypatch, app.Calibration(*app.DEFAULT_CALIBRATION))
    sb.on_key("escape")
    assert sb.menu.open and not sb.quit_requested
    sb.on_key("escape")
    assert not sb.menu.open and not sb.quit_requested


def test_menu_keys_change_settings_and_quit_is_an_item(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(config, "THROW_GAIN", 1.0)
    sb = _stub_sandbox(monkeypatch, app.Calibration(*app.DEFAULT_CALIBRATION))
    sb.on_key("escape")
    assert sb.menu.selected.key == "THROW_GAIN"
    sb.on_key("right arrow")
    assert config.THROW_GAIN == pytest.approx(1.1)
    sb.on_key("left arrow"); sb.on_key("left arrow")
    assert config.THROW_GAIN == pytest.approx(0.9)
    cam = sb.show_camera
    sb.menu_change([i.key for i in sb.menu.items].index("show_camera"))  # a mouse click
    assert sb.show_camera != cam
    sb.menu_change([i.key for i in sb.menu.items].index("quit"))
    assert sb.quit_requested


def test_menu_pauses_the_game(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    sb = _stub_sandbox(monkeypatch, app.Calibration(*app.DEFAULT_CALIBRATION))
    sb.world.step(0.5)
    before = [tuple(o.pos) for o in sb.world.objects()]
    sb.world._bodies[0].node.setLinearVelocity(app_vec(1.0))
    sb.on_key("escape")
    for _ in range(10):
        sb.tick(1 / 60)
    assert [tuple(o.pos) for o in sb.world.objects()] == before


def app_vec(x):
    from panda3d.core import Vec3
    return Vec3(x, 0, 0)


def test_game_keys_wait_until_calibrated(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    sb = _stub_sandbox(monkeypatch, None)
    assert sb.calib_screen is not None
    sb.on_key("f")
    assert sb.first_person  # ignored while calibrating
    sb.on_key("escape")
    assert sb.menu.open  # but the menu (and Quit) is always there
