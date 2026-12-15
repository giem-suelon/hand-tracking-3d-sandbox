"""Application loop: tracker -> hand states -> gestures -> grabs -> physics -> scene.

    python -m handsandbox [--replay PATH] [--camera N] [--recalibrate] [--smoke SECONDS]
                          [--rules] [--default-calibration]

The Ursina window is driven by calling ``app.step()`` ourselves, so the loop,
its exit code and shutdown stay under our control (no ``sys.exit`` from inside
the engine's main loop).
"""

from __future__ import annotations

import argparse
import os
import time
import traceback

import numpy as np

from handsandbox import config
from handsandbox.depth import (
    Calibration,
    CalibrationError,
    load_calibration,
    make_calibration,
    palm_size,
    save_calibration,
)
from handsandbox.gestures.classifier import RuleClassifier, TrainedClassifier, load_predictor
from handsandbox.hand_state import HandStateBuilder, hand_rotation
from handsandbox.interaction import GrabController
from handsandbox.settings import SettingsMenu
from handsandbox.preview import draw_preview
from handsandbox.tracking import HandTracker, ReplaySource
from handsandbox.types import CameraUnavailable, Grab, HandFrame, HandState, Release

CAMERA_MESSAGE = (
    "No webcam found or it is in use by another app. "
    "Close other camera apps or pass --camera N."
)
MODEL_MESSAGE = (
    "Hand-tracking model not found at {path}. "
    "Download it with: python tools/download_model.py"
)
DEFAULT_CALIBRATION = (220.0, 90.0)  # near_size, far_size in px
MAX_DT = 0.05  # s; longest step handed to physics after a stall
HUD_INTERVAL = 0.25  # s between HUD text refreshes
FLASH_SECONDS = 3.0
STALLED_MESSAGE = "Camera stopped delivering frames. Check the camera or its cable."


# ---------------------------------------------------------------------------
# Calibration screen (engine-free state machine; SceneView shows its message)
# ---------------------------------------------------------------------------
class CalibrationScreen:
    """Near pose then far pose, ``seconds`` of palm_size samples each.

    Each pose starts with a short ``settle`` pause so the user can move into
    position; samples are collected only while a hand is visible. On
    CalibrationError the reason is shown for ``error_seconds``, then it restarts.
    """

    PROMPTS = {
        "near": "Hold your open hand close to the camera",
        "far": "Now hold it as far back as is comfortable",
    }
    CARD = {
        "near": ("Reach in close", "Hold one open hand, palm to the camera, as close as you will reach while playing."),
        "far": ("Now pull back", "Same open hand, as far back from the camera as is comfortable."),
    }

    def __init__(self, seconds: float = 2.0, settle: float = 1.5, error_seconds: float = 4.0):
        self.seconds = seconds
        self.settle = settle
        self.error_seconds = error_seconds
        self.reset()

    def reset(self) -> None:
        self.phase = "near"
        self.samples: dict[str, list[float]] = {"near": [], "far": []}
        self._elapsed = 0.0
        self._collected = 0.0
        self._seen_hand = False
        self.error: str | None = None
        self._error_left = 0.0

    def update(self, frames: list[HandFrame], dt: float) -> Calibration | None:
        if self.error is not None:
            self._error_left -= dt
            if self._error_left <= 0:
                self.reset()
            return None
        self._elapsed += dt
        self._seen_hand = bool(frames)
        if self._elapsed < self.settle or not frames:
            return None
        self.samples[self.phase].append(max(palm_size(f) for f in frames))
        self._collected += dt
        if self._collected < self.seconds:
            return None
        if self.phase == "near":
            self.phase = "far"
            self._elapsed = self._collected = 0.0
            return None
        try:
            return make_calibration(self.samples["near"], self.samples["far"])
        except CalibrationError as exc:
            self.error = str(exc)
            self._error_left = self.error_seconds
            return None

    @property
    def card(self):
        """What the calibration card shows (see ui.CalibrationCard)."""
        from handsandbox.ui import CalibrationCard

        step = 1 if self.phase == "near" else 2
        title, detail = self.CARD[self.phase]
        if self.error is not None:
            return CalibrationCard(step, 2, "Let's try that again", self.error, 0.0,
                                   "Restarting in a moment...", "warn")
        if self._elapsed < self.settle:
            return CalibrationCard(step, 2, title, detail, 0.0, "Get ready...", "muted")
        if not self._seen_hand:
            return CalibrationCard(step, 2, title, detail, self._collected / self.seconds,
                                   "No hand in view. Hold one open hand up to the camera.", "warn")
        return CalibrationCard(step, 2, title, detail, self._collected / self.seconds,
                               "Hold still...", "ink")

    @property
    def message(self) -> str:
        if self.error is not None:
            return f"Calibration failed: {self.error}\nLet's try again."
        prompt = self.PROMPTS[self.phase]
        if self._elapsed < self.settle:
            return f"{prompt}\n(get ready...)"
        if not self._seen_hand:
            return f"{prompt}\n(no hand detected)"
        left = max(0.0, self.seconds - self._collected)
        return f"{prompt}\nhold still... {left:.1f}s"


# ---------------------------------------------------------------------------
# Per-frame wiring
# ---------------------------------------------------------------------------
class Sandbox:
    """Owns the pipeline objects and advances them one rendered frame at a time."""

    def __init__(
        self,
        source,
        calibration: Calibration | None,
        *,
        can_calibrate: bool,
        use_rules: bool = False,
    ):
        from handsandbox.physics import PhysicsWorld, default_scene
        from handsandbox.scene import SceneView

        self.source = source
        self.can_calibrate = can_calibrate
        self.world = PhysicsWorld()
        default_scene(self.world)
        self.view = SceneView(self.world)
        self.predictor = RuleClassifier() if use_rules else load_predictor(config.GESTURE_MODEL_PATH)
        self.predictor_name = "trained" if isinstance(self.predictor, TrainedClassifier) else "rules"
        self.grab = GrabController()
        self.calibration = calibration
        self.first_person = True  # F toggles first person / overview
        self.builder = HandStateBuilder(calibration, self.first_person) if calibration is not None else None
        self.calib_screen: CalibrationScreen | None = None if calibration is not None else CalibrationScreen()
        self.hands: dict[str, HandState] = {}
        self._preview_hands: dict[str, HandState] = {}  # drawn during calibration
        self._preview_builder = HandStateBuilder(Calibration(*DEFAULT_CALIBRATION), self.first_person)
        self._palms: set[str] = set()  # hands with a palm body in the world
        self.latency_ms = 0.0  # camera-to-screen, smoothed
        self._pending_capture: float | None = None  # perf_counter capture time awaiting display
        self.quit_requested = False
        self.grabs = 0
        self.releases = 0
        self.fps = 0.0
        self._last_key: tuple | None = None
        self._last_t = -float("inf")
        self._hud_timer = 0.0
        self._flash: str | None = None
        self._flash_left = 0.0
        self._tracker_error: str | None = None
        self.best_stack = 0
        self.show_camera = True  # V toggles the camera preview
        self.show_stats = False
        self._preview_id: object = None
        self.menu = SettingsMenu(config.SETTINGS_PATH if can_calibrate else None)
        self.menu.load()

    # ---- input ---------------------------------------------------------
    # Keys that may also arrive while the menu is open, by name.
    MENU_KEYS = {"up arrow": "up", "w": "up", "down arrow": "down", "s": "down",
                 "left arrow": "left", "a": "left", "right arrow": "right", "d": "right",
                 "enter": "enter", "space": "enter"}

    def _state(self) -> dict:
        return {"show_camera": self.show_camera, "first_person": self.first_person,
                "show_stats": self.show_stats}

    def on_key(self, key: str) -> None:
        if key == "escape":
            self.menu.open = not self.menu.open
            self.menu.index = 0
            return
        if self.menu.open:
            action = self.MENU_KEYS.get(key)
            if action == "up":
                self.menu.move(-1)
            elif action == "down":
                self.menu.move(1)
            elif action in ("left", "right"):
                self.menu_change(self.menu.index, -1 if action == "left" else 1)
            elif action == "enter":
                self.menu_change(self.menu.index, 1)
            elif key == "q":
                self.quit_requested = True
            return
        if self.calib_screen is not None and key != "tab":
            return  # calibration first: nothing else until it is done (Esc: menu)
        if key == "r":
            self.world.reset()  # clears held objects; palms stay
            self.grab = GrabController()
        elif key == "f":
            self.set_first_person(not self.first_person)
        elif key == "tab":
            self.show_stats = not self.show_stats
        elif key == "h":
            self.view.show_hints()
        elif key == "v":
            self.show_camera = not self.show_camera
            self._preview_id = None
        elif key == "c":
            if self.can_calibrate:
                self.start_calibration()
            else:
                self.flash("Calibration needs the webcam (not available in replay).")

    def menu_change(self, index: int, direction: int = 1) -> None:
        """Activate / step item ``index`` (keyboard or a mouse click)."""
        self.menu.index = index
        item = self.menu.items[index]
        if item.kind == "number":
            self.menu.adjust(item, direction)
        elif item.kind == "toggle" and hasattr(config, item.key):
            self.menu.toggle_config(item)
        elif item.key == "show_camera":
            self.show_camera = not self.show_camera
            self._preview_id = None
        elif item.key == "first_person":
            self.set_first_person(not self.first_person)
        elif item.key == "show_stats":
            self.show_stats = not self.show_stats
        elif item.key == "recalibrate":
            self.menu.open = False
            if self.can_calibrate:
                self.start_calibration()
            else:
                self.flash("Calibration needs the webcam (not available in replay).")
        elif item.key == "reset":
            self.menu.open = False
            self.world.reset()
            self.grab = GrabController()
        elif item.key == "resume":
            self.menu.open = False
        elif item.key == "quit":
            self.quit_requested = True

    def set_first_person(self, on: bool) -> None:
        """Switch camera view. Depth runs the other way in first person, so
        held objects are let go (gently) and hand tracks restart: the jump
        must not read as a throw."""
        self.first_person = on
        self.view.set_view(on)
        self._drop_hands()
        if self.builder is not None:
            self.builder = HandStateBuilder(self.builder.calibration, on)
        self._preview_builder = HandStateBuilder(Calibration(*DEFAULT_CALIBRATION), on)
        self.flash("First-person view" if on else "Overview")

    def flash(self, text: str, seconds: float = FLASH_SECONDS) -> None:
        self._flash, self._flash_left = text, seconds

    def start_calibration(self) -> None:
        self.calib_screen = CalibrationScreen()
        self._preview_builder = HandStateBuilder(Calibration(*DEFAULT_CALIBRATION), self.first_person)
        self._drop_hands()

    # ---- frame ---------------------------------------------------------
    def tick(self, raw_dt: float) -> None:
        dt = min(max(raw_dt, 0.0), MAX_DT)
        if raw_dt > 0:
            inst = 1.0 / raw_dt
            self.fps = inst if self.fps == 0.0 else 0.9 * self.fps + 0.1 * inst
        self._check_tracker()
        frames = self.source.latest()

        if self.calib_screen is not None:
            if self._is_new(frames):
                # Show the tracked hand(s) for feedback while calibrating.
                self._preview_hands = self._preview_builder.update(frames)
                self._note_capture(frames)
            cal = self.calib_screen.update(frames, dt)
            if cal is not None:
                self.calibration = cal
                self.builder = HandStateBuilder(cal, self.first_person)
                self.calib_screen = None
                self._preview_hands = {}
                self._drop_hands()
                try:
                    save_calibration(config.CALIBRATION_PATH, cal)
                    self.flash("Calibration saved.")
                except OSError as exc:
                    self.flash(f"Could not save calibration ({exc}); using it for this session only.")
        elif self.menu.open:
            pass  # paused: hands and blocks freeze while adjusting settings
        elif self._is_new(frames):
            self._process(frames)
            self._note_capture(frames)

        if not self.menu.open:
            self.world.step(dt)
        self._render(raw_dt)

    def _is_new(self, frames: list[HandFrame]) -> bool:
        """True when the source published a different detection than last frame.

        The renderer runs faster than detection; re-feeding the same frame
        would count toward HOLD_FRAMES and stall the filters. An empty result
        has no timestamps, so it is told apart by the source's ``frame_id``:
        each detection without hands is a new update, which the lost-hand
        grace period in GrabController counts.
        """
        if frames:
            key: tuple = tuple((f.timestamp, f.handedness) for f in frames)
        else:
            key = ("empty", getattr(self.source, "frame_id", None))
        if key == self._last_key:
            return False
        self._last_key = key
        if frames:
            t = min(f.timestamp for f in frames)
            if t < self._last_t:  # replay looped: timestamps went back in time
                self.builder = HandStateBuilder(self.calibration, self.first_person)
                self._drop_hands()
            self._last_t = max(f.timestamp for f in frames)
        return True

    def _process(self, frames: list[HandFrame]) -> None:
        hands = self.builder.update(frames)
        for hand in hands.values():
            if hand.lost_for > 0:
                continue  # held over: keeps the gesture it had when last seen
            label, conf = self.predictor.predict(hand.world_landmarks, hand.handedness)
            hand.gesture, hand.confidence = label, float(conf)
        self._apply(hands, self.grab.update(hands, self.world.objects()))

    def _note_capture(self, frames: list[HandFrame]) -> None:
        if frames:
            offset = float(getattr(self.source, "time_offset", 0.0))
            self._pending_capture = max(f.timestamp for f in frames) + offset

    def frame_presented(self) -> None:
        """Call right after the engine drew a frame: samples camera-to-screen
        latency for the newest detection the first time it reaches the screen."""
        if self._pending_capture is None:
            return
        ms = (time.perf_counter() - self._pending_capture) * 1000.0
        self._pending_capture = None
        if not (0.0 <= ms < 10_000.0):  # clock mismatch (e.g. a foreign source)
            return
        self.latency_ms = ms if self.latency_ms == 0.0 else 0.9 * self.latency_ms + 0.1 * ms

    def _apply(self, hands: dict[str, HandState], events: list) -> None:
        """set_palm for present hands -> apply Grab/Release -> remove_palm for
        vanished ones. Drops are explicit Release events, so this does not rely
        on remove_palm releasing what a hand still holds. A vanished hand keeps
        its palm (and its held object) while GrabController still tracks it in
        the lost-hand grace period."""
        for name, hand in hands.items():
            self.world.set_palm(name, hand.palm_pos, hand_rotation(hand.joints))
            self._palms.add(name)
        for ev in events:
            if isinstance(ev, Grab):
                if self.world.hold(ev.hand, ev.obj_id):
                    self.grabs += 1
            elif isinstance(ev, Release):
                self.world.release(ev.obj_id, np.asarray(ev.velocity, dtype=float))
                self.releases += 1
        tracked = self.grab.hands()
        for name in sorted(self._palms):
            if name not in hands and name not in tracked:
                self.world.remove_palm(name)
                self._palms.discard(name)
        self.hands = hands

    def _drop_hands(self) -> None:
        """Release everything held, remove all palms and start a fresh
        GrabController (which also clears the highlight)."""
        self._apply({}, self.grab.release_all())
        self.grab = GrabController()

    def _check_tracker(self) -> None:
        err = getattr(self.source, "error", None)
        if err is None or self._tracker_error is not None:
            return
        if getattr(self.source, "alive", True):
            return
        self._tracker_error = f"Hand tracking stopped: {err}"
        self._drop_hands()

    def _render_preview(self) -> None:
        """Camera image with the detected skeleton, refreshed once per new
        detection. Replays have no camera image, so nothing is shown."""
        get_frame = getattr(self.source, "latest_frame", None)
        if not self.show_camera or get_frame is None:
            self.view.set_preview(None)
            return
        fid = getattr(self.source, "frame_id", None)
        if fid is not None and fid == self._preview_id:
            return
        frame = get_frame()
        if frame is None:
            return
        self._preview_id = fid
        shown = self._preview_hands if self.calib_screen is not None else self.hands
        gestures = {h.handedness: h.gesture for h in shown.values()}
        if self.calib_screen is not None:
            gestures = {}
        self.view.set_preview(draw_preview(frame, self.source.latest(), gestures))

    def _render(self, raw_dt: float) -> None:
        view = self.view
        view.sync_objects(self.world)
        shown = self._preview_hands if self.calib_screen is not None else self.hands
        view.draw_hands(shown)
        view.draw_shadows(shown, self.world)
        view.set_highlight(self.grab.highlighted().values())
        self._render_preview()

        if self._flash is not None:
            self._flash_left -= raw_dt
            if self._flash_left <= 0:
                self._flash = None
        view.show_calibration(self.calib_screen.card if self.calib_screen is not None else None)
        if self._tracker_error is not None:
            view.show_message(self._tracker_error, warn=True)
        elif getattr(self.source, "stalled", False):
            view.show_message(STALLED_MESSAGE, warn=True)
        elif self.calib_screen is not None:
            view.show_message(None)
        else:
            view.show_message(self._flash)
        view.set_stats_visible(self.show_stats)
        view.show_menu(self.menu, self._state(), self.menu_change)
        view.update_ui(raw_dt)

        self._hud_timer -= raw_dt
        if self._hud_timer <= 0:
            self._hud_timer = HUD_INTERVAL
            stack = self.world.stack_height()
            self.best_stack = max(self.best_stack, stack)
            view.set_hud(
                self.fps,
                float(getattr(self.source, "fps", 0.0)),
                self.predictor_name,
                latency_ms=self.latency_ms,
                stack=stack,
                best_stack=self.best_stack,
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m handsandbox", description=__doc__.splitlines()[0])
    p.add_argument("--replay", metavar="PATH", help="play a recorded session instead of the webcam")
    p.add_argument("--camera", type=int, default=0, metavar="N", help="webcam index (default 0)")
    p.add_argument("--recalibrate", action="store_true", help=argparse.SUPPRESS)  # calibration always runs now
    p.add_argument(
        "--smoke",
        type=float,
        metavar="SECONDS",
        help="run for SECONDS then exit 0, or 1 if the loop raised",
    )
    p.add_argument(
        "--rules",
        action="store_true",
        help="use the rule-based gesture classifier, ignoring any trained model",
    )
    p.add_argument(
        "--default-calibration",
        action="store_true",
        help=f"ignore calibration.json and use the default {DEFAULT_CALIBRATION} px calibration",
    )
    return p.parse_args(argv)


def choose_calibration(args: argparse.Namespace) -> Calibration | None:
    """Calibration to start with; None means: run the calibration screen.

    With the webcam, calibration runs on every launch and cannot be skipped:
    lighting, seating distance and camera angle change between sessions, and
    depth depends on all of them. Replays and smoke runs have no live camera
    to calibrate with and use the saved/default one.
    """
    replay = args.replay is not None
    if replay and args.recalibrate:
        print("Note: --recalibrate is ignored with --replay (calibration needs the webcam).")
    if args.default_calibration:
        return Calibration(*DEFAULT_CALIBRATION)
    if not (replay or args.smoke is not None):
        return None
    return load_calibration(config.CALIBRATION_PATH) or Calibration(*DEFAULT_CALIBRATION)


def run(args: argparse.Namespace) -> int:
    replay = args.replay is not None
    calibration = choose_calibration(args)

    if not replay and not os.path.exists(config.MODEL_PATH):
        print(MODEL_MESSAGE.format(path=config.MODEL_PATH))
        return 1
    try:
        if replay:
            source = ReplaySource(args.replay, loop=True)
        else:
            source = HandTracker(camera_index=args.camera, model_path=config.MODEL_PATH)
        source.start()
    except CameraUnavailable:
        print(CAMERA_MESSAGE)
        return 1
    except Exception as exc:  # unreadable replay, broken model file, ...
        what = f"replay {args.replay}" if replay else "hand tracking"
        print(f"Could not start {what}: {type(exc).__name__}: {exc}")
        return 1

    app = None
    exit_code = 0
    try:
        from ursina import Entity, Ursina

        app = Ursina(title="Hand Tracking 3D Sandbox", borderless=False, size=(1280, 720))
        sandbox = Sandbox(source, calibration, can_calibrate=not replay, use_rules=args.rules)
        keys = Entity()
        keys.input = sandbox.on_key

        start = time.perf_counter()
        last = None  # first tick gets dt 0: no physics advance, no FPS sample
        frames = 0
        while not sandbox.quit_requested:
            now = time.perf_counter()
            if args.smoke is not None and now - start >= args.smoke:
                break
            try:
                sandbox.tick(0.0 if last is None else now - last)
            except Exception:
                if args.smoke is None:
                    raise
                traceback.print_exc()
                exit_code = 1
                break
            last = now
            try:
                app.step()
            except SystemExit:  # window closed / application.quit()
                break
            sandbox.frame_presented()
            frames += 1

        if args.smoke is not None:
            elapsed = time.perf_counter() - start
            print(
                f"smoke: {frames} frames in {elapsed:.1f}s "
                f"(mean {frames / max(elapsed, 1e-9):.1f} FPS, HUD FPS {sandbox.fps:.1f}, "
                f"detection {float(getattr(source, 'fps', 0.0)):.1f}, "
                f"latency_ms={sandbox.latency_ms:.1f}, "
                f"gestures {sandbox.predictor_name}, grabs {sandbox.grabs}, "
                f"releases {sandbox.releases}) -> exit {exit_code}"
            )
    finally:
        source.stop()
        if app is not None:
            try:
                app.destroy()
            except Exception:
                pass
    return exit_code


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))
