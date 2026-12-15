# Hand-Tracking 3D Sandbox Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Python desktop app where a laptop webcam tracks both hands and 3D on-screen hands grab, carry and throw physics objects on a tabletop, driven by a gesture classifier trained on the user's own recordings.

**Architecture:** A camera thread runs MediaPipe and publishes `HandFrame`s. A pure-Python core (filters, depth, hand state, gestures, interaction) turns them into `HandState`s and grab/release events, with no Ursina imports so it can be reused in a future game. Bullet physics (`panda3d.bullet`) and the Ursina renderer sit on top.

**Tech Stack:** Python 3.11, MediaPipe Tasks API (`HandLandmarker`), OpenCV, Ursina (+ `panda3d.bullet`), NumPy, scikit-learn, joblib, matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-hand-tracking-3d-physics-design.md`

## Global Constraints

- Python 3.11 exactly (`py -3.11`); the venv lives in `.venv/`. All installs come from prebuilt wheels; no C++ compiler.
- Use only the MediaPipe **Tasks API** (`mediapipe.tasks.python.vision.HandLandmarker`). Never `mp.solutions`.
- The model file `models/hand_landmarker.task` is downloaded by a script and gitignored.
- Runs on CPU. Target ≥ 30 FPS rendering. Latency is measured, not pass/fail.
- Packages under `src/handsandbox/` other than `physics.py`, `scene.py` and `app.py` must not import `ursina` or `panda3d`. A test enforces this (Task 9).
- No secrets in the repo. `.env` is gitignored, `.env.example` is committed, and the secret scan (Task 1) runs on every commit and before every push.
- No webcam images or video are written to disk. Recordings are landmark arrays only.
- The repo is created **private**. Only the user makes it public.
- Scene coordinates: y-up, metres. Table top at y = 0, x ∈ [-0.6, 0.6], z ∈ [-0.3, 0.3] (z = -0.3 is nearest the viewer). These live in `src/handsandbox/config.py`.
- Gesture labels, in this order: `("open", "grab", "pinch", "point")`. Grab gestures = `{"grab", "pinch"}`. `point` behaves like `open` in the scene.

## Review Focus

1. **A hand leaves the frame while holding an object:** the object is released in place with zero velocity, not flung by a stale velocity. Test: `test_hand_lost_releases_without_throw` (Task 7).
2. **No webcam, or the webcam is busy:** the app shows a clear message and exits cleanly instead of crashing. Test: `test_tracker_reports_camera_unavailable` (Task 3).
3. **Hands cross or handedness flips between frames:** filter state must not blend one hand into the other. Filters reset on a jump larger than `JUMP_RESET` (0.25 scene units). Test: `test_filter_resets_on_jump` (Task 5).
4. **A frame-time hiccup (dt = 0 or a long pause):** no NaN or inf in filters or velocity; velocity is zero if the window has under 2 samples or zero time span. Tests: `test_one_euro_zero_dt`, `test_velocity_degenerate_window` (Tasks 2, 5).
5. **Bad calibration (near and far sizes equal or reversed):** rejected with a message and the user is asked to redo it; the app never divides by zero. Test: `test_calibration_rejects_bad_range` (Task 4).

## Execution batches (user decision: parallel batches, re-checkable)

| Batch | Tasks | Runs |
|---|---|---|
| A | 1 | alone (foundation) |
| B | 2, 3, 4, 6, 7, 8 | in parallel, one helper each |
| C | 5 | after B (needs filters + depth) |
| D | 9 | after C |
| E | 10 + final whole-project review | last |

Rules that make parallel work safe:
- **Shared types live in `src/handsandbox/types.py` (Task 1).** `HandFrame`,
  `HandState`, `ObjectInfo`, `Grab`, `Release` and `CameraUnavailable` are
  defined there exactly as the task Interfaces below describe. Tasks import
  them from `handsandbox.types` instead of defining them; `tracking.py` and
  `interaction.py` re-export them.
- Each helper writes **only the files its task lists** and runs **only its own
  tests**. Helpers do not commit; the controller commits each task after its
  review passes.
- Every task gets a reviewer (spec + quality). Failures go back to the same
  helper to fix, then a scoped re-review.

**Re-check anytime:** `python tools/check_all.py` (Task 1) runs the full test
suite, the architecture boundary test (once Task 9 exists), the secret scan
over every tracked file, and the replay smoke test if a recording exists. It
prints one PASS/FAIL line per check and exits non-zero on any failure. Run it
after every batch, before every push, and whenever something seems broken;
any FAIL is investigated root-cause first (superpowers:systematic-debugging)
before a fix is written.

---

### Task 1: Repo, environment and secret protection

**Decision:** the project lives in its own subfolder, `ML Projects/hand-tracking-3d-sandbox/`, so other ML projects can sit beside it. Move `docs/` into it. All paths below are relative to that subfolder.

**Files:**
- Create: `.gitignore`, `.env.example`, `LICENSE` (MIT), `README.md` (stub), `pyproject.toml`, `requirements.txt`, `requirements-lock.txt`
- Create: `src/handsandbox/__init__.py`, `src/handsandbox/config.py`, `src/handsandbox/types.py` (shared dataclasses, see Execution batches)
- Create: `tools/check_secrets.py`, `tools/install_hooks.py`, `tools/download_model.py`, `tools/check_all.py`
- Test: `tests/test_check_secrets.py`

**Interfaces:**
- Produces: `check_secrets.scan_text(text: str) -> list[str]` (names of matched patterns), and a CLI `python tools/check_secrets.py [--all]` that scans staged files (or every tracked file with `--all`) and exits 1 on any hit, printing file:line and pattern name (never the matched value).
- Produces: `config.py` constants: `TABLE_X=(-0.6, 0.6)`, `TABLE_Z=(-0.3, 0.3)`, `HAND_Y=(0.02, 0.6)`, `HAND_SCALE=1.0`, `THROW_GAIN=1.0`, `REACH_XY=0.08`, `REACH_Z=0.15`, `HOLD_FRAMES=3`, `JUMP_RESET=0.25`, `VELOCITY_WINDOW=0.1`, `PHYSICS_DT=1/120`, `MODEL_PATH="models/hand_landmarker.task"`, `CALIBRATION_PATH="calibration.json"`, `GESTURE_MODEL_PATH="models/gestures.joblib"`, `GESTURES=("open","grab","pinch","point")`.

- [ ] **Step 1:** Create the subfolder, move `docs/` into it, `git init`, and create the venv: `py -3.11 -m venv .venv`.
- [ ] **Step 2:** Write `.gitignore` covering: `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.env`, `.env.*` with `!.env.example`, `*.key`, `*.pem`, `*.p12`, `credentials*.json`, `token*.json`, `client_secret*.json`, `.idea/`, `.vscode/`, `models/*.task`, `calibration.json`, `data/raw/`, `recordings/`, `.claude-flow/`, `.swarm/`. Write `.env.example` with a comment line only (no keys needed yet).
- [ ] **Step 3: Write the failing test** `tests/test_check_secrets.py`:

```python
from tools.check_secrets import scan_text

def test_detects_common_keys():
    assert scan_text('key = "AKIA' + 'ABCDEFGHIJKLMNOP"')        # AWS
    assert scan_text("ghp_" + "a" * 36)                          # GitHub
    assert scan_text("gho_" + "a" * 36)
    assert scan_text("sk-" + "ant-" + "a" * 40)                  # Anthropic
    assert scan_text("sk-" + "a" * 40)                           # OpenAI-style
    assert scan_text("AIza" + "a" * 35)                          # Google
    assert scan_text("-----BEGIN " + "RSA PRIVATE KEY-----")
    assert scan_text('API_KEY = "' + "x" * 20 + '"')             # generic assignment

def test_ignores_normal_code():
    assert scan_text("api_key = os.environ['API_KEY']") == []
    assert scan_text("API_KEY=") == []                            # .env.example placeholder
    assert scan_text("x = np.zeros(21)") == []
```

(The literals are split so this test file doesn't trip the scanner itself.)
- [ ] **Step 4:** Run `.venv/Scripts/python -m pytest tests/test_check_secrets.py -v`. Expected: FAIL (module missing).
- [ ] **Step 5:** Implement `tools/check_secrets.py` (regex table plus the CLI above) and `tools/install_hooks.py`, which writes `.git/hooks/pre-commit` running `python tools/check_secrets.py`. Add `tools/__init__.py` and `tests/conftest.py` putting the repo root and `src/` on `sys.path`.
- [ ] **Step 6:** Run the tests. Expected: PASS.
- [ ] **Step 7:** Write `requirements.txt` (`mediapipe`, `opencv-python`, `ursina`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`, `pytest`), install it, and freeze it with `pip freeze > requirements-lock.txt`. Verify that `.venv/Scripts/python -c "import mediapipe, cv2, ursina, panda3d.bullet, sklearn"` prints nothing and exits 0. If `pip` tries to build anything from source, stop and report.
- [ ] **Step 8:** Implement `tools/download_model.py`, which downloads `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task` to `MODEL_PATH` unless it already exists. Run it.
- [ ] **Step 9:** Run `python tools/install_hooks.py`, then `git add -A`. `git status` must not list `.venv`, `models/*.task`, `.claude-flow` or `.swarm`. Commit with `chore: project skeleton with secret scanning`.
- [ ] **Step 10:** Run `python tools/check_secrets.py --all` (expect exit 0), then `gh repo create hand-tracking-3d-sandbox --private --source . --push`. Verify that `gh repo view --json visibility` shows `PRIVATE`.

### Task 2: One Euro filter

**Files:** Create `src/handsandbox/filters.py`. Test: `tests/test_filters.py`.

**Interfaces:**
- Produces: `class OneEuroFilter(min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0)` with `__call__(t: float, x: np.ndarray) -> np.ndarray` (works on any array shape) and `reset() -> None`.

- [ ] **Step 1: Write failing tests:** `test_one_euro_first_sample_passthrough` (first call returns x unchanged), `test_one_euro_smooths_noise` (a constant signal plus ±0.01 noise over 100 samples at 30 Hz: output std < 0.5 × input std), `test_one_euro_tracks_step_with_beta` (with beta = 1.0, output reaches > 90% of a step within 10 samples), `test_one_euro_zero_dt` (two calls with the same t: output is finite and equals the previous output).
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement the standard One Euro filter (Casiez et al. 2012). If dt ≤ 0, return the previous output.
- [ ] **Step 4:** Run them. Expected: PASS. Commit `feat: one euro filter`.

### Task 3: Hand tracking (camera thread, MediaPipe, replay)

**Files:** Create `src/handsandbox/tracking.py` and `tools/record_session.py`. Test: `tests/test_tracking.py`.

**Interfaces:**
- Produces: `@dataclass(frozen=True) class HandFrame: timestamp: float; handedness: str  # "Left" | "Right"; image_landmarks: np.ndarray  # (21,3), x,y normalized [0,1]; world_landmarks: np.ndarray  # (21,3) metres; image_size: tuple[int,int]  # (w,h)`
- Produces: `class CameraUnavailable(RuntimeError)`.
- Produces: `class HandTracker(camera_index: int = 0, model_path: str = MODEL_PATH, num_hands: int = 2, width: int = 640, height: int = 480)` with `start() -> None` (raises `CameraUnavailable` if the camera can't be opened or returns no frame within 3 s), `latest() -> list[HandFrame]`, `stop() -> None`, and `fps: float` (detection rate).
- Produces: `class ReplaySource(path: str, loop: bool = True)` with the same `start/latest/stop` interface, reading `.npz` files written by `record_session.py`. Arrays: `t (N,)`, `hand_count (N,)`, `handedness (N,2)` as str, `image (N,2,21,3)`, `world (N,2,21,3)`, plus `image_size (2,)`.
- Produces: `def save_session(path: str, frames: list[list[HandFrame]]) -> None` and `def load_session(path: str) -> list[list[HandFrame]]`.

- [ ] **Step 1: Write failing tests:** `test_session_roundtrip` (save, then load synthetic frames with 0, 1 and 2 hands; arrays are equal), `test_replay_source_yields_frames_in_order`, `test_tracker_reports_camera_unavailable` (a `HandTracker` with `camera_index=99` raises `CameraUnavailable` from `start()` within 5 s).
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement. The camera thread reads frames with OpenCV and flips them horizontally (selfie view) before detection. It runs `HandLandmarker` in VIDEO mode with monotonically increasing millisecond timestamps, and swaps a lock-protected `list[HandFrame]` for `latest()`. No frames are written to disk.
- [ ] **Step 4:** Run them. Expected: PASS.
- [ ] **Step 5:** Implement `tools/record_session.py` (shows the camera with landmarks drawn and records `HandFrame`s to `recordings/<timestamp>.npz` while Space is held), and `tools/spike_fps.py` (runs `HandTracker` plus an empty Ursina window and shows detection FPS and render FPS on screen).
- [ ] **Step 6 (user step):** The user runs `python tools/spike_fps.py` for 30 s with both hands visible and reports both FPS numbers. If detection FPS is under 20 or render FPS under 30, apply the spec's fallbacks in this order before continuing: capture at 480×360, then `num_hands=1`. Record the result in `README.md` under "Performance".
- [ ] **Step 7:** Commit `feat: hand tracker with replay and fps spike`.

### Task 4: Depth from hand size and calibration

**Files:** Create `src/handsandbox/depth.py`. Test: `tests/test_depth.py`.

**Interfaces:**
- Consumes: `HandFrame`.
- Produces: `def palm_size(frame: HandFrame) -> float`: the larger of the wrist→middle-MCP distance (landmarks 0→9) and the index-MCP→pinky-MCP distance (5→17), in pixels (normalized coordinates × image size).
- Produces: `@dataclass class Calibration: near_size: float; far_size: float`, plus `class CalibrationError(ValueError)`.
- Produces: `def make_calibration(near_samples: list[float], far_samples: list[float]) -> Calibration` (uses medians; raises `CalibrationError` if `near_median < far_median * 1.3`).
- Produces: `def size_to_depth(size: float, cal: Calibration) -> float`. Maps near_size to `TABLE_Z[0]` and far_size to `TABLE_Z[1]`, linear in 1/size (apparent size is inversely proportional to distance), clamped to `TABLE_Z`.
- Produces: `save_calibration(path: str, cal: Calibration) -> None` and `load_calibration(path: str) -> Calibration | None` (None if the file is missing or invalid).

- [ ] **Step 1: Write failing tests:** `test_palm_size_uses_larger_span`, `test_size_to_depth_endpoints` (near → -0.3, far → 0.3), `test_size_to_depth_clamps`, `test_size_to_depth_monotonic`, `test_calibration_rejects_bad_range` (equal or reversed medians raise `CalibrationError`), `test_calibration_roundtrip`, `test_load_calibration_missing_returns_none`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them. Expected: PASS. Commit `feat: depth estimate from hand size with calibration`.

### Task 5: Hand state (scene position, smoothed pose, velocity)

**Files:** Create `src/handsandbox/hand_state.py`. Test: `tests/test_hand_state.py`.

**Interfaces:**
- Consumes: `HandFrame`, `OneEuroFilter`, `palm_size`, `size_to_depth`, `Calibration`.
- Produces: `@dataclass class HandState: handedness: str; palm_pos: np.ndarray  # (3,) scene; joints: np.ndarray  # (21,3) scene; velocity: np.ndarray  # (3,); world_landmarks: np.ndarray  # (21,3) raw, for the classifier; gesture: str = "open"; confidence: float = 0.0; timestamp: float = 0.0`
- Produces: `class VelocityEstimator(window: float = VELOCITY_WINDOW)` with `add(t: float, pos: np.ndarray) -> None`, `velocity() -> np.ndarray` (least-squares slope over samples in the window; zeros if under 2 samples or zero time span) and `reset()`.
- Produces: `class HandStateBuilder(calibration: Calibration)` with `update(frames: list[HandFrame]) -> dict[str, HandState]` (keyed by handedness; hands missing this frame are absent, and their filters and velocity reset).

**Mapping:** palm centre = mean of image landmarks 0, 5, 9, 13, 17. Image x ∈ [0,1] maps linearly to `TABLE_X`. Image y ∈ [0,1] maps to `HAND_Y`, inverted (top of image = high). Depth comes from `size_to_depth`. `joints = palm_pos + (world_landmarks - world_landmarks[palm indices].mean(0)) * HAND_SCALE`, with the y axis flipped (MediaPipe y points down). Position uses `OneEuroFilter(min_cutoff=1.0, beta=0.5)` on x,y and `min_cutoff=0.5, beta=0.2` on z; joints use `min_cutoff=1.5, beta=0.3`. Builders may tune these.

- [ ] **Step 1: Write failing tests:** `test_image_center_maps_to_table_center_x`, `test_top_of_image_is_high`, `test_hand_missing_resets_state` (a hand reappearing gets an unfiltered first position), `test_filter_resets_on_jump` (a raw palm jump > `JUMP_RESET` resets that hand's filters, so the output equals the new raw position), `test_velocity_constant_motion` (moving at 0.5 units/s in x at 30 Hz gives velocity x ≈ 0.5 ± 0.05), `test_velocity_degenerate_window` (one sample, or two with equal t, gives zeros and no NaN).
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them. Expected: PASS. Commit `feat: hand state builder`.

### Task 6: Gesture classifier (features, rules, data, training, evaluation)

**Files:**
- Create: `src/handsandbox/gestures/__init__.py`, `features.py`, `rules.py`, `dataset.py`, `classifier.py`
- Create: `tools/record_gestures.py`, `tools/train_gestures.py`, `tools/evaluate_gestures.py`
- Test: `tests/test_gestures.py`

**Interfaces:**
- Produces: `features.extract_features(world_landmarks: np.ndarray, handedness: str) -> np.ndarray` returning shape `(N_FEATURES,)`, with `N_FEATURES` exported. Steps: mirror x for `"Left"`, translate the wrist to the origin, rotate so the wrist→middle-MCP direction is +y and the palm normal is +z, scale by the wrist→middle-MCP length, then flatten the 21×3 coordinates and append 15 finger joint flexion angles (3 per finger) plus the thumb-tip→index-tip distance.
- Produces: `rules.rule_gesture(world_landmarks: np.ndarray) -> str`. Pinch if thumb-tip→index-tip < 0.25 × palm length. Otherwise count extended fingers (tip farther from the wrist than its PIP): 0–1 → `grab`, index only → `point`, else `open`.
- Produces: `dataset.save_samples(path, landmarks (N,21,3), labels (N,), handedness (N,), session_id: str)`, and `dataset.load_dir(dir) -> tuple[X (N,F), y (N,), groups (N,)]` (applies `extract_features`).
- Produces: `classifier.Predictor` protocol `predict(world_landmarks, handedness) -> tuple[str, float]`. Implementations: `TrainedClassifier(model_path)` (sklearn pipeline via joblib, confidence = max predict_proba) and `RuleClassifier` (confidence 1.0). Also `classifier.load_predictor(path: str = GESTURE_MODEL_PATH) -> Predictor`, which returns `RuleClassifier` when the file is missing or fails to load and logs which one is in use.
- Produces: `train_gestures.train(data_dir: str, model_out: str, seed: int = 0) -> dict` (a `StandardScaler` + `RandomForestClassifier(n_estimators=200)` pipeline, `GroupShuffleSplit` by session with test_size 0.25; raises a clear error if there are fewer than 2 sessions; returns accuracy and the per-class report for both the model and the rule baseline on the same test split).
- Produces: `evaluate_gestures.py`, which writes `reports/gestures.md` (both tables) and `reports/confusion.png`.

- [ ] **Step 1: Write failing tests:** `test_features_rotation_scale_invariant` (a random rotation plus 2× scale of the landmarks gives the same features to 1e-6), `test_features_left_mirrors_right`, `test_rules_on_synthetic_poses` (build synthetic open/fist/pinch/point skeletons in a test helper, `make_pose(name)`, and assert the rule labels), `test_dataset_roundtrip`, `test_train_on_synthetic_data` (2 noisy sessions per class from `make_pose`: accuracy ≥ 0.9 and the model file is written), `test_train_requires_two_sessions`, `test_load_predictor_falls_back_to_rules`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement the modules and tools. `record_gestures.py` shows the camera with landmarks and the current label. Keys 1–4 select a label, Space held records, Q quits. Each run is one session saved to `data/gestures/<timestamp>.npz`.
- [ ] **Step 4:** Run them. Expected: PASS. Commit `feat: gesture features, rule baseline, training and evaluation`.
- [ ] **Step 5 (user step, can run later):** Record at least 3 sessions (different lighting or position), each with about 200 samples per label, for both hands. Then run `python tools/train_gestures.py` and `python tools/evaluate_gestures.py`. Commit `data/gestures/`, `models/gestures.joblib` and `reports/`.

### Task 7: Interaction (target selection, grab state machine, throw)

**Files:** Create `src/handsandbox/interaction.py`. Test: `tests/test_interaction.py`.

**Interfaces:**
- Consumes: `HandState`.
- Produces: `@dataclass class ObjectInfo: id: int; pos: np.ndarray; radius: float`, plus events `@dataclass class Grab: hand: str; obj_id: int` and `@dataclass class Release: hand: str; obj_id: int; velocity: np.ndarray`.
- Produces: `select_target(palm_pos: np.ndarray, objects: list[ObjectInfo], held: set[int]) -> int | None`. Nearest non-held object by the ellipsoid distance `sqrt((dx/(REACH_XY+r))² + (dy/(REACH_XY+r))² + (dz/(REACH_Z+r))²) ≤ 1`.
- Produces: `class GrabController(hold_frames: int = HOLD_FRAMES)` with `update(hands: dict[str, HandState], objects: list[ObjectInfo]) -> list[Grab | Release]` and `highlighted() -> dict[str, int | None]` (the target each free hand would grab, for rendering). A hand switches to grabbing only after `hold_frames` consecutive grab-gesture frames with a target, and releases only after `hold_frames` consecutive non-grab frames. Release velocity = `hand.velocity * THROW_GAIN`.

- [ ] **Step 1: Write failing tests:** `test_select_target_prefers_nearest`, `test_select_target_forgiving_in_z` (an offset of 0.12 in z is selected; 0.12 in x is not), `test_grab_needs_hold_frames` (2 grab frames: no event; the 3rd: `Grab`), `test_single_noisy_frame_does_not_release`, `test_release_carries_hand_velocity`, `test_two_hands_grab_independently` (two different objects), `test_hand_lost_releases_without_throw` (a hand absent from `hands` while holding gives a `Release` with zero velocity), `test_point_does_not_grab`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them. Expected: PASS. Commit `feat: grab/release/throw interaction`.

### Task 8: Physics world (Bullet)

**Files:** Create `src/handsandbox/physics.py`. Test: `tests/test_physics.py`.

**Interfaces:**
- Consumes: `ObjectInfo`, `config` constants.
- Produces: `class PhysicsWorld()` (gravity (0, -9.81, 0); static table box with top at y = 0 spanning `TABLE_X` × `TABLE_Z`; no window needed), with these methods:
  - `add_box(half_extents: tuple, pos: tuple, mass: float = 0.2) -> int`
  - `add_sphere(radius: float, pos: tuple, mass: float = 0.1) -> int`
  - `add_cylinder(radius: float, height: float, pos: tuple, mass: float = 0.15) -> int`
  - `set_palm(hand: str, pos: np.ndarray) -> None`: creates on first use, or moves, a kinematic sphere of radius 0.04 for that hand
  - `remove_palm(hand: str) -> None`
  - `hold(hand: str, obj_id: int) -> None`: makes the object kinematic and keeps its offset from the palm
  - `release(obj_id: int, velocity: np.ndarray) -> None`: makes it dynamic again and sets its linear velocity
  - `step(dt: float) -> None`: `do_physics(dt, 8, PHYSICS_DT)`; moves held objects with their palm; respawns objects with y < -1 at their spawn pose
  - `objects() -> list[ObjectInfo]`
  - `pose(obj_id: int) -> tuple[np.ndarray, np.ndarray]` returning position and quaternion (w, x, y, z)
  - `reset() -> None`: every object back to its spawn pose with zero velocity, nothing held
- Produces: `def default_scene(world: PhysicsWorld) -> list[int]`, which adds 4 cubes, 4 balls and 2 cylinders spread on the table.

- [ ] **Step 1: Write failing tests:** `test_object_falls_and_rests_on_table` (after 2 s, a ball dropped from y = 0.3 rests at y ≈ radius ± 0.01), `test_held_object_follows_palm`, `test_release_sets_velocity`, `test_fallen_object_respawns`, `test_reset_restores_spawn`, `test_palm_pushes_object` (a palm moved through a resting cube over 30 steps displaces it).
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement with `panda3d.bullet` (`BulletWorld`, `BulletRigidBodyNode`, `setKinematic`) on a standalone `NodePath`. No `ShowBase` or window.
- [ ] **Step 4:** Run them. Expected: PASS. Commit `feat: bullet physics world`.

### Task 9: Scene, calibration screen and app

**Files:**
- Create: `src/handsandbox/scene.py`, `src/handsandbox/app.py`, `src/handsandbox/__main__.py`
- Test: `tests/test_architecture.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `python -m handsandbox [--replay PATH] [--camera N] [--recalibrate] [--smoke SECONDS]`. `--smoke N` (used by `tools/check_all.py`) runs N seconds with a default calibration, then exits 0 if no exception occurred, else 1.
- `scene.py`: `class SceneView` builds the table, lighting and a camera above and in front of the table, angled about 35° down. Methods: `sync_objects(world)`; `draw_hands(hands: dict[str, HandState])` (21 joint spheres plus bone cylinders per hand; left and right in different colours); `draw_shadows(...)` (a dark translucent disc on the table under each palm and object, shrinking with height); `set_highlight(obj_ids)`; `show_message(text)`; and a corner HUD showing FPS, detection FPS and the predictor in use (`trained` or `rules`).
- `app.py` loop each frame: `tracker.latest()` → `HandStateBuilder.update` → predictor sets `gesture` and `confidence` → `GrabController.update` → apply `Grab`/`Release` to `PhysicsWorld` → `set_palm` for present hands and `remove_palm` for absent ones → `world.step(dt)` → `SceneView` sync. R resets, C recalibrates, Esc quits.
- Calibration screen: shown when `load_calibration` returns None or with `--recalibrate`. "Hold your open hand close to the camera" (collect 2 s of `palm_size`), then "now as far back as is comfortable" (2 s). Then `make_calibration`; on `CalibrationError`, show the reason and retry.
- `CameraUnavailable` → print "No webcam found or it is in use by another app. Close other camera apps or pass --camera N." and exit with code 1.

- [ ] **Step 1: Write the failing test** `test_core_does_not_import_engine`: in a subprocess, import `handsandbox.filters`, `tracking`, `depth`, `hand_state`, `gestures.*` and `interaction`, then assert that no module name starting with `ursina` or `panda3d` is in `sys.modules`.
- [ ] **Step 2:** Run it. Expected: PASS if Tasks 2–7 kept the boundary; if it fails, fix the offending import.
- [ ] **Step 3:** Implement `scene.py`, `app.py` and `__main__.py`.
- [ ] **Step 4:** Run the full suite with `.venv/Scripts/python -m pytest -v`. Expected: all PASS.
- [ ] **Step 5:** Smoke test without a camera: record one session with `tools/record_session.py` (user step), or use a synthetic session saved by a test helper, then run `python -m handsandbox --replay recordings/<file>.npz` for 10 s. The window opens, hands move, there are no exceptions, and the HUD shows ≥ 30 FPS.
- [ ] **Step 6 (user step):** Live check against the spec's done list: after calibration, grab a chosen cube, stack it on another, and throw a ball across the table. Note what felt off, and tune `REACH_*`, `THROW_GAIN` and the filter parameters in `config.py`.
- [ ] **Step 7:** Commit `feat: 3d scene and app loop`.

### Task 10: README, final secret check and publish-ready

**Files:** Modify `README.md`. Create `docs/demo.gif` (user-recorded).

- [ ] **Step 1:** Write the README: what it is, the demo GIF, install (`py -3.11 -m venv .venv`, `pip install -r requirements-lock.txt`, `python tools/download_model.py`), usage, controls, the pipeline diagram (copied from the spec), how depth works, gesture classifier results (embedding `reports/gestures.md` numbers and `reports/confusion.png`), performance numbers from Task 3, and the license.
- [ ] **Step 2 (user step):** Record a 10–20 s demo GIF (e.g. with ScreenToGif) to `docs/demo.gif`, showing only the app window.
- [ ] **Step 3:** Run `python tools/check_secrets.py --all`. Expected: exit 0. Run `git ls-files` and confirm there is no `.env`, `*.task`, `calibration.json` or `recordings/`.
- [ ] **Step 4:** Commit `docs: readme with demo and results`, then push.
- [ ] **Step 5 (user step):** Review the private repo on GitHub, then make it public yourself: `gh repo edit --visibility public --accept-visibility-change-consequences`.
