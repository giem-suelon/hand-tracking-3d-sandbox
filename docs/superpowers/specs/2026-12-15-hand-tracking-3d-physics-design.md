# Hand-Tracking 3D Physics Sandbox — Design

Date: 2026-12-15
Status: Approved by the user on 2026-12-15

## 1. Intent

A Python desktop app. A regular laptop webcam tracks the user's hands and
every finger joint. Matching 3D hands on screen reach into a small 3D scene
where they can pick up, carry, drop and throw physical objects.

**Why:** a fun personal project and a portfolio piece. It may grow into a
game later, so the tracking, gesture and interaction code should stay
reusable and separate from the scene.

**The ML angle:** hand landmark detection uses an existing pretrained model
(MediaPipe). The user's own ML work is a **gesture classifier** they train
themselves on data they record with this app: data collection, training,
evaluation, and use in the live app.

## 2. Goals (v1)

1. Track up to 2 hands live from a regular laptop webcam, 21 joints each.
2. Show both hands as 3D models (joints + bones) that follow the user's hands
   with low jitter and low lag.
3. Estimate each hand's depth (distance into the scene) from one webcam,
   using a short calibration step.
4. A 3D "tabletop" scene with ~10 physics objects (cubes, balls, a few
   cylinders) that collide, stack and fall under gravity.
5. Grab an object, carry it, release it, and throw it. Throw speed and
   direction come from the hand's motion.
6. A gesture classifier trained by the user:
   - a recording tool that saves labeled landmark samples,
   - a training script,
   - an evaluation report (accuracy, per-class precision/recall, confusion
     matrix), compared against a simple hand-written rule baseline
     (e.g. thumb–index pinch distance),
   - the trained model loaded and used by the live app.
7. A README with a demo GIF/video, setup steps and a short write-up of the
   pipeline and classifier results (portfolio-ready).

## 3. Non-goals (v1)

- Training a hand landmark model from scratch.
- Depth cameras, stereo cameras or phone sensors.
- Game features: levels, scoring, menus, sound, saving.
- Web/browser version, mobile, multiplayer.
- Realistic skinned hand meshes (a joint-and-bone hand is enough).
- Finger-level physics (individual fingers pushing objects).

## 4. Anti-goals (failure even if it "works")

- Grabbing feels frustrating: the user can't reliably tell whether their hand
  is in front of, behind, or at an object.
- Visible jitter or lag that makes the hands feel disconnected.
- Requires a GPU or paid software.
- Tracking/gesture code tangled into rendering code so it can't be reused in
  a future game.

## 5. Constraints

- Hardware: regular laptop with a built-in webcam, Windows. Must run on CPU.
- Target: ≥ 30 FPS rendering. Camera-to-screen latency is a goal to
  *measure and minimize*, not a pass/fail number (built-in webcams alone can
  add 50–100 ms). *(Builder-check call.)*
- Language: Python. All libraries free and open source, installable from
  prebuilt wheels (no C++ compiler needed).
- Pin Python 3.11 and a specific MediaPipe version. Use only the MediaPipe
  **Tasks API** (`HandLandmarker` with the downloaded `hand_landmarker.task`
  model file); newer MediaPipe releases drop the legacy `mp.solutions` API
  that many tutorials use. *(Builder-check call.)*
- Performance: the first build step is a small spike measuring FPS on the
  user's laptop. Fallbacks if needed: lower capture resolution, run
  detection/classifier every N frames, limit to 1 hand. *(Builder-check call.)*
- Code hosted in a public GitHub repo owned by the user.

## 6. Approaches considered

| Approach | Trade-offs | Decision |
|---|---|---|
| Browser app (MediaPipe JS + Three.js) | Best for a live demo link, 3D-ready; but JavaScript, not Python. | Rejected: the user does ML in Python. |
| Python tracking feeding Unity/Godot | Best visuals, direct path to a real game; two programs talking, much larger project. | Rejected: too big for now. |
| Python 2D (Pygame + Pymunk) | Simplest, webcam depth weakness doesn't matter. | Rejected: the user wants 3D. |
| **Python 3D (Ursina + Bullet physics via Panda3D)** | One Python program, 3D; depth from a single webcam is the hard part and must be designed around. | **Chosen.** |

Physics engine note *(builder-check call)*: PyBullet was the first pick but
was dropped. Its Windows wheels are unreliable for recent Python versions,
and it has no true kinematic bodies, so a tracked palm would teleport rather
than push. Ursina is built on Panda3D, which ships the Bullet engine
(`panda3d.bullet`) with real kinematic bodies and no extra install.

## 7. Tools

| Purpose | Tool |
|---|---|
| Webcam capture | OpenCV |
| Hand landmarks | MediaPipe Hand Landmarker (Tasks API), live-stream or video mode |
| 3D rendering | Ursina |
| Physics | Bullet via `panda3d.bullet` (bundled with Ursina/Panda3D), fixed timestep, synced to Ursina entities |
| Gesture classifier | scikit-learn (start: e.g. random forest / MLP); PyTorch optional later |
| Tests | pytest |

## 8. Pipeline

```
Webcam (OpenCV, own thread)
  → MediaPipe Hand Landmarker
        image landmarks (x, y in pixels/normalized)
        world landmarks (3D, metres, relative to hand centre)
        handedness (left/right)
  → Depth estimate (hand size in image → z, using calibration)
  → Smoothing (One Euro filter per joint coordinate)
  → Hand state: position in scene + 3D finger pose + velocity
  → Gesture classifier (features from world landmarks) → grab / open / point / pinch
  → Interaction (grab state machine, reach highlight, snap, throw)
  → Physics step (Bullet)
  → Render (Ursina): hands, objects, shadows, highlight
```

Camera capture and landmark detection run off the render thread so a slow
detection frame never freezes rendering. The render loop always uses the
latest available hand state.

## 9. Depth from one webcam (the key design problem)

1. **Finger pose in 3D** comes from MediaPipe world landmarks, which are
   already reliable for hand shape and rotation.
2. **Where the hand is:**
   - x, y in the scene come from the hand's image position (e.g. wrist or
     palm centre), mapped to the scene's width/height.
   - z (depth) comes from apparent hand size: the image distance between the
     wrist and the middle-finger knuckle (and/or the index–pinky knuckle
     span). Use a size measure that changes little when the hand rotates
     (e.g. the larger of the two, or a palm-area measure). Bigger means closer.
3. **Calibration** (at startup, ~5 seconds, skippable with saved values):
   hand held near the camera, then far. Maps the measured size range onto the
   scene's depth range. Saved to a local JSON file and reused.
4. **Smoothing:** One Euro filter on position and joints. Slightly stronger
   smoothing on z, since it is the noisiest axis.
5. **Design that hides depth error:**
   - Shallow play space: a tabletop/shelf with limited depth, not a deep room.
   - Drop shadows under the hands and objects so depth is visible.
   - The object that would be grabbed is highlighted when it's within reach.
   - Grab "assist": a grab gesture picks the nearest object within a
     tolerance radius that is more forgiving on z than on x/y.
   - Optional camera angle slightly above the table, so depth also shows as
     vertical movement on screen.

## 10. Interaction

- **Hand in physics:** each hand has a Bullet *kinematic* palm collider that
  follows the tracked hand, so an open hand can bump/push objects. Fingers are
  visual only (non-goal: finger physics).
- **Grab:** gesture = grab (or pinch) AND a highlighted object within reach →
  hold the object at the palm. If a fixed constraint to the kinematic palm is
  jittery, switch the held object to kinematic while held and drive it with
  the palm (builder's choice).
- **Point:** in v1 "point" is trained and evaluated like the other classes
  but behaves like "open" in the scene (no grab). It is reserved for future
  game actions. *(Builder-check call.)*
- **Hysteresis:** the gesture must hold for a few frames (or above a
  confidence threshold) to switch state, so a single noisy frame doesn't drop
  or grab.
- **Release:** gesture = open → remove the constraint.
- **Throw:** on release, set the object's velocity to the hand's velocity,
  averaged over roughly the last 100 ms, times a tunable throw gain.
- **Two hands:** each hand grabs independently. Both hands holding the same
  object is not required in v1.
- **Reset:** a key (e.g. R) resets the scene; objects that fall off the
  table are respawned.

## 11. Gesture classifier (the user's ML piece)

- **Classes (v1):** open, grab (fist/closed), pinch, point. "Other/none" may
  be added if confusion is high.
- **Features:** world landmarks normalized for hand size and rotation
  (relative to the wrist, scaled by palm size), plus finger joint angles.
  Mirror left hands so one model serves both hands.
- **Data collection tool:** shows the webcam with landmarks drawn; the user
  holds a key for a label and samples are saved (landmarks only, no images)
  to CSV/NPZ with label, handedness and session id.
- **Training:** a script that trains and saves the model (e.g. joblib), with
  a train/test split by recording session to avoid an inflated score.
- **Evaluation:** accuracy, per-class precision/recall, confusion matrix,
  and the rule-based baseline's numbers on the same test set. Saved as an
  image/markdown for the README.
- **Live use:** the app loads the saved model. If no model exists, it falls
  back to the rule-based baseline so the app still runs.

## 12. Project structure (proposed)

```
src/handsandbox/
  capture.py        webcam thread
  tracking.py       MediaPipe wrapper → hand frames
  filters.py        One Euro filter
  depth.py          hand-size depth + calibration
  hand_state.py     scene-space hand position, pose, velocity
  gestures/
    features.py     feature extraction
    rules.py        rule-based baseline
    classifier.py   load/predict
  interaction.py    grab state machine, reach highlight, throw
  physics.py        PyBullet world
  scene.py          Ursina rendering, hand models, shadows
  app.py            main entry point
tools/
  record_gestures.py
  train_gestures.py
  evaluate_gestures.py
  record_session.py  save raw landmark streams for replay
data/               recorded samples (small; gitignored if large)
models/             trained classifier
tests/
```

Tracking, filters, depth, gestures and interaction must not import Ursina,
so they can be reused in a future game.

## 13. Testing

- Unit tests (pytest) for: One Euro filter, depth mapping and calibration,
  feature extraction (rotation/scale invariance, left/right mirroring),
  rule baseline, grab state machine (hysteresis, release, throw velocity).
- **Replay mode:** recorded landmark sessions can be fed into the app instead
  of the live webcam, so tracking-to-interaction logic can be tested and
  debugged without a camera.
- Manual check: the v1 "done" checklist below.

## 14. Definition of done (v1)

- `python -m handsandbox` opens the scene; both hands appear and follow the
  user smoothly at ≥ 30 FPS on the laptop.
- After calibration, the user can reliably grab a chosen object on the table,
  carry it, put it on another object, and throw it across the table.
- The user has recorded their own gesture data, trained the classifier, and
  the evaluation report shows it beating or matching the rule baseline.
- README has a demo GIF, install steps and the classifier results.
- Code is pushed to the user's public GitHub repo.

## 15. Left to the builder

- Exact feature set and model type for the classifier, and thresholds.
- Exact smoothing parameters, throw gain, reach radius.
- Scene layout, object sizes, colours, lighting, camera angle.
- How physics and render loops are synced (fixed physics timestep suggested).
- Repo name (proposed: `hand-tracking-3d-sandbox`), license (MIT suggested).

## 16. Secrets and privacy (user requirement)

The user asked that nothing sensitive, especially API keys, reaches GitHub.

- The app itself needs **no API keys**: everything runs locally and offline.
- If a key or token is ever needed, it lives in a local `.env` file, read at
  runtime. `.env` is gitignored, and a `.env.example` with blank placeholders
  is committed instead. Keys are never written into code, notebooks or
  config files that are committed.
- `.gitignore` from the first commit covers: `.env*` (except `.env.example`),
  `*.key`, `*.pem`, credential/token JSON files, virtual environments, IDE
  folders, `__pycache__`, local calibration files, and raw recordings under
  `data/raw/` and `recordings/`.
- No webcam images or video are saved by the app. Gesture data is landmark
  numbers only.
- Before every push, the staged files are scanned for anything that looks
  like a key, token or password. Anything found blocks the push until it is
  removed. The repo is created **private first**, checked, then made public
  by the user when they're happy.
- The demo GIF is recorded by the user, so they choose what's on screen.

## 17. Who does what

- Claude creates the GitHub repo (via the GitHub CLI, using the user's own
  login) and pushes code.
- Claude builds the whole gesture classifier: recorder, features, training,
  evaluation, rule baseline and live loading (user decision).
- The user records gesture data (their own hands), runs training/tuning,
  runs calibration, and records the demo GIF. These are marked as user steps
  in the plan.
