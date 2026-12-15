# Hand-Tracking 3D Sandbox

Use your hands, with nothing but a regular laptop webcam, to pick up,
stack and throw objects in a 3D physics sandbox.

<!-- Record a 10–20 s clip of the app window and save it as docs/demo.gif -->
![demo](docs/demo.gif)

**Stack:** Python 3.11 · MediaPipe Hand Landmarker · OpenCV · Ursina (Panda3D) ·
Bullet physics · scikit-learn gesture classifier trained on my own recordings.

## How it works

```
Webcam (OpenCV, own thread, mirrored)
  → MediaPipe Hand Landmarker      21 joints per hand, image + 3D "world" coords
  → Depth from hand size           apparent palm size → distance (calibrated)
  → One Euro smoothing             removes jitter with little added lag
  → Hand state                     scene position, 3D finger pose, velocity
  → Gesture classifier             open / grab / pinch / point (my trained MLP)
  → Interaction                    reach highlight, grab with hysteresis, throw
  → Bullet physics → Ursina render hands, objects, shadows, HUD
```

### The hard part: depth from one webcam

A single camera measures left/right and up/down well, but not distance. The
app estimates distance from how big your hand looks:

1. **Finger pose** comes from MediaPipe's 3D world landmarks, which are reliable.
2. **Hand distance** comes from apparent palm size, which is roughly
   proportional to 1/distance. A quick, about 7-second calibration (hand near, then far)
   maps that size onto the table's depth. The size is the **knuckle width** (index
   knuckle to pinky knuckle), the one part of the hand a fist does not move.
   Measured on a recorded open/close test (`tools/analyze_open_close.py`), a fist
   changed it ~2.4%, against ~13% for wrist-to-knuckle lengths (the knuckles fold
   toward the camera) — cutting the fake depth jump on grabbing from ~10 cm to
   ~1.7 cm. When the hand turns edge-on, the width is corrected by the angle of
   the knuckle bar in MediaPipe's 3D hand.
3. **Smoothing** is stronger on depth, the noisiest axis, and a **depth clutch**
   holds depth while the fingers close/open or the palm turns fast (when apparent
   size is least trustworthy), then re-anchors it so it continues without a jump
   (the correction fades over ~3 s). Replaying recorded clips, it cut the depth
   jump on grabbing to ~0 cm and the depth wobble while rotating from 3.8 to 0.7 cm.
4. **The design hides the remaining error:**
   - a shallow tabletop;
   - shadows under hands and objects;
   - the object in reach lights up;
   - grabbing is more forgiving in depth than sideways.

### The ML part: a gesture classifier trained on my own data

| Step | What happens |
|---|---|
| Record | `tools/record_gestures.py`: labelled landmark samples (numbers only, no images), one file per session |
| Features | Landmarks normalised for position, rotation, size and left/right; plus 15 finger flexion angles and the pinch distance (79 features) |
| Train | `tools/train_gestures.py`: StandardScaler + MLP, test split **by session** so the score isn't inflated by near-duplicate frames |
| Compare | `tools/evaluate_gestures.py`: MLP vs a 200-tree random forest vs a hand-written rule baseline, on the same held-out session, plus leave-one-session-out accuracy and per-prediction latency |
| Use | The app loads the model; if it is missing or incompatible it falls back to the rules automatically |

**Why an MLP, not a random forest:** on this laptop a 200-tree forest took
about 15–30 ms per prediction, which by itself blows a 30 FPS frame budget
(33 ms). The MLP takes about 1 ms.

**Results:** _run the evaluation (below) and paste `reports/gestures.md`
here, with `reports/confusion.png`._

## Install (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python tools\download_model.py
.venv\Scripts\python tools\install_hooks.py
```

The last line installs the git hooks that scan for secrets before every commit
(the staged content) and every push (the lines the pushed commits add). The
protection only works after you run it.

## Run

```powershell
.venv\Scripts\python -m handsandbox
```

The first run shows the depth calibration. Hold your open hand close to the
camera, then as far back as is comfortable.

| Key / gesture | Action |
|---|---|
| Close hand or pinch near a lit-up object | grab |
| Turn your wrist while holding | the object turns with your hand; a wrist flick spins a throw (Settings → Hold blocks level keeps blocks flat instead) |
| Open hand | release; swing first to throw |
| Open slowly over a block | place it: it is set down gently and squared onto the block under it |
| R | reset the scene |
| C | recalibrate depth |
| V | show or hide the camera preview (your image with the detected hand skeleton, bottom-right) |
| F | switch between first-person view (default: reaching toward the screen reaches into the scene) and the overview from across the table (mirror-like depth) |
| Tab | show or hide performance stats (FPS, detection rate, latency) |
| H | show the key hints again (they fade after a few seconds) |
| Esc | settings menu (pauses the game): throw strength, gentle-place speed, stack assist, grab reach, hold blocks level, camera preview, view, stats, recalibrate, reset, quit. Arrow keys or WASD + Enter, or click. Values are saved to `settings.json`. |

Options:
- `--camera N` picks another webcam.
- Calibration runs every time the app opens with the webcam and cannot be skipped (lighting and seating change between sessions); the game starts once it is done.
- `--replay FILE.npz` plays a recorded session instead of the camera.
- `--rules` uses the rule-based gesture classifier instead of a trained model.
- `--default-calibration` ignores `calibration.json` and uses a default calibration.

## Train your own gestures

```powershell
.venv\Scripts\python tools\record_gestures.py    # [--camera N]; 1-4 pick label, Space start/stop, Q quit
.venv\Scripts\python tools\train_gestures.py
.venv\Scripts\python tools\evaluate_gestures.py  # writes reports\gestures.md + confusion.png
```

Record at least 3 sessions (different lighting or positions), each with about
200 samples per gesture.

## Check that everything works

```powershell
.venv\Scripts\python tools\check_all.py
```

This runs the full test suite, a scan for accidentally committed secrets, and
a replay smoke test of the real app. Run `tools\make_demo_replay.py` once to
create a synthetic recording for the smoke test.

## Performance

| Measure | Result |
|---|---|
| Synthetic replay | about 57 FPS render, 1 ms per gesture prediction |
| Latency (replay) | about 25 ms from a frame being published to it being on screen (HUD and `--smoke` show `latency_ms`) |
| Latency (live webcam) | _shown live in the HUD: capture timestamp to screen; fill in_ |
| Live webcam on my laptop | _run `tools\spike_fps.py` and fill in_ |

## Privacy

No webcam images or video are ever saved; recordings are landmark numbers only.
No API keys are needed. Git hooks (installed by `tools\install_hooks.py`) block any
commit or push that looks like it contains a secret.

## License

MIT
