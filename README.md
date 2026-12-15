# Hand-Tracking 3D Sandbox

[![tests](https://github.com/giem-suelon/hand-tracking-3d-sandbox/actions/workflows/tests.yml/badge.svg)](https://github.com/giem-suelon/hand-tracking-3d-sandbox/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Pick up, stack and throw 3D blocks with your bare hands, using nothing but a laptop webcam.**

No VR headset, no depth camera, no game engine: Python, MediaPipe, Panda3D and
Bullet physics. A single ordinary webcam is turned into two tracked 3D hands that
grab, rotate, place and throw objects in real time.

![Building a four-block tower with both hands](docs/media/demo.gif)

<sub>Real session, 2× speed. Bottom right: the live camera view with the detected
hand skeletons and gestures (face pixelated). [Full 49-second video](docs/media/demo.mp4).</sub>

---

## Highlights

- **3D from a 2D webcam.** Depth is estimated from how big your hand looks, with a
  per-session calibration and a "depth clutch" that stops the hand lurching
  forward when you make a fist. Every fix was measured on recorded sessions (numbers below).
- **Physics that follows your hand.** Held objects move *and rotate* with your
  palm; a swing throws, a flick of the wrist adds spin; opening your hand slowly
  sets a block down gently and squares it onto the one below.
- **Stacking game.** Seven blocks, two planks, a live stack-height counter and
  your best tower of the session.
- **Built to keep working.** 196 automated tests, a replay smoke test of the real
  app, an architecture test that keeps the core engine-free, and git hooks that
  block secrets from ever being committed.

| Calibration (every launch) | Settings (Esc) |
|---|---|
| ![Calibration card](docs/media/calibration.png) | ![Settings menu](docs/media/settings.png) |

## How it works

```mermaid
flowchart LR
    A[Webcam<br/>OpenCV, own thread] --> B[MediaPipe<br/>Hand Landmarker<br/>21 joints per hand]
    B --> C[Depth from<br/>hand size<br/>+ calibration]
    C --> D[Smoothing<br/>One Euro filter<br/>+ depth clutch]
    D --> E[Hand state<br/>position, rotation,<br/>velocity]
    E --> F[Gesture<br/>classifier]
    F --> G[Grab / place /<br/>throw logic]
    G --> H[Bullet physics]
    H --> I[Panda3D / Ursina<br/>render + HUD]
```

### The hard part: depth from one camera

A webcam measures left/right and up/down well, but not distance. The app
estimates distance from the apparent size of your hand (bigger = closer), which
raises three problems, each solved and then measured on recorded sessions:

| Problem | Fix | Measured effect |
|---|---|---|
| Making a fist changes how big the hand looks, so the hand "jumps" toward or away from you on every grab | Measure the **knuckle width** (index to pinky knuckle), the part of the hand a fist doesn't move, corrected for tilt using MediaPipe's 3D hand | fist changes the size signal by **2.4%** instead of 13% |
| Closing or opening the fingers, and turning the palm fast, still disturb the estimate | **Depth clutch**: while fingers bend fast (>120°/s) or the palm turns fast (>300°/s), depth is held, then re-anchored with a correction that fades over 3 s | depth jump when grabbing **3.6 → 0.1 cm**; wobble while rotating **3.8 → 0.7 cm** |
| Hands vanish for a few frames when seen edge-on | Keep a lost hand for 0.4 s, coasting on its last velocity, drawn faded | no more dropped blocks from brief tracking loss |

Distance still varies with lighting, seating and camera angle, so a short
near/far **calibration runs every time the app opens**.

The rest of the error is hidden by design:
- the tabletop is shallow;
- hands and objects cast shadows, so you can judge height;
- the object in reach lights up;
- grabbing is more forgiving in depth than sideways.

### Rotation that follows the hand

The palm's orientation comes from rigid palm points only (wrist and knuckles), so
curling the fingers doesn't turn a held block. Closing a fist still tilts the
tracked palm by about 10–12° (measured), so the first 0.15 s of a grab is ignored
before the object starts turning with the hand. On a steady hand the tracked
angle moves less than 1° per frame.

### The ML part: a gesture classifier

The app recognises open / grab / pinch / point for each hand.

| Step | What happens |
|---|---|
| Record | `tools/record_gestures.py` saves labelled landmark samples (numbers only, never images), one file per session |
| Features | 79 features: landmarks normalised for position, rotation, size and handedness, plus 15 finger flexion angles and the pinch distance |
| Train | `tools/train_gestures.py`: StandardScaler + MLP, with the test split **by session**, so near-duplicate frames can't inflate the score |
| Compare | `tools/evaluate_gestures.py`: MLP vs 200-tree random forest vs a hand-written rule baseline, plus leave-one-session-out accuracy and latency per prediction |
| Fallback | If no trained model is present, the app uses the rule-based classifier automatically |

**Why an MLP:** a 200-tree random forest took 15–30 ms per prediction on this
laptop, which by itself breaks a 30 FPS frame budget (33 ms). The MLP takes about 1 ms.

> Status: the training and evaluation pipeline is built and tested. The demo
> above runs on the rule-based classifier; a trained model needs a few recorded
> sessions first (see [Train your own gestures](#train-your-own-gestures)).

## Performance

Measured on a Windows laptop with its built-in webcam:

| Measure | Result |
|---|---|
| Camera + hand detection | **30 FPS** (Media Foundation backend; DirectShow gave 14–20) |
| Hand detector | 13–17 ms per frame |
| Rendering | ~60 FPS |
| Camera-to-screen latency | ~25 ms (replay) |
| Gesture prediction | ~1 ms |

## Controls

| Gesture / key | Action |
|---|---|
| Close your hand (or pinch) near a lit-up object | grab |
| Move and turn your hand | the object follows, rotation included |
| Open your hand while swinging | throw (a wrist flick adds spin) |
| Open your hand slowly over a block | place it, squared onto the block below |
| **Esc** | settings menu (pauses): throw strength, gentle-place speed, stack assist, grab reach, hold blocks level, camera preview, view, stats, recalibrate, reset, quit |
| R / C / V / F | reset / recalibrate / camera preview / first-person ↔ overview |
| Tab / H | performance stats / show key hints again |

## Install and run (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python tools\download_model.py
.venv\Scripts\python -m handsandbox
```

Hold your open hand close to the camera, then far back, to calibrate, and play.

Options:
- `--camera N`: use another webcam.
- `--replay FILE.npz`: play a recorded session instead of the camera.
- `--rules`: use the rule-based gesture classifier.

### Train your own gestures

```powershell
.venv\Scripts\python tools\record_gestures.py    # 1-4 pick a gesture, Space start/stop, Q quit
.venv\Scripts\python tools\train_gestures.py
.venv\Scripts\python tools\evaluate_gestures.py  # writes reports\gestures.md + confusion.png
```

Record at least 3 sessions, in different lighting or positions, each with about
200 samples per gesture.

## Development

```powershell
.venv\Scripts\python tools\install_hooks.py   # secret-scanning git hooks
.venv\Scripts\python tools\check_all.py       # tests + secret scan + scripted demo + replay smoke test
```

The diagnostic tools used for the measurements above:

| Tool | What it does |
|---|---|
| `tools/diagnose_fps.py` | camera vs detector speed per backend |
| `tools/record_session.py` | record a landmark-only session for replay |
| `tools/analyze_open_close.py` | how much the hand drifts on open/close, and why (chart) |
| `tools/make_demo_replay.py` | scripted synthetic session for smoke tests |
| `tools/make_gif.py` | turn a screen recording into a README GIF |

Project layout:
- **`src/handsandbox/`:** tracking, depth, filters, hand state, gestures and
  interaction are pure Python and NumPy, with no engine imports (enforced by a
  test). `physics.py`, `scene.py`, `ui.py` and `app.py` hold the engine code.
- **`docs/superpowers/`:** the design spec and build plan the project was built from.

## Privacy

- **No images saved:** no webcam images or video are ever stored; recordings
  are landmark numbers only.
- **No secrets:** no API keys are needed, and git hooks block commits that look
  like they contain one.
- **Demo video:** the face in it is pixelated.

## License

[MIT](LICENSE)
