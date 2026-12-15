"""Project-wide constants. Scene is y-up, metres; table top at y = 0."""

from pathlib import Path

TABLE_X = (-0.6, 0.6)
TABLE_Z = (-0.3, 0.3)  # z = -0.3 is nearest the viewer
HAND_Y = (0.02, 0.6)
HAND_SCALE = 1.0

THROW_GAIN = 1.0
REACH_XY = 0.08
REACH_Z = 0.15
HOLD_FRAMES = 3
LOST_GRACE_FRAMES = 3  # consecutive missing updates before a lost hand drops its object
JUMP_RESET = 0.25
# MediaPipe gives up on a hand below these confidences (its default is 0.5).
# Lower keeps awkward angles (flat or edge-on hands) tracked longer; too low
# lets hand-shaped clutter become a "hand".
TRACK_CONFIDENCE = 0.3
# A hand that tracking loses stays on screen this long (drifting the way it
# moved, fading), so short dropouts are invisible and do not drop objects.
LOST_HOLD_SECONDS = 0.4
VELOCITY_WINDOW = 0.1
PHYSICS_DT = 1 / 120

# Resolved against the repo root (this file is src/handsandbox/config.py), so
# the app and tools find them whatever the current directory is.
ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = str(ROOT / "models" / "hand_landmarker.task")
CALIBRATION_PATH = str(ROOT / "calibration.json")
GESTURE_MODEL_PATH = str(ROOT / "models" / "gestures.joblib")

GESTURES = ("open", "grab", "pinch", "point")
GRAB_GESTURES = frozenset({"grab", "pinch"})
