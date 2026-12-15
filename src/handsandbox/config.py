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
# Depth clutch: while the fingers close/open or the palm rotates fast, the
# apparent hand size (and so depth) is unreliable, so depth is held at its
# value from just before the change, for CLUTCH_SECONDS after it settles.
# Rates were set from recorded open/close clips: at rest ~20 deg/s finger
# bend and ~70 deg/s palm turn (noise); opening/closing > 150 deg/s.
CLUTCH_SECONDS = 0.2
CLUTCH_BEND_RATE = 120.0  # deg/s, mean finger joint bend
CLUTCH_TURN_RATE = 300.0  # deg/s, palm facing direction
# When the clutch lets go, depth stays continuous: the gap between the held
# depth and the new reading is kept as an offset (the fist error persists
# while the fist is held), fading with this time constant so a real move
# made during the change is not lost for good.
CLUTCH_OFFSET_FADE = 3.0  # s
CLUTCH_MAX_OFFSET = 0.15  # m
VELOCITY_WINDOW = 0.1
PHYSICS_DT = 1 / 120
# Stacking: letting go slower than PLACE_SPEED sets a block down gently (no
# throw); a block set down within STACK_SNAP of the centre of the block under
# it is squared onto it.
PLACE_SPEED = 0.5  # m/s
# Held objects turn with the hand. HOLD_LEVEL keeps blocks level instead
# (easier stacking, no tilting); ROTATION_SMOOTHING is the time constant that
# steadies the tracked hand's orientation (s).
HOLD_LEVEL = False
ROTATION_SMOOTHING = 0.06
MAX_SPIN = 15.0  # rad/s cap on the spin a throw passes on
STACK_SNAP = 0.035  # m

# Resolved against the repo root (this file is src/handsandbox/config.py), so
# the app and tools find them whatever the current directory is.
ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = str(ROOT / "models" / "hand_landmarker.task")
CALIBRATION_PATH = str(ROOT / "calibration.json")
SETTINGS_PATH = str(ROOT / "settings.json")  # Settings menu values
GESTURE_MODEL_PATH = str(ROOT / "models" / "gestures.joblib")

GESTURES = ("open", "grab", "pinch", "point")
GRAB_GESTURES = frozenset({"grab", "pinch"})
