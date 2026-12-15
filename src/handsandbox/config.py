"""Project-wide constants. Scene is y-up, metres; table top at y = 0."""

TABLE_X = (-0.6, 0.6)
TABLE_Z = (-0.3, 0.3)  # z = -0.3 is nearest the viewer
HAND_Y = (0.02, 0.6)
HAND_SCALE = 1.0

THROW_GAIN = 1.0
REACH_XY = 0.08
REACH_Z = 0.15
HOLD_FRAMES = 3
JUMP_RESET = 0.25
VELOCITY_WINDOW = 0.1
PHYSICS_DT = 1 / 120

MODEL_PATH = "models/hand_landmarker.task"
CALIBRATION_PATH = "calibration.json"
GESTURE_MODEL_PATH = "models/gestures.joblib"

GESTURES = ("open", "grab", "pinch", "point")
GRAB_GESTURES = frozenset({"grab", "pinch"})
