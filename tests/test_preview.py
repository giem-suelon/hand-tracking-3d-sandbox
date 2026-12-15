import numpy as np

from handsandbox.preview import HAND_COLORS, draw_preview
from handsandbox.types import HandFrame


def _hand(handedness="Right", x0=0.3):
    lm = np.zeros((21, 3))
    lm[:, 0] = np.linspace(x0, x0 + 0.2, 21)
    lm[:, 1] = np.linspace(0.3, 0.7, 21)
    return HandFrame(0.0, handedness, lm, np.zeros((21, 3)), (640, 480))


def test_preview_is_resized_and_does_not_touch_input():
    frame = np.zeros((480, 640, 3), np.uint8)
    out = draw_preview(frame, [], width=320)
    assert out.shape == (240, 320, 3)
    assert frame.sum() == 0  # input untouched


def test_preview_draws_skeleton_in_hand_colour():
    frame = np.zeros((480, 640, 3), np.uint8)
    out = draw_preview(frame, [_hand("Left")], {"Left": "open"})
    col = np.array(HAND_COLORS["Left"])
    assert np.any(np.all(out == col, axis=-1))


def test_preview_skips_bad_landmarks():
    bad = _hand()
    bad.image_landmarks[3, 0] = np.nan
    out = draw_preview(np.zeros((480, 640, 3), np.uint8), [bad])
    assert out.shape == (240, 320, 3)
