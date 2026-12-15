import numpy as np

from handsandbox.config import HAND_Y, JUMP_RESET, TABLE_X
from handsandbox.depth import Calibration
from handsandbox.hand_state import HandState, HandStateBuilder, VelocityEstimator
from handsandbox.types import HandFrame

CAL = Calibration(near_size=300.0, far_size=100.0)
PALM = (0, 5, 9, 13, 17)


def make_frame(cx=0.5, cy=0.5, t=0.0, hand="Right", spread=0.05):
    lm = np.zeros((21, 3))
    lm[:, 0] = cx
    lm[:, 1] = cy
    offs = np.linspace(-spread, spread, 21)
    lm[:, 0] += offs
    lm[:, 1] += offs[::-1] * 0.5
    # force palm-point mean to exactly (cx, cy)
    lm[list(PALM), 0] += cx - lm[list(PALM), 0].mean()
    lm[list(PALM), 1] += cy - lm[list(PALM), 1].mean()
    world = np.random.default_rng(0).normal(0, 0.03, (21, 3))
    return HandFrame(t, hand, lm, world, (640, 480))


def test_image_center_maps_to_table_center_x():
    b = HandStateBuilder(CAL)
    s = b.update([make_frame(0.5, 0.5)])["Right"]
    assert abs(s.palm_pos[0] - 0.5 * (TABLE_X[0] + TABLE_X[1])) < 1e-6
    s2 = HandStateBuilder(CAL).update([make_frame(0.0, 0.5)])["Right"]
    assert abs(s2.palm_pos[0] - TABLE_X[0]) < 1e-6


def test_top_of_image_is_high():
    top = HandStateBuilder(CAL).update([make_frame(0.5, 0.1)])["Right"]
    bot = HandStateBuilder(CAL).update([make_frame(0.5, 0.9)])["Right"]
    assert top.palm_pos[1] > bot.palm_pos[1]
    assert HAND_Y[0] <= bot.palm_pos[1] <= top.palm_pos[1] <= HAND_Y[1]


def test_hand_missing_resets_state():
    b = HandStateBuilder(CAL)
    for i in range(10):
        b.update([make_frame(0.2 + 0.001 * i, 0.5, t=i / 30)])
    assert b.update([]) == {}
    raw = HandStateBuilder(CAL).update([make_frame(0.8, 0.3, t=1.0)])["Right"]
    s = b.update([make_frame(0.8, 0.3, t=1.0)])["Right"]
    assert np.allclose(s.palm_pos, raw.palm_pos)
    assert np.allclose(s.velocity, 0)


def test_filter_resets_on_jump():
    b = HandStateBuilder(CAL)
    for i in range(5):
        b.update([make_frame(0.3, 0.5, t=i / 30)])
    # jump of 0.5 in x image = 0.6 scene units > JUMP_RESET
    assert 0.5 * (TABLE_X[1] - TABLE_X[0]) > JUMP_RESET
    raw = HandStateBuilder(CAL).update([make_frame(0.8, 0.5, t=5 / 30)])["Right"]
    s = b.update([make_frame(0.8, 0.5, t=5 / 30)])["Right"]
    assert np.allclose(s.palm_pos, raw.palm_pos)
    assert np.allclose(s.joints, raw.joints)


def test_velocity_constant_motion():
    b = HandStateBuilder(CAL)
    span = TABLE_X[1] - TABLE_X[0]
    s = None
    for i in range(40):
        t = i / 30
        s = b.update([make_frame(0.05 + (0.5 * t) / span, 0.5, t=t)])["Right"]
    assert abs(s.velocity[0] - 0.5) < 0.05


def test_velocity_degenerate_window():
    v = VelocityEstimator()
    assert np.array_equal(v.velocity(), np.zeros(3))
    v.add(1.0, np.array([1.0, 2.0, 3.0]))
    assert np.array_equal(v.velocity(), np.zeros(3))
    v.add(1.0, np.array([2.0, 2.0, 3.0]))
    out = v.velocity()
    assert np.all(np.isfinite(out)) and np.array_equal(out, np.zeros(3))
    v.reset()
    assert np.array_equal(v.velocity(), np.zeros(3))


def test_state_shapes_and_types():
    s = HandStateBuilder(CAL).update([make_frame()])["Right"]
    assert isinstance(s, HandState)
    assert s.palm_pos.shape == (3,) and s.joints.shape == (21, 3)
    assert s.world_landmarks.shape == (21, 3)
