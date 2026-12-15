import numpy as np

from handsandbox.config import HAND_Y, JUMP_RESET, TABLE_X
from handsandbox.depth import Calibration, palm_size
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
    b = HandStateBuilder(CAL, hold=0.0)  # no hold-over: deleted on the first miss
    for i in range(10):
        b.update([make_frame(0.30 + 0.002 * i, 0.5, t=i / 30)])
    assert b.update([]) == {}
    # reappears close to the old position (within JUMP_RESET): only the
    # track deletion can make the first output unfiltered
    raw = HandStateBuilder(CAL).update([make_frame(0.36, 0.5, t=1.0)])["Right"]
    s = b.update([make_frame(0.36, 0.5, t=1.0)])["Right"]
    assert np.allclose(s.palm_pos, raw.palm_pos)
    assert np.allclose(s.joints, raw.joints)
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


def _scaled(frame, factor, t):
    """Same palm centre, palm size scaled by ``factor`` (so only depth changes)."""
    lm = frame.image_landmarks.copy()
    c = lm[list(PALM), :2].mean(axis=0)
    lm[:, :2] = c + (lm[:, :2] - c) * factor
    return HandFrame(t, frame.handedness, lm, frame.world_landmarks, frame.image_size)


def test_jump_uses_xy_only():
    base = make_frame(0.5, 0.5, t=0.0)
    k = 1.0 / palm_size(base)
    f0 = _scaled(base, 110.0 * k, 0.0)  # far: z near +0.3
    f1 = _scaled(base, 290.0 * k, 1 / 30)  # near: z near -0.3
    z0 = HandStateBuilder(CAL).update([f0])["Right"].palm_pos
    raw = HandStateBuilder(CAL).update([f1])["Right"].palm_pos
    assert np.allclose(z0[:2], raw[:2])  # same xy
    assert abs(raw[2] - z0[2]) > JUMP_RESET  # z-only change larger than JUMP_RESET
    b = HandStateBuilder(CAL)
    b.update([f0])
    s = b.update([f1])["Right"]
    assert not np.isclose(s.palm_pos[2], raw[2])  # smoothed, not reset


def test_fast_motion_does_not_reset_and_velocity_is_right():
    # 3 m/s in scene x at 30 Hz: raw steps 0.1 per frame (< JUMP_RESET), but
    # the One Euro lag makes raw-vs-filtered exceed JUMP_RESET.
    span = TABLE_X[1] - TABLE_X[0]
    b = HandStateBuilder(CAL)
    s = None
    for i in range(12):
        t = i / 30
        s = b.update([make_frame((3.0 * t) / span, 0.5, t=t)])["Right"]
        raw = HandStateBuilder(CAL).update([make_frame((3.0 * t) / span, 0.5, t=t)])["Right"]
        if i > 0:
            # a reset would make the output equal the raw (unfiltered) position
            assert not np.isclose(s.palm_pos[0], raw.palm_pos[0]), i
    assert abs(s.velocity[0] - 3.0) < 0.3, s.velocity


def test_joint_mapping(monkeypatch):
    from handsandbox import hand_state

    def build(scale):
        monkeypatch.setattr(hand_state, "HAND_SCALE", scale)
        f = make_frame()
        world = np.zeros((21, 3))
        world[8] = (0.0, 0.1, 0.0)  # fingertip, y-down => below palm
        f = HandFrame(f.timestamp, f.handedness, f.image_landmarks, world, f.image_size)
        return HandStateBuilder(CAL).update([f])["Right"]

    s1 = build(1.0)
    assert s1.joints[8][1] < s1.palm_pos[1]
    assert np.allclose(s1.joints[list(PALM)].mean(axis=0), s1.palm_pos, atol=0.02)
    d1 = s1.palm_pos[1] - s1.joints[8][1]
    s2 = build(2.0)
    d2 = s2.palm_pos[1] - s2.joints[8][1]
    assert abs(d2 / d1 - 2.0) < 1e-6


def test_duplicate_handedness_relabelled_or_dropped():
    a = make_frame(0.3, 0.5, hand="Right")
    b = make_frame(0.7, 0.5, hand="Right")
    out = HandStateBuilder(CAL).update([a, b])
    assert set(out) == {"Right", "Left"}
    assert out["Left"].palm_pos[0] > out["Right"].palm_pos[0]
    c = make_frame(0.5, 0.5, hand="Left")
    out = HandStateBuilder(CAL).update([a, c, b])
    assert set(out) == {"Right", "Left"}  # third hand dropped


def test_non_finite_first_frame_skipped():
    f = make_frame()
    bad = f.image_landmarks.copy()
    bad[3, 0] = np.nan
    badw = f.world_landmarks.copy()
    badw[2, 1] = np.inf
    b = HandStateBuilder(CAL)
    assert b.update([HandFrame(0.0, "Right", bad, f.world_landmarks, f.image_size)]) == {}
    assert b.update([HandFrame(0.0, "Right", f.image_landmarks, badw, f.image_size)]) == {}
    assert "Right" in b.update([f])


def test_flipped_label_keeps_track():
    b = HandStateBuilder(CAL)
    for i in range(5):
        out = b.update([make_frame(0.4 + 0.002 * i, 0.5, t=i / 30, hand="Right")])
    before = out["Right"]
    out = b.update([make_frame(0.41, 0.5, t=5 / 30, hand="Left")])
    assert set(out) == {"Right"}
    s = out["Right"]
    assert s.handedness == "Right"
    # same track: still filtered (not a fresh, unfiltered track)
    fresh = HandStateBuilder(CAL).update([make_frame(0.41, 0.5, t=5 / 30)])["Right"]
    assert not np.allclose(s.palm_pos, fresh.palm_pos)
    assert np.linalg.norm(s.palm_pos - before.palm_pos) < 0.05


def test_two_hands_swapped_labels_keep_tracks():
    b = HandStateBuilder(CAL)
    for i in range(5):
        out = b.update([
            make_frame(0.3, 0.5, t=i / 30, hand="Left"),
            make_frame(0.7, 0.5, t=i / 30, hand="Right"),
        ])
    out = b.update([
        make_frame(0.3, 0.5, t=5 / 30, hand="Right"),
        make_frame(0.7, 0.5, t=5 / 30, hand="Left"),
    ])
    assert set(out) == {"Left", "Right"}
    assert out["Left"].palm_pos[0] < out["Right"].palm_pos[0]
    assert out["Left"].handedness == "Left" and out["Right"].handedness == "Right"


def test_first_person_reverses_depth_and_hand_shape():
    from handsandbox.config import TABLE_Z

    big = make_frame(0.5, 0.5, spread=0.2)  # large palm = close to the webcam
    mirror = HandStateBuilder(CAL).update([big])["Right"]
    fp = HandStateBuilder(CAL, first_person=True).update([big])["Right"]
    assert np.isclose(mirror.palm_pos[2] + fp.palm_pos[2], TABLE_Z[0] + TABLE_Z[1])
    # reaching toward the screen goes away from the viewer in first person
    assert fp.palm_pos[2] > mirror.palm_pos[2]
    rel_m = mirror.joints - mirror.palm_pos
    rel_f = fp.joints - fp.palm_pos
    assert np.allclose(rel_m[:, :2], rel_f[:, :2])
    assert np.allclose(rel_m[:, 2], -rel_f[:, 2])


def test_lost_hand_is_held_over_then_deleted():
    b = HandStateBuilder(CAL, hold=0.4)
    for i in range(10):  # moving right at 0.06 image-widths/s
        last = b.update([make_frame(0.30 + 0.002 * i, 0.5, t=i / 30)])["Right"]
    last.gesture = "grab"  # the app writes the gesture onto the returned state
    held = b.update([])["Right"]
    assert held.lost_for > 0
    assert held.gesture == "grab"
    assert held.palm_pos[0] > last.palm_pos[0]  # drifts the way it moved
    kept = 1
    while b.update([]):
        kept += 1
        assert kept < 30
    assert 11 <= kept <= 13  # ~0.4 s of updates at the 30 Hz update rate


def test_held_over_hand_rejoins_its_track():
    b = HandStateBuilder(CAL, hold=0.4)
    for i in range(10):
        b.update([make_frame(0.30, 0.5, t=i / 30)])
    b.update([])
    b.update([])
    back = b.update([make_frame(0.30, 0.5, t=12 / 30)])["Right"]
    assert back.lost_for == 0.0
    assert np.allclose(back.velocity, 0, atol=0.05)  # same filters: no fresh-track jump


def test_held_over_drift_is_capped():
    b = HandStateBuilder(CAL, hold=5.0)
    for i in range(10):
        b.update([make_frame(0.30 + 0.01 * i, 0.5, t=i / 30)])
    first = b.update([])["Right"]
    for _ in range(60):
        late = b.update([])["Right"]
    moved = np.linalg.norm(late.palm_pos - first.palm_pos)
    assert moved <= np.linalg.norm(first.velocity) * HandStateBuilder.MAX_DRIFT + 1e-9


# ---- depth clutch -------------------------------------------------------------
def _clip(zs_true, curls, fake_fist_shift=0.0, dt=1 / 30):
    """Frames of a still hand at x=0, y=0.25; when the hand is more than half
    closed its apparent size is wrong by ``fake_fist_shift`` metres of depth
    (the real-world fist artifact)."""
    from tools.make_demo_replay import make_frame

    out = []
    for i, (z, c) in enumerate(zip(zs_true, curls)):
        zf = z + (fake_fist_shift if c > 0.5 else 0.0)
        out.append([make_frame(i * dt, "Right", (0.0, 0.25, zf), c)])
    return out


def _run(frames):
    from handsandbox.app import DEFAULT_CALIBRATION

    b = HandStateBuilder(Calibration(*DEFAULT_CALIBRATION))  # mirror depth
    return [b.update(f)["Right"] for f in frames]


def test_clutch_hides_fist_depth_artifact():
    n = 60
    curls = [0.0] * 20 + list(np.linspace(0, 1, 6)) + [1.0] * (n - 26)
    states = _run(_clip([0.0] * n, curls, fake_fist_shift=-0.08))
    z = np.array([s.palm_pos[2] for s in states])
    assert np.abs(z[19:] - z[19]).max() < 0.015  # was an 8 cm jump
    assert any(s.depth_held for s in states[20:32])


def test_real_depth_motion_with_still_fingers_is_not_held():
    n = 45
    zs = list(np.linspace(-0.2, 0.2, n))  # reach forward 40 cm in 1.5 s, hand open
    states = _run(_clip(zs, [0.0] * n))
    assert not any(s.depth_held for s in states)
    assert states[-1].palm_pos[2] - states[0].palm_pos[2] > 0.3


def test_clutch_offset_fades_back_to_the_measured_depth():
    from handsandbox.config import CLUTCH_OFFSET_FADE

    curls = [0.0] * 20 + list(np.linspace(0, 1, 6))
    n_after = int(4 * CLUTCH_OFFSET_FADE * 30)
    curls += [1.0] * n_after
    n = len(curls)
    states = _run(_clip([0.0] * n, curls, fake_fist_shift=-0.08))
    z = states[-1].palm_pos[2]
    measured = _run(_clip([-0.08] * 30, [1.0] * 30))[-1].palm_pos[2]
    assert abs(z - measured) < 0.01  # after ~4 time constants the offset is gone



def test_hand_rotation_is_a_rotation_and_ignores_finger_curl():
    from handsandbox.hand_state import hand_rotation
    rng = np.random.default_rng(1)
    j = rng.normal(size=(21, 3)) * 0.05
    r = hand_rotation(j)
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(r), 1.0)
    curled = j.copy()
    curled[[6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20]] += 0.03  # fingertips move
    assert np.allclose(hand_rotation(curled), r)
