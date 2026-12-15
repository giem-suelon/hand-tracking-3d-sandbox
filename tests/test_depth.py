import dataclasses

import numpy as np
import pytest

from handsandbox.depth import (
    Calibration,
    CalibrationError,
    load_calibration,
    make_calibration,
    palm_size,
    save_calibration,
    size_to_depth,
)
from handsandbox.types import HandFrame


def _frame(pts: dict[int, tuple[float, float]], size=(100, 200)) -> HandFrame:
    lm = np.zeros((21, 3))
    for i, (x, y) in pts.items():
        lm[i, 0], lm[i, 1] = x, y
    return HandFrame(0.0, "Right", lm, np.zeros((21, 3)), size)


def test_palm_size_uses_larger_span():
    # wrist->middle: dy = 0.1*200 = 20 px ; index->pinky: dx = 0.5*100 = 50 px
    f = _frame({0: (0.0, 0.0), 9: (0.0, 0.1), 5: (0.0, 0.5), 17: (0.5, 0.5)})
    assert palm_size(f) == pytest.approx(50.0)
    # reversed: wrist->middle larger
    g = _frame({0: (0.0, 0.0), 9: (0.0, 0.5), 5: (0.0, 0.5), 17: (0.1, 0.5)})
    assert palm_size(g) == pytest.approx(100.0)


CAL = Calibration(near_size=200.0, far_size=100.0)


def test_size_to_depth_endpoints():
    assert size_to_depth(200.0, CAL) == pytest.approx(-0.3)
    assert size_to_depth(100.0, CAL) == pytest.approx(0.3)


def test_size_to_depth_clamps():
    assert size_to_depth(1000.0, CAL) == pytest.approx(-0.3)
    assert size_to_depth(10.0, CAL) == pytest.approx(0.3)


def test_size_to_depth_monotonic():
    sizes = np.linspace(100, 200, 20)
    zs = [size_to_depth(s, CAL) for s in sizes]
    assert all(a >= b for a, b in zip(zs, zs[1:]))
    # linear in 1/size: midpoint of 1/size maps to z = 0
    mid = 1.0 / (0.5 * (1 / 200 + 1 / 100))
    assert size_to_depth(mid, CAL) == pytest.approx(0.0)


def test_calibration_uses_medians():
    cal = make_calibration([200, 210, 1000], [100, 90, 0])
    assert cal.near_size == 210 and cal.far_size == 90


@pytest.mark.parametrize("near,far", [([100.0], [100.0]), ([80.0], [100.0]), ([120.0], [100.0])])
def test_calibration_rejects_bad_range(near, far):
    with pytest.raises(CalibrationError):
        make_calibration(near, far)


def test_calibration_roundtrip(tmp_path):
    p = str(tmp_path / "cal.json")
    save_calibration(p, CAL)
    assert load_calibration(p) == CAL


def test_load_calibration_missing_returns_none(tmp_path):
    assert load_calibration(str(tmp_path / "nope.json")) is None


def test_load_calibration_invalid_returns_none(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    assert load_calibration(str(p)) is None
    p.write_text('{"near_size": 10, "far_size": 20}')
    assert load_calibration(str(p)) is None


def test_calibration_rejects_nan_and_inf():
    nan, inf = float("nan"), float("inf")
    for near, far in [([nan, 200.0], [100.0]), ([200.0], [nan]), ([inf], [100.0]), ([200.0], [inf])]:
        with pytest.raises(CalibrationError):
            make_calibration(near, far)


def test_calibration_rejects_empty_samples():
    with pytest.raises(CalibrationError):
        make_calibration([], [100.0])
    with pytest.raises(CalibrationError):
        make_calibration([200.0], [])


def test_calibration_dataclass_validates():
    with pytest.raises(CalibrationError):
        Calibration(100.0, 100.0)
    with pytest.raises(CalibrationError):
        Calibration(float("nan"), 100.0)


def test_load_calibration_rejects_non_finite_and_bad_ratio(tmp_path):
    p = tmp_path / "c.json"
    p.write_text('{"near_size": NaN, "far_size": 100}')
    assert load_calibration(str(p)) is None
    p.write_text('{"near_size": 110, "far_size": 100}')  # ratio < 1.3
    assert load_calibration(str(p)) is None


def test_size_to_depth_bad_size_is_midpoint():
    for s in (float("nan"), float("inf"), -5.0, 0.0):
        z = size_to_depth(s, CAL)
        assert np.isfinite(z) and z == pytest.approx(0.0)


def test_save_calibration_creates_parent_dirs(tmp_path):
    p = str(tmp_path / "a" / "b" / "cal.json")
    save_calibration(p, CAL)
    assert load_calibration(p) == CAL


# ---- tilt-proof palm size ---------------------------------------------------
def _seen(world, px_per_m, size=(640, 480), centre=(0.5, 0.5)):
    """A HandFrame of a hand whose metric 3D points are ``world`` (camera
    orientation), seen by a weak-perspective camera at px_per_m."""
    from handsandbox.types import HandFrame

    w, h = size
    img = np.zeros((21, 3))
    img[:, 0] = world[:, 0] * px_per_m / w + centre[0]
    img[:, 1] = world[:, 1] * px_per_m / h + centre[1]
    return HandFrame(0.0, "Right", img, world, size)


def _tilt(world, degrees):
    """Rotate about the camera's x axis: the palm tips away from the camera."""
    a = np.radians(degrees)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return world @ rx.T


def test_palm_size_ignores_tilt():
    from handsandbox.depth import _span_size
    from tools.make_demo_replay import hand_pose

    k = 2000.0  # px per metre
    flat = _seen(hand_pose(0.0, "Right"), k)
    tipped = _seen(_tilt(hand_pose(0.0, "Right"), 45), k)
    assert palm_size(tipped) == pytest.approx(palm_size(flat), rel=1e-6)
    assert _span_size(tipped) < 0.95 * _span_size(flat)  # the old measure was fooled (~11%)


def test_palm_size_ignores_finger_curl_with_wrist_flex():
    from tools.make_demo_replay import hand_pose

    k = 2000.0
    open_hand = _seen(hand_pose(0.0, "Right"), k)
    fist = _seen(_tilt(hand_pose(1.0, "Right"), 30), k)  # closing tips the palm too
    assert palm_size(fist) == pytest.approx(palm_size(open_hand), rel=1e-6)


def test_palm_size_still_tracks_distance():
    from tools.make_demo_replay import hand_pose

    world = hand_pose(0.3, "Right")
    assert palm_size(_seen(world, 3000.0)) == pytest.approx(1.5 * palm_size(_seen(world, 2000.0)))


def test_palm_size_falls_back_when_3d_points_collapse():
    from handsandbox.depth import _span_size
    from tools.make_demo_replay import hand_pose

    f = _seen(hand_pose(0.0, "Right"), 2000.0)
    f = dataclasses.replace(f, world_landmarks=np.zeros((21, 3)))  # degenerate 3D estimate
    assert palm_size(f) == pytest.approx(_span_size(f))
    f = dataclasses.replace(f, world_landmarks=np.full((21, 3), np.nan))
    assert palm_size(f) == pytest.approx(_span_size(f))


def _turn(world, degrees):
    """Rotate about the camera's y axis: the hand turns edge-on."""
    a = np.radians(degrees)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return world @ ry.T


def test_palm_size_corrects_turning_edge_on():
    from tools.make_demo_replay import hand_pose

    k = 2000.0
    flat = _seen(hand_pose(0.0, "Right"), k)
    turned = _seen(_turn(hand_pose(0.0, "Right"), 35), k)  # inside the fully trusted range
    assert palm_size(turned) == pytest.approx(palm_size(flat), rel=1e-6)


def test_palm_size_falls_back_when_almost_fully_edge_on():
    from handsandbox.depth import _span_size
    from tools.make_demo_replay import hand_pose

    edge = _seen(_turn(hand_pose(0.0, "Right"), 75), 2000.0)  # knuckle bar nearly end-on
    assert palm_size(edge) == pytest.approx(_span_size(edge))


def test_palm_size_ignores_mediapipe_shrinking_a_fist():
    """MediaPipe's 3D hand gets smaller in a fist; only its direction is used."""
    from tools.make_demo_replay import hand_pose

    k = 2000.0
    world = hand_pose(1.0, "Right")
    seen = _seen(world, k)
    shrunk = dataclasses.replace(seen, world_landmarks=world * 0.9)
    assert palm_size(shrunk) == pytest.approx(palm_size(seen), rel=1e-9)


def test_palm_size_blends_smoothly_while_turning():
    """No step anywhere between facing the camera and edge-on."""
    from tools.make_demo_replay import hand_pose

    sizes = [palm_size(_seen(_turn(hand_pose(1.0, "Right"), a), 2000.0)) for a in np.arange(0, 80.5, 0.5)]
    steps = np.abs(np.diff(sizes)) / np.median(sizes)
    assert steps.max() < 0.01  # < 1% per half degree
