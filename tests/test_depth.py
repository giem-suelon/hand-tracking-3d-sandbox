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
    pass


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
