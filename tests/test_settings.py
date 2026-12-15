"""Settings model: stepping, limits, saving and loading."""

import json

import pytest

from handsandbox import config
from handsandbox.settings import DEFAULTS, ITEMS, SettingsMenu


@pytest.fixture(autouse=True)
def _restore():
    saved = {k: getattr(config, k) for k in DEFAULTS}
    yield
    for k, v in saved.items():
        setattr(config, k, v)


def _item(key):
    return next(i for i in ITEMS if i.key == key)


def test_adjust_steps_and_clamps(tmp_path):
    m = SettingsMenu(str(tmp_path / "s.json"))
    snap = _item("STACK_SNAP")
    config.STACK_SNAP = 0.005
    assert m.adjust(snap, -1) and config.STACK_SNAP == 0.0
    assert not m.adjust(snap, -1)  # already at the bottom
    assert m.text(snap, {}) == "off"
    for _ in range(50):
        m.adjust(snap, 1)
    assert config.STACK_SNAP == snap.hi


def test_values_survive_a_restart(tmp_path):
    path = str(tmp_path / "s.json")
    m = SettingsMenu(path)
    m.adjust(_item("THROW_GAIN"), 1)
    want = config.THROW_GAIN
    config.THROW_GAIN = DEFAULTS["THROW_GAIN"]
    SettingsMenu(path).load()
    assert config.THROW_GAIN == pytest.approx(want)


def test_bad_or_out_of_range_file_is_safe(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("not json")
    SettingsMenu(str(path)).load()  # no crash
    path.write_text(json.dumps({"THROW_GAIN": 99, "REACH_XY": "far"}))
    SettingsMenu(str(path)).load()
    assert config.THROW_GAIN == _item("THROW_GAIN").hi
    assert config.REACH_XY == DEFAULTS["REACH_XY"]


def test_navigation_wraps():
    m = SettingsMenu()
    m.move(-1)
    assert m.selected.key == "quit"
    m.move(1)
    assert m.selected.key == ITEMS[0].key


def test_every_number_default_is_inside_its_range():
    for i in ITEMS:
        if i.kind == "number":
            assert i.lo <= DEFAULTS[i.key] <= i.hi, i.key
