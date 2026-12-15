"""Settings menu model: what can be adjusted, current values, and saving.

Engine-free (no ursina/panda3d) so it is unit-testable; ui.py draws it and
app.py routes keys and clicks to it. Tunable numbers live in
``handsandbox.config`` and are read from there at use time, so changing a
value here takes effect immediately. Values are saved to settings.json
(gitignored) and restored at the next launch.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable

from handsandbox import config


@dataclass
class Item:
    key: str
    label: str
    hint: str  # one line shown under the menu when the item is selected
    kind: str  # "number" | "toggle" | "action"
    lo: float = 0.0
    hi: float = 1.0
    step: float = 0.1
    fmt: Callable[[float], str] = field(default=lambda v: f"{v:.1f}")


ITEMS: list[Item] = [
    Item("THROW_GAIN", "Throw strength", "How hard objects fly when you open your hand mid-swing.",
         "number", 0.5, 2.0, 0.1, lambda v: f"{v:.1f}x"),
    Item("PLACE_SPEED", "Gentle place below",
         "Let go slower than this and a block is set down instead of thrown.",
         "number", 0.2, 1.2, 0.1, lambda v: f"{v:.1f} m/s"),
    Item("STACK_SNAP", "Stack assist",
         "How close to centre a block must be to snap square onto the one below. 0 = off.",
         "number", 0.0, 0.06, 0.005, lambda v: "off" if v < 1e-6 else f"{v * 100:.1f} cm"),
    Item("REACH_XY", "Grab reach", "How far from your palm an object can be grabbed.",
         "number", 0.04, 0.15, 0.01, lambda v: f"{v * 100:.0f} cm"),
    Item("HOLD_LEVEL", "Hold blocks level",
         "On: blocks stay flat while held (easier stacking). Off: they turn with your hand.", "toggle"),
    Item("show_camera", "Camera preview", "Your camera image with the detected hand skeleton.", "toggle"),
    Item("first_person", "First-person view", "Off: look at the table from across it (mirror-like).", "toggle"),
    Item("show_stats", "Performance stats", "Frame rate, detection rate and latency, top left.", "toggle"),
    Item("recalibrate", "Recalibrate depth", "Run the near / far hand calibration again.", "action"),
    Item("reset", "Reset blocks", "Put every object back where it started.", "action"),
    Item("resume", "Resume", "Close this menu (Esc does the same).", "action"),
    Item("quit", "Quit", "Close the sandbox.", "action"),
]
NUMBER_KEYS = [i.key for i in ITEMS if i.kind == "number"]
# Saved between launches: the numbers and the toggles that live in config.
SAVED_KEYS = NUMBER_KEYS + [i.key for i in ITEMS if i.kind == "toggle" and hasattr(config, i.key)]
DEFAULTS = {k: getattr(config, k) for k in SAVED_KEYS}


class SettingsMenu:
    """Selection, values and persistence. Toggles read/write ``state``
    (a dict-like owned by the app: show_camera, first_person, show_stats)."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path
        self.items = ITEMS
        self.open = False
        self.index = 0

    # ---- values -----------------------------------------------------------
    def value(self, item: Item, state: dict) -> float | bool | None:
        if item.kind == "number":
            return float(getattr(config, item.key))
        if item.kind == "toggle":
            if hasattr(config, item.key):
                return bool(getattr(config, item.key))
            return bool(state.get(item.key))
        return None

    def toggle_config(self, item: Item) -> None:
        setattr(config, item.key, not bool(getattr(config, item.key)))
        self.save()

    def text(self, item: Item, state: dict) -> str:
        v = self.value(item, state)
        if item.kind == "number":
            return item.fmt(v)
        if item.kind == "toggle":
            return "on" if v else "off"
        return ""

    def adjust(self, item: Item, direction: int) -> bool:
        """Step a number by +/-1 step within its range; True if it changed."""
        if item.kind != "number":
            return False
        old = float(getattr(config, item.key))
        new = round(min(item.hi, max(item.lo, old + direction * item.step)), 4)
        if abs(new - old) < 1e-9:
            return False
        setattr(config, item.key, new)
        self.save()
        return True

    def reset_numbers(self) -> None:
        for k, v in DEFAULTS.items():
            setattr(config, k, v)
        self.save()

    # ---- navigation ---------------------------------------------------------
    @property
    def selected(self) -> Item:
        return self.items[self.index]

    def move(self, delta: int) -> None:
        self.index = (self.index + delta) % len(self.items)

    # ---- persistence --------------------------------------------------------
    def save(self) -> None:
        if not self.path:
            return
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({k: getattr(config, k) for k in SAVED_KEYS}, f, indent=2)
        except OSError:
            pass  # settings still apply for this session

    def load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        for item in self.items:
            v = data.get(item.key)
            if item.kind == "number" and isinstance(v, (int, float)) and not isinstance(v, bool):
                setattr(config, item.key, float(min(item.hi, max(item.lo, v))))
            elif item.key in SAVED_KEYS and item.kind == "toggle" and isinstance(v, bool):
                setattr(config, item.key, v)
