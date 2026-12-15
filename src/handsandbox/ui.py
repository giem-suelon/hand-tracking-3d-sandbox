"""2D overlay: stack score, stats, key hints, toasts and the calibration card.

Style: flat printed labels on a toy table. Paper cards, dark ink text, one
accent colour from the blocks; no gradients, glows or glass. Patterns:
- show only what matters now (minimal-HUD games, "contextual fade"): debug
  stats stay hidden until Tab, key hints fade after a few seconds;
- calibration as a target to fill with visible progress (Leap Motion's
  calibration) and clear per-state feedback (Meta / Ultraleap hand-tracking
  guidelines).

Requires a running ``Ursina()`` app. Rendering only; app.py decides what to show.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass

from ursina import Entity, Quad, Text, camera, color, window

PAPER = color.rgb32(246, 241, 230)
INK = color.rgb32(40, 36, 32)
MUTED = color.rgb32(128, 118, 106)
RULE = color.rgb32(222, 214, 200)
ACCENT = color.rgb32(232, 128, 48)  # the orange block
WARN = color.rgb32(196, 64, 52)
GOOD = color.rgb32(70, 150, 84)
DIM = color.rgba(0.05, 0.05, 0.06, 0.45)

HINT_SECONDS = 8.0  # key hints stay this long, then fade
HINT_FADE = 1.0


@dataclass
class CalibrationCard:
    step: int  # 1-based
    total: int
    title: str
    detail: str
    progress: float  # 0..1 for the current step
    status: str
    tone: str = "ink"  # "ink" | "muted" | "warn" | "good"


def _tone(t: str):
    return {"ink": INK, "muted": MUTED, "warn": WARN, "good": GOOD}.get(t, INK)


def _card(w: float, h: float, pos, parent=None, col=PAPER, radius=0.012, z=0.0) -> Entity:
    """A flat rounded rectangle on the UI layer, w x h in UI units."""
    return Entity(
        parent=parent or camera.ui,
        model=Quad(radius=radius / max(min(w, h), 1e-6), aspect=w / h),
        scale=(w, h),
        position=(pos[0], pos[1], z),
        color=col,
    )


def _text(t: str, pos, parent=None, scale=1.0, col=INK, origin=(-0.5, 0.5), z=-0.01) -> Text:
    return Text(
        parent=parent or camera.ui,
        text=t,
        position=(pos[0], pos[1], z),
        origin=origin,
        scale=scale,
        color=col,
    )


class Overlay:
    def __init__(self) -> None:
        ar = window.aspect_ratio
        left, top = -ar / 2, 0.5

        # Stack score plaque, top centre.
        self.stack_card = _card(0.25, 0.105, (0, top - 0.07))
        _card(0.25, 0.004, (0, top - 0.07 - 0.0525 + 0.002), col=RULE, radius=0.001, z=-0.005)
        self.stack_label = _text("STACK", (-0.105, top - 0.033), scale=0.75, col=MUTED)
        self.stack_value = _text("0", (-0.105, top - 0.052), scale=2.6, origin=(-0.5, 0.5))
        self.best_label = _text("BEST", (0.105, top - 0.033), scale=0.75, col=MUTED, origin=(0.5, 0.5))
        self.best_value = _text("0", (0.105, top - 0.063), scale=1.4, col=INK, origin=(0.5, 0.5))
        self.new_best = _text("new best", (0.105, top - 0.098), scale=0.65, col=ACCENT, origin=(0.5, 0.5))
        self.new_best.enabled = False
        self._stack = 0
        self._best = 0
        self._punch = 0.0
        self._new_best_left = 0.0

        # Stats (Tab), top left. Hidden by default.
        self.stats_card = _card(0.27, 0.15, (left + 0.025 + 0.135, top - 0.025 - 0.075))
        self.stats_text = _text("", (left + 0.045, top - 0.045), scale=0.8, col=INK)
        self.stats_text.font = "VeraMono.ttf"
        self.stats_on = False
        self._set_stats_visible(False)

        # Key hints, bottom left: keycap + label pairs on a dark strip.
        self.hints: list[Entity] = []
        x0 = x = left + 0.03
        y = -0.5 + 0.045
        for key, label in (("R", "reset"), ("C", "calibrate"), ("V", "camera"), ("F", "view"),
                           ("Tab", "stats"), ("H", "hints"), ("Esc", "quit")):
            k = _text(key, (0, y), scale=0.75, origin=(0, 0), z=-0.02)
            kw = max(0.03, k.width + 0.016)
            k.x = x + kw / 2
            cap = _card(kw, 0.032, (x + kw / 2, y), radius=0.006, z=-0.01)
            edge = _card(kw, 0.006, (x + kw / 2, y - 0.016), col=RULE, radius=0.002, z=-0.005)
            lab = _text(label, (x + kw + 0.008, y), scale=0.75, col=PAPER, origin=(-0.5, 0), z=-0.02)
            self.hints += [cap, edge, k, lab]
            x += kw + 0.008 + lab.width + 0.006
        strip_w = x - x0 + 0.004
        self.hints.insert(0, _card(strip_w, 0.052, (x0 - 0.013 + strip_w / 2, y - 0.002),
                                   col=color.rgba(0.08, 0.07, 0.06, 0.55), radius=0.01))
        self._hint_left = HINT_SECONDS

        # Toast, bottom centre.
        self.toast_card = _card(0.5, 0.05, (0, -0.5 + 0.12), radius=0.025)
        self.toast_text = _text("", (0, -0.5 + 0.12), scale=0.9, origin=(0, 0))
        self._toast_shown: str | None = "-"
        self.toast(None)

        # Calibration card, centre, over a dimmed scene.
        self.dim = Entity(parent=camera.ui, model="quad", scale=(ar * 1.02, 1.02), color=DIM, z=0.05)
        self.cal_card = _card(0.66, 0.3, (0, 0.02), z=0.02)
        self.cal_step = _text("", (-0.3, 0.14), scale=0.75, col=MUTED, z=0.01)
        self.cal_dots = [_card(0.014, 0.014, (0.27 - 0.022 * i, 0.135), col=RULE, radius=0.007, z=0.01)
                         for i in range(2)]
        self.cal_title = _text("", (-0.3, 0.105), scale=1.6, z=0.01)
        self.cal_detail = _text("", (-0.3, 0.045), scale=0.9, col=MUTED, z=0.01)
        self.cal_track = _card(0.6, 0.014, (0, -0.045), col=RULE, radius=0.007, z=0.01)
        self.cal_fill = _card(0.6, 0.014, (0, -0.045), col=ACCENT, radius=0.007, z=0.005)
        self.cal_status = _text("", (-0.3, -0.07), scale=0.85, z=0.01)
        self._cal_parts = [self.dim, self.cal_card, self.cal_step, *self.cal_dots, self.cal_title,
                           self.cal_detail, self.cal_track, self.cal_fill, self.cal_status]
        self.calibration(None)

    # ---- stack ----------------------------------------------------------
    def set_stack(self, stack: int, best: int) -> None:
        if stack > self._stack:
            self._punch = 1.0
        if best > self._best and best > 1:
            self._new_best_left = 2.5
        if stack != self._stack:
            self.stack_value.text = str(stack)
        if best != self._best:
            self.best_value.text = str(best)
        self._stack, self._best = stack, best

    # ---- stats ----------------------------------------------------------
    def _set_stats_visible(self, on: bool) -> None:
        self.stats_card.enabled = on
        self.stats_text.enabled = on

    def toggle_stats(self) -> None:
        self.stats_on = not self.stats_on
        self._set_stats_visible(self.stats_on)

    def set_stats(self, fps: float, detection_fps: float, latency_ms: float, predictor: str) -> None:
        latency = f"{latency_ms:4.0f} ms" if latency_ms > 0 else "   -"
        text = (f"render    {fps:5.1f} fps\ndetection {detection_fps:5.1f} fps\n"
                f"latency   {latency}\ngestures  {predictor}")
        if self.stats_text.text != text:
            self.stats_text.text = text

    # ---- hints ----------------------------------------------------------
    def show_hints(self, seconds: float = HINT_SECONDS) -> None:
        self._hint_left = seconds

    # ---- toast ----------------------------------------------------------
    def toast(self, text: str | None, warn: bool = False) -> None:
        shown = f"{warn}:{text}"
        if shown == self._toast_shown:
            return
        self._toast_shown = shown
        on = bool(text)
        self.toast_card.enabled = self.toast_text.enabled = on
        if not on:
            return
        lines = text.split("\n")
        width = max(0.3, 0.0125 * max(len(line) for line in lines) + 0.06)
        self.toast_card.model = Quad(radius=0.025 / min(width, 0.05 * len(lines)), aspect=width / (0.05 * len(lines)))
        self.toast_card.scale = (width, 0.05 * len(lines))
        self.toast_card.color = WARN if warn else PAPER
        self.toast_text.color = PAPER if warn else INK
        self.toast_text.text = text

    # ---- calibration ------------------------------------------------------
    def calibration(self, card: CalibrationCard | None) -> None:
        on = card is not None
        for e in self._cal_parts:
            e.enabled = on
        if not on:
            return
        self.cal_step.text = f"CALIBRATION  ·  STEP {card.step} OF {card.total}"
        for i, dot in enumerate(reversed(self.cal_dots)):
            dot.color = ACCENT if i < card.step else RULE
        self.cal_title.text = card.title
        self.cal_detail.text = "\n".join(textwrap.wrap(card.detail, 54))
        k = max(0.0, min(1.0, card.progress))
        self.cal_fill.enabled = k > 0.02
        self.cal_fill.scale_x = 0.6 * k
        self.cal_fill.x = -0.3 + 0.3 * k
        self.cal_fill.color = GOOD if card.tone == "good" else ACCENT
        self.cal_status.text = card.status
        self.cal_status.color = _tone(card.tone)

    # ---- per frame --------------------------------------------------------
    def update(self, dt: float) -> None:
        # Stack number "punch" when it grows.
        if self._punch > 0:
            self._punch = max(0.0, self._punch - dt / 0.25)
            self.stack_value.scale = 2.6 * (1 + 0.35 * self._punch)
        if self._new_best_left > 0:
            self._new_best_left -= dt
            self.new_best.enabled = self._new_best_left > 0
        # Hints fade out.
        if self._hint_left > -HINT_FADE:
            self._hint_left -= dt
            a = 1.0 if self._hint_left > 0 else max(0.0, 1 + self._hint_left / HINT_FADE)
            for e in self.hints:
                e.enabled = a > 0
                e.alpha = a * (0.55 if e is self.hints[0] else 1.0)
