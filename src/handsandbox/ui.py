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
SELECT = color.rgb32(236, 228, 212)  # selected menu row
BUTTON = color.rgb32(214, 204, 188)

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
        top = 0.5
        # Left-aligned parts hang off an anchor that follows the window's
        # left edge (the window can be resized or maximised).
        self.left_anchor = Entity(parent=camera.ui, x=-ar / 2)
        self._aspect = ar
        left = 0.0
        la = self.left_anchor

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
        self.stats_card = _card(0.27, 0.15, (left + 0.025 + 0.135, top - 0.025 - 0.075), parent=la)
        self.stats_text = _text("", (left + 0.045, top - 0.045), parent=la, scale=0.8, col=INK)
        self.stats_text.font = "VeraMono.ttf"
        self.stats_on = False
        self._set_stats_visible(False)

        # Key hints, bottom left: keycap + label pairs on a dark strip.
        self.hints: list[Entity] = []
        x0 = x = left + 0.03
        y = -0.5 + 0.045
        for key, label in (("Esc", "settings"), ("R", "reset"), ("C", "calibrate"), ("V", "camera"),
                           ("F", "view"), ("Tab", "stats"), ("H", "hints")):
            k = _text(key, (0, y), parent=la, scale=0.75, origin=(0, 0), z=-0.02)
            kw = max(0.03, k.width + 0.016)
            k.x = x + kw / 2
            cap = _card(kw, 0.032, (x + kw / 2, y), parent=la, radius=0.006, z=-0.01)
            edge = _card(kw, 0.006, (x + kw / 2, y - 0.016), parent=la, col=RULE, radius=0.002, z=-0.005)
            lab = _text(label, (x + kw + 0.008, y), parent=la, scale=0.75, col=PAPER, origin=(-0.5, 0), z=-0.02)
            self.hints += [cap, edge, k, lab]
            x += kw + 0.008 + lab.width + 0.006
        strip_w = x - x0 + 0.004
        self.hints.insert(0, _card(strip_w, 0.052, (x0 - 0.013 + strip_w / 2, y - 0.002), parent=la,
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

        self.menu = MenuPanel()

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
        self.set_stats_visible(not self.stats_on)

    def set_stats_visible(self, on: bool) -> None:
        if on != self.stats_on:
            self.stats_on = on
            self._set_stats_visible(on)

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
        if abs(window.aspect_ratio - self._aspect) > 1e-3:
            self._aspect = window.aspect_ratio
            self.left_anchor.x = -self._aspect / 2
            self.dim.scale_x = self._aspect * 1.02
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


# ---------------------------------------------------------------------------
# Settings menu (Esc): a paper panel listing every adjustable setting.
# ---------------------------------------------------------------------------
ROW_H = 0.042
PANEL_W = 0.68


class MenuPanel:
    """Draws a settings.SettingsMenu. Mouse: click a row (or its < > buttons);
    keyboard routing lives in app.py."""

    def __init__(self) -> None:
        self.root = Entity(parent=camera.ui, z=-0.1)
        self._built = False
        self._on_change = None
        self.enabled = False
        self.root.enabled = False

    def _build(self, menu) -> None:
        items = menu.items
        gaps = sum(1 for i in range(1, len(items)) if items[i].kind != items[i - 1].kind
                   and not (items[i].kind == "action" and items[i - 1].kind == "action"))
        body_h = len(items) * ROW_H + gaps * 0.014
        h = 0.1 + body_h + 0.125
        self.top = h / 2
        r = self.root
        Entity(parent=r, model="quad", scale=(4, 2), color=DIM, z=0.05)  # dim the paused scene
        _card(PANEL_W, h, (0, 0), parent=r, z=0.02)
        x0 = -PANEL_W / 2 + 0.035
        _text("SETTINGS", (x0, self.top - 0.03), parent=r, scale=0.75, col=MUTED)
        _text("Paused", (PANEL_W / 2 - 0.035, self.top - 0.03), parent=r, scale=0.75, col=MUTED,
              origin=(0.5, 0.5))
        _card(PANEL_W - 0.07, 0.003, (0, self.top - 0.085), parent=r, col=RULE, radius=0.001, z=0.01)

        self.rows = []
        y = self.top - 0.1 - ROW_H / 2
        for i, item in enumerate(items):
            if i and item.kind != items[i - 1].kind and not (item.kind == items[i - 1].kind == "action"):
                y -= 0.014
            row = Entity(parent=r, model="quad", collider="box", scale=(PANEL_W - 0.04, ROW_H - 0.004),
                         position=(0, y, 0.01), color=color.clear)
            row.on_click = (lambda i=i: self._click(i, 1))
            bar = _card(0.008, ROW_H - 0.012, (-PANEL_W / 2 + 0.02, y), parent=r, col=ACCENT,
                        radius=0.002, z=0.0)
            label = _text(item.label, (x0, y), parent=r, scale=0.9, origin=(-0.5, 0), z=-0.01)
            xr = PANEL_W / 2 - 0.035
            value = _text("", (xr, y), parent=r, scale=0.9, origin=(0.5, 0), z=-0.01)
            parts = {"row": row, "bar": bar, "label": label, "value": value}
            if item.kind == "number":
                for sign, bx in ((-1, xr - 0.155), (1, xr - 0.014)):
                    b = _card(0.03, 0.03, (bx, y), parent=r, col=BUTTON, radius=0.006, z=-0.005)
                    b.collider = "box"
                    b.on_click = (lambda i=i, sign=sign: self._click(i, sign))
                    _text("-" if sign < 0 else "+", (bx, y + 0.001), parent=r, scale=0.9, origin=(0, 0), z=-0.02)
                value.x = xr - 0.035
                value.origin = (0.5, 0)
            elif item.kind == "toggle":
                pill = _card(0.06, 0.028, (xr - 0.03, y), parent=r, col=RULE, radius=0.014, z=-0.005)
                knob = _card(0.022, 0.022, (xr - 0.045, y), parent=r, col=PAPER, radius=0.011, z=-0.01)
                value.enabled = False
                parts.update(pill=pill, knob=knob)
            if item.key == "quit":
                label.color = WARN
            self.rows.append(parts)
            y -= ROW_H

        self.hint = _text("", (x0, y - 0.005), parent=r, scale=0.75, col=MUTED)
        _card(PANEL_W - 0.07, 0.003, (0, y - 0.06), parent=r, col=RULE, radius=0.001, z=0.01)
        _text("Up/Down  choose      Left/Right  change      Enter  select      Esc  close      "
              "or click", (0, y - 0.085), parent=r, scale=0.7, col=MUTED, origin=(0, 0))
        self._built = True

    def _click(self, i: int, direction: int) -> None:
        if self._on_change is not None:
            self._on_change(i, direction)

    def show(self, menu, state: dict, on_change) -> None:
        self._on_change = on_change
        if not menu.open:
            if self.enabled:
                self.enabled = self.root.enabled = False
            return
        if not self._built:
            self._build(menu)
        self.enabled = self.root.enabled = True
        for i, (item, parts) in enumerate(zip(menu.items, self.rows)):
            sel = i == menu.index
            parts["row"].color = SELECT if sel else color.clear
            parts["bar"].enabled = sel
            if item.kind == "toggle":
                on = bool(menu.value(item, state))
                parts["pill"].color = GOOD if on else MUTED
                parts["knob"].x = PANEL_W / 2 - 0.035 - (0.015 if on else 0.045)
            elif item.kind == "number":
                t = menu.text(item, state)
                if parts["value"].text != t:
                    parts["value"].text = t
        hint = "\n".join(textwrap.wrap(menu.selected.hint, 64))
        if self.hint.text != hint:
            self.hint.text = hint
