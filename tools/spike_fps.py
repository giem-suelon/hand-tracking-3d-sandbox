"""FPS spike: HandTracker + empty Ursina window; shows detection FPS and render FPS."""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ursina import Entity, Text, Ursina, color  # noqa: E402

from handsandbox.tracking import HandTracker
from handsandbox.types import CameraUnavailable  # noqa: E402


def main() -> None:
    tracker = HandTracker()
    try:
        tracker.start()
    except CameraUnavailable as e:
        print(f"Camera unavailable: {e}")
        return
    try:
        _run(tracker)
    finally:
        tracker.stop()


def _run(tracker: HandTracker) -> None:
    app = Ursina(borderless=False)
    label = Text(text="", position=(-0.85, 0.45), origin=(-0.5, 0), color=color.white)
    state = {"frames": 0, "t0": time.monotonic(), "render": 0.0}

    def update() -> None:
        state["frames"] += 1
        now = time.monotonic()
        if now - state["t0"] >= 0.5:
            state["render"] = state["frames"] / (now - state["t0"])
            state["frames"], state["t0"] = 0, now
        label.text = (
            f"detection FPS: {tracker.fps:.1f}\n"
            f"render FPS: {state['render']:.1f}\n"
            f"hands: {len(tracker.latest())}"
        )

    ticker = Entity()
    ticker.update = update  # Ursina calls update() on every entity each frame
    app.run()


if __name__ == "__main__":
    main()
