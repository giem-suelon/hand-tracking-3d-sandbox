"""The core pipeline must stay engine-free (no ursina / panda3d imports)."""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CORE_MODULES = (
    "handsandbox.filters",
    "handsandbox.tracking",
    "handsandbox.depth",
    "handsandbox.hand_state",
    "handsandbox.gestures",
    "handsandbox.gestures.features",
    "handsandbox.gestures.rules",
    "handsandbox.gestures.dataset",
    "handsandbox.gestures.classifier",
    "handsandbox.interaction",
    "handsandbox.preview",
)

_SCRIPT = """
import importlib, sys
for name in {modules!r}:
    importlib.import_module(name)
bad = sorted(m for m in sys.modules if m.split('.')[0] in ('ursina', 'panda3d'))
print('ENGINE:' + ','.join(bad))
"""


def test_core_does_not_import_engine():
    # A fresh interpreter, so modules imported by other tests can't pollute sys.modules.
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    r = subprocess.run(
        [sys.executable, "-c", _SCRIPT.format(modules=CORE_MODULES)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("ENGINE:")][-1]
    assert line == "ENGINE:", f"core modules pulled in engine modules: {line[7:]}"
