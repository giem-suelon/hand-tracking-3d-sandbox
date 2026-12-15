"""Re-check everything. Run anytime something seems broken, and before pushing.

    python tools/check_all.py

Prints one PASS/FAIL line per check and exits non-zero if any check fails.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(name: str, cmd: list[str], timeout: int = 600) -> bool:
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        ok = r.returncode == 0
        tail = (r.stdout + r.stderr).strip().splitlines()[-15:]
    except subprocess.TimeoutExpired:
        ok, tail = False, [f"timed out after {timeout}s"]
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    for line in tail if ok else []:
        if line.startswith("smoke:"):
            print(f"      {line}")
    if not ok:
        for line in tail:
            print(f"      {line}")
    return ok


def smoke_cmd(recording: Path) -> list[str]:
    # --rules / --default-calibration: the result must not depend on the
    # user's local calibration.json or models/gestures.joblib.
    return [PY, "-m", "handsandbox", "--replay", str(recording), "--smoke", "5",
            "--rules", "--default-calibration"]


def main() -> int:
    results = [
        run("unit tests", [PY, "-m", "pytest", "-q"]),
        run("secret scan (all tracked files)", [PY, "tools/check_secrets.py", "--all"]),
    ]
    # The scripted demo (reach, grab, carry, release) is regenerated every
    # run, so it always matches the current depth measure and never depends
    # on the user's own recordings.
    demo = ROOT / "recordings" / "demo_synthetic.npz"
    made = run("make scripted demo replay", [PY, "tools/make_demo_replay.py", "--out", str(demo)])
    results.append(made)
    if made:
        results.append(run("replay smoke test", smoke_cmd(demo), timeout=120))
    failed = results.count(False)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
