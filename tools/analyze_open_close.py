"""Measure how opening/closing your hand moves the 3D hand, and why.

Record first (numbers only, no images): hold one hand still in front of the
camera, press Space, open and close it slowly ~8 times, press Space, Esc.

    python tools/record_session.py
    python tools/analyze_open_close.py            # newest recording
    python tools/analyze_open_close.py recordings/<file>.npz [--overview]

Prints how many centimetres the hand moves per axis between open and closed
(separated from slow drift of your arm), which raw measurements cause it, and
saves a chart next to the recording (recordings/ is git-ignored).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from handsandbox.config import CALIBRATION_PATH  # noqa: E402
from handsandbox.depth import (  # noqa: E402
    RIGID_PALM,
    Calibration,
    _span_size,
    load_calibration,
    palm_size,
)
from handsandbox.hand_state import HandStateBuilder  # noqa: E402
from handsandbox.tracking import load_session  # noqa: E402

DEFAULT_CALIBRATION = (220.0, 90.0)  # same as the app's
FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def curl_of(world: np.ndarray) -> float:
    """Mean bend of the four fingers in degrees (0 = straight)."""
    total = 0.0
    for mcp, pip, dip, tip in FINGERS:
        for a, b, c in ((world[0], world[mcp], world[pip]), (world[mcp], world[pip], world[dip]), (world[pip], world[dip], world[tip])):
            u, v = b - a, c - b
            cosang = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
            total += np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    return total / 12.0


def newest_recording() -> str | None:
    files = [f for f in glob.glob(str(ROOT / "recordings" / "*.npz")) if "synthetic" not in os.path.basename(f)]
    return max(files, key=os.path.getmtime) if files else None


def effect(signal: np.ndarray, curl01: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """(change from open to closed, correlation with curl), with a linear
    time trend removed so slow arm drift is not blamed on the fingers."""
    ok = np.isfinite(signal)
    s, c, tt = signal[ok], curl01[ok], t[ok]
    if len(s) < 10 or np.ptp(c) < 1e-6:
        return float("nan"), float("nan")
    X = np.column_stack([np.ones_like(c), c, tt - tt.mean()])
    coef, *_ = np.linalg.lstsq(X, s, rcond=None)
    resid_t = s - coef[2] * (tt - tt.mean())
    r = float(np.corrcoef(resid_t, c)[0, 1]) if np.std(resid_t) > 1e-12 else 0.0
    return float(coef[1]), r


def _unclamped_depth(size: float, cal: Calibration) -> float:
    """size_to_depth without the clamp to the table, in scene metres."""
    from handsandbox.config import TABLE_Z

    inv_near, inv_far = 1.0 / cal.near_size, 1.0 / cal.far_size
    t = (1.0 / size - inv_near) / (inv_far - inv_near)
    return TABLE_Z[0] + t * (TABLE_Z[1] - TABLE_Z[0])


def fitted_calibration(frames) -> Calibration:
    """near/far spanning this clip's hand sizes, so depth is never pinned."""
    sizes = [palm_size(h) for hands in frames for h in hands]
    lo, hi = np.percentile(sizes, [1, 99])
    near = hi * 1.1
    far = min(lo / 1.1, near / 1.35)
    return Calibration(near, far)


def analyze(path: str, first_person: bool = True, fit: bool = False) -> dict:
    frames = load_session(path)
    if fit:
        cal = fitted_calibration(frames)
    else:
        cal = load_calibration(CALIBRATION_PATH) or Calibration(*DEFAULT_CALIBRATION)
    # The hand being tested is the label whose finger bend varies most (the
    # other hand may be resting in view).
    bends: dict[str, list[float]] = {}
    wrist_u: dict[str, list[float]] = {}
    for hands in frames:
        for h in hands:
            bends.setdefault(h.handedness, []).append(curl_of(h.world_landmarks))
            wrist_u.setdefault(h.handedness, []).append(float(h.image_landmarks[0, 0]))
    if not bends:
        raise SystemExit("No hands in this recording.")
    label = max(bends, key=lambda k: float(np.std(bends[k])) if len(bends[k]) > 5 else -1.0)
    builder = HandStateBuilder(cal, first_person)  # fed all hands, like the app
    rows = []
    # Follow the tested hand by position, not by label: MediaPipe can swap
    # Left/Right while a hand rotates (the app matches by position too).
    prev = None
    for hands in frames:
        out = builder.update(hands)
        if not hands:
            continue
        if prev is None:  # start on the hand nearest where this label usually is
            home = float(np.median(wrist_u[label]))
            hand = min(hands, key=lambda h: abs(float(h.image_landmarks[0, 0]) - home))
            if abs(float(hand.image_landmarks[0, 0]) - home) > 0.15:
                continue
        else:
            hand = min(hands, key=lambda h: float(np.linalg.norm(h.image_landmarks[0, :2] - prev)))
            if float(np.linalg.norm(hand.image_landmarks[0, :2] - prev)) > 0.25:
                continue  # tested hand not seen this frame
        prev = hand.image_landmarks[0, :2].copy()
        state = min(
            (st for st in out.values() if st.lost_for == 0),
            key=lambda st: float(np.linalg.norm(st.palm_pos[:2] - builder._raw_palm(hand)[:2])),
            default=None,
        )
        w, h = hand.image_size
        img = hand.image_landmarks[:, :2] * np.array([w, h])
        wld = hand.world_landmarks[list(RIGID_PALM), :2]
        wld = wld - wld.mean(axis=0)
        size = palm_size(hand)
        rows.append(
            dict(
                t=hand.timestamp,
                curl=curl_of(hand.world_landmarks),
                x=state.palm_pos[0] if state is not None else np.nan,
                y=state.palm_pos[1] if state is not None else np.nan,
                z=state.palm_pos[2] if state is not None else np.nan,
                z_free=_unclamped_depth(size, cal),
                size=size,
                span=_span_size(hand),
                world_rms=float(np.sqrt(np.mean(np.sum(wld * wld, axis=1)))) * 100.0,  # cm
                centre_u=img[list(RIGID_PALM), 0].mean(),
                centre_v=img[list(RIGID_PALM), 1].mean(),
                wrist_u=img[0, 0],
                wrist_v=img[0, 1],
            )
        )
    if len(rows) < 20:
        raise SystemExit(f"Only {len(rows)} frames with the {label} hand: record a longer clip.")
    data = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}
    data["t"] -= data["t"][0]
    lo, hi = np.percentile(data["curl"], [5, 95])
    data["curl01"] = np.clip((data["curl"] - lo) / max(hi - lo, 1e-6), 0, 1)
    data["curl_range"] = (lo, hi)
    data["calibration"] = cal
    data["label"] = label
    data["others"] = sorted(k for k in bends if k != label)
    return data


def report(d: dict) -> list[str]:
    c, t = d["curl01"], d["t"]
    lo, hi = d["curl_range"]
    from handsandbox.config import TABLE_Z

    lines = [
        f"Tested hand: {d['label']}" + (f" (also in view, ignored: {', '.join(d['others'])})" if d["others"] else ""),
        f"{len(t)} frames over {t[-1]:.1f} s; finger bend {lo:.0f} deg (open) -> {hi:.0f} deg (closed)",
    ]
    z = d["z"][np.isfinite(d["z"])]
    pinned = float(np.mean((z <= TABLE_Z[0] + 1e-3) | (z >= TABLE_Z[1] - 1e-3))) if len(z) else 0.0
    if pinned > 0.2:
        cal = d["calibration"]
        lines.append(
            f"WARNING: depth was pinned at the table edge in {pinned:.0%} of frames (palm "
            f"{np.nanmedian(d['size']):.0f} px vs calibrated near {cal.near_size:.0f} / far {cal.far_size:.0f} px). "
            "Recalibrate (C in the app) or record at your usual distance."
        )
    lines += ["", "How far the 3D hand moves from open to closed (arm drift removed):"]
    for axis, name in (("x", "sideways   "), ("y", "up/down    "), ("z", "fwd/back   ")):
        cm, r = effect(d[axis], c, t)
        lines.append(f"  {name} {cm * 100:+6.1f} cm   (correlation with closing {r:+.2f})")
    cm, r = effect(d["z_free"], c, t)
    lines.append(f"  fwd/back if not pinned at the edge {cm * 100:+6.1f} cm   (correlation {r:+.2f})")
    lines += ["", "Raw causes (open -> closed):"]
    for key, label, unit in (
        ("size", "hand size used for depth      ", "px"),
        ("span", "old on-screen span measure     ", "px"),
        ("world_rms", "MediaPipe 3D palm spread      ", "cm"),
        ("centre_u", "knuckle centre, sideways      ", "px"),
        ("centre_v", "knuckle centre, up/down       ", "px"),
        ("wrist_u", "wrist point, sideways         ", "px"),
        ("wrist_v", "wrist point, up/down          ", "px"),
    ):
        ch, r = effect(d[key], c, t)
        base = float(np.nanmedian(d[key])) if key in ("size", "span", "world_rms") else None
        pct = f" ({100 * ch / base:+.1f}%)" if base else ""
        lines.append(f"  {label} {ch:+7.2f} {unit}{pct}   r={r:+.2f}")
    return lines


def plot(d: dict, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = d["t"]
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(t, d["curl"], color="black")
    axes[0].set_ylabel("finger bend (deg)")
    axes[0].set_title("Open/close test: what moves with the fingers")
    for k, col in (("x", "tab:blue"), ("y", "tab:green"), ("z", "tab:red")):
        axes[1].plot(t, (d[k] - np.nanmedian(d[k])) * 100, label=k, color=col)
    axes[1].set_ylabel("3D hand pos (cm,\nminus median)")
    axes[1].legend(loc="upper right", ncol=3)
    for k, col, lbl in (("size", "tab:red", "depth size (new)"), ("span", "tab:gray", "old span")):
        axes[2].plot(t, d[k] / np.nanmedian(d[k]) * 100 - 100, label=lbl, color=col)
    axes[2].plot(t, d["world_rms"] / np.nanmedian(d["world_rms"]) * 100 - 100, label="MediaPipe 3D palm", color="tab:purple")
    axes[2].set_ylabel("palm size\n(% vs median)")
    axes[2].legend(loc="upper right", ncol=3)
    for k, col, lbl in (("centre_v", "tab:green", "knuckle centre up/down"), ("wrist_v", "olive", "wrist up/down"),
                        ("centre_u", "tab:blue", "knuckle centre sideways"), ("wrist_u", "teal", "wrist sideways")):
        axes[3].plot(t, d[k] - np.nanmedian(d[k]), label=lbl, color=col)
    axes[3].set_ylabel("on-screen px\n(minus median)")
    axes[3].set_xlabel("seconds")
    axes[3].legend(loc="upper right", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", nargs="?", help="session .npz (default: newest in recordings/)")
    ap.add_argument("--overview", action="store_true", help="analyse with overview (mirror) depth")
    ap.add_argument("--fit-calibration", action="store_true",
                    help="use a calibration fitted to this clip (depth never pinned), for comparisons")
    ap.add_argument("--from", dest="t0", type=float, default=None, help="only seconds >= this")
    ap.add_argument("--to", dest="t1", type=float, default=None, help="only seconds < this")
    args = ap.parse_args()
    path = args.path or newest_recording()
    if path is None:
        raise SystemExit("No recording found. Run:  python tools/record_session.py")
    d = analyze(path, first_person=not args.overview, fit=args.fit_calibration)
    if args.t0 is not None or args.t1 is not None:
        m = (d["t"] >= (args.t0 or 0.0)) & (d["t"] < (args.t1 if args.t1 is not None else np.inf))
        for k, v in list(d.items()):
            if isinstance(v, np.ndarray) and v.shape == m.shape:
                d[k] = v[m]
        if m.sum() < 20:
            raise SystemExit("Fewer than 20 frames in that time range.")
    lines = [f"Recording: {os.path.basename(path)}"] + report(d)
    out = os.path.splitext(path)[0] + "_open_close.png"
    plot(d, out)
    lines += ["", f"Chart saved: {out}"]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
