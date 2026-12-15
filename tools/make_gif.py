"""Turn a screen recording of the app into a README GIF.

Crops to the game area (pass --crop to leave out the desktop, the recorder and
the camera preview), speeds it up and quantises it to a small palette.

    python tools/make_gif.py CLIP.mp4 docs/media/demo.gif --start 8 --end 30 \
        --speed 2 --crop 390,70,1500,860 --width 640
"""

from __future__ import annotations

import argparse

import cv2
from PIL import Image


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("video")
    p.add_argument("out")
    p.add_argument("--start", type=float, default=0.0, help="seconds")
    p.add_argument("--end", type=float, default=10.0, help="seconds")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--fps", type=float, default=15.0, help="GIF frame rate")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--crop", default=None, help="x0,y0,x1,y1 in source pixels")
    a = p.parse_args(argv)

    cap = cv2.VideoCapture(a.video)
    crop = [int(v) for v in a.crop.split(",")] if a.crop else None
    frames: list[Image.Image] = []
    t = a.start
    while t < a.end:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            break
        if crop:
            f = f[crop[1]:crop[3], crop[0]:crop[2]]
        h = round(f.shape[0] * a.width / f.shape[1])
        f = cv2.resize(f, (a.width, h), interpolation=cv2.INTER_AREA)
        frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        t += a.speed / a.fps
    if not frames:
        print("No frames read.")
        return 1
    # One shared palette keeps colours steady from frame to frame.
    pal = frames[len(frames) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    q[0].save(a.out, save_all=True, append_images=q[1:], duration=round(1000 / a.fps), loop=0, optimize=True)
    print(f"{a.out}: {len(q)} frames, {q[0].size[0]}x{q[0].size[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
