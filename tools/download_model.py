"""Download the MediaPipe hand landmarker model (gitignored) if missing.

The file is downloaded to ``<name>.part`` and renamed only when complete, so an
interrupted download never leaves a truncated model in place. An existing file
under MIN_BYTES is treated as corrupt and downloaded again.
"""

import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from handsandbox.config import MODEL_PATH  # noqa: E402

URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MIN_BYTES = 1_000_000  # the real model is about 7.5 MB


def main(dest_path: str = MODEL_PATH) -> None:
    dest = Path(dest_path)
    if dest.exists():
        size = dest.stat().st_size
        if size >= MIN_BYTES:
            print(f"{dest} already present")
            return
        print(f"{dest} is only {size} bytes (corrupt?); downloading it again")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"downloading {URL}")
    try:
        urllib.request.urlretrieve(URL, part)
        size = part.stat().st_size
        if size < MIN_BYTES:
            raise SystemExit(f"download too small ({size} bytes); not installing it. Try again.")
        os.replace(part, dest)
    finally:
        if part.exists():
            part.unlink()
    print(f"saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
