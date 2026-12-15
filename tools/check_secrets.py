"""Block commits/pushes that contain anything that looks like a secret.

Usage:
    python tools/check_secrets.py          # scan files staged for commit
    python tools/check_secrets.py --all    # scan every tracked file

Exits 1 on any hit. Prints file:line and the pattern name, never the value.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b")),
    ("github-pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("anthropic-key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}")),
    ("openai-style-key", re.compile(r"\bsk-[A-Za-z0-9_\-]{32,}")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}")),
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    (
        "generic-secret-assignment",
        re.compile(
            r"(?i)\b[\w\-]*(?:api[_\-]?key|secret|token|passwd|password)[\w\-]*\s*[:=]\s*"
            r"['\"][^'\"\s]{8,}['\"]"
        ),
    ),
]

BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".npz", ".npy", ".joblib", ".task",
    ".pkl", ".ico", ".pdf", ".zip", ".bam", ".egg",
}


def scan_text(text: str) -> list[str]:
    """Return the names of all secret patterns found in ``text``."""
    return [name for name, pattern in PATTERNS if pattern.search(text)]


def _git_files(all_files: bool) -> list[str]:
    if all_files:
        cmd = ["git", "ls-files"]
    else:
        cmd = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def scan_file(path: str) -> list[tuple[int, str]]:
    p = Path(path)
    if p.suffix.lower() in BINARY_SUFFIXES or not p.is_file():
        return []
    try:
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    return [(i, name) for i, line in enumerate(lines, 1) for name in scan_text(line)]


def main(argv: list[str]) -> int:
    all_files = "--all" in argv
    hits = 0
    for f in _git_files(all_files):
        for lineno, name in scan_file(f):
            print(f"SECRET? {f}:{lineno}  [{name}]")
            hits += 1
    if hits:
        print(f"\nBlocked: {hits} possible secret(s). Move them to .env (gitignored).")
        return 1
    print(f"Secret scan clean ({'all tracked' if all_files else 'staged'} files).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
