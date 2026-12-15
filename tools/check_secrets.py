"""Block commits/pushes that contain anything that looks like a secret.

Usage:
    python tools/check_secrets.py             # pre-commit: scan the STAGED content
    python tools/check_secrets.py --all       # scan every tracked file (working tree)
    python tools/check_secrets.py --pre-push  # pre-push: read git's stdin lines and
                                              # scan the lines added by the pushed commits

Exits 1 on any hit. Prints where and the pattern name, never the value.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

_NAME = r"[\w\-]*(?:api[_\-]?key|secret|token|passwd|password)[\w\-]*"

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "aws-secret-access-key",
        re.compile(r"(?i)aws_secret_access_key\W{0,4}\s*[:=]\s*\W{0,2}[A-Za-z0-9/+=]{30,}"),
    ),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b")),
    ("github-pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("anthropic-key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}")),
    ("openai-style-key", re.compile(r"\bsk-[A-Za-z0-9_\-]{32,}")),
    ("stripe-live-key", re.compile(r"\b(?:sk|rk)_live_[A-Za-z0-9]{10,}")),
    ("huggingface-token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}")),
    ("jwt", re.compile(r"\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}")),
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("url-credentials", re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://[^/\s:@'\"<>]+:[^/\s:@'\"<>]+@")),
    (
        "generic-secret-assignment",
        re.compile(r"(?i)\b" + _NAME + r"\s*[:=]\s*['\"][^'\"\s]{8,}['\"]"),
    ),
    (
        # JSON, also with the escaped quotes of a notebook source line: \"api_key\": \"...\"
        "json-secret-field",
        re.compile(r'(?i)\\?"' + _NAME + r'\\?"\s*:\s*\\?"[^"\\\s]{8,}\\?"'),
    ),
]

# Unquoted NAME=VALUE / NAME: VALUE (.env files, YAML, ini, shell).
_UNQUOTED = re.compile(
    r"(?i)(?<![\w\-])[\w\-]*(?:key|secret|token|passwd|password)[\w\-]*\s*[:=][ \t]*(?P<v>[^\s'\"]\S{11,})"
)
_CODE_START = ("os.", "(", "[", "{", "$", "<")
# Letters / underscores / dots / brackets and no digit: an identifier or
# attribute chain like settings.API_KEY or Optional[str], not a secret.
_IDENTIFIER_LIKE = re.compile(r"^[A-Za-z_][A-Za-z_.\[\]]*,?$")


def _unquoted_secret(text: str) -> bool:
    for m in _UNQUOTED.finditer(text):
        v = m.group("v")
        if v.startswith(_CODE_START) or v.rstrip(",;").endswith(")"):
            continue
        # A call/expression such as tuple((f.timestamp, ...)): the value regex
        # stops at the first space, so the closing ")" may not be captured.
        if "(" in v:
            continue
        if _IDENTIFIER_LIKE.match(v):
            continue
        return True
    return False


BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".npz", ".npy", ".joblib", ".task",
    ".pkl", ".ico", ".pdf", ".zip", ".bam", ".egg",
}


def scan_text(text: str) -> list[str]:
    """Return the names of all secret patterns found in ``text``."""
    hits = [name for name, pattern in PATTERNS if pattern.search(text)]
    if _unquoted_secret(text):
        hits.append("unquoted-secret-assignment")
    return hits


def decode_bytes(data: bytes) -> str:
    """Text of a file: UTF-16 (BOM, or many NUL bytes) or UTF-8 (lenient)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="ignore")
    if data and data.count(0) > len(data) // 4:
        odd_nuls = data[1::2].count(0)
        even_nuls = data[0::2].count(0)
        return data.decode("utf-16-le" if odd_nuls >= even_nuls else "utf-16-be", errors="ignore")
    return data.decode("utf-8", errors="ignore")


def scan_bytes(data: bytes) -> list[tuple[int, str]]:
    lines = decode_bytes(data).splitlines()
    return [(i, name) for i, line in enumerate(lines, 1) for name in scan_text(line)]


def _git(args: list[str], stdin: bytes | None = None) -> bytes:
    return subprocess.run(["git", *args], capture_output=True, check=True, input=stdin).stdout


def _names(out: bytes) -> list[str]:
    # -z output: NUL-separated, paths verbatim (non-ASCII paths are not quoted)
    return [p.decode("utf-8", errors="surrogateescape") for p in out.split(b"\0") if p]


def _skip(path: str) -> bool:
    return Path(path).suffix.lower() in BINARY_SUFFIXES


def scan_file(path: str) -> list[tuple[int, str]]:
    p = Path(path)
    if _skip(path) or not p.is_file():
        return []
    try:
        return scan_bytes(p.read_bytes())
    except OSError:
        return []


def scan_staged() -> list[tuple[str, int, str]]:
    """Scan the staged blob (what will be committed), not the working tree."""
    hits = []
    names = _names(_git(["diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR"]))
    for path in names:
        if _skip(path):
            continue
        blob = _git(["show", f":{path}"])
        hits += [(path, lineno, name) for lineno, name in scan_bytes(blob)]
    return hits


def scan_all() -> list[tuple[str, int, str]]:
    hits = []
    for path in _names(_git(["ls-files", "-z"])):
        hits += [(path, lineno, name) for lineno, name in scan_file(path)]
    return hits


ZERO_SHA = re.compile(r"^0+$")


def _diff_hits(log: bytes) -> list[tuple[str, int, str]]:
    """Added lines in ``git log -p --format=commit:%H`` output. Files git shows
    as binary (e.g. UTF-16 text) are scanned whole from that commit."""
    hits: list[tuple[str, int, str]] = []
    commit, path, lineno = "", "", 0
    for raw in log.split(b"\n"):
        line = raw.decode("utf-8", errors="replace")
        if line.startswith("commit:"):
            commit, path = line[len("commit:"):].strip(), ""
        elif line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else ""
        elif line.startswith("@@"):
            m = re.match(r"@@ -\S+ \+(\d+)", line)
            lineno = int(m.group(1)) if m else 0
        elif line.startswith("Binary files ") and " and b/" in line:
            bpath = line.split(" and b/", 1)[1].rsplit(" differ", 1)[0]
            if commit and not _skip(bpath):
                try:
                    blob = _git(["show", f"{commit}:{bpath}"])
                except subprocess.CalledProcessError:
                    continue
                hits += [(f"{commit[:10]}:{bpath}", n, name) for n, name in scan_bytes(blob)]
        elif path and line.startswith("+"):
            if not _skip(path):
                hits += [(f"{commit[:10]}:{path}", lineno, name) for name in scan_text(line[1:])]
            lineno += 1
        elif path and line.startswith(" "):
            lineno += 1
    return hits


def scan_push(stdin_text: str) -> list[tuple[str, int, str]]:
    """Scan the lines added by the commits being pushed.

    git gives one ``<local ref> <local sha> <remote ref> <remote sha>`` line per
    ref. A remote sha of all zeros is a new branch: scan everything not yet on
    any remote. A local sha of all zeros is a branch deletion: nothing to scan.
    """
    hits: list[tuple[str, int, str]] = []
    for line in stdin_text.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        _, local_sha, _, remote_sha = parts
        if ZERO_SHA.match(local_sha):
            continue
        if ZERO_SHA.match(remote_sha):
            rng = [local_sha, "--not", "--remotes"]
        else:
            rng = [f"{remote_sha}..{local_sha}"]
        log = _git(["-c", "core.quotepath=off", "log", "-p", "--no-color", "--no-ext-diff", "--format=commit:%H", *rng])
        hits += _diff_hits(log)
    return hits


def main(argv: list[str]) -> int:
    if "--pre-push" in argv:
        what, hits = "pushed commits", scan_push(sys.stdin.read())
    elif "--all" in argv:
        what, hits = "all tracked files", scan_all()
    else:
        what, hits = "staged files", scan_staged()
    for where, lineno, name in hits:
        print(f"SECRET? {where}:{lineno}  [{name}]")
    if hits:
        print(f"\nBlocked: {len(hits)} possible secret(s). Move them to .env (gitignored).")
        return 1
    print(f"Secret scan clean ({what}).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
