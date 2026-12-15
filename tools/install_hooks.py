"""Install git hooks that run the secret scan before every commit and push."""

from pathlib import Path

HOOKS = {
    "pre-commit": "python tools/check_secrets.py\n",
    "pre-push": "python tools/check_secrets.py --all\n",
}


def main() -> None:
    hooks_dir = Path(".git/hooks")
    hooks_dir.mkdir(parents=True, exist_ok=True)
    for name, cmd in HOOKS.items():
        path = hooks_dir / name
        path.write_text("#!/bin/sh\n" + cmd, encoding="utf-8", newline="\n")
        path.chmod(0o755)
        print(f"installed {path}")


if __name__ == "__main__":
    main()
