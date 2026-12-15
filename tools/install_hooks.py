"""Install git hooks that run the secret scan before every commit and push."""

from pathlib import Path

HOOKS = {
    # scans the staged content
    "pre-commit": "python tools/check_secrets.py\n",
    # git passes "<local ref> <local sha> <remote ref> <remote sha>" lines on
    # stdin: scan the lines the pushed commits add (including ones a later
    # commit removed again), then the whole current tree
    "pre-push": "python tools/check_secrets.py --pre-push || exit 1\npython tools/check_secrets.py --all\n",
}


def main(hooks_dir: Path = Path(".git/hooks")) -> None:
    hooks_dir.mkdir(parents=True, exist_ok=True)
    for name, cmd in HOOKS.items():
        path = hooks_dir / name
        path.write_text("#!/bin/sh\n" + cmd, encoding="utf-8", newline="\n")
        path.chmod(0o755)
        print(f"installed {path}")


if __name__ == "__main__":
    main()
