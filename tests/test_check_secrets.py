from tools.check_secrets import scan_text

# Literals are split so this file does not trip the scanner itself.


def test_detects_common_keys():
    assert scan_text('key = "AKIA' + 'ABCDEFGHIJKLMNOP"')  # AWS
    assert scan_text("ghp_" + "a" * 36)  # GitHub
    assert scan_text("gho_" + "a" * 36)
    assert scan_text("sk-" + "ant-" + "a" * 40)  # Anthropic
    assert scan_text("sk-" + "a" * 40)  # OpenAI-style
    assert scan_text("AIza" + "a" * 35)  # Google
    assert scan_text("-----BEGIN " + "RSA PRIVATE KEY-----")
    assert scan_text('API_KEY = "' + "x" * 20 + '"')  # generic assignment


def test_ignores_normal_code():
    assert scan_text("api_key = os.environ['API_KEY']") == []
    assert scan_text("API_KEY=") == []  # .env.example placeholder
    assert scan_text("x = np.zeros(21)") == []


# ---- extra patterns -------------------------------------------------------
def test_detects_unquoted_assignments():
    assert scan_text("API_KEY=" + "abc123def456ghi789")  # .env style
    assert scan_text("secret_" + "token: " + "9f8e7d6c5b4a3f2e1d")  # YAML style
    assert scan_text("db_pass" + "word = " + "Hunter2Hunter2xx")


def test_unquoted_code_expressions_are_not_flagged():
    assert scan_text("token = tokenizer(text)") == []
    assert scan_text('password_field = form.get("password")') == []
    assert scan_text("api_key = os.environ.get('API_KEY_NAME')") == []
    assert scan_text("SECRET_KEY: ${SECRET_KEY_FROM_ENV}") == []
    assert scan_text("cache_key = [part for part in parts]") == []
    assert scan_text("self.api_key = settings.API_KEY_VALUE") == []
    assert scan_text("token: Optional[str] = None") == []
    assert scan_text("short_key=abc") == []


def test_detects_json_and_notebook_fields():
    assert scan_text('{"api_' + 'key": "' + "x1y2z3w4v5u6" + '"}')
    assert scan_text('    "    \\"api_' + 'key\\": \\"' + "x1y2z3w4v5u6" + '\\",\\n",')


def test_detects_provider_specific_formats():
    assert scan_text("aws_secret_" + "access_key = " + "wJalrXUtnFEMI/K7MDENG/bPxRfiCY" + "EXAMPLEKEY")
    assert scan_text("hf_" + "A" * 34)
    assert scan_text("sk_" + "live_" + "a1b2c3d4e5f6g7h8")
    assert scan_text("rk_" + "live_" + "a1b2c3d4e5f6g7h8")
    assert scan_text("eyJ" + "hbGciOiJIUzI1NiJ9" + ".eyJzdWIiOiIxMjM0NTY3ODkwIn0" + ".dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U")
    assert scan_text("postgres://admin:" + "s3cr3tpw" + "@db.example.com/app")


def test_utf16_file_is_decoded(tmp_path):
    from tools.check_secrets import scan_file

    line = "ghp_" + "a" * 36 + "\n"
    bom = tmp_path / "bom.txt"
    bom.write_bytes(line.encode("utf-16"))  # with BOM
    nobom = tmp_path / "nobom.txt"
    nobom.write_bytes(("clean line\n" + line).encode("utf-16-le"))
    assert [n for _, n in scan_file(str(bom))] == ["github-token"]
    assert scan_file(str(nobom)) == [(2, "github-token")]


# ---- git integration (temporary repos) ------------------------------------
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "check_secrets.py")
KEY_LINE = "token_value = 'ghp_" + "b" * 36 + "'\n"


def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.hooksPath=.no-hooks", *args],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    return tmp_path


def _scan(repo, *args, stdin=""):
    return subprocess.run(
        [sys.executable, SCRIPT, *args], cwd=repo, capture_output=True, input=stdin,
        text=True, encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"),
    )


def test_pre_commit_scans_staged_blob_not_working_tree(repo):
    f = repo / "config.py"
    f.write_text(KEY_LINE, encoding="utf-8")
    _git(repo, "add", "config.py")
    f.write_text("clean = 1\n", encoding="utf-8")  # working tree is clean, index is not
    r = _scan(repo)
    assert r.returncode == 1 and "config.py:1" in r.stdout and "ghp_" not in r.stdout

    f.write_text("clean = 1\n", encoding="utf-8")
    _git(repo, "add", "config.py")
    f.write_text(KEY_LINE, encoding="utf-8")  # dirty working tree, clean index
    assert _scan(repo).returncode == 0


def test_pre_commit_handles_non_ascii_paths(repo):
    f = repo / "café_notes.txt"
    f.write_text(KEY_LINE, encoding="utf-8")
    _git(repo, "add", "-A")
    r = _scan(repo)
    assert r.returncode == 1 and "café_notes.txt" in r.stdout


def test_pre_push_blocks_key_added_then_removed(repo):
    f = repo / "app.py"
    f.write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    f.write_text("x = 1\n" + KEY_LINE, encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "add key")
    f.write_text("x = 1\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "remove key")
    head = _git(repo, "rev-parse", "HEAD")
    zero = "0" * 40

    # the working tree is clean, so a full-tree scan alone would miss it
    assert _scan(repo, "--all").returncode == 0
    new_branch = _scan(repo, "--pre-push", stdin=f"refs/heads/main {head} refs/heads/main {zero}\n")
    assert new_branch.returncode == 1 and "app.py:2" in new_branch.stdout
    update = _scan(repo, "--pre-push", stdin=f"refs/heads/main {head} refs/heads/main {base}\n")
    assert update.returncode == 1
    # range that does not include the key commit is clean
    clean = _scan(repo, "--pre-push", stdin=f"refs/heads/main {head} refs/heads/main {head}\n")
    assert clean.returncode == 0
    deletion = _scan(repo, "--pre-push", stdin=f"(delete) {zero} refs/heads/old {base}\n")
    assert deletion.returncode == 0


def test_pre_push_scans_utf16_files_git_treats_as_binary(repo):
    (repo / "notes.txt").write_bytes(KEY_LINE.encode("utf-16"))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "utf16")
    head = _git(repo, "rev-parse", "HEAD")
    r = _scan(repo, "--pre-push", stdin=f"refs/heads/main {head} refs/heads/main {'0' * 40}\n")
    assert r.returncode == 1 and "notes.txt" in r.stdout


def test_install_hooks_writes_pre_push_range_scan(tmp_path):
    from tools.install_hooks import main

    main(tmp_path)
    pre_push = (tmp_path / "pre-push").read_text(encoding="utf-8")
    assert "--pre-push" in pre_push and "--all" in pre_push
    assert "check_secrets.py" in (tmp_path / "pre-commit").read_text(encoding="utf-8")


def test_pre_push_scans_non_ascii_paths(repo):
    (repo / "base.txt").write_text("x\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    f = repo / "café.txt"
    f.write_text(KEY_LINE, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "add key")
    f.unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "remove key")
    head = _git(repo, "rev-parse", "HEAD")
    r = _scan(repo, "--pre-push", stdin=f"refs/heads/main {head} refs/heads/main {base}\n")
    assert r.returncode == 1 and "café.txt" in r.stdout


def test_calls_with_spaced_arguments_are_not_flagged():
    assert scan_text("key = tuple((f.timestamp, f.handedness) for f in frames)") == []
    assert scan_text("cache_key = make_key(a, b)") == []
    assert scan_text("API_KEY=" + "abc123def456ghi789")  # still caught
