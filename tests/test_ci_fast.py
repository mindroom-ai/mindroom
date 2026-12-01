"""Exercise local CI scoping and snapshot isolation without project dependencies in the child process."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci_fast.sh"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


def _stub(path: Path, body: str) -> None:
    path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
    path.chmod(0o755)


def _run(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(repo / "scripts" / SCRIPT.name), *args],
        cwd=repo,
        capture_output=True,
        check=False,
        text=True,
        timeout=20,
    )


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Give the real runner a tiny repository and correctly named stand-ins for its tools."""
    repo = tmp_path / "checkout"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy2(SCRIPT, repo / "scripts" / SCRIPT.name)
    (repo / "tracked.txt").write_text("committed\n", encoding="utf-8")
    _git(repo, "init", "--quiet")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=Tester", "-c", "user.email=test@example.com", "commit", "--no-gpg-sign", "-m", "Base")
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")

    venv = tmp_path / "stub venv"
    tools = venv / "bin"
    tools.mkdir(parents=True)
    (tools / "python").symlink_to(sys.executable)
    for tool in ("ty", "tach", "pytest", "vulture", "privata"):
        _stub(tools / tool, "exit 0")
    _stub(
        tools / "ruff",
        '[[ -z ${VIRTUAL_ENV+x} && $PYTHONPATH == "$PWD/src" ]] || exit 3\n'
        'printf "checked: "; cat tracked.txt\n'
        'if [[ -f "untracked note.txt" ]]; then cat "untracked note.txt"; exit 1; fi',
    )
    _stub(tools / "prek", "printf 'hook edit\\n' > tracked.txt\ngit diff --exit-code")
    monkeypatch.setenv("MINDROOM_CI_FAST_LOG_ROOT", str(tmp_path / "logs"))
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path / "unrelated venv"))
    return repo, venv


def test_script_is_valid_and_executable() -> None:
    """The gate works both as a shell script and as a directly executable hook command."""
    assert os.access(SCRIPT, os.X_OK)
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


@pytest.mark.parametrize(
    ("args", "message"),
    [(("--unknown",), "unknown argument"), (("--rev",), "requires a value"), (("--rev", "missing"), "not a commit")],
)
def test_invalid_cli(checkout: tuple[Path, Path], args: tuple[str, ...], message: str) -> None:
    """Reject bad flag names, missing values, and revisions before running checks."""
    result = _run(checkout[0], *args)

    assert result.returncode == 2
    assert message in result.stderr


def test_revision_and_working_tree_are_isolated(checkout: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """A revision ignores dirty files; the default run sees them but leaves the index and files alone."""
    repo, venv = checkout
    tracked = repo / "tracked.txt"
    tracked.write_text("staged\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    tracked.write_text("unstaged\n", encoding="utf-8")
    untracked = repo / "untracked note.txt"
    untracked.write_text("untracked file detected\n", encoding="utf-8")
    before = _git(repo, "status", "--porcelain")

    # Mimic a hook with a repo-local Git variable set; it must not redirect snapshot commands.
    with monkeypatch.context() as hook:
        hook.setenv("GIT_INDEX_FILE", str(repo / ".git" / "index"))
        exact = _run(repo, "--venv", str(venv), "--rev", "HEAD", "--keep-logs")
    assert exact.returncode == 0, exact.stdout + exact.stderr
    assert "hygiene        SKIP" in exact.stdout
    log_dir = Path(exact.stdout.split("Logs: ")[-1].strip())
    assert "checked: committed" in (log_dir / "ruff.log").read_text(encoding="utf-8")
    assert sorted(path.name for path in log_dir.parent.iterdir()) == ["logs"]

    dirty = _run(repo, "--venv", f"../{venv.name}")
    assert dirty.returncode == 1, dirty.stdout + dirty.stderr
    assert "checked: unstaged" in dirty.stdout
    assert "untracked file detected" in dirty.stdout
    assert "hygiene        FAIL" in dirty.stdout
    assert "+hook edit" in dirty.stdout
    assert "Run in your checkout: prek run" in dirty.stdout
    assert _git(repo, "status", "--porcelain") == before
    assert _git(repo, "show", ":tracked.txt") == "staged\n"
    assert tracked.read_text(encoding="utf-8") == "unstaged\n"
    assert untracked.read_text(encoding="utf-8") == "untracked file detected\n"


def test_generator_reports_added_and_modified_files(checkout: tuple[Path, Path]) -> None:
    """Diff generators against the copied inputs, including newly generated output."""
    repo, venv = checkout
    generator = repo / ".github" / "scripts" / "generate_config_schema.py"
    generator.parent.mkdir(parents=True)
    generator.write_text(
        'from pathlib import Path\nPath("tracked.txt").write_text("generated\\n")\n'
        'Path("new.txt").write_text("generated\\n")\n',
        encoding="utf-8",
    )
    result = _run(repo, "--venv", str(venv))

    assert result.returncode == 1, result.stdout + result.stderr
    assert "generators     FAIL" in result.stdout
    assert "2 files changed" in result.stdout
    assert "uv run --all-extras python .github/scripts/generate_config_schema.py" in result.stdout
    assert not (repo / "new.txt").exists()
    assert (repo / "tracked.txt").read_text(encoding="utf-8") == "committed\n"
