"""Regression tests for headless CLI listing, selection, and status reconciliation."""

from __future__ import annotations

import os
import signal
from typing import TYPE_CHECKING

import pytest

from mindroom.cli import headless_runs
from mindroom.file_locks import try_exclusive_file_lock
from tests.headless_cli_helpers import cli_fixture  # noqa: F401 - pytest fixture.
from tests.headless_cli_helpers import configured_agent as _config
from tests.headless_cli_helpers import run_state as _run
from tests.minimal_agent_fixtures import ScriptedProvider

if TYPE_CHECKING:
    from pathlib import Path
    from typing import TextIO

    from tests.headless_cli_helpers import Cli


def _publish_session(root: Path, *, status: str = "starting") -> tuple[Path, headless_runs.Run]:
    directory = headless_runs.session_dir(root)
    launch = headless_runs.Launch(kind="agent", name="coder", workdir=str(root))
    run = headless_runs.new_run(directory, launch) | {"status": status}
    headless_runs.publish_start(directory, run, launch)
    return directory, run


def test_list_and_lookups_do_not_create_storage(cli: Cli) -> None:
    """Empty listings are successful, and missing or invalid selectors do not create anything."""
    assert _run(cli.invoke("list"))["sessions"] == []
    text = cli.invoke("list", "-f", "text")
    assert (text.exit_code, text.stdout, text.stderr) == (0, "", "No headless sessions found.\n")
    assert "--limit must be" in _run(cli.invoke("list", "-n", "0"), 2)["error"]["message"]
    assert _run(cli.invoke("status", "latest"), 2)["error"] == {
        "type": "session_not_found",
        "message": "No headless sessions found.",
    }
    assert _run(cli.invoke("status", "12345678"), 2)["error"]["type"] == "session_not_found"
    for selector in ("", "a" * 7, "A" * 8, "../outside", "headless:latest", "a" * 33):
        assert _run(cli.invoke("status", selector), 2)["error"]["type"] == "invalid_session_id"
    assert not cli.root.exists()


def test_prefix_and_list_skip_symlinked_sessions(cli: Cli) -> None:
    """Prefix matching requires session settings, and listing also requires a turn snapshot."""
    prefix = "abcdef12"
    directory = cli.root / "sessions" / (prefix + "0" * 24)
    directory.mkdir(parents=True)
    launch = headless_runs.Launch(kind="agent", name="coder", workdir=str(cli.home))
    state = headless_runs.new_run(directory, launch) | {"status": "finished"}
    headless_runs.publish_start(directory, state, launch)
    (directory.parent / (prefix + "1" * 24)).symlink_to(directory, target_is_directory=True)
    (directory.parent / (prefix + "2" * 24)).mkdir()
    (directory.parent / (prefix + "-invalid")).mkdir()
    (directory.parent / (prefix + "-invalid") / "session.json").touch()
    assert _run(cli.invoke("status", f"headless:{prefix}")) == state

    partial = directory.parent / (prefix + "3" * 24)
    partial.mkdir()
    (partial / "session.json").touch()
    error = _run(cli.invoke("status", prefix), 2)["error"]
    assert error["type"] == "ambiguous_session_id"
    assert "2 matches" in error["message"]
    assert _run(cli.invoke("status", "latest")) == state
    assert _run(cli.invoke("list"))["sessions"] == [state]

    other_root = cli.home / "other"
    other_root.mkdir()
    (other_root / "sessions").symlink_to(directory.parent, target_is_directory=True)
    for args in (("list",), ("status", "latest"), ("status", prefix)):
        assert "must not be a symbolic link" in _run(cli.invoke(*args, "-s", str(other_root)), 2)["error"]["message"]


def test_list_and_latest_follow_resumed_turns(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """Selectors use the latest turn, not the session's creation timestamp."""
    cli.config(_config())
    ScriptedProvider(["first", "second", "resumed", "latest"]).install(monkeypatch)
    first = _run(cli.invoke("run", "one", "-a", "coder"))
    second = _run(cli.invoke("run", "two", "-a", "coder"))
    assert _run(cli.invoke("status", "latest")) == second
    resumed = _run(cli.invoke("run", "again", "-r", cli.directory(first).name[:12]))
    assert (resumed["session_id"], resumed["turn"]) == (first["session_id"], 2)
    assert _run(cli.invoke("wait", "latest")) == resumed
    assert _run(cli.invoke("list"))["sessions"] == [resumed, second]
    listed = cli.invoke("list", "-n", "1", "-f", "text", "-s", str(cli.root))
    assert (listed.exit_code, listed.stderr) == (0, "")
    assert listed.stdout == (
        f"{resumed['session_id']} finished turn=2 agent:coder {resumed['model']} {resumed['started_at']}\n"
    )
    latest = _run(cli.invoke("run", "continue latest", "--resume", "latest"))
    assert (latest["session_id"], latest["turn"]) == (first["session_id"], 3)


def test_cancel_active_session_by_prefix(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """A unique prefix can interrupt the turn holding the session lock."""
    directory, run = _publish_session(cli.root, status="running")
    run["pid"] = os.getpid()
    snapshot = directory / "run.json"
    headless_runs.write_json(snapshot, run)
    lock = try_exclusive_file_lock(directory / "lock")
    assert lock is not None

    def interrupt(pid: int, signum: int) -> None:
        assert (pid, signum) == (run["pid"], signal.SIGINT)
        run.update(status="finished", ok=False, stop_reason="interrupted")
        headless_runs.write_json(snapshot, run)
        lock.close()

    monkeypatch.setattr(os, "kill", interrupt)
    with lock:
        stopped = _run(cli.invoke("cancel", directory.name[:8]), 130)
    assert (stopped["session_id"], stopped["status"], stopped["stop_reason"]) == (
        run["session_id"],
        "finished",
        "interrupted",
    )


def test_list_orders_utc_timestamps_and_falls_back_to_mtime(cli: Cli) -> None:
    """Use nanosecond mtimes for missing/invalid timestamps and break ties deterministically."""
    timestamps = [
        (None, 3_000_000_001),
        ("invalid", 3_000_000_000),
        ("1969-12-31T19:00:02-05:00", 4_000_000_000),
        ("1970-01-01T00:00:02", 4_000_000_000),
        ("1970-01-01T00:00:02Z", 3_000_000_000),
        *((None, 1_000_000_000),) * 16,
    ]
    states = []
    for index, (started, mtime) in enumerate(timestamps):
        directory = cli.root / "sessions" / f"{index:032x}"
        directory.mkdir(parents=True)
        (directory / "session.json").touch()
        state = headless_runs.new_run(directory) | {"status": "finished"}
        if started is None:
            del state["started_at"]
        else:
            state["started_at"] = started
        path = directory / "run.json"
        headless_runs.write_json(path, state)
        os.utime(path, ns=(mtime, mtime))
        states.append(state)
    assert _run(cli.invoke("list"))["sessions"] == [states[index] for index in (0, 1, 3, 2, 4, *range(20, 5, -1))]


@pytest.mark.parametrize(
    ("contents", "error"),
    [
        pytest.param(b"{", "Expecting property name", id="invalid-json"),
        pytest.param(b"\xff", "invalid start byte", id="invalid-utf8"),
        pytest.param(b"[]", None, id="not-an-object"),
    ],
)
def test_list_and_latest_skip_damaged_snapshots(cli: Cli, contents: bytes, error: str | None) -> None:
    """Discovery skips damage, but requesting the damaged session directly still fails."""
    directory, healthy = _publish_session(cli.root, status="finished")
    del healthy["model"], healthy["target"]
    headless_runs.write_json(directory / "run.json", healthy)
    damaged, _ = _publish_session(cli.root)
    (damaged / "run.json").write_bytes(contents)
    malformed, _ = _publish_session(cli.root)
    path = malformed / "run.json"
    path.write_text("{}")
    newer = (directory / "run.json").stat().st_mtime + 1
    os.utime(path, (newer, newer))

    assert _run(cli.invoke("list"))["sessions"] == [healthy]
    text = cli.invoke("list", "-f", "text")
    assert (text.exit_code, text.stderr) == (0, "")
    assert text.stdout == f"{healthy['session_id']} finished turn=1 - - {healthy['started_at']}\n"
    assert _run(cli.invoke("status", "latest")) == healthy
    exact = cli.invoke("status", damaged.name)
    if error is None:
        assert exact.exit_code == 1
        assert isinstance(exact.exception, TypeError)
    else:
        assert error in _run(exact, 2)["error"]["message"]


def test_lost_startup_discards_unread_request(tmp_path: Path) -> None:
    """Reconciliation after worker EOF removes a private request left before worker setup."""
    (tmp_path / "lock").touch()
    headless_runs.write_json(tmp_path / "run.json", headless_runs.new_run(tmp_path))
    request = tmp_path / "turn_request.json"
    headless_runs.write_json(request, {"prompt": "private input"})
    assert headless_runs.status_run(tmp_path)["status"] == "lost"
    assert not request.exists()


def test_list_tolerates_concurrent_discard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session can disappear after selection but before its status is reconciled."""
    directory, run = _publish_session(tmp_path)
    assert headless_runs.session_dir(tmp_path, "latest") == directory
    assert headless_runs.read_json(directory / "run.json")["status"] == "starting"
    status_run = headless_runs.status_run

    def discard_then_inspect(path: Path) -> headless_runs.Run:
        headless_runs.discard_session(path, run)
        return status_run(path)

    monkeypatch.setattr(headless_runs, "status_run", discard_then_inspect)
    assert headless_runs.list_sessions(tmp_path) == []
    assert not directory.exists()


def test_list_does_not_recreate_discarded_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Discard an active snapshot after status reads it, before the lock is opened."""
    directory, run = _publish_session(tmp_path)
    lock = try_exclusive_file_lock(directory / "lock")
    assert lock is not None

    def discard_then_lock(lock_path: Path, **kwargs: bool) -> TextIO | None:
        assert lock_path == directory / "lock"
        headless_runs.discard_session(directory, run)
        return try_exclusive_file_lock(lock_path, **kwargs)

    monkeypatch.setattr(headless_runs, "try_exclusive_file_lock", discard_then_lock)
    with lock:
        assert headless_runs.list_sessions(tmp_path) == []
    assert not directory.exists()
