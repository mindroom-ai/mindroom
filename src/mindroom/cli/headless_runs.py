"""Persist and inspect headless CLI runs and coordinate their ownership."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import time
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from stat import S_ISREG
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.file_locks import try_exclusive_file_lock, wait_for_exclusive_lock

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "ACTIVE",
    "Launch",
    "Run",
    "RunError",
    "cancel_run",
    "discard_session",
    "list_sessions",
    "new_run",
    "publish_start",
    "read_json",
    "reconcile_abandoned_run",
    "run_exit_code",
    "session_dir",
    "status_run",
    "storage_root",
    "wait_run",
    "write_json",
]

type Run = dict[str, Any]
ACTIVE = {"starting", "running"}
_GRACE = 5.0
_SESSION_NAME = re.compile(r"[0-9a-f]{32}")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class RunError(ValueError):
    """An expected CLI rejection or conflict."""

    def __init__(self, message: str, kind: str = "usage_error", code: int = 2) -> None:
        super().__init__(message)
        self.kind = kind
        self.code = code


@dataclass(frozen=True, kw_only=True)
class Launch:
    """Immutable settings kept for subsequent turns."""

    kind: str
    name: str
    workdir: str
    config_path: str | None = None
    config_digest: str | None = None
    model: str | None = None
    tools: tuple[str, ...] = ()
    instructions: str = ""
    minimal: bool = False
    local_tools: bool = False
    created_at: str = ""


def storage_root(path: Path | None) -> Path:
    """Resolve the CLI-only root, refusing a Matrix runtime's storage."""
    root = (path or Path(os.getenv("MINDROOM_HEADLESS_STORAGE_PATH") or "~/.mindroom/headless")).expanduser().resolve()
    if os.path.lexists(root / "matrix_state.yaml"):
        msg = "Headless CLI cannot share a storage root with a live Matrix 'mindroom run' runtime."
        raise RunError(msg, "storage_collision")
    return root


def _sessions_dir(root: Path) -> Path:
    sessions = root / "sessions"
    if sessions.is_symlink():
        msg = "Headless sessions directory must not be a symbolic link."
        raise RunError(msg)
    return sessions


def _session_dirs(sessions: Path, prefix: str = "") -> Iterator[Path]:
    with suppress(FileNotFoundError):
        for directory in sessions.iterdir():
            if (
                directory.name.startswith(prefix)
                and _SESSION_NAME.fullmatch(directory.name)
                and not directory.is_symlink()
                and directory.is_dir()
                and (directory / "session.json").is_file()
            ):
                yield directory


def _started_at_ns(value: object, fallback: int) -> int:
    if not isinstance(value, str):
        return fallback
    try:
        started = datetime.fromisoformat(value)
    except ValueError:
        return fallback
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    # Subtract the UTC epoch using integers, preserving precision against fallback mtimes.
    return (started - _EPOCH) // timedelta(microseconds=1) * 1_000


def _is_valid_snapshot(doc: object) -> bool:
    if not isinstance(doc, dict):
        return False
    turn = doc.get("turn")
    target = doc.get("target")
    return (
        isinstance(doc.get("session_id"), str)
        and isinstance(doc.get("status"), str)
        and isinstance(turn, int)
        and not isinstance(turn, bool)
        and (
            target is None
            or (
                isinstance(target, dict) and isinstance(target.get("kind"), str) and isinstance(target.get("name"), str)
            )
        )
    )


def _newest_sessions(sessions: Path) -> list[Path]:
    ranked = []
    for directory in _session_dirs(sessions):
        path = directory / "run.json"
        try:
            info = path.stat()
            if not S_ISREG(info.st_mode):
                continue
            doc = read_json(path)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if _is_valid_snapshot(doc):
            mtime = info.st_mtime_ns
            ranked.append((_started_at_ns(doc.get("started_at"), mtime), mtime, directory))
    ranked.sort(key=lambda entry: (entry[0], entry[1], entry[2].name), reverse=True)
    return [directory for _, _, directory in ranked]


def list_sessions(root: Path, *, limit: int | None = None) -> list[Run]:
    """Return the newest session snapshots, reconciling abandoned turns among those selected."""
    selected = _newest_sessions(_sessions_dir(root))[:limit]
    runs = []
    for directory in selected:
        with suppress(FileNotFoundError):
            runs.append(status_run(directory))
    return runs


def session_dir(root: Path, session_id: str | None = None) -> Path:
    """Create a private session directory, or find one by ID, unique prefix, or 'latest'."""
    sessions = _sessions_dir(root)
    if session_id is None:
        sessions.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory = sessions / uuid4().hex
        directory.mkdir(mode=0o700)
        return directory
    if session_id == "latest":
        if matches := _newest_sessions(sessions):
            return matches[0]
        msg = "No headless sessions found."
        raise RunError(msg, "session_not_found")
    token = session_id.removeprefix("headless:")
    if _SESSION_NAME.fullmatch(token):
        directory = sessions / token
        if not directory.is_symlink() and (directory / "session.json").is_file():
            return directory
    elif re.fullmatch(r"[0-9a-f]{8,31}", token):
        matches = list(_session_dirs(sessions, token))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            msg = f"Headless session prefix {session_id!r} matches multiple sessions ({len(matches)} matches); provide a longer prefix."
            raise RunError(msg, "ambiguous_session_id")
    else:
        msg = "Expected a session ID or unique prefix (8-32 lowercase hex digits, optional headless:), or 'latest'."
        raise RunError(msg, "invalid_session_id")
    msg = f"Headless session {session_id!r} was not found."
    raise RunError(msg, "session_not_found")


def read_json(path: Path) -> Run:
    """Read one atomic CLI document."""
    return json.loads(path.read_bytes())


def write_json(path: Path, document: Run) -> None:
    """Publish a private document atomically."""
    payload = json.dumps(document, allow_nan=False)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        atomic_write_bytes_at(fd, path.name, payload.encode(), file_mode=0o600)
    finally:
        os.close(fd)


def publish_start(directory: Path, run: Run, new_launch: Launch | None) -> None:
    """Publish the starting snapshot only after new session settings exist."""
    try:
        if new_launch is not None:
            write_json(directory / "session.json", asdict(new_launch))
        write_json(directory / "run.json", run)
    except BaseException:
        if new_launch is not None:
            shutil.rmtree(directory, ignore_errors=True)
        raise


def discard_session(directory: Path, run: Run) -> None:
    """Remove an unaccepted new session while its caller holds the lock."""
    shutil.rmtree(directory)
    run.update(session_id=None, events_path=None)


def new_run(directory: Path | None = None, launch: Launch | None = None, turn: int = 1) -> Run:
    """Create the public state, also used for errors before there is a session."""
    return {
        "schema": "mindroom.headless/v1",
        "session_id": f"headless:{directory.name}" if directory else None,
        "turn": turn,
        "status": "starting",
        "pid": None,
        "ok": None,
        "stop_reason": None,
        "text": "",
        "parsed": None,
        "error": None,
        "target": {"kind": launch.kind, "name": launch.name} if launch else None,
        "model": None,
        "usage": None,
        "cost_usd": None,
        "cost_unknown": False,
        "model_calls": 0,
        "tool_calls": 0,
        "started_at": datetime.now(UTC).isoformat(),
        "duration_seconds": None,
        "events_path": str(directory / f"events-turn-{turn}.ndjson") if directory else None,
        "warnings": [],
    }


def reconcile_abandoned_run(directory: Path, run: Run) -> Run:
    """Reconcile only while holding the lock so a concurrent resume cannot be overwritten."""
    if run["status"] in ACTIVE:
        (directory / "turn_request.json").unlink(missing_ok=True)
        error = {"type": "worker_lost", "message": "The turn stopped without recording its result."}
        run.update(status="lost", ok=False, stop_reason="error", error=error)
        write_json(directory / "run.json", run)
    return run


def status_run(directory: Path) -> Run:
    """Read the latest state without waiting, and reconcile an abandoned turn."""
    path = directory / "run.json"
    run = read_json(path)
    if run["status"] in ACTIVE and (lock := try_exclusive_file_lock(directory / "lock", create=False)) is not None:
        with lock:
            return reconcile_abandoned_run(directory, read_json(path))
    return run


def wait_run(directory: Path, timeout: float | None) -> tuple[Run, int]:
    """Wait for ownership to drain, or return a snapshot and exit 3."""
    with (directory / "lock").open("r+b") as lock:
        if wait_for_exclusive_lock(lock.fileno(), timeout_seconds=float("inf") if timeout is None else timeout):
            run = reconcile_abandoned_run(directory, read_json(directory / "run.json"))
            return run, run_exit_code(run)
    return read_json(directory / "run.json"), 3


def cancel_run(directory: Path) -> tuple[Run, int]:
    """Interrupt the active turn, escalating only if that same turn is still running."""
    run = status_run(directory)
    if run["status"] not in ACTIVE:
        return run, run_exit_code(run)
    turn = run["turn"]
    # The worker publishes its PID only once its signal handlers can receive the interrupt.
    deadline = time.monotonic() + _GRACE
    while run["status"] in ACTIVE and run["pid"] is None and run["turn"] == turn and time.monotonic() < deadline:
        time.sleep(0.1)
        run = status_run(directory)
    for signum in (signal.SIGINT, signal.SIGTERM):
        if run["turn"] != turn:
            break
        if run["status"] in ACTIVE and isinstance(run["pid"], int) and run["pid"] > 0:
            with suppress(ProcessLookupError):
                os.kill(run["pid"], signum)
        run, code = wait_run(directory, _GRACE)
        if code != 3:
            return run, code
    return wait_run(directory, 0)


def run_exit_code(run: Run) -> int:
    """Map terminal run state to its public exit code."""
    if run["status"] == "rejected":
        return 2
    if run["stop_reason"] in {"interrupted", "timeout"}:
        return 130
    return 0 if run["ok"] else 1
