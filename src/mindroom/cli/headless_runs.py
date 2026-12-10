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
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.file_locks import try_exclusive_file_lock, wait_for_exclusive_lock

__all__ = [
    "ACTIVE",
    "Launch",
    "Run",
    "RunError",
    "cancel_run",
    "discard_session",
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


def session_dir(root: Path, session_id: str | None = None) -> Path:
    """Create a private session directory, or find an existing one by its strict ID."""
    sessions = root / "sessions"
    if sessions.is_symlink():
        msg = "Headless sessions directory must not be a symbolic link."
        raise RunError(msg)
    if session_id is None:
        sessions.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory = sessions / uuid4().hex
        directory.mkdir(mode=0o700)
        return directory
    token = session_id.removeprefix("headless:")
    if re.fullmatch(r"[0-9a-f]{32}", token) is None:
        msg = "Expected a headless:<32 lowercase hex> session ID (or just the 32 hex digits)."
        raise RunError(msg, "invalid_session_id")
    directory = sessions / token
    if directory.is_symlink() or not (directory / "session.json").is_file():
        msg = f"Headless session {session_id!r} was not found."
        raise RunError(msg, "session_not_found")
    return directory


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
    if run["status"] in ACTIVE and (lock := try_exclusive_file_lock(directory / "lock")) is not None:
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
