"""Persistence and turn lifecycle for the non-interactive CLI."""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import time
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict
from uuid import uuid4

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.file_locks import try_exclusive_file_lock, wait_for_exclusive_lock

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import TextIO

    from mindroom.headless import EventHandler, HeadlessResult

type Run = dict[str, Any]
type Emit = Callable[[Run], None]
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


@dataclass(frozen=True, kw_only=True)
class Request:
    """Private per-turn input, never included in public run state."""

    prompt: str
    goal: bool = False
    max_model_calls: int | None = None
    max_cost_usd: float | None = None
    timeout: float | None = None
    schema: dict[str, Any] | None = None
    log_level: str = "WARNING"


class _SessionOptions(TypedDict):
    storage: Path
    config_dir: Path | None
    workdir: str
    session_id: str | None


class _TurnOptions(TypedDict):
    on_event: EventHandler
    schema: dict[str, Any] | None
    goal: bool
    max_model_calls: int | None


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
    if os.name == "nt":
        from mindroom.yaml_io import write_text_atomic  # noqa: PLC0415

        write_text_atomic(path, payload)
        return
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        atomic_write_bytes_at(fd, path.name, payload.encode(), file_mode=0o600)
    finally:
        os.close(fd)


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


def _lost(directory: Path, run: Run) -> Run:
    """Reconcile only while holding the lock so a concurrent resume cannot be overwritten."""
    if run["status"] in ACTIVE:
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
            return _lost(directory, read_json(path))
    return run


def wait_run(directory: Path, timeout: float | None) -> tuple[Run, int]:
    """Wait for ownership to drain, or return a snapshot and exit 3."""
    with (directory / "lock").open("r+b") as lock:
        if wait_for_exclusive_lock(lock.fileno(), timeout_seconds=float("inf") if timeout is None else timeout):
            run = _lost(directory, read_json(directory / "run.json"))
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
        if run["turn"] != turn or run["status"] not in ACTIVE:
            break
        if isinstance(run["pid"], int) and run["pid"] > 0:
            with suppress(ProcessLookupError):
                os.kill(run["pid"], signum)
        run, code = wait_run(directory, _GRACE)
        if code != 3:
            break
        run = status_run(directory)
    return run, 1 if run["status"] == "lost" else 130


def run_exit_code(run: Run) -> int:
    """Map terminal run state to its public exit code."""
    if run["status"] == "rejected":
        return 2
    if run["stop_reason"] in {"interrupted", "timeout"}:
        return 130
    return 0 if run["ok"] else 1


def load_config(path: Path) -> tuple[Run, str]:
    """Read the YAML include tree and fingerprint exactly the bytes it supplied."""
    from yaml import MarkedYAMLError, YAMLError  # noqa: PLC0415

    from mindroom.config.yaml_includes import (  # noqa: PLC0415
        load_yaml_config_source_with_digests,
        source_files_fingerprint,
    )

    try:
        raw, digests, _ = load_yaml_config_source_with_digests(path)
    except (OSError, UnicodeError, YAMLError) as exc:
        detail = exc.problem if isinstance(exc, MarkedYAMLError) else str(exc)
        msg = f"Cannot read config {path}: {detail}."
        raise RunError(msg, "config_error") from exc
    return raw, source_files_fingerprint(path, digests)


def _section(raw: Run, key: str) -> Run:
    section = raw.setdefault(key, {})
    if not isinstance(section, dict):
        msg = f"Config section {key!r} must be a mapping."
        raise RunError(msg, "config_error")
    return section


def _turn_config(launch: Launch, raw: Run) -> Run:
    from mindroom.config.tool_aliases import canonical_tool_names  # noqa: PLC0415
    from mindroom.headless import build_ad_hoc_agent_config  # noqa: PLC0415
    from mindroom.providers.names import PROVIDER_ROUTES, provider_route  # noqa: PLC0415

    tools = canonical_tool_names(list(launch.tools))
    if launch.kind == "ad_hoc" or launch.model is not None:
        models = _section(raw, "models")
        alias = "default" if launch.model is None else launch.model
        if alias in models:
            model = _section(models, alias)
        else:
            provider, _, model_id = alias.partition(":")
            if provider_route(provider) not in PROVIDER_ROUTES or not model_id.strip():
                msg = "Specify --model as an exact config alias or provider:id (for example ollama:llama3:8b)."
                raise RunError(msg, "model_error")
            alias = None
            model = {"provider": provider, "id": model_id}
        if launch.kind == "ad_hoc":
            raw = build_ad_hoc_agent_config(model, "", launch.instructions, tools, requester_id=None)
            if alias is not None:
                raw["models"] = models
        elif alias is None:
            alias = "headless_cli"
            while alias in models:
                alias += "_"
            models[alias] = model
        if alias is not None and launch.name in (agents := _section(raw, "agents")):
            _section(agents, launch.name)["model"] = alias
    raw.pop("session_storage", None)
    raw.pop("workflow_runs", None)
    if launch.local_tools or "shell" in tools:
        _enable_local_tools(raw)
    return raw


def _enable_local_tools(raw: Run) -> None:
    _section(raw, "defaults").update(allow_shell_without_worker=True, worker_tools=[])
    # Explicit lists take precedence over both defaults and env-based sandbox placement.
    agents = _section(raw, "agents")
    for name in agents:
        _section(agents, name)["worker_tools"] = []


@contextmanager
def _session_storage(store: Path) -> Iterator[None]:
    from mindroom.runtime_env_policy import SESSION_STORAGE_PATH_ENV  # noqa: PLC0415

    if store.is_symlink():
        msg = "Headless session store must not be a symbolic link."
        raise RunError(msg)
    store.mkdir(mode=0o700, exist_ok=True)
    previous = os.environ.get(SESSION_STORAGE_PATH_ENV)
    os.environ[SESSION_STORAGE_PATH_ENV] = str(store)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(SESSION_STORAGE_PATH_ENV, None)
        else:
            os.environ[SESSION_STORAGE_PATH_ENV] = previous


def _result_fields(result: HeadlessResult) -> Run:
    from mindroom.constants import AI_RUN_METADATA_KEY  # noqa: PLC0415

    metadata = result.run_metadata.get(AI_RUN_METADATA_KEY, {})
    model = metadata.get("model", {})
    cost = metadata.get("cost", {}).get("usd")
    return {
        "ok": result.completed and not result.failed and result.stop_reason == "completed",
        "stop_reason": result.stop_reason,
        "text": result.text,
        "parsed": result.parsed,
        "model": model.get("display_name") or model.get("id") or model.get("config"),
        "usage": metadata.get("usage"),
        "cost_usd": None if cost is None else float(cost),
        "cost_unknown": metadata.get("cost_unknown", False),
        "model_calls": result.model_calls,
        "tool_calls": result.tool_calls,
        "error": asdict(result.error) if result.error else None,
    }


@contextmanager
def _interruptions(timeout: float | None, interrupt: Callable[[], bool]) -> Iterator[Callable[[], str | None]]:
    """Give the SDK a chance to settle, then cancel on another signal or after a timeout grace."""
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    assert task is not None
    reason: str | None = None
    fallback: asyncio.TimerHandle | None = None

    def stop(why: str) -> None:
        nonlocal reason, fallback
        previous, reason = reason, reason or why
        if previous or not interrupt():
            task.cancel()
        elif why == "timeout":
            fallback = loop.call_later(1, task.cancel)

    signals = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, stop, "interrupted")
            signals.append(sig)
    timer = None if timeout is None else loop.call_later(timeout, stop, "timeout")
    try:
        yield lambda: reason
    finally:
        for handle in (timer, fallback):
            if handle is not None:
                handle.cancel()
        for sig in signals:
            loop.remove_signal_handler(sig)


def _error_fields(exc: Exception) -> Run:
    from pydantic import ValidationError  # noqa: PLC0415

    from mindroom.headless import HeadlessConfigError  # noqa: PLC0415
    from mindroom.redaction import redact_sensitive_text  # noqa: PLC0415

    rejected = isinstance(exc, ValueError)
    if isinstance(exc, ValidationError):
        message = "; ".join(
            f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
            for error in exc.errors(include_input=False, include_context=False, include_url=False)
        )
    else:
        message = str(exc) or type(exc).__name__
    error: Run = {"type": "config_error" if rejected else "run_error", "message": redact_sensitive_text(message)}
    if isinstance(exc, RunError):
        error["type"] = exc.kind
    elif isinstance(exc, HeadlessConfigError):
        error["problems"] = [redact_sensitive_text(problem) for problem in exc.problems]
    return {"status": "rejected" if rejected else "finished", "ok": False, "stop_reason": "error", "error": error}


def _private_events(path: str) -> TextIO:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    return os.fdopen(fd, "w", encoding="utf-8")


async def execute_turn(  # noqa: C901, PLR0915 - keep startup, notification and settlement in one owner.
    directory: Path,
    run: Run,
    launch: Launch,
    request: Request,
    *,
    emit: Emit,
    ready: Emit | None = None,
) -> Run:
    """Execute and settle a turn under the caller's lock (or in a private temporary directory)."""
    from mindroom import headless as sdk  # noqa: PLC0415
    from mindroom._headless_config import validated_config  # noqa: PLC0415

    start = time.monotonic()
    session: sdk.HeadlessSession | None = None
    partial: list[str] = []
    event_types = {
        sdk.HeadlessTextDelta: "text_delta",
        sdk.HeadlessToolStarted: "tool_started",
        sdk.HeadlessToolProgress: "tool_progress",
        sdk.HeadlessToolCompleted: "tool_completed",
    }

    def publish() -> None:
        if run["session_id"] is not None:
            write_json(directory / "run.json", run)

    event_path, name = run["events_path"], launch.name
    with _private_events(event_path) if event_path else nullcontext() as events:

        def event(record: Run) -> None:
            if events is not None:
                print(json.dumps(record, allow_nan=False), file=events, flush=True)
            emit(record)

        async def observe(item: sdk.HeadlessEvent) -> None:
            if isinstance(item, sdk.HeadlessTextDelta) and item.member is None:
                partial.append(("\n\n" if item.separate and partial else "") + item.text)
            if kind := event_types.get(type(item)):
                event({"type": kind, **asdict(item)})

        def running() -> None:
            run["status"] = "running"
            publish()
            fields = ("schema", "session_id", "turn", "target", "started_at")
            event({"type": "run_started", **{k: run[k] for k in fields}})
            if ready is not None:
                ready(run)

        with _interruptions(request.timeout, lambda: session is not None and session.interrupt()) as stop_reason:
            run["pid"] = os.getpid()
            if ready is None:
                running()
            else:
                publish()
            try:
                config_path = Path(launch.config_path) if launch.config_path else None
                raw, digest = load_config(config_path) if config_path else ({}, None)
                if digest != launch.config_digest:
                    run["warnings"].append("Config has changed; using the current config for this turn.")
                config = _turn_config(launch, raw)
                store = directory / "store"
                config_dir = config_path.parent if config_path else None
                limit = request.max_model_calls
                options = _SessionOptions(
                    storage=store,
                    config_dir=config_dir,
                    workdir=launch.workdir,
                    session_id=run["session_id"],
                )
                turn = _TurnOptions(on_event=observe, schema=request.schema, goal=request.goal, max_model_calls=limit)
                with _session_storage(store):
                    if launch.kind == "team":
                        if ready is not None:
                            # The public SDK preflight accepts agents only.
                            validated_config(
                                config,
                                agent=name,
                                team=True,
                                toolkits=(),
                                hooks=(),
                                requester_id=None,
                                minimal=False,
                                **options,
                            )
                            running()
                        result = await sdk.run_team(config, team=name, prompt=request.prompt, **options, **turn)
                    else:
                        api = sdk.HeadlessSession(config, agent=name, minimal=launch.minimal, **options)
                        async with api as session:
                            if ready is not None:
                                running()
                            result = await session.send(request.prompt, max_cost_usd=request.max_cost_usd, **turn)
                run.update(_result_fields(result), status="finished")
            except (asyncio.CancelledError, KeyboardInterrupt):
                run.update(status="finished", text="".join(partial), stop_reason="interrupted")
            except Exception as exc:  # Turn failures must settle the journal before releasing ownership.
                run.update(_error_fields(exc))
            if (why := stop_reason()) or run["stop_reason"] == "interrupted":
                why = why or "interrupted"
                run.update(ok=False, stop_reason=why, error={"type": why, "message": f"Turn {why}."})
            run["duration_seconds"] = round(time.monotonic() - start, 3)
            publish()
            event({"type": "result", **run})
    return run
