"""Non-interactive terminal commands for the headless SDK."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sys
from contextlib import contextmanager, nullcontext, redirect_stdout, suppress
from dataclasses import replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Annotated, Any

import typer

from mindroom.cli import headless_runs as runs
from mindroom.cli.headless_turn import Emit, Request, execute_turn, load_config, provider_model
from mindroom.file_locks import try_exclusive_file_lock

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import TextIO

__all__ = ["app"]

app = typer.Typer(help="Run and manage agents or teams without Matrix or interactive input.", no_args_is_help=True)


class _Format(StrEnum):
    """Output modes for inspecting a run."""

    json = "json"
    text = "text"


class _RunFormat(StrEnum):
    """Output modes for launching a turn."""

    json = "json"
    text = "text"
    ndjson = "ndjson"


_Storage = Annotated[Path | None, typer.Option("--storage-path", "-s", help="Headless-only storage root.")]
_InspectFormat = Annotated[_Format, typer.Option("--format", "-f", help="Output format.")]
_Timeout = Annotated[float | None, typer.Option("--timeout", help="Timeout in seconds (positive).")]
_SESSION_SELECTOR = "Session ID, unique prefix of at least 8 lowercase hex digits, or 'latest'."
_SessionID = Annotated[str, typer.Argument(help=_SESSION_SELECTOR)]
_Resume = Annotated[str | None, typer.Option("--resume", "-r", help=f"Continue a session. {_SESSION_SELECTOR}")]


@contextmanager
def _isolated_stdout() -> Iterator[TextIO]:
    """Reserve stdout for the wire protocol, including when SDKs write to the raw fd."""
    stdout = sys.stdout
    stdout.flush()
    descriptor: int | None = None
    with suppress(OSError, ValueError):  # Click's in-process capture may not expose a file descriptor.
        descriptor = stdout.fileno()
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as output:
        os.dup2(2, 1)
        try:
            with redirect_stdout(sys.stderr):
                yield output if descriptor == 1 else stdout
        finally:
            with suppress(OSError, ValueError):
                # Flush cached references to the original Python stream before restoring the fd.
                stdout.flush()
            os.dup2(output.fileno(), 1)


def _write(output: TextIO, value: runs.Run) -> None:
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), file=output, flush=True)


def _emit(output: TextIO, format_: _Format | _RunFormat, run: runs.Run) -> None:
    if format_ == _RunFormat.ndjson:
        _write(output, {"type": "result", **run})
    elif format_ in (_Format.json, _RunFormat.json):
        _write(output, run)
    else:
        if run["text"]:
            print(run["text"], end="" if run["text"].endswith("\n") else "\n", file=output, flush=True)
        if run["session_id"]:
            typer.echo(f"session_id: {run['session_id']}", err=True)
        for warning in run["warnings"]:
            typer.echo(f"Warning: {warning}", err=True)
        if run["error"]:
            typer.echo(run["error"]["message"], err=True)
        elif run["status"] in runs.ACTIVE:
            typer.echo(f"status: {run['status']}", err=True)


@contextmanager
def _command(format_: _Format | _RunFormat, log_level: str = "WARNING") -> Iterator[TextIO]:
    try:
        with _isolated_stdout() as output:
            from mindroom.logging_config import use_library_logging  # noqa: PLC0415

            use_library_logging()
            root = logging.getLogger()
            previous = root.level
            handler = logging.StreamHandler(sys.stderr)
            root.addHandler(handler)
            try:
                if os.name != "posix":
                    msg = "mindroom headless requires POSIX (Linux or macOS)."
                    raise runs.RunError(msg, "unsupported_platform", 2)
                root.setLevel(log_level.upper())
                yield output
            except BrokenPipeError:
                raise
            except (ValueError, OSError) as exc:
                code = exc.code if isinstance(exc, runs.RunError) else 2
                run = runs.new_run()
                run.update(
                    status="rejected",
                    ok=False,
                    stop_reason="error",
                    error={"type": exc.kind if isinstance(exc, runs.RunError) else "usage_error", "message": str(exc)},
                )
                _emit(output, format_, run)
                raise typer.Exit(code) from None
            finally:
                root.removeHandler(handler)
                root.setLevel(previous)
    except BrokenPipeError:
        raise typer.Exit(1) from None


def _positive(value: float | None, flag: str) -> None:
    if value is not None and (value <= 0 or (isinstance(value, float) and not math.isfinite(value))):
        msg = f"{flag} must be a positive, finite number."
        raise runs.RunError(msg)


def _prompt(prompt: str | None, stdin: bool) -> str:
    read_stdin = stdin or prompt == "-" or (prompt is None and not sys.stdin.isatty())
    if read_stdin and sys.stdin.isatty():
        msg = "Reading a prompt requires piped stdin; interactive input is not supported."
        raise runs.RunError(msg)
    parts = ["" if prompt == "-" else (prompt or ""), sys.stdin.read() if read_stdin else ""]
    if not (text := "\n\n".join(part for part in parts if part.strip())):
        msg = "Provide a non-empty PROMPT or pipe a prompt on stdin."
        raise runs.RunError(msg)
    return text


def _schema(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    from mindroom.workflow_runs.structured import check_schema  # noqa: PLC0415

    # An inline object need not fit within the filesystem's pathname length limit.
    if not value.lstrip().startswith("{") and (path := Path(value).expanduser()).is_file():
        value = path.read_text(encoding="utf-8")
    try:
        schema = json.loads(value)
        if not isinstance(schema, dict):
            msg = "--schema must be a JSON Schema object or a path to one."
            raise runs.RunError(msg, "schema_error")
        json.dumps(schema, allow_nan=False)
        check_schema(schema)
    except RecursionError as exc:
        msg = "--schema is too deeply nested."
        raise runs.RunError(msg, "schema_error") from exc
    return schema


def _config_path(explicit: Path | None, launch: runs.Launch) -> Path | None:
    from mindroom.constants import configured_config_path  # noqa: PLC0415

    if explicit is None:
        explicit = configured_config_path()
    if explicit is not None:
        absolute = Path(os.path.abspath(explicit.expanduser()))  # noqa: PTH100 - keep symlinks for resume.
        if not absolute.is_file():
            msg = f"Config file not found: {absolute}"
            raise runs.RunError(msg, "config_error")
        return absolute
    if launch.kind == "ad_hoc" and launch.model is not None and provider_model(launch.model) is not None:
        return None
    candidates = (Path.cwd() / "config.yaml", Path.home() / ".mindroom" / "config.yaml")
    return next((path.absolute() for path in candidates if path.is_file()), None)


def _prepare_launch(launch: runs.Launch, explicit: Path | None) -> runs.Launch:
    path = _config_path(explicit, launch)
    if launch.kind != "ad_hoc" and path is None:
        msg = "Configured agents and teams require a config file; pass --config PATH."
        raise runs.RunError(msg, "config_error")
    if not Path(launch.workdir).is_dir():
        msg = f"Workdir is not an existing directory: {launch.workdir}"
        raise runs.RunError(msg)
    return launch if path is None else replace(launch, config_path=str(path), config_digest=load_config(path)[1])


def _start(
    directory: Path,
    launch: runs.Launch,
    request: Request,
    *,
    ephemeral: bool,
    resume: bool,
    detach: bool,
    emit: Emit,
) -> tuple[runs.Run, int]:
    lock = None if ephemeral else try_exclusive_file_lock(directory / "lock")
    if lock is None and not ephemeral:
        msg = f"Session headless:{directory.name} is already running a turn."
        raise runs.RunError(msg, "session_busy", 3)
    with lock if lock is not None else nullcontext():
        turn = runs.read_json(directory / "run.json")["turn"] + 1 if resume else 1
        run = runs.new_run(None if ephemeral else directory, launch, turn)
        if not ephemeral and resume:
            (directory / "turn_request.json").unlink(missing_ok=True)
        new_launch = None if resume else launch
        if detach:
            from mindroom.cli.headless_worker import detach_run  # noqa: PLC0415

            assert lock is not None
            return detach_run(directory, lock, request, run, new_launch=new_launch)
        if not ephemeral:
            runs.publish_start(directory, run, new_launch)
        run = asyncio.run(execute_turn(directory, run, launch, request, emit=emit))
        if not ephemeral and not resume and run["status"] == "rejected":
            runs.discard_session(directory, run)
        return run, runs.run_exit_code(run)


@app.command("run")
def _run(  # noqa: C901 - flat flag validation followed by one dispatch.
    prompt: Annotated[str | None, typer.Argument(help="Prompt text, or '-' to read piped stdin.")] = None,
    *,
    stdin: Annotated[bool, typer.Option("--stdin", help="Append piped stdin to the prompt.")] = False,
    agent: Annotated[str | None, typer.Option("--agent", "-a", help="Configured agent name.")] = None,
    team: Annotated[str | None, typer.Option("--team", "-t", help="Configured team name.")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m", help="Config alias or provider:id.")] = None,
    tools: Annotated[
        list[str] | None,
        typer.Option("--tools", "-T", help="Ad-hoc tools; repeat or comma-separate."),
    ] = None,
    instructions: Annotated[str | None, typer.Option("--instructions", help="Ad-hoc agent instructions.")] = None,
    resume: _Resume = None,
    detach: Annotated[bool, typer.Option("--detach", "-d", help="Run in the background on POSIX.")] = False,
    ephemeral: Annotated[bool, typer.Option("--ephemeral", help="Discard the session on exit.")] = False,
    workdir: Annotated[Path | None, typer.Option("--workdir", "-C", help="Working directory for tools.")] = None,
    minimal: Annotated[bool, typer.Option("--minimal", help="Enable minimal mode for an agent.")] = False,
    local_tools: Annotated[
        bool,
        typer.Option("--local-tools", help="Opt in to running tools without a worker."),
    ] = False,
    goal: Annotated[bool, typer.Option("--goal", help="Enable goal mode for this turn.")] = False,
    max_model_calls: Annotated[int | None, typer.Option("--max-model-calls", help="Positive model call limit.")] = None,
    max_cost_usd: Annotated[
        float | None,
        typer.Option("--max-cost-usd", help="Positive agent cost limit in USD."),
    ] = None,
    timeout: _Timeout = None,
    schema: Annotated[str | None, typer.Option("--schema", help="Inline JSON Schema or a JSON file path.")] = None,
    format_: Annotated[_RunFormat, typer.Option("--format", "-f", help="Output format.")] = _RunFormat.json,
    config: Annotated[Path | None, typer.Option("--config", "-c", help="Use this config file.")] = None,
    storage_path: _Storage = None,
    log_level: Annotated[str, typer.Option("--log-level", help="Stderr log level.")] = "WARNING",
) -> None:
    """Start a turn for a configured agent, team, or standalone agent."""
    with _command(format_, log_level) as output:
        if agent is not None and team is not None:
            msg = "Choose either --agent or --team, not both."
            raise runs.RunError(msg)
        if (agent is not None or team is not None) and (tools is not None or instructions is not None):
            msg = "--tools and --instructions are only for ad-hoc agents."
            raise runs.RunError(msg)
        if resume is not None and (
            any(v is not None for v in (agent, team, model, tools, instructions, workdir, config))
            or minimal
            or local_tools
            or ephemeral
        ):
            msg = (
                "--resume keeps session settings; do not pass target, model, tools, instructions, workdir, config, "
                "--minimal, --local-tools, or --ephemeral."
            )
            raise runs.RunError(msg)
        if detach and (ephemeral or format_ == _RunFormat.ndjson):
            msg = "--detach requires persistent storage, and supports only json or text output."
            raise runs.RunError(msg)
        for value, flag in (
            (timeout, "--timeout"),
            (max_model_calls, "--max-model-calls"),
            (max_cost_usd, "--max-cost-usd"),
        ):
            _positive(value, flag)
        request = Request(
            prompt=_prompt(prompt, stdin),
            goal=goal,
            max_model_calls=max_model_calls,
            max_cost_usd=max_cost_usd,
            timeout=timeout,
            schema=_schema(schema),
            log_level=log_level.upper(),
        )
        root = runs.storage_root(storage_path)
        if resume is not None:
            directory = runs.session_dir(root, resume)
            launch = runs.Launch(**runs.read_json(directory / "session.json"))
        else:
            cwd = (workdir or Path.cwd()).expanduser().resolve()
            launch = runs.Launch(
                kind="team" if team is not None else "agent" if agent is not None else "ad_hoc",
                name=team if team is not None else agent if agent is not None else "agent",
                model=model,
                tools=tuple(part.strip() for item in tools or () for part in item.split(",") if part.strip()),
                instructions=instructions or "",
                workdir=str(cwd),
                minimal=minimal,
                local_tools=local_tools,
                created_at=datetime.now(UTC).isoformat(),
            )
        if launch.kind == "team" and (launch.minimal or launch.model is not None or max_cost_usd is not None):
            msg = "Teams do not support --minimal, --model, or --max-cost-usd."
            raise runs.RunError(msg)

        if resume is None:
            launch = _prepare_launch(launch, config)

        def emit(event: runs.Run) -> None:
            if format_ == _RunFormat.ndjson and event["type"] != "result":
                _write(output, event)

        with TemporaryDirectory(prefix="mindroom-headless-") if ephemeral else nullcontext(None) as temporary:
            if resume is None:
                directory = Path(temporary).resolve() if temporary else runs.session_dir(root)
            state, code = _start(
                directory,
                launch,
                request,
                ephemeral=ephemeral,
                resume=resume is not None,
                detach=detach,
                emit=emit,
            )
        _emit(output, format_, state)
        raise typer.Exit(code)


@app.command("list")
def _list(
    *,
    limit: Annotated[int | None, typer.Option("--limit", "-n", help="Maximum number of sessions to show.")] = 20,
    storage_path: _Storage = None,
    format_: _InspectFormat = _Format.json,
) -> None:
    """List persistent sessions, newest turn first."""
    with _command(format_) as output:
        _positive(limit, "--limit")
        items = runs.list_sessions(runs.storage_root(storage_path), limit=limit)
        if format_ == _Format.json:
            _write(output, {"schema": "mindroom.headless/v1", "sessions": items})
        elif not items:
            typer.echo("No headless sessions found.", err=True)
        else:
            for run in items:
                target = run.get("target")
                label = f"{target['kind']}:{target['name']}" if target else "-"
                line = (
                    f"{run['session_id']} {run['status']} turn={run['turn']} {label} "
                    f"{run.get('model') or '-'} {run.get('started_at') or '-'}"
                )
                print(" ".join(line.splitlines()), file=output, flush=True)


@app.command("status")
def _status(session_id: _SessionID, *, storage_path: _Storage = None, format_: _InspectFormat = _Format.json) -> None:
    """Inspect the latest turn without waiting, regardless of its outcome."""
    with _command(format_) as output:
        _emit(output, format_, runs.status_run(runs.session_dir(runs.storage_root(storage_path), session_id)))


@app.command("wait")
def _wait(
    session_id: _SessionID,
    *,
    timeout: _Timeout = None,
    storage_path: _Storage = None,
    format_: _InspectFormat = _Format.json,
) -> None:
    """Wait for the latest turn and return its exit code."""
    with _command(format_) as output:
        _positive(timeout, "--timeout")
        state, code = runs.wait_run(runs.session_dir(runs.storage_root(storage_path), session_id), timeout)
        _emit(output, format_, state)
        raise typer.Exit(code)


@app.command("cancel")
def _cancel(session_id: _SessionID, *, storage_path: _Storage = None, format_: _InspectFormat = _Format.json) -> None:
    """Interrupt the active turn or return the finished turn's result."""
    with _command(format_) as output:
        state, code = runs.cancel_run(runs.session_dir(runs.storage_root(storage_path), session_id))
        _emit(output, format_, state)
        raise typer.Exit(code)
