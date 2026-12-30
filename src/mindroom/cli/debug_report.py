"""`mindroom debug-report`: collect the backend side of a MindRoom Chat bug report.

The config is only read: it is parsed with its includes, never migrated or written, and only the settings this
command uses are validated.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path  # noqa: TC003 - typer resolves the command's annotations at runtime.
from typing import TYPE_CHECKING, Any

import typer

from mindroom.cli.config import activate_cli_runtime
from mindroom.constants import llm_request_log_dir, resolve_session_state_root

if TYPE_CHECKING:
    from typing import NoReturn

    from mindroom.cli.debug_report_collection import DebugReportSources
    from mindroom.constants import RuntimePaths

__all__ = ["debug_report"]

_BUG_REPORT_TYPE = "io.mindroom.bug_report"


def _fail(message: str) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(1)


def _read_report(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    # UnicodeDecodeError, JSONDecodeError, and the integer digit limit are ValueErrors; deep nesting is a RecursionError.
    except (OSError, ValueError, RecursionError) as exc:
        _fail(f"cannot read {path}: {exc}")
    if not isinstance(data, dict) or data.get("type") != _BUG_REPORT_TYPE or not _has_valid_shape(data):
        _fail(f"{path} is not a MindRoom Chat bug report.")
    return data


def _has_valid_shape(report: dict[str, Any]) -> bool:
    """Return whether `target` is an object and `events` a list of objects, the shape `collect_ids` reads."""
    target, events = report.get("target"), report.get("events")
    return (target is None or isinstance(target, dict)) and (
        events is None or (isinstance(events, list) and all(isinstance(entry, dict) for entry in events))
    )


def _read_config_source(runtime_paths: RuntimePaths, *, require_config: bool) -> tuple[dict[str, Any], str | None]:
    """Parse the config file with its includes, without validating, migrating, or writing it.

    Loading the full config can persist an access migration, and inspecting an install must not rewrite its config.
    Only settings used by the report are validated. A missing config means default locations; if it is unreadable,
    the second value explains why there is no config from which to select a database.
    """
    import yaml  # noqa: PLC0415

    from mindroom.config.yaml_includes import load_yaml_config_source  # noqa: PLC0415

    path = runtime_paths.config_path
    try:
        try:
            path.stat()
        except FileNotFoundError:
            if require_config:
                _fail(f"config file not found: {path}")
            typer.echo(f"Note: no config at {path}; using default storage locations.", err=True)
            return {}, None
        data, _files = load_yaml_config_source(path)
    except (yaml.YAMLError, OSError, UnicodeError) as exc:
        # Parser errors can include the offending config line, including connection details.
        reason = type(exc).__name__
    else:
        if isinstance(data, dict):
            return data, None
        reason = "not a mapping"
    typer.echo(f"Warning: {path} could not be read; LLM request logs use the default directory.", err=True)
    return {}, f"config could not be read: {reason}"


def _llm_request_log_dir(config_source: dict[str, Any], storage_root: Path) -> Path:
    """Return the directory the runtime writes LLM request logs to, from the raw config's ``debug`` section."""
    debug = config_source.get("debug")
    configured = debug.get("llm_request_log_dir") if isinstance(debug, dict) else None
    return llm_request_log_dir(configured if isinstance(configured, str) else None, storage_root)


def _resolve_sources(runtime_paths: RuntimePaths, *, require_config: bool = False) -> DebugReportSources:
    from mindroom.cli.debug_report_collection import DebugReportSources  # noqa: PLC0415
    from mindroom.config.database import (  # noqa: PLC0415
        DatabaseDefaultsConfig,
        StoreDatabaseConfig,
        resolve_database_target,
    )
    from mindroom.config.matrix import EventJournalConfig  # noqa: PLC0415
    from mindroom.database_runtime import get_pinned_database_settings  # noqa: PLC0415

    storage_root = runtime_paths.storage_root
    config_source, config_error = _read_config_source(runtime_paths, require_config=require_config)
    journal_error = config_error
    journal_postgres_url: str | None = None
    if journal_error is None:
        try:
            journal = EventJournalConfig.model_validate(config_source.get("event_journal") or {})
            if journal.backend == "postgres":
                journal_postgres_url = journal.resolve_postgres_database_url(runtime_paths)
        except ValueError as exc:
            # An invalid section (pydantic's ValidationError is a ValueError), or a URL that lives in the service's
            # environment rather than this one.
            # Reading the SQLite file instead could show the wrong database, so the journal sources report the error.
            journal_error = str(exc)
    session_storage = None
    session_error = None
    pinned = get_pinned_database_settings(runtime_paths)
    if pinned is not None:
        session_storage = pinned.session_storage
    elif config_error is not None:
        session_error = config_error
    elif (raw_session := config_source.get("session_storage")) is not None:
        raw_database = config_source.get("database")
        try:
            session_storage = resolve_database_target(
                DatabaseDefaultsConfig.model_validate({} if raw_database is None else raw_database),
                StoreDatabaseConfig.model_validate(raw_session),
                runtime_paths,
                "session_storage",
            )
        except ValueError:
            # Validation errors can quote authored connection details. Do not include them in the report.
            session_error = "PostgreSQL session storage configuration could not be resolved"
    session_root = storage_root
    if session_error is None and (session_storage is None or session_storage.backend == "sqlite"):
        try:
            session_root = resolve_session_state_root(storage_root, runtime_paths)
        except (OSError, RuntimeError, ValueError) as exc:
            # A rejected SQLite path must not cause the report to read from the primary volume instead.
            session_error = str(exc)
    return DebugReportSources(
        storage_root=storage_root,
        session_root=session_root,
        journal_postgres_url=journal_postgres_url,
        llm_request_log_dir=_llm_request_log_dir(config_source, storage_root),
        journal_error=journal_error,
        session_storage=session_storage,
        session_error=session_error,
    )


def _summarize(name: str, source: dict[str, Any]) -> str:
    line = f"{name}: {source['status']}, {len(source['items'])} items"
    if source["error"]:
        line += f" ({source['error']})"
    return line


def debug_report(
    report: Path | None = typer.Argument(  # noqa: B008
        None,
        help="MindRoom Chat bug report JSON, as attached to a Report a bug message.",
    ),
    event: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--event",
        "-e",
        help=(
            "Matrix event ID; repeatable. Conversation-wide sources (stored runs, deliveries) "
            "need --room/--thread, or a report file."
        ),
    ),
    room: str | None = typer.Option(None, "--room", "-r", help="Matrix room ID."),
    thread: str | None = typer.Option(None, "--thread", "-t", help="Thread root event ID."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Use this config file path."),  # noqa: B008
    storage_path: Path | None = typer.Option(  # noqa: B008
        None,
        "--storage-path",
        "-s",
        help="Base directory for persistent MindRoom data.",
    ),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write the JSON here instead of stdout."),  # noqa: B008
) -> None:
    """Collect what MindRoom stored about a reported conversation, as JSON."""
    # CLI help does not need Zstandard.
    from mindroom.cli.debug_report_collection import build_debug_report, collect_ids  # noqa: PLC0415

    ids = collect_ids(
        _read_report(report) if report is not None else None,
        event_ids=event or (),
        room_id=room,
        thread_id=thread,
    )
    if ids.is_empty():
        _fail("pass a bug report file or at least one of --event, --room, --thread.")
    runtime_paths = activate_cli_runtime(path=config_path, storage_path=storage_path)
    sources = _resolve_sources(runtime_paths, require_config=config_path is not None)
    document = build_debug_report(sources, ids, generated_at=datetime.now(UTC).isoformat())
    # ASCII escaping is lossless: a stored lone surrogate stays its exact \udXXX escape instead of failing to encode.
    text = json.dumps(document, indent=2, default=str)
    if output is None:
        typer.echo(text)
    else:
        output.write_text(text + "\n", encoding="utf-8")
    for name, source in document["sources"].items():
        typer.echo(_summarize(name, source), err=True)
    typer.echo(f"storage root: {sources.storage_root}", err=True)
