"""Configure and execute one headless CLI turn under its owner's storage scope."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from mindroom.cli.headless_runs import Launch, Run, RunError, write_json

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from typing import TextIO

    from mindroom.headless import EventHandler, HeadlessResult, HeadlessSession

__all__ = ["Emit", "Request", "execute_turn", "load_config", "provider_model"]

type Emit = Callable[[Run], None]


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
    config_path: Path | None
    workdir: str
    session_id: str | None


class _TurnOptions(TypedDict):
    on_event: EventHandler
    schema: dict[str, Any] | None
    goal: bool
    max_model_calls: int | None


def load_config(path: Path) -> tuple[Run, str]:
    """Read the YAML include tree and fingerprint exactly the bytes it supplied."""
    from yaml import MarkedYAMLError, YAMLError  # noqa: PLC0415

    from mindroom.config.yaml_includes import (  # noqa: PLC0415
        load_yaml_config_source_with_digests,
        source_files_fingerprint,
    )

    try:
        source = path.resolve()
        raw, digests, _ = load_yaml_config_source_with_digests(source)
    except (OSError, UnicodeError, YAMLError) as exc:
        detail = exc.problem if isinstance(exc, MarkedYAMLError) else str(exc)
        msg = f"Cannot read config {path}: {detail}."
        raise RunError(msg, "config_error") from exc
    return raw, source_files_fingerprint(source, digests)


def _section(raw: Run, key: str) -> Run:
    section = raw.setdefault(key, {})
    if not isinstance(section, dict):
        msg = f"Config section {key!r} must be a mapping."
        raise RunError(msg, "config_error")
    return section


def provider_model(reference: str) -> dict[str, str] | None:
    """Parse a supported provider ID without interpreting config aliases."""
    from mindroom.providers.names import PROVIDER_ROUTES, provider_route  # noqa: PLC0415

    provider, _, model_id = reference.partition(":")
    if model_id.strip() and provider_route(provider) in PROVIDER_ROUTES:
        return {"provider": provider, "id": model_id}
    return None


def _add_synthetic_model(models: Run, model: Run) -> str:
    alias = "headless_cli"
    while alias in models:
        alias += "_"
    models[alias] = model
    return alias


def _disable_implicit_compaction(raw: Run, agent: Run) -> None:
    defaults = raw.get("defaults", {})
    if not isinstance(defaults, dict):
        return
    default = defaults.get("compaction", {})
    override = agent.get("compaction")
    if default is None and override is None:
        return
    # A null agent block inherits defaults, but model: null clears the inherited summary model.
    default = {} if default is None else default
    override = {} if override is None else override
    if isinstance(default, dict) and isinstance(override, dict) and override.get("model", default.get("model")) is None:
        agent["compaction"] = {**override, "enabled": False}


def _turn_config(launch: Launch, raw: Run) -> Run:
    from mindroom._headless_config import build_ad_hoc_agent_config  # noqa: PLC0415
    from mindroom.config.models import split_model_reference  # noqa: PLC0415
    from mindroom.config.tool_aliases import canonical_tool_names  # noqa: PLC0415

    tools = canonical_tool_names(list(launch.tools))
    if launch.kind == "ad_hoc" or launch.model is not None:
        models = _section(raw, "models")
        reference = "default" if launch.model is None else launch.model
        name, level = split_model_reference(reference)
        alias: str | None
        if reference in models or (level is not None and name in models):
            alias = reference
            name = reference if reference in models else name
            model = _section(models, name)
        elif (synthetic_model := provider_model(reference)) is not None:
            model = synthetic_model
            alias = None
        else:
            msg = "Specify --model as an exact config alias or provider:id (for example ollama:llama3:8b)."
            raise RunError(msg, "model_error")
        unwindowed_override = launch.kind == "agent" and alias is None
        if launch.kind == "ad_hoc":
            policy = {key: raw[key] for key in ("ai_policy",) if key in raw}
            raw = build_ad_hoc_agent_config(model, "", launch.instructions, tools, requester_id=None)
            raw.update(policy)
            if alias is not None:
                raw["models"] = models
                raw["router"] = {"model": name}
        elif alias is None:
            alias = _add_synthetic_model(models, model)
        if alias is not None and launch.name in (agents := _section(raw, "agents")):
            agent = _section(agents, launch.name)
            agent["model"] = alias
            if unwindowed_override:
                _disable_implicit_compaction(raw, agent)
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


@asynccontextmanager
async def _session_storage(store: Path) -> AsyncIterator[None]:
    from mindroom._headless_config import isolate_session_storage  # noqa: PLC0415
    from mindroom.providers.live_sessions import temporary_storage_live_sessions  # noqa: PLC0415
    from mindroom.runtime_env_policy import CONTROL_STATE_PATH_ENV  # noqa: PLC0415

    if store.is_symlink():
        msg = "Headless session store must not be a symbolic link."
        raise RunError(msg)
    store.mkdir(mode=0o700, exist_ok=True)
    previous = os.environ.get(CONTROL_STATE_PATH_ENV)
    os.environ[CONTROL_STATE_PATH_ENV] = str(store / "control_state")
    try:
        with isolate_session_storage():
            async with temporary_storage_live_sessions(store):
                yield
    finally:
        if previous is None:
            os.environ.pop(CONTROL_STATE_PATH_ENV, None)
        else:
            os.environ[CONTROL_STATE_PATH_ENV] = previous


def _result_fields(result: HeadlessResult) -> Run:
    from mindroom.constants import AI_RUN_METADATA_KEY  # noqa: PLC0415

    metadata = result.run_metadata.get(AI_RUN_METADATA_KEY, {})
    model = metadata.get("model", {})
    cost = metadata.get("cost", {})
    billed = [Decimal(str(cost[key])) for key in ("usd", "subagents_usd", "workflows_usd") if key in cost]
    # The SDK may flag an unpriced model during budget setup, before it makes any calls.
    cost_unknown = result.model_calls > 0 and (
        not billed
        or bool(metadata.get("cost_unknown"))
        or bool(result.run_metadata.get("run_cost_budget", {}).get("cost_unknown"))
    )
    return {
        "ok": result.completed and not result.failed and result.stop_reason == "completed",
        "stop_reason": result.stop_reason,
        "text": result.text,
        "parsed": result.parsed,
        "model": model.get("display_name") or model.get("id") or model.get("config"),
        "usage": metadata.get("usage"),
        "cost_usd": float(sum(billed)) if billed else None,
        "cost_unknown": cost_unknown,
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


def _error_fields(exc: Exception, *, starting: bool) -> Run:
    from pydantic import ValidationError  # noqa: PLC0415

    from mindroom._headless_config import HeadlessConfigError  # noqa: PLC0415
    from mindroom.mcp.errors import MCPConnectionError  # noqa: PLC0415
    from mindroom.redaction import redact_sensitive_text  # noqa: PLC0415

    rejected = starting and isinstance(exc, (ValueError, MCPConnectionError, OSError))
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
) -> Run:
    """Execute and settle a turn under the caller's lock (or in a private temporary directory)."""
    start = time.monotonic()
    session: HeadlessSession | None = None
    result: HeadlessResult | None = None
    partial: list[str] = []

    def publish() -> None:
        if run["session_id"] is not None:
            write_json(directory / "run.json", run)

    event_path, name = run["events_path"], launch.name
    with _private_events(event_path) if event_path else nullcontext() as events:

        def event(record: Run) -> None:
            if events is not None:
                print(json.dumps(record, allow_nan=False), file=events, flush=True)
            emit(record)

        def running() -> None:
            run["status"] = "running"
            publish()
            fields = ("schema", "session_id", "turn", "target", "started_at")
            event({"type": "run_started", **{k: run[k] for k in fields}})

        with _interruptions(request.timeout, lambda: session is not None and session.interrupt()) as stop_reason:
            run["pid"] = os.getpid()
            publish()
            try:
                from mindroom import headless as sdk  # noqa: PLC0415
                from mindroom._headless_gateway import bind_turn_readiness, bind_turn_result  # noqa: PLC0415

                # Let the loop read the signal wakeup pipe and run its callback before starting the turn.
                await asyncio.sleep(0.001)
                event_types = {
                    sdk.HeadlessTextDelta: "text_delta",
                    sdk.HeadlessToolStarted: "tool_started",
                    sdk.HeadlessToolProgress: "tool_progress",
                    sdk.HeadlessToolCompleted: "tool_completed",
                }

                def remember_result(value: object) -> None:
                    nonlocal result
                    assert isinstance(value, sdk.HeadlessResult)
                    result = value

                async def observe(item: sdk.HeadlessEvent) -> None:
                    if isinstance(item, sdk.HeadlessTextDelta) and item.member is None:
                        partial.append(("\n\n" if item.separate and partial else "") + item.text)
                    if kind := event_types.get(type(item)):
                        event({"type": kind, **asdict(item)})

                config_path = Path(launch.config_path) if launch.config_path else None
                raw, digest = load_config(config_path) if config_path else ({}, None)
                if digest != launch.config_digest:
                    run["warnings"].append("Config has changed; using the current config for this turn.")
                config = _turn_config(launch, raw)
                store = directory / "store"
                options = _SessionOptions(
                    storage=store,
                    config_path=config_path,
                    workdir=launch.workdir,
                    session_id=run["session_id"],
                )
                turn = _TurnOptions(
                    on_event=observe,
                    schema=request.schema,
                    goal=request.goal,
                    max_model_calls=request.max_model_calls,
                )
                with bind_turn_readiness(running), bind_turn_result(remember_result):
                    async with _session_storage(store):
                        if launch.kind == "team":
                            result = await sdk.run_team(config, team=name, prompt=request.prompt, **options, **turn)
                        else:
                            api = sdk.HeadlessSession(config, agent=name, minimal=launch.minimal, **options)
                            async with api as session:
                                result = await session.send(request.prompt, max_cost_usd=request.max_cost_usd, **turn)
                run.update(_result_fields(result), status="finished")
            except (asyncio.CancelledError, KeyboardInterrupt):
                fields = (
                    _result_fields(result)
                    if result is not None
                    else {"text": "".join(partial), "stop_reason": "interrupted"}
                )
                run.update(fields, status="finished")
            except Exception as exc:  # Turn failures must settle the journal before releasing ownership.
                run.update(_error_fields(exc, starting=run["status"] == "starting"))
            if (result is None or result.stop_reason == "interrupted") and (
                (why := stop_reason()) or run["stop_reason"] == "interrupted"
            ):
                why = why or "interrupted"
                run.update(ok=False, stop_reason=why, error={"type": why, "message": f"Turn {why}."})
            run["duration_seconds"] = round(time.monotonic() - start, 3)
            publish()
            event({"type": "result", **run})
    return run
