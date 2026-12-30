"""Exercise detached runs with the real turn driver, scripted provider, and SQLite."""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from shlex import quote
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import httpx
import pytest

from mindroom import detached_run, response_turn
from mindroom.ai_runtime import EMPTY_RESPONSE_NOTICE
from mindroom.api import run_approvals, run_service
from mindroom.api.app_state import app_state
from mindroom.api.openai_compat import api_execution_identity, current_config
from mindroom.api.run_service import RunService
from mindroom.budgets.monitor import BudgetMonitor, budget_model
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.memory import MemoryConfig
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import resolve_runtime_paths
from mindroom.event_journal.api_runs import ApiRunStore
from mindroom.event_journal.store import EventJournalStore
from mindroom.hooks.decorators import hook
from mindroom.llm.errors import QUOTA_EXHAUSTED, ProviderError
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelIdentity, TextDelta, ToolCallReady, TurnCompleted
from mindroom.llm.runs import (
    PROVIDER_CALLS_INCOMPLETE,
    RUN_SETUP_CANCELLED,
    RunRecord,
    RunRequirement,
    RunStatus,
    ToolExecution,
    joined_texts,
)
from mindroom.llm.usage import ProviderCall, RunMetrics
from mindroom.prompts import SUBAGENT_RESTART_CONTINUATION_PROMPT
from mindroom.providers import registry as provider_registry
from mindroom.response_turn import PausedAttempt
from mindroom.run_metadata_keys import MATRIX_SOURCE_EVENT_IDS_METADATA_KEY, PRIOR_USAGE_BY_RUN_METADATA_KEY
from mindroom.run_storage import TerminalRecord
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.store import ConversationStore, persist_to
from mindroom.session_storage.types import ConversationSession
from mindroom.shell import policy as shell_policy
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.context_scope import current_tool_call
from mindroom.tool_system.tool_function import ToolGate
from mindroom.usage.turn import predecessor_run_ids
from tests.api.conftest import publish_api_config
from tests.budget_helpers import budget_monitor_with_spend, set_month_spend
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.providers.golden_support import pipeline_provider
from tests.runtime_fakes import openai_compat_app
from tests.scripted_agent_helpers import PROBE_TOOL, ProbeTools, raising, registered_probe_tools, registered_toolkit
from tests.support.plugins import publish_hook_plugin
from tests.support.sessions import persist_session
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from fastapi import FastAPI

    from mindroom.api.run_service import LiveRun
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.api_runs import ApiRun, EndState
    from mindroom.hooks.context import AfterAnswerContext, BeforeRequestContext
    from mindroom.llm.provider import ModelRequest, StreamEvent
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.tool_system.tool_function import ToolFunction


IDENTITY = ModelIdentity(id="test-model", provider="Ollama")


def keyed_paths(tmp_path: Path) -> RuntimePaths:
    """Bind the HTTP fixture key to the requester whose budget the turns settle."""
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={
            "OPENAI_COMPAT_API_KEYS": "fixture-key",
            "OPENAI_COMPAT_API_KEY_REQUESTERS": json.dumps({"fixture-key": PERSON}),
        },
    )


def run_config() -> Config:
    """A detached agent on a priced test model, with an inline test tool."""
    return Config(
        memory=MemoryConfig(backend="none"),
        agents={"general": AgentConfig(display_name="General", tools=[PROBE_TOOL])},
        models={"default": ModelConfig(provider="ollama", id="test-model", pricing=ModelPricing(input=1, output=2))},
    )


@asynccontextmanager
async def api_run_runtime(
    root: Path,
    paths: RuntimePaths,
    *,
    app: FastAPI | None = None,
    config: Config | None = None,
) -> AsyncIterator[tuple[FastAPI, EventJournalStore, RunService]]:
    """Own the app, journal and service without starting the service before a test is ready."""
    app = openai_compat_app(paths) if app is None else app
    publish_api_config(app, run_config() if config is None else config)
    store = EventJournalStore.open_sqlite(root / "journal.sqlite3")
    service = RunService(app, paths, store.api_runs)
    try:
        yield app, store, service
    finally:
        await service.close()
        await store.close()


async def wait_ended(store: ApiRunStore, row: ApiRun) -> ApiRun:
    """Poll the journal until the task settles the run, with a deadline for failures."""
    async with asyncio.timeout(8):
        while (run := await store.get(row.id, row.caller)) is not None:
            if run.ended_at is not None:
                return run
            await asyncio.sleep(0.01)
    raise AssertionError


@pytest.mark.asyncio
@pytest.mark.parametrize("priced", [True, False], ids=["priced", "unpriced"])
async def test_service_runs_one_agent_and_records_its_answer_and_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    priced: bool,
) -> None:
    """An independent task produces numbered messages and tool events, and settles the bill once."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    model = ScriptedModel(
        [
            calls(tool_call("read_file", "a", path="note"), content="I will read it. ", metrics=usage(100, 20)),
            answer("All done.", usage(200, 30)),
        ],
        identity=IDENTITY,
    )
    install_model_providers(monkeypatch, {"default": pipeline_provider(model)})
    config = run_config()
    if not priced:
        config.models["default"].pricing = None
    config.budgets = BudgetsConfig(fallback_model="default")
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    set_month_spend(monitor, {})
    app = openai_compat_app(paths, budget_monitor=monitor)
    async with api_run_runtime(tmp_path, paths, app=app, config=config) as (_, store, service):
        with registered_probe_tools():
            await service.start()
            row, created = await service.submit(PERSON, PERSON, "key", "general", "Read the note")
            assert created
            live = service.live(row.id)
            assert live is not None
            await asyncio.wait_for(live.task, 8)
            assert monitor._spend_usd(PERSON) == pytest.approx(0.0004 if priced else 0.0)
            assert not monitor._wake.is_set()
            ended = await wait_ended(store.api_runs, row)
            assert ended.state == "completed", ended.error
            assert ended.output == "I will read it.\n\nAll done."
            assert ended.cost_usd == (pytest.approx(0.0004) if priced else None)
            events = await store.api_runs.events(row.id, 0)
            assert [event.kind for event in events] == ["message", "tool_started", "tool_finished", "message", "ended"]
            assert [event.number for event in events] == list(range(1, 6))
            call_id = events[1].data["call_id"]
            assert events[1].data == {"call_id": call_id, "tool": "read_file", "arguments": "path=note"}
            assert events[2].data == {
                "call_id": call_id,
                "tool": "read_file",
                "failed": False,
                "result": "contents of note",
            }


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["run", "json", "sse"])
@pytest.mark.parametrize("used_rate_changes", [False, True], ids=["unused-rate", "used-rate"])
async def test_fresh_api_turn_enforces_live_rates_after_reload_before_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    used_rate_changes: bool,
) -> None:
    """The next request uses live rates even when a completed reload scan missed the held request."""
    paths = keyed_paths(tmp_path)
    config = run_config()
    config.agents["general"].access = ResponderAccessConfig(users=[PERSON])
    config.agents["general"].tools = []
    config.models["fallback"] = ModelConfig(provider="ollama", id="fallback")
    config.budgets = BudgetsConfig(monthly_limit_usd=0.10, fallback_model="fallback")
    if not used_rate_changes:
        config.models["default"].pricing = ModelPricing(input=10, output=20)
    repriced = config.model_copy(deep=True)
    repriced.models["default" if used_rate_changes else "fallback"].pricing = ModelPricing(input=10, output=20)
    dispatched, release = asyncio.Event(), asyncio.Event()

    async def hold_usage() -> None:
        dispatched.set()
        await release.wait()

    primary = ScriptedModel(
        [
            [Await(hold_usage), *answer("Metered.", usage(10_000, 1_000), chunk=32)],
            answer("Wrong primary.", usage(1, 0), chunk=32),
        ],
        identity=IDENTITY,
    )
    fallback = ScriptedModel(
        [answer("Fallback.", usage(1, 0), chunk=32)],
        identity=ModelIdentity(id="fallback", provider="Ollama"),
    )
    install_model_providers(
        monkeypatch,
        {"default": pipeline_provider(primary), "fallback": pipeline_provider(fallback)},
    )
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: current_config(app, paths))
    app = openai_compat_app(paths, budget_monitor=monitor)
    async with (
        api_run_runtime(tmp_path, paths, app=app, config=config) as (_, _, service),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client,
    ):
        await service.start()

        async def invoke() -> tuple[str, float | None]:
            if route == "run":
                row, _ = await service.submit(PERSON, PERSON, None, "general", "Work")
                live = service.live(row.id)
                assert live is not None
                await live.task
                ended = await wait_ended(service.store, row)
                assert ended.state == "completed", ended.error
                assert ended.output is not None
                return ended.output, ended.cost_usd
            response = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer fixture-key"},
                json={"model": "general", "messages": [{"role": "user", "content": "Work"}], "stream": route == "sse"},
            )
            assert response.status_code == 200, response.text
            return response.text, None

        async with asyncio.TaskGroup() as tasks:
            first = tasks.create_task(invoke())
            await asyncio.wait_for(dispatched.wait(), 8)
            publish_api_config(app, repriced)
            await monitor._scan(requested=True)
            assert monitor.spend_ready_for(repriced)
            assert monitor._spend_usd(PERSON) == 0.0
            release.set()
        output, public_cost = first.result()
        assert "Metered." in output
        if route == "run":
            assert public_cost == pytest.approx(0.012 if used_rate_changes else 0.12)
        immediate_spend = monitor._spend_usd(PERSON)
        assert "Fallback." in (await invoke())[0]
        assert immediate_spend == pytest.approx(0.12)
        assert not monitor._wake.is_set()
        assert (len(primary.requests), len(fallback.requests)) == (1, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("priced", [True, False], ids=["priced", "unpriced"])
async def test_service_shutdown_leaves_run_and_restart_carries_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    priced: bool,
) -> None:
    """Shutting down leaves work to the next owner; the first tool and its spend are retained."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    held = asyncio.Event()

    async def wait() -> None:
        held.set()
        await asyncio.Event().wait()

    first = ScriptedModel(
        [
            calls(tool_call("read_file", "a", path="note"), content="I will read it.", metrics=usage(100, 20)),
            [Await(wait)],
        ],
        identity=IDENTITY,
    )
    install_model_providers(monkeypatch, {"default": first})
    config = run_config()
    config.models["default"].pricing = config.models["default"].pricing if priced else None
    config.budgets = BudgetsConfig(fallback_model="default")
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    async with api_run_runtime(
        tmp_path,
        paths,
        app=openai_compat_app(paths, budget_monitor=monitor),
        config=config,
    ) as (app, store, original):
        resumed = RunService(app, paths, store.api_runs)
        with registered_probe_tools():
            await original.start()
            row, _ = await original.submit(PERSON, PERSON, None, "general", "Read the note")
            await asyncio.wait_for(held.wait(), 8)
            await original.close()
            stopped = await store.api_runs.get(row.id, row.caller)
            assert stopped is not None
            assert stopped.state == "running"
            next_model = ScriptedModel([answer("All done.", usage(200, 30))], identity=IDENTITY)
            install_model_providers(monkeypatch, {"default": next_model})
            await monitor._scan(requested=True)
            before_recovery = 0.00014 if priced else 0.0
            assert monitor._spend_usd(PERSON) == pytest.approx(before_recovery)
            await resumed.start()
            live = resumed.live(row.id)
            assert live is not None
            await asyncio.wait_for(live.task, 8)
            ended = await wait_ended(store.api_runs, row)
            assert monitor._spend_usd(PERSON) == pytest.approx(before_recovery)
            assert monitor._wake.is_set()
            await monitor._scan(requested=True)
            assert monitor._spend_usd(PERSON) == pytest.approx(0.0004 if priced else 0.0)
            assert ended.state == "completed", ended.error
            assert ended.restarts == 1
            assert ended.output == "I will read it.\n\nAll done."
            assert ended.cost_usd == (pytest.approx(0.0004) if priced else None)
            events = await store.api_runs.events(row.id, 0)
            assert [event.kind for event in events] == [
                "message",
                "tool_started",
                "tool_finished",
                "restarted",
                "message",
                "ended",
            ]
            assert events[3].data == {"unknown_calls": []}
            assert joined_texts([event.data["text"] for event in events if event.kind == "message"]) == ended.output
            prompt = next_model.requests[0].messages[-1].get_content_string()
            instruction = prompt.split("\n\n", 1)[0]
            assert instruction.startswith(f"{SUBAGENT_RESTART_CONTINUATION_PROMPT} It already made")
            assert "do not call a finished tool with side effects again" in instruction
            assert "a read-only call whose shortened result is not enough may run again" in instruction
        await resumed.close()


def _unreadable_predecessors(*_args: object, **_kwargs: object) -> None:
    msg = "Predecessor usage ledger unavailable"
    raise OSError(msg)


@pytest.mark.asyncio
@pytest.mark.parametrize("saved", [False, True], ids=["continue", "saved-answer"])
async def test_running_takeover_settles_exact_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    saved: bool,
) -> None:
    """A finished dispatch is priced immediately by the new owner, with or without a terminal answer."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = run_config()
    config.models["fallback"] = ModelConfig(provider="ollama", id="fallback")
    config.budgets = BudgetsConfig(monthly_limit_usd=0.4, fallback_model="fallback")
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    await monitor._scan(requested=True)
    app = openai_compat_app(paths, budget_monitor=monitor)
    first = ScriptedModel(
        [answer("Done.", usage(500_000, 0))]
        if saved
        else [calls(tool_call("read_file", "a", path="note"), metrics=usage(250_000, 0))],
        identity=IDENTITY,
    )
    next_model = ScriptedModel(
        [answer("Done.", usage(250_000, 0)), answer("Unexpected primary.", usage(0, 0))],
        identity=IDENTITY,
    )
    fallback = ScriptedModel(
        [answer("Fallback.", usage(0, 0))],
        identity=ModelIdentity(id="fallback", provider="Ollama"),
    )
    held = _hold_running_takeover(monkeypatch, first, saved=saved)
    install_model_providers(monkeypatch, {"default": pipeline_provider(first)})
    async with (
        api_run_runtime(tmp_path, paths, app=app, config=config) as (_, journal, original),
        AsyncExitStack() as stack,
    ):
        with registered_probe_tools():
            await original.start()
            row, _ = await original.submit(PERSON, PERSON, None, "general", "Read the note")
            await asyncio.wait_for(held.wait(), 8)
            await original.close()
            if not saved:
                await monitor._scan(requested=True)
                assert monitor._spend_usd(PERSON) == pytest.approx(0.25)
            install_model_providers(monkeypatch, {"default": pipeline_provider(next_model), "fallback": fallback})
            resumed = RunService(app, paths, journal.api_runs)
            stack.push_async_callback(resumed.close)
            await resumed.start()
            live = resumed.live(row.id)
            assert live is not None
            await asyncio.wait_for(live.task, 8)
            ended = await wait_ended(resumed.store, row)
            assert (ended.output, ended.restarts) == ("Done.", 1)
            assert ended.cost_usd == pytest.approx(0.5)
            assert len(next_model.requests) == (0 if saved else 1)
            await _assert_fallback_dispatch(resumed)
            assert monitor._spend_usd(PERSON) == pytest.approx(0.5)
            await monitor._scan(requested=True)
            assert monitor._spend_usd(PERSON) == pytest.approx(0.5)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["verified-zero", "after-paid-empty-retry", "before-request", "unknown"])
async def test_running_takeover_after_predispatch_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """An interruption before dispatch does not delay enforcement after a metered continuation."""
    retry = mode in {"after-paid-empty-retry", "before-request"}
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = run_config()
    config.models["fallback"] = ModelConfig(provider="ollama", id="fallback")
    config.budgets = BudgetsConfig(monthly_limit_usd=0.10, fallback_model="fallback")
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    app = openai_compat_app(paths, budget_monitor=monitor)
    steps = [answer("", usage(10_000, 0))] if retry else []
    primary = ScriptedModel(
        [*steps, answer("Done.", usage(120_000, 0)), answer("Primary.", usage(0, 0))],
        identity=IDENTITY,
    )
    fallback = ScriptedModel(
        [answer("Fallback.", usage(0, 0)), answer("Fallback.", usage(0, 0))],
        identity=ModelIdentity(id="fallback", provider="Ollama"),
    )
    install_model_providers(monkeypatch, {"default": pipeline_provider(primary), "fallback": fallback})
    held = _hold_predispatch(monkeypatch, config, paths, primary, mode=mode, retry=retry)
    async with (
        api_run_runtime(tmp_path, paths, app=app, config=config) as (_, journal, original),
        AsyncExitStack() as stack,
    ):
        with registered_probe_tools():
            await original.start()
            row, _ = await original.submit(PERSON, PERSON, None, "general", "Read the note")
            await asyncio.wait_for(held.wait(), 8)
            await original.close()
            assert len(primary.requests) == int(retry)
            identity = api_execution_identity(row.agent, row.requester_id, row.session_id, paths)

            marked = await detached_run.with_agent_store(
                identity,
                config,
                paths,
                lambda store, sid: _predispatch_checkpoint(store, sid, int(retry), mode == "unknown"),
            )
            await monitor._scan(requested=True)
            booked = 0.01 if retry else 0.0
            assert monitor._spend_usd(PERSON) == pytest.approx(booked)
            resumed = RunService(app, paths, journal.api_runs)
            stack.push_async_callback(resumed.close)
            await resumed.start()
            ended = await wait_ended(resumed.store, row)
            assert (ended.output, ended.restarts) == ("Done.", 1)
            assert ended.cost_usd == pytest.approx(booked + 0.12)
            immediate = monitor._spend_usd(PERSON)
            wake = monitor._wake.is_set()
            followup, _ = await resumed.submit(PERSON, PERSON, None, "general", "Follow up")
            result = await wait_ended(resumed.store, followup)
            if mode == "unknown":
                assert (immediate, result.output, wake) == (0.0, "Primary.", True)
            else:
                assert (immediate, result.output, wake) == (pytest.approx(booked + 0.12), "Fallback.", False)
            assert marked
            await monitor._scan(requested=True)
            assert monitor._spend_usd(PERSON) == pytest.approx(booked + 0.12)
            await _assert_fallback_dispatch(resumed)


def _hold_predispatch(
    monkeypatch: pytest.MonkeyPatch,
    config: Config,
    paths: RuntimePaths,
    primary: ScriptedModel,
    *,
    mode: str,
    retry: bool,
) -> asyncio.Event:
    held = asyncio.Event()

    async def hold(*_args: object) -> None:
        if not held.is_set() and (not retry or primary.requests):
            held.set()
            await asyncio.Future()

    if mode == "before-request":

        @hook("turn:before_request", agents=["general"])
        async def wait_for_shutdown(_ctx: BeforeRequestContext) -> None:
            await hold()

        publish_hook_plugin(config, paths, "hold-before-request", [wait_for_shutdown])
    else:
        monkeypatch.setattr("mindroom.agent_loop.run.connect_toolkits", hold)
    return held


def _predispatch_checkpoint(store: ConversationStore, session_id: str, started: int, omit_evidence: bool) -> bool:
    [record] = store.list_runs(session_id)
    assert record.status is RunStatus.cancelled
    assert record.model_calls == started
    assert not record.provider_calls
    metadata = dict(record.metadata or {})
    marked = metadata.pop(RUN_SETUP_CANCELLED, None) == record.run_id
    if omit_evidence:
        session = store.load_session(session_id)
        assert session is not None
        store.save_interrupted_record(session, replace(record, metadata=metadata))
    return marked


def _hold_running_takeover(monkeypatch: pytest.MonkeyPatch, first: ScriptedModel, *, saved: bool) -> asyncio.Event:
    held = asyncio.Event()
    stream = first.stream
    flush = run_service.LiveRun.flush

    async def hold_before_dispatch(request: ModelRequest) -> AsyncIterator[StreamEvent]:
        if first.requests:
            held.set()
            await asyncio.Event().wait()
        async for event in stream(request):
            yield event

    async def hold_before_end(live: LiveRun, fallback: str | None = None) -> None:
        if not held.is_set() and fallback == "Done.":
            held.set()
            await asyncio.Event().wait()
        await flush(live, fallback)

    if saved:
        monkeypatch.setattr(run_service.LiveRun, "flush", hold_before_end)
    else:
        monkeypatch.setattr(first, "stream", hold_before_dispatch)
    return held


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["finished", "continued", "cancelled", "unreadable", "exact"])
async def test_recovered_cost_requests_a_recount(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """A saved turn stays recoverable, and a scan may already have counted its retained spend."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = run_config()
    config.budgets = BudgetsConfig(fallback_model="default")
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    app = openai_compat_app(paths, budget_monitor=monitor)
    model = ScriptedModel([answer("Continued.", usage(0, 0))], identity=IDENTITY)
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths, app=app, config=config) as (_, store, service):
        row, _ = await store.api_runs.submit("old", PERSON, PERSON, None, "general", "Work")
        identity = api_execution_identity("general", PERSON, row.session_id, paths)
        metrics = RunMetrics()
        metrics.add(usage(250_000, 0), model_id=IDENTITY.id, provider=IDENTITY.provider)
        priced = ProviderCall(
            provider_attempt_id="priced",
            provider=IDENTITY.provider,
            model_id=IDENTITY.id,
            started_at=datetime.now(UTC).timestamp(),
            duration_ms=100,
            outcome="completed",
            tokens=metrics.tokens,
        )
        provider_calls = [priced]
        metadata = {MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [row.id]}
        if mode == "continued":
            interrupted = replace(priced, provider_attempt_id="interrupted", outcome="interrupted", tokens=None)
            provider_calls.append(interrupted)
        elif mode == "unreadable":
            metadata[PRIOR_USAGE_BY_RUN_METADATA_KEY] = {"empty-attempt": RunMetrics().to_dict()}
        elif mode != "exact":
            metadata[PROVIDER_CALLS_INCOMPLETE] = True
        record = RunRecord(
            run_id="checkpoint",
            agent_id="general",
            session_id=row.session_id,
            user_id=PERSON,
            status=RunStatus.cancelled if mode in {"continued", "cancelled"} else RunStatus.completed,
            content="A result.",
            metrics=metrics,
            provider_calls=provider_calls,
            metadata=metadata,
        )
        storage = create_session_storage("general", config, paths, identity)
        session = ConversationSession(kind="agent", session_id=row.session_id, owner_id="general", runs=[record])
        persist_session(storage, session)
        set_month_spend(monitor, {})
        already_scanned = 0.25 if mode == "exact" else 0.0
        if mode == "cancelled":
            await store.api_runs.cancel(row.id, row.owner, row.caller)
        elif mode == "unreadable":
            monkeypatch.setattr(ConversationStore, "run_provider_calls", _unreadable_predecessors)
        elif mode == "exact":
            await monitor._scan(requested=True)
        assert monitor._spend_usd(PERSON) == pytest.approx(already_scanned)
        await service.start()
        live = service.live(row.id)
        assert live is not None
        await asyncio.wait_for(live.task, 8)
        ended = await wait_ended(store.api_runs, row)
        assert ended.state == ("cancelled" if mode == "cancelled" else "completed"), ended.error
        if mode in {"finished", "unreadable", "exact"}:
            assert ended.output == "A result."
            assert not model.requests
        assert monitor._spend_usd(PERSON) == pytest.approx(already_scanned)
        assert monitor._wake.is_set()
        assert ended.cost_usd == (pytest.approx(0.25) if mode == "exact" else None)
        await monitor._scan(requested=True)
        assert monitor._spend_usd(PERSON) == pytest.approx(0.25)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "retained",
        "omitted",
        "ledger-enriched",
        "incomplete",
        "omitted-unreadable",
        "partial-unreadable",
        "incomplete-unreadable",
    ],
)
async def test_saved_answer_recovers_predecessor_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Only missing evidence needs the supplemental ledger to recover a saved answer's cost."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = run_config()
    config.budgets = BudgetsConfig(fallback_model="default")
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    app = openai_compat_app(paths, budget_monitor=monitor)
    model = ScriptedModel([], identity=IDENTITY)
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths, app=app, config=config) as (_, journal, service):
        row, _ = await journal.api_runs.submit("old", PERSON, PERSON, None, "general", "Work")
        await _seed_recovered_answer(config, paths, row, mode=mode)
        if mode == "retained" or mode.endswith("unreadable"):
            monkeypatch.setattr(ConversationStore, "run_provider_calls", _unreadable_predecessors)
        set_month_spend(monitor, {})
        await service.start()
        live = service.live(row.id)
        assert live is not None
        await asyncio.wait_for(live.task, 8)
        ended = await wait_ended(journal.api_runs, row)
        assert ended.state == "completed", ended.error
        assert ended.output == "A result."
        assert not model.requests
        known = not mode.endswith("unreadable")
        expected = 0.625 if mode == "ledger-enriched" else 0.5
        assert ended.cost_usd == (pytest.approx(expected) if known else None)
        exact_budget = known and mode != "ledger-enriched"
        assert monitor._spend_usd(PERSON) == pytest.approx(0.5 if exact_budget else 0)
        assert monitor._wake.is_set() is not exact_budget
        await monitor._scan(requested=True)
        assert monitor._spend_usd(PERSON) == pytest.approx(0.5)


async def _seed_recovered_answer(config: Config, paths: RuntimePaths, row: ApiRun, *, mode: str) -> None:
    """Persist a saved answer and independently populate its predecessor ledger and replay views."""
    identity = api_execution_identity("general", PERSON, row.session_id, paths)
    storage = create_session_storage("general", config, paths, identity)
    session = ConversationSession(kind="agent", session_id=row.session_id, owner_id="general")
    metrics = RunMetrics()
    metrics.add(usage(250_000, 0), model_id=IDENTITY.id, provider=IDENTITY.provider)

    call = ProviderCall(
        provider_attempt_id="first",
        run_id="first",
        provider=IDENTITY.provider,
        model_id=IDENTITY.id,
        started_at=datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0).timestamp(),
        duration_ms=100,
        outcome="completed",
        tokens=metrics.tokens,
    )
    first = RunRecord(
        run_id="first",
        agent_id="general",
        session_id=row.session_id,
        user_id=PERSON,
        status=RunStatus.completed,
        metrics=metrics,
        provider_calls=[call],
        metadata={MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [row.id]},
    )
    replay = first
    if mode == "ledger-enriched":
        extra = replace(call, provider_attempt_id="extra", outcome="failed", cost_usd=0.125, tokens=None)
        first = replace(first, provider_calls=[call, extra])
    elif mode == "partial-unreadable":
        half = replace(call, tokens=usage(125_000, 0).tokens)
        first = replace(first, provider_calls=[half, replace(half, provider_attempt_id="second")])
    await persist_to(storage, session, replays=lambda _: False)(first)
    if mode.startswith("omitted"):
        replay = replace(first, provider_calls=[])
    elif mode == "partial-unreadable":
        replay = replace(first, provider_calls=first.provider_calls[:1])
    elif mode.startswith("incomplete"):
        replay = replace(first, metadata={**(first.metadata or {}), PROVIDER_CALLS_INCOMPLETE: True})
    assert storage.save_run(session, replay, record_usage=False) == "written"
    final = replace(
        first,
        run_id="final",
        content="A result.",
        provider_calls=[replace(call, provider_attempt_id="final", run_id="final", started_at=call.started_at + 1)],
        metadata={
            **(first.metadata or {}),
            PRIOR_USAGE_BY_RUN_METADATA_KEY: {first.run_id: metrics.to_dict()},
        },
    )
    await persist_to(storage, session)(final)


@pytest.mark.asyncio
@pytest.mark.parametrize("restarts", [1, 2])
async def test_restart_emits_checkpointed_answer_before_plugin_continuation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restarts: int,
) -> None:
    """An accepted answer missing from the journal appears once even if recovery itself is interrupted."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = run_config()
    held = asyncio.Event()

    @hook("turn:after_answer", agents=["general"])
    async def check_report(ctx: AfterAnswerContext) -> None:
        if ctx.answer == "FULL REPORT." and ctx.continuations == 0:
            ctx.continue_with("Check the report.")

    async def wait() -> None:
        held.set()
        await asyncio.Event().wait()

    publish_hook_plugin(config, paths, "check-report", [check_report])
    first = ScriptedModel([answer("FULL REPORT."), [Await(wait)]], identity=IDENTITY)
    install_model_providers(monkeypatch, {"default": first})
    async with api_run_runtime(tmp_path, paths, config=config) as (app, store, original):
        service = original
        try:
            with registered_probe_tools():
                await service.start()
                row, _ = await service.submit("caller", None, None, "general", "Write the report")
                for restart in range(restarts):
                    await asyncio.wait_for(held.wait(), 8)
                    held.clear()
                    await service.close()
                    if restart == 0:
                        assert not await store.api_runs.events(row.id, 0)
                    turns = [answer("Checked, all fine.")] if restart + 1 == restarts else [[Await(wait)]]
                    install_model_providers(monkeypatch, {"default": ScriptedModel(turns, identity=IDENTITY)})
                    service = RunService(app, paths, store.api_runs)
                    await service.start()
                ended = await wait_ended(store.api_runs, row)
                assert ended.state == "completed", ended.error
                assert ended.restarts == restarts
                assert ended.output == "FULL REPORT.\n\nChecked, all fine."
                messages = [
                    event.data["text"] for event in await store.api_runs.events(row.id, 0) if event.kind == "message"
                ]
                assert joined_texts(messages) == ended.output
        finally:
            await service.close()


@pytest.mark.asyncio
async def test_cancel_saved_before_a_tool_start_cannot_strand_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool denied by the durable cancel can be the first notification that the turn was stopped."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    waiting, release = asyncio.Event(), asyncio.Event()

    async def hold_request() -> None:
        waiting.set()
        await release.wait()

    model = ScriptedModel(
        [[Await(hold_request), *calls(tool_call("read_file", "a", path="secret"))]],
        identity=IDENTITY,
    )
    install_model_providers(monkeypatch, {"default": model})
    app = openai_compat_app(paths)
    publish_api_config(app, run_config())
    store = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
    service = RunService(app, paths, store.api_runs)
    cancel = ApiRunStore.cancel

    get = ApiRunStore.get
    settling, release_settlement, cancel_returning = asyncio.Event(), asyncio.Event(), asyncio.Event()
    replies = 0

    async def hold_settlement(self: ApiRunStore, run_id: str, caller: str) -> ApiRun | None:
        if (live := service.live(run_id)) is not None and asyncio.current_task() is live.task:
            settling.set()
            await release_settlement.wait()
        return await get(self, run_id, caller)

    async def commit_then_let_tool_try(self: ApiRunStore, run_id: str, owner: str, caller: str) -> ApiRun | None:
        nonlocal replies
        saved = await cancel(self, run_id, owner, caller)
        release.set()
        await settling.wait()
        replies += 1
        if replies == 2:
            cancel_returning.set()
        return saved

    monkeypatch.setattr(ApiRunStore, "get", hold_settlement)
    monkeypatch.setattr(ApiRunStore, "cancel", commit_then_let_tool_try)
    try:
        with registered_probe_tools():
            await service.start()
            row, _ = await service.submit("caller", None, None, "general", "Read the note")
            await asyncio.wait_for(waiting.wait(), 8)
            first = asyncio.create_task(service.cancel(row))
            await asyncio.wait_for(settling.wait(), 8)
            second = asyncio.create_task(service.cancel(row))
            await asyncio.wait_for(cancel_returning.wait(), 8)
            release_settlement.set()
            ended = await asyncio.wait_for(asyncio.gather(first, second), 8)
            assert [run.state for run in ended] == ["cancelled", "cancelled"]
            assert [e.kind for e in await store.api_runs.events(row.id, 0)] == ["ended"]
    finally:
        release_settlement.set()
        await service.close()
        await store.close()


@pytest.mark.asyncio
async def test_a_refused_final_write_settles_the_run_as_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A terminal row rejected by the journal does not leave a taskless running row."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    install_model_providers(monkeypatch, {"default": ScriptedModel([answer("Done")])})
    app = openai_compat_app(paths)
    publish_api_config(app, run_config())
    store = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
    service = RunService(app, paths, store.api_runs)
    end = ApiRunStore.end

    async def refuse_completion(
        self: ApiRunStore,
        run_id: str,
        owner: str,
        state: EndState,
        *,
        output: str | None = None,
        error: str | None = None,
        cost_usd: float | None = None,
    ) -> int | None:
        if state == "completed":
            raise ValueError
        return await end(self, run_id, owner, state, output=output, error=error, cost_usd=cost_usd)

    monkeypatch.setattr(ApiRunStore, "end", refuse_completion)
    try:
        await service.start()
        row, _ = await service.submit("caller", None, "key", "general", "Work")
        live = service.live(row.id)
        assert live is not None
        await asyncio.wait_for(live.task, 10)
        ended = await store.api_runs.get(row.id, row.caller)
        assert ended is not None
        assert ended.state == "failed"
        assert ended.error == "Could not save the run result"
    finally:
        await service.close()
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["restart", "cancel", "stale"])
async def test_agent_removed_or_owner_lost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str) -> None:
    """Do not open an unavailable agent's history, or accept a cancel for a different owner."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    held = asyncio.Event()

    async def wait() -> None:
        held.set()
        await asyncio.Event().wait()

    app = openai_compat_app(paths)
    publish_api_config(app, run_config())
    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(wait)]], identity=IDENTITY)})
    store = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
    first, second = RunService(app, paths, store.api_runs), RunService(app, paths, store.api_runs)
    try:
        await first.start()
        row, _ = await first.submit("caller", None, None, "general", "Work")
        await asyncio.wait_for(held.wait(), 8)
        if action == "stale":
            await store.api_runs.take_over("other-owner")
            with pytest.raises(RuntimeError):
                await first.cancel(row)
            return
        config = run_config()
        del config.agents["general"]
        publish_api_config(app, config)
        if action == "cancel":
            ended = await first.cancel(row)
            assert (ended.state, ended.error, ended.cost_usd) == ("cancelled", None, None)
        else:
            await first.close()
            await second.start()
            ended = await wait_ended(store.api_runs, row)
            assert (ended.state, ended.error, ended.cost_usd) == ("failed", "Agent is no longer offered on /v1", None)
            assert [e.kind for e in await store.api_runs.events(row.id, 0)] == ["restarted", "ended"]
    finally:
        await first.close()
        await second.close()
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["final_only", "empty_delta", "empty", "restart_empty"])
async def test_service_uses_the_terminal_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """A reply can finish without streaming any visible text."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    app = openai_compat_app(paths)
    publish_api_config(app, run_config())
    held = asyncio.Event()

    async def wait() -> None:
        held.set()
        await asyncio.Event().wait()

    if mode in {"final_only", "empty_delta"}:
        turns = [[TurnCompleted(message=Message(role="assistant", content="Done."), stop_reason="end")]]
    else:
        turns = [answer(""), [Await(wait)] if mode == "restart_empty" else answer("")]
    install_model_providers(monkeypatch, {"default": ScriptedModel(turns, identity=IDENTITY)})
    store = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
    first, second = RunService(app, paths, store.api_runs), RunService(app, paths, store.api_runs)
    try:
        await first.start()
        row, _ = await first.submit("caller", None, None, "general", "Work")
        if mode == "empty_delta":
            live = first.live(row.id)
            assert live is not None
            await live._prose(TextDelta(""))
        if mode == "restart_empty":
            await asyncio.wait_for(held.wait(), 8)
            await first.close()
            install_model_providers(
                monkeypatch,
                {"default": ScriptedModel([answer(""), answer("")], identity=IDENTITY)},
            )
            await second.start()
        ended = await wait_ended(store.api_runs, row)
        if mode in {"final_only", "empty_delta"}:
            assert (ended.state, ended.output) == ("completed", "Done.")
        else:
            assert (ended.state, ended.error, ended.output) == ("failed", EMPTY_RESPONSE_NOTICE, None)
    finally:
        await first.close()
        await second.close()
        await store.close()


@pytest.mark.asyncio
async def test_more_than_five_idle_restarts_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After six idle restarts there is no seventh model attempt."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    model = ScriptedModel([answer("Do not run.")], identity=IDENTITY)
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths) as (_, journal, service):
        row, _ = await journal.api_runs.submit("old", "caller", None, None, "general", "Work")
        for _ in range(5):
            await journal.api_runs.take_over("idle-owner")
        await service.start()
        ended = await wait_ended(journal.api_runs, row)
        assert (ended.state, ended.idle_restarts) == ("failed", 6)
        assert not model.requests


@pytest.mark.asyncio
async def test_a_cancel_during_the_restart_event_does_not_repeat_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The turn can be cancelled after the event was committed and before its number came back."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    install_model_providers(monkeypatch, {"default": ScriptedModel([answer("Done")], identity=IDENTITY)})
    append, committed = ApiRunStore.append, asyncio.Event()

    async def commit_and_hold(self: ApiRunStore, run_id: str, owner: str, kind: str, data: dict) -> int | None:
        number = await append(self, run_id, owner, kind, data)
        if not committed.is_set():
            committed.set()
            await asyncio.Event().wait()
        return number

    monkeypatch.setattr(ApiRunStore, "append", commit_and_hold)
    async with api_run_runtime(tmp_path, paths) as (_, journal, service):
        row, _ = await journal.api_runs.submit("old", "caller", None, None, "general", "Work")
        await service.start()
        await asyncio.wait_for(committed.wait(), 8)
        ended = await asyncio.wait_for(service.cancel(row), 8)
        assert ended.state == "cancelled"
        assert [event.kind for event in await journal.api_runs.events(row.id, 0)] == ["restarted", "ended"]


PERSON = "@caller:example.org"


def gated_run_config(tool: str | list[str] = "read_file", *, timeout_days: float = 1) -> Config:
    """A run configuration with one approval rule."""
    config = run_config()
    config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match=tool, action="require_approval", timeout_days=timeout_days)],
    )
    return config


async def wait_approvals(store: ApiRunStore, row: ApiRun, *, after: int = 0) -> list[dict]:
    """Observe the next durable pause or fail immediately if the run ended instead."""
    async with asyncio.timeout(8):
        while (saved := await store.get(row.id, row.caller)) is not None:
            assert saved.ended_at is None, saved.error or saved.output
            if saved.state == "waiting" and saved.last_event > after:
                return await store.open_approvals(row.id)
            await asyncio.sleep(0.01)
    raise AssertionError


@pytest.mark.asyncio
@pytest.mark.parametrize(("jobs", "before"), [(False, None), (True, "Before.")])
async def test_run_pauses_for_exact_calls_and_resumes_more_than_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    jobs: bool,
    before: str | None,
) -> None:
    """Only gated calls wait; provider IDs need not be unique across turns, and final-only text is retained."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = gated_run_config()
    config.background_tool_jobs.enabled = jobs
    (tmp_path / "review.py").write_text("def check(tool_name, arguments, agent_name):\n    return False\n")
    config.tool_approval.rules.insert(
        0,
        ApprovalRuleConfig(match="read_file", arguments={"path": "auto"}, script="review.py"),
    )
    human = {}

    async def read_file(_self: ProbeTools, path: str) -> str:
        """Read a file."""
        call = current_tool_call()
        assert call is not None
        human[path] = call.context.human_approved
        return path

    monkeypatch.setattr(ProbeTools, "read_file", read_file)
    model = ScriptedModel(
        [
            calls(
                tool_call("read_file", "repeat", path="gated"),
                tool_call("inspect", "free"),
                tool_call("read_file", "policy", path="auto"),
                content=before,
                metrics=usage(100, 20),
            ),
            calls(
                tool_call("read_file", "repeat", path="deny"),
                tool_call("read_file", "also", path="allow"),
                metrics=usage(200, 30),
            ),
            [
                TurnCompleted(
                    message=Message(role="assistant", content="Done.", metrics=usage(300, 40)),
                    stop_reason="end",
                ),
            ],
        ],
        identity=IDENTITY,
    )
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths, config=config) as (app, _, service):
        with registered_probe_tools():
            await service.start()
            row, _ = await service.submit(PERSON, PERSON, None, "general", "Work")
            (first,) = await wait_approvals(service.store, row)
            assert first["arguments"] == {"path": "gated"}
            assert not app_state(app).openai_responses
            assert len(model.requests) == 1
            first_cursor = (await service.store.events(row.id, 0))[-1].number
            assert await service.decide(row, first["approval_id"], "approved", None) == "accepted"
            deny, allow = await wait_approvals(service.store, row, after=first_cursor + 1)
            assert deny["approval_id"] != first["approval_id"]
            assert await service.decide(row, deny["approval_id"], "denied", "Not today") == "accepted"
            assert await service.store.open_approvals(row.id) == [allow]
            assert len(model.requests) == 2
            assert await service.decide(row, allow["approval_id"], "approved", None) == "accepted"
            ended = await wait_ended(service.store, row)
            assert ended.state == "completed", ended.error
            assert ended.output == ("Before.\n\nDone." if before else "Done.")
            assert ended.cost_usd == pytest.approx(0.00078)
            assert human == {"gated": True, "auto": False, "allow": True}
            assert any("Not today" in m.get_content_string() for m in model.requests[-1].messages if m.role == "tool")
            events = await service.store.events(row.id, 0)
            starts = [e for e in events if e.kind == "tool_started"]
            assert sorted(e.data["tool"] for e in starts) == ["inspect", "read_file", "read_file", "read_file"]
            assert {
                word for word in ("gated", "auto", "allow") if any(word in (e.data["arguments"] or "") for e in starts)
            } == {
                "gated",
                "auto",
                "allow",
            }


@pytest.mark.asyncio
@pytest.mark.parametrize("gated", [False, True])
async def test_run_delegates_inline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gated: bool) -> None:
    """Delegation itself can pause, but a call needing approval inside the child is still hidden."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = gated_run_config(["run_subagent", "read_file"] if gated else "read_file")
    config.agents["general"].delegate_to = ["child"]
    config.agents["child"] = AgentConfig(display_name="Child", tools=[PROBE_TOOL])
    model = ScriptedModel(
        [
            calls(tool_call("run_subagent", "child", agent_name="child", task="Check the note")),
            answer("Child done."),
            answer("Lead done."),
        ],
        identity=IDENTITY,
    )
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths, config=config) as (_, _, service):
        with registered_probe_tools():
            await service.start()
            row, _ = await service.submit(PERSON, PERSON, None, "general", "Delegate")
            if gated:
                (call,) = await wait_approvals(service.store, row)
                assert await service.decide(row, call["approval_id"], "approved", None) == "accepted"
            ended = await wait_ended(service.store, row)
            assert ended.output == "Lead done.", ended.error
            assert len(model.requests) == 3
            assert "read_file" not in {tool.name for tool in model.requests[1].tools}
            events = await service.store.events(row.id, 0)
            assert [e.data["tool"] for e in events if e.kind == "tool_started"] == ["run_subagent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["expiry", "deny", "end", "cancel"])
async def test_waiting_owner_retires_on_refused_expiry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """The old turn stops at its deadline without expiring the new owner's approval."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = gated_run_config()
    model = ScriptedModel([calls(tool_call("read_file", "a", path="note"))], identity=IDENTITY)
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths, config=config) as (_, journal, service):
        with registered_probe_tools():
            await service.start()
            row, _ = await service.submit(PERSON, PERSON, None, "general", "Read the note")
            live = service.live(row.id)
            assert live is not None
            (approval,) = await wait_approvals(journal.api_runs, row)
            owner = row.owner if action == "cancel" else "new"
            async with live.condition:
                if action != "cancel":
                    await journal.api_runs.take_over(owner)
                if action == "deny":
                    assert (
                        await journal.api_runs.decide(row.id, owner, approval["approval_id"], "denied", None, PERSON)
                    )[0] == "accepted"
                elif action == "end":
                    assert await journal.api_runs.end(row.id, owner, "failed") is not None
                elif action == "cancel":
                    assert await journal.api_runs.cancel(row.id, owner, PERSON) is not None
                monkeypatch.setattr(run_approvals, "time_ns", lambda: 2**63 - 1)
                live.condition.notify_all()
            assert await asyncio.wait((live.task,), timeout=3) == ({live.task}, set())
            assert live.turn.cancelled()
            saved = await journal.api_runs.get(row.id, row.caller)
            assert saved is not None
            assert saved.owner == owner
            assert len(model.requests) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize(
    ("removed", "paused_usage"),
    [
        ("access", "metered"),
        ("tool", "metered"),
        ("function", "metered"),
        ("tool", "already-booked"),
        ("tool", "unpriced"),
        ("tool", "missing"),
    ],
)
async def test_refusal_after_pause_retains_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    removed: str,
    paused_usage: str,
) -> None:
    """A refusal keeps the cost of reaching its pause and immediately enforces any known cap."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = gated_run_config()
    config.agents["general"].access = ResponderAccessConfig(users=[PERSON])
    config.models["fallback"] = ModelConfig(provider="ollama", id="fallback")
    config.budgets = BudgetsConfig(monthly_limit_usd=0.10, fallback_model="fallback")
    if paused_usage == "unpriced":
        config.models["default"].pricing = None
    metered = paused_usage in {"metered", "already-booked"}
    read = tool_call("read_file", "a", path="note")
    primary = ScriptedModel(
        [
            [
                ToolCallReady(read),
                TurnCompleted(message=Message(role="assistant", tool_calls=[read]), stop_reason="tool_use"),
            ]
            if paused_usage == "missing"
            else calls(read, metrics=usage(125_000, 0)),
            answer("Primary.", usage(0, 0)),
        ],
        identity=IDENTITY,
    )
    fallback = ScriptedModel(
        [answer("Fallback.", usage(0, 0)), answer("Fallback.", usage(0, 0))],
        identity=ModelIdentity(id="fallback", provider="Ollama"),
    )
    install_model_providers(monkeypatch, {"default": pipeline_provider(primary), "fallback": fallback})
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: current_config(app, paths))
    app = openai_compat_app(paths, budget_monitor=monitor)
    async with api_run_runtime(tmp_path, paths, app=app, config=config) as (_, journal, service):
        with registered_probe_tools():
            await monitor._scan(requested=True)
            await service.start()
            row, _ = await service.submit(PERSON, PERSON, None, "general", "Read the note")
            (approval,) = await wait_approvals(journal.api_runs, row)
            if paused_usage == "already-booked":
                await monitor._scan(requested=True)
            assert monitor._spend_usd(PERSON) == pytest.approx(0.125 if paused_usage == "already-booked" else 0.0)
            refused = config.model_copy(deep=True)
            if removed == "access":
                refused.agents["general"].access = ResponderAccessConfig(users=["@other:example.org"])
            elif removed == "tool":
                refused.agents["general"].tools = []
            else:
                refused.agents["general"].tools = [{PROBE_TOOL: {"exclude_tools": ["read_file"]}}]
            publish_api_config(app, refused)
            assert await service.decide(row, approval["approval_id"], "approved", None) == "accepted"
            ended = await wait_ended(journal.api_runs, row)
            assert ended.state == "failed"
            expected_error = {
                "access": "Requester is no longer authorized for the agent",
                "tool": f"Saved approval toolkit {PROBE_TOOL!r} is no longer permitted",
                "function": "read_file",
            }[removed]
            assert expected_error in (ended.error or "")
            assert ended.cost_usd == (pytest.approx(0.125) if metered else None)
            assert (len(primary.requests), len(fallback.requests)) == (1, 0)
            assert not any(event.kind == "tool_started" for event in await journal.api_runs.events(row.id, 0))
            recount_requested = monitor._wake.is_set()
            publish_api_config(app, config)
            next_run, _ = await service.submit(PERSON, PERSON, None, "general", "Follow up")
            assert (await wait_ended(journal.api_runs, next_run)).output == ("Fallback." if metered else "Primary.")
            assert monitor._spend_usd(PERSON) == pytest.approx(0.125 if metered else 0.0)
            assert recount_requested is (paused_usage == "missing")
            await monitor._scan(requested=True)
            assert monitor._spend_usd(PERSON) == pytest.approx(0.125 if metered else 0.0)
            if metered:
                await _assert_fallback_dispatch(service)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("failure", ["priced-rebuild", "unpriced-rebuild", "load-session", "after-dispatch"])
async def test_approval_failure_settles_only_verified_paused_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Failures before entering the stream use the exact pause; losing a dispatched request does not."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = gated_run_config()
    config.agents["general"].access = ResponderAccessConfig(users=[PERSON])
    config.models["fallback"] = ModelConfig(provider="ollama", id="fallback")
    config.budgets = BudgetsConfig(monthly_limit_usd=0.10, fallback_model="fallback")
    if failure == "unpriced-rebuild":
        config.models["default"].pricing = None
    dispatched = failure == "after-dispatch"
    priced_pause = failure in {"priced-rebuild", "load-session"}
    dropped = ProviderError("Disconnected after sending the request", provider="Ollama")
    primary = ScriptedModel(
        [calls(tool_call("read_file", "a", path="note"), metrics=usage(125_000, 0))]
        + ([[raising(dropped)]] if dispatched else [])
        + [answer("Primary.", usage(0, 0))],
        identity=IDENTITY,
    )
    fallback = ScriptedModel(
        [answer("Fallback.", usage(0, 0)), answer("Fallback.", usage(0, 0))],
        identity=ModelIdentity(id="fallback", provider="Ollama"),
    )
    install_model_providers(monkeypatch, {"default": pipeline_provider(primary), "fallback": fallback})

    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    app = openai_compat_app(paths, budget_monitor=monitor)
    async with api_run_runtime(tmp_path, paths, app=app, config=config) as (_, journal, service):
        with registered_probe_tools():
            await monitor._scan(requested=True)
            await service.start()
            row, _ = await service.submit(PERSON, PERSON, None, "general", "Read the note")
            (approval,) = await wait_approvals(journal.api_runs, row)
            with monkeypatch.context() as patch:
                expected_error = _prepare_approval_resume_failure(patch, app, config, failure, primary)
                assert await service.decide(row, approval["approval_id"], "approved", None) == "accepted"
                ended = await wait_ended(journal.api_runs, row)
            assert ended.state == "failed"
            assert expected_error in (ended.error or "")
            assert (len(primary.requests), len(fallback.requests)) == (2 if dispatched else 1, 0)
            if not dispatched:
                assert not any(event.kind == "tool_started" for event in await journal.api_runs.events(row.id, 0))
            recount_requested = monitor._wake.is_set()
            publish_api_config(app, config)
            next_run, _ = await service.submit(PERSON, PERSON, None, "general", "Follow up")
            assert (await wait_ended(journal.api_runs, next_run)).output == (
                "Fallback." if priced_pause else "Primary."
            )
            assert ended.cost_usd == (pytest.approx(0.125) if priced_pause else None)
            assert recount_requested is dispatched
            await monitor._scan(requested=True)
            assert monitor._spend_usd(PERSON) == pytest.approx(0.0 if failure == "unpriced-rebuild" else 0.125)
            if priced_pause:
                await _assert_fallback_dispatch(service)


def _prepare_approval_resume_failure(
    patch: pytest.MonkeyPatch,
    app: FastAPI,
    config: Config,
    failure: str,
    primary: ScriptedModel,
) -> str:
    if failure == "after-dispatch":
        keep = TerminalRecord.keep

        def lose_terminal(terminal: TerminalRecord[RunRecord], record: AnyRunRecord) -> None:
            # Simulate missing terminal evidence at this consumer, not a failure to send the request.
            if len(primary.requests) < 2:
                keep(terminal, record)

        patch.setattr(TerminalRecord, "keep", lose_terminal)
        return "Disconnected"
    if failure == "load-session":
        patch.setattr(response_turn, "_load_scope_session", AsyncMock(side_effect=OSError("Cannot load session")))
        return "Cannot load session"
    reload = config.model_copy(deep=True)
    reload.models["rebuild"] = ModelConfig(provider="ollama", id="rebuild")
    reload.agents["general"].model = "rebuild"
    # The new alias resolves, but the local builder has no provider for it.
    publish_api_config(app, reload)
    return "rebuild"


@pytest.mark.asyncio
@pytest.mark.parametrize("human_review", [False, True])
async def test_background_shell_lives_until_human_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    human_review: bool,
) -> None:
    """Script approval keeps the live shell scope; a human wait closes it before advertising the request."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = gated_run_config("run_shell_command")
    config.agents["general"].tools = ["shell"]
    if not human_review:
        (tmp_path / "review.py").write_text("def check(*args):\n    return False\n")
        config.tool_approval.rules = [ApprovalRuleConfig(match="run_shell_command", script="review.py")]
    monkeypatch.setattr(shell_policy, "_DEFAULT_RUN_TIMEOUT_SECONDS", 1)
    release, built, stopped = (tmp_path / name for name in ("release", "built", "stopped"))
    command = (
        f"trap 'touch {quote(str(stopped))}; exit' TERM; "
        f"while [ ! -f {quote(str(release))} ]; do sleep .02; done; touch {quote(str(built))}"
    )

    async def finish_background() -> None:
        release.touch()
        async with asyncio.timeout(5):
            while not built.exists() and not stopped.exists():  # noqa: ASYNC110 - markers come from a subprocess
                await asyncio.sleep(0.01)

    model = ScriptedModel(
        [
            calls(tool_call("run_shell_command", "one", args=command)),
            calls(tool_call("run_shell_command", "two", args="printf ok")),
            [Await(finish_background), *answer("Done")],
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths, config=config) as (_, _, service):
        await service.start()
        row, _ = await service.submit(PERSON, PERSON, None, "general", "Build the marker")
        if human_review:
            (first,) = await wait_approvals(service.store, row)
            cursor = (await service.store.events(row.id, 0))[-1].number
            assert await service.decide(row, first["approval_id"], "approved", None) == "accepted"
            (second,) = await wait_approvals(service.store, row, after=cursor + 1)
            assert stopped.exists()
            assert await service.decide(row, second["approval_id"], "approved", None) == "accepted"
        ended = await wait_ended(service.store, row)
        assert ended.output == "Done", ended.error
        assert built.exists() is not human_review


@pytest.mark.asyncio
@pytest.mark.parametrize("cut_at", ["text", "ask", "policy_answer"])
async def test_unresumed_pause_recovers_text_and_tool_transcript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cut_at: str,
) -> None:
    """A pause without a human request replays its text and the actual earlier tool result, not just its preview."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = gated_run_config()
    if cut_at == "policy_answer":
        (tmp_path / "review.py").write_text("def check(*args):\n    return False\n")
        config.tool_approval.rules = [ApprovalRuleConfig(match="read_file", script="review.py")]
    model = ScriptedModel(
        [
            calls(tool_call("inspect", "i", path="note"), metrics=usage(100, 20)),
            calls(tool_call("read_file", "a", path="note"), content="Before.", metrics=usage(200, 30)),
            answer("Done", usage(300, 40)),
        ],
        identity=IDENTITY,
    )
    install_model_providers(monkeypatch, {"default": model})
    held = asyncio.Event()

    async def stop(*_args: object, **_kwargs: object) -> None:
        held.set()
        await asyncio.Event().wait()

    with registered_probe_tools():
        with monkeypatch.context() as cut:
            if cut_at == "policy_answer":
                cut.setattr(run_approvals, "required_approval_tool_names", stop)
            else:
                cut.setattr(run_service, "_recover" if cut_at == "text" else "ask_for_approvals", stop)
            async with api_run_runtime(tmp_path, paths, config=config) as (_, _, service):
                await service.start()
                row, _ = await service.submit(PERSON, PERSON, None, "general", "Read the note")
                await asyncio.wait_for(held.wait(), 8)
        async with api_run_runtime(tmp_path, paths, config=config) as (_, _, service):
            await service.start()
            ended = await wait_ended(service.store, row)
            assert ended.output == "Before.\n\nDone", ended.error
            assert ended.cost_usd == pytest.approx(0.00078)
            assert any(m.role == "tool" and m.get_content_string() == "ready" for m in model.requests[-1].messages)


@pytest.mark.asyncio
async def test_completion_only_text_appears_at_each_pause(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The provider may leave the prose of a tool-calling turn to the completion frame."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    model = ScriptedModel(
        [
            [
                TurnCompleted(
                    message=Message(
                        role="assistant",
                        content=text,
                        tool_calls=[tool_call("read_file", name, path=name)],
                    ),
                    stop_reason="tool_use",
                ),
            ]
            for text, name in [("First.", "a"), ("Second.", "b")]
        ]
        + [answer("Done.")],
    )
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths, config=gated_run_config()) as (_, _, service):
        with registered_probe_tools():
            await service.start()
            row, _ = await service.submit(PERSON, PERSON, None, "general", "Read the notes")
            cursor = 0
            for text in ("First.", "Second."):
                (call,) = await wait_approvals(service.store, row, after=cursor)
                events = await service.store.events(row.id, cursor)
                assert [e.data["text"] for e in events if e.kind == "message"] == [text]
                cursor = events[-1].number + 1
                assert await service.decide(row, call["approval_id"], "approved", None) == "accepted"
            assert (await wait_ended(service.store, row)).output == "First.\n\nSecond.\n\nDone."


def _approval_budget_models(config: Config, monkeypatch: pytest.MonkeyPatch, *, mode: str) -> ScriptedModel:
    """Script a ledger-only first attempt and a gated pause with optional quota failover."""
    mixed = mode.startswith("mixed")
    missing = mode == "mixed-missing-refused"
    config.models["fallback"] = ModelConfig(provider="ollama", id="fallback")
    cap = 0.10 if mixed else (0.32 if mode == "refused" else 0.40)
    config.budgets = BudgetsConfig(monthly_limit_usd=cap, fallback_model="fallback")
    if mode == "unreadable":
        monkeypatch.setattr(ConversationStore, "run_provider_calls", _unreadable_predecessors)
    empty = (
        (TurnCompleted(message=Message(role="assistant"), stop_reason="end"),)
        if mode == "missing-usage"
        else answer("", usage(125_000, 0))
    )
    read = tool_call("read_file", "a", path="note")
    pause = calls(read, metrics=usage(250_000, 0))
    quota = ProviderError("quota", provider="Ollama", status_code=429, code=QUOTA_EXHAUSTED)
    follow = answer("Under cap.", usage(0, 0))
    model = ScriptedModel(
        [empty, [raising(quota)] if mixed else pause, follow if mixed else answer("Done.", usage(125_000, 0)), follow],
        identity=IDENTITY,
    )
    fallback = ScriptedModel(
        [answer("Fallback.", usage(0, 0)) for _ in range(2)],
        identity=ModelIdentity(id="fallback", provider="Ollama"),
    )
    if mixed:
        config.models["default"].fallbacks = ["quota-fallback"]
        config.models["quota-fallback"] = ModelConfig(
            provider="ollama",
            id="quota-fallback",
            pricing=config.models["default"].pricing if missing else None,
        )
        fallback_pause = (
            [
                ToolCallReady(read),
                TurnCompleted(message=Message(role="assistant", tool_calls=[read]), stop_reason="tool_use"),
            ]
            if missing
            else pause
        )
        models = {
            "default": model,
            "fallback": fallback,
            "quota-fallback": ScriptedModel(
                [fallback_pause, follow],
                identity=ModelIdentity(id="quota-fallback", provider="Ollama"),
            ),
        }
        monkeypatch.setattr(
            provider_registry,
            "_build_single_provider",
            lambda _config, _paths, name, **_kwargs: pipeline_provider(models[name]),
        )
    else:
        install_model_providers(monkeypatch, {"default": pipeline_provider(model), "fallback": fallback})
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "scan_while_paused"),
    [
        ("metered", False),
        ("metered", True),
        ("missing-usage", True),
        ("unreadable", True),
        ("takeover", True),
        ("refused", True),
        ("mixed-refused", False),
        ("mixed-refused", True),
        ("mixed-missing-refused", False),
    ],
)
async def test_approval_retains_empty_retry_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    scan_while_paused: bool,
) -> None:
    """Exact approval usage enforces the cap; refusals and incomplete evidence cannot erase booked spend."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = gated_run_config()
    model = _approval_budget_models(config, monkeypatch, mode=mode)
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    await monitor._scan(requested=True)
    assert monitor.spend_ready_for(config)
    app = openai_compat_app(paths, budget_monitor=monitor)
    refused = mode.endswith("refused")
    async with (
        api_run_runtime(tmp_path, paths, app=app, config=config) as (_, journal, original),
        AsyncExitStack() as stack,
    ):
        with registered_probe_tools():
            service = original
            await service.start()
            row, _ = await service.submit(PERSON, PERSON, None, "general", "Read the note")
            (approval,) = await wait_approvals(service.store, row)
            assert len(model.requests) == 2
            if mode != "unreadable":
                _assert_billed_empty_retry(config, paths, row, metered=mode != "missing-usage")
            paused_spend = 0.0
            if scan_while_paused:
                await monitor._scan(requested=True)
                paused_spend = 0.125 if mode.startswith("mixed") else (0.25 if mode == "missing-usage" else 0.375)
            assert monitor._spend_usd(PERSON) == pytest.approx(paused_spend)
            monitor._wake.clear()
            if mode == "takeover":
                await service.close()
                service = RunService(app, paths, journal.api_runs)
                stack.push_async_callback(service.close)
                await service.start()
            live = service.live(row.id)
            assert live is not None
            if mode == "takeover":
                assert (live.row.state, live.row.restarts) == ("waiting", 0)
            if refused:
                config.agents["general"].tools = [{PROBE_TOOL: {"exclude_tools": ["read_file"]}}]
                publish_api_config(app, config)
            assert await service.decide(row, approval["approval_id"], "approved", None) == "accepted"
            await asyncio.wait_for(live.task, 8)
            if refused:
                await _assert_refusal_budget(service, row, monitor, model, mode=mode)
                return
            assert len(model.requests) == 3
            await _assert_approval_budget(service, row, monitor, config, mode, paused_spend)


def _assert_billed_empty_retry(config: Config, paths: RuntimePaths, row: ApiRun, *, metered: bool) -> None:
    identity = api_execution_identity("general", PERSON, row.session_id, paths)
    storage = create_session_storage("general", config, paths, identity)
    (paused,) = storage.list_runs(row.session_id)
    assert paused.status is RunStatus.paused
    (empty_id,) = predecessor_run_ids(paused.metadata)
    (empty_call,) = storage.run_provider_calls(row.session_id, (empty_id,), include_members=False).value
    assert (empty_call.tokens is not None) is metered


async def _assert_refusal_budget(
    service: RunService,
    row: ApiRun,
    monitor: BudgetMonitor,
    model: ScriptedModel,
    *,
    mode: str,
) -> None:
    ended = await wait_ended(service.store, row)
    assert ended.state == "failed"
    assert "read_file" in (ended.error or "")
    assert len(model.requests) == 2
    mixed = mode.startswith("mixed")
    missing = mode == "mixed-missing-refused"
    expected = 0.125 if mixed else 0.375
    assert ended.cost_usd == (None if mixed else pytest.approx(expected))
    recount = monitor._wake.is_set()
    if missing:
        next_run, _ = await service.submit(PERSON, PERSON, None, "general", "Follow up")
        assert (await wait_ended(service.store, next_run)).output == "Under cap."
    else:
        await _assert_fallback_dispatch(service)
    assert monitor._spend_usd(PERSON) == pytest.approx(0.0 if missing else expected)
    assert recount is missing
    await monitor._scan(requested=True)
    assert monitor._spend_usd(PERSON) == pytest.approx(expected)
    await _assert_fallback_dispatch(service)


async def _assert_approval_budget(
    service: RunService,
    row: ApiRun,
    monitor: BudgetMonitor,
    config: Config,
    mode: str,
    paused_spend: float,
) -> None:
    ended = await wait_ended(service.store, row)
    assert ended.output == "Done.", ended.error
    events = await service.store.events(row.id, 0)
    assert sum(event.kind == "tool_finished" for event in events) == 1
    assert ended.cost_usd == (pytest.approx(0.5) if mode in {"metered", "takeover"} else None)
    if mode in {"metered", "takeover"}:
        await _assert_fallback_dispatch(service)
        assert monitor._spend_usd(PERSON) == pytest.approx(0.5)
    else:
        assert monitor._spend_usd(PERSON) == pytest.approx(paused_spend)
        assert monitor._wake.is_set()
        assert budget_model(config, service.paths, monitor, PERSON, "default") == "default"
    await monitor._scan(requested=True)
    assert monitor._spend_usd(PERSON) == pytest.approx(0.375 if mode == "missing-usage" else 0.5)
    if mode in {"metered", "takeover"}:
        await _assert_fallback_dispatch(service)


async def _assert_fallback_dispatch(service: RunService) -> None:
    row, _ = await service.submit(PERSON, PERSON, None, "general", "Follow up")
    assert (await wait_ended(service.store, row)).output == "Fallback."


@pytest.mark.asyncio
async def test_paused_run_obeys_new_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A budget crossed while the run was waiting switches its next provider request and prices both legs."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = gated_run_config()
    config.models["fallback"] = ModelConfig(provider="ollama", id="fallback", pricing=ModelPricing(input=3, output=4))
    config.budgets = BudgetsConfig(monthly_limit_usd=1, fallback_model="fallback")
    primary = ScriptedModel(
        [calls(tool_call("read_file", "a", path="note"), metrics=usage(100, 20))],
        identity=IDENTITY,
    )
    fallback = ScriptedModel([answer("Done", usage(200, 30))], identity=ModelIdentity(id="fallback", provider="Ollama"))
    install_model_providers(monkeypatch, {"default": primary, "fallback": fallback})
    monitor = budget_monitor_with_spend(paths, {})
    app = openai_compat_app(paths, budget_monitor=monitor)
    async with api_run_runtime(tmp_path, paths, app=app, config=config) as (_, _, service):
        with registered_probe_tools():
            await service.start()
            row, _ = await service.submit(PERSON, PERSON, None, "general", "Read the note")
            (call,) = await wait_approvals(service.store, row)
            set_month_spend(monitor, {PERSON: 2})
            assert await service.decide(row, call["approval_id"], "approved", None) == "accepted"
            ended = await wait_ended(service.store, row)
            assert ended.output == "Done", ended.error
            assert (len(primary.requests), len(fallback.requests)) == (1, 1)
            assert ended.cost_usd == pytest.approx(0.00086)


class _ConfirmingTool(Toolkit):
    name = "confirming"

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Require this tool to confirm independently of configured rules."""
        return replace(function, gate=ToolGate.CONFIRM)

    @tool
    async def publish_note(self, text: str) -> str:
        """Publish the note."""
        return f"Published: {text}"


@pytest.mark.asyncio
async def test_tool_can_ask_for_its_own_confirmation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A native tool confirmation does not need a matching approval rule."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = run_config()
    config.agents["general"].tools = ["confirming"]
    model = ScriptedModel([calls(tool_call("publish_note", "a", text="note")), answer("Done")])
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths, config=config) as (_, _, service):
        with registered_toolkit("confirming", _ConfirmingTool):
            await service.start()
            row, _ = await service.submit(PERSON, PERSON, None, "general", "Publish the note")
            (call,) = await wait_approvals(service.store, row)
            assert call["tool"] == "publish_note"
            assert await service.decide(row, call["approval_id"], "approved", None) == "accepted"
            assert (await wait_ended(service.store, row)).output == "Done"
            assert any(m.get_content_string() == "Published: note" for m in model.requests[-1].messages)


@pytest.mark.asyncio
async def test_failed_cost_read_preserves_turn_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unreadable session does not replace the failure that actually ended the turn."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    model = ScriptedModel([calls(tool_call("read_file", "a", path="note"))])
    install_model_providers(monkeypatch, {"default": model})

    async def fail_ask(*_args: object) -> None:
        msg = "Original approval failure"
        raise RuntimeError(msg)

    async def fail_read(*_args: object, **_kwargs: object) -> None:
        msg = "Unreadable session"
        raise OSError(msg)

    async with api_run_runtime(tmp_path, paths, config=gated_run_config()) as (_, _, service):
        with registered_probe_tools():
            await service.start()
            row, _ = await service.submit(PERSON, PERSON, None, "general", "Read the note")
            (call,) = await wait_approvals(service.store, row)
            monkeypatch.setattr(run_service, "resume_approved_turn", fail_ask)
            monkeypatch.setattr(run_service, "_recover", fail_read)
            assert await service.decide(row, call["approval_id"], "approved", None) == "accepted"
            ended = await wait_ended(service.store, row)
            assert (ended.state, ended.error, ended.cost_usd) == ("failed", "Original approval failure", None)


@pytest.mark.asyncio
async def test_approval_shows_frozen_worker_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Project the inherited options captured with the call, not just the model's arguments."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = gated_run_config("run_worker_command")
    async with api_run_runtime(tmp_path, paths, config=config) as (_, journal, service):
        blocked = asyncio.Event()
        model = ScriptedModel([[Await(blocked.wait)]])
        install_model_providers(monkeypatch, {"default": model})
        await service.start()
        row, _ = await service.submit(PERSON, PERSON, None, "general", "Check the worker")
        live = service.live(row.id)
        assert live is not None
        args = {"worker": "named", "command": "pwd"}
        inherited = {"sandbox": True, "mount_dir": "notes", "mount_read_only": True}
        call = ToolExecution(
            tool_call_id="a",
            tool_name="run_worker_command",
            tool_args=args,
            requires_confirmation=True,
            pause_id="pause",
            worker_approval_options=inherited,
        )
        paused = PausedAttempt(
            row.session_id,
            "attempt",
            (RunRequirement(call),),
            {("general", call.tool_name): "shell"},
        )
        await run_approvals.ask_for_approvals(live, paused, config, paths)
        (shown,) = await journal.api_runs.open_approvals(row.id)
        assert shown["arguments"] == args | inherited


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [None, 3], ids=["denied-retry", "model-call-limit"])
async def test_restart_before_second_ask_preserves_denial_and_model_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int | None,
) -> None:
    """A denied call can be followed by a silent pause whose journal rows were not yet saved."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = gated_run_config()
    config.agents["general"].max_model_calls_per_turn = limit
    model = ScriptedModel(
        [
            calls(tool_call("read_file", "a", path="first"), content="Before.", metrics=usage(100, 0)),
            calls(tool_call("read_file", "a", path="interrupted"), metrics=usage(200, 0)),
            calls(tool_call("read_file", "a", path="retry"), metrics=usage(300, 0)),
            answer("Done", usage(400, 0)),
        ],
        identity=IDENTITY,
    )
    install_model_providers(monkeypatch, {"default": model})
    held = asyncio.Event()
    ask = run_approvals.ask_for_approvals

    async def stop_at_second(
        live: LiveRun,
        paused: PausedAttempt,
        config: Config,
        paths: RuntimePaths,
    ) -> None:
        if len(model.requests) == 2:
            held.set()
            await asyncio.Event().wait()
        await ask(live, paused, config, paths)

    with registered_probe_tools():
        with monkeypatch.context() as cut:
            cut.setattr(run_service, "ask_for_approvals", stop_at_second)
            async with api_run_runtime(tmp_path, paths, config=config) as (_, _, service):
                await service.start()
                row, _ = await service.submit(PERSON, PERSON, None, "general", "Read the note")
                (call,) = await wait_approvals(service.store, row)
                assert await service.decide(row, call["approval_id"], "denied", "First refusal") == "accepted"
                await asyncio.wait_for(held.wait(), 8)
        async with api_run_runtime(tmp_path, paths, config=config) as (_, _, service):
            await service.start()
            (call,) = await wait_approvals(service.store, row)
            assert call["arguments"] == {"path": "retry"}
            assert any(
                "First refusal" in m.get_content_string() for m in model.requests[2].messages if m.role == "tool"
            )
            assert await service.decide(row, call["approval_id"], "approved", None) == "accepted"
            ended = await wait_ended(service.store, row)
            assert ended.state == "completed", ended.error
            assert ended.cost_usd == pytest.approx(0.0006 if limit else 0.001)
            assert len(model.requests) == (3 if limit else 4)
            if not limit:
                assert ended.output == "Before.\n\nDone"
