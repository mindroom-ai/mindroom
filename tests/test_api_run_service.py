"""Exercise detached runs with the real turn driver, scripted provider, and SQLite."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest

from mindroom.ai_runtime import EMPTY_RESPONSE_NOTICE
from mindroom.api.app_state import app_state
from mindroom.api.run_service import RunService
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.main import Config
from mindroom.config.memory import MemoryConfig
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import resolve_runtime_paths
from mindroom.event_journal.api_runs import ApiRunStore
from mindroom.event_journal.store import EventJournalStore
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelIdentity, TextDelta, TurnCompleted
from mindroom.llm.runs import joined_texts
from tests.api.conftest import publish_api_config
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.runtime_fakes import openai_compat_app
from tests.scripted_agent_helpers import PROBE_TOOL, registered_probe_tools
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from fastapi import FastAPI

    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.api_runs import ApiRun, EndState


IDENTITY = ModelIdentity(id="test-model", provider="Ollama")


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
    install_model_providers(monkeypatch, {"default": model})
    config = run_config()
    if not priced:
        config.models["default"].pricing = None
    async with api_run_runtime(tmp_path, paths, config=config) as (_, store, service):
        with registered_probe_tools():
            await service.start()
            row, created = await service.submit("caller", None, "key", "general", "Read the note")
            assert created
            ended = await wait_ended(store.api_runs, row)
            assert ended.state == "completed", ended.error
            assert ended.output == "I will read it.\n\nAll done."
            assert ended.cost_usd == (pytest.approx(0.0004) if priced else None)
            events = await store.api_runs.events(row.id, 0)
            assert [event.kind for event in events] == ["message", "tool_started", "tool_finished", "message", "ended"]
            assert [event.number for event in events] == list(range(1, 6))
            assert events[1].data["call_id"] == events[2].data["call_id"]
            assert "contents of note" in events[2].data["result"]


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
    if not priced:
        config.models["default"].pricing = None
    async with api_run_runtime(tmp_path, paths, config=config) as (app, store, original):
        resumed = RunService(app, paths, store.api_runs)
        with registered_probe_tools():
            await original.start()
            row, _ = await original.submit("caller", None, None, "general", "Read the note")
            await asyncio.wait_for(held.wait(), 8)
            await original.close()
            stopped = await store.api_runs.get(row.id, row.caller)
            assert stopped is not None
            assert stopped.state == "running"
            next_model = ScriptedModel([answer("All done.", usage(200, 30))], identity=IDENTITY)
            install_model_providers(monkeypatch, {"default": next_model})
            await resumed.start()
            ended = await wait_ended(store.api_runs, row)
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
        await resumed.close()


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
async def test_waiting_owner_retires_on_refused_expiry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The old turn stops at its deadline without expiring the new owner's approval."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = gated_run_config(timeout_days=0.00002)
    model = ScriptedModel([calls(tool_call("read_file", "a", path="note"))], identity=IDENTITY)
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths, config=config) as (_, journal, service):
        with registered_probe_tools():
            await service.start()
            row, _ = await service.submit(PERSON, PERSON, None, "general", "Read the note")
            live = service.live(row.id)
            assert live is not None
            (approval,) = await wait_approvals(journal.api_runs, row)
            (claimed,) = await journal.api_runs.take_over("new")
            assert await asyncio.wait((live.task,), timeout=5) == ({live.task}, set())
            assert live.turn.cancelled()
            assert await journal.api_runs.get(row.id, row.caller) == claimed
            assert await journal.api_runs.open_approvals(row.id) == [approval]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_access_loss_after_pause_retains_cost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Not executing the approved call does not discard the cost of reaching the pause."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    config = gated_run_config()
    config.agents["general"].access = ResponderAccessConfig(users=[PERSON])
    model = ScriptedModel([calls(tool_call("read_file", "a", path="note"), metrics=usage(100, 20))], identity=IDENTITY)
    install_model_providers(monkeypatch, {"default": model})
    async with api_run_runtime(tmp_path, paths, config=config) as (app, journal, service):
        with registered_probe_tools():
            await service.start()
            row, _ = await service.submit(PERSON, PERSON, None, "general", "Read the note")
            (approval,) = await wait_approvals(journal.api_runs, row)
            config.agents["general"].access = ResponderAccessConfig(users=["@other:example.org"])
            publish_api_config(app, config)
            assert await service.decide(row, approval["approval_id"], "approved", None) == "accepted"
            ended = await wait_ended(journal.api_runs, row)
            assert (ended.state, ended.error) == ("failed", "Requester is no longer authorized for the agent")
            assert ended.cost_usd == pytest.approx(0.00014)
