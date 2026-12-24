"""Exercise detached runs with the real turn driver, scripted provider, and SQLite."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from mindroom.api.run_service import RunService
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.memory import MemoryConfig
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import resolve_runtime_paths
from mindroom.event_journal.api_runs import ApiRunStore
from mindroom.event_journal.store import EventJournalStore
from mindroom.llm.provider import ModelIdentity
from mindroom.llm.runs import joined_texts
from tests.api.conftest import publish_api_config
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.runtime_fakes import openai_compat_app
from tests.scripted_agent_helpers import PROBE_TOOL, registered_probe_tools
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.event_journal.api_runs import ApiRun, EndState


IDENTITY = ModelIdentity(id="test-model", provider="Ollama")


def run_config() -> Config:
    """A detached agent on a priced test model, with an inline test tool."""
    return Config(
        memory=MemoryConfig(backend="none"),
        agents={"general": AgentConfig(display_name="General", tools=[PROBE_TOOL])},
        models={"default": ModelConfig(provider="ollama", id="test-model", pricing=ModelPricing(input=1, output=2))},
    )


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
    app = openai_compat_app(paths)
    config = run_config()
    if not priced:
        config.models["default"].pricing = None
    publish_api_config(app, config)
    store = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
    service = RunService(app, paths, store.api_runs)
    try:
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
    finally:
        await service.close()
        await store.close()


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
    app = openai_compat_app(paths)
    config = run_config()
    if not priced:
        config.models["default"].pricing = None
    publish_api_config(app, config)
    store = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite3")
    original, resumed = RunService(app, paths, store.api_runs), RunService(app, paths, store.api_runs)
    try:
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
    finally:
        await resumed.close()
        await original.close()
        await store.close()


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

    async def commit_then_let_tool_try(self: ApiRunStore, run_id: str, owner: str, caller: str) -> ApiRun | None:
        live = service.live(run_id)
        assert live is not None
        saved = await cancel(self, run_id, owner, caller)
        release.set()
        await live.task
        return saved

    monkeypatch.setattr(ApiRunStore, "cancel", commit_then_let_tool_try)
    try:
        with registered_probe_tools():
            await service.start()
            row, _ = await service.submit("caller", None, None, "general", "Read the note")
            await asyncio.wait_for(waiting.wait(), 8)
            ended = await asyncio.wait_for(service.cancel(row), 8)
            assert ended.state == "cancelled"
            assert [e.kind for e in await store.api_runs.events(row.id, 0)] == ["ended"]
    finally:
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
