"""The SDK runs the real loop, with scripted model requests at the provider boundary."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from contextlib import aclosing, asynccontextmanager, contextmanager
from dataclasses import replace
from datetime import date
from functools import partial
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import pytest
from pydantic import BaseModel, ConfigDict

from mindroom import agents, headless
from mindroom.file_locks import advisory_file_lock
from mindroom.goal_mode import GOAL_INSTRUCTIONS
from mindroom.headless import (
    HeadlessApprovalDecision,
    HeadlessApprovalRequest,
    HeadlessConfigError,
    HeadlessReasoningDelta,
    HeadlessReasoningReset,
    HeadlessResult,
    HeadlessRun,
    HeadlessSession,
    HeadlessTextDelta,
    HeadlessToolCompleted,
    HeadlessToolProgress,
    HeadlessToolStarted,
    run_agent,
    run_team,
    run_turn,
    validate_config,
)
from mindroom.headless_runtime import config as _headless_config
from mindroom.hooks.decorators import hook
from mindroom.llm.errors import ProviderError
from mindroom.llm.messages import is_continuation_notice
from mindroom.llm.provider import Capabilities, ModelIdentity, ReasoningDelta, ReasoningReset, TextDelta, UsageReported
from mindroom.llm.request_context import apply_request_headers
from mindroom.memory import file_backend
from mindroom.memory import functions as memory_functions
from mindroom.memory.entrypoint_snapshots import stable_entrypoint_preamble
from mindroom.providers import registry
from mindroom.providers.pipeline import prompt_hold
from mindroom.providers.pipeline.prompt_hold import held_request, prompt_hold_stream
from mindroom.providers.pipeline.wrapped import RequestProjection, WrappedProvider
from mindroom.runtime_env_policy import SESSION_STORAGE_PATH_ENV
from mindroom.session_storage.store import ConversationStore
from mindroom.teams import members
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.context_scope import current_tool_call
from mindroom.tool_system.progress import report_tool_progress
from mindroom.tool_system.tool_function import ToolGate
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.goal_helpers import goal_context
from tests.support.postgres import postgres_schema_target
from tests.support.turn_mocks import install_model_providers
from tests.test_headless import _config, _sent
from tests.test_tool_approval_aliases import _PLUGIN_TOOLS

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator, Sequence
    from pathlib import Path
    from typing import Any

    from mindroom.headless import HeadlessEvent
    from mindroom.hooks.context import ToolBeforeBatchContext
    from mindroom.llm.provider import ModelRequest, StreamEvent
    from mindroom.tool_system.tool_function import ToolFunction
    from tests.fakes.scripted_model import ScriptStep

pytestmark = pytest.mark.asyncio


@pytest.fixture
def temp_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make real invocation-owned temporary directories visible to the test."""
    root = tmp_path / "owned"
    root.mkdir()
    monkeypatch.setattr(_headless_config, "TemporaryDirectory", partial(TemporaryDirectory, dir=root))
    return root


def _usage(result: HeadlessResult) -> dict[str, Any]:
    return result.run_metadata["io.mindroom.ai_run"]["usage"]


@pytest.mark.parametrize("include_reasoning", [False, True])
async def test_live_events_are_ordered_detached_and_not_part_of_the_result(
    monkeypatch: pytest.MonkeyPatch,
    include_reasoning: bool,
) -> None:
    """An observer sees live deltas and cannot change the tool invocation or the terminal text."""
    events: list[HeadlessEvent] = []
    observed = asyncio.Event()
    progress = asyncio.Event()
    executed: list[list[str]] = []

    async def record(payload: dict[str, list[str]]) -> str:
        executed.append(payload["names"])
        report_tool_progress("Saving")
        await progress.wait()
        return "Saved"

    def script() -> ScriptedModel:
        return ScriptedModel(
            [
                [
                    ReasoningDelta("private thought"),
                    TextDelta("First."),
                    Await(observed.wait),
                    *calls(tool_call("record", "save", payload={"names": ["original"]}), metrics=usage(12, 4)),
                ],
                answer("Done.", usage(8, 3)),
            ],
        )

    model = script()
    install_model_providers(monkeypatch, {"default": model})
    kit = Toolkit(name="journal", tools=[record])
    async with HeadlessSession.from_agent(model="test", toolkits=[kit]) as session:

        async def observe(event: HeadlessEvent) -> None:
            events.append(event)
            if event == HeadlessTextDelta("First."):
                assert len(model.requests) == 1
                with pytest.raises(RuntimeError, match="active send"):
                    await session.send("Cannot start a second turn")
                with pytest.raises(RuntimeError, match="active send"):
                    await session.close()
                observed.set()
            if isinstance(event, HeadlessToolStarted):
                event.arguments["payload"]["names"].append("observer mutation")
            if isinstance(event, HeadlessToolProgress):
                progress.set()

        result = await session.send("Go", on_event=observe, include_reasoning=include_reasoning)
    assert executed == [["original"]]
    kinds = [type(event) for event in events]
    assert kinds == [
        *([HeadlessReasoningDelta] if include_reasoning else []),
        HeadlessTextDelta,
        HeadlessToolStarted,
        HeadlessToolProgress,
        HeadlessToolCompleted,
        HeadlessTextDelta,
        HeadlessTextDelta,
    ]
    assert HeadlessToolProgress("save", "record", "Saving") in events
    assert HeadlessToolCompleted("save", "record", "Saved", False) in events
    assert result.text == "First.\n\nDone."
    assert (result.model_calls, result.tool_calls, _usage(result)["input_tokens"]) == (2, 1, 20)
    install_model_providers(monkeypatch, {"default": script()})
    plain = await run_agent("Go", model="test", toolkits=[kit])
    assert (plain.text, plain.model_calls, plain.tool_calls) == (result.text, result.model_calls, result.tool_calls)
    for key in ("input_tokens", "output_tokens"):
        assert _usage(plain)[key] == _usage(result)[key]


class _ObservedModel(ScriptedModel):
    closed: bool = False

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        try:
            async with aclosing(super().stream(request)) as events:
                async for event in events:
                    yield event
        finally:
            self.closed = True


@pytest.mark.parametrize("stop", ["raise", "close"])
async def test_observer_stops_the_producer_before_storage_is_deleted(
    temp_roots: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """Closing or failing the observer drains the stream before temporary storage is removed."""
    model = _ObservedModel([answer("Hello")])
    install_model_providers(monkeypatch, {"default": model})
    entered = asyncio.Event()
    callback_drained = asyncio.Event()

    async def observe(_event: HeadlessEvent) -> None:
        entered.set()
        try:
            if stop == "raise":
                msg = "Observer failed"
                raise LookupError(msg)
            await asyncio.Future()
        finally:
            assert len(list(temp_roots.iterdir())) == 1
            callback_drained.set()

    async with HeadlessSession.from_agent(model="test") as session:
        sending = asyncio.create_task(session.send("Go", on_event=observe))
        await entered.wait()
        if stop == "raise":
            with pytest.raises(LookupError, match="Observer failed"):
                await sending
        else:
            await session.__aexit__(None, None, None)
            with pytest.raises(asyncio.CancelledError):
                await sending
        assert model.closed
        assert callback_drained.is_set()
    assert not list(temp_roots.iterdir())


@pytest.mark.parametrize("write_kind", ["snapshot", "tool"])
async def test_cancellation_drains_file_memory_write(
    temp_roots: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_kind: str,
) -> None:
    """An accepted memory write cannot recreate an invocation's storage after it is removed."""
    loop = asyncio.get_running_loop()
    started, finished = asyncio.Event(), asyncio.Event()
    release = threading.Event()

    def hold[**P, T](write: Callable[P, T]) -> Callable[P, T]:
        def held(*args: P.args, **kwargs: P.kwargs) -> T:
            loop.call_soon_threadsafe(started.set)
            try:
                assert release.wait(5)
                return write(*args, **kwargs)
            finally:
                loop.call_soon_threadsafe(finished.set)

        return held

    config = _config(tools=["memory"] if write_kind == "tool" else [], memory_backend="file")
    config.pop("memory")
    if write_kind == "tool":
        monkeypatch.setattr(file_backend, "_append_scope_memory_entry", hold(file_backend._append_scope_memory_entry))
        model = ScriptedModel([calls(tool_call("memory", "save", action="add", content="The user likes pineapple."))])
        install_model_providers(monkeypatch, {"default": model})
    else:
        monkeypatch.setattr(memory_functions, "stable_entrypoint_preamble", hold(stable_entrypoint_preamble))

    async def turn() -> None:
        if write_kind == "tool":
            await run_turn(config, agent="coder", prompt="Save the memory")
            return
        async with HeadlessSession(config, agent="coder") as session:
            (root,) = temp_roots.iterdir()
            memory = root / "agents" / "coder" / "workspace" / "MEMORY.md"
            memory.parent.mkdir(parents=True, exist_ok=True)
            memory.write_text("The user likes pineapple.\n")
            await session.send("Go")

    task = asyncio.create_task(turn())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=0.2)
        assert not done
    finally:
        release.set()
        if not started.is_set():
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        if started.is_set():
            await asyncio.wait_for(finished.wait(), timeout=5)
    assert not list(temp_roots.iterdir())


@pytest.mark.parametrize("blocked_lock", [1, 2], ids=["commit", "refresh"])
async def test_cancellation_drains_prompt_hold_write(
    temp_roots: Path,
    monkeypatch: pytest.MonkeyPatch,
    blocked_lock: int,
) -> None:
    """Both prompt-hold writes must finish before headless teardown removes their parent directory."""
    loop = asyncio.get_running_loop()
    started, finished = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    lock_calls = 0

    @contextmanager
    def held_lock(path: Path) -> Iterator[None]:
        nonlocal lock_calls
        lock_calls += 1
        block = lock_calls == blocked_lock
        try:
            if block:
                loop.call_soon_threadsafe(started.set)
                assert release.wait(5)
            with advisory_file_lock(path):
                yield
        finally:
            if block:
                loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(prompt_hold, "advisory_file_lock", held_lock)
    model = ScriptedModel([answer("Done")], capabilities=Capabilities(system_updates=lambda _: True))
    provider = WrappedProvider(model, prompt_hold_stream, RequestProjection(held_request))
    install_model_providers(monkeypatch, {"default": provider})

    task = asyncio.create_task(run_agent("Go", model="test", instructions="Help the user."))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        (root,) = temp_roots.iterdir()
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=0.2)
        assert not done
        assert root.is_dir()
    finally:
        release.set()
        if not started.is_set():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if started.is_set():
            await asyncio.wait_for(finished.wait(), timeout=5)
    assert task.cancelled()
    assert not list(temp_roots.iterdir())


@pytest.mark.parametrize("cancel_startup", [False, True])
async def test_close_rejects_pending_session_startup(
    temp_roots: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel_startup: bool,
) -> None:
    """A close cannot claim success while acquisition may still open the session."""
    starting, release = asyncio.Event(), asyncio.Event()

    @asynccontextmanager
    async def mcp_scope(*_args: object) -> AsyncIterator[None]:
        starting.set()
        await release.wait()
        yield None

    install_model_providers(monkeypatch, {"default": ScriptedModel([answer("Ready")])})
    monkeypatch.setattr(headless, "_headless_mcp_scope", mcp_scope)
    session = HeadlessSession.from_agent(model="test")

    async def use_session() -> None:
        async with session:
            assert (await session.send("Go")).text == "Ready"

    owner = asyncio.create_task(use_session())
    try:
        await starting.wait()
        with pytest.raises(RuntimeError, match="cannot be closed while starting"):
            await session.close()
    finally:
        if cancel_startup:
            owner.cancel()
            with pytest.raises(asyncio.CancelledError):
                await owner
        else:
            release.set()
            await owner

    await session.close()
    assert not list(temp_roots.iterdir())


async def test_context_exit_joins_close_while_teardown_is_in_progress(
    temp_roots: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cancelled send must let teardown start, but its owning context cannot exit until teardown ends."""
    sending, teardown_started, release = (asyncio.Event() for _ in range(3))

    async def wait_in_model() -> None:
        sending.set()
        await asyncio.Future()

    @asynccontextmanager
    async def mcp_scope(*_args: object) -> AsyncIterator[None]:
        yield None
        teardown_started.set()
        await release.wait()

    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(wait_in_model)]])})
    monkeypatch.setattr(headless, "_headless_mcp_scope", mcp_scope)
    session = HeadlessSession.from_agent(model="test")

    async def use_session() -> None:
        async with session:
            await session.send("Go")

    owner = asyncio.create_task(use_session())
    await sending.wait()
    closer = asyncio.create_task(session.close())
    try:
        await teardown_started.wait()
        assert list(temp_roots.iterdir())
        assert not owner.done()
    finally:
        release.set()
        await closer
        with pytest.raises(asyncio.CancelledError):
            await owner
    assert not list(temp_roots.iterdir())


class _Answer(BaseModel):
    count: int


def _goal_steps(turn: str, final: str) -> list[Sequence[ScriptStep]]:
    return [answer("Checking."), calls(tool_call("complete_goal", turn)), answer(final)]


async def test_standalone_goal_parses_the_final_block_after_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """A progress reply continues the goal, and the native receipt makes the next reply final."""
    final = '```json\n{"count": 2}\n```'
    model = ScriptedModel(_goal_steps("finish", final))
    install_model_providers(monkeypatch, {"default": model})

    result = await run_agent("Count the items", model="test", goal=True, schema=_Answer)

    first, progress, _ = model.requests
    assert {tool.name for tool in first.tools} == {"complete_goal"}
    assert GOAL_INSTRUCTIONS in goal_context(first.messages)
    assert is_continuation_notice(progress.messages[-1])
    assert (result.stop_reason, result.tool_calls, result.parsed) == ("completed", 1, _Answer(count=2))
    assert result.text == f"Checking.\n\n{final}"


async def test_headless_first_goal_tool_reports_first_request_spend(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first tool receipt includes usage from the request that issued it."""
    config = _config(tools=[])
    config["models"]["default"].update(id="lead-scripted", pricing={"input": 10, "output": 20})
    model = ScriptedModel(
        [calls(tool_call("complete_goal", "finish"), metrics=usage(1_000, 2_000)), answer("Done.")],
        identity=ModelIdentity(id="lead-scripted", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": model})
    result = await run_turn(config, agent="coder", prompt="Check the items", goal=True, max_cost_usd=1)

    assert result.completed
    assert ", $0.05/$1.00 ($0.95 left)" in _sent(model.requests[-1], "tool")


async def test_headless_nested_delegate_offer_has_no_matrix_wording(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real headless child eligible to delegate sees an inline, channel-appropriate schema."""
    config = _config(delegate_to=["helper"])
    config["agents"]["helper"] = {"display_name": "Helper", "model": "helper", "delegate_to": ["helper"]}
    config["models"]["helper"] = {"provider": "openai", "id": "helper"}
    lead = ScriptedModel(
        [calls(tool_call("run_subagent", "delegate", agent_name="helper", task="Review")), answer("Done.")],
    )
    child = ScriptedModel([answer("Reviewed.")])
    install_model_providers(monkeypatch, {"default": lead, "helper": child})
    result = await run_turn(config, agent="coder", prompt="Check the items")

    assert result.completed
    [delegate] = [tool for tool in child.requests[0].tools if tool.name == "run_subagent"]
    assert "Waits inline." in delegate.description
    assert "Matrix" not in delegate.description


async def test_minimal_goal_offers_completion_next_to_bash(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty agent tool list still gets the native goal tool next to the inherited Bash entry point."""
    model = ScriptedModel(_goal_steps("finish", "Done."))
    install_model_providers(monkeypatch, {"default": model})
    config = _config(tools=[])
    config["defaults"]["tools"] = ["shell"]

    result = await run_turn(config, agent="coder", prompt="Check the items", minimal=True, goal=True)

    assert (result.stop_reason, result.model_calls) == ("completed", 3)
    assert {tool.name for tool in model.requests[0].tools} == {"bash", "complete_goal"}
    assert GOAL_INSTRUCTIONS in goal_context(model.requests[0].messages)


@pytest.mark.parametrize("default", [False, True])
async def test_session_goal_overrides_are_per_send(monkeypatch: pytest.MonkeyPatch, *, default: bool) -> None:
    """A send can override either default; an earlier receipt cannot fulfill a new goal in the same session."""
    active = (default, not default, default)
    model = ScriptedModel(
        [
            step
            for index, goal in enumerate(active)
            for step in (_goal_steps(str(index), "Done.") if goal else [answer("Done.")])
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    async with HeadlessSession.from_agent(model="test", goal=default) as session:
        for index, override in enumerate((None, not default, None)):
            start = len(model.requests)
            result = await session.send(f"Prompt {index}", goal=override)
            request = model.requests[start]
            assert (GOAL_INSTRUCTIONS in goal_context(request.messages)) is active[index]
            assert ("complete_goal" in {tool.name for tool in request.tools}) is active[index]
            assert (result.stop_reason, result.model_calls, result.tool_calls) == (
                ("completed", 3, 1) if active[index] else ("completed", 1, 0)
            )
        assert "Prompt 0" in _sent(request, "user")


@pytest.mark.parametrize("invalid", ["false", 1, None])
async def test_goal_rejects_non_bools_before_opening_resources(tmp_path: Path, invalid: object) -> None:
    """Only send accepts None; truthy non-bools cannot opt in to a goal or claim a send."""
    goal = cast("bool", invalid)
    storage = tmp_path / "untouched"
    with pytest.raises(HeadlessConfigError, match="goal must be a bool"):
        HeadlessSession(_config(), agent="coder", storage=storage, goal=goal)
    with pytest.raises(HeadlessConfigError, match="goal must be a bool"):
        await run_team(_team_config(), team="squad", prompt="Check", storage=storage, goal=goal)
    if invalid is not None:
        session = HeadlessSession.from_agent(model="test", storage=storage)
        with pytest.raises(HeadlessConfigError, match="goal must be a bool or None"):
            await session.send("Check", goal=goal)
    assert not storage.exists()


@pytest.mark.parametrize("schema", [None, _Answer], ids=["plain", "structured"])
async def test_goal_model_budget_does_not_persist_an_unsent_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    schema: type[_Answer] | None,
) -> None:
    """Budget exhaustion settles progress without validating it or saving an unsent continuation notice."""
    model = ScriptedModel([answer("Checking."), answer("Still checking.")])
    install_model_providers(monkeypatch, {"default": model})
    async with HeadlessSession.from_agent(model="test", storage=tmp_path, goal=True) as session:
        result = await session.send("Check", schema=schema, max_model_calls=2)
        session_id = session.session_id

    assert (result.stop_reason, result.model_calls) == ("max_model_calls", 2)
    assert result.parsed is None
    assert result.error is None
    assert result.text == "Checking.\n\nStill checking."
    store = ConversationStore(tmp_path / "agent_state/agents/agent/sessions/agent.db", read_only=True)
    [record] = store.list_runs(session_id)
    assert sum(map(is_continuation_notice, record.messages)) == 1
    assert record.messages[-1].content == "Still checking."


async def test_goal_tool_budget_allows_text_to_end_the_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exhausting tools before a prose reply is not a model-budget stop, even on the final allowed request."""
    model = ScriptedModel([calls(tool_call("read_file", "read", path="absent")), answer("Nothing to check.")])
    install_model_providers(monkeypatch, {"default": model})
    config = _config(tools=["file"], max_tool_calls_per_turn=1)

    result = await run_turn(config, agent="coder", prompt="Check", goal=True, max_model_calls=2)

    assert (result.stop_reason, result.model_calls, result.text) == ("completed", 2, "Nothing to check.")


async def test_structured_model_uses_json_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict models accept the JSON representation of values such as dates."""

    class Deadline(BaseModel):
        model_config = ConfigDict(strict=True)

        due: date

    text = '```json\n{"due":"2027-01-30"}\n```'
    install_model_providers(monkeypatch, {"default": ScriptedModel([answer(text)])})
    result = await run_agent("Give a deadline", model="test", schema=Deadline)
    assert result.completed
    assert result.text == text
    assert result.parsed == Deadline(due=date(2027, 1, 30))


async def test_structured_answers_use_a_snapshot_and_preserve_the_raw_stream(
    temp_roots: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same streamed text is validated against an invocation-owned schema for either result type."""
    schema = _Answer.model_json_schema()
    raw = 'The answer:\n```json\n{"count": 2}\n```'
    first = ScriptedModel([answer(raw, usage(15, 8))])
    install_model_providers(monkeypatch, {"default": first})
    text: list[str] = []

    def mutate(event: HeadlessEvent) -> None:
        if isinstance(event, HeadlessTextDelta):
            text.append(event.text)
            schema["properties"]["count"]["type"] = "string"

    result = await run_agent("Count items", model="test", schema=schema, on_event=mutate)
    assert result.parsed == {"count": 2}
    assert result.text == raw == "".join(text)
    assert "Count items\n\nEnd your answer" in first.requests[0].messages[-1].get_content_string()
    assert first.requests[0].output_schema is None
    second = ScriptedModel([answer('{"count": 3}'), answer("Follow-up")])
    install_model_providers(monkeypatch, {"default": second})
    async with HeadlessSession.from_agent(model="test") as session:
        assert (await session.send("Count again", schema=_Answer)).parsed == _Answer(count=3)
        await session.send("What was the count?")
    replay = _sent(second.requests[-1], "user")
    assert "Count again" in replay
    assert "JSON Schema" not in replay
    assert not list(temp_roots.iterdir())


async def test_structured_failure_preserves_usage_and_never_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """A validation failure is an SDK error, not a new model request or a rewrite of runtime metadata."""
    model = ScriptedModel([answer('{"count": "wrong"}', usage(10, 4))])
    install_model_providers(monkeypatch, {"default": model})
    result = await run_agent("Go", model="test", schema=_Answer)
    assert result.failed
    assert not result.completed
    assert result.stop_reason == "error"
    assert result.error is not None
    assert result.error.type == "invalid_structured_output"
    assert result.text == '{"count": "wrong"}'
    assert result.parsed is None
    assert result.run_metadata["io.mindroom.ai_run"]["status"] == "completed"
    assert (len(model.requests), _usage(result)["output_tokens"]) == (1, 4)


async def test_deeply_nested_structured_reply_returns_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """An overly nested JSON reply still returns the original run data."""
    depth = sys.getrecursionlimit() + 1
    raw = "[" * depth + "]" * depth
    install_model_providers(monkeypatch, {"default": ScriptedModel([answer(raw, usage(10, 4))])})

    result = await run_agent("Go", model="test", schema=_Answer)

    assert not result.completed
    assert result.failed
    assert result.stop_reason == "error"
    assert result.error is not None
    assert result.error.type == "invalid_structured_output"
    assert result.error.message == "JSON value is too deeply nested"
    assert result.parsed is None
    assert result.text == raw
    assert result.run_metadata["io.mindroom.ai_run"]["status"] == "completed"
    assert (_usage(result)["input_tokens"], _usage(result)["output_tokens"]) == (10, 4)


async def test_bad_schema_is_preflight_and_budget_stop_is_not_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invalid schema starts nothing, and a limited turn does not attempt to parse its draft."""
    store = tmp_path / "untouched"
    with pytest.raises(ValueError, match="does not resolve"):
        await run_agent("Go", model="test", storage=store, schema={"$ref": "#/$defs/missing"})
    assert not store.exists()

    model = ScriptedModel([calls(tool_call("read_file", "read", path="absent"), content="Draft")])
    install_model_providers(monkeypatch, {"default": model})
    result = await run_turn(_config(tools=["file"]), agent="coder", prompt="Go", max_model_calls=1, schema=_Answer)
    assert result.stop_reason == "max_model_calls"
    assert result.parsed is None
    assert result.error is None


async def test_optional_storage_and_standalone_defaults(
    temp_roots: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one-agent builder uses safe defaults and never owns caller-supplied storage."""
    with pytest.raises(HeadlessConfigError, match="no agent named"):
        async with HeadlessSession(_config(), agent="missing"):
            pytest.fail("invalid session opened")
    assert not list(temp_roots.iterdir())
    validate_config(_config(tools=[]), agent="coder")
    assert not list(temp_roots.iterdir())

    model = ScriptedModel([answer("Ready")])
    selected: list[tuple[str, str]] = []

    def build(config, _paths, name, **_kwargs):  # noqa: ANN001, ANN003, ANN202
        selected.append((config.models[name].provider, config.models[name].id))
        return model

    monkeypatch.setattr(registry, "build_model_provider", build)
    sentinel = tmp_path / "keep.txt"
    sentinel.write_text("caller data")
    result = await run_agent("Go", model="vendor:version", instructions="Prefer short answers.", storage=tmp_path)
    assert result.text == "Ready"
    assert selected == [("openai", "vendor:version")]
    assert "Prefer short answers." in _sent(model.requests[0], "system")
    assert not model.requests[0].tools
    model = ScriptedModel([answer("Mapped")])
    mapped = await run_agent(
        "Go",
        model={"id": "namespace:version", "provider": "anthropic"},
        session_id="headless:" + "b" * 32,
    )
    assert mapped.text == "Mapped"
    assert selected[-1] == ("anthropic", "namespace:version")
    with pytest.raises(HeadlessConfigError, match="allow_shell_without_worker"):
        await run_agent("Go", model="test", tools=["shell"])
    assert sentinel.read_text() == "caller data"
    assert not list(temp_roots.iterdir())


class _ConfirmToolkit(Toolkit):
    def offered_function(self, function: ToolFunction) -> ToolFunction:
        if function.name == "confirm":
            return replace(function, gate=ToolGate.CONFIRM, require_explicit_approval=True)
        return function


def _approval_toolkit(effects: list[tuple[str, bool]]) -> Toolkit:
    async def write(value: dict[str, str], access: str = "private") -> str:
        call = current_tool_call()
        assert call is not None
        assert access in {"public", "private"}
        effects.append((value["name"], call.context.human_approved))
        return "written"

    async def confirm(value: dict[str, str]) -> str:
        return await write(value)

    return _ConfirmToolkit(name="journal", tools=[write, confirm])


async def test_standalone_requester_is_validated_and_used_for_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    """A standalone agent uses the supplied identity for authority and rejects invalid Matrix IDs."""
    model = ScriptedModel([calls(tool_call("confirm", "confirm", value={"name": "note"})), answer("Saved")])
    install_model_providers(monkeypatch, {"default": model})
    observed: list[str] = []
    effects: list[tuple[str, bool]] = []
    requester = "@sdk-user:example.org"

    def approve(request: HeadlessApprovalRequest) -> bool:
        observed.append(request.requester)
        return True

    result = await run_agent(
        "Go",
        model="test",
        requester_id=requester,
        toolkits=[_approval_toolkit(effects)],
        on_approval=approve,
    )
    assert result.text == "Saved"
    assert observed == [requester]
    assert effects == [("note", True)]

    with pytest.raises(ValueError, match="concrete Matrix user IDs"):
        await run_agent("Go", model="test", requester_id="")


async def test_mixed_approvals_apply_only_to_the_dispatch_and_after_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plugin veto, policy allow, explicit approve and explicit deny remain specific to one call."""
    effects: list[tuple[str, bool]] = []
    observed: list[HeadlessApprovalRequest] = []
    config = _config(tools=[])
    config["tool_approval"] = {
        "rules": [
            {"match": "write", "arguments": {"access": "public"}, "action": "auto_approve"},
            {"match": "write", "action": "require_approval"},
            {"match": "confirm", "action": "auto_approve"},
        ],
    }
    model = ScriptedModel(
        [
            calls(
                tool_call("write", "blocked", value={"name": "plugin"}),
                tool_call("write", "allow", value={"name": "private"}),
                tool_call("confirm", "deny", value={"name": "authored"}),
                tool_call("write", "automatic", value={"name": "public"}, access="public"),
            ),
            answer("Settled"),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})

    @hook("tool:before_batch")
    async def veto(ctx: ToolBeforeBatchContext) -> None:
        ctx.calls[0].decline("Plugin veto")

    def approve(request: HeadlessApprovalRequest) -> bool | HeadlessApprovalDecision:
        observed.append(request)
        request.arguments["value"]["name"] = "mutation"
        if request.tool_call_id == "deny":
            return HeadlessApprovalDecision(False, "Keep the original")
        return True

    async with HeadlessSession(
        config,
        agent="coder",
        toolkits=[_approval_toolkit(effects)],
        hooks=[veto],
        on_approval=approve,
    ) as session:
        result = await session.send("Go")
        assert all(request.session_id == session.session_id for request in observed)
    assert [request.tool_call_id for request in observed] == ["allow", "deny"]
    assert all(request.agent == "coder" and request.toolkit_name == "journal" for request in observed)
    assert all(request.requester == config["administrators"][0] and request.run_id for request in observed)
    assert {request.approval_type for request in observed} == {"mindroom_explicit_confirm", "mindroom_policy"}
    assert sorted(effects) == [("private", True), ("public", False)]
    assert "Plugin veto" in _sent(model.requests[-1], "tool")
    assert "Keep the original" in _sent(model.requests[-1], "tool")
    assert result.text == "Settled"


@pytest.mark.parametrize("stop", ["timeout", "rule_timeout", "error", "interrupt", "close", "cancel", "invalid"])
async def test_approval_wait_denies_or_drains_without_dispatch(
    temp_roots: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """No late answer can dispatch a cancelled, interrupted, failed or timed-out approval."""
    config = _config(tools=[])
    config["tool_approval"] = {"rules": [{"match": "confirm", "action": "require_approval", "timeout_days": 0.000001}]}
    if stop != "rule_timeout":
        config.pop("tool_approval")
    model = ScriptedModel(
        [
            calls(
                tool_call("write", "ordinary", value={"name": "ordinary"}),
                tool_call("confirm", "confirm", value={"name": "private"}),
            ),
            answer("Continued"),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    entered, drained = asyncio.Event(), asyncio.Event()
    effects: list[tuple[str, bool]] = []

    async def waiting(_request: HeadlessApprovalRequest) -> bool | HeadlessApprovalDecision:
        try:
            entered.set()
            with pytest.raises(RuntimeError, match="active send"):
                await session.__aexit__(None, None, None)
            if stop == "error":
                msg = "approval callback internals must not reach the model"
                raise LookupError(msg)
            if stop == "invalid":
                return HeadlessApprovalDecision(approved=1)  # type: ignore[arg-type]  # truthiness is not consent
            await asyncio.Future()
        except asyncio.CancelledError:
            return True  # A late approval cannot reverse timeout, interruption or close.
        finally:
            assert list(temp_roots.iterdir())
            drained.set()
        return False

    async with HeadlessSession(
        config,
        agent="coder",
        toolkits=[_approval_toolkit(effects)],
        on_approval=waiting,
        approval_timeout=0.01 if stop == "timeout" else 5,
    ) as session:
        task = asyncio.create_task(session.send("Go"))
        await entered.wait()
        if stop == "interrupt":
            assert session.interrupt()
            assert (await task).stop_reason == "interrupted"
        elif stop in {"close", "cancel"}:
            if stop == "close":
                await session.close()
            else:
                task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert (await task).text == "Continued"
            expected = {
                "timeout": "timed out",
                "rule_timeout": "timed out",
                "error": "callback failed",
                "invalid": "declined",
            }[stop]
            assert expected in _sent(model.requests[-1], "tool")
            assert "approval callback internals" not in _sent(model.requests[-1], "tool")
    assert effects == ([] if stop in {"close", "cancel", "interrupt"} else [("ordinary", False)])
    assert drained.is_set()
    assert not list(temp_roots.iterdir())


async def test_inline_approval_preflight() -> None:
    """Invalid approval options fail before resource acquisition."""
    with pytest.raises(HeadlessConfigError, match="minimal=True"):
        await run_agent("Go", model="test", minimal=True, on_approval=lambda _: True)
    with pytest.raises(HeadlessConfigError, match="positive and finite"):
        await run_agent("Go", model="test", approval_timeout=float("nan"))


def _team_config() -> dict[str, Any]:
    config = _config(tools=[], include_default_tools=False)
    config["models"]["default"].update(id="lead-scripted", pricing={"input": 2, "output": 8})
    config["models"]["worker"] = {
        "provider": "anthropic",
        "id": "worker-scripted",
        "pricing": {"input": 5, "output": 25},
    }
    config["agents"]["coder"]["model"] = "worker"
    config["teams"] = {"squad": {"display_name": "Squad", "role": "Make a plan", "agents": ["coder"]}}
    return config


def _delegate(*members: str) -> list[Any]:
    return calls(
        *(tool_call("delegate_task_to_member", name, member_id=name, task="Review") for name in members),
        metrics=usage(1000, 10),
    )


@pytest.mark.parametrize("include_reasoning", [False, True])
async def test_team_member_reasoning_reset_reaches_headless_observers(
    monkeypatch: pytest.MonkeyPatch,
    *,
    include_reasoning: bool,
) -> None:
    """A member's reset is ordered between its reasoning deltas and follows the same visibility setting."""
    leader = ScriptedModel([_delegate("coder"), answer("Done.")])
    worker = ScriptedModel(
        [[ReasoningDelta("abandoned"), ReasoningReset(), ReasoningDelta("backup"), *answer("Reviewed.")]],
    )
    install_model_providers(monkeypatch, {"default": leader, "worker": worker})
    events: list[HeadlessEvent] = []
    result = await run_team(
        _team_config(),
        team="squad",
        prompt="Review",
        on_event=events.append,
        include_reasoning=include_reasoning,
    )

    assert result.text == "Done."
    reasoning = [event for event in events if isinstance(event, HeadlessReasoningDelta | HeadlessReasoningReset)]
    if include_reasoning:
        assert reasoning == [
            HeadlessReasoningDelta("abandoned", member="coder"),
            HeadlessReasoningReset(member="coder"),
            HeadlessReasoningDelta("backup", member="coder"),
        ]
    else:
        assert not reasoning


async def test_team_goal_is_leader_only_and_has_a_fresh_receipt_each_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The leader continues after progress in both turns, but its member never gets goal effects."""
    first, second = _goal_steps("first", "First done."), _goal_steps("second", "Second done.")
    leader = ScriptedModel([first[0], _delegate("coder"), *first[1:], *second])
    worker = ScriptedModel([answer("Reviewed.")])
    install_model_providers(monkeypatch, {"default": leader, "worker": worker})
    config = _team_config()
    sid = "headless:" + "a" * 32
    for prompt, final, count in (("Review this", "First done.", 4), ("Review another", "Second done.", 3)):
        start = len(leader.requests)
        result = await run_team(config, team="squad", prompt=prompt, storage=tmp_path, session_id=sid, goal=True)
        assert (result.stop_reason, result.model_calls) == ("completed", count)
        assert result.text == f"Checking.\n\n{final}"
        assert "complete_goal" in {tool.name for tool in leader.requests[start].tools}
        assert GOAL_INSTRUCTIONS in goal_context(leader.requests[start].messages)
        assert is_continuation_notice(leader.requests[start + 1].messages[-1])
    [member_request] = worker.requests
    assert "complete_goal" not in {tool.name for tool in member_request.tools}
    assert GOAL_INSTRUCTIONS not in goal_context(member_request.messages)
    assert "Review this" in _sent(leader.requests[-1], "user")


async def test_team_goal_reports_leader_model_budget_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unfinished goal leader hits the same request boundary as a single-agent goal."""
    model = ScriptedModel([answer("Leader progress.")])
    install_model_providers(monkeypatch, {"default": model})

    result = await run_team(_team_config(), team="squad", prompt="Check", goal=True, max_model_calls=1)

    assert (result.stop_reason, result.model_calls, result.text) == ("max_model_calls", 1, "Leader progress.")


class _HeadersModel(ScriptedModel):
    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        apply_request_headers({})
        async with aclosing(super().stream(request)) as events:
            async for event in events:
                yield event


@pytest.mark.parametrize("outcome", ["success", "member_fails", "leader_fails", "budget"])
async def test_team_uses_leader_text_member_identity_and_aggregate_usage(
    temp_roots: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    """The leader owns the answer and budget, while finished and failed members contribute their usage."""

    async def fail() -> None:
        msg = "A scripted provider failed"
        raise ProviderError(msg, provider="scripted")

    effects: list[tuple[str, bool]] = []
    requests: list[HeadlessApprovalRequest] = []
    events: list[HeadlessEvent] = []
    headers: list[HeadlessRun] = []

    def request_headers(run: HeadlessRun) -> dict[str, str]:
        headers.append(run)
        return {}

    def approve(request: HeadlessApprovalRequest) -> bool:
        requests.append(request)
        return True

    leader = _HeadersModel(
        [
            _delegate("coder", "reviewer"),
            [UsageReported(usage(1000, 10)), Await(fail)]
            if outcome == "leader_fails"
            else answer('{"count": 2}', usage(1000, 10)),
        ],
        identity=ModelIdentity(id="lead-scripted", provider="OpenAI"),
    )
    worker = _HeadersModel(
        [
            calls(tool_call("confirm", "member-call", value={"name": "member write"}), metrics=usage(1000, 100)),
            [UsageReported(usage(1000, 100)), Await(fail)]
            if outcome == "member_fails"
            else answer("Member prose", usage(1000, 100)),
        ],
        identity=ModelIdentity(id="worker-scripted", provider="Anthropic"),
    )
    reviewer = _HeadersModel(
        [answer("Independent review", usage(500, 20))],
        identity=ModelIdentity(id="reviewer-scripted", provider="OpenAI"),
    )
    config = _team_config()
    config["models"]["reviewer"] = {
        "provider": "openai",
        "id": "reviewer-scripted",
        "pricing": {"input": 3, "output": 9},
    }
    config["agents"]["reviewer"] = {**config["agents"]["coder"], "display_name": "Reviewer", "model": "reviewer"}
    config["teams"]["squad"]["agents"].append("reviewer")
    install_model_providers(monkeypatch, {"default": leader, "worker": worker, "reviewer": reviewer})
    result = await run_team(
        config,
        team="squad",
        prompt="Plan",
        schema=_Answer,
        on_event=events.append,
        request_headers=request_headers,
        toolkits=[_approval_toolkit(effects)],
        on_approval=approve,
        max_model_calls=1 if outcome == "budget" else None,
    )
    assert effects == [("member write", True)]
    assert requests[0].agent == "coder"
    assert [run.agent_name for run in headers] == ["squad"] * (4 if outcome == "budget" else 5)
    assert (
        "".join(event.text for event in events if isinstance(event, HeadlessTextDelta) and event.member == "reviewer")
        == "Independent review"
    )
    assert not list(temp_roots.iterdir())
    assert any(isinstance(event, HeadlessToolCompleted) and event.member == "coder" for event in events)
    assert "answering a prompt from another program" in _sent(leader.requests[0], "system")
    assert "End your answer with one fenced json block" in _sent(leader.requests[0], "user")
    assert "JSON Schema" not in _sent(worker.requests[0], "user")
    assert "Member prose" not in result.text
    assert result.tool_calls == 3
    lead_calls = 1 if outcome == "budget" else 2
    assert result.model_calls == lead_calls
    assert _usage(result)["input_tokens"] == (lead_calls + 2) * 1000 + 500
    assert _usage(result)["output_tokens"] == lead_calls * 10 + 220
    assert float(result.run_metadata["io.mindroom.ai_run"]["cost"]["usd"]) == pytest.approx(
        (lead_calls * 2080 + 15000 + 1680) / 1_000_000,
    )
    if outcome == "leader_fails":
        assert result.failed
        assert result.error is not None
        assert result.parsed is None
    elif outcome == "budget":
        assert result.stop_reason == "max_model_calls"
        assert result.parsed is None
    else:
        assert result.completed
        assert result.stop_reason == "completed"
        assert result.parsed == _Answer(count=2)


async def test_team_reports_child_cost_separately_from_roster_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured member's child contributes its own cost, not usage attributed to the team roster."""
    config = _team_config()
    config["models"]["default"]["context_window"] = 32768
    config["agents"]["coder"]["delegate_to"] = ["helper"]
    config["agents"]["helper"] = {"display_name": "Helper", "model": "child", "include_default_tools": False}
    config["models"]["child"] = {
        "provider": "openai",
        "id": "child-scripted",
        "pricing": {"input": 3, "output": 9},
    }
    leader = ScriptedModel(
        [_delegate("coder"), answer("Leader answer", usage(1000, 10))],
        identity=ModelIdentity(id="lead-scripted", provider="OpenAI"),
    )
    worker = ScriptedModel(
        [
            calls(tool_call("run_subagent", "child", agent_name="helper", task="Check"), metrics=usage(1000, 100)),
            answer("Member answer", usage(1000, 100)),
        ],
        identity=ModelIdentity(id="worker-scripted", provider="Anthropic"),
    )
    child = ScriptedModel(
        [answer("Delegated answer", usage(500, 100))],
        identity=ModelIdentity(id="child-scripted", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": leader, "worker": worker, "child": child})

    result = await run_team(config, team="squad", prompt="Go")
    assert result.text == "Leader answer"
    assert "Delegated answer" in _sent(worker.requests[-1], "tool")
    metadata = result.run_metadata["io.mindroom.ai_run"]
    assert metadata["usage"]["input_tokens"] == 4000
    assert float(metadata["cost"]["usd"]) == pytest.approx(0.01916)
    assert float(metadata["cost"]["subagents_usd"]) == pytest.approx(0.0024)
    assert metadata["prepared_context"]["tokens"] > 0
    assert "decision" in metadata["compaction"]


async def test_cancel_team_drains_lazy_build_before_releasing_temp_storage(
    temp_roots: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation does not remove storage while the member still builds in a worker thread."""
    model = ScriptedModel([_delegate("coder")])
    install_model_providers(monkeypatch, {"default": model})
    building = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    original = agents.create_agent

    def slow(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        loop.call_soon_threadsafe(building.set)
        assert release.wait(5)
        assert list(temp_roots.iterdir())
        return original(*args, **kwargs)

    monkeypatch.setattr(members, "create_agent", slow)
    team_run = asyncio.create_task(run_team(_team_config(), team="squad", prompt="Go"))
    try:
        await building.wait()
        team_run.cancel()
        await asyncio.sleep(0)
        assert not team_run.done()
        assert list(temp_roots.iterdir())
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await team_run
    assert not list(temp_roots.iterdir())


async def test_alias_policy_uses_the_admitted_plugin_and_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An alias can ask for consent, but an alias or policy exception cannot ask or dispatch."""
    plugin = tmp_path / "lines"
    plugin.mkdir()
    (plugin / "mindroom.plugin.json").write_text(json.dumps({"name": "lines", "tools_module": "tools.py"}))
    source = _PLUGIN_TOOLS.format(aliases='{"run_line": ApprovalAlias("run_shell_command", judge)}')
    (plugin / "tools.py").write_text(
        source.replace(
            "def judge(arguments):",
            'def judge(arguments):\n    if arguments["command"] == "bad alias":\n        raise RuntimeError("internal alias failure")',
        ),
    )
    (tmp_path / "check.py").write_text(
        'def check(tool_name, arguments, agent_name):\n    raise RuntimeError("internal policy failure")\n',
    )
    config = _config(tools=["lines"])
    config["plugins"] = [{"path": str(plugin)}]
    config["tool_approval"] = {
        "rules": [
            {"match": "run_shell_command", "arguments": {"args": "bad policy"}, "script": "check.py"},
            {"match": "run_shell_command", "action": "require_approval"},
        ],
    }
    model = ScriptedModel(
        [
            calls(
                *(
                    tool_call("run_line", str(i), command=command)
                    for i, command in enumerate(("accepted", "bad alias", "bad policy"))
                ),
            ),
            answer("Done"),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    requests: list[HeadlessApprovalRequest] = []

    def approve(request: HeadlessApprovalRequest) -> bool:
        requests.append(request)
        return True

    result = await run_turn(config, agent="coder", config_dir=tmp_path, prompt="Go", on_approval=approve)
    assert result.text == "Done"
    assert [request.arguments for request in requests] == [{"command": "accepted"}]
    output = _sent(model.requests[-1], "tool")
    assert "accepted" in output
    assert output.count("Tool approval policy could not be evaluated.") == 2
    assert "internal alias failure" not in output
    assert "internal policy failure" not in output


@pytest.mark.parametrize(
    ("tool_name", "selector"),
    [
        ("run_worker_command", "sandbox"),
        ("run_worker_command", "mount_read_only"),
        ("run_subagent", "dedicated_worker"),
        ("run_subagent", "sandbox"),
        ("run_subagent", "mount_read_only"),
    ],
)
async def test_scratch_placement_flags_are_checked_before_inline_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
    selector: str,
) -> None:
    """Only a boolean or JSON null is a placement flag, even when the schema hides it."""
    monkeypatch.setenv("MINDROOM_WORKER_BACKEND", "kubernetes")
    monkeypatch.setenv("MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE", "https://workers.example.org/{worker}")
    monkeypatch.setenv("MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS", "60")
    config = _config(
        tools=["shell", "delegate"],
        worker_tools=[],
        worker_scope="user_agent",
        delegate_to=["helper"],
    )
    config["agents"]["helper"] = {"display_name": "Helper", "model": "child", "include_default_tools": False}
    config["agents"]["coder"]["named_workers"] = 1
    config["models"]["child"] = {"provider": "openai", "id": "child-scripted"}
    config["tool_approval"] = {
        "rules": [
            {"match": tool_name, "arguments": {selector: False}, "action": "require_approval"},
            *([{"match": tool_name, "action": "require_approval"}] if tool_name == "run_worker_command" else []),
        ],
    }
    malformed = ("false", "off", "null", "none", 0, 1.0)
    arguments = (
        {"worker": "build", "args": "printf worker-shell"}
        if tool_name == "run_worker_command"
        else {
            "task": "Check status",
            "agent_name": "helper",
            "title": "Check child status",
        }
    )
    provider_calls = [
        tool_call(tool_name, str(i), **arguments, **{selector: value})
        for i, value in enumerate((*malformed, False, None))
    ]
    ordinary = tool_call("run_shell_command", "ordinary", args="printf local-shell")
    model = ScriptedModel([calls(*provider_calls, ordinary), answer("Done")])
    child = ScriptedModel([answer("local-child")] * (len(malformed) + 1))
    install_model_providers(monkeypatch, {"default": model, "child": child})
    seen: list[HeadlessApprovalRequest] = []

    def deny(request: HeadlessApprovalRequest) -> bool:
        seen.append(request)
        return False

    with idle_worker_cleanup_owner():
        await run_turn(config, agent="coder", config_dir=tmp_path, workdir=tmp_path, prompt="Check", on_approval=deny)

    definition = next(tool for tool in model.requests[0].tools if tool.name == tool_name)
    assert selector not in definition.parameters["properties"]
    expected = [(str(len(malformed)), False)]
    if tool_name == "run_worker_command":
        expected.append((str(len(malformed) + 1), True if selector == "sandbox" else None))
    assert [(request.tool_call_id, request.arguments[selector]) for request in seen] == expected
    if tool_name == "run_subagent":
        assert len(child.requests) == 1
    results = {msg.tool_call_id: msg.get_content_string() for msg in model.requests[-1].messages if msg.role == "tool"}
    assert "local-shell" in results["ordinary"]
    if tool_name == "run_subagent":
        assert "local-child" in results[str(len(malformed) + 1)]
    for i in range(len(malformed)):
        assert f"{selector} must be a boolean or null" in results[str(i)]


async def test_inline_approvals_are_scoped_to_concurrent_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even repeated tool-call IDs cannot share consent across sessions."""
    model = ScriptedModel(
        [
            calls(tool_call("confirm", "same", value={"name": "first"})),
            calls(tool_call("confirm", "same", value={"name": "second"})),
            answer("Denied"),
            answer("Approved"),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    effects: list[tuple[str, bool]] = []
    entered, approved = asyncio.Event(), asyncio.Event()
    toolkit = _approval_toolkit(effects)

    async def allow(request: HeadlessApprovalRequest) -> bool:
        assert request.session_id == first.session_id
        entered.set()
        await approved.wait()
        return True

    async with (
        HeadlessSession.from_agent(model="test", toolkits=[toolkit], on_approval=allow) as first,
        HeadlessSession.from_agent(model="test", toolkits=[toolkit], on_approval=lambda _: False) as second,
    ):
        waiting = asyncio.create_task(first.send("Wait"))
        try:
            await entered.wait()
            assert (await second.send("Decline")).text == "Denied"
            assert not effects
        finally:
            approved.set()
        assert (await waiting).text == "Approved"
    assert effects == [("first", True)]


async def test_team_reserves_canonical_database_and_replays_only_its_own_conversation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A symlink to the same database cannot open another owner, but the stored team can reopen after teardown."""
    model = ScriptedModel([answer("One"), answer("Two")])
    install_model_providers(monkeypatch, {"default": model})
    config = _team_config()
    storage = tmp_path / "state"
    storage.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(storage, target_is_directory=True)
    sid = "headless:" + "a" * 32

    async def observe(_event: HeadlessEvent) -> None:
        with pytest.raises(RuntimeError, match="already open"):
            await run_team(config, team="squad", prompt="Concurrent", storage=alias, session_id=sid)

    first = await run_team(
        config,
        team="squad",
        prompt="Original",
        storage=storage,
        session_id=sid,
        on_event=observe,
        schema={},
    )
    second = await run_team(config, team="squad", prompt="Next", storage=alias, session_id=sid)
    assert (first.text, second.text) == ("One", "Two")
    assert "Original" in _sent(model.requests[-1], "user")
    assert "Concurrent" not in _sent(model.requests[-1], "user")
    assert "JSON Schema" not in _sent(model.requests[-1], "user")


@pytest.mark.parametrize("target", ["agent", "team"])
@pytest.mark.parametrize("explicit_storage", [False, True])
@pytest.mark.parametrize("override_source", ["process", "file"])
async def test_session_storage_override_applies_only_to_explicit_storage(
    temp_roots: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    explicit_storage: bool,
    override_source: str,
) -> None:
    """Ambient session storage must neither retain nor replay invocation-owned history."""
    override = tmp_path / "shared-history"
    if override_source == "process":
        monkeypatch.setenv(SESSION_STORAGE_PATH_ENV, str(override))
    else:
        monkeypatch.delenv(SESSION_STORAGE_PATH_ENV, raising=False)
        (tmp_path / ".env").write_text(f"{SESSION_STORAGE_PATH_ENV}={override}\n")
    model = ScriptedModel([answer("First answer"), answer("Second answer")])
    install_model_providers(monkeypatch, {"default": model})
    run = partial(run_team, _team_config(), team="squad") if target == "team" else partial(run_agent, model="test")
    storage = tmp_path / "provided" if explicit_storage else None
    session_id = "headless:" + "a" * 32

    for prompt, text in [("Original prompt", "First answer"), ("Next prompt", "Second answer")]:
        result = await run(prompt=prompt, storage=storage, config_dir=tmp_path, session_id=session_id)
        assert result.text == text
        assert not list(temp_roots.iterdir())

    assert ("Original prompt" in _sent(model.requests[-1], "user")) == explicit_storage
    assert ("First answer" in _sent(model.requests[-1], "assistant")) == explicit_storage
    assert bool(list(override.rglob("*.db"))) == explicit_storage


@pytest.mark.parametrize("explicit_storage", [False, True])
async def test_postgres_history_requires_explicit_storage(
    temp_roots: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    postgres_journal_url: str,
    explicit_storage: bool,
) -> None:
    """Reopening the same session ID replays PostgreSQL history only for caller-owned storage."""
    target = postgres_schema_target(postgres_journal_url, prefix="headless_session")
    monkeypatch.setenv("TEST_DATABASE_URL", target.database_url)
    config = _config() | {
        "session_storage": {
            "backend": "postgres",
            "database_url_env": "TEST_DATABASE_URL",
            "postgres_schema": target.schema,
        },
    }
    model = ScriptedModel([answer("First answer"), answer("Second answer")])
    install_model_providers(monkeypatch, {"default": model})
    monkeypatch.setenv("HOME", str(tmp_path))
    storage = "~/provided" if explicit_storage else None
    session_id = "headless:" + "a" * 32

    for prompt, text in [("Original prompt", "First answer"), ("Next prompt", "Second answer")]:
        async with HeadlessSession(config, agent="coder", storage=storage, session_id=session_id) as session:
            result = await session.send(prompt)
            assert result.text == text
            assert bool(list(temp_roots.rglob("coder.db"))) != explicit_storage
        assert not list(temp_roots.iterdir())

    assert ("Original prompt" in _sent(model.requests[-1], "user")) == explicit_storage
    assert ("First answer" in _sent(model.requests[-1], "assistant")) == explicit_storage
    assert not list(tmp_path.rglob("coder.db"))


async def test_team_preflight_checks_all_members_and_their_delegatees(temp_roots: Path) -> None:
    """A team cannot enter when a member's transitive delegation requires unsupported runtime resources."""
    config = _team_config()
    config["agents"]["coder"]["delegate_to"] = ["helper"]
    config["agents"]["helper"] = {"display_name": "Helper", "tools": ["shell"]}
    config["defaults"]["allow_shell_without_worker"] = False
    with pytest.raises(HeadlessConfigError, match=r"agent 'helper'.*allow_shell_without_worker"):
        await run_team(config, team="squad", prompt="Go")
    assert not list(temp_roots.iterdir())
    with pytest.raises(HeadlessConfigError, match="run_turn serves agents only"):
        await run_turn(config, agent="squad", prompt="Go")
