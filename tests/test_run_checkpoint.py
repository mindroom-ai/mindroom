"""A run's checkpoints, and the recovery of a run a restart or its user cut short (``history.run_checkpoint``)."""

from __future__ import annotations

import asyncio
import html
import json
import shutil
import sqlite3
import threading
from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock, call

import pytest

from mindroom import loop_hooks
from mindroom import reply_lifecycle as rl
from mindroom.agent_loop.model_loop import EMPTY_REQUEST, NO_HOOKS, ContinueText, LoopHooks, SendRequest, StopText
from mindroom.agent_loop.output_limit import _EMPTY_OUTPUT_LIMIT_NOTICE
from mindroom.agent_loop.run import resume_agent, run_agent
from mindroom.ai import TurnResult, ai_response
from mindroom.ai_policy import AIPolicyError
from mindroom.cancellation import request_task_cancel
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.dispatch_source import ScheduledHistoryBudget
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision, approval_arguments_digest
from mindroom.goal_mode import GOAL_CONTINUATION_NOTICE_TEXT
from mindroom.history.conversation_text import utterances
from mindroom.history.interrupted_replay import is_interrupted_replay_run
from mindroom.history.request_messages import build_resume_request, scope_history_messages
from mindroom.history.run_checkpoint import (
    FAILED_TURN_NOTE,
    INTERRUPTED_CALL_RESULT,
    STOPPED_BY_USER_NOTE,
    checkpoint_hooks,
    is_recovered_run,
    link_response_event,
    recover_failed_run,
    recover_interrupted_run,
    recover_interrupted_turn,
    save_run_checkpoint,
)
from mindroom.history.storage import new_scope_session, remove_history_of_redacted_events
from mindroom.history.types import HistoryScope
from mindroom.hooks.decorators import hook
from mindroom.hooks.enrichment import continuation_notice_message, runtime_enrichment_message
from mindroom.hooks.types import EVENT_TOOL_BEFORE_BATCH
from mindroom.llm.errors import (
    QUOTA_EXHAUSTED,
    STREAM_STALLED,
    TRANSPORT_TIMEOUT,
    AuthenticationFailed,
    ContextWindowExceeded,
    ModelOutputLimitError,
    ModelSafeguardRefusal,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
)
from mindroom.llm.media import VIEWED_IMAGE_ID_PREFIX, Image
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import (
    CONTEXT_GAUGE_KEY,
    MEDIA_FOLLOW_UP_TEXT,
    Message,
    is_continuation_notice,
    is_media_follow_up,
)
from mindroom.llm.provider import TextDelta, ToolCallReady, TurnCompleted, UsageReported
from mindroom.llm.request_identity import request_prefixes
from mindroom.llm.runs import RunRecord, RunStatus, SettledTool, TeamRunRecord, ToolExecution
from mindroom.llm.usage import MessageMetrics, ProviderCall, RunMetrics
from mindroom.owner_run_options import OwnerRun, OwnerRunOption, restore_owner_run
from mindroom.providers.anthropic.wire import format_claude_messages
from mindroom.providers.claude_wire_blocks import CLAUDE_BLOCKS_KEY
from mindroom.providers.gemini.wire import MediaRoute, format_contents
from mindroom.providers.openai.responses_wire import ResponsesWire, responses_request_kwargs
from mindroom.providers.openai.settings import ResponsesSettings
from mindroom.reply_turn.enrichment import interrupted_attempt_model_prompt
from mindroom.response_turn import TurnSinks, build_matrix_run_metadata
from mindroom.run_metadata_keys import (
    AI_RUN_METADATA_KEY,
    CONTINUED_RUNS_METADATA_KEY,
    MATRIX_RESPONSE_EVENT_ID_METADATA_KEY,
)
from mindroom.run_storage import RunStorage
from mindroom.session_storage import store as store_module
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.postgres_backend import PostgresBackend, StoreKey
from mindroom.session_storage.store import ConversationStore, persist_to
from mindroom.session_storage.summary_rows import Fold, StoredPrefixProof, append_summary
from mindroom.tool_system.events import ToolTraceEntry
from mindroom.tool_system.tool_function import ToolValue
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.usage.storage import run_usage_snapshot
from tests.access_schema_support import with_responder_access
from tests.agent_loop.helpers import add, collect, context, gated, run_loop, spec, toolkit
from tests.delegation_helpers import ScriptedAgents, _runtime_paths, inline_delegation_config, respond
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, raw_tool_call, tool_call, usage
from tests.history_helpers import compact_runs
from tests.identity_helpers import entity_ids
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for
from tests.scripted_agent_helpers import PROBE_TOOL, ProbeTools, registered_probe_tools, stored_runs
from tests.support.plugins import publish_hook_plugin
from tests.support.turn_mocks import install_model_providers, make_turn_context

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Sequence
    from pathlib import Path

    from mindroom.agent_loop.model_loop import LoopState, TextContinuation
    from mindroom.agent_loop.tools import PlannedCall
    from mindroom.hooks.context import ToolBeforeBatchContext
    from mindroom.llm.provider import ModelRequest
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.store import SaveOutcome
    from mindroom.session_storage.types import ConversationSession

_SCOPE = HistoryScope(kind="agent", scope_id="general")
_SESSION = "session-1"
_EVENT = "$question"


@pytest.fixture(autouse=True)
def _probe_tools() -> Iterator[None]:
    with registered_probe_tools():
        yield


def _config(storage: Path) -> Config:
    config = bind_runtime_paths(
        Config(
            agents={"general": AgentConfig(display_name="General", tools=[PROBE_TOOL])},
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        resolve_runtime_paths(config_path=storage / "config.yaml", storage_path=storage),
    )
    config.memory.backend = "none"
    return config


async def _respond(
    config: Config,
    prompt: str = "Do the work",
    event_id: str = _EVENT,
    *,
    model_prompt: str | None = None,
    scheduled_history_budget: ScheduledHistoryBudget | None = None,
    sinks: TurnSinks | None = None,
    owner_run: OwnerRun | None = None,
    recovered_model_calls: int = 0,
) -> TurnResult:
    ctx = replace(
        make_turn_context(
            "general",
            session_id=_SESSION,
            matrix_run_metadata=build_matrix_run_metadata(event_id, []),
            scheduled_history_budget=scheduled_history_budget,
        ),
        prompt=prompt,
        model_prompt=model_prompt,
        owner_run=owner_run,
        recovered_model_calls=recovered_model_calls,
    )
    return await ai_response(ctx, runtime_paths_for(config), config, sinks=sinks)


def _thinking_call(call: dict[str, Any], *, signature: str) -> list[Any]:
    """Return a Claude turn that thinks, with a signed thinking block, and then requests ``call``."""
    function = call["function"]
    blocks = [
        {"type": "thinking", "thinking": "I should look first.", "signature": signature},
        {"type": "tool_use", "id": call["id"], "name": function["name"], "input": json.loads(function["arguments"])},
    ]
    metrics = usage(10, 5)
    message = Message(
        role="assistant",
        reasoning_content="I should look first.",
        tool_calls=[call],
        provider_data={CLAUDE_BLOCKS_KEY: blocks},
        metrics=metrics,
    )
    return [ToolCallReady(call), UsageReported(metrics), TurnCompleted(message=message, stop_reason="tool_use")]


def _crashing_turns(read_path: str = "a") -> list[Sequence[Any]]:
    """Return a turn's script: a finished read, then a shell call that keeps running."""
    return [
        _thinking_call(tool_call("read_file", "read", path=read_path), signature="signature-1"),
        _thinking_call(tool_call("run_shell_command", "shell", cmd="sleep 60"), signature="signature-2"),
    ]


async def _crash_mid_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    turns: list[Sequence[Any]],
    *,
    reached: asyncio.Event | None = None,
    owner_run: OwnerRun | None = None,
) -> ModelRequest:
    """Copy storage while a tool call or provider request is in flight, as a kill leaves it.

    Returns the last request the turn sent; ``tmp_path / "crashed"`` holds the copy.
    """
    config = _config(tmp_path / "live")
    model = ScriptedModel(turns)
    install_model_providers(monkeypatch, {"default": model})
    turn = asyncio.create_task(_respond(config, owner_run=owner_run))
    await asyncio.wait_for((reached or ProbeTools.running).wait(), 10)
    shutil.copytree(tmp_path / "live", tmp_path / "crashed")
    turn.cancel()
    with suppress(asyncio.CancelledError):
        await turn
    return model.requests[-1]


def _store(config: Config) -> ConversationStore:
    return create_session_storage("general", config, runtime_paths_for(config), execution_identity=None)


def _recover(config: Config, *, natively: bool = True) -> list[str]:
    """Return the turn's unlinked attempts, which the recovered run metadata names for the replay's runs."""
    return recover_interrupted_turn(_store(config), _SESSION, _SCOPE, {_EVENT}, natively=natively).attempts


def _only_run(config: Config) -> AnyRunRecord:
    [run] = stored_runs(config, runtime_paths_for(config), _SESSION)
    return run


def _wire(request: ModelRequest) -> list[str]:
    """Return the Claude request turns ``request`` sends, each as the bytes of its JSON."""
    formatted = format_claude_messages(
        request.messages,
        append_trailing_user_message=False,
        earlier_thinking=True,
        provider="anthropic",
    )
    return [json.dumps(turn, sort_keys=True) for turn in formatted.messages]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "native"),
    [
        (ProviderUnavailable("Gateway failure", provider="Synthetic", status_code=500), True),
        (ProviderUnavailable("Stream stalled", provider="Synthetic", code=STREAM_STALLED), True),
        (ProviderUnavailable("Transport timed out", provider="Synthetic", code=TRANSPORT_TIMEOUT), True),
        (RateLimited("Slow down", provider="Synthetic"), True),
        (TimeoutError("Timed out"), True),
        (ModelOutputLimitError("Output limit reached"), True),
        (ProviderUnavailable("Out of credit", provider="Synthetic", code=QUOTA_EXHAUSTED), False),
        (ContextWindowExceeded("Too many tokens", provider="Synthetic"), False),
        (AuthenticationFailed("Invalid credentials", provider="Synthetic"), False),
        (ModelSafeguardRefusal(provider="Synthetic", usage=MessageMetrics()), False),
        (AIPolicyError("chat", "Synthetic", (), frozenset(), None), False),
        (ProviderError("Bad request", provider="Synthetic", status_code=400), False),
        (RuntimeError("Internal error"), False),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, Exception) else None,
)
async def test_only_safe_failures_replay_native_messages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    *,
    native: bool,
) -> None:
    """The reply still fails; safe failures preserve its signed wire prefix and bill each request once."""

    async def fail() -> None:
        raise error

    config = _config(tmp_path)
    model = ScriptedModel(
        [
            _thinking_call(tool_call("read_file", "read", path="a"), signature="test-signature"),
            [TextDelta("Partial answer."), UsageReported(usage(11, 2)), Await(fail)],
            answer("Follow-up."),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    result = await _respond(config, sinks=TurnSinks(response_event_id=lambda: "$error-reply"))

    assert result.stop_reason == "error"
    assert result.failed is not None
    assert result.failed.reply.error is error
    metadata = result.run_metadata[AI_RUN_METADATA_KEY]
    assert metadata["status"] == "error"
    assert metadata["error"].get("kind")
    run = _only_run(config)
    assert (run.metadata or {})[MATRIX_RESPONSE_EVENT_ID_METADATA_KEY] == "$error-reply"
    assert is_recovered_run(run) is native
    assert is_interrupted_replay_run(run) is not native
    if not native:
        return

    assert (run.status, run.error, run.messages[-1].content) == (
        RunStatus.completed,
        None,
        f"Partial answer.\n\n{FAILED_TURN_NOTE}",
    )
    assert [line.unredacted for line in utterances(run)] == ["Do the work", "Partial answer."]
    assert utterances(run, agent_work=True)[-1].unredacted.endswith(FAILED_TURN_NOTE)
    [ledger] = _usage_rows(tmp_path)
    assert ledger["metrics"]["total_tokens"] == 28
    assert [entry["metrics"]["total_tokens"] for entry in ledger["requests"]] == [13, 15]

    await _respond(config, prompt="Continue", event_id="$next")
    sent, replayed = _wire(model.requests[1]), _wire(model.requests[2])
    assert "test-signature" in sent[1]
    assert replayed[: len(sent)] == sent
    assert [json.loads(turn)["role"] for turn in replayed] == ["user", "assistant", "user", "assistant", "user"]
    assert FAILED_TURN_NOTE in replayed[-2]
    gemini = MediaRoute(provider="gemini", upload=None)
    sent_parts = await format_contents(model.requests[1].messages, gemini, server_tool_parts=False)
    replayed_parts = await format_contents(model.requests[2].messages, gemini, server_tool_parts=False)
    assert replayed_parts[: len(sent_parts)] == sent_parts
    assert [turn["role"] for turn in replayed_parts] == ["user", "model", "user", "model", "user"]

    async def redacted(event_ids: Collection[str]) -> dict[str, None]:
        return {"$error-reply": None} if "$error-reply" in event_ids else {}

    store = _store(config)
    session = store.load_session(_SESSION)
    assert session is not None
    assert await remove_history_of_redacted_events(store, session, redacted) == ["$error-reply"]
    assert store.get_run(run.run_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("message_limit", [6, 3], ids=["intact-window", "cut-at-media"])
async def test_a_failed_approval_resume_does_not_duplicate_results_after_tool_media(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    message_limit: int,
) -> None:
    """The next turn replays the mixed batch in order, or omits it if its calls are outside the window."""

    def picture() -> ToolValue:
        """Return an image with the tool result."""
        image = Image(id=f"{VIEWED_IMAGE_ID_PREFIX}test", content=b"test image", format="png")
        return ToolValue(content="Found it.", images=(image,))

    async def fail() -> None:
        msg = "Gateway failure"
        raise ProviderUnavailable(msg, provider="Synthetic", status_code=500)

    args = {"a": 2, "b": 3}
    model = ScriptedModel(
        [calls(tool_call("picture", "image"), tool_call("add", "approved", **args)), [Await(fail)], answer("OK.")],
    )
    config = _config(tmp_path)
    config.agents["general"].num_history_messages = message_limit
    install_model_providers(monkeypatch, {"default": model})
    store = _store(config)
    session = new_scope_session(session_id=_SESSION, scope=_SCOPE)
    persist = persist_to(store, session)
    agent = replace(spec(model, toolkit(picture), gated(add)), id="general")
    _, paused = await collect(
        run_agent(
            agent,
            [Message(role="user", content="Find a picture and add two numbers.")],
            ctx=context("mixed-batch"),
            persist=persist,
            request_template=EMPTY_REQUEST,
        ),
    )
    assert paused.status is RunStatus.paused
    assert is_media_follow_up(paused.messages[-1])
    approved = ApprovalCall(
        "approved",
        "add",
        "general",
        2**62,
        decision=ApprovalDecision.APPROVED,
        arguments_digest=approval_arguments_digest(args),
    )

    with pytest.raises(ProviderUnavailable, match="Gateway failure"):
        await collect(
            resume_agent(
                agent,
                paused,
                build_resume_request(paused=paused.messages, summary=None, history=[]),
                approved=(approved,),
                denied={},
                context=context,
                hooks=NO_HOOKS,
                persist=persist,
                request_template=EMPTY_REQUEST,
            ),
        )

    resumed = model.requests[1].messages
    assert resumed[-3].tool_call_id == "image"
    assert is_media_follow_up(resumed[-2])
    assert resumed[-1].tool_call_id == "approved"
    assert recover_failed_run(store, session, paused.run_id, "$error-reply")
    assert [message.role for message in _only_run(config).messages] == [
        "user",
        "assistant",
        "tool",
        "user",
        "tool",
        "assistant",
    ]

    await _respond(config, prompt="Continue", event_id="$next")

    request = model.requests[2]
    items = responses_request_kwargs(
        model_id="test-model",
        request=request,
        settings=ResponsesSettings(),
        wire=ResponsesWire(route="openai", store=False, explicit_breakpoint=False, default_instructions=""),
        provider="openai",
    )["input"]
    exchanges = [
        (item["type"], item["call_id"])
        for item in items
        if item.get("type") in {"function_call", "function_call_output"}
    ]
    if message_limit == 3:
        assert exchanges == []
        assert [message.content for message in request.messages if message.from_history] == [FAILED_TURN_NOTE]
    else:
        assert [kind for kind, _ in exchanges] == [
            "function_call",
            "function_call",
            "function_call_output",
            "function_call_output",
        ]
        assert [call_id for _, call_id in exchanges[:2]] == [call_id for _, call_id in exchanges[2:]]
        assert any(is_media_follow_up(message) for message in request.messages)
        sent, replayed = _wire(model.requests[1]), _wire(request)
        assert replayed[: len(sent)] == sent


@pytest.mark.asyncio
async def test_message_window_keeps_user_text_that_quotes_the_tool_media_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matching the notice's text does not make a user prompt part of a tool batch."""
    prompt = f"{MEDIA_FOLLOW_UP_TEXT}\n\nThis notice appeared on an unrelated image."
    config = _config(tmp_path)
    config.agents["general"].num_history_messages = 2
    model = ScriptedModel([answer("Noted."), answer("OK.")])
    install_model_providers(monkeypatch, {"default": model})

    await _respond(config, prompt=prompt)
    await _respond(config, prompt="Continue", event_id="$next")

    assert [message.content for message in model.requests[1].messages if message.from_history] == [prompt, "Noted."]


@pytest.mark.asyncio
async def test_a_first_request_failure_without_accepted_work_still_uses_the_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial streamed text is not accepted work; the first request alone has no native prefix to keep."""

    async def fail() -> None:
        msg = "Gateway failure"
        raise ProviderUnavailable(msg, provider="Synthetic", status_code=500)

    config = _config(tmp_path)
    model = ScriptedModel([[TextDelta("Partial answer."), UsageReported(usage(11, 2)), Await(fail)]])
    install_model_providers(monkeypatch, {"default": model})
    await _respond(config)

    run = _only_run(config)
    assert is_interrupted_replay_run(run)
    assert not is_recovered_run(run)
    assert run.content == f"Partial answer.\n\n{FAILED_TURN_NOTE}"


def test_a_failed_team_run_is_never_recovered(tmp_path: Path) -> None:
    """The team replay snapshot, not its leader's wire messages, owns its visible answer."""
    config = _config(tmp_path)
    store = _store(config)
    session = new_scope_session(session_id=_SESSION, scope=HistoryScope(kind="team", scope_id="general"))
    run = TeamRunRecord(
        run_id="team-error",
        team_id="general",
        session_id=_SESSION,
        status=RunStatus.error,
        content="Work",
    )
    assert store.save_run(session, run, record_usage=False) == "written"
    assert not recover_failed_run(store, session, run.run_id, "$error-reply")
    assert store.get_run(run.run_id).status is RunStatus.error


@pytest.mark.asyncio
async def test_a_killed_turn_recovers_its_finished_calls_and_answers_the_one_in_flight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The storage a kill leaves mid-call recovers as a turn of the run's own messages, every call answered."""
    await _crash_mid_call(tmp_path, monkeypatch, _crashing_turns())
    crashed = _config(tmp_path / "crashed")
    checkpoint = _only_run(crashed)
    assert checkpoint.status is RunStatus.cancelled

    assert _recover(crashed) == [checkpoint.run_id]

    run = _only_run(crashed)
    assert run.status is RunStatus.completed
    assert is_recovered_run(run)
    assert [(message.role, message.tool_call_id, message.content) for message in run.messages] == [
        ("user", None, "Do the work"),
        ("assistant", None, None),
        ("tool", "read", "contents of a"),
        ("assistant", None, None),
        ("tool", "shell", INTERRUPTED_CALL_RESULT),
    ]
    assert run.messages[-1].tool_call_error is True
    # Recovery left the run's own messages as the checkpoint stored them, signed reasoning included.
    assert run.messages[:4] == checkpoint.messages
    assert [tool.result for tool in run.tools or ()] == ["contents of a", INTERRUPTED_CALL_RESULT]
    # A second recovery finds nothing to do, and the turn stays in history.
    assert _recover(crashed) == [checkpoint.run_id]
    assert _only_run(crashed).messages == run.messages


@pytest.mark.asyncio
async def test_a_checkpoint_keeps_the_result_of_a_finished_parallel_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recovery keeps the finished call and sends its image after the batch's results."""

    async def read_file(_self: ProbeTools, path: str) -> ToolValue:
        """Read a picture."""
        return ToolValue(content=f"contents of {path}", images=(Image(content=b"picture", mime_type="image/png"),))

    monkeypatch.setattr(ProbeTools, "read_file", read_file)
    config = _config(tmp_path)
    model = ScriptedModel(
        [calls(tool_call("read_file", "read", path="a"), tool_call("save_file", "save", file_name="b"))],
    )
    install_model_providers(monkeypatch, {"default": model})
    turn = asyncio.create_task(_respond(config))
    try:
        store = _store(config)
        async with asyncio.timeout(10):
            await ProbeTools.running.wait()
            while not (session := store.load_session(_SESSION)) or session.runs[0].messages[-1].role != "tool":  # noqa: ASYNC110 - the database commit is the signal
                await asyncio.sleep(0.01)
        assert not turn.done()
        [checkpoint] = session.runs
        assert checkpoint.status is RunStatus.cancelled
        assert recover_interrupted_run(store, session, checkpoint)
        messages = _only_run(config).messages
        assert [(msg.tool_call_id, msg.content) for msg in messages if msg.role == "tool"] == [
            ("read", "contents of a"),
            ("save", INTERRUPTED_CALL_RESULT),
        ]
        assert checkpoint.messages[-1].images
        assert not any(message.images for message in messages if message.role == "tool")
        assert is_media_follow_up(messages[-1])
        wire = format_claude_messages(
            messages,
            provider="anthropic",
            append_trailing_user_message=False,
            earlier_thinking=True,
        )
        assert any(block["type"] == "image" for block in wire.messages[-1]["content"])
    finally:
        turn.cancel()
        with suppress(asyncio.CancelledError):
            await turn


def test_checkpoint_hooks_do_not_resolve_the_store_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Installing hooks on the event loop must not resolve the already-open store again."""
    store = ConversationStore(tmp_path / "session.sqlite3")
    session = new_scope_session(session_id=_SESSION, scope=_SCOPE)
    with monkeypatch.context() as patch:
        resolve = Mock(side_effect=AssertionError("Checkpoint hooks must not resolve paths"))
        patch.setattr(type(store.path), "resolve", resolve)
        assert checkpoint_hooks(RunStorage(store, session, _SCOPE)) is not None
        resolve.assert_not_called()


@pytest.mark.asyncio
async def test_parallel_results_keep_separate_checkpoints_during_a_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first write cannot see a sibling result that arrives after its snapshot."""
    store = _store(_config(tmp_path))
    session = new_scope_session(session_id=_SESSION, scope=_SCOPE)
    checkpoint = checkpoint_hooks(RunStorage(store, session, _SCOPE))
    assert checkpoint is not None
    loop = asyncio.get_running_loop()
    writing, both_saved = asyncio.Event(), asyncio.Event()
    second_finished = threading.Event()
    results: list[list[str | None]] = []
    media: list[Image] = []
    payload = "synthetic receipt " * 4096
    digest = Mock(wraps=store_module._digest)
    monkeypatch.setattr(store_module, "_digest", digest)

    async def read(name: str) -> str | ToolValue:
        """Return the name when this call is ready."""
        if name == "second":
            await writing.wait()
            task = asyncio.current_task()
            assert task is not None
            task.add_done_callback(lambda _: second_finished.set())
            # Produce an equal value independently, not the first call's object.
            return payload.encode().decode()
        if name == "last":
            await both_saved.wait()
        if name == "first":
            return ToolValue(content=payload, images=(Image(content=b"picture", mime_type="image/png"),))
        return name

    save_run = ConversationStore.save_run

    def hold_write(
        opened: ConversationStore,
        session: ConversationSession,
        run: AnyRunRecord,
        *,
        record_usage: bool,
        state: dict[str, Any] | None = None,
    ) -> SaveOutcome:
        if len(results) == 1:
            loop.call_soon_threadsafe(writing.set)
            assert second_finished.wait(10)
        outcome = save_run(opened, session, run, record_usage=record_usage, state=state)
        stored = opened.get_run(run.run_id)
        assert stored is not None
        assert stored.tools is not None
        results.append([execution.result for execution in stored.tools])
        if len(results) == 2:
            media.extend(image for message in stored.messages for image in message.images or ())
        if len(results) == 3:
            loop.call_soon_threadsafe(both_saved.set)
        return outcome

    monkeypatch.setattr(ConversationStore, "save_run", hold_write)
    model = ScriptedModel(
        [calls(*(tool_call("read", name, name=name) for name in ("first", "second", "last"))), answer("Done")],
    )
    async with asyncio.timeout(15):
        await run_loop(
            spec(model, toolkit(read)),
            [Message(role="user", content="Start")],
            hooks=LoopHooks(
                before_dispatch=checkpoint.before_dispatch,
                after_partial_dispatch=checkpoint.after_partial_dispatch,
            ),
        )
    assert results == [[None, None, None], [payload, None, None], [payload, payload, None]]
    assert [image.content for image in media] == [b"picture"]
    assert digest.call_args_list.count(call(payload)) == 1


@pytest.mark.asyncio
async def test_checkpoint_converts_an_early_settled_execution_only_once(  # noqa: PLR0915 - conversion and ownership checks at the same barriers
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Later dispatch barriers still save the run, without encoding the first result again."""
    config = _config(tmp_path)
    store = _store(config)
    session = new_scope_session(session_id=_SESSION, scope=_SCOPE)
    checkpoints = []
    dispatched = []
    loop_thread = threading.get_ident()
    args = {"names": ["first", "réçu"]}
    payload = "réçu " * 4096
    receipts = {"first": payload, "second": payload.encode().decode()}  # Equal output from distinct strings.

    async def read(request: dict[str, list[str]]) -> str:
        """Return the requested receipt."""
        name = request["names"][0]
        return receipts.get(name, name)

    async def saved(run: AnyRunRecord) -> None:
        stored = await asyncio.to_thread(_store(config).get_run, run.run_id)
        assert stored is not None
        checkpoints.append([tool.result for tool in stored.tools or ()])

    conversions = 0
    metadata_digests = 0
    payload_digests = 0
    to_dict = ToolExecution.to_dict
    digest = store_module._digest

    def count_conversion(tool: ToolExecution) -> dict[str, Any]:
        nonlocal conversions
        if tool.tool_call_id == "first" and tool.result == payload:
            assert threading.get_ident() != loop_thread
            conversions += 1
        return to_dict(tool)

    def count_digest(text: str) -> bytes:
        nonlocal metadata_digests, payload_digests
        assert threading.get_ident() != loop_thread
        payload_digests += text == payload
        if '"tool_call_id": "first"' in text and '"result": null' in text:
            metadata_digests += 1
        return digest(text)

    monkeypatch.setattr(ToolExecution, "to_dict", count_conversion)
    monkeypatch.setattr(store_module, "_digest", count_digest)
    checkpoint = checkpoint_hooks(RunStorage(store, session, _SCOPE), on_saved=saved)
    assert checkpoint is not None

    async def dispatch(state: LoopState, planned: Sequence[PlannedCall]) -> None:
        [call] = planned
        if not dispatched:
            call.execution.worker_approval_options = {"names": ["original"]}
        elif call.execution.tool_call_id == "second":
            [first] = dispatched
            first.tool_args["request"]["names"].append("old dispatcher")
            first.worker_approval_options["names"].append("old dispatcher")
            session.runs[0].tools[0].tool_args["request"]["names"].append("old mirror")
        dispatched.append(call.execution)
        await checkpoint.before_dispatch(state, planned)

    model = ScriptedModel(
        [
            calls(tool_call("read", "first", request=args)),
            calls(tool_call("read", "second", request={"names": ["second"]})),
            calls(tool_call("read", "last", request={"names": ["last"]})),
            answer("Done"),
        ],
    )
    _, record = await run_loop(
        spec(model, toolkit(read)),
        [Message(role="user", content="Start")],
        hooks=LoopHooks(
            before_request=(checkpoint.before_request,),
            before_dispatch=dispatch,
            after_partial_dispatch=checkpoint.after_partial_dispatch,
        ),
    )

    assert checkpoints == [
        [None],
        [payload],
        [payload, None],
        [payload, payload],
        [payload, payload, None],
        [payload, payload, "last"],
    ]
    reopened = _store(config).get_run(record.run_id)
    assert reopened is not None
    assert reopened.tools == record.tools
    assert (conversions, metadata_digests, payload_digests) == (1, 1, 1)
    first = record.tools[0]
    assert isinstance(first, ToolExecution)
    assert first.tool_args == {"request": args}
    assert first.worker_approval_options == {"names": ["original"]}
    first.tool_args["request"]["names"].append("returned record")
    assert session.runs[0].tools[0].tool_args == {"request": args}


@pytest.mark.asyncio
async def test_postgres_checkpoint_encodes_the_large_tool_row_once_before_the_terminal_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise both saves' PostgreSQL tool encoder without connecting to a database."""
    payload = "réçu " * 4096
    store = ConversationStore(
        tmp_path / "unused.sqlite3",
        postgres=Mock(spec=PostgresBackend),
        store_key=StoreKey("test", "test", "shared_agent", "agent", "code"),
    )
    session = new_scope_session(session_id=_SESSION, scope=_SCOPE)

    async def saved(run: AnyRunRecord) -> None:
        for tool in run.tools or ():
            if isinstance(tool, SettledTool):
                assert tool.checkpoint_row is None

    checkpoint = checkpoint_hooks(RunStorage(store, session, _SCOPE), on_saved=saved)
    assert checkpoint is not None
    dumps = json.dumps
    full_encodes = 0
    loop_thread = threading.get_ident()
    known = None
    saves = []

    def count_tool_row(data: object, **kwargs: object) -> str:
        nonlocal full_encodes
        if isinstance(data, dict) and data.get("tool_call_id") == "receipt" and data.get("result") == payload:
            assert threading.get_ident() != loop_thread
            full_encodes += 1
        return dumps(data, **kwargs)

    def save(
        _store: ConversationStore,
        _session: ConversationSession,
        data: dict[str, Any],
        *_: object,
        **__: object,
    ) -> SaveOutcome:
        nonlocal known
        rows, changed, _trim = store_module._encode_tools(data["tools"], known)
        known = store_module._saved_rows(1, {}, rows, rev=1)
        results = [json.loads(text).get("result") for _, text, _ in changed]
        assert all(result in (None, payload) for result in results)
        saves.append((data["status"], full_encodes, [result is not None for result in results]))
        return "written"

    async def read() -> str:
        """Return a large result."""
        return payload

    monkeypatch.setattr(store_module.json, "dumps", count_tool_row)
    monkeypatch.setattr(ConversationStore, "_save", save)
    model = ScriptedModel([calls(tool_call("read", "receipt")), answer("Done")])
    _, finished = await collect(
        run_agent(
            spec(model, toolkit(read)),
            [Message(role="user", content="Start")],
            ctx=context(session_id=_SESSION),
            hooks=LoopHooks(
                before_request=(checkpoint.before_request,),
                before_dispatch=checkpoint.before_dispatch,
                after_partial_dispatch=checkpoint.after_partial_dispatch,
            ),
            persist=persist_to(store, session),
            request_template=EMPTY_REQUEST,
        ),
    )

    assert saves == [("CANCELLED", 0, [False]), ("CANCELLED", 1, [True]), ("COMPLETED", 2, [])]
    [tool] = finished.tools or ()
    assert isinstance(tool, ToolExecution)
    assert tool.result == payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "live", "durable"),
    [
        (
            "{'request': {'values': ('first', 'second')}}",
            {"values": ("first", "second")},
            {"values": ["first", "second"]},
        ),
        ("{'request': {1: 'first'}}", {1: "first"}, {"1": "first"}),
    ],
    ids=["tuple", "integer-key"],
)
async def test_checkpoint_preserves_dispatched_python_arguments_in_the_finished_record(
    tmp_path: Path,
    arguments: str,
    live: dict[Any, Any],
    durable: dict[Any, Any],
) -> None:
    """The live record keeps what the tool saw, without changing the existing stored JSON format."""
    config = _config(tmp_path)
    session = new_scope_session(session_id=_SESSION, scope=_SCOPE)
    checkpoint = checkpoint_hooks(RunStorage(_store(config), session, _SCOPE))
    assert checkpoint is not None
    dispatched = []

    async def read(request: dict[Any, Any]) -> str:
        """Record the values the dispatcher used."""
        dispatched.append(request)
        return "read"

    model = ScriptedModel([calls(raw_tool_call("read", "literal", arguments)), answer("Done")])
    _, record = await run_loop(
        spec(model, toolkit(read)),
        [Message(role="user", content="Start")],
        hooks=LoopHooks(
            before_request=(checkpoint.before_request,),
            before_dispatch=checkpoint.before_dispatch,
            after_partial_dispatch=checkpoint.after_partial_dispatch,
        ),
    )

    reopened = _store(config).get_run(record.run_id)
    assert reopened is not None
    [saved] = reopened.editable_tools()
    assert saved.result == "read"
    assert saved.tool_args == {"request": durable}
    assert dispatched == [live]
    [finished] = record.tools or ()
    assert isinstance(finished, ToolExecution)
    assert finished.tool_args == {"request": dispatched[0]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "event_id"),
    [("Do the work", _EVENT), ("Carry on", "$next")],
    ids=["the turn's replay", "a later turn"],
)
async def test_a_recovered_turn_replays_the_bytes_the_crashed_run_sent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prompt: str,
    event_id: str,
) -> None:
    """The next request starts with the crashed run's last request, turn for turn, then its last call and answer."""
    last_sent = await _crash_mid_call(tmp_path, monkeypatch, _crashing_turns())
    crashed = _config(tmp_path / "crashed")
    assert _recover(crashed)
    model = ScriptedModel([answer("Finished")])
    install_model_providers(monkeypatch, {"default": model})

    await _respond(crashed, prompt=prompt, event_id=event_id)

    [resumed] = model.requests
    sent, replayed = _wire(last_sent), _wire(resumed)
    # The crashed run's last request: the prompt, its first response with signed thinking, and that call's result.
    assert len(sent) == 3
    assert "signature-1" in sent[1]
    assert replayed[: len(sent)] == sent
    assert [message.content for message in resumed.messages if message.role == "system"] == [
        message.content for message in last_sent.messages if message.role == "system"
    ]
    # The request identity the loop sizes by reads the replayed messages as the crashed run's request too.
    assert request_prefixes(model, resumed)[: len(last_sent.messages) + 1] == request_prefixes(model, last_sent)
    # What follows is the response the kill cut off after its call was dispatched, then the call's answer and the
    # new request's prompt, which Claude takes as one user turn.
    after = [json.loads(turn) for turn in replayed[len(sent) :]]
    assert [turn["role"] for turn in after] == ["assistant", "user"]
    assert after[0]["content"][0] == {
        "type": "thinking",
        "thinking": "I should look first.",
        "signature": "signature-2",
    }
    assert after[1]["content"][0]["content"] == INTERRUPTED_CALL_RESULT
    assert prompt in after[1]["content"][-1]["text"]


@pytest.mark.asyncio
async def test_a_replay_s_prompt_lists_the_recovered_calls_the_agent_s_history_limit_leaves_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recovered run is history like any run, so the replay's prompt lists its calls whatever history keeps."""
    await _crash_mid_call(tmp_path, monkeypatch, _crashing_turns())
    crashed = _config(tmp_path / "crashed")
    crashed.agents["general"].max_tool_calls_from_history = 0
    assert _recover(crashed)
    # The account a replay's prompt gets from the reply's records, which hold each call as a preview.
    account = interrupted_attempt_model_prompt(
        "Do the work",
        span_kind=rl.SpanKind.REPLAY,
        stopped_work=(),
        recorded=(
            ToolTraceEntry(type="tool_call_completed", tool_name="read_file", result_preview="contents of a"),
            ToolTraceEntry(type="tool_call_started", tool_name="run_shell_command", args_preview="cmd=sleep 60"),
        ),
    )
    model = ScriptedModel([answer("Finished")])
    install_model_providers(monkeypatch, {"default": model})

    await _respond(crashed, model_prompt=account)

    [request] = model.requests
    assert not [message for message in request.messages if message.tool_calls or message.role == "tool"]
    prompt = html.unescape(str(request.messages[-1].content))
    assert 'The `read_file` tool finished with output preview "contents of a".' in prompt
    assert 'The `run_shell_command` tool was still running with input preview "cmd=sleep 60"' in prompt
    assert "finished tool calls that succeeded stand: do not call a finished tool with side effects again" in prompt
    assert "do not report it as succeeded unless verified" in prompt


@pytest.mark.asyncio
async def test_a_scheduled_turn_without_history_replays_nothing_of_another_turn_s_recovered_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recovered run follows the limits of history, so a turn that replays none sends none of it."""
    await _crash_mid_call(tmp_path, monkeypatch, _crashing_turns("the-other-task"))
    crashed = _config(tmp_path / "crashed")
    assert _recover(crashed)
    model = ScriptedModel([answer("Scheduled answer")])
    install_model_providers(monkeypatch, {"default": model})

    await _respond(
        crashed,
        prompt="An independent scheduled task",
        event_id="$scheduled",
        scheduled_history_budget=ScheduledHistoryBudget(limit=0, source_event_id="$scheduled"),
    )

    [request] = model.requests
    assert [message.role for message in request.messages if message.role != "system"] == ["user"]
    assert not any(message.from_history for message in request.messages)
    assert "the-other-task" not in str([message.content for message in request.messages])


@pytest.mark.asyncio
async def test_checkpoints_leave_a_turn_that_finishes_and_the_turn_after_it_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn that ends on its own stores, and the next turn sends, exactly what they do without checkpoints."""

    async def converse(storage: Path) -> tuple[list[ModelRequest], list[AnyRunRecord]]:
        config = _config(storage)
        model = ScriptedModel(
            [
                _thinking_call(tool_call("read_file", "read", path="a"), signature="signature-1"),
                calls(tool_call("run_shell_command", "shell", cmd="pwd")),
                answer("First answer"),
                answer("Second answer"),
            ],
        )
        install_model_providers(monkeypatch, {"default": model})
        await _respond(config)
        await _respond(config, prompt="And now?", event_id="$next")
        return model.requests, stored_runs(config, runtime_paths_for(config), _SESSION)

    saves: list[RunStatus] = []
    save_checkpoint = checkpoint_hooks.__globals__["save_run_checkpoint"]

    async def counting(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401
        outcome = await save_checkpoint(*args, **kwargs)
        saves.append(args[2].status)
        return outcome

    monkeypatch.setitem(checkpoint_hooks.__globals__, "save_run_checkpoint", counting)
    requests, runs = await converse(tmp_path / "checkpointed")
    # Each tool batch saved before it ran, and each later request of its run saved what it sends.
    assert saves == [RunStatus.cancelled] * 4
    monkeypatch.setattr(loop_hooks, "checkpoint_hooks", lambda _storage, **_kwargs: None)
    plain_requests, plain_runs = await converse(tmp_path / "plain")

    assert [_wire(request) for request in requests] == [_wire(request) for request in plain_requests]
    assert [[message.content for message in request.messages] for request in requests] == [
        [message.content for message in request.messages] for request in plain_requests
    ]
    stored = [[(m.role, m.content, m.tool_calls, m.provider_data) for m in run.messages] for run in runs]
    assert stored == [[(m.role, m.content, m.tool_calls, m.provider_data) for m in run.messages] for run in plain_runs]
    assert [(run.status, is_recovered_run(run)) for run in runs] == [(RunStatus.completed, False)] * 2
    assert [run.metrics.tokens for run in runs] == [run.metrics.tokens for run in plain_runs]


@pytest.mark.asyncio
async def test_a_turn_that_keeps_being_interrupted_stops_continuing_from_its_recovered_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Past the limit nothing is recovered and what was recovered leaves history, so the turn starts over."""
    await _crash_mid_call(tmp_path, monkeypatch, _crashing_turns())
    crashed = _config(tmp_path / "crashed")
    [recovered] = _recover(crashed)

    # The run stays linked to the turn's answer, which a redaction removes it with.
    assert _recover(crashed, natively=False) == [recovered]

    run = _only_run(crashed)
    assert run.status is RunStatus.error
    assert "kept being interrupted" in str(run.error)
    # A later recovery does not bring the run back.
    _recover(crashed)
    assert _only_run(crashed).status is RunStatus.error
    model = ScriptedModel([answer("Started over")])
    install_model_providers(monkeypatch, {"default": model})
    await _respond(crashed)
    [request] = model.requests
    assert [message.role for message in request.messages if message.role != "system"] == ["user"]


@pytest.mark.asyncio
async def test_a_checkpoint_never_recovered_stays_out_of_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crashed turn nothing recovers, as one past the limit, replays none of its messages; its answer links it."""
    await _crash_mid_call(tmp_path, monkeypatch, _crashing_turns())
    crashed = _config(tmp_path / "crashed")

    assert _recover(crashed, natively=False) == [_only_run(crashed).run_id]

    assert _only_run(crashed).status is RunStatus.cancelled
    model = ScriptedModel([answer("Started over")])
    install_model_providers(monkeypatch, {"default": model})
    await _respond(crashed)
    assert [message.role for message in model.requests[0].messages if message.role != "system"] == ["user"]


@pytest.mark.asyncio
async def test_a_run_that_continued_after_a_subagent_answered_keeps_checkpointing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without tool jobs a parent pauses for its subagent and continues as a resumed leg, which checkpoints too."""
    paths = _runtime_paths(tmp_path)
    config = with_responder_access(
        inline_delegation_config(
            {
                "leader": AgentConfig(display_name="Leader", delegate_to=["child"], tools=[PROBE_TOOL]),
                "child": AgentConfig(display_name="Child"),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        "child",
        users=["@alice:example.org"],
    )
    entity_ids(config, paths)
    leader = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate", agent_name="child", task="Help")),
            calls(tool_call("read_file", "read", path="a")),
            calls(tool_call("run_shell_command", "shell", cmd="sleep 60")),
        ],
    )
    ScriptedAgents({"leader": leader, "child": ScriptedModel([answer("helped")])}).install(monkeypatch)
    identity = ToolExecutionIdentity(
        "matrix",
        "leader",
        "@alice:example.org",
        "!room:example.org",
        None,
        None,
        "parent",
    )
    turn = asyncio.create_task(
        respond("leader", "Do work", config=config, runtime_paths=paths, identity=identity, run_id="parent"),
    )
    try:
        await asyncio.wait_for(ProbeTools.running.wait(), 10)
        store = create_session_storage("leader", config, paths, execution_identity=identity)
        checkpoint = store.get_run("parent")
    finally:
        # A restart stops the turn, which stores no interrupted record for a turn its replay continues.
        request_task_cancel(turn, process_shutdown=True)
        with suppress(asyncio.CancelledError):
            await turn

    assert checkpoint is not None
    assert checkpoint.status is RunStatus.cancelled
    assert [call["id"] for message in checkpoint.messages for call in message.tool_calls or ()] == [
        "delegate",
        "read",
        "shell",
    ]
    session = store.load_session("parent")
    assert session is not None
    assert recover_interrupted_run(store, session, checkpoint)
    recovered = store.get_run("parent")
    assert recovered is not None
    assert [(message.role, message.tool_call_id) for message in recovered.messages] == [
        ("user", None),
        ("assistant", None),
        ("tool", "delegate"),
        ("assistant", None),
        ("tool", "read"),
        ("assistant", None),
        ("tool", "shell"),
    ]
    assert "helped" in str(recovered.messages[2].content)
    assert recovered.messages[-1].content == INTERRUPTED_CALL_RESULT


@pytest.mark.asyncio
async def test_a_large_checkpoint_recovers_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run holding megabytes checkpoints and recovers every byte; a tool result that large is stored as a file."""
    path = "p" * 4_000_000
    await _crash_mid_call(tmp_path, monkeypatch, _crashing_turns(path))
    crashed = _config(tmp_path / "crashed")

    assert _recover(crashed)

    run = _only_run(crashed)
    assert json.loads(run.messages[1].tool_calls[0]["function"]["arguments"]) == {"path": path}
    assert [tool.tool_args for tool in run.tools or ()] == [{"path": path}, {"cmd": "sleep 60"}]
    assert run.messages[-1].content == INTERRUPTED_CALL_RESULT


@pytest.mark.asyncio
async def test_a_recovered_run_counts_the_usage_its_checkpoints_left_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A checkpoint records no usage; recovering the run records what its finished requests used, once."""
    await _crash_mid_call(tmp_path, monkeypatch, _crashing_turns())
    storage = tmp_path / "crashed"
    crashed = _config(storage)

    assert _recorded_usage(storage) == []
    assert _recover(crashed)
    assert _recorded_usage(storage) == [30]
    assert _recover(crashed)
    assert _recorded_usage(storage) == [30]


@pytest.mark.asyncio
async def test_empty_cutoff_checkpoints_spend_before_the_corrective_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hard stop during correction preserves the settled request's usage and budget, but no native history."""
    reached = asyncio.Event()

    async def wait_for_restart() -> None:
        reached.set()
        await asyncio.Event().wait()

    metrics = usage(7, 11)
    corrective = await _crash_mid_call(
        tmp_path,
        monkeypatch,
        [
            [TurnCompleted(message=Message(role="assistant", metrics=metrics), stop_reason="output_limit")],
            [Await(wait_for_restart)],
        ],
        reached=reached,
    )
    assert corrective.messages[-1].content == _EMPTY_OUTPUT_LIMIT_NOTICE
    storage = tmp_path / "crashed"
    config = _config(storage)
    store = _store(config)
    [logged] = store.logged_runs(_SESSION)
    checkpoint = logged.run
    assert checkpoint.status is RunStatus.cancelled
    assert [(message.role, message.content) for message in checkpoint.messages] == [("user", "Do the work")]
    assert _usage_rows(storage) == []

    recovered = recover_interrupted_turn(store, _SESSION, _SCOPE, {_EVENT}, natively=True)
    assert recovered.attempts == [checkpoint.run_id]
    assert recovered.model_calls == 1
    assert recovered.usage[checkpoint.run_id].tokens.total_tokens == 18
    assert _recorded_usage(storage) == [18]
    assert _recover(config) == [checkpoint.run_id]
    [ledger] = _usage_rows(storage)
    assert [request["metrics"]["total_tokens"] for request in ledger["requests"]] == [18]
    [after] = store.logged_runs(_SESSION)
    assert after.seq == logged.seq
    assert after.run.status is RunStatus.cancelled
    assert not is_recovered_run(after.run)

    config.agents["general"].max_model_calls_per_turn = 2
    model = ScriptedModel([calls(tool_call("read_file", "read", path="a")), answer("Should not run")])
    install_model_providers(monkeypatch, {"default": model})
    resumed = await _respond(config, recovered_model_calls=recovered.model_calls)

    assert (resumed.model_calls, resumed.stop_reason) == (2, "max_model_calls")
    [request] = model.requests
    assert [message.content for message in request.messages if message.role != "system"] == ["Do the work"]


@pytest.mark.asyncio
async def test_empty_checkpoint_recovery_keeps_provider_calls_without_reported_tokens(tmp_path: Path) -> None:
    """An empty cutoff spends a provider call even when it produces no usage report or replayable work."""
    store = _store(_config(tmp_path))
    session = new_scope_session(session_id=_SESSION, scope=_SCOPE)
    call = ProviderCall(
        provider_attempt_id="attempt-1",
        provider="openai",
        started_at=1,
        duration_ms=25,
        outcome="completed",
        tokens=None,
        cost_unknown=True,
    )
    checkpoint = RunRecord(
        run_id="cutoff",
        agent_id="general",
        session_id=_SESSION,
        metadata=build_matrix_run_metadata(_EVENT, []),
        messages=[Message(role="user", content="Do the work")],
        model_calls=1,
        metrics=RunMetrics(),
        provider_calls=[call],
    )
    await save_run_checkpoint(store, session, checkpoint)
    assert _usage_rows(tmp_path) == []

    for _ in range(2):
        recovered = recover_interrupted_turn(store, _SESSION, _SCOPE, {_EVENT}, natively=True)
        assert (recovered.attempts, recovered.model_calls) == ([checkpoint.run_id], 1)
        assert store.run_provider_calls(_SESSION, recovered.attempts, include_members=False).value == (call,)
        [ledger] = _usage_rows(tmp_path)
        assert (ledger["metrics"], ledger["requests"]) == ({}, [])
        [stored] = store.list_runs(_SESSION)
        assert stored.status is RunStatus.cancelled
        assert not scope_history_messages(
            [stored],
            scope=_SCOPE,
            num_history_runs=None,
            num_history_messages=None,
            max_tool_calls_from_history=None,
        )


def _stored_attempt(run_id: str, status: RunStatus, continued: Sequence[str] = ()) -> RunRecord:
    """Return an attempt at ``_EVENT``'s turn as its run stores it: cut short after a call, or finished."""
    call = tool_call("read_file", f"{run_id}-read", path="private.txt")
    work = [
        Message(role="assistant", tool_calls=[call]),
        Message(role="tool", tool_call_id=call["id"], tool_name="read_file", content="PRIVATE_RESULT"),
    ]
    answered = [Message(role="assistant", content="Finished")]
    return RunRecord(
        run_id=run_id,
        agent_id="general",
        session_id=_SESSION,
        status=status,
        metadata=build_matrix_run_metadata(_EVENT, [], extra_metadata={CONTINUED_RUNS_METADATA_KEY: list(continued)}),
        messages=[Message(role="user", content="Read it"), *(work if status is RunStatus.cancelled else answered)],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("second_attempt_stored", [True, False], ids=["second attempt stored", "second attempt lost"])
@pytest.mark.parametrize("natively", [True, False], ids=["recovered again", "past the recovery limit"])
async def test_redacting_a_reply_removes_the_recovered_attempt_a_compaction_folded(
    tmp_path: Path,
    second_attempt_stored: bool,
    natively: bool,
) -> None:
    """A recovered attempt a later attempt's compaction folded is still linked to the reply that finishes the turn."""
    config = _config(tmp_path)
    store = _store(config)
    session = new_scope_session(session_id=_SESSION, scope=_SCOPE)
    store.save_run(session, _stored_attempt("attempt-1", RunStatus.cancelled), record_usage=False)
    assert _recover(config) == ["attempt-1"]
    # The second attempt's compaction folds the first before it is cut short too, with or without a checkpoint.
    session = store.load_session(_SESSION)
    assert session is not None
    compact_runs(store, session, ["attempt-1"], "The first attempt read PRIVATE_RESULT")
    if second_attempt_stored:
        store.save_run(session, _stored_attempt("attempt-2", RunStatus.cancelled, ["attempt-1"]), record_usage=False)

    continued = _recover(config, natively=natively)

    assert continued == ["attempt-1", *(["attempt-2"] if second_attempt_stored else [])]
    session = store.load_session(_SESSION)
    assert session is not None
    store.save_run(session, _stored_attempt("final", RunStatus.completed, continued), record_usage=False)
    link_response_event(store, _SESSION, "final", "$reply")

    async def redacted(event_ids: Collection[str]) -> dict[str, None]:
        return {"$reply": None} if "$reply" in event_ids else {}

    assert await remove_history_of_redacted_events(store, session, redacted) == ["$reply"]
    after = store.load_session(_SESSION)
    assert after is not None
    assert after.summary is None
    assert "PRIVATE_RESULT" not in str([run.messages for run in after.runs if run.status is RunStatus.completed])


@pytest.mark.asyncio
@pytest.mark.parametrize("natively", [True, False], ids=["recovered", "past the recovery limit"])
async def test_redacting_a_reply_removes_an_attempt_whose_calls_a_mid_turn_fold_all_took(
    tmp_path: Path,
    natively: bool,
) -> None:
    """An attempt cut short after a mid-turn fold took all its calls is recovered and stays linked to the reply."""
    config = _config(tmp_path)
    store = _store(config)
    session = new_scope_session(session_id=_SESSION, scope=_SCOPE)
    run = _stored_attempt("crashed", RunStatus.cancelled)
    run.tools = [ToolExecution(tool_call_id="crashed-read", tool_name="read_file", result="PRIVATE_RESULT")]
    await save_run_checkpoint(store, session, run)
    fold = Fold(run=run, messages=tuple(run.messages[1:]), member_run_ids=frozenset())
    assert append_summary(
        store,
        session_id=_SESSION,
        scope_key=_SCOPE.key,
        proof=StoredPrefixProof(based_on=None, covered=()),
        summary="PRIVATE_RESULT from this turn",
        fold=fold,
        session=session,
    )
    # The checkpoint before the next request keeps only the prompt; the fold's summary holds the calls.
    await save_run_checkpoint(store, session, replace(run, messages=run.messages[:1]))

    continued = _recover(config)
    if not natively:
        # The turn keeps being interrupted; the run leaves history, but its fold's summary stays.
        continued = _recover(config, natively=False)

    assert continued == ["crashed"]
    session = store.load_session(_SESSION)
    assert session is not None
    store.save_run(session, _stored_attempt("final", RunStatus.completed, continued), record_usage=False)
    link_response_event(store, _SESSION, "final", "$reply")

    async def redacted(event_ids: Collection[str]) -> dict[str, None]:
        return {"$reply": None} if "$reply" in event_ids else {}

    linked = store.load_session(_SESSION)
    assert linked is not None
    assert await remove_history_of_redacted_events(store, linked, redacted) == ["$reply"]
    after = store.load_session(_SESSION)
    assert after is not None
    assert after.summary is None


@pytest.mark.asyncio
@pytest.mark.parametrize("folded", [False, True])
async def test_prose_is_checkpointed_before_a_follow_up_and_recoverable_after_a_fold(
    tmp_path: Path,
    *,
    folded: bool,
) -> None:
    """A restart keeps the first answer even when a fold has already taken its original message."""
    store = _store(_config(tmp_path))
    session = new_scope_session(session_id=_SESSION, scope=_SCOPE)
    checkpoint = checkpoint_hooks(RunStorage(store, session, _SCOPE))
    assert checkpoint is not None
    notice = continuation_notice_message("Continue")

    async def continue_once(state: LoopState, turn: TurnCompleted) -> TextContinuation:
        assert not state.has_tool_budget
        assert turn.stop_reason == "end"
        assert state.can_request == (state.request_index == 1)
        return ContinueText(notice) if state.can_request else StopText()

    async def unexpected(_state: LoopState, _turn: TurnCompleted) -> TextContinuation:
        pytest.fail("StopText must not consult later hooks")

    async def fold(state: LoopState) -> SendRequest:
        if folded and state.request_index == 1:
            del state.messages[1]
        return SendRequest()

    saved: list[RunRecord] = []

    async def read_checkpoint() -> None:
        record = store.get_run("run-1")
        assert isinstance(record, RunRecord)
        assert record.status is RunStatus.cancelled
        assert not record.tools
        saved.append(record)

    model = ScriptedModel([answer("First answer."), [Await(read_checkpoint), *answer("Second answer.")]])
    events, _ = await run_loop(
        spec(model, max_tool_calls_per_turn=0),
        [Message(role="user", content="Start")],
        record=RunRecord(run_id="run-1", session_id=_SESSION, agent_id="general", metrics=RunMetrics()),
        hooks=LoopHooks(
            before_request=(fold, checkpoint.before_request),
            continue_after_text=(continue_once, unexpected),
        ),
    )
    assert [delta.text for delta in events if isinstance(delta, TextDelta) and delta.separate] == ["Seco"]
    [record] = saved
    assert record.content == "First answer."
    assert [message.role for message in record.messages] == (
        ["user", "user"] if folded else ["user", "assistant", "user"]
    )
    assert recover_interrupted_run(store, session, record)
    assert store.get_run(record.run_id).status is RunStatus.completed


def test_a_recovered_run_keeps_the_usage_of_a_cut_off_response(tmp_path: Path) -> None:
    """The empty message a response cut off mid-stream left goes, and the run keeps that request's usage."""
    config = _config(tmp_path)
    store = _store(config)
    session = new_scope_session(session_id=_SESSION, scope=_SCOPE)
    run = _stored_attempt("cancelled", RunStatus.cancelled)
    run.model, run.model_provider, run.metrics = "test-model", "openai", RunMetrics()
    cut_off = Message(role="assistant")
    run.messages.append(cut_off)
    for message in (run.messages[1], cut_off):
        message.metrics = usage(10, 5)
        message.meta = MessageMeta(model=ModelProvenance(run.model, run.model_provider))
        run.metrics.add(message.metrics, model_id=run.model, provider=run.model_provider)
    store.save_run(session, run, record_usage=True)

    assert recover_interrupted_run(store, session, store.get_run(run.run_id))

    recovered = store.get_run(run.run_id)
    assert cut_off.id not in {message.id for message in recovered.messages}
    requests = run_usage_snapshot(recovered)["requests"]
    assert sum(request["metrics"]["total_tokens"] for request in requests) == 30


@pytest.mark.parametrize("extra_context", [False, True], ids=["trailing-meter", "followed-by-context"])
def test_recovered_run_keeps_its_trailing_meter_in_a_message_window(tmp_path: Path, *, extra_context: bool) -> None:
    """Replay a dispatched meter after recovery, but not ordinary trailing turn context."""
    store = _store(_config(tmp_path))
    session = new_scope_session(session_id=_SESSION, scope=_SCOPE)
    run = _stored_attempt("cancelled", RunStatus.cancelled)
    meter = runtime_enrichment_message(key=CONTEXT_GAUGE_KEY, text="[meter] ctx ~1k/2k 50% | step 2", event="notice")
    run.messages.append(meter)
    expected_ids = [message.id for message in run.messages]
    if extra_context:
        run.messages.append(runtime_enrichment_message(key="memory", text="Transient detail.", event="notice"))
    store.save_run(session, run, record_usage=True)

    checkpoint = store.get_run(run.run_id)
    assert checkpoint is not None
    assert recover_interrupted_run(store, session, checkpoint)
    recovered = store.get_run(run.run_id)
    assert recovered is not None
    assert is_recovered_run(recovered)
    assert [message.id for message in recovered.messages] == [message.id for message in run.messages]

    history = scope_history_messages(
        [recovered],
        scope=_SCOPE,
        num_history_runs=None,
        num_history_messages=50,
        max_tool_calls_from_history=None,
    )
    assert [message.id for message in history] == expected_ids
    assert history[-2].role == "tool"
    assert history[-1].from_history


def _hanging(reached: asyncio.Event) -> Await:
    """Return a scripted step at which a response sets ``reached`` and then keeps streaming nothing."""

    async def hang() -> None:
        reached.set()
        await asyncio.Event().wait()

    return Await(hang)


async def _stop(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    turns: list[Sequence[Any]],
    *,
    reached: asyncio.Event | None = None,
    by_user: bool = True,
    shutdown: bool = False,
) -> ModelRequest:
    """Run a turn until its shell call keeps running, or ``reached`` is set, and cancel it; return its last request.

    The turn's reply shows as ``$reply``. Its user's Stop cancels it, unless ``by_user`` is off, as when the reply
    moves on without the turn, or ``shutdown`` is on, as when the process shuts down.
    """
    model = ScriptedModel(turns)
    install_model_providers(monkeypatch, {"default": model})
    sinks = TurnSinks(response_event_id=lambda: "$reply", stopped_by_user=lambda: by_user)
    turn = asyncio.create_task(_respond(config, sinks=sinks))
    await asyncio.wait_for((reached or ProbeTools.running).wait(), 10)
    request_task_cancel(turn, process_shutdown=shutdown)
    with suppress(asyncio.CancelledError):
        await turn
    return model.requests[-1]


@pytest.mark.asyncio
async def test_a_kill_during_a_goal_s_second_request_recovers_accepted_prose_and_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A running second request leaves its accepted first response durable, without any tool call."""
    reached = asyncio.Event()
    owner = OwnerRun(OwnerRunOption.GOAL, _EVENT)
    request = await _crash_mid_call(
        tmp_path,
        monkeypatch,
        [answer("First section verified.", usage(10, 5)), [_hanging(reached)]],
        reached=reached,
        owner_run=owner,
    )
    assert is_continuation_notice(request.messages[-1])
    assert GOAL_CONTINUATION_NOTICE_TEXT in request.messages[-1].get_content_string()
    crashed = _config(tmp_path / "crashed")
    checkpoint = _only_run(crashed)
    assert checkpoint.status is RunStatus.cancelled
    assert not checkpoint.tools
    assert _recover(crashed) == [checkpoint.run_id]

    recovered = _only_run(crashed)
    assert is_recovered_run(recovered)
    assert restore_owner_run(recovered) == owner
    assert recovered.messages[-2].content == "First section verified."
    assert is_continuation_notice(recovered.messages[-1])
    assert GOAL_CONTINUATION_NOTICE_TEXT in recovered.messages[-1].get_content_string()
    assert _recorded_usage(tmp_path / "crashed") == [15]


def _usage_rows(storage: Path) -> list[dict[str, Any]]:
    """Return the usage ledger rows of the agent stored under ``storage``."""
    with sqlite3.connect(storage / "agent_state/agents/general/sessions/general.db") as connection:
        rows = connection.execute("SELECT usage_data FROM general_sessions_usage").fetchall()
    return [json.loads(data) for (data,) in rows]


def _recorded_usage(storage: Path) -> list[int]:
    """Return the total tokens of each run in the usage ledger."""
    return [row["metrics"]["total_tokens"] for row in _usage_rows(storage)]


@pytest.mark.asyncio
async def test_stopping_during_planning_recovers_a_failed_result_for_a_reused_call_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recovery must not answer the undispatched call with the prior batch's successful result for the same ID."""
    config = _config(tmp_path)
    planning = asyncio.Event()

    @hook(EVENT_TOOL_BEFORE_BATCH, timeout_ms=10_000)
    async def pause_second_batch(ctx: ToolBeforeBatchContext) -> None:
        if ctx.calls[0].arguments["path"] == "b":
            planning.set()
            await asyncio.Event().wait()

    publish_hook_plugin(config, runtime_paths_for(config), "batch-planner", [pause_second_batch])
    request = await _stop(
        config,
        monkeypatch,
        [
            calls(tool_call("read_file", "read", path="a")),
            calls(tool_call("read_file", "read", path="b")),
        ],
        reached=planning,
    )

    assert [(message.tool_call_id, message.content) for message in request.messages if message.role == "tool"] == [
        ("read", "contents of a"),
    ]
    run = _only_run(config)
    assert run.status is RunStatus.completed
    results = [message for message in run.messages if message.role == "tool"]
    reason = "Tool call not executed because the run was cancelled during batch planning."
    assert [(message.tool_call_id, message.content, bool(message.tool_call_error)) for message in results] == [
        ("read", "contents of a", False),
        ("read", reason, True),
    ]
    assert [(tool.tool_args, tool.result) for tool in run.tools or ()] == [
        ({"path": "a"}, "contents of a"),
        ({"path": "b"}, reason),
    ]
    assert run.messages[-1].content == STOPPED_BY_USER_NOTE


@pytest.mark.asyncio
async def test_a_reply_its_user_stops_mid_call_is_stored_as_its_own_messages_with_a_note(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stopped reply's run finishes as its own messages, the call in flight answered, then the note of the stop."""
    config = _config(tmp_path)

    await _stop(config, monkeypatch, _crashing_turns())

    run = _only_run(config)
    assert run.status is RunStatus.completed
    assert not is_interrupted_replay_run(run)
    assert [(message.role, message.tool_call_id, message.content) for message in run.messages] == [
        ("user", None, "Do the work"),
        ("assistant", None, None),
        ("tool", "read", "contents of a"),
        ("assistant", None, None),
        ("tool", "shell", INTERRUPTED_CALL_RESULT),
        ("assistant", None, STOPPED_BY_USER_NOTE),
    ]
    assert "stopped by the user" in STOPPED_BY_USER_NOTE
    assert [message.reasoning_content for message in run.messages if message.tool_calls] == ["I should look first."] * 2
    # The run's usage, which its own cancelled record already recorded, counts once.
    assert _recorded_usage(tmp_path) == [30]


@pytest.mark.asyncio
async def test_the_turn_after_a_stopped_reply_replays_the_bytes_the_stopped_run_sent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The next request starts with the stopped run's last request, then its last call, that answer, and the note."""
    config = _config(tmp_path)
    last_sent = await _stop(config, monkeypatch, _crashing_turns())
    model = ScriptedModel([answer("Finished")])
    install_model_providers(monkeypatch, {"default": model})

    await _respond(config, prompt="Carry on", event_id="$next")

    [following] = model.requests
    sent, replayed = _wire(last_sent), _wire(following)
    assert len(sent) == 3
    assert "signature-1" in sent[1]
    assert replayed[: len(sent)] == sent
    assert request_prefixes(model, following)[: len(last_sent.messages) + 1] == request_prefixes(model, last_sent)
    after = [json.loads(turn) for turn in replayed[len(sent) :]]
    assert [turn["role"] for turn in after] == ["assistant", "user", "assistant", "user"]
    assert after[0]["content"][0]["signature"] == "signature-2"
    assert after[1]["content"][0]["content"] == INTERRUPTED_CALL_RESULT
    # The model reads that its user stopped the reply, after everything the stopped run sent and before the new prompt.
    assert STOPPED_BY_USER_NOTE in json.dumps(after[2]["content"])
    assert "Carry on" in json.dumps(after[3]["content"])


@pytest.mark.asyncio
async def test_a_reply_stopped_mid_response_keeps_the_text_it_had_streamed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The text of the response a stop cut off, which the reply showed, stays in the run before the note."""
    config = _config(tmp_path)
    streaming = asyncio.Event()
    turns = [
        _thinking_call(tool_call("read_file", "read", path="a"), signature="signature-1"),
        [TextDelta("The file "), TextDelta("says"), _hanging(streaming)],
    ]

    last_sent = await _stop(config, monkeypatch, turns, reached=streaming)

    run = _only_run(config)
    assert [(message.role, message.content) for message in run.messages] == [
        ("user", "Do the work"),
        ("assistant", None),
        ("tool", "contents of a"),
        ("assistant", f"The file says\n\n{STOPPED_BY_USER_NOTE}"),
    ]
    model = ScriptedModel([answer("Finished")])
    install_model_providers(monkeypatch, {"default": model})
    await _respond(config, prompt="Carry on", event_id="$next")
    sent, replayed = _wire(last_sent), _wire(model.requests[0])
    assert replayed[: len(sent)] == sent
    assert "The file says" in replayed[len(sent)]


@pytest.mark.asyncio
async def test_redacting_a_stopped_reply_removes_its_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stopped run is linked to the message that shows the reply, so redacting the message removes it."""
    config = _config(tmp_path)
    await _stop(config, monkeypatch, _crashing_turns())
    store = _store(config)
    session = store.load_session(_SESSION)
    assert session is not None
    assert [run.status for run in session.runs] == [RunStatus.completed]

    async def redacted(event_ids: Collection[str]) -> dict[str, None]:
        return {"$reply": None} if "$reply" in event_ids else {}

    assert await remove_history_of_redacted_events(store, session, redacted) == ["$reply"]
    after = store.load_session(_SESSION)
    assert after is not None
    assert after.runs == []


def _text_only_turns(streaming: asyncio.Event) -> list[Sequence[Any]]:
    """Return a turn's script: a response that streams text, reports its usage, and keeps streaming nothing."""
    return [[TextDelta("Let me "), TextDelta("look"), UsageReported(usage(10, 5)), _hanging(streaming)]]


@pytest.mark.asyncio
async def test_a_reply_stopped_mid_response_before_it_called_a_tool_is_stored_as_its_own_messages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stopped run that called no tool keeps its prompt as sent, then the text its response showed and the note."""
    config = _config(tmp_path)
    streaming = asyncio.Event()

    last_sent = await _stop(config, monkeypatch, _text_only_turns(streaming), reached=streaming)

    run = _only_run(config)
    assert is_recovered_run(run)
    assert not is_interrupted_replay_run(run)
    assert [(message.role, message.content) for message in run.messages] == [
        ("user", "Do the work"),
        ("assistant", f"Let me look\n\n{STOPPED_BY_USER_NOTE}"),
    ]
    assert (run.metadata or {}).get(MATRIX_RESPONSE_EVENT_ID_METADATA_KEY) == "$reply"
    # The cut-off request's usage, which the run's own cancelled record already recorded, counts once.
    assert _recorded_usage(tmp_path) == [15]
    model = ScriptedModel([answer("Finished")])
    install_model_providers(monkeypatch, {"default": model})
    await _respond(config, prompt="Carry on", event_id="$next")
    [following] = model.requests
    sent, replayed = _wire(last_sent), _wire(following)
    assert replayed[: len(sent)] == sent
    assert request_prefixes(model, following)[: len(last_sent.messages) + 1] == request_prefixes(model, last_sent)
    assert f"Let me look\\n\\n{STOPPED_BY_USER_NOTE}" in replayed[len(sent)]


@pytest.mark.asyncio
@pytest.mark.parametrize("shown", ["", "Let me look"], ids=["mid call", "mid response"])
async def test_the_note_a_stopped_run_ends_with_is_not_what_its_agent_said(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shown: str,
) -> None:
    """Readers of what was said keep the text a stopped response showed and leave out the note MindRoom added."""
    config = _config(tmp_path)
    streaming = asyncio.Event()
    if shown:
        await _stop(config, monkeypatch, _text_only_turns(streaming), reached=streaming)
    else:
        await _stop(config, monkeypatch, _crashing_turns())

    run = _only_run(config)
    assert STOPPED_BY_USER_NOTE in str(run.messages[-1].content)
    replies = [(said.kind, said.unredacted) for said in utterances(run)]
    assert replies == [("said", "Do the work"), *([("reply", shown)] if shown else [])]
    # A reviewer of how the agent worked reads that its user stopped it.
    assert STOPPED_BY_USER_NOTE in utterances(run, agent_work=True)[-1].unredacted


@pytest.mark.asyncio
async def test_a_reply_stopped_before_its_first_response_is_stored_as_an_account_of_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run stopped before any response began holds only its prompt, so the turn stores the prose record of it."""
    config = _config(tmp_path)
    streaming = asyncio.Event()

    await _stop(config, monkeypatch, [[_hanging(streaming)]], reached=streaming)

    run = _only_run(config)
    assert is_interrupted_replay_run(run)
    assert not is_recovered_run(run)
    assert [(message.role, message.content) for message in run.messages] == [
        ("user", "Do the work"),
        ("assistant", "(turn stopped before completion)"),
    ]


@pytest.mark.asyncio
async def test_a_shutdown_before_a_run_called_a_tool_leaves_nothing_to_recover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run no user stopped that called no tool holds no work to keep: it stays cancelled and its replay starts over."""
    config = _config(tmp_path)
    streaming = asyncio.Event()

    await _stop(config, monkeypatch, _text_only_turns(streaming), reached=streaming, shutdown=True)

    cancelled = _only_run(config)
    assert _recover(config) == [cancelled.run_id]
    assert _only_run(config).status is RunStatus.cancelled


@pytest.mark.asyncio
async def test_a_cancellation_that_is_no_stop_of_its_user_is_stored_as_an_account_of_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply that moves on without its turn, as one whose delivery failed, is no user's stop: its record is prose."""
    config = _config(tmp_path)

    await _stop(config, monkeypatch, _crashing_turns(), by_user=False)

    run = _only_run(config)
    assert is_interrupted_replay_run(run)
    assert STOPPED_BY_USER_NOTE not in str(run.messages[-1].content)
    assert "(turn stopped before completion; 1 tool call(s) had finished" in str(run.messages[-1].content)


@pytest.mark.asyncio
async def test_a_process_shutdown_mid_response_stores_no_stop_and_recovers_without_the_cut_off_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shutdown leaves the run cancelled for its replay, whose recovery adds no note and keeps no cut-off text."""
    config = _config(tmp_path)
    streaming = asyncio.Event()
    turns = [
        _thinking_call(tool_call("read_file", "read", path="a"), signature="signature-1"),
        [TextDelta("The file "), TextDelta("says"), _hanging(streaming)],
    ]

    await _stop(config, monkeypatch, turns, reached=streaming, shutdown=True)

    cancelled = _only_run(config)
    assert cancelled.status is RunStatus.cancelled
    assert _recover(config) == [cancelled.run_id]
    assert [(message.role, message.content) for message in _only_run(config).messages] == [
        ("user", "Do the work"),
        ("assistant", None),
        ("tool", "contents of a"),
    ]


@pytest.mark.asyncio
async def test_a_stop_while_a_finished_run_closes_its_toolkits_keeps_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Stop that reaches a run only after it stored its answer keeps that run, and its prefix replays unchanged."""
    config = _config(tmp_path)
    closing = asyncio.Event()

    async def slow_close(_closes: object) -> None:
        closing.set()
        await asyncio.Event().wait()

    monkeypatch.setattr("mindroom.agent_loop.run.close_toolkits", slow_close)
    model = ScriptedModel(
        [_thinking_call(tool_call("read_file", "read", path="a"), signature="signature-1"), answer("The answer")],
    )
    install_model_providers(monkeypatch, {"default": model})
    sinks = TurnSinks(response_event_id=lambda: "$reply", stopped_by_user=lambda: True)
    turn = asyncio.create_task(_respond(config, sinks=sinks))
    await asyncio.wait_for(closing.wait(), 10)
    assert _only_run(config).status is RunStatus.completed

    request_task_cancel(turn)
    with suppress(asyncio.CancelledError):
        await turn

    run = _only_run(config)
    assert not is_interrupted_replay_run(run)
    assert (run.metadata or {}).get(MATRIX_RESPONSE_EVENT_ID_METADATA_KEY) == "$reply"

    async def closed(_closes: object) -> None:
        return None

    monkeypatch.setattr("mindroom.agent_loop.run.close_toolkits", closed)
    following = ScriptedModel([answer("Next answer")])
    install_model_providers(monkeypatch, {"default": following})
    await _respond(config, prompt="Next question", event_id="$next")
    sent = _wire(model.requests[-1])
    assert _wire(following.requests[0])[: len(sent)] == sent
