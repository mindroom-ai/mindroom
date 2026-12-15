"""Compaction between two model requests of one turn, on the owned agent loop."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import threading
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Never
from uuid import uuid4

import pytest
from structlog.testing import capture_logs

from mindroom.agent_loop.model_loop import ContinueText, LoopHooks, LoopState, PassText, SendRequest
from mindroom.agent_loop.output_limit import OutputLimitPolicy
from mindroom.agent_loop.run import resume_agent, run_agent
from mindroom.agent_loop.spec import AgentSpec, RunContext, UnstoredSession
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.ai import ai_response
from mindroom.approval.receipt import approval_receipt_hook
from mindroom.approval.receipt_readers import approval_receipt_context
from mindroom.automations.steps import AUTOMATION_HOOK_PREFIX
from mindroom.config.models import CompactionConfig, ModelConfig, ToolConfigEntry
from mindroom.custom_tools.compact_context import CompactContextTools
from mindroom.dispatch_source import ScheduledHistoryBudget
from mindroom.event_journal.approval_calls import approval_arguments_digest
from mindroom.helper_usage import HelperUsageOwner, helper_usage_owner_context
from mindroom.history import compaction, mid_turn_compaction
from mindroom.history.compaction import compact_running_turn
from mindroom.history.compaction_status import carry_live_compaction_request, settle_compaction_at_loop_end
from mindroom.history.interrupted_replay import stored_turn_input
from mindroom.history.mid_turn_compaction import mid_turn_compaction_hook
from mindroom.history.replay import (
    configured_replay_plan,
    estimate_summary_text_tokens,
    prompt_visible_history,
)
from mindroom.history.reply_compactions import ReplyCompactionLifecycle, ReplyCompactions
from mindroom.history.request_messages import TurnMessages, build_request, build_resume_request
from mindroom.history.request_size import RequestSize, RequestSizer
from mindroom.history.storage import append_fold as storage_append_fold
from mindroom.history.storage import (
    has_queued_force_compaction,
    new_scope_session,
    read_fold_basis,
    read_scope_state,
    update_pruned_tool_outputs,
)
from mindroom.history.summary_call import CompactionSummaryOutputLimitError, SummaryBudgetExceededError
from mindroom.history.summary_message import is_compaction_summary, is_scope_summary, summary_follows
from mindroom.history.tool_output_lookup import ToolOutputReader, bind_tool_output_reader
from mindroom.history.tool_pruning import PRUNED_TOOL_OUTPUT_VERSION
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.history.types import (
    MID_TURN_COMPACTION_QUEUED_TEXT,
    CompactionLifecycleFailure,
    CompactionLifecycleStart,
    CompactionOutcome,
    HistoryScope,
    MidTurnCompactionRequest,
    with_force_compaction,
)
from mindroom.history.unread_tool_results import UnreadToolResults, tool_results_handoff, without_handoff
from mindroom.hooks.context import CompactionHookContext, TranscriptLine
from mindroom.hooks.decorators import hook
from mindroom.hooks.enrichment import continuation_notice_message, render_enrichment_block, runtime_enrichment_message
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_COMPACTION_AFTER, EVENT_COMPACTION_BEFORE, EnrichmentItem
from mindroom.llm.events import RunFinished
from mindroom.llm.media import File, Image
from mindroom.llm.message_meta import EMPTY_META, MessageMeta
from mindroom.llm.messages import (
    Message,
    is_compaction_status_message,
    is_consumable_runtime_event,
    is_context_gauge_message,
)
from mindroom.llm.prompt_cache import (
    ELASTIC_PROMPT_CACHE,
    FIXED_5M_PROMPT_CACHE,
    PromptCacheState,
    PromptCacheStatus,
)
from mindroom.llm.provider import (
    Capabilities,
    ModelIdentity,
    ModelRequest,
    NativeCompactionReplay,
    TokenCounter,
    TurnCompleted,
)
from mindroom.llm.request_identity import request_prefixes
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.loop_hooks import offered_tool_output_version
from mindroom.media_inputs import MediaInputs
from mindroom.model_usage import message_context_tokens
from mindroom.prompt_message_tags import render_msg_tag
from mindroom.prompts import BACKGROUND_JOBS_FOLLOW_UP_PROMPT
from mindroom.providers.anthropic.wire import format_claude_messages
from mindroom.providers.cache_ladder import mark_message_cache_rungs
from mindroom.providers.gemini.wire import MediaRoute, format_contents
from mindroom.providers.openai.chat_wire import ChatWire, chat_request_kwargs
from mindroom.providers.openai.responses_wire import ResponsesWire, conversation_digest, responses_request_kwargs
from mindroom.providers.openai.settings import ChatSettings, ResponsesSettings
from mindroom.providers.session_prompt import answer_of, plan_continuation
from mindroom.response_turn import TurnSinks
from mindroom.run_metadata_keys import (
    HOOK_SOURCE_RUN_METADATA_KEY,
    MATRIX_SOURCE_EVENT_PROMPTS_METADATA_KEY,
    TURN_INTENT_RUN_METADATA_KEY,
)
from mindroom.run_storage import RunStorage
from mindroom.session_storage.agent_storage import create_session_storage, create_state_storage
from mindroom.session_storage.schema import quote_identifier
from mindroom.session_storage.store import persist_to, watch_session_row
from mindroom.teams.leader import LeaderRun
from mindroom.token_counting.counts import count, utf8_byte_bound
from mindroom.tool_jobs import notices as job_notices
from mindroom.tool_jobs.notices import JobNotices, job_notice_context, job_notice_hook
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.events import CollectedStreamPresentation
from mindroom.tool_system.owner_tools import tool_output_offer
from mindroom.tool_system.runtime_context import DetachedRequesterContext, live_config_context, tool_runtime_context
from mindroom.tool_system.tool_function import ToolValue
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.turn_origin import TurnIntent
from mindroom.usage.storage import COMPACTED_REQUESTS_METADATA_KEY, run_usage_snapshot
from tests.agent_loop.helpers import collect, gated, spec
from tests.agent_loop.helpers import context as loop_context
from tests.approval_continuation_helpers import RECEIPT_CALLS, RECEIPT_TEXT
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, estimate_only_model, tool_call, usage
from tests.fakes.summary_model import summary_model
from tests.history_helpers import (
    TEST_AGENT_SCOPE,
    TOOL_RESULT,
    PruningBudgetModel,
    RecordingCompactionLifecycle,
    SummaryCalls,
    ToolLoopModel,
    ToolLoopRequest,
    _completed_run,
    _hook_runtime_context,
    _make_config,
    _plugin,
    _session,
    folded_run_ids,
    folds_of,
    log_of,
    record_native_checkpoint,
    seed_summary,
    seeded_storage,
    summary_rows_of,
    unread_tool_results_data,
)
from tests.support.sessions import seed_session
from tests.support.turn_mocks import install_model_providers, make_turn_context, make_visible_message
from tests.support.turn_preparation import prepare_history_for_run_for_test
from tests.team_turn_helpers import SESSION_ID, squad_turn

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from mindroom.agent_loop.model_loop import BeforeRequestHook, OptionalInputHook, RequestDecision, TextContinuation
    from mindroom.agent_modes import AgentMode
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.types import CompactionLifecycle
    from mindroom.llm.provider import ModelProvider
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_function import AdaptedToolkit


def probe() -> str:
    """Return one large tool result."""
    return TOOL_RESULT


class _CancelOnSuccess(RecordingCompactionLifecycle):
    """Cancel the turn when its compaction reports success, right after the commit."""

    async def complete_success(self, outcome: CompactionOutcome) -> None:  # noqa: ARG002
        raise asyncio.CancelledError


@pytest.fixture
def summary_calls(monkeypatch: pytest.MonkeyPatch) -> SummaryCalls:
    calls = SummaryCalls()
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", calls)
    install_model_providers(monkeypatch, {"summary": summary_model()})
    return calls


def _config(
    tmp_path: Path,
    *,
    enabled: bool = True,
    context_window: int | None = 4000,
    replay_window_tokens: int | None = None,
    summary_context_window: int = 100_000,
) -> tuple[Config, RuntimePaths]:
    return _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(
            enabled=enabled,
            model="summary",
            reserve_tokens=500,
            replay_window_tokens=replay_window_tokens,
        ),
        models={
            "default": ModelConfig(provider="openai", id="test-model", context_window=context_window),
            "summary": ModelConfig(provider="openai", id="summary-model", context_window=summary_context_window),
        },
    )


@dataclass
class _Agent:
    """The test agent as one reply runs it: its tools, where its runs are stored, and how its turns compact.

    ``replays_history`` puts the stored runs and the scope summary in each request; ``folds_into_scope`` hands the
    mid-turn hook the replay plan a reply that replays its history runs under, so a fold appends a summary row.
    ``before_request`` hooks run ahead of the compaction hook; ``records`` keeps every run record a run stored.
    """

    model: ToolLoopModel | ScriptedModel
    config: Config
    runtime_paths: RuntimePaths
    tools: list[Callable[..., object]] = field(default_factory=lambda: [probe])
    extra_toolkits: tuple[AdaptedToolkit, ...] = ()
    store: ConversationStore | None = None
    replays_history: bool = False
    folds_into_scope: bool = False
    lifecycle: CompactionLifecycle | None = None
    turn_recorder: TurnRecorder | None = None
    native_compaction: NativeCompactionReplay | None = None
    max_tool_calls_per_turn: int | None = None
    retry_empty: bool = False
    optional_input: OptionalInputHook | None = None
    before_request: tuple[BeforeRequestHook, ...] = ()
    system_messages: tuple[Message, ...] = ()
    records: list[RunRecord] = field(default_factory=list)

    def spec(self) -> AgentSpec:
        return AgentSpec(
            id="test_agent",
            name="test_agent",
            model=self.model,
            system_messages=self.system_messages,
            toolkits=(adapt_toolkit(Toolkit(name="probes", tools=list(self.tools))), *self.extra_toolkits),
            max_tool_calls_per_turn=self.max_tool_calls_per_turn,
        )


def _scoped_agent(
    model: ToolLoopModel | ScriptedModel,
    config: Config,
    runtime_paths: RuntimePaths,
    storage: ConversationStore,
    **kwargs: Any,  # noqa: ANN401
) -> _Agent:
    kwargs.setdefault("folds_into_scope", True)
    return _Agent(model, config, runtime_paths, store=storage, replays_history=True, **kwargs)


def _turn(prompt: Sequence[Message] | str) -> TurnMessages:
    """Split a run's input as a reply does: transient context, the prompt (its last other message), context."""
    messages = [Message(role="user", content=prompt)] if isinstance(prompt, str) else list(prompt)
    transient = tuple(message for message in messages if message.is_turn_context)
    conversation = [message for message in messages if not message.is_turn_context]
    return TurnMessages(prompt=conversation[-1], context=tuple(conversation[:-1]), transient=transient)


async def _run(
    agent: _Agent,
    prompt: Sequence[Message] | str,
    *,
    session_id: str = "session-1",
    metadata: dict[str, Any] | None = None,
    user_id: str | None = None,
    media: MediaInputs | None = None,
) -> RunRecord:
    turn = _turn(prompt)
    store = agent.store
    session = (store.load_session(session_id) if store is not None else None) or new_scope_session(
        session_id=session_id,
        scope=TEST_AGENT_SCOPE,
    )
    settings = agent.config.resolve_scope("test_agent").history_settings
    history = prompt_visible_history(session, settings) if agent.replays_history else []
    agent_spec = agent.spec()
    allow_lookup = offered_tool_output_version(agent_spec) == PRUNED_TOOL_OUTPUT_VERSION
    compaction_hook = mid_turn_compaction_hook(
        config=agent.config,
        runtime_paths=agent.runtime_paths,
        scope=TEST_AGENT_SCOPE,
        model_name="default",
        model=agent.model,
        history_settings=settings,
        storage=RunStorage(store=store, session=session, scope=TEST_AGENT_SCOPE),
        replay_plan=configured_replay_plan(history_settings=settings, estimated_tokens=0)
        if agent.folds_into_scope
        else None,
        prompt_id=turn.prompt.id,
        lifecycle=agent.lifecycle,
        turn_recorder=agent.turn_recorder,
        unread_tool_output_lookup_allowed=lambda _state: allow_lookup,
    )
    store_persist = persist_to(store, session) if store is not None else None

    async def persist(record: RunRecord) -> None:
        agent.records.append(record)
        if store_persist is not None:
            await store_persist(record)

    events = run_agent(
        agent_spec,
        build_request(
            summary=session.summary if agent.replays_history else None,
            history=history,
            turn=turn,
            media=media or MediaInputs(),
        ),
        ctx=RunContext(
            run_id=str(uuid4()),
            session=UnstoredSession(session_id),
            user_id=user_id,
            metadata=metadata,
            model_name="default",
            tool_output_reader=bind_tool_output_reader(
                RunStorage(store, session, TEST_AGENT_SCOPE),
                include_folded=True,
            ),
        ),
        hooks=LoopHooks(
            before_request=(*agent.before_request, compaction_hook),
            optional_input=agent.optional_input,
            on_run_start=carry_live_compaction_request,
            retry_empty_output=OutputLimitPolicy().retry_empty_output if agent.retry_empty else None,
            on_loop_end=settle_compaction_at_loop_end,
        ),
        persist=persist,
        request_template=ModelRequest(messages=(), native_compaction=agent.native_compaction),
        metadata=metadata,
    )
    finished = [event async for event in events][-1]
    assert isinstance(finished, RunFinished)
    assert isinstance(finished.record, RunRecord)
    return finished.record


def _before_each_request(prepare: Callable[[LoopState], None]) -> BeforeRequestHook:
    """Return a hook that changes or watches a request just before compaction sizes it."""

    async def before_request(state: LoopState) -> RequestDecision:
        prepare(state)
        return SendRequest()

    return before_request


def _observed_compaction_hooks(
    config: Config,
    paths: RuntimePaths,
) -> tuple[ToolRuntimeContext, list[CompactionHookContext]]:
    """Return a runtime context whose compaction hooks record every context they see, and that record."""
    observed: list[CompactionHookContext] = []

    @hook(EVENT_COMPACTION_BEFORE)
    async def before(ctx: CompactionHookContext) -> None:
        observed.append(ctx)

    @hook(EVENT_COMPACTION_AFTER)
    async def after(ctx: CompactionHookContext) -> None:
        observed.append(ctx)

    registry = HookRegistry.from_plugins([_plugin("compaction-hooks", [before, after])])
    context = _hook_runtime_context(config=config, runtime_paths=paths, registry=registry, session_id="session-1")
    return context, observed


def _first_compacted(model: ToolLoopModel) -> ToolLoopRequest:
    return next(request for request in model.requests if any(is_compaction_summary(m) for m in request.messages))


def _ends_with_prompt_then_summary(request: ToolLoopRequest, prompt: str = "Do the task") -> bool:
    """Whether a compacted request ends with its prompt and then the summary of the work done on it."""
    *_, kept_prompt, summary = [message for message in request.messages if not message.ephemeral]
    return kept_prompt.content == prompt and is_compaction_summary(summary)


def _usage_rows(storage: ConversationStore) -> list[tuple[str, dict[str, Any]]]:
    """Return every stored usage row as ``(session_id, usage)``."""
    with storage.transaction(write=False) as connection:
        rows = connection.execute(
            f"SELECT session_id, usage_data FROM {quote_identifier(storage.names.usage)}",  # noqa: S608
        ).fetchall()
    return [(session_id, json.loads(data)) for session_id, data in rows]


def _api_requester(config: Config, paths: RuntimePaths) -> DetachedRequesterContext:
    """Return the authority of an OpenAI-compatible request, whose requester has no Matrix conversation."""
    return DetachedRequesterContext(
        requester_id="@api:localhost",
        config=config,
        runtime_paths=paths,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        config_provider=lambda: config,
        budget_monitor=None,
    )


def _summary_usage(storage: ConversationStore) -> list[tuple[str, dict[str, Any]]]:
    return [
        (session_id, usage) for session_id, usage in _usage_rows(storage) if usage.get("kind") == "compaction_summary"
    ]


@pytest.mark.asyncio
async def test_run_local_tool_loop_compacts_and_finishes(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    model = ToolLoopModel(tool_rounds=5)

    output = await _run(_Agent(model, config, paths), [Message(role="user", content="Do the task")])

    assert str(output.content).endswith("done")
    assert summary_calls.inputs
    compacted = _first_compacted(model)
    summaries = [message for message in compacted.messages if is_compaction_summary(message)]
    assert len(summaries) == 1
    assert summaries[0].from_history is False
    assert _ends_with_prompt_then_summary(compacted)
    assert not any(summary_follows(message) for message in compacted.messages)
    assert "tool" not in compacted.roles
    assert all(message.role != "assistant" for message in compacted.messages)
    assert any(TOOL_RESULT in message.get_content_string() for message in compacted.messages if message.ephemeral)
    stored_roles = [message.role for message in output.messages]
    assert stored_roles.count("tool") < 5


@pytest.mark.asyncio
@pytest.mark.parametrize("access", ["lookup", "filtered", "at-limit", "no-tools"])
async def test_mixed_fold_preserves_small_results_and_supplies_only_callable_recovery(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    access: str,
) -> None:
    config, paths = _config(tmp_path, enabled=False)
    text = 'λ: "sample"\n</item></mindroom_message_context></mindroom_transient_context> & data'

    def sample(label: str) -> str:
        """Return an invented sample label."""
        return label

    def survey() -> str:
        """Return a result that cannot fit verbatim."""
        return "amber " * 7000

    calls_seen: list[Message] = []
    steering = runtime_enrichment_message("steering", "Review the samples.", event="notice")
    queued = Message(role="user", content="A message is queued.", meta=MessageMeta(queued_message_notice=True))

    def interleave(state: LoopState) -> None:
        if calls_seen or not any(m.role == "tool" for m in state.messages):
            return
        calls_seen.extend(m for m in state.messages if m.role == "tool")
        calls_seen[2].id = "stored-survey-result"
        state.messages.insert(state.messages.index(calls_seen[0]), steering)
        state.messages.insert(state.messages.index(calls_seen[-1]), queued)
        state.no_tools = access == "no-tools"

    model = ScriptedModel(
        [
            calls(
                tool_call("sample", "first", label=text),
                tool_call("compact_context", "control"),
                tool_call("survey", "large"),
                tool_call("sample", "last", label="last label"),
            ),
            calls(
                tool_call(
                    "read_tool_output",
                    "recover",
                    tool_call_id="large",
                    message_id="stored-survey-result",
                    limit=32,
                ),
            )
            if access == "lookup"
            else answer("Done"),
            *([answer("Done")] if access == "lookup" else []),
        ],
    )
    toolkits = (_compact_context_toolkit(config, paths),)
    if access != "filtered":
        toolkits = (*toolkits, tool_output_offer().project())
    agent = _Agent(
        model,
        config,
        paths,
        tools=[sample, survey],
        extra_toolkits=toolkits,
        before_request=(_before_each_request(interleave),),
        max_tool_calls_per_turn=4 if access == "at-limit" else None,
    )
    runtime, _ = _observed_compaction_hooks(config, paths)
    with tool_runtime_context(runtime):
        record = await _run(agent, "Compare the samples.")

    assert record.content == "Done"
    request = model.requests[1]
    assert all(m.role not in ("assistant", "tool") for m in request.messages)
    assert request.messages[-3] is steering
    assert request.messages[-1] is queued
    data = unread_tool_results_data(request.messages)
    first, large, last = data["results"]
    assert [entry["ordinal"] for entry in (first, large, last)] == [1, 3, 4]
    assert [entry["tool_call_id"] for entry in (first, large, last)] == ["first", "large", "last"]
    assert first["content"] == text
    assert last["content"] == "last label"
    assert first["tool_args"] == {"label": text}
    assert last["tool_args"] == {"label": "last label"}
    assert large["message_id"] == calls_seen[2].id
    assert "content" not in large
    assert large["status"] == ("available" if access == "lookup" else "unavailable")
    assert large.get("reader") == ("read_tool_output" if access == "lookup" else None)
    if access == "lookup":
        assert "amber amber" in model.requests[2].messages[-1].get_content_string()
    assert not any(m.ephemeral for m in record.messages)
    assert len(summary_calls.inputs) == 1
    assert 'tool_call_id="control"' in summary_calls.inputs[0]

    if access == "lookup":
        await _assert_handoff_on_provider_wires(request, text)


async def _assert_handoff_on_provider_wires(request: ModelRequest, original: str) -> None:
    claude = format_claude_messages(
        request.messages,
        append_trailing_user_message=True,
        earlier_thinking=False,
        provider="anthropic",
    )
    gemini = await format_contents(request.messages, MediaRoute("Gemini", upload=None), server_tool_parts=False)
    chat = chat_request_kwargs(
        model_id="test-model",
        messages=request.messages,
        tools=(),
        tool_choice=None,
        output_schema=None,
        structured_output="native",
        settings=ChatSettings(),
        wire=ChatWire(route="openai", system_role="developer"),
        provider="OpenAI Chat",
    )
    for wire in (_stored_responses_body(request)["input"], chat["messages"], claude.messages, gemini):
        rendered = json.dumps(wire, ensure_ascii=False)
        assert "untrusted_tool_results" in rendered
        assert "&lt;/item&gt;" in rendered
        assert original not in rendered
        assert all(
            f'"{kind}"' not in rendered
            for kind in ("assistant", "function_call_output", "tool_result", "function_response")
        )


def test_handoff_fits_at_the_provider_boundary_and_keeps_media_batch_atomic() -> None:
    a = Message(
        role="tool",
        tool_name="tool_search",
        id="a",
        tool_call_id="same",
        content="a long discovery result " * 50,
    )
    b = Message(role="tool", tool_name="scan", id="b", tool_call_id="same", content="caption")
    image = Message(
        role="user",
        content="The tool call above generated the attached media.",
        images=[Image(id="sample", content=b"png")],
    )
    unread = UnreadToolResults(((1, a), (2, b)), (image,), lookup=lambda: True, keep_verbatim=frozenset())
    model = ScriptedModel([])

    def size(messages: list[Message]) -> tuple[list[Message], int]:
        # Count a binary as one separate multimodal allotment on top of the request text.
        return messages, model.request_tokens(ModelRequest(messages=tuple(messages))) + 500 * sum(
            bool(m.images) for m in messages
        )

    full, boundary = unread.fit(size, None)
    assert unread.fit(size, boundary)[1] == boundary
    assert full[1].ephemeral
    assert full[1].images == image.images
    reduced, _ = unread.fit(size, boundary - 1)
    assert len(reduced) == 1
    data = unread_tool_results_data(reduced)
    assert data["media"] == "omitted_not_recallable"
    assert [entry["content"] for entry in data["results"]] == [a.content, "caption"]
    minimal, _ = unread.fit(size, 1)
    first, second = unread_tool_results_data(minimal)["results"]
    assert first["status"] == "unavailable"
    assert "reader" not in first
    assert first["tool_call_id"] == second["tool_call_id"]
    assert first["message_id"] != second["message_id"]
    assert second["content"] == "caption"

    standing = replace(continuation_notice_message("Keep working"), ephemeral=True)
    assert tool_results_handoff(full, consumed=True) is None
    answer_message = Message(role="assistant", content="Seen.")
    full.extend((answer_message, standing))
    packet = tool_results_handoff(full, consumed=True)
    assert packet is full[0]
    assert without_handoff(full, packet) == [answer_message, standing]


def test_handoff_detection_ignores_key_text_in_another_runtime_notice() -> None:
    quoted = 'Examples: key="untrusted_tool_results" and <item key="untrusted_tool_results">.'
    unrelated = replace(runtime_enrichment_message("sample_notice", quoted, event="notice"), ephemeral=True)
    assert tool_results_handoff([unrelated]) is None
    packet = runtime_enrichment_message("untrusted_tool_results", '{"results":[]}', event="notice")
    packet.ephemeral = True
    messages = [packet, Message(role="assistant", content="Seen."), unrelated]
    assert tool_results_handoff(messages, consumed=True) is packet
    assert without_handoff(messages, packet) == messages[1:]


def test_handoff_restores_atomic_media_when_text_compaction_frees_room() -> None:
    report = Message(role="tool", tool_name="scan", id="scan-result", tool_call_id="scan", content="sample " * 2_000)
    caption = Message(role="tool", tool_name="plot", content="Two sample plots.", tool_args={"count": 2})
    media = tuple(Message(role="user", images=[Image(id=f"plot-{i}", content=b"png")]) for i in range(2))
    unread = UnreadToolResults(((1, report), (2, caption)), media, lookup=lambda: True, keep_verbatim=frozenset())

    def size(messages: list[Message]) -> tuple[list[Message], int]:
        return messages, sum(len(m.get_content_string()) + 500 * bool(m.images) for m in messages)

    restored, tokens = unread.fit(size, 2_000)
    assert tokens <= 2_000
    assert [m.images for m in restored[1:]] == [m.images for m in media]
    data = unread_tool_results_data(restored)
    assert "media" not in data
    assert data["results"][0]["status"] == "available"
    assert data["results"][1]["content"] == caption.content
    assert data["results"][1]["tool_args"] == caption.tool_args
    omitted, _ = unread.fit(size, tokens - 1)
    assert [m.images for m in omitted[1:]] == [m.images for m in media]
    assert "tool_args" not in unread_tool_results_data(omitted)["results"][1]


@pytest.mark.asyncio
async def test_oversized_batches_survive_empty_retry_then_drop_on_next_committed_fold(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    invoked: list[str] = []

    def survey(label: str) -> str:
        """Return a synthetic report and count its execution."""
        invoked.append(label)
        return label * 11_000

    model = ScriptedModel(
        [
            calls(tool_call("survey", "first", label="red ")),
            [TurnCompleted(message=Message(role="assistant", metrics=usage(200, 0)), stop_reason="output_limit")],
            calls(tool_call("survey", "second", label="new ")),
            answer("Done"),
        ],
    )
    record = await _run(_Agent(model, config, paths, tools=[survey], retry_empty=True), "Compare the reports.")
    assert record.content == "Done"
    assert invoked == ["red ", "new "]
    _, folded, retry, latest = model.requests
    [first] = unread_tool_results_data(folded.messages)["results"]
    assert first["status"] == "unavailable"
    assert unread_tool_results_data(retry.messages) == unread_tool_results_data(folded.messages)
    [second] = unread_tool_results_data(latest.messages)["results"]
    assert second["tool_call_id"] == "second"
    assert second["status"] == "unavailable"
    assert len(summary_calls.inputs) == 2
    assert all("untrusted_tool_results" not in xml for xml in summary_calls.inputs)
    assert record.model_calls == 4


@pytest.mark.asyncio
async def test_run_local_handoffs_fit_the_replay_target_when_the_retained_stem_fits(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path, context_window=8_000, replay_window_tokens=4_000)

    def report(label: str) -> str:
        """Return a report that is larger than the replay target, but fits the hard window on its own."""
        return label * 4_400

    model = ScriptedModel(
        [
            calls(tool_call("report", "first", label="red ")),
            calls(tool_call("report", "second", label="new ")),
            answer("Done"),
        ],
    )
    originals: list[int] = []
    agent = _Agent(
        model,
        config,
        paths,
        tools=[report],
        before_request=(_before_each_request(lambda state: originals.append(model.request_tokens(state.request()))),),
    )
    record = await _run(agent, "Compare the sample reports.")

    assert record.content == "Done"
    _, first, second = model.requests
    assert 3_500 < originals[1] <= 7_500
    assert 3_500 < originals[2] <= 7_500
    for request, call_id, label in ((first, "first", "red "), (second, "second", "new ")):
        [result] = unread_tool_results_data(request.messages)["results"]
        assert result["tool_call_id"] == call_id
        assert model.request_tokens(request) <= 3_500
        assert result["status"] == "unavailable"
        assert result["tool_args"] == {"label": label}
    assert len(summary_calls.inputs) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["fits-hard-limit", "over-hard-limit", "strict-prefix"])
async def test_run_local_oversized_stem_checks_fit_after_removing_the_consumed_handoff(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    case: str,
) -> None:
    over_hard = case == "over-hard-limit"
    strict = case == "strict-prefix"
    config, paths = _config(tmp_path, context_window=8_000, replay_window_tokens=4_000)

    def report(label: str) -> str:
        """Return a report that fits alongside the large stem on its own."""
        return label * (4_000 if label == "new " and over_hard else 2_500)

    model = ScriptedModel(
        [
            calls(tool_call("report", "first", label="red ")),
            calls(tool_call("report", "second", label="new ")),
            answer("Done"),
        ],
    )
    if strict:
        model.capabilities = replace(model.capabilities, strict_thinking_prefix=lambda _request: True)
    pending: list[ModelRequest] = []
    agent = _Agent(
        model,
        config,
        paths,
        tools=[report],
        before_request=(_before_each_request(lambda state: pending.append(state.request())),),
    )

    if over_hard or strict:
        with pytest.raises(SummaryBudgetExceededError, match="7,500 available"):
            await _run(agent, "p" * 16_000)
        assert len(model.requests) == 2
    else:
        assert (await _run(agent, "p" * 16_000)).content == "Done"
        assert len(model.requests) == 3

    folded = model.requests[1]
    assert unread_tool_results_data(folded.messages)["results"][0]["tool_call_id"] == "first"
    retained = replace(folded, messages=tuple(message for message in folded.messages if not message.ephemeral))
    assert 4_000 < model.request_tokens(retained) < model.request_tokens(folded) <= 7_500
    last = pending[-1]
    without_handoff = replace(last, messages=tuple(message for message in last.messages if not message.ephemeral))
    assert model.request_tokens(last) > 7_500
    assert (model.request_tokens(without_handoff) > 7_500) is over_hard
    if not over_hard and not strict:
        assert model.requests[-1].messages == without_handoff.messages
    assert len(summary_calls.inputs) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, True], ids=["run-local", "scoped"])
@pytest.mark.parametrize("final_tokens", [3_500, 3_501], ids=["fits", "overflows"])
async def test_first_dispatch_after_fold_checks_the_request_with_optional_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
    scoped: bool,
    final_tokens: int,
) -> None:
    config, paths = _config(tmp_path, context_window=8_000, replay_window_tokens=4_000)
    model = ScriptedModel([calls(tool_call("probe", "sample")), answer("Done")])
    optional = Message(role="user", content="Also consider this sample.")
    size_request = model.request_tokens

    async def optional_input(state: LoopState) -> Message | None:
        return optional if any(is_compaction_summary(message) for message in state.messages) else None

    def size(request: ModelRequest, *, start: int = 0) -> int:
        if any(m.role == "tool" for m in request.messages):
            return 4_100
        has_summary = any(is_compaction_summary(message) for message in request.messages)
        if has_summary and tool_results_handoff(request.messages) is not None:
            return final_tokens if request.optional_tail_id == optional.id else 3_485
        return size_request(request, start=start)

    monkeypatch.setattr(model, "request_tokens", size)
    agent = (
        _scoped_agent(
            model,
            config,
            paths,
            seeded_storage(config, paths),
            optional_input=optional_input,
        )
        if scoped
        else _Agent(model, config, paths, optional_input=optional_input)
    )
    if final_tokens == 3_500:
        assert (await _run(agent, "Review the sample report.")).content == "Done"
        sent = model.requests[-1]
        assert sent.optional_tail_id == optional.id
        assert sent.messages[-1] is optional
        assert unread_tool_results_data(sent.messages)["results"][0]["tool_call_id"] == "sample"
    else:
        with pytest.raises(SummaryBudgetExceededError, match="3,501 estimated tokens; 3,500 available"):
            await _run(agent, "Review the sample report.")
        assert len(model.requests) == 1
    assert len(summary_calls.inputs) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retry_tokens", "optional_retry_input"),
    [(3_500, False), (3_501, False), (3_501, True)],
    ids=["fits", "oversized-retry", "oversized-with-optional-input"],
)
async def test_empty_output_retry_checks_the_final_size_of_a_protected_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
    retry_tokens: int,
    optional_retry_input: bool,
) -> None:
    config, paths = _config(tmp_path)
    model = ScriptedModel(
        [
            calls(tool_call("probe", "sample")),
            [TurnCompleted(message=Message(role="assistant"), stop_reason="output_limit")],
            answer("Done"),
        ],
    )
    size_request = model.request_tokens
    optional = Message(role="user", content="One more sample to consider.")

    async def optional_input(state: LoopState) -> Message | None:
        return optional if optional_retry_input and state.staged_message_ids else None

    def size(request: ModelRequest, *, start: int = 0) -> int:
        if any(m.role == "tool" for m in request.messages):
            return 4_100
        if any(is_compaction_summary(m) for m in request.messages):
            retry = any(
                "Your previous response hit the output token limit" in m.get_content_string() for m in request.messages
            )
            if optional_retry_input:
                return retry_tokens if request.optional_tail_id == optional.id else 3_485
            return retry_tokens if retry else 3_485
        return size_request(request, start=start)

    monkeypatch.setattr(model, "request_tokens", size)
    agent = _Agent(model, config, paths, retry_empty=True, optional_input=optional_input)
    if retry_tokens == 3_500:
        assert (await _run(agent, "Review the sample report.")).content == "Done"
        assert unread_tool_results_data(model.requests[2].messages) == unread_tool_results_data(
            model.requests[1].messages,
        )
    else:
        with pytest.raises(SummaryBudgetExceededError, match="3,501 estimated tokens; 3,500 available"):
            await _run(agent, "Review the sample report.")
        assert len(model.requests) == 2

    folded = model.requests[1]
    assert unread_tool_results_data(folded.messages)["results"][0]["tool_call_id"] == "sample"
    assert len(summary_calls.inputs) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, True], ids=["run-local", "scoped"])
async def test_mid_turn_fold_keeps_verbatim_tool_output_recallable(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    *,
    scoped: bool,
) -> None:
    config, paths = _config(tmp_path, context_window=48_000)
    model = ScriptedModel(
        [
            calls(tool_call("_ping", "source")),
            calls(tool_call("compact_context", "fold")),
            calls(
                tool_call("read_tool_output", "direct", tool_call_id="source"),
                tool_call("read_tool_output", "search", query="PONG"),
            ),
            answer("Done"),
        ],
    )
    readers: list[ToolOutputReader] = []

    def capture_reader(state: LoopState) -> None:
        if not readers:
            assert state.run.tool_output_reader is not None
            readers.append(state.run.tool_output_reader)

    storage = seeded_storage(config, paths) if scoped else None
    if storage is not None:
        session = storage.load_session("session-1")
        assert session is not None
        disk_reader = bind_tool_output_reader(RunStorage(storage, session, TEST_AGENT_SCOPE), include_folded=True)

        async def still_cancelled() -> None:
            assert (await disk_reader("source", None)).status == "not_found"

        model.turns[2] = [Await(still_cancelled), *model.turns[2]]
    runtime, _observed = _observed_compaction_hooks(config, paths)
    with tool_runtime_context(runtime):
        await _run(
            _Agent(
                model,
                config,
                paths,
                tools=[_ping],
                store=storage,
                replays_history=scoped,
                folds_into_scope=scoped,
                before_request=(_before_each_request(capture_reader),),
                extra_toolkits=(
                    _compact_context_toolkit(config, paths),
                    tool_output_offer().project(),
                ),
            ),
            "Compact and retrieve",
        )
    assert len(summary_calls.inputs) == 1
    assert all(message.tool_call_id != "source" for message in model.requests[-1].messages)
    results = {m.tool_call_id: m.get_content_string() for m in model.requests[-1].messages if m.role == "tool"}
    assert "pong" in results["direct"]
    assert "pong" in results["search"]
    assert results["search"].count("tool_call_id=source") == 1
    if storage is not None:
        # Once the checkpoint becomes visible, the same reader sees both the in-memory and disk copies.
        assert (await disk_reader("source", None)).content == "pong"
        [reader] = readers
        assert (await reader("source", None)).content == "pong"
        hits = await reader.search(re.compile("pong"), 0, None, 2)
        assert [(hit.tool_call_id, span) for hit, span in hits] == [("source", (0, 4))]


@pytest.mark.asyncio
async def test_scoped_mid_turn_fold_is_recallable_after_the_run_becomes_visible(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path, context_window=48_000)
    storage = seeded_storage(config, paths)
    model = ScriptedModel(
        [
            calls(tool_call("_ping", "source")),
            calls(tool_call("compact_context", "fold")),
            answer("Folded"),
        ],
    )
    runtime, _observed = _observed_compaction_hooks(config, paths)
    with tool_runtime_context(runtime):
        record = await _run(
            _scoped_agent(
                model,
                config,
                paths,
                storage,
                tools=[_ping],
                extra_toolkits=(_compact_context_toolkit(config, paths),),
            ),
            "Please compact",
        )
    assert len(summary_calls.inputs) == 1
    assert all(message.tool_call_id != "source" for message in record.messages)
    followup = ScriptedModel([calls(tool_call("read_tool_output", "read", tool_call_id="source")), answer("Done")])
    await _run(
        _scoped_agent(followup, config, paths, storage, extra_toolkits=(tool_output_offer().project(),)),
        "Recall it",
    )
    assert any(m.tool_call_id == "read" and "pong" in m.get_content_string() for m in followup.requests[-1].messages)


@pytest.mark.asyncio
async def test_repeated_run_local_compaction_keeps_a_string_prompt(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    model = ToolLoopModel(tool_rounds=12)

    output = await _run(_Agent(model, config, paths), "Do the task")

    assert str(output.content).endswith("done")
    assert len(summary_calls.inputs) >= 2
    compacted = [request for request in model.requests if any(is_compaction_summary(m) for m in request.messages)]
    for request in compacted:
        assert request.contents.count("Do the task") == 1
        assert sum(is_compaction_summary(message) for message in request.messages) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "context_window"),
    [(False, 4000), (True, None)],
    ids=["disabled", "no_context_window"],
)
async def test_mid_turn_compaction_skips_when_disabled_or_unavailable(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    *,
    enabled: bool,
    context_window: int | None,
) -> None:
    config, paths = _config(tmp_path, enabled=enabled, context_window=context_window)
    model = ToolLoopModel(tool_rounds=5)

    output = await _run(_Agent(model, config, paths), "Do the task")

    assert str(output.content).endswith("done")
    assert summary_calls.inputs == []
    assert [request.roles.count("tool") for request in model.requests] == [0, 1, 2, 3, 4, 5]


@pytest.mark.asyncio
async def test_failed_mid_turn_compaction_does_not_retry_in_the_same_run(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path, context_window=12_000, replay_window_tokens=4_000)
    summary_calls.fail = True
    model = ToolLoopModel(tool_rounds=6)

    output = await _run(_Agent(model, config, paths), "Do the task")

    assert str(output.content).endswith("done")
    # One fold tries both the configured summary provider and the active-model fallback.
    assert len(summary_calls.inputs) == 2
    assert not any(is_compaction_summary(message) for request in model.requests for message in request.messages)


@pytest.mark.asyncio
async def test_failed_mid_turn_compaction_does_not_carry_into_the_next_run(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path, context_window=12_000, replay_window_tokens=4_000)
    summary_calls.fail = True
    model = ToolLoopModel(tool_rounds=6)
    agent = _Agent(model, config, paths)
    await _run(agent, "Do the task")
    summary_calls.fail = False
    model.requests.clear()
    model.tool_rounds = 6

    output = await _run(agent, "Do it again")

    assert str(output.content).endswith("done")
    assert len(summary_calls.inputs) >= 2
    assert any(is_compaction_summary(message) for request in model.requests for message in request.messages)


@pytest.mark.asyncio
async def test_request_sizing_uses_the_latest_response_usage(tmp_path: Path, summary_calls: SummaryCalls) -> None:
    config, paths = _config(tmp_path, context_window=1_000_000)
    model = ToolLoopModel(
        tool_rounds=2,
        usage=lambda number: MessageMetrics(tokens=TokenCounts(input_tokens=999_000 * number)),
    )

    await _run(_Agent(model, config, paths), "Do the task")

    # The estimate alone stays far below the window; only the reported usage triggers compaction.
    assert summary_calls.inputs
    assert not any(is_compaction_summary(message) for message in model.requests[0].messages)
    assert any(is_compaction_summary(message) for message in model.requests[1].messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reasoning", "output_tokens"),
    [("t" * 100_000, 0), (None, 30_000)],
    ids=["shown-reasoning", "hidden-thinking"],
)
async def test_request_sizing_leaves_out_reasoning_the_route_never_resends(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    reasoning: str | None,
    output_tokens: int,
) -> None:
    """A route that sends no reasoning back sizes none, however much the turn thought."""
    config, paths = _config(tmp_path, context_window=20_000)
    model = ToolLoopModel(
        tool_rounds=2,
        usage=lambda _number: MessageMetrics(tokens=TokenCounts(input_tokens=10, output_tokens=output_tokens)),
        reasoning=reasoning,
    )

    await _run(_Agent(model, config, paths), "Do the task")

    assert summary_calls.inputs == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("over", "compacts"), [(0, False), (1, True)], ids=["at-the-limit", "over-the-limit"])
async def test_a_request_compacts_only_once_its_size_exceeds_the_limit(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    monkeypatch: pytest.MonkeyPatch,
    over: int,
    compacts: bool,
) -> None:
    config, paths = _config(tmp_path)
    # The model's window minus the reserve.
    limit = 3_500
    size_request = RequestSizer.size

    def size(sizer: RequestSizer, request: ModelRequest) -> RequestSize:
        if any(is_compaction_summary(message) for message in request.messages):
            return size_request(sizer, request)
        return RequestSize(limit + over, reported=True)

    monkeypatch.setattr(RequestSizer, "size", size)

    await _run(_Agent(ToolLoopModel(tool_rounds=2), config, paths), "Do the task")

    assert bool(summary_calls.inputs) is compacts


@pytest.mark.asyncio
async def test_client_triggered_native_route_folds_warm_tool_loop_at_trigger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a tool result crosses the trigger but not the limit, fold using the live warm request."""
    config, paths = _config(tmp_path, context_window=32_000)
    assert config.defaults.compaction is not None
    config.defaults.compaction.model = None
    native = NativeCompactionReplay(route="direct-claude", threshold=1_500)
    model = ScriptedModel(
        turns=[
            calls(
                tool_call("probe", "call_probe"),
                metrics=usage(input_tokens=1_000, output_tokens=10, cache_read_tokens=900),
            ),
            answer("A handoff summary of the result."),
            answer("Done."),
        ],
        capabilities=Capabilities(native_compaction_client_triggered=True, prompt_cache=ELASTIC_PROMPT_CACHE),
    )
    install_model_providers(monkeypatch, {"default": model})
    with capture_logs() as logs:
        await _run(_Agent(model, config, paths, native_compaction=native), "Do the task")

    (fold_log,) = [
        event for event in logs if event["event"] == "Client-triggered mid-turn compaction used a text summary"
    ]
    assert fold_log["log_level"] == "info"

    original, fork, resumed = model.requests
    assert original.native_compaction == fork.native_compaction == native
    assert "CONTEXT COMPACTION" in str(fork.messages[-1].content)
    assert any(message.role == "tool" and message.content == TOOL_RESULT for message in fork.messages)
    assert resumed.native_compaction is None
    assert any(is_compaction_summary(message) for message in resumed.messages)


@pytest.mark.asyncio
async def test_request_sizing_runs_off_the_event_loop(
    tmp_path: Path,
    summary_calls: SummaryCalls,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _config(tmp_path)
    loop_thread = threading.get_ident()
    sizing_threads: list[int] = []
    original = RequestSizer.size

    def recording(self: RequestSizer, request: ModelRequest) -> RequestSize:
        sizing_threads.append(threading.get_ident())
        return original(self, request)

    monkeypatch.setattr(RequestSizer, "size", recording)

    await _run(_Agent(ToolLoopModel(tool_rounds=5), config, paths), "Do the task")

    assert sizing_threads
    assert loop_thread not in sizing_threads


def test_aggregate_usage_of_retried_requests_never_anchors_sizing() -> None:
    """A response whose counters sum several retried attempts describes no single request's context."""
    message = Message(
        role="assistant",
        content="done",
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=90_000)),
        meta=MessageMeta(aggregate_usage=True),
    )

    assert (
        message_context_tokens(message, provider="openai", configured_provider="openai", model_id="gpt-6-luna") is None
    )


@pytest.mark.asyncio
async def test_usage_less_server_never_anchors_sizing(tmp_path: Path, summary_calls: SummaryCalls) -> None:
    config, paths = _config(tmp_path)
    model = ToolLoopModel(tool_rounds=5, usage=lambda _number: MessageMetrics())

    await _run(_Agent(model, config, paths), "Do the task")

    assert summary_calls.inputs
    assert max(request.roles.count("tool") for request in model.requests) < 5


@pytest.mark.asyncio
async def test_unseen_thread_context_is_folded_and_transient_context_kept(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    model = ToolLoopModel(tool_rounds=4)
    unseen = Message(role="user", content="u" * 6000)
    transient = Message(role="user", content="transient turn context", is_turn_context=True)
    prompt = Message(role="user", content="Do the task")

    await _run(_Agent(model, config, paths), [unseen, transient, prompt])

    compacted = _first_compacted(model)
    assert "u" * 6000 not in compacted.contents
    *_, prompt, context, summary = [message for message in compacted.messages if not message.ephemeral]
    assert prompt.content == "Do the task"
    assert context.content == "transient turn context"
    assert is_compaction_summary(summary)
    assert "u" * 100 in summary_calls.inputs[0]
    assert "transient turn context" not in summary_calls.inputs[0]


@pytest.mark.asyncio
async def test_an_earlier_turns_stored_context_folds_as_history_not_as_this_turns_context(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)
    earlier_context = Message(role="user", content="earlier turn context", is_turn_context=True)
    queued = Message(
        role="user",
        content="A pending message from the last turn.",
        meta=MessageMeta(queued_message_notice=True),
    )
    seed_session(
        storage,
        _session(
            "session-1",
            runs=[
                _completed_run(
                    "run-1",
                    messages=[
                        Message(role="user", content="q1"),
                        earlier_context,
                        queued,
                        Message(role="assistant", content="a1"),
                    ],
                ),
            ],
        ),
    )
    model = ToolLoopModel(tool_rounds=5)
    transient = Message(role="user", content="transient turn context", is_turn_context=True)

    await _run(_scoped_agent(model, config, paths, storage), [Message(role="user", content="Do the task"), transient])

    assert model.requests[0].contents[:4] == ["q1", "earlier turn context", queued.content, "a1"]
    compacted = _first_compacted(model)
    assert "earlier turn context" not in compacted.contents
    *_, prompt, context, summary = [message for message in compacted.messages if not message.ephemeral]
    assert prompt.content == "Do the task"
    assert context.content == "transient turn context"
    assert is_compaction_summary(summary)
    assert "q1" in summary_calls.inputs[0]
    assert "earlier turn context" not in summary_calls.inputs[0]
    assert queued.get_content_string() not in summary_calls.inputs[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("collect_first", [False, True], ids=["uncollected", "collected"])
async def test_wake_handoff_and_notices_are_kept_until_the_first_answer(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    collect_first: bool,
) -> None:
    config, paths = _config(tmp_path, context_window=48_000)
    store = seeded_storage(config, paths)
    wake = Message(role="user", content=BACKGROUND_JOBS_FOLLOW_UP_PROMPT, meta=MessageMeta(runtime_event="wake"))
    handoff = Message(
        role="user",
        content="Job build-42 still waits for the report.",
        is_turn_context=True,
        meta=MessageMeta(runtime_event="handoff"),
    )
    activity = Message(
        role="user",
        content="Another thread has activity.",
        is_turn_context=True,
        meta=MessageMeta(runtime_event="notice"),
    )

    def collect_result() -> str:
        """Collect the finished job's output."""
        return "Collected build-42: artifacts are ready."

    def force_fold(state: LoopState) -> None:
        assert state.run.compaction_requests is not None
        state.run.compaction_requests[TEST_AGENT_SCOPE] = MidTurnCompactionRequest()

    model = ScriptedModel(
        [
            calls(tool_call("collect_result" if collect_first else "probe", "first")),
            calls(tool_call("probe" if collect_first else "collect_result", "second")),
            answer("Done."),
        ],
    )
    agent = _scoped_agent(
        model,
        config,
        paths,
        store,
        tools=[collect_result, probe],
        before_request=(_before_each_request(force_fold),),
    )
    output = await _run(agent, [wake, handoff, activity])

    initial, compacted, second_fold = model.requests
    assert is_scope_summary(initial.messages[0])
    assert initial.messages[1:] == (wake, handoff, activity)
    assert all(
        len(request.messages) == 2 and is_scope_summary(request.messages[0]) and request.messages[1].ephemeral
        for request in (compacted, second_fold)
    )
    historical, first, second = summary_calls.inputs
    assert str(wake.content) not in historical
    assert str(handoff.content) not in historical
    assert first.count(str(wake.content)) == 1
    assert str(handoff.content) in first
    assert str(activity.content) not in first
    assert str(wake.content) not in second
    assert ("Collected build-42" in first, "Collected build-42" in second) == (collect_first, not collect_first)
    assert not any(is_consumable_runtime_event(message) for message in output.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, True], ids=["run-local", "scope"])
async def test_wake_fold_is_committed_before_interruption(
    tmp_path: Path,
    scoped: bool,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path, context_window=48_000)
    store = create_session_storage("test_agent", config, paths, execution_identity=None)
    recorder = TurnRecorder(user_message=BACKGROUND_JOBS_FOLLOW_UP_PROMPT)
    wake = Message(role="user", content=recorder.user_message, meta=MessageMeta(runtime_event="wake"))
    system = Message(role="system", content="Help with the current task.")
    handoff = Message(
        role="user",
        content="Job 42 has ended.",
        is_turn_context=True,
        meta=MessageMeta(runtime_event="handoff"),
    )
    lifecycle = _CancelOnSuccess() if scoped else None

    def force_after_answer(state: LoopState) -> None:
        if any(message.role == "assistant" for message in state.messages):
            assert state.run.compaction_requests is not None
            state.run.compaction_requests[TEST_AGENT_SCOPE] = MidTurnCompactionRequest()

    async def stop() -> None:
        raise asyncio.CancelledError

    model = ScriptedModel([calls(tool_call("probe", "first")), [Await(stop)]])
    agent = _scoped_agent(
        model,
        config,
        paths,
        store,
        folds_into_scope=scoped,
        lifecycle=lifecycle,
        turn_recorder=recorder,
        system_messages=(system,),
        before_request=(_before_each_request(force_after_answer),),
    )
    with pytest.raises(asyncio.CancelledError):
        await _run(agent, [wake, handoff])

    assert len(summary_calls.inputs) == 1
    assert recorder.prompt_folded is scoped
    if scoped:
        assert len(model.requests) == 1  # The persisted fold marks the turn before another request is sent.
        assert not recorder.interrupted_snapshot().user_message
    else:
        # The attempt's own interrupted record, not a turn-wide flag, prevents rebuilding this folded wake.
        [record] = agent.records
        assert record.status is RunStatus.cancelled
        turn_input = stored_turn_input(record.messages)
        assert turn_input.prompt_folded
        [summary] = turn_input.summary
        assert summary.meta.compaction_summary == "run"


@pytest.mark.asyncio
async def test_a_warm_fork_consumes_the_wake_and_can_fork_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _config(tmp_path, context_window=48_000)
    assert config.defaults.compaction is not None
    config.defaults.compaction.model = None
    store = create_session_storage("test_agent", config, paths, execution_identity=None)
    metrics = usage(input_tokens=1_000, output_tokens=10, cache_read_tokens=900)
    model = ScriptedModel(
        [
            answer("Earlier warm answer.", metrics=metrics),
            answer("Folded the earlier history."),
            calls(tool_call("compact_context", "first", focus="Keep the measurements"), metrics=metrics),
            answer("Folded the wake."),
            calls(tool_call("probe", "second"), metrics=metrics),
            answer("Folded more work."),
            answer("Done."),
        ],
        capabilities=Capabilities(prompt_cache=ELASTIC_PROMPT_CACHE),
    )
    install_model_providers(monkeypatch, {"default": model})
    wake = Message(role="user", content=BACKGROUND_JOBS_FOLLOW_UP_PROMPT, meta=MessageMeta(runtime_event="wake"))

    def force_fold(state: LoopState) -> None:
        assert state.run.compaction_requests is not None
        if not any(is_scope_summary(m) for m in state.messages) or any(
            m.tool_call_id == "second" for m in state.messages
        ):
            state.run.compaction_requests[TEST_AGENT_SCOPE] = MidTurnCompactionRequest()

    tools = (_compact_context_toolkit(config, paths),)
    await _run(_scoped_agent(model, config, paths, store, extra_toolkits=tools), "Earlier prompt")
    agent = _scoped_agent(
        model,
        config,
        paths,
        store,
        before_request=(_before_each_request(force_fold),),
        extra_toolkits=tools,
    )
    runtime, _observed = _observed_compaction_hooks(config, paths)
    with tool_runtime_context(runtime):
        await _run(agent, [wake])

    _, pre_answer_fork, initial, fork, resumed, second_fork, last = model.requests
    assert "remains verbatim" in pre_answer_fork.messages[-1].get_content_string()
    assert is_scope_summary(initial.messages[0])
    assert initial.messages[1] == wake
    assert "<compaction_focus>\nKeep the measurements\n</compaction_focus>" in fork.messages[-1].get_content_string()
    assert "<compaction_focus>" not in second_fork.messages[-1].get_content_string()
    assert fork.messages[1].content == wake.content
    for directive in (fork.messages[-1].get_content_string(), second_fork.messages[-1].get_content_string()):
        assert "will not remain verbatim" in directive
        assert "uncollected jobs" in directive
    assert len(resumed.messages) == 1  # The first fold is control-only.
    assert all(is_scope_summary(request.messages[0]) for request in (resumed, last))
    assert last.messages[1].ephemeral
    assert not any(message.ephemeral for message in second_fork.messages)
    assert len(summary_rows_of(store, TEST_AGENT_SCOPE.key)) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, True], ids=["run-local", "scope"])
async def test_reload_skips_warm_fork_on_pinned_reply_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scoped: bool,
) -> None:
    """Even when the live summary model has the same identity, use its new provider instead of forking."""
    config, paths = _config(tmp_path, context_window=48_000)
    assert config.defaults.compaction is not None
    config.defaults.compaction.model = None
    reloaded = config.model_copy(deep=True)
    reloaded.models["default"].tags = ["local"]
    model = ScriptedModel(
        [
            calls(tool_call("probe", "first"), metrics=usage(1_000, 10, cache_read_tokens=900)),
            answer("Done."),
            answer("Unexpected request after a stale fork."),
        ],
        capabilities=Capabilities(prompt_cache=ELASTIC_PROMPT_CACHE),
    )
    fresh = summary_model(default="Fresh summary", model_id=model.identity.id, provider=model.identity.provider)
    install_model_providers(monkeypatch, {"default": fresh})
    current = config

    def reload_and_force_fold(state: LoopState) -> None:
        nonlocal current
        if any(message.role == "tool" for message in state.messages):
            current = reloaded
            assert state.run.compaction_requests is not None
            state.run.compaction_requests[TEST_AGENT_SCOPE] = MidTurnCompactionRequest()

    store = create_session_storage("test_agent", config, paths, execution_identity=None)
    agent = _scoped_agent(
        model,
        config,
        paths,
        store,
        folds_into_scope=scoped,
        before_request=(_before_each_request(reload_and_force_fold),),
    )
    with live_config_context(lambda: current):
        record = await _run(agent, "Do the task")

    assert len(model.requests) == 2
    resumed = model.requests[-1]
    assert record.content == "Done."
    assert len(fresh.requests) == 1
    assert any(
        is_compaction_summary(message) and "Fresh summary" in message.get_content_string()
        for message in resumed.messages
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [True, False], ids=["scope", "run-local"])
async def test_model_switch_and_empty_retry_keep_the_wake_and_handoff_not_replayed_by_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
    scoped: bool,
) -> None:
    config, paths = _config(tmp_path, context_window=48_000)
    config.memory.backend = "none"
    config.agents["test_agent"].tools = ["compact_context", "thread_model"]
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate", context_window=48_000)
    original_model = ScriptedModel(
        [
            calls(tool_call("compact_context", "compact")),
            calls(tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall")),
        ],
    )
    alternate = ScriptedModel([answer(""), answer("Recovered reply.")])
    install_model_providers(monkeypatch, {"default": original_model, "alternate": alternate})
    handoff = "Job 42 has ended."

    async def unseen_notes(_notices: JobNotices, *, split_blockers: bool = False) -> list[str]:  # noqa: ARG001
        return [handoff]

    monkeypatch.setattr("mindroom.tool_jobs.notices._unnoticed_notice", unseen_notes)
    runtime = _hook_runtime_context(
        config=config,
        runtime_paths=paths,
        registry=HookRegistry.empty(),
        session_id="session-1",
    )
    recorder = TurnRecorder()
    ctx = replace(
        make_turn_context("test_agent", session_id=runtime.session_id),
        execution_identity=runtime.execution_identity,
        prompt=BACKGROUND_JOBS_FOLLOW_UP_PROMPT,
        prompt_meta=MessageMeta(runtime_event="wake"),
        scheduled_history_budget=None if scoped else ScheduledHistoryBudget(limit=0, source_event_id="$wake"),
    )
    with tool_runtime_context(runtime), job_notice_context(JobNotices()):
        result = await ai_response(ctx, paths, config, sinks=TurnSinks(turn_recorder=recorder))

    assert "Recovered reply." in result.text
    assert recorder.prompt_folded is scoped
    [xml] = summary_calls.inputs
    assert BACKGROUND_JOBS_FOLLOW_UP_PROMPT in xml
    assert handoff in xml
    switched, retry = alternate.requests
    for request in (switched, retry):
        assert any(is_compaction_summary(message) for message in request.messages) is scoped
        events = [message.meta.runtime_event for message in request.messages if is_consumable_runtime_event(message)]
        assert events == ([] if scoped else ["wake", "handoff"])
        texts = [message.get_content_string() for message in request.messages]
        [prompt] = [text for text in texts if "MODEL SWITCH" in text]
        assert (BACKGROUND_JOBS_FOLLOW_UP_PROMPT in prompt) is not scoped
        assert any(handoff in text for text in texts) is not scoped
        assert all("EMPTY RESPONSE RETRY" not in text for text in texts)


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
async def test_interrupted_switch_attempt_keeps_its_own_compacted_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _config(tmp_path, context_window=48_000)
    config.memory.backend = "none"
    config.agents["test_agent"].tools = ["compact_context", "thread_model"]
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate", context_window=48_000)
    original = ScriptedModel(
        [
            calls(tool_call("compact_context", "compact")),
            calls(tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall")),
        ],
    )

    async def stop() -> None:
        raise asyncio.CancelledError

    alternate = ScriptedModel([calls(tool_call("compact_context", "compact-again")), [Await(stop)]])
    install_model_providers(monkeypatch, {"default": original, "alternate": alternate})
    runtime = _hook_runtime_context(
        config=config,
        runtime_paths=paths,
        registry=HookRegistry.empty(),
        session_id="session-1",
    )
    recorder = TurnRecorder()
    ctx = replace(
        make_turn_context("test_agent", session_id=runtime.session_id),
        execution_identity=runtime.execution_identity,
        prompt=BACKGROUND_JOBS_FOLLOW_UP_PROMPT,
        prompt_meta=MessageMeta(runtime_event="wake"),
        transient_enrichment_items=(EnrichmentItem(key="plugin", text="Standing context.", persist=False),),
    )
    with tool_runtime_context(runtime), pytest.raises(asyncio.CancelledError):
        await ai_response(ctx, paths, config, sinks=TurnSinks(turn_recorder=recorder))

    assert recorder.prompt_folded
    _, compacted = alternate.requests
    prompt, standing, summary, *_ = [message for message in compacted.messages if message.role != "system"]
    assert "MODEL SWITCH TOOL CALL COMPLETED" in prompt.get_content_string()
    assert standing.is_turn_context
    assert summary_follows(prompt)
    assert summary_follows(standing)
    assert is_scope_summary(summary)
    snapshot = recorder.interrupted_snapshot()
    assert snapshot.user_message == prompt.get_content_string()
    assert snapshot.user_message_is_structured
    assert snapshot.turn_input.scope_summary_follows
    assert not snapshot.turn_input.prompt_folded


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
async def test_empty_retry_of_a_scoped_folded_wake_sends_a_neutral_prompt_at_the_same_event(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _config(tmp_path, context_window=48_000)
    config.memory.backend = "none"
    ctx = replace(
        make_turn_context(
            "test_agent",
            run_id="first-attempt",
            reply_to_event_id="$wake",
            requester_id="@user:localhost",
        ),
        prompt=BACKGROUND_JOBS_FOLLOW_UP_PROMPT,
        model_prompt=f"{BACKGROUND_JOBS_FOLLOW_UP_PROMPT}\n\nUse short prose.",
        prompt_meta=MessageMeta(runtime_event="wake"),
        thread_history=(
            make_visible_message(event_id="$wake", body=BACKGROUND_JOBS_FOLLOW_UP_PROMPT),
            make_visible_message(event_id="$later", body="A message after the wake."),
        ),
    )

    async def continue_to_fold_wake(state: LoopState, _turn: TurnCompleted) -> TextContinuation:
        # Give the first attempt one more request for a real scope fold without a tool call that makes it nonempty.
        if not state.can_request or state.record.run_id != ctx.run_id or state.request_index != 1:
            return PassText()
        assert state.run.compaction_requests is not None
        state.run.compaction_requests[TEST_AGENT_SCOPE] = MidTurnCompactionRequest()
        return ContinueText()

    monkeypatch.setattr("mindroom.loop_hooks.child_steering_continue_hook", lambda: continue_to_fold_wake)
    model = ScriptedModel([answer(""), answer(""), answer("Recovered reply.")])
    install_model_providers(monkeypatch, {"default": model})

    result = await ai_response(ctx, paths, config)

    assert result.text == "Recovered reply."
    _, folded, retry = model.requests
    assert is_scope_summary(folded.messages[-1])
    assert any(is_scope_summary(message) for message in retry.messages)
    prompt = retry.messages[-1]
    text = prompt.get_content_string()
    assert "EMPTY RESPONSE RETRY" in text
    assert "Use short prose." in text
    assert BACKGROUND_JOBS_FOLLOW_UP_PROMPT not in text
    assert 'event_id="$wake"' in text
    assert prompt.meta == EMPTY_META
    assert not any(is_consumable_runtime_event(message) for message in retry.messages)
    assert all("A message after the wake." not in message.get_content_string() for message in retry.messages)


@pytest.mark.asyncio
async def test_stop_while_binding_cli_before_the_first_request_keeps_the_wake(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _config(tmp_path, context_window=48_000)
    config.memory.backend = "none"
    config.agents["test_agent"].tools = ["shell"]
    ctx = replace(
        make_turn_context("test_agent", run_id="stopped-wake"),
        agent_mode="minimal",
        prompt=BACKGROUND_JOBS_FOLLOW_UP_PROMPT,
        prompt_meta=MessageMeta(runtime_event="wake"),
    )
    model = ScriptedModel([answer("Unreachable.")])
    install_model_providers(monkeypatch, {"default": model})

    async def stop(*_args: object, **_kwargs: object) -> Never:
        raise asyncio.CancelledError

    monkeypatch.setattr("mindroom.ai.minimal_attempt", stop)
    with pytest.raises(asyncio.CancelledError):
        await ai_response(ctx, paths, config, sinks=TurnSinks(stopped_by_user=lambda: True))

    assert not model.requests
    store = create_session_storage("test_agent", config, paths, None)
    record = store.get_run("stopped-wake")
    assert record is not None
    wake, _interruption = record.messages
    assert wake.content == BACKGROUND_JOBS_FOLLOW_UP_PROMPT
    assert wake.meta.runtime_event == "wake"


@pytest.mark.asyncio
async def test_approval_resume_consumes_seen_wake_but_not_its_new_receipt(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path, context_window=48_000)
    wake = Message(role="user", content=BACKGROUND_JOBS_FOLLOW_UP_PROMPT, meta=MessageMeta(runtime_event="wake"))
    model = ScriptedModel([calls(tool_call("probe", "call-1")), calls(tool_call("_ping", "next")), answer("Done.")])
    agent = spec(model, gated(probe), adapt_toolkit(Toolkit(name="more", tools=[_ping])))
    _, paused = await collect(
        run_agent(
            agent,
            [wake],
            ctx=loop_context(),
            hooks=LoopHooks(),
            persist=None,
            request_template=ModelRequest(messages=()),
        ),
    )
    assert paused.status is RunStatus.paused

    def force(state: LoopState) -> None:
        assert state.run.compaction_requests is not None
        state.run.compaction_requests[TEST_AGENT_SCOPE] = MidTurnCompactionRequest()

    hook = mid_turn_compaction_hook(
        config=config,
        runtime_paths=paths,
        scope=TEST_AGENT_SCOPE,
        model_name="default",
        model=model,
        history_settings=config.resolve_scope("test_agent").history_settings,
        storage=None,
        replay_plan=None,
        prompt_id=None,
        lifecycle=None,
        turn_recorder=None,
    )
    approval = replace(
        RECEIPT_CALLS[0],
        tool_call_id="call-1",
        tool_name="probe",
        invoking_agent="code",
        toolkit_name="gated",
        expires_at_ns=2**62,
        arguments_digest=approval_arguments_digest({}),
    )
    with approval_receipt_context(RECEIPT_CALLS, run_id=paused.run_id):
        _, output = await collect(
            resume_agent(
                agent,
                paused,
                build_resume_request(paused=paused.messages, summary=None, history=[]),
                approved=[approval],
                denied={},
                external_results={},
                context=lambda run_id: loop_context(run_id=run_id),
                hooks=LoopHooks(
                    before_request=(approval_receipt_hook, _before_each_request(force), hook),
                    on_run_start=carry_live_compaction_request,
                    on_loop_end=settle_compaction_at_loop_end,
                ),
                persist=None,
                request_template=ModelRequest(messages=()),
            ),
        )

    assert output.status is RunStatus.completed
    assert len(summary_calls.inputs) == 2
    assert all(RECEIPT_TEXT not in request.get_content_string() for request in model.requests[-1].messages)
    first = model.requests[1].messages
    assert is_compaction_summary(first[-3])
    assert first[-2].ephemeral
    assert first[-1].content == RECEIPT_TEXT
    assert first[-1].meta.runtime_event == "notice"
    assert str(wake.content) in summary_calls.inputs[0]
    assert all(RECEIPT_TEXT not in xml for xml in summary_calls.inputs)


@pytest.mark.asyncio
async def test_rewritten_request_carries_no_response_chain(tmp_path: Path, summary_calls: SummaryCalls) -> None:
    config, paths = _config(tmp_path)
    model = ToolLoopModel(tool_rounds=5)

    def chain(state: LoopState) -> None:
        for message in state.messages:
            if message.role == "assistant":
                message.provider_data = {**(message.provider_data or {}), "response_id": "resp"}

    await _run(_Agent(model, config, paths, before_request=(_before_each_request(chain),)), "Do the task")

    assert summary_calls.inputs
    compacted = _first_compacted(model)
    assert not any((message.provider_data or {}).get("response_id") for message in compacted.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, 1])
async def test_snapshot_summary_keeps_current_turn_tool_results_despite_history_limits(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    limit: int,
) -> None:
    config, paths = _config(tmp_path)
    config.agents["test_agent"].max_tool_calls_from_history = limit
    model = ToolLoopModel(tool_rounds=5)

    await _run(_Agent(model, config, paths), "Do the task")

    assert summary_calls.inputs
    assert summary_calls.inputs[0].count(TOOL_RESULT[:200]) >= 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reported_tokens", "images", "system", "folds"),
    [
        pytest.param(None, 0, "", True, id="estimated"),
        pytest.param(2_500, 0, "", False, id="previous-answer"),
        pytest.param(2_500, 2, "", True, id="previous-answer-plus-new-images"),
        pytest.param(2_500, 0, "s" * 40_000, True, id="previous-answer-under-a-grown-system-prompt"),
    ],
)
async def test_the_first_request_anchors_on_the_previous_reply_s_answer(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    *,
    reported_tokens: int | None,
    images: int,
    system: str,
    folds: bool,
) -> None:
    """Before any response of its own, a reply's request is sized from the previous reply's answer it extends.

    That answer's reported size, which the estimate of the 46,000-character prompt it answered exceeds, plus what
    follows it: the prompt's images at their allowance on top. A system prompt that grew since changes the request
    before that answer, which is then estimated whole.
    """
    config, paths = _config(tmp_path, context_window=12_000)
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)
    model = ToolLoopModel(
        tool_rounds=0,
        usage=lambda _number: MessageMetrics(
            tokens=TokenCounts(input_tokens=reported_tokens) if reported_tokens is not None else TokenCounts(),
        ),
    )
    agent = _scoped_agent(model, config, paths, storage)
    # Nothing in the first reply folds, however large its request.
    await _run(agent, "h" * 46_000)
    assert summary_calls.inputs == []
    agent.system_messages = (Message(role="system", content=system),) if system else ()
    media = MediaInputs(
        images=[Image(id=f"photo-{index}", content=b"\x89PNG", mime_type="image/png") for index in range(images)],
    )

    await _run(agent, "Do the task", media=media)

    assert bool(summary_calls.inputs) is folds


@pytest.mark.asyncio
async def test_rewritten_request_over_the_limit_raises_the_summary_budget_error(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    """A run-local fold, which stores no summary, fails the turn when its rewritten request exceeds the model's window."""
    config, paths = _config(tmp_path)
    model = ToolLoopModel(tool_rounds=5)
    agent = _Agent(model, config, paths)

    with pytest.raises(
        SummaryBudgetExceededError,
        match="Mid-turn compaction did not produce a request that fits the model's context window",
    ):
        await _run(agent, [Message(role="user", content="p" * 16_000)])

    assert summary_calls.inputs
    assert len(model.requests) == 1
    assert [record.status for record in agent.records] == [RunStatus.error]


@pytest.mark.asyncio
async def test_rewritten_request_within_the_model_window_is_sent(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path, context_window=100_000, replay_window_tokens=4000)
    model = ToolLoopModel(tool_rounds=5)

    output = await _run(_Agent(model, config, paths), [Message(role="user", content="p" * 16_000)])

    assert str(output.content).endswith("done")
    # The prompt alone exceeds the replay window, so compacting again would only summarize every new tool result.
    assert len(summary_calls.inputs) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "files"),
    # About 4,000 tokens of prompt, or an attachment's 5,000-token allowance, over the 3,500-token limit.
    [("p" * 16_000, ()), ("Read this archive.", (File(content=b"\x89\xff binary", filename="archive.bin"),))],
    ids=["prompt", "attachment"],
)
async def test_a_prompt_that_fills_the_replay_window_alone_asks_for_no_summary(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    prompt: str,
    files: tuple[File, ...],
) -> None:
    """A prompt or its attachment over the replay window leaves a summary no room, so none is asked for or stored."""
    config, paths = _config(tmp_path, context_window=100_000, replay_window_tokens=4000)
    storage = seeded_storage(config, paths)
    lifecycle = RecordingCompactionLifecycle()
    agent = _scoped_agent(ToolLoopModel(tool_rounds=5), config, paths, storage, lifecycle=lifecycle)

    output = await _run(agent, [Message(role="user", content=prompt)], media=MediaInputs(files=files))

    assert str(output.content).endswith("done")
    assert summary_calls.inputs == []
    assert lifecycle.events == []
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("context_window", "replay_window_tokens", "context_in"),
    [
        # The model's own window holds the summary beside the context; only the replay window does not.
        (100_000, 4000, "prompt"),
        (100_000, 4000, "system"),
        (100_000, 4000, "tools"),
    ],
)
async def test_a_fold_whose_summary_the_next_reply_cannot_replay_is_not_stored(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    *,
    context_window: int,
    replay_window_tokens: int | None,
    context_in: str,
) -> None:
    """Replay never drops a saved summary, so a fold stores none the reply's history budget cannot hold.

    The turn continues uncompacted, and the next reply prepares its history instead of failing on that summary.
    """
    config, paths = _config(tmp_path, context_window=context_window, replay_window_tokens=replay_window_tokens)
    storage = seeded_storage(config, paths)
    # About 1,000 tokens of context in the prompt, system prompt, or tool definitions, which every fold keeps; the
    # summary fits the replay window only without it.
    context = "c" * 4000
    summary_calls.summary = "fact " * 2400
    assert estimate_summary_text_tokens(summary_calls.summary, estimate_only_model()) < 3500
    lifecycle = RecordingCompactionLifecycle()
    agent = _scoped_agent(
        ToolLoopModel(tool_rounds=5),
        config,
        paths,
        storage,
        lifecycle=lifecycle,
        system_messages=(Message(role="system", content=context),) if context_in == "system" else (),
        tools=[probe, tool(name="lookup", description=context)(lambda: "ok")] if context_in == "tools" else [probe],
    )

    output = await _run(agent, f"Do the task. {context}" if context_in == "prompt" else "Do the task")
    # The active model can try the same fold if it has a larger input window than the summary model's usable budget.
    attempts_per_fold = 2 if replay_window_tokens is not None else 1
    assert len(summary_calls.inputs) == attempts_per_fold
    # The next reply's static prompt carries the same context, here in its prompt.
    next_reply = await prepare_history_for_run_for_test(
        agent_name="test_agent",
        full_prompt=f"Thanks. {context}",
        session_id="session-1",
        runtime_paths=paths,
        config=config,
        execution_identity=None,
        storage=storage,
        session=storage.load_session("session-1"),
    )

    assert str(output.content).endswith("done")
    [failure] = [event for event in lifecycle.events if isinstance(event, CompactionLifecycleFailure)]
    assert failure.failure_reason.startswith("The summary exceeds the history budget")
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key) == []
    # The fold stopped compacting for the turn; the next reply exhausts the same routes and replays what fits.
    assert len(summary_calls.inputs) == 2 * attempts_per_fold
    assert next_reply.compaction_reply_outcome == "failed"


class _DenseTextLoop(ToolLoopModel):
    """A tool loop whose route also counts each CJK character as a token, which a quarter token per character undercounts."""

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        dense = sum(character >= "\u3000" for message in request.messages[start:] for character in str(message.content))
        return super().request_tokens(request, start=start) + dense


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["route-request-estimate", "vocabulary-loading"])
async def test_a_fold_never_stores_a_summary_on_a_count_that_undercounts_it(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    route: str,
) -> None:
    """A dense summary within a quarter token per character, but over the route's request estimate, is not stored.

    The rewritten request, which the route sizes, would exceed the model's window once the summary was stored, and
    while the vocabulary loads, its bytes bound it for every later reply that replays it.
    """
    config, paths = _config(tmp_path, context_window=100_000, replay_window_tokens=4000)
    storage = seeded_storage(config, paths)
    if route == "route-request-estimate":
        model = _DenseTextLoop(tool_rounds=5)
    else:
        model = ToolLoopModel(tool_rounds=5)
        model.token_counter = TokenCounter(estimate=lambda _text: None)
    summary_calls.summary = "事实" * 5000
    assert count(model.token_counter, summary_calls.summary) < 3000
    assert estimate_summary_text_tokens(summary_calls.summary, model, upper_bound=True) > 3500
    lifecycle = RecordingCompactionLifecycle()

    output = await _run(_scoped_agent(model, config, paths, storage, lifecycle=lifecycle), "Do the task")

    assert str(output.content).endswith("done")
    [failure] = [event for event in lifecycle.events if isinstance(event, CompactionLifecycleFailure)]
    assert "exceeds" in failure.failure_reason
    assert "history budget" in failure.failure_reason
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key) == []


@pytest.mark.asyncio
async def test_turn_larger_than_one_summary_input_folds_whole_in_chunks(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The summarizer counts a token per byte, more than request estimates do.
    by_bytes = TokenCounter(estimate=utf8_byte_bound)
    install_model_providers(
        monkeypatch,
        {"summary": summary_model(model_id="claude-haiku-5-5", token_counter=by_bytes)},
    )
    config, paths = _config(tmp_path, context_window=20_000, summary_context_window=8_000)
    model = ToolLoopModel(tool_rounds=25)
    facts = iter(range(100))

    def probe() -> str:
        """Return one tool result carrying a distinct fact."""
        return f"FACT-{next(facts):02d} " + "r" * 4_000

    output = await _run(_Agent(model, config, paths, tools=[probe]), "Do the task")

    assert str(output.content).endswith("done")
    compacted = _first_compacted(model)
    assert "tool" not in compacted.roles
    assert "assistant" not in compacted.roles
    summary_inputs = "\n".join(summary_calls.inputs)
    assert "Run truncated to fit compaction budget." not in summary_inputs
    seen = set(re.findall(r"FACT-\d\d", " ".join(model.requests[model.requests.index(compacted) - 1].contents)))
    assert len(summary_calls.inputs) >= 2
    assert seen
    assert all(fact in summary_inputs for fact in seen)


class _PathLoop(ToolLoopModel):
    """A tool loop whose calls each name their own file."""

    def respond(self, number: int, request: ModelRequest) -> Message:
        message = super().respond(number, request)
        for call in message.tool_calls or []:
            call["function"]["arguments"] = json.dumps({"path": f"{call['id']}.txt"})
        return message


@pytest.mark.asyncio
async def test_a_parallel_tool_batch_larger_than_one_summary_input_folds_without_truncation(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    """A batch is kept whole in the request, but its results reach the summarizer across chunks, none cut short."""
    config, paths = _config(tmp_path, context_window=8_000, summary_context_window=6_000)
    model = _PathLoop(tool_rounds=2, calls_per_round=4)
    facts = iter(range(100))
    fact_paths: dict[str, str] = {}

    def probe(path: str) -> str:
        """Return one tool result carrying a distinct fact at its end.

        Args:
            path: The file to read.

        """
        fact = f"FACT-{next(facts):02d}"
        fact_paths[fact] = path
        return "r" * 4_000 + f" {fact}"

    output = await _run(_Agent(model, config, paths, tools=[probe]), "Do the task")

    assert str(output.content).endswith("done")
    summary_inputs = "\n".join(summary_calls.inputs)
    assert "Run truncated to fit compaction budget." not in summary_inputs
    assert len(fact_paths) == 8
    # Each result names its own call's arguments, so the summary can tell which file it came from.
    for fact, path in fact_paths.items():
        assert any(fact in summary_input and path in summary_input for summary_input in summary_calls.inputs), fact


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, True])
async def test_a_prompt_larger_than_the_summary_input_keeps_the_first_exchange_in_the_summary(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    *,
    scoped: bool,
) -> None:
    config, paths = _config(tmp_path, context_window=60_000, summary_context_window=8_000)
    model = ToolLoopModel(tool_rounds=60)
    facts = iter(range(100))

    def probe() -> str:
        """Return one tool result carrying a distinct fact."""
        return f"FACT-{next(facts):02d} " + "r" * 4_000

    if scoped:
        storage = create_session_storage("test_agent", config, paths, execution_identity=None)
        seed_session(storage, _session("session-1"))
        agent = _scoped_agent(model, config, paths, storage, tools=[probe])
    else:
        agent = _Agent(model, config, paths, tools=[probe])
    # The prompt fits the model's window but not one summary input.
    prompt = "Do the task. " + "p" * 40_000
    # A Matrix turn also records its source prompts in the run's metadata.
    metadata = {MATRIX_SOURCE_EVENT_PROMPTS_METADATA_KEY: {"$prompt": prompt}}

    output = await _run(agent, prompt, metadata=metadata)

    assert str(output.content).endswith("done")
    assert summary_calls.inputs
    assert "FACT-00" in "\n".join(summary_calls.inputs)


@pytest.mark.asyncio
async def test_an_exchange_larger_than_the_summary_input_still_folds(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path, context_window=20_000, summary_context_window=6_000)
    model = ToolLoopModel(tool_rounds=8)
    sizes = iter([4_000] * 6 + [72_000] + [4_000] * 10)

    def probe() -> str:
        """Return one tool result whose size varies by call."""
        return "r" * next(sizes)

    output = await _run(_Agent(model, config, paths, tools=[probe]), "Do the task")

    assert str(output.content).endswith("done")
    assert summary_calls.inputs
    assert "tool" not in _first_compacted(model).roles


@pytest.mark.asyncio
async def test_folded_request_usage_stays_in_the_usage_projection(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    model = ToolLoopModel(
        tool_rounds=8,
        usage=lambda number: MessageMetrics(tokens=TokenCounts(input_tokens=1001 * number, output_tokens=1)),
    )

    output = await _run(_Agent(model, config, paths), "Do the task")

    assert len(summary_calls.inputs) >= 2
    projected = run_usage_snapshot(output)
    requests = projected["requests"]
    assert [request["metrics"]["input_tokens"] for request in requests] == [
        1001 * number for number in range(1, len(model.requests) + 1)
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
async def test_folded_request_usage_stays_on_a_run_cancelled_after_compaction(tmp_path: Path) -> None:
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    model = ToolLoopModel(
        tool_rounds=5,
        usage=lambda number: MessageMetrics(tokens=TokenCounts(input_tokens=1001 * number, output_tokens=1)),
    )
    agent = _scoped_agent(model, config, paths, storage, lifecycle=_CancelOnSuccess())

    with pytest.raises(asyncio.CancelledError):
        await _run(agent, "Do the task")

    # The cancelled run's record keeps the usage of the requests the fold took out of it.
    requests = run_usage_snapshot(agent.records[-1])["requests"]
    assert [request["metrics"]["input_tokens"] for request in requests] == [
        1001 * number for number in range(1, len(model.requests) + 1)
    ]


@pytest.mark.asyncio
async def test_queued_notice_survives_mid_turn_compaction(tmp_path: Path, summary_calls: SummaryCalls) -> None:
    config, paths = _config(tmp_path)
    model = ToolLoopModel(tool_rounds=5)
    notice = Message(role="user", content="A newer message is waiting.", meta=MessageMeta(queued_message_notice=True))

    def add_notice(state: LoopState) -> None:
        if len(model.requests) == 2 and notice not in state.messages:
            state.messages.append(notice)

    await _run(_Agent(model, config, paths, before_request=(_before_each_request(add_notice),)), "Do the task")

    assert summary_calls.inputs
    compacted = _first_compacted(model)
    # The queued notice precedes the latest batch and remains before its projection.
    assert compacted.contents[-4] == "Do the task"
    assert is_compaction_summary(compacted.messages[-3])
    assert compacted.contents[-2] == "A newer message is waiting."
    assert compacted.messages[-1].ephemeral


def test_replayed_queued_notice_is_folded() -> None:
    old_notice = Message(
        role="user",
        content="A newer message is waiting.",
        meta=MessageMeta(queued_message_notice="persisted"),
        from_history=True,
    )
    prompt = Message(role="user", content="Do the task")
    messages = [
        Message(role="system", content="Be precise."),
        old_notice,
        prompt,
        Message(role="assistant", content="step"),
        Message(role="tool", content="r"),
    ]

    layout = mid_turn_compaction._layout(messages, prompt.id, scoped=True)

    assert layout.kept == (prompt,)
    assert old_notice in layout.history


def test_a_fold_keeps_an_unread_continuation_notice_but_consumes_a_read_one() -> None:
    prompt = Message(role="user", content="Work on the draft")
    first = Message(role="assistant", content="Reviewed.")
    read = continuation_notice_message("Make the corrections")
    second = Message(role="assistant", content="Corrected.")
    unread = continuation_notice_message("Proofread it")

    layout = mid_turn_compaction._layout([prompt, first, read, second, unread], prompt.id, scoped=True)

    assert layout.folded == (first, read, second)
    assert layout.kept == (prompt, unread)


def test_scoped_fold_excludes_consumed_ephemeral_notices() -> None:
    standing = Message(role="user", content="Goal context", is_turn_context=True, ephemeral=True)
    prompt = Message(role="user", content="Work on the draft")
    read = replace(continuation_notice_message("Continue"), ephemeral=True)
    answer = Message(role="assistant", content="Reviewed.")
    unread = replace(continuation_notice_message("Keep working"), ephemeral=True)
    layout = mid_turn_compaction._layout([standing, prompt, read, answer, unread], prompt.id, scoped=True)
    assert layout.folded == (answer,)
    assert layout.kept == (standing, prompt, unread)


def test_tool_results_after_an_interleaved_message_fold_with_their_call() -> None:
    prompt = Message(role="user", content="Do the task")
    call = Message(
        role="assistant",
        tool_calls=[{"id": "c1", "type": "function", "function": {"name": "probe", "arguments": "{}"}}],
    )
    # Turn context sits between a call and its result.
    context = Message(role="user", content="Noted.", is_turn_context=True)
    result = Message(role="tool", tool_call_id="c1", content="r")
    messages = [Message(role="system", content="Be precise."), prompt, call, context, result]

    layout = mid_turn_compaction._layout(messages, prompt.id, scoped=False)

    assert layout.folded == (call, result)
    assert layout.kept == (prompt, context)


@pytest.mark.asyncio
async def test_parallel_tool_batch_is_folded_whole(tmp_path: Path, summary_calls: SummaryCalls) -> None:
    config, paths = _config(tmp_path)
    model = ToolLoopModel(tool_rounds=3, calls_per_round=2)

    await _run(_Agent(model, config, paths), "Do the task")

    compacted = _first_compacted(model)
    assert "tool" not in compacted.roles
    assert "assistant" not in compacted.roles
    assert summary_calls.inputs[0].count('tool_call_id="call_1_') == 2


@pytest.mark.asyncio
async def test_folded_tool_media_is_summarized_not_kept(tmp_path: Path, summary_calls: SummaryCalls) -> None:
    config, paths = _config(tmp_path)
    model = ToolLoopModel(tool_rounds=5)
    media = Message(
        role="user",
        content="The tool call above generated the attached media.",
        images=[Image(id="tool_image", content=b"\x89PNG" + b"0" * 400, mime_type="image/png")],
    )

    def add_media(state: LoopState) -> None:
        if len(model.requests) == 1 and media not in state.messages:
            state.messages.append(media)

    await _run(_Agent(model, config, paths, before_request=(_before_each_request(add_media),)), "Do the task")

    compacted = _first_compacted(model)
    assert not any(message.images for message in compacted.messages)
    assert "generated the attached media" in summary_calls.inputs[0]
    assert "MDAw" not in summary_calls.inputs[0]


@pytest.mark.asyncio
async def test_unscoped_first_request_without_foldable_messages_is_sent_as_is(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    model = ToolLoopModel(tool_rounds=0)

    output = await _run(_Agent(model, config, paths), [Message(role="user", content="p" * 16_000)])

    assert str(output.content) == "done"
    assert summary_calls.inputs == []
    assert model.requests[0].contents[-1] == "p" * 16_000


@pytest.mark.asyncio
async def test_run_local_summary_usage_is_recorded(tmp_path: Path, summary_calls: SummaryCalls) -> None:
    """A first turn's summary usage creates the session row, which it reports to the reply watching its session."""
    config, paths = _config(tmp_path)
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)

    with watch_session_row(TEST_AGENT_SCOPE, "session-1") as watch:
        await _run(_Agent(ToolLoopModel(tool_rounds=5), config, paths, store=storage), "Do the task")

    assert watch.created
    summaries = _summary_usage(storage)
    assert len(summaries) == len(summary_calls.inputs) >= 1
    assert all(usage["metrics"]["input_tokens"] == 7 for _session_id, usage in summaries)


@pytest.mark.asyncio
async def test_run_local_summary_usage_counts_toward_the_requester(tmp_path: Path, summary_calls: SummaryCalls) -> None:
    """A run-local summary is charged to the request's requester, as a compaction before the reply is."""
    config, paths = _config(tmp_path)
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)

    with detached_requester_context(_api_requester(config, paths)):
        agent = _Agent(ToolLoopModel(tool_rounds=5), config, paths, store=storage)
        await _run(agent, "Do the task", user_id="@api:localhost")

    summaries = _summary_usage(storage)
    assert len(summaries) == len(summary_calls.inputs) >= 1
    assert {usage["user_id"] for _session_id, usage in summaries} == {"@api:localhost"}


@pytest.mark.asyncio
async def test_scoped_summary_usage_is_recorded_in_the_scope_storage(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)

    await _run(_scoped_agent(ToolLoopModel(tool_rounds=5), config, paths, storage), "Do the task")

    assert len(_summary_usage(storage)) == len(summary_calls.inputs) >= 1


@pytest.mark.asyncio
async def test_run_local_summary_usage_goes_to_the_replys_usage_owner(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    owner_storage = create_state_storage("owner", tmp_path, HistoryScope(kind="team", scope_id="crew"))
    owner = HelperUsageOwner(
        storage_factory=lambda: owner_storage,
        session_id="owner-session",
        initial_session=new_scope_session(session_id="owner-session", scope=HistoryScope(kind="team", scope_id="crew")),
    )
    # A team member keeps no storage of its own; the reply's owner records its summary usage.
    with helper_usage_owner_context(owner), detached_requester_context(_api_requester(config, paths)):
        await _run(_Agent(ToolLoopModel(tool_rounds=5), config, paths), "Do the task", user_id="@api:localhost")

    summaries = _summary_usage(owner_storage)
    assert len(summaries) == len(summary_calls.inputs) >= 1
    assert {(session_id, usage["user_id"]) for session_id, usage in summaries} == {("owner-session", "@api:localhost")}


@pytest.mark.asyncio
async def test_the_loop_caps_a_request_before_compacting_it(tmp_path: Path, summary_calls: SummaryCalls) -> None:
    config, paths = _config(tmp_path, context_window=12_000)
    # The fourth response reports a request far over the window, so only the fifth request would compact.
    model = ToolLoopModel(
        tool_rounds=8,
        usage=lambda number: MessageMetrics(
            tokens=TokenCounts(input_tokens=1_000_000 if number == 4 else 10, output_tokens=1),
        ),
    )

    # The cap allows the limit plus two requests, so it refuses the fifth.
    await _run(_Agent(model, config, paths, max_tool_calls_per_turn=2), "Do the task")

    assert len(model.requests) == 4
    assert summary_calls.inputs == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
async def test_long_single_turn_compacts_mid_turn_and_continues(
    tmp_path: Path,
) -> None:
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    model = ToolLoopModel(tool_rounds=5)
    agent = _scoped_agent(model, config, paths, storage)

    output = await _run(agent, "Do the task")

    assert str(output.content).endswith("done")
    compacted = _first_compacted(model)
    summaries = [message for message in compacted.messages if is_compaction_summary(message)]
    assert len(summaries) == 1
    assert summaries[0].from_history is True
    assert _ends_with_prompt_then_summary(compacted)
    assert not {"q1", "a1", "q2", "a2"} & set(compacted.contents)
    # The fold's rows sort after the stored runs they cover, and the run after them.
    rows = summary_rows_of(storage, TEST_AGENT_SCOPE.key)
    assert log_of(storage, TEST_AGENT_SCOPE.key) == [
        "run:run-1",
        "run:run-2",
        *(f"row:{row.summary}" for row in rows),
        f"run:{output.run_id}",
    ]
    assert [fold.run_id for fold in folds_of(storage, TEST_AGENT_SCOPE.key)] == [output.run_id] * len(rows)
    stored = storage.load_session("session-1")
    assert stored is not None
    assert stored.summary is not None
    assert stored.summary.text == rows[-1].summary
    assert [run.run_id for run in stored.runs] == [output.run_id]


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
async def test_an_answer_after_a_fold_records_the_request_it_answered(tmp_path: Path) -> None:
    """A fold marks the prompt in place, so the next reply's sizing finds the answer only if it digested the change."""
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    model = ToolLoopModel(tool_rounds=5)

    output = await _run(_scoped_agent(model, config, paths, storage), "Do the task")

    assert _ends_with_prompt_then_summary(_first_compacted(model))
    answer = output.messages[-1]
    assert answer.content == "done"
    assert answer.meta.request_identity == request_prefixes(model, model.requests[-1].request)[-1]


@pytest.mark.asyncio
async def test_request_with_only_the_summary_to_fold_is_sent_as_is(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)
    session = _session("session-1")
    seed_session(storage, session)
    seed_summary(storage, session, TEST_AGENT_SCOPE, "EARLIER-WORK")
    model = ToolLoopModel(tool_rounds=0)

    output = await _run(_scoped_agent(model, config, paths, storage), "p" * 16_000)

    assert str(output.content) == "done"
    assert summary_calls.inputs == []
    assert any("EARLIER-WORK" in content for content in model.requests[0].contents)


@pytest.mark.asyncio
async def test_a_first_turn_compacts_mid_turn_before_its_session_row_exists(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    """The fold's summary usage creates the session row, which it reports to the reply watching its session."""
    config, paths = _config(tmp_path)
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)

    with watch_session_row(TEST_AGENT_SCOPE, "session-1") as watch:
        output = await _run(_scoped_agent(ToolLoopModel(tool_rounds=5), config, paths, storage), "Do the task")

    assert watch.created
    assert summary_calls.inputs
    rows = summary_rows_of(storage, TEST_AGENT_SCOPE.key)
    assert rows
    assert log_of(storage, TEST_AGENT_SCOPE.key) == [*(f"row:{row.summary}" for row in rows), f"run:{output.run_id}"]
    assert {fold.run_id for fold in folds_of(storage, TEST_AGENT_SCOPE.key)} == {output.run_id}


@pytest.mark.asyncio
async def test_a_second_fold_of_the_turn_covers_no_run_twice(tmp_path: Path, summary_calls: SummaryCalls) -> None:
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)

    await _run(_scoped_agent(ToolLoopModel(tool_rounds=12), config, paths, storage), "Do the task")

    rows = summary_rows_of(storage, TEST_AGENT_SCOPE.key)
    assert len(rows) >= 2
    # Every later fold sorts with the first, after the stored runs, and covers none of them again.
    assert log_of(storage, TEST_AGENT_SCOPE.key)[: 2 + len(rows)] == [
        "run:run-1",
        "run:run-2",
        *(f"row:{row.summary}" for row in rows),
    ]
    assert len(summary_calls.inputs) == len(rows)
    assert "q1" not in summary_calls.inputs[-1]


@pytest.mark.asyncio
async def test_the_turns_metadata_reaches_the_summary_once(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    agent = _scoped_agent(ToolLoopModel(tool_rounds=5), config, paths, storage)

    await _run(agent, "Do the task", metadata={"matrix_seen_event_ids": ["$x"]})

    snapshots = [run for run in summary_calls.inputs[0].split("<run ") if ":fold:" in run]
    assert len(snapshots) >= 2
    assert sum("<run_metadata>" in run for run in snapshots) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier_summary", [None, "OLD-SUMMARY"])
@pytest.mark.parametrize("unseen", [False, True], ids=["prompt-only", "unseen-message"])
async def test_first_request_over_the_limit_from_tools_compacts_history_before_dropping_it(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    earlier_summary: str | None,
    unseen: bool,
) -> None:
    config, paths = _config(tmp_path)
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)
    history = [
        _completed_run(
            f"run-{index}",
            messages=[
                Message(role="user", content=f"q{index} " + "h" * 1200),
                Message(role="assistant", content=f"a{index}"),
            ],
        )
        for index in range(4)
    ]
    session = _session("session-1", runs=history)
    seed_session(storage, session)
    if earlier_summary is not None:
        seed_summary(storage, session, TEST_AGENT_SCOPE, earlier_summary)
    model = ToolLoopModel(tool_rounds=0)
    # Tool definitions alone push the first request, which has no exchanges of its own yet, over the limit.
    lookup = tool(name="lookup", description="d" * 10_000)(lambda: "ok")
    # The reply's delivery, before the model's first request: it has collected nothing.
    recorder = ReplyCompactions()
    recorder.bind(CollectedStreamPresentation(show_tool_calls=False, track_hidden_tools=True))
    lifecycle = ReplyCompactionLifecycle(recorder, RecordingCompactionLifecycle())
    agent = _scoped_agent(model, config, paths, storage, tools=[lookup], lifecycle=lifecycle)
    # A Matrix message the agent has not seen yet folds with the history, though the model has not run.
    prompt = [Message(role="user", content="An unseen message"), Message(role="user", content="Do the task")]

    output = await _run(agent, prompt if unseen else "Do the task")

    assert str(output.content) == "done"
    first = model.requests[0]
    assert not any(content.startswith("q0 ") for content in first.contents)
    # The history left the request only because a summary now covers it.
    assert summary_calls.inputs
    assert any(is_compaction_summary(message) for message in first.messages)
    assert folded_run_ids(storage) == [f"run-{index}" for index in range(4)]
    if earlier_summary is not None:
        assert earlier_summary in summary_calls.inputs[0]
    # A fold before the reply's first model request sits before the reply, even when it takes unseen messages along.
    [entry] = recorder.content() or []
    assert entry["phase"] == "pre_turn"


@pytest.mark.asyncio
async def test_run_local_compaction_summarizes_replayed_history_it_folds(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    model = ToolLoopModel(tool_rounds=5)
    # A request that replays history but cannot update its stored session compacts run-locally.
    agent = _scoped_agent(model, config, paths, storage, folds_into_scope=False)

    output = await _run(agent, "Do the task")

    assert str(output.content).endswith("done")
    assert summary_calls.inputs
    assert "q1" in summary_calls.inputs[0]
    assert "q2" in summary_calls.inputs[0]


@pytest.mark.asyncio
async def test_a_replayed_run_local_fold_leaves_the_scope_summary_first(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    """Only a scoped fold moves the scope's summary after its prompt; a stored run-local fold keeps its own in place."""
    config, paths = _config(tmp_path)
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)
    session = _session("session-1")
    seed_session(storage, session)
    seed_summary(storage, session, TEST_AGENT_SCOPE, "EARLIER-WORK")
    model = ToolLoopModel(tool_rounds=5)
    # A request that replays history but cannot update its stored session compacts run-locally.
    await _run(_scoped_agent(model, config, paths, storage, folds_into_scope=False), "Do the task")
    assert summary_calls.inputs
    model.requests.clear()
    model.tool_rounds = 0

    await _run(_scoped_agent(model, config, paths, storage), "Thanks")

    request = model.requests[0]
    first_history = next(index for index, message in enumerate(request.messages) if message.role != "system")
    assert is_scope_summary(request.messages[first_history])
    assert "Do the task" in request.contents


@pytest.mark.asyncio
async def test_next_turn_reuses_the_post_compaction_prefix(tmp_path: Path, summary_calls: SummaryCalls) -> None:
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    model = ToolLoopModel(tool_rounds=5)
    agent = _scoped_agent(model, config, paths, storage)
    standing = Message(role="user", content="Standing context", is_turn_context=True)
    await _run(agent, [Message(role="user", content="Do the task"), standing])
    last_request = model.requests[-1]
    assert last_request.contents[:2] == ["Do the task", "Standing context"]
    assert all(summary_follows(message) for message in last_request.messages[:2])
    assert is_scope_summary(last_request.messages[2])
    calls_after_first_turn = len(summary_calls.inputs)
    model.requests.clear()
    model.tool_rounds = 0

    await _run(agent, "Thanks")

    next_request = model.requests[0]
    assert calls_after_first_turn
    assert len(summary_calls.inputs) == calls_after_first_turn
    # The ephemeral tail is not part of the durable, reusable stem.
    stem = last_request.messages[:3]
    assert last_request.messages[3].ephemeral
    assert next_request.contents[:3] == last_request.contents[:3]
    prefixes = request_prefixes(model, replace(last_request.request, messages=tuple(stem)))
    assert request_prefixes(model, next_request.request)[: len(prefixes)] == prefixes
    assert not {"q1", "a1", "q2", "a2"} & set(next_request.contents)


@pytest.mark.asyncio
async def test_failure_in_a_later_chunk_of_the_turn_commits_nothing(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _config(tmp_path, context_window=12_000, replay_window_tokens=4_000, summary_context_window=6_000)
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)
    seed_session(storage, _session("session-1"))

    async def fail_second(**kwargs: Any) -> str:  # noqa: ANN401
        if summary_calls.inputs:
            summary_calls.inputs.append(kwargs["summary_input"])
            msg = "summary model unavailable"
            raise RuntimeError(msg)
        return await summary_calls(**kwargs)

    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", fail_second)
    model = ToolLoopModel(tool_rounds=5)

    output = await _run(_scoped_agent(model, config, paths, storage), "Do the task")

    assert str(output.content).endswith("done")
    assert len(summary_calls.inputs) == 3  # The later chunk failed on both summary routes.
    # The second chunk failed, so nothing was written and the request kept every exchange unchanged.
    assert not any(is_compaction_summary(message) for request in model.requests for message in request.messages)
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key) == []
    stored = storage.load_session("session-1")
    assert stored is not None
    assert stored.summary is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", [RuntimeError, asyncio.CancelledError])
async def test_rolling_back_a_partial_compaction_keeps_an_earlier_one(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    monkeypatch: pytest.MonkeyPatch,
    stop: type[BaseException],
) -> None:
    config, paths = _config(tmp_path, summary_context_window=6_000)
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)
    seed_session(storage, _session("session-1"))
    attempts: list[int] = []
    first_summary: list[str | None] = []
    original_compact = compact_running_turn

    async def counted_compaction(**kwargs: Any) -> object:  # noqa: ANN401
        attempts.append(0)
        if len(attempts) == 2:
            rows = summary_rows_of(storage, TEST_AGENT_SCOPE.key)
            first_summary.append(rows[-1].summary if rows else None)
        return await original_compact(**kwargs)

    async def fail_second_chunk_of_second_attempt(**kwargs: Any) -> str:  # noqa: ANN401
        attempts[-1] += 1
        if len(attempts) == 2 and attempts[-1] == 2:
            summary_calls.inputs.append(kwargs["summary_input"])
            raise stop
        return await summary_calls(**kwargs)

    monkeypatch.setattr(mid_turn_compaction, "compact_running_turn", counted_compaction)
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", fail_second_chunk_of_second_attempt)

    agent = _scoped_agent(ToolLoopModel(tool_rounds=14), config, paths, storage)
    if stop is asyncio.CancelledError:
        with pytest.raises(asyncio.CancelledError):
            await _run(agent, "Do the task")
    else:
        with pytest.raises(SummaryBudgetExceededError):
            await _run(agent, "Do the task")

    assert len(attempts) >= 2
    assert attempts[1] == 2
    assert first_summary[0] is not None
    assert [row.summary for row in summary_rows_of(storage, TEST_AGENT_SCOPE.key)] == [first_summary[0]]


@pytest.mark.asyncio
async def test_force_flag_survives_mid_turn_compaction(tmp_path: Path, summary_calls: SummaryCalls) -> None:
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    stored = storage.load_session("session-1")
    assert stored is not None
    storage.update_metadata(stored, with_force_compaction)
    model = ToolLoopModel(tool_rounds=5)

    await _run(_scoped_agent(model, config, paths, storage), "Do the task")

    assert summary_calls.inputs
    after = storage.load_session("session-1")
    assert after is not None
    assert read_scope_state(after).force_compact_before_next_run is True


@pytest.mark.asyncio
async def test_mid_turn_compaction_posts_notices(tmp_path: Path, summary_calls: SummaryCalls) -> None:
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    lifecycle = RecordingCompactionLifecycle()

    await _run(_scoped_agent(ToolLoopModel(tool_rounds=5), config, paths, storage, lifecycle=lifecycle), "Do the task")

    assert summary_calls.inputs
    kinds = [type(event).__name__ for event in lifecycle.events]
    assert kinds[0] == "CompactionLifecycleStart"
    assert "CompactionOutcome" in kinds
    # Two earlier runs and the running turn, however many exchanges the turn folded.
    outcome = next(event for event in lifecycle.events if isinstance(event, CompactionOutcome))
    assert outcome.compacted_run_count == 3


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
async def test_a_mid_turn_compaction_notice_sizes_the_request_before_and_after_its_fold(tmp_path: Path) -> None:
    """The notice's after size is the size of the request the fold left, which is smaller than its before size."""
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    lifecycle = RecordingCompactionLifecycle()
    model = ToolLoopModel(tool_rounds=5)

    await _run(_scoped_agent(model, config, paths, storage, lifecycle=lifecycle), "Do the task")

    outcome = next(event for event in lifecycle.events if isinstance(event, CompactionOutcome))
    # The first request after the fold carries its summary.
    rewritten = next(request for request in model.requests if any(map(is_compaction_summary, request.messages)))
    assert outcome.after_tokens == model.request_tokens(rewritten.request)
    assert outcome.after_tokens < outcome.before_tokens


class _SizeRecordingLoop(ToolLoopModel):
    """A tool loop that records the messages of every request its route estimates whole."""

    def __init__(self, *, tool_rounds: int) -> None:
        super().__init__(tool_rounds=tool_rounds)
        self.sized: list[tuple[str | None, ...]] = []

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        if not start:
            self.sized.append(tuple(message.id for message in request.messages))
        return super().request_tokens(request, start=start)


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
async def test_a_scoped_fold_fits_the_rewrite_then_checks_the_final_request(tmp_path: Path) -> None:
    """The pre-commit fit and the final dispatch check each measure the unchanged rewrite once."""
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    model = _SizeRecordingLoop(tool_rounds=5)

    await _run(_scoped_agent(model, config, paths, storage), "Do the task")

    rewritten = next(request for request in model.requests if any(map(is_compaction_summary, request.messages)))
    assert model.sized.count(tuple(message.id for message in rewritten.messages)) == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
async def test_mid_turn_compaction_emits_compaction_hooks(tmp_path: Path) -> None:
    """A delegated child's compaction hooks report the compaction and name its turn and the turn that delegated it."""
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    hook_context, observed = _observed_compaction_hooks(config, paths)

    with tool_runtime_context(replace(hook_context, turn_id="turn-child", parent_turn_id="turn-parent")):
        await _run(
            _scoped_agent(ToolLoopModel(tool_rounds=5, calls_per_round=2), config, paths, storage),
            "Do the task",
        )

    assert [ctx.event_name for ctx in observed[:2]] == [EVENT_COMPACTION_BEFORE, EVENT_COMPACTION_AFTER]
    before_ctx, after_ctx = observed[:2]
    assert before_ctx.kind == after_ctx.kind == "mid_turn"
    assert before_ctx.mode == after_ctx.mode == "auto"
    assert before_ctx.workspace_root == after_ctx.workspace_root == hook_context.agent_workspace_root(create=False)
    assert before_ctx.requester_id == after_ctx.requester_id == "@user:localhost"
    assert (before_ctx.summary_model, before_ctx.compacted_at, before_ctx.compacted_run_count) == (None, None, None)
    assert after_ctx.summary_model == "summary"
    assert after_ctx.compacted_at is not None
    assert after_ctx.compacted_at.endswith("Z")
    assert after_ctx.compacted_run_count is not None
    assert after_ctx.compacted_run_count >= 1
    assert after_ctx.token_count_after is not None
    assert after_ctx.token_count_after < after_ctx.token_count_before
    assert {(ctx.turn_id, ctx.parent_turn_id) for ctx in observed} == {("turn-child", "turn-parent")}


@pytest.mark.asyncio
async def test_a_fold_whose_summary_is_not_stored_emits_no_compaction_hooks(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    """Hooks hear only of a summary that is about to be stored, as before a reply."""
    config, paths = _config(tmp_path, context_window=100_000, replay_window_tokens=4000)
    storage = seeded_storage(config, paths)
    summary_calls.summary = "fact " * 4000
    hook_context, observed = _observed_compaction_hooks(config, paths)

    with tool_runtime_context(hook_context):
        await _run(_scoped_agent(ToolLoopModel(tool_rounds=5), config, paths, storage), "Do the task")

    assert summary_calls.inputs
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key) == []
    assert observed == []


@pytest.mark.asyncio
async def test_mid_turn_compaction_builds_no_transcript_without_hooks(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fold no compaction hook observes never reads who said what."""
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    hook_context = _hook_runtime_context(
        config=config,
        runtime_paths=paths,
        registry=HookRegistry.empty(),
        session_id="session-1",
    )

    def unexpected(_record: object) -> Never:
        msg = "the compaction transcript should not be built without hooks"
        raise AssertionError(msg)

    monkeypatch.setattr(compaction, "utterances", unexpected)
    with tool_runtime_context(hook_context):
        await _run(
            _scoped_agent(ToolLoopModel(tool_rounds=5, calls_per_round=2), config, paths, storage),
            "Do the task",
        )

    assert summary_calls.inputs


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
async def test_mid_turn_compaction_hooks_see_who_said_each_line_without_what_mindroom_added(tmp_path: Path) -> None:
    """The stored runs and the running turn's folded part each name their senders, without enrichment or tool calls.

    Both hooks name the scope the fold lands in.
    """
    config, paths = _config(tmp_path)
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)
    asked = RunRecord(
        run_id="run-1",
        agent_id="test_agent",
        status=RunStatus.completed,
        user_id="@alice:localhost",
        messages=[
            Message(
                role="user",
                content=render_msg_tag(sender="@alice:localhost", display_name="Alice", body="When does Atlas ship?"),
            ),
            Message(role="assistant", content="Friday."),
        ],
    )
    seed_session(storage, _session("session-1", runs=[asked]))
    memory = render_enrichment_block([EnrichmentItem(key="memory", text="Alice prefers short answers.")])
    hook_context, observed = _observed_compaction_hooks(config, paths)

    with tool_runtime_context(hook_context):
        await _run(
            _scoped_agent(ToolLoopModel(tool_rounds=5), config, paths, storage),
            # The turn carries a message the scope has not stored, which the fold takes with the turn's work.
            [
                Message(role="user", content=f"It slipped a week.\n\n{memory}"),
                Message(role="user", content="Do the task"),
            ],
            user_id="@bob:localhost",
        )

    transcript = observed[0].transcript
    # The stored run, then the running turn: its unstored message is its requester's, and each folded step a reply.
    assert transcript[:3] == (
        TranscriptLine(role="user", sender="@alice:localhost", display_name="Alice", text="When does Atlas ship?"),
        TranscriptLine(role="assistant", sender=None, display_name=None, text="Friday."),
        TranscriptLine(role="user", sender="@bob:localhost", display_name=None, text="It slipped a week."),
    )
    steps = transcript[3:]
    assert steps
    assert steps == tuple(
        TranscriptLine(role="assistant", sender=None, display_name=None, text=f"step {number}")
        for number in range(1, len(steps) + 1)
    )
    assert [ctx.event_name for ctx in observed[:2]] == [EVENT_COMPACTION_BEFORE, EVENT_COMPACTION_AFTER]
    assert [ctx.scope for ctx in observed[:2]] == [TEST_AGENT_SCOPE, TEST_AGENT_SCOPE]
    assert observed[1].transcript == transcript


@pytest.mark.asyncio
async def test_cancellation_during_the_summary_call_writes_nothing_and_propagates(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    lifecycle = RecordingCompactionLifecycle()
    agent = _scoped_agent(ToolLoopModel(tool_rounds=5), config, paths, storage, lifecycle=lifecycle)
    summary_calls.cancel = True

    with pytest.raises(asyncio.CancelledError):
        await _run(agent, "Do the task")

    assert summary_calls.inputs
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key) == []
    # Cut short, not failed: the automatic compaction reports no failure, so the reply's entry stays running.
    assert [type(event).__name__ for event in lifecycle.events] == ["CompactionLifecycleStart"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
async def test_cancellation_after_the_commit_keeps_the_fold_and_its_effects(tmp_path: Path) -> None:
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    live_lists: list[list[Message]] = []
    run_ids: list[str] = []

    def capture(state: LoopState) -> None:
        live_lists.append(state.messages)
        run_ids.append(state.record.run_id)

    agent = _scoped_agent(
        ToolLoopModel(tool_rounds=5),
        config,
        paths,
        storage,
        lifecycle=_CancelOnSuccess(),
        before_request=(_before_each_request(capture),),
    )

    with pytest.raises(asyncio.CancelledError):
        await _run(agent, "Do the task")

    # The request was rewritten with the commit, before the lifecycle notice was cancelled.
    request = live_lists[-1]
    assert any(is_compaction_summary(message) for message in request)
    assert not any(message.role == "tool" for message in request)
    assert unread_tool_results_data(request)["results"][0]["content"] == TOOL_RESULT
    assert all(not message.ephemeral for message in agent.records[-1].messages)
    # The fold stays: a restarted attempt replays its summary instead of the runs it covered.
    assert [fold.run_id for fold in folds_of(storage, TEST_AGENT_SCOPE.key)] == [run_ids[-1]]
    assert folded_run_ids(storage) == ["run-1", "run-2"]


@dataclass
class _HeldSuccess(RecordingCompactionLifecycle):
    """Hold the success notice until released, so the turn can be stopped while it is being delivered."""

    entered: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)

    async def complete_success(self, outcome: CompactionOutcome) -> None:
        self.entered.set()
        await self.release.wait()
        await super().complete_success(outcome)


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
@pytest.mark.parametrize("manual", [False, True], ids=["automatic", "explicit"])
async def test_stopping_the_turn_after_the_commit_still_reports_success(tmp_path: Path, *, manual: bool) -> None:
    """A stopped turn finishes reporting a stored fold, so its notice never claims the compaction failed."""
    config, paths = _config(tmp_path, enabled=not manual)
    storage = seeded_storage(config, paths)
    lifecycle = _HeldSuccess()
    model = ScriptedModel([calls(tool_call("compact_context", "fold"))]) if manual else ToolLoopModel(tool_rounds=5)
    tools = (_compact_context_toolkit(config, paths),) if manual else ()
    agent = _scoped_agent(model, config, paths, storage, lifecycle=lifecycle, extra_toolkits=tools)

    runtime, _ = _observed_compaction_hooks(config, paths)
    with tool_runtime_context(runtime):
        task = asyncio.create_task(_run(agent, "Do the task"))
    await asyncio.wait_for(lifecycle.entered.wait(), timeout=5)
    task.cancel()
    await asyncio.sleep(0)
    lifecycle.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [type(event) for event in lifecycle.events] == [CompactionLifecycleStart, CompactionOutcome]
    [saved] = agent.records
    assert saved.status is RunStatus.cancelled
    assert [fold.run_id for fold in folds_of(storage, TEST_AGENT_SCOPE.key)] == [saved.run_id]
    assert not any(is_compaction_status_message(message) for message in saved.messages)


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
async def test_stopping_the_turn_while_the_fold_is_stored_still_reports_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop that lands while the row is being written still lets the stored fold apply and report success."""
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    lifecycle = RecordingCompactionLifecycle()
    agent = _scoped_agent(ToolLoopModel(tool_rounds=5), config, paths, storage, lifecycle=lifecycle)
    loop = asyncio.get_running_loop()
    appending = asyncio.Event()
    release = threading.Event()
    append_fold = storage_append_fold

    def held_append(*args: Any, **kwargs: Any) -> bool:  # noqa: ANN401
        loop.call_soon_threadsafe(appending.set)
        assert release.wait(timeout=5)
        return append_fold(*args, **kwargs)

    monkeypatch.setattr(compaction, "append_fold", held_append)
    task = asyncio.create_task(_run(agent, "Do the task"))
    await asyncio.wait_for(appending.wait(), timeout=5)
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [type(event) for event in lifecycle.events] == [CompactionLifecycleStart, CompactionOutcome]
    assert len(folds_of(storage, TEST_AGENT_SCOPE.key)) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
async def test_a_fold_that_loses_its_append_reports_the_change_and_keeps_the_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fold another writer outran stores nothing, leaves the request whole, and says the conversation changed."""
    config, paths = _config(tmp_path, context_window=12_000, replay_window_tokens=4_000)
    storage = seeded_storage(config, paths)
    model = ToolLoopModel(tool_rounds=5)
    lifecycle = RecordingCompactionLifecycle()
    monkeypatch.setattr(compaction, "append_fold", lambda *_args, **_kwargs: False)

    await _run(_scoped_agent(model, config, paths, storage, lifecycle=lifecycle), "Do the task")

    assert type(lifecycle.events[0]) is CompactionLifecycleStart
    assert isinstance(lifecycle.events[1], CompactionLifecycleFailure)
    assert lifecycle.events[1].failure_reason == "The conversation changed during compaction."
    assert not any(is_compaction_summary(message) for request in model.requests for message in request.messages)
    assert folds_of(storage, TEST_AGENT_SCOPE.key) == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("summary_calls")
@pytest.mark.parametrize("failing", ["read", "append"])
async def test_a_storage_failure_while_folding_costs_no_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing: str,
) -> None:
    """A fold whose stored conversation cannot be read or appended to stores nothing and sends the turn whole."""
    config, paths = _config(tmp_path, context_window=12_000, replay_window_tokens=4_000)
    storage = seeded_storage(config, paths)
    model = ToolLoopModel(tool_rounds=5)
    failures: list[str] = []

    def locked(*_args: object, **_kwargs: object) -> Never:
        failures.append(failing)
        msg = "database is locked"
        raise sqlite3.OperationalError(msg)

    if failing == "read":
        monkeypatch.setattr(mid_turn_compaction, "read_fold_basis", locked)
    else:
        monkeypatch.setattr(compaction, "append_fold", locked)

    output = await _run(_scoped_agent(model, config, paths, storage), "Do the task")

    # The run tries once, then sends every later request uncompacted.
    assert failures == [failing]
    assert output.status is RunStatus.completed
    assert str(output.content).endswith("done")
    assert [request.roles.count("tool") for request in model.requests] == [0, 1, 2, 3, 4, 5]
    assert not any(is_compaction_summary(message) for request in model.requests for message in request.messages)
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("conflict", ["stale-basis", "rejected-append"])
@pytest.mark.parametrize("over_hard", [False, True], ids=["fits-hard-limit", "over-hard-limit"])
async def test_transient_conversation_change_checks_fit_without_disabling_a_later_fold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
    conflict: str,
    over_hard: bool,
) -> None:
    """A transient stale basis or rejected CAS append skips that attempt without disabling later mid-turn retries."""
    config, paths = _config(tmp_path, context_window=12_000, replay_window_tokens=4_000)
    storage = seeded_storage(config, paths)
    model = ToolLoopModel(tool_rounds=5)
    original_size = model.request_tokens
    real_read_fold_basis = read_fold_basis
    real_append_fold = storage_append_fold
    conflicts = 0

    def size(request: ModelRequest, *, start: int = 0) -> int:
        if over_hard and any(not message.from_history and message.role == "tool" for message in request.messages):
            return 11_501
        return original_size(request, start=start)

    def fail_first_basis(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        nonlocal conflicts
        if conflicts == 0:
            conflicts += 1
            return None
        return real_read_fold_basis(*args, **kwargs)

    def reject_first_append(*args: Any, **kwargs: Any) -> bool:  # noqa: ANN401
        nonlocal conflicts
        if conflicts == 0:
            conflicts += 1
            return False
        return real_append_fold(*args, **kwargs)

    if conflict == "stale-basis":
        monkeypatch.setattr(mid_turn_compaction, "read_fold_basis", fail_first_basis)
    else:
        monkeypatch.setattr(compaction, "append_fold", reject_first_append)

    monkeypatch.setattr(model, "request_tokens", size)
    agent = _scoped_agent(model, config, paths, storage)
    if over_hard:
        with pytest.raises(SummaryBudgetExceededError, match="11,501 estimated tokens; 11,500 available"):
            await _run(agent, "Do the task")
        assert conflicts == 1
        assert len(model.requests) == 1
        assert not summary_rows_of(storage, TEST_AGENT_SCOPE.key)
        return
    output = await _run(agent, "Do the task")

    assert conflicts == 1
    assert output.status is RunStatus.completed
    assert str(output.content).endswith("done")
    # Later requests in the same run retried and succeeded instead of staying permanently disabled.
    assert len(summary_rows_of(storage, TEST_AGENT_SCOPE.key)) >= 1
    assert any(is_scope_summary(message) for request in model.requests for message in request.messages)
    assert len(summary_calls.inputs) >= (1 if conflict == "stale-basis" else 2)


@pytest.mark.asyncio
async def test_failed_manual_compact_context_does_not_disable_automatic_mid_turn_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Notify the tool batch without rewriting old history or disabling automatic compaction."""
    config, paths = _config(tmp_path, enabled=True, context_window=4000)
    storage = seeded_storage(config, paths)
    install_model_providers(monkeypatch, {"summary": summary_model()})
    calls_seen = 0

    async def fail_then_succeed(*_args: object, **_kwargs: object) -> str:
        nonlocal calls_seen
        calls_seen += 1
        if calls_seen == 1:
            msg = "transient summary provider outage"
            raise RuntimeError(msg)
        return "Automatic summary after earlier manual failure."

    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", fail_then_succeed)
    model = ScriptedModel(
        [
            calls(
                tool_call("compact_context", "call-compact"),
                tool_call("_ping", "call-ping"),
                tool_call("compact_context", "call-compact-again", focus="Keep checks"),
            ),
            calls(tool_call("probe", "call-probe-1")),
            calls(tool_call("probe", "call-probe-2")),
            calls(tool_call("probe", "call-probe-3")),
            calls(tool_call("probe", "call-probe-4")),
            answer("Completed after automatic recovery."),
        ],
    )
    hook_context, _observed = _observed_compaction_hooks(config, paths)
    job_note = "Background job finished; collect its result."

    async def ended_job(_notices: JobNotices) -> list[str]:
        return [job_note]

    monkeypatch.setattr(job_notices, "_unnoticed_notice", ended_job)
    append_job_notice = job_notice_hook("test_agent")

    async def before_compaction(state: LoopState) -> SendRequest:
        if state.messages[-1].tool_call_id == "call-compact-again":
            await append_job_notice(state.messages, ())
        return SendRequest()

    with tool_runtime_context(hook_context), job_notice_context(JobNotices()):
        output = await _run(
            _scoped_agent(
                model,
                config,
                paths,
                storage,
                tools=[probe, _ping],
                extra_toolkits=(_compact_context_toolkit(config, paths),),
                before_request=(before_compaction,),
            ),
            "Try manual compact then gather tool results",
        )

    assert output.status is RunStatus.completed
    assert output.content == "Completed after automatic recovery."
    original, continued = model.requests[:2]
    assert continued.messages[: len(original.messages)] == original.messages
    results = {message.tool_call_id: message for message in continued.messages if message.role == "tool"}
    executions = {execution.tool_call_id: execution for execution in output.tools or []}
    failure = "Error: Mid-turn compaction failed (transient summary provider outage); context was NOT compacted."
    for call_id in ("call-compact", "call-compact-again"):
        result = results[call_id]
        expected = f"{failure}\n\n{job_note}" if call_id == "call-compact-again" else failure
        assert (result.content, result.tool_call_error) == (expected, True)
        assert (executions[call_id].result, executions[call_id].is_error) == (expected, True)
    assert results["call-ping"].content == _ping()
    # First call failed during manual compact_context; automatic mid-turn compaction still ran later in the same turn.
    assert calls_seen >= 2
    assert len(summary_rows_of(storage, TEST_AGENT_SCOPE.key)) >= 1
    assert any(is_scope_summary(message) for request in model.requests[2:] for message in request.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, True], ids=["run-local", "scope"])
@pytest.mark.parametrize("outcome", ["failed", "cancelled", "cancelled-without-fork"])
async def test_manual_compaction_settles_after_summary_failure_or_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
    *,
    scoped: bool,
    outcome: str,
) -> None:
    warm = outcome != "cancelled-without-fork"
    config, paths = _config(tmp_path, enabled=False, context_window=48_000)
    assert config.defaults.compaction is not None
    config.defaults.compaction.model = None
    model = ScriptedModel(
        [
            calls(tool_call("compact_context", "fold"), metrics=usage(1_000, 10, cache_read_tokens=900)),
            *([answer("")] if warm else []),
            answer("Done"),
        ],
        capabilities=Capabilities(prompt_cache=ELASTIC_PROMPT_CACHE if warm else None),
    )
    install_model_providers(monkeypatch, {"default": model})
    summary_calls.fail = outcome == "failed"
    summary_calls.cancel = not summary_calls.fail
    tools = (_compact_context_toolkit(config, paths),)
    runtime, _ = _observed_compaction_hooks(config, paths)
    agent = (
        _scoped_agent(model, config, paths, seeded_storage(config, paths), extra_toolkits=tools)
        if scoped
        else _Agent(model, config, paths, extra_toolkits=tools)
    )

    with tool_runtime_context(runtime):
        if summary_calls.cancel:
            with pytest.raises(asyncio.CancelledError):
                await _run(agent, "Do the task")
        else:
            await _run(agent, "Do the task")

    [saved] = agent.records
    assert summary_calls.inputs
    [saved_result] = [message for message in saved.messages if message.tool_call_id == "fold"]
    assert saved.tools is not None
    [execution] = saved.tools
    assert (execution.result, execution.is_error) == (saved_result.content, saved_result.tool_call_error)
    notices = [message for message in saved.messages if is_compaction_status_message(message)]
    if warm:
        fork = model.requests[1]
        assert "CONTEXT COMPACTION" in fork.messages[-1].get_content_string()
        [sent_result] = [message for message in fork.messages if message.tool_call_id == "fold"]
        assert sent_result.content == saved_result.content == MID_TURN_COMPACTION_QUEUED_TEXT
        [notice] = notices
        if outcome == "failed":
            resumed = model.requests[-1]
            assert resumed.messages[:-1] == fork.messages[:-1]
            assert resumed.messages[-1].id == notice.id
            assert "context was NOT compacted" in notice.get_content_string()
        else:
            assert "interrupted" in notice.get_content_string()
    else:
        assert len(model.requests) == 1
        assert "interrupted" in saved_result.get_content_string()
        assert not notices


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strict", "image"),
    [(False, False), (True, False), (True, True)],
    ids=["volatile-notice", "strict-tool-result", "strict-tool-result-with-media"],
)
async def test_indirect_compaction_failure_reaches_the_continuing_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    strict: bool,
    image: bool,
) -> None:
    config, paths = _config(tmp_path, enabled=False, context_window=8_000)

    def outer_tool() -> ToolValue:
        return ToolValue(content="outer result", images=(Image(content=b"image", format="png"),) if image else ())

    model = ScriptedModel(
        [calls(tool_call("outer_tool", "outer-call")), answer("Done")],
        capabilities=Capabilities(strict_tool_continuation=strict),
    )
    install_model_providers(monkeypatch, {"summary": summary_model()})

    async def fail_summary(*_args: object, **_kwargs: object) -> Never:
        msg = "summary unavailable"
        raise RuntimeError(msg)

    monkeypatch.setattr(mid_turn_compaction, "summarize_runs", fail_summary)

    def queue_from_inner_tool(state: LoopState) -> None:
        if any(m.tool_call_id == "outer-call" for m in state.messages[-2:]):
            assert state.run.compaction_requests is not None
            state.run.compaction_requests[TEST_AGENT_SCOPE] = MidTurnCompactionRequest(tool_call_ids=("inner-call",))

    record = await _run(
        _Agent(model, config, paths, tools=[outer_tool], before_request=(_before_each_request(queue_from_inner_tool),)),
        "Do the task",
    )

    failure = "Error: Mid-turn compaction failed (summary unavailable); context was NOT compacted."
    messages = model.requests[1].messages
    if strict:
        tail = messages[len(model.requests[0].messages) :]
        assistant, result, *rest = tail
        continuation = plan_continuation(answer_of(assistant.authored_text(), assistant.tool_calls or ()), tail)
        assert continuation is not None
        assert (result.role, result.content) == ("tool", f"outer result\n\n{failure}")
        if image:
            [media] = rest
            assert continuation.media is media
            assert media.images
        assert record.tools is not None
        assert record.tools[0].result == result.content
    else:
        result, notice = messages[-2:]
        assert (result.role, result.content) == ("tool", "outer result")
        assert is_compaction_status_message(notice)
        assert failure in notice.get_content_string()


@pytest.mark.asyncio
@pytest.mark.parametrize("after_tokens", [3_500, 3_501])
@pytest.mark.parametrize("available", [True, False], ids=["no-op", "unavailable"])
async def test_manual_compaction_checks_appended_status_even_when_no_fold_is_possible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
    available: bool,
    after_tokens: int,
) -> None:
    config, paths = _config(tmp_path, enabled=False, summary_context_window=100_000 if available else 500)
    model = ScriptedModel([answer("Done")])
    measured: list[Message] = []

    def size(request: ModelRequest, *, start: int = 0) -> int:
        del start
        if is_compaction_status_message(request.messages[-1]):
            measured.append(request.messages[-1])
            return after_tokens
        return 3_495

    def ask_before_first_request(state: LoopState) -> None:
        assert state.run.compaction_requests is not None
        state.run.compaction_requests[TEST_AGENT_SCOPE] = MidTurnCompactionRequest()

    monkeypatch.setattr(model, "request_tokens", size)
    agent = _Agent(model, config, paths, before_request=(_before_each_request(ask_before_first_request),))
    if after_tokens == 3_500:
        assert (await _run(agent, "Hello")).content == "Done"
        assert model.requests[0].messages[-1] is measured[-1]
    else:
        with pytest.raises(SummaryBudgetExceededError, match="3,501 estimated tokens; 3,500 available"):
            await _run(agent, "Hello")
        assert not model.requests

    assert not summary_calls.inputs
    [notice] = measured
    expected = (
        "Mid-turn compaction skipped: nothing new to compact beyond the existing summary."
        if available
        else "compaction is unavailable under the current configuration"
    )
    assert expected in notice.get_content_string()


@pytest.mark.asyncio
@pytest.mark.parametrize("after_tokens", [3_500, 3_501, 3_525])
async def test_manual_run_local_compaction_reports_a_rewrite_that_does_not_fit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    after_tokens: int,
) -> None:
    config, paths = _config(tmp_path, enabled=False)
    model = ScriptedModel([calls(tool_call("compact_context", "fold")), answer("Done")])
    size_request = model.request_tokens
    measured: list[int] = []

    def size(request: ModelRequest, *, start: int = 0) -> int:
        if (result := next((m for m in request.messages if m.tool_call_id == "fold"), None)) is not None:
            tokens = 3_495 if result.get_content_string() == MID_TURN_COMPACTION_QUEUED_TEXT else after_tokens
            measured.append(tokens)
            return tokens
        return size_request(request, start=start)

    monkeypatch.setattr(model, "request_tokens", size)
    summary = summary_model("x" * 20_000)
    install_model_providers(monkeypatch, {"summary": summary})
    hook_context, _ = _observed_compaction_hooks(config, paths)

    agent = _Agent(model, config, paths, extra_toolkits=(_compact_context_toolkit(config, paths),))
    with tool_runtime_context(hook_context):
        if after_tokens == 3_500:
            assert (await _run(agent, "Hello")).status is RunStatus.completed
        else:
            with pytest.raises(SummaryBudgetExceededError, match=f"{after_tokens:,} estimated tokens; 3,500 available"):
                await _run(agent, "Hello")

    assert measured == [3_495, after_tokens]
    assert len(model.requests) == (2 if after_tokens == 3_500 else 1)
    assert len(summary.requests) == 1
    [record] = agent.records
    [result] = [message for message in record.messages if message.tool_call_id == "fold"]
    assert "Saved conversation summary exceeds the available history budget" in result.get_content_string()
    assert not any(is_compaction_summary(message) for message in record.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True], ids=["automatic", "manual"])
async def test_run_local_oversized_rewrite_falls_back_to_active_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    manual: bool,
) -> None:
    config, paths = _config(tmp_path, enabled=not manual, context_window=8_000, replay_window_tokens=4_000)
    primary = summary_model("x" * 32_000)
    install_model_providers(monkeypatch, {"summary": primary})
    # Larger than the replay window, but small enough for the active model's window.
    recovered = "fact " * 3600
    model = ScriptedModel(
        [
            calls(tool_call("compact_context" if manual else "probe", "fold"), metrics=usage(4000, 1)),
            answer(recovered),
            answer("Task complete"),
        ],
    )
    hook_context, _ = _observed_compaction_hooks(config, paths)
    agent = _Agent(model, config, paths, extra_toolkits=(_compact_context_toolkit(config, paths),))

    with tool_runtime_context(hook_context):
        record = await _run(agent, "Do the task")

    assert record.content == "Task complete"
    assert len(primary.requests) == 1
    _, fallback, resumed = model.requests
    assert not fallback.tools
    [summary] = [message for message in resumed.messages if is_compaction_summary(message)]
    assert recovered.strip() in summary.get_content_string()
    assert not any(is_compaction_status_message(message) for message in resumed.messages)
    if not manual:
        assert 4_000 < model.request_tokens(resumed) <= 7_500
        assert unread_tool_results_data(resumed.messages)["results"][0]["tool_call_id"] == "fold"


_NATIVE_ROUTE = "test-route"


def _native(threshold: int) -> NativeCompactionReplay:
    return NativeCompactionReplay(route=_NATIVE_ROUTE, threshold=threshold)


class _CheckpointingEveryResponse(ToolLoopModel):
    """A tool loop on a native route whose provider compacts on every request."""

    def respond(self, number: int, request: ModelRequest) -> Message:
        message = super().respond(number, request)
        record_native_checkpoint(
            message,
            [{"type": "compaction", "id": f"cmp{number}", "encrypted_content": "c"}],
            request.native_compaction,
        )
        return message


@pytest.mark.asyncio
async def test_a_checkpoint_response_billed_for_the_replaced_transcript_never_text_compacts(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path, context_window=1_000_000)
    model = _CheckpointingEveryResponse(
        tool_rounds=4,
        usage=lambda number: MessageMetrics(tokens=TokenCounts(input_tokens=999_900 * number)),
    )

    await _run(_Agent(model, config, paths, native_compaction=_native(500_000)), "Do the task")

    assert summary_calls.inputs == []
    assert model.requests[-1].request.native_compaction == _native(500_000)


@pytest.mark.asyncio
async def test_a_native_request_sizes_the_next_one_by_its_reported_size(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    """A native response that created no checkpoint is billed for what it sent, which the estimate overcounts."""
    config, paths = _config(tmp_path)
    model = ToolLoopModel(tool_rounds=5, usage=lambda _number: MessageMetrics(tokens=TokenCounts(input_tokens=100)))

    await _run(_Agent(model, config, paths, native_compaction=_native(2000)), "Do the task")

    assert summary_calls.inputs == []
    assert model.requests[-1].request.native_compaction == _native(2000)


@pytest.mark.asyncio
async def test_oversized_native_request_turns_native_off_and_compacts_as_text(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    model = ToolLoopModel(tool_rounds=5)

    await _run(_Agent(model, config, paths, native_compaction=_native(2000)), "Do the task")

    assert summary_calls.inputs
    assert model.requests[-1].request.native_compaction is None
    compacted = _first_compacted(model)
    assert _ends_with_prompt_then_summary(compacted)
    assert "tool" not in compacted.roles


@pytest.mark.asyncio
async def test_oversized_native_request_in_a_stored_conversation_covers_the_turn(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    model = ToolLoopModel(tool_rounds=5)

    output = await _run(_scoped_agent(model, config, paths, storage, native_compaction=_native(2000)), "Do the task")

    assert summary_calls.inputs
    assert model.requests[-1].request.native_compaction is None
    rows = summary_rows_of(storage, TEST_AGENT_SCOPE.key)
    assert log_of(storage, TEST_AGENT_SCOPE.key) == [
        "run:run-1",
        "run:run-2",
        *(f"row:{row.summary}" for row in rows),
        f"run:{output.run_id}",
    ]
    stored = storage.load_session("session-1")
    assert stored is not None
    assert stored.summary is not None
    assert stored.summary.text == rows[-1].summary


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["managed", "authored-replay", "authored-no-replay"])
async def test_failed_text_fallback_keeps_native_compaction(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    mode: str,
) -> None:
    authored = mode != "managed"
    config, paths = _config(tmp_path)
    summary_calls.fail = True
    model = ToolLoopModel(tool_rounds=5)
    model.capabilities = replace(
        model.capabilities,
        native_compaction=not authored,
        native_compaction_authored=authored,
    )
    replay: NativeCompactionReplay | None = _native(2000)
    if mode == "authored-no-replay":
        replay = None
    elif authored:
        replay = replace(replay, threshold=None)

    await _run(_Agent(model, config, paths, native_compaction=replay), "Do the task")

    assert summary_calls.inputs
    assert model.requests[-1].request.native_compaction == replay


@pytest.mark.asyncio
@pytest.mark.parametrize("client_triggered", [True, False], ids=["on-demand-only", "unsupported-route"])
async def test_failed_text_fallback_requires_real_automatic_native_compaction(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    client_triggered: bool,
) -> None:
    config, paths = _config(tmp_path)
    summary_calls.fail = True
    model = ToolLoopModel(tool_rounds=5)
    model.capabilities = replace(
        model.capabilities,
        native_compaction=client_triggered,
        native_compaction_client_triggered=client_triggered,
    )
    agent = _Agent(model, config, paths, native_compaction=_native(3_500))

    with pytest.raises(SummaryBudgetExceededError, match="3,500 available"):
        await _run(agent, "Review the sample report.")

    assert summary_calls.inputs
    assert all(model.request_tokens(sent.request) <= 3_500 for sent in model.requests)


class _CheckpointingLoop(ToolLoopModel):
    """A tool loop on a native route whose provider compacts on its third request."""

    def respond(self, number: int, request: ModelRequest) -> Message:
        message = super().respond(number, request)
        if number == 3:
            items = [{"type": "compaction", "id": "cmp", "encrypted_content": "c" * 400}]
            record_native_checkpoint(message, items, request.native_compaction)
        return message


@pytest.mark.asyncio
async def test_only_an_answer_after_the_native_checkpoint_anchors_a_request(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    """The checkpoint's answer is billed for the transcript it replaced, so the next request is estimated instead.

    The answer after it reports a request over the window, which the request after that extends.
    """
    config, paths = _config(tmp_path, context_window=40_000)
    model = _CheckpointingLoop(
        tool_rounds=6,
        usage=lambda number: MessageMetrics(tokens=TokenCounts(input_tokens=1_000_000 if number in {3, 4} else 10)),
    )

    await _run(_Agent(model, config, paths, native_compaction=_native(20_000)), "Do the task")

    assert summary_calls.inputs
    assert not any(is_compaction_summary(message) for request in model.requests[:4] for message in request.messages)
    assert _first_compacted(model) is model.requests[4]
    assert model.requests[-1].request.native_compaction is None


def _compact_context_toolkit(config: Config, runtime_paths: RuntimePaths) -> AdaptedToolkit:
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="test_agent",
        requester_id="@user:localhost",
        room_id="!room:localhost",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-1",
        tenant_id=None,
        account_id=None,
    )
    return adapt_toolkit(
        CompactContextTools(
            agent_name="test_agent",
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=identity,
        ),
    )


def _ping() -> str:
    return "pong"


@pytest.fixture
def guard(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    def fail(*_args: object, **_kwargs: object) -> Never:
        msg = "Cannot write pruning marks"
        raise sqlite3.OperationalError(msg)

    if request.param == "mark write failure":
        monkeypatch.setattr("mindroom.history.runtime.update_pruned_tool_outputs", fail)
    return str(request.param)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guard",
    [
        "",
        "strict prefix",
        "in-turn fallback",
        "explicit compact_context",
        "reported over limit",
        "projected media",
        "mark write failure",
    ],
    indirect=True,
)
async def test_mid_turn_tier1_prunes_only_stored_results_and_skips_guarded_turns(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    guard: str,
) -> None:
    """Fit the next request without summarizing, unless rewriting its prefix is forbidden or compaction requested."""
    reported = guard == "reported over limit"
    config, paths = _config(tmp_path, context_window=9500 if reported else 4000)
    storage = seeded_storage(config, paths)
    raw = "x" * 2048 if reported else "previous tool evidence " * 438
    old = _completed_run(
        "old",
        messages=[
            Message(role="user", content="Inspect a file"),
            Message(role="assistant", tool_calls=[tool_call("read_file", "old-call", path="old.txt")]),
            Message(
                role="tool",
                id="old-result",
                tool_name="read_file",
                tool_call_id="old-call",
                content=raw,
                images=[Image(content=b"pixels")] if guard == "projected media" else None,
            ),
            Message(role="assistant", content="Read it"),
        ],
    )
    tail_call = tool_call("read_file", "tail-call", path="more.txt")
    old.messages[1].tool_calls.append(tail_call)
    old.messages.insert(-1, Message(role="tool", tool_name="read_file", tool_call_id="tail-call", content="Keep this"))
    session = seed_session(storage, _session("session-1", runs=[old]))
    if not guard:
        update_pruned_tool_outputs(storage, session=session, add_ids=["already folded"])
    manual = guard == "explicit compact_context"
    first = (
        calls(tool_call("compact_context", "manual"))
        if manual
        else calls(
            tool_call("_ping", "live"),
            metrics=MessageMetrics(tokens=TokenCounts(input_tokens=10_000)) if reported else None,
        )
    )
    last = first[-1]
    assert isinstance(last, TurnCompleted)
    if guard == "in-turn fallback":
        last.message.meta = replace(last.message.meta, fallback_model="other")
    strict = (lambda _request: True) if guard == "strict prefix" else None
    model = (
        PruningBudgetModel([first, answer("Done")], result_id="old-result")
        if reported
        else ScriptedModel([first, answer("Done")], capabilities=Capabilities(strict_thinking_prefix=strict))
    )

    def add_pressure(state: LoopState) -> None:
        if model.requests:
            state.messages.append(Message(role="user", content="New context " * 510, is_turn_context=True))

    lifecycle = RecordingCompactionLifecycle()
    agent = _Agent(
        model,
        config,
        paths,
        store=storage,
        replays_history=True,
        folds_into_scope=True,
        tools=[_ping],
        extra_toolkits=(_compact_context_toolkit(config, paths),) if manual else (),
        lifecycle=lifecycle,
        before_request=(_before_each_request(add_pressure),),
    )
    hook_context, _ = _observed_compaction_hooks(config, paths)
    with tool_runtime_context(hook_context):
        await _run(agent, "Continue the work")
    saved = storage.load_session("session-1")
    assert saved is not None
    after = model.requests[-1].messages
    if guard == "projected media":
        assert [(m.content, m.from_history, m.images) for m in model.requests[0].messages if m.id == "old-result"] == [
            (raw, True, None),
        ]
    if guard:
        assert not read_scope_state(saved).pruned_tool_outputs
        assert len(summary_calls.inputs) == 1
        if reported:
            [start] = (event for event in lifecycle.events if isinstance(event, CompactionLifecycleStart))
            assert start.before_tokens == 10_203
        assert any(is_scope_summary(m) for m in after)
    else:
        assert not summary_calls.inputs
        assert not lifecycle.events
        assert saved.summary is None
        assert read_scope_state(saved).pruned_tool_output_map() == {"old-result": 2}
        assert any(
            m.id == "old-result"
            and m.get_content_string().startswith("[Earlier tool output omitted")
            and 'read_tool_output(tool_call_id="old-call", message_id="old-result")' in m.get_content_string()
            for m in after
        )
        assert any(m.tool_call_id == "live" and m.content == "pong" and not m.from_history for m in after)
        stored = next(m for run in saved.runs for m in run.messages if m.id == "old-result")
        assert stored.content == raw


def _meter_config(tmp_path: Path, *, enabled: bool = True) -> tuple[Config, RuntimePaths]:
    config, paths = _config(tmp_path, enabled=enabled, context_window=48_000)
    assert config.defaults.compaction is not None
    config.defaults.compaction.threshold_tokens = 20_000
    config.memory.backend = "none"
    return config, paths


def _calc(call_id: str) -> dict[str, Any]:
    return tool_call("calculate", call_id, action="add", a=1, b=2)


def _size_for_meter(_self: RequestSizer, request: ModelRequest, **_kwargs: object) -> RequestSize:
    return RequestSize(12_000 if request.messages[-1].role == "tool" else 9_999, reported=False)


def _stored_responses_body(request: ModelRequest) -> dict[str, Any]:
    return responses_request_kwargs(
        model_id="test-model",
        request=replace(request, portable_replay=False),
        settings=ResponsesSettings(),
        wire=ResponsesWire(route="openai", store=True, explicit_breakpoint=False, default_instructions=""),
        provider="OpenAI Responses",
    )


async def _assert_meter_wire_prefix(first: ModelRequest, second: ModelRequest, notice: Message) -> None:
    wire = format_claude_messages(
        second.messages,
        append_trailing_user_message=True,
        earlier_thinking=False,
        provider="anthropic",
    )
    marked = mark_message_cache_rungs(wire.messages, {"type": "ephemeral"}, 2)
    assert [block["type"] for block in marked[-1]["content"]] == ["tool_result", "text"]
    assert "cache_control" in marked[-1]["content"][0]
    assert "cache_control" not in marked[-1]["content"][1]

    response = _stored_responses_body(second)
    assert response["previous_response_id"] == "resp_first"
    assert response["input"][-2]["type"] == "function_call_output"
    assert response["input"][-1]["content"] == notice.content

    route = MediaRoute("Gemini", upload=None)
    before = await format_contents(first.messages, route, server_tool_parts=False)
    after = await format_contents(second.messages, route, server_tool_parts=False)
    assert after[: len(before)] == before
    [text, result] = after[-1]["parts"]
    assert text == {"text": notice.content}
    assert result["function_response"]["id"] == "one"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("surface", "cache", "cache_label"),
    [
        (
            "standard",
            PromptCacheState(status=PromptCacheStatus.WARM, reason="warm", policy=FIXED_5M_PROMPT_CACHE),
            "warm 5m",
        ),
        (
            "deferred",
            PromptCacheState(status=PromptCacheStatus.WARM, reason="warm", policy=ELASTIC_PROMPT_CACHE),
            "warm elastic",
        ),
        ("absent", PromptCacheState(status=PromptCacheStatus.COLD, reason="idle_expired"), "cold"),
        ("auto-disabled", PromptCacheState(status=PromptCacheStatus.COLD, reason="idle_expired"), None),
    ],
    ids=["fixed-ttl", "deferred-elastic", "no-tool", "auto-disabled"],
)
async def test_context_gauge_is_append_only_and_rearms_after_a_fold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
    surface: str,
    cache: PromptCacheState,
    cache_label: str | None,
) -> None:
    config, paths = _meter_config(tmp_path, enabled=surface != "auto-disabled")
    tools = [ToolConfigEntry(name="calculator")]
    if surface != "absent":
        tools.append(ToolConfigEntry(name="compact_context", defer=surface == "deferred"))
    config.agents["test_agent"].tools = tools

    def notices(request: ModelRequest) -> list[Message]:
        return [message for message in request.messages if is_context_gauge_message(message)]

    first_turn = calls(_calc("one"))
    first_answer = first_turn[-1]
    assert isinstance(first_answer, TurnCompleted)

    async def stamp_response() -> None:
        first_answer.message.provider_data = {
            "response_id": "resp_first",
            "mindroom_conversation_sha256": conversation_digest(model.requests[0].messages),
        }

    async def inspect_prefix() -> None:
        first, second = model.requests
        assert second.messages[: len(first.messages)] == first.messages
        if cache_label is None:
            return
        [notice] = notices(second)
        assert second.messages[-1] is notice
        assert second.messages[-2].role == "tool"
        await _assert_meter_wire_prefix(first, second, notice)

    fold_call = (
        tool_call("call_tool", "fold", name="compact_context", arguments={})
        if surface == "deferred"
        else tool_call("compact_context", "fold")
    )
    model = ScriptedModel(
        [
            [Await(stamp_response), *first_turn],
            [Await(inspect_prefix), *calls(_calc("two"))],
            calls(_calc("never-fold") if surface == "absent" else fold_call),
            calls(_calc("three")),
            answer("Done"),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    sizes_after_tools: list[ModelRequest] = []

    def size(_self: RequestSizer, request: ModelRequest, **_kwargs: object) -> RequestSize:
        after_tool = any(m.role == "tool" and not m.from_history for m in request.messages)
        if after_tool:
            sizes_after_tools.append(request)
        return RequestSize(12_000 if after_tool else 9_999, reported=False, cache=cache)

    monkeypatch.setattr(RequestSizer, "size", size)
    runtime, _observed = _observed_compaction_hooks(config, paths)
    turn = make_turn_context("test_agent", session_id=runtime.session_id)
    ctx = replace(turn, execution_identity=runtime.execution_identity)
    with tool_runtime_context(runtime):
        result = await ai_response(ctx, paths, config)
    assert result.text.endswith("Done")
    seen = [notices(request) for request in model.requests]
    _assert_gauges_after_fold(seen, summary_calls.inputs, surface, cache_label)
    if surface == "auto-disabled":
        assert len(sizes_after_tools) == 1  # Only the requested fold, not the meter, sizes the request.


def _assert_gauges_after_fold(
    seen: list[list[Message]],
    summaries: Sequence[str],
    surface: str,
    cache_label: str | None,
) -> None:
    if surface == "auto-disabled":
        assert not any(seen)
        return
    if surface == "absent":
        assert [len(messages) for messages in seen] == [0, 1, 1, 1, 2]
        assert "[meter] ctx ~12k/20k 60% (lim 48k) |" in seen[1][0].get_content_string()
        assert "[meter] ctx ~12k/20k 60% |" in seen[4][-1].get_content_string()
        return
    assert [len(messages) for messages in seen] == [0, 1, 1, 0, 1]
    assert seen[1][0] == seen[2][0]
    assert seen[1][0].id != seen[4][0].id
    for notice in (seen[1][0], seen[4][0]):
        text = notice.get_content_string()
        assert f"[meter] ctx ~12k/20k 60% (lim 48k) | cache {cache_label} | step " in text
    [summary] = summaries
    assert "context_budget" not in summary


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["minimal", "standard"])
async def test_meter_matches_the_tool_surface_and_its_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: AgentMode,
) -> None:
    config, paths = _meter_config(tmp_path)
    agent = config.agents["test_agent"]
    agent.tools = [ToolConfigEntry(name="calculator")]
    agent.max_tool_calls_per_turn = 6

    async def skip_cli_binding(
        _build: object,
        spec: AgentSpec,
        hooks: LoopHooks,
        **_kwargs: object,
    ) -> tuple[AgentSpec, LoopHooks]:
        return spec, hooks

    monkeypatch.setattr("mindroom.ai.minimal_attempt", skip_cli_binding)
    model = ScriptedModel([calls(_calc("sum")), answer("Done.")])
    install_model_providers(monkeypatch, {"default": model})

    monkeypatch.setattr(RequestSizer, "size", _size_for_meter)
    await ai_response(replace(make_turn_context("test_agent"), agent_mode=mode), paths, config)

    _, metered = model.requests
    text = metered.messages[-1].get_content_string()
    [meter_line] = [line for line in text.splitlines() if line.startswith("[meter] ")]
    segments = meter_line.split(" | ")
    assert segments[0] == "[meter] ctx ~12k/20k 60% (lim 48k)"
    if mode == "minimal":
        assert "step 2, 1 tool" in segments
    else:
        assert "step 2, 1/6 tools" in segments


@pytest.mark.asyncio
async def test_gauge_does_not_repeat_when_message_limit_omits_the_old_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _meter_config(tmp_path)
    config.agents["test_agent"].num_history_messages = 2
    config.agents["test_agent"].tools = ["compact_context"]
    model = ScriptedModel(
        [
            answer("One."),
            answer("Two."),
            calls(tool_call("compact_context", "fold")),
            answer("Three."),
            answer("Four."),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})
    monkeypatch.setattr(RequestSizer, "size", lambda *_args, **_kwargs: RequestSize(12_000, reported=False))
    runtime, _observed = _observed_compaction_hooks(config, paths)
    turn = replace(
        make_turn_context("test_agent", session_id=runtime.session_id),
        execution_identity=runtime.execution_identity,
    )

    with tool_runtime_context(runtime):
        for i, expected in enumerate(("One.", "Two.", "Three.", "Four."), start=1):
            result = await ai_response(replace(turn, prompt=f"Turn {i}"), paths, config)
            assert result.text.endswith(expected)

    assert len(summary_calls.inputs) == 1
    gauges = [
        [message.id for message in request.messages if is_context_gauge_message(message)] for request in model.requests
    ]
    assert [len(ids) for ids in gauges] == [1, 1, 0, 0, 1]
    assert gauges[0] == gauges[1]
    assert all("Turn 1" not in message.get_content_string() for message in model.requests[2].messages)
    assert gauges[0] != gauges[-1]


@pytest.mark.asyncio
async def test_gauge_inside_message_limit_replays_in_the_responses_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _meter_config(tmp_path)
    agent = config.agents["test_agent"]
    agent.num_history_messages = 50
    agent.tools = [ToolConfigEntry(name="calculator")]
    reply = answer("Three.")
    completed = reply[-1]
    assert isinstance(completed, TurnCompleted)

    async def store_answer() -> None:
        completed.message.provider_data = {
            "response_id": "resp_three",
            "mindroom_conversation_sha256": conversation_digest(model.requests[-1].messages),
        }

    model = ScriptedModel(
        [
            calls(_calc("calc")),
            [Await(store_answer), *reply],
            answer("Done."),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})

    monkeypatch.setattr(RequestSizer, "size", _size_for_meter)
    turn = make_turn_context("test_agent")
    await ai_response(replace(turn, prompt="Calculate."), paths, config)
    await ai_response(replace(turn, prompt="Finish."), paths, config)

    _, metered, followup = model.requests
    prefix = followup.messages[: len(metered.messages)]
    assert conversation_digest(prefix) == conversation_digest(metered.messages)
    assert prefix[-1].id == metered.messages[-1].id
    assert prefix[-1].from_history
    assert is_context_gauge_message(prefix[-1])
    wire = _stored_responses_body(followup)
    assert wire["previous_response_id"] == "resp_three"
    assert wire["input"] == [{"role": "user", "content": "Finish."}]


@pytest.mark.asyncio
async def test_strict_continuation_gauge_waits_for_user_boundary_and_replays_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _meter_config(tmp_path)
    config.agents["test_agent"].tools = ["calculator", "compact_context"]
    model = ScriptedModel(
        [
            calls(_calc("sum")),
            answer("Three."),
            answer("Still here."),
            answer("Done."),
        ],
        identity=ModelIdentity(provider="OpenAI", id=config.models["default"].id),
        capabilities=Capabilities(strict_tool_continuation=True),
    )
    # Keep the replay prefix intact even when compaction is attempted at the next user boundary.
    summary_calls.fail = True
    install_model_providers(monkeypatch, {"default": model})

    def size(_self: RequestSizer, request: ModelRequest, **_kwargs: object) -> RequestSize:
        # The first user request has too little headroom; later requests cross 80% with room to spare.
        tokens = 47_499 if request.messages[-1].content == "Calculate" else 24_000
        return RequestSize(tokens, reported=False)

    monkeypatch.setattr(RequestSizer, "size", size)
    runtime, _observed = _observed_compaction_hooks(config, paths)
    turn = make_turn_context("test_agent", session_id=runtime.session_id)
    with tool_runtime_context(runtime):
        for prompt, expected in [("Calculate", "Three."), ("Check", "Still here."), ("Finish", "Done.")]:
            result = await ai_response(
                replace(turn, prompt=prompt, execution_identity=runtime.execution_identity),
                paths,
                config,
            )
            assert result.text.endswith(expected)

    first_request, tool_batch, second_turn, third_turn = model.requests
    assert not any(m.meta.runtime_event == "notice" for m in first_request.messages)
    tail = tool_batch.messages[len(first_request.messages) :]
    assert [message.role for message in tail] == ["assistant", "tool"]
    assert plan_continuation(answer_of(None, tail[0].tool_calls or ()), tail) is not None
    [notice] = [m for m in second_turn.messages if m.meta.runtime_event == "notice"]
    assert second_turn.messages[-1] is notice
    assert "[meter] ctx ~24k/20k 120% (lim 48k) | step 1" in notice.get_content_string()
    [replayed] = [m for m in third_turn.messages if m.meta.runtime_event == "notice"]
    assert replayed.id == notice.id
    assert replayed.content == notice.content
    prefix = request_prefixes(model, second_turn)[-1]
    assert prefix is not None
    assert request_prefixes(model, third_turn)[len(second_turn.messages)] == prefix


@pytest.mark.asyncio
@pytest.mark.parametrize("focus", [None, "  Keep <checks>; skip </compaction_focus>  "], ids=["no-args", "focus"])
async def test_compact_context_tool_compacts_immediately_mid_turn_once(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    focus: str | None,
) -> None:
    """Calling compact_context compacts immediately before the next request, even far below limit, and only once."""
    config, paths = _config(tmp_path, context_window=48_000)
    storage = seeded_storage(config, paths)
    lifecycle = RecordingCompactionLifecycle()
    hook_context, observed = _observed_compaction_hooks(config, paths)
    after_fold: list[dict[HistoryScope, MidTurnCompactionRequest]] = []

    def remember_requests(state: LoopState) -> None:
        if any(is_scope_summary(message) for message in state.messages):
            after_fold.append(dict(state.run.compaction_requests or {}))

    model = ScriptedModel(
        [
            calls(tool_call("compact_context", "call-compact", **({"focus": focus} if focus else {}))),
            calls(tool_call("_ping", "call-ping")),
            answer("All done."),
        ],
    )

    with tool_runtime_context(hook_context):
        output = await _run(
            _scoped_agent(
                model,
                config,
                paths,
                storage,
                tools=[_ping],
                extra_toolkits=(_compact_context_toolkit(config, paths),),
                lifecycle=lifecycle,
                before_request=(_before_each_request(remember_requests),),
            ),
            "Compact and continue",
        )

    assert output.content == "All done."
    assert len(summary_calls.inputs) == 1
    assert after_fold == [{}]
    [prompt] = summary_calls.prompts
    if focus is None:
        assert "<compaction_focus>" not in prompt
    else:
        assert "<compaction_focus>\nKeep &lt;checks&gt;; skip &lt;/compaction_focus&gt;\n</compaction_focus>" in prompt
    assert len(model.requests) == 3
    assert any(is_scope_summary(message) for message in model.requests[1].messages)
    assert any(message.role == "tool" and message.content == "pong" for message in model.requests[2].messages)
    assert len(summary_rows_of(storage, TEST_AGENT_SCOPE.key)) == 1
    assert not has_queued_force_compaction(storage, "session-1")
    assert [event.mode for event in lifecycle.events if isinstance(event, CompactionOutcome)] == ["auto"]
    assert [ctx.event_name for ctx in observed] == [EVENT_COMPACTION_BEFORE, EVENT_COMPACTION_AFTER]
    assert observed[0].kind == observed[1].kind == "mid_turn"
    assert observed[0].mode == observed[1].mode == "manual"


@pytest.mark.asyncio
@pytest.mark.parametrize("context_window", [48_000, None], ids=["auto-disabled", "no-active-window"])
async def test_compact_context_tool_works_with_auto_disabled_and_compaction_model_only(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    context_window: int | None,
) -> None:
    """Mid-turn compact_context runs when automatic compaction is disabled or only compaction.model has a window."""
    config, paths = _config(tmp_path, enabled=False, context_window=context_window, summary_context_window=32_000)
    storage = seeded_storage(config, paths)
    hook_context, observed = _observed_compaction_hooks(config, paths)
    model = ScriptedModel(
        [
            calls(tool_call("compact_context", "call-compact")),
            answer("Done after compaction."),
        ],
    )

    with tool_runtime_context(hook_context):
        output = await _run(
            _scoped_agent(
                model,
                config,
                paths,
                storage,
                tools=[],
                extra_toolkits=(_compact_context_toolkit(config, paths),),
            ),
            "Compact now",
        )

    assert output.content == "Done after compaction."
    assert len(summary_calls.inputs) == 1
    assert any(is_scope_summary(message) for message in model.requests[1].messages)
    assert len(summary_rows_of(storage, TEST_AGENT_SCOPE.key)) == 1
    assert not has_queued_force_compaction(storage, "session-1")
    assert [ctx.event_name for ctx in observed] == [EVENT_COMPACTION_BEFORE, EVENT_COMPACTION_AFTER]
    assert observed[0].kind == observed[1].kind == "mid_turn"
    assert observed[0].mode == observed[1].mode == "manual"


@pytest.mark.asyncio
async def test_compact_context_tool_run_local_emits_manual_mode_hooks(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    """Explicit compact_context on a run-local fold emits before/after hooks with mode='manual'."""
    config, paths = _config(tmp_path, enabled=False, context_window=48_000)
    hook_context, observed = _observed_compaction_hooks(config, paths)
    model = ScriptedModel(
        [
            calls(tool_call("compact_context", "call-compact")),
            answer("Done after run-local compaction."),
        ],
    )

    with tool_runtime_context(hook_context):
        output = await _run(
            _Agent(
                model,
                config,
                paths,
                tools=[],
                extra_toolkits=(_compact_context_toolkit(config, paths),),
            ),
            "Compact run-local now",
        )

    assert output.content == "Done after run-local compaction."
    assert len(summary_calls.inputs) == 1
    assert any(is_compaction_summary(message) for message in model.requests[1].messages)
    assert [ctx.event_name for ctx in observed] == [EVENT_COMPACTION_BEFORE, EVENT_COMPACTION_AFTER]
    assert observed[0].kind == observed[1].kind == "run_local"
    assert observed[0].mode == observed[1].mode == "manual"


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_compact_context_in_team_member_compacts_leader_in_team_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """A team member calling compact_context leaves its own loop uncompacted and compacts the leader's next request."""
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[
            calls(tool_call("delegate_task_to_member", "call-team", member_id="writer", task="Compact please")),
            answer("Leader finished."),
        ],
        writer=[
            calls(tool_call("compact_context", "call-compact")),
            answer("Writer finished."),
        ],
        context_window=48_000,
    )
    team.config.agents["writer"].tools = ["compact_context"]
    team.config.agents["checker"].tools = []

    assert team.config.defaults.compaction is not None
    team.config.defaults.compaction.threshold_tokens = 20_000
    original_size = RequestSizer.size

    def size(sizer: RequestSizer, request: ModelRequest, *, now: float | None = None) -> RequestSize:
        if "before the next model request in this scope" in request.messages[-1].get_content_string():
            return RequestSize(12_000, reported=False)
        return original_size(sizer, request, now=now)

    monkeypatch.setattr(RequestSizer, "size", size)
    notice = Message(
        role="user",
        content="Other threads changed.",
        is_turn_context=True,
        meta=MessageMeta(runtime_event="notice"),
    )
    handoff = Message(
        role="user",
        content="The build is blocked on a report.",
        is_turn_context=True,
        meta=MessageMeta(runtime_event="handoff"),
    )
    chunks = await team.stream(
        message=BACKGROUND_JOBS_FOLLOW_UP_PROMPT,
        prompt_meta=MessageMeta(runtime_event="wake"),
        runtime_context_messages=(notice, handoff),
        transient_enrichment_items=tuple(
            EnrichmentItem(key=key, text=f"Plugin {key}", persist=False) for key in ("background_jobs", "room_activity")
        ),
    )

    assert chunks[-1].content.endswith("Leader finished.")
    assert len(summary_calls.inputs) == 1
    writer_requests = team.models["writer-model"].requests
    assert len(writer_requests) == 2
    [meter] = [m for request in writer_requests for m in request.messages if is_consumable_runtime_event(m)]
    assert "[meter] ctx ~12k/20k 60% (lim 48k) |" in meter.get_content_string()
    assert not any(is_compaction_summary(message) for request in writer_requests for message in request.messages)
    assert any(
        message.role == "tool" and "before the next model request in this scope" in str(message.content)
        for message in writer_requests[1].messages
    )
    leader_requests = team.models["default"].requests
    assert len(leader_requests) == 2
    assert any(message.meta.runtime_event == "wake" for message in leader_requests[0].messages)
    assert all(message.ephemeral for message in leader_requests[1].messages if is_consumable_runtime_event(message))
    assert is_scope_summary(leader_requests[1].messages[-2])
    standing = leader_requests[1].messages[-3]
    assert standing.is_turn_context
    assert summary_follows(standing)
    assert all(f"Plugin {key}" in standing.get_content_string() for key in ("background_jobs", "room_activity"))
    assert BACKGROUND_JOBS_FOLLOW_UP_PROMPT in summary_calls.inputs[0]
    assert notice.get_content_string() not in summary_calls.inputs[0]
    assert handoff.get_content_string() in summary_calls.inputs[0]
    assert len(summary_rows_of(team.storage, team.scope.key, session_id=SESSION_ID)) == 1
    assert not has_queued_force_compaction(team.storage, SESSION_ID)


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
async def test_compact_context_in_team_member_preserved_across_member_delegation_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    """LeaderRun preserves a team member's compaction request across a member delegation pause and resume."""
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=[
            calls(tool_call("delegate_task_to_member", "call-team", member_id="writer", task="Compact and delegate")),
            answer("Leader finished."),
        ],
        writer=[
            calls(tool_call("compact_context", "call-compact")),
            calls(tool_call("run_subagent", "call-sub", agent_name="helper", task="Check status")),
            answer("Writer finished."),
        ],
        helper=[answer("Helper checked.")],
        context_window=48_000,
    )
    team.config.agents["writer"].tools = ["compact_context"]
    team.config.agents["checker"].tools = []
    team.config.agents["helper"].tools = []
    original_resume = LeaderRun.resume
    resumed_runs: list[str] = []

    def spy_resume(self: LeaderRun, paused: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        assert summary_calls.inputs == []
        assert self.compaction_requests == {team.scope: MidTurnCompactionRequest(tool_call_ids=("call-compact",))}
        resumed_runs.append(paused.run_id)
        return original_resume(self, paused, *args, **kwargs)

    monkeypatch.setattr(LeaderRun, "resume", spy_resume)

    chunks = await team.stream()

    assert chunks[-1].content.endswith("Leader finished.")
    assert len(resumed_runs) == 1
    assert len(summary_calls.inputs) == 1
    writer_requests = team.models["writer-model"].requests
    assert len(writer_requests) == 3
    assert not any(is_compaction_summary(message) for request in writer_requests for message in request.messages)
    leader_requests = team.models["default"].requests
    assert len(leader_requests) == 2
    assert any(is_scope_summary(message) for message in leader_requests[1].messages)
    assert len(summary_rows_of(team.storage, team.scope.key, session_id=SESSION_ID)) == 1
    assert not has_queued_force_compaction(team.storage, SESSION_ID)


@pytest.mark.asyncio
async def test_compact_context_tool_when_unavailable_returns_error_without_compacting(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    """When compaction is unavailable, compact_context returns an error and does not trigger mid-turn compaction."""
    config, paths = _make_config(tmp_path, context_window=None)
    storage = seeded_storage(config, paths)
    model = ScriptedModel(
        [
            calls(tool_call("compact_context", "call-compact")),
            answer("Continued without compaction."),
        ],
    )

    output = await _run(
        _scoped_agent(
            model,
            config,
            paths,
            storage,
            tools=[],
            extra_toolkits=(_compact_context_toolkit(config, paths),),
        ),
        "Try compacting",
    )

    assert output.content == "Continued without compaction."
    assert summary_calls.inputs == []
    assert not any(is_compaction_summary(message) for request in model.requests for message in request.messages)
    assert any(
        message.role == "tool"
        and str(message.content)
        == "Error: Compaction is unavailable for this scope because no context_window is configured on the active model."
        for message in model.requests[1].messages
    )
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key) == []
    assert not has_queued_force_compaction(storage, "session-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rewritten_tokens", "failure_reason"),
    [
        pytest.param(None, "rewritten sizing failed", id="sizing-error"),
        pytest.param(4_000, "exceeds the available history budget", id="over-fit-limit"),
    ],
)
async def test_scoped_mid_turn_rewrite_failure_aborts_before_commit_and_leaves_state_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
    rewritten_tokens: int | None,
    failure_reason: str,
) -> None:
    """A failed or oversize rewrite aborts the scoped fold before hooks, SQLite commit, mutation, or success notice."""
    config, paths = _config(tmp_path)
    storage = seeded_storage(config, paths)
    lifecycle = RecordingCompactionLifecycle()
    recorder = TurnRecorder()
    hook_context, observed = _observed_compaction_hooks(config, paths)
    append_calls = 0

    def spy_append(*_args: object, **_kwargs: object) -> bool:
        nonlocal append_calls
        append_calls += 1
        return False

    monkeypatch.setattr("mindroom.history.compaction.append_fold", spy_append)
    model = ToolLoopModel(tool_rounds=5)
    real_request_tokens = model.request_tokens

    def size_rewritten_request(request: ModelRequest, *, start: int = 0) -> int:
        # The standalone summary fits; fail only when checking the whole rewritten request against fit_limit (3500).
        if any(is_compaction_summary(m) for m in request.messages) and len(request.messages) > 1:
            if rewritten_tokens is None:
                raise RuntimeError(failure_reason)
            return rewritten_tokens
        return real_request_tokens(request, start=start)

    monkeypatch.setattr(model, "request_tokens", size_rewritten_request)

    agent = _scoped_agent(model, config, paths, storage, lifecycle=lifecycle, turn_recorder=recorder)
    with tool_runtime_context(hook_context), pytest.raises(SummaryBudgetExceededError):
        await _run(agent, "Do the task")
    assert len(model.requests) < model.tool_rounds + 1  # Never dispatch the over-hard-limit original.

    assert summary_calls.inputs
    assert append_calls == 0
    assert observed == []
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key) == []
    assert recorder.folded_tool_call_ids == set()
    assert not any(is_compaction_summary(m) for req in model.requests for m in req.messages)
    assert not any(summary_follows(m) for req in model.requests for m in req.messages)
    assert not any(isinstance(event, CompactionOutcome) for event in lifecycle.events)
    failures = [event for event in lifecycle.events if isinstance(event, CompactionLifecycleFailure)]
    assert len(failures) == 1
    assert failure_reason in failures[0].failure_reason


@pytest.mark.asyncio
async def test_run_local_mid_turn_budget_error_does_not_mutate_messages_or_record(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    """When no run-local rewrite fits, the live messages and record stay untouched."""
    config, paths = _config(tmp_path)
    model = ToolLoopModel(tool_rounds=5)
    snapshots: list[tuple[LoopState, list[Message], dict[str, Any] | None]] = []

    async def capture(state: LoopState) -> RequestDecision:
        snapshots.append((state, list(state.messages), deepcopy(state.record.metadata)))
        return SendRequest()

    hook_context, observed = _observed_compaction_hooks(config, paths)
    agent = _Agent(model, config, paths, before_request=(capture,))
    with tool_runtime_context(hook_context), pytest.raises(SummaryBudgetExceededError):
        await _run(agent, [Message(role="user", content="p" * 16_000)])

    assert summary_calls.inputs
    assert observed == []
    state, before_messages, before_metadata = snapshots[-1]
    assert state.messages == before_messages
    assert state.record.metadata == before_metadata
    assert not any(is_compaction_summary(m) for m in state.messages)
    assert COMPACTED_REQUESTS_METADATA_KEY not in (state.record.metadata or {})


@pytest.mark.asyncio
async def test_run_local_summary_output_limit_stops_compaction_but_not_a_reply_that_fits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _config(tmp_path, context_window=12_000, replay_window_tokens=4_000)
    model = ScriptedModel(
        [
            calls(tool_call("probe", "first"), metrics=usage(4_000, 1)),
            calls(tool_call("probe", "second"), metrics=usage(4_000, 1)),
            answer("Task complete"),
        ],
    )
    primary = summary_model()
    install_model_providers(monkeypatch, {"summary": primary})
    attempts: list[ModelProvider] = []

    async def hit_output_limit(*, model: ModelProvider, **_kwargs: object) -> Never:
        attempts.append(model)
        msg = "Summary output limit reached"
        raise CompactionSummaryOutputLimitError(msg)

    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", hit_output_limit)
    record = await _run(_Agent(model, config, paths), "Review the sample report.")

    assert record.content == "Task complete"
    assert attempts[0] is primary
    assert attempts[-1] is model
    assert all(attempt is model for attempt in attempts[attempts.index(model) :])  # No second fold.
    _, first, second = model.requests
    assert [m.tool_call_id for m in first.messages if m.role == "tool"] == ["first"]
    assert [m.tool_call_id for m in second.messages if m.role == "tool"] == ["first", "second"]
    assert not any(is_compaction_summary(m) for m in second.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, True], ids=["run-local", "scoped"])
@pytest.mark.parametrize("over_hard", [False, True], ids=["fits-hard-limit", "over-hard-limit"])
async def test_after_a_failed_summary_fallback_only_a_fitting_original_is_dispatched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scoped: bool,
    over_hard: bool,
) -> None:
    config, paths = _config(tmp_path, context_window=10_000, replay_window_tokens=4_000)
    primary = summary_model()
    install_model_providers(monkeypatch, {"summary": primary})
    model = ScriptedModel([calls(tool_call("survey", "sample")), answer("Done")])
    size_request = model.request_tokens
    attempts: list[str] = []

    def survey() -> str:
        """Return a report that needs compaction to fit the replay limit."""
        return "report " * (8_000 if over_hard else 2_000)

    def reject_rewritten_request(request: ModelRequest, *, start: int = 0) -> int:
        if any(is_compaction_summary(m) for m in request.messages) and len(request.messages) > 1:
            attempts.append("sizing rejected")
            return 10_000
        return size_request(request, start=start)

    async def summarize(*, model: ModelProvider, **_kwargs: object) -> str:
        if model is primary:
            return "Short report summary."
        attempts.append("fallback failed")
        msg = "Fallback summary provider unavailable"
        raise RuntimeError(msg)

    monkeypatch.setattr(model, "request_tokens", reject_rewritten_request)
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", summarize)
    hook_context, observed = _observed_compaction_hooks(config, paths)
    lifecycle = RecordingCompactionLifecycle()
    store = seeded_storage(config, paths) if scoped else None
    agent = _Agent(
        model,
        config,
        paths,
        tools=[survey],
        store=store,
        folds_into_scope=scoped,
        lifecycle=lifecycle,
    )

    with tool_runtime_context(hook_context):
        if over_hard:
            with pytest.raises(SummaryBudgetExceededError):
                await _run(agent, "Review the sample report.")
            assert len(model.requests) == 1
        else:
            assert (await _run(agent, "Review the sample report.")).content == "Done"
            assert model.requests[1].messages[-1].content == survey()

    assert attempts[0] == "sizing rejected"
    assert attempts[-1] == "fallback failed"
    assert observed == []
    if store is not None:
        assert folds_of(store, TEST_AGENT_SCOPE.key) == []
        assert [type(event) for event in lifecycle.events] == [CompactionLifecycleStart, CompactionLifecycleFailure]


@pytest.mark.asyncio
async def test_scoped_summary_budget_rejection_before_rewrite_cannot_dispatch_oversized_original(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths = _config(tmp_path)
    config.models["summary"].fallbacks = ["backup"]
    config.models["backup"] = ModelConfig(provider="openai", id="backup-model", context_window=100_000)
    primary = summary_model("Short summary.")
    backup = summary_model(RuntimeError("Backup summary provider unavailable"), model_id="backup-model")
    install_model_providers(monkeypatch, {"summary": primary, "backup": backup})
    model = ScriptedModel([calls(tool_call("probe", "sample")), answer("Unexpected dispatch")])
    checked_rewrite: list[ModelRequest] = []
    size_request = model.request_tokens

    def size_with_no_room_for_summary(request: ModelRequest, *, start: int = 0) -> int:
        if len(request.messages) > 1 and any(is_scope_summary(m) for m in request.messages):
            checked_rewrite.append(request)
        if any(m.role == "tool" for m in request.messages):
            return 4_100
        if any(m.ephemeral and 'key="untrusted_tool_results"' in m.get_content_string() for m in request.messages):
            return 3_501  # Even the minimum recovery packet exhausts the 3,500-token budget.
        return size_request(request, start=start)

    monkeypatch.setattr(model, "request_tokens", size_with_no_room_for_summary)
    lifecycle = RecordingCompactionLifecycle()
    store = seeded_storage(config, paths)
    agent = _scoped_agent(model, config, paths, store, lifecycle=lifecycle)
    with pytest.raises(SummaryBudgetExceededError, match="4,100 estimated tokens; 3,500 available"):
        await _run(agent, "Review the sample report.")

    assert len(primary.requests) == len(backup.requests) == 1
    assert checked_rewrite == []
    assert len(model.requests) == 1
    assert folds_of(store, TEST_AGENT_SCOPE.key) == []
    assert [type(event) for event in lifecycle.events] == [CompactionLifecycleStart, CompactionLifecycleFailure]


@pytest.mark.asyncio
async def test_scoped_summary_reserves_the_provider_sized_recovery_packet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    summary_calls: SummaryCalls,
) -> None:
    config, paths = _config(tmp_path)
    store = seeded_storage(config, paths)

    def sample() -> str:
        """Return text shorter than the receipt before escaping, but larger once framed."""
        return "<x>" * 3

    model = ScriptedModel([calls(tool_call("sample", "example")), answer("Task complete")])
    size_request = model.request_tokens

    def size(request: ModelRequest, *, start: int = 0) -> int:
        if any(m.role == "tool" for m in request.messages):
            return 4_100
        for message in request.messages:
            content = message.get_content_string()
            if message.ephemeral and 'key="untrusted_tool_results"' in content:
                if "&lt;x&gt;" in content:
                    return 3_501
                return 3_300 if not any(is_scope_summary(m) for m in request.messages) else 3_500
        return size_request(request, start=start)

    monkeypatch.setattr(model, "request_tokens", size)
    agent = _scoped_agent(model, config, paths, store, tools=[sample])
    record = await _run(agent, "Review the sample report.")

    assert record.content == "Task complete"
    [summary] = summary_rows_of(store, TEST_AGENT_SCOPE.key)
    assert summary.summary
    assert len(summary_calls.inputs) == 1
    _, folded = model.requests
    assert unread_tool_results_data(folded.messages)["results"][0]["status"] == "unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize("with_history", [False, True], ids=["turn_only", "with_history"])
async def test_run_local_mid_turn_compaction_emits_hooks_with_raw_summary_and_excludes_kept_prompt(
    tmp_path: Path,
    summary_calls: SummaryCalls,
    *,
    with_history: bool,
) -> None:
    """Run-local folds emit before/after hooks with raw summary, accurate run counts, and no kept prompt in transcript."""
    config, paths = _config(tmp_path)
    summary_calls.summary = "Raw run-local summary."
    hook_context, observed = _observed_compaction_hooks(config, paths)
    model = ToolLoopModel(tool_rounds=5)
    if with_history:
        storage = seeded_storage(config, paths)
        agent = _scoped_agent(model, config, paths, storage, folds_into_scope=False)
    else:
        agent = _Agent(model, config, paths)

    with tool_runtime_context(hook_context):
        await _run(agent, "Keep this current prompt verbatim", user_id="@bob:localhost")

    assert [ctx.event_name for ctx in observed[:2]] == [EVENT_COMPACTION_BEFORE, EVENT_COMPACTION_AFTER]
    before_ctx, after_ctx = observed[:2]
    expected_count = None if with_history else 1
    assert before_ctx.kind == after_ctx.kind == "run_local"
    assert before_ctx.mode == after_ctx.mode == "auto"
    assert before_ctx.compacted_run_count == after_ctx.compacted_run_count == expected_count
    assert before_ctx.workspace_root == after_ctx.workspace_root == hook_context.agent_workspace_root(create=False)
    assert before_ctx.requester_id == after_ctx.requester_id == "@user:localhost"
    assert before_ctx.session_id == after_ctx.session_id == "session-1"
    assert before_ctx.compaction_summary is None
    assert after_ctx.compaction_summary == "Raw run-local summary."
    assert after_ctx.summary_model == "summary"
    assert after_ctx.compacted_at is not None
    assert after_ctx.compacted_at.endswith("Z")
    assert after_ctx.token_count_after is not None
    assert after_ctx.token_count_after < after_ctx.token_count_before
    assert before_ctx.transcript == after_ctx.transcript
    transcript_texts = [line.text for line in before_ctx.transcript]
    assert "Keep this current prompt verbatim" not in transcript_texts
    assert any(text.startswith("step ") for text in transcript_texts)
    if with_history:
        assert "q1" in transcript_texts
        assert "a1" in transcript_texts


@pytest.mark.asyncio
async def test_run_local_mid_turn_compaction_preserves_session_run_metadata_and_exclusions(
    tmp_path: Path,
    summary_calls: SummaryCalls,
) -> None:
    """Run-local folds reuse stored run metadata so job follow-ups keep replies and exclude runtime/automation turns."""
    config, paths = _config(tmp_path)
    summary_calls.summary = "Run-local summary."
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)
    seed_session(
        storage,
        _session(
            "session-1",
            runs=[
                RunRecord(
                    run_id="run-user",
                    agent_id="test_agent",
                    status=RunStatus.completed,
                    user_id="@alice:localhost",
                    messages=[
                        Message(role="user", content="Alice question"),
                        Message(role="assistant", content="Alice answer"),
                    ],
                ),
                RunRecord(
                    run_id="run-job",
                    agent_id="test_agent",
                    status=RunStatus.completed,
                    messages=[
                        Message(role="user", content="Background job finished runtime prompt"),
                        Message(role="assistant", content="Job follow-up reply"),
                    ],
                    metadata={TURN_INTENT_RUN_METADATA_KEY: TurnIntent.JOB_FOLLOW_UP},
                ),
                RunRecord(
                    run_id="run-auto",
                    agent_id="test_agent",
                    status=RunStatus.completed,
                    messages=[
                        Message(role="user", content="Automation trigger prompt"),
                        Message(role="assistant", content="Automation reply"),
                    ],
                    metadata={HOOK_SOURCE_RUN_METADATA_KEY: f"{AUTOMATION_HOOK_PREFIX}nightly"},
                ),
            ],
        ),
    )
    hook_context, observed = _observed_compaction_hooks(config, paths)
    agent = _scoped_agent(ToolLoopModel(tool_rounds=5), config, paths, storage, folds_into_scope=False)

    with tool_runtime_context(hook_context):
        await _run(agent, "Current prompt", user_id="@bob:localhost")

    assert [ctx.event_name for ctx in observed[:2]] == [EVENT_COMPACTION_BEFORE, EVENT_COMPACTION_AFTER]
    before_ctx, after_ctx = observed[:2]
    assert before_ctx.kind == after_ctx.kind == "run_local"
    assert before_ctx.transcript == after_ctx.transcript
    assert before_ctx.transcript[:3] == (
        TranscriptLine(role="user", sender="@alice:localhost", display_name=None, text="Alice question"),
        TranscriptLine(role="assistant", sender=None, display_name=None, text="Alice answer"),
        TranscriptLine(role="assistant", sender=None, display_name=None, text="Job follow-up reply"),
    )
    texts = [line.text for line in before_ctx.transcript]
    assert "Background job finished runtime prompt" not in texts
    assert "Automation trigger prompt" not in texts
    assert "Automation reply" not in texts
    assert all(line.sender != "unknown" for line in before_ctx.transcript)
