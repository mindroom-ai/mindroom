"""Reply preparation through ``ai._prepare_agent_and_prompt`` and the history its requests replay, on the owned loop."""
# ruff: noqa: D103, TC003

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mindroom.agent_loop.model_loop import EMPTY_REQUEST
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import RunContext, UnstoredSession
from mindroom.agent_loop.tools import PreparedTools
from mindroom.agents import create_agent
from mindroom.ai import ai_response
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.main import Config
from mindroom.config.models import CompactionConfig, DefaultsConfig, ModelConfig
from mindroom.constants import DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES
from mindroom.dispatch_source import ScheduledHistoryBudget
from mindroom.execution_preparation import (
    PreparedExecutionContext,
    render_prepared_messages_text,
)
from mindroom.goal_mode import GOAL_INSTRUCTIONS
from mindroom.history.conversation_text import utterances
from mindroom.history.request_messages import TurnMessages
from mindroom.history.session_context import ScopeSessionContext, load_scope_session
from mindroom.history.storage import read_scope_seen_event_ids, read_scope_state
from mindroom.history.summary_input import build_summary_input
from mindroom.history.summary_message import is_compaction_summary
from mindroom.history.types import HistoryPolicy, HistoryScope, PreparedHistoryState, with_force_compaction
from mindroom.llm.errors import ProviderError
from mindroom.llm.events import RunFinished
from mindroom.llm.media import Audio, File, Image, Video
from mindroom.llm.message_meta import InvalidStamp, MessageMeta
from mindroom.llm.messages import MEDIA_FOLLOW_UP_TEXT, Message, render_transient_context, stable_serialize, system_text
from mindroom.llm.provider import TokenCounter, TurnCompleted
from mindroom.llm.request_identity import request_prefixes
from mindroom.llm.runs import RunStatus
from mindroom.media_inputs import MediaInputs
from mindroom.memory.functions import MemoryPromptParts
from mindroom.owner_run_options import OwnerRun, OwnerRunOption
from mindroom.prompt_rendering.message_tags import render_msg_tag
from mindroom.run_metadata_keys import MATRIX_SEEN_EVENT_IDS_METADATA_KEY
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.token_counting.requests import MEDIA_ALLOWANCE_TOKENS
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, agent_workspace_root_path
from tests.fakes.scripted_model import ScriptedModel, answer, tool_call
from tests.fakes.token_counter import quarter_tokens
from tests.goal_helpers import goal_context
from tests.history_helpers import (
    _ALL_HISTORY_SETTINGS,
    _completed_run,
    _make_config,
    _runtime_paths,
    _session,
    blank_pdf,
    seed_summary,
    stored_turn,
)
from tests.identity_helpers import persist_entity_accounts
from tests.providers.openai_family_support import responses_adapter
from tests.runtime_fixture_helpers import bind_runtime_paths
from tests.support.sessions import seed_session
from tests.support.turn_mocks import make_turn_context, make_visible_message
from tests.support.turn_preparation import prepare_agent_and_prompt_for_test
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.constants import RuntimePaths
    from mindroom.llm.events import RunEvent
    from mindroom.llm.provider import ModelProvider, ModelRequest, StreamEvent
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage

_SCOPE = HistoryScope(kind="agent", scope_id="test_agent")


@dataclass
class _Provider:
    """The test agent's model provider: a scripted model answering ``ok``, and the model names it was built for."""

    model: ScriptedModel = field(default_factory=lambda: ScriptedModel([answer("ok") for _ in range(5)]))
    model_names: list[str] = field(default_factory=list)

    def build(
        self,
        _config: Config,
        _runtime_paths: object,
        model_name: str,
        **_kwargs: object,
    ) -> ModelProvider:
        self.model_names.append(model_name)
        return self.model


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> _Provider:
    built = _Provider()
    monkeypatch.setattr("mindroom.providers.registry.build_model_provider", built.build)
    monkeypatch.setattr("mindroom.providers.registry.build_single_model_provider", built.build)
    return built


@contextmanager
def _no_memory() -> Iterator[None]:
    with patch("mindroom.ai.build_memory_prompt_parts", new=AsyncMock(return_value=MemoryPromptParts())):
        yield


@contextmanager
def _planned(prepared: PreparedHistoryState) -> Iterator[AsyncMock]:
    """Stand in for history preparation, which these cases do not exercise, with ``prepared`` as its result."""
    prepare = AsyncMock(return_value=MagicMock())
    with (
        patch("mindroom.execution_preparation.prepare_scope_history", new=prepare),
        patch("mindroom.execution_preparation.finalize_history_preparation", return_value=prepared),
    ):
        yield prepare


def _scope_context(config: Config, runtime_paths: RuntimePaths) -> ScopeSessionContext:
    """Load the session context a reply in the test agent's ``session-1`` reads."""
    return load_scope_session(
        scope=_SCOPE,
        session_id="session-1",
        runtime_paths=runtime_paths,
        config=config,
        execution_identity=None,
    )


def _after_prompt(messages: Sequence[Message]) -> list[Message]:
    """Return a request's messages after its system prompt."""
    return [message for message in messages if message.role != "system"]


def _contents(messages: list[Message] | tuple[Message, ...]) -> list[str]:
    return [str(message.content) for message in messages]


@pytest.mark.usefixtures("provider")
def test_create_agent_replays_the_configured_number_of_runs(tmp_path: Path) -> None:
    config, runtime_paths = _make_config(tmp_path, num_history_runs=2)

    build = create_agent(
        "test_agent",
        config,
        runtime_paths,
        execution_identity=None,
        include_interactive_questions=False,
        knowledge=None,
        model=turn_model(config, runtime_paths, "test_agent"),
        plugins=config_plugins(config, runtime_paths),
    )

    assert build.history_settings.policy == HistoryPolicy(mode="runs", limit=2)


def test_session_storage_strips_prompt_roles_before_persisting_history(tmp_path: Path) -> None:
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    run = _completed_run(
        "run-1",
        messages=[
            Message(role="system", content="Current system prompt"),
            Message(role="user", content="user request"),
            Message(role="assistant", content="assistant answer"),
            Message(role="tool", content="tool result"),
        ],
    )
    session = _session("session-1", runs=[run])

    seed_session(storage, session)

    # The record handed to the store keeps its prompts; the row, and the session's copy of it, do not.
    assert [(message.role, message.content) for message in run.messages] == [
        ("system", "Current system prompt"),
        ("user", "user request"),
        ("assistant", "assistant answer"),
        ("tool", "tool result"),
    ]
    persisted = storage.load_session("session-1")
    assert persisted is not None
    stored = [("user", "user request"), ("assistant", "assistant answer"), ("tool", "tool result")]
    assert [(message.role, message.content) for message in persisted.runs[0].messages] == stored
    assert [(message.role, message.content) for message in session.runs[0].messages] == stored


def test_create_agent_uses_active_model_override(tmp_path: Path, provider: _Provider) -> None:
    config, runtime_paths = _make_config(
        tmp_path,
        models={
            "default": ModelConfig(provider="openai", id="default-model"),
            "large": ModelConfig(provider="openai", id="large-model"),
        },
    )

    create_agent(
        "test_agent",
        config,
        runtime_paths,
        execution_identity=None,
        model=turn_model(config, runtime_paths, "test_agent", "large"),
        include_interactive_questions=False,
        knowledge=None,
        plugins=config_plugins(config, runtime_paths),
    )

    assert provider.model_names == ["large"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("provider")
async def test_prepare_agent_and_prompt_budgets_persisted_replay_against_primary_prompt(
    tmp_path: Path,
) -> None:
    config, runtime_paths = _make_config(tmp_path)
    config.agents["test_agent"].role = "Verbose role " + ("r" * 200)
    thread_history = [
        make_visible_message(sender="alice", body="Earlier context"),
        make_visible_message(sender="bob", body="More context"),
    ]

    with _no_memory(), _planned(PreparedHistoryState(native_history=None)) as prepare:
        prepared = await prepare_agent_and_prompt_for_test(
            make_turn_context("test_agent"),
            prompt="Current prompt",
            runtime_paths=runtime_paths,
            config=config,
            thread_history=thread_history,
        )

    assert prepare.await_args is not None
    build = prepared.build
    kwargs = prepare.await_args.kwargs
    assert kwargs["sizer"].model is build.spec.model
    # The provisional first request holds the agent's system prompt, its tools, and the prompt; persisted replay stands
    # in for the thread history.
    frame = kwargs["frame"]
    assert frame.system_messages == tuple(prepared.spec.system_messages)
    assert "Verbose role" in system_text(frame.system_messages)
    assert frame.template.tools == tuple(PreparedTools(functions=build.spec.functions).specs())
    assert render_prepared_messages_text(frame.turn.in_request_order()) == "Current prompt"


@pytest.mark.asyncio
async def test_prepare_agent_and_prompt_uses_room_resolved_agent_model_for_execution_and_budget(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={"test_agent": AgentConfig(display_name="Test Agent", model="default")},
            defaults=DefaultsConfig(tools=[]),
            room_models={"!room:localhost": "large"},
            models={
                "default": ModelConfig(provider="openai", id="default-model", context_window=None),
                "large": ModelConfig(provider="openai", id="large-model", context_window=48_000),
            },
        ),
        runtime_paths,
    )

    with _no_memory(), _planned(PreparedHistoryState(native_history=None)) as prepare:
        await prepare_agent_and_prompt_for_test(
            make_turn_context("test_agent", room_id="!room:localhost"),
            prompt="Current prompt",
            runtime_paths=runtime_paths,
            config=config,
        )

    assert provider.model_names == ["large"]
    assert prepare.await_args is not None
    plan = prepare.await_args.kwargs["resolved_inputs"].execution_plan
    assert (plan.compaction_model_name, plan.replay_window_tokens) == ("large", 48_000)


@pytest.mark.asyncio
async def test_prepare_agent_and_prompt_prefers_explicit_turn_model_over_room_model(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    runtime_paths = _runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={"test_agent": AgentConfig(display_name="Test Agent", model="default")},
            defaults=DefaultsConfig(tools=[]),
            room_models={"!room:localhost": "large"},
            models={
                "default": ModelConfig(provider="openai", id="default-model"),
                "large": ModelConfig(provider="openai", id="large-model", context_window=48_000),
                "call_fast": ModelConfig(provider="openai", id="fast-model", context_window=16_000),
            },
        ),
        runtime_paths,
    )
    turn = replace(
        make_turn_context("test_agent", room_id="!room:localhost"),
        active_model_name="call_fast",
    )

    with _no_memory(), _planned(PreparedHistoryState(native_history=None)) as prepare:
        prepared = await prepare_agent_and_prompt_for_test(
            turn,
            prompt="Current prompt",
            runtime_paths=runtime_paths,
            config=config,
        )

    assert prepared.execution.runtime_model_name == "call_fast"
    assert provider.model_names == ["call_fast"]
    assert prepare.await_args is not None
    resolved_inputs = prepare.await_args.kwargs["resolved_inputs"]
    assert (
        resolved_inputs.execution_plan.compaction_model_name,
        resolved_inputs.execution_plan.replay_window_tokens,
    ) == (
        "call_fast",
        16_000,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("provider")
async def test_prepare_agent_and_prompt_uses_thread_history_and_transient_memory_when_replay_is_disabled(
    tmp_path: Path,
) -> None:
    config, runtime_paths = _make_config(tmp_path)
    thread_history = [
        make_visible_message(event_id="$earlier", sender="alice", body="Earlier context"),
        make_visible_message(event_id="$more", sender="bob", body="More context"),
    ]
    memory = MemoryPromptParts(transient_turn_context="Retrieved memory for this turn")

    with (
        patch("mindroom.ai.build_memory_prompt_parts", new=AsyncMock(return_value=memory)),
        _planned(PreparedHistoryState(replays_persisted_history=False, native_history=None)),
    ):
        prepared_run = await prepare_agent_and_prompt_for_test(
            make_turn_context("test_agent"),
            prompt="Current prompt",
            runtime_paths=runtime_paths,
            config=config,
            thread_history=thread_history,
        )

    assert prepared_run.execution.prepared_history.replays_persisted_history is False
    # Turn context follows the prompt, after the thread context sent before it.
    expected = [
        render_msg_tag(sender="alice", body="Earlier context", event_id="$earlier"),
        render_msg_tag(sender="bob", body="More context", event_id="$more"),
        "Current prompt",
        render_transient_context(("Retrieved memory for this turn",)),
    ]
    messages = prepared_run.execution.turn.in_request_order()
    assert _contents(messages) == expected
    assert [message.is_turn_context for message in messages] == [False, False, False, True]
    assert prepared_run.execution.prompt_text == "\n\n".join(expected)


def _turn_text_tokens(_model: object, _frame: object, turn: TurnMessages) -> int:
    """Size a turn by its text alone, so the thread fallback must fit the window by itself."""
    return quarter_tokens(render_prepared_messages_text(turn.in_request_order()))


@pytest.mark.asyncio
@pytest.mark.usefixtures("provider")
async def test_prepare_agent_and_prompt_caps_thread_fallback_to_active_window(tmp_path: Path) -> None:
    config, runtime_paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(reserve_tokens=0),
        context_window=48,
    )
    thread_history = [
        make_visible_message(event_id="$old", sender="alice", body="Old context " + ("o" * 120)),
        make_visible_message(event_id="$recent", sender="bob", body="Recent context"),
    ]

    with (
        _no_memory(),
        patch("mindroom.execution_preparation._turn_tokens", _turn_text_tokens),
        _planned(PreparedHistoryState(replays_persisted_history=False, native_history=None)),
    ):
        prepared_run = await prepare_agent_and_prompt_for_test(
            make_turn_context("test_agent"),
            prompt="Current prompt",
            runtime_paths=runtime_paths,
            config=config,
            thread_history=thread_history,
        )

    assert prepared_run.execution.prompt_text == "\n\n".join(
        (
            config.render_prompt("THREAD_HISTORY_OMITTED_MARKER_TEMPLATE", omitted_count=1),
            render_msg_tag(sender="bob", body="Recent context", event_id="$recent"),
            "Current prompt",
        ),
    )
    assert "Old context" not in prepared_run.execution.prompt_text
    assert quarter_tokens(prepared_run.execution.prompt_text) <= 48
    # The omission note is MindRoom's, so readers of the stored turn never quote it as anyone's words.
    assert [said.unredacted for said in utterances(stored_turn(prepared_run.execution.turn, requester="carol"))] == [
        "Recent context",
        "Current prompt",
        "Answered.",
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("provider")
async def test_prepare_agent_and_prompt_uses_full_thread_fallback_for_threaded_missing_replay(
    tmp_path: Path,
) -> None:
    config, runtime_paths = _make_config(tmp_path)
    persist_entity_accounts(config, runtime_paths, usernames={"test_agent": "bot"})
    thread_history = [
        make_visible_message(sender="@alice:localhost", body="Original question", event_id="$root"),
        make_visible_message(sender="@bot:localhost", body="Prior diagnosis", event_id="$agent-reply"),
        make_visible_message(sender="@alice:localhost", body="What was that?", event_id="$current"),
        make_visible_message(sender="@carol:localhost", body="Later reaction", event_id="$later"),
    ]

    with _no_memory(), _planned(PreparedHistoryState(replays_persisted_history=False, native_history=None)):
        prepared_run = await prepare_agent_and_prompt_for_test(
            make_turn_context(
                "test_agent",
                reply_to_event_id="$current",
                requester_id="@alice:localhost",
            ),
            prompt="What was that?",
            runtime_paths=runtime_paths,
            config=config,
            thread_history=thread_history,
        )

    assert prepared_run.execution.prepared_history.replays_persisted_history is False
    assert prepared_run.execution.prompt_text == "\n\n".join(
        (
            render_msg_tag(sender="@alice:localhost", body="Original question", event_id="$root"),
            # The agent's own earlier reply is a thread message marked as sent by it, not an assistant turn.
            render_msg_tag(sender="@bot:localhost", body="Prior diagnosis", event_id="$agent-reply", sent_by_you=True),
            "Current message:\n"
            + render_msg_tag(sender="@alice:localhost", body="What was that?", event_id="$current"),
        ),
    )
    assert "Later reaction" not in prepared_run.execution.prompt_text


@pytest.mark.asyncio
@pytest.mark.usefixtures("provider")
async def test_prepare_agent_and_prompt_trims_oversized_full_thread_fallback(
    tmp_path: Path,
) -> None:
    # Room for the system prompt and the recent message, not for the obsolete one.
    config, runtime_paths = _make_config(tmp_path, context_window=4_000)
    thread_history = [
        make_visible_message(
            sender="@alice:localhost",
            body="obsolete context " + ("x" * 20_000),
            event_id="$old",
        ),
        make_visible_message(
            sender="@bob:localhost",
            body="Recent context to keep.",
            event_id="$recent",
        ),
    ]

    with _no_memory(), _planned(PreparedHistoryState(replays_persisted_history=False, native_history=None)):
        prepared_run = await prepare_agent_and_prompt_for_test(
            make_turn_context("test_agent"),
            prompt="Current prompt",
            runtime_paths=runtime_paths,
            config=config,
            thread_history=thread_history,
        )

    assert prepared_run.execution.prepared_history.replays_persisted_history is False
    assert "Recent context to keep." in prepared_run.execution.prompt_text
    assert "obsolete context" not in prepared_run.execution.prompt_text


@pytest.mark.asyncio
@pytest.mark.usefixtures("provider")
async def test_prepare_agent_and_prompt_skips_thread_fallback_for_summary_only_replay(
    tmp_path: Path,
) -> None:
    config, runtime_paths = _make_config(tmp_path)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session("session-1")
    seed_session(storage, session)
    seed_summary(storage, session, _SCOPE, "Compacted summary")
    thread_history = [
        make_visible_message(sender="@alice:localhost", body="Original context", event_id="$root"),
        make_visible_message(sender="@bot:localhost", body="Prior answer", event_id="$agent-reply"),
    ]

    scope_context = _scope_context(config, runtime_paths)
    with _no_memory():
        prepared_run = await prepare_agent_and_prompt_for_test(
            make_turn_context("test_agent", session_id="session-1"),
            prompt="Current prompt",
            runtime_paths=runtime_paths,
            config=config,
            scope_context=scope_context,
            thread_history=thread_history,
        )

    assert prepared_run.execution.prepared_history.replays_persisted_history is True
    assert prepared_run.execution.prompt_text == "Current prompt"
    assert "Original context" not in prepared_run.execution.prompt_text
    assert "Prior answer" not in prepared_run.execution.prompt_text


@pytest.mark.asyncio
@pytest.mark.usefixtures("provider")
async def test_prepare_agent_and_prompt_keeps_matrix_current_sender_when_persisted_replay_is_enabled(
    tmp_path: Path,
) -> None:
    config, runtime_paths = _make_config(tmp_path)

    with _no_memory(), _planned(PreparedHistoryState(replays_persisted_history=True, native_history=None)):
        prepared_run = await prepare_agent_and_prompt_for_test(
            make_turn_context("test_agent", requester_id="@alice:localhost"),
            prompt="Current prompt",
            runtime_paths=runtime_paths,
            config=config,
        )

    assert prepared_run.execution.prepared_history.replays_persisted_history is True
    assert (
        prepared_run.execution.prompt_text
        == 'Current message:\n<msg from="@alice:localhost"><![CDATA[Current prompt]]></msg>'
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("provider")
async def test_prepare_agent_and_prompt_reports_no_compaction_when_none_occurred(
    tmp_path: Path,
) -> None:
    config, runtime_paths = _make_config(tmp_path)
    prepared_execution = PreparedExecutionContext(
        turn=TurnMessages(prompt=Message(role="user", content="Current prompt")),
        unseen_event_ids=[],
        prepared_history=PreparedHistoryState(native_history=None),
        runtime_model_name="default",
    )

    with (
        _no_memory(),
        patch("mindroom.ai.prepare_execution_context", new=AsyncMock(return_value=prepared_execution)),
    ):
        prepared_run = await prepare_agent_and_prompt_for_test(
            make_turn_context("test_agent"),
            prompt="Current prompt",
            runtime_paths=runtime_paths,
            config=config,
        )

    assert prepared_run.execution.prepared_history.compaction_reply_outcome == "none"


@pytest.mark.asyncio
async def test_a_reply_replays_recent_stored_history_without_persisting_the_replay(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    config, runtime_paths = _make_config(tmp_path, num_history_runs=1)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session("session-1", runs=[_completed_run("run-1"), _completed_run("run-2")])
    seed_session(storage, session)
    seed_summary(storage, session, _SCOPE, "stored summary")

    with _no_memory():
        response = await ai_response(
            replace(make_turn_context("test_agent", session_id="session-1"), prompt="Current prompt"),
            runtime_paths,
            config,
        )

    assert response.text == "ok"
    [request] = provider.model.requests
    history = _after_prompt(request.messages)
    assert is_compaction_summary(history[0])
    assert "stored summary" in str(history[0].content)
    assert [(message.role, message.content) for message in history[1:3]] == [
        ("user", "run-2 question"),
        ("assistant", "run-2 answer"),
    ]
    assert [message.from_history for message in history[:3]] == [True, True, True]
    assert (history[-1].role, history[-1].content) == ("user", "Current prompt")

    persisted = storage.load_session("session-1")
    assert persisted is not None
    latest_run = persisted.runs[-1]
    assert _contents(latest_run.messages) == ["Current prompt", "ok"]
    assert all(message.from_history is False for message in latest_run.messages)


# A file that counts the attachment allowance, 5,000 tokens.
_ARCHIVE = File(content=b"\x89\xff binary", filename="archive.bin")


def _uncompacted_config(tmp_path: Path, context_window: int) -> tuple[Config, RuntimePaths]:
    """Return the test config with automatic compaction off, a 500-token reserve, and ``context_window``."""
    return _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(enabled=False, reserve_tokens=500),
        context_window=context_window,
    )


def _notes(count: int, length: int) -> list[ResolvedVisibleMessage]:
    """Return ``count`` thread messages ``note-<n>``, each about ``length`` characters long."""
    return [
        make_visible_message(sender="@alice:localhost", body=f"note-{index} " + "n" * length, event_id=f"$note-{index}")
        for index in range(count)
    ]


async def _reply_with_media(
    media: MediaInputs,
    provider: _Provider,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    prompt: str,
    session_id: str = "session-1",
    thread: Sequence[ResolvedVisibleMessage] | None = None,
    requester_id: str | None = None,
) -> tuple[str, ModelRequest]:
    """Run one reply to ``prompt`` carrying ``media`` and return its text and the latest wire request it sent."""
    current = make_visible_message(sender="@alice:localhost", body=prompt, event_id="$current")
    with _no_memory():
        response = await ai_response(
            replace(
                make_turn_context(
                    "test_agent",
                    session_id=session_id,
                    reply_to_event_id="$current" if thread is not None else None,
                    requester_id=requester_id,
                ),
                prompt=prompt,
                thread_history=[*thread, current] if thread is not None else None,
                media=media,
            ),
            runtime_paths,
            config,
        )
    return response.text, provider.model.requests[-1]


async def _reply_with(
    attachment: File,
    provider: _Provider,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    prompt: str,
    session_id: str = "session-1",
    thread: Sequence[ResolvedVisibleMessage] | None = None,
) -> tuple[str, ModelRequest]:
    """Run one reply to ``prompt`` carrying ``attachment``; return its text and the one request it sent, which carries it.

    With ``thread``, the prompt is the thread's current message ``$current``, after ``thread``.
    """
    text, request = await _reply_with_media(
        MediaInputs(files=(attachment,)),
        provider,
        config,
        runtime_paths,
        prompt=prompt,
        session_id=session_id,
        thread=thread,
    )
    prompt_message = next(message for message in reversed(request.messages) if not message.is_turn_context)
    assert prompt_message.role == "user"
    assert prompt_message.files == (attachment,)
    return text, request


@pytest.mark.asyncio
async def test_a_reply_with_attachments_trims_replayed_history_to_fit_them(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    """Without compaction, the history a reply replays leaves room for the attachments its prompt sends."""
    config, runtime_paths = _uncompacted_config(tmp_path, 12_000)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    question = "q" * 3_000
    seed_session(
        storage,
        _session(
            "session-1",
            runs=[
                _completed_run(
                    f"run-{index}",
                    messages=[
                        Message(role="user", content=f"run-{index} {question}"),
                        Message(role="assistant", content=f"run-{index} answer"),
                    ],
                )
                for index in range(8)
            ],
        ),
    )
    report = File(content=b"%PDF-1.7 report", mime_type="application/pdf", filename="report.pdf")

    _, request = await _reply_with(report, provider, config, runtime_paths, prompt="Summarize the report.")

    replayed = [str(message.content).split()[0] for message in _after_prompt(request.messages)[:-1]]
    assert "run-7" in replayed
    assert "run-0" not in replayed
    assert provider.model.request_tokens(request) <= 12_000 - 500


@pytest.mark.asyncio
@pytest.mark.parametrize("errored_run", [False, True])
async def test_a_first_reply_in_a_long_thread_trims_the_thread_to_fit_its_attachments(
    tmp_path: Path,
    provider: _Provider,
    *,
    errored_run: bool,
) -> None:
    """A reply with no history to replay replays the thread instead, as much of it as leaves room for the attachments.

    A scope whose only stored run errored has a session but nothing to replay either.
    """
    config, runtime_paths = _uncompacted_config(tmp_path, 12_000)
    if errored_run:
        storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
        failed = replace(_completed_run("run-0"), status=RunStatus.error)
        seed_session(storage, _session("fresh", runs=[failed]))

    _, request = await _reply_with(
        _ARCHIVE,
        provider,
        config,
        runtime_paths,
        prompt="Read the archive.",
        session_id="fresh",
        thread=_notes(10, 3_000),
    )

    sent = render_prepared_messages_text(request.messages)
    assert "note-9" in sent
    assert "note-0" not in sent
    assert provider.model.request_tokens(request) <= 12_000 - 500


@pytest.mark.asyncio
async def test_a_first_reply_whose_attachment_cannot_fit_keeps_its_thread(tmp_path: Path, provider: _Provider) -> None:
    """Oversized files are omitted proactively and oversized non-file media are left to provider fallback; both keep the thread."""
    config, runtime_paths = _uncompacted_config(tmp_path, 12_000)
    # Three pages count 15,000 tokens, over the 11,500-token limit.
    report = File(id="att_pdf3", content=blank_pdf(3), mime_type="application/pdf", filename="report.pdf")
    _, file_request = await _reply_with_media(
        MediaInputs(files=(report,)),
        provider,
        config,
        runtime_paths,
        prompt="Read the report.",
        session_id="fresh-file",
        thread=_notes(5, 400),
    )
    assert file_request.messages[-1].files is None
    assert "report.pdf (att_pdf3," in str(file_request.messages[-1].content)
    assert all(f"note-{index}" in render_prepared_messages_text(file_request.messages) for index in range(5))

    # Three images also count 15,000 tokens, over the limit, and remain on the wire request for provider fallback.
    images = tuple(Image(content=b"img", mime_type="image/png") for _ in range(3))
    _, image_request = await _reply_with_media(
        MediaInputs(images=images),
        provider,
        config,
        runtime_paths,
        prompt="Look at these.",
        session_id="fresh-images",
        thread=_notes(5, 400),
    )
    assert image_request.messages[-1].images == images
    assert all(f"note-{index}" in render_prepared_messages_text(image_request.messages) for index in range(5))


@pytest.mark.asyncio
async def test_attachments_that_fit_only_without_the_unseen_thread_fail_no_reply(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    """The thread messages a stored scope has not seen are part of the turn, which no replay trim shortens."""
    config, runtime_paths = _uncompacted_config(tmp_path, 14_500)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    for session_id in ("session-file", "session-images"):
        session = _session(session_id, runs=[_completed_run(f"run-{session_id}")])
        seed_session(storage, session)
        seed_summary(storage, session, _SCOPE, "stored summary")

    # About 5,000 tokens of unseen thread leaves ~4,250 tokens of file budget, so the 10,000-token PDF is omitted.
    report = File(content=blank_pdf(2), mime_type="application/pdf", filename="report.pdf")
    text, file_request = await _reply_with_media(
        MediaInputs(files=(report,)),
        provider,
        config,
        runtime_paths,
        prompt="Read the report.",
        session_id="session-file",
        thread=_notes(5, 4_000),
    )
    assert text == "ok"
    assert file_request.messages[-1].files is None
    assert "report.pdf" in str(file_request.messages[-1].content)
    assert all(f"note-{index}" in render_prepared_messages_text(file_request.messages) for index in range(5))

    # Non-file media of the same 10,000-token size stay on the wire request while keeping the unseen thread intact.
    images = tuple(Image(content=b"img", mime_type="image/png") for _ in range(2))
    text, image_request = await _reply_with_media(
        MediaInputs(images=images),
        provider,
        config,
        runtime_paths,
        prompt="Look at these.",
        session_id="session-images",
        thread=_notes(5, 4_000),
    )
    assert text == "ok"
    assert image_request.messages[-1].images == images
    assert all(f"note-{index}" in render_prepared_messages_text(image_request.messages) for index in range(5))


@pytest.mark.asyncio
@pytest.mark.usefixtures("provider")
async def test_without_a_context_window_the_prepared_size_holds_the_attachments(tmp_path: Path) -> None:
    config, runtime_paths = _make_config(tmp_path, context_window=None)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    seed_session(storage, _session("session-1", runs=[_completed_run("run-1")]))

    with _no_memory():
        sizes = [
            (
                await prepare_agent_and_prompt_for_test(
                    make_turn_context("test_agent", session_id="session-1"),
                    prompt="Read this.",
                    runtime_paths=runtime_paths,
                    config=config,
                    scope_context=_scope_context(config, runtime_paths),
                    media=MediaInputs(files=files),
                )
            ).execution.prepared_history.prepared_context_tokens
            for files in ((_ARCHIVE,), ())
        ]

    assert sizes[0] - sizes[1] == MEDIA_ALLOWANCE_TOKENS


@pytest.mark.asyncio
async def test_a_reply_compacts_before_its_first_request_to_make_room_for_its_attachment(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    """History under the trigger on its own but over it beside the attachment compacts before the reply is sent."""
    config, runtime_paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(reserve_tokens=500),
        context_window=12_000,
    )
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    # Six runs of about 750 tokens each, under the 9,600-token trigger alone and over it beside a 5,000-token file.
    runs = [
        _completed_run(
            f"run-{index}",
            messages=[
                Message(role="user", content=f"run-{index} " + "q" * 3_000),
                Message(role="assistant", content=f"run-{index} answer"),
            ],
        )
        for index in range(6)
    ]
    seed_session(storage, _session("session-1", runs=runs))

    with patch("mindroom.history.summarizer.generate_compaction_summary", new=AsyncMock(return_value="merged summary")):
        _, request = await _reply_with(_ARCHIVE, provider, config, runtime_paths, prompt="Read the archive.")

    assert any("merged summary" in str(message.content) for message in request.messages)


@pytest.mark.asyncio
async def test_attachments_estimated_past_the_limit_leave_the_summarized_history_to_the_provider(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    """Attachments that exceed budget beside the summary preserve the summarized history without failing the reply."""
    config, runtime_paths = _uncompacted_config(tmp_path, 12_000)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    for session_id in ("session-file", "session-images"):
        session = _session(session_id, runs=[_completed_run(f"run-{session_id}")])
        seed_session(storage, session)
        # About 5,000 tokens, which the limit holds beside the turn but not beside 10,000 tokens of media too.
        seed_summary(storage, session, _SCOPE, "stored summary " * 1_300)

    report = File(content=blank_pdf(2), mime_type="application/pdf", filename="report.pdf")
    text, file_request = await _reply_with_media(
        MediaInputs(files=(report,)),
        provider,
        config,
        runtime_paths,
        prompt="Summarize the report.",
        session_id="session-file",
    )
    assert text == "ok"
    assert file_request.messages[-1].files is None
    assert "report.pdf" in str(file_request.messages[-1].content)
    history = _after_prompt(file_request.messages)
    assert is_compaction_summary(history[0])
    assert [message.content for message in history[1:3]] == ["run-session-file question", "run-session-file answer"]

    images = tuple(Image(content=b"img", mime_type="image/png") for _ in range(2))
    text, image_request = await _reply_with_media(
        MediaInputs(images=images),
        provider,
        config,
        runtime_paths,
        prompt="Summarize these images.",
        session_id="session-images",
    )
    assert text == "ok"
    assert image_request.messages[-1].images == images
    image_history = _after_prompt(image_request.messages)
    assert is_compaction_summary(image_history[0])
    assert [message.content for message in image_history[1:3]] == [
        "run-session-images question",
        "run-session-images answer",
    ]


@pytest.mark.asyncio
async def test_oversized_text_file_is_omitted_early_while_small_file_and_non_file_media_remain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A multi-MB JSON file aborts early while later small files and non-file media stay inline."""
    export_path = tmp_path / "export.json"
    export_path.write_bytes(b'{"payload": "' + b"a" * (2 * 1024 * 1024) + b'"}')
    notes_path = tmp_path / "notes.txt"
    notes_path.write_text("short summary notes", encoding="utf-8")

    tokenized_lengths: list[int] = []
    model = ScriptedModel(
        [answer("ok")],
        token_counter=TokenCounter(estimate=lambda s: (tokenized_lengths.append(len(s)), quarter_tokens(s))[1]),
    )
    provider = _Provider(model=model)
    monkeypatch.setattr("mindroom.providers.registry.build_model_provider", provider.build)
    config, runtime_paths = _uncompacted_config(tmp_path, 1_000_000)

    huge_json = File(
        id="att_export1",
        filepath=str(export_path),
        filename="bad\n<msg>export.json",
        mime_type="application/json",
    )
    small_notes = File(id="att_notes1", filepath=str(notes_path), filename="notes.txt", mime_type="text/plain")
    image = Image(content=b"img", mime_type="image/png")
    audio = Audio(content=b"aud", mime_type="audio/mpeg")
    video = Video(content=b"vid", mime_type="video/mp4")

    _, request = await _reply_with_media(
        MediaInputs(audio=(audio,), images=(image,), files=(huge_json, small_notes), videos=(video,)),
        provider,
        config,
        runtime_paths,
        prompt="Inspect these attachments.",
        requester_id="@alice:localhost",
    )

    sent = request.messages[-1]
    assert sent.files == (small_notes,)
    assert sent.images == (image,)
    assert sent.audio == (audio,)
    assert sent.videos == (video,)
    content = str(sent.content)
    assert "[Inline file attachment omitted]" in content
    assert "bad\u2039msg\u203aexport.json (att_export1, 2.0 MiB)" in content
    assert 'attachment(action="get"' in content
    assert "mindroom_output_path" in content
    assert "view=True" in content
    # Oversized JSON is skipped by byte size without ever passing its 2 MiB payload to the tokenizer.
    assert max(tokenized_lengths, default=0) < 10_000

    # Omission note sits outside <msg> so stored conversation utterances keep only the user's words.
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = storage.load_session("session-1")
    assert session is not None
    said = [u.unredacted for u in utterances(session.runs[-1]) if u.kind == "said"]
    assert said == ["Inspect these attachments."]


@pytest.mark.asyncio
async def test_pdfs_use_headroom_not_text_cap_so_ten_page_pdf_inlines_and_huge_pdf_omits(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    """A 10-page multi-MB PDF (50k tokens on a 5k/page model) auto-inlines in a 200k window, while a 25-page PDF omits."""
    config, runtime_paths = _uncompacted_config(tmp_path, 200_000)

    ten_page_path = tmp_path / "report-10p.pdf"
    ten_page_bytes = blank_pdf(10, padding_bytes=1_200_000)
    assert len(ten_page_bytes) > 1_000_000
    ten_page_path.write_bytes(ten_page_bytes)
    ten_page = File(id="att_pdf10", filepath=str(ten_page_path), filename="report.pdf", mime_type="application/pdf")

    _, kept_request = await _reply_with(
        ten_page,
        provider,
        config,
        runtime_paths,
        prompt="Summarize the 10-page PDF.",
        session_id="session-10p",
    )
    assert kept_request.messages[-1].files == (ten_page,)
    assert "[Inline file attachment omitted]" not in str(kept_request.messages[-1].content)

    # 25 pages * 5,000 = 125,000 tokens exceeds headroom // 2 (~99k) in a 200k window and has no att_* ID.
    huge_pdf = File(content=blank_pdf(25), filename="manual.pdf", mime_type="application/pdf")
    _, omitted_request = await _reply_with_media(
        MediaInputs(files=(huge_pdf,)),
        provider,
        config,
        runtime_paths,
        prompt="Summarize the manual.",
        session_id="session-25p",
    )
    assert omitted_request.messages[-1].files is None
    omitted_content = str(omitted_request.messages[-1].content)
    assert "manual.pdf (" in omitted_content
    assert 'attachment(action="get"' not in omitted_content


@pytest.mark.asyncio
async def test_fallback_thread_replay_reselects_inline_files_after_persisted_replay_drops_them(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    """When an oversized unseen thread disables persisted replay, fallback replay re-selects files from raw media."""
    config, runtime_paths = _uncompacted_config(tmp_path, 12_000)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    # 1 stored run, no summary, plus an unseen thread larger than the 11,500-token limit.
    seed_session(storage, _session("session-fallback", runs=[_completed_run("run-fallback")]))
    tiny = File(id="att_tiny", content=b"0123456789", filename="tiny.txt", mime_type="text/plain")

    _, request = await _reply_with_media(
        MediaInputs(files=(tiny,)),
        provider,
        config,
        runtime_paths,
        prompt="Read tiny.txt.",
        session_id="session-fallback",
        thread=_notes(16, 4_000),
    )

    sent = request.messages[-1]
    assert sent.files == (tiny,)
    assert "[Inline file attachment omitted]" not in str(sent.content)


@pytest.mark.asyncio
@pytest.mark.usefixtures("provider")
async def test_auto_inline_file_budget_tracks_replay_window_headroom_and_enforces_default_cap(
    tmp_path: Path,
) -> None:
    """Budget shrinks to headroom // 2 below 50 KiB worth of tokens when tight, and enforces 50 KiB with limit=None."""
    # 1M model window with 200k replay_window_tokens and ~180k-token stored summary -> ~16k headroom -> ~8k file budget.
    config, runtime_paths = _make_config(
        tmp_path / "capped",
        defaults_compaction=CompactionConfig(enabled=False, reserve_tokens=4_000, replay_window_tokens=200_000),
        context_window=1_000_000,
    )
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = _session("session-1", runs=[_completed_run("run-1")])
    seed_session(storage, session)
    seed_summary(storage, session, _SCOPE, "s" * (180_000 * 4))

    # Both files are under 50 KiB, but 40 KB (~10k tokens) exceeds headroom // 2 (~8k) while 20 KB (~5k) fits.
    medium_40kb = File(id="att_med", content=b"m" * 40_000, filename="medium.txt", mime_type="text/plain")
    small_20kb = File(id="att_small", content=b"k" * 20_000, filename="small.txt", mime_type="text/plain")
    with _no_memory():
        prepared = await prepare_agent_and_prompt_for_test(
            make_turn_context("test_agent", session_id="session-1"),
            prompt="Check these files.",
            runtime_paths=runtime_paths,
            config=config,
            scope_context=_scope_context(config, runtime_paths),
            media=MediaInputs(files=(medium_40kb, small_20kb)),
        )
    assert prepared.execution.media.files == (small_20kb,)
    assert "medium.txt (att_med," in prepared.execution.prompt_text

    # With context_window=None (limit=None), two 30 KiB text files exceed the 50 KiB text cap while a PDF still inlines.
    unbounded_config, unbounded_paths = _make_config(tmp_path / "unbounded", context_window=None)
    part1 = File(id="att_p1", content=b"a" * (30 * 1024), filename="part1.txt", mime_type="text/plain")
    part2 = File(id="att_p2", content=b"b" * (30 * 1024), filename="part2.txt", mime_type="text/plain")
    pdf = File(id="att_pdf", content=blank_pdf(10), filename="report.pdf", mime_type="application/pdf")
    with _no_memory():
        prepared_unbounded = await prepare_agent_and_prompt_for_test(
            make_turn_context("test_agent", session_id="session-2"),
            prompt="Check all attachments.",
            runtime_paths=unbounded_paths,
            config=unbounded_config,
            scope_context=None,
            media=MediaInputs(files=(part1, part2, pdf)),
        )
    assert DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES == 50 * 1024
    assert prepared_unbounded.execution.media.files == (part1, pdf)
    assert "part2.txt (att_p2," in prepared_unbounded.execution.prompt_text
    assert "part1.txt" not in prepared_unbounded.execution.prompt_text
    assert "report.pdf" not in prepared_unbounded.execution.prompt_text


@pytest.mark.asyncio
@pytest.mark.usefixtures("provider")
async def test_prepare_agent_and_prompt_reads_seen_ids_off_the_event_loop(tmp_path: Path) -> None:
    """Seen ids include a summary-row query, so both unseen-context passes read them in a worker thread."""
    config, runtime_paths = _make_config(tmp_path, num_history_runs=1)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    seed_session(storage, _session("session-1", runs=[_completed_run("run-1")]))
    loop_thread = threading.get_ident()
    reading_threads: list[int] = []

    def recording_read(*args: object) -> set[str]:
        reading_threads.append(threading.get_ident())
        return read_scope_seen_event_ids(*args)  # type: ignore[arg-type]

    scope_context = _scope_context(config, runtime_paths)
    with _no_memory(), patch("mindroom.execution_preparation.read_scope_seen_event_ids", new=recording_read):
        await prepare_agent_and_prompt_for_test(
            make_turn_context("test_agent", reply_to_event_id="event-2"),
            prompt="Current prompt",
            runtime_paths=runtime_paths,
            config=config,
            scope_context=scope_context,
            thread_history=[
                make_visible_message(event_id="event-1", sender="alice", body="Earlier message"),
                make_visible_message(event_id="event-2", sender="alice", body="Current message body"),
            ],
        )

    assert len(reading_threads) == 2
    assert loop_thread not in reading_threads


@pytest.mark.asyncio
async def test_scheduled_turn_without_history_does_not_prune_a_cold_native_scope(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    config, paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(threshold_tokens=30_000, reserve_tokens=500),
    )
    provider.model.native_history_route = responses_adapter(tmp_path, store=False).native_history_route
    result = Message(role="tool", content="x" * 8000, tool_name="read_file", tool_call_id="read-old")
    old = _completed_run(
        "old",
        messages=[
            Message(role="user", content="Read the old file"),
            Message(role="assistant", tool_calls=[tool_call("read_file", "read-old", path="old.txt")]),
            result,
            Message(role="assistant", content="Read it"),
        ],
    )
    recent = _completed_run("recent")
    for message in (*old.messages, *recent.messages):
        message.created_at = int(time.time()) - 400
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)
    seed_session(storage, _session("session-1", runs=[old, recent]))
    ctx = make_turn_context("test_agent", session_id="session-1")
    scheduled = replace(
        ctx,
        prompt="Scheduled prompt",
        scheduled_history_budget=ScheduledHistoryBudget(limit=0, source_event_id="$schedule"),
    )
    with _no_memory():
        assert (await ai_response(scheduled, paths, config)).text == "ok"
        [sent] = provider.model.requests
        assert sent.native_compaction is None
        assert not any(message.from_history for message in sent.messages)
        session = storage.load_session("session-1")
        assert session is not None
        assert not read_scope_state(session).pruned_tool_outputs

        assert (await ai_response(replace(ctx, prompt="Ordinary prompt"), paths, config)).text == "ok"
    [_, ordinary] = provider.model.requests
    assert ordinary.native_compaction is not None
    assert any(message.id == result.id and message.content == result.content for message in ordinary.messages)


@pytest.mark.asyncio
async def test_prepare_agent_and_prompt_uses_native_history_with_unseen_thread_context(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    config, runtime_paths = _make_config(tmp_path, num_history_runs=1)
    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    reading_run = _completed_run("run-2")
    reading_run.metadata = {MATRIX_SEEN_EVENT_IDS_METADATA_KEY: ["event-1"]}
    session = _session("session-1", runs=[_completed_run("run-1"), reading_run])
    seed_session(storage, session)
    seed_summary(storage, session, _SCOPE, "stored summary")

    scope_context = _scope_context(config, runtime_paths)
    with _no_memory():
        prepared_run = await prepare_agent_and_prompt_for_test(
            make_turn_context("test_agent", reply_to_event_id="event-3"),
            prompt="Current prompt",
            runtime_paths=runtime_paths,
            config=config,
            scope_context=scope_context,
            thread_history=[
                make_visible_message(event_id="event-1", sender="alice", body="Already seen"),
                make_visible_message(event_id="event-2", sender="alice", body="Fresh follow-up"),
                make_visible_message(event_id="event-3", sender="alice", body="Current message body"),
            ],
        )

    full_prompt = prepared_run.execution.prompt_text
    assert prepared_run.execution.unseen_event_ids == ["event-2"]
    assert prepared_run.execution.prepared_history.replays_persisted_history is True
    assert "Fresh follow-up" in full_prompt
    assert "Already seen" not in full_prompt
    assert "stored summary" not in full_prompt
    assert "<history_context>" not in full_prompt

    events = [
        event
        async for event in run_agent(
            prepared_run.spec,
            prepared_run.execution.run_input(),
            ctx=RunContext(run_id="run-3", session=UnstoredSession("session-1")),
            persist=None,
            request_template=EMPTY_REQUEST,
        )
    ]

    finished = events[-1]
    assert isinstance(finished, RunFinished)
    assert finished.record.content == "ok"
    [request] = provider.model.requests
    seen = _after_prompt(request.messages)
    assert is_compaction_summary(seen[0])
    assert "stored summary" in str(seen[0].content)
    assert [(message.role, message.content) for message in seen[1:3]] == [
        ("user", "run-2 question"),
        ("assistant", "run-2 answer"),
    ]
    assert (seen[-2].role, seen[-2].content) == (
        "user",
        render_msg_tag(sender="alice", body="Fresh follow-up", event_id="event-2"),
    )
    assert (seen[-1].role, seen[-1].content) == ("user", "Current prompt")


@pytest.mark.asyncio
async def test_fresh_attempt_replays_pristine_history_after_a_provider_edits_its_request_and_fails(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    config, paths = _make_config(tmp_path, num_history_runs=1)
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)
    call = Message(
        role="assistant",
        content=[{"type": "text", "text": "original"}],
        tool_calls=[tool_call("view", "old-call", path="original")],
        meta=MessageMeta(native_compaction=InvalidStamp([{"state": "original"}])),
    )
    result = Message(role="tool", tool_call_id="old-call", content="viewed")
    follow_up = Message(
        role="user",
        content=MEDIA_FOLLOW_UP_TEXT,
        images=[Image(content=b"image", metadata={"labels": ["original"]})],
    )
    session = _session("session-1", runs=[_completed_run("previous", messages=[call, result, follow_up])])
    seed_session(storage, session)
    scope_context = _scope_context(config, paths)
    assert scope_context.session is not None
    original_rows = stable_serialize([m.to_dict() for m in scope_context.session.runs[0].messages])
    prefixes: list[list[str | None]] = []

    class MutatingModel(ScriptedModel):
        """A provider that edits the outbound message graph before rejecting its first request."""

        async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
            """Reject the first request after mutating it; answer the fresh request normally."""
            prefixes.append(request_prefixes(self, request))
            if len(prefixes) == 1:
                old_call, _, media = [message for message in request.messages if message.from_history]
                assert isinstance(old_call.content, list)
                assert old_call.tool_calls
                assert media.images
                old_call.content[0]["text"] = "changed"
                old_call.tool_calls[0]["function"]["arguments"] = "{}"
                stamp = old_call.meta.native_compaction
                assert isinstance(stamp, InvalidStamp)
                assert isinstance(stamp.raw, list)
                metadata = media.images[0].metadata
                assert metadata is not None
                stamp.raw[0]["state"] = "changed"
                metadata["labels"].append("changed")
                old_call.metrics.duration = 42
                msg = "synthetic provider rejection"
                raise ProviderError(msg, provider=self.identity.provider)
            async for event in super().stream(request):
                yield event

    provider.model = MutatingModel([answer("ok")])
    with _no_memory():
        prepared = await prepare_agent_and_prompt_for_test(
            make_turn_context("test_agent"),
            prompt="Next question",
            runtime_paths=paths,
            config=config,
            scope_context=scope_context,
        )
    execution = prepared.execution
    expected = stable_serialize([m.to_dict() for m in execution.history])

    def attempt(run_id: str) -> AsyncIterator[RunEvent]:
        return run_agent(
            prepared.spec,
            execution.run_input(),
            ctx=RunContext(run_id=run_id, session=UnstoredSession("session-1")),
            persist=None,
            request_template=EMPTY_REQUEST,
        )

    with pytest.raises(ProviderError, match="synthetic provider rejection"):
        async for _ in attempt("failed"):
            pass
    events = [event async for event in attempt("fresh")]

    assert isinstance(events[-1], RunFinished)
    assert events[-1].record.content == "ok"
    assert prefixes[0][-1] is not None
    assert prefixes[0] == prefixes[1]
    [request] = provider.model.requests
    replay = [m for m in request.messages if m.from_history]
    assert stable_serialize([m.to_dict() for m in replay]) == expected
    assert replay[0].tool_calls
    assert replay[0].tool_calls[0]["id"] == replay[1].tool_call_id == "old-call"
    assert stable_serialize([m.to_dict() for m in execution.history]) == expected
    assert stable_serialize([m.to_dict() for m in scope_context.session.runs[0].messages]) == original_rows
    reloaded = storage.load_session("session-1")
    assert reloaded is not None
    assert stable_serialize([m.to_dict() for m in reloaded.runs[0].messages]) == original_rows


@pytest.mark.asyncio
async def test_memory_md_reloads_in_the_request_that_carries_a_compaction(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    """Added memory waits for a request whose history changes anyway, so the cached system prompt survives."""
    config, runtime_paths = _make_config(tmp_path)
    config.memory.backend = "file"
    memory_path = agent_workspace_root_path(runtime_paths.storage_root, "test_agent") / "MEMORY.md"
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    memory_path.write_text("# Memory\nFact one.\n", encoding="utf-8")

    async def system_prompt_of_turn(prompt: str) -> str:
        await ai_response(
            replace(make_turn_context("test_agent", session_id="session-1"), prompt=prompt),
            runtime_paths,
            config,
        )
        return system_text(provider.model.requests[-1].messages)

    assert "Fact one." in await system_prompt_of_turn("First prompt")
    with memory_path.open("a", encoding="utf-8") as memory_file:
        memory_file.write("Fact two.\n")
    assert "Fact two." not in await system_prompt_of_turn("Second prompt")

    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    session = storage.load_session("session-1")
    assert session is not None
    storage.update_metadata(session, with_force_compaction)
    # The warm fork can summarize on the same route even though the previous answer reported no tokens.
    provider.model.turns.insert(0, answer("merged summary"))
    compacted_turn = await system_prompt_of_turn("Third prompt")
    assert "Fact two." in compacted_turn
    assert any("merged summary" in str(message.content) for message in provider.model.requests[-1].messages)

    with memory_path.open("a", encoding="utf-8") as memory_file:
        memory_file.write("Fact three.\n")
    assert await system_prompt_of_turn("Fourth prompt") == compacted_turn


@pytest.mark.asyncio
async def test_a_new_skill_file_leaves_the_system_prompt_unchanged(tmp_path: Path, provider: _Provider) -> None:
    """The skill catalog names no reference or script file, so adding one rewrites no conversation's prompt cache."""
    config, runtime_paths = _make_config(tmp_path)
    skill = agent_workspace_root_path(runtime_paths.storage_root, "test_agent") / "skills" / "deploying"
    (skill / "references").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: deploying\ndescription: Use when deploying\n---\n\nSteps.\n", "utf-8")

    async def system_prompt_of_turn(prompt: str) -> str:
        with _no_memory():
            await ai_response(
                replace(make_turn_context("test_agent", session_id="session-1"), prompt=prompt),
                runtime_paths,
                config,
            )
        return system_text(provider.model.requests[-1].messages)

    first = await system_prompt_of_turn("First prompt")
    assert "<name>deploying</name>" in first
    (skill / "references" / "rollback.md").write_text("How to roll back.\n", encoding="utf-8")
    (skill / "scripts").mkdir()
    (skill / "scripts" / "deploy.sh").write_text("echo deploy\n", encoding="utf-8")
    assert await system_prompt_of_turn("Second prompt") == first


@dataclass
class _MemoryConversation:
    """One conversation of the test agent with file memory, whose MEMORY.md the system prompt inlines."""

    config: Config
    runtime_paths: RuntimePaths
    provider: _Provider
    memory_path: Path

    @classmethod
    def start(cls, tmp_path: Path, provider: _Provider) -> _MemoryConversation:
        config, runtime_paths = _make_config(tmp_path)
        config.memory.backend = "file"
        memory_path = agent_workspace_root_path(runtime_paths.storage_root, "test_agent") / "MEMORY.md"
        memory_path.parent.mkdir(parents=True, exist_ok=True)
        memory_path.write_text("# Memory\nFact one.\n", encoding="utf-8")
        return cls(config, runtime_paths, provider, memory_path)

    @property
    def snapshot(self) -> Path:
        [snapshot] = self.runtime_paths.storage_root.rglob("memory_entrypoint_snapshots/*.json")
        return snapshot

    async def system_prompt_of_turn(self, prompt: str, **turn: object) -> str:
        ctx = replace(make_turn_context("test_agent", session_id="session-1"), prompt=prompt, **turn)
        await ai_response(ctx, self.runtime_paths, self.config)
        return system_text(self.provider.model.requests[-1].messages)

    def add_after_idling(self, fact: str, idle_seconds: float) -> None:
        """Add ``fact`` to MEMORY.md and move the last request that sent the copy ``idle_seconds`` into the past."""
        with self.memory_path.open("a", encoding="utf-8") as memory_file:
            memory_file.write(f"{fact}\n")
        os.utime(self.snapshot, (time.time() - idle_seconds,) * 2)


@pytest.mark.asyncio
async def test_memory_md_reload_after_compaction_preserves_active_goal_enrichment(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    """Compaction refreshes file memory without changing the active goal's transient context."""
    conversation = _MemoryConversation.start(tmp_path, provider)
    # Keep each goal active without scripting the extra requests that pursue or complete it.
    conversation.config.defaults.max_model_calls_per_turn = 1
    objective = "Verify the report's totals."
    owner = OwnerRun(OwnerRunOption.GOAL, "$goal", objective=objective)

    first = await conversation.system_prompt_of_turn("First prompt", owner_run=owner)
    assert "Fact one." in first
    assert objective not in first
    assert GOAL_INSTRUCTIONS in goal_context(provider.model.requests[-1].messages)
    assert objective in goal_context(provider.model.requests[-1].messages)
    with conversation.memory_path.open("a", encoding="utf-8") as memory_file:
        memory_file.write("Fact two.\n")
    assert await conversation.system_prompt_of_turn("Second prompt", owner_run=owner) == first

    scope = _scope_context(conversation.config, conversation.runtime_paths)
    session = scope.session
    assert session is not None
    scope.storage.update_metadata(session, with_force_compaction)
    provider.model.turns.insert(0, answer("merged summary"))
    compacted_turn = await conversation.system_prompt_of_turn("Third prompt", owner_run=owner)
    assert any(is_compaction_summary(message) for message in provider.model.requests[-1].messages)
    assert "Fact two." in compacted_turn
    assert objective not in compacted_turn
    assert GOAL_INSTRUCTIONS in goal_context(provider.model.requests[-1].messages)
    assert objective in goal_context(provider.model.requests[-1].messages)

    with conversation.memory_path.open("a", encoding="utf-8") as memory_file:
        memory_file.write("Fact three.\n")
    assert await conversation.system_prompt_of_turn("Fourth prompt", owner_run=owner) == compacted_turn


@pytest.mark.asyncio
async def test_memory_md_stays_while_the_cache_may_be_warm_and_reloads_once_it_is_gone(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    """A conversation idle past the cache lifetime rewrites its cache anyway, so MEMORY.md loads again.

    The copy and the time of the last request that sent it are a file in the agent's state root, so a restart
    changes neither, and each such request restarts the idle time.
    """
    conversation = _MemoryConversation.start(tmp_path, provider)
    first = await conversation.system_prompt_of_turn("First prompt")
    assert "Fact one." in first
    assert conversation.snapshot.stat().st_mtime == pytest.approx(time.time(), abs=60)

    conversation.add_after_idling("Fact two.", 300)
    assert await conversation.system_prompt_of_turn("Second prompt") == first
    assert conversation.snapshot.stat().st_mtime == pytest.approx(time.time(), abs=60)

    conversation.add_after_idling("Fact three.", 400)
    assert "Fact three." in await conversation.system_prompt_of_turn("Third prompt")


@pytest.mark.asyncio
@pytest.mark.parametrize("meta", [None, MessageMeta(attempt_rewritten=True), MessageMeta(fallback_model="other")])
async def test_only_a_completed_unchanged_primary_request_stamps_the_copy(
    tmp_path: Path,
    provider: _Provider,
    meta: MessageMeta | None,
) -> None:
    conversation = _MemoryConversation.start(tmp_path, provider)
    first = await conversation.system_prompt_of_turn("First prompt")
    conversation.add_after_idling("Fact two.", 300)
    idle_since = conversation.snapshot.stat().st_mtime
    provider.model.turns[0] = (
        [] if meta is None else [TurnCompleted(message=Message(role="assistant", content="ok", meta=meta))]
    )
    assert await conversation.system_prompt_of_turn("Second prompt") == first
    assert conversation.snapshot.stat().st_mtime == idle_since


@pytest.mark.asyncio
async def test_a_turn_that_sends_another_preamble_leaves_the_copy_s_idle_time_alone(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    """A scheduled turn with its own history budget sends the current MEMORY.md, so it warms no cache of the copy.

    Had its request restarted the idle time, the next reply would keep a copy whose cache is long gone.
    """
    conversation = _MemoryConversation.start(tmp_path, provider)
    first = await conversation.system_prompt_of_turn("First prompt")

    conversation.add_after_idling("Fact two.", 4000)
    idle_since = conversation.snapshot.stat().st_mtime
    scheduled = await conversation.system_prompt_of_turn(
        "Scheduled prompt",
        scheduled_history_budget=ScheduledHistoryBudget(limit=0, source_event_id="$schedule"),
    )
    assert "Fact two." in scheduled
    assert conversation.snapshot.stat().st_mtime == idle_since

    after = await conversation.system_prompt_of_turn("Second prompt")
    assert "Fact two." in after
    assert after != first


@pytest.mark.asyncio
async def test_two_requesters_private_instances_keep_their_memory_copies_apart(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    """A private agent keeps each requester's MEMORY.md copy in that requester's state root, though they share a session."""
    config, runtime_paths = _make_config(tmp_path)
    config.agents["test_agent"].private = AgentPrivateConfig(per="user", root="data")
    config = bind_runtime_paths(config, runtime_paths)
    config.memory.backend = "file"

    async def system_prompt_of(requester: str, fact: str) -> str:
        identity = ToolExecutionIdentity(
            channel="matrix",
            agent_name="test_agent",
            requester_id=requester,
            room_id="!room:localhost",
            thread_id="$thread",
            resolved_thread_id="$thread",
            session_id="session-1",
        )
        runtime = resolve_agent_runtime("test_agent", config, runtime_paths, execution_identity=identity, create=True)
        assert runtime.workspace.file_memory_path is not None
        (runtime.workspace.file_memory_path / "MEMORY.md").write_text(f"# Memory\n{fact}\n", encoding="utf-8")
        ctx = make_turn_context("test_agent", session_id="session-1", requester_id=requester)
        await ai_response(replace(ctx, prompt="Hello", execution_identity=identity), runtime_paths, config)
        return system_text(provider.model.requests[-1].messages)

    assert "Alice is allergic to peanuts." in await system_prompt_of(
        "@alice:localhost",
        "Alice is allergic to peanuts.",
    )
    bob = await system_prompt_of("@bob:localhost", "Bob collects stamps.")
    assert "Bob collects stamps." in bob
    assert "Alice" not in bob
    alice_copy, bob_copy = sorted(
        runtime_paths.storage_root.rglob("memory_entrypoint_snapshots/*.json"),
        key=lambda path: "Bob" in path.read_text(encoding="utf-8"),
    )
    assert alice_copy.parent != bob_copy.parent
    assert "Alice" in alice_copy.read_text(encoding="utf-8")
    assert "Alice" not in bob_copy.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_an_agent_that_keeps_no_memory_copy_stamps_nothing(tmp_path: Path, provider: _Provider) -> None:
    """Only a run whose requests send a kept MEMORY.md copy touches a copy file after its requests complete."""
    with patch("mindroom.loop_hooks.stamp_entrypoint_snapshot") as stamp:
        await _three_turns(tmp_path, provider)

    assert len(provider.model.requests) == 3
    stamp.assert_not_called()


_SESSION_PREAMBLE = "[File memory entrypoint (agent)]\nStable MEMORY.md"


async def _three_turns(
    tmp_path: Path,
    provider: _Provider,
    *,
    model_prompts: dict[str, str] | None = None,
    timestamps: dict[str, int] | None = None,
) -> tuple[list[list[dict[str, object]]], Config, RuntimePaths]:
    """Reply to three prompts in one conversation and return each turn's request without its system message."""
    config, runtime_paths = _make_config(tmp_path, num_history_runs=10)
    config.timezone = "America/Los_Angeles"
    transient_by_prompt = {
        "First prompt": "turn context one",
        "Second prompt": "turn context two",
        "Third prompt": "turn context three",
    }

    async def memory_for(prompt: str, *_args: object, **_kwargs: object) -> MemoryPromptParts:
        return MemoryPromptParts(session_preamble=_SESSION_PREAMBLE, transient_turn_context=transient_by_prompt[prompt])

    requests: list[list[dict[str, object]]] = []
    with patch("mindroom.ai.build_memory_prompt_parts", new=AsyncMock(side_effect=memory_for)):
        for prompt in transient_by_prompt:
            await ai_response(
                replace(
                    make_turn_context(
                        "test_agent",
                        session_id="session-1",
                        requester_id="@alice:localhost" if timestamps is not None else None,
                    ),
                    prompt=prompt,
                    model_prompt=(model_prompts or {}).get(prompt),
                    current_timestamp_ms=(timestamps or {}).get(prompt),
                ),
                runtime_paths,
                config,
            )
            request = provider.model.requests[-1]
            assert _SESSION_PREAMBLE in system_text(request.messages)
            requests.append(
                [
                    {
                        "role": message.role,
                        "content": str(message.content),
                        "is_turn_context": message.is_turn_context,
                    }
                    for message in _after_prompt(request.messages)
                ],
            )
    return requests, config, runtime_paths


@pytest.mark.asyncio
async def test_each_turn_replays_its_previous_request_whole_and_keeps_turn_context_out_of_compaction(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    """Every request extends the previous turn's whole request, turn context included, as append-only caches need."""
    requests, config, runtime_paths = await _three_turns(tmp_path, provider)
    first_request, second_request, third_request = requests

    assert stable_serialize(first_request) == stable_serialize(second_request[: len(first_request)])
    assert stable_serialize(second_request) == stable_serialize(third_request[: len(second_request)])
    assert [message["content"] for message in third_request] == [
        "First prompt",
        render_transient_context(("turn context one",)),
        "ok",
        "Second prompt",
        render_transient_context(("turn context two",)),
        "ok",
        "Third prompt",
        render_transient_context(("turn context three",)),
    ]
    assert [message["is_turn_context"] for message in third_request[-2:]] == [False, True]

    storage = create_session_storage("test_agent", config, runtime_paths, execution_identity=None)
    persisted = storage.load_session("session-1")
    assert persisted is not None
    persisted_contents = [str(message.content) for run in persisted.runs for message in run.messages]
    assert persisted_contents == [
        "First prompt",
        render_transient_context(("turn context one",)),
        "ok",
        "Second prompt",
        render_transient_context(("turn context two",)),
        "ok",
        "Third prompt",
        render_transient_context(("turn context three",)),
        "ok",
    ]

    summary_input, included_runs, _ = build_summary_input(
        previous_summary=None,
        compacted_runs=persisted.runs,
        max_input_tokens=10_000,
        history_settings=_ALL_HISTORY_SETTINGS,
        token_estimator=quarter_tokens,
    )
    assert included_runs == persisted.runs
    assert "turn context" not in summary_input
    assert "First prompt" in summary_input
    assert "Third prompt" in summary_input


@pytest.mark.asyncio
async def test_prepare_agent_and_prompt_timestamps_current_turn_without_duplication(
    tmp_path: Path,
    provider: _Provider,
) -> None:
    requests, _config, _runtime = await _three_turns(
        tmp_path,
        provider,
        model_prompts={
            prompt: f"{prompt}\n\nAvailable attachment IDs: att_{index}. Use tool calls to inspect or process them."
            for index, prompt in enumerate(("First prompt", "Second prompt", "Third prompt"), start=1)
        },
        timestamps={
            "First prompt": 1_774_019_700_000,
            "Second prompt": 1_774_019_760_000,
            "Third prompt": 1_774_019_820_000,
        },
    )
    second_request, third_request = requests[1], requests[2]

    assert stable_serialize(second_request) == stable_serialize(third_request[: len(second_request)])
    assert third_request[-1] == {
        "role": "user",
        "content": render_transient_context(("turn context three",)),
        "is_turn_context": True,
    }
    assert third_request[-2]["content"] == (
        'Current message:\n<msg from="@alice:localhost" ts="2026-03-20 08:17 PDT"><![CDATA['
        "Third prompt\n\n"
        "Available attachment IDs: att_3. Use tool calls to inspect or process them.]]></msg>"
    )
    assert third_request[-2]["is_turn_context"] is False
