"""What a reply's run is sent, stores and shows once an approval lets it go on.

Each test pauses a real reply of the bot on a gated call, answers its cards in the journal, and lets the approval
continue the reply, with a scripted model and real session storage. It reads what the model was sent, what the store
holds, what the reply shows and which tools ran, so it holds however the run is set up again after the approval.
"""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from mindroom.agent_cli.cli_shell_window import STANDARD_CLI_NOTE
from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.agent_cli.shell_contract import current_agent_cli_shell_env
from mindroom.agent_loop import model_loop
from mindroom.agent_loop import run as loop_run
from mindroom.ai import ai_response
from mindroom.approval.execution import AgentApprovalExecution
from mindroom.approval.manager import get_approval_store
from mindroom.attachments.storage import register_bytes_attachment
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ToolApprovalConfig
from mindroom.config.models import CompactionConfig, ModelConfig
from mindroom.constants import subagent_sessions_dir
from mindroom.delegation.state import DelegationChild, child_execution_identity
from mindroom.dispatch_source import ScheduledHistoryBudget
from mindroom.event_journal.approval_calls import REPLY_STOPPED_REASON, BackgroundApprovalDecision, CallKey
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.helper_usage import get_helper_usage_owner, record_helper_usage
from mindroom.history.run_checkpoint import FAILED_TURN_NOTE, INTERRUPTED_CALL_RESULT
from mindroom.history.summary_message import is_compaction_summary
from mindroom.hooks.types import EnrichmentItem
from mindroom.llm.errors import ModelOutputLimitError, ProviderError, RateLimited
from mindroom.llm.media import Image, Video
from mindroom.llm.messages import Message, system_text
from mindroom.llm.provider import Capabilities, TurnCompleted, UsageReported
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import HelperUsage, MessageMetrics, RunMetrics, TokenCounts
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.media_inputs import MediaInputs
from mindroom.memory.functions import MemoryPromptParts
from mindroom.prompt_message_tags import render_msg_tag
from mindroom.reply_lifecycle import ReplyState
from mindroom.reply_presentation import decode_presentation
from mindroom.response_sources import ResponseSources
from mindroom.response_turn import PausedAnswer, PausedRun, TurnResume
from mindroom.run_metadata_keys import MATRIX_RESPONSE_EVENT_ID_METADATA_KEY, MATRIX_SOURCE_EVENT_IDS_METADATA_KEY
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.schema import quote_identifier
from mindroom.tool_jobs.instances import pin_background_tool_jobs, release_background_tool_jobs
from mindroom.tool_jobs.runtime import register_background_runtime
from mindroom.tool_system.authoring import Toolkit
from mindroom.turn_origin import TurnIntent
from tests.access_schema_support import with_responder_access
from tests.approval_card_helpers import wait_for_pending_card
from tests.approval_continuation_helpers import decided_calls, receipt_call_ids
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.fakes.summary_model import formatted_summary, summary_model
from tests.identity_helpers import persist_entity_accounts
from tests.minimal_agent_fixtures import (  # noqa: F401
    agent_cli_api,
    cli_window,
    install_scripted_shell,
    settled_receipt,
    shell_cli_owner,
)
from tests.response_runner_helpers import _envelope, _plain_request, _target
from tests.scripted_agent_helpers import PROBE_TOOL, raising, registered_probe_tools, registered_toolkit, stored_runs
from tests.streaming_metadata_helpers import ai_run
from tests.support.approvals import handle_card_response_for_test
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_inputs import message_origin
from tests.support.turn_mocks import install_model_providers, make_turn_context
from tests.test_reply_records_approvals import _approval_bot
from tests.test_reply_records_turns import _last_trace_events, _sent_bodies, _stop
from tests.tool_job_helpers import tool_job_runtime, wait_for_status
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from mindroom.agent_loop.model_loop import LoopHooks, LoopState
    from mindroom.bot import AgentBot
    from mindroom.event_journal.approval_cards import ApprovalCardView
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.reply_lifecycle import Reply
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.events import ToolTraceEntry
    from tests.tool_job_helpers import ProcessRuntime

pytestmark = pytest.mark.asyncio

_USER = "@user:localhost"
_SETTLE_SECONDS = 10


class _DeskTools(Toolkit):
    """``publish`` and ``announce`` wait for an approval, and ``ran`` keeps what they did."""

    ran: ClassVar[list[str]] = []
    # Runs inside a call, before it returns.
    during: ClassVar[Callable[[], Awaitable[None]] | None] = None

    def __init__(self) -> None:
        super().__init__(name="desk", tools=[self.publish, self.announce])

    async def publish(self, title: str) -> str:
        """Publish a page."""
        return await self._work(f"published {title}")

    async def announce(self, title: str) -> str:
        """Announce a page."""
        return await self._work(f"announced {title}")

    @classmethod
    async def _work(cls, done: str) -> str:
        cls.ran.append(done)
        if cls.during is not None:
            await cls.during()
        return done


class _PressTools(Toolkit):
    """Another toolkit that offers a ``publish`` of its own."""

    def __init__(self) -> None:
        super().__init__(name="press", tools=[self.publish])

    async def publish(self, title: str) -> str:
        """Publish a page."""
        return await _DeskTools._work(f"printed {title}")


class _AnnouncingDesk(Toolkit):
    """The desk without its ``publish``."""

    def __init__(self) -> None:
        super().__init__(name="desk", tools=[self.announce])

    async def announce(self, title: str) -> str:
        """Announce a page."""
        return await _DeskTools._work(f"announced {title}")


class _Shown(NamedTuple):
    """A reply as its records and its last message hold it; each call as its id, its entry's type and its failure."""

    state: ReplyState
    body: str
    trace: list[tuple[str | None, str, bool]]


@dataclass
class _Chat:
    """One conversation with ``general``, whose replies run as the response runner runs them."""

    bot: AgentBot
    model: ScriptedModel
    # The configured models by name, read at every build.
    providers: dict[str, ModelProvider]
    # What each approved run that failed raised to its approval.
    raised: list[BaseException]
    jobs: ProcessRuntime | None = None

    async def say(self, source: str = "$event", **request: Any) -> None:  # noqa: ANN401
        """Send one message and run its reply until it ends or waits for an approval."""
        journal = self.bot.journal_principal()
        if not await journal.is_pending(source):
            await journal.admit(_inbound(source, EventKind.MESSAGE, EventClass.ACTIONABLE))
        runner = unwrap_extracted_collaborator(self.bot._response_runner)
        message = _plain_request(_target(reply_to_event_id=source), source_event_id=source)
        await runner.generate_response(replace(message, **request))

    async def decide(self, **approved: bool) -> None:
        """Answer the reply's cards and run its continuation until it ends or waits again."""
        approvals = self.bot.journal_principal().approvals
        waiting = await approvals.approval_continuation_for_source("$event")
        assert waiting is not None
        assert {call.tool_call_id for call in waiting.calls} == set(approved)
        for call_id in (call.tool_call_id for call in waiting.calls):
            approve = approved[call_id]
            decided = await approvals.resolve_approval_call(
                CallKey(waiting.approval_id, waiting.generation, call_id),
                requested_status="approved" if approve else "denied",
                reason=None,
                metadata=ApprovalDecisionMetadata(resolved_by=_USER),
            )
            assert decided.recorded
        runner = unwrap_extracted_collaborator(self.bot._response_runner)
        await runner.handoff_approval_source("$event")
        await runner.inbox.wait_for_source_owned_inbox_responses()

    async def child_card(self) -> ApprovalCardView:
        """Wait for the child's own job to ask the requester about its call."""
        manager = get_approval_store()
        assert manager is not None
        assert manager.cards is not None
        card = await wait_for_pending_card(
            manager.cards.approvals,
            room_id=_target().room_id,
            card_event_id="$approval-card",
        )
        assert card.owner_kind == "job"
        assert await self.bot.journal_principal().approvals.approval_continuation_for_source("$event") is None
        return card

    async def decide_child(self, *, approved: bool = True) -> None:
        """Answer the child's card independently of the reply that started the job."""
        await self.child_card()
        manager = get_approval_store()
        assert manager is not None
        decision = await handle_card_response_for_test(
            manager,
            room_id=_target().room_id,
            sender_id=_USER,
            card_event_id="$approval-card",
            status="approved" if approved else "denied",
            authorize_responder=lambda _agent: True,
        )
        assert decision.recorded_status == ("approved" if approved else "denied")

    async def stop(self) -> None:
        """Stop the reply as its user does, and wait until it settled."""
        stopped = await _stop(self.bot, "$sent1", 5)
        await asyncio.wait_for(stopped, _SETTLE_SECONDS)

    def rows(self) -> list[RunRecord]:
        """Return the conversation's stored runs."""
        runs = stored_runs(self.bot.config, self.bot.runtime_paths, _target().session_id or "")
        return [run for run in runs if isinstance(run, RunRecord)]

    def only_child(self) -> DelegationChild:
        """Return the saved handle for the only child of the reply."""
        [handle] = subagent_sessions_dir(self.bot.runtime_paths).glob("*.json")
        return DelegationChild.from_dict(json.loads(handle.read_text())["child"])

    def last_request_text(self) -> str:
        """Return the last request's conversation, without its system prompt."""
        return "\n".join(text for _, text in _sent(self.model.requests[-1]))

    async def _reply(self) -> Reply:
        reply = await self.bot._reply_runtime.store.replies.for_sources(("$event",))
        assert reply is not None
        return reply

    @staticmethod
    def _trace(reply: Reply) -> list[ToolTraceEntry]:
        return [entry for part in decode_presentation(reply.presentation).segments for entry in part.tool_trace]

    async def trace(self) -> list[ToolTraceEntry]:
        """Return the entries in the reply's stored presentation."""
        return self._trace(await self._reply())

    async def wait_for_shown_denial(self, tool: str) -> None:
        """Wait for the last Matrix edit to show a denial while the work is still held."""
        async with asyncio.timeout(_SETTLE_SECONDS):
            while True:
                [call] = [entry for entry in _last_trace_events(self.bot) if entry["tool_name"] == tool]
                if call["type"] == "tool_call_completed":
                    assert call["is_error"] is True
                    assert call["result_preview"] == "Not approved by requester"
                    return
                await asyncio.sleep(0.01)

    async def shown(self) -> _Shown:
        """Return the reply as it shows now."""
        reply = await self._reply()
        trace = [(call.tool_call_id, call.type, bool(call.is_error)) for call in self._trace(reply)]
        return _Shown(reply.state, _sent_bodies(self.bot)[-1], trace)

    @staticmethod
    def blocked() -> tuple[Callable[[], Awaitable[None]], asyncio.Event, asyncio.Event]:
        """Return work that waits for cancellation, with signals for its start and exit."""
        started, ended = asyncio.Event(), asyncio.Event()

        async def hold() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                ended.set()

        return hold, started, ended


def _inbound(event_id: str, kind: EventKind, event_class: EventClass, **source: object) -> InboundEvent:
    return InboundEvent(
        event_id=event_id,
        room_id=_target().room_id,
        thread_id=None,
        kind=kind,
        event_class=event_class,
        sender=_USER,
        origin_server_ts=1,
        source=source,
    )


@asynccontextmanager
async def _chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *turns: list,
    child_jobs: bool = False,
) -> AsyncIterator[_Chat]:
    """Open a conversation whose model takes ``turns``, one per request; the desk's calls wait for an approval."""
    model = ScriptedModel(list(turns))
    providers: dict[str, ModelProvider] = {"default": model, "large": model}
    install_model_providers(monkeypatch, providers)
    monkeypatch.setattr(_DeskTools, "ran", [])
    monkeypatch.setattr(_DeskTools, "during", None)
    raised: list[BaseException] = []
    continue_run = AgentApprovalExecution.continue_run

    async def observed(self: AgentApprovalExecution, *args: Any, **kwargs: Any) -> object:  # noqa: ANN401
        try:
            return await continue_run(self, *args, **kwargs)
        except BaseException as error:
            raised.append(error)
            raise

    monkeypatch.setattr(AgentApprovalExecution, "continue_run", observed)
    with registered_toolkit("desk", _DeskTools), registered_probe_tools():
        async with _approval_bot(tmp_path, requires_human=True) as bot:
            bot.config.defaults.show_tool_calls = True
            bot.config.agents["general"].tools = ["desk", PROBE_TOOL]
            bot.config.models["large"] = ModelConfig(provider="openai", id="large-model")
            # Without background tool jobs, a gated call pauses the reply.
            bot.config.background_tool_jobs.enabled = False
            bot.config.tool_approval = ToolApprovalConfig.model_validate(
                {"rules": [{"match": name, "action": "require_approval"} for name in ("publish", "announce")]},
            )
            if not child_jobs:
                yield _Chat(bot, model, providers, raised)
                return
            bot.config.background_tool_jobs.enabled = True
            bot.config.background_tool_jobs.exclude_toolkits = ["desk"]
            paths = bot.runtime_paths
            instance = pin_background_tool_jobs(bot.config, paths)
            runtime = await tool_job_runtime(paths.storage_root)
            register_background_runtime(paths, runtime)
            try:
                yield _Chat(bot, model, providers, raised, runtime)
            finally:
                await runtime.shutdown()
                release_background_tool_jobs(paths, instance)


def _delegate() -> list:
    """Return the turn in which ``general`` asks ``helper`` for the work."""
    return calls(tool_call("run_subagent", "ask", agent_name="helper", task="Publish the notes."))


def _add_helper(chat: _Chat, *turns: list) -> ScriptedModel:
    """Let ``general`` delegate to ``helper``, which works at the same desk on a model that takes ``turns``."""
    config = chat.bot.config
    config.models["helper"] = ModelConfig(provider="openai", id="helper-model")
    config.agents["helper"] = AgentConfig(display_name="Helper", model="helper", tools=["desk", PROBE_TOOL])
    config.agents["general"].delegate_to = ["helper"]
    with_responder_access(config, "helper", users=[_USER])
    persist_entity_accounts(config, chat.bot.runtime_paths)
    model = ScriptedModel(list(turns))
    chat.providers["helper"] = model
    return model


def _helper_store(chat: _Chat) -> tuple[ConversationStore, str]:
    """Return where the one subagent the reply started stores its runs, and its conversation."""
    child = chat.only_child()
    identity = child_execution_identity(child)
    return create_session_storage("helper", chat.bot.config, chat.bot.runtime_paths, identity), child.session_id


def _helper_rows(chat: _Chat) -> list[RunRecord]:
    """Return the runs of the one subagent the reply started."""
    store, session_id = _helper_store(chat)
    return [run for run in store.list_runs(session_id) if isinstance(run, RunRecord)]


def _publish(content: str | None = "Publishing.") -> list:
    """Return a turn that asks for the approval of call ``one``."""
    return calls(tool_call("publish", "one", title="notes"), content=content)


def _assert_still_paused(chat: _Chat, paused: RunRecord) -> None:
    """Assert the store holds only ``paused``, as its pause left it, but for the link to the reply that shows it."""
    [row] = chat.rows()
    assert row.status is RunStatus.paused
    metadata = {
        key: value for key, value in (row.metadata or {}).items() if key != MATRIX_RESPONSE_EVENT_ID_METADATA_KEY
    }
    assert replace(row, metadata=metadata).to_dict() == paused.to_dict()


def _sent(request: ModelRequest) -> list[tuple[str, str]]:
    """Return the role and text of each message ``request`` sent after its system prompt."""
    return [(message.role, message.get_content_string()) for message in request.messages if message.role != "system"]


async def test_an_approved_and_a_denied_call_of_one_batch_each_reach_the_model_and_the_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The approved call runs and the denied one does not; the model reads both outcomes and the reply shows both ended."""
    batch = calls(
        tool_call("publish", "one", title="notes"),
        tool_call("announce", "two", title="notes"),
        content="Go.",
    )
    release, working = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        working.set()
        await release.wait()

    monkeypatch.setattr("mindroom.approval.continuation_runner.should_use_streaming", AsyncMock(return_value=True))
    async with _chat(tmp_path, monkeypatch, batch, answer("Published only.")) as chat:
        await chat.say()
        monkeypatch.setattr(_DeskTools, "during", hold)
        approval = asyncio.create_task(chat.decide(one=True, two=False))
        try:
            await asyncio.wait_for(working.wait(), _SETTLE_SECONDS)
            await chat.wait_for_shown_denial("announce")
        finally:
            release.set()
            await asyncio.wait_for(approval, _SETTLE_SECONDS)

        assert _DeskTools.ran == ["published notes"]
        paused, resumed = chat.model.requests
        assert _sent(resumed)[: len(_sent(paused))] == _sent(paused)
        assert _sent(resumed)[len(_sent(paused)) : -1] == [
            ("assistant", "Go."),
            ("tool", "published notes"),
            ("tool", "Not approved by requester"),
        ]
        assert receipt_call_ids(resumed) == ["one", "two"]
        [row] = chat.rows()
        assert row.status is RunStatus.completed
        assert [(tool.tool_call_id, tool.is_error) for tool in row.tools or ()] == [("one", False), ("two", True)]
        assert await chat.shown() == (
            ReplyState.COMPLETED,
            "Go.\n\n🔧 `publish` [1]\n\n🔧 `announce` [2]\n\nPublished only.",
            [("one", "tool_call_completed", False), ("two", "tool_call_completed", True)],
        )

        [denied] = [entry for entry in await chat.trace() if entry.tool_call_id == "two"]
        assert denied.result_preview == "Not approved by requester"


@pytest.mark.parametrize(
    ("before", "body"),
    [("Publishing.", "Publishing.\n\n🔧 `publish` [1]"), (None, "🔧 `publish` [1]")],
    ids=["text-before", "no-text"],
)
async def test_a_denied_call_the_model_answers_with_nothing_ends_the_reply_with_what_it_showed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before: str | None,
    body: str,
) -> None:
    """The call before the pause counts as output: no empty answer is retried and no notice is added."""
    async with _chat(tmp_path, monkeypatch, _publish(before), answer("")) as chat:
        await chat.say()
        await chat.decide(one=False)

        assert _DeskTools.ran == []
        assert len(chat.model.requests) == 2
        assert [row.status for row in chat.rows()] == [RunStatus.completed]
        assert await chat.shown() == (ReplyState.COMPLETED, body, [("one", "tool_call_completed", True)])


async def test_an_answer_the_run_hands_over_without_streaming_it_follows_the_text_before_the_pause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider that streams no text still ends the reply with its answer, once and after the earlier text."""
    whole = [
        UsageReported(MessageMetrics()),
        TurnCompleted(message=Message(role="assistant", content="All done."), stop_reason="end"),
    ]
    async with _chat(tmp_path, monkeypatch, _publish(), whole) as chat:
        await chat.say()
        await chat.decide(one=True)

        assert (await chat.shown()).body == "Publishing.\n\n🔧 `publish` [1]\n\nAll done."
        [row] = chat.rows()
        assert row.content == "Publishing.\n\nAll done."


async def test_the_run_stays_stored_as_paused_while_its_approved_call_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crash in the approved call finds the row its approval paused, not a checkpoint of the resumed run."""
    async with _chat(tmp_path, monkeypatch, _publish(), answer("Done.")) as chat:
        await chat.say()
        [paused] = chat.rows()
        during: list[RunRecord] = []

        async def read_rows() -> None:
            during.extend(chat.rows())

        monkeypatch.setattr(_DeskTools, "during", read_rows)
        await chat.decide(one=True)

        [row] = during
        assert row.to_dict() == paused.to_dict()
        assert row.status is RunStatus.paused
        # The finished run replaces that row under its own id.
        assert [(run.run_id, run.status) for run in chat.rows()] == [(paused.run_id, RunStatus.completed)]


async def test_a_captured_pause_cannot_resume_after_its_session_is_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resume that already holds the run must not execute if its session disappears before setup."""
    async with _chat(tmp_path, monkeypatch, _publish(), answer("Never requested.")) as chat:
        await chat.say()
        [row] = chat.rows()
        assert row.status is RunStatus.paused
        waiting = await chat.bot.journal_principal().approvals.approval_continuation_for_source("$event")
        assert waiting is not None
        approved = decided_calls(waiting.calls, {"one": True})
        config, paths = chat.bot.config, chat.bot.runtime_paths
        store = create_session_storage("general", config, paths, None)
        with store.transaction(write=True) as connection:
            connection.execute(
                f"DELETE FROM {quote_identifier(store.names.sessions)} WHERE session_id = ?",  # noqa: S608
                (row.session_id,),
            )
        paused = PausedRun(
            record=row,
            model=turn_model(config, paths, "general"),
            calls=approved,
            required_tool_names=("publish",),
            answer=PausedAnswer(text="Publishing."),
            replay_history=True,
        )
        turn = make_turn_context("general", session_id=row.session_id, run_id=row.run_id)
        result = await ai_response(turn, paths, config, resume=TurnResume(paused=paused))

    assert result.failed is not None
    assert str(result.failed.reply.error) == "Paused run's session is no longer available"
    assert _DeskTools.ran == []
    assert len(chat.model.requests) == 1


_FAILURES = {
    "rate-limit": (RateLimited("Slow down.", provider="Synthetic"), "Rate limit reached", True),
    "output-limit": (ModelOutputLimitError("The answer was cut off."), "The answer was cut off.", True),
    "unexpected": (ValueError("The desk is on fire."), "The desk is on fire.", False),
}


@pytest.mark.parametrize("failure", _FAILURES)
async def test_a_failure_after_the_approved_call_ends_the_reply_with_its_note_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """The approval gets the run's own exception, and the reply shows what it showed before, then one error note.

    A recoverable failure keeps native history. An unexpected failure stores an interrupted replay.
    """
    error, note, recoverable = _FAILURES[failure]
    async with _chat(tmp_path, monkeypatch, _publish(), [raising(error)]) as chat:
        await chat.say()
        await chat.decide(one=True)

        assert chat.raised == [error]
        assert _DeskTools.ran == ["published notes"]
        state, body, trace = await chat.shown()
        assert (state, trace) == (ReplyState.FAILED, [("one", "tool_call_completed", False)])
        before, _, after = body.partition("Publishing.\n\n🔧 `publish` [1]\n\n")
        assert before == ""
        assert after.count(note) == 1
        assert "Publishing." not in after
        assert "\n" not in after
        [row] = chat.rows()
        assert row.status is RunStatus.completed
        if recoverable:
            assert [tool.result for tool in row.tools or ()] == ["published notes"]
            assert row.content == "Publishing."
            assert row.messages[-1].content == FAILED_TURN_NOTE
        else:
            assert (row.content or "").count("Publishing.") == 1
            assert "published notes" in (row.content or "")
            assert str(error) not in (row.content or "")


@pytest.mark.parametrize("change", ["toolkit-removed", "call-moved", "model-gone"])
async def test_an_approved_run_that_cannot_be_set_up_runs_nothing_and_stays_stored_as_paused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """The desk was taken from the agent, another toolkit offers its call now, or its model cannot be built."""
    async with _chat(tmp_path, monkeypatch, _publish(), answer("Never sent.")) as chat:
        await chat.say()
        [paused] = chat.rows()
        if change == "call-moved":
            chat.bot.config.agents["general"].tools = ["desk", "press"]
            with registered_toolkit("press", _PressTools), registered_toolkit("desk", _AnnouncingDesk):
                await chat.decide(one=True)
        else:
            if change == "toolkit-removed":
                chat.bot.config.agents["general"].tools = [PROBE_TOOL]
            else:
                chat.providers.clear()
            await chat.decide(one=True)

        assert len(chat.raised) == 1
        assert _DeskTools.ran == []
        assert len(chat.model.requests) == 1
        _assert_still_paused(chat, paused)
        assert (await chat.shown()).state is ReplyState.FAILED


async def test_a_stop_while_the_agent_is_built_again_leaves_the_run_stored_as_paused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that never went on is not recorded as one that did."""
    building, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    build = _DeskTools.__init__

    def held_build(self: _DeskTools) -> None:
        loop.call_soon_threadsafe(building.set)
        release.wait(_SETTLE_SECONDS)
        build(self)

    async with _chat(tmp_path, monkeypatch, _publish(), answer("Never sent.")) as chat:
        await chat.say()
        [paused] = chat.rows()
        monkeypatch.setattr(_DeskTools, "__init__", held_build)
        approval = asyncio.create_task(chat.decide(one=True))
        try:
            await asyncio.wait_for(building.wait(), _SETTLE_SECONDS)
            stopping = await _stop(chat.bot, "$sent1", 5)
        finally:
            release.set()
        await asyncio.wait_for(stopping, _SETTLE_SECONDS)
        await approval

        assert _DeskTools.ran == []
        assert len(chat.model.requests) == 1
        _assert_still_paused(chat, paused)
        assert (await chat.shown()).state is ReplyState.CANCELLED


async def test_a_shutdown_in_an_approved_run_stores_only_the_run_s_own_cancelled_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The process stops while the model answers: no turn record joins the run's row, and the message stays to answer."""
    hold, answering, _ = _Chat.blocked()

    async with _chat(tmp_path, monkeypatch, _publish(), [Await(hold)]) as chat:
        await chat.say()
        [paused] = chat.rows()
        approval = asyncio.create_task(chat.decide(one=True))
        await asyncio.wait_for(answering.wait(), _SETTLE_SECONDS)
        unwrap_extracted_collaborator(chat.bot._response_runner).inbox.begin_process_shutdown()
        await asyncio.wait({approval}, timeout=_SETTLE_SECONDS)
        assert approval.done()

        assert [type(error) for error in chat.raised] == [asyncio.CancelledError]
        [row] = chat.rows()
        assert (row.run_id, row.status) == (paused.run_id, RunStatus.cancelled)
        assert [tool.result for tool in row.tools or ()] == ["published notes"]
        assert await chat.bot.journal_principal().is_pending("$event")


@pytest.mark.parametrize("subagent", [False, True], ids=["reply", "subagent"])
async def test_a_switch_in_the_gated_batch_continues_on_the_new_model_after_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    subagent: bool,
) -> None:
    """A switch that finished before the pause still stops the batch after its last call is approved."""
    switch = tool_call("thread_model", "switch", action="switch", model_name="large", when="after-toolcall")
    batch = calls(switch, tool_call("publish", "one", title="notes"))
    turns = [_delegate(), answer("The helper published.")] if subagent else [batch]
    async with _chat(tmp_path, monkeypatch, *turns, child_jobs=subagent) as chat:
        large = chat.providers["large"] = ScriptedModel([answer("Published on large.")])
        if subagent:
            old = _add_helper(chat, batch)
            chat.bot.config.agents["helper"].tools = ["desk", PROBE_TOOL, "thread_model"]
        else:
            old = chat.model
            chat.bot.config.agents["general"].max_model_calls_per_turn = 2
        if subagent:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(chat.say())
                await chat.decide_child()
        else:
            await chat.say()
            await chat.decide(one=True)

        assert _DeskTools.ran == ["published notes"]
        assert len(old.requests) == len(large.requests) == 1
        shown = await chat.shown()
        assert shown.state is ReplyState.COMPLETED
        if subagent:
            assert "Published on large." in chat.last_request_text()
            assert shown.body.endswith("The helper published.")
        else:
            assert shown.body.endswith("Published on large.")


_SWITCH = tool_call("thread_model", "switch", action="switch", model_name="large", when="after-toolcall")


@pytest.mark.parametrize("follow_up", ["goal", "switch"])
async def test_a_new_attempt_after_approval_keeps_the_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    follow_up: str,
) -> None:
    """The fresh attempt takes the stored model input, not the Matrix envelope's body."""
    goal = follow_up == "goal"
    before = (
        [calls(tool_call("start_goal", "one", goal="Describe the photo."))] if goal else [_publish(), calls(_SWITCH)]
    )
    after = [calls(tool_call("complete_goal", "finish", status="achieved"))] if goal else []

    async def prompt_parts(*_args: object, recall: bool = True, **_kwargs: object) -> MemoryPromptParts:
        return MemoryPromptParts(transient_turn_context="Recall: keep reports short." if recall else "")

    recall = AsyncMock(side_effect=prompt_parts)
    monkeypatch.setattr("mindroom.ai.build_memory_prompt_parts", recall)
    photo = Image(url="https://example.test/photo.png", id="att_photo")
    async with _chat(tmp_path, monkeypatch, *before, *after, answer("Done.")) as chat:
        chat.bot.config.agents["general"].tools = ["desk", PROBE_TOOL, "thread_model"]
        target = _target()
        clip = register_bytes_attachment(
            chat.bot.storage_path,
            b"original clip",
            kind="video",
            mime_type="video/mp4",
            attachment_id="att_clip",
            filename="clip.mp4",
            room_id=target.room_id,
            thread_id=target.resolved_thread_id,
            sender=_USER,
        )
        assert clip is not None
        video = Video(filepath=str(clip.local_path), id=clip.attachment_id)
        await chat.say(
            prompt="Describe this photo.",
            model_prompt="Describe this photo.\n\nAttachment: photo.png (att_photo)",
            member_display_names={_USER: "Riley"},
            media=MediaInputs(images=(photo,), videos=(video,)),
            attachment_ids=(clip.attachment_id,),
            transient_enrichment_items=(EnrichmentItem(key="room_note", text="Room: field notes."),),
        )
        assert any(video in (message.videos or ()) for message in chat.model.requests[0].messages)
        clip.local_path.write_bytes(b"replaced clip")
        await chat.decide(one=True)

        assert (await chat.shown()).state is ReplyState.COMPLETED
        request = chat.model.requests[len(before)]
        current = [message for message in request.messages if message.role == "user" and not message.from_history]
        [prompt] = [message for message in current if "Describe this photo." in message.get_content_string()]
        assert [image.id for message in request.messages for image in message.images or ()] == [photo.id]
        assert not any(message.videos for message in request.messages)
        text = prompt.get_content_string()
        assert text.count("<msg ") == text.count("</msg>") == 1
        assert 'display_name="Riley"' in text
        assert "Attachment: photo.png (att_photo)" in text
        if not goal:
            notice = request.messages[request.messages.index(prompt) + 2]
            assert notice.meta.runtime_event == "attempt"
            assert "You are `large`: continue the same task now" in notice.get_content_string()
        for item in ("Room: field notes.", "Recall: keep reports short."):
            assert sum(message.get_content_string().count(item) for message in request.messages) == 1
        assert [call.kwargs.get("recall", True) for call in recall.await_args_list] == [True, False]


@pytest.mark.parametrize("first_approved", [False, True], ids=["fresh-first-switch", "approved-first-switch"])
@pytest.mark.parametrize("follow_up", ["goal", "switch"])
async def test_a_later_approval_replaces_the_previous_switch_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    first_approved: bool,
    follow_up: str,
) -> None:
    """Only the current switch can direct the next attempt; a heading the user typed stays in their request."""
    heading = "[SYSTEM NOTICE - MODEL SWITCH TOOL CALL COMPLETED]"
    prompt = f"Describe this heading:\n\n{heading}"
    note = "Attachment: field notes."
    before = [_publish()] if first_approved else []
    if follow_up == "goal":
        second_pause = calls(tool_call("start_goal", "two", goal="Describe the heading."))
        after = [calls(tool_call("complete_goal", "finish", status="achieved"))]
    else:
        second_pause = calls(tool_call("publish", "two", title="more notes"))
        after = [calls(tool_call("thread_model", "back", action="switch", model_name="default", when="after-toolcall"))]
    async with _chat(tmp_path, monkeypatch, *before, calls(_SWITCH), second_pause, *after, answer("Done.")) as chat:
        chat.bot.config.agents["general"].tools = ["desk", PROBE_TOOL, "thread_model"]
        await chat.say(prompt=prompt, model_prompt=f"{prompt}\n\n{note}", current_timestamp_ms=1_700_000_000_000)
        if first_approved:
            await chat.decide(one=True)
        first, paused = chat.model.requests[0], chat.model.requests[-1]
        [original] = [m for m in first.messages if m.role == "user" and not m.is_turn_context]
        [restored, notice] = [m for m in paused.messages if m.role == "user" and not m.from_history]
        assert restored.content == original.content
        assert notice.meta.runtime_event == "attempt"
        assert "You are `large`: continue the same task now" in notice.get_content_string()
        await chat.decide(two=True)

        assert (await chat.shown()).state is ReplyState.COMPLETED
        final_request = chat.model.requests[-1 if follow_up == "switch" else -2]
        user = [m for m in final_request.messages if m.role == "user" and not m.from_history]
        [current] = [m for m in user if not m.is_turn_context]
        assert current.content == original.content
        notices = [m for m in user if m.meta.runtime_event == "attempt"]
        if follow_up == "switch":
            [notice] = notices
            assert notice.get_content_string().count(heading) == 1
            assert "You are `default`: continue the same task now" in notice.get_content_string()
            assert "You are `large`: continue the same task now" not in notice.get_content_string()
        else:
            assert not notices


async def test_model_switch_after_approval_keeps_the_relay_author(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The persisted tag attributes the relayed request to its author, not the approver."""
    async with _chat(tmp_path, monkeypatch, _publish(), calls(_SWITCH), answer("Done.")) as chat:
        chat.bot.config.agents["general"].tools = ["desk", PROBE_TOOL, "thread_model"]
        relay = "@mindroom_helper:localhost"
        envelope = _envelope(_target(reply_to_event_id="$event"))
        await chat.say(
            prompt="A relayed request.",
            response_envelope=replace(
                envelope,
                origin=message_origin(sender_id=relay, requester_id=_USER, sender_entity_name="helper"),
            ),
        )
        await chat.decide(one=True)
        current, notice = chat.model.requests[-1].messages[-2:]
        assert f'from="{relay}"' in current.get_content_string()
        assert notice.meta.runtime_event == "attempt"


async def test_a_switch_after_approval_does_not_repeat_a_folded_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A folded prompt and its media stay summarized in the next attempt."""
    prompt = "Describe the field notes."
    photo = Image(url="https://example.test/field.png")
    compact = calls(tool_call("compact_context", "compact"))
    summarize = AsyncMock(return_value=formatted_summary("The field notes were reviewed."))
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", summarize)
    async with _chat(tmp_path, monkeypatch, compact, _publish(), calls(_SWITCH), answer("Done.")) as chat:
        config = chat.bot.config
        config.agents["general"].tools = ["desk", PROBE_TOOL, "thread_model", "compact_context"]
        config.defaults.compaction = CompactionConfig(enabled=True, model="summary", reserve_tokens=500)
        config.models["summary"] = ModelConfig(provider="openai", id="summary-model", context_window=100_000)
        chat.providers["summary"] = summary_model()
        envelope = _envelope(_target(reply_to_event_id="$event"))
        await chat.say(
            prompt=prompt,
            media=MediaInputs(images=(photo,)),
            response_envelope=replace(
                envelope,
                body=prompt,
                origin=replace(envelope.origin, intent=TurnIntent.JOB_FOLLOW_UP),
            ),
        )
        [paused] = chat.rows()
        assert any(is_compaction_summary(message) for message in chat.model.requests[1].messages)
        assert not any(message.images for message in paused.messages)
        await chat.decide(one=True)

        request = chat.model.requests[-1]
        assert "The field notes were reviewed." in chat.last_request_text()
        assert prompt not in chat.last_request_text()
        assert not any(message.images for message in request.messages)
        [stand_in] = [m for m in request.messages if m.role == "user" and not m.from_history and not m.is_turn_context]
        assert "[SYSTEM NOTICE - HISTORY COMPACTED]" in stand_in.get_content_string()
        assert "<msg" not in stand_in.get_content_string()
        assert request.messages[-1].meta.runtime_event == "attempt"


async def test_a_switch_without_approval_does_not_retag_coalesced_messages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A switch notice does not wrap an already structured prompt in another tag."""
    block = f'<msg from="{_USER}"><![CDATA[One.]]></msg>\n<msg from="{_USER}"><![CDATA[Two.]]></msg>'
    async with _chat(tmp_path, monkeypatch, calls(_SWITCH), answer("Done.")) as chat:
        chat.bot.config.agents["general"].tools = ["desk", PROBE_TOOL, "thread_model"]
        await chat.say(prompt=block, current_prompt_is_structured=True)
        current, notice = chat.model.requests[-1].messages[-2:]
        assert current.get_content_string() == f"Current message:\n{block}"
        assert notice.meta.runtime_event == "attempt"
        assert "MODEL SWITCH TOOL CALL COMPLETED" in notice.get_content_string()


async def test_a_denial_closes_the_pending_call_even_when_its_id_was_reused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first call stays successful and the second shows the denial."""
    earlier = calls(tool_call("read_file", "one", path="notes"))
    async with _chat(tmp_path, monkeypatch, earlier, _publish(), answer("Not published.")) as chat:
        await chat.say()
        await chat.decide(one=False)

        assert _DeskTools.ran == []
        first, denied = await chat.trace()
        assert (first.tool_call_id, first.type, first.is_error) == ("one", "tool_call_completed", False)
        assert (denied.tool_call_id, denied.type, denied.is_error) == ("one", "tool_call_completed", True)
        assert denied.result_preview == "Not approved by requester"


async def test_a_second_pause_goes_on_from_the_first_and_shows_everything_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A denied call stays ended while the next one waits; the reply ends with each text and call once, in order."""
    batch = calls(
        tool_call("read_file", "free", path="notes"),
        tool_call("announce", "two", title="notes"),
        content="Announcing.",
    )
    async with _chat(tmp_path, monkeypatch, _publish(), batch, answer("Done.")) as chat:
        await chat.say()
        [paused] = chat.rows()
        await chat.decide(one=False)

        earlier = "Publishing.\n\n🔧 `publish` [1]\n\nAnnouncing.\n\n🔧 `read_file` [2]\n\n🔧 `announce` [3]"
        ended = [("one", "tool_call_completed", True), ("free", "tool_call_completed", False)]
        assert await chat.shown() == (
            ReplyState.PAUSED,
            f"{earlier} ⏳",
            [*ended, ("two", "tool_call_started", False)],
        )
        assert [(row.run_id, row.status) for row in chat.rows()] == [(paused.run_id, RunStatus.paused)]

        await chat.decide(two=True)

        assert _DeskTools.ran == ["announced notes"]
        _first, second, third = chat.model.requests
        assert third.messages[: len(second.messages)] == second.messages
        assert receipt_call_ids(third) == ["one", "two"]
        assert await chat.shown() == (
            ReplyState.COMPLETED,
            f"{earlier}\n\nDone.",
            [*ended, ("two", "tool_call_completed", False)],
        )
        assert [(row.run_id, row.status) for row in chat.rows()] == [(paused.run_id, RunStatus.completed)]


async def test_an_approved_run_goes_on_from_the_request_that_paused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What changed while it waited stays out of it: its prompt, its model, and its memories.

    Its request extends the paused one unchanged, on a route that holds a conversation's system prompt too.
    """
    recall = AsyncMock(return_value=MemoryPromptParts(transient_turn_context="Reports stay short."))
    monkeypatch.setattr("mindroom.ai.build_memory_prompt_parts", recall)
    async with _chat(tmp_path, monkeypatch, answer("Earlier."), _publish(), answer("Done.")) as chat:
        chat.model.capabilities = Capabilities(system_updates=lambda _request: True)
        await chat.say("$earlier")
        await chat.say()
        recalled = recall.await_count
        chat.bot.config.agents["general"].role = "Someone else by now."
        chat.bot.config.agents["general"].model = "large"
        chat.providers["large"] = ScriptedModel([])
        await chat.decide(one=True)

        assert (await chat.shown()).state is ReplyState.COMPLETED
        assert recall.await_count == recalled
        _earlier, paused, resumed = chat.model.requests
        assert resumed.messages[: len(paused.messages)] == paused.messages
        assert ("assistant", "Earlier.") in _sent(resumed)
        assert [message.role for message in resumed.messages[len(paused.messages) :]] == ["assistant", "tool", "user"]
        # The held prompt is the paused request's: read, never replaced by the resumed run's.
        assert resumed.prompt_hold == paused.prompt_hold is not None
        assert (paused.prompt_hold_pin, resumed.prompt_hold_pin) == (None, [])


async def _delete(chat: _Chat, event_id: str) -> None:
    journal = chat.bot.journal_principal()
    deletion = f"$deletion-{event_id}"
    await journal.admit(
        _inbound(deletion, EventKind.REDACTION, EventClass.CONTEXT_ONLY, redacts=event_id),
        ProjectedEvent(
            event_id=deletion,
            room_id=_target().room_id,
            thread_id=None,
            sender=_USER,
            origin_server_ts=2,
            content={},
            redacts_event_id=event_id,
        ),
    )


async def test_approval_blanks_deleted_messages_without_cutting_until_the_next_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resume keeps the paused request but blanks a deleted prompt and an event it only read."""
    context = [
        ResolvedVisibleMessage.synthetic(sender=_USER, body=body, event_id=event_id)
        for event_id, body in [("$context", "Read, then deleted."), ("$kept", "Context that stays.")]
    ]
    turns = [answer("Earlier answer."), _publish(), answer("Done."), answer("Next.")]
    async with _chat(tmp_path, monkeypatch, *turns) as chat:
        await chat.say("$earlier", prompt="Answered, then deleted.")
        await chat.say(thread_history=context)
        await _delete(chat, "$earlier")
        await _delete(chat, "$context")
        await chat.decide(one=True)

        _, paused, resumed = chat.model.requests
        expected = [message.to_dict() for message in paused.messages]
        for message in expected:
            if message["role"] == "user" and isinstance(content := message.get("content"), str):
                if 'event_id="$context"' in content:
                    start, _, _ = content.partition("<![CDATA[")
                    message["content"] = f"{start}<![CDATA[[message deleted]]]></msg>"
                elif 'event_id="$earlier"' in content:
                    message["content"] = content.replace("Answered, then deleted.", "[message deleted]")
        assert sum(str(message.get("content", "")).count("[message deleted]") for message in expected) == 2
        assert [message.to_dict() for message in resumed.messages[: len(expected)]] == expected
        assert ("assistant", "Earlier answer.") in _sent(resumed)
        assert "Context that stays." in chat.last_request_text()

        await chat.say("$next")
        assert "Earlier answer." not in chat.last_request_text()
        assert "[message deleted]" not in chat.last_request_text()
        assert len(chat.rows()) == 1


async def test_approval_keeps_the_selection_after_its_question_is_deleted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The waiting prompt's tag names the question, not the person's selection."""
    async with _chat(tmp_path, monkeypatch, _publish(), answer("Done.")) as chat:
        envelope = _envelope(_target(reply_to_event_id="$question"), source_event_id="$event")
        await chat.say(prompt="Use the larger print.", response_envelope=envelope)
        [paused] = chat.model.requests
        [prompt] = [message for message in paused.messages if 'event_id="$question"' in message.get_content_string()]
        assert "Use the larger print." in prompt.get_content_string()
        await _delete(chat, "$question")
        await chat.decide(one=True)

        assert (await chat.shown()).state is ReplyState.COMPLETED
        _, resumed = chat.model.requests
        assert resumed.messages[paused.messages.index(prompt)] == prompt


@pytest.mark.parametrize("caption", ["Photo to delete.", "[message deleted]"])
async def test_approval_blanks_a_coalesced_message_and_drops_its_media(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caption: str,
) -> None:
    """Deleting the older source leaves the approval and the other source's words intact, whatever its caption said."""
    photo = Image(url="https://example.test/photo.png")
    older = render_msg_tag(sender=_USER, body=caption, event_id="$photo")
    latest = render_msg_tag(sender=_USER, body="Keep my words.", event_id="$event")
    async with _chat(tmp_path, monkeypatch, _publish(), answer("Done.")) as chat:
        sources = ("$event", "$photo")
        await chat.bot.journal_principal().admit(_inbound("$photo", EventKind.MESSAGE, EventClass.ACTIONABLE))
        await chat.say(
            prompt=f"{older}\n{latest}",
            current_prompt_is_structured=True,
            sources=ResponseSources(pending_event_ids=sources, logical_source_event_ids=sources),
            matrix_run_metadata={MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: list(sources)},
            media=MediaInputs(images=(photo,)),
        )
        await _delete(chat, "$photo")
        await chat.decide(one=True)

        paused, resumed = chat.model.requests
        [prompt] = [message for message in paused.messages if message.images]
        assert prompt.images == (photo,)
        assert resumed.messages[paused.messages.index(prompt)] == replace(
            prompt,
            content=prompt.get_content_string().replace(caption, "[message deleted]"),
            images=None,
        )
        assert (await chat.shown()).state is ReplyState.COMPLETED


async def test_a_model_switch_after_approval_does_not_restore_deleted_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A switched model takes the blanked input from the store too."""
    async with _chat(tmp_path, monkeypatch, _publish(), calls(_SWITCH), answer("Done.")) as chat:
        chat.bot.config.agents["general"].tools = ["desk", PROBE_TOOL, "thread_model"]
        context = ResolvedVisibleMessage.synthetic(sender=_USER, body="Delete these words.", event_id="$context")
        await chat.say(thread_history=[context])
        assert "Delete these words." in chat.last_request_text()
        await _delete(chat, "$context")
        await chat.decide(one=True)

        assert len(chat.model.requests) == 3
        assert "Delete these words." not in chat.last_request_text()
        assert "[message deleted]" in chat.last_request_text()


def _shell(call_id: str) -> list:
    """Return a turn whose shell command calls the calculator through `mindroom-agent`."""
    return calls(tool_call("run_shell_command", call_id, args="mindroom-agent tools call calculator calculate"))


def _script_shell(chat: _Chat, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give both agents a calculator, and a shell whose command reaches it as `mindroom-agent` does, or says it cannot."""
    registry = chat.bot.orchestrator.agent_cli_registry
    for agent in chat.bot.config.agents.values():
        agent.tools = ["desk", "shell", "calculator"]

    async def shell(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        if current_agent_cli_shell_env() is None:
            return "mindroom-agent cannot reach this reply"
        owner = shell_cli_owner(registry)
        operation = ToolCallOperation(
            operation="tools.call",
            call_id=uuid4(),
            toolkit="calculator",
            function="calculate",
            arguments={"action": "add", "a": 2, "b": 3},
        )
        queued = await owner.operation(window=cli_window(), operation=operation)
        return str((await settled_receipt(owner, queued["call_id"]))["status"])

    install_scripted_shell(monkeypatch, shell)


def _tool_results(request: ModelRequest) -> dict[str | None, str]:
    return {m.tool_call_id: m.get_content_string() for m in request.messages if m.role == "tool"}


@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("runs", ["reply", "subagent"])
async def test_a_shell_command_after_an_approval_still_calls_mindroom_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runs: str,
) -> None:
    """The stored system prompt offers `mindroom-agent` in the shell, so it works before the pause and after it."""
    turns = [_shell("before"), _publish(), _shell("after"), answer("Done.")]
    reply = turns if runs == "reply" else [_delegate(), answer("The helper published.")]
    async with _chat(tmp_path, monkeypatch, *reply, child_jobs=runs == "subagent") as chat:
        helper = _add_helper(chat, *([] if runs == "reply" else turns))
        _script_shell(chat, monkeypatch)
        if runs == "subagent":
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(chat.say())
                await chat.decide_child()
        else:
            await chat.say()
            await chat.decide(one=True)

        *_, last = (chat.model if runs == "reply" else helper).requests
        assert STANDARD_CLI_NOTE in system_text(last.messages)
        results = _tool_results(last)
        assert results["before"] == "completed"
        assert results["after"] == "completed"


@pytest.mark.parametrize("limit", [0, 2])
async def test_a_schedule_s_history_limit_holds_for_the_request_its_approval_sends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
) -> None:
    """The request keeps the scheduled cap after its pause, including a cap of zero."""
    earlier = [answer(f"Answer {number}.") for number in range(3)]
    async with _chat(tmp_path, monkeypatch, *earlier, _publish(), answer("Done.")) as chat:
        for number in range(3):
            await chat.say(f"$earlier{number}")
        await chat.say(scheduled_history_budget=ScheduledHistoryBudget(limit=limit, source_event_id="$event"))
        await chat.decide(one=True)

        *_, paused, resumed = chat.model.requests
        assert len(_sent(paused)) == limit + 1
        assert _sent(resumed)[: limit + 2] == [*_sent(paused), ("assistant", "Publishing.")]


async def test_the_reply_after_a_stopped_approved_run_knows_what_the_run_did(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The user stops the reply while the model answers, after the approved call finished."""
    hold, answering, _ = _Chat.blocked()

    async with _chat(tmp_path, monkeypatch, _publish(), [Await(hold)], answer("Next.")) as chat:
        await chat.say()
        approval = asyncio.create_task(chat.decide(one=True))
        await asyncio.wait_for(answering.wait(), _SETTLE_SECONDS)
        await chat.stop()
        await approval
        assert _DeskTools.ran == ["published notes"]
        assert (await chat.shown()).state is ReplyState.CANCELLED

        await chat.say("$next")

        assert "published notes" in chat.last_request_text()


async def test_only_the_fresh_reply_publishes_a_compaction_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rebuilding an approved request restores history; it does not plan a new request."""
    async with _chat(tmp_path, monkeypatch, answer("Earlier."), _publish(), answer("Done.")) as chat:
        await chat.say("$earlier")
        fresh = ai_run(chat.bot.client.room_send.await_args.kwargs["content"])
        assert fresh is not None
        assert "compaction" in fresh

        await chat.say()
        await chat.decide(one=True)
        assert (await chat.shown()).state is ReplyState.COMPLETED
        resumed = ai_run(chat.bot.client.room_send.await_args.kwargs["content"])
        assert resumed is not None
        assert "compaction" not in resumed
        assert resumed["prepared_context"]["tokens"] > 0


@pytest.mark.parametrize("resumed", [False, True], ids=["fresh", "after-approval"])
async def test_a_hook_failure_before_dispatch_leaves_the_unrun_call_out_of_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    resumed: bool,
) -> None:
    """A recorded tool request is not a completion if the hook raised before dispatch."""
    after_turn = model_loop._after_turn

    async def fail_before_dispatch(hooks: LoopHooks, state: LoopState, request: ModelRequest, message: Message) -> None:
        await after_turn(hooks, state, request, message)
        if any(call["id"] == "free" for call in message.tool_calls or ()):
            msg = "The hook failed."
            raise ValueError(msg)

    monkeypatch.setattr(model_loop, "_after_turn", fail_before_dispatch)
    reading = calls(tool_call("read_file", "free", path="notes"), content="Reading.")
    turns = [_publish(), reading, answer("Next.")] if resumed else [reading, answer("Next.")]
    async with _chat(tmp_path, monkeypatch, *turns) as chat:
        await chat.say()
        if resumed:
            await chat.decide(one=True)

        assert "The hook failed." in (await chat.shown()).body
        [row] = chat.rows()
        assert "Reading." in (row.content or "")
        assert "read_file" not in (row.content or "")
        await chat.say("$next")
        history = chat.last_request_text()
        assert "Reading." in history
        assert "read_file" not in history
        if resumed:
            assert "published notes" in history


@pytest.mark.parametrize("during_connect", [False, True], ids=["model-failure", "connect-failure"])
async def test_a_denial_remains_the_call_result_after_an_unexpected_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    during_connect: bool,
) -> None:
    """The saved row and the next request distinguish a denial from a tool that ran and failed."""
    batch = calls(tool_call("publish", "one", title="notes"), tool_call("announce", "two", title="notes"))
    error = ValueError("The desk is on fire.")
    turns = [] if during_connect else [[raising(error)]]
    async with _chat(tmp_path, monkeypatch, batch, *turns, answer("Next.")) as chat:
        await chat.say()
        with monkeypatch.context() as resume:
            if during_connect:
                resume.setattr(loop_run, "connect_toolkits", AsyncMock(side_effect=error))
            await chat.decide(one=False, two=True)

        assert _DeskTools.ran == ([] if during_connect else ["announced notes"])
        assert (await chat.shown()).state is ReplyState.FAILED
        [row] = chat.rows()
        await chat.say("$next")
        for replay in (row.content or "", chat.last_request_text()):
            assert ("announced notes" in replay) is not during_connect
            assert "Not approved by requester" in replay
            assert "The `publish` tool was still running" not in replay


async def test_stopping_a_reply_while_an_inline_subagent_works_keeps_its_earlier_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop ends the inline child without losing the reply's text or completed tool call."""
    hold, working, ended = _Chat.blocked()
    async with _chat(tmp_path, monkeypatch, _publish(), _delegate(), answer("Next.")) as chat:
        _add_helper(chat, [Await(hold)])
        await chat.say()
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(chat.decide(one=True))
            await asyncio.wait_for(working.wait(), _SETTLE_SECONDS)
            await chat.stop()

        assert ended.is_set()
        assert (await chat.shown()).state is ReplyState.CANCELLED
        assert chat.only_child().status == "cancelled"
        rows = _helper_rows(chat)
        assert rows
        assert all(row.status is not RunStatus.paused for row in rows)

        await chat.say("$next")
        history = chat.last_request_text()
        assert "Publishing." in history
        assert "published notes" in history


async def test_a_stop_leaves_the_denial_in_the_next_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The next reply sees the denied, completed, and interrupted calls with their real results."""
    monkeypatch.setattr("mindroom.approval.continuation_runner.should_use_streaming", AsyncMock(return_value=False))
    hold, working, ended = _Chat.blocked()
    batch = calls(tool_call("announce", "two", title="notes"), tool_call("publish", "one", title="notes"))
    async with _chat(tmp_path, monkeypatch, batch, _delegate(), answer("Next.")) as chat:
        _add_helper(chat, [Await(hold)])
        await chat.say()
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(chat.decide(one=True, two=False))
            await asyncio.wait_for(working.wait(), _SETTLE_SECONDS)
            await chat.stop()

        assert ended.is_set()
        assert (await chat.shown()).state is ReplyState.CANCELLED
        assert _DeskTools.ran == ["published notes"]
        [denial] = [entry for entry in _last_trace_events(chat.bot) if entry["tool_name"] == "announce"]
        assert (denial["type"], denial["is_error"], denial["result_preview"]) == (
            "tool_call_completed",
            True,
            "Not approved by requester",
        )
        await chat.say("$next")
        messages = chat.model.requests[-1].messages
        assert [call["function"]["name"] for message in messages for call in message.tool_calls or ()] == [
            "announce",
            "publish",
            "run_subagent",
        ]
        assert [
            (message.tool_name, message.get_content_string()) for message in messages if message.role == "tool"
        ] == [
            ("announce", "Not approved by requester"),
            ("publish", "published notes"),
            ("run_subagent", INTERRUPTED_CALL_RESULT),
        ]


@pytest.mark.parametrize("approved", [True, False], ids=["approved", "denied"])
async def test_stopping_the_parent_does_not_undo_the_child_jobs_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    approved: bool,
) -> None:
    """A settled decision belongs to the child job, not to the reply that was waiting for it."""
    working, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        working.set()
        await release.wait()

    async with _chat(tmp_path, monkeypatch, _delegate(), child_jobs=True) as chat:
        helper = _add_helper(chat, _publish(), [*([Await(hold)] if not approved else []), *answer("Child done.")])
        if approved:
            monkeypatch.setattr(_DeskTools, "during", hold)
        async with asyncio.TaskGroup() as tasks:
            replying = tasks.create_task(chat.say())
            try:
                await chat.decide_child(approved=approved)
                await asyncio.wait_for(working.wait(), _SETTLE_SECONDS)
                await chat.stop()
                await asyncio.wait_for(replying, _SETTLE_SECONDS)
                assert (await chat.shown()).state is ReplyState.CANCELLED
                assert chat.jobs is not None
                [job] = chat.jobs.retained_jobs()
                assert job.status == "running"
            finally:
                release.set()
        await wait_for_status(chat.jobs, job.job_id, "completed")
        assert chat.only_child().status == "completed"
        assert _DeskTools.ran == (["published notes"] if approved else [])
        assert _tool_results(helper.requests[-1]) == {
            "one": "published notes" if approved else "Not approved by requester",
        }


@pytest.mark.parametrize("child", [False, True], ids=["reply-call", "child-call"])
async def test_a_stop_while_waiting_for_approval_shows_the_call_never_ran(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    child: bool,
) -> None:
    """An unanswered approval never started its tool, even when requested by a subagent."""
    async with _chat(tmp_path, monkeypatch, _delegate() if child else _publish(), child_jobs=child) as chat:
        if child:
            helper = _add_helper(chat, _publish())
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(chat.say())
                card = await chat.child_card()
                await chat.stop()
            assert chat.jobs is not None
            [job] = chat.jobs.retained_jobs()
            await wait_for_status(chat.jobs, job.job_id, "cancelled")
            manager = get_approval_store()
            assert manager is not None
            assert manager.cards is not None
            assert await manager.cards.approvals.detached_decision(card.call) == BackgroundApprovalDecision(
                "denied",
                REPLY_STOPPED_REASON,
            )
            assert len(helper.requests) == 1
        else:
            await chat.say()
            await chat.stop()
            runner = unwrap_extracted_collaborator(chat.bot._response_runner)
            await runner.handoff_approval_source("$event")
            await runner.inbox.wait_for_source_owned_inbox_responses()
            [call] = [entry for entry in _last_trace_events(chat.bot) if entry["tool_name"] == "publish"]
            assert (call["type"], call["is_error"], call["result_preview"]) == (
                "tool_call_completed",
                True,
                "Tool approval request ended because the reply was stopped.",
            )
        assert (await chat.shown()).state is ReplyState.CANCELLED
        assert _DeskTools.ran == []


async def test_an_approved_subagent_renders_its_task_once_after_a_model_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The new attempt takes the original task, not the already rendered user message."""
    switch = tool_call("thread_model", "switch", action="switch", model_name="large", when="after-toolcall")
    async with _chat(
        tmp_path,
        monkeypatch,
        _delegate(),
        answer("Published."),
        answer("All done."),
        child_jobs=True,
    ) as chat:
        helper = _add_helper(chat, _publish(), calls(switch, content="Switching."))
        chat.bot.config.agents["helper"].tools = ["desk", PROBE_TOOL, "thread_model"]
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(chat.say())
            await chat.decide_child()

        assert len(helper.requests) == 2
        assert (await chat.shown()).body.endswith("All done.")
        _, switched, _ = chat.model.requests
        [task] = [
            message.get_content_string()
            for message in switched.messages
            if message.role == "user"
            and not message.from_history
            and "Publish the notes." in message.get_content_string()
        ]
        assert task.count("Publish the notes.") == 1
        assert task.count("Current message:") == 1


async def test_a_switch_after_an_approval_keeps_its_child_settled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing the parent model does not replay a completed job or lose its result."""
    switch = tool_call("thread_model", "switch", action="switch", model_name="large", when="after-toolcall")
    async with _chat(tmp_path, monkeypatch, _delegate(), calls(switch), answer("All done."), child_jobs=True) as chat:
        _add_helper(chat, _publish(), answer("Published."))
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(chat.say())
            await chat.decide_child()

        assert (await chat.shown()).body.endswith("All done.")
        assert chat.raised == []
        [final] = chat.rows()
        child = chat.only_child()
        assert child.child_agent_name == "helper"
        assert child.status == "completed"
        [delegation] = [tool for tool in final.tools or () if tool.tool_name == "run_subagent"]
        assert "Published." in str(delegation.result)
        assert final.status is RunStatus.completed


def _helper_usage(store: ConversationStore) -> list[str]:
    """Return the conversation of each helper model's usage ``store`` holds."""
    with store.transaction(write=False) as connection:
        rows = connection.execute(
            f"SELECT session_id, usage_data FROM {quote_identifier(store.names.usage)}",  # noqa: S608
        ).fetchall()
    return [session_id for session_id, usage in rows if json.loads(usage).get("kind") == "memory_extraction"]


@pytest.mark.parametrize("gated", [True, False], ids=["approved", "without-approval"])
async def test_a_subagent_s_helper_model_is_charged_to_its_own_conversation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gated: bool,
) -> None:
    """A model the subagent's approved call uses, as a saved memory does, counts in the subagent's conversation."""

    async def use_helper_model() -> None:
        owner = get_helper_usage_owner()
        assert owner is not None
        metrics = RunMetrics(tokens=TokenCounts(input_tokens=20, output_tokens=2, total_tokens=22))
        helper = HelperUsage(run_id="extraction", model="memory-model", provider="openai", metrics=metrics)
        await record_helper_usage(helper, owner=owner, kind="memory_extraction", requester_id=_USER)

    async with _chat(tmp_path, monkeypatch, _delegate(), answer("The helper published."), child_jobs=gated) as chat:
        _add_helper(chat, _publish(), answer("Published."))
        monkeypatch.setattr(_DeskTools, "during", use_helper_model)
        if not gated:
            chat.bot.config.tool_approval = ToolApprovalConfig()
        if gated:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(chat.say())
                await chat.decide_child()
        else:
            await chat.say()

        assert _DeskTools.ran == ["published notes"]
        store, child_session = _helper_store(chat)
        reply_store = create_session_storage("general", chat.bot.config, chat.bot.runtime_paths, None)
        assert (_helper_usage(store), _helper_usage(reply_store)) == ([child_session], [])


async def test_a_failure_of_the_attempt_after_an_approved_run_ends_the_reply_with_its_note_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An attempt a model switch starts after the approved run fails the reply below everything it showed, once."""
    error = ProviderError("The model is gone.", provider="Synthetic")
    switch = tool_call("thread_model", "switch", action="switch", model_name="large", when="after-toolcall")
    turns = [_publish(), calls(switch, content="Switching."), [raising(error)]]
    async with _chat(tmp_path, monkeypatch, *turns) as chat:
        await chat.say()
        await chat.decide(one=True)

        assert _DeskTools.ran == ["published notes"]
        assert len(chat.model.requests) == 3
        state, body, _trace = await chat.shown()
        assert (state, body.count("The model is gone.")) == (ReplyState.FAILED, 1)
        assert body.count("Publishing.") == 1
        assert chat.raised == [error]
