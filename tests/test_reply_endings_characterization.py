"""How every agent and team reply ends, streamed or delivered whole.

Each test drives one real turn through ``ResponseRunner.generate_response`` or
``generate_team_response_helper`` with the scripted provider, the real
journal-backed outbox and reply records, and a homeserver that deduplicates by
transaction ID. Whether the turn streams is decided by the requester's presence,
as in production. A Stop goes through the user-stop reconciler a 🛑 reaction
reaches, and a process shutdown cancels the response task the way the inbox
drain does.

The tests read only what a reader of the reply sees: the reply record and its
decoded presentation, the room's writes, the durable ``FINAL`` row, the hooks
that fired, the stored conversation history, and the turn's return value.

An assertion preceded by ``# CHARACTERIZATION:`` pins behavior that looks like a
bug; flip it deliberately when it is fixed.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from contextlib import suppress
from dataclasses import dataclass, field, replace
from types import ModuleType
from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import aiohttp
import nio
import pytest
from structlog.testing import capture_logs

from mindroom import plugin_api
from mindroom import reply_lifecycle as rl
from mindroom.agent_cli.shell_contract import current_agent_cli_shell_env
from mindroom.approval.card_actions import shutdown_approval_runtime
from mindroom.approval.continuation_runner import ApprovalContinuationRunner
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.cancellation import request_task_cancel
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.main import Config
from mindroom.config.models import CompactionOverrideConfig, ModelConfig, StreamingConfig
from mindroom.config.participation import ParticipationConfig
from mindroom.constants import (
    AUTOMATION_ORIGIN_KEY,
    HOOK_MESSAGE_RECEIVED_DEPTH_KEY,
    HOOK_SOURCE_KEY,
    ORIGINAL_SENDER_KEY,
    PER_FIRE_THREAD_ROOT_KEY,
    SOURCE_KIND_KEY,
    TURN_RESTRICTIONS_KEY,
)
from mindroom.delivery_gateway import DeliveryGateway
from mindroom.dispatch_source import (
    EXTERNAL_TRIGGER_SOURCE_KIND,
    HOOK_DISPATCH_SOURCE_KIND,
    REACTIVE_TRIGGER_SOURCE_KIND,
    SCHEDULED_SOURCE_KIND,
    SILENT_SCHEDULE_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
)
from mindroom.entity_resolution import entity_identity_registry
from mindroom.event_journal.approval_calls import CallKey
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.event_journal.goals import GoalStore
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.final_delivery import Owed, Suppressed, Suppression
from mindroom.goal_mode import GOAL_INSTRUCTIONS
from mindroom.history.interrupted_replay import is_interrupted_replay_run, persist_interrupted_replay_snapshot
from mindroom.history.run_checkpoint import INTERRUPTED_CALL_RESULT, STOPPED_BY_USER_NOTE, is_recovered_run
from mindroom.history.session_context import create_scope_session_storage, load_scope_session, resolve_bound_team_scope
from mindroom.hooks.decorators import hook, iter_module_hooks
from mindroom.hooks.types import (
    EVENT_MESSAGE_AFTER_RESPONSE,
    EVENT_MESSAGE_BEFORE_RESPONSE,
    EVENT_MESSAGE_CANCELLED,
    EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM,
    EVENT_SESSION_STARTED,
)
from mindroom.ingress_validation import IngressValidator
from mindroom.llm.events import ToolCallOrigin
from mindroom.llm.messages import Message, system_text
from mindroom.llm.provider import TextDelta, TurnCompleted, UsageReported
from mindroom.llm.runs import RunRecord, RunRequirement, RunStatus, TeamRunRecord, ToolExecution
from mindroom.llm.usage import MessageMetrics
from mindroom.matrix.large_messages import fits_one_event
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix.visible_body import visible_content_from_content
from mindroom.matrix_content_keys import (
    CONVERSATION_CONTENT_KEY,
    SCHEDULED_TASK_ID_KEY,
    SILENT_SCHEDULE_CLEARTEXT_KEY,
    SILENT_SCHEDULE_EVENT_TYPE,
    SILENT_SCHEDULE_RUN_CONTENT_KEY,
    SILENT_SCHEDULE_RUN_EVENT_TYPE,
    STREAM_STATUS_APPROVAL_PENDING,
    STREAM_STATUS_KEY,
    STREAM_STATUS_PENDING,
    STREAM_STATUS_STREAMING,
    SUPPRESS_PUSH_KEY,
    TOOL_TRACE_CONTENT_KEY,
)
from mindroom.message_target import MessageTarget
from mindroom.owner_run_options import restore_owner_run
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.reply_presentation import (
    _RESTART_INTERRUPTED_RESPONSE_NOTE,
    AGENT_PLACEHOLDER,
    TEAM_PLACEHOLDER,
    Presentation,
    decode_presentation,
    render_body,
)
from mindroom.reply_scope import ReplyRuntime
from mindroom.reply_turn.locked_turn import LockedTurns
from mindroom.response_sources import Owned, SourceFate
from mindroom.response_turn import PausedAttempt
from mindroom.run_metadata_keys import (
    AI_RUN_METADATA_KEY,
    CONTINUED_RUNS_METADATA_KEY,
    MATRIX_RESPONSE_EVENT_ID_METADATA_KEY,
)
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.streaming import _flush_phase_boundary_if_needed
from mindroom.teams.resume import continued_team_pause
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.events import CollectedStreamPresentation, tool_markers_in_text
from mindroom.tool_system.runtime_context import (
    WorkerProgressEvent,
    get_worker_progress_pump,
    require_tool_runtime_context,
)
from mindroom.tool_system.tool_function import POLICY_CONFIRMATION_APPROVAL_TYPE
from mindroom.turn_origin import TurnIntent
from mindroom.turn_policy import ResponseAction
from mindroom.turn_record import SourceDisposition, TurnRecord
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, TurnRestrictions
from mindroom.workers.models import WorkerReadyProgress
from tests.access_schema_support import with_current_room_member_access
from tests.approval_continuation_helpers import dispatch_approval
from tests.bot_helpers import make_test_agent_bot
from tests.fakes.scripted_model import Await, ScriptedModel, ScriptStep, answer, calls, tool_call, usage
from tests.goal_helpers import goal_context
from tests.journal_helpers import admit_dispatch_event
from tests.minimal_agent_fixtures import install_scripted_shell, settled_shell_call, shell_cli_owner
from tests.response_attempt_helpers import install_direct_response_admission
from tests.response_runner_helpers import _plain_request, _target
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_matrix_client_mock,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.scripted_agent_helpers import registered_toolkit, stored_runs
from tests.streaming_metadata_helpers import ai_run, running_task
from tests.support.approvals import initialize_approval_store_for_test
from tests.support.common import SETTLE_TIMEOUT_SECONDS, TEST_PASSWORD
from tests.support.loop_hook_examples import (
    FIRST_REQUEST,
    NEXT_REQUEST,
    assert_compacted_review,
    capture_summary_provider,
    loop_hook_examples,
    review_steps,
    summary_model,
)
from tests.support.plugins import publish_hook_plugin
from tests.support.sessions import seed_session
from tests.support.turn_deps import (
    install_runtime_journal_support,
    unwrap_extracted_collaborator,
    wrap_extracted_collaborators,
)
from tests.support.turn_inputs import drain_coalescing, message_origin
from tests.support.turn_mocks import install_model_providers
from tests.test_agent_cli_shell_access import running_api  # noqa: F401 - pytest fixture
from tests.tool_job_helpers import tool_job_runtime

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
    from pathlib import Path

    from mindroom.agent_cli.session import TurnToolRegistry
    from mindroom.bot import AgentBot
    from mindroom.config.models import ToolConfigEntry
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.models import MatrixDelivery
    from mindroom.history.types import HistoryScope
    from mindroom.hooks.context import (
        AfterAnswerContext,
        AfterResponseContext,
        BeforeRequestContext,
        BeforeResponseContext,
        CancelledResponseContext,
        FinalResponseTransformContext,
        SessionHookContext,
    )
    from mindroom.hooks.registry import HookRegistry
    from mindroom.ingress_validation import _InboundEvent
    from mindroom.llm.provider import ModelRequest, StreamEvent
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.response_runner import ResponseRunner
    from mindroom.teams.presentation import TeamStreamPresentation
    from mindroom.turns.facts import IngressFacts

pytestmark = pytest.mark.asyncio

_SOURCE = "$event"
_ROOM = "!room:localhost"
_REQUESTER = "@user:localhost"
_ECHO_TOOL = "reply_endings_echo"
_MEMBERS = ("writer", "checker")
_CANCEL_NOTE = "**[Response cancelled by user]**"
_MODEL_ERROR = "⚠️ model exploded"
# What a stored run of this turn holds as its user message: the model prompt, and the bare message tag.
_MODEL_PROMPT = f'Current message:\n<msg event_id="{_SOURCE}" from="{_REQUESTER}"><![CDATA[hello]]></msg>'
_BARE_PROMPT = f'<msg event_id="{_SOURCE}" from="{_REQUESTER}"><![CDATA[hello]]></msg>'
_TEAM_HEADER = "🤝 **Team Response** (Writer, Checker):\n\n"
_EDIT_INTERVAL = 0.0
_TEAM_MEMBERS = "**Writer**: Writer fact.\n\n**Checker**: Checker fact."
_QUIET_DELIVERY = 'key="silent_schedule_delivery"'


class _EchoTools(Toolkit):
    """One quick tool; ``calls`` records each call so a test can tell whether it ran."""

    calls: ClassVar[list[str]] = []

    def __init__(self) -> None:
        super().__init__(name="echo", tools=[self.echo])

    async def echo(self, text: str) -> str:
        """Echo the text back.

        Args:
            text: What to echo.

        """
        type(self).calls.append(text)
        return f"echoed {text}"


@pytest.fixture
def echo_tool() -> Iterator[type[_EchoTools]]:
    """Register the echo toolkit for one test."""
    _EchoTools.calls.clear()
    with registered_toolkit(_ECHO_TOOL, _EchoTools):
        yield _EchoTools


@dataclass
class _Homeserver:
    """A Matrix server that deduplicates by transaction ID and can hold one message write until released.

    Only ``m.room.message`` writes are kept: the Stop button's reaction is not part of the reply's text.
    """

    events: dict[str, str] = field(default_factory=dict)
    writes: list[dict[str, Any]] = field(default_factory=list)
    audits: dict[str, dict[str, Any]] = field(default_factory=dict)
    audit_failure: str | None = None
    audit_attempts: list[tuple[str | None, dict[str, Any]]] = field(default_factory=list)
    hold_text: str | None = None
    held: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    # Text whose first write the server fails, as an unreachable homeserver does.
    fail_text: str | None = None
    lose_pending_ack: bool = False
    lose_pending_ack_once: bool = False
    # How many writes that end a reply (``completed`` status) the server fails next, as an unreachable homeserver does.
    fail_completed: int = 0
    # Text the server refuses in every write that is still streaming, as a homeserver that keeps refusing an edit does.
    refuse_streaming_text: str | None = None

    async def room_send(
        self,
        *,
        room_id: str,
        message_type: str,
        content: dict[str, Any],
        tx_id: str | None = None,
        **_kwargs: object,
    ) -> nio.RoomSendResponse | nio.RoomSendError:
        """Accept one send, collapsing a repeated transaction ID onto one event."""
        if message_type == "m.room.message" and self.fail_text is not None and self.fail_text in _body(content):
            self.fail_text = None
            return nio.RoomSendError(message="homeserver unavailable", status_code="M_UNKNOWN")
        if (
            message_type == "m.room.message"
            and self.refuse_streaming_text is not None
            and self.refuse_streaming_text in _body(content)
            and content.get(STREAM_STATUS_KEY) == "streaming"
        ):
            return nio.RoomSendError(message="homeserver unavailable", status_code="M_UNKNOWN")
        if message_type == "m.room.message" and self.fail_completed and content.get(STREAM_STATUS_KEY) == "completed":
            self.fail_completed -= 1
            return nio.RoomSendError(message="homeserver unavailable", status_code="M_UNKNOWN")
        if message_type == SILENT_SCHEDULE_RUN_EVENT_TYPE:
            return await self._send_audit(room_id, content, tx_id)
        event_id = self.events.setdefault(tx_id or f"anon-{len(self.events)}", f"$sent{len(self.events)}")
        if message_type == "m.room.message":
            self.writes.append(content)
            if (self.lose_pending_ack or self.lose_pending_ack_once) and content.get(STREAM_STATUS_KEY) == "pending":
                self.lose_pending_ack_once = False
                return nio.RoomSendError(message="lost response", status_code="M_UNKNOWN")
            if self.hold_text is not None and self.hold_text in _body(content):
                self.hold_text = None
                self.held.set()
                await self.release.wait()
        return nio.RoomSendResponse(event_id=event_id, room_id=room_id)

    async def _send_audit(
        self,
        room_id: str,
        content: dict[str, Any],
        tx_id: str | None,
    ) -> nio.RoomSendResponse | nio.RoomSendError:
        self.audit_attempts.append((tx_id, content))
        failure, self.audit_failure = self.audit_failure, None
        if failure == "unavailable":
            error = nio.RoomSendError(message="homeserver unavailable", status_code="M_UNKNOWN")
            error.transport_response = MagicMock(spec=aiohttp.ClientResponse, status=503)
            return error
        event_id = self.events.setdefault(tx_id or f"anon-{len(self.events)}", f"$sent{len(self.events)}")
        self.audits.setdefault(event_id, content)
        if failure == "shutdown":
            self.held.set()
            await self.release.wait()
        if failure in {"lost-ack", "shutdown"}:
            return nio.RoomSendError(message="lost response", status_code="M_UNKNOWN")
        return nio.RoomSendResponse(event_id=event_id, room_id=room_id)

    @property
    def bodies(self) -> list[str]:
        """Return each write's visible body, in order."""
        return [_body(content) for content in self.writes]

    @property
    def pending_bodies(self) -> list[str]:
        """Return visible bodies written with pending status, in order."""
        return [_body(content) for content in self.writes if content.get(STREAM_STATUS_KEY) == "pending"]

    @property
    def statuses(self) -> list[str | None]:
        """Return each write's ``io.mindroom.stream_status``, in order."""
        return [content.get(STREAM_STATUS_KEY) for content in self.writes]


def _body(content: Mapping[str, Any]) -> str:
    """Return the body MindRoom Chat reads, following an edit into its replacement, with its tool markers back."""
    return str(tool_markers_in_text(visible_content_from_content(content)).get("body", ""))


def _trace_events(content: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the tool calls a write shows, following an edit into its replacement."""
    shown: dict[str, Any] = visible_content_from_content(content)
    return list((shown.get(TOOL_TRACE_CONTENT_KEY) or {}).get("events", []))


@dataclass
class _Hooks:
    """The response hooks that fired, in order, with their key payload fields."""

    fired: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    suppress: bool = False
    rewrite: str | None = None
    hold_after: asyncio.Event | None = None
    redact_tool_trace: bool = False
    # Text the final transform appends to the answer.
    transform_suffix: str = ""

    @property
    def names(self) -> list[str]:
        """Return the hook events that fired, in order."""
        return [name for name, _payload in self.fired]

    def payload(self, name: str) -> dict[str, Any]:
        """Return the payload of the one hook of ``name`` that fired."""
        [payload] = [payload for fired, payload in self.fired if fired == name]
        return payload


def _hook_registry(
    config: Config,
    runtime_paths: RuntimePaths,
    hooks: _Hooks,
    *,
    session_started: bool = False,
    before_response: bool = True,
) -> HookRegistry:
    """Publish the bot's plugin, whose response hooks record into ``hooks``, and return its hooks.

    The before hook suppresses when asked. ``session_started`` also registers, and records, a ``session:started`` hook.
    """

    @hook(EVENT_MESSAGE_BEFORE_RESPONSE)
    async def before(ctx: BeforeResponseContext) -> None:
        hooks.fired.append(("before", {"text": ctx.draft.response_text, "kind": ctx.draft.response_kind}))
        if hooks.rewrite is not None:
            ctx.draft.response_text = hooks.rewrite
        if hooks.suppress:
            ctx.draft.suppress = True
            ctx.draft.tool_trace = None
            ctx.draft.extra_content = None
        if hooks.redact_tool_trace and ctx.draft.tool_trace is not None:
            ctx.draft.tool_trace = [
                replace(entry, args_preview=None, result_preview="(redacted)") for entry in ctx.draft.tool_trace
            ]

    @hook(EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM)
    async def transform(ctx: FinalResponseTransformContext) -> None:
        hooks.fired.append(("transform", {"text": ctx.draft.response_text, "kind": ctx.draft.response_kind}))
        ctx.draft.response_text += hooks.transform_suffix

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        if hooks.hold_after is not None:
            hooks.hold_after.set()
            await asyncio.Event().wait()
        result = ctx.result
        hooks.fired.append(
            (
                "after",
                {
                    "text": result.response_text,
                    "event_id": result.response_event_id,
                    "delivery_kind": result.delivery_kind,
                    "kind": result.response_kind,
                },
            ),
        )

    @hook(EVENT_MESSAGE_CANCELLED)
    async def cancelled(ctx: CancelledResponseContext) -> None:
        info = ctx.info
        hooks.fired.append(
            (
                "cancelled",
                {
                    "event_id": info.visible_response_event_id,
                    "failure_reason": info.failure_reason,
                    "kind": info.response_kind,
                },
            ),
        )

    @hook(EVENT_SESSION_STARTED)
    async def on_session_started(ctx: SessionHookContext) -> None:
        hooks.fired.append(("session_started", {"session_id": ctx.session_id}))

    callbacks = [
        *([before] if before_response else []),
        transform,
        after,
        cancelled,
        *([on_session_started] if session_started else []),
    ]
    return publish_hook_plugin(config, runtime_paths, "reply-endings", callbacks).hooks


def _config(tmp_path: Path, *, team: bool = False) -> Config:
    """Return the bot's config: the answering agent, and two members an ad hoc team of it can run."""
    return bind_runtime_paths(
        with_current_room_member_access(
            Config(
                agents={
                    "general": AgentConfig(display_name="General", rooms=[_ROOM]),
                    "writer": AgentConfig(display_name="Writer", role="Writes.", model="writer-model"),
                    "checker": AgentConfig(display_name="Checker", role="Checks.", model="checker-model"),
                },
                teams={
                    "check_team": TeamConfig(
                        display_name="Check Team",
                        role="Checks.",
                        agents=list(_MEMBERS),
                        rooms=[_ROOM],
                        mode="collaborate",
                    ),
                }
                if team
                else {},
                models={
                    "default": ModelConfig(provider="openai", id="test-model"),
                    "writer-model": ModelConfig(provider="openai", id="writer-model"),
                    "checker-model": ModelConfig(provider="openai", id="checker-model"),
                },
                # A finished response would otherwise persist memory through a real embedding request.
                memory={"backend": "none"},
            ),
        ),
        test_runtime_paths(tmp_path),
    )


def _new_bot(
    tmp_path: Path,
    *,
    agent_name: str = "general",
    direct_response_admission: bool = True,
    team: bool = False,
) -> AgentBot:
    config = _config(tmp_path, team=team)
    entity = config.teams[agent_name] if team else config.agents[agent_name]
    agent_user = AgentMatrixUser(
        agent_name=agent_name,
        password=TEST_PASSWORD,
        display_name=entity.display_name,
        user_id=f"@mindroom_{agent_name}:localhost",
    )
    bot = make_test_agent_bot(agent_user, config, runtime_paths_for(config), rooms=[_ROOM])
    if direct_response_admission:
        install_direct_response_admission(bot)
    bot.client = make_matrix_client_mock(user_id=agent_user.user_id)
    install_runtime_journal_support(bot)
    wrap_extracted_collaborators(bot)
    return bot


@dataclass
class _Turn:
    """One bot wired to the scripted models, a fake homeserver, and recording hooks."""

    bot: AgentBot
    runner: ResponseRunner
    homeserver: _Homeserver
    hooks: _Hooks
    models: dict[str, ScriptedModel]

    async def reply(self) -> rl.Reply:
        """Return the reply record the turn's source reached."""
        reply = await self.bot.journal_principal().replies.for_sources((_SOURCE,))
        assert reply is not None
        return reply

    async def span_outcomes(self) -> list[rl.SpanOutcome | None]:
        """Return how each span of the reply ended, None for one that never ended."""
        reply = await self.reply()
        return [span.outcome for span in await self.bot.journal_principal().replies.spans(reply.reply_id)]

    async def presentation(self) -> Presentation:
        """Return the reply's decoded presentation."""
        return decode_presentation((await self.reply()).presentation)

    async def final(self) -> MatrixDelivery | None:
        """Return the turn's durable ``FINAL`` row, without claiming it."""
        return await self.bot.journal_principal().load_matrix_delivery(delivery_id=_SOURCE, stage=DeliveryStage.FINAL)

    async def pending(self) -> bool:
        """Return whether the turn's source is still pending in the journal."""
        return await self.bot.journal_principal().is_pending(_SOURCE)

    def activate_plugin(self, name: str, callbacks: Sequence[object]) -> None:
        """Publish an extra plugin and activate its hook registry for this turn."""
        plugin = publish_hook_plugin(self.bot.config, self.bot.runtime_paths, name, callbacks)
        self.bot.orchestrator.hook_registry_state.registry = plugin.hooks

    def agent_runs(self) -> list[AnyRunRecord]:
        """Return the runs stored in the agent's session for this conversation."""
        return stored_runs(self.bot.config, self.bot.runtime_paths, _target().session_id)

    def team_runs(self) -> list[AnyRunRecord]:
        """Return the runs stored in the ad hoc team's session for this conversation."""
        storage = create_scope_session_storage(
            scope=_team_scope(self),
            config=self.bot.config,
            runtime_paths=self.bot.runtime_paths,
            execution_identity=None,
        )
        session = storage.load_session(_target().session_id)
        return [] if session is None else session.runs


async def _turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    streaming: bool,
    scripts: Mapping[str, Sequence[Sequence[ScriptStep]]],
    show_tool_calls: bool = True,
    tools: Sequence[str | ToolConfigEntry] = (),
    seed_source: bool = True,
    before_response: bool = True,
    agent_name: str = "general",
    team: bool = False,
) -> _Turn:
    """Build a bot whose models play ``scripts``, optionally with ``$event`` already admitted and pending.

    ``streaming`` sets the requester's presence, which decides the driver as it does in production.
    """
    if team:
        bot = _new_bot(tmp_path, agent_name="check_team", direct_response_admission=seed_source, team=True)
        bot.config.defaults.show_tool_calls = show_tool_calls
    else:
        bot = _new_bot(tmp_path, agent_name=agent_name, direct_response_admission=seed_source)
        bot.config.agents[agent_name].show_tool_calls = show_tool_calls
        bot.config.agents[agent_name].tools = list(tools)
    # Startup makes this bot instance the owner of its replies, so a Stop finds its spans live.
    await bot._reply_runtime.start()
    if seed_source:
        await bot.journal_principal().admit(
            InboundEvent(
                event_id=_SOURCE,
                room_id=_ROOM,
                thread_id=None,
                kind=EventKind.MESSAGE,
                event_class=EventClass.ACTIONABLE,
                sender=_REQUESTER,
                origin_server_ts=1,
                source={},
            ),
        )
        await bot._turn_store.record_pending_turn(
            bot._turn_store.attach_response_context(
                TurnRecord.create([_SOURCE], requester_id=_REQUESTER),
                history_scope=bot._turn_store.response_history_scope(ResponseAction(kind="individual")),
                conversation_target=_target(),
            ),
        )
    # Send a progress edit for every chunk: the throttle has no idle timer, so with any interval a chunk that lands
    # just after an edit finished would wait for a later chunk that a blocked model never sends.
    progress = bot.config.defaults.streaming
    progress.update_interval = _EDIT_INTERVAL
    progress.min_update_interval = _EDIT_INTERVAL
    progress.max_idle = _EDIT_INTERVAL
    models = {name: ScriptedModel([list(steps) for steps in turns]) for name, turns in scripts.items()}
    install_model_providers(monkeypatch, models)
    homeserver = _Homeserver()
    bot.client.room_send = AsyncMock(side_effect=homeserver.room_send)
    presence = MagicMock(spec=nio.PresenceGetResponse)
    presence.presence = "online" if streaming else "offline"
    presence.last_active_ago = 0
    bot.client.get_presence = AsyncMock(return_value=presence)
    hooks = _Hooks()
    bot.orchestrator.hook_registry_state.registry = _hook_registry(
        bot.config,
        bot.runtime_paths,
        hooks,
        before_response=before_response,
    )
    return _Turn(
        bot=bot,
        runner=unwrap_extracted_collaborator(bot._response_runner),
        homeserver=homeserver,
        hooks=hooks,
        models=models,
    )


async def _dispatch_room_message(
    turn: _Turn,
    event_id: str,
    timestamp: int,
    content: dict[str, object],
    *,
    sender: str = _REQUESTER,
    event_class: EventClass = EventClass.ACTIONABLE,
    kind: EventKind = EventKind.MESSAGE,
) -> None:
    """Admit a real Matrix message, edit, or wake and let the dispatcher hand it off to its turn owner."""
    bot = turn.bot
    assert bot.client is not None
    event = nio.Event.parse_event(
        {
            "type": SILENT_SCHEDULE_EVENT_TYPE if kind is EventKind.SCHEDULE_TRIGGER else "m.room.message",
            "sender": sender,
            "room_id": _ROOM,
            "event_id": event_id,
            "origin_server_ts": timestamp,
            "content": content,
        },
    )
    dispatcher = bot._journal_dispatcher
    await admit_dispatch_event(dispatcher, bot.client.rooms[_ROOM], event, kind, event_class)
    await dispatcher.drain_once()


def _team_scope(turn: _Turn) -> HistoryScope:
    return resolve_bound_team_scope(
        member_names=_MEMBERS,
        config=turn.bot.config,
        team_name="general",
        requester_user_id=_REQUESTER,
    )


async def _team_reply(turn: _Turn, request: ResponseRequest | None = None) -> SourceFate:
    """Answer ``request``, a plain message unless given, with the collaborate team of both members."""
    return await turn.runner.generate_team_response_helper(
        request or _plain_request(_target()),
        member_names=list(_MEMBERS),
        team_mode="collaborate",
    )


def _team_scripts(*, consensus: Sequence[ScriptStep]) -> dict[str, list[list[ScriptStep]]]:
    """Return a collaborate team turn: the leader asks both members, they answer, and the leader plays ``consensus``."""
    return {
        "default": [calls(tool_call("delegate_task_to_members", "call-all", task="One fact")), list(consensus)],
        "writer-model": [answer("Writer fact.")],
        "checker-model": [answer("Checker fact.")],
    }


async def _wait_shown(turn: _Turn, text: str) -> None:
    """Wait until a write to the room shows ``text``."""

    async def shown() -> None:
        while not any(text in body for body in turn.homeserver.bodies):  # noqa: ASYNC110
            await asyncio.sleep(0.005)

    try:
        await asyncio.wait_for(shown(), timeout=10)
    except TimeoutError:
        msg = f"{text!r} never reached the room, which saw {turn.homeserver.bodies!r}"
        raise AssertionError(msg) from None


async def _wait_stop_button(turn: _Turn) -> rl.Reply:
    """Wait for the background Stop reaction and its durable event ID."""
    async with asyncio.timeout(10):
        while not (reply := await turn.reply()).stop_button_event_id:  # noqa: ASYNC110
            await asyncio.sleep(0.005)
        return reply


async def _stop(turn: _Turn) -> bool:
    """Stop the reply's event as a 🛑 reaction does: through the turn's durable user-stop reconciliation."""
    reply = await turn.reply()
    assert reply.event_id is not None
    return await turn.bot._user_stop_reconciler.finalize(reply.event_id, 7, room_id=_ROOM)


async def _past_edit_interval() -> None:
    """Yield once, so the previous chunk's edit is under way before the next chunk arrives."""
    await asyncio.sleep(0)


def _queue_worker_warmup() -> None:
    pump = get_worker_progress_pump()
    assert pump is not None
    pump.queue.put_nowait(
        WorkerProgressEvent(
            tool_name="shell",
            function_name="run",
            progress=WorkerReadyProgress(
                phase="cold_start",
                worker_key="worker-a",
                backend_name="kubernetes",
                elapsed_seconds=2.0,
            ),
        ),
    )


def _blocks(running: asyncio.Event, release: asyncio.Event | None = None) -> Await:
    """Signal ``running``, then wait for ``release`` or cancellation."""

    async def block() -> None:
        running.set()
        await (release if release is not None else asyncio.Event()).wait()

    return Await(block)


def _streams_then_blocks(text: str, running: asyncio.Event) -> list[ScriptStep]:
    """Return a model turn that streams ``text`` as its own edit, then waits until it is cancelled."""
    return [Await(_past_edit_interval), TextDelta(text), _blocks(running)]


async def _explode() -> None:
    msg = "model exploded"
    raise RuntimeError(msg)


def _interrupted(runs: Sequence[AnyRunRecord]) -> AnyRunRecord:
    """Return the one interrupted-replay row among ``runs``."""
    [run] = [run for run in runs if is_interrupted_replay_run(run)]
    return run


def _original_status(run: AnyRunRecord) -> str:
    return (run.metadata or {})["mindroom_original_status"]


def _messages(run: AnyRunRecord) -> list[tuple[str, object]]:
    return [(message.role, message.content) for message in run.messages or []]


def _silent_schedule(request: ResponseRequest) -> ResponseRequest:
    return replace(
        request,
        response_envelope=replace(
            request.response_envelope,
            origin=message_origin(
                sender_id=_REQUESTER,
                requester_id=_REQUESTER,
                source_kind=SILENT_SCHEDULE_SOURCE_KIND,
            ),
        ),
    )


def _require_echo_approval(turn: _Turn, *, tool_name: str = "echo") -> None:
    """Gate the named tool and start the approval runtime whose cards ``turn`` sends."""
    turn.bot.config.tool_approval = ToolApprovalConfig(
        rules=[ApprovalRuleConfig(match=tool_name, action="require_approval")],
    )
    turn.bot.config.background_tool_jobs.enabled = False

    async def prepare_event(_room: str, _thread: str | None, content: dict, _sender_entity: str) -> dict:
        return content

    async def send_card(_delivery: MatrixDelivery) -> str:
        return "$approval-card"

    initialize_approval_store_for_test(
        turn.bot.runtime_paths,
        prepare_approval_event=prepare_event,
        send_approval_delivery=send_card,
        resolve_approval_delivery=AsyncMock(return_value=None),
        cards=turn.bot._journal_store.principal("router@shared"),
        sender_bot=lambda _entity_name, _room_id: object(),
    )


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("show_tool_calls", [True, False], ids=["tools-shown", "tools-hidden"])
@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "whole"])
async def test_a_completed_agent_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    show_tool_calls: bool,
) -> None:
    """Pins the agent turn that calls a tool and answers: one completed reply, its answer frozen, one completed run."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=streaming,
        show_tool_calls=show_tool_calls,
        tools=[_ECHO_TOOL],
        scripts={
            "default": [calls(tool_call("echo", "call-1", text="hi"), content="Looking. "), answer("The answer.")],
        },
    )

    assert await turn.runner.generate_response(_plain_request(_target())) == Owned()

    # A collected reply shows what the stream shows, tool calls hidden or not.
    body = "Looking. \n\n🔧 `echo` [1]\n\nThe answer." if show_tool_calls else "Looking. \n\nThe answer."
    reply = await turn.reply()
    assert reply.state is rl.ReplyState.COMPLETED
    assert reply.event_id == "$sent0"
    assert await turn.span_outcomes() == [rl.SpanOutcome.COMPLETED]
    presentation = await turn.presentation()
    assert [(segment.kind, segment.text) for segment in presentation.segments] == [("answer", body)]
    assert presentation.trailing_note is None
    assert turn.homeserver.bodies[0] == "Thinking..."
    assert turn.homeserver.bodies[-1] == body
    if streaming:
        assert turn.homeserver.statuses[0] == "pending"
        assert set(turn.homeserver.statuses[1:-1]) == {"streaming"}
        assert turn.homeserver.statuses[-1] == "completed"
    else:
        assert turn.homeserver.statuses == ["pending", "completed"]
    final = await turn.final()
    assert final is not None
    assert final.payload is not None
    assert (_body(final.payload), final.payload[STREAM_STATUS_KEY]) == (body, "completed")
    assert "ended_for" not in (ai_run(final.payload) or {})
    # A streamed reply runs final_response_transform and skips before_response; a reply delivered whole the reverse.
    assert turn.hooks.names == (["transform", "after"] if streaming else ["before", "after"])
    assert turn.hooks.payload("after") == {"text": body, "event_id": "$sent0", "delivery_kind": "edited", "kind": "ai"}
    [run] = turn.agent_runs()
    assert isinstance(run, RunRecord)
    assert run.status is RunStatus.completed
    assert not is_interrupted_replay_run(run)
    assert run.content == "Looking.\n\nThe answer."
    assert not await turn.pending()


async def test_a_transformed_streamed_reply_reports_the_text_the_room_shows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a final transform reshapes a streamed answer, after_response reports the reshaped text it delivered."""
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts={"default": [answer("The answer.")]})
    turn.hooks.transform_suffix = " (checked)"

    assert await turn.runner.generate_response(_plain_request(_target())) == Owned()
    assert (await turn.reply()).event_id == "$sent0"

    assert turn.homeserver.bodies[-1] == "The answer. (checked)"
    assert turn.hooks.payload("after")["text"] == "The answer. (checked)"


@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "collected"])
async def test_a_joined_alias_expands_in_matrix_and_in_the_streamed_after_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    """Streamed hooks receive the Matrix body; whole-answer hooks keep the draft's spelling."""
    raw = "Ask @writer"
    turn = await _turn(tmp_path, monkeypatch, streaming=streaming, scripts={"default": [answer(raw)]})
    client = turn.bot.client
    room = nio.MatrixRoom(_ROOM, client.user_id)
    writer = entity_identity_registry(turn.bot.config, turn.bot.runtime_paths).current_id("writer").full_id
    room.add_member(writer, "Writer", None)
    room.add_member(client.user_id, "General", None)
    room.add_member(_REQUESTER, "User", None)
    client.rooms[_ROOM] = room

    assert await turn.runner.generate_response(_plain_request(_target())) == Owned()

    expanded = f"Ask {writer}"
    assert turn.homeserver.bodies[-1] == expanded
    assert turn.hooks.payload("after")["text"] == (expanded if streaming else raw)


async def test_streamed_final_is_durable_before_typing_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled room_typing(False) must not prevent the terminal row from being recorded and sent."""
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts={"default": [answer("Finished.")]})
    stopping, release = asyncio.Event(), asyncio.Event()

    async def typing(room_id: str, enabled: bool, _timeout: int) -> nio.RoomTypingResponse:
        if not enabled:
            stopping.set()
            await release.wait()
        return nio.RoomTypingResponse(room_id=room_id)

    turn.bot.client.room_typing = AsyncMock(side_effect=typing)
    task = asyncio.create_task(turn.runner.generate_response(_plain_request(_target())))
    try:
        await asyncio.wait_for(stopping.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        final = await turn.final()
        assert final is not None
        assert _body(final.payload) == "Finished."
        assert turn.homeserver.statuses[-1] == "completed"
        assert not task.done()
    finally:
        release.set()
        assert await asyncio.wait_for(task, timeout=SETTLE_TIMEOUT_SECONDS) == Owned()


async def test_a_stream_that_creates_its_own_reply_reports_sent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stream may edit its own create; the turn still delivered a new reply."""
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts={"default": [answer("The answer.")]})
    # The runner skips its eager placeholder when the agent has compaction queued.
    monkeypatch.setattr(turn.runner, "_has_queued_forced_compaction", AsyncMock(return_value=True))

    assert await turn.runner.generate_response(_plain_request(_target())) == Owned()

    assert turn.homeserver.statuses[-1] == "completed"
    assert turn.hooks.names == ["transform", "after"]
    assert turn.hooks.payload("after")["delivery_kind"] == "sent"


async def test_a_final_only_answer_that_edits_its_own_stream_placeholder_reports_edited(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unlike a genuinely streamed answer, the whole-answer fallback is an edit of its placeholder."""

    async def warm_up_then_finish() -> None:
        _queue_worker_warmup()
        await _wait_shown(turn, "Preparing isolated worker")

    final = TurnCompleted(message=Message(role="assistant", content="Final answer."), stop_reason="end")
    scripts = {"default": [[Await(warm_up_then_finish), final]]}
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts=scripts)
    monkeypatch.setattr(turn.runner, "_has_queued_forced_compaction", AsyncMock(return_value=True))

    assert await turn.runner.generate_response(_plain_request(_target())) == Owned()

    placeholder, answer_edit = turn.homeserver.writes
    assert _body(placeholder).startswith("Thinking...\n\n")
    assert "Preparing isolated worker" in _body(placeholder)
    assert answer_edit["m.relates_to"] == {"rel_type": "m.replace", "event_id": "$sent0"}
    assert _body(answer_edit) == "Final answer."
    assert turn.hooks.names == ["before", "after"]
    assert turn.hooks.payload("after") == {
        "text": "Final answer.",
        "event_id": "$sent0",
        "delivery_kind": "edited",
        "kind": "ai",
    }


@pytest.mark.usefixtures("echo_tool")
async def test_a_reply_keeps_the_tool_call_visibility_it_was_claimed_with(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A config reload after the reply is claimed does not change whether that turn shows its tool calls."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        show_tool_calls=True,
        tools=[_ECHO_TOOL],
        scripts={
            "default": [calls(tool_call("echo", "call-1", text="hi"), content="Looking. "), answer("The answer.")],
        },
    )
    replies = turn.runner.deps.replies
    claim = replies.claim

    async def claim_then_reload(**kwargs: Any) -> object:  # noqa: ANN401
        handle = await claim(**kwargs)
        turn.bot.config.agents["general"].show_tool_calls = False
        return handle

    monkeypatch.setattr(replies, "claim", claim_then_reload)

    assert await turn.runner.generate_response(_plain_request(_target())) == Owned()
    assert (await turn.reply()).event_id == "$sent0"

    assert turn.homeserver.bodies[-1] == "Looking. \n\n🔧 `echo` [1]\n\nThe answer."


@pytest.mark.parametrize("tail", ["", '\n\n```interactive\n{"question": "unfinished"'], ids=["plain", "withheld"])
async def test_a_user_stop_mid_stream_cancels_the_streamed_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tail: str,
) -> None:
    """Pins a Stop while the streamed model waits after showing text: cancelled reply, stopped history row."""
    running = asyncio.Event()
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        scripts={"default": [_streams_then_blocks(f"Partial answer{tail}", running)]},
    )
    response = asyncio.create_task(turn.runner.generate_response(_plain_request(_target())))
    await asyncio.wait_for(running.wait(), timeout=10)
    await _wait_shown(turn, "Partial answer")

    assert await _stop(turn)
    assert await asyncio.wait_for(response, timeout=10) == Owned()
    assert (await turn.reply()).event_id == "$sent0"

    shown = f"Partial answer\n\n{_CANCEL_NOTE}"
    reply = await turn.reply()
    assert reply.state is rl.ReplyState.CANCELLED
    assert await turn.span_outcomes() == [rl.SpanOutcome.CANCELLED]
    presentation = await turn.presentation()
    # The span exit writes the cancel note as a note segment below what the stream showed.
    assert [(segment.kind, segment.text) for segment in presentation.segments] == [("answer", "Partial answer")]
    assert presentation.trailing_note is not None
    assert (presentation.trailing_note.note, presentation.trailing_note.text) == (rl.NoteKind.CANCELLED, _CANCEL_NOTE)
    assert (turn.homeserver.bodies[-1], turn.homeserver.statuses[-1]) == (shown, "cancelled")
    final = await turn.final()
    assert final is not None
    assert final.payload is not None
    assert (_body(final.payload), final.payload[STREAM_STATUS_KEY]) == (shown, "cancelled")
    assert "ended_for" not in (ai_run(final.payload) or {})
    # A stopped stream writes no final answer of its own, so final_response_transform does not run on it.
    assert turn.hooks.fired == [
        ("cancelled", {"event_id": "$sent0", "failure_reason": "cancelled_by_user", "kind": "ai"}),
    ]
    [run] = turn.agent_runs()
    # The stopped run keeps its own messages: the prompt as the model read it, then the raw provider text and the stop note.
    assert is_recovered_run(run)
    assert _messages(run) == [("user", _MODEL_PROMPT), ("assistant", f"Partial answer{tail}\n\n{STOPPED_BY_USER_NOTE}")]
    assert not await turn.pending()


async def test_a_stopped_turn_holds_its_conversation_until_its_interrupted_record_is_stored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stopped turn's record can take longer to store than the streamer waits before cancelling its stream again.

    The conversation's next turn reads history once this turn ends, so it must find the stopped turn there. Stopped
    while it prepared its prompt, before its run stored anything, the record is its session's first row, which starts
    the session.
    """
    preparing = asyncio.Event()
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts={"default": [answer("Never sent.")]})
    turn.bot.orchestrator.hook_registry_state.registry = _hook_registry(
        turn.bot.config,
        turn.bot.runtime_paths,
        turn.hooks,
        session_started=True,
    )

    async def prepare_until_stopped(*_args: object, **_kwargs: object) -> None:
        preparing.set()
        await asyncio.Event().wait()

    monkeypatch.setattr("mindroom.ai._prepare_agent_run_context", prepare_until_stopped)
    storing = threading.Event()
    release = threading.Event()
    store = persist_interrupted_replay_snapshot

    def slow_store(**kwargs: Any) -> None:  # noqa: ANN401
        storing.set()
        release.wait(timeout=30)
        store(**kwargs)

    monkeypatch.setattr("mindroom.response_turn.persist_interrupted_replay_snapshot", slow_store)
    response = asyncio.create_task(turn.runner.generate_response(_plain_request(_target())))
    try:
        await asyncio.wait_for(preparing.wait(), timeout=10)
        await _wait_shown(turn, "Thinking...")
        assert await _stop(turn)
        assert await asyncio.wait_for(asyncio.to_thread(storing.wait, 10), timeout=15)
        # Past the 0.5 s after which the streamer cancels its stream again, the turn still waits for its record.
        done, _pending = await asyncio.wait({response}, timeout=1.5)
        assert response not in done
        assert turn.agent_runs() == []
    finally:
        release.set()

    assert await asyncio.wait_for(response, timeout=10) == Owned()
    assert (await turn.reply()).event_id == "$sent0"
    [run] = turn.agent_runs()
    assert is_interrupted_replay_run(run)
    assert turn.hooks.names == ["session_started", "cancelled"]


async def test_a_user_stop_while_a_whole_delivery_runs_the_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins a Stop while a reply delivered whole waits on the model: the placeholder becomes the cancel note."""
    running = asyncio.Event()
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"default": [_streams_then_blocks("Partial answer", running)]},
    )
    response = asyncio.create_task(turn.runner.generate_response(_plain_request(_target())))
    await asyncio.wait_for(running.wait(), timeout=10)
    await _wait_shown(turn, "Thinking...")

    assert await _stop(turn)
    assert await asyncio.wait_for(response, timeout=10) == Owned()
    assert (await turn.reply()).event_id == "$sent0"

    reply = await turn.reply()
    assert reply.state is rl.ReplyState.CANCELLED
    assert await turn.span_outcomes() == [rl.SpanOutcome.CANCELLED]
    presentation = await turn.presentation()
    # Nothing was shown, so the cancel note is the reply's only content.
    assert presentation.segments == ()
    assert presentation.trailing_note is not None
    assert (presentation.trailing_note.note, presentation.trailing_note.text) == (rl.NoteKind.CANCELLED, _CANCEL_NOTE)
    assert list(zip(turn.homeserver.bodies, turn.homeserver.statuses, strict=True)) == [
        ("Thinking...", "pending"),
        (_CANCEL_NOTE, "cancelled"),
    ]
    final = await turn.final()
    assert final is not None
    assert final.payload is not None
    assert (_body(final.payload), final.payload[STREAM_STATUS_KEY]) == (_CANCEL_NOTE, "cancelled")
    assert "ended_for" not in (ai_run(final.payload) or {})
    assert turn.hooks.fired == [
        ("cancelled", {"event_id": "$sent0", "failure_reason": "cancelled_by_user", "kind": "ai"}),
    ]
    [run] = turn.agent_runs()
    assert is_recovered_run(run)
    # CHARACTERIZATION: current behavior; history keeps model text the room never showed.
    assert _messages(run) == [("user", _MODEL_PROMPT), ("assistant", f"Partial answer\n\n{STOPPED_BY_USER_NOTE}")]
    assert not await turn.pending()


async def test_a_stop_while_the_stream_waits_for_matrix_records_the_turn_stopped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: type[_EchoTools],
) -> None:
    """Pins a Stop that lands while the stream consumer waits for a held room write, not for the model.

    With tool calls hidden, a tool start first flushes the text streamed so far,
    and that flush waits behind the held write. The model already asked for the
    tool, which never runs. The flush reaches the reply's records only after the
    Stop committed, so it is not sent and the note goes below what the room showed.
    """
    flushing = asyncio.Event()

    async def flush_behind_hold(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        flushing.set()
        await _flush_phase_boundary_if_needed(*args, **kwargs)

    monkeypatch.setattr("mindroom.streaming._flush_phase_boundary_if_needed", flush_behind_hold)

    async def wait_for_hold() -> None:
        await turn.homeserver.held.wait()

    first = [
        TextDelta("Partial "),
        Await(wait_for_hold),
        *calls(tool_call("echo", "call-1", text="hi"), content="answer"),
    ]
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        show_tool_calls=False,
        tools=[_ECHO_TOOL],
        scripts={"default": [first, answer("Never reached.")]},
    )
    turn.homeserver.hold_text = "Partial"
    response = asyncio.create_task(turn.runner.generate_response(_plain_request(_target())))
    # The Stop must land once the tool start reached the stream consumer, not merely once the model asked for the tool.
    await asyncio.wait_for(flushing.wait(), timeout=10)

    assert await _stop(turn)
    turn.homeserver.release.set()
    assert await asyncio.wait_for(response, timeout=10) == Owned()
    assert (await turn.reply()).event_id == "$sent0"

    assert echo_tool.calls == []
    reply = await turn.reply()
    assert reply.state is rl.ReplyState.CANCELLED
    assert not any("answer" in body for body in turn.homeserver.bodies)
    assert (turn.homeserver.bodies[-1], turn.homeserver.statuses[-1]) == (
        f"Partial\n\n{_CANCEL_NOTE}",
        "cancelled",
    )
    # The Stop lands while the consumer writes, outside the model's await, and the turn is still recorded stopped:
    # the run called a tool, so it stays as its own messages, the call answered, and ends with the note of the Stop.
    [run] = turn.agent_runs()
    assert (run.status, is_interrupted_replay_run(run)) == (RunStatus.completed, False)
    assert _messages(run)[1:] == [
        ("assistant", "answer"),
        ("tool", INTERRUPTED_CALL_RESULT),
        ("assistant", STOPPED_BY_USER_NOTE),
    ]
    assert (run.metadata or {})[MATRIX_RESPONSE_EVENT_ID_METADATA_KEY] == "$sent0"


@pytest.mark.parametrize(
    ("streaming", "text_first", "show_tool_calls"),
    [
        pytest.param(True, True, True, id="streamed-after-text"),
        pytest.param(True, False, True, id="streamed-before-text"),
        pytest.param(False, True, True, id="whole-tools-shown"),
        pytest.param(False, True, False, id="whole-tools-hidden"),
    ],
)
async def test_a_model_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    text_first: bool,
    show_tool_calls: bool,
) -> None:
    """Pins a model that raises mid-turn: the error text becomes the answer of a completed reply."""

    async def explode_once_shown() -> None:
        if streaming:
            await _wait_shown(turn, "Partial answer")
        await _explode()

    script = [TextDelta("Partial answer"), Await(explode_once_shown)] if text_first else [Await(_explode)]
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=streaming,
        show_tool_calls=show_tool_calls,
        scripts={"default": [script]},
    )

    assert await turn.runner.generate_response(_plain_request(_target())) == Owned()
    assert (await turn.reply()).event_id == "$sent0"

    # A collected reply keeps the partial text the stream would have shown.
    partial = "Partial answer" if text_first else ""
    # The error starts a paragraph of its own below the partial text.
    shown = f"{partial}\n\n{_MODEL_ERROR}" if partial else _MODEL_ERROR
    reply = await turn.reply()
    # CHARACTERIZATION: current behavior; a failed model run ends the reply completed, its error inside the answer.
    assert reply.state is rl.ReplyState.COMPLETED
    assert await turn.span_outcomes() == [rl.SpanOutcome.COMPLETED]
    presentation = await turn.presentation()
    assert [(segment.kind, segment.text) for segment in presentation.segments] == [("answer", shown)]
    assert presentation.trailing_note is None
    # CHARACTERIZATION: current behavior; the room is told the failed reply completed.
    assert (turn.homeserver.bodies[-1], turn.homeserver.statuses[-1]) == (shown, "completed")
    final = await turn.final()
    assert final is not None
    assert final.payload is not None
    assert final.payload[STREAM_STATUS_KEY] == "completed"
    assert "ended_for" not in (ai_run(final.payload) or {})
    # CHARACTERIZATION: current behavior; after_response, not message:cancelled, reports the failed reply.
    assert turn.hooks.names == (["transform", "after"] if streaming else ["before", "after"])
    assert turn.hooks.payload("after")["text"] == shown
    [run] = turn.agent_runs()
    assert is_interrupted_replay_run(run)
    assert _original_status(run) == "error"
    assert run.content == (f"{partial}\n\n" if partial else "") + "(turn failed before completion)"
    assert _messages(run) == [("user", _BARE_PROMPT), ("assistant", run.content)]
    assert not await turn.pending()


async def test_a_silent_schedule_that_reports_nothing_shows_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins a silent schedule whose model answers the no-report token: its pending parent retires.

    The before-response hook keeps its draft off the timeline.
    """
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts={"default": [answer("NO_REPLY")]})

    assert await turn.runner.generate_response(_silent_schedule(_plain_request(_target()))) == Owned()

    reply = await turn.reply()
    assert reply.state is rl.ReplyState.GONE
    assert reply.event_id is None
    assert await turn.span_outcomes() == [rl.SpanOutcome.SUPPRESSED]
    assert turn.homeserver.statuses == ["pending"]
    assert await turn.final() is None
    assert turn.hooks.fired == [
        ("before", {"text": "NO_REPLY", "kind": "ai"}),
        ("cancelled", {"event_id": None, "failure_reason": "silent_no_report", "kind": "ai"}),
    ]
    [run] = turn.agent_runs()
    assert run.status is RunStatus.completed
    assert not is_interrupted_replay_run(run)
    assert run.content == "NO_REPLY"
    assert not await turn.pending()


def _auditable_schedule(request: ResponseRequest, *, visible: bool = False) -> ResponseRequest:
    thread_id = request.response_envelope.target.source_thread_id
    task = {"task_id": "poll", "description": "Check for changes", "trigger_event_id": _SOURCE}
    source_kind = SCHEDULED_SOURCE_KIND if visible else SILENT_SCHEDULE_SOURCE_KIND
    origin = message_origin(sender_id=_REQUESTER, requester_id=_REQUESTER, source_kind=source_kind)
    return replace(
        request,
        response_envelope=replace(request.response_envelope, origin=origin),
        silent_schedule=task | ({"thread_id": thread_id} if thread_id else {}),
    )


@pytest.mark.parametrize(
    ("answer_text", "outcome", "show_tool_calls"),
    [
        ("NO_REPLY", "no_report", False),
        ("Disk full.", "suppressed", True),
        ("Disk full.", None, False),
        ("Disk full.", None, True),
    ],
)
async def test_silent_schedule_audits_exactly_one_terminal_event(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer_text: str,
    outcome: str | None,
    show_tool_calls: bool,
) -> None:
    """Only the hidden audit bypasses display settings and a cleared or redacted draft."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        show_tool_calls=show_tool_calls,
        tools=["calculator"],
        scripts={"default": [calls(tool_call("calculate", "check", action="multiply", a=6, b=7)), answer(answer_text)]},
    )
    turn.hooks.suppress = outcome == "suppressed"
    turn.hooks.redact_tool_trace = show_tool_calls
    # Standalone scope is also the executor's target for new_thread=True.
    target = _target(thread_id="$thread") if turn.hooks.suppress else MessageTarget.resolve(_ROOM, None, None)
    request = _auditable_schedule(_plain_request(target))
    assert await turn.runner.generate_response(request) == Owned()
    assert not await turn.pending()
    if outcome is None:
        assert not turn.homeserver.audits
        _, write = turn.homeserver.writes
        content = visible_content_from_content(write)
        assert _body(content).endswith(answer_text)
        assert content[SILENT_SCHEDULE_RUN_CONTENT_KEY] == {"version": 1, **(request.silent_schedule or {})}
        assert SILENT_SCHEDULE_CLEARTEXT_KEY not in content
        assert "m.relates_to" not in content
        if show_tool_calls:
            [call] = _trace_events(content)
            assert call["result_preview"] == "(redacted)"
            assert "args_preview" not in call
        else:
            assert TOOL_TRACE_CONTENT_KEY not in content
        return
    assert turn.homeserver.statuses == ["pending"]
    [content] = turn.homeserver.audits.values()
    assert content[SUPPRESS_PUSH_KEY] is content[SILENT_SCHEDULE_CLEARTEXT_KEY] is True
    assert content[SOURCE_KIND_KEY] == SILENT_SCHEDULE_SOURCE_KIND
    assert {"body", "msgtype"}.isdisjoint(content)
    audit = content[SILENT_SCHEDULE_RUN_CONTENT_KEY]
    started, ended = audit["started_at_ms"], audit["ended_at_ms"]
    assert type(started) is type(ended) is int
    assert 0 < started <= ended
    assert audit == {
        "version": 1,
        **(request.silent_schedule or {}),
        "outcome": outcome,
        "reply_id": (await turn.reply()).reply_id,
        "agent_name": "general",
        "started_at_ms": started,
        "ended_at_ms": ended,
        "prompt_preview": request.response_envelope.body,
    }
    if target.source_thread_id is None:
        assert "m.relates_to" not in content
    else:
        assert content["m.relates_to"] == {"rel_type": "m.reference", "event_id": target.source_thread_id}
    assert content[AI_RUN_METADATA_KEY]["status"] == "completed"
    assert content[AI_RUN_METADATA_KEY]["model"]
    [call] = _trace_events(content)
    assert call["tool_call_id"] == "check"
    assert call["tool_name"] == "calculate"
    assert "42" in call["result_preview"]


@pytest.mark.parametrize("unjournaled", [False, True], ids=["handoff", "unjournaled-sibling"])
async def test_silent_schedule_audit_keeps_nested_cli_handoff_in_presentation_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    unjournaled: bool,
) -> None:
    """A handoff's journal row must not displace the safe preview and position from the silent trace."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        show_tool_calls=False,
        tools=["shell", "calculator"],
        scripts={
            "default": [
                calls(tool_call("run_shell_command", "outer", args="check")),
                calls(tool_call("calculate", "later", action="multiply", a=6, b=7)),
                answer("NO_REPLY"),
            ],
        },
    )
    turn.bot.config.background_tool_jobs.enabled = True
    turn.bot.orchestrator.agent_cli_registry = running_api
    first, second = uuid4(), uuid4()
    second_started = asyncio.Event()

    async def run_shell_command(args: str) -> str:
        if args == "first":
            return "Read finished."
        if args == "second":
            second_started.set()
            await asyncio.Event().wait()
        shell_env = current_agent_cli_shell_env()
        assert shell_env is not None
        assert shell_env.window is not None
        owner = shell_cli_owner(running_api)
        if unjournaled:
            await settled_shell_call(owner, shell_env.window, first, "first")
        await settled_shell_call(owner, shell_env.window, second, "second")
        return "Check finished."

    install_scripted_shell(monkeypatch, run_shell_command)
    # Release the real job wait only after the second nested call starts, with no wall-clock race.
    monkeypatch.setattr("mindroom.tool_jobs.runtime.current_pending_human_messages", lambda: second_started)
    jobs = await tool_job_runtime(turn.bot.runtime_paths.storage_root)
    try:
        with background_runtime_scope(turn.bot.runtime_paths, jobs):
            assert await turn.runner.generate_response(_auditable_schedule(_plain_request(_target()))) == Owned()
    finally:
        await jobs.shutdown()

    [audit] = turn.homeserver.audits.values()
    assert audit[SILENT_SCHEDULE_RUN_CONTENT_KEY]["outcome"] == "no_report"
    outer, *siblings, handed_off, later = _trace_events(audit)
    expected_children = [str(first), str(second)] if unjournaled else [str(second)]
    assert [event["tool_call_id"] for event in (outer, *siblings, handed_off, later)] == [
        "outer",
        *expected_children,
        "later",
    ]
    if unjournaled:
        assert siblings[0]["result_preview"] == "Read finished."
    assert "42" in later["result_preview"]
    assert handed_off["type"] == "tool_call_completed"
    assert handed_off["args_preview"] == "args=second"
    assert handed_off["background_job_id"] == json.loads(outer["result_preview"])["job_id"]
    assert {"result_preview", "is_error"}.isdisjoint(handed_off)


@pytest.mark.parametrize(
    ("source_kind", "answer_text"),
    [(REACTIVE_TRIGGER_SOURCE_KIND, "NO_REPLY"), (EXTERNAL_TRIGGER_SOURCE_KIND, "Disk full.")],
)
async def test_silent_trigger_wake_dispatches_and_settles_in_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str,
    answer_text: str,
) -> None:
    """Run a journaled hidden wake all the way through the model and Matrix outbox."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        seed_source=False,
        show_tool_calls=False,
        before_response=False,
        tools=["calculator"],
        scripts={"default": [calls(tool_call("calculate", "check", action="multiply", a=6, b=7)), answer(answer_text)]},
    )
    sender = turn.bot.matrix_id.full_id
    task = {"task_id": "tr_silent_demo", "description": "Check disk usage"}
    await _dispatch_room_message(
        turn,
        _SOURCE,
        2,
        {
            "body": "Check disk usage",
            "m.mentions": {"user_ids": [sender]},
            ORIGINAL_SENDER_KEY: _REQUESTER,
            SOURCE_KIND_KEY: source_kind,
            SILENT_SCHEDULE_CLEARTEXT_KEY: True,
            SILENT_SCHEDULE_RUN_CONTENT_KEY: task,
        },
        sender=sender,
        kind=EventKind.SCHEDULE_TRIGGER,
    )
    await drain_coalescing(turn.bot)
    assert not await turn.pending()
    assert not tuple(tmp_path.rglob(".mindroom/scheduled_runs/*.json"))
    assert turn.bot.client.room_typing.await_args_list == []
    expected = {"version": 1, **task, "trigger_event_id": _SOURCE}
    if answer_text == "NO_REPLY":
        assert turn.homeserver.statuses[0] == "pending"
        assert "completed" not in turn.homeserver.statuses
        [content] = turn.homeserver.audits.values()
        assert content[SOURCE_KIND_KEY] == source_kind
        assert content[SILENT_SCHEDULE_CLEARTEXT_KEY] is content[SUPPRESS_PUSH_KEY] is True
        assert expected.items() <= content[SILENT_SCHEDULE_RUN_CONTENT_KEY].items()
        assert content[SILENT_SCHEDULE_RUN_CONTENT_KEY]["outcome"] == "no_report"
        assert content[AI_RUN_METADATA_KEY]["status"] == "completed"
        [call] = _trace_events(content)
        assert call["tool_call_id"] == "check"
        assert "42" in call["result_preview"]
    else:
        assert not turn.homeserver.audits
        content = visible_content_from_content(turn.homeserver.writes[-1])
        assert _body(content) == answer_text
        assert content[SILENT_SCHEDULE_RUN_CONTENT_KEY] == expected
        assert SILENT_SCHEDULE_CLEARTEXT_KEY not in content
        assert all(not _trace_events(write) for write in turn.homeserver.writes)
    assert "m.relates_to" not in content


@pytest.mark.parametrize("report", [True, False], ids=["report", "no-report"])
@pytest.mark.parametrize("presence_error", [False, True], ids=["offline", "presence-error"])
async def test_visible_automation_streams_before_it_knows_whether_it_has_a_report(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    report: bool,
    presence_error: bool,
) -> None:
    """A blocked visible run owns a stoppable reply; only its terminal result decides whether to keep it."""
    running, release = asyncio.Event(), asyncio.Event()

    text = "NO_REPORT is a different word." if report else "  no_REpLy  "
    terminal = answer(text)
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=["calculator"],
        scripts={
            "default": [
                calls(tool_call("calculate", "check", action="multiply", a=6, b=7)),
                [*terminal[:-2], _blocks(running, release), *terminal[-2:]],
            ],
        },
    )
    if presence_error:
        turn.bot.client.get_presence.return_value = nio.PresenceGetError(message="presence disabled")
    sender = turn.bot.matrix_id.full_id
    await _dispatch_room_message(
        turn,
        _SOURCE,
        2,
        {
            "body": "Check disk usage",
            "msgtype": "m.text",
            "m.mentions": {"user_ids": [sender]},
            ORIGINAL_SENDER_KEY: _REQUESTER,
            SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
            PER_FIRE_THREAD_ROOT_KEY: True,
        },
        sender=sender,
    )
    response = asyncio.create_task(drain_coalescing(turn.bot))
    try:
        await asyncio.wait_for(running.wait(), timeout=10)
        assert turn.homeserver.statuses[0:1] == ["pending"]
        await _wait_shown(turn, "calculate")
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
        reply = await turn.reply()
        assert reply.event_id is not None
        assert reply.stop_button_event_id is not None
        assert await turn.bot._delivery_gateway.accepts_reply_stop(reply.event_id, _ROOM)
        if report:
            await _wait_shown(turn, "a different word.")
        else:
            assert all("no_" not in body.casefold() for body in turn.homeserver.bodies)
        assert not turn.homeserver.audits
        assert await turn.pending()
    finally:
        release.set()
        await asyncio.wait_for(response, timeout=10)
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)

    final = await turn.reply()
    redacted = {call.args[1] for call in turn.bot.client.room_redact.await_args_list}
    assert final.stop_button_event_id is None
    assert reply.stop_button_event_id in redacted
    if report:
        assert final.state is rl.ReplyState.COMPLETED
        assert final.event_id == reply.event_id
        assert turn.homeserver.writes[-1]["m.relates_to"]["event_id"] == reply.event_id
        assert turn.homeserver.bodies[-1].endswith(text)
        assert turn.hooks.names == ["transform", "after"]
        assert not turn.homeserver.audits
        assert reply.event_id not in redacted
    else:
        assert all("no_" not in body.casefold() for body in turn.homeserver.bodies)
        assert final.state is rl.ReplyState.GONE
        assert final.event_id is None
        assert reply.event_id in redacted
        assert _SOURCE not in redacted
        [audit] = turn.homeserver.audits.values()
        assert audit[SUPPRESS_PUSH_KEY] is True
        assert audit["m.relates_to"] == {"rel_type": "m.reference", "event_id": _SOURCE}
        assert audit[SILENT_SCHEDULE_RUN_CONTENT_KEY]["outcome"] == "no_report"
        assert turn.hooks.names == ["before", "cancelled"]
    assert not await turn.pending()


@pytest.mark.parametrize("ending", ["report", "no-report", "stop", "hook"])
async def test_silent_automation_owns_a_live_reply_until_it_settles(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    """A hidden wake streams ordinary text and owns one stoppable reply until settlement."""
    running, release = asyncio.Event(), asyncio.Event()
    prefix = "Check complete.\n\nno_REpLy" if ending in {"no-report", "stop"} else "```text\nNO_REPLY"
    text = prefix if ending in {"no-report", "stop"} else prefix + "\n```\n\nDisk full."
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        before_response=ending == "hook",
        tools=["calculator"],
        scripts={
            "default": [
                calls(tool_call("calculate", "check", action="multiply", a=6, b=7)),
                [TextDelta(prefix), _blocks(running, release), TextDelta(text[len(prefix) :]), *answer(text)[-2:]],
            ],
        },
    )
    turn.hooks.rewrite = "Public summary." if ending == "hook" else None
    turn.hooks.transform_suffix = " (checked)"
    sender = turn.bot.matrix_id.full_id
    await _dispatch_room_message(
        turn,
        _SOURCE,
        2,
        {
            "body": "Check the boiler",
            "m.mentions": {"user_ids": [sender]},
            ORIGINAL_SENDER_KEY: _REQUESTER,
            SOURCE_KIND_KEY: REACTIVE_TRIGGER_SOURCE_KIND,
            SILENT_SCHEDULE_CLEARTEXT_KEY: True,
            SILENT_SCHEDULE_RUN_CONTENT_KEY: {"task_id": "boiler", "description": "Check the boiler"},
        },
        sender=sender,
        kind=EventKind.SCHEDULE_TRIGGER,
    )
    response = asyncio.create_task(drain_coalescing(turn.bot))
    try:
        await asyncio.wait_for(running.wait(), timeout=10)
        if ending == "hook":
            assert turn.homeserver.statuses == ["pending"]
        else:
            await _wait_shown(turn, prefix)
            await _wait_shown(turn, "`calculate` [1]")
        live = await _wait_stop_button(turn)
        assert live.event_id is not None
        assert await turn.bot._delivery_gateway.accepts_reply_stop(live.event_id, _ROOM)
        assert turn.homeserver.statuses[0] == "pending"
        for write in turn.homeserver.writes:
            content = visible_content_from_content(write)
            assert content["io.mindroom.start_collapsed"] is content[SUPPRESS_PUSH_KEY] is True
            assert content["msgtype"] == "m.notice"
            assert content[CONVERSATION_CONTENT_KEY] is True
            assert SILENT_SCHEDULE_CLEARTEXT_KEY not in content
        assert not turn.bot.client.room_typing.await_args_list
        assert await turn.pending()
        assert not turn.homeserver.audits
        if ending == "stop":
            assert await _stop(turn)
    finally:
        release.set()
        await asyncio.wait_for(response, timeout=10)

    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
    assert not await turn.pending()
    final = await turn.reply()
    redacted = {call.args[1] for call in turn.bot.client.room_redact.await_args_list}
    assert live.stop_button_event_id in redacted
    if ending == "no-report":
        assert (final.state, final.event_id) == (rl.ReplyState.GONE, None)
        assert live.event_id in redacted
        assert _SOURCE not in redacted
        assert "completed" not in turn.homeserver.statuses
        [audit] = turn.homeserver.audits.values()
        assert audit[SILENT_SCHEDULE_RUN_CONTENT_KEY]["outcome"] == "no_report"
        assert audit[SUPPRESS_PUSH_KEY] is True
        assert [item["tool_call_id"] for item in _trace_events(audit)] == ["check"]
        assert turn.hooks.names == ["cancelled"]
        return

    assert not turn.homeserver.audits
    assert final.event_id == live.event_id
    assert live.event_id not in redacted
    terminal = turn.homeserver.writes[-1]
    assert terminal["m.relates_to"]["event_id"] == live.event_id
    assert "io.mindroom.start_collapsed" not in visible_content_from_content(terminal)
    if ending == "stop":
        assert final.state is rl.ReplyState.CANCELLED
        assert _body(terminal).endswith(f"{prefix}\n\n{_CANCEL_NOTE}")
    elif ending == "hook":
        assert final.state is rl.ReplyState.COMPLETED
        assert turn.homeserver.statuses == ["pending", "completed"]
        assert _body(terminal) == "Public summary."
        assert turn.hooks.payload("before")["text"].endswith(text)
    else:
        assert final.state is rl.ReplyState.COMPLETED
        assert _body(terminal).endswith(text + turn.hooks.transform_suffix)
        assert turn.hooks.names == ["transform", "after"]
        assert not await turn.bot._delivery_gateway.accepts_reply_stop(live.event_id, _ROOM)


async def test_silent_automation_retires_its_first_stream_write_when_the_placeholder_cannot_prepare(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient encryption lookup can leave the narration itself to create the provisional reply."""
    narration = "Checking the boiler."

    async def sync_room() -> None:
        # The eager create failed before enqueue; the next sync fills the client room cache.
        get_state_mock.assert_any_await(_ROOM, "m.room.encryption")
        principal = turn.bot.journal_principal()
        assert await principal.load_matrix_delivery(delivery_id=_SOURCE, stage=DeliveryStage.INITIAL) is None
        reply = await turn.reply()
        assert reply.event_id is None
        assert not reply.placeholder_only
        turn.bot.client.rooms[_ROOM] = nio.MatrixRoom(_ROOM, turn.bot.matrix_id.full_id)

    async def wait_for_narration() -> None:
        await _wait_shown(turn, narration)

    terminal = "\n\nNO_REPLY"
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        before_response=False,
        scripts={
            "default": [
                [
                    Await(sync_room),
                    TextDelta(narration),
                    Await(wait_for_narration),
                    TextDelta(terminal),
                    *answer(narration + terminal)[-2:],
                ],
            ],
        },
    )
    # End the run before the next checkpoint; the first stream write is always immediate.
    turn.bot.config.defaults.streaming = StreamingConfig(
        update_interval=60,
        min_update_interval=60,
        max_idle=60,
        live_frames=False,
    )
    turn.bot.client.rooms = {}
    unavailable = nio.RoomGetStateEventError("unavailable", "M_UNKNOWN", http_status=503)
    missing = nio.RoomGetStateEventError("not found", "M_NOT_FOUND")

    def get_state(_room_id: str, event_type: str, _state_key: str = "") -> nio.RoomGetStateEventError:
        return unavailable if event_type == "m.room.encryption" else missing

    get_state_mock = AsyncMock(side_effect=get_state)
    turn.bot.client.room_get_state_event = get_state_mock
    request = _auditable_schedule(_plain_request(_target(thread_id="$thread")))
    assert await turn.runner.generate_response(request) == Owned()

    assert turn.homeserver.statuses[:1] == [STREAM_STATUS_PENDING]
    assert turn.homeserver.bodies[0] == narration
    assert turn.homeserver.writes[0][SUPPRESS_PUSH_KEY] is True
    assert turn.homeserver.writes[0]["io.mindroom.start_collapsed"] is True
    parent = next(iter(turn.homeserver.events.values()))
    final = await turn.reply()
    assert final.state is rl.ReplyState.GONE
    assert final.event_id is None
    assert not await turn.pending()
    assert turn.homeserver.statuses == [STREAM_STATUS_PENDING]
    assert parent in {call.args[1] for call in turn.bot.client.room_redact.await_args_list}
    [audit] = turn.homeserver.audits.values()
    assert audit[SUPPRESS_PUSH_KEY] is True
    assert audit["m.relates_to"] == {"rel_type": "m.reference", "event_id": "$thread"}
    expected = {"outcome": "no_report", "trigger_event_id": _SOURCE, "reply_id": final.reply_id}
    assert expected.items() <= audit[SILENT_SCHEDULE_RUN_CONTENT_KEY].items()


@pytest.mark.parametrize(
    ("streaming", "final_text"),
    [
        pytest.param(True, "Disk is almost full.", id="streamed"),
        pytest.param(False, "Disk is almost full.", id="collected"),
        pytest.param(True, "", id="streamed-empty"),
    ],
)
async def test_silent_team_model_switch_reports_only_its_continued_finding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    final_text: str,
) -> None:
    """A spent model attempt's narration is provisional, even if the continuation is empty."""
    no_report = answer("NO_REPLY", chunk=2)
    scripts = _team_scripts(consensus=no_report if final_text else answer("Switching models."))
    scripts["writer-model"] = [
        calls(tool_call("thread_model", "switch", action="switch", model_name="large", when="after-toolcall")),
    ]
    scripts["checker-model"] = [no_report]
    scripts["large"] = [answer(final_text)]
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts=scripts, before_response=False)
    turn.bot.config.models["large"] = ModelConfig(provider="openai", id="large-model")
    turn.bot.config.agents["writer"].tools = ["thread_model"]
    turn.bot.config.defaults.enable_streaming = streaming

    assert await _team_reply(turn, _auditable_schedule(_plain_request(_target(thread_id="$thread")))) == Owned()

    [continued] = turn.models["large"].requests
    assert continued.messages[-1].meta.runtime_event == "attempt"
    assert "MODEL SWITCH TOOL CALL COMPLETED" in continued.messages[-1].get_content_string()
    reply = await turn.reply()
    assert turn.homeserver.statuses[0] == "pending"
    same_parent = turn.homeserver.writes[-1]
    if final_text:
        assert reply.state is rl.ReplyState.COMPLETED
        assert same_parent["m.relates_to"]["event_id"] == reply.event_id
        assert final_text in _body(same_parent)
        assert "NO_REPLY" not in _body(same_parent)
        assert not turn.homeserver.audits
    else:
        assert reply.state is rl.ReplyState.GONE
        assert "completed" not in turn.homeserver.statuses
        [audit] = turn.homeserver.audits.values()
        assert audit[SILENT_SCHEDULE_RUN_CONTENT_KEY]["outcome"] == "no_report"


@pytest.mark.parametrize("final_text", ["", "Disk is almost full."], ids=["blank", "finding"])
async def test_silent_agent_model_switch_reports_only_its_continued_finding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    final_text: str,
) -> None:
    """A blank continuation must not promote the spent model's streamed narration to a finding."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        before_response=False,
        tools=["thread_model"],
        scripts={
            "default": [
                calls(
                    tool_call("thread_model", "switch", action="switch", model_name="large", when="after-toolcall"),
                    content="Switching models.",
                ),
            ],
            "large": [answer(final_text)],
        },
    )
    turn.bot.config.models["large"] = ModelConfig(provider="openai", id="large-model")
    request = _auditable_schedule(_plain_request(_target(thread_id="$thread")))

    assert await turn.runner.generate_response(request) == Owned()

    [continued] = turn.models["large"].requests
    assert continued.messages[-1].meta.runtime_event == "attempt"
    assert "MODEL SWITCH TOOL CALL COMPLETED" in continued.messages[-1].get_content_string()
    assert any("Switching models." in body for body in turn.homeserver.bodies)
    reply = await turn.reply()
    if final_text:
        assert reply.state is rl.ReplyState.COMPLETED
        assert turn.homeserver.writes[-1]["m.relates_to"]["event_id"] == reply.event_id
        assert final_text in turn.homeserver.bodies[-1]
        assert not turn.homeserver.audits
    else:
        assert reply.state is rl.ReplyState.GONE
        [audit] = turn.homeserver.audits.values()
        assert audit[SILENT_SCHEDULE_RUN_CONTENT_KEY]["outcome"] == "no_report"


@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "collected"])
async def test_silent_provider_error_completes_the_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    """A provider failure settles a started receipt, and a late whole-answer hook cannot hide its live reply."""
    reached, fail = asyncio.Event(), asyncio.Event()
    narration = "Checking the room."
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        before_response=False,
        scripts={"default": [[TextDelta(narration), _blocks(reached, fail), Await(_explode)]]},
    )
    turn.bot.config.defaults.enable_streaming = streaming
    request = _auditable_schedule(_plain_request(_target()))
    response = asyncio.create_task(turn.runner.generate_response(request))
    try:
        await asyncio.wait_for(reached.wait(), timeout=10)
        [receipt] = tmp_path.rglob(".mindroom/scheduled_runs/*.json")
        assert json.loads(receipt.read_text())["status"] == "started"
        event_id = (await turn.reply()).event_id
        assert event_id is not None
        if streaming:
            await _wait_shown(turn, narration)
            turn.hooks.suppress = True
            turn.bot.orchestrator.hook_registry_state.registry = _hook_registry(
                turn.bot.config,
                turn.bot.runtime_paths,
                turn.hooks,
            )
    finally:
        fail.set()
        assert await asyncio.wait_for(response, timeout=10) == Owned()

    terminal = turn.homeserver.writes[-1]
    assert terminal["m.relates_to"]["event_id"] == event_id
    assert ai_run(visible_content_from_content(terminal))["status"] == "error"
    assert "before" not in turn.hooks.names
    result = json.loads(receipt.read_text())
    assert (result["status"], result["result"]) == ("completed", "reported")


@pytest.mark.parametrize(
    ("source_kind", "id_metadata", "task_id", "thread_id", "show_tool_calls", "failed_tool"),
    [
        (SCHEDULED_SOURCE_KIND, {"io.mindroom.scheduled_task_id": "poll"}, "poll", _SOURCE, True, False),
        (SCHEDULED_SOURCE_KIND, {}, _SOURCE, _SOURCE, False, False),
        (
            REACTIVE_TRIGGER_SOURCE_KIND,
            {"io.mindroom.reactive_trigger.id": "reactive"},
            "reactive",
            "$thread",
            False,
            False,
        ),
        (EXTERNAL_TRIGGER_SOURCE_KIND, {"io.mindroom.external_trigger.id": "callback"}, "callback", None, False, False),
        pytest.param(EXTERNAL_TRIGGER_SOURCE_KIND, {}, _SOURCE, None, True, True, id="completed-after-tool-error"),
        pytest.param(
            HOOK_DISPATCH_SOURCE_KIND,
            {
                HOOK_SOURCE_KEY: "service-check:bot:ready",
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
                SCHEDULED_TASK_ID_KEY: "poll",
            },
            _SOURCE,
            "$thread",
            True,
            False,
            id="startup-hook",
        ),
    ],
)
async def test_visible_automation_no_reply_audits_without_showing_a_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str,
    id_metadata: dict[str, object],
    task_id: str,
    thread_id: str | None,
    show_tool_calls: bool,
    failed_tool: bool,
) -> None:
    """A visible, addressed wake does real work but emits only one audit for a standalone marker."""
    tool = (
        tool_call("unavailable_tool", "check")
        if failed_tool
        else tool_call("calculate", "check", action="multiply", a=6, b=7)
    )
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        seed_source=False,
        show_tool_calls=show_tool_calls,
        tools=["calculator"],
        scripts={
            "default": [
                calls(tool),
                answer("  no_REpLy  ", usage(42, 3)),
            ],
        },
    )
    if thread_id is None:
        turn.bot.config.agents["general"].thread_mode = "room"
    sender = turn.bot.matrix_id.full_id
    content: dict[str, object] = {
        "body": "Check disk usage",
        "msgtype": "m.text",
        "m.mentions": {"user_ids": [sender]},
        ORIGINAL_SENDER_KEY: _REQUESTER,
        SOURCE_KIND_KEY: source_kind,
        **id_metadata,
    }
    if thread_id == _SOURCE:
        content[PER_FIRE_THREAD_ROOT_KEY] = True
    elif thread_id is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    if source_kind == HOOK_DISPATCH_SOURCE_KIND:
        sender = entity_identity_registry(turn.bot.config, turn.bot.runtime_paths).current_id("writer").full_id
    await _dispatch_room_message(turn, _SOURCE, 2, content, sender=sender)
    await drain_coalescing(turn.bot)

    assert turn.homeserver.statuses[0] == "pending"
    assert set(turn.homeserver.statuses) <= {"pending", "streaming"}
    assert all("no_" not in body.casefold() for body in turn.homeserver.bodies)
    assert all(content["msgtype"] == "m.notice" for content in turn.homeserver.writes)
    [audit] = turn.homeserver.audits.values()
    assert len(turn.homeserver.audit_attempts) == 1
    assert audit[SOURCE_KIND_KEY] == source_kind
    assert audit[SILENT_SCHEDULE_CLEARTEXT_KEY] is audit[SUPPRESS_PUSH_KEY] is True
    run = audit[SILENT_SCHEDULE_RUN_CONTENT_KEY]
    assert (run["outcome"], run["task_id"], run["trigger_event_id"], run.get("thread_id")) == (
        "no_report",
        task_id,
        _SOURCE,
        thread_id,
    )
    relation = {"rel_type": "m.reference", "event_id": thread_id} if thread_id else None
    assert audit.get("m.relates_to") == relation
    assert 0 < run["started_at_ms"] <= run["ended_at_ms"]
    assert audit[AI_RUN_METADATA_KEY]["status"] == "completed"
    assert audit[AI_RUN_METADATA_KEY]["usage"]["total_tokens"] == 45
    reply = await turn.reply()
    assert reply.event_id is None
    if show_tool_calls:
        [call] = _trace_events(audit)
        assert call["tool_call_id"] == "check"
        assert bool(call.get("is_error")) is failed_tool
        assert ("does not exist" if failed_tool else "42") in call["result_preview"]
    else:
        assert await turn.bot._reply_runtime.reply_tool_calls(reply.reply_id)
        assert TOOL_TRACE_CONTENT_KEY not in audit
    assert not await turn.pending()
    assert turn.bot.client.room_typing.await_args_list
    redacted = {call.args[1] for call in turn.bot.client.room_redact.await_args_list}
    assert "$sent0" in redacted
    assert _SOURCE not in redacted


@pytest.mark.parametrize(
    ("recover_early", "streaming"),
    [
        pytest.param(False, False, id="after-settlement"),
        pytest.param(True, False, id="before-settlement"),
        pytest.param(False, True, id="streamed-tool-before-settlement"),
    ],
)
async def test_visible_no_report_audits_even_when_the_pending_create_lost_its_ack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recover_early: bool,
    streaming: bool,
) -> None:
    """One no-report audit settles the source even when progress has no acknowledged parent to edit."""
    running, release = asyncio.Event(), asyncio.Event()
    script = [[_blocks(running, release), *answer("NO_REPLY")]]
    if streaming:
        script = [calls(tool_call("calculate", "check", action="multiply", a=6, b=7)), answer("NO_REPLY")]
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=streaming,
        tools=["calculator"] if streaming else [],
        scripts={"default": script},
    )
    turn.bot.config.defaults.enable_streaming = streaming
    turn.homeserver.lose_pending_ack = True
    request = _auditable_schedule(_plain_request(_target(thread_id="$thread")), visible=True)
    if streaming:
        assert await turn.runner.generate_response(request) == Owned()
        parent = next(iter(turn.homeserver.events.values()))
    else:
        run = asyncio.create_task(turn.runner.generate_response(request))
        try:
            await asyncio.wait_for(running.wait(), timeout=10)
            assert set(turn.homeserver.statuses) == {"pending"}
            [parent] = turn.homeserver.events.values()
            assert (await turn.reply()).event_id is None
            assert await turn.pending()
            if recover_early:
                turn.homeserver.lose_pending_ack = False
                assert (await turn.bot._delivery_gateway.recover_deliveries()).recovered == 1
                assert (await turn.reply()).event_id == parent
        finally:
            release.set()
            assert await asyncio.wait_for(run, timeout=10) == Owned()

    assert await turn.span_outcomes() == [rl.SpanOutcome.SUPPRESSED]
    assert not await turn.pending()
    assert (await turn.reply()).event_id is None
    [audit] = turn.homeserver.audits.values()
    assert audit[SUPPRESS_PUSH_KEY] is True
    assert audit["m.relates_to"] == {"rel_type": "m.reference", "event_id": "$thread"}
    assert audit[SILENT_SCHEDULE_RUN_CONTENT_KEY]["outcome"] == "no_report"
    if streaming:
        [call] = _trace_events(audit)
        assert call["tool_call_id"] == "check"
        assert "42" in call["result_preview"]
    turn.homeserver.lose_pending_ack = False
    assert (await turn.bot._delivery_gateway.recover_deliveries()).recovered == int(not recover_early)
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
    assert (await turn.bot._delivery_gateway.recover_deliveries()).complete
    assert parent in {call.args[1] for call in turn.bot.client.room_redact.await_args_list}
    assert (await turn.reply()).event_id is None
    assert len(turn.homeserver.audit_attempts) == 1
    assert len(turn.models["default"].requests) == (2 if streaming else 1)
    [run_record] = stored_runs(turn.bot.config, turn.bot.runtime_paths, request.response_envelope.target.session_id)
    assert (run_record.metadata or {}).get(MATRIX_RESPONSE_EVENT_ID_METADATA_KEY) is None


@pytest.mark.parametrize(
    "scenario",
    [
        "report",
        "disabled",
        "empty",
        "error",
        "preparation-error",
        "hook-veto",
        "hook-error",
        "hook-rewrite",
        "hook-wake",
        "hook-chain",
        "hook-untrusted",
        "relay",
        "untrusted",
    ],
)
async def test_visible_automation_no_reply_excludes_reports_and_non_automation(  # noqa: C901
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """Hold only eligible automation reports; still deliver errors, and keep ordinary marker text visible."""
    text = {"report": "Disk full.\n\nNO_REPLY", "disabled": "Disk full.", "empty": "After retry."}.get(
        scenario,
        "NO_REPLY",
    )
    scripts = {"error": [[Await(_explode)]], "empty": [answer(""), answer(text)]}
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        seed_source=False,
        scripts={"default": scripts.get(scenario, [answer(text)])},
    )
    if scenario == "disabled":
        turn.bot.config.defaults.enable_streaming = False
    if scenario == "preparation-error":
        monkeypatch.setattr(
            turn.runner,
            "_prepare_request_after_lock",
            AsyncMock(side_effect=RuntimeError("model exploded")),
        )
    turn.hooks.suppress = scenario == "hook-veto"
    if scenario == "hook-rewrite":
        turn.hooks.rewrite = "A finding added by the hook."
    if scenario == "hook-error":
        # Plugin callback exceptions are normally isolated; exercise an exception escaping the hook service.
        hooks = turn.runner.deps.delivery_gateway.deps.response_hooks
        monkeypatch.setattr(hooks, "apply_before_response", AsyncMock(side_effect=RuntimeError("hook down")))
    sender = turn.bot.matrix_id.full_id
    content: dict[str, object] = {
        "body": "Check disk usage",
        "msgtype": "m.text",
        "m.mentions": {"user_ids": [sender]},
        ORIGINAL_SENDER_KEY: _REQUESTER,
        SOURCE_KIND_KEY: {
            "hook-wake": HOOK_DISPATCH_SOURCE_KIND,
            "hook-chain": HOOK_DISPATCH_SOURCE_KIND,
            "hook-untrusted": HOOK_DISPATCH_SOURCE_KIND,
            "relay": TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
        }.get(scenario, EXTERNAL_TRIGGER_SOURCE_KIND),
    }
    if scenario == "relay":
        content[AUTOMATION_ORIGIN_KEY] = EXTERNAL_TRIGGER_SOURCE_KIND
    elif scenario in {"hook-chain", "hook-untrusted"}:
        event_name = "message:received" if scenario == "hook-chain" else "bot:ready"
        content[HOOK_SOURCE_KEY] = f"service-check:{event_name}"
        content[HOOK_MESSAGE_RECEIVED_DEPTH_KEY] = 1
    transport_sender = _REQUESTER if scenario in {"untrusted", "hook-untrusted"} else sender
    await _dispatch_room_message(turn, _SOURCE, 2, content, sender=transport_sender)
    await drain_coalescing(turn.bot)

    assert not turn.homeserver.audits
    if scenario == "hook-veto":
        assert set(turn.homeserver.statuses) <= {"pending", "streaming"}
        assert (await turn.reply()).state is rl.ReplyState.GONE
        assert all("no_" not in body.casefold() for body in turn.homeserver.bodies)
    elif scenario == "hook-error":
        assert turn.homeserver.bodies[-1] == "Response failed. Please retry."
        assert SILENT_SCHEDULE_RUN_CONTENT_KEY not in turn.homeserver.writes[-1]
        assert (await turn.reply()).state is rl.ReplyState.FAILED
    elif scenario == "hook-rewrite":
        assert turn.homeserver.bodies[-1] == turn.hooks.rewrite
        assert turn.hooks.names == ["before", "after"]
    elif scenario in {"report", "disabled", "empty", "error", "preparation-error"}:
        assert turn.homeserver.bodies[-1] == (_MODEL_ERROR if scenario.endswith("error") else text)
        report = visible_content_from_content(turn.homeserver.writes[-1])
        assert SILENT_SCHEDULE_RUN_CONTENT_KEY not in report
        assert SILENT_SCHEDULE_CLEARTEXT_KEY not in report
        if scenario == "disabled":
            assert turn.homeserver.statuses == ["pending", "completed"]
            assert turn.hooks.names == ["before", "after"]
    else:
        assert turn.homeserver.statuses[0] == "pending"
        assert "streaming" in turn.homeserver.statuses
        assert turn.homeserver.bodies[-1] == "NO_REPLY"
    assert not await turn.pending()


@pytest.mark.parametrize(
    ("veto", "replay", "final_text"),
    [
        pytest.param(False, False, "", id="keep"),
        pytest.param(False, False, " \n", id="keep-with-whitespace"),
        pytest.param(True, False, "", id="veto"),
        pytest.param(True, True, "", id="replay-veto"),
    ],
)
async def test_visible_automation_runs_before_response_for_a_tool_only_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    veto: bool,
    replay: bool,
    final_text: str,
) -> None:
    """Tool progress is not prior answer text, even across a restart: a veto can still retire the reply."""
    running, release, interrupted = asyncio.Event(), asyncio.Event(), asyncio.Event()
    check = calls(tool_call("calculate", "check", action="multiply", a=6, b=7))
    script = [check, [_blocks(running, release), *answer(final_text)]]
    if replay:
        script[:0] = [
            calls(tool_call("calculate", "first", action="multiply", a=2, b=3)),
            [_blocks(interrupted)],
        ]
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        tools=["calculator"],
        scripts={"default": script},
    )
    turn.hooks.suppress = veto
    request = _auditable_schedule(_plain_request(_target()), visible=True)
    marker = "🔧 `calculate` [1]"
    original_event_id = None
    if replay:
        await _shut_down_after_showing(turn, interrupted, marker, request=request)
        original_event_id = (await turn.reply()).event_id
        assert original_event_id is not None
        await _restart_reply_runtime(turn)
    response = asyncio.create_task(turn.runner.generate_response(request))
    try:
        await asyncio.wait_for(running.wait(), timeout=10)
        await _wait_shown(turn, _RESTART_INTERRUPTED_RESPONSE_NOTE if replay else marker)
        prior = await turn.reply()
        assert prior.event_id is not None
        assert prior.stop_button_event_id is not None
        if replay:
            assert prior.event_id == original_event_id
    finally:
        release.set()
        assert await asyncio.wait_for(response, timeout=10) == Owned()
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)

    if not replay:
        assert turn.hooks.payload("before")["text"].rstrip() == marker
    if veto:
        assert turn.hooks.names == ["before", "cancelled"]
        assert "completed" not in turn.homeserver.statuses
    else:
        assert turn.homeserver.bodies[-1].rstrip() == marker
    reply = await turn.reply()
    assert reply.state is (rl.ReplyState.GONE if veto else rl.ReplyState.COMPLETED)
    assert (reply.event_id, reply.stop_button_event_id) == (None if veto else prior.event_id, None)
    redacted = {call.args[1] for call in turn.bot.client.room_redact.await_args_list}
    assert prior.stop_button_event_id in redacted
    assert (prior.event_id in redacted) is veto
    if replay:
        assert await turn.final() is None
        assert reply.owed_write is None
        assert not reply.redaction_pending
    assert len(turn.models["default"].requests) == (4 if replay else 2)  # No empty retry.
    assert not turn.homeserver.audits
    assert not await turn.pending()


async def test_visible_automation_runs_before_response_for_an_empty_answer_with_hidden_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before-response hooks can supply a finding after a successful but textless tool run."""
    check = calls(tool_call("calculate", "check", action="multiply", a=6, b=7))
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        show_tool_calls=False,
        tools=["calculator"],
        scripts={"default": [check, answer("")]},
    )
    turn.hooks.rewrite = "A finding added by the hook."

    assert await turn.runner.generate_response(_auditable_schedule(_plain_request(_target()), visible=True)) == Owned()

    assert turn.hooks.names == ["before", "after"]
    assert turn.hooks.payload("before")["text"] == ""
    assert len(turn.models["default"].requests) == 2  # The tool ran and the model did not retry the empty answer.
    parent = next(iter(turn.homeserver.events.values()))
    reply = await turn.reply()
    assert (reply.state, reply.event_id) == (rl.ReplyState.COMPLETED, parent)
    shown = turn.homeserver.writes[-1]
    assert shown["m.relates_to"] == {"rel_type": "m.replace", "event_id": parent}
    assert (_body(shown), turn.homeserver.statuses[-1]) == (turn.hooks.rewrite, "completed")
    assert TOOL_TRACE_CONTENT_KEY not in visible_content_from_content(shown)
    assert not await turn.pending()


async def test_visible_automation_runs_before_response_for_a_withheld_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A final `No` is an answer, but it was not shown in progress and the before hook can rewrite it."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("No")]})
    turn.hooks.rewrite = "No changes needed."

    assert await turn.runner.generate_response(_auditable_schedule(_plain_request(_target()), visible=True)) == Owned()

    assert turn.hooks.names == ["before", "after"]
    assert turn.hooks.payload("before")["text"] == "No"
    assert turn.homeserver.bodies[-1] == "No changes needed."
    assert "No" not in turn.homeserver.bodies[:-1]
    assert not turn.homeserver.audits


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize(
    ("early_marker", "resumed_answer"),
    [
        pytest.param(None, "NO_REPLY", id="after-approval"),
        pytest.param("no_REPLY", "", id="before-approval"),
    ],
)
async def test_visible_automation_no_reply_completes_its_approval_in_place(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    early_marker: str | None,
    resumed_answer: str,
) -> None:
    """The approval is completed in place without showing a marker or leaving a second audit."""
    proposal = calls(tool_call("echo", "approve", text="sample"), content=early_marker)
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        seed_source=False,
        tools=[_ECHO_TOOL],
        scripts={"default": [proposal, answer(resumed_answer)]},
    )
    _require_echo_approval(turn)
    sender = turn.bot.matrix_id.full_id
    try:
        with patch("mindroom.approval.response.evaluate_tool_approval", AsyncMock(return_value=(False, 60.0))):
            await _dispatch_room_message(
                turn,
                _SOURCE,
                2,
                {
                    "body": "Check disk usage",
                    "msgtype": "m.text",
                    "m.mentions": {"user_ids": [sender]},
                    ORIGINAL_SENDER_KEY: _REQUESTER,
                    SOURCE_KIND_KEY: EXTERNAL_TRIGGER_SOURCE_KIND,
                },
                sender=sender,
            )
            await drain_coalescing(turn.bot)
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
    finally:
        await shutdown_approval_runtime()

    assert turn.homeserver.statuses[0] == "pending"
    assert "streaming" in turn.homeserver.statuses[:-1]
    assert turn.homeserver.statuses[-1] == "completed"
    assert all("no_" not in body.casefold() for body in turn.homeserver.bodies)
    final = turn.homeserver.writes[-1]
    reply = await turn.reply()
    assert final["m.relates_to"]["event_id"] == reply.event_id
    assert reply.state is rl.ReplyState.COMPLETED
    assert SILENT_SCHEDULE_RUN_CONTENT_KEY not in visible_content_from_content(final)
    assert not turn.homeserver.audits
    assert not await turn.pending()
    # The Stop button can be removed, but neither the waiting message nor its source may be redacted.
    assert {reply.event_id, _SOURCE}.isdisjoint(call.args[1] for call in turn.bot.client.room_redact.await_args_list)


_CHECKER_OUTPUT = "```text\nCheck output:\nNO_REPLY\n```"
_VISIBLE_LEADER_REPORT = "All clear.\n\nNO_REPLY"


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("approval", [False, True], ids=["streamed", "approved"])
@pytest.mark.parametrize(
    ("leader_answer", "writer_answer", "checker_answer", "report"),
    [
        pytest.param("  no_REpLy  ", "NO_REPLY", "NO_REPLY", None, id="no-report"),
        pytest.param("NO_REPLY", "Disk full.\n\nNO_REPLY", "NO_REPLY", "Disk full.\n\nNO_REPLY", id="writer-report"),
        pytest.param("NO_REPLY", "NO_REPLY", _CHECKER_OUTPUT, _CHECKER_OUTPUT, id="checker-report"),
        pytest.param("NO_REPLY", None, "NO_REPLY", "No team response generated.", id="failed-member"),
        pytest.param(_VISIBLE_LEADER_REPORT, "NO_REPLY", "NO_REPLY", _VISIBLE_LEADER_REPORT, id="leader-report"),
        pytest.param("NO_REPLY", "No", "NO_REPLY", "**Writer**: No", id="short-member-finding"),
        pytest.param("NO_REPLY", "No\n\nNO_REPLY", "NO_REPLY", "No\n\nNO_REPLY", id="canonical-mixed-member"),
    ],
)
async def test_a_direct_visible_team_wake_checks_the_whole_team_for_findings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approval: bool,
    leader_answer: str,
    writer_answer: str | None,
    checker_answer: str,
    report: str | None,
) -> None:
    """A direct team wake audits a standalone marker only when every member succeeded without findings."""

    def provider_answer(text: str) -> list[ScriptStep]:
        if text.strip().upper() in {"NO", "NO_REPLY"}:
            return answer(text)
        return [TurnCompleted(message=Message(role="assistant", content=text), stop_reason="end")]

    if writer_answer is None:
        # Drive a real failed member run, with diagnostic text absent from its handover.
        monkeypatch.setattr("mindroom.agent_loop.run.failure_text", lambda _: "")
    writer_prefix = "No" if writer_answer == "No\n\nNO_REPLY" else None
    writer_terminal = (
        [Await(_explode)] if writer_answer is None else provider_answer("NO_REPLY" if writer_prefix else writer_answer)
    )

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        seed_source=False,
        show_tool_calls=checker_answer == _CHECKER_OUTPUT or (report is None and not approval),
        team=True,
        scripts={
            "default": [
                calls(tool_call("delegate_task_to_members", "call-all", task="Check")),
                provider_answer(leader_answer),
            ],
            "writer-model": [calls(tool_call("echo", "inspect", text="hi"), content=writer_prefix), writer_terminal],
            "checker-model": [provider_answer(checker_answer)],
        },
    )
    turn.bot.config.agents["writer"].tools = [_ECHO_TOOL]
    sender = turn.bot.matrix_id.full_id
    if approval:
        _require_echo_approval(turn)
    try:
        with patch("mindroom.approval.response.evaluate_tool_approval", AsyncMock(return_value=(False, 60.0))):
            await _dispatch_room_message(
                turn,
                _SOURCE,
                2,
                {
                    "body": "Check disk usage",
                    "msgtype": "m.text",
                    "m.mentions": {"user_ids": [sender]},
                    ORIGINAL_SENDER_KEY: _REQUESTER,
                    SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
                },
                sender=sender,
            )
            await drain_coalescing(turn.bot)
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
    finally:
        if approval:
            await shutdown_approval_runtime()

    assert not await turn.pending()
    if approval:
        assert turn.homeserver.statuses[0] == "pending"
        assert turn.homeserver.statuses[-1] == "completed"
        final = turn.homeserver.bodies[-1]
        writer_shown = any("**Writer**: No" in body.splitlines() for body in turn.homeserver.pending_bodies)
        assert writer_shown is (writer_prefix is not None)
        if checker_answer == _CHECKER_OUTPUT:
            assert any(_CHECKER_OUTPUT in body for body in turn.homeserver.bodies[:-1])
        if report is None:
            assert final == "Done."
        else:
            assert final.count(report) == 1
        reply = await turn.reply()
        assert turn.homeserver.writes[-1]["m.relates_to"]["event_id"] == reply.event_id
        assert reply.state is rl.ReplyState.COMPLETED
        assert not turn.homeserver.audits
    elif report is None:
        assert set(turn.homeserver.statuses) <= {"pending", "streaming"}
        assert (await turn.reply()).state is rl.ReplyState.GONE
        [audit] = turn.homeserver.audits.values()
        assert audit[SILENT_SCHEDULE_RUN_CONTENT_KEY]["outcome"] == "no_report"
        assert any(call["tool_call_id"] == "inspect" for call in _trace_events(audit))
    else:
        assert report in turn.homeserver.bodies[-1]
        assert turn.homeserver.statuses[-1] == "completed"
        assert not turn.homeserver.audits
    assert all("NO_REPLY" not in body.replace(report or "", "").upper() for body in turn.homeserver.bodies)


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("visible", [True, False], ids=["visible", "silent"])
@pytest.mark.parametrize(
    ("first", "report", "ordered", "with_tool"),
    [
        pytest.param("NO_REPLY", None, None, False, id="two-markers"),
        pytest.param("NO_REPLY", "Disk full.", "Disk full.", False, id="marker-then-finding"),
        pytest.param("NO_REPLY", "NO_REPLY is just a label.", "NO_REPLY is just a label.", False, id="literal-suffix"),
        pytest.param("No", "Yes, fixed.", "No\n\nYes, fixed.", False, id="short-first-finding"),
        pytest.param(
            "No",
            "Yes, fixed.",
            "No\n\n🔧 `echo` [1]\n\nStill checking.\n\nYes, fixed.",
            True,
            id="prefix-before-tool-and-more-text",
        ),
    ],
)
async def test_automation_settles_repeated_delegations_individually(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: str,
    report: str | None,
    ordered: str | None,
    with_tool: bool,
    visible: bool,
) -> None:
    """Repeated runs keep individual findings in order and never turn separate markers into a finding."""
    ready, release = asyncio.Event(), asyncio.Event()
    if not visible and ordered == "NO_REPLY is just a label.":
        first = "Checked the archive.\n\nNO_REPLY"
        report = "Example:\n\n```text\nNO_REPLY\n```\n\nDisk full."
        ordered = f"Checked the archive.\n\n{report}"

    writer = [calls(tool_call("echo", "inspect", text="hi"), content=first), answer("Still checking.")]
    steps = answer("no_REpLy")
    block_at = 0 if visible else len(steps) - 2
    leader = [*steps[:block_at], _blocks(ready, release), *steps[block_at:]]
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        before_response=visible,
        scripts={
            "default": [
                calls(tool_call("delegate_task_to_member", "one", member_id="writer", task="Check once")),
                calls(tool_call("delegate_task_to_member", "two", member_id="writer", task="Check again")),
                leader,
            ],
            "writer-model": [
                *(writer if with_tool else [answer(first)]),
                answer(report or "no_reply", chunk=80 if visible else 3),
            ],
        },
    )
    turn.bot.config.agents["writer"].tools = [_ECHO_TOOL]
    request = _auditable_schedule(_plain_request(_target()), visible=visible)
    response = asyncio.create_task(
        turn.runner.generate_team_response_helper(request, member_names=_MEMBERS, team_mode="coordinate"),
    )
    try:
        await asyncio.wait_for(ready.wait(), timeout=10)
        await _wait_shown(turn, "`delegate_task_to_member` [2]")
        if visible and report:
            await _wait_shown(turn, report)
        if not visible:
            await _wait_shown(turn, "no_REpLy")
            assert await turn.pending()
            assert not turn.homeserver.audits
        parent = (await turn.reply()).event_id
        assert parent is not None
    finally:
        release.set()
        assert await asyncio.wait_for(response, timeout=10) == Owned()

    assert not await turn.pending()
    if report:
        assert ordered is not None
        assert turn.homeserver.bodies[-1].count(ordered) == turn.homeserver.bodies[-1].count(report) == 1
        assert not turn.homeserver.audits
        assert turn.hooks.names == ["transform", "after"]
    else:
        [audit] = turn.homeserver.audits.values()
        assert audit[SILENT_SCHEDULE_RUN_CONTENT_KEY]["outcome"] == "no_report"
        assert {call["tool_call_id"] for call in _trace_events(audit)} == {"one", "two"}
        assert (await turn.reply()).state is rl.ReplyState.GONE
        assert parent in {call.args[1] for call in turn.bot.client.room_redact.await_args_list}
    if visible:
        assert all("NO_REPLY" not in body.replace(report or "", "").upper() for body in turn.homeserver.bodies)
    elif report:
        assert "NO_REPLY" not in turn.homeserver.bodies[-1].replace(report, "").upper()
    else:
        assert "completed" not in turn.homeserver.statuses


@pytest.mark.parametrize("hook", ["keep", "rewrite", "veto"])
async def test_a_visible_team_wake_applies_whole_answer_hooks_to_a_held_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hook: str,
) -> None:
    """A leader's withheld `No` is not visible merely because its final document has headings."""
    scripts = _team_scripts(consensus=answer("No"))
    scripts["writer-model"] = scripts["checker-model"] = [answer("NO_REPLY")]
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts=scripts)
    turn.hooks.suppress = hook == "veto"
    if hook == "rewrite":
        turn.hooks.rewrite = "Nothing changed."
    request = _auditable_schedule(_plain_request(_target()), visible=True)
    assert await _team_reply(turn, request) == Owned()

    assert turn.hooks.names == (["before", "cancelled"] if hook == "veto" else ["before", "after"])
    assert turn.hooks.payload("before")["text"].endswith("\n\nNo")
    assert not any(body.endswith("\n\nNo") for body in turn.homeserver.bodies[:-1])
    assert all("NO_REPLY" not in body.upper() for body in turn.homeserver.bodies)
    assert not await turn.pending()
    if hook == "veto":
        assert (await turn.reply()).event_id is None
        assert (await turn.reply()).state is rl.ReplyState.GONE
        assert all(not body.endswith("\n\nNo") for body in turn.homeserver.bodies)
    else:
        assert not turn.homeserver.audits
        expected = "Nothing changed." if hook == "rewrite" else turn.hooks.payload("before")["text"]
        assert turn.homeserver.bodies[-1] == expected


@pytest.mark.parametrize("earlier", [None, "Earlier finding."], ids=["progress", "finding"])
async def test_a_visible_team_replay_ending_at_the_model_limit_uses_the_display_hook_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    earlier: str | None,
) -> None:
    """Only committed findings, not the presence of a restart note and tools, require the streamed transform."""
    running = asyncio.Event()
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        scripts={
            "default": [
                calls(tool_call("delegate_task_to_members", "first", task="Check"), content=earlier),
                [_blocks(running)],
            ],
            "writer-model": [answer("NO_REPLY")],
            "checker-model": [answer("NO_REPLY")],
        },
    )
    turn.bot.config.defaults.max_model_calls_per_turn = 2
    request = _auditable_schedule(_plain_request(_target()), visible=True)
    response = asyncio.create_task(_team_reply(turn, request))
    try:
        await asyncio.wait_for(running.wait(), timeout=10)
        await _wait_shown(turn, earlier or "🔧 `delegate_task_to_members` [1]")
    finally:
        request_task_cancel(response, process_shutdown=True)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(response, timeout=10)
    parent = (await turn.reply()).event_id
    assert parent is not None
    await _restart_reply_runtime(turn)

    assert await _team_reply(turn, request) == Owned()

    assert turn.hooks.names == ["transform" if earlier else "before", "after"]
    assert (await turn.reply()).event_id == parent
    body = turn.homeserver.bodies[-1]
    assert (earlier or "Stopped after reaching the model-call limit.") in body
    assert body.count(_RESTART_INTERRUPTED_RESPONSE_NOTE) == 1


@pytest.mark.parametrize("failure", ["unavailable", "lost-ack", "shutdown"])
async def test_silent_schedule_retry_only_resends_the_frozen_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Matrix errors and shutdown after acceptance leave delivery debt, not model or tool work."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=["calculator"],
        scripts={
            "default": [
                calls(tool_call("calculate", "check", action="multiply", a=6, b=7)),
                answer("NO_REPLY"),
                answer("A second attempt would publish this finding."),
            ],
        },
    )
    request = _auditable_schedule(_plain_request(MessageTarget.resolve(_ROOM, None, None)))
    turn.homeserver.audit_failure = failure
    if failure == "shutdown":
        task = asyncio.create_task(turn.runner.generate_response(request))
        try:
            await asyncio.wait_for(turn.homeserver.held.wait(), timeout=10)
            assert not await turn.pending()  # Settlement committed before the request reached Matrix.
        finally:
            request_task_cancel(task, process_shutdown=True)
            turn.homeserver.release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        turn.bot._reply_runtime.generation = "restarted"
        await turn.bot._reply_runtime.start()
    else:
        assert await turn.runner.generate_response(request) == Owned()

    assert not await turn.pending()
    assert (await turn.reply()).event_id is None
    assert len(turn.homeserver.audit_attempts) == 1
    assert (await turn.bot._delivery_gateway.recover_deliveries()).recovered == 1
    assert (await turn.bot._delivery_gateway.recover_deliveries()).recovered == 0
    first, retry = turn.homeserver.audit_attempts
    assert first == retry
    assert first[0] is not None
    [content] = turn.homeserver.audits.values()
    [call] = _trace_events(content)
    assert call["tool_call_id"] == "check"
    assert "42" in call["result_preview"]
    assert turn.homeserver.statuses == ["pending"]
    assert (await turn.reply()).event_id is None
    assert await turn.span_outcomes() == [rl.SpanOutcome.SUPPRESSED]
    assert len(turn.models["default"].requests) == 2  # One tool request and one final answer, with no replay.
    [span] = await turn.bot.journal_principal().replies.spans((await turn.reply()).reply_id)
    assert len(await turn.bot.journal_principal().replies.tool_calls((span.span_id,))) == 1


@pytest.mark.parametrize("encrypt_before_retry", [False, True])
async def test_silent_schedule_bounds_frozen_audits_for_encrypted_delivery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    encrypt_before_retry: bool,
) -> None:
    """Megolm bounds even a large trace frozen in a plaintext room that encrypts before retry."""
    entries = [
        {
            "type": "tool_call_completed",
            "tool_name": f"long_named_tool_with_a_result_recorded_by_the_schedule_{index:03}",
            "tool_call_id": f"call-{index}",
            "is_error": index % 2 == 0,
        }
        for index in range(720)
    ]

    async def record_calls() -> None:
        # Seed the same durable records the tool runner writes, without making 720 provider/tool invocations.
        span_id = (await turn.reply()).current_span_id
        assert span_id is not None
        for index, entry in enumerate(entries):
            await turn.bot.journal_principal().replies.record_tool_call(
                span_id=span_id,
                call_id=f"call-{index}",
                entry_json=json.dumps(entry),
                now_ns=index,
            )

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        show_tool_calls=False,
        scripts={"default": [[Await(record_calls), *answer("NO_REPLY")]]},
    )
    room = turn.bot.client.rooms[_ROOM]
    room.encrypted = not encrypt_before_retry
    if encrypt_before_retry:
        turn.homeserver.audit_failure = "unavailable"
    else:
        turn.bot.client.olm = MagicMock(device_id=turn.bot.client.device_id)
    request = _auditable_schedule(_plain_request(MessageTarget.resolve(_ROOM, None, None)))
    assert await turn.runner.generate_response(request) == Owned()
    if encrypt_before_retry:
        assert not turn.homeserver.audits
        room.encrypted = True
        turn.bot.client.olm = MagicMock(device_id=turn.bot.client.device_id)
        assert (await turn.bot._delivery_gateway.recover_deliveries()).recovered == 1
        first, retry = turn.homeserver.audit_attempts
        assert first == retry
    assert not await turn.pending()
    assert turn.homeserver.statuses == ["pending"]
    [content] = turn.homeserver.audits.values()
    assert len(nio.Api.to_json(content).encode()) <= 49_152
    assert content[SILENT_SCHEDULE_RUN_CONTENT_KEY]["truncated"] is True
    assert content[SILENT_SCHEDULE_RUN_CONTENT_KEY]["content_truncated"] is True
    retained = _trace_events(content)
    assert 0 < len(retained) < len(entries)
    assert [(entry["tool_name"], entry.get("is_error", False)) for entry in retained] == [
        (entry["tool_name"], entry["is_error"]) for entry in entries[: len(retained)]
    ]
    assert fits_one_event(
        turn.bot.client,
        _ROOM,
        content,
        room_encrypted=True,
        message_type=SILENT_SCHEDULE_RUN_EVENT_TYPE,
    )
    # The next equally-sized error entry would not fit: prove which budget actually bound the test.
    more = content | {TOOL_TRACE_CONTENT_KEY: content[TOOL_TRACE_CONTENT_KEY] | {"events": [*retained, retained[0]]}}
    assert len(nio.Api.to_json(more).encode()) <= 49_152
    assert not fits_one_event(
        turn.bot.client,
        _ROOM,
        more,
        room_encrypted=True,
        message_type=SILENT_SCHEDULE_RUN_EVENT_TYPE,
    )


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize(
    ("earlier_text", "withheld_fence"),
    [
        pytest.param(None, False, id="silent"),
        pytest.param("", False, id="tools-only"),
        pytest.param("First finding.", False, id="finding"),
        pytest.param("", True, id="withheld_fence"),
    ],
)
async def test_automation_no_report_after_restarting_a_tool_run(  # noqa: C901, PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    earlier_text: str | None,
    withheld_fence: bool,
) -> None:
    """An audit keeps prior tool work but can't retire a parent that showed a finding."""
    running, release = asyncio.Event(), asyncio.Event()
    visible = earlier_text is not None

    async def echo(_self: _EchoTools, text: str) -> str:
        """Block after showing tool progress on each of the first two attempts."""
        if visible:
            running.set()
            await release.wait()
        return f"echoed {text}"

    monkeypatch.setattr(_EchoTools, "echo", echo)
    before = calls(tool_call("echo", "before", text="before"), content=earlier_text if visible else "Checking again.")
    second_finding = "Second finding." if earlier_text else None
    middle = calls(tool_call("echo", "middle", text="middle"), content=second_finding)
    fence = '```interactive\n{"question": "unfinished"'
    second = _streams_then_blocks(fence, running) if withheld_fence else middle
    after = calls(tool_call("echo", "after", text="after"))
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        show_tool_calls=visible,
        before_response=visible,
        tools=[_ECHO_TOOL],
        scripts={"default": [before, second if visible else [_blocks(running)], after, answer("NO_REPLY")]},
    )
    request = _auditable_schedule(_plain_request(_target()), visible=visible)
    checkpoints: list[Presentation] = []

    async def checkpoint() -> None:
        index = len(checkpoints) + 1
        marker = (
            ("`echo` [1]", _RESTART_INTERRUPTED_RESPONSE_NOTE, "`echo` [2]")[index - 1]
            if withheld_fence
            else f"`echo` [{index}]"
        )
        await _wait_shown(turn, marker)
        shown = await turn.reply()
        checkpoints.append(decode_presentation(shown.possibly_shown or shown.presentation))

    for _ in range(2 if visible else 1):
        running.clear()
        response = asyncio.create_task(turn.runner.generate_response(request))
        try:
            await asyncio.wait_for(running.wait(), timeout=10)
            if not visible:
                await _wait_shown(turn, "Checking again.")
            if visible:
                await checkpoint()
                assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
        finally:
            request_task_cancel(response, process_shutdown=True)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(response, timeout=10)
        prior = await turn.reply()
        await _restart_reply_runtime(turn)
    turn.homeserver.audit_failure = "lost-ack" if earlier_text == "" else None
    running.clear()
    response = asyncio.create_task(turn.runner.generate_response(request))
    try:
        if visible:
            await asyncio.wait_for(running.wait(), timeout=10)
            await checkpoint()
    finally:
        release.set()
        assert await asyncio.wait_for(response, timeout=10) == Owned()
    assert not await turn.pending()
    if visible:
        assert all("NO_REPLY" not in body.upper() for body in turn.homeserver.bodies)
    final = await turn.reply()
    redacted = {call.args[1] for call in turn.bot.client.room_redact.await_args_list}
    assert final.state is (rl.ReplyState.COMPLETED if earlier_text else rl.ReplyState.GONE)
    for index, checkpoint in enumerate(checkpoints, start=1):
        body, trace = render_body(checkpoint)
        assert fence not in body
        calls_so_far = ["before", "middle", "after"][:index]
        expected_calls = [call for call in calls_so_far if not withheld_fence or call != "middle"]
        assert [call.tool_call_id for call in trace] == expected_calls
        assert body.count(_RESTART_INTERRUPTED_RESPONSE_NOTE) == (min(1, index - 1) if withheld_fence else index - 1)
        kinds = (
            ["answer", "note", "answer", "note", "progress"]
            if earlier_text
            else [
                "progress",
                "note",
                "progress",
                "note",
                "progress",
            ]
        )
        assert [segment.kind for segment in checkpoint.segments] == kinds[: index if withheld_fence else 2 * index - 1]
    if earlier_text:
        assert not turn.homeserver.audits
        assert final.event_id == prior.event_id
        assert earlier_text in turn.homeserver.bodies[-1]
        third = turn.models["default"].requests[2]
        # Recovered messages may carry older accounts; the newest account is the third attempt's explicit context.
        account = next(
            text.split('<item key="interrupted_attempt"', 1)[1].split("</item>", 1)[0]
            for message in reversed(third.messages)
            if '<item key="interrupted_attempt"' in (text := message.get_content_string())
        )
        assert f"{earlier_text}\n\n{second_finding}" in account
        assert _RESTART_INTERRUPTED_RESPONSE_NOTE not in account
        assert "🔧" not in account
        assert prior.event_id not in redacted
        return
    if visible:
        assert prior.event_id is not None
        assert prior.stop_button_event_id is not None
        assert {prior.event_id, prior.stop_button_event_id} <= redacted
        assert final.event_id is None
        assert not final.redaction_pending
        assert (await turn.bot._delivery_gateway.recover_deliveries()).recovered == 1
        first, retried = turn.homeserver.audit_attempts
        assert first == retried
        assert all(MATRIX_RESPONSE_EVENT_ID_METADATA_KEY not in (run.metadata or {}) for run in turn.agent_runs())
    else:
        assert prior.event_id in redacted
        assert turn.homeserver.statuses[:1] == ["pending"]
    [content] = turn.homeserver.audits.values()
    assert await turn.span_outcomes() == [rl.SpanOutcome.LOST] * (2 if visible else 1) + [rl.SpanOutcome.SUPPRESSED]
    events = _trace_events(content)
    call_ids = ["before", "middle", "after"] if visible and not withheld_fence else ["before", "after"]
    assert [(call["tool_name"], call["tool_call_id"]) for call in events] == [("echo", call) for call in call_ids]
    assert [event["type"] for event in events[:-1]] == (
        ["tool_call_started"] * (len(call_ids) - 1) if visible else ["tool_call_completed"]
    )
    assert visible or "echoed before" in events[0]["result_preview"]
    assert "echoed after" in events[-1]["result_preview"]


async def test_silent_schedule_audit_completes_a_started_record_from_the_captured_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed journal completion write must not lose the outcome in the captured trace."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        show_tool_calls=False,
        tools=["calculator"],
        scripts={"default": [calls(tool_call("calculate", "check", action="multiply", a=6, b=7)), answer("NO_REPLY")]},
    )
    request = _auditable_schedule(_plain_request(MessageTarget.resolve(_ROOM, None, None)))
    with patch.object(type(turn.bot.journal_principal().replies), "record_tool_call", side_effect=RuntimeError):
        assert await turn.runner.generate_response(request) == Owned()

    [record] = await turn.bot._reply_runtime.reply_tool_calls((await turn.reply()).reply_id)
    assert record.type == "tool_call_started"
    [content] = turn.homeserver.audits.values()
    [call] = _trace_events(content)
    assert call["tool_call_id"] == "check"
    assert call["type"] == "tool_call_completed"
    assert "42" in call["result_preview"]
    assert turn.homeserver.statuses == ["pending"]


async def test_silent_schedule_audit_preparation_error_does_not_publish_a_visible_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed audit preparation leaves the run suppressed, without replay or a visible error."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("NO_REPLY")]})
    request = _auditable_schedule(_plain_request(MessageTarget.resolve(_ROOM, None, None)))
    with patch.object(ReplyRuntime, "reply_tool_calls", side_effect=RuntimeError("Trace temporarily unreadable")):
        assert await turn.runner.generate_response(request) == Owned()
    assert await turn.span_outcomes() == [rl.SpanOutcome.SUPPRESSED]
    assert not await turn.pending()
    assert (await turn.bot._delivery_gateway.recover_deliveries()).complete
    assert not turn.homeserver.audits
    assert turn.homeserver.statuses == ["pending"]


async def test_silent_schedule_dispatch_error_keeps_attribution_when_the_owed_note_is_recovered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A source can settle before its error is written; the owed note keeps the schedule attribution."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": []})
    request = _auditable_schedule(_plain_request(MessageTarget.resolve(_ROOM, None, None)))
    with (
        patch.object(LockedTurns, "refresh_model_history", side_effect=RuntimeError("History unavailable")),
        patch.object(DeliveryGateway, "settle_reply_debt", return_value=False),
    ):
        assert await turn.runner.generate_response(request) == Owned()
    assert not await turn.pending()
    assert (await turn.reply()).owed_write is not None
    assert turn.homeserver.statuses == ["pending"]

    assert (await turn.bot._delivery_gateway.recover_deliveries()).complete
    _, terminal = turn.homeserver.writes
    content = visible_content_from_content(terminal)
    assert content[SILENT_SCHEDULE_RUN_CONTENT_KEY] == {"version": 1, **(request.silent_schedule or {})}
    assert "History unavailable" in _body(content)
    assert terminal["m.relates_to"]["event_id"] == (await turn.reply()).event_id
    assert not turn.homeserver.audits
    assert (await turn.reply()).owed_write is None


async def _respond_auto_approved(turn: _Turn, request: ResponseRequest, *, team: bool = False) -> None:
    """Answer ``request``, whose ``echo`` call pauses for an approval the policy grants at once, so the reply resumes.

    A ``team`` answer is the collaborate team's of both members. It returns once the bot's background work is done, so
    assertions see the ended approval.
    """
    _require_echo_approval(turn)
    try:
        with patch("mindroom.approval.response.evaluate_tool_approval", AsyncMock(return_value=(False, 60.0))):
            fate = await (_team_reply(turn, request) if team else turn.runner.generate_response(request))
            assert fate == Owned()
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
    finally:
        await shutdown_approval_runtime()


class _FindingFreeMember(ScriptedModel):
    """Report nothing only when the member was told how to do so."""

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Play the optional tool call, then answer according to the context this member saw."""
        if not self.turns:
            quiet = any(
                m.is_turn_context and _QUIET_DELIVERY in text and "return exactly NO_REPLY" in text
                for m in request.messages
                if (text := m.get_content_string())
            )
            self.turns.append(answer("NO_REPLY" if quiet else "All healthy."))
        async for event in super().stream(request):
            yield event


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("after_approval", [False, True], ids=["fresh", "approval-resume"])
async def test_silent_team_members_report_nothing_when_their_checks_find_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    after_approval: bool,
) -> None:
    """A finding-free team stays quiet, including a new delegation after a member approval."""
    scripts = _team_scripts(consensus=answer("NO_REPLY"))
    if after_approval:
        scripts["default"].insert(1, calls(tool_call("delegate_task_to_members", "check-again", task="Check again")))
    turn = await _turn(tmp_path, monkeypatch, streaming=True, show_tool_calls=False, scripts=scripts)
    writer = _FindingFreeMember([calls(tool_call("echo", "inspect", text="hi"))] if after_approval else [])
    checker = _FindingFreeMember([])
    turn.models.update({"writer-model": writer, "checker-model": checker})
    turn.bot.config.agents["writer"].tools = [_ECHO_TOOL]
    request = _auditable_schedule(_plain_request(_target()))

    if after_approval:
        await _respond_auto_approved(turn, request, team=True)
        assert len(writer.requests) == 3  # Initial call, its resume, and the new delegation.
        assert len(checker.requests) == 2
        assert turn.homeserver.bodies[-1] == "Done."
    else:
        assert await _team_reply(turn, request) == Owned()
        assert len(writer.requests) == len(checker.requests) == 1
        assert (await turn.reply()).state is rl.ReplyState.GONE, turn.homeserver.bodies
        [audit] = turn.homeserver.audits.values()
        assert audit[SILENT_SCHEDULE_RUN_CONTENT_KEY]["outcome"] == "no_report"


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("team", [False, True], ids=["agent", "team"])
async def test_silent_trigger_approval_resumes_quietly_and_edits_its_visible_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    team: bool,
) -> None:
    """The persisted trigger origin and attribution survive rehydration from the approval journal."""
    wake = [calls(tool_call("echo", "approve", text="sample")), answer("NO_REPLY")]
    scripts = {"default": wake}
    if team:
        scripts = {
            "default": [calls(tool_call("delegate_task_to_members", "call-all", task="Check")), answer("NO_REPLY")],
            "writer-model": wake,
            "checker-model": [answer("NO_REPLY")],
        }
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        show_tool_calls=False,
        before_response=False,
        tools=[_ECHO_TOOL],
        scripts=scripts,
    )
    if team:
        turn.bot.config.agents["writer"].tools = [_ECHO_TOOL]
    request = _plain_request(MessageTarget.resolve(_ROOM, None, None))
    envelope = request.response_envelope
    origin = replace(
        envelope.origin,
        source_kind=REACTIVE_TRIGGER_SOURCE_KIND,
        intent=TurnIntent.EXTERNAL_TRIGGER,
        silent=True,
    )
    task = {"task_id": "tr_silent_demo", "trigger_event_id": _SOURCE}
    await _respond_auto_approved(
        turn,
        replace(request, response_envelope=replace(envelope, origin=origin), silent_schedule=task),
        team=team,
    )
    assert turn.homeserver.statuses[0] == "pending"
    assert turn.homeserver.statuses[-1] == "completed"
    initial, *_, final = turn.homeserver.writes
    assert final["m.relates_to"]["event_id"] == (await turn.reply()).event_id
    assert "NO_REPLY" not in _body(final)
    assert visible_content_from_content(final)[SILENT_SCHEDULE_RUN_CONTENT_KEY] == {"version": 1, **task}
    assert initial["body"] != final["m.new_content"]["body"]
    assert not turn.homeserver.audits
    assert (await turn.reply()).event_id not in {call.args[1] for call in turn.bot.client.room_redact.await_args_list}
    turn.bot.client.room_typing.assert_not_awaited()
    requests = turn.models["default"].requests
    for sent in requests:
        assert sent.tools == requests[0].tools
        assert _QUIET_DELIVERY not in system_text(sent.messages)
        assert sum(m.get_content_string().count(_QUIET_DELIVERY) for m in sent.messages) == 1


@pytest.mark.usefixtures("echo_tool")
async def test_failed_silent_schedule_approval_stamps_the_terminal_edit_from_its_continuation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The approval failure edit links to the schedule without a separate audit."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi"))]},
    )
    request = _auditable_schedule(_plain_request(MessageTarget.resolve(_ROOM, None, None)))
    with patch.object(
        ApprovalContinuationRunner,
        "_run_claimed_approval_lifecycle",
        side_effect=RuntimeError("Could not resume"),
    ):
        await _respond_auto_approved(turn, request)

    _, pending, terminal = turn.homeserver.writes
    assert pending[STREAM_STATUS_KEY] == "pending"
    assert terminal["m.relates_to"]["rel_type"] == "m.replace"
    assert terminal["m.relates_to"]["event_id"] == (await turn.reply()).event_id
    assert terminal["m.new_content"][SILENT_SCHEDULE_RUN_CONTENT_KEY] == {
        "version": 1,
        **(request.silent_schedule or {}),
    }
    assert "Could not resume" in _body(terminal)
    assert not turn.homeserver.audits
    assert not await turn.pending()


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("path", ["agent", "team", "resumed"])
async def test_a_silent_schedule_sends_an_alert_without_a_normal_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    """An unaddressed tool alert reaches the current thread even though the turn ends with NO_REPLY."""
    alert = "Disk usage crossed 90%."
    check = [calls(tool_call("matrix_message", "alert", action="send", message=alert)), answer("NO_REPLY")]
    scripts = {"default": check}
    if path == "team":
        scripts = _team_scripts(consensus=answer("NO_REPLY"))
        scripts["writer-model"] = check
        scripts["checker-model"] = [answer("NO_REPLY")]
    elif path == "resumed":
        scripts["default"] = [calls(tool_call("echo", "pause", text="check disk")), *check]
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        show_tool_calls=False,
        scripts=scripts,
        tools=["matrix_message", _ECHO_TOOL] if path == "resumed" else ["matrix_message"],
    )
    request = _silent_schedule(_plain_request(_target(thread_id="$thread")))
    if path == "team":
        turn.bot.config.agents["writer"].tools = ["matrix_message"]
        assert await _team_reply(turn, request) == Owned()
    elif path == "resumed":
        await _respond_auto_approved(turn, request)
    else:
        assert await turn.runner.generate_response(request) == Owned()

    reply = await turn.reply()
    if path == "resumed":
        # The approval's waiting message is edited to Done; the tool alert is the only new message after the wait.
        assert turn.homeserver.statuses == ["pending", None, "completed"]
        _, sent, ending = turn.homeserver.writes
        assert ending["m.relates_to"]["event_id"] == reply.event_id
        assert turn.homeserver.bodies[-1] == "Done."
    else:
        _, sent = turn.homeserver.writes
        assert reply.state is rl.ReplyState.GONE
        assert await turn.final() is None
    assert sent["body"] == alert
    assert sent["m.relates_to"]["rel_type"] == "m.thread"
    assert sent["m.relates_to"]["event_id"] == "$thread"
    assert not await turn.pending()


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "whole"])
@pytest.mark.parametrize(
    ("resumed", "shown_calls"),
    [
        pytest.param([answer("NO_REPLY")], "🔧 `echo` [1]", id="resumed-run"),
        # The resumed run switches the thread's model for this response, and the fresh attempt reports nothing.
        pytest.param(
            [
                calls(
                    tool_call(
                        "thread_model",
                        "call-2",
                        action="switch",
                        model_name="default",
                        when="after-toolcall",
                    ),
                ),
                answer("NO_REPLY"),
            ],
            "🔧 `echo` [1]\n\n🔧 `thread_model` [2]",
            id="fresh-attempt",
        ),
        # The fresh attempt answers nothing: a quiet turn neither retries it nor answers with the empty-reply notice.
        pytest.param(
            [
                calls(
                    tool_call(
                        "thread_model",
                        "call-2",
                        action="switch",
                        model_name="default",
                        when="after-toolcall",
                    ),
                ),
                answer(""),
            ],
            "🔧 `echo` [1]\n\n🔧 `thread_model` [2]",
            id="empty-fresh-attempt",
        ),
    ],
)
@pytest.mark.parametrize("show_tool_calls", [True, False], ids=["calls-shown", "calls-hidden"])
async def test_a_silent_schedule_that_reports_nothing_after_an_approval_ends_its_waiting_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    resumed: list[list[ScriptStep]],
    shown_calls: str,
    show_tool_calls: bool,
) -> None:
    """Pins a silent schedule whose approved run reports nothing: its approval completes and its waiting message ends.

    The message keeps what its pause showed, its calls finished, and never shows the no-report token; one that showed
    only its placeholder ends with the nothing-to-show note. It stays, so the run stays in history. Every run the
    resume starts asks for quiet delivery, as the turn's own did, and never shows typing.
    """
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=streaming,
        show_tool_calls=show_tool_calls,
        tools=[_ECHO_TOOL, "thread_model"],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi")), *resumed]},
    )

    # A model switch needs a thread.
    request = _auditable_schedule(_plain_request(_target(thread_id="$thread")))
    await _respond_auto_approved(turn, request)

    reply = await turn.reply()
    assert reply.state is rl.ReplyState.COMPLETED
    # The pause's message is the only one, and its end is an edit of it.
    assert turn.homeserver.statuses[0] == "pending"
    assert turn.homeserver.statuses[-1] == "completed"
    assert all(write["m.relates_to"]["event_id"] == reply.event_id for write in turn.homeserver.writes[1:])
    assert turn.homeserver.bodies[-1] == (shown_calls if show_tool_calls else "Done.")
    assert not turn.homeserver.audits
    visible = visible_content_from_content(turn.homeserver.writes[-1])
    assert visible[SILENT_SCHEDULE_RUN_CONTENT_KEY] == {"version": 1, **(request.silent_schedule or {})}
    assert {call["tool_name"] for call in _trace_events(visible)} == (
        set(re.findall(r"🔧 `(\w+)`", shown_calls)) if show_tool_calls else set()
    )
    assert reply.event_id not in {call.args[1] for call in turn.bot.client.room_redact.await_args_list}
    assert turn.bot.client.room_typing.await_args_list == []
    assert await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE) is None
    assert not await turn.pending()
    requests = turn.models["default"].requests
    assert len(requests) == 1 + len(resumed)
    for sent in requests:
        assert sent.tools == requests[0].tools
        assert _QUIET_DELIVERY not in system_text(sent.messages)
        assert sum(m.get_content_string().count(_QUIET_DELIVERY) for m in sent.messages) == 1


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "whole"])
async def test_a_silent_schedule_whose_approved_run_hits_the_limit_at_a_model_switch_reports_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    """The run wrote no finding, so its waiting message ends with the nothing-to-show note, not a completion text."""
    switch = tool_call("thread_model", "call-2", action="switch", model_name="default", when="after-toolcall")
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=streaming,
        show_tool_calls=False,
        tools=[_ECHO_TOOL, "thread_model"],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi")), calls(switch)]},
    )
    turn.bot.config.defaults.max_model_calls_per_turn = 2
    await _respond_auto_approved(turn, _auditable_schedule(_plain_request(_target(thread_id="$thread"))))

    assert len(turn.models["default"].requests) == 2
    assert (await turn.reply()).state is rl.ReplyState.COMPLETED
    assert turn.homeserver.bodies[-1] == "Done."


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("path", ["agent", "approved", "team"])
@pytest.mark.parametrize(
    ("deleted", "kept"),
    [
        ("$earlier", []),
        (_SOURCE, ["Earlier answer."]),
        ("$later", ["Earlier answer.", "Spent fact.", "Final answer."]),
    ],
    ids=["earlier-reply", "switched-reply", "later-reply"],
)
async def test_deleting_a_reply_removes_every_run_it_took_and_the_runs_after_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    deleted: str,
    kept: list[str],
) -> None:
    """A model switch continues a reply in a second run; deleting the reply's message removes both, and nothing before."""
    earlier, final, later = answer("Earlier answer."), answer("Final answer."), answer("Later answer.")
    work = [
        calls(tool_call("echo", "call-echo", text="Spent fact.")),
        calls(tool_call("thread_model", "call-switch", action="switch", model_name="large", when="after-toolcall")),
    ]
    if path == "team":
        delegate = calls(tool_call("delegate_task_to_members", "call-all", task="One fact"))
        scripts = {
            # The leader finishes its run before the turn continues on the new model.
            "default": [earlier, delegate, answer("Spent consensus.")],
            "writer-model": work,
            "checker-model": [answer("Spent fact.")],
        }
    else:
        scripts = {"default": [earlier, *work]}
    # The switch moves the thread to the new model, which then answers its later messages too.
    scripts["large"] = [final, later, answer("Next answer.")]
    tools = [_ECHO_TOOL, "thread_model"]
    turn = await _turn(tmp_path, monkeypatch, streaming=False, tools=tools, scripts=scripts)
    turn.bot.config.models["large"] = ModelConfig(provider="openai", id="large-model")
    turn.bot.config.agents["writer"].tools = tools

    async def respond(source: str) -> str | None:
        target = _target(thread_id="$thread", reply_to_event_id=source)
        request = _plain_request(target, source_event_id=source)
        if path == "approved" and source == _SOURCE:
            await _respond_auto_approved(turn, request)
        elif path == "team":
            assert await _team_reply(turn, request) == Owned()
        else:
            assert await turn.runner.generate_response(request) == Owned()
        reply = await turn.bot.journal_principal().replies.for_sources((source,))
        assert reply is not None
        assert reply.state is rl.ReplyState.COMPLETED
        return reply.event_id

    replies = {source: await respond(source) for source in ("$earlier", _SOURCE, "$later")}
    redaction = {
        "type": "m.room.redaction",
        "sender": _REQUESTER,
        "event_id": "$redaction",
        "origin_server_ts": 2,
        "redacts": replies[deleted],
        "content": {},
    }
    await admit_dispatch_event(
        turn.bot._journal_dispatcher,
        nio.MatrixRoom(_ROOM, turn.bot.matrix_id.full_id),
        nio.Event.parse_event(redaction),
        EventKind.REDACTION,
        EventClass.CONTEXT_ONLY,
    )
    await respond("$next")

    request = turn.models["large"].requests[-1]
    history = str([message for message in request.messages if message.role != "system"])
    facts = ["Earlier answer.", "Spent fact.", "Final answer.", "Later answer."]
    assert [fact for fact in facts if fact in history] == kept
    assert ("call-switch" in history or "call-all" in history) is ("Spent fact." in kept)


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("ending", ["stop", "replay"])
@pytest.mark.parametrize("scheduled", [False, True], ids=["message", "schedule"])
async def test_a_nonstreaming_approval_keeps_its_completed_tool_when_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
    *,
    scheduled: bool,
) -> None:
    """An approval resume can finish the tool without writing an edit to its paused card."""
    running = asyncio.Event()
    call_id = "provider-call"
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=[_ECHO_TOOL],
        scripts={
            "default": [
                calls(tool_call("echo", call_id, text="approved")),
                [_blocks(running)],
                calls(tool_call("echo", call_id, text="replayed")),
                answer("Done."),
            ],
        },
    )
    _require_echo_approval(turn)
    request = _plain_request(_target())
    if scheduled:
        request = _auditable_schedule(request)
    principal = turn.bot.journal_principal()
    try:
        with patch("mindroom.approval.response.evaluate_tool_approval", AsyncMock(return_value=(False, 60.0))):
            async with running_task(turn.runner.generate_response(request)) as response:
                await asyncio.wait_for(running.wait(), timeout=10)
                reply = await turn.reply()
                paused, resume = await principal.replies.spans(reply.reply_id)
                assert (paused.kind, resume.kind) == (rl.SpanKind.TURN, rl.SpanKind.APPROVAL_RESUME)
                assert reply.possibly_shown is not None
                [shown] = decode_presentation(reply.possibly_shown).segments
                assert shown.text == turn.homeserver.bodies[-1]
                [segment] = (await turn.presentation()).segments
                assert segment.span_id == paused.span_id
                [pending] = segment.tool_trace
                assert (pending.type, pending.tool_call_id) == ("tool_call_started", call_id)
                assert shown.tool_trace == segment.tool_trace
                rows = await principal.replies.tool_calls_by_span((paused.span_id, resume.span_id))
                assert set(rows) == {resume.span_id}
                [entry] = map(json.loads, rows[resume.span_id])
                assert (entry["type"], entry["tool_call_id"], entry["result_preview"]) == (
                    "tool_call_completed",
                    call_id,
                    "echoed approved",
                )
                await _end_approved_attempt(turn, request, response, ending=ending)
    finally:
        await shutdown_approval_runtime()

    events = _trace_events(turn.homeserver.writes[-1])
    expected = ["echoed approved"] if ending == "stop" else ["echoed approved", "echoed replayed"]
    actual = [
        (event["type"], event["tool_call_id"], event.get("is_error", False), event["result_preview"])
        for event in events
    ]
    assert actual == [("tool_call_completed", call_id, False, result) for result in expected]
    assert (shown.kind, shown.span_id, shown.text) == (
        "progress" if scheduled else "answer",
        paused.span_id,
        "🔧 `echo` [1] ⏳",
    )
    if ending == "replay":
        assert (await principal.replies.spans(reply.reply_id))[-1].kind is rl.SpanKind.REPLAY
        assert _RESTART_INTERRUPTED_RESPONSE_NOTE in turn.homeserver.bodies[-1]


async def _end_approved_attempt(
    turn: _Turn,
    request: ResponseRequest,
    response: asyncio.Task[SourceFate],
    *,
    ending: str,
) -> None:
    """End the live approval resume with a user Stop or hand it back to the turn for restart replay."""
    if ending == "stop":
        assert await asyncio.wait_for(_stop(turn), timeout=10)
        await asyncio.wait_for(response, timeout=10)
        return
    request_task_cancel(response, process_shutdown=True)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(response, timeout=10)
    stopped = await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE)
    assert stopped is not None
    await dispatch_approval(turn.runner.approvals, stopped, target=_target())
    turn.bot.config.tool_approval = ToolApprovalConfig()
    assert await turn.runner.generate_response(request) == Owned()


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("ending", ["stop", "replay"])
async def test_a_formatted_approval_pause_keeps_its_completed_tool_when_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    """An interactive pause freezes cards from different spans that reused the same provider call ID."""
    initial, earlier, resumed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    call_id = "provider-call"
    question = '```interactive\n{"question": "What next?", "options": [{"emoji": "✅", "label": "Continue"}]}\n```'
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        tools=[_ECHO_TOOL],
        scripts={
            "default": [
                [_blocks(initial)],
                calls(tool_call("echo", call_id, text="earlier")),
                _streams_then_blocks("Earlier work.", earlier),
                calls(tool_call("echo", call_id, text="approved"), content=question),
                [_blocks(resumed)],
                answer("Done."),
            ],
        },
    )
    await _shut_down_after_showing(turn, initial, AGENT_PLACEHOLDER)
    await _restart_reply_runtime(turn)
    await _shut_down_after_showing(turn, earlier, "Earlier work.")
    await _restart_reply_runtime(turn)
    turn.bot.client.get_presence.return_value = nio.PresenceGetResponse(_REQUESTER, "offline", None, None, None)
    _require_echo_approval(turn)
    request = _plain_request(_target())
    try:
        with patch("mindroom.approval.response.evaluate_tool_approval", AsyncMock(return_value=(False, 60.0))):
            async with running_task(turn.runner.generate_response(request)) as response:
                await asyncio.wait_for(resumed.wait(), timeout=10)
                reply = await turn.reply()
                assert reply.possibly_shown is not None
                [frozen] = decode_presentation(reply.possibly_shown).segments
                assert frozen.span_id is None
                assert frozen.text == turn.homeserver.bodies[-1]
                assert question in render_body(await turn.presentation())[0]
                assert "```interactive" not in frozen.text
                assert "1. ✅ Continue" in frozen.text
                assert [(card.type, card.tool_call_id) for card in frozen.tool_trace] == [
                    ("tool_call_completed", call_id),
                    ("tool_call_started", call_id),
                ]
                await _end_approved_attempt(turn, request, response, ending=ending)
    finally:
        await shutdown_approval_runtime()

    final = turn.homeserver.writes[-1]
    assert final["m.relates_to"] == {"rel_type": "m.replace", "event_id": reply.event_id}
    assert [
        (card["type"], card["tool_call_id"], card.get("is_error", False), card["result_preview"])
        for card in _trace_events(final)
    ] == [
        ("tool_call_completed", call_id, False, "echoed earlier"),
        ("tool_call_completed", call_id, False, "echoed approved"),
    ]
    assert final[STREAM_STATUS_KEY] == ("cancelled" if ending == "stop" else "completed")


async def _replay_interrupted_approval(
    turn: _Turn,
    request: ResponseRequest,
    running: asyncio.Event,
    *,
    tool_name: str = "echo",
) -> str:
    """Interrupt the approved run, replay its turn, and return the approval's original event ID."""
    _require_echo_approval(turn, tool_name=tool_name)
    try:
        with patch("mindroom.approval.response.evaluate_tool_approval", AsyncMock(return_value=(False, 60.0))):
            response = asyncio.create_task(turn.runner.generate_response(request))
            await asyncio.wait_for(running.wait(), timeout=10)
            request_task_cancel(response, process_shutdown=True)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(response, timeout=10)
            # Recovery hands the stopped approved run back to its turn, which replays.
            stopped = await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE)
            assert stopped is not None
            await dispatch_approval(turn.runner.approvals, stopped, target=_target())
            assert await turn.runner.generate_response(request) == Owned()
            return stopped.response_event_id
    finally:
        await shutdown_approval_runtime()


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("streaming", [True, False], ids=["requester-online", "requester-away"])
@pytest.mark.parametrize(
    ("replayed", "answer_calls_shown", "answer_calls_hidden"),
    [
        pytest.param([answer("NO_REPLY")], "Done.", "Done.", id="reports-nothing"),
        pytest.param([answer("Disk full.")], "Disk full.", "Disk full.", id="finding"),
        # The replay's own call numbers after the call the stopped attempt showed, as a stream of it would.
        pytest.param(
            [calls(tool_call("calculate", "call-2", action="multiply", a=6, b=7)), answer("NO_REPLY")],
            "🔧 `calculate` [2]",
            "Done.",
            id="call-then-reports-nothing",
        ),
        pytest.param(
            [calls(tool_call("calculate", "call-2", action="multiply", a=6, b=7)), answer("Disk full.")],
            "🔧 `calculate` [2]\n\nDisk full.",
            "Disk full.",
            id="call-then-finding",
        ),
    ],
)
@pytest.mark.parametrize("show_tool_calls", [True, False], ids=["calls-shown", "calls-hidden"])
async def test_a_silent_schedule_replayed_after_a_restart_stopped_its_approved_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    replayed: list[list[ScriptStep]],
    answer_calls_shown: str,
    answer_calls_hidden: str,
    show_tool_calls: bool,
) -> None:
    """Pins a silent schedule whose approved run a restart stopped, so its turn replays below the waiting message.

    The replay is delivered whole, as the turn's own answer is, whether or not its requester is online: one that
    reports nothing ends the waiting message without the no-report token, and a finding is shown below what the stopped
    attempt showed and the restart note.
    """
    running = asyncio.Event()
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=streaming,
        show_tool_calls=show_tool_calls,
        tools=[_ECHO_TOOL, "calculator"],
        scripts={
            "default": [
                calls(tool_call("echo", "call-1", text="hi"), content="Let me check."),
                [_blocks(running)],
                *replayed,
            ],
        },
    )
    request = _silent_schedule(_plain_request(_target()))
    await _replay_interrupted_approval(turn, request, running)

    reply = await turn.reply()
    assert reply.state is rl.ReplyState.COMPLETED
    spans = await turn.bot.journal_principal().replies.spans(reply.reply_id)
    assert [span.kind for span in spans] == [rl.SpanKind.TURN, rl.SpanKind.APPROVAL_RESUME, rl.SpanKind.REPLAY]
    # The waiting message is the only message, and the replay's end is one edit of it.
    assert turn.homeserver.statuses == ["pending", "pending", "completed"]
    shown, answered = (
        ("Let me check.\n\n🔧 `echo` [1]", answer_calls_shown)
        if show_tool_calls
        else ("Let me check.", answer_calls_hidden)
    )
    assert turn.homeserver.bodies[-1] == f"{shown}\n\n{_RESTART_INTERRUPTED_RESPONSE_NOTE}\n\n{answered}"
    # The edit carries a tool call for each marker it shows, in order.
    shown_calls = [event["tool_name"] for event in _trace_events(turn.homeserver.writes[-1])]
    assert shown_calls == re.findall(r"🔧 `(\w+)`", turn.homeserver.bodies[-1])
    assert turn.bot.client.room_typing.await_args_list == []
    assert not await turn.pending()


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize(
    ("show_tool_calls", "case"),
    [
        pytest.param(True, "native", id="calls-shown"),
        pytest.param(False, "native", id="calls-hidden"),
        pytest.param(True, "in-place", id="cli-in-place"),
        pytest.param(True, "hook-error", id="hook-error"),
    ],
)
async def test_visible_automation_no_reply_after_restarting_an_approved_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    show_tool_calls: bool,
    case: str,
) -> None:
    """A replay with no finding finishes its approval message, also when a hook fails."""
    running = asyncio.Event()
    in_place = case == "in-place"

    async def echo(self: _EchoTools, text: str) -> str:
        """Ask the running turn's CLI approval handler to authorize a hidden call."""
        handler = require_tool_runtime_context().cli_approval_handler
        assert handler is not None
        inner = ToolExecution(
            tool_call_id="inner",
            tool_name="read_document",
            requires_confirmation=True,
            approval_type=POLICY_CONFIRMATION_APPROVAL_TYPE,
        )
        presentation = CollectedStreamPresentation(show_tool_calls=True)
        presentation.start_tool(inner.call, origin=ToolCallOrigin("call-1", "echo"))
        [decided] = await handler(
            PausedAttempt(
                session_id=_target().session_id,
                run_id="inner-run",
                requirements=(RunRequirement(inner),),
                toolkit_owners={("general", "read_document"): "echo"},
                response_text=presentation.final_text(),
                tool_trace=tuple(presentation.tool_trace),
                cli_call={"kind": "agent_cli", "call_id": "inner", "parent_bash_call_id": "call-1"},
            ),
        )
        assert decided.tool_execution.confirmed is True
        type(self).calls.append(text)
        return f"echoed {text}"

    if in_place:
        monkeypatch.setattr(_EchoTools, "echo", echo)
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        show_tool_calls=show_tool_calls,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi")), [_blocks(running)], answer("NO_REPLY")]},
    )
    request = _auditable_schedule(_plain_request(_target()), visible=True)
    if case == "hook-error":
        hooks = turn.runner.deps.delivery_gateway.deps.response_hooks
        monkeypatch.setattr(hooks, "apply_before_response", AsyncMock(side_effect=RuntimeError("hook down")))
    parent = await _replay_interrupted_approval(
        turn,
        request,
        running,
        tool_name="read_document" if in_place else "echo",
    )
    if in_place:
        assert _EchoTools.calls == ["hi"]

    reply = await turn.reply()
    spans = await turn.bot.journal_principal().replies.spans(reply.reply_id)
    resumed = [] if in_place else [rl.SpanKind.APPROVAL_RESUME]
    assert [span.kind for span in spans] == [rl.SpanKind.TURN, *resumed, rl.SpanKind.REPLAY]
    assert len(turn.models["default"].requests) == 3
    if case == "hook-error":
        assert reply.state is rl.ReplyState.FAILED
        assert turn.homeserver.bodies[-1].endswith("Response failed. Please retry.")
    else:
        assert reply.state is rl.ReplyState.COMPLETED
        assert turn.homeserver.statuses[-1] == "completed"
    assert reply.event_id == parent
    assert turn.homeserver.writes[-1]["m.relates_to"] == {"rel_type": "m.replace", "event_id": parent}
    assert parent not in {call.args[1] for call in turn.bot.client.room_redact.await_args_list}
    assert all("NO_REPLY" not in body for body in turn.homeserver.bodies)
    assert not turn.homeserver.audit_attempts
    assert await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE) is None
    assert not await turn.pending()


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("silent", [True, False], ids=["silent-schedule", "message"])
async def test_an_approved_run_shows_typing_unless_its_turn_is_a_silent_schedule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    silent: bool,
) -> None:
    """Pins the typing of a reply whose approved run resumes: a message's shows it, a silent schedule's never does."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi")), answer("A finding.")]},
    )
    request = _plain_request(_target())

    await _respond_auto_approved(turn, _silent_schedule(request) if silent else request)

    assert (await turn.reply()).state is rl.ReplyState.COMPLETED
    typing = [call.args[1] for call in turn.bot.client.room_typing.await_args_list]
    # The turn types until it pauses, and its resume types again until its answer.
    assert typing == ([] if silent else [True, False, True, False])


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("show_tool_calls", [True, False], ids=["calls-shown", "calls-hidden"])
async def test_a_silent_schedule_whose_answer_ends_with_the_no_report_line_reports_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    show_tool_calls: bool,
) -> None:
    """Pins a silent schedule whose model narrates, calls a tool, and ends with the no-report token: nothing is retained."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        show_tool_calls=show_tool_calls,
        tools=[_ECHO_TOOL],
        scripts={
            "default": [calls(tool_call("echo", "call-1", text="hi"), content="Let me check."), answer("NO_REPLY")],
        },
    )

    assert await turn.runner.generate_response(_silent_schedule(_plain_request(_target()))) == Owned()

    assert (await turn.reply()).state is rl.ReplyState.GONE
    assert await turn.span_outcomes() == [rl.SpanOutcome.SUPPRESSED]
    assert turn.homeserver.statuses == ["pending"]
    assert not await turn.pending()


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize(
    ("resumed", "rewrite", "expected"),
    [
        pytest.param("Let me verify.\n\nno_reply", None, "Let me verify.", id="resumed-narration"),
        pytest.param("A finding.", " \t\n", "Done.", id="hook-whitespace"),
    ],
)
async def test_a_silent_schedule_finishes_a_collected_approval_on_its_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resumed: str,
    rewrite: str | None,
    expected: str,
) -> None:
    """A no-report result leaves the approval's displayed work, or Done when there is none."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        show_tool_calls=False,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="sample"), content="NO_REPLY"), answer(resumed)]},
    )
    turn.hooks.rewrite = rewrite

    await _respond_auto_approved(turn, _silent_schedule(_plain_request(_target())))

    reply = await turn.reply()
    assert reply.state is rl.ReplyState.COMPLETED
    assert (turn.homeserver.statuses[0], turn.homeserver.statuses[-1]) == ("pending", "completed")
    assert turn.homeserver.bodies[-1] == expected
    assert turn.homeserver.writes[-1]["m.relates_to"]["event_id"] == reply.event_id
    assert await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE) is None
    assert not turn.homeserver.audits
    assert not await turn.pending()


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize(
    ("during", "terminal", "expected"),
    [
        pytest.param("no_reply", "NO_REPLY", "🔧 `echo` [1]\n\n🔧 `calculate` [2]", id="repeated-markers"),
        pytest.param(
            "Let me verify.",
            "Example:\n\n```text\nNO_REPLY\n```\n\nDisk full.",
            "🔧 `echo` [1]\n\nLet me verify.\n\n🔧 `calculate` [2]\n\nExample:\n\n```text\nNO_REPLY\n```\n\nDisk full.",
            id="finding-keeps-literal-example",
        ),
    ],
)
async def test_a_silent_approval_resume_settles_without_the_previous_control_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    during: str,
    terminal: str,
    expected: str,
) -> None:
    """Resume the shown approval after recovery without changing the model's saved text."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        before_response=False,
        tools=[_ECHO_TOOL, "calculator"],
        scripts={
            "default": [
                calls(tool_call("echo", "first", text="sample"), content="NO_REPLY"),
                calls(tool_call("calculate", "second", action="multiply", a=6, b=7), content=during),
                answer(terminal),
            ],
        },
    )
    _require_echo_approval(turn)
    try:
        assert await turn.runner.generate_response(_silent_schedule(_plain_request(_target()))) == Owned()
        paused = await turn.reply()
        assert paused.state is rl.ReplyState.PAUSED
        [run] = turn.agent_runs()
        assert run.content == "NO_REPLY"
        assert "NO_REPLY" not in turn.homeserver.bodies[-1]
        await _restart_reply_runtime(turn)
        approvals = turn.bot.journal_principal().approvals
        waiting = await approvals.approval_continuation_for_source(_SOURCE)
        assert waiting is not None
        await approvals.resolve_approval_call(
            CallKey(waiting.approval_id, waiting.generation, "first"),
            requested_status="approved",
            reason=None,
            metadata=ApprovalDecisionMetadata(resolved_by=_REQUESTER),
        )
        ready = await approvals.approval_continuation(waiting.approval_id)
        assert ready is not None
        await dispatch_approval(turn.runner.approvals, ready, target=_target())
    finally:
        await shutdown_approval_runtime()

    reply = await turn.reply()
    assert (reply.state, reply.event_id) == (rl.ReplyState.COMPLETED, paused.event_id)
    assert turn.homeserver.bodies[-1] == expected
    assert [entry.tool_call_id for entry in render_body(await turn.presentation())[1]] == ["first", "second"]
    assert not turn.homeserver.audits
    assert not await turn.pending()


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("show_tool_calls", [True, False], ids=["calls-shown", "calls-hidden"])
@pytest.mark.parametrize(
    ("before_approval", "finding", "checker_answer", "members_shown", "members_hidden"),
    [
        pytest.param(None, "", "NO_REPLY", None, None, id="nothing-found"),
        pytest.param(
            "NO_REPLY",
            "Writer found this log entry:\n\n```text\nNO_REPLY\n```",
            "NO_REPLY",
            "**Writer**:\n\n🔧 `echo` [1]\n\nWriter found this log entry:\n\n```text\nNO_REPLY\n```",
            "**Writer**: Writer found this log entry:\n\n```text\nNO_REPLY\n```",
            id="member-finding-with-literal",
        ),
        # The checker reported before the writer's call paused, so its run ended before the resume.
        pytest.param(
            None,
            "NO_REPLY",
            "Checker found a leak.",
            "**Writer**:\n\n🔧 `echo` [1]\n\n**Checker**: Checker found a leak.",
            "**Checker**: Checker found a leak.",
            id="finding-before-the-pause",
        ),
    ],
)
async def test_a_silent_schedule_s_team_whose_leader_reports_nothing_after_an_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    show_tool_calls: bool,
    before_approval: str | None,
    finding: str,
    checker_answer: str,
    members_shown: str | None,
    members_hidden: str | None,
) -> None:
    """Pins a silent schedule's team whose leader answers the no-report token after a member's approved call.

    A member's finding survives either side of the pause, including literal examples without the paused control line.
    """
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        show_tool_calls=show_tool_calls,
        scripts={
            "default": [calls(tool_call("delegate_task_to_members", "call-all", task="Check")), answer("NO_REPLY")],
            "writer-model": [calls(tool_call("echo", "call-1", text="hi"), content=before_approval), answer(finding)],
            "checker-model": [answer(checker_answer)],
        },
    )
    turn.bot.config.agents["writer"].tools = [_ECHO_TOOL]

    await _respond_auto_approved(turn, _silent_schedule(_plain_request(_target())), team=True)

    assert (await turn.reply()).state is rl.ReplyState.COMPLETED
    assert turn.homeserver.statuses[-1] == "completed"
    assert turn.bot.client.room_typing.await_args_list == []
    if members_shown is None:
        ended = "Done."
    elif show_tool_calls:
        ended = f"{_TEAM_HEADER}{members_shown}\n\n\n**Team Consensus**:\n\n🔧 `delegate_task_to_members` [2]"
    else:
        ended = f"{_TEAM_HEADER}{members_hidden}\n\n\n*No team consensus - showing individual responses only*"
    # The pause's message is the only one, and its end is an edit of it.
    reply = await turn.reply()
    assert all(write["m.relates_to"]["event_id"] == reply.event_id for write in turn.homeserver.writes[1:])
    assert turn.homeserver.bodies[-1] == ended
    assert all("no_reply" not in body.casefold() for body in turn.homeserver.pending_bodies)
    expected_calls = ["call-1", "call-all"] if show_tool_calls else []
    assert [entry.tool_call_id for entry in render_body(await turn.presentation())[1]] == expected_calls
    assert await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE) is None
    assert not await turn.pending()


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize(
    ("show_tools", "writer_text", "waiting_body"),
    [
        pytest.param(False, "NO_REPLY", "Waiting for approval: `echo`", id="marker-only"),
        pytest.param(
            False,
            "Writer observed a leak.\n\nNO_REPLY",
            f"{_TEAM_HEADER}**Writer**: Writer observed a leak.",
            id="mixed-prose",
        ),
        pytest.param(
            True,
            "NO_REPLY",
            f"{_TEAM_HEADER}**Writer**:\n\n🔧 `echo` [1] ⏳\n\n\n**Team Consensus**:\n\n🔧 `delegate_task_to_members` [2]",
            id="tools-shown",
        ),
    ],
)
async def test_a_streaming_silent_team_shows_the_settled_approval_pause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    show_tools: bool,
    writer_text: str,
    waiting_body: str,
) -> None:
    """Live team prose is provisional; the waiting edit and durable display use the settled result."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        before_response=False,
        show_tool_calls=show_tools,
        scripts={
            "default": [calls(tool_call("delegate_task_to_members", "delegate", task="Check"))],
            "writer-model": [calls(tool_call("echo", "approve", text="sample"), content=writer_text)],
            "checker-model": [answer("NO_REPLY")],
        },
    )
    turn.bot.config.agents["writer"].tools = [_ECHO_TOOL]
    _require_echo_approval(turn)
    try:
        assert await _team_reply(turn, _silent_schedule(_plain_request(_target()))) == Owned()
    finally:
        await shutdown_approval_runtime()

    reply = await turn.reply()
    waiting = await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE)
    assert waiting is not None
    assert (waiting.state, waiting.entity_kind) == ("waiting", "team")
    [call] = waiting.calls
    assert (call.tool_call_id, call.tool_name, call.decision) == ("approve", "echo", None)
    assert reply.state is rl.ReplyState.PAUSED
    assert reply.confirmed
    assert reply.event_id == waiting.response_event_id == next(iter(turn.homeserver.events.values()))
    assert STREAM_STATUS_STREAMING in turn.homeserver.statuses[:-1]
    assert turn.homeserver.statuses[-1] == STREAM_STATUS_APPROVAL_PENDING
    assert turn.homeserver.writes[-1]["m.relates_to"]["event_id"] == reply.event_id
    assert turn.homeserver.bodies[-1] == waiting_body
    assert reply.possibly_shown is not None
    assert render_body(decode_presentation(reply.possibly_shown))[0] == waiting_body
    assert await turn.pending()
    assert await turn.final() is None


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("show_tool_calls", [True, False], ids=["calls-shown", "calls-hidden"])
async def test_a_silent_schedule_s_team_waiting_message_never_shows_a_member_s_no_report_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    show_tool_calls: bool,
) -> None:
    """Pins a quiet team that waits for approval twice after a member answered the no-report token.

    Neither waiting message shows that member's no-report line: not the turn's, and not the one its approved run shows
    when it pauses again. With nothing else to show, the waiting message shows the placeholder, as an agent's does.
    """
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        show_tool_calls=show_tool_calls,
        scripts={
            "default": [calls(tool_call("delegate_task_to_members", "call-all", task="Check")), answer("NO_REPLY")],
            "writer-model": [
                calls(tool_call("echo", "call-1", text="hi")),
                calls(tool_call("echo", "call-2", text="again")),
                answer("NO_REPLY"),
            ],
            "checker-model": [answer("NO_REPLY")],
        },
    )
    turn.bot.config.agents["writer"].tools = [_ECHO_TOOL]

    await _respond_auto_approved(turn, _silent_schedule(_plain_request(_target())), team=True)

    assert (await turn.reply()).state is rl.ReplyState.COMPLETED
    # The parent, each pause, then the end.
    if show_tool_calls:
        consensus = "\n\n\n**Team Consensus**:\n\n🔧 `delegate_task_to_members`"
        waiting = [
            f"{_TEAM_HEADER}**Writer**:\n\n🔧 `echo` [1] ⏳{consensus} [2]",
            f"{_TEAM_HEADER}**Writer**:\n\n🔧 `echo` [1]\n\n🔧 `echo` [2] ⏳{consensus} [3]",
        ]
    else:
        waiting = ["Thinking..."]
    assert turn.homeserver.bodies == [TEAM_PLACEHOLDER, *waiting, "Done."]


@pytest.mark.usefixtures("echo_tool")
async def test_a_silent_schedule_s_resumed_finding_that_streamed_no_text_is_shown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins a silent schedule whose approved run hands its finding over whole, with no text delta, while calls are hidden.

    The waiting message showed nothing of the run's text, yet the finding is the reply's answer, not a report of nothing.
    """
    whole = [
        UsageReported(MessageMetrics()),
        TurnCompleted(message=Message(role="assistant", content="Disk full."), stop_reason="end"),
    ]
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        show_tool_calls=False,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi")), whole]},
    )

    await _respond_auto_approved(turn, _silent_schedule(_plain_request(_target())))

    assert (await turn.reply()).state is rl.ReplyState.COMPLETED
    assert turn.homeserver.bodies[-1] == "Disk full."


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize(
    ("legacy", "show_tool_calls", "second_pause"),
    [
        pytest.param(False, True, False, id="current"),
        pytest.param(False, False, False, id="current-hidden-tools"),
        pytest.param(True, True, False, id="legacy"),
        pytest.param(True, False, False, id="legacy-hidden-tools"),
        pytest.param(False, True, True, id="marker-at-second-pause"),
    ],
)
async def test_a_visible_team_approval_restores_the_shown_document_not_its_raw_no_report_slot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
    show_tool_calls: bool,
    second_pause: bool,
) -> None:
    """A pause keeps a genuine `No` in order, but not a standalone marker, even across a v3 restore."""
    prior = "Checked the logs." if legacy else ""
    approvals = [calls(tool_call("echo", "approve", text="hi"), content=None if second_pause else "No")]
    if second_pause:
        approvals.append(calls(tool_call("echo", "again", text="again"), content="NO_REPLY"))
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        show_tool_calls=show_tool_calls,
        scripts={
            "default": [
                *([calls(tool_call("delegate_task_to_members", "earlier", task="Check the logs"))] if legacy else []),
                calls(tool_call("delegate_task_to_members", "call-all", task="Check disk usage")),
                answer("NO_REPLY"),
            ],
            "writer-model": [*([answer(prior)] if legacy else []), *approvals, answer("Disk full.")],
            "checker-model": [
                *([answer("NO_REPLY")] if legacy else []),
                calls(tool_call("calculate", "inspect", action="multiply", a=6, b=7)),
                answer("NO_REPLY"),
            ],
        },
    )
    turn.bot.config.agents["writer"].tools = [_ECHO_TOOL]
    turn.bot.config.agents["checker"].tools = ["calculator"]

    echo = "\n\n🔧 `echo` [1]" if show_tool_calls else ""
    writer_text = f"{prior}\n\nNo" if legacy else "No"
    waiting_writer = f"{writer_text}{echo}{' ⏳' if show_tool_calls else ''}"

    def freeze(presentation: TeamStreamPresentation, paused: PausedAttempt) -> PausedAttempt:
        # A v3 writer kept mixed member prose as shown, but stored a completed checker marker it did not display.
        saved = continued_team_pause(presentation, paused)
        shown = replace(presentation, per_member=presentation.per_member | {"writer": waiting_writer})
        raw_checker = f"{shown.per_member['checker'].rstrip()}\n\nNO_REPLY".lstrip()
        raw = replace(shown, per_member=shown.per_member | {"checker": raw_checker})
        state = saved.response_presentation_state | {"members": raw.to_state()["members"]}
        return replace(saved, response_text=shown.render_body(finished=False), response_presentation_state=state)

    if legacy:
        monkeypatch.setattr("mindroom.teams.envelope.continued_team_pause", freeze)
    await _respond_auto_approved(turn, _auditable_schedule(_plain_request(_target()), visible=True), team=True)

    waiting = turn.homeserver.pending_bodies
    assert any("Disk full." in body for body in turn.homeserver.bodies[:-1])
    assert all("NO_REPLY" not in body for body in turn.homeserver.bodies)
    final = turn.homeserver.bodies[-1]
    assert turn.homeserver.statuses[-1] == "completed"
    assert final.count("Disk full.") == 1
    if second_pause:
        assert any("🔧 `echo` [2] ⏳" in body for body in waiting)
    else:
        assert f"**Writer**: {writer_text}{echo}\n\nDisk full." in final
        assert sum(line in {"No", "**Writer**: No"} for line in final.splitlines()) == 1
        assert any(f"**Writer**: {waiting_writer}" in body for body in waiting)
    checker_index = 3 if second_pause else 2
    assert (f"🔧 `calculate` [{checker_index}]" in final) is show_tool_calls
    assert (await turn.reply()).state is rl.ReplyState.COMPLETED


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize(
    "case",
    ["marker-only", "marker-only-hidden-tools", "whole-before-approval", "whole-after-tool", "blank-before-tool"],
)
async def test_a_visible_team_keeps_only_real_findings_around_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Only genuine findings belong in the document, in order, even without a matching text delta."""
    scripts = _team_scripts(consensus=answer("NO_REPLY"))
    scripts["checker-model"] = [answer("NO_REPLY")]
    echo = tool_call("echo", "first", text="sample")
    marker_only = case.startswith("marker-only")
    show_tool_calls = case != "marker-only-hidden-tools"
    if marker_only:
        scripts["default"][0] = calls(
            tool_call("delegate_task_to_members", "call-all", task="Check"),
            content="NO_REPLY",
        )
        scripts["writer-model"] = [
            calls(echo, content="NO_REPLY"),
            calls(tool_call("echo", "second", text="again"), content="NO_REPLY"),
            answer("NO_REPLY"),
        ]
    elif case == "whole-before-approval":
        whole = [step for step in calls(echo, content="Disk full.") if not isinstance(step, TextDelta)]
        scripts["writer-model"] = [whole, answer("NO_REPLY")]
    else:
        whole = [TurnCompleted(message=Message(role="assistant", content="Disk full."), stop_reason="end")]
        prefix = "  No" if case == "whole-after-tool" else "  "
        scripts["writer-model"] = [calls(echo, content=prefix), whole]

    turn = await _turn(tmp_path, monkeypatch, streaming=True, show_tool_calls=show_tool_calls, scripts=scripts)
    turn.bot.config.agents["writer"].tools = [_ECHO_TOOL]
    request = _auditable_schedule(_plain_request(_target()), visible=True)
    if marker_only or case == "whole-before-approval":
        await _respond_auto_approved(turn, request, team=True)
    else:
        assert await _team_reply(turn, request) == Owned()

    waiting = turn.homeserver.pending_bodies
    bodies = turn.homeserver.bodies
    final = bodies[-1]
    if marker_only:
        if show_tool_calls:
            assert any("🔧 `echo` [1] ⏳" in body for body in waiting)
            assert any("🔧 `echo` [2] ⏳" in body for body in waiting)
        assert final == "Done."
        assert not turn.homeserver.audits
    elif case == "whole-before-approval":
        writer_tool = "**Writer**:\n\n🔧 `echo` [1]"
        pending = f"{writer_tool} ⏳\n\nDisk full."
        assert any(pending in body and body.count("Disk full.") == 1 for body in waiting)
        mixed = f"{writer_tool}\n\nDisk full.\n\nNO_REPLY"
        assert mixed in final
        bodies = [body.replace(mixed, "", 1) for body in bodies]
    else:
        writer = "**Writer**: No" if case == "whole-after-tool" else "**Writer**:"
        assert f"{writer}\n\n🔧 `echo` [1]\n\nDisk full." in final
    if not marker_only:
        assert final.count("Disk full.") == 1
    assert all("NO_REPLY" not in body for body in bodies)
    assert (await turn.reply()).state is rl.ReplyState.COMPLETED


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize(
    "report",
    [
        pytest.param("Disk full.", id="finding"),
        pytest.param("NO_REPLY is not appropriate here: disk full.", id="literal-prefix"),
        pytest.param("NO_REPLY", id="mixed-marker"),
    ],
)
async def test_visible_automation_approval_preserves_a_withheld_prefix_in_a_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    report: str,
) -> None:
    """A prefix hidden at a pause is still part of the answer if approval leads to a report."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        show_tool_calls=False,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "first", text="sample"), content="No"), answer(report)]},
    )

    await _respond_auto_approved(turn, _auditable_schedule(_plain_request(_target()), visible=True))

    assert turn.hooks.payload("before")["text"].split() == ["No", *report.split()]
    assert "No" not in turn.homeserver.bodies[:-1]
    assert turn.homeserver.bodies[-1].startswith("No")
    assert turn.homeserver.bodies[-1].endswith(report)
    assert (await turn.reply()).state is rl.ReplyState.COMPLETED
    assert not await turn.pending()


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("visible", [False, True], ids=["quiet", "visible"])
@pytest.mark.parametrize("chained", [False, True], ids=["first-pause", "chained-pause"])
@pytest.mark.parametrize("prefix", ["No", "NO_REPLY"], ids=["narration", "whole-marker"])
async def test_automation_approval_pause_narration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    visible: bool,
    chained: bool,
    prefix: str,
) -> None:
    """Quiet approvals show short prose; visible checks hold it, and neither shows a whole marker."""
    pause = calls(tool_call("echo", "narrated", text="sample"), content=prefix)
    pauses = [calls(tool_call("echo", "first", text="start")), pause] if chained else [pause]
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        show_tool_calls=False,
        tools=[_ECHO_TOOL],
        scripts={"default": [*pauses, answer("Disk full.")]},
    )

    await _respond_auto_approved(turn, _auditable_schedule(_plain_request(_target()), visible=visible))

    pending = turn.homeserver.pending_bodies
    assert pending[-1] == ("No" if not visible and prefix == "No" else AGENT_PLACEHOLDER)
    assert pending[0] == AGENT_PLACEHOLDER
    assert all(body == AGENT_PLACEHOLDER for body in pending[:-1])
    expected = "Disk full." if not visible and prefix == "NO_REPLY" else f"{prefix}\n\nDisk full."
    assert (turn.homeserver.statuses[-1], turn.homeserver.bodies[-1]) == ("completed", expected)
    assert (await turn.reply()).state is rl.ReplyState.COMPLETED
    assert not turn.homeserver.audits
    assert not await turn.pending()


@pytest.mark.usefixtures("echo_tool")
async def test_visible_automation_chained_approval_keeps_marker_off_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The durable edit for a second approval must not reveal a marker already hidden in live progress."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=[_ECHO_TOOL],
        scripts={
            "default": [
                calls(tool_call("echo", "first", text="sample")),
                calls(tool_call("echo", "second", text="again"), content="NO_REPLY"),
                answer(""),
            ],
        },
    )

    await _respond_auto_approved(turn, _auditable_schedule(_plain_request(_target()), visible=True))

    assert any("[2] ⏳" in body for body in turn.homeserver.pending_bodies)
    assert all("NO_REPLY" not in body for body in turn.homeserver.bodies)
    assert (await turn.reply()).state is rl.ReplyState.COMPLETED
    assert not turn.homeserver.audits
    assert not await turn.pending()


@pytest.mark.usefixtures("echo_tool")
async def test_an_approval_resume_runs_before_response_after_streaming_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An approval continuation owns its final delivery even when its progress was visible."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi")), answer("A finding.")]},
    )

    await _respond_auto_approved(turn, _plain_request(_target()))

    assert any("A fi" in body for body in turn.homeserver.bodies[:-1])
    assert turn.hooks.names == ["before", "after"]
    assert turn.hooks.payload("before")["text"].endswith("A finding.")


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("silent", [True, False], ids=["silent-schedule", "message"])
async def test_a_resumed_answer_a_hook_suppresses_fails_its_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    silent: bool,
) -> None:
    """Pins a resumed answer a ``message:before_response`` hook suppresses: the approval fails with its note."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi")), answer("A finding.")]},
    )
    turn.hooks.suppress = True
    request = _plain_request(_target())

    await _respond_auto_approved(turn, _silent_schedule(request) if silent else request)

    assert (await turn.reply()).state is rl.ReplyState.FAILED
    assert turn.homeserver.bodies[-1].endswith("Tool approval continuation failed safely.")


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("hook_timing", ["before-resume", "during-resume"])
async def test_a_silent_schedule_s_resumed_report_preserves_its_hook_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hook_timing: str,
) -> None:
    """Only a collected approval resume lets a before-response hook rewrite the finished draft."""
    reached, finish = asyncio.Event(), asyncio.Event()
    report = "A finding."
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        before_response=hook_timing == "before-resume",
        tools=[_ECHO_TOOL],
        scripts={
            "default": [
                calls(tool_call("echo", "call-1", text="hi")),
                [TextDelta(report), _blocks(reached, finish), *answer(report)[-2:]],
            ],
        },
    )
    turn.hooks.rewrite = "Public summary."
    turn.hooks.transform_suffix = " (checked)"
    response = asyncio.create_task(_respond_auto_approved(turn, _silent_schedule(_plain_request(_target()))))
    try:
        await asyncio.wait_for(reached.wait(), timeout=10)
        if hook_timing == "during-resume":
            await _wait_shown(turn, report)
            content = visible_content_from_content(turn.homeserver.writes[-1])
            assert (
                content[CONVERSATION_CONTENT_KEY]
                is content["io.mindroom.start_collapsed"]
                is content[SUPPRESS_PUSH_KEY]
                is True
            )
            turn.bot.orchestrator.hook_registry_state.registry = _hook_registry(
                turn.bot.config,
                turn.bot.runtime_paths,
                turn.hooks,
            )
        else:
            assert all(report not in body for body in turn.homeserver.bodies)
    finally:
        finish.set()
        await asyncio.wait_for(response, timeout=10)

    reply = await turn.reply()
    assert reply.state is rl.ReplyState.COMPLETED
    assert turn.homeserver.writes[-1]["m.relates_to"]["event_id"] == reply.event_id
    if hook_timing == "before-resume":
        assert turn.homeserver.bodies[-1].endswith("Public summary.")
        assert "transform" not in turn.hooks.names
    else:
        assert turn.homeserver.bodies[-1].endswith(report + turn.hooks.transform_suffix)
        assert "before" not in turn.hooks.names


async def test_a_run_whose_reply_a_hook_suppressed_still_counts_as_succeeded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The run completed though delivery suppressed its reply, so memory and skill review still take it."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("Hidden answer.")]})
    turn.hooks.suppress = True
    effects = AsyncMock(return_value=None)
    monkeypatch.setattr("mindroom.response_lifecycle.apply_post_response_effects", effects)

    await turn.runner.generate_response(_plain_request(_target()))

    effects.assert_awaited_once()
    final, outcome, _deps = effects.await_args.args
    assert final.ending == Suppressed(Suppression.HOOK)
    assert outcome.run_succeeded is True


@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "whole"])
async def test_a_refused_final_write_goes_straight_to_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    """Both modes leave an unacknowledged FINAL to the outbox after one foreground attempt."""
    turn = await _turn(tmp_path, monkeypatch, streaming=streaming, scripts={"default": [answer("Owed answer.")]})
    turn.homeserver.fail_completed = 1
    effects = AsyncMock(return_value=None)
    monkeypatch.setattr("mindroom.response_lifecycle.apply_post_response_effects", effects)

    assert await turn.runner.generate_response(_plain_request(_target())) == Owned()

    effects.assert_awaited_once()
    final, outcome, _deps = effects.await_args.args
    assert (final.ending, outcome.run_succeeded) == (Owed(), True)
    assert (await turn.reply()).state is rl.ReplyState.COMPLETED
    assert not await turn.pending()
    assert turn.homeserver.fail_completed == 0
    # Only the hook that shapes the answer before it is recorded fires: no delivery hook, no cancellation.
    assert turn.hooks.names == (["transform"] if streaming else ["before"])
    assert (await turn.bot._delivery_gateway.recover_deliveries()).recovered == 1
    assert (turn.homeserver.bodies[-1], turn.homeserver.statuses[-1]) == ("Owed answer.", "completed")
    # The answer's ACK can start a background redaction that still holds the reply's debt lock.
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
    assert (await turn.bot._delivery_gateway.recover_deliveries()).complete


async def test_a_before_response_hook_that_suppresses_a_whole_reply_removes_its_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins a suppressing before_response hook: the placeholder is redacted, the answer kept only in history."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("Hidden answer.")]})
    turn.hooks.suppress = True

    assert await turn.runner.generate_response(_plain_request(_target())) == Owned()

    reply = await turn.reply()
    assert reply.state is rl.ReplyState.GONE
    assert await turn.span_outcomes() == [rl.SpanOutcome.SUPPRESSED]
    assert list(zip(turn.homeserver.bodies, turn.homeserver.statuses, strict=True)) == [("Thinking...", "pending")]
    assert [call.args[1] for call in turn.bot.client.room_redact.await_args_list] == ["$sent0"]
    assert await turn.final() is None
    assert turn.hooks.fired == [
        ("before", {"text": "Hidden answer.", "kind": "ai"}),
        ("cancelled", {"event_id": None, "failure_reason": "suppressed_by_hook", "kind": "ai"}),
    ]
    [run] = turn.agent_runs()
    assert run.status is RunStatus.completed
    assert run.content == "Hidden answer."
    assert not await turn.pending()


async def test_an_empty_prompt_ends_without_running_the_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins a whitespace-only prompt: the model never runs, nothing is written, and nothing is stored."""
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts={"default": []})

    assert await turn.runner.generate_response(replace(_plain_request(_target()), prompt="   ")) == Owned()

    assert turn.models["default"].requests == []
    reply = await turn.reply()
    assert reply.state is rl.ReplyState.GONE
    assert await turn.span_outcomes() == [rl.SpanOutcome.SUPPRESSED]
    assert turn.homeserver.writes == []
    assert await turn.final() is None
    assert turn.hooks.fired == [("cancelled", {"event_id": None, "failure_reason": "empty_prompt", "kind": "ai"})]
    assert turn.agent_runs() == []
    assert not await turn.pending()


async def _shut_down_after_showing(
    turn: _Turn,
    running: asyncio.Event,
    text: str,
    *,
    request: ResponseRequest | None = None,
) -> None:
    """Drain a stopped attempt with its last progress visible and its source pending for replay."""
    response = asyncio.create_task(turn.runner.generate_response(request or _plain_request(_target())))
    await asyncio.wait_for(running.wait(), timeout=10)
    await _wait_shown(turn, text)
    request_task_cancel(response, process_shutdown=True)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(response, timeout=10)


async def test_a_process_shutdown_mid_stream_leaves_the_reply_for_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins an orderly process shutdown mid-stream: the reply stays unfinished and its source pending, for replay."""
    running = asyncio.Event()
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        scripts={"default": [_streams_then_blocks("Partial answer", running)]},
    )
    await _shut_down_after_showing(turn, running, "Partial answer")

    reply = await turn.reply()
    assert reply.state is rl.ReplyState.ACTIVE
    assert await turn.span_outcomes() == [None]
    assert (await turn.presentation()).segments == ()
    assert reply.possibly_shown is not None
    assert render_body(decode_presentation(reply.possibly_shown))[0] == "Partial answer"
    assert turn.homeserver.statuses[-1] == "streaming"
    assert await turn.final() is None
    assert turn.hooks.fired == []
    runs = turn.agent_runs()
    assert not any(is_interrupted_replay_run(run) for run in runs)
    # CHARACTERIZATION: current behavior; the agent loop still stores its own cancelled run, holding the prompt and
    # the message without content that stands for the response the shutdown cut off.
    [run] = runs
    assert run.status is RunStatus.cancelled
    assert run.content is None
    assert _messages(run) == [("user", _MODEL_PROMPT), ("assistant", None)]
    assert await turn.pending()


async def _restart_reply_runtime(turn: _Turn) -> None:
    """Take over the reply journal as a new generation would before replaying pending sources."""
    runtime = turn.runner.deps.replies
    runtime.generation += "-restarted"
    assert _SOURCE in await runtime.start()


@pytest.mark.parametrize("report", ["NO_REPLY", "Disk full."], ids=["no-report", "finding"])
async def test_visible_automation_keeps_its_placeholder_with_queued_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    report: str,
) -> None:
    """A lost create acknowledgment during a queued fold cannot cut off the tool run."""
    check = calls(tool_call("calculate", "check", action="multiply", a=6, b=7))
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        tools=["calculator"],
        scripts={"default": [check, answer(report)]},
    )
    monkeypatch.setattr(turn.runner, "_has_queued_forced_compaction", AsyncMock(return_value=True))
    turn.homeserver.lose_pending_ack_once = True
    request = _auditable_schedule(_plain_request(_target()), visible=True)

    assert await turn.runner.generate_response(request) == Owned()
    # The create's recovered ACK can start background redaction before recovery checks reply debt.
    await turn.bot._delivery_gateway.recover_deliveries()
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
    journal = turn.bot.journal_principal()
    assert not await journal.replies.with_pending_work()
    assert not await journal.unacknowledged_matrix_deliveries()
    assert not await journal.unacknowledged_matrix_deliveries(event_type=SILENT_SCHEDULE_RUN_EVENT_TYPE)

    parent = next(iter(turn.homeserver.events.values()))
    reply = await turn.reply()
    redacted = {call.args[1] for call in turn.bot.client.room_redact.await_args_list}
    if report == "NO_REPLY":
        assert (reply.state, reply.event_id) == (rl.ReplyState.GONE, None)
        assert parent in redacted
        assert set(turn.homeserver.statuses) == {"pending"}
        [shown] = turn.homeserver.audits.values()
        assert shown[SILENT_SCHEDULE_RUN_CONTENT_KEY]["outcome"] == "no_report"
    else:
        assert (reply.state, reply.event_id) == (rl.ReplyState.COMPLETED, parent)
        assert parent not in redacted
        assert not turn.homeserver.audit_attempts
        shown = turn.homeserver.writes[-1]
        assert shown["m.relates_to"] == {"rel_type": "m.replace", "event_id": parent}
        # A whole answer prepared without a bound parent gets a late edit envelope, not a stream status.
        assert (_body(shown).splitlines()[-1], turn.homeserver.statuses[-1]) == (report, None)
        assert STREAM_STATUS_KEY not in visible_content_from_content(shown)
    [call] = _trace_events(shown)
    assert (call["tool_call_id"], call["type"]) == ("check", "tool_call_completed")
    assert "42" in call["result_preview"]
    assert (turn.homeserver.bodies[0], turn.homeserver.statuses[0]) == (AGENT_PLACEHOLDER, "pending")
    assert not await turn.pending()


@pytest.mark.parametrize("replay", [True, False], ids=["replay", "queued-compaction"])
async def test_visible_automation_settles_preparation_failure_on_its_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replay: bool,
) -> None:
    """A preparation failure edits the eager placeholder or the replay's existing reply."""
    running = asyncio.Event()
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"default": [_streams_then_blocks("Earlier work.", running)] if replay else []},
    )
    request = _auditable_schedule(_plain_request(_target()), visible=True)
    prior_event_id = None
    if replay:
        await _shut_down_after_showing(turn, running, "Earlier work.", request=request)
        prior_event_id = (await turn.reply()).event_id
        assert prior_event_id is not None
        await _restart_reply_runtime(turn)
    else:
        monkeypatch.setattr(turn.runner, "_has_queued_forced_compaction", AsyncMock(return_value=True))
    monkeypatch.setattr(
        turn.runner.deps.request_preparer,
        "with_system_enrichment",
        AsyncMock(side_effect=RuntimeError("Enrichment unavailable")),
    )

    assert await turn.runner.generate_response(request) == Owned()

    reply = await turn.reply()
    assert reply.state is rl.ReplyState.FAILED
    assert reply.event_id is not None
    assert "Enrichment unavailable" in turn.homeserver.bodies[-1]
    if replay:
        assert reply.event_id == prior_event_id
        assert "Earlier work." in turn.homeserver.bodies[-1]
    else:
        assert turn.homeserver.statuses == ["pending", "error"]
        assert turn.homeserver.bodies[0] == AGENT_PLACEHOLDER
        assert reply.event_id == next(iter(turn.homeserver.events.values()))
    assert turn.homeserver.writes[-1]["m.relates_to"] == {"rel_type": "m.replace", "event_id": reply.event_id}
    assert not await turn.pending()


async def test_a_transformed_final_only_replay_freezes_display_but_keeps_structured_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plugin sees the combined body; its output is frozen without rewriting the replay segments."""
    running = asyncio.Event()
    earlier = "Earlier work.\n\n🔧 `example` [1]"
    final_only = [TurnCompleted(message=Message(role="assistant", content="New answer."), stop_reason="end")]
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        scripts={"default": [_streams_then_blocks(earlier, running), final_only]},
    )
    await _shut_down_after_showing(turn, running, earlier)
    await _restart_reply_runtime(turn)
    turn.hooks.transform_suffix = " (checked)"

    assert await turn.runner.generate_response(_plain_request(_target())) == Owned()

    [_, replay] = turn.models["default"].requests
    assert any(
        earlier in text
        for message in replay.messages
        if '<item key="interrupted_attempt"' in (text := message.get_content_string())
    )
    reply = await turn.reply()
    segments = [("answer", earlier), ("note", _RESTART_INTERRUPTED_RESPONSE_NOTE), ("answer", "New answer.")]
    assert [(segment.kind, segment.text) for segment in (await turn.presentation()).segments] == segments
    combined = "\n\n".join(text for _, text in segments)
    assert turn.hooks.names == ["transform", "after"]
    assert turn.hooks.payload("transform")["text"] == combined
    display = f"{combined} (checked)"
    assert reply.possibly_shown is not None
    [frozen] = decode_presentation(reply.possibly_shown).segments
    assert frozen.text == display
    final = await turn.final()
    assert final is not None
    assert final.payload is not None
    assert _body(final.payload) == turn.homeserver.bodies[-1] == display


async def test_a_streamed_replay_keeps_the_newline_after_a_code_fence_for_the_transform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text a final transform appends stays outside the replay's closing code fence."""
    running = asyncio.Event()
    code = "```python\nx = 1\n```\n"
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        scripts={"default": [_streams_then_blocks("Earlier work.", running), answer(code)]},
    )
    await _shut_down_after_showing(turn, running, "Earlier work.")
    await _restart_reply_runtime(turn)
    turn.hooks.transform_suffix = "(checked)"

    assert await turn.runner.generate_response(_plain_request(_target())) == Owned()

    combined = f"Earlier work.\n\n{_RESTART_INTERRUPTED_RESPONSE_NOTE}\n\n{code}"
    assert turn.homeserver.bodies[-1] == f"{combined}(checked)"
    assert turn.hooks.payload("transform")["text"] == combined


@pytest.mark.parametrize("show_tool_calls", [False, True], ids=["tools-hidden", "tools-shown"])
@pytest.mark.parametrize(
    "new_text",
    [None, "New work.", 'New work.\n\n```interactive\n{"question": "unfinished'],
    ids=["before-text", "after-text", "withheld-interactive"],
)
async def test_a_replay_pauses_below_one_copy_of_the_stopped_work(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: type[_EchoTools],
    show_tool_calls: bool,
    new_text: str | None,
) -> None:
    """Pausing saves span-local work while the reply shows its whole body and tool sequence."""
    withheld = new_text is not None and "```interactive" in new_text
    resume = show_tool_calls and new_text is not None and not withheld
    running = asyncio.Event()
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        show_tool_calls=show_tool_calls,
        tools=[_ECHO_TOOL],
        scripts={
            "default": [
                calls(tool_call("echo", "call-old", text="old")),
                _streams_then_blocks("Earlier work.", running),
                calls(tool_call("echo", "call-new", text="new"), content=new_text),
                *([answer("Finished replay.")] if resume else []),
            ],
        },
    )
    await _shut_down_after_showing(turn, running, "Earlier work.")
    await _restart_reply_runtime(turn)
    _require_echo_approval(turn)
    try:
        assert await turn.runner.generate_response(_plain_request(_target())) == Owned()
        assert (await turn.reply()).state is rl.ReplyState.PAUSED
        paused = await turn.presentation()
        paused_wire = turn.homeserver.writes[-1]
        if withheld:
            assert await _stop(turn)
            stopped = await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE)
            assert stopped is not None
            await dispatch_approval(turn.runner.approvals, stopped, target=_target())
        if resume:
            approvals = turn.bot.journal_principal().approvals
            waiting = await approvals.approval_continuation_for_source(_SOURCE)
            assert waiting is not None
            await approvals.resolve_approval_call(
                CallKey(waiting.approval_id, waiting.generation, "call-new"),
                requested_status="approved",
                reason=None,
                metadata=ApprovalDecisionMetadata(resolved_by=_REQUESTER),
            )
            ready = await approvals.approval_continuation(waiting.approval_id)
            assert ready is not None
            await dispatch_approval(turn.runner.approvals, ready, target=_target())
    finally:
        await shutdown_approval_runtime()

    assert paused_wire[STREAM_STATUS_KEY] == STREAM_STATUS_APPROVAL_PENDING
    prior = "🔧 `echo` [1]\n\nEarlier work." if show_tool_calls else "Earlier work."
    parts = [prior, _RESTART_INTERRUPTED_RESPONSE_NOTE]
    if new_text is not None:
        parts.append(new_text)
    if show_tool_calls:
        parts.append("🔧 `echo` [2] ⏳")
    body = "\n\n".join(parts)
    assert render_body(paused)[0] == body
    if withheld:
        assert _body(paused_wire).rstrip() == f"{prior}\n\n{_RESTART_INTERRUPTED_RESPONSE_NOTE}\n\nNew work."
        assert [entry.tool_call_id for entry in paused.segments[-1].tool_trace] == ["call-new"]
        assert (await turn.reply()).state is rl.ReplyState.CANCELLED
        assert "unfinished" not in turn.homeserver.bodies[-1]
        assert turn.homeserver.bodies[-1].endswith(_CANCEL_NOTE)
    else:
        assert _body(paused_wire).rstrip() == body
    assert [event["tool_call_id"] for event in _trace_events(paused_wire)] == (
        ["call-old", "call-new"] if show_tool_calls else []
    )
    if resume:
        assert (await turn.reply()).state is rl.ReplyState.COMPLETED
        assert echo_tool.calls == ["old", "new"]
        work, _restart, answer_span = (await turn.presentation()).segments
        assert [entry.tool_call_id for entry in work.tool_trace] == ["call-old"]
        assert [entry.tool_call_id for entry in answer_span.tool_trace] == ["call-new"]
        assert turn.homeserver.bodies[-1] == f"{body.removesuffix(' ⏳')}\n\nFinished replay."
        assert [event["tool_call_id"] for event in _trace_events(turn.homeserver.writes[-1])] == [
            "call-old",
            "call-new",
        ]


@pytest.mark.parametrize("adaptive", [False, True], ids=["solo", "adaptive-multi-human"])
async def test_editing_a_goal_status_command_does_not_authorize_a_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    adaptive: bool,
) -> None:
    """Only one agent answers status and editing its command does not run a model."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={
            "default": [calls(tool_call("complete_goal", "finish", status="achieved")), answer("Report summarized.")],
        },
    )
    other = None
    thread: dict[str, object] = {}
    if adaptive:
        other = await _turn(
            tmp_path / "writer",
            monkeypatch,
            streaming=False,
            seed_source=False,
            scripts={"writer-model": []},
            agent_name="writer",
        )
        thread = {"m.relates_to": {"rel_type": "m.thread", "event_id": "$root"}}
        other_human = "@second:localhost"
        for observer in (turn, other):
            observer.bot.config.agents["writer"].rooms = [_ROOM]
            observer.bot.config.defaults.participation = ParticipationConfig()
            room = observer.bot.client.rooms[_ROOM]
            for member in (_REQUESTER, other_human, turn.bot.matrix_id.full_id, other.bot.matrix_id.full_id):
                room.add_member(member, member, None)
            for index, (sender, body) in enumerate(
                [
                    (other_human, "We have a report."),
                    (turn.bot.matrix_id.full_id, "I found it."),
                    (other.bot.matrix_id.full_id, "I read it."),
                ],
            ):
                await _dispatch_room_message(
                    observer,
                    "$root" if index == 0 else f"$prior-{index}",
                    index + 1,
                    {"msgtype": "m.text", "body": body, **(thread if index else {})},
                    sender=sender,
                    event_class=EventClass.CONTEXT_ONLY,
                )
    else:
        room = turn.bot.client.rooms[_ROOM]
        for member in (_REQUESTER, turn.bot.matrix_id.full_id):
            room.add_member(member, member, None)
    observers = (turn,) if other is None else (turn, other)
    for observer in observers:
        await _dispatch_room_message(observer, _SOURCE, 4, {"msgtype": "m.text", "body": "/goal", **thread})
        await drain_coalescing(observer.bot)
    [notice] = [body for observer in observers for body in observer.homeserver.bodies]
    assert "No goal here" in notice
    assert turn.models["default"].requests == []

    task = "/goal summarize the report"
    for observer in observers:
        await _edit_goal(observer, task)

    assert turn.models["default"].requests == []
    assert await turn.bot.journal_principal().goals.get(_ROOM, "$root" if adaptive else _SOURCE) is None
    if other is not None:
        assert other.homeserver.writes == []
        assert other.models["writer-model"].requests == []
        assert await other.bot.journal_principal().replies.for_sources((_SOURCE,)) is None


async def _send_goal(turn: _Turn, number: int, body: str) -> None:
    if number == 0:
        assert turn.bot.client is not None
        room = turn.bot.client.rooms[_ROOM]
        room.add_member(_REQUESTER, "Human", None)
        room.add_member("@mindroom_general:localhost", "General", None)
    content: dict[str, object] = {"msgtype": "m.text", "body": body}
    if number:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": _SOURCE, "m.in_reply_to": {"event_id": _SOURCE}}
    await _dispatch_room_message(turn, f"$msg{number}" if number else _SOURCE, number + 2, content)
    await drain_coalescing(turn.bot)


async def test_team_approval_resume_without_a_question_pauses_requester_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: type[_EchoTools],
) -> None:
    """An approved member tool and team labels are not an answer to a requester wait."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        show_tool_calls=False,
        seed_source=False,
        team=True,
        scripts={
            "default": [
                calls(tool_call("wait_goal", "ask", reason="Need the region", requester_only=True)),
                calls(tool_call("delegate_task_to_members", "delegate", task="Check deployment")),
                answer("NO_REPLY"),
            ],
            "writer-model": [calls(tool_call("echo", "approve", text="sample")), answer("NO_REPLY")],
            "checker-model": [answer("NO_REPLY")],
        },
    )
    bot = turn.bot
    bot.config.agents["writer"].tools = [_ECHO_TOOL]
    assert bot.client is not None
    owner_id = bot.matrix_id.full_id
    for user in (_REQUESTER, owner_id, "@mindroom_writer:localhost", "@mindroom_checker:localhost"):
        bot.client.rooms[_ROOM].add_member(user, user, None)
    principal = bot.journal_principal()
    _require_echo_approval(turn)
    try:
        content = {"msgtype": "m.text", "body": "/goal check deployment", "m.mentions": {"user_ids": [owner_id]}}
        await _dispatch_room_message(turn, _SOURCE, 2, content)
        await drain_coalescing(bot)
        pending = await principal.approvals.approval_continuation_for_source(_SOURCE)
        assert pending is not None
        assert (pending.state, pending.entity_kind) == ("waiting", "team")
        assert (await turn.reply()).state is rl.ReplyState.PAUSED
        waiting = await principal.goals.get(_ROOM, _SOURCE)
        assert waiting is not None
        assert waiting.waiting_for_requester
        assert not echo_tool.calls
        assert pending.history_scope is not None
        saved = load_scope_session(pending.history_scope, pending.session_id, bot.runtime_paths, bot.config, None)
        assert saved.session is not None
        owner = restore_owner_run(next(run for run in saved.session.runs if run.run_id == pending.run_id))
        assert owner is not None
        assert owner.fulfilled
        assert owner.goal_id == waiting.goal_id
        await principal.approvals.resolve_approval_call(
            CallKey(pending.approval_id, pending.generation, "approve"),
            requested_status="approved",
            reason=None,
            metadata=ApprovalDecisionMetadata(resolved_by=_REQUESTER),
        )
        ready = await principal.approvals.approval_continuation(pending.approval_id)
        assert ready is not None
        await dispatch_approval(turn.runner.approvals, ready, target=_target(thread_id=_SOURCE))
    finally:
        await shutdown_approval_runtime()

    resumed = await turn.reply()
    assert echo_tool.calls == ["sample"]
    assert resumed.state is rl.ReplyState.COMPLETED
    assert [span.kind for span in await principal.replies.spans(resumed.reply_id)] == [
        rl.SpanKind.TURN,
        rl.SpanKind.APPROVAL_RESUME,
    ]
    goal = await principal.goals.get(_ROOM, _SOURCE)
    assert goal is not None
    assert (goal.status, goal.reason) == ("paused", "empty_replies")


async def _edit_goal(turn: _Turn, edit: str) -> None:
    await _dispatch_room_message(
        turn,
        "$goal-edit",
        5,
        {
            "msgtype": "m.text",
            "body": f"* {edit}",
            "m.new_content": {"msgtype": "m.text", "body": edit},
            "m.relates_to": {"rel_type": "m.replace", "event_id": _SOURCE},
        },
    )
    await drain_coalescing(turn.bot)
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)


@pytest.mark.parametrize("edit", ["/goal review the draft", "/goal pause"])
async def test_editing_a_parked_goal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit: str) -> None:
    """Correcting the task replaces the goal, but editing in a command cannot wake it."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={
            "default": [
                calls(tool_call("wait_goal", "first", reason="check later")),
                answer("Waiting."),
                calls(tool_call("wait_goal", "second", reason="check later")),
                answer("Updated."),
            ],
        },
    )
    await _send_goal(turn, 0, "/goal reveiw the draft")
    goals = turn.bot.journal_principal().goals
    first = await goals.get(_ROOM, _SOURCE)
    assert first
    await _edit_goal(turn, edit)
    saved = await goals.get(_ROOM, _SOURCE)
    assert saved
    if edit == "/goal pause":
        assert "Usage:" in turn.homeserver.bodies[-1]
        assert saved == first
        assert len(turn.models["default"].requests) == 2
    else:
        assert saved.goal_id != first.goal_id, turn.homeserver.bodies
        assert saved.objective == "review the draft"


@pytest.mark.parametrize("action", ["pause", "clear"])
@pytest.mark.parametrize("owner", ["live", "reloading", "wake_failure"])
async def test_goal_control_fences_waiting_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: type[_EchoTools],
    action: str,
    owner: str,
) -> None:
    """The Stop and approval fence are durable before the optional live wakeup."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "approve", text="sample"))]},
    )
    _require_echo_approval(turn)
    try:
        await _send_goal(turn, 0, "/goal echo")
        assert (await turn.reply()).state is rl.ReplyState.PAUSED
        if owner == "reloading":
            monkeypatch.setattr(turn.bot.orchestrator.fleet, "bots", {})
        wake = AsyncMock(side_effect=RuntimeError("post-commit wake failed"))
        if owner == "wake_failure":
            monkeypatch.setattr(turn.bot, "after_goal_stop", wake)
        await _send_goal(turn, 1, f"/goal {action}")
        if owner == "wake_failure":
            wake.assert_awaited_once()
        principal = turn.bot.journal_principal()
        goal = await principal.goals.get(_ROOM, _SOURCE)
        if action == "pause":
            assert goal
            assert goal.reason == "user_paused"
        else:
            assert goal is None
        assert (await turn.reply()).stop_receipt_order is not None, turn.homeserver.bodies
        stopped = await principal.approvals.approval_continuation_for_source(_SOURCE)
        assert stopped
        assert stopped.failure
        assert stopped.failure.kind is rl.ApprovalFailureKind.USER_STOP
        assert not echo_tool.calls
    finally:
        await shutdown_approval_runtime()


@pytest.mark.parametrize(
    "case",
    [
        "normal",
        "resumed",
        "tool",
        "tool_resumed",
        "tool_empty",
        "owed",
        "suppressed",
        "shutdown_after_response",
        "shutdown_final_send",
    ],
)
async def test_model_limit_pauses_goal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: type[_EchoTools],
    case: str,
) -> None:
    """A terminal reply commits its budget stop alongside the final disposition."""
    direct_write = AsyncMock(side_effect=AssertionError("Turn limits must settle in the reply transaction"))
    monkeypatch.setattr(GoalStore, "change", direct_write)
    partial = answer("" if case == "tool_empty" else "Partial")
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=[_ECHO_TOOL],
        scripts={
            "default": [calls(tool_call("echo", "approve", text="sample")), partial]
            if case == "resumed" or case.startswith("tool")
            else [partial],
        },
    )
    agent = turn.bot.config.agents["general"]
    if case.startswith("tool"):
        agent.max_tool_calls_per_turn = 1
    else:
        agent.max_model_calls_per_turn = 2 if case == "resumed" else 1
    request = replace(_plain_request(_target()), prompt="/goal investigate", disposition=SourceDisposition.GOAL)
    if case.endswith("resumed"):
        await _respond_auto_approved(turn, request)
        assert echo_tool.calls == ["sample"]
    elif case.startswith("shutdown"):
        held = turn.homeserver.held
        if case == "shutdown_final_send":
            turn.homeserver.hold_text = "Partial"
        else:
            turn.hooks.hold_after = held
        task = asyncio.create_task(turn.runner.generate_response(request))
        try:
            await asyncio.wait_for(held.wait(), SETTLE_TIMEOUT_SECONDS)
            assert (await turn.reply()).state is rl.ReplyState.COMPLETED
            assert not await turn.pending()
            committed = await turn.bot.journal_principal().goals.get(_ROOM, None)
            assert committed
            assert (committed.status, committed.reason) == ("paused", "budget_limit")
        finally:
            request_task_cancel(task, process_shutdown=True)
            turn.homeserver.release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        turn.homeserver.fail_completed = int(case == "owed")
        turn.hooks.suppress = case == "suppressed"
        await turn.runner.generate_response(request)
    if case == "suppressed":
        assert await turn.span_outcomes() == [rl.SpanOutcome.SUPPRESSED]
    elif case == "owed":
        assert turn.homeserver.fail_completed == 0
        assert (await turn.reply()).state is rl.ReplyState.COMPLETED
    elif case != "tool_empty":
        assert "Partial" in turn.homeserver.bodies[-1]
    goal = await turn.bot.journal_principal().goals.get(_ROOM, None)
    assert goal
    expected = "step_limit" if case.startswith("tool") else "budget_limit"
    assert (goal.status, goal.reason) == ("paused", expected)
    direct_write.assert_not_awaited()


@pytest.mark.parametrize(
    ("action", "status"),
    [
        (None, "active"),
        ("complete", "completed"),
        ("wait", "waiting"),
        ("wait_requester", "waiting"),
        ("pause", "paused"),
        ("wait", None),
    ],
)
async def test_an_authored_goal_restarts_with_only_its_unfinished_work(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    echo_tool: type[_EchoTools],
    action: str | None,
    status: str | None,
) -> None:
    """Restart restores the authored goal, but its stored native receipt prevents reopening it."""
    reached = asyncio.Event()
    policy = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
    classify = IngressValidator.classify

    def admit_aggregate(validator: IngressValidator, event: _InboundEvent, **kwargs: str) -> IngressFacts:
        facts = classify(validator, event, **kwargs)
        # Model a coalesced input that contributed denials on the first attempt but is absent on source replay.
        return replace(facts, restrictions=policy) if event.event_id == _SOURCE else facts

    async def check_recovered_policy() -> None:
        assert require_tool_runtime_context().turn_restrictions == policy

    fulfilled = action is not None
    transition = "wait" if action == "wait_requester" else action or "complete"
    arguments: dict[str, object] = {"status": "achieved"} if transition == "complete" else {"reason": "Pending review"}
    checkpoint = "Done." if transition == "complete" else "Awaiting review."
    if action == "wait_requester":
        arguments["requester_only"] = True
        checkpoint = "Which region should I review?"
    script = [
        calls(tool_call(f"{transition}_goal", "finish", **arguments)),
        [Await(check_recovered_policy), *answer(checkpoint)],
    ]
    if fulfilled:
        script.insert(1, [_blocks(reached)])
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        seed_source=False,
        tools=[_ECHO_TOOL],
        scripts={"default": script},
    )
    task = "/goal Check the report"
    model = turn.models["default"]

    async def block_preparation(*_args: object, **_kwargs: object) -> None:
        reached.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as startup:
        startup.setattr(IngressValidator, "classify", admit_aggregate)
        if not fulfilled:
            startup.setattr("mindroom.ai._prepare_agent_run_context", block_preparation)
        await _dispatch_room_message(turn, _SOURCE, 2, {"msgtype": "m.text", "body": task})
        await asyncio.wait_for(reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        turn.runner.inbox.begin_process_shutdown()
        await turn.runner.inbox.finish_process_shutdown(timeout_seconds=SETTLE_TIMEOUT_SECONDS)

    assert await turn.pending()
    before = await turn.reply()
    assert decode_presentation(before.presentation).turn_restrictions == policy
    record = await turn.bot._turn_store.get_turn_record(_SOURCE)
    assert record is not None
    assert record.conversation_target is not None
    assert record.disposition_for() is SourceDisposition.GOAL
    session_id = record.conversation_target.session_id
    attempts = stored_runs(turn.bot.config, turn.bot.runtime_paths, session_id)
    assert len(attempts) == int(fulfilled)
    assert len(model.requests) == (2 if fulfilled else 0)
    goals = turn.bot.journal_principal().goals
    goal = await goals.get(_ROOM, _SOURCE)
    assert goal
    if status is None:
        assert await goals.clear(goal)
    else:
        assert goal.status == status
        assert goal.waiting_for_requester is (action == "wait_requester")

    replacement = _new_bot(tmp_path, direct_response_admission=False)
    replacement.config.agents["general"].tools = [_ECHO_TOOL]
    replacement.client = turn.bot.client
    replacement._journal_dispatcher.room_for_id = turn.bot._journal_dispatcher.room_for_id
    await replacement._reply_runtime.start()
    await replacement._journal_dispatcher.drain_once()
    await drain_coalescing(replacement)
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=replacement._runtime_view)

    resumed = model.requests[2 if fulfilled else 0 :]
    assert len(resumed) == (1 if fulfilled else 2)
    assert "echo" in {tool.name for tool in model.requests[0].tools}
    assert "echo" in {tool.name for tool in resumed[-1].tools}
    assert resumed[-1].tool_choice != "none"
    assert not echo_tool.calls
    first = resumed[0]
    if fulfilled:
        assert not any(tool.name.endswith("_goal") for tool in first.tools)
        assert await goals.get(_ROOM, _SOURCE) == (goal if status else None)
    else:
        assert "complete_goal" in {tool.name for tool in first.tools}
    assert (GOAL_INSTRUCTIONS in goal_context(first.messages)) is not fulfilled
    assert any(task in message.get_content_string() for message in first.messages if message.role == "user")
    *earlier, replay = stored_runs(turn.bot.config, turn.bot.runtime_paths, session_id)
    assert len(earlier) == int(fulfilled)
    owner = restore_owner_run(replay)
    assert owner
    assert owner.fulfilled
    assert owner.goal_id == goal.goal_id
    assert owner.invocation == _SOURCE
    assert owner.objective == "Check the report"
    assert owner.goal_status == arguments.get("status")
    if fulfilled:
        assert owner == restore_owner_run(attempts[0])
    assert (replay.metadata or {}).get(CONTINUED_RUNS_METADATA_KEY, []) == [run.run_id for run in earlier]
    after = await turn.reply()
    assert after.event_id == before.event_id
    assert after.state is rl.ReplyState.COMPLETED
    assert checkpoint in turn.homeserver.bodies[-1]
    final = turn.homeserver.writes[-1]
    assert final[TURN_RESTRICTIONS_KEY] == final["m.new_content"][TURN_RESTRICTIONS_KEY] == policy.to_dict()
    assert not await turn.pending()


@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "whole"])
async def test_a_completed_team_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    """Pins a collaborate team reply: each member's text under its label, in member order, then the consensus."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=streaming,
        scripts=_team_scripts(consensus=answer("Two facts.")),
    )

    assert await _team_reply(turn) == Owned()
    assert (await turn.reply()).event_id == "$sent0"

    # A collected team reply is the streamed document.
    body = f"{_TEAM_HEADER}{_TEAM_MEMBERS}\n\n\n**Team Consensus**:\n\n🔧 `delegate_task_to_members` [1]\n\nTwo facts."
    reply = await turn.reply()
    assert reply.state is rl.ReplyState.COMPLETED
    assert await turn.span_outcomes() == [rl.SpanOutcome.COMPLETED]
    presentation = await turn.presentation()
    assert presentation.placeholder == TEAM_PLACEHOLDER
    assert [(segment.kind, segment.text) for segment in presentation.segments] == [("answer", body)]
    assert turn.homeserver.bodies[0] == TEAM_PLACEHOLDER
    assert (turn.homeserver.bodies[-1], turn.homeserver.statuses[-1]) == (body, "completed")
    final = await turn.final()
    assert final is not None
    assert (_body(final.payload), final.payload[STREAM_STATUS_KEY]) == (body, "completed")
    # A team reply follows the agent's hook rule: final_response_transform when streamed, before_response when whole.
    assert turn.hooks.names == (["transform", "after"] if streaming else ["before", "after"])
    assert turn.hooks.payload("after") == {
        "text": body,
        "event_id": "$sent0",
        "delivery_kind": "edited",
        "kind": "team",
    }
    runs = turn.team_runs()
    [team_run] = [run for run in runs if isinstance(run, TeamRunRecord)]
    assert team_run.status is RunStatus.completed
    assert team_run.content == "Two facts."
    assert sorted(run.content for run in runs if isinstance(run, RunRecord)) == ["Checker fact.", "Writer fact."]
    assert not await turn.pending()


@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "whole"])
async def test_a_team_leader_failure_shows_the_error_in_place_of_the_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    """Pins a team whose leader fails after its members answered: the error replaces the document, streamed or whole."""
    turn = await _turn(tmp_path, monkeypatch, streaming=streaming, scripts=_team_scripts(consensus=[Await(_explode)]))

    assert await _team_reply(turn) == Owned()
    assert (await turn.reply()).event_id == "$sent0"

    body = turn.homeserver.bodies[-1]
    assert "model exploded" in body
    assert "Writer fact." not in body
    [team_run] = [run for run in turn.team_runs() if isinstance(run, TeamRunRecord)]
    assert is_interrupted_replay_run(team_run)
    assert _original_status(team_run) == "error"


async def test_a_team_stop_during_worker_warmup_does_not_keep_the_transport_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stopping an empty team stream during warmup leaves only the cancellation note."""

    async def warm_up_and_block() -> None:
        _queue_worker_warmup()
        await asyncio.Event().wait()

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        scripts={"default": [[Await(warm_up_and_block)]]},
    )
    response = asyncio.create_task(_team_reply(turn))
    try:
        await _wait_shown(turn, "Preparing isolated worker")

        assert turn.homeserver.bodies[0] == TEAM_PLACEHOLDER
        assert turn.homeserver.bodies[-1].startswith("Thinking...\n\n")
        assert await _stop(turn)
        assert await asyncio.wait_for(response, timeout=10) == Owned()
    finally:
        if not response.done():
            response.cancel()
            with suppress(asyncio.CancelledError):
                await response

    final = await turn.final()
    assert final is not None
    assert final.payload is not None
    assert (_body(final.payload), final.payload[STREAM_STATUS_KEY]) == (_CANCEL_NOTE, "cancelled")
    assert turn.homeserver.bodies[-1] == _CANCEL_NOTE
    assert (await turn.presentation()).segments == ()


async def test_a_user_stop_mid_stream_cancels_the_team_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins a Stop while the team leader streams its consensus: cancelled reply, stopped team history row."""
    running = asyncio.Event()
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        scripts=_team_scripts(consensus=_streams_then_blocks("Partial consensus", running)),
    )
    with capture_logs() as logs:
        response = asyncio.create_task(_team_reply(turn))
        await asyncio.wait_for(running.wait(), timeout=10)
        await _wait_shown(turn, "Partial consensus")

        assert await _stop(turn)
        assert await asyncio.wait_for(response, timeout=10) == Owned()
        assert (await turn.reply()).event_id == "$sent0"

    shown = (
        f"{_TEAM_HEADER}{_TEAM_MEMBERS}\n\n\n**Team Consensus**:\n\n🔧 `delegate_task_to_members` [1]\n\n"
        f"Partial consensus\n\n{_CANCEL_NOTE}"
    )
    reply = await turn.reply()
    assert reply.state is rl.ReplyState.CANCELLED
    assert await turn.span_outcomes() == [rl.SpanOutcome.CANCELLED]
    presentation = await turn.presentation()
    # The span exit writes the cancel note as a note segment below the team document the stream showed.
    assert [(segment.kind, segment.text) for segment in presentation.segments] == [
        ("answer", shown.removesuffix(f"\n\n{_CANCEL_NOTE}")),
    ]
    assert presentation.trailing_note is not None
    assert presentation.trailing_note.note is rl.NoteKind.CANCELLED
    assert (turn.homeserver.bodies[-1], turn.homeserver.statuses[-1]) == (shown, "cancelled")
    assert turn.hooks.fired == [
        ("cancelled", {"event_id": "$sent0", "failure_reason": "cancelled_by_user", "kind": "team"}),
    ]
    run = _interrupted(turn.team_runs())
    assert isinstance(run, TeamRunRecord)
    assert _original_status(run) == "cancelled"
    assert run.content.startswith(
        f"{_TEAM_MEMBERS}\n\n\n**Team Consensus**:\n\nPartial consensus\n\n"
        "(turn stopped before completion; 1 tool call(s) had finished)",
    )
    assert _messages(run)[0] == ("user", _BARE_PROMPT)
    errors = [entry["event"] for entry in logs if entry["log_level"] == "error"]
    # A team Stop is a cancellation, as an agent's is, not an error.
    assert errors == []
    assert not await turn.pending()


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize(
    ("streaming", "lost_placeholder_ack"),
    [
        pytest.param(True, False, id="streamed"),
        pytest.param(False, False, id="whole"),
        pytest.param(True, True, id="lost-placeholder-ack"),
    ],
)
async def test_an_approval_pause_holds_the_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    lost_placeholder_ack: bool,
) -> None:
    """Pins a tool call that needs approval: the reply pauses waiting, its source stays pending, no hook fires."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=streaming,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi"), content="Before approval")]},
    )
    _require_echo_approval(turn)
    request = _plain_request(_target())
    if lost_placeholder_ack:
        request = _auditable_schedule(request, visible=True)
        turn.homeserver.lose_pending_ack_once = True
    try:
        assert await turn.runner.generate_response(request) == Owned()
    finally:
        await shutdown_approval_runtime()

    shown = "Before approval\n\n🔧 `echo` [1] ⏳"
    reply = await turn.reply()
    assert reply.state is rl.ReplyState.PAUSED
    assert await turn.span_outcomes() == [rl.SpanOutcome.PAUSED]
    presentation = await turn.presentation()
    assert [(segment.kind, segment.text) for segment in presentation.segments] == [("answer", shown)]
    assert presentation.trailing_note is not None
    assert (presentation.trailing_note.note, presentation.trailing_note.text) == (
        rl.NoteKind.APPROVAL_WAIT,
        "Waiting for approval: `echo`",
    )
    assert (turn.homeserver.bodies[-1].rstrip(), turn.homeserver.statuses[-1]) == (shown, "approval_pending")
    if lost_placeholder_ack:
        assert turn.homeserver.statuses[0] == "pending"
        parent = next(iter(turn.homeserver.events.values()))
        assert reply.event_id == parent
        assert turn.homeserver.writes[-1]["m.relates_to"] == {"rel_type": "m.replace", "event_id": parent}
    assert await turn.final() is None
    assert turn.hooks.fired == []
    [run] = turn.agent_runs()
    assert run.status is RunStatus.paused
    assert not is_interrupted_replay_run(run)
    assert run.content == "Before approval"
    assert await turn.pending()


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize(
    ("text", "pause_body"),
    [
        pytest.param('```interactive\n{"question": "unfinished', AGENT_PLACEHOLDER, id="withheld-interactive"),
        pytest.param(None, "Waiting for approval: `echo`", id="truly-empty"),
    ],
)
async def test_a_hidden_tool_approval_pause_keeps_withheld_text_off_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str | None,
    pause_body: str,
) -> None:
    """Pausing keeps an unfinished block in the span's saved answer, not in the approval edit."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        show_tool_calls=False,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi"), content=text, metrics=usage(1, 1))]},
    )
    _require_echo_approval(turn)
    try:
        assert await turn.runner.generate_response(_plain_request(_target())) == Owned()
    finally:
        await shutdown_approval_runtime()

    assert (await turn.reply()).state is rl.ReplyState.PAUSED
    saved_text = "".join(segment.text for segment in (await turn.presentation()).segments if segment.kind == "answer")
    assert saved_text == (text or "")
    writes = list(zip(turn.homeserver.statuses, turn.homeserver.bodies, strict=True))
    assert (STREAM_STATUS_STREAMING, AGENT_PLACEHOLDER) in writes[:-1]
    assert writes[-1] == (STREAM_STATUS_APPROVAL_PENDING, pause_body)


@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "whole"])
async def test_an_unexpected_agent_turn_error_answers_with_redacted_friendly_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    """An error outside the model run answers as a team's does: friendly text, credentials redacted, never raw."""
    # Assembled at runtime, so no credential-shaped literal sits in the source.
    secret = "sk-" + "proj" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    turn = await _turn(tmp_path, monkeypatch, streaming=streaming, scripts={"default": [answer("Never shown.")]})

    def broken_attempt(*_args: object, **_kwargs: object) -> None:
        msg = f"attempt setup broke with api_key={secret}"
        raise RuntimeError(msg)

    monkeypatch.setattr("mindroom.ai._begin_attempt", broken_attempt)

    await turn.runner.generate_response(_plain_request(_target()))

    shown = "⚠️ attempt setup broke with api_key=[redacted]"
    assert all(secret not in body for body in turn.homeserver.bodies)
    reply = await turn.reply()
    assert reply.state is rl.ReplyState.COMPLETED
    presentation = await turn.presentation()
    assert [(segment.kind, segment.text) for segment in presentation.segments] == [("answer", shown)]
    assert presentation.trailing_note is None
    assert turn.homeserver.bodies[-1] == shown
    assert not await turn.pending()


@pytest.mark.usefixtures("echo_tool")
async def test_a_pause_whose_progress_edit_fails_ends_the_reply_without_an_internal_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A streamed reply whose progress edit fails as it pauses ends failed with a note, never an internal code.

    Whether the failed edit surfaces before or as the stream pauses is a race; the note for each is pinned where it is
    decided (the streamer's and the locked turn's own tests).
    """
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        tools=[_ECHO_TOOL],
        scripts={"default": [calls(tool_call("echo", "call-1", text="hi"), content="Before approval")]},
    )
    # The homeserver refuses every progress edit that would show the paused tool call, the pause's own flush included:
    # one refused progress edit alone is resent by the next, so only a flush that cannot land fails the pause.
    turn.homeserver.refuse_streaming_text = "🔧 `echo` [1]"
    _require_echo_approval(turn)
    try:
        await turn.runner.generate_response(_plain_request(_target()))
    finally:
        await shutdown_approval_runtime()

    assert all("suspension_presentation_delivery_failed" not in body for body in turn.homeserver.bodies)
    reply = await turn.reply()
    assert reply.state is rl.ReplyState.FAILED
    presentation = await turn.presentation()
    assert presentation.trailing_note is not None
    assert presentation.trailing_note.note in {rl.NoteKind.APPROVAL_FAILED, rl.NoteKind.ERROR}
    assert turn.homeserver.bodies[-1].endswith(presentation.trailing_note.text)
    assert await turn.bot.journal_principal().approvals.approval_continuation_for_source(_SOURCE) is None
    assert not await turn.pending()


async def test_stop_during_after_answer_hook_cannot_be_swallowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The room Stop ends delivery even when the hook returns a continuation after catching cancellation."""
    entered, caught = asyncio.Event(), asyncio.Event()
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts={"default": [answer("Partial")]})

    @hook("turn:after_answer", agents=["general"])
    async def wait(ctx: AfterAnswerContext) -> None:
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            caught.set()
        ctx.continue_with("Must not run")

    turn.activate_plugin("stop-hook", [wait])
    response = asyncio.create_task(turn.runner.generate_response(_plain_request(_target())))
    await asyncio.wait_for(entered.wait(), timeout=10)
    await _wait_shown(turn, "Partial")
    assert await _stop(turn)
    assert await asyncio.wait_for(response, timeout=10) == Owned()
    assert caught.is_set()
    assert (await turn.reply()).state is rl.ReplyState.CANCELLED
    assert len(turn.models["default"].requests) == 1


@pytest.mark.parametrize("dispatched", [False, True])
async def test_stop_while_a_continuation_request_is_pending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dispatched: bool,
) -> None:
    """Keep the continuation note in stored history only if the interrupted request actually started."""
    entered = asyncio.Event()
    notice = "Check the second page."

    async def wait() -> None:
        entered.set()
        await asyncio.Future()

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        scripts={"default": [answer("Partial"), [Await(wait)]]},
    )

    @hook("turn:after_answer", agents=["general"])
    async def continue_review(ctx: AfterAnswerContext) -> None:
        ctx.continue_with(notice)

    @hook("turn:before_request", agents=["general"])
    async def before_request(ctx: BeforeRequestContext) -> None:
        if not dispatched and notice in ctx.messages[-1].text:
            await wait()

    turn.activate_plugin("continue-hook", [continue_review, before_request])
    response = asyncio.create_task(turn.runner.generate_response(_plain_request(_target())))
    await asyncio.wait_for(entered.wait(), timeout=10)
    await _wait_shown(turn, "Partial")
    assert await _stop(turn)
    assert await asyncio.wait_for(response, timeout=10) == Owned()
    assert (await turn.reply()).state is rl.ReplyState.CANCELLED
    assert len(turn.models["default"].requests) == (2 if dispatched else 1)
    [run] = turn.agent_runs()
    assert any(notice in m.authored_text() for m in run.messages) is dispatched


@pytest.mark.parametrize("stored_history", [False, True], ids=["tool_results", "oversized_replay"])
async def test_docs_loop_plugins_in_room_goal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stored_history: bool,
    echo_tool: type[_EchoTools],
) -> None:
    """The same published plugins reduce the room request and leave its goal open after stopping."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=[_ECHO_TOOL],
        scripts={
            "default": [answer("Review passed."), answer("Review passed. Notes checked.")]
            if stored_history
            else review_steps(),
        },
    )
    cfg = turn.bot.config
    cfg.models["default"].context_window = 4096
    cfg.agents["general"].compaction = CompactionOverrideConfig(enabled=False, reserve_tokens=1024)
    summaries = [f"Ledger summary through part {i + 1}." for i in range(10)]
    helper = (
        ScriptedModel([answer(summary) for summary in summaries])
        if stored_history
        else summary_model(split_second_fold=True)
    )
    identities: list[tuple[str, str | None] | None] = []
    monkeypatch.setattr(plugin_api, "build_model_provider", capture_summary_provider(helper, identities))
    module = ModuleType("loop_hook_examples")
    exec(compile(loop_hook_examples(), "docs/hooks.md", "exec"), vars(module))  # noqa: S102 - execute repository examples
    turn.activate_plugin("loop-examples", iter_module_hooks(module))

    prior_prompt = "Original ledger opening" + " old notes" * 5000
    durable_answer = "The latest ledger records 7 entries."
    if stored_history:
        store = create_session_storage("general", cfg, turn.bot.runtime_paths, execution_identity=None)
        session_id = _target(thread_id=_SOURCE).session_id
        prior = RunRecord(
            run_id="prior-review",
            agent_id="general",
            session_id=session_id,
            status=RunStatus.completed,
            messages=[
                Message(role="user", content=prior_prompt),
                Message(role="assistant", content=durable_answer),
            ],
        )
        seed_session(store, ConversationSession(session_id=session_id, kind="agent", owner_id="general", runs=[prior]))

    await _send_goal(turn, 0, f"/goal {FIRST_REQUEST}")
    part_count = len(helper.requests)
    await _send_goal(turn, 1, NEXT_REQUEST)
    assert len(helper.requests) == part_count
    assert identities == [("general", _REQUESTER)] * (1 if stored_history else 2)

    if stored_history:
        assert part_count > 1
        parts: list[str] = []
        for summary_request, earlier_summary in zip(helper.requests, ["", *summaries[: part_count - 1]], strict=True):
            payload = summary_request.messages[-1].authored_text()
            assert helper.request_tokens(summary_request) <= 3072
            assert payload.startswith(f"<earlier_summary>\n{earlier_summary}\n</earlier_summary>\n<transcript>\n")
            assert payload.endswith("\n</transcript>")
            assert GOAL_INSTRUCTIONS not in payload
            assert "Do not answer the transcript" in summary_request.messages[0].authored_text()
            parts.append(payload.split("<transcript>\n", 1)[1].removesuffix("\n</transcript>"))
        assert parts[0].startswith("user: Original ledger opening")
        assert "".join(parts) == f"user: {prior_prompt}\n\nassistant: {durable_answer}"
        first, next_turn = turn.models["default"].requests
        for request in (first, next_turn):
            assert any(
                m.authored_text() == f"Summary of the conversation so far:\n{summaries[part_count - 1]}"
                for m in request.messages
            )
        assert FIRST_REQUEST in first.messages[-1].authored_text()
        assert NEXT_REQUEST in next_turn.messages[-1].authored_text()
    else:
        assert_compacted_review(turn.models["default"].requests, helper, room=True, split_second_fold=True)
        assert echo_tool.calls[1:] == ["Small result", "Last result"]
    reply = await turn.reply()
    assert reply.state is rl.ReplyState.COMPLETED
    presentation = await turn.presentation()
    assert any("Review passed." in segment.text for segment in presentation.segments)
    goal = await turn.bot.journal_principal().goals.get(_ROOM, _SOURCE)
    assert goal is not None
    assert goal.status == "active"
