"""Reaction handling, interactive selections, and tool-approval flows on AgentBot."""

from __future__ import annotations

import asyncio
import time
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest

from mindroom.approval import manager as approval_manager
from mindroom.approval.card_actions import MatrixApprovalAction, shutdown_approval_runtime
from mindroom.approval.inbound import maybe_handle_tool_approval_reply
from mindroom.approval.manager import ApprovalActionResult
from mindroom.approval.transport import ApprovalMatrixTransport
from mindroom.coalescing.batch import PendingEvent, PreparedTurn, requester_coalescing_key
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.models import ToolConfigEntry
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_source import INTERACTIVE_SELECTION_SOURCE_KIND, MESSAGE_SOURCE_KIND
from mindroom.event_journal.approval_cards import ApprovalCardReservation
from mindroom.event_journal.models import (
    AdmissionResult,
    DepartureSource,
    EventClass,
    EventKind,
    InboundEvent,
    MatrixDelivery,
    SemanticConsumer,
)
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.final_delivery import AwaitingApproval
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_REACTION_RECEIVED
from mindroom.ingress_validation import IngressValidator
from mindroom.interactive_models import InteractiveSelection
from mindroom.matrix.thread_history_result import thread_history_result
from mindroom.matrix_content_keys import TOOL_APPROVAL_CONTENT_KEY
from mindroom.message_target import MessageTarget
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_runner import ResponseRunner
from mindroom.response_sources import Owned, ResponseSources
from mindroom.response_turn import PausedAttempt
from mindroom.runtime_shutdown import SYNC_RESTART_SHUTDOWN, RuntimeShutdownIntent
from mindroom.tool_approval_grants import ScheduledCallBinding
from mindroom.tool_system.tool_function import POLICY_CONFIRMATION_APPROVAL_TYPE
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.turn_origin import TurnIntent, TurnTrust
from mindroom.turn_record import TurnRecord
from mindroom.turns.interactive_selection import InteractiveSelectionDispatch
from tests.approval_continuation_helpers import approval_continuation
from tests.bot_helpers import (
    AgentBotTestBase,
    _hook_plugin,
    make_mock_agent_user,
    make_test_agent_bot,
)
from tests.bot_helpers import (
    dispatch_reaction_durably as _dispatch_reaction,
)
from tests.delegation_helpers import ReportTools, ScriptedAgents, registered_report_tool, respond
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.journal_helpers import admit_dispatch_event
from tests.journal_membership_helpers import admit_room_membership
from tests.reply_span_helpers import paused_for_approval
from tests.room_settings_helpers import set_room_thread_mode_override
from tests.runtime_fixture_helpers import make_matrix_client_mock, runtime_paths_for
from tests.support.approvals import (
    approval_transport_for_test,
    handle_card_response_for_test,
    initialize_approval_store_for_test,
    undecryptable_target,
)
from tests.support.delivery import install_relation_lookup
from tests.support.turn_deps import (
    replace_interactive_selection_handlers,
    replace_reaction_dispatcher_deps,
    replace_turn_deps,
    unwrap_extracted_collaborator,
)
from tests.support.turn_inputs import activate_interactive_prompt, make_ingress_facts, request_envelope
from tests.support.turn_mocks import record_turn_answered

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from pathlib import Path

    from mindroom.approval.manager import ApprovalManager
    from mindroom.bot import AgentBot
    from mindroom.event_journal.views import ApprovalDeliveryView
    from mindroom.hooks.context import ReactionReceivedContext
    from mindroom.matrix.users import AgentMatrixUser
    from mindroom.response_sources import SourceFate


@pytest.fixture
def mock_agent_user() -> AgentMatrixUser:
    """Mock agent user for testing."""
    return make_mock_agent_user()


@pytest.fixture
def report_tool() -> Iterator[type[ReportTools]]:
    """Register the ``report`` toolkit, whose ``write_report`` records each run, for the test."""
    with registered_report_tool() as report:
        yield report


def _approval_reply_event(
    event_id: str = "$approval-reply",
    *,
    sender: str = "@user:localhost",
) -> nio.RoomMessageText:
    event = nio.Event.parse_event(
        {
            "type": "m.room.message",
            "event_id": event_id,
            "sender": sender,
            "origin_server_ts": 1,
            "content": {
                "msgtype": "m.text",
                "body": "Deny it.",
                "m.relates_to": {
                    "rel_type": "m.thread",
                    "event_id": "$thread",
                    "is_falling_back": False,
                    "m.in_reply_to": {"event_id": "$approval"},
                },
            },
        },
    )
    assert isinstance(event, nio.RoomMessageText)
    return event


def _approval_action_event(event_id: str, *, status: str) -> nio.UnknownEvent:
    event = nio.UnknownEvent.from_dict(
        {
            "type": "io.mindroom.tool_approval_response",
            "sender": "@user:localhost",
            "event_id": event_id,
            "origin_server_ts": 1,
            "content": {
                "status": status,
                "m.relates_to": {"m.in_reply_to": {"event_id": "$approval"}},
            },
        },
    )
    assert isinstance(event, nio.UnknownEvent)
    return event


def _reaction_event(
    key: str,
    event_id: str,
    *,
    sender: str = "@user:localhost",
    timestamp: int = 1,
    target: str | None = None,
) -> nio.ReactionEvent:
    event = nio.Event.parse_event(
        {
            "type": "m.reaction",
            "event_id": event_id,
            "sender": sender,
            "origin_server_ts": timestamp,
            "content": {
                "m.relates_to": {
                    "rel_type": "m.annotation",
                    "event_id": target or ("$approval" if key in ("✅", "✅\ufe0f") else "$response"),
                    "key": key,
                },
            },
        },
    )
    assert isinstance(event, nio.ReactionEvent)
    return event


def _message_event(event_id: str) -> nio.RoomMessageText:
    event = nio.Event.parse_event(
        {
            "type": "m.room.message",
            "event_id": event_id,
            "sender": "@user:localhost",
            "origin_server_ts": 2,
            "content": {"msgtype": "m.text", "body": "Another thread"},
        },
    )
    assert isinstance(event, nio.RoomMessageText)
    return event


async def _send_scheduled_approval_card(
    manager: ApprovalManager,
    cards: ApprovalDeliveryView,
    binding: ScheduledCallBinding,
    sender_principal_id: str,
    *,
    legacy: bool,
) -> str:
    """Request a new card or send a legacy card frozen before the upgrade."""
    if not legacy:
        assert await manager.request_scheduled_call_approval(
            binding,
            approver_user_id=binding.requester_id,
            scheduled_for_text="in one minute",
            any_arguments_offered=False,
        )
        return "m.room.message"

    assert await cards.approvals.reserve_scheduled_call_approval(
        binding=binding,
        card=ApprovalCardReservation(
            delivery_id=f"scheduled-approval:{binding.task_id}",
            tool_call_id=binding.task_id,
            event_type=TOOL_APPROVAL_CONTENT_KEY,
            payload={
                "body": "Approval required",
                "tool_name": binding.tool_name,
                "status": "pending",
                "scheduled_task_id": binding.task_id,
                "approval_target": "scheduled_call",
            },
            approver_user_id=binding.requester_id,
            approvable=True,
            sender_principal_id=sender_principal_id,
        ),
        any_arguments_offered=False,
    )
    assert (await manager.recover_cards_on_startup()).complete
    return TOOL_APPROVAL_CONTENT_KEY


def _claimed_test_selection(
    bot: AgentBot,
    *,
    room_id: str = "!test:localhost",
) -> tuple[InteractiveSelection, MessageTarget]:
    """Create one interactive selection and its canonical target."""
    selection = InteractiveSelection(
        question_event_id="$question",
        question_text="Choose one",
        selection_key="👍",
        selected_label="Selected",
        selected_value="Selected",
        thread_id="$thread-a",
    )
    target = bot._conversation_resolver.build_message_target(
        room_id=room_id,
        thread_id=selection.thread_id,
        reply_to_event_id=selection.question_event_id,
    )
    return selection, target


async def _start_selection_response(
    bot: AgentBot,
    response: Callable[[], Awaitable[object]],
    *,
    target: MessageTarget,
) -> None:
    """Start one claimed selection whose response runs ``response`` instead of executing the selection."""
    selections = bot._interactive_selections

    async def handle(*_args: object, **_kwargs: object) -> object:
        return await response()

    selections._handle_interactive_selection = handle  # type: ignore[method-assign]
    selection, _target = _claimed_test_selection(bot, room_id=target.room_id)
    await selections._start_interactive_selection(
        nio.MatrixRoom(target.room_id, bot.matrix_id.full_id),
        InteractiveSelectionDispatch(
            selection=selection,
            response_target=target,
            answer_source_kind=INTERACTIVE_SELECTION_SOURCE_KIND,
        ),
        facts=make_ingress_facts(
            "@user:localhost",
            source_kind=INTERACTIVE_SELECTION_SOURCE_KIND,
            requester_user_id="@user:localhost",
        ),
        source_event_id="$reaction",
    )


def _mock_interactive_claim(
    bot: AgentBot,
    selection: InteractiveSelection | None,
) -> AbstractContextManager[AsyncMock]:
    """Replace one bot's journal-owned interactive claim boundary."""
    return patch.object(
        unwrap_extracted_collaborator(bot._journal_dispatcher),
        "claim_interactive_reaction",
        new=AsyncMock(return_value=selection),
    )


def _install_reaction_recorder(bot: AgentBot) -> list[str]:
    """Install a real reaction hook and return its observed event IDs."""
    seen: list[str] = []

    @hook(EVENT_REACTION_RECEIVED)
    async def record_reaction(ctx: ReactionReceivedContext) -> None:
        seen.append(ctx.event_id)

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
        [_hook_plugin("hooked", [record_reaction])],
    )
    return seen


def _install_text_dispatch_mock(
    monkeypatch: pytest.MonkeyPatch,
    bot: AgentBot,
) -> AsyncMock:
    """Replace text handling past the approval reply, through an auto-restored seam."""
    handle_text_event = AsyncMock(return_value=TurnDispatchOutcome.DEFERRED)
    monkeypatch.setattr(
        bot._turn_ingress,
        "_handle_message_inner",
        handle_text_event,
    )
    return handle_text_event


def _direct_response_request(target: MessageTarget, prompt: str, source_event_id: str) -> ResponseRequest:
    return ResponseRequest(
        sources=ResponseSources(
            pending_event_ids=(source_event_id,),
            logical_source_event_ids=(source_event_id,),
        ),
        prompt=prompt,
        thread_history=[],
        user_id="@user:localhost",
        response_envelope=request_envelope(
            target=target,
            reply_to_event_id=source_event_id,
            prompt=prompt,
        ),
    )


@contextmanager
def _observed_admission_wait(bot: AgentBot) -> Iterator[asyncio.Event]:
    """Yield an event set once one of the bot's decisions waits for the runtime to reopen response admission."""
    runtime = bot._runtime_view
    wait_for_admission_or_shutdown = runtime.wait_for_admission_or_shutdown
    started = asyncio.Event()

    async def observed_wait() -> bool:
        started.set()
        return await wait_for_admission_or_shutdown()

    with patch.object(runtime, "wait_for_admission_or_shutdown", observed_wait):
        yield started


class TestAgentBot(AgentBotTestBase):
    """How one AgentBot handles reactions, interactive selections, and tool approvals."""

    @pytest.mark.asyncio
    async def test_recover_approval_final_owns_recovery_client_lifetime(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """The bot that mutates a recovery-only client must own its full lifetime, and its principal's replies."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))

        async def recover_as_owner(_approval_id: str) -> bool:
            # It is its own bot instance for the replies it finishes, before it writes any of them.
            assert await bot._reply_runtime.store.replies.active_generation() == bot._reply_runtime.generation
            return True

        with (
            patch.object(bot, "_open_approval_recovery_client", new=AsyncMock()) as open_client,
            patch.object(
                bot._approval_runner,
                "recover_approval_final",
                new=AsyncMock(side_effect=recover_as_owner),
            ) as recover,
            patch.object(bot, "_close_approval_recovery_client", new=AsyncMock()) as close_client,
        ):
            assert await bot.recover_approval_final("approval-1")

        open_client.assert_awaited_once_with()
        recover.assert_awaited_once_with("approval-1")
        close_client.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_recovery_client_waits_for_post_effects_before_close(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Original-principal recovery must not close Matrix under queued post-effects."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        order: list[str] = []
        client = MagicMock()
        client.close = AsyncMock(side_effect=lambda: order.append("close"))
        bot.client = client

        async def wait_for_effects(*_args: object, **_kwargs: object) -> bool:
            order.append("effects")
            return True

        with patch("mindroom.bot.wait_for_background_tasks", side_effect=wait_for_effects) as wait:
            await bot._close_approval_recovery_client()

        assert order == ["effects", "close"]
        wait.assert_awaited_once_with(timeout=5.0, owner=bot._runtime_view)
        assert bot.client is None

    @pytest.mark.asyncio
    async def test_reaction_hooks_run_after_built_in_handlers_decline(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """reaction:received hooks should run only after built-in handlers decline the event."""
        seen: list[tuple[str, str, str | None]] = []

        @hook(EVENT_REACTION_RECEIVED)
        async def record_reaction(ctx: ReactionReceivedContext) -> None:
            seen.append((ctx.reaction_key, ctx.target_event_id, ctx.thread_id))

        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = MagicMock()
        bot.client.room_get_event = AsyncMock(
            side_effect=[
                nio.RoomGetEventResponse.from_dict(
                    {
                        "content": {
                            "body": "Reply in thread",
                            "msgtype": "m.text",
                            "m.relates_to": {"rel_type": "m.thread", "event_id": "$thread-root"},
                        },
                        "event_id": "$question",
                        "sender": "@user:localhost",
                        "origin_server_ts": 1,
                        "room_id": "!test:localhost",
                        "type": "m.room.message",
                    },
                ),
                nio.RoomGetEventResponse.from_dict(
                    {
                        "content": {"body": "Thread root", "msgtype": "m.text"},
                        "event_id": "$thread-root",
                        "sender": "@user:localhost",
                        "origin_server_ts": 1,
                        "room_id": "!test:localhost",
                        "type": "m.room.message",
                    },
                ),
            ],
        )
        bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
            [_hook_plugin("hooked", [record_reaction])],
        )
        room = MagicMock()
        room.room_id = "!test:localhost"
        room.canonical_alias = None
        event = self._make_handler_event("reaction", sender="@user:localhost", event_id="$reaction")
        event.source = {
            "content": {
                "m.relates_to": {
                    "rel_type": "m.annotation",
                    "event_id": "$question",
                    "key": "👍",
                },
            },
        }

        with _mock_interactive_claim(bot, None):
            await _dispatch_reaction(bot, room, event)

        assert seen == [("👍", "$question", "$thread-root")]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("enforce_turn_authorization")
    async def test_reaction_hook_waits_for_reload_and_rechecks_reply_authorization(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A generic hook must not run after a reply-policy reload revokes its sender."""
        sender_id = "@user:localhost"
        config = self._config_for_storage(tmp_path)
        config.agents[mock_agent_user.agent_name].access = ResponderAccessConfig(users=[sender_id])
        denied_config = config.model_copy(deep=True)
        denied_config.agents[mock_agent_user.agent_name].access = ResponderAccessConfig(users=[])
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock(user_id=mock_agent_user.user_id)
        seen = _install_reaction_recorder(bot)
        room = MagicMock(room_id="!test:localhost", canonical_alias=None)
        event = _reaction_event("👍", "$reaction-during-reload", sender=sender_id)
        gate = bot._runtime_view.response_admission_gate
        assert gate.close_if_idle()
        ingress = bot._reaction_dispatcher.deps.ingress
        settled_inside_fence: list[tuple[tuple[str, ...], int]] = []

        async def settle(event_ids: tuple[str, ...]) -> None:
            settled_inside_fence.append((event_ids, gate.in_flight_response_count))
            await ingress.deps.settle_ignored_sources(event_ids)

        replace_reaction_dispatcher_deps(
            bot,
            ingress=IngressValidator(replace(ingress.deps, settle_ignored_sources=settle)),
        )
        with _mock_interactive_claim(bot, None), _observed_admission_wait(bot) as gate_wait_started:
            reaction_task = asyncio.create_task(_dispatch_reaction(bot, room, event))
            await asyncio.wait_for(gate_wait_started.wait(), timeout=1)
            bot.orchestrator.config = denied_config
            try:
                assert not reaction_task.done()
                assert seen == []
            finally:
                gate.reopen()
                await reaction_task

        assert seen == []
        assert settled_inside_fence == [((event.event_id,), 1)]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("enforce_turn_authorization")
    async def test_fresh_reaction_hook_holds_admission_through_effect(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A reload cannot overtake a claimed fresh reaction hook."""
        sender_id = "@user:localhost"
        config = self._config_for_storage(tmp_path)
        config.agents[mock_agent_user.agent_name].access = ResponderAccessConfig(users=[sender_id])
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock(user_id=mock_agent_user.user_id)
        hook_started = asyncio.Event()
        release_hook = asyncio.Event()

        @hook(EVENT_REACTION_RECEIVED)
        async def hold_reaction(_ctx: ReactionReceivedContext) -> None:
            hook_started.set()
            await release_hook.wait()

        bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
            [_hook_plugin("hooked", [hold_reaction])],
        )
        room = MagicMock(room_id="!test:localhost", canonical_alias=None)
        event = _reaction_event("👍", "$admitted-reaction-hook", sender=sender_id)
        gate = bot._runtime_view.response_admission_gate

        with _mock_interactive_claim(bot, None):
            reaction_task = asyncio.create_task(_dispatch_reaction(bot, room, event))
            await asyncio.wait_for(hook_started.wait(), timeout=1)
            try:
                assert not gate.close_if_idle()
            finally:
                release_hook.set()
                await reaction_task

        assert gate.in_flight_response_count == 0

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("enforce_turn_authorization")
    async def test_fresh_reaction_denial_waits_for_replacement_policy(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A transient old-policy denial must not terminally discard a fresh reaction."""
        sender_id = "@user:localhost"
        config = self._config_for_storage(tmp_path)
        config.agents[mock_agent_user.agent_name].access = ResponderAccessConfig(users=[])
        allowed_config = config.model_copy(deep=True)
        allowed_config.agents[mock_agent_user.agent_name].access = ResponderAccessConfig(users=[sender_id])
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock(user_id=mock_agent_user.user_id)
        seen = _install_reaction_recorder(bot)
        room = MagicMock(room_id="!test:localhost", canonical_alias=None)
        event = _reaction_event("👍", "$reaction-before-reload", sender=sender_id)
        gate = bot._runtime_view.response_admission_gate
        assert gate.close_if_idle()

        with _mock_interactive_claim(bot, None), _observed_admission_wait(bot) as gate_wait_started:
            reaction_task = asyncio.create_task(_dispatch_reaction(bot, room, event))
            try:
                await asyncio.wait_for(gate_wait_started.wait(), timeout=1)
                assert not reaction_task.done()
                bot.orchestrator.config = allowed_config
            finally:
                gate.reopen()
                await reaction_task

        assert seen == [event.event_id]

    @pytest.mark.asyncio
    async def test_reaction_hooks_do_not_run_when_interactive_handler_claims_event(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """reaction:received hooks should not run when a built-in handler already consumes the reaction."""
        seen: list[str] = []

        @hook(EVENT_REACTION_RECEIVED)
        async def record_reaction(ctx: ReactionReceivedContext) -> None:
            seen.append(ctx.reaction_key)

        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = MagicMock()
        bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
            [_hook_plugin("hooked", [record_reaction])],
        )
        room = MagicMock()
        room.room_id = "!test:localhost"
        room.canonical_alias = None
        event = self._make_handler_event("reaction", sender="@user:localhost", event_id="$reaction")
        replace_interactive_selection_handlers(bot, handle=AsyncMock(return_value=False))
        selection = InteractiveSelection(
            question_event_id="$question",
            question_text="Choose one",
            selection_key="1",
            selected_label="Selected",
            selected_value="Selected",
            thread_id=None,
        )

        with _mock_interactive_claim(bot, selection):
            await _dispatch_reaction(bot, room, event)

        await bot._coalescing_gate.drain_all()
        await bot._response_runner.inbox.drain_inbox_responses()
        assert seen == []
        assert event.event_id not in bot._journal_dispatcher._deferred_reaction_ids
        assert event.event_id not in bot._journal_dispatcher._worker._deferred

    @pytest.mark.asyncio
    async def test_recovered_interactive_reaction_keeps_its_durable_consumer(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """An interactive consumer claim must not replay through generic reaction hooks."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = MagicMock()
        seen = _install_reaction_recorder(bot)
        room = MagicMock(room_id="!test:localhost")
        event = self._make_handler_event("reaction", sender="@user:localhost", event_id="$reaction")
        event.key = "✅"

        with (
            patch.object(
                unwrap_extracted_collaborator(bot._journal_dispatcher),
                "semantic_consumer",
                new=MagicMock(return_value=SemanticConsumer.INTERACTIVE_REACTION),
            ),
            _mock_interactive_claim(bot, None) as interactive_handler,
        ):
            await _dispatch_reaction(bot, room, event)

        assert seen == []
        interactive_handler.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_recovered_config_reaction_keeps_its_visible_consumer(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A config consumer claim must not replay through generic reaction hooks."""
        config = self._config_for_storage(tmp_path)
        router_user = replace(
            mock_agent_user,
            agent_name=ROUTER_AGENT_NAME,
            user_id="@mindroom_router:localhost",
            display_name="MindRoom",
        )
        bot = make_test_agent_bot(router_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = MagicMock()
        seen = _install_reaction_recorder(bot)
        room = MagicMock(room_id="!test:localhost")
        event = _reaction_event("✅", "$reaction")

        with (
            patch.object(
                unwrap_extracted_collaborator(bot._journal_dispatcher),
                "semantic_consumer",
                new=MagicMock(return_value=SemanticConsumer.CONFIG_CONFIRMATION),
            ),
            patch(
                "mindroom.reaction_dispatch.config_confirmation.resolve_reaction_pending_change",
                new=AsyncMock(return_value=None),
            ) as resolve_pending,
        ):
            await _dispatch_reaction(bot, room, event)

        assert seen == []
        resolve_pending.assert_awaited_once_with(bot.client, bot.runtime_paths, event, room.room_id)

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("enforce_turn_authorization")
    async def test_fresh_config_confirmation_waits_for_reload_and_rechecks_authorization(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """An uncommitted config decision must not apply after room access is revoked."""
        sender_id = "@user:localhost"
        config = self._config_for_storage(tmp_path)
        config.router.access = ResponderAccessConfig(users=[sender_id])
        router_user = replace(
            mock_agent_user,
            agent_name=ROUTER_AGENT_NAME,
            user_id="@mindroom_router:localhost",
            display_name="MindRoom",
        )
        bot = make_test_agent_bot(router_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock()
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        event = _reaction_event("✅", "$fresh-config")
        pending_change = MagicMock(decision_event_id=None)
        resolution_started = asyncio.Event()
        release_resolution = asyncio.Event()

        async def delayed_resolution(*_args: object, **_kwargs: object) -> object:
            resolution_started.set()
            await release_resolution.wait()
            return pending_change

        replacement = config.model_copy(deep=True)
        replacement.router.access = ResponderAccessConfig(users=[])
        handler = AsyncMock()
        gate = bot.orchestrator.response_admission_gate
        with (
            patch(
                "mindroom.reaction_dispatch.config_confirmation.resolve_reaction_pending_change",
                side_effect=delayed_resolution,
            ),
            patch(
                "mindroom.reaction_dispatch.config_confirmation.handle_confirmation_reaction",
                new=handler,
            ),
        ):
            reaction = asyncio.create_task(_dispatch_reaction(bot, room, event))
            try:
                await asyncio.wait_for(resolution_started.wait(), timeout=1)
                assert gate.close_if_idle()
                bot.orchestrator.config = replacement
                release_resolution.set()
                await asyncio.sleep(0)
                handler.assert_not_awaited()
                gate.reopen()
                await reaction
            finally:
                release_resolution.set()
                gate.reopen()
                if not reaction.done():
                    reaction.cancel()
                await asyncio.gather(reaction, return_exceptions=True)

        handler.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_interactive_reaction_failure_replays_the_same_durable_claim(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A failed detached response leaves its source-owned selection replayable."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
        room = MagicMock(room_id="!test:localhost", canonical_alias=None)
        event = self._make_handler_event("reaction", sender="@user:localhost", event_id="$reaction")
        event.source = {
            "content": {
                "m.relates_to": {
                    "rel_type": "m.annotation",
                    "event_id": "$question",
                    "key": "👍",
                },
            },
        }
        store = bot._journal_store.principal(bot._journal_principal_id)
        admission = await activate_interactive_prompt(
            store,
            question_event_id="$question",
            room_id=room.room_id,
            sender=bot.matrix_id.full_id,
            creator_agent=bot.agent_name,
            question_text="Choose one",
            options={"👍": "approve"},
            option_labels={"👍": "Approve"},
        )
        assert admission is AdmissionResult.ADMITTED

        execute = AsyncMock(side_effect=(OSError("pending write failed"), None))
        with patch.object(bot._interactive_selections, "_execute_admitted_interactive_selection", new=execute):
            await _dispatch_reaction(bot, room, event)
            await bot._coalescing_gate.drain_all()
            await bot._response_runner.inbox.drain_inbox_responses()
            assert event.event_id in await bot._journal_dispatcher.unsettled_event_ids()

            await bot._journal_dispatcher.drain_once()
            await bot._coalescing_gate.drain_all()
            await bot._response_runner.inbox.drain_inbox_responses()
            bot._journal_dispatcher.start()
            try:
                async with asyncio.timeout(5):
                    # Journal settlement has no event signal to await.
                    while event.event_id in await bot._journal_dispatcher.unsettled_event_ids():  # noqa: ASYNC110
                        await asyncio.sleep(0.01)
            finally:
                await bot._journal_dispatcher.stop()

        assert event.event_id not in await bot._journal_dispatcher.unsettled_event_ids()
        assert execute.await_count == 2

    @pytest.mark.asyncio
    async def test_departure_consumes_a_failed_interactive_claim(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A departure retires both the pending source and its stored selection."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
        room = MagicMock(room_id="!test:localhost", canonical_alias=None)
        event = self._make_handler_event("reaction", sender="@user:localhost", event_id="$reaction")
        event.source = {
            "content": {
                "m.relates_to": {
                    "rel_type": "m.annotation",
                    "event_id": "$question",
                    "key": "👍",
                },
            },
        }
        store = bot._journal_store.principal(bot._journal_principal_id)
        admission = await activate_interactive_prompt(
            store,
            question_event_id="$question",
            room_id=room.room_id,
            sender=bot.matrix_id.full_id,
            creator_agent=bot.agent_name,
            question_text="Choose one",
            options={"👍": "approve"},
            option_labels={"👍": "Approve"},
        )
        assert admission is AdmissionResult.ADMITTED

        with patch.object(
            bot._interactive_selections,
            "_execute_admitted_interactive_selection",
            new=AsyncMock(side_effect=OSError("pending write failed")),
        ):
            await _dispatch_reaction(bot, room, event)
            await bot._coalescing_gate.drain_all()
            await bot._response_runner.inbox.drain_inbox_responses()

        await admit_room_membership(bot.journal_principal(), room.room_id, "leave", source=DepartureSource.LOCAL)

        assert event.event_id not in await bot._journal_dispatcher.unsettled_event_ids()
        rows = await bot._journal_store.backend.read(
            lambda transaction: transaction.fetchall(
                "SELECT question_event_id FROM interactive_questions WHERE principal_id = ?",
                (bot._journal_principal_id,),
            ),
        )
        assert rows == ()

    @pytest.mark.asyncio
    async def test_interactive_reaction_selection_reserves_prompt_order(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Reaction selections should occupy receive order while their response runs."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = MagicMock()
        bot.client.user_id = "@mindroom_test:localhost"
        room = MagicMock()
        room.room_id = "!test:localhost"
        room.canonical_alias = None
        event = self._make_handler_event("reaction", sender="@user:localhost", event_id="$reaction")
        selection = InteractiveSelection(
            question_event_id="$question",
            question_text="Choose one",
            selection_key="1",
            selected_label="Selected",
            selected_value="Selected",
            thread_id="$thread-root",
        )
        selection_started = asyncio.Event()

        async def handle_selection(*_args: object, **_kwargs: object) -> bool:
            selection_started.set()
            assert bot._coalescing_gate.lanes.unsettled_slots()
            return False

        replace_interactive_selection_handlers(bot, handle=handle_selection)
        with _mock_interactive_claim(bot, selection):
            await _dispatch_reaction(bot, room, event)

        await asyncio.wait_for(selection_started.wait(), timeout=0.5)
        await asyncio.wait_for(bot._coalescing_gate.drain_all(), timeout=1.0)
        assert bot._coalescing_gate.lanes.all_settled()

    @pytest.mark.asyncio
    async def test_interactive_reaction_enqueues_barrier_before_releasing_prompt_lane(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Selection handoff must enter its FIFO barrier before releasing ingress order."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
        room = MagicMock(room_id="!test:localhost", canonical_alias=None)
        event = self._make_handler_event("reaction", sender="@user:localhost", event_id="$reaction")
        selection = InteractiveSelection(
            question_event_id="$question",
            question_text="Choose one",
            selection_key="👍",
            selected_label="Selected",
            selected_value="Selected",
            thread_id="$thread-a",
        )
        startup_observed = asyncio.Event()
        release_startup = asyncio.Event()
        ticket = MagicMock()
        close_count_during_startup = -1

        async def blocked_enqueue(*_args: object, **_kwargs: object) -> None:
            nonlocal close_count_during_startup
            close_count_during_startup = ticket.close.call_count
            startup_observed.set()
            await release_startup.wait()

        replace_reaction_dispatcher_deps(
            bot,
            reserve_prompt_ingress_order=MagicMock(return_value=ticket),
            enqueue_interactive_selection=blocked_enqueue,
        )
        with _mock_interactive_claim(bot, selection):
            dispatch = asyncio.create_task(_dispatch_reaction(bot, room, event))
            await startup_observed.wait()
            assert close_count_during_startup == 0
            release_startup.set()
            await dispatch

        ticket.close.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_interactive_reaction_waits_for_earlier_same_thread_ingress(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A reaction response must not overtake an earlier queued thread message."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        selection = InteractiveSelection(
            question_event_id="$question",
            question_text="Choose one",
            selection_key="👍",
            selected_label="Selected",
            selected_value="Selected",
            thread_id="$thread-a",
        )
        reaction = _reaction_event("👍", "$reaction")
        message_dispatch_started = asyncio.Event()
        release_message_dispatch = asyncio.Event()
        execution_order: list[str] = []
        original_dispatch = bot._coalescing_gate._dispatch_turn

        async def dispatch_turn(turn: PreparedTurn) -> None:
            if turn.event.event_id == "$earlier":
                message_dispatch_started.set()
                await release_message_dispatch.wait()
                execution_order.append("message")
                return
            await original_dispatch(turn)

        async def start_selection(*_args: object, **_kwargs: object) -> None:
            execution_order.append("reaction")

        monkeypatch.setattr(bot._coalescing_gate, "_dispatch_turn", dispatch_turn)
        replace_interactive_selection_handlers(bot, start=start_selection)
        earlier_owner = bot._turn_ingress.reserve_prompt_ingress_order(room, "@user:localhost")
        earlier_event = PreparedIngress(
            sender="@user:localhost",
            event_id="$earlier",
            body="Earlier message",
            source={"content": {"msgtype": "m.text", "body": "Earlier message"}},
        )
        earlier_owner.admit(
            requester_coalescing_key(room.room_id, "$thread-a", "@user:localhost"),
            PendingEvent(event=earlier_event, room=room, facts=make_ingress_facts("@user:localhost")),
        )

        try:
            await asyncio.wait_for(message_dispatch_started.wait(), timeout=1.0)
            with _mock_interactive_claim(bot, selection):
                await _dispatch_reaction(bot, room, reaction)
            release_message_dispatch.set()
            await asyncio.wait_for(bot._coalescing_gate.drain_all(), timeout=1.0)
            assert execution_order == ["message", "reaction"]
        finally:
            release_message_dispatch.set()
            await bot._coalescing_gate.drain_all()

    @pytest.mark.asyncio
    async def test_interactive_reaction_response_does_not_hold_room_journal_lane(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A parked selection response must not delay a different root thread."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        reaction = _reaction_event("👍", "$interactive-reaction")
        message = _message_event("$other-thread-root")
        selection = InteractiveSelection(
            question_event_id="$question",
            question_text="Choose one",
            selection_key="👍",
            selected_label="Selected",
            selected_value="Selected",
            thread_id="$thread-a",
        )
        selection_started = asyncio.Event()
        release_selection = asyncio.Event()
        message_started = asyncio.Event()

        async def blocked_selection(*_args: object, **_kwargs: object) -> bool:
            selection_started.set()
            await release_selection.wait()
            return False

        async def handle_other_thread(*_args: object, **_kwargs: object) -> TurnDispatchOutcome:
            message_started.set()
            return TurnDispatchOutcome.INTENTIONALLY_IGNORED

        replace_interactive_selection_handlers(bot, handle=blocked_selection)
        monkeypatch.setattr(
            bot._turn_ingress,
            "handle_text_event",
            handle_other_thread,
        )
        bot._journal_dispatcher.release_turn_replay()
        bot._journal_dispatcher.start()
        try:
            with _mock_interactive_claim(bot, selection):
                await admit_dispatch_event(
                    bot._journal_dispatcher,
                    room,
                    reaction,
                    EventKind.REACTION,
                    EventClass.ACTIONABLE,
                )
                await asyncio.wait_for(selection_started.wait(), timeout=1.0)
                await admit_dispatch_event(
                    bot._journal_dispatcher,
                    room,
                    message,
                    EventKind.MESSAGE,
                    EventClass.ACTIONABLE,
                )

                await asyncio.wait_for(message_started.wait(), timeout=1.0)
                assert bot._journal_dispatcher.callbacks.source_has_live_owner(reaction.event_id)
                assert reaction.event_id in await bot._journal_dispatcher.unsettled_event_ids()
        finally:
            release_selection.set()
            await bot._response_runner.inbox.drain_inbox_responses()
            await bot._journal_dispatcher.stop()

    @pytest.mark.asyncio
    async def test_interactive_preparation_waits_for_older_same_thread_response(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Selection pre-generation work must wait behind its reserved lifecycle lock."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        reaction = _reaction_event("👍", "$interactive-reaction")
        selection = InteractiveSelection(
            question_event_id="$question",
            question_text="Choose one",
            selection_key="👍",
            selected_label="Selected",
            selected_value="Selected",
            thread_id="$thread-a",
        )
        older_target = MessageTarget.resolve(room.room_id, selection.thread_id, "$older")
        older_entered = asyncio.Event()
        release_older = asyncio.Event()
        preparation_started = asyncio.Event()

        async def generate_locked(
            _self: ResponseRunner,
            _request: ResponseRequest,
            *,
            team: object,
            participation: object,
        ) -> SourceFate:
            del team, participation
            older_entered.set()
            await release_older.wait()
            return Owned()

        async def handle_selection(*_args: object, **_kwargs: object) -> bool:
            preparation_started.set()
            return False

        replace_interactive_selection_handlers(bot, handle=handle_selection)
        older: asyncio.Task[SourceFate] | None = None
        try:
            with (
                patch.object(ResponseRunner, "_run_locked_turn", new=generate_locked),
                _mock_interactive_claim(bot, selection),
            ):
                older = asyncio.create_task(
                    bot._response_runner.generate_response(
                        _direct_response_request(older_target, "older", "$older"),
                    ),
                )
                await older_entered.wait()
                await _dispatch_reaction(bot, room, reaction)

                assert not preparation_started.is_set()
                assert bot._journal_dispatcher.callbacks.source_has_live_owner(reaction.event_id)

                release_older.set()
                assert await older == Owned()
                await preparation_started.wait()
                await bot._response_runner.inbox.drain_inbox_responses()
        finally:
            release_older.set()
            if older is not None:
                await asyncio.gather(older, return_exceptions=True)
            await bot._response_runner.inbox.drain_inbox_responses()

    @pytest.mark.asyncio
    async def test_cancelled_interactive_preparation_releases_same_thread_reservation(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Cancelling detached preparation must release its early lifecycle reservation."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        preparation_started = asyncio.Event()

        async def prepare_forever() -> None:
            preparation_started.set()
            await asyncio.Event().wait()

        target = bot._conversation_resolver.build_message_target(
            room_id="!test:localhost",
            thread_id="$thread-a",
            reply_to_event_id="$question",
        )
        await _start_selection_response(bot, prepare_forever, target=target)
        await asyncio.wait_for(preparation_started.wait(), timeout=1.0)
        assert bot._response_runner.lifecycle_coordinator.has_active_response_for_target(target)

        # This checks reservation release, not millisecond shutdown latency.
        # Allow cancellation to finish.
        assert await bot._response_runner.inbox.drain_inbox_responses(cancel_after_seconds=1.0) is False
        assert not bot._response_runner.lifecycle_coordinator.has_active_response_for_target(target)

    @pytest.mark.asyncio
    async def test_orderly_shutdown_leaves_an_interrupted_selection_pending(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Orderly shutdown ends an active selection response and leaves its source for the next process."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        preparation_started = asyncio.Event()

        async def prepare_forever() -> None:
            preparation_started.set()
            await asyncio.Event().wait()

        target = bot._conversation_resolver.build_message_target(
            room_id="!test:localhost",
            thread_id="$thread-a",
            reply_to_event_id="$question",
        )
        journal = bot.journal_principal()
        await journal.admit(
            InboundEvent(
                event_id="$reaction",
                room_id=target.room_id,
                thread_id=target.resolved_thread_id,
                kind=EventKind.REACTION,
                event_class=EventClass.ACTIONABLE,
                sender="@user:localhost",
                origin_server_ts=1_000,
                source={"event_id": "$reaction", "content": {}},
            ),
        )
        await _start_selection_response(bot, prepare_forever, target=target)
        await asyncio.wait_for(preparation_started.wait(), timeout=1.0)

        bot._response_runner.inbox.begin_process_shutdown()
        await bot._response_runner.inbox.finish_process_shutdown(timeout_seconds=1.0)
        assert not bot._response_runner.lifecycle_coordinator.has_active_response_for_target(target)
        assert await journal.is_pending("$reaction")

    @pytest.mark.asyncio
    async def test_interactive_postresponse_settlement_failure_does_not_run_prestart_cleanup(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Journal cleanup after a completed response must not restore its selection."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        settlement_error = OSError("simulated journal settlement failure")
        settle_dispatch_sources = AsyncMock(side_effect=settlement_error)
        retry_dispatch_sources = MagicMock()
        replace_turn_deps(
            bot,
            settle_dispatch_sources=settle_dispatch_sources,
            retry_dispatch_sources=retry_dispatch_sources,
        )
        response_completed = asyncio.Event()

        async def response() -> None:
            response_completed.set()

        target = bot._conversation_resolver.build_message_target(
            room_id="!test:localhost",
            thread_id="$thread-a",
            reply_to_event_id="$question",
        )
        with patch.object(bot._journal_dispatcher, "retry_turn_sources") as retry_turn_sources:
            await _start_selection_response(bot, response, target=target)
            await bot._response_runner.inbox.drain_inbox_responses()

        assert response_completed.is_set()
        settle_dispatch_sources.assert_awaited_once_with(("$reaction",))
        retry_dispatch_sources.assert_not_called()
        # The inbox's finish hands the exact journal source back for retry.
        retry_turn_sources.assert_called_once_with(target.room_id, ("$reaction",))

    @pytest.mark.asyncio
    async def test_interactive_approval_handoff_skips_fallback_source_settlement(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A suspended reaction response leaves its source to the approval continuation."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        settle_dispatch_sources = AsyncMock()
        replace_turn_deps(
            bot,
            settle_dispatch_sources=settle_dispatch_sources,
        )

        async def hand_off_response() -> bool:
            return True

        target = bot._conversation_resolver.build_message_target(
            room_id="!test:localhost",
            thread_id="$thread-a",
            reply_to_event_id="$question",
        )
        await _start_selection_response(bot, hand_off_response, target=target)
        await bot._response_runner.inbox.drain_inbox_responses()

        settle_dispatch_sources.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_terminal_interactive_selection_preserves_task_cancellation(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Durable selection cleanup must not turn cancellation into success."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        source_is_terminal = AsyncMock(return_value=True)
        replace_turn_deps(
            bot,
            dispatch_source_is_terminal=source_is_terminal,
        )
        selection, target = _claimed_test_selection(bot)
        room = nio.MatrixRoom(target.room_id, bot.matrix_id.full_id)

        with (
            patch.object(
                bot._interactive_selections,
                "_execute_admitted_interactive_selection",
                new=AsyncMock(side_effect=asyncio.CancelledError("restart")),
            ),
            pytest.raises(asyncio.CancelledError, match="restart"),
        ):
            await bot._interactive_selections._handle_interactive_selection(
                room,
                selection=selection,
                facts=make_ingress_facts(
                    "@user:localhost",
                    source_kind=INTERACTIVE_SELECTION_SOURCE_KIND,
                    requester_user_id="@user:localhost",
                ),
                source_event_id="$reaction",
                response_target=target,
            )

        source_is_terminal.assert_awaited_once_with("$reaction")

    @pytest.mark.asyncio
    async def test_terminal_interactive_selection_survives_repeated_cancellation(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Terminal reconciliation finishes before a second cancellation propagates."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        execution_started = asyncio.Event()
        terminal_probe_started = asyncio.Event()
        release_terminal_probe = asyncio.Event()

        async def execute_selection(*_args: object, **_kwargs: object) -> None:
            execution_started.set()
            await asyncio.Event().wait()

        async def source_is_terminal(_source_event_id: str) -> bool:
            terminal_probe_started.set()
            await release_terminal_probe.wait()
            return True

        replace_turn_deps(bot, dispatch_source_is_terminal=source_is_terminal)
        selection, target = _claimed_test_selection(bot)
        room = nio.MatrixRoom(target.room_id, bot.matrix_id.full_id)

        with patch.object(
            bot._interactive_selections,
            "_execute_admitted_interactive_selection",
            new=execute_selection,
        ):
            response = asyncio.create_task(
                bot._interactive_selections._handle_interactive_selection(
                    room,
                    selection=selection,
                    facts=make_ingress_facts(
                        "@user:localhost",
                        source_kind=INTERACTIVE_SELECTION_SOURCE_KIND,
                        requester_user_id="@user:localhost",
                    ),
                    source_event_id="$reaction",
                    response_target=target,
                ),
            )
            await execution_started.wait()
            response.cancel("first restart cancellation")
            await terminal_probe_started.wait()
            response.cancel("second restart cancellation")
            await asyncio.sleep(0)
            assert not response.done()

            release_terminal_probe.set()
            with pytest.raises(asyncio.CancelledError):
                await response

    @pytest.mark.asyncio
    async def test_restart_stop_waits_for_live_interactive_claim_owner(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A replacement cannot start while the prior generation still owns a source."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        response_started = asyncio.Event()
        cleanup_started = asyncio.Event()
        finish_cleanup = asyncio.Event()
        ordinary_response_started = asyncio.Event()

        async def response_owner() -> None:
            response_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cleanup_started.set()
                await finish_cleanup.wait()

        async def ordinary_response() -> None:
            ordinary_response_started.set()
            await asyncio.Event().wait()

        response_task = bot._response_runner.inbox.track_inbox_response(
            response_owner(),
            name="test_interactive_claim_owner",
            source_event_ids=("$reaction",),
            room_id="!room:example.org",
        )
        ordinary_response_task = bot._response_runner.inbox.track_inbox_response(
            ordinary_response(),
            name="test_ordinary_response",
            room_id="!room:example.org",
        )
        await response_started.wait()
        await ordinary_response_started.wait()
        response_task.cancel()
        await cleanup_started.wait()
        dispatcher_stop = AsyncMock()

        try:
            with (
                patch.object(bot, "prepare_for_sync_shutdown", new=AsyncMock()),
                patch.object(bot._journal_dispatcher, "stop", new=dispatcher_stop),
            ):
                stop_task = asyncio.create_task(bot.stop(shutdown_intent=SYNC_RESTART_SHUTDOWN))
                await asyncio.sleep(0)

                assert not stop_task.done()
                dispatcher_stop.assert_awaited_once_with(shutdown_intent=SYNC_RESTART_SHUTDOWN)

                finish_cleanup.set()
                await asyncio.wait_for(stop_task, timeout=1.0)

            assert response_task.done()
            assert not ordinary_response_task.done()
        finally:
            finish_cleanup.set()
            ordinary_response_task.cancel()
            await asyncio.gather(response_task, ordinary_response_task, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_approval_resume_handoff_releases_lane_and_tracks_every_source(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A resumed run belongs to the response runtime, not the room journal lane."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        store = bot.journal_principal()
        for ordinal, event_id in enumerate(("$source", "$coalesced"), start=1):
            await store.admit(
                InboundEvent(
                    event_id=event_id,
                    room_id="!test:localhost",
                    thread_id="$thread",
                    kind=EventKind.MESSAGE,
                    event_class=EventClass.ACTIONABLE,
                    sender="@user:localhost",
                    origin_server_ts=ordinal,
                    source={"event_id": event_id, "content": {"body": "run it"}},
                ),
                ProjectedEvent(
                    event_id=event_id,
                    room_id="!test:localhost",
                    thread_id="$thread",
                    sender="@user:localhost",
                    origin_server_ts=ordinal,
                    content={"body": "run it"},
                    redacts_event_id=None,
                ),
            )
        continuation = approval_continuation(
            approval_id="approval-handoff",
            entity_name=bot.agent_name,
            room_id="!test:localhost",
            sources=ResponseSources(("$source", "$coalesced"), ("$source", "$coalesced")),
        )
        assert await paused_for_approval(store, continuation) == continuation
        resume_started = asyncio.Event()
        release_resume = asyncio.Event()

        async def resume(_source_event_id: str) -> None:
            resume_started.set()
            await release_resume.wait()

        with patch.object(unwrap_extracted_collaborator(bot._response_runner), "_resume_approval_source", new=resume):
            handoff = asyncio.create_task(
                bot._journal_dispatcher.callbacks.on_approval_continuation("$source"),
            )
            try:
                await resume_started.wait()
                await asyncio.sleep(0)

                assert handoff.done()
                assert await handoff is False
                assert bot._response_runner.inbox.has_live_inbox_response("$source")
                assert bot._response_runner.inbox.has_live_inbox_response("$coalesced")
                deferred = await store.load_event("$source")
                assert deferred is not None
                bot._journal_dispatcher._worker._defer(deferred)
                assert bot._journal_dispatcher._deferral_is_live(deferred)
                assert await bot._journal_dispatcher._worker.drain_once() == 0
                assert bot._journal_dispatcher._worker._deferred[deferred.event_id] == deferred
            finally:
                release_resume.set()
                await asyncio.gather(handoff, return_exceptions=True)
                await bot._response_runner.inbox.wait_for_source_owned_inbox_responses()
                assert "$source" not in bot._journal_dispatcher._worker._deferred

    @pytest.mark.parametrize(
        ("requires_human", "thread_workers", "disable_thread_workers"),
        [(False, False, False), (True, True, False), (True, True, True)],
        ids=["automatic", "thread-worker-kept", "thread-worker-disabled"],
    )
    @pytest.mark.asyncio
    async def test_persisted_pause_resumes_once_in_fresh_bot_runtime(  # noqa: PLR0915 - full restart boundary
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        report_tool: type[ReportTools],
        requires_human: bool,
        thread_workers: bool,
        disable_thread_workers: bool,
    ) -> None:
        """A fresh bot must execute the persisted tool once after policy or card consent."""
        config = self._config_for_storage(tmp_path)
        config.agents[mock_agent_user.agent_name].tools = [ToolConfigEntry(name="report")]
        config.agents[mock_agent_user.agent_name].thread_workers = thread_workers
        config.tool_approval = ToolApprovalConfig(
            rules=[ApprovalRuleConfig(match="write_report", action="require_approval")],
        )
        # The gated call pauses the reply, which only a reply without background tool jobs does.
        config.background_tool_jobs.enabled = False
        runtime_paths = runtime_paths_for(config)
        runtime_paths = replace(
            runtime_paths,
            process_env={**runtime_paths.process_env, "MINDROOM_WORKER_BACKEND": "kubernetes"},
        )
        target = MessageTarget.resolve("!test:localhost", "$thread" if thread_workers else None, "$source")
        identity = ToolExecutionIdentity(
            channel="matrix",
            agent_name=mock_agent_user.agent_name,
            requester_id="@user:localhost",
            room_id=target.room_id,
            thread_id=target.source_thread_id,
            resolved_thread_id=target.resolved_thread_id,
            session_id=target.session_id,
        )
        model = ScriptedModel([calls(tool_call("write_report", "call-report")), answer("Report done.")])
        ScriptedAgents({mock_agent_user.agent_name: model}).install(monkeypatch)

        paused = await respond(
            mock_agent_user.agent_name,
            "exercise the tool",
            config=config,
            runtime_paths=runtime_paths,
            identity=identity,
        )
        assert isinstance(paused, PausedAttempt)
        assert [(tool.tool_name, tool.approval_type) for tool in paused.tools] == [
            ("write_report", POLICY_CONFIRMATION_APPROVAL_TYPE),
        ]
        assert report_tool.written == []

        first = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        first.client = make_matrix_client_mock(user_id=mock_agent_user.user_id)
        first.client.room_send.return_value = nio.RoomSendResponse("$waiting", "!test:localhost")
        router_principal_id = "router@@mindroom_router:localhost"
        if requires_human:

            async def prepare_event(
                _room_id: str,
                _thread_id: str | None,
                content: dict[str, Any],
                _sender_entity: str,
            ) -> dict[str, Any]:
                return content

            async def send_delivery(delivery: MatrixDelivery) -> str:
                return "$approval" if delivery.stage is DeliveryStage.INITIAL else "$approval-edit"

            initialize_approval_store_for_test(
                runtime_paths,
                prepare_approval_event=prepare_event,
                send_approval_delivery=send_delivery,
                resolve_approval_delivery=AsyncMock(return_value=None),
                cards=first._journal_store.principal(router_principal_id),
                sender_bot=lambda _entity_name, _room_id: object(),
            )
        source = InboundEvent(
            event_id="$source",
            room_id="!test:localhost",
            thread_id=target.source_thread_id,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender="@user:localhost",
            origin_server_ts=1,
            source={"event_id": "$source", "content": {"body": "exercise the tool"}},
        )
        projected = ProjectedEvent(
            event_id="$source",
            room_id="!test:localhost",
            thread_id=target.source_thread_id,
            sender="@user:localhost",
            origin_server_ts=1,
            content={"body": "exercise the tool"},
            redacts_event_id=None,
        )
        assert await first.journal_principal().admit(source, projected)
        request = _direct_response_request(target, "exercise the tool", "$source")
        identity = first._response_runner.deps.tool_runtime.build_execution_identity(
            target=target,
            user_id="@user:localhost",
            agent_name=mock_agent_user.agent_name,
        )

        first_runner = unwrap_extracted_collaborator(first._response_runner)
        history_scope = first_runner.deps.state_writer.history_scope()
        with patch(
            "mindroom.approval.response.evaluate_tool_approval",
            new=AsyncMock(return_value=(requires_human, 60.0)),
        ):
            # The turn's reply span pauses for the approval, as the locked generation does.
            async with first_runner.deps.replies.span_scope():
                claimed_request = await first_runner._claim_reply_span(request, history_scope=history_scope)
                assert claimed_request is not None
                suspended = await first_runner.approvals.suspend_for_approval(
                    paused,
                    request=claimed_request,
                    target=target,
                    execution_identity=identity,
                    entity_kind="agent",
                    history_scope=history_scope,
                    show_tool_calls=True,
                )

        assert suspended.ending == AwaitingApproval()
        assert report_tool.written == []
        persisted = await first.journal_principal().approvals.approval_continuation_for_source("$source")
        if requires_human:
            await shutdown_approval_runtime()
        assert persisted is not None
        assert persisted.state == ("waiting" if requires_human else "ready")

        if disable_thread_workers:
            config = config.model_copy(deep=True)
            config.agents[mock_agent_user.agent_name].thread_workers = False
        restarted = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        restarted.client = make_matrix_client_mock(user_id=mock_agent_user.user_id)
        restarted.client.room_send.return_value = nio.RoomSendResponse("$final", "!test:localhost")

        async def drain_restarted_runtime() -> None:
            restarted._journal_dispatcher.release_turn_replay()
            await restarted._journal_dispatcher.drain_once()
            await restarted._response_runner.inbox.wait_for_source_owned_inbox_responses()
            await restarted._journal_dispatcher.drain_once()

        if requires_human:
            manager = initialize_approval_store_for_test(
                runtime_paths,
                prepare_approval_event=prepare_event,
                send_approval_delivery=send_delivery,
                resolve_approval_delivery=AsyncMock(return_value=None),
                cards=restarted._journal_store.principal(router_principal_id),
                sender_bot=lambda _entity_name, _room_id: object(),
                wake_continuation_sources=AsyncMock(
                    side_effect=lambda _entity_name, room_id, source_ids: restarted.retry_approval_sources(
                        room_id,
                        source_ids,
                    ),
                ),
            )
            restarted._journal_dispatcher.release_turn_replay()
            try:
                resolved = await handle_card_response_for_test(
                    manager,
                    room_id="!test:localhost",
                    sender_id="@user:localhost",
                    card_event_id="$approval",
                    status="approved",
                    authorize_responder=lambda _entity_name: True,
                )
                assert resolved.consumed is True
                await drain_restarted_runtime()
            finally:
                await shutdown_approval_runtime()
        else:
            await drain_restarted_runtime()

        remaining = await restarted.journal_principal().approvals.approval_continuation_for_source("$source")
        assert report_tool.written == ([] if disable_thread_workers else ["written"]), remaining
        if disable_thread_workers:
            assert "thread worker placement changed" in str(restarted.client.room_send.await_args_list)
        else:
            assert model.turns == []
        assert remaining is None
        assert not await restarted.journal_principal().is_pending("$source")

    @pytest.mark.asyncio
    async def test_restart_stop_waits_for_source_owner_registered_during_dispatcher_stop(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Quiescing journal lanes must precede the final source-owner wait."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        response_started = asyncio.Event()
        finish_response = asyncio.Event()
        response_tasks: list[asyncio.Task[None]] = []

        async def response_owner() -> None:
            response_started.set()
            await finish_response.wait()

        async def stop_dispatcher(*, shutdown_intent: RuntimeShutdownIntent) -> None:
            assert shutdown_intent == SYNC_RESTART_SHUTDOWN
            response_tasks.append(
                bot._response_runner.inbox.track_inbox_response(
                    response_owner(),
                    name="test_late_interactive_claim_owner",
                    source_event_ids=("$reaction",),
                    room_id="!room:example.org",
                ),
            )
            await response_started.wait()

        stop_task: asyncio.Task[None] | None = None
        try:
            with (
                patch.object(bot, "prepare_for_sync_shutdown", new=AsyncMock()),
                patch.object(bot._journal_dispatcher, "stop", new=stop_dispatcher),
            ):
                stop_task = asyncio.create_task(bot.stop(shutdown_intent=SYNC_RESTART_SHUTDOWN))
                await response_started.wait()
                await asyncio.sleep(0)

                assert not stop_task.done()

                finish_response.set()
                await asyncio.wait_for(stop_task, timeout=1.0)

            assert response_tasks[0].done()
        finally:
            finish_response.set()
            cleanup_tasks = [task for task in (stop_task, *response_tasks) if task is not None]
            await asyncio.gather(*cleanup_tasks, return_exceptions=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure_stage", ["acquire", "queued_cancel"])
    async def test_interactive_prestart_failure_retries_durable_source(
        self,
        failure_stage: str,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Outer response ownership returns its journal source before preparation starts."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        _selection, target = _claimed_test_selection(bot)
        retry_dispatch_sources = MagicMock()
        replace_turn_deps(
            bot,
            retry_dispatch_sources=retry_dispatch_sources,
        )
        response_entered = asyncio.Event()

        async def response() -> None:
            response_entered.set()

        conversation = unwrap_extracted_collaborator(
            bot._response_runner,
        ).lifecycle_coordinator._conversation_for(target)
        lifecycle_lock = conversation.lock
        lock_owned_by_test = False
        if failure_stage == "acquire":
            acquisition_error = RuntimeError("simulated lifecycle acquisition failure")

            async def fail_acquire() -> bool:
                raise acquisition_error

            acquire_patch = patch.object(lifecycle_lock, "acquire", new=fail_acquire)
        else:
            conversation.begin_response_turn()
            await lifecycle_lock.acquire()
            lock_owned_by_test = True
            acquire_patch = nullcontext()

        try:
            with acquire_patch:
                await _start_selection_response(bot, response, target=target)
                if failure_stage == "queued_cancel":
                    # This checks ownership recovery, not millisecond shutdown latency.
                    # Allow queued acquisition cancellation and shielded reservation cleanup to finish.
                    assert await bot._response_runner.inbox.drain_inbox_responses(cancel_after_seconds=1.0) is False
                else:
                    await bot._response_runner.inbox.drain_inbox_responses()

            assert not response_entered.is_set()
            retry_dispatch_sources.assert_called_with(target.room_id, ("$reaction",))
            if lock_owned_by_test:
                lifecycle_lock.release()
                conversation.finish_response_turn()
                lock_owned_by_test = False
            assert not bot._response_runner.lifecycle_coordinator.has_active_response_for_target(target)
        finally:
            if lock_owned_by_test:
                lifecycle_lock.release()
                conversation.finish_response_turn()
            await bot._response_runner.inbox.drain_inbox_responses()

    @pytest.mark.asyncio
    async def test_interactive_reaction_reserves_same_thread_lifecycle_before_preparation(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A newer same-thread response must wait behind selection preparation."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        reaction = _reaction_event("👍", "$interactive-reaction")
        selection = InteractiveSelection(
            question_event_id="$question",
            question_text="Choose one",
            selection_key="👍",
            selected_label="Selected",
            selected_value="Selected",
            thread_id="$thread-a",
        )
        target = MessageTarget.resolve(room.room_id, selection.thread_id, "$question")
        (
            preparation_started,
            release_preparation,
            interactive_entered,
            release_interactive,
            newer_lock_attempted,
            newer_entered,
        ) = (asyncio.Event() for _ in range(6))
        lifecycle_lock = (
            unwrap_extracted_collaborator(
                bot._response_runner,
            )
            .lifecycle_coordinator._conversation_for(target)
            .lock
        )
        acquire_lifecycle_lock = lifecycle_lock.acquire

        async def tracked_acquire() -> bool:
            current_task = asyncio.current_task()
            if current_task is not None and current_task.get_name() == "newer-same-thread-response":
                newer_lock_attempted.set()
            return await acquire_lifecycle_lock()

        lifecycle_lock.acquire = tracked_acquire  # type: ignore[method-assign]

        async def handle_selection(*_args: object, **_kwargs: object) -> bool:
            preparation_started.set()
            await release_preparation.wait()
            await bot._response_runner.generate_response(
                _direct_response_request(target, "interactive", reaction.event_id),
            )
            return False

        async def generate_locked(
            _self: ResponseRunner,
            request: ResponseRequest,
            *,
            team: object,
            participation: object,
        ) -> SourceFate:
            del team, participation
            if request.prompt == "interactive":
                interactive_entered.set()
                await release_interactive.wait()
                return Owned()
            newer_entered.set()
            return Owned()

        replace_interactive_selection_handlers(bot, handle=handle_selection)
        newer_task: asyncio.Task[SourceFate] | None = None
        try:
            with (
                _mock_interactive_claim(bot, selection),
                patch.object(ResponseRunner, "_run_locked_turn", new=generate_locked),
            ):
                await _dispatch_reaction(bot, room, reaction)
                await asyncio.wait_for(preparation_started.wait(), timeout=1.0)

                newer_target = MessageTarget.resolve(room.room_id, selection.thread_id, "$newer")
                newer_task = asyncio.create_task(
                    bot._response_runner.generate_response(
                        _direct_response_request(newer_target, "newer", "$newer"),
                    ),
                    name="newer-same-thread-response",
                )
                await asyncio.wait_for(newer_lock_attempted.wait(), timeout=1.0)
                assert not newer_entered.is_set()

                release_preparation.set()
                await asyncio.wait_for(interactive_entered.wait(), timeout=1.0)
                assert not newer_entered.is_set()

                release_interactive.set()
                await asyncio.wait_for(newer_entered.wait(), timeout=1.0)
                assert await newer_task == Owned()
                await bot._response_runner.inbox.drain_inbox_responses()
        finally:
            release_preparation.set()
            release_interactive.set()
            if newer_task is not None:
                await asyncio.gather(newer_task, return_exceptions=True)
            await bot._response_runner.inbox.drain_inbox_responses()

    @pytest.mark.asyncio
    async def test_interactive_reaction_keeps_room_mode_target_across_handoff(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Reaction reservation and execution must share one configured target."""
        config = self._config_for_storage(tmp_path)
        runtime_paths = runtime_paths_for(config)
        room = nio.MatrixRoom("!test:localhost", mock_agent_user.user_id)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
        reaction = _reaction_event("👍", "$interactive-reaction")
        selection = InteractiveSelection(
            question_event_id="$question",
            question_text="Choose one",
            selection_key="👍",
            selected_label="Selected",
            selected_value="Selected",
            thread_id="$original-thread",
        )
        set_room_thread_mode_override(
            runtime_paths,
            room_id=room.room_id,
            mode="room",
        )
        resolved_targets: list[MessageTarget] = []

        async def generate_locked(
            _self: ResponseRunner,
            request: ResponseRequest,
            *,
            team: object,
            participation: object,
        ) -> SourceFate:
            del team, participation
            resolved_targets.append(request.response_envelope.target)
            await record_turn_answered(bot, request)
            return Owned()

        bot._conversation_resolver.fetch_thread_history = AsyncMock(
            return_value=thread_history_result([], is_full_history=True),
        )
        bot._visible_responses.deliver_selection_acknowledgement = AsyncMock(return_value=("$ack", None))
        try:
            with (
                _mock_interactive_claim(bot, selection),
                patch.object(ResponseRunner, "_run_locked_turn", new=generate_locked),
            ):
                await _dispatch_reaction(bot, room, reaction)
                await bot._response_runner.inbox.drain_inbox_responses()

            assert [target.resolved_thread_id for target in resolved_targets] == [None]
            assert reaction.event_id not in await bot._journal_dispatcher.unsettled_event_ids()
        finally:
            await bot._response_runner.inbox.drain_inbox_responses()

    @pytest.mark.asyncio
    async def test_interactive_reaction_executes_as_canonical_human_requester(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A bridge reaction preserves transport identity but owns work as its canonical human."""
        owner_id = "@owner:localhost"
        bridge_id = "@bridge:localhost"
        config = self._config_for_storage(tmp_path)
        config.authorization.aliases = {owner_id: [bridge_id]}
        config.agents[mock_agent_user.agent_name].access = ResponderAccessConfig(users=[owner_id])
        runtime_paths = runtime_paths_for(config)
        room = nio.MatrixRoom("!test:localhost", mock_agent_user.user_id)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
        reaction = _reaction_event("👍", "$alias-interactive-reaction", sender=bridge_id)
        selection = InteractiveSelection(
            question_event_id="$question",
            question_text="Choose one",
            selection_key="👍",
            selected_label="Selected",
            selected_value="Selected",
            thread_id="$thread",
        )
        captured_requests: list[ResponseRequest] = []

        async def generate_locked(
            _self: ResponseRunner,
            request: ResponseRequest,
            *,
            team: object,
            participation: object,
        ) -> SourceFate:
            del team, participation
            captured_requests.append(request)
            return Owned()

        bot._conversation_resolver.fetch_thread_history = AsyncMock(
            return_value=thread_history_result([], is_full_history=True),
        )
        bot._visible_responses.deliver_selection_acknowledgement = AsyncMock(return_value=("$ack", None))
        try:
            with (
                _mock_interactive_claim(bot, selection),
                patch.object(ResponseRunner, "_run_locked_turn", new=generate_locked),
            ):
                await _dispatch_reaction(bot, room, reaction)
                await bot._response_runner.inbox.drain_inbox_responses()

            assert len(captured_requests) == 1
            request = captured_requests[0]
            assert request.user_id == owner_id
            origin = request.response_envelope.origin
            assert origin.transport_sender_id == bridge_id
            assert origin.requester_id == owner_id
            assert origin.intent is TurnIntent.USER_MESSAGE
            assert origin.trust is TurnTrust.EXTERNAL
            assert origin.source_kind == MESSAGE_SOURCE_KIND
            assert origin.may_answer_interactive_prompt
            assert origin.speaker_id is None
        finally:
            await bot._response_runner.inbox.drain_inbox_responses()

    @pytest.mark.asyncio
    async def test_checkmark_interactive_reaction_reserves_before_tool_approval_lookup(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A checkmark selection should reserve before the approval fallthrough await."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = MagicMock()
        bot.client.user_id = "@mindroom_test:localhost"
        room = MagicMock()
        room.room_id = "!test:localhost"
        room.canonical_alias = None
        event = self._make_handler_event("reaction", sender="@user:localhost", event_id="$reaction")
        event.key = "✅"
        selection = InteractiveSelection(
            question_event_id="$question",
            question_text="Approve?",
            selection_key="✅",
            selected_label="Approved",
            selected_value="Approved",
            thread_id="$thread-root",
        )
        approval_started = asyncio.Event()
        release_approval = asyncio.Event()

        async def delayed_approval(*_args: object, **_kwargs: object) -> ApprovalActionResult:
            approval_started.set()
            await release_approval.wait()
            return ApprovalActionResult(consumed=False)

        replace_interactive_selection_handlers(bot, handle=AsyncMock(return_value=False))
        with (
            patch("mindroom.reaction_dispatch.handle_tool_approval_action", side_effect=delayed_approval),
            _mock_interactive_claim(bot, selection),
        ):
            reaction_task = asyncio.create_task(_dispatch_reaction(bot, room, event))
            await asyncio.wait_for(approval_started.wait(), timeout=0.5)
            try:
                reaction_slots = bot._coalescing_gate.lanes.unsettled_slots()
                assert reaction_slots
                later_owner = bot._turn_ingress.reserve_prompt_ingress_order(room, "@user:localhost")
                try:
                    assert reaction_slots[0].receipt_time < later_owner.slot.receipt_time
                finally:
                    later_owner.close()
            finally:
                release_approval.set()
                await reaction_task

        await asyncio.wait_for(bot._coalescing_gate.drain_all(), timeout=1.0)
        assert bot._coalescing_gate.lanes.all_settled()

    @pytest.mark.asyncio
    async def test_checkmark_tool_approval_bypasses_conversation_reply_permission(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Approval authorization owns approval reactions; reply policy owns chat reactions."""
        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = MagicMock()
        bot.client.user_id = "@mindroom_test:localhost"
        room = MagicMock()
        room.room_id = "!test:localhost"
        room.canonical_alias = None
        event = self._make_handler_event("reaction", sender="@user:localhost", event_id="$reaction")
        event.key = "✅"
        event.reacts_to = "$approval-card"

        approval_handler = AsyncMock(return_value=ApprovalActionResult(consumed=True))
        with (
            patch("mindroom.turn_policy.is_sender_allowed_for_agent_reply_in_room", return_value=False),
            patch("mindroom.reaction_dispatch.handle_tool_approval_action", approval_handler),
            _mock_interactive_claim(bot, None) as interactive_handler,
        ):
            await _dispatch_reaction(bot, room, event)

        approval_handler.assert_awaited_once()
        interactive_handler.assert_not_awaited()
        await asyncio.wait_for(bot._coalescing_gate.drain_all(), timeout=1.0)
        assert bot._coalescing_gate.lanes.all_settled()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("room_has_reader", [False, True])
    async def test_unverifiable_or_unreadable_approval_action_does_not_block_later_room_events(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
        *,
        room_has_reader: bool,
    ) -> None:
        """An unbound approval action settles before the room lane advances, with a bot that reads the room or none."""
        config = self._config_for_storage(tmp_path)
        runtime_paths = runtime_paths_for(config)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        dispatched: list[str] = []
        not_found = nio.RoomGetEventError("not found", status_code="M_NOT_FOUND")
        reader = (
            MagicMock(
                running=True,
                client=MagicMock(room_get_event=AsyncMock(return_value=not_found)),
                approval_room_ids=frozenset({"!test:localhost"}),
            )
            if room_has_reader
            else None
        )

        try:
            cards = bot._journal_store.principal("router@shared")
            transport = approval_transport_for_test(lambda _name: reader)
            initialize_approval_store_for_test(
                runtime_paths,
                cards=cards,
                resolve_approval_action_delivery=transport.resolve_approval_action_delivery,
            )
            on_approval = bot._journal_dispatcher.callbacks.on_approval

            async def record_dispatch(dispatch_room: nio.MatrixRoom, event: nio.UnknownEvent) -> None:
                dispatched.append(event.event_id)
                await on_approval(dispatch_room, event)

            bot._journal_dispatcher.callbacks = replace(
                bot._journal_dispatcher.callbacks,
                on_approval=record_dispatch,
            )
            ignored = _approval_action_event("$legacy-action", status="approved")
            later = _approval_action_event("$later-action", status="invalid")
            with patch.object(approval_manager.logger, "warning") as warning:
                await admit_dispatch_event(
                    bot._journal_dispatcher,
                    room,
                    ignored,
                    EventKind.APPROVAL,
                    EventClass.ACTIONABLE,
                )
                await admit_dispatch_event(
                    bot._journal_dispatcher,
                    room,
                    later,
                    EventKind.APPROVAL,
                    EventClass.ACTIONABLE,
                )
                await bot._journal_dispatcher.drain_once()
        finally:
            try:
                await bot._journal_dispatcher.stop()
            finally:
                await shutdown_approval_runtime()

        assert dispatched == [ignored.event_id, later.event_id]
        assert await bot._journal_dispatcher.store.pending() == ()
        if reader is None:
            warning.assert_not_called()
        else:
            warning.assert_called_once()
            assert warning.call_args.args == ("unverifiable_approval_action_ignored",)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", [EventKind.MESSAGE, EventKind.REACTION], ids=["reply", "reaction"])
    async def test_undecryptable_approval_lookup_does_not_block_the_room_lane(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        kind: EventKind,
    ) -> None:
        """An ordinary reply or checkmark to an encrypted target still reaches its ordinary ingress path."""
        config = self._config_for_storage(tmp_path)
        runtime_paths = runtime_paths_for(config)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id, encrypted=True)
        client = make_matrix_client_mock(user_id=bot.matrix_id.full_id)
        client.rooms[room.room_id] = room
        client.room_get_event = AsyncMock(return_value=undecryptable_target(room.room_id, "$approval"))
        bot.client = client
        bot.running = True
        cards = bot._journal_store.principal("router@shared")
        transport = ApprovalMatrixTransport(
            bots=lambda: {bot.agent_name: bot},
            room_poster=lambda _: bot,
            cards=lambda: cards,
        )
        approval_manager.initialize_approval_store(runtime_paths, transport=transport, cards=cards, recovery=None)
        dispatch_text = AsyncMock(return_value=TurnDispatchOutcome.INTENTIONALLY_IGNORED)
        monkeypatch.setattr(bot._turn_ingress, "_dispatch_prepared_text_like_ingress", dispatch_text)
        reactions = _install_reaction_recorder(bot)
        event = _approval_reply_event() if kind is EventKind.MESSAGE else _reaction_event("✅", "$checkmark")
        later = _message_event("$later-message")

        try:
            await admit_dispatch_event(bot._journal_dispatcher, room, event, kind, EventClass.ACTIONABLE)
            await admit_dispatch_event(bot._journal_dispatcher, room, later, EventKind.MESSAGE, EventClass.ACTIONABLE)
            await bot._journal_dispatcher.drain_once()
        finally:
            await bot._journal_dispatcher.stop()
            await shutdown_approval_runtime()

        assert await bot._journal_dispatcher.store.pending() == ()
        text_events = [call.kwargs["prepared_event"].event_id for call in dispatch_text.await_args_list]
        assert text_events == ([event.event_id, later.event_id] if kind is EventKind.MESSAGE else [later.event_id])
        assert reactions == ([event.event_id] if kind is EventKind.REACTION else [])
        client.room_get_event.assert_any_await(room.room_id, "$approval")

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("enforce_turn_authorization")
    async def test_interrupted_approval_reply_replay_cannot_become_ai_input(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A reply claimed by approval handling must retain that owner after a crash."""
        legacy_config = self._config_for_storage(tmp_path)
        runtime_paths = runtime_paths_for(legacy_config)
        membership_payload = legacy_config.authored_model_dump()
        membership_payload["authorization"] = {}
        for agent in cast("dict[str, dict[str, object]]", membership_payload["agents"]).values():
            agent["access"] = {"members_of_rooms": [], "users": []}
        membership_payload["router"] = {
            "access": {
                "members_of_rooms": [],
                "users": ["@user:localhost"],
            },
        }
        config = validate_config_with_runtime(membership_payload, runtime_paths)
        router_user = replace(
            mock_agent_user,
            agent_name=ROUTER_AGENT_NAME,
            user_id="@mindroom_router:localhost",
            display_name="MindRoom",
        )
        bot = make_test_agent_bot(router_user, config=config, runtime_paths=runtime_paths)
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        event = _approval_reply_event()

        async def consume_then_crash(**kwargs: object) -> bool:
            before_consume = cast("Callable[[], Awaitable[None]]", kwargs["before_consume"])
            await before_consume()
            message = "crash after approval reply side effect"
            raise RuntimeError(message)

        journal = bot._journal_dispatcher.store
        with patch("mindroom.turns.ingress.maybe_handle_tool_approval_reply", side_effect=consume_then_crash):
            await admit_dispatch_event(
                bot._journal_dispatcher,
                room,
                event,
                EventKind.MESSAGE,
                EventClass.ACTIONABLE,
            )
            await bot._journal_dispatcher.drain_once()
        await bot._journal_dispatcher.stop()

        # The crash leaves the event pending, but its consumer claim is durable,
        # so the replay cannot route the reply anywhere else.
        pending = await journal.pending()
        assert pending[0].semantic_consumer is SemanticConsumer.APPROVAL_REPLY

        restarted = make_test_agent_bot(
            router_user,
            config=config,
            runtime_paths=runtime_paths,
        )
        handle_text_event = _install_text_dispatch_mock(monkeypatch, restarted)

        async def reject_revoked_origin(
            _action: MatrixApprovalAction,
            *,
            before_consume: Callable[[], Awaitable[None]] | None = None,
            authorize_responder: Callable[[str], bool] | None = None,
        ) -> ApprovalActionResult:
            assert before_consume is None
            assert authorize_responder is not None
            assert authorize_responder("calculator") is False
            return ApprovalActionResult(consumed=False)

        with patch(
            "mindroom.approval.inbound.handle_matrix_approval_action",
            new=AsyncMock(side_effect=reject_revoked_origin),
        ) as approval_action:
            await restarted._journal_dispatcher.drain_once()

        approval_action.assert_awaited_once()
        handle_text_event.assert_not_awaited()
        assert await restarted._journal_dispatcher.store.pending() == ()
        # The card answered it: no message older than it is skipped as superseded by it.
        assert await restarted._turn_store.is_handled(room.room_id, event.event_id)

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("enforce_turn_authorization")
    @pytest.mark.parametrize("key", ["✅", "❌\ufe0f"])
    async def test_interrupted_approval_reaction_replay_cannot_become_hook_input(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
        key: str,
    ) -> None:
        """A reaction claimed by approval handling must never fall through to hooks."""
        legacy_config = self._config_for_storage(tmp_path)
        runtime_paths = runtime_paths_for(legacy_config)
        membership_payload = legacy_config.authored_model_dump()
        membership_payload["authorization"] = {}
        for agent in cast("dict[str, dict[str, object]]", membership_payload["agents"]).values():
            agent["access"] = {"members_of_rooms": [], "users": []}
        membership_payload["router"] = {
            "access": {
                "members_of_rooms": [],
                "users": ["@user:localhost"],
            },
        }
        config = validate_config_with_runtime(membership_payload, runtime_paths)
        router_user = replace(
            mock_agent_user,
            agent_name=ROUTER_AGENT_NAME,
            user_id="@mindroom_router:localhost",
            display_name="MindRoom",
        )
        bot = make_test_agent_bot(router_user, config=config, runtime_paths=runtime_paths)
        bot.client = make_matrix_client_mock()
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        event = _reaction_event(key, "$approval-reaction", target="$approval")
        failure = RuntimeError("crash after approval reaction side effect")

        async def fail_after_claim(**kwargs: object) -> ApprovalActionResult:
            before_consume = cast("Callable[[], Awaitable[None]]", kwargs["before_consume"])
            await before_consume()
            raise failure

        with (
            patch(
                "mindroom.reaction_dispatch.config_confirmation.resolve_reaction_pending_change",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "mindroom.reaction_dispatch.handle_tool_approval_action",
                new=AsyncMock(side_effect=fail_after_claim),
            ),
        ):
            await _dispatch_reaction(bot, room, event)
        await bot._journal_dispatcher.stop()
        assert (await bot._journal_dispatcher.store.pending())[
            0
        ].semantic_consumer is SemanticConsumer.TOOL_APPROVAL_REACTION

        restarted = make_test_agent_bot(router_user, config=config, runtime_paths=runtime_paths)
        restarted.client = make_matrix_client_mock()
        unexpected_hooks = _install_reaction_recorder(restarted)

        async def reject_revoked_origin(
            _action: MatrixApprovalAction,
            *,
            before_consume: Callable[[], Awaitable[None]] | None = None,
            authorize_responder: Callable[[str], bool] | None = None,
        ) -> ApprovalActionResult:
            assert before_consume is None
            assert _action.status == ("approved" if key == "✅" else "denied")
            assert _action.reason is None
            assert authorize_responder is not None
            assert authorize_responder("calculator") is False
            return ApprovalActionResult(consumed=False)

        with patch(
            "mindroom.approval.inbound.handle_matrix_approval_action",
            new=AsyncMock(side_effect=reject_revoked_origin),
        ) as approval_action:
            await restarted._journal_dispatcher.drain_once()

        approval_action.assert_awaited_once()
        assert unexpected_hooks == []
        assert await restarted._journal_dispatcher.store.pending() == ()

    @pytest.mark.asyncio
    async def test_interrupted_stop_reaction_replay_cannot_become_hook_input(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A reaction claimed by stop handling must never fall through to hooks."""
        config = self._config_for_storage(tmp_path)
        runtime_paths = runtime_paths_for(config)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        await bot._turn_store.warm()
        bot.client = make_matrix_client_mock()
        target = MessageTarget.resolve("!test:localhost", None, "$source")
        pending_turn = TurnRecord.create(
            ["$source"],
            response_event_id="$response",
            completed=False,
            response_owner=bot.agent_name,
            requester_id="@user:localhost",
            conversation_target=target,
        )
        await bot._turn_store.record_pending_turn(pending_turn)
        failure = RuntimeError("crash after stop reaction side effect")
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        event = _reaction_event("🛑", "$stop-reaction")

        with (
            # A running reply owns the Stop.
            patch.object(bot._user_stop_reconciler, "accepts_reply_stop", new=AsyncMock(return_value=True)),
            patch.object(
                bot._user_stop_reconciler,
                "finalize",
                new=AsyncMock(side_effect=failure),
            ),
        ):
            await admit_dispatch_event(
                bot._journal_dispatcher,
                room,
                event,
                EventKind.REACTION,
                EventClass.ACTIONABLE,
            )
            await bot._journal_dispatcher.drain_once()
        await bot._journal_dispatcher.stop()
        pending = await bot._journal_dispatcher.store.pending()
        assert pending[0].semantic_consumer is SemanticConsumer.STOP_REACTION

        restarted = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        await restarted._turn_store.warm()
        restarted.client = make_matrix_client_mock()
        unexpected_hooks = _install_reaction_recorder(restarted)

        await restarted._journal_dispatcher.drain_once()

        assert unexpected_hooks == []
        assert await restarted._journal_dispatcher.store.pending() == ()

    @pytest.mark.asyncio
    async def test_interrupted_config_reaction_replays_only_its_durable_consumer(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A config reaction claimed before a crash must not reach another consumer."""
        config = self._config_for_storage(tmp_path)
        runtime_paths = runtime_paths_for(config)
        router_user = replace(
            mock_agent_user,
            agent_name=ROUTER_AGENT_NAME,
            user_id="@mindroom_router:localhost",
            display_name="MindRoom",
        )
        bot = make_test_agent_bot(router_user, config=config, runtime_paths=runtime_paths)
        bot.client = make_matrix_client_mock()
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        event = _reaction_event("✅", "$config-reaction")
        pending_change = MagicMock(decision_event_id="$decision")
        failure = RuntimeError("crash after config reaction claim")

        with (
            patch(
                "mindroom.reaction_dispatch.config_confirmation.resolve_reaction_pending_change",
                new=AsyncMock(return_value=pending_change),
            ),
            patch(
                "mindroom.reaction_dispatch.config_confirmation.resume_committed_confirmation",
                new=AsyncMock(side_effect=failure),
            ),
        ):
            await admit_dispatch_event(
                bot._journal_dispatcher,
                room,
                event,
                EventKind.REACTION,
                EventClass.ACTIONABLE,
            )
            await bot._journal_dispatcher.drain_once()
        await bot._journal_dispatcher.stop()
        assert (await bot._journal_dispatcher.store.pending())[
            0
        ].semantic_consumer is SemanticConsumer.CONFIG_CONFIRMATION

        restarted = make_test_agent_bot(router_user, config=config, runtime_paths=runtime_paths)
        restarted.client = make_matrix_client_mock()
        unexpected_hooks = _install_reaction_recorder(restarted)
        with patch(
            "mindroom.reaction_dispatch.config_confirmation.resolve_reaction_pending_change",
            new=AsyncMock(return_value=None),
        ) as resolve_pending:
            await restarted._journal_dispatcher.drain_once()

        resolve_pending.assert_awaited_once()
        assert unexpected_hooks == []
        assert await restarted._journal_dispatcher.store.pending() == ()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("key", ["👍", "❌"])
    async def test_interrupted_interactive_reaction_replays_only_its_durable_consumer(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
        key: str,
    ) -> None:
        """An interactive claim must survive a crash before turn handoff completes."""
        config = self._config_for_storage(tmp_path)
        runtime_paths = runtime_paths_for(config)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        bot.client = make_matrix_client_mock()
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        event = _reaction_event(key, "$interactive-reaction", timestamp=2_000)
        selection = InteractiveSelection(
            question_event_id="$response",
            question_text="Choose",
            selection_key=key,
            selected_label="Chosen",
            selected_value="chosen",
            thread_id=None,
        )
        failure = RuntimeError("crash after interactive reaction claim")
        replace_interactive_selection_handlers(
            bot,
            handle=AsyncMock(side_effect=failure),
        )
        store = bot._journal_store.principal(bot._journal_principal_id)
        admission = await activate_interactive_prompt(
            store,
            question_event_id=selection.question_event_id,
            room_id=room.room_id,
            sender=bot.matrix_id.full_id,
            creator_agent=bot.agent_name,
            thread_id=selection.thread_id,
            question_text=selection.question_text,
            options={selection.selection_key: selection.selected_value},
            option_labels={selection.selection_key: selection.selected_label},
        )
        assert admission is AdmissionResult.ADMITTED

        await admit_dispatch_event(
            bot._journal_dispatcher,
            room,
            event,
            EventKind.REACTION,
            EventClass.ACTIONABLE,
        )
        await bot._journal_dispatcher.drain_once()
        await bot._journal_dispatcher.stop()
        assert (await bot._journal_dispatcher.store.pending())[
            0
        ].semantic_consumer is SemanticConsumer.INTERACTIVE_REACTION

        restarted = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        restarted.client = make_matrix_client_mock()
        unexpected_hooks = _install_reaction_recorder(restarted)
        replace_interactive_selection_handlers(restarted, handle=AsyncMock(return_value=False))
        await restarted._journal_dispatcher.drain_once()
        await restarted._coalescing_gate.drain_all()
        await restarted._response_runner.inbox.drain_inbox_responses()

        assert unexpected_hooks == []
        assert await restarted._journal_dispatcher.store.pending() == ()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("key", ["👍", "❌", "❌\ufe0f"])
    async def test_interrupted_hook_reaction_replays_hooks_without_reentering_builtins(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
        key: str,
    ) -> None:
        """A claimed generic hook keeps at-least-once delivery without reclassification."""
        config = self._config_for_storage(tmp_path)
        runtime_paths = runtime_paths_for(config)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        bot.client = make_matrix_client_mock()
        bot.client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(_message_event("$response").source)
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        event = _reaction_event(key, "$hook-reaction")
        emissions: list[str] = []

        @hook(EVENT_REACTION_RECEIVED)
        async def emit_then_crash(ctx: ReactionReceivedContext) -> None:
            emissions.append(ctx.event_id)
            message = "cancel after reaction hook side effect"
            raise asyncio.CancelledError(message)

        bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
            [_hook_plugin("hooked", [emit_then_crash])],
        )
        with _mock_interactive_claim(bot, None):
            await admit_dispatch_event(
                bot._journal_dispatcher,
                room,
                event,
                EventKind.REACTION,
                EventClass.ACTIONABLE,
            )
            # Cancellation propagates out of the worker: a cancelled turn is
            # not a failed one, so the event stays pending untouched.
            with pytest.raises(asyncio.CancelledError):
                await bot._journal_dispatcher.drain_once()
        pending = await bot._journal_dispatcher.store.pending()
        assert pending[0].semantic_consumer is SemanticConsumer.REACTION_HOOKS

        restarted = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        restarted.client = make_matrix_client_mock()

        @hook(EVENT_REACTION_RECEIVED)
        async def emit_replay(ctx: ReactionReceivedContext) -> None:
            emissions.append(ctx.event_id)

        restarted.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
            [_hook_plugin("hooked", [emit_replay])],
        )
        with _mock_interactive_claim(restarted, None) as interactive_handler:
            await restarted._journal_dispatcher.drain_once()

        assert emissions == [event.event_id, event.event_id]
        interactive_handler.assert_not_awaited()
        assert await restarted._journal_dispatcher.store.pending() == ()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("enforce_turn_authorization")
    async def test_claimed_reaction_hook_replay_rechecks_reply_authorization(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A claimed hook must settle without running after its sender is revoked."""
        sender_id = "@user:localhost"
        config = self._config_for_storage(tmp_path)
        config.agents[mock_agent_user.agent_name].access = ResponderAccessConfig(users=[sender_id])
        runtime_paths = runtime_paths_for(config)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        bot.client = make_matrix_client_mock()
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        event = _reaction_event("👍", "$claimed-hook-reaction")

        @hook(EVENT_REACTION_RECEIVED)
        async def crash_after_claim(_ctx: ReactionReceivedContext) -> None:
            message = "crash after hook claim"
            raise asyncio.CancelledError(message)

        bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
            [_hook_plugin("hooked", [crash_after_claim])],
        )
        with _mock_interactive_claim(bot, None):
            await admit_dispatch_event(
                bot._journal_dispatcher,
                room,
                event,
                EventKind.REACTION,
                EventClass.ACTIONABLE,
            )
            with pytest.raises(asyncio.CancelledError):
                await bot._journal_dispatcher.drain_once()
        pending = await bot._journal_dispatcher.store.pending()
        assert pending[0].semantic_consumer is SemanticConsumer.REACTION_HOOKS

        denied_config = config.model_copy(deep=True)
        denied_config.agents[mock_agent_user.agent_name].access = ResponderAccessConfig(users=[])
        restarted = make_test_agent_bot(
            mock_agent_user,
            config=denied_config,
            runtime_paths=runtime_paths,
        )
        restarted.client = make_matrix_client_mock()
        replays = _install_reaction_recorder(restarted)
        gate = restarted._runtime_view.response_admission_gate
        ingress = restarted._reaction_dispatcher.deps.ingress
        settled_inside_fence: list[tuple[tuple[str, ...], int]] = []

        async def settle(event_ids: tuple[str, ...]) -> None:
            settled_inside_fence.append((event_ids, gate.in_flight_response_count))
            await ingress.deps.settle_ignored_sources(event_ids)

        replace_reaction_dispatcher_deps(
            restarted,
            ingress=IngressValidator(replace(ingress.deps, settle_ignored_sources=settle)),
        )
        await restarted._journal_dispatcher.drain_once()

        assert replays == []
        assert settled_inside_fence == [((event.event_id,), 1)]
        assert await restarted._journal_dispatcher.store.pending() == ()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("enforce_turn_authorization")
    @pytest.mark.parametrize(
        ("key", "legacy"),
        [("✅\ufe0f", False), ("❌", False), ("❌\ufe0f", False), ("❌", True), ("❌\ufe0f", True)],
        ids=["approve", "deny", "deny-element", "deny-legacy", "deny-legacy-element"],
    )
    async def test_card_reaction_records_a_decision_and_edits_the_card(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
        key: str,
        *,
        legacy: bool,
    ) -> None:
        """Send a real card and pass Element's reaction through the durable dispatcher to its resolution."""
        requester_id = "@user:localhost"
        other_id = "@other:localhost"
        config = self._config_for_storage(tmp_path)
        config.agents[mock_agent_user.agent_name].access = ResponderAccessConfig(users=[requester_id, other_id])
        runtime_paths = runtime_paths_for(config)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        client = make_matrix_client_mock(user_id=bot.matrix_id.full_id)
        client.rooms[room.room_id] = room
        client.room_send.side_effect = [
            nio.RoomSendResponse("$approval", room.room_id),
            nio.RoomSendResponse("$approval-edit", room.room_id),
        ]
        bot.client = client
        bot.running = True
        cards = bot._journal_store.principal("router@@mindroom_router:localhost")
        transport = ApprovalMatrixTransport(
            bots=lambda: {bot.agent_name: bot},
            room_poster=lambda _: bot,
            cards=lambda: cards,
        )
        manager = approval_manager.initialize_approval_store(
            runtime_paths,
            transport=transport,
            cards=cards,
            recovery=None,
        )
        binding = ScheduledCallBinding(
            task_id="task-1",
            room_id=room.room_id,
            thread_id="$thread",
            requester_id=requester_id,
            agent_name=bot.agent_name,
            toolkit_name="calculator",
            tool_name="calculate",
            arguments_json='{"expression":"2 + 2"}',
            workflow_digest="workflow",
            execute_at_ns=time.time_ns() + 60_000_000_000,
        )
        try:
            wire_type = await _send_scheduled_approval_card(
                manager,
                cards,
                binding,
                bot.journal_principal().principal_id,
                legacy=legacy,
            )
            sent = client.room_send.await_args.kwargs
            assert sent["message_type"] == wire_type
            assert (sent["content"].get(TOOL_APPROVAL_CONTENT_KEY) is True) is not legacy
            if not legacy:
                assert sent["content"]["msgtype"] == "m.notice"
            client.room_get_event.return_value = nio.RoomGetEventResponse.from_dict(
                {
                    **_message_event("$approval").source,
                    "type": wire_type,
                    "sender": client.user_id,
                    "content": sent["content"],
                },
            )

            approve = key.startswith("✅")
            if not approve:
                await _dispatch_reaction(
                    bot,
                    room,
                    _reaction_event(key, "$other-reaction", sender=other_id, target="$approval"),
                )
                assert client.room_send.await_count == 1
                assert (
                    await manager.arm_scheduled_call_approval(
                        binding.task_id,
                        binding.workflow_digest,
                        any_arguments_allowed=False,
                    )
                    == "unarmed"
                )

            await _dispatch_reaction(
                bot,
                room,
                _reaction_event(key, "$decision", sender=requester_id, target="$approval"),
            )

            call = await manager.scheduled_call(binding.task_id)
            assert call is not None
            assert call.approved_scope == ("exact_arguments" if approve else None)
            assert await manager.arm_scheduled_call_approval(
                binding.task_id,
                binding.workflow_digest,
                any_arguments_allowed=False,
            ) == ("armed" if approve else "denied")
            if not approve:
                assert (
                    await manager.claim_scheduled_call(
                        call,
                        arguments_json=binding.arguments_json,
                        approver_user_id=requester_id,
                    )
                    == "not_approved"
                )
            assert client.room_send.await_count == 2
            edit = client.room_send.await_args.kwargs
            assert edit["message_type"] == wire_type
            assert edit["content"]["m.relates_to"] == {"rel_type": "m.replace", "event_id": "$approval"}
            replacement = edit["content"]["m.new_content"]
            assert replacement["status"] == ("approved" if approve else "denied")
            assert (replacement.get(TOOL_APPROVAL_CONTENT_KEY) is True) is not legacy
            assert "resolution_reason" not in replacement
        finally:
            await bot._journal_dispatcher.stop()
            await shutdown_approval_runtime()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("key", ["✅", "✅\ufe0f"], ids=["bare", "element"])
    async def test_checkmark_reaction_reaches_approval_manager_with_card_id_and_sender(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
        key: str,
    ) -> None:
        """Checkmark reactions should dispatch approval actions to the manager."""
        config = self._config_for_storage(tmp_path)
        runtime_paths = runtime_paths_for(config)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        bot.client = make_matrix_client_mock()
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        event = MagicMock(spec=nio.ReactionEvent)
        event.key = key
        event.reacts_to = "$approval"
        event.sender = "@user:localhost"
        event.event_id = "$reaction"
        event.server_timestamp = 1234567890
        event.source = {"content": {}}

        async def consume(
            _action: MatrixApprovalAction,
            *,
            before_consume: Callable[[], Awaitable[None]] | None = None,
        ) -> ApprovalActionResult:
            assert before_consume is not None
            await before_consume()
            return ApprovalActionResult(consumed=True)

        with patch(
            "mindroom.approval.inbound.handle_matrix_approval_action",
            new=AsyncMock(side_effect=consume),
        ) as handle_matrix_approval_action:
            await _dispatch_reaction(bot, room, event)

        action = handle_matrix_approval_action.await_args.args[0]
        assert action == MatrixApprovalAction(
            room_id="!test:localhost",
            sender_id="@user:localhost",
            card_event_id="$approval",
            status="approved",
            reason=None,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("configured_bot", "expected_sender"),
        [(False, "@owner:localhost"), (True, "@bridge:localhost")],
    )
    async def test_approval_reaction_canonicalizes_only_human_aliases(
        self,
        configured_bot: bool,
        expected_sender: str,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """Approval ownership uses a canonical human requester without remapping bots."""
        owner_id = "@owner:localhost"
        bridge_id = "@bridge:localhost"
        config = self._config_for_storage(tmp_path)
        config.authorization.aliases = {owner_id: [bridge_id]}
        config.bot_accounts = [bridge_id] if configured_bot else []
        runtime_paths = runtime_paths_for(config)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        bot.client = make_matrix_client_mock()
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        event = _reaction_event("✅", "$alias-approval", sender=bridge_id)

        with patch(
            "mindroom.approval.inbound.handle_matrix_approval_action",
            new=AsyncMock(return_value=ApprovalActionResult(consumed=True)),
        ) as handle_matrix_approval_action:
            await _dispatch_reaction(bot, room, event)

        action = handle_matrix_approval_action.await_args.args[0]
        assert action.sender_id == expected_sender

    @pytest.mark.asyncio
    async def test_approval_denial_reply_uses_canonical_human_requester(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """A bridge alias may deny the canonical human requester's pending approval."""
        owner_id = "@owner:localhost"
        bridge_id = "@bridge:localhost"
        config = self._config_for_storage(tmp_path)
        config.authorization.aliases = {owner_id: [bridge_id]}
        runtime_paths = runtime_paths_for(config)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths)
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        event = _approval_reply_event(sender=bridge_id)

        with patch(
            "mindroom.approval.inbound.handle_matrix_approval_action",
            new=AsyncMock(return_value=ApprovalActionResult(consumed=True)),
        ) as handle_matrix_approval_action:
            handled = await maybe_handle_tool_approval_reply(
                room=room,
                event=event,
                config=config,
                runtime_paths=runtime_paths,
                orchestrator=None,
                logger=bot.logger,
                membership_index=bot._runtime_view.agent_reply_memberships,
            )

        assert handled
        action = handle_matrix_approval_action.await_args.args[0]
        assert action.sender_id == owner_id

    @pytest.mark.asyncio
    async def test_reaction_hooks_inherit_thread_for_promoted_plain_reply_target(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """reaction:received hooks should reuse inherited thread membership for promoted plain replies."""
        seen: list[tuple[str, str | None]] = []

        @hook(EVENT_REACTION_RECEIVED)
        async def record_reaction(ctx: ReactionReceivedContext) -> None:
            seen.append((ctx.target_event_id, ctx.thread_id))

        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock()
        bot.client.room_get_event = AsyncMock(
            return_value=nio.RoomGetEventResponse.from_dict(
                {
                    "content": {
                        "body": "bridged plain reply",
                        "msgtype": "m.text",
                        "m.relates_to": {"m.in_reply_to": {"event_id": "$thread-reply"}},
                    },
                    "event_id": "$plain-reply",
                    "sender": "@user:localhost",
                    "origin_server_ts": 1,
                    "room_id": "!test:localhost",
                    "type": "m.room.message",
                },
            ),
        )
        bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
            [_hook_plugin("hooked", [record_reaction])],
        )
        room = MagicMock()
        room.room_id = "!test:localhost"
        room.canonical_alias = None
        event = self._make_handler_event("reaction", sender="@user:localhost", event_id="$reaction")
        event.reacts_to = "$plain-reply"
        event.source = {
            "content": {
                "m.relates_to": {
                    "rel_type": "m.annotation",
                    "event_id": "$plain-reply",
                    "key": "👍",
                },
            },
        }

        install_relation_lookup(bot, threads={"$thread-reply": "$thread-root"})
        with _mock_interactive_claim(bot, None):
            await _dispatch_reaction(bot, room, event)

        assert seen == [("$plain-reply", "$thread-root")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("lookup_result", "thread_id"),
        [("$thread-root", "$thread-root"), (RuntimeError("lookup failed"), None)],
        ids=["found", "lookup_failed"],
    )
    async def test_reaction_hooks_get_the_reacted_to_events_thread_or_none_when_its_lookup_fails(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
        lookup_result: str | Exception,
        thread_id: str | None,
    ) -> None:
        """reaction:received hooks get the target's thread from the dispatch snapshot, or none when its lookup fails."""
        seen: list[tuple[str, str | None]] = []

        @hook(EVENT_REACTION_RECEIVED)
        async def record_reaction(ctx: ReactionReceivedContext) -> None:
            seen.append((ctx.target_event_id, ctx.thread_id))

        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock()
        bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
            [_hook_plugin("hooked", [record_reaction])],
        )
        room = MagicMock()
        room.room_id = "!test:localhost"
        room.canonical_alias = None
        event = self._make_handler_event("reaction", sender="@user:localhost", event_id="$reaction")
        event.reacts_to = "$plain-reply"
        lookup = AsyncMock(side_effect=[lookup_result])

        with (
            patch.object(
                unwrap_extracted_collaborator(bot._conversation_resolver),
                "resolve_related_event_thread_id_dispatch_snapshot_best_effort",
                lookup,
            ),
            _mock_interactive_claim(bot, None),
        ):
            await _dispatch_reaction(bot, room, event)

        lookup.assert_awaited_once_with(room.room_id, "$plain-reply")
        assert seen == [("$plain-reply", thread_id)]

    @pytest.mark.asyncio
    async def test_a_plugin_reload_during_the_thread_lookup_runs_the_reloaded_reaction_hooks(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """reaction:received runs the hooks live when it emits, not the ones a reload replaced during the lookup."""
        ran: list[str] = []

        @hook(EVENT_REACTION_RECEIVED)
        async def before_reload(_ctx: ReactionReceivedContext) -> None:
            ran.append("before")

        @hook(EVENT_REACTION_RECEIVED)
        async def after_reload(_ctx: ReactionReceivedContext) -> None:
            ran.append("after")

        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock()
        hook_state = bot.orchestrator.hook_registry_state
        hook_state.registry = HookRegistry.from_plugins([_hook_plugin("hooked", [before_reload])])

        async def reload_during_lookup(*_args: object) -> str:
            hook_state.registry = HookRegistry.from_plugins([_hook_plugin("hooked", [after_reload])])
            return "$thread-root"

        room = MagicMock()
        room.room_id = "!test:localhost"
        room.canonical_alias = None
        event = self._make_handler_event("reaction", sender="@user:localhost", event_id="$reaction")
        event.reacts_to = "$plain-reply"

        with (
            patch.object(
                unwrap_extracted_collaborator(bot._conversation_resolver),
                "resolve_related_event_thread_id_dispatch_snapshot_best_effort",
                AsyncMock(side_effect=reload_during_lookup),
            ),
            _mock_interactive_claim(bot, None),
        ):
            await _dispatch_reaction(bot, room, event)

        assert ran == ["after"]

    @pytest.mark.asyncio
    async def test_reaction_hooks_inherit_thread_transitively_through_plain_reply_chain(
        self,
        mock_agent_user: AgentMatrixUser,
        tmp_path: Path,
    ) -> None:
        """reaction:received hooks should follow the transitive reply chain to the threaded ancestor."""
        seen: list[tuple[str, str | None]] = []

        @hook(EVENT_REACTION_RECEIVED)
        async def record_reaction(ctx: ReactionReceivedContext) -> None:
            seen.append((ctx.target_event_id, ctx.thread_id))

        config = self._config_for_storage(tmp_path)
        bot = make_test_agent_bot(mock_agent_user, config=config, runtime_paths=runtime_paths_for(config))
        bot.client = make_matrix_client_mock()

        def room_get_event_response(event_id: str, content: dict[str, object]) -> nio.RoomGetEventResponse:
            return nio.RoomGetEventResponse.from_dict(
                {
                    "content": content,
                    "event_id": event_id,
                    "sender": "@user:localhost",
                    "origin_server_ts": 1,
                    "room_id": "!test:localhost",
                    "type": "m.room.message",
                },
            )

        async def fetch_related_event(_room_id: str, event_id: str) -> nio.RoomGetEventResponse:
            if event_id == "$plain-reply-2":
                return room_get_event_response(
                    "$plain-reply-2",
                    {
                        "body": "second bridged plain reply",
                        "msgtype": "m.text",
                        "m.relates_to": {"m.in_reply_to": {"event_id": "$plain-reply-1"}},
                    },
                )
            if event_id == "$plain-reply-1":
                return room_get_event_response(
                    "$plain-reply-1",
                    {
                        "body": "first bridged plain reply",
                        "msgtype": "m.text",
                        "m.relates_to": {"m.in_reply_to": {"event_id": "$thread-reply"}},
                    },
                )
            if event_id == "$thread-reply":
                return room_get_event_response(
                    "$thread-reply",
                    {
                        "body": "thread reply",
                        "msgtype": "m.text",
                        "m.relates_to": {
                            "event_id": "$thread-root",
                            "rel_type": "m.thread",
                        },
                    },
                )
            msg = f"unexpected event lookup: {event_id}"
            raise AssertionError(msg)

        bot.client.room_get_event = AsyncMock(side_effect=fetch_related_event)
        bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
            [_hook_plugin("hooked", [record_reaction])],
        )
        room = MagicMock()
        room.room_id = "!test:localhost"
        room.canonical_alias = None
        event = self._make_handler_event("reaction", sender="@user:localhost", event_id="$reaction")
        event.reacts_to = "$plain-reply-2"
        event.source = {
            "content": {
                "m.relates_to": {
                    "rel_type": "m.annotation",
                    "event_id": "$plain-reply-2",
                    "key": "👍",
                },
            },
        }

        with _mock_interactive_claim(bot, None):
            await _dispatch_reaction(bot, room, event)

        assert seen == [("$plain-reply-2", "$thread-root")]
