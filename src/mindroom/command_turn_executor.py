"""Durable execution and recovery for explicit command turns."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

from mindroom.command_registry import command_has_side_effects
from mindroom.commands.handler import CommandHandlerContext, handle_command
from mindroom.commands.parsing import CommandType
from mindroom.inbound_turn_normalizer import TextNormalizationRequest
from mindroom.matrix.guarded_rooms import send_refused
from mindroom.model_selection import model_selection_names_runtime, model_selection_targets_other_runtime
from mindroom.steward_duties import (
    put_room_state_as_steward,
    room_state_response_as_steward,
    steward_may_write_state,
)
from mindroom.tool_system.plugins import config_plugins
from mindroom.turn_record import canonicalize_turn_record

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import nio
    import structlog

    from mindroom.commands.parsing import Command
    from mindroom.constants import RuntimePaths
    from mindroom.desktop.identity import DesktopControllerIdentity
    from mindroom.dispatch_handoff import PreparedIngress
    from mindroom.event_journal.replies import AppliedTransition
    from mindroom.inbound_turn_normalizer import InboundTurnNormalizer
    from mindroom.message_target import MessageTarget
    from mindroom.model_selection import CommandResultContent
    from mindroom.runtime_protocols import SupportsClientConfigOrchestrator
    from mindroom.tool_system.plugins import ConfigPlugins
    from mindroom.turn_policy import PreparedDispatch, TurnPolicy
    from mindroom.turn_record import TurnRecord
    from mindroom.turn_store import TurnStore
    from mindroom.visible_response_reconciliation import VisibleResponseReconciler

__all__ = ["CommandTurnExecutor", "CommandTurnExecutorDeps"]

_UNCERTAIN_COMMAND_RESULT = (
    "⚠️ This command was interrupted after execution began, so its outcome is uncertain. "
    "Inspect the current state before retrying it."
)


@dataclass(frozen=True)
class CommandTurnExecutorDeps:
    """Collaborators for command execution and durable recovery."""

    runtime: SupportsClientConfigOrchestrator
    logger: structlog.stdlib.BoundLogger
    runtime_paths: RuntimePaths
    agent_name: str
    normalizer: InboundTurnNormalizer
    turn_policy: TurnPolicy
    turn_store: TurnStore
    visible_responses: VisibleResponseReconciler
    recover_config_confirmation_setup: Callable[[str, str], Awaitable[bool]]
    controller_identity: Callable[[str], DesktopControllerIdentity]
    receipt_order: Callable[[], Awaitable[int]]


@dataclass
class CommandTurnExecutor:
    """Own the durable command journal from admission through visible settlement."""

    deps: CommandTurnExecutorDeps
    _model_command_locks: WeakValueDictionary[tuple[str, str | None], asyncio.Lock] = field(
        default_factory=WeakValueDictionary,
    )

    def _client(self) -> nio.AsyncClient:
        client = self.deps.runtime.client
        if client is None:
            msg = "Matrix client is not ready for command execution"
            raise RuntimeError(msg)
        return client

    async def execute(
        self,
        room: nio.MatrixRoom,
        event: PreparedIngress,
        requester_user_id: str,
        command: Command,
        *,
        target: MessageTarget,
        handled_turn: TurnRecord,
        acts_for_requester: bool,
        plugins: ConfigPlugins | None = None,
        contact_owner_substituted: bool = False,
        has_turn_restrictions: bool = False,
    ) -> None:
        """Run one explicit command under its durable turn journal.

        ``acts_for_requester`` says the requester differs from the sender. Contact owner substitution is not delegation.
        """
        lock: asyncio.Lock | nullcontext[None] = nullcontext()
        if command.type is CommandType.MODEL:
            # Keep a strong local reference while waiting. Text and structured
            # model commands share the same order across requester ingress lanes.
            lock = self._model_command_locks.setdefault((room.room_id, target.resolved_thread_id), asyncio.Lock())
        async with lock:
            await self._execute(
                room,
                event,
                requester_user_id,
                command,
                target=target,
                handled_turn=handled_turn,
                acts_for_requester=acts_for_requester,
                plugins=plugins,
                contact_owner_substituted=contact_owner_substituted,
                has_turn_restrictions=has_turn_restrictions,
            )

    async def resume(self, source_event_id: str) -> None:
        """Deliver what a started command's stored turn holds, without its text, its type or another execution.

        One that only committed its answer is left to the outbox, which owns that delivery.
        """
        stored = await self.deps.turn_store.get_turn_record(source_event_id)
        assert stored is not None, "a command records its turn before it starts"
        assert stored.requester_id is not None
        assert stored.conversation_target is not None
        target = stored.conversation_target
        command_turn, recovered_response_event_id = await self.deps.visible_responses.prepare_visible_delivery_turn(
            stored,
            requester_id=stored.requester_id,
            target=target,
        )
        if command_turn is not None:
            await self._deliver_checkpointed_result(
                command_turn,
                target=target,
                recovered_response_event_id=recovered_response_event_id,
            )

    async def _execute(
        self,
        room: nio.MatrixRoom,
        event: PreparedIngress,
        requester_user_id: str,
        command: Command,
        *,
        target: MessageTarget,
        handled_turn: TurnRecord,
        acts_for_requester: bool,
        plugins: ConfigPlugins | None,
        contact_owner_substituted: bool,
        has_turn_restrictions: bool,
    ) -> None:
        """Execute after target ownership and any model command ordering barrier."""
        event = await self.deps.normalizer.resolve_text_event(
            TextNormalizationRequest(event=event),
        )
        command_turn, recovered_response_event_id = await self.deps.visible_responses.prepare_visible_delivery_turn(
            handled_turn,
            requester_id=requester_user_id,
            target=target,
        )
        if command_turn is None:
            return
        if command.type is CommandType.PLUGIN and (contact_owner_substituted or send_refused(room.room_id)):
            # Refuse before a checkpoint or outbox write can commit an unapproved reply.
            self.deps.logger.info("plugin_command_refused_for_contact", room_id=room.room_id, event_id=event.event_id)
            await self.deps.turn_store.record_turn(canonicalize_turn_record(command_turn, completed=True))
            return
        if await self._recover_visible_response(
            room_id=room.room_id,
            command_type=command.type,
            command_turn=command_turn,
            response_event_id=recovered_response_event_id,
        ) or await self._deliver_checkpointed_result(
            command_turn,
            target=target,
            recovered_response_event_id=recovered_response_event_id,
        ):
            return
        config = self.deps.runtime.config
        plugins = plugins if plugins is not None else config_plugins(config, self.deps.runtime_paths)
        if command_has_side_effects(command, plugins.commands):
            command_turn = await self._persist_checkpoint(command_turn)
        active_command_turn = command_turn

        async def send_response(response_text: str) -> str | None:
            return await self.deps.visible_responses.deliver_recoverable_text(
                active_command_turn,
                target=target,
                response_text=active_command_turn.command_result_text or response_text,
                recovered_response_event_id=recovered_response_event_id,
                skip_mentions=True,
            )

        async def record_command_result(
            response_text: str,
            *,
            extra_content: CommandResultContent | None = None,
        ) -> None:
            nonlocal active_command_turn
            active_command_turn = await self._persist_checkpoint(
                active_command_turn,
                command_result_text=response_text,
                command_result_extra_content=extra_content,
            )

        async def record_command_turn(response_event_id: str) -> None:
            await self.deps.turn_store.record_responded_turn(
                canonicalize_turn_record(active_command_turn, response_event_id=response_event_id),
            )

        orchestrator = self.deps.runtime.orchestrator

        async def admit_compaction(name: str, target: MessageTarget, requester_id: str) -> bool:
            bot = orchestrator.agent_bots.get(name)
            return bot is not None and await bot.admit_compaction(target, requester_id)

        context = CommandHandlerContext(
            receipt_order=await self.deps.receipt_order() if command.type is CommandType.GOAL else None,
            after_goal_stop=self._after_goal_stop,
            goals=orchestrator.event_journal_store().goals if command.type is CommandType.GOAL else None,
            client=self._client(),
            config=config,
            runtime_paths=self.deps.runtime_paths,
            logger=self.deps.logger,
            stable_target=target,
            record_handled_turn=record_command_turn,
            record_command_result=record_command_result,
            send_response=send_response,
            reload_plugins=lambda: orchestrator.reload_plugins_now(source="command"),
            responder_candidates_for_room=self.deps.turn_policy.responder_candidates_for_room,
            controller_identity=self.deps.controller_identity,
            agent_reply_memberships=self.deps.runtime.agent_reply_memberships,
            scheduled_tasks=orchestrator.scheduled_tasks,
            put_room_state=partial(put_room_state_as_steward, orchestrator.room_steward),
            room_state_response=partial(room_state_response_as_steward, orchestrator.room_steward),
            steward_may_write_state=partial(steward_may_write_state, orchestrator.room_steward),
            budget_monitor=orchestrator.budgets,
            workflow_engine=orchestrator.workflow_engine,
            admit_compaction=admit_compaction,
            plugins=plugins,
            current_config=lambda: self.deps.runtime.config,
            applied_desktop_share_config=orchestrator.applied_config,
            agent_name=self.deps.agent_name,
        )
        delivered = await handle_command(
            context=context,
            room=room,
            event=event,
            command=command,
            requester_user_id=requester_user_id,
            acts_for_requester=acts_for_requester,
            contact_owner_substituted=contact_owner_substituted,
            has_turn_restrictions=has_turn_restrictions,
        )
        if not delivered:
            await self.deps.turn_store.record_turn(canonicalize_turn_record(active_command_turn, completed=True))

    async def _after_goal_stop(self, owner: str, stopped: AppliedTransition) -> None:
        if bot := self.deps.runtime.orchestrator.agent_bots.get(owner):
            await bot.after_goal_stop(stopped)

    async def _recover_visible_response(
        self,
        *,
        room_id: str,
        command_type: CommandType,
        command_turn: TurnRecord,
        response_event_id: str | None,
    ) -> bool:
        if response_event_id is None:
            return False
        if command_type is CommandType.CONFIG and not await self.deps.recover_config_confirmation_setup(
            room_id,
            response_event_id,
        ):
            return False
        await self.deps.turn_store.record_responded_turn(
            canonicalize_turn_record(command_turn, response_event_id=response_event_id),
            room_id=room_id,
        )
        return True

    async def _persist_checkpoint(
        self,
        command_turn: TurnRecord,
        *,
        command_result_text: str | None = None,
        command_result_extra_content: CommandResultContent | None = None,
    ) -> TurnRecord:
        persisted_turn = await self.deps.turn_store.record_command_checkpoint(
            command_turn,
            result_text=command_result_text,
            result_extra_content=command_result_extra_content,
        )
        if persisted_turn is None:
            msg = "Failed to persist pending command checkpoint"
            raise RuntimeError(msg)
        return persisted_turn

    async def _deliver_checkpointed_result(
        self,
        command_turn: TurnRecord,
        *,
        target: MessageTarget,
        recovered_response_event_id: str | None,
    ) -> bool:
        """Deliver a started command's saved result, or that its outcome is uncertain; return whether it had started."""
        if not command_turn.command_execution_started:
            return False
        if command_turn.command_result_text is None:
            command_turn = await self._persist_checkpoint(
                command_turn,
                command_result_text=_UNCERTAIN_COMMAND_RESULT,
            )
        assert command_turn.command_result_text is not None
        response_event_id = await self.deps.visible_responses.deliver_recoverable_text(
            command_turn,
            target=target,
            response_text=command_turn.command_result_text,
            # The same turn as the live send above, deliberately. A resumed
            # command reaches the room through whichever of the two paths runs
            # first, so both must key the same outbox row: whichever loses the
            # race finds the answer already acknowledged instead of sending it
            # a second time.
            recovered_response_event_id=recovered_response_event_id,
            skip_mentions=True,
        )
        await self.deps.turn_store.record_responded_turn(
            canonicalize_turn_record(command_turn, response_event_id=response_event_id),
        )
        return True

    async def execute_if_owned(
        self,
        room: nio.MatrixRoom,
        event: PreparedIngress,
        requester_user_id: str,
        command: Command,
        *,
        dispatch: PreparedDispatch,
        handled_turn: TurnRecord,
        acts_for_requester: bool,
        contact_owner_substituted: bool,
        has_turn_restrictions: bool,
        plugins: ConfigPlugins | None = None,
    ) -> bool:
        """Execute only on the bot that owns this command response."""
        client = self._client()
        content = event.source.get("content", {})
        is_model = command.type is CommandType.MODEL
        if is_model and model_selection_targets_other_runtime(content, client.user_id, client.device_id):
            return False
        # A model selection names the device that answered its discovery: that bot runs it, under the command's claim.
        if not await self.deps.turn_policy.aims_command_at_me(
            room,
            dispatch.requester_user_id,
            command,
            dispatch.context.all_mentioned_agents,
            dispatch.context.planning_thread_history,
            source_event_id=event.event_id,
            names_me=is_model and model_selection_names_runtime(content, client.user_id),
        ):
            return False
        await self.execute(
            room=room,
            event=event,
            requester_user_id=requester_user_id,
            command=command,
            target=dispatch.target,
            handled_turn=handled_turn,
            acts_for_requester=acts_for_requester,
            plugins=plugins,
            contact_owner_substituted=contact_owner_substituted,
            has_turn_restrictions=has_turn_restrictions,
        )
        return True
