"""Admit one voice message: fix its conversation, then make it ready behind its sender's lane."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from uuid import NAMESPACE_URL, uuid5

from mindroom.ai_policy import AIPolicyError
from mindroom.coalescing.batch import PendingEvent, requester_coalescing_key
from mindroom.coalescing.cleanup import ReadyPendingEvent
from mindroom.coalescing.ingress_lanes import IngressRetryError
from mindroom.coalescing.policy import submission_marker_from_source
from mindroom.config.resolution import memory_plugin_selectors
from mindroom.constants import VOICE_RAW_AUDIO_FALLBACK_KEY, VOICE_STT_POLICY_BLOCKED_MESSAGE
from mindroom.delivery_gateway import SendTextRequest
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.dispatch_recovery_context import turn_dispatch_recovery_active
from mindroom.matrix.guarded_rooms import send_refused
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.mid_turn import mid_turn_mode
from mindroom.thread_utils import mentions_another_participant
from mindroom.turns.queued_notice import mark_waiting_for_approval

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    import nio
    import structlog

    from mindroom.active_runs import ActiveRunPublisher
    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.coalescing.ingress_ticket import IngressTicket
    from mindroom.constants import RuntimePaths
    from mindroom.conversation_resolver import ConversationResolver
    from mindroom.delivery_gateway import DeliveryGateway
    from mindroom.matrix.identity import MatrixID
    from mindroom.matrix.media import AudioMessageEvent
    from mindroom.message_target import MessageTarget
    from mindroom.response_runner import ResponseRunner
    from mindroom.timing import DispatchPipelineTiming
    from mindroom.turn_policy import TurnPolicy
    from mindroom.turns.facts import IngressFacts
    from mindroom.voice.readiness import VoiceReadiness

__all__ = ["VoiceIngress", "VoiceIngressDeps"]

_VOICE_HANDOFF_GRACE_SECONDS = 3.0


def _allow_active_run(_room_id: str) -> bool:
    return True


@dataclass(frozen=True)
class VoiceIngressDeps:
    """Collaborators needed to admit voice messages."""

    runtime: BotRuntimeView
    logger: structlog.stdlib.BoundLogger
    runtime_paths: RuntimePaths
    matrix_id: MatrixID
    resolver: ConversationResolver
    response_runner: ResponseRunner
    delivery_gateway: DeliveryGateway
    readiness: VoiceReadiness
    turn_policy: TurnPolicy
    room_send_guard: Callable[[str], AbstractContextManager[None]]
    active_runs: ActiveRunPublisher | None = None
    can_publish_active_run: Callable[[str], bool] = _allow_active_run


@dataclass
class VoiceIngress:
    """Own one voice message from its prechecked callback to a ready event its lane hands the gate."""

    deps: VoiceIngressDeps

    async def admit(
        self,
        room: nio.MatrixRoom,
        event: AudioMessageEvent,
        facts: IngressFacts,
        *,
        dispatch_timing: DispatchPipelineTiming | None,
        ticket: IngressTicket,
    ) -> TurnDispatchOutcome:
        """Resolve the audio conversation key once, then defer voice normalization.

        Raises ``RelatedEventUnavailableError`` when the message's relation target cannot be read.
        """
        prepared = await self.deps.readiness.prepared_source(event.event_id)
        coalescing_thread_id = (
            prepared.coalescing_thread_id
            if prepared is not None
            else await self.deps.resolver.coalescing_thread_id(room, event)
        )
        voice_target = self.deps.resolver.build_message_target(
            room_id=room.room_id,
            thread_id=coalescing_thread_id,
            reply_to_event_id=event.event_id,
            event_source=event.source,
        )
        if prepared is not None:
            voice_target = voice_target.with_thread_root(prepared.thread_id)
        admission_key = requester_coalescing_key(room.room_id, coalescing_thread_id, facts.lane_requester_id)
        marker = submission_marker_from_source(event.source)

        ready_task = asyncio.create_task(
            self._ready_voice_event(
                room=room,
                event=event,
                facts=facts,
                voice_target=voice_target,
                coalescing_thread_id=coalescing_thread_id,
                dispatch_timing=dispatch_timing,
                already_prepared=prepared is not None,
            ),
            name=f"voice_ready:{room.room_id}:{event.event_id}",
        )
        ticket.admit_ready(
            admission_key,
            ready_task,
            source_event_id=event.event_id,
            submission_id=marker.submission_id if marker is not None else None,
        )
        return TurnDispatchOutcome.DEFERRED

    def _allows_transcription_progress(
        self,
        room: nio.MatrixRoom,
        event: AudioMessageEvent,
        facts: IngressFacts,
        target: MessageTarget,
    ) -> bool:
        if not memory_plugin_selectors(self.deps.runtime.config):
            return True
        members = self.deps.turn_policy.possible_reply_members(room, facts.run_requester_id)
        return bool(members) and self.deps.response_runner.allows_pre_final_progress(
            self.deps.resolver.build_envelope(event=event, facts=facts, target=target),
            members,
        )

    async def _ready_voice_event(
        self,
        *,
        room: nio.MatrixRoom,
        event: AudioMessageEvent,
        facts: IngressFacts,
        voice_target: MessageTarget,
        coalescing_thread_id: str | None,
        dispatch_timing: DispatchPipelineTiming | None,
        already_prepared: bool = False,
    ) -> ReadyPendingEvent | None:
        """Normalize a raw voice event after its conversation key is fixed; its lane holds the turn claim."""
        queued_notice_reservation = None
        try:
            config = self.deps.runtime.config
            lease_cm = (
                self.deps.active_runs.track(room.room_id, voice_target.resolved_thread_id)
                if (
                    self.deps.active_runs is not None
                    and not already_prepared
                    and config.voice.enabled
                    and self.deps.can_publish_active_run(room.room_id)
                    and self._allows_transcription_progress(room, event, facts, voice_target)
                )
                else nullcontext()
            )
            async with lease_cm as lease:
                normalized_event = await self.deps.readiness.prepare(
                    room=room,
                    event=event,
                    target=voice_target,
                    coalescing_thread_id=coalescing_thread_id,
                    dispatch_timing=dispatch_timing,
                )
                envelope = self.deps.resolver.build_envelope(event=normalized_event, facts=facts, target=voice_target)
                may_be_for_me = not self.deps.turn_policy.not_for_this_agent(
                    room,
                    normalized_event.source,
                    voice_target,
                    envelope,
                )
                for_another_participant = mentions_another_participant(
                    normalized_event.source,
                    self.deps.matrix_id,
                    self.deps.runtime.config,
                    self.deps.runtime_paths,
                    room=room,
                    requester_user_id=envelope.requester_id,
                    membership_index=self.deps.runtime.agent_reply_memberships,
                    trust_skip_mentions=facts.sender_is_managed,
                )
                # A running response hears of a voice message only once it is transcribed, so its judge reads the
                # transcript. Without one, what the message says and whom it mentions stay unknown.
                transcribed = normalized_event.source["content"].get(VOICE_RAW_AUDIO_FALLBACK_KEY) is not True
                if may_be_for_me:
                    conversations = self.deps.response_runner.lifecycle_coordinator
                    queued_notice_reservation = conversations.reserve_waiting_human_message(
                        target=voice_target,
                        response_envelope=envelope,
                        mentions_nobody=transcribed and for_another_participant is None,
                        transcript=normalized_event.body if transcribed else None,
                        mode=mid_turn_mode(event.source.get("content")),
                    )
                ready = ReadyPendingEvent(
                    pending_event=PendingEvent(
                        event=replace(
                            normalized_event,
                            turn_dispatch_recovery=turn_dispatch_recovery_active(),
                            for_another_participant=for_another_participant,
                        ),
                        room=room,
                        facts=facts,
                        notice=queued_notice_reservation,
                    ),
                )
                if lease is not None and may_be_for_me:
                    lease.release_delay_seconds = _VOICE_HANDOFF_GRACE_SECONDS
        except AIPolicyError:
            # Unlike the approval-wait reaction, this notice must not go straight to a contact room.
            with self.deps.room_send_guard(room.room_id):
                await self._notice_policy_block(room, event, facts, voice_target)
            return None
        except IngressRetryError:
            raise
        except Exception as exc:
            self.deps.logger.exception(
                "Voice dispatch metadata failed; deferring this voice turn",
                event_id=event.event_id,
                room_id=room.room_id,
            )
            raise IngressRetryError from exc
        else:
            # The ready event owns its queued notice from here.
            queued_notice_reservation = None
            if may_be_for_me:
                mark_waiting_for_approval(self.deps, voice_target, envelope)
            return ready
        finally:
            if queued_notice_reservation is not None:
                queued_notice_reservation.release()

    async def _notice_policy_block(
        self,
        room: nio.MatrixRoom,
        event: AudioMessageEvent,
        facts: IngressFacts,
        target: MessageTarget,
    ) -> None:
        if send_refused(target.room_id):
            return
        envelope = self.deps.resolver.build_envelope(event=event, facts=facts, target=target)
        if self.deps.turn_policy.not_for_this_agent(room, event.source, target, envelope):
            return
        journal = self.deps.runtime.orchestrator.event_journal_store()
        owner = self.deps.matrix_id.full_id
        room_id, source_event_id = target.room_id, event.event_id
        if await journal.claim_room_event(room_id, source_event_id, "voice_policy_blocked", owner) != owner:
            return
        notice_id = await self.deps.delivery_gateway.send_text(
            SendTextRequest(
                provenance=UNRESTRICTED_OUTPUT,
                target=target,
                response_text=f"Audio wasn't processed because {VOICE_STT_POLICY_BLOCKED_MESSAGE}",
                skip_mentions=True,
                extra_content={"msgtype": "m.notice"},
                # A retry after a lost acknowledgement resends the same Matrix transaction.
                transaction_id=str(uuid5(NAMESPACE_URL, f"mindroom-voice-policy-blocked:{room_id}:{source_event_id}")),
            ),
        )
        if notice_id is None:
            raise IngressRetryError
