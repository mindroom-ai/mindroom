"""Apply the same waiting-notice policy to text, media, and prepared voice."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Protocol

from mindroom.background_tasks import create_background_task
from mindroom.coalescing.batch import PendingEvent
from mindroom.coalescing.policy import submission_marker
from mindroom.constants import VOICE_RAW_AUDIO_FALLBACK_KEY
from mindroom.dispatch_recovery_context import turn_dispatch_recovery_active
from mindroom.dispatch_source import VOICE_SOURCE_KIND
from mindroom.thread_utils import message_mention_addressing, sender_visible_mention_members

if TYPE_CHECKING:
    import nio

    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.constants import RuntimePaths
    from mindroom.conversation_resolver import ConversationResolver
    from mindroom.delivery_gateway import DeliveryGateway
    from mindroom.dispatch_handoff import PreparedIngress
    from mindroom.hooks.context import MessageEnvelope
    from mindroom.matrix.identity import MatrixID
    from mindroom.message_target import MessageTarget
    from mindroom.response_runner import ResponseRunner
    from mindroom.thread_utils import RoomMentionAnalysis
    from mindroom.turn_policy import TurnPolicy
    from mindroom.turns.facts import IngressFacts

__all__ = ["message_addressing", "pending_ingress_event", "prepare_waiting_notice", "refresh_waiting_notice"]


class _WaitingNoticeSupport(Protocol):
    """Collaborators that decide and publish waiting notices."""

    @property
    def matrix_id(self) -> MatrixID: ...

    @property
    def runtime_paths(self) -> RuntimePaths: ...

    @property
    def resolver(self) -> ConversationResolver: ...

    @property
    def turn_policy(self) -> TurnPolicy: ...

    @property
    def runtime(self) -> BotRuntimeView: ...

    @property
    def response_runner(self) -> ResponseRunner: ...

    @property
    def delivery_gateway(self) -> DeliveryGateway: ...


def message_addressing(
    support: _WaitingNoticeSupport,
    room: nio.MatrixRoom,
    source: dict,
    facts: IngressFacts,
) -> tuple[RoomMentionAnalysis, bool | None, bool]:
    """Freeze room-relative eligibility and any sender-visible off-room address at ingress."""
    analysis, addressing = message_mention_addressing(
        source,
        support.matrix_id,
        support.runtime.config,
        support.runtime_paths,
        room=room,
        requester_user_id=facts.run_requester_id,
        membership_index=support.runtime.agent_reply_memberships,
        trust_skip_mentions=facts.sender_is_managed,
    )

    off_room_address = bool(
        addressing is None
        and analysis.unjoined_mentioned_agents
        and not facts.acts_for_requester
        and sender_visible_mention_members(
            analysis.unjoined_mentioned_agents,
            (),
            facts.run_requester_id,
            support.runtime.config,
            support.runtime_paths,
            support.runtime.agent_reply_memberships,
            room_id=room.room_id,
            answering_agent=support.matrix_id,
        ),
    )
    return analysis, addressing, off_room_address


def pending_ingress_event(
    support: _WaitingNoticeSupport,
    room: nio.MatrixRoom,
    event: PreparedIngress,
    facts: IngressFacts,
) -> PendingEvent:
    """Freeze the address for the queue without relabeling an ordinary room message."""
    source = event.source
    if event.raw_event is not None and isinstance(content := source.get("content"), dict):
        # Use the prepared media caption rather than the raw body, which may be a filename.
        source = {**source, "content": {**content, "body": event.body}}
    analysis, addressing, off_room_address = message_addressing(support, room, source, facts)
    return PendingEvent(
        event=replace(
            event,
            turn_dispatch_recovery=turn_dispatch_recovery_active(),
            for_another_participant=addressing,
        ),
        room=room,
        facts=facts,
        mention_analysis=analysis,
        off_room_address=off_room_address,
    )


def prepare_waiting_notice(
    support: _WaitingNoticeSupport,
    pending: PendingEvent,
    target: MessageTarget,
    *,
    check_handoff: bool = False,
) -> bool:
    """Defer a marked notice to the gate; voice can check handoff eligibility without signaling."""
    marker = submission_marker(pending)
    if marker is None:
        return refresh_waiting_notice(support, pending, pending, target=target)
    if marker.more:
        return False
    pending.refresh_submission_notice = partial(refresh_waiting_notice, support, target=target)
    return check_handoff and refresh_waiting_notice(support, pending, pending, target=target, publish=False)


def refresh_waiting_notice(
    support: _WaitingNoticeSupport,
    pending: PendingEvent,
    address: PendingEvent,
    *,
    target: MessageTarget,
    publish: bool = True,
) -> bool:
    """Signal the send using its effective address but only the final part's mode and judgeable text."""
    event, facts = pending.event, pending.facts
    envelope = support.resolver.build_envelope(event=event, facts=facts, target=target)
    conversations = support.response_runner.lifecycle_coordinator
    mode = facts.mid_turn_mode(event)
    notice = pending.notice
    marked = submission_marker(pending) is not None
    if support.turn_policy.not_for_this_agent(
        pending.room,
        address.event.source,
        target,
        envelope,
        steering=conversations.is_requester_steer(envelope, mode),
        analysis=address.mention_analysis,
        off_room_address=address.off_room_address,
    ):
        if publish and notice is not None:
            if notice.active and not marked:
                notice.release()
                pending.notice = None
            else:
                # Keep held notices and marked sends' existing stops through another edit.
                notice.hide_for_other_agent()
        return False
    if not publish:
        return True
    voice = facts.source_kind == VOICE_SOURCE_KIND
    transcribed = voice and event.source["content"].get(VOICE_RAW_AUDIO_FALLBACK_KEY) is not True
    mentions_nobody = address.event.for_another_participant is None and (not voice or transcribed)
    transcript = event.body if transcribed else None
    if notice is None:
        pending.notice = conversations.reserve_waiting_human_message(
            target=target,
            response_envelope=envelope,
            mentions_nobody=mentions_nobody,
            transcript=transcript,
            mode=mode,
            visible_event_ids=facts.routed_event_ids or None,
            off_room_address=address.off_room_address,
        )
    else:
        notice.update(
            envelope,
            mentions_nobody=mentions_nobody,
            transcript=transcript,
            off_room_address=address.off_room_address,
        )
    _mark_waiting_for_approval(support, envelope)
    return True


def _mark_waiting_for_approval(
    support: _WaitingNoticeSupport,
    envelope: MessageEnvelope,
) -> None:
    """React ⏳ to a human message that waits because a pending approval holds its conversation.

    Ingress calls it only for a message this agent may answer (`TurnPolicy.not_for_this_agent`).
    """
    target = envelope.target
    if not envelope.origin.may_answer_interactive_prompt:
        return
    if not support.response_runner.lifecycle_coordinator.approval_holds(target.room_id, target.resolved_thread_id):
        return
    create_background_task(
        support.delivery_gateway.send_judgment_reaction(
            turn_id=envelope.source_event_id,
            room_id=target.room_id,
            event_id=envelope.source_event_id,
            key="⏳",
            kind="approval_wait",
        ),
        name=f"approval_wait_reaction_{envelope.source_event_id}",
        owner=support.runtime,
    )
