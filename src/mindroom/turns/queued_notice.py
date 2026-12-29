"""Apply the same waiting-notice policy to text, media, and prepared voice."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Protocol

from mindroom.background_tasks import create_background_task
from mindroom.coalescing.policy import submission_marker
from mindroom.constants import VOICE_RAW_AUDIO_FALLBACK_KEY
from mindroom.dispatch_source import VOICE_SOURCE_KIND

if TYPE_CHECKING:
    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.coalescing.batch import PendingEvent
    from mindroom.conversation_resolver import ConversationResolver
    from mindroom.delivery_gateway import DeliveryGateway
    from mindroom.hooks.context import MessageEnvelope
    from mindroom.message_target import MessageTarget
    from mindroom.response_runner import ResponseRunner
    from mindroom.turn_policy import TurnPolicy

__all__ = ["prepare_waiting_notice", "refresh_waiting_notice"]


class _WaitingNoticeSupport(Protocol):
    """Collaborators that decide and publish waiting notices."""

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


def prepare_waiting_notice(support: _WaitingNoticeSupport, pending: PendingEvent, target: MessageTarget) -> bool:
    """Signal an unmarked message now; let the gate signal a marked close after the lane delivers it."""
    marker = submission_marker(pending)
    if marker is None:
        return refresh_waiting_notice(support, pending, pending, target=target)
    if not marker.more:
        pending.refresh_submission_notice = partial(refresh_waiting_notice, support, target=target)
    return False


def refresh_waiting_notice(
    support: _WaitingNoticeSupport,
    pending: PendingEvent,
    address: PendingEvent,
    *,
    target: MessageTarget,
) -> bool:
    """Signal the send using its effective address but only the final part's mode and judgeable text."""
    event, facts = pending.event, pending.facts
    envelope = support.resolver.build_envelope(event=event, facts=facts, target=target)
    conversations = support.response_runner.lifecycle_coordinator
    mode = facts.mid_turn_mode(event)
    notice = pending.notice
    if support.turn_policy.not_for_this_agent(
        pending.room,
        address.event.source,
        target,
        envelope,
        steering=conversations.is_requester_steer(envelope, mode),
    ):
        if notice is not None:
            if notice.active:
                notice.release()
                pending.notice = None
            else:
                # Keep the held handle so a later edit cannot re-arm it.
                notice.hide_for_other_agent()
        return False
    voice = facts.source_kind == VOICE_SOURCE_KIND
    transcribed = voice and event.source["content"].get(VOICE_RAW_AUDIO_FALLBACK_KEY) is not True
    mentions_nobody = address.event.for_another_participant is None and (not voice or transcribed)
    if notice is None:
        pending.notice = conversations.reserve_waiting_human_message(
            target=target,
            response_envelope=envelope,
            mentions_nobody=mentions_nobody,
            transcript=event.body if transcribed else None,
            mode=mode,
            visible_event_ids=facts.routed_event_ids or None,
        )
    else:
        notice.update(envelope, mentions_nobody=mentions_nobody)
    _mark_waiting_for_approval(support, target, envelope)
    return True


def _mark_waiting_for_approval(
    support: _WaitingNoticeSupport,
    target: MessageTarget,
    envelope: MessageEnvelope,
) -> None:
    """React ⏳ to a human message that waits because a pending approval holds its conversation.

    Ingress calls it only for a message this agent may answer (`TurnPolicy.not_for_this_agent`).
    """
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
