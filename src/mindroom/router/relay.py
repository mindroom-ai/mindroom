"""Routing a turn that names nobody: the room's steward selects a responder and sends it a hidden route event."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Literal, Protocol

from mindroom.attachments.ids import merge_attachment_ids
from mindroom.attachments.storage import parse_attachment_ids_from_event_source
from mindroom.constants import (
    ATTACHMENT_IDS_KEY,
    AUTOMATION_ORIGIN_KEY,
    HOOK_SOURCE_KEY,
    MID_TURN_MODE_KEY,
    ORIGINAL_SENDER_KEY,
    PER_FIRE_THREAD_ROOT_EVENT_ID_KEY,
    PER_FIRE_THREAD_ROOT_KEY,
    SOURCE_KIND_KEY,
    VOICE_RAW_AUDIO_FALLBACK_KEY,
)
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_source import (
    SCHEDULED_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    automation_origin_from_content,
    content_owns_per_fire_thread_root,
    is_silent_wake_content,
    scheduled_task_id_from_content,
    source_kind_from_content,
)
from mindroom.entity_resolution import entity_identity_registry
from mindroom.logging_config import bound_log_context
from mindroom.matrix.media import is_matrix_media_dispatch_event
from mindroom.matrix.message_content import MXC_TEXT_MAX_BYTES
from mindroom.matrix.room_history_reads import UnresolvedOpaqueRoomHistoryError
from mindroom.matrix.source_provenance import TurnSource
from mindroom.matrix_content_keys import (
    ROUTE_DISPOSITION_KEY,
    SCHEDULED_TASK_ID_KEY,
    SILENT_SCHEDULE_CLEARTEXT_KEY,
    SILENT_SCHEDULE_RUN_CONTENT_KEY,
    SUPPRESS_PUSH_KEY,
)
from mindroom.mid_turn import MidTurnMode
from mindroom.router.route_event import build_route_content
from mindroom.routing import suggest_responder_for_message
from mindroom.routing_judgment import ResponderSelection, judge_thread_responder
from mindroom.teams.formation import TeamOutcome
from mindroom.thread_utils import (
    get_agents_in_thread,
    get_last_thread_responder,
    has_multiple_non_agent_users_in_thread,
)
from mindroom.tool_system.runtime_context import live_config_context
from mindroom.turn_origin import original_sender_for_router_relay
from mindroom.turn_policy import ResponseAction
from mindroom.turn_record import TurnRecord, canonicalize_turn_record

if TYPE_CHECKING:
    from collections.abc import Sequence

    import nio
    from structlog.stdlib import BoundLogger

    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.constants import RuntimePaths
    from mindroom.conversation_resolver import ConversationResolver
    from mindroom.delivery_gateway import DeliveryGateway
    from mindroom.dispatch_handoff import DispatchEvent, MediaDispatchEvent
    from mindroom.inbound_turn_normalizer import InboundTurnNormalizer
    from mindroom.ingress_validation import IngressValidator
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.matrix.identity import MatrixID
    from mindroom.turn_policy import TurnPolicy
    from mindroom.turn_restrictions import TurnRestrictions
    from mindroom.turn_store import TurnStore
    from mindroom.visible_response_reconciliation import VisibleResponseReconciler

__all__ = ["execute_router_relay"]


class _RouterRelaySupport(Protocol):
    """Collaborators required by router relay execution."""

    @property
    def runtime(self) -> BotRuntimeView: ...

    @property
    def runtime_paths(self) -> RuntimePaths: ...

    @property
    def logger(self) -> BoundLogger: ...

    @property
    def agent_name(self) -> str: ...

    @property
    def turn_policy(self) -> TurnPolicy: ...

    @property
    def ingress(self) -> IngressValidator: ...

    @property
    def resolver(self) -> ConversationResolver: ...

    @property
    def turn_store(self) -> TurnStore: ...

    @property
    def visible_responses(self) -> VisibleResponseReconciler: ...

    @property
    def delivery_gateway(self) -> DeliveryGateway: ...

    @property
    def normalizer(self) -> InboundTurnNormalizer: ...


async def _select_responder(
    deps: _RouterRelaySupport,
    room: nio.MatrixRoom,
    event: DispatchEvent,
    thread_history: Sequence[ResolvedVisibleMessage],
    responder_candidates: list[MatrixID],
    thread_id: str | None,
    message: str | None,
    requester_user_id: str,
    *,
    fixed_reply: bool,
    command_event_ids: frozenset[str],
    current_source_ids: set[str],
    requires_model_history_refresh: bool,
) -> ResponderSelection:
    """Return the solo responder or thread team selected to answer one turn."""
    if not responder_candidates:
        deps.logger.debug("No responders to route to in this room for sender", sender=requester_user_id)
        return ResponderSelection()

    def before_sources(history: Sequence[ResolvedVisibleMessage]) -> Sequence[ResolvedVisibleMessage]:
        # Hydrated history can already contain the physical events of this turn, including all parts of a batch.
        end = next((i for i, item in enumerate(history) if item.event_id in current_source_ids), len(history))
        return history[:end]

    planning_history = before_sources(thread_history)

    async def history_for_ai() -> Sequence[ResolvedVisibleMessage]:
        if thread_id is not None and requires_model_history_refresh:
            return before_sources(
                await deps.resolver.fetch_thread_history(room.room_id, thread_id, requester_id=requester_user_id),
            )
        return planning_history

    with (
        bound_log_context(room_id=room.room_id, thread_id=thread_id),
        live_config_context(lambda: deps.runtime.config),
    ):
        config, paths = deps.runtime.config, deps.runtime_paths
        if thread_id is not None and not has_multiple_non_agent_users_in_thread(
            planning_history,
            config,
            paths,
            current_sender_id=requester_user_id,
            room_id=room.room_id,
            command_event_ids=command_event_ids,
        ):
            eligible = set(responder_candidates)
            participants = get_agents_in_thread(planning_history, config, paths, room_id=room.room_id)
            thread_candidates = [agent for agent in participants if agent in eligible]
            if len(participants) >= 2 and thread_candidates:
                responder_candidates = thread_candidates
                if len(thread_candidates) >= 2 and not fixed_reply:
                    ai_history = await history_for_ai()
                    config = deps.runtime.config
                    registry = entity_identity_registry(config, paths)
                    names = [registry.entity_name_or_username(agent) for agent in thread_candidates]
                    last_responder = get_last_thread_responder(
                        ai_history,
                        config,
                        paths,
                        room_id=room.room_id,
                        eligible_agent_names=names,
                    )
                    return await judge_thread_responder(
                        message or event.body,
                        names,
                        last_responder,
                        config,
                        paths,
                        ai_history,
                        room_id=room.room_id,
                        thread_id=thread_id,
                    )
        if not fixed_reply and len(responder_candidates) > 1:
            deps.logger.info("Handling AI routing", event_id=event.event_id)
            ai_history = await history_for_ai()
            selection = await suggest_responder_for_message(
                message or event.body,
                responder_candidates,
                deps.runtime.config,
                deps.runtime_paths,
                ai_history,
                room_id=room.room_id,
                thread_id=thread_id,
            )
            if selection is not None:
                return selection
            # A failed selection must not leave the person without an answer.
            deps.logger.warning("Routing failed; the candidate with the lowest Matrix ID answers")
        else:
            deps.logger.info("Handling deterministic routing", event_id=event.event_id)
        fallback = min(responder_candidates, key=lambda candidate: candidate.full_id)
        return ResponderSelection(deps.ingress.managed_entity_name_for_sender(fallback.full_id))


async def _responder_ready(deps: _RouterRelaySupport, entity_name: str, turn: TurnRecord) -> bool:
    """Return whether the responder can take the turn: one still starting keeps it pending, a stopped one settles it."""
    readiness = deps.runtime.orchestrator.entity_first_sync_complete(entity_name)
    if readiness is None:
        deps.logger.warning("Selected responder is not running", entity=entity_name)
        await deps.visible_responses.settle_source_events_ignored(turn)
    return readiness is True


def _selected_team(
    deps: _RouterRelaySupport,
    member_names: Sequence[str],
    responder_pool: list[MatrixID],
) -> tuple[str, ResponseAction] | None:
    registry = entity_identity_registry(deps.runtime.config, deps.runtime_paths)
    members = [registry.current_id(name) for name in member_names]
    team = deps.turn_policy.resolve_routed_team(members, responder_pool)
    if team.outcome is not TeamOutcome.TEAM:
        return None
    owner = deps.turn_policy.response_owner_for_team_resolution(team, responder_pool)
    if owner is None:
        return None
    return registry.entity_name_or_username(owner), ResponseAction(kind="team", form_team=team)


async def _recover_local_action(
    deps: _RouterRelaySupport,
    room: nio.MatrixRoom,
    earlier: TurnRecord,
) -> ResponseAction | Literal[False]:
    if not await _still_steward(deps, room.room_id, earlier):
        return False
    scope = earlier.history_scope
    assert scope is not None
    if scope.kind != "team" or scope.scope_id == deps.agent_name:
        return ResponseAction(kind="individual")
    # Routed ad hoc teams contain live shared agents. '+' cannot occur in an agent name, so the scope
    # identifies the exact set as `team_<name>+<name>...`, even if the thread has changed since selection.
    names = scope.scope_id.removeprefix("team_").split("+")
    if (
        earlier.requester_id is not None
        and scope.scope_id.startswith("team_")
        and len(names) >= 2
        and all(name in deps.runtime.config.agents for name in names)
    ):
        pool = await deps.turn_policy.responder_candidates_for_room(room, earlier.requester_id)
        selected = _selected_team(deps, names, pool)
        if selected is not None and selected[0] == deps.agent_name:
            return selected[1]
    await deps.visible_responses.settle_source_events_ignored(earlier)
    return False


async def _earlier_attempt_outcome(
    deps: _RouterRelaySupport,
    room: nio.MatrixRoom,
    event_id: str,
    *,
    schedule_route: bool,
) -> ResponseAction | Literal[False] | None:
    """Recover a local decision or adopt a sent route; None means it is safe to select anew."""
    earlier = await deps.turn_store.get_turn_record(event_id)
    if earlier is None or earlier.completed or earlier.response_owner is None:
        return None
    if earlier.history_scope is not None:
        return await _recover_local_action(deps, room, earlier)
    try:
        sent = earlier.response_event_id or await deps.delivery_gateway.sent_route(
            room.room_id,
            earlier.source_event_ids,
        )
    except UnresolvedOpaqueRoomHistoryError:
        deps.logger.warning("Cannot read whether this turn was routed; routing nobody again", event_id=event_id)
        return False
    if sent is None:
        return None
    await deps.turn_store.record_responded_turn(
        canonicalize_turn_record(earlier, response_event_id=sent),
        accepted_schedule_route=schedule_route,
    )
    await deps.visible_responses.settle_source_events_ignored(earlier)
    return False


async def _still_steward(deps: _RouterRelaySupport, room_id: str, turn: TurnRecord) -> bool:
    """Return whether this bot still stewards the room; one that lost it while selecting leaves the turn to its heir."""
    if deps.turn_policy.is_room_steward(room_id):
        return True
    deps.logger.info("No longer the room's steward; dropping the turn it was routing")
    await deps.visible_responses.settle_source_events_ignored(turn)
    return False


def _router_handoff_extra_content(
    deps: _RouterRelaySupport,
    *,
    event: DispatchEvent,
    extra_content: dict[str, Any] | None,
    requester_user_id: str,
    thread_event_id: str | None,
    mid_turn_mode: MidTurnMode = MidTurnMode.AUTO,
) -> dict[str, Any]:
    """Return router relay metadata normalized through the handoff origin policy."""
    routed_extra_content = dict(extra_content) if extra_content is not None else {}
    for key in (
        PER_FIRE_THREAD_ROOT_EVENT_ID_KEY,
        PER_FIRE_THREAD_ROOT_KEY,
        AUTOMATION_ORIGIN_KEY,
        HOOK_SOURCE_KEY,
        SCHEDULED_TASK_ID_KEY,
        SILENT_SCHEDULE_CLEARTEXT_KEY,
        SILENT_SCHEDULE_RUN_CONTENT_KEY,
        SUPPRESS_PUSH_KEY,
    ):
        routed_extra_content.pop(key, None)
    routed_extra_content[MID_TURN_MODE_KEY] = mid_turn_mode.value
    inherited_original_sender = routed_extra_content.get(ORIGINAL_SENDER_KEY)
    inherited_original_sender = inherited_original_sender if isinstance(inherited_original_sender, str) else None
    handoff_original_sender = original_sender_for_router_relay(
        requester_id=requester_user_id,
        requester_entity_name=deps.ingress.managed_entity_name_for_sender(requester_user_id),
        inherited_original_sender=inherited_original_sender,
        inherited_original_sender_entity_name=(
            deps.ingress.managed_entity_name_for_sender(inherited_original_sender)
            if inherited_original_sender is not None
            else None
        ),
    )
    routed_extra_content.pop(ORIGINAL_SENDER_KEY, None)
    routed_extra_content.pop(ROUTE_DISPOSITION_KEY, None)
    if handoff_original_sender is not None:
        routed_extra_content[SOURCE_KIND_KEY] = TRUSTED_INTERNAL_RELAY_SOURCE_KIND
        routed_extra_content[ORIGINAL_SENDER_KEY] = handoff_original_sender
    event_content = event.source.get("content") if isinstance(event.source, dict) else None
    if not deps.ingress.sender_is_trusted_for_ingress_metadata(event.sender) or not isinstance(event_content, dict):
        return routed_extra_content
    if content_owns_per_fire_thread_root(event_content):
        routed_extra_content[PER_FIRE_THREAD_ROOT_KEY] = True
        if thread_event_id is not None:
            routed_extra_content[PER_FIRE_THREAD_ROOT_EVENT_ID_KEY] = thread_event_id
    if (automation_origin := automation_origin_from_content(event_content)) is not None:
        routed_extra_content[AUTOMATION_ORIGIN_KEY] = automation_origin
    if automation_origin == SCHEDULED_SOURCE_KIND and (task_id := scheduled_task_id_from_content(event_content)):
        routed_extra_content[SCHEDULED_TASK_ID_KEY] = task_id
    if is_silent_wake_content(event_content):
        # The responder runs the same automation, quietly and without replying to the hidden wake.
        routed_extra_content[SOURCE_KIND_KEY] = source_kind_from_content(event_content)
        routed_extra_content[SILENT_SCHEDULE_CLEARTEXT_KEY] = True
        routed_extra_content[SUPPRESS_PUSH_KEY] = True
        if SILENT_SCHEDULE_RUN_CONTENT_KEY in event_content:
            routed_extra_content[SILENT_SCHEDULE_RUN_CONTENT_KEY] = event_content[SILENT_SCHEDULE_RUN_CONTENT_KEY]
        routed_extra_content[ORIGINAL_SENDER_KEY] = requester_user_id
    return routed_extra_content


async def _router_handoff_with_attachments(
    deps: _RouterRelaySupport,
    *,
    room_id: str,
    thread_id: str | None,
    event: DispatchEvent,
    media_events: Sequence[MediaDispatchEvent],
    extra_content: dict[str, Any],
) -> bool:
    """Register routed attachments and report whether any original media was present."""
    routed_media_events = list(media_events)
    if not routed_media_events:
        if isinstance(event, PreparedIngress) and event.raw_event is not None:
            routed_media_events.append(event.raw_event)
        elif is_matrix_media_dispatch_event(event):
            routed_media_events.append(event)
    if not routed_media_events:
        return False
    register = deps.normalizer.register_routed_attachment
    registered = await asyncio.gather(
        *(register(room_id=room_id, thread_id=thread_id, event=media_event) for media_event in routed_media_events),
    )
    routed_attachment_ids = merge_attachment_ids(
        parse_attachment_ids_from_event_source({"content": extra_content}),
        [attachment_id for attachment_id in registered if attachment_id is not None],
    )
    if routed_attachment_ids:
        extra_content[ATTACHMENT_IDS_KEY] = routed_attachment_ids
    else:
        extra_content.pop(ATTACHMENT_IDS_KEY, None)
    return True


async def _voice_transcripts(deps: _RouterRelaySupport, event_ids: list[str]) -> dict[str, str]:
    """Find the prepared transcripts for the responder to post before answering."""
    return {
        event_id: voice.body
        for event_id in event_ids
        if (voice := await deps.turn_store.prepared_voice_for_source(event_id)) is not None
        and VOICE_RAW_AUDIO_FALLBACK_KEY not in voice.to_content()
    }


async def execute_router_relay(  # noqa: PLR0911
    deps: _RouterRelaySupport,
    room: nio.MatrixRoom,
    event: DispatchEvent,
    thread_history: Sequence[ResolvedVisibleMessage],
    thread_id: str | None = None,
    message: str | None = None,
    *,
    requester_user_id: str,
    restrictions: TurnRestrictions,
    command_event_ids: frozenset[str] = frozenset(),
    requires_model_history_refresh: bool = False,
    extra_content: dict[str, Any] | None = None,
    media_events: list[MediaDispatchEvent] | None = None,
    handled_turn: TurnRecord | None = None,
    prompt_is_structured: bool = False,
    mid_turn_mode: MidTurnMode = MidTurnMode.AUTO,
    has_unjoined_mentions: bool = False,
) -> ResponseAction | None:
    """Route as the room's steward, returning a response action only when the steward answers locally."""
    source_turn = handled_turn or TurnRecord.create([event.event_id])
    disposition = source_turn.disposition_for()
    content = event.source.get("content")
    schedule_route = bool(
        isinstance(content, dict)
        and scheduled_task_id_from_content(content)
        and deps.ingress.sender_is_trusted_for_ingress_metadata(event.sender),
    )
    replayed = await _earlier_attempt_outcome(deps, room, event.event_id, schedule_route=schedule_route)
    if replayed is not None:
        return replayed if replayed is not False else None

    responder_pool = await deps.turn_policy.responder_candidates_for_room(room, requester_user_id)
    current_source_ids = {*source_turn.source_event_ids, event.event_id}
    fixed_reply = disposition is not None and disposition.fixed_reply is not None
    prefer_steered = mid_turn_mode is MidTurnMode.STEER and not (fixed_reply or has_unjoined_mentions)
    bots = deps.runtime.orchestrator.agent_bots.items() if prefer_steered else ()
    steered = [
        name
        for name, bot in bots
        if bot.matrix_id in responder_pool
        and bot.matches_steer(room.room_id, thread_id, requester_user_id, current_source_ids)
    ]
    selection = ResponderSelection(steered[0]) if len(steered) == 1 else None
    selection = selection or await _select_responder(
        deps,
        room,
        event,
        thread_history,
        responder_pool,
        thread_id,
        message,
        requester_user_id,
        fixed_reply=fixed_reply,
        command_event_ids=command_event_ids,
        current_source_ids=current_source_ids,
        requires_model_history_refresh=requires_model_history_refresh,
    )
    selected_team = _selected_team(deps, selection.team_members, responder_pool) if selection.team_members else None
    if selected_team is not None:
        suggested_entity, action = selected_team
    else:
        # If an otherwise eligible participant cannot work on a team, a participant still answers alone.
        suggested_entity = selection.team_members[-1] if selection.team_members else selection.entity_name
        action = ResponseAction(kind="individual")
    if suggested_entity is None:
        await deps.visible_responses.settle_source_events_ignored(source_turn)
        return None
    if suggested_entity == deps.agent_name:
        return action if await _still_steward(deps, room.room_id, source_turn) else None
    if not await _responder_ready(deps, suggested_entity, source_turn):
        return None

    resolved_target = deps.resolver.build_message_target(
        room_id=room.room_id,
        thread_id=thread_id,
        reply_to_event_id=event.event_id,
        event_source=event.source,
        thread_mode_override=deps.runtime.config.get_entity_thread_mode(
            suggested_entity,
            deps.runtime_paths,
            room_id=room.room_id,
        ),
    )
    thread_event_id = resolved_target.resolved_thread_id
    routed_extra_content = _router_handoff_extra_content(
        deps,
        event=event,
        extra_content=extra_content,
        requester_user_id=requester_user_id,
        thread_event_id=thread_event_id,
        mid_turn_mode=mid_turn_mode,
    )
    has_media = await _router_handoff_with_attachments(
        deps,
        room_id=room.room_id,
        thread_id=thread_event_id,
        event=event,
        media_events=media_events or (),
        extra_content=routed_extra_content,
    )

    pending_turn = await deps.turn_store.record_pending_turn(
        deps.turn_store.attach_response_context(
            canonicalize_turn_record(source_turn, requester_id=requester_user_id),
            history_scope=None,
            conversation_target=resolved_target,
        ),
        independent_schedule_response=False if schedule_route else None,
    )
    if pending_turn is None or await deps.visible_responses.settle_deleted_sources(pending_turn, room_id=room.room_id):
        return None
    turn = pending_turn.record
    # The responder may have stopped or restarted, and this bot may have lost the room, while the route was prepared.
    if not await _responder_ready(deps, suggested_entity, turn) or not await _still_steward(deps, room.room_id, turn):
        return None
    entity = entity_identity_registry(deps.runtime.config, deps.runtime_paths).current_id(suggested_entity).full_id
    # Every message of the routed batch, the one the answer replies to last.
    event_ids = [*(i for i in turn.source_event_ids if i != event.event_id), event.event_id]
    if (disposition := turn.disposition_for()) is not None:
        routed_extra_content[ROUTE_DISPOSITION_KEY] = disposition.value
    transcripts = await _voice_transcripts(deps, event_ids)
    provenance = TurnSource(restrictions)
    content = build_route_content(
        entity=entity,
        event_ids=event_ids,
        thread_id=thread_event_id,
        has_media=has_media,
        team_members=[member.full_id for member in action.form_team.eligible_members]
        if action.form_team is not None
        else None,
        body=message or event.body,
        prompt_is_structured=prompt_is_structured,
        extra_content=routed_extra_content,
        # A batch prompt is not the revision of any one of its sources.
        source_content=event.source.get("content", {}) if len(event_ids) == 1 else {},
        voice_transcripts=transcripts,
        max_bytes=MXC_TEXT_MAX_BYTES,
        provenance=provenance,
    )
    event_id = await deps.delivery_gateway.send_route(room.room_id, content, provenance=provenance)
    with bound_log_context(**resolved_target.log_context):
        if event_id is None:
            deps.logger.error("Failed to route to entity", entity=suggested_entity)
            msg = f"Failed to route to entity {suggested_entity!r}"
            raise RuntimeError(msg)
        deps.logger.info("Routed to entity", suggested_entity=suggested_entity)
        # The route is not an outbox delivery, so a replay before the turn is recorded answered adopts it from here.
        await deps.turn_store.record_placeholder(turn, event_id)
        await deps.turn_store.record_responded_turn(
            canonicalize_turn_record(turn, response_event_id=event_id),
            accepted_schedule_route=schedule_route,
        )
        # The route is this steward's whole answer: nothing else settles the messages it routed.
        await deps.visible_responses.settle_source_events_ignored(turn)
    return None
