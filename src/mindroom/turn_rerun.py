"""Authorize and hand off a new reply requested by a Matrix reaction."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.config.models import unsupported_level_message
from mindroom.contacts.turns import contact_room
from mindroom.hooks import MessageEnvelope, TurnRerunResult
from mindroom.logging_config import get_logger
from mindroom.matrix.member_display_names import room_member_display_names
from mindroom.reply_lifecycle import ReplyState
from mindroom.reply_turn.request import ResponseRequest, requester_remains_authorized
from mindroom.requester_identity import is_human_requester_id, is_platform_administrator, resolve_human_requester_alias
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.response_sources import ResponseSources
from mindroom.turn_store import SourcePreparation

if TYPE_CHECKING:
    from collections.abc import Sequence

    import nio

    from mindroom.bot import AgentBot
    from mindroom.hooks import BoundTurnRerunner, TurnRerunStatus
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.turn_record import TurnRecord
    from mindroom.turns.facts import IngressFacts


logger = get_logger(__name__)
_RERUN_PREFIX = "rerun:"


async def _find_target(emitter: AgentBot, room_id: str, event_id: str) -> tuple[AgentBot | None, TurnRecord | None]:
    fleet = emitter.orchestrator.agent_bots
    for bot in (emitter, *(candidate for candidate in fleet.values() if candidate is not emitter)):
        principal = bot.journal_principal()
        record = await bot._turn_store.turn_record_for_response_event_id(event_id, principal_id=principal.principal_id)
        if (
            record is not None
            and record.response_event_id == event_id
            and record.conversation_target is not None
            and record.conversation_target.room_id == room_id
        ):
            return bot, record
        # A rerun has no original prompt of its own in the turn ledger; its reply still has a durable owner.
        reply = await principal.replies.for_event(event_id)
        if reply is not None and reply.room_id == room_id:
            return bot, None
    return None, None


async def bind_turn_rerunner(
    emitter: AgentBot,
    room: nio.MatrixRoom,
    event: nio.ReactionEvent,
    facts: IngressFacts,
) -> tuple[str | None, BoundTurnRerunner]:
    """Bind the classified event's identities, not the mutable hook context fields."""
    room_id, target_id, trigger_id = room.room_id, event.reacts_to.strip(), event.event_id
    try:
        bot, record = await _find_target(emitter, room_id, target_id)
    except Exception:
        logger.exception("reaction_turn_target_unavailable", room_id=room_id, target_event_id=target_id)
        bot, record = None, None

    async def request(*, model_name: str | None = None) -> TurnRerunResult:
        config, paths = emitter.config, emitter.runtime_paths
        if (
            facts.sender_is_managed
            or facts.original_sender is not None
            or facts.acts_for_requester
            or not is_human_requester_id(facts.physical_sender, config, paths)
        ):
            return TurnRerunResult("unauthorized")
        if model_name is not None and (not isinstance(model_name, str) or model_name not in config.models):
            return TurnRerunResult(
                "invalid_model",
                reason=unsupported_level_message(config.models, model_name) or "Unknown model reference.",
            )
        if bot is None:
            return TurnRerunResult("not_found")
        if record is None:
            return TurnRerunResult("unsupported_target")
        try:
            async with bot.admission_fence():
                return await _schedule_rerun(bot, room, room_id, target_id, trigger_id, facts, record, model_name)
        except ResponseAdmissionRefusedError:
            return TurnRerunResult("unavailable")

    return bot.agent_name if bot is not None else None, request


def _sources_can_be_reconstructed(record: TurnRecord) -> bool:
    """Replay only sources that belong to one requester and whose speakers are known."""
    return (
        record.requester_id is not None
        and record.sources_all_from_requester(record.requester_id)
        and len(record.discovery_event_ids) <= len(record.source_event_ids)
        and all(metadata.speaker is None for metadata in (record.source_event_metadata or {}).values())
    )


async def _schedule_rerun(  # noqa: C901, PLR0911 - one status per refusal
    bot: AgentBot,
    room: nio.MatrixRoom,
    room_id: str,
    target_id: str,
    trigger_id: str,
    facts: IngressFacts,
    record: TurnRecord,
    model_name: str | None,
) -> TurnRerunResult:
    """Validate local evidence and enqueue; the reaction hook does not wait for a lock or any Matrix or model IO."""
    config, paths, agent = bot.config, bot.runtime_paths, bot.agent_name
    target = record.conversation_target
    assert target is not None
    if (
        agent not in config.agents
        or record.response_owner != agent
        or record.history_scope is None
        or record.history_scope.kind != "agent"
        or record.command_execution_started
        or contact_room(config, paths, room_id, agent) is not None
    ):
        return TurnRerunResult("unsupported_target")
    requester = resolve_human_requester_alias(facts.physical_sender, config, paths)
    if not requester_remains_authorized(
        requester,
        room_id,
        owner_entity_name=agent,
        config=config,
        runtime_paths=paths,
        membership_index=bot.orchestrator.agent_reply_memberships,
    ) or not (requester == record.requester_id or is_platform_administrator(requester, config, paths)):
        return TurnRerunResult("unauthorized")

    runner, store = bot._response_runner, bot._turn_store
    replies = bot.journal_principal().replies
    rerun_id = f"{_RERUN_PREFIX}{trigger_id}"
    reply = await replies.for_event(target_id)
    if (
        not record.completed
        or reply is None
        or reply.state is not ReplyState.COMPLETED
        or reply.placeholder_only
        or reply.room_id != room_id
        or reply.thread_id != target.resolved_thread_id
        or reply.approval_id is not None
    ):
        return TurnRerunResult("not_regenerable")
    if not _sources_can_be_reconstructed(record):
        return TurnRerunResult("not_regenerable")

    async def source_problem() -> TurnRerunStatus | None:
        current = await store.turn_record_for_response_event_id(
            target_id,
            principal_id=bot.journal_principal().principal_id,
        )
        if (
            current != record
            or await store.deleted_sources(record)
            or await store.redacted_event_ids(room_id, (target_id, trigger_id))
        ):
            return "not_regenerable"
        if await bot._edit_regenerator.later_human_message(record):
            return "not_latest"
        return None

    if problem := await source_problem():
        return TurnRerunResult(problem)
    prompt, structured = bot._edit_regenerator.reconstruct_prompt(room, record, record.source_event_ids)
    if not prompt or not prompt.strip():
        return TurnRerunResult("not_regenerable")

    async def prepare(_history: Sequence[ResolvedVisibleMessage]) -> SourcePreparation:
        # A source can be redacted, edited, or superseded while waiting for the conversation lock.
        return SourcePreparation(invalid=(rerun_id,)) if await source_problem() else SourcePreparation()

    request = ResponseRequest(
        thread_history=(),
        member_display_names=room_member_display_names(room),
        prompt=prompt,
        response_envelope=MessageEnvelope(
            source_event_id=rerun_id,
            target=replace(target, reply_to_event_id=target_id),
            body=prompt,
            attachment_ids=(),
            mentioned_agents=(),
            agent_name=agent,
            origin=replace(facts.origin, requester_id=requester, source_kind="rerun"),
        ),
        # A synthetic source belongs only to this reply. Neither the original sources nor the reaction journal
        # callback (possibly on another bot) may be claimed, edited, or settled by it.
        sources=ResponseSources((rerun_id,), (rerun_id,)),
        # Retain source provenance for history redaction without letting this reply claim those sources.
        matrix_run_metadata=store.build_run_metadata(record),
        prompt_source_event_ids=record.indexed_event_ids,
        user_id=requester,
        correlation_id=trigger_id,
        turn_id=rerun_id,
        scheduled_model=model_name,
        rerun_of_event_id=target_id,
        rerun_trigger_event_id=trigger_id,
        current_prompt_is_structured=structured,
        prepare_source_turn=prepare,
    )

    async def run() -> None:
        await runner.generate_response(request)

    # Check the durable source and then the live inbox immediately before handoff.
    if await replies.for_sources((rerun_id,)) is not None or runner.inbox.has_live_inbox_response(rerun_id):
        return TurnRerunResult("duplicate", agent_name=agent, rerun_id=rerun_id)
    runner.inbox.track_inbox_response(
        run(),
        name=rerun_id,
        room_id=room_id,
        recovery_proof_ready=lambda: True,
        source_event_ids=(rerun_id,),
    )
    return TurnRerunResult("scheduled", agent_name=agent, rerun_id=rerun_id)
