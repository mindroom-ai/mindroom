"""Authorize and hand off a new reply requested by a Matrix reaction."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.commands.parsing import goal_batch_has_task
from mindroom.config.models import unsupported_level_message
from mindroom.constants import MATRIX_SOURCE_EVENT_IDS_METADATA_KEY
from mindroom.contacts.turns import contact_room
from mindroom.event_journal import AdmissionResult, EventClass, EventKind, InboundEvent
from mindroom.hooks import MessageEnvelope, TurnRerunResult
from mindroom.logging_config import get_logger
from mindroom.matrix.client_visible_messages import latest_visible_sources
from mindroom.matrix.member_display_names import room_member_display_names
from mindroom.reply_lifecycle import ReplyState
from mindroom.reply_turn.request import ResponseRequest, requester_remains_authorized
from mindroom.requester_identity import is_human_requester_id, resolve_human_requester_alias
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.response_sources import ResponseSources
from mindroom.turn_store import SourcePreparation
from mindroom.turns.facts import IngressFacts

if TYPE_CHECKING:
    from collections.abc import Sequence

    import nio

    from mindroom.bot import AgentBot
    from mindroom.event_journal import JournalEvent
    from mindroom.hooks import BoundTurnRerunner, TurnRerunStatus
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.turn_record import TurnRecord


logger = get_logger(__name__)
_RERUN_PREFIX = "rerun:"


async def _find_target(emitter: AgentBot, room_id: str, event_id: str) -> tuple[AgentBot | None, TurnRecord | None]:
    fleet = emitter.orchestrator.agent_bots
    for bot in (emitter, *(candidate for candidate in fleet.values() if candidate is not emitter)):
        try:
            principal = bot.journal_principal()
            record = await bot._turn_store.turn_record_for_response_event_id(
                event_id,
                principal_id=principal.principal_id,
            )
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
        except Exception:
            logger.exception(
                "reaction_turn_target_unavailable",
                agent=bot.agent_name,
                room_id=room_id,
                target_event_id=event_id,
            )
    return None, None


async def bind_turn_rerunner(
    emitter: AgentBot,
    room: nio.MatrixRoom,
    event: nio.ReactionEvent,
    facts: IngressFacts,
) -> tuple[str | None, BoundTurnRerunner]:
    """Bind the classified event's identities, not the mutable hook context fields."""
    room_id, target_id, trigger_id = room.room_id, event.reacts_to.strip(), event.event_id
    timestamp = event.server_timestamp
    bot, record = await _find_target(emitter, room_id, target_id)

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
            async with bot.new_work_admission_fence():
                return await _schedule_rerun(
                    bot,
                    room,
                    target_id,
                    trigger_id,
                    facts.physical_sender,
                    timestamp,
                    record,
                    model_name,
                )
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


async def _prepare_rerun(  # noqa: C901, PLR0911 - one status per refusal
    bot: AgentBot,
    room: nio.MatrixRoom,
    target_id: str,
    trigger_id: str,
    sender: str,
    record: TurnRecord,
    model_name: str | None,
) -> ResponseRequest | TurnRerunResult:
    """Prepare one authorized rerun from local durable evidence, without sending or claiming a reply."""
    room_id = room.room_id
    config, paths, agent = bot.config, bot.runtime_paths, bot.agent_name
    target = record.conversation_target
    if (
        target is None
        or target.room_id != room_id
        or record.response_event_id != target_id
        or agent not in config.agents
        or record.response_owner != agent
        or record.history_scope is None
        or record.history_scope.kind != "agent"
        or record.command_execution_started
        or contact_room(config, paths, room_id, agent) is not None
    ):
        return TurnRerunResult("unsupported_target")
    requester = resolve_human_requester_alias(sender, config, paths)
    if (
        requester != record.requester_id
        or not is_human_requester_id(sender, config, paths)
        or not requester_remains_authorized(
            requester,
            room_id,
            owner_entity_name=agent,
            config=config,
            runtime_paths=paths,
            membership_index=bot.orchestrator.agent_reply_memberships,
        )
    ):
        return TurnRerunResult("unauthorized")
    if record.has_media is not False:
        return TurnRerunResult("not_regenerable", reason="The original turn is not known to be text-only.")

    store = bot._turn_store
    principal = bot.journal_principal()
    rerun_id = f"{_RERUN_PREFIX}{trigger_id}"
    if not _sources_can_be_reconstructed(record):
        return TurnRerunResult("not_regenerable")

    async def source_problem() -> TurnRerunStatus | None:
        current = await store.turn_record_for_response_event_id(target_id, principal_id=principal.principal_id)
        reply = await principal.replies.for_event(target_id)
        if (
            current != record
            or not record.completed
            or reply is None
            or reply.state is not ReplyState.COMPLETED
            or reply.placeholder_only
            or reply.room_id != room_id
            or reply.thread_id != target.resolved_thread_id
            or reply.approval_id is not None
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

    return ResponseRequest(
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
            origin=IngressFacts(sender, "rerun", requester).origin,
        ),
        # A synthetic source belongs only to this reply. Neither the original sources nor the reaction journal
        # callback (possibly on another bot) may be claimed, edited, or settled by it.
        # Discovery links still let a redaction of an original source find and stop this reply.
        sources=ResponseSources(
            (rerun_id,),
            (rerun_id,),
            tuple(
                dict.fromkeys(
                    (
                        *record.indexed_event_ids,
                        *(revision_id for _, revision_id in (record.source_event_revisions or {}).values()),
                    ),
                ),
            ),
        ),
        # Keep the original provenance for redaction and the rerun's own ID for interrupted-attempt recovery.
        matrix_run_metadata={
            **(store.build_run_metadata(record) or {}),
            MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [*record.source_event_ids, rerun_id],
        },
        prompt_source_event_ids=record.indexed_event_ids,
        user_id=requester,
        correlation_id=trigger_id,
        turn_id=rerun_id,
        scheduled_model=model_name,
        rerun_of_event_id=target_id,
        visible_event_ids=(),
        current_prompt_is_structured=structured,
        prepare_source_turn=prepare,
    )


async def _schedule_rerun(
    bot: AgentBot,
    room: nio.MatrixRoom,
    target_id: str,
    trigger_id: str,
    sender: str,
    timestamp: int,
    record: TurnRecord,
    model_name: str | None,
) -> TurnRerunResult:
    request = await _prepare_rerun(bot, room, target_id, trigger_id, sender, record, model_name)
    if isinstance(request, TurnRerunResult):
        return request
    rerun_id = request.turn_id
    principal = bot.journal_principal()
    admitted = await principal.admit(
        InboundEvent(
            event_id=rerun_id,
            room_id=request.room_id,
            thread_id=request.thread_id,
            kind=EventKind.TURN_RERUN,
            event_class=EventClass.ACTIONABLE,
            sender=sender,
            origin_server_ts=timestamp,
            source={"target_event_id": target_id, "model_name": model_name},
        ),
    )
    if admitted is AdmissionResult.DUPLICATE:
        return TurnRerunResult("duplicate", agent_name=bot.agent_name, rerun_id=rerun_id)
    if admitted is not AdmissionResult.ADMITTED:
        return TurnRerunResult("unavailable")
    bot._journal_dispatcher.wake()
    # Eager handoff uses the same admission and live-owner gates as journal replay.
    if (event := await principal.load_event(rerun_id)) is not None and event.source:
        await bot._response_runner.handoff_runtime_source(event)
    return TurnRerunResult("scheduled", agent_name=bot.agent_name, rerun_id=rerun_id)


async def prepare_rerun_replay(bot: AgentBot, event: JournalEvent) -> ResponseRequest | None:
    """Revalidate and reconstruct a rerun from its journaled reaction, without copying the original prompt there."""
    target_id, model = event.source.get("target_event_id"), event.source.get("model_name")
    if not isinstance(target_id, str) or (
        model is not None and (not isinstance(model, str) or model not in bot.config.models)
    ):
        return None
    async with bot.admission_fence():
        principal = bot.journal_principal()
        record = await bot._turn_store.turn_record_for_response_event_id(target_id, principal_id=principal.principal_id)
        if record is None:
            return None
        room = bot._room_for_journal_event(event.room_id)
        prepared = await _prepare_rerun(
            bot,
            room,
            target_id,
            event.event_id.removeprefix(_RERUN_PREFIX),
            event.sender,
            record,
            model,
        )
        if not isinstance(prepared, ResponseRequest):
            return None
        # The reaction hook has a short deadline. Only the detached journal owner may read Matrix here.
        # A routed turn's own source IDs belong to its relay, which may have stripped /goal.
        authored_ids = tuple(
            metadata.discovery_event_id
            if (metadata := (record.source_event_metadata or {}).get(event_id)) and metadata.discovery_event_id
            else event_id
            for event_id in record.source_event_ids
        )
        sources = await latest_visible_sources(bot.client, event.room_id, authored_ids, ())
        goals = bot._edit_regenerator.goal_invocations(room, record, sources)
        if not goals:
            return prepared
        if not goal_batch_has_task(record.source_event_prompts or {}, goals):
            return None
        prompt, structured = bot._edit_regenerator.reconstruct_prompt(
            room,
            record,
            record.source_event_ids,
            goals=goals,
        )
        assert prompt is not None
        return replace(
            prepared,
            prompt=prompt,
            response_envelope=replace(prepared.response_envelope, body=prompt),
            current_prompt_is_structured=structured,
            goal_mode=True,
        )
