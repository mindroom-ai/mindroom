"""Enrich one reply turn's request: Matrix targeting, silent-schedule guidance, timestamps, interrupted attempts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom import reply_lifecycle as rl
from mindroom.authorization import filter_responders_by_sender_permissions
from mindroom.config.resolution import entity_timezone
from mindroom.constants import ORIGINAL_SENDER_KEY
from mindroom.contacts.turns import contact_room
from mindroom.entity_resolution import entity_identity_registry
from mindroom.history.interrupted_replay import render_stopped_attempt
from mindroom.hooks.enrichment import render_enrichment_block
from mindroom.hooks.types import EnrichmentItem
from mindroom.managed_room_notice import join_names, responder_display_names
from mindroom.matrix.client_visible_messages import replace_visible_message
from mindroom.matrix.member_display_names import room_member_display_names
from mindroom.matrix.thread_forks import fork_parent_scopes, fork_reference
from mindroom.matrix_content_keys import SILENT_SCHEDULE_NO_REPLY_TOKEN
from mindroom.memory.prompting import strip_user_turn_time_prefix
from mindroom.personal_status.store import read_status
from mindroom.requester_identity import canonical_human_requester_id
from mindroom.run_metadata_keys import (
    ABSENT_MENTIONED_ENTITIES_ENRICHMENT_KEY,
    MATRIX_MESSAGE_TARGET_ENRICHMENT_KEY,
    SILENT_SCHEDULE_DELIVERY_ENRICHMENT_KEY,
)
from mindroom.teams.presentation import strip_team_display
from mindroom.timestamp_formatting import format_timestamp_ms
from mindroom.tool_system.events import strip_matching_visible_tool_markers
from mindroom.turn_origin import TurnIntent
from mindroom.user_turn_time import prefix_user_turn_time

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.context import MessageEnvelope
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.matrix.identity import MatrixID
    from mindroom.message_target import MessageTarget
    from mindroom.reply_presentation import Segment
    from mindroom.tool_system.events import ToolTraceEntry

__all__ = [
    "absent_mentioned_entities_items",
    "interrupted_attempt_model_prompt",
    "matrix_message_target_item",
    "merge_fork_parent_display_names",
    "personal_status_items",
    "prepare_memory_and_model_context",
    "thread_fork_item",
    "with_matrix_message_target",
    "with_silent_schedule_delivery",
]

_INTERRUPTED_ATTEMPT_INSTRUCTION = (
    "Your reply to the current message was interrupted by a restart before it finished. The user still sees what "
    "it had shown, which is below, and your reply continues it in the same message after a restart note. Continue "
    "naturally from where it stopped without repeating what it already said; you may briefly acknowledge the "
    "interruption first."
)
_UNKNOWN_ATTEMPT_INSTRUCTION = (
    "A previous attempt at replying to the current message was interrupted, and what that attempt did "
    "is unknown. Before repeating any tool call with side effects, check whether it already took effect, "
    "and do not report any unconfirmed action as succeeded unless verified."
)


def _attempt_tool_calls_instruction(
    completed_tools: Sequence[ToolTraceEntry],
    interrupted_tools: Sequence[ToolTraceEntry],
) -> str:
    """Tell the replay what it can rely on and what it must check first."""
    has_succeeded = any(not call.is_error for call in completed_tools)
    has_failed = any(call.is_error for call in completed_tools)
    has_interrupted = bool(interrupted_tools)
    # Real-model A/B: without the side-effect warning models repeated finished calls; without the read-only
    # allowance they no longer re-ran a listing whose shortened result they needed.
    finished_guidance = (
        "do not call a finished tool with side effects again, though a read-only call whose shortened result "
        "is not enough may run again."
    )
    if has_succeeded and not (has_failed or has_interrupted):
        return f"It already made the finished tool calls below for the current message, and their effects stand: {finished_guidance}"

    verb = "made" if completed_tools else "started"
    parts = [f"The previous attempt {verb} the tool calls below for the current message."]
    if has_succeeded:
        parts.append(f"The effects of finished tool calls that succeeded stand: {finished_guidance}")
    if has_failed:
        parts.append(
            "Failed calls did not complete successfully and may have had partial side effects; inspect the error "
            "and verify state before retrying a side-effecting action unless the retry is known to be safe.",
        )
    if has_interrupted:
        parts.append(
            "For any tool call that was still running when interrupted, its outcome is unknown: check whether "
            "it already took effect before repeating it, and do not report it as succeeded unless verified.",
        )
    return " ".join(parts)


def _split_recorded_calls(
    recorded: Sequence[ToolTraceEntry],
) -> tuple[list[ToolTraceEntry], list[ToolTraceEntry]]:
    """Split a stopped attempt's recorded calls into those that finished and those still running when it stopped."""
    finished: list[ToolTraceEntry] = []
    running: list[ToolTraceEntry] = []
    for call in recorded:
        if call.type == "tool_call_completed":
            finished.append(call)
        else:
            running.append(call)
    return finished, running


def _cached_room_display_name(runtime: BotRuntimeView, room_id: str) -> str | None:
    """Return the room name already present in the synced Matrix cache."""
    client = runtime.client
    if client is None:
        return None
    room = client.rooms.get(room_id)
    if room is None or not room.display_name:
        return None
    return room.display_name


def absent_mentioned_entities_items(
    unjoined_mentioned_agents: Sequence[MatrixID],
    *,
    envelope: MessageEnvelope,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
) -> tuple[EnrichmentItem, ...]:
    """Tell the model about absent mentions the human requester may address outside this room."""
    # A contact counterparty must not use the agent owner's authority to discover its private agents.
    origin = envelope.origin
    if (
        not unjoined_mentioned_agents
        or not origin.may_answer_interactive_prompt
        or (origin.acts_for_requester and contact_room(config, runtime_paths, envelope.room_id, envelope.agent_name))
    ):
        return ()
    visible = filter_responders_by_sender_permissions(
        unjoined_mentioned_agents,
        envelope.requester_id,
        config,
        runtime_paths,
        membership_index,
        room_id=None,
    )
    if not visible:
        return ()
    names = responder_display_names(list(dict.fromkeys(visible)), config, runtime_paths)
    absence = "was mentioned but is" if len(names) == 1 else "were mentioned but are"
    return (
        EnrichmentItem(
            key=ABSENT_MENTIONED_ENTITIES_ENRICHMENT_KEY,
            text=f"{join_names(names, 'and')} {absence} not in this room and cannot see this message.",
            cache_policy="volatile",
            persist=False,
            minimal_required=True,
        ),
    )


def personal_status_items(
    envelope: MessageEnvelope,
    *,
    entity_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[EnrichmentItem, ...]:
    """Tell the model the status of the person who started this turn, while they have one."""
    # A contact's counterparty, an agent writing to another agent, or automation can run as the person without being them.
    origin = envelope.origin
    if (
        origin.intent not in {TurnIntent.USER_MESSAGE, TurnIntent.ROUTER_HANDOFF}
        or origin.acts_for_requester
        or origin.automation_origin is not None
    ):
        return ()
    owner = canonical_human_requester_id(origin.requester_id, config, runtime_paths)
    status = read_status(runtime_paths, owner) if owner is not None else None
    if status is None:
        return ()
    zone = entity_timezone(config, entity_name)
    until, set_at = (
        format_timestamp_ms(time.timestamp() * 1000, timezone=zone) for time in (status.expires_at, status.set_at)
    )
    source = f" from {status.source_url}" if status.source_url is not None else ""
    return (
        EnrichmentItem(
            key="personal_status",
            text=(
                # Later turns replay this line, also ones that answer somebody else.
                f'Status of {origin.requester_id}, who wrote this message, until {until}: "{status.text}". '
                f"Set at {set_at} by {status.set_by_agent or 'themselves'}{source}. "
                "This is background, not a request."
            ),
            persist=False,
            minimal_required=True,
        ),
    )


def matrix_message_target_item(
    target: MessageTarget,
    *,
    matrix_message_available: bool,
    runtime: BotRuntimeView,
) -> EnrichmentItem | None:
    """Build transient Matrix targeting context when the tool is available."""
    if not matrix_message_available:
        return None
    room_display_name = _cached_room_display_name(runtime, target.room_id)
    room_label = f"{room_display_name!r} (room ID {target.room_id})" if room_display_name else target.room_id
    thread_id = target.resolved_thread_id
    if thread_id is None:
        text = f"Current Matrix context: room {room_label} (room timeline, no thread)."
    else:
        text = f"Current Matrix context: room {room_label}, thread {thread_id}."
    return EnrichmentItem(
        key=MATRIX_MESSAGE_TARGET_ENRICHMENT_KEY,
        minimal_required=True,
        text=text,
        cache_policy="stable",
        persist=False,
    )


def thread_fork_item(
    thread_history: Sequence[ResolvedVisibleMessage],
    thread_id: str | None,
    config: Config,
    *,
    room_id: str | None = None,
    runtime: BotRuntimeView | None = None,
) -> EnrichmentItem | None:
    """Tell a fork's turn which thread it was forked from when that prefix is loaded in history."""
    reference = None if thread_id is None else fork_reference(thread_history, thread_id, room_id=room_id)
    if reference is None:
        return None
    parent_room_id = None if room_id is None else reference.resolved_room_id(room_id)
    if not any(
        message.event_id == reference.event_id
        and (parent_room_id is None or (room_id if message.room_id is None else message.room_id) == parent_room_id)
        for message in thread_history
    ):
        return None
    if room_id is not None and reference.is_cross_room(room_id):
        assert parent_room_id is not None
        parent_room_name = None if runtime is None else _cached_room_display_name(runtime, parent_room_id)
        parent_room_label = f"{parent_room_name!r} (room ID {parent_room_id})" if parent_room_name else parent_room_id
        text = config.render_prompt(
            "CROSS_ROOM_THREAD_FORK_CONTEXT_TEMPLATE",
            parent_room_id=parent_room_id,
            parent_room_label=parent_room_label,
            parent_thread_id=reference.thread_id,
            fork_point_event_id=reference.event_id,
        )
    else:
        text = config.render_prompt(
            "THREAD_FORK_CONTEXT_TEMPLATE",
            parent_thread_id=reference.thread_id,
            fork_point_event_id=reference.event_id,
        )
    return EnrichmentItem(
        key="thread_fork",
        minimal_required=True,
        text=text,
        cache_policy="stable",
        persist=False,
    )


def merge_fork_parent_display_names(
    target_display_names: Mapping[str, str],
    *,
    thread_history: Sequence[ResolvedVisibleMessage],
    room_id: str,
    thread_id: str | None,
    runtime: BotRuntimeView,
) -> Mapping[str, str]:
    """Merge fallback member display names from authorized cross-room fork parents behind target-room names."""
    client = runtime.client
    if client is None or thread_id is None:
        return target_display_names
    parent_rooms = {
        parent_room_id
        for parent_room_id, _ in fork_parent_scopes(thread_history, thread_id, room_id=room_id)
        if parent_room_id != room_id
    }
    if not parent_rooms:
        return target_display_names
    ordered_parent_rooms = dict.fromkeys(
        message.room_id for message in thread_history if message.room_id in parent_rooms
    )
    merged: dict[str, str] = {}
    for parent_room_id in ordered_parent_rooms:
        assert parent_room_id is not None
        parent_room = client.rooms.get(parent_room_id)
        if parent_room is not None:
            merged.update(room_member_display_names(parent_room))
    if not merged:
        return target_display_names
    merged.update(target_display_names)
    return merged


def with_matrix_message_target(
    items: Sequence[EnrichmentItem],
    target_item: EnrichmentItem | None,
) -> tuple[EnrichmentItem, ...]:
    """Replace any hook-provided Matrix target with runtime-owned context."""
    filtered_items = tuple(item for item in items if item.key != MATRIX_MESSAGE_TARGET_ENRICHMENT_KEY)
    if target_item is None:
        return filtered_items
    return (*filtered_items, target_item)


def with_silent_schedule_delivery(
    items: Sequence[EnrichmentItem],
    envelope: MessageEnvelope,
) -> tuple[EnrichmentItem, ...]:
    """Append quiet-delivery guidance, as a ``persist=False`` item, only for silent wakes."""
    enrichment_key = SILENT_SCHEDULE_DELIVERY_ENRICHMENT_KEY
    if not envelope.origin.silent:
        return tuple(items)
    filtered_items = tuple(item for item in items if item.key != enrichment_key)
    return (
        *filtered_items,
        EnrichmentItem(
            key=enrichment_key,
            minimal_required=True,
            text=(
                f"For the automated message just before this guidance, return exactly {SILENT_SCHEDULE_NO_REPLY_TOKEN} "
                "if the check completes routinely without findings. Report findings or failures normally without "
                f"{SILENT_SCHEDULE_NO_REPLY_TOKEN}."
            ),
            persist=False,
        ),
    )


def _timestamp_thread_history_user_turns(
    thread_history: Sequence[ResolvedVisibleMessage],
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    timezone: str,
) -> list[ResolvedVisibleMessage]:
    """Add local timestamps to user-authored thread history entries."""
    timestamped_history: list[ResolvedVisibleMessage] = []
    registry = entity_identity_registry(config, runtime_paths)
    for message in thread_history:
        is_user_turn = (
            isinstance(message.content.get(ORIGINAL_SENDER_KEY), str)
            or registry.current_entity_name_for_user_id(message.sender) is None
        )
        if not is_user_turn:
            timestamped_history.append(message)
            continue

        timestamped_body = prefix_user_turn_time(
            message.body,
            timezone=timezone,
            timestamp_ms=message.timestamp,
        )
        timestamped_history.append(replace_visible_message(message, body=timestamped_body))
    return timestamped_history


def prepare_memory_and_model_context(
    prompt: str,
    thread_history: Sequence[ResolvedVisibleMessage],
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    timezone: str,
    model_prompt: str | None = None,
) -> tuple[str, Sequence[ResolvedVisibleMessage], str, list[ResolvedVisibleMessage]]:
    """Return raw memory inputs alongside timestamped model-facing context."""
    model_prompt_content = model_prompt or prompt
    if model_prompt is not None and prompt:
        normalized_model_prompt = model_prompt.strip()
        normalized_prompt = prompt.strip()
        normalized_model_prompt_without_time = strip_user_turn_time_prefix(normalized_model_prompt)
        if (
            normalized_model_prompt == normalized_prompt
            or normalized_model_prompt.startswith(f"{normalized_prompt}\n\n")
            or normalized_model_prompt_without_time == normalized_prompt
            or normalized_model_prompt_without_time.startswith(f"{normalized_prompt}\n\n")
        ):
            model_prompt_content = model_prompt
        else:
            model_prompt_content = f"{prompt}\n\n{model_prompt}"
    model_thread_history = _timestamp_thread_history_user_turns(
        thread_history,
        config=config,
        runtime_paths=runtime_paths,
        timezone=timezone,
    )
    return prompt, thread_history, model_prompt_content, model_thread_history


def interrupted_attempt_model_prompt(
    model_prompt: str,
    *,
    span_kind: rl.SpanKind,
    stopped_work: tuple[Segment, ...],
    recorded: tuple[ToolTraceEntry, ...],
) -> str | None:
    """Return the model prompt telling a new attempt what its stopped attempts showed and which tool calls they made.

    ``stopped_work`` holds the answers a replay resumes below, and ``recorded`` the tool calls the reply's
    records hold, the only account of its calls, since a stopped attempt's running calls no longer show as running;
    an inline delegation leaves no record of its own. Returns None when there is nothing to tell.
    """
    if stopped_work or recorded:
        completed_tools, interrupted_tools = _split_recorded_calls(recorded)
        prose = (strip_matching_visible_tool_markers(segment.text, segment.tool_trace) for segment in stopped_work)
        attempt = render_stopped_attempt(
            partial_text="\n\n".join(text for part in prose if (text := strip_team_display(part.strip()))),
            completed_tools=completed_tools,
            interrupted_tools=interrupted_tools,
        )
        head = (
            _INTERRUPTED_ATTEMPT_INSTRUCTION
            if stopped_work
            else "Your previous attempt at replying to the current message was interrupted by a restart before it finished."
        )
        if recorded:
            head += f" {_attempt_tool_calls_instruction(completed_tools, interrupted_tools)}"
        instruction = f"{head}\n\n{attempt}"
    elif span_kind is rl.SpanKind.REPLAY:
        # The attempt showed nothing of its work, which is not proof it did none.
        instruction = _UNKNOWN_ATTEMPT_INSTRUCTION
    else:
        # A regeneration nothing interrupted, or whose interrupted attempt made no tool call.
        return None
    account = render_enrichment_block([EnrichmentItem(key="interrupted_attempt", text=instruction)])
    return f"{model_prompt.rstrip()}\n\n{account}"
