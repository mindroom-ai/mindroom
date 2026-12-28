"""Authoritative Matrix membership and readable root scope for model selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import nio

from mindroom.ai_policy import model_selection_refusal
from mindroom.authorization import is_sender_allowed_for_responder, responder_candidate_entities_from_cached_room
from mindroom.budgets.monitor import budget_model
from mindroom.config.models import split_model_reference
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.entity_resolution import entity_identity_registry
from mindroom.matrix.conversation_hydration import readable_event
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.joined_members import read_joined_room
from mindroom.matrix.room_membership import cached_joined_member_ids

if TYPE_CHECKING:
    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.turn_model import TurnBudget


__all__ = [
    "ModelPickerScope",
    "joined_model_picker_entities",
    "model_picker_thread_root_denial",
    "model_reset_targets",
    "model_selection_targets",
    "resolve_selectable_model",
    "validate_model_picker_scope",
]


@dataclass(frozen=True, slots=True)
class ModelPickerScope:
    """Currently joined agents and requester-visible responding entities, each with its account's Matrix ID."""

    agent_user_ids: tuple[str, ...]
    entity_user_ids: tuple[tuple[str, str], ...]


async def model_picker_thread_root_denial(client: nio.AsyncClient, room_id: str, thread_id: str) -> str | None:
    """Return why the thread root is not a readable root of this room, or None."""
    try:
        response = await client.room_get_event(room_id, thread_id)
        if not isinstance(response, nio.RoomGetEventResponse):
            return "thread_root_unavailable"
        event = readable_event(client, response.event)
    except (nio.EncryptionError, OSError, TimeoutError):
        return "scope_check_error"
    if not isinstance(event, nio.RoomMessage) or event.event_id != thread_id:
        return "thread_root_unreadable"
    source = event.source
    if source.get("room_id", room_id) != room_id or "redacted_because" in source.get("unsigned", {}):
        return "thread_root_unreadable"
    # A thread child, edit, or plain reply is not proof of a root. Inspect the
    # readable event only: encrypted outer relation hints are untrusted.
    return None if EventInfo.from_event(source).can_be_thread_root else "not_thread_root"


async def validate_model_picker_scope(
    *,
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    room_id: str,
    requester_user_id: str,
    thread_id: str | None,
    plain: bool = False,
) -> ModelPickerScope | str:
    """Require the requester, the answering account and eligible agents actually joined, and an optional root.

    If this check reads a root, refresh membership again to catch changes during that lookup.
    A denied scope returns a short stable reason for diagnostic logs.
    """
    required = {requester_user_id, client.user_id}
    try:
        room = await read_joined_room(client, room_id, plain=plain)
        if thread_id is not None and room is not None and required.issubset(room.users):
            if (denial := await model_picker_thread_root_denial(client, room_id, thread_id)) is not None:
                return denial
            room = await read_joined_room(client, room_id, plain=plain)
    except (nio.EncryptionError, OSError, TimeoutError):
        return "scope_check_error"
    if room is None:
        return "room_unavailable"
    if not required.issubset(room.users):
        return "not_joined"
    entity_user_ids = joined_model_picker_entities(room, requester_user_id, config, runtime_paths, membership_index)
    agents = tuple(user_id for name, user_id in entity_user_ids if name in config.agents)
    return ModelPickerScope(agents, entity_user_ids) if agents else "no_addressable_agent"


def joined_model_picker_entities(
    room: nio.MatrixRoom,
    requester_user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
) -> tuple[tuple[str, str], ...]:
    """Return requester-visible model selection entities that actually joined this room."""
    registry = entity_identity_registry(config, runtime_paths)
    joined = cached_joined_member_ids(room)
    return tuple(
        (name, candidate.full_id)
        for candidate in responder_candidate_entities_from_cached_room(
            room,
            requester_user_id,
            config,
            runtime_paths,
            membership_index,
        )
        if candidate.full_id in joined
        if (name := registry.current_entity_name_for_user_id(candidate.full_id, include_router=False)) is not None
    )


def model_selection_targets(
    responders: tuple[str, ...],
    *,
    requester_id: str,
    room_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
) -> tuple[str, ...]:
    """Add the authorized router for storage, not as a responder whose policy limits the selection."""
    if responders and is_sender_allowed_for_responder(
        requester_id,
        ROUTER_AGENT_NAME,
        room_id,
        config,
        runtime_paths,
        membership_index,
    ):
        return (*responders, ROUTER_AGENT_NAME)
    return responders


def model_reset_targets(
    requester_id: str,
    room_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
) -> tuple[str, ...]:
    """Clear saved choices for every authorized responder, even ones temporarily absent from the room."""
    return tuple(
        name
        for name in (*config.agents, *config.teams, ROUTER_AGENT_NAME)
        if is_sender_allowed_for_responder(requester_id, name, room_id, config, runtime_paths, membership_index)
    )


def resolve_selectable_model(
    config: Config,
    runtime_paths: RuntimePaths,
    reference: str,
    selectable: frozenset[str],
    budget: TurnBudget,
) -> str:
    """Return the budgeted choice, or refuse either alias before a caller writes a thread override."""
    if reference not in config.models or split_model_reference(reference)[0] not in selectable:
        raise ValueError(model_selection_refusal(reference))
    resolved = budget_model(
        config,
        runtime_paths,
        budget.monitor,
        budget.requester_id,
        reference,
        log_fallback=budget.log_fallback,
    )
    if resolved not in config.models or split_model_reference(resolved)[0] not in selectable:
        raise ValueError(model_selection_refusal(resolved))
    return resolved
