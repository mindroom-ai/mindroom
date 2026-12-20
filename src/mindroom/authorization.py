"""Authorization utilities for sender and per-agent access checks."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

from mindroom.access_policy import resolve_responder_access
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.entity_resolution import (
    MissingManagedEntityAccountError,
    configured_routable_entity_ids_for_room,
    current_entity_id,
    entity_identity_registry,
)
from mindroom.logging_config import get_logger
from mindroom.matrix.identity import try_parse_historical_matrix_user_id
from mindroom.matrix.room_membership import (
    cached_joined_member_ids,
    ensure_room_membership_synced,
    room_membership_is_complete,
)
from mindroom.requester_identity import (
    equivalent_requester_ids,
    is_human_requester_id,
    resolve_human_requester_alias,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import nio

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.identity import MatrixID

__all__ = [
    "ReplyMembershipPendingError",
    "ResponderCandidatePermissions",
    "accessed_entities",
    "addressable_responder_names",
    "administrators_pass_access",
    "classify_responder_candidates_from_cached_room",
    "configured_responder_entities_for_room",
    "filter_responders_by_sender_permissions",
    "get_available_responders_in_room",
    "is_requester_joined_to_room",
    "is_sender_allowed_for_agent_credential_management",
    "is_sender_allowed_for_agent_oauth_connection",
    "is_sender_allowed_for_agent_reply_in_room",
    "is_sender_allowed_for_entity_replies_in_room",
    "is_sender_allowed_for_responder",
    "responder_candidate_entities_from_cached_room",
    "responder_candidate_entities_with_membership_refresh",
    "sender_has_explicit_reply_access",
]

logger = get_logger(__name__)


class _ReplyAuthorizationDecision(Enum):
    """Separate a proven denial from temporarily unresolved membership."""

    ALLOWED = "allowed"
    DENIED = "denied"
    PENDING = "pending"


class ReplyMembershipPendingError(RuntimeError):
    """The exact journal source must retry after authoritative membership refresh."""

    def __init__(self) -> None:
        super().__init__("Reply authorization awaits authoritative room membership")


def is_sender_allowed_for_responder(
    sender_id: str,
    entity_name: str,
    room_id: str | None,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    *,
    require_resolved_membership: bool = False,
) -> bool:
    """Apply the complete membership policy, failing closed on uncertainty.

    This answers whether a sender may converse with one responder. ``room_id``
    only adds the opt-in ``access.current_room_members`` grant; it never proves
    that the sender belongs to that room. Callers acting on a requester-chosen
    target room must additionally require current membership of that room.
    """
    decision = _responder_reply_authorization(
        sender_id,
        entity_name,
        room_id,
        config,
        runtime_paths,
        membership_index,
    )
    if require_resolved_membership and decision is _ReplyAuthorizationDecision.PENDING:
        raise ReplyMembershipPendingError
    return decision is _ReplyAuthorizationDecision.ALLOWED


def _responder_reply_authorization(
    sender_id: str,
    entity_name: str,
    room_id: str | None,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    *,
    observed_room: nio.MatrixRoom | None = None,
) -> _ReplyAuthorizationDecision:
    """Allow any proven grant before considering unresolved relevant membership.

    A responder always admits its own account; other MindRoom accounts need a grant like any requester.
    ``observed_room`` is the answering bot's own synced view of ``room_id``. Its roster never grants
    access; it only lets a same-room denial wait briefly for the room's observer to apply a join.
    """
    allowed = _is_own_account(sender_id, entity_name, runtime_paths)
    resolved_sender = resolve_human_requester_alias(sender_id, config, runtime_paths)
    access = resolve_responder_access(config, entity_name)
    allowed = allowed or _explicit_reply_grant(resolved_sender, entity_name, config, access.users)
    allowed = allowed or (
        room_id is not None
        and access.current_room_members
        and membership_index.is_current_room_member(resolved_sender, room_id, config, runtime_paths)
    )
    allowed = allowed or (
        bool(access.members_of_rooms)
        and membership_index.is_allowed(
            resolved_sender,
            access.members_of_rooms,
            config,
            runtime_paths,
        )
    )
    if allowed:
        return _ReplyAuthorizationDecision.ALLOWED
    if membership_index.grants_pending(
        config,
        joined_rooms=access.members_of_rooms,
        current_room_id=room_id if access.current_room_members else None,
    ):
        return _ReplyAuthorizationDecision.PENDING
    if (
        room_id is not None
        and observed_room is not None
        and observed_room.room_id == room_id
        and membership_index.awaits_observer_join(
            resolved_sender,
            room_id,
            cached_joined_member_ids(observed_room),
            room_keys=access.members_of_rooms,
            current_room=access.current_room_members,
            config=config,
            runtime_paths=runtime_paths,
        )
    ):
        logger.info("reply_authorization_awaits_observer_join", room_id=room_id, entity_name=entity_name)
        return _ReplyAuthorizationDecision.PENDING
    return _ReplyAuthorizationDecision.DENIED


def _explicit_reply_grant(sender_id: str, entity_name: str, config: Config, users: Sequence[str]) -> bool:
    return (sender_id in config.administrators and administrators_pass_access(config, entity_name)) or any(
        fnmatchcase(sender_id, user) for user in users
    )


def sender_has_explicit_reply_access(
    sender_id: str,
    entity_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Check the reply policy's user and applicable admin grants, excluding room and own-account access."""
    sender_id = resolve_human_requester_alias(sender_id, config, runtime_paths)
    return _explicit_reply_grant(sender_id, entity_name, config, resolve_responder_access(config, entity_name).users)


def administrators_pass_access(config: Config, entity_name: str) -> bool:
    """Return whether administrators pass this responder's access: not for a generated agent or a team with one.

    A personal or created agent serves its owners, so only its own ``access`` admits anyone else.
    """
    members = config.teams[entity_name].agents if entity_name in config.teams else [entity_name]
    return all(config.generated_agent(member) is None for member in members)


def accessed_entities(config: Config, recipient: str, actor: str) -> set[str]:
    """Return the entities the requester must still reach: a configured team's access grants its exact members.

    *recipient* is the bot that answers, and *actor* the agent that acts through it. An ordinary agent's bot is
    no grant for another agent, so both are asked for.
    """
    team = config.teams.get(recipient)
    if team is not None and actor in team.agents:
        return {recipient}
    return {recipient, actor}


def is_sender_allowed_for_agent_reply_in_room(
    sender_id: str,
    agent_name: str,
    config: Config,
    room_id: str,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    *,
    require_resolved_membership: bool = False,
    observed_room: nio.MatrixRoom | None = None,
) -> bool:
    """Require conversation access to one agent, evaluated for one current room.

    ``room_id`` is the conversation the sender is already part of, not a target
    room this predicate entitles them to; see ``is_sender_allowed_for_responder``.
    ``observed_room`` is the answering bot's own synced view of that room.
    """
    return is_sender_allowed_for_entity_replies_in_room(
        sender_id,
        (agent_name,),
        config,
        room_id,
        runtime_paths,
        membership_index,
        require_resolved_membership=require_resolved_membership,
        observed_room=observed_room,
    )


def is_sender_allowed_for_entity_replies_in_room(
    sender_id: str,
    entity_names: Iterable[str],
    config: Config,
    room_id: str,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    *,
    require_resolved_membership: bool = False,
    observed_room: nio.MatrixRoom | None = None,
) -> bool:
    """Require conversation access to every execution entity for one current room.

    ``room_id`` is the conversation the sender is already part of, not a target
    room this predicate entitles them to; see ``is_sender_allowed_for_responder``.
    ``observed_room`` is the answering bot's own synced view of that room.
    """
    decisions = {
        _responder_reply_authorization(
            sender_id,
            entity_name,
            room_id,
            config,
            runtime_paths,
            membership_index,
            observed_room=observed_room,
        )
        for entity_name in entity_names
    }
    if _ReplyAuthorizationDecision.DENIED in decisions:
        return False
    if _ReplyAuthorizationDecision.PENDING in decisions:
        if require_resolved_membership:
            raise ReplyMembershipPendingError
        return False
    return True


def _is_own_account(sender_id: str, entity_name: str, runtime_paths: RuntimePaths) -> bool:
    """Return whether a sender is the responder's own prepared Matrix account."""
    try:
        return sender_id == current_entity_id(entity_name, runtime_paths).full_id
    except MissingManagedEntityAccountError:
        return False


def is_sender_allowed_for_agent_credential_management(
    sender_id: str,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Check whether a dashboard requester may manage credentials for one agent."""
    agent = config.agents.get(agent_name)
    if agent is None:
        return False
    resolved_sender = resolve_human_requester_alias(sender_id, config, runtime_paths)
    return resolved_sender in config.administrators or resolved_sender in agent.credential_managers


def is_sender_allowed_for_agent_oauth_connection(
    sender_id: str,
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    *,
    requester_owned: bool,
) -> bool:
    """Check whether a requester may connect or reset one of an agent's OAuth accounts.

    Administrators and credential managers may manage any of the agent's connections, and every
    requester may manage their own connection to a private agent. A requester-owned connection
    holds only the requester's own credentials, so anyone who may use the agent may manage it,
    as on the Connections portal. Callers must resolve the credentials to the authenticated
    requester's own user or user-agent target before relying on either requester rule.
    """
    agent = config.agents.get(agent_name)
    if not sender_id or agent is None:
        return False
    if agent.private is not None or is_sender_allowed_for_agent_credential_management(
        sender_id,
        agent_name,
        config,
        runtime_paths,
    ):
        return True
    return (
        requester_owned
        and try_parse_historical_matrix_user_id(sender_id) is not None
        and is_human_requester_id(sender_id, config, runtime_paths)
        and is_sender_allowed_for_responder(sender_id, agent_name, None, config, runtime_paths, membership_index)
    )


def filter_responders_by_sender_permissions(
    responders: Sequence[MatrixID],
    sender_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    room_id: str | None = None,
) -> list[MatrixID]:
    """Return only responders that may reply to *sender_id* per config rules."""
    registry = entity_identity_registry(config, runtime_paths)
    result: list[MatrixID] = []
    for responder in responders:
        name = registry.current_entity_name_for_user_id(responder.full_id, include_router=False)
        if name is not None and is_sender_allowed_for_responder(
            sender_id,
            name,
            room_id,
            config,
            runtime_paths,
            membership_index,
        ):
            result.append(responder)
    return result


def addressable_responder_names(
    sender_id: str,
    room_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
) -> tuple[str, ...]:
    """Return every configured agent, team, and the router that *sender_id* may converse with in *room_id*."""
    return tuple(
        entity_name
        for entity_name in (*config.agents, *config.teams, ROUTER_AGENT_NAME)
        if is_sender_allowed_for_responder(sender_id, entity_name, room_id, config, runtime_paths, membership_index)
    )


def _available_responders_from_member_ids(
    member_ids: Iterable[str],
    config: Config,
    runtime_paths: RuntimePaths,
) -> list[MatrixID]:
    """Return non-router responder IDs present in one membership snapshot."""
    registry = entity_identity_registry(config, runtime_paths)
    responders: list[MatrixID] = []
    for member_id in member_ids:
        entity_name = registry.current_entity_name_for_user_id(member_id, include_router=False)
        if entity_name is not None:
            responders.append(registry.current_id(entity_name))
    return sorted(responders, key=lambda x: x.full_id)


def get_available_responders_in_room(
    room: nio.MatrixRoom,
    config: Config,
    runtime_paths: RuntimePaths,
) -> list[MatrixID]:
    """Get available responder Matrix IDs in a room.

    The router is excluded because it is not a regular conversation participant.
    """
    return _available_responders_from_member_ids(cached_joined_member_ids(room), config, runtime_paths)


async def is_requester_joined_to_room(
    client: nio.AsyncClient,
    room: nio.MatrixRoom,
    requester_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Return whether a requester, under any of its bridge aliases, is a joined member of the room.

    Invited members do not count, and membership that cannot be refreshed counts as absent.
    """
    if not await ensure_room_membership_synced(client, room, sender_id=requester_id):
        return False
    return not cached_joined_member_ids(room).isdisjoint(equivalent_requester_ids(requester_id, config, runtime_paths))


@dataclass(frozen=True)
class ResponderCandidatePermissions:
    """Separate proven candidates from unresolved grants at durable planning."""

    allowed: list[MatrixID]
    pending: list[MatrixID]


def classify_responder_candidates_from_cached_room(
    room: nio.MatrixRoom,
    sender_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    *,
    require_complete_discovery: bool = False,
) -> ResponderCandidatePermissions:
    """Classify known candidates, requiring complete discovery before strict denial.

    A proven grant remains usable when an ad-hoc member snapshot is partial.
    """
    responders = configured_responder_entities_for_room(room, config, runtime_paths)
    complete = room_membership_is_complete(room)
    discovery_complete = responders is not None or complete
    if responders is None:
        responders = get_available_responders_in_room(room, config, runtime_paths)
    elif complete:
        joined = cached_joined_member_ids(room)
        responders = [responder for responder in responders if responder.full_id in joined]
    registry = entity_identity_registry(config, runtime_paths)
    allowed: list[MatrixID] = []
    pending: list[MatrixID] = []
    for responder in responders:
        name = registry.current_entity_name_for_user_id(responder.full_id, include_router=False)
        if name is None:
            continue
        decision = _responder_reply_authorization(
            sender_id,
            name,
            room.room_id,
            config,
            runtime_paths,
            membership_index,
            observed_room=room,
        )
        if decision is _ReplyAuthorizationDecision.ALLOWED:
            allowed.append(responder)
        elif decision is _ReplyAuthorizationDecision.PENDING:
            pending.append(responder)
    if require_complete_discovery and not allowed and not discovery_complete:
        raise ReplyMembershipPendingError
    return ResponderCandidatePermissions(allowed, pending)


def responder_candidate_entities_from_cached_room(
    room: nio.MatrixRoom,
    sender_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
) -> list[MatrixID]:
    """Return sender-visible responder candidates without refreshing Matrix membership."""
    return classify_responder_candidates_from_cached_room(
        room,
        sender_id,
        config,
        runtime_paths,
        membership_index,
    ).allowed


def configured_responder_entities_for_room(
    room: nio.MatrixRoom,
    config: Config,
    runtime_paths: RuntimePaths,
) -> list[MatrixID] | None:
    """Return configured-room responders before permissions, or None for ad-hoc rooms."""
    room_alias = room.canonical_alias
    room_aliases = (room_alias,) if isinstance(room_alias, str) and room_alias else ()
    return (
        configured_routable_entity_ids_for_room(
            config,
            room.room_id,
            runtime_paths,
            room_aliases=room_aliases,
        )
        or None
    )


async def responder_candidate_entities_with_membership_refresh(
    client: nio.AsyncClient,
    room: nio.MatrixRoom,
    sender_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
) -> list[MatrixID]:
    """Return candidates, refreshing unsynced ad-hoc room membership when possible."""
    if configured_responder_entities_for_room(room, config, runtime_paths) is None:
        await ensure_room_membership_synced(client, room, sender_id=sender_id)
    return responder_candidate_entities_from_cached_room(room, sender_id, config, runtime_paths, membership_index)
