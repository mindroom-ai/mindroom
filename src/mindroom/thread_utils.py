"""Utilities for thread analysis and agent detection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, Literal, cast

from mindroom import authorization
from mindroom.commands.parsing import command_parser
from mindroom.constants import (
    COPIED_MENTIONS_KEY,
    EXACT_MENTIONS_KEY,
    ROUTER_AGENT_NAME,
    TEAM_MEMBERS_CONTENT_KEY,
    VISIBLE_ROUTER_VOICE_ECHO_KEY,
    VOICE_TRANSCRIPT_KEY,
    WAKE_MENTIONED_KEY,
)
from mindroom.contacts.turns import contact_room
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND, source_kind_from_content
from mindroom.entity_resolution import entity_identity_registry, persisted_owner_matrix_id
from mindroom.matrix.mentions import resolve_mentioned_user_ids_from_text
from mindroom.matrix.room_membership import cached_joined_member_ids, room_membership_is_complete
from mindroom.matrix.visible_body import skips_mentions, visible_content_from_content
from mindroom.matrix_content_keys import (
    NON_TURN_META_NOTICE_CONTENT_KEYS,
    THREAD_SUMMARY_CONTENT_KEY,
    TODO_POKE_CONTENT_KEY,
    is_member_notification,
)
from mindroom.requester_identity import is_human_requester_id, resolve_human_requester_alias

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence

    import nio

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.entity_resolution import EntityIdentityRegistry
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.matrix.identity import MatrixID

__all__ = [
    "AgentResponseDecision",
    "RoomMentionAnalysis",
    "analyze_message_mentions",
    "command_mention_names",
    "counts_as_thread_participation",
    "decide_agent_response",
    "explicit_team_request_members",
    "get_agents_in_thread",
    "get_last_thread_responder",
    "has_multiple_non_agent_users_in_thread",
    "history_mentioned_user_ids",
    "is_uncontested_responder",
    "local_thread_history",
    "mentions_another_participant",
    "mentions_owner_alone",
    "merge_mention_analyses",
    "thread_participation_messages",
    "thread_requires_explicit_agent_targeting",
    "unjoined_mentions_in_sources",
]

# Matches <a href="https://matrix.to/#/@user:domain">...</a> pills used by bridges.
# Accepts both single and double quotes (mautrix bridges use single quotes).
# Requires @localpart:domain format to avoid feeding malformed IDs to MatrixID.parse.
_MATRIX_PILL_RE = re.compile(r"""href=["']https://matrix\.to/#/(@[^"':]+:[^"']+)["']""")
# A 64 KiB Matrix event holds fewer than 10,000 user IDs, so only a resolved long-text sidecar lists more.
_MAX_MENTIONED_USER_IDS = 10_000

_AgentResponseSkipReason = Literal[
    "sender_not_allowed",
    "agent_not_available",
    "other_explicit_mention",
    "multiple_non_agent_users_in_thread",
    "multiple_agents_in_thread",
    "different_agent_in_thread",
    "not_single_responder",
]


@dataclass(frozen=True)
class AgentResponseDecision:
    """Individual response decision plus the policy branch that produced a skip."""

    should_respond: bool
    skip_reason: _AgentResponseSkipReason | None = None
    sender_visible_thread_agents: tuple[MatrixID, ...] = ()


@dataclass(frozen=True, slots=True)
class RoomMentionAnalysis:
    """Separate mentions that target this room from configured entities proven absent."""

    mentioned_agents: list[MatrixID]
    unjoined_mentioned_agents: list[MatrixID]
    raw_mentioned_agents: list[MatrixID]
    am_i_mentioned: bool
    has_non_agent_mentions: bool

    @classmethod
    def empty(cls) -> RoomMentionAnalysis:
        """Return the facts for a message whose mentions are skipped."""
        return cls([], [], [], False, False)


def merge_mention_analyses(facts: Iterable[RoomMentionAnalysis]) -> RoomMentionAnalysis:
    """Union mention facts in source order, keeping each target only once."""
    analyses = tuple(facts)
    return RoomMentionAnalysis(
        list(dict.fromkeys(agent for fact in analyses for agent in fact.mentioned_agents)),
        list(dict.fromkeys(agent for fact in analyses for agent in fact.unjoined_mentioned_agents)),
        list(dict.fromkeys(agent for fact in analyses for agent in fact.raw_mentioned_agents)),
        any(fact.am_i_mentioned for fact in analyses),
        any(fact.has_non_agent_mentions for fact in analyses),
    )


def _extract_mentioned_user_ids(
    content: dict[str, object],
    config: Config,
    runtime_paths: RuntimePaths,
) -> list[str]:
    """Extract mentioned user IDs from message content, without agents and teams when its mentions wake no agent.

    The owner account stays listed: it answers nobody, so a message aimed at it is aimed at no agent either way.
    """
    user_ids = _listed_or_found_user_ids(content, config, runtime_paths)
    if content.get(WAKE_MENTIONED_KEY) is not False:
        return user_ids
    registry = entity_identity_registry(config, runtime_paths)
    return [user_id for user_id in user_ids if not registry.is_managed_user_id(user_id, include_router=False)]


def history_mentioned_user_ids(
    content: dict[str, Any],
    config: Config,
    runtime_paths: RuntimePaths,
) -> list[str]:
    """Return the user IDs a thread message counts as mentioning when a later message reads the thread's history."""
    if not skips_mentions(content):
        return _extract_mentioned_user_ids(content, config, runtime_paths)
    # A skip-marked message mentions nobody, but a thread-move copy keeps whom its original mentioned.
    copied = content.get(COPIED_MENTIONS_KEY)
    if not isinstance(copied, list):
        return []
    return [user_id for user_id in copied[:_MAX_MENTIONED_USER_IDS] if isinstance(user_id, str)]


def _listed_or_found_user_ids(
    content: dict[str, object],
    config: Config,
    runtime_paths: RuntimePaths,
) -> list[str]:
    """Return the user IDs a message lists or, failing that, the ones found in its text.

    Checks ``m.mentions.user_ids`` first, and takes it as the whole list when the
    content marks it exact. Otherwise, when that field is absent or empty, falls
    back to Matrix HTML pills and finally raw visible-body mention tokens.
    """
    explicit = _explicit_mentioned_user_ids(content)
    if explicit is not None:
        return explicit
    body = content.get("body")
    return resolve_mentioned_user_ids_from_text(body, config, runtime_paths) if isinstance(body, str) else []


def _explicit_mentioned_user_ids(content: Mapping[str, object]) -> list[str] | None:
    """Read Matrix mention metadata or HTML pills from visible content, never from plain text."""
    mentions = content.get("m.mentions")
    raw_user_ids = cast("dict[str, object]", mentions).get("user_ids") if isinstance(mentions, dict) else None
    user_ids = raw_user_ids if isinstance(raw_user_ids, list) else []
    if user_ids or content.get(EXACT_MENTIONS_KEY) is True:
        return [user_id for user_id in user_ids[:_MAX_MENTIONED_USER_IDS] if isinstance(user_id, str)]
    formatted_body = content.get("formatted_body")
    if isinstance(formatted_body, str) and (pills := _MATRIX_PILL_RE.findall(formatted_body)):
        return pills[:_MAX_MENTIONED_USER_IDS]
    return None


def command_mention_names(
    content: Mapping[str, object],
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[str, ...]:
    """Return the names and Matrix IDs of agents and teams a message's pills can use to aim a command."""
    if not (user_ids := _explicit_mentioned_user_ids(visible_content_from_content(content))):
        return ()
    registry = entity_identity_registry(config, runtime_paths)
    return tuple(
        name
        for user_id in user_ids
        if (entity := registry.current_entity_name_for_user_id(user_id, include_router=False)) is not None
        for name in (config.entity_display_name(entity), entity, user_id[1:], user_id[1:].partition(":")[0])
    )


def _split_room_mentioned_agents(
    raw_mentioned_agents: Sequence[MatrixID],
    room: nio.MatrixRoom,
) -> tuple[list[MatrixID], list[MatrixID]]:
    """Partition mentions in message order, treating unknown membership as joined."""
    if not raw_mentioned_agents or not room_membership_is_complete(room):
        return list(raw_mentioned_agents), []
    joined = cached_joined_member_ids(room)
    live: list[MatrixID] = []
    unjoined: list[MatrixID] = []
    for agent in raw_mentioned_agents:
        (live if agent.full_id in joined else unjoined).append(agent)
    return live, unjoined


def analyze_message_mentions(
    event_source: dict,
    agent_id: MatrixID | None,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    room: nio.MatrixRoom,
    trust_skip_mentions: bool = False,
) -> RoomMentionAnalysis:
    """Resolve managed and human room mentions, failing closed on incomplete membership."""
    raw_content = event_source.get("content", {})
    if trust_skip_mentions and skips_mentions(raw_content):
        return RoomMentionAnalysis.empty()
    content = visible_content_from_content(raw_content) if isinstance(raw_content, dict) else {}
    all_mentioned_ids = _extract_mentioned_user_ids(content, config, runtime_paths)
    registry = entity_identity_registry(config, runtime_paths)
    raw = _agents_from_user_ids(all_mentioned_ids, registry)
    live, unjoined = _split_room_mentioned_agents(raw, room)
    non_agent_mentions = [
        uid
        for uid in all_mentioned_ids
        if not registry.is_managed_user_id(uid, include_router=False) and uid not in config.bot_accounts
    ]
    has_non_agent_mentions = persisted_owner_matrix_id(runtime_paths) in all_mentioned_ids or (
        bool(non_agent_mentions)
        and (not room_membership_is_complete(room) or not cached_joined_member_ids(room).isdisjoint(non_agent_mentions))
    )

    return RoomMentionAnalysis(live, unjoined, raw, agent_id in raw, has_non_agent_mentions)


def unjoined_mentions_in_sources(
    sources: Iterable[ResolvedVisibleMessage],
    room: nio.MatrixRoom,
    config: Config,
    runtime_paths: RuntimePaths,
) -> list[MatrixID]:
    """Collect absent mentions from readable sources without trusting a user's skip marker."""
    registry = entity_identity_registry(config, runtime_paths)
    return merge_mention_analyses(
        analyze_message_mentions(
            {"content": source.content},
            None,
            config,
            runtime_paths,
            room=room,
            trust_skip_mentions=registry.current_entity_name_for_user_id(source.sender) is not None,
        )
        for source in sources
    ).unjoined_mentioned_agents


def mentions_owner_alone(content: Mapping[str, Any], config: Config, runtime_paths: RuntimePaths) -> bool:
    """Return whether a message's mentions, listed or found in its text, name the owner account and no agent or team."""
    user_ids = _extract_mentioned_user_ids(visible_content_from_content(dict(content)), config, runtime_paths)
    registry = entity_identity_registry(config, runtime_paths)
    return persisted_owner_matrix_id(runtime_paths) in user_ids and not _agents_from_user_ids(user_ids, registry)


def explicit_team_request_members(
    group: Sequence[MatrixID],
    live: Collection[MatrixID],
    requester_user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    *,
    room_id: str,
    answering_agent: MatrixID,
) -> list[MatrixID] | None:
    """Return two or more distinct, visible agents named in a single message."""
    if len(group) < 2:
        return None
    registry = entity_identity_registry(config, runtime_paths)
    agents = [
        agent
        for agent in dict.fromkeys(group)
        if registry.current_entity_name_for_user_id(agent.full_id, include_router=False) in config.agents
    ]
    # A contact turn runs as the owner. Its counterparty must not learn which off-room agents the owner can address.
    if len(agents) < 2 or contact_room(
        config,
        runtime_paths,
        room_id,
        registry.entity_name_or_username(answering_agent),
    ):
        return None
    visible = set(live).union(
        authorization.filter_responders_by_sender_permissions(
            [agent for agent in agents if agent not in live],
            requester_user_id,
            config,
            runtime_paths,
            membership_index,
            room_id=None,
        ),
    )
    members = [agent for agent in agents if agent in visible]
    return members if len(members) >= 2 else None


def mentions_another_participant(
    event_source: dict,
    agent_id: MatrixID,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    room: nio.MatrixRoom,
    requester_user_id: str | None = None,
    membership_index: AgentReplyMembershipIndex | None = None,
    trust_skip_mentions: bool = False,
) -> bool | None:
    """Return ``False`` for self, ``True`` for other participants or a visible team request, else ``None``."""
    analysis = analyze_message_mentions(
        event_source,
        agent_id,
        config,
        runtime_paths,
        room=room,
        trust_skip_mentions=trust_skip_mentions,
    )
    if analysis.am_i_mentioned:
        return False
    if analysis.mentioned_agents or analysis.has_non_agent_mentions:
        return True
    if (
        requester_user_id is not None
        and membership_index is not None
        and explicit_team_request_members(
            analysis.raw_mentioned_agents,
            (),
            requester_user_id,
            config,
            runtime_paths,
            membership_index,
            room_id=room.room_id,
            answering_agent=agent_id,
        )
        is not None
    ):
        return True
    return None


def local_thread_history(
    history: Iterable[ResolvedVisibleMessage],
    room_id: str | None,
) -> Iterator[ResolvedVisibleMessage]:
    """Exclude only foreign cross-room fork prefix rows."""
    return (msg for msg in history if room_id is None or msg.room_id in (None, room_id))


def counts_as_thread_participation(content: Mapping[str, object], *, managed_sender: bool) -> bool:
    """Count conversation messages, not member notifications or managed runtime bookkeeping."""
    if is_member_notification(content):
        return False
    return not managed_sender or not (
        source_kind_from_content(content) == TRUSTED_INTERNAL_RELAY_SOURCE_KIND
        or content.get(VOICE_TRANSCRIPT_KEY)
        or content.get(VISIBLE_ROUTER_VOICE_ECHO_KEY)
        or any(
            key in content
            for key in (THREAD_SUMMARY_CONTENT_KEY, TODO_POKE_CONTENT_KEY, *NON_TURN_META_NOTICE_CONTENT_KEYS)
        )
    )


def thread_participation_messages(
    history: Iterable[ResolvedVisibleMessage],
    config: Config,
    registry: EntityIdentityRegistry,
    *,
    room_id: str | None = None,
) -> Iterator[tuple[ResolvedVisibleMessage, str | None, tuple[str, ...] | None]]:
    """Yield local conversation messages with their managed sender and, only for ad hoc replies, member names."""
    for msg in local_thread_history(history, room_id):
        content = msg.content
        sender = registry.current_entity_name_for_user_id(msg.sender, include_router=True)
        if not counts_as_thread_participation(content, managed_sender=sender is not None):
            continue
        if sender is None:
            yield msg, None, None
            continue
        members = content.get(TEAM_MEMBERS_CONTENT_KEY)
        team = None
        if sender not in config.teams and isinstance(members, list) and all(isinstance(name, str) for name in members):
            team = tuple(dict.fromkeys(name for name in members if name in config.agents))
        yield msg, sender, team


def get_agents_in_thread(
    thread_history: Sequence[ResolvedVisibleMessage],
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    room_id: str | None = None,
) -> list[MatrixID]:
    """Return local participating agents and teams in order of first participation, excluding the owner account."""
    registry = entity_identity_registry(config, runtime_paths)
    names: dict[str, None] = {}
    for _, sender, members in thread_participation_messages(thread_history, config, registry, room_id=room_id):
        if sender is not None and sender != ROUTER_AGENT_NAME:
            names.setdefault(sender)
        for member in members or ():
            names.setdefault(member)
    return [registry.current_id(name) for name in names]


def is_uncontested_responder(
    candidates: Sequence[MatrixID],
    responder_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    room_id: str,
    thread_history: Sequence[ResolvedVisibleMessage] | None,
) -> bool:
    """Require an eligible responder with no competition in the room or, when given, the thread."""
    competitors = {candidate for candidate in candidates if candidate.full_id != responder_id}
    return any(candidate.full_id == responder_id for candidate in candidates) and (
        not competitors
        or (
            thread_history is not None
            and competitors.isdisjoint(get_agents_in_thread(thread_history, config, runtime_paths, room_id=room_id))
        )
    )


def get_last_thread_responder(
    thread_history: Sequence[ResolvedVisibleMessage],
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    room_id: str | None = None,
    eligible_agent_names: Collection[str] | None = None,
) -> str | tuple[str, ...] | None:
    """Return the last eligible local solo responder or the exact shared members of the last ad hoc team."""
    registry = entity_identity_registry(config, runtime_paths)
    eligible = registry.current_ids if eligible_agent_names is None else eligible_agent_names
    for _, sender, members in thread_participation_messages(
        reversed(thread_history),
        config,
        registry,
        room_id=room_id,
    ):
        if sender is None or sender == ROUTER_AGENT_NAME:
            continue
        if members:
            unsupported_agents = config.get_unsupported_team_agents(list(members), allow_direct_private_agents=False)
            eligible_members = tuple(name for name in members if name in eligible and name not in unsupported_agents)
            if eligible_members:
                return eligible_members if len(eligible_members) > 1 else eligible_members[0]
        if sender in eligible:
            return sender
    return None


def _agents_from_user_ids(user_ids: Iterable[str], registry: EntityIdentityRegistry) -> list[MatrixID]:
    """Return agent MatrixIDs from a list of raw Matrix user ID strings."""
    agents: list[MatrixID] = []
    for user_id in user_ids:
        agent_name = registry.current_entity_name_for_user_id(user_id, include_router=False)
        if agent_name is not None:
            agents.append(registry.current_id(agent_name))
    return agents


def _is_command_message(msg: ResolvedVisibleMessage, config: Config, runtime_paths: RuntimePaths) -> bool:
    visible = visible_content_from_content(msg.content)
    if visible.get("msgtype") not in (None, "m.text", "m.emote"):
        return False
    visible_body = visible.get("body")
    body = visible_body if isinstance(visible_body, str) else msg.body
    mention_names = command_mention_names(msg.content, config, runtime_paths)
    # Historical plugin commands are identified by their saved event claims, not today's registry.
    is_command = command_parser.parse(body, mention_names) is not None
    return is_command and not mentions_owner_alone(msg.content, config, runtime_paths)


def has_multiple_non_agent_users_in_thread(
    thread_history: Sequence[ResolvedVisibleMessage],
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    current_sender_id: str | None = None,
    room_id: str | None = None,
    command_event_ids: frozenset[str] = frozenset(),
) -> bool:
    """Return True when more than one human has contributed to the conversation in the thread.

    Senders that are MindRoom agents or listed in ``config.bot_accounts`` are
    excluded from the count. Human bridge aliases count as their canonical
    identity, without changing the original message sender. Cross-room fork
    prefix messages (whose ``room_id`` differs from ``room_id``) are ignored so
    destination-local participation governs routing. MindRoom commands and
    bare ``/goal`` usage do not count as conversational participation, including
    commands already claimed by a responder whose spelling no longer parses.
    Member notifications do not count, even from senders not managed here.
    Each distinct sender is classified once: long threads repeat a few
    senders, and classifying one is far costlier than reading a message.
    """

    @cache
    def canonical_human_id(sender: str) -> str | None:
        if sender and is_human_requester_id(sender, config, runtime_paths):
            return resolve_human_requester_alias(sender, config, runtime_paths)
        return None

    non_agent_senders: set[str] = set()
    if current_sender_id is not None and (current_human := canonical_human_id(current_sender_id)) is not None:
        non_agent_senders.add(current_human)
    for msg in local_thread_history(thread_history, room_id):
        if is_member_notification(msg.content):
            continue
        canonical_id = canonical_human_id(msg.sender)
        if (
            canonical_id is None
            or canonical_id in non_agent_senders
            or msg.event_id in command_event_ids
            or _is_command_message(msg, config, runtime_paths)
        ):
            continue
        non_agent_senders.add(canonical_id)
        if len(non_agent_senders) > 1:
            return True
    return False


def thread_requires_explicit_agent_targeting(
    thread_history: Sequence[ResolvedVisibleMessage],
    *,
    sender_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    available_responders_in_room: Sequence[MatrixID] | None = None,
    room_id: str | None = None,
    command_event_ids: frozenset[str] = frozenset(),
) -> bool:
    """Block steward routing when one agent already owns the thread or multiple humans are talking."""
    sender_visible_responders = _filter_thread_agents_for_sender(
        get_agents_in_thread(thread_history, config, runtime_paths, room_id=room_id),
        sender_id,
        config,
        runtime_paths,
        membership_index,
        available_responders_in_room=available_responders_in_room,
    )
    if len(sender_visible_responders) == 1:
        return True
    return has_multiple_non_agent_users_in_thread(
        thread_history,
        config,
        runtime_paths,
        current_sender_id=sender_id,
        room_id=room_id,
        command_event_ids=command_event_ids,
    )


def _filter_thread_agents_for_sender(
    agents_in_thread: Sequence[MatrixID],
    sender_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    *,
    available_responders_in_room: Sequence[MatrixID] | None = None,
) -> list[MatrixID]:
    """Return participating agents that may reply within the sender and room responder boundary."""
    if available_responders_in_room is not None:
        # This pool already includes the current room's authorization decision.
        available_responder_ids = {responder.full_id for responder in available_responders_in_room}
        return [agent for agent in agents_in_thread if agent.full_id in available_responder_ids]
    return authorization.filter_responders_by_sender_permissions(
        agents_in_thread,
        sender_id,
        config,
        runtime_paths,
        membership_index,
    )


def _decide_thread_agent_response(
    *,
    agent_matrix_id: MatrixID,
    sender_id: str,
    thread_history: Sequence[ResolvedVisibleMessage],
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    available_responders: Sequence[MatrixID],
    agents_in_thread: Sequence[MatrixID] | None,
    room_id: str,
    command_event_ids: frozenset[str],
) -> AgentResponseDecision:
    """Decide unmentioned thread continuation for an available agent."""
    if has_multiple_non_agent_users_in_thread(
        thread_history,
        config,
        runtime_paths,
        current_sender_id=sender_id,
        room_id=room_id,
        command_event_ids=command_event_ids,
    ):
        return AgentResponseDecision(False, "multiple_non_agent_users_in_thread")

    thread_agents = agents_in_thread
    if thread_agents is None:
        thread_agents = get_agents_in_thread(thread_history, config, runtime_paths, room_id=room_id)
    sender_visible_thread_agents = _filter_thread_agents_for_sender(
        thread_agents,
        sender_id,
        config,
        runtime_paths,
        membership_index,
        available_responders_in_room=available_responders,
    )
    if sender_visible_thread_agents:
        if len(sender_visible_thread_agents) == 1 and sender_visible_thread_agents[0] == agent_matrix_id:
            return AgentResponseDecision(True, sender_visible_thread_agents=tuple(sender_visible_thread_agents))
        reason: _AgentResponseSkipReason = (
            "multiple_agents_in_thread" if len(sender_visible_thread_agents) > 1 else "different_agent_in_thread"
        )
        return AgentResponseDecision(
            False,
            reason,
            tuple(sender_visible_thread_agents),
        )

    # No agents in thread yet: respond if we're the only visible responder.
    should_respond = len(available_responders) == 1 and available_responders[0] == agent_matrix_id
    return AgentResponseDecision(
        should_respond,
        None if should_respond else "not_single_responder",
    )


def decide_agent_response(
    agent_name: str,
    am_i_mentioned: bool,
    is_thread: bool,
    room: nio.MatrixRoom,
    thread_history: Sequence[ResolvedVisibleMessage],
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    mentioned_agents: list[MatrixID] | None = None,
    has_non_agent_mentions: bool = False,
    *,
    sender_id: str,
    available_responders_in_room: list[MatrixID] | None = None,
    agents_in_thread: Sequence[MatrixID] | None = None,
    require_resolved_membership: bool = False,
    command_event_ids: frozenset[str] = frozenset(),
) -> AgentResponseDecision:
    """Decide if an agent should respond to a message individually.

    Team formation is handled elsewhere - this just determines individual responses.

    Args:
        agent_name: Name of the agent checking if it should respond
        am_i_mentioned: Whether this specific agent is mentioned
        is_thread: Whether the message is in a thread
        room: The Matrix room object
        thread_history: History of messages in the thread
        config: Application configuration
        runtime_paths: Explicit runtime context for permissions and mention resolution
        membership_index: Shared authoritative grant-room membership index
        mentioned_agents: List of all agent MatrixIDs mentioned in the message
        has_non_agent_mentions: True when the message explicitly tags a joined non-agent user
        sender_id: Sender Matrix ID used for per-agent reply permissions
        available_responders_in_room: Optional precomputed sender-visible responders for the room
        agents_in_thread: Optional precomputed agents that have participated in the thread
        require_resolved_membership: Retain durable work when this responder has an unresolved grant
        command_event_ids: Commands already claimed in this room, including removed plugin commands

    """
    if not authorization.is_sender_allowed_for_agent_reply_in_room(
        sender_id,
        agent_name,
        config,
        room.room_id,
        runtime_paths,
        membership_index,
        require_resolved_membership=require_resolved_membership,
    ):
        return AgentResponseDecision(False, "sender_not_allowed")

    available_responders = available_responders_in_room
    if available_responders is None:
        available_responders = authorization.responder_candidate_entities_from_cached_room(
            room,
            sender_id,
            config,
            runtime_paths,
            membership_index,
        )
    agent_matrix_id = entity_identity_registry(config, runtime_paths).current_id(agent_name)
    available_responder_ids = {responder.full_id for responder in available_responders}
    if agent_matrix_id.full_id not in available_responder_ids:
        return AgentResponseDecision(False, "agent_not_available")

    # Always respond if mentioned
    if am_i_mentioned:
        return AgentResponseDecision(True)

    # Never respond if another joined entity or participant is explicitly mentioned.
    if _split_room_mentioned_agents(mentioned_agents or (), room)[0] or has_non_agent_mentions:
        return AgentResponseDecision(False, "other_explicit_mention")

    # Non-thread messages: auto-respond if we're the only visible responder in the room.
    if not is_thread:
        should_respond = len(available_responders) == 1 and available_responders[0] == agent_matrix_id
        return AgentResponseDecision(
            should_respond,
            None if should_respond else "not_single_responder",
        )

    return _decide_thread_agent_response(
        agent_matrix_id=agent_matrix_id,
        sender_id=sender_id,
        thread_history=thread_history,
        config=config,
        runtime_paths=runtime_paths,
        membership_index=membership_index,
        available_responders=available_responders,
        agents_in_thread=agents_in_thread,
        room_id=room.room_id,
        command_event_ids=command_event_ids,
    )
