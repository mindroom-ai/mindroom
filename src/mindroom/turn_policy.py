"""Pure turn policy for inbound turns."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from mindroom.authorization import (
    ReplyMembershipPendingError,
    classify_responder_candidates_from_cached_room,
    configured_responder_entities_for_room,
    is_sender_allowed_for_agent_reply_in_room,
    is_sender_allowed_for_responder,
)
from mindroom.commands.desktop_commands import desktop_room_agent
from mindroom.commands.parsing import CommandType
from mindroom.config.judgment_resolution import participation as agent_participation
from mindroom.constants import ROUTER_AGENT_NAME, RuntimePaths
from mindroom.contacts.turns import contact_room, unmentioned_message_answerer
from mindroom.dispatch_source import ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND, ScheduledHistoryBudget
from mindroom.entity_resolution import entity_identity_registry
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.models import ResponseRole
from mindroom.event_journal.room_claims import COMMAND_CLAIM_PURPOSE
from mindroom.managed_room_notice import managed_room_notice, responder_display_names
from mindroom.matrix.room_membership import cached_joined_member_ids, room_membership_is_complete
from mindroom.matrix.rooms import is_dm_room
from mindroom.mid_turn import MidTurnMode
from mindroom.responder_availability import filter_materializable_responders
from mindroom.room_settings import REPLY_MODE, SettingRead, event_read_failed, refresh_room_setting
from mindroom.runtime_protocols import SupportsClientConfigOrchestrator  # noqa: TC001
from mindroom.steward_duties import room_state_response_as_steward
from mindroom.teams.formation import (
    TeamIntent,
    TeamMemberStatus,
    TeamOutcome,
    TeamResolution,
    decide_team_formation,
    resolve_configured_team,
    resolve_live_shared_agent_names,
)
from mindroom.teams.spec import TeamMode
from mindroom.thread_utils import (
    AgentResponseDecision,
    RoomMentionAnalysis,
    analyze_message_mentions,
    decide_agent_response,
    explicit_team_request_members,
    get_agents_in_thread,
    has_multiple_non_agent_users_in_thread,
    thread_requires_explicit_agent_targeting,
)
from mindroom.timing import timed
from mindroom.turn_record import SourceDisposition

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import nio
    import structlog

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.authorization import ResponderCandidatePermissions
    from mindroom.commands.parsing import Command
    from mindroom.config.agent import RoomReplyMode
    from mindroom.config.participation import ParticipationConfig
    from mindroom.conversation_resolver import MessageContext
    from mindroom.hooks.context import MessageEnvelope
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.matrix.identity import MatrixID
    from mindroom.message_target import MessageTarget

__all__ = ["DispatchPlan", "PreparedDispatch", "ResponseAction", "TurnPolicy", "TurnPolicyDeps"]

# Ends the saved owner of a command that addressed MindRoom itself, which `router.access` gates on every replay.
_UNTARGETED = " untargeted"


def _separate_direct_answer(
    facts: RoomMentionAnalysis | MessageContext,
    team_members: list[MatrixID] | None,
) -> bool:
    return facts.am_i_mentioned and team_members is None and len(set(facts.mentioned_agents)) > 1


@dataclass(frozen=True)
class ResponseAction:
    """Result of the shared team-formation and should-respond decision."""

    kind: Literal["skip", "team", "individual", "reject"]
    form_team: TeamResolution | None = None
    rejection_message: str | None = None
    participation: ParticipationConfig | None = None
    independent_response: bool = False


@dataclass(frozen=True)
class PreparedDispatch:
    """Common dispatch context reused across text and media ingress handlers."""

    requester_user_id: str
    context: MessageContext
    target: MessageTarget
    correlation_id: str
    envelope: MessageEnvelope
    current_prompt_is_structured: bool = False
    # Whether this turn's message cut the running response short: its requester's Steer or the judge's "cannot wait".
    stopped_reply: bool = False
    mid_turn_mode: MidTurnMode = MidTurnMode.AUTO
    routed_team: bool = False
    # The wire thread, which journal admission uses even when the bot resolves a different delivery target.
    source_thread_id: str | None = None
    scheduled_history_budget: ScheduledHistoryBudget | None = None
    scheduled_model: str | None = None
    source_disposition: SourceDisposition | None = None

    def __post_init__(self) -> None:
        """Require the prepared envelope and dispatch target to describe the same delivery."""
        if self.envelope.target != self.target:
            msg = "Prepared dispatch envelope target must match the resolved dispatch target"
            raise ValueError(msg)


@dataclass(frozen=True)
class DispatchPlan:
    """Pure policy output for one normalized inbound turn."""

    kind: Literal["ignore", "route", "respond"]
    response_action: ResponseAction | None = None


@dataclass(frozen=True)
class TurnPolicyDeps:
    """Explicit collaborators needed by pure turn policy decisions."""

    runtime: SupportsClientConfigOrchestrator
    logger: structlog.stdlib.BoundLogger
    runtime_paths: RuntimePaths
    agent_name: str
    matrix_id: MatrixID
    agent_reply_memberships: AgentReplyMembershipIndex


@dataclass(frozen=True)
class _ResponderAvailability:
    """Point-in-time responder availability threaded through one decision flow."""

    materializable_agent_names: set[str]
    live_entity_names: frozenset[str]


@dataclass(frozen=True)
class TurnPolicy:
    """Own pure decision logic for one prepared inbound turn."""

    deps: TurnPolicyDeps

    def _client(self) -> nio.AsyncClient:
        client = self.deps.runtime.client
        if client is None:
            msg = "Matrix client is not ready for turn execution"
            raise RuntimeError(msg)
        return client

    def can_reply_to_sender_in_room(
        self,
        sender_id: str,
        room_id: str,
        *,
        observed_room: nio.MatrixRoom | None = None,
    ) -> bool:
        """Decide durable turn access, retrying unresolved membership before settlement.

        ``observed_room`` is this bot's own view of the room; it only lets a denial wait for the room observer to apply a join.
        The owner account answers nobody, so `router.access` alone decides whose messages it works on.
        """
        if self.deps.agent_name == ROUTER_AGENT_NAME:
            return self._routing_admits(sender_id, room_id, observed_room=observed_room)
        return is_sender_allowed_for_agent_reply_in_room(
            sender_id,
            self.deps.agent_name,
            self.deps.runtime.config,
            room_id,
            self.deps.runtime_paths,
            self.deps.agent_reply_memberships,
            require_resolved_membership=True,
            observed_room=observed_room,
        )

    @staticmethod
    def _is_unmentioned(context: MessageContext) -> bool:
        return not (context.am_i_mentioned or context.mentioned_agents or context.has_non_agent_mentions)

    def _unaddressed_stop(self, dispatch: PreparedDispatch) -> bool:
        """A stop can fill a gap in reply policy, never override an explicitly addressed turn."""
        context, disposition = dispatch.context, dispatch.source_disposition
        addressed = not self._is_unmentioned(context) or bool(context.unjoined_mentioned_agents)
        return dispatch.stopped_reply and not addressed and (disposition is None or disposition.fixed_reply is None)

    def _is_multi_human_thread(
        self,
        context: MessageContext,
        requester_user_id: str,
        *,
        room_id: str,
    ) -> bool:
        """Recognize proven multi-human context, independently of this agent's settings."""
        return (
            context.is_thread
            and not context.planning_thread_history_unavailable
            and has_multiple_non_agent_users_in_thread(
                context.planning_thread_history,
                self.deps.runtime.config,
                self.deps.runtime_paths,
                current_sender_id=requester_user_id,
                room_id=room_id,
                command_event_ids=context.command_event_ids,
            )
        )

    def _is_participating_thread_agent(self, context: MessageContext, *, room_id: str) -> bool:
        """Only individual agents that have already replied in ``room_id`` may judge continuation."""
        return self.deps.agent_name in self.deps.runtime.config.agents and self.deps.matrix_id in get_agents_in_thread(
            context.planning_thread_history,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            room_id=room_id,
        )

    def _classify_candidates(
        self,
        room: nio.MatrixRoom,
        requester_id: str,
        *,
        observe_only: bool = False,
    ) -> ResponderCandidatePermissions:
        """Classify the room's responder candidates for one requester from its cached membership."""
        return classify_responder_candidates_from_cached_room(
            room,
            requester_id,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            self.deps.agent_reply_memberships,
            observe_only=observe_only,
        )

    def may_use_adaptive_participation_before_history(
        self,
        *,
        context: MessageContext,
        room: nio.MatrixRoom,
        requester_user_id: str,
    ) -> ParticipationConfig | None:
        """Check mention intent and responder eligibility without reading conversation history."""
        participation = agent_participation(self.deps.runtime.config, self.deps.agent_name)
        if (
            participation is None
            or not self._is_unmentioned(context)
            or self._explicit_team_mentions(context, requester_user_id, room_id=room.room_id) is not None
        ):
            return None
        candidates = self._classify_candidates(room, requester_user_id)
        available = self._filter_materializable_responders(candidates.allowed, self._responder_availability())
        return participation if self.deps.matrix_id in available else None

    def adaptive_participation(
        self,
        *,
        context: MessageContext,
        room: nio.MatrixRoom,
        requester_user_id: str,
    ) -> ParticipationConfig | None:
        """Select an authorized existing agent for a proven multi-human thread."""
        participation = self.may_use_adaptive_participation_before_history(
            context=context,
            room=room,
            requester_user_id=requester_user_id,
        )
        if (
            participation is None
            or not self._is_multi_human_thread(context, requester_user_id, room_id=room.room_id)
            or not self._is_participating_thread_agent(context, room_id=room.room_id)
        ):
            return None
        return participation

    def _responder_availability(self) -> _ResponderAvailability:
        """Snapshot in-memory responder liveness for one decision flow.

        Each decision flow takes a fresh snapshot on entry and passes it down
        instead of recomputing; snapshots are deliberately not cached on this
        long-lived policy object because liveness changes between turns.
        """
        config = self.deps.runtime.config
        orchestrator = self.deps.runtime.orchestrator
        materializable_agent_names = resolve_live_shared_agent_names(orchestrator, config=config)
        if self.deps.agent_name in config.agents:
            materializable_agent_names.add(self.deps.agent_name)
        return _ResponderAvailability(
            materializable_agent_names=materializable_agent_names,
            live_entity_names=orchestrator.running_entity_names(),
        )

    def _filter_materializable_responders(
        self,
        responder_ids: list[MatrixID],
        availability: _ResponderAvailability,
    ) -> list[MatrixID]:
        """Keep only the responder candidates that can answer now."""
        return filter_materializable_responders(
            responder_ids,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            materializable_agent_names=availability.materializable_agent_names,
            live_entity_names=availability.live_entity_names,
        )

    async def responder_candidates_for_room(
        self,
        room: nio.MatrixRoom,
        requester_user_id: str,
    ) -> list[MatrixID]:
        """Return candidates from the boundary-prepared room membership snapshot."""
        availability = self._responder_availability()
        candidates = self._classify_candidates(room, requester_user_id)
        if self._filter_materializable_responders(candidates.pending, availability):
            raise ReplyMembershipPendingError
        return self._filter_materializable_responders(candidates.allowed, availability)

    def resolve_routed_team(self, members: list[MatrixID], responder_pool: list[MatrixID]) -> TeamResolution:
        """Resolve a steward-selected team of shared agents; inferred membership is not an explicit mention."""
        resolution = decide_team_formation(
            members,
            self.deps.runtime_paths,
            self.deps.runtime.config,
            is_dm_room=False,
            is_thread=True,
            available_responders_in_room=responder_pool,
            materializable_agent_names=self._responder_availability().materializable_agent_names,
            allow_direct_private_agents=False,
        )
        return replace(resolution, mode=TeamMode.COLLABORATE) if resolution.outcome is TeamOutcome.TEAM else resolution

    def response_owner_for_team_resolution(
        self,
        form_team: TeamResolution,
        responder_pool: list[MatrixID],
    ) -> MatrixID | None:
        """Return the single live bot that should surface this resolution."""
        if form_team.outcome is TeamOutcome.NONE:
            return None

        if self._requires_shared_owner_for_explicit_private_resolution(form_team):
            return self._shared_owner_for_explicit_private_resolution(form_team, responder_pool)

        response_owner = self._select_response_owner(
            self._eligible_responder_owners(form_team, responder_pool),
        )
        if response_owner is not None:
            return response_owner

        if form_team.intent is TeamIntent.EXPLICIT_MEMBERS and form_team.outcome is TeamOutcome.REJECT:
            # A reject can be visible even when no requested member is eligible;
            # explicit configured-team rejects rely on this when the team bot is
            # the only live responder.
            return self._select_response_owner(responder_pool)

        return None

    @staticmethod
    def _select_response_owner(response_owners: list[MatrixID]) -> MatrixID | None:
        """Return the stable visible owner from one candidate set."""
        return min(response_owners, key=lambda value: value.full_id, default=None)

    @staticmethod
    def _eligible_responder_owners(
        form_team: TeamResolution,
        responder_pool: list[MatrixID],
    ) -> list[MatrixID]:
        """Return eligible team members that are present in the live responder pool."""
        responder_pool_ids = {responder.full_id for responder in responder_pool}
        return [member for member in form_team.eligible_members if member.full_id in responder_pool_ids]

    def _shared_owner_for_explicit_private_resolution(
        self,
        form_team: TeamResolution,
        responder_pool: list[MatrixID],
    ) -> MatrixID | None:
        """Return a live shared-agent owner for a private explicit team or reject."""
        shared_agent_responders = self._live_shared_agent_responders(responder_pool)
        shared_eligible_owners = self._eligible_responder_owners(form_team, shared_agent_responders)
        return self._select_response_owner(shared_eligible_owners or shared_agent_responders)

    def _requires_shared_owner_for_explicit_private_resolution(self, form_team: TeamResolution) -> bool:
        """Return whether a private ad hoc team resolution needs a shared visible owner."""
        if form_team.intent is not TeamIntent.EXPLICIT_MEMBERS:
            return False
        if form_team.outcome not in {TeamOutcome.TEAM, TeamOutcome.REJECT}:
            return False

        registry = entity_identity_registry(self.deps.runtime.config, self.deps.runtime_paths)
        members = [*form_team.requested_members, *form_team.eligible_members]
        for member in members:
            entity_name = registry.current_entity_name_for_user_id(member.full_id, include_router=False)
            if entity_name is None:
                continue
            agent_config = self.deps.runtime.config.agents.get(entity_name)
            if agent_config is not None and agent_config.private is not None:
                return True
        return False

    def _live_shared_agent_responders(self, responder_pool: list[MatrixID]) -> list[MatrixID]:
        """Return fallback responders that can execute ad hoc team runs as agents."""
        registry = entity_identity_registry(self.deps.runtime.config, self.deps.runtime_paths)
        shared_responders: list[MatrixID] = []
        for responder in responder_pool:
            entity_name = registry.current_entity_name_for_user_id(responder.full_id)
            if entity_name is None:
                continue
            agent_config = self.deps.runtime.config.agents.get(entity_name)
            if agent_config is not None and agent_config.private is None:
                shared_responders.append(responder)
        return shared_responders

    def _team_response_action(
        self,
        form_team: TeamResolution,
        responder_pool: list[MatrixID],
        pending_responders: list[MatrixID],
    ) -> ResponseAction | None:
        """Resolve one team outcome only when its execution and visible owner are proven."""
        if form_team.outcome is TeamOutcome.NONE:
            return None
        pending_ids = {responder.full_id for responder in pending_responders}
        if form_team.outcome is not TeamOutcome.REJECT and any(
            member.full_id in pending_ids for member in form_team.eligible_members
        ):
            raise ReplyMembershipPendingError
        response_owner = self.response_owner_for_team_resolution(form_team, responder_pool)
        if pending_ids:
            resolved_pool = [responder for responder in responder_pool if responder.full_id not in pending_ids]
            resolved_owner = self.response_owner_for_team_resolution(form_team, resolved_pool)
            # A proven rejection may proceed only if every remaining membership
            # outcome chooses the same authorized visible owner.
            if response_owner != resolved_owner:
                raise ReplyMembershipPendingError
        if response_owner is None:
            return ResponseAction(kind="skip")
        if self.deps.matrix_id != response_owner:
            return ResponseAction(kind="skip")
        if form_team.outcome is TeamOutcome.TEAM:
            return ResponseAction(kind="team", form_team=form_team)
        if form_team.outcome is TeamOutcome.INDIVIDUAL:
            return ResponseAction(kind="individual")
        assert form_team.reason is not None
        return ResponseAction(
            kind="reject",
            form_team=form_team,
            rejection_message=form_team.reason,
        )

    def _configured_team_response_action(
        self,
        availability: _ResponderAvailability,
    ) -> ResponseAction | None:
        """Return the configured-team response action for this bot when it represents a team."""
        team_config = self.deps.runtime.config.teams.get(self.deps.agent_name)
        if team_config is None:
            return None
        configured_mode = TeamMode(team_config.mode)
        registry = entity_identity_registry(self.deps.runtime.config, self.deps.runtime_paths)
        team_agents = [registry.current_id(agent_name) for agent_name in team_config.agents]
        team_resolution = resolve_configured_team(
            self.deps.agent_name,
            team_agents,
            configured_mode,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            materializable_agent_names=availability.materializable_agent_names,
        )
        if team_resolution.outcome is TeamOutcome.TEAM:
            return ResponseAction(kind="team", form_team=team_resolution)
        if team_resolution.outcome is TeamOutcome.REJECT and team_resolution.reason is not None:
            return ResponseAction(
                kind="reject",
                form_team=team_resolution,
                rejection_message=team_resolution.reason,
            )
        return None

    def effective_response_action(self, action: ResponseAction) -> ResponseAction:
        """Apply configured-team execution behavior before running one response action."""
        if action.kind != "individual":
            return action
        configured_team_action = self._configured_team_response_action(self._responder_availability())
        return (
            replace(configured_team_action, independent_response=action.independent_response)
            if configured_team_action is not None
            else action
        )

    def _explicit_configured_team_rejection_action(
        self,
        sender_visible_responders: list[MatrixID],
        availability: _ResponderAvailability,
    ) -> ResponseAction | None:
        """Return the independent rejection a named, sender-visible configured team owes."""
        if self.deps.agent_name not in self.deps.runtime.config.teams:
            return None
        if self.deps.agent_name not in availability.live_entity_names:
            return None

        registry = entity_identity_registry(self.deps.runtime.config, self.deps.runtime_paths)
        team_matrix_id = registry.current_id(self.deps.agent_name)
        sender_visible_ids = {responder.full_id for responder in sender_visible_responders}
        if team_matrix_id.full_id not in sender_visible_ids:
            return None

        configured_team_action = self._configured_team_response_action(availability)
        if configured_team_action is None or configured_team_action.kind != "reject":
            return None
        return replace(configured_team_action, independent_response=True)

    def _explicit_team_mentions(
        self,
        facts: RoomMentionAnalysis | MessageContext,
        requester_id: str,
        *,
        room_id: str,
    ) -> list[MatrixID] | None:
        """Only a single source with two visible agent tags can ask for a team."""
        config, paths = self.deps.runtime.config, self.deps.runtime_paths
        groups = (facts.raw_mentioned_agents,) if isinstance(facts, RoomMentionAnalysis) else facts.mention_groups
        live = set(facts.mentioned_agents)
        for group in groups:
            if members := explicit_team_request_members(
                group,
                live,
                requester_id,
                config,
                paths,
                self.deps.agent_reply_memberships,
                room_id=room_id,
                answering_agent=self.deps.matrix_id,
            ):
                return members
        return None

    async def _decide_team_for_sender(
        self,
        dispatch: PreparedDispatch,
        room: nio.MatrixRoom,
        *,
        tagged_agents: list[MatrixID],
        availability: _ResponderAvailability,
        available_responders_in_room: list[MatrixID],
    ) -> TeamResolution:
        """Decide team formation using sender-visible candidates without losing explicit intent."""
        context = dispatch.context
        # Untagged threads are routed by the steward; only current mentions can form a team here.
        if context.is_thread and not tagged_agents:
            return TeamResolution.none()
        # Each agent answers its contact room as its owner's contact turn; a team turn would show an unrestricted reply.
        if (
            contact_room(self.deps.runtime.config, self.deps.runtime_paths, room.room_id, self.deps.agent_name)
            is not None
        ):
            return TeamResolution.none()
        # Only a DM auto team depends on DM status, and it needs an unthreaded message
        # with several responders, so skip the homeserver lookup otherwise.
        # An unknown status forms no DM auto team for this message.
        is_dm = (
            not context.is_thread
            and not tagged_agents
            and not context.has_non_agent_mentions
            and len(available_responders_in_room) > 1
            and await is_dm_room(self._client(), room.room_id) is True
        )
        return decide_team_formation(
            tagged_agents,
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
            is_dm_room=is_dm,
            is_thread=context.is_thread,
            available_responders_in_room=available_responders_in_room,
            materializable_agent_names=availability.materializable_agent_names,
            allow_direct_private_agents=not dispatch.routed_team,
        )

    async def has_command_claim(self, room_id: str, event_id: str) -> bool:
        """An existing room-wide claim identifies a command even if its spelling no longer parses."""
        journal = self.deps.runtime.orchestrator.event_journal_store()
        return await journal.room_event_owner(room_id, event_id, COMMAND_CLAIM_PURPOSE) is not None

    async def aims_command_at_me(
        self,
        room: nio.MatrixRoom,
        requester_user_id: str,
        command: Command,
        mentioned_agents: Sequence[MatrixID],
        thread_history: Sequence[ResolvedVisibleMessage] = (),
        *,
        source_event_id: str,
        names_me: bool = False,
    ) -> bool:
        """Return whether this bot is the saved owner of one command, the bot it is aimed at.

        A model selection that names this account, and `/desktop` for a Desktop agent alone with the requester, are its own.
        A command that mentions agents or teams is for the lowest Matrix ID among them, and one in a thread with a
        single agent the requester may address is for that agent.
        Any other command addresses MindRoom itself: the joined candidate with the lowest Matrix ID runs it, whatever
        the reply mode and the thread, where `router.access` admits the requester.
        Bots can differ on this while a join or a thread reaches them, so the first to decide saves the owner and
        every bot follows the saved one, on each replay too.
        A bot that finds no owner itself still runs a command saved as aimed at it.
        One saved as addressing MindRoom itself stays gated by `router.access`, whatever names an agent on a replay.
        """
        config = self.deps.runtime.config
        me = self.deps.matrix_id
        if command.type is CommandType.DESKTOP:
            desktop_agent = desktop_room_agent(
                config,
                self.deps.runtime_paths,
                room,
                requester_user_id,
                args_text=command.args.get("args_text", ""),
            )
            if desktop_agent is not None:
                # A saved claim cannot override Desktop's current room-derived target.
                if desktop_agent != self.deps.agent_name or (mentioned_agents and set(mentioned_agents) != {me}):
                    return False
                names_me = True
        joined = cached_joined_member_ids(room)
        # Device-named selections and matching Desktop commands do not wait for other responders' grants.
        candidates = [
            candidate
            for candidate in ([] if names_me else await self.responder_candidates_for_room(room, requester_user_id))
            if candidate.full_id in joined
        ]
        is_untargeted = False
        if names_me:
            aimed_at = [me]
        elif mentioned_agents:
            aimed_at = [candidate for candidate in candidates if candidate in mentioned_agents]
        else:
            in_thread = get_agents_in_thread(thread_history, config, self.deps.runtime_paths, room_id=room.room_id)
            aimed_at = [candidate for candidate in candidates if candidate in in_thread]
            is_untargeted = len(aimed_at) != 1
            if is_untargeted:
                aimed_at = (
                    candidates if self._routing_admits(requester_user_id, room.room_id, observed_room=room) else []
                )
        owner = self._select_response_owner(aimed_at)
        journal = self.deps.runtime.orchestrator.event_journal_store()
        if owner is None:
            saved = await journal.room_event_owner(room.room_id, source_event_id, COMMAND_CLAIM_PURPOSE) or ""
        else:
            claim = owner.full_id + (_UNTARGETED if is_untargeted else "")
            saved = await journal.claim_room_event(room.room_id, source_event_id, COMMAND_CLAIM_PURPOSE, claim)
        if saved.removesuffix(_UNTARGETED) != me.full_id or me not in (owner, *candidates):
            return False
        return not saved.endswith(_UNTARGETED) or self._routing_admits(
            requester_user_id,
            room.room_id,
            observed_room=room,
        )

    def is_room_steward(self, room_id: str) -> bool:
        """Return whether this bot is the room's steward, the one bot that routes there."""
        steward = self.deps.runtime.orchestrator.room_steward(room_id)
        return steward is not None and steward.agent_name == self.deps.agent_name

    def routes_for_sender_in_room(
        self,
        sender_id: str,
        room_id: str,
        *,
        observed_room: nio.MatrixRoom | None = None,
    ) -> bool:
        """Return whether this bot routes this sender's messages here, which takes no permission to reply to them.

        The room's steward routes for everyone `router.access` admits, and each responder applies its own access.
        """
        return self.is_room_steward(room_id) and self._routing_admits(sender_id, room_id, observed_room=observed_room)

    def _routing_admits(
        self,
        requester_user_id: str,
        room_id: str,
        *,
        observed_room: nio.MatrixRoom | None = None,
    ) -> bool:
        """Return whether this requester's message may be routed: `router.access`, when set, restricts routing.

        Unset, it restricts nothing: only a responder whose own access admits the requester is a candidate.
        """
        return self.deps.runtime.config.router.access is None or is_sender_allowed_for_agent_reply_in_room(
            requester_user_id,
            ROUTER_AGENT_NAME,
            self.deps.runtime.config,
            room_id,
            self.deps.runtime_paths,
            self.deps.agent_reply_memberships,
            require_resolved_membership=True,
            observed_room=observed_room,
        )

    async def _plan_routing(
        self,
        room: nio.MatrixRoom,
        dispatch: PreparedDispatch,
        *,
        has_explicit_team_request: bool,
    ) -> DispatchPlan:
        """Plan a turn this entity does not answer by its own rules: the room's steward routes one that names nobody.

        The steward is the owner account, which answers no message, or a candidate whose own rules skipped the turn.
        """
        ignore = DispatchPlan(kind="ignore")
        context = dispatch.context
        requester_user_id = dispatch.requester_user_id
        if (
            not self.is_room_steward(room.room_id)
            or context.mentioned_agents
            or context.has_non_agent_mentions
            or has_explicit_team_request
        ):
            return ignore
        if context.planning_thread_history_unavailable:
            self.deps.logger.info("Skipping routing: thread policy history unavailable")
            return ignore
        if not self._routing_admits(requester_user_id, room.room_id, observed_room=room):
            return ignore
        available_responders = await self.responder_candidates_for_room(room, requester_user_id)
        if context.is_thread and thread_requires_explicit_agent_targeting(
            context.planning_thread_history,
            sender_id=requester_user_id,
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
            membership_index=self.deps.agent_reply_memberships,
            available_responders_in_room=available_responders,
            room_id=room.room_id,
            command_event_ids=context.command_event_ids,
        ):
            self.deps.logger.info("Skipping routing: thread already requires explicit responder targeting")
            return ignore
        if len(available_responders) == 1:
            self.deps.logger.info("Skipping routing: only one responder candidate")
            return ignore
        return (
            ignore
            if await self._is_interactive_text_answer(dispatch, available_responders)
            else DispatchPlan(kind="route")
        )

    async def _is_interactive_text_answer(
        self,
        dispatch: PreparedDispatch,
        available_responders: Sequence[MatrixID],
    ) -> bool:
        """Leave a numeric answer to an eligible prompt owner, or to whoever already claimed it."""
        envelope = dispatch.envelope
        selection_key = envelope.body.strip()
        if not envelope.origin.may_answer_interactive_prompt or len(selection_key) != 1 or not selection_key.isdigit():
            return False
        registry = entity_identity_registry(self.deps.runtime.config, self.deps.runtime_paths)
        journal = self.deps.runtime.orchestrator.event_journal_store()
        return await journal.has_open_interactive_text_prompt(
            room_id=dispatch.target.room_id,
            thread_id=dispatch.source_thread_id,
            selection_key=selection_key,
            source_event_id=envelope.source_event_id,
            eligible_principal_ids=tuple(
                journal_principal_id(registry.entity_name_or_username(responder), responder.full_id)
                for responder in available_responders
            ),
        )

    @timed("dispatch_action_resolution")
    async def plan_turn(
        self,
        room: nio.MatrixRoom,
        dispatch: PreparedDispatch,
        *,
        has_active_response_for_target: Callable[[MessageTarget], bool],
    ) -> DispatchPlan:
        """Return the explicit policy plan for one prepared inbound turn.

        A bot answers by its own rules first; a turn they leave unanswered is routed by the room's steward alone.
        """
        if dispatch.source_disposition is SourceDisposition.GOAL_RESUME:
            return await self._plan_goal_resume(room, dispatch)
        is_router = self.deps.agent_name == ROUTER_AGENT_NAME
        if await self._reply_mode_awaits_mention(
            dispatch,
            has_active_response_for_target=has_active_response_for_target,
        ):
            requester = dispatch.requester_user_id
            if self._unaddressed_stop(dispatch) and self.can_reply_to_sender_in_room(requester, room.room_id):
                candidates = await self.responder_candidates_for_room(room, requester)
                if self.deps.matrix_id in candidates:
                    return DispatchPlan(kind="respond", response_action=ResponseAction(kind="individual"))
            if dispatch.context.planning_thread_history_unavailable:
                # As the routing skip does, say when an unread thread, not the message, decided it.
                self.deps.logger.info("Skipping response: reply mode needs a mention; thread history unavailable")
            else:
                self.deps.logger.debug("Skipping response: room reply mode requires a mention to start a conversation")
            return DispatchPlan(kind="ignore")
        explicit_members = self._explicit_team_mentions(
            dispatch.context,
            dispatch.requester_user_id,
            room_id=room.room_id,
        )
        # A steward that may not answer this requester only routes their message.
        if not is_router and self.can_reply_to_sender_in_room(dispatch.requester_user_id, room.room_id):
            action = await self._resolve_response_action(
                dispatch,
                room,
                explicit_members=explicit_members,
                has_active_response_for_target=has_active_response_for_target,
            )
            if action.kind != "skip":
                return DispatchPlan(kind="respond", response_action=action)
        return await self._plan_routing(room, dispatch, has_explicit_team_request=explicit_members is not None)

    async def _plan_goal_resume(self, room: nio.MatrixRoom, dispatch: PreparedDispatch) -> DispatchPlan:
        """Address resume to the saved owner, not the model router."""
        store = self.deps.runtime.orchestrator.event_journal_store()
        goal = await store.goals.get(room.room_id, dispatch.target.resolved_thread_id)
        requester = dispatch.requester_user_id
        is_router = self.deps.agent_name == ROUTER_AGENT_NAME
        addressed = (
            goal.owner_entity == self.deps.agent_name and self._listed_for_room(room)
            if goal
            else self.is_room_steward(room.room_id)
        )
        observed = room if is_router else None
        if not addressed or not self.can_reply_to_sender_in_room(requester, room.room_id, observed_room=observed):
            return DispatchPlan(kind="ignore")
        if not goal or goal.requester_id != requester:
            return DispatchPlan(
                kind="respond",
                response_action=ResponseAction(kind="reject", rejection_message="No goal you can resume here."),
            )
        if is_router:
            return DispatchPlan(kind="ignore")
        return DispatchPlan(kind="respond", response_action=ResponseAction(kind="individual"))

    async def _reply_mode_awaits_mention(
        self,
        dispatch: PreparedDispatch,
        *,
        has_active_response_for_target: Callable[[MessageTarget], bool],
    ) -> bool:
        """Return whether a `mentions` room leaves this person's message, which mentions no one, to nobody.

        In such a room a message that mentions no agent or team is answered only in a thread an agent or team already
        replied in or is still answering. Scheduled tasks, hooks, external triggers, and every other turn no person
        wrote follow the room's ordinary rules.
        """
        context = dispatch.context
        read, client = None, self.deps.runtime.client
        # A room whose read before this turn's event failed is not waited for again: the runtime's copy decides. It
        # does for a bot that left the room too, which would read the room as it left it.
        failed = event_read_failed(self.deps.runtime_paths, dispatch.target.room_id)
        if not failed and client is not None and dispatch.target.room_id in client.rooms:
            read = await refresh_room_setting(
                REPLY_MODE,
                client,
                self.deps.runtime_paths,
                dispatch.target.room_id,
                put_state=partial(room_state_response_as_steward, self.deps.runtime.orchestrator.room_steward),
            )
        if not self._reply_mode_requires_mention(
            dispatch.target.room_id,
            dispatch.envelope,
            mentions_an_agent=bool(context.mentioned_agents),
            read=read,
        ):
            return False
        # A thread whose history could not be read in full proves no reply, so it needs a mention too.
        # Exclude foreign cross-room fork prefix rows so a source-room reply does not bypass this room's mentions mode.
        if get_agents_in_thread(
            context.planning_thread_history,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            room_id=dispatch.target.room_id,
        ):
            return False
        return not self._should_queue_follow_up_in_active_response_thread(
            context=context,
            target=dispatch.target,
            source_envelope=dispatch.envelope,
            has_active_response_for_target=has_active_response_for_target,
        )

    def response_role_at_admission(
        self,
        room: nio.MatrixRoom,
        source: dict[str, object],
        requester_id: str,
        *,
        turn_replay_released: bool = False,
    ) -> ResponseRole | None:
        """Observe explicit schedule addressing without selecting an owner or limiting future dispatch."""
        analyze_mentions = partial(
            analyze_message_mentions,
            source,
            self.deps.matrix_id,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            room=room,
            trust_skip_mentions=True,
        )
        analysis = analyze_mentions()
        direct = analysis.direct_addressing()
        members = self._explicit_team_mentions(analysis, requester_id, room_id=room.room_id)
        if members is None and direct is False:
            # A refresh may drop the only recipient and let this copy answer.
            confirmed = (
                room_membership_is_complete(room) or analyze_mentions(confirmed_only=True).direct_addressing() is False
            )
            return ResponseRole.OBSERVER if confirmed else None
        if direct:
            # A proven shared request covers a parked team without probing its grant or liveness.
            if self.deps.agent_name in self.deps.runtime.config.teams and (turn_replay_released or members is None):
                candidates = self._classify_candidates(room, requester_id, observe_only=True)
                if self.deps.matrix_id in candidates.pending:
                    return None
                if turn_replay_released and self._explicit_configured_team_rejection_action(
                    candidates.allowed,
                    self._responder_availability(),
                ):
                    return ResponseRole.INDEPENDENT
            return ResponseRole.INDEPENDENT if _separate_direct_answer(analysis, members) else ResponseRole.CANDIDATE
        candidates = self._classify_candidates(room, requester_id, observe_only=True)
        if self.deps.matrix_id in candidates.allowed or (direct is None and self.is_room_steward(room.room_id)):
            return ResponseRole.CANDIDATE
        # A refresh can discover a missing ad-hoc responder without a membership change.
        undiscovered = (
            self.deps.agent_name != ROUTER_AGENT_NAME
            and not room_membership_is_complete(room)
            and self.deps.matrix_id.full_id not in cached_joined_member_ids(room)
            and configured_responder_entities_for_room(room, self.deps.runtime.config, self.deps.runtime_paths) is None
        )
        return None if undiscovered or self.deps.matrix_id in candidates.pending else ResponseRole.OBSERVER

    def not_for_this_agent(
        self,
        room: nio.MatrixRoom,
        source: dict[str, Any],
        target: MessageTarget,
        envelope: MessageEnvelope,
        *,
        steering: bool = False,
    ) -> bool:
        """Return whether this agent is sure not to answer this arriving message, before any thread is read.

        It is not this agent's when it mentions only other agents or people, or when a `mentions` room leaves it to
        nobody: it mentions no one and is outside any thread, so no agent took part in it and it is no follow-up.
        Ingress skips that room-mode check for a Steer from this reply's requester, but still checks authorization
        and whom the message addresses.
        """
        if not self.can_reply_to_sender_in_room(envelope.requester_id, target.room_id):
            return True
        analysis = analyze_message_mentions(
            source,
            self.deps.matrix_id,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            room=room,
            trust_skip_mentions=envelope.origin.sender_entity_name is not None,
        )
        if (
            not steering
            and not analysis.mentioned_agents
            and target.source_thread_id is None
            and self._reply_mode_requires_mention(target.room_id, envelope, mentions_an_agent=False)
        ):
            return True
        explicit_members = self._explicit_team_mentions(analysis, envelope.requester_id, room_id=room.room_id)
        if explicit_members is not None:
            return not self._surfaces_requested_team(room, envelope, explicit_members)
        return analysis.direct_addressing(steering=steering) is False

    def _surfaces_requested_team(
        self,
        room: nio.MatrixRoom,
        envelope: MessageEnvelope,
        mentioned_agents: list[MatrixID],
    ) -> bool:
        """Return whether this agent surfaces the team these mentioned agents ask for, picked as a turn picks it."""
        availability = self._responder_availability()
        candidates = self._classify_candidates(room, envelope.requester_id)
        sender_visible_responders = [*candidates.allowed, *candidates.pending]
        # Two or more tagged agents ask for the same team in any thread or room.
        form_team = decide_team_formation(
            mentioned_agents,
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
            is_dm_room=False,
            is_thread=False,
            available_responders_in_room=sender_visible_responders,
            materializable_agent_names=availability.materializable_agent_names,
        )
        responder_pool = self._filter_materializable_responders(sender_visible_responders, availability)
        return self.response_owner_for_team_resolution(form_team, responder_pool) == self.deps.matrix_id

    def _reply_mode_requires_mention(
        self,
        room_id: str,
        envelope: MessageEnvelope,
        *,
        mentions_an_agent: bool,
        read: SettingRead[RoomReplyMode] | None = None,
    ) -> bool:
        """Return whether this is a person's message that mentions no agent or team in a `mentions` room.

        ``read`` is the room's setting as a refresh just found it; without it, the runtime's copy decides.
        """
        if mentions_an_agent or not envelope.origin.may_answer_interactive_prompt:
            return False
        return self.deps.runtime.config.get_room_reply_mode(self.deps.runtime_paths, room_id, read) == "mentions"

    def _only_the_contact_answerer(
        self,
        dispatch: PreparedDispatch,
        candidates: ResponderCandidatePermissions,
    ) -> ResponderCandidatePermissions:
        """Narrow the candidates to the agent that answers an unmentioned message in this agent's contact room.

        That agent answers whatever access lets the writer use; mentions and every other room keep the candidates.
        """
        if not self._is_unmentioned(dispatch.context):
            return candidates
        answerer_id = unmentioned_message_answerer(
            self.deps.runtime.config,
            self.deps.runtime_paths,
            room_id=dispatch.target.room_id,
            agent_name=self.deps.agent_name,
            sender_id=dispatch.envelope.origin.transport_sender_id,
        )
        if answerer_id is None:
            return candidates
        return replace(
            candidates,
            allowed=[responder for responder in candidates.allowed if responder.full_id == answerer_id],
            pending=[responder for responder in candidates.pending if responder.full_id == answerer_id],
        )

    def _adaptive_response_action(
        self,
        dispatch: PreparedDispatch,
        available_responders: list[MatrixID],
        *,
        explicit_team: bool,
    ) -> ResponseAction | None:
        """Select participation for ambient turns, including coalesced active follow-ups."""
        if not dispatch.envelope.origin.may_answer_interactive_prompt:
            return None
        config = self.deps.runtime.config
        participation = agent_participation(config, self.deps.agent_name)
        fixed_reply = dispatch.source_disposition is not None and dispatch.source_disposition.fixed_reply is not None
        if (
            (participation is None and not fixed_reply)
            or explicit_team
            or not self._is_unmentioned(dispatch.context)
            or not self._is_multi_human_thread(
                dispatch.context,
                dispatch.requester_user_id,
                room_id=dispatch.target.room_id,
            )
        ):
            return None
        if fixed_reply:
            paths = self.deps.runtime_paths
            registry = entity_identity_registry(config, paths)
            participants = set(
                get_agents_in_thread(
                    dispatch.context.planning_thread_history,
                    config,
                    paths,
                    room_id=dispatch.target.room_id,
                ),
            )
            owner = self._select_response_owner(
                [
                    responder
                    for responder in available_responders
                    if responder in participants
                    and agent_participation(config, registry.entity_name_or_username(responder)) is not None
                ],
            )
            if owner is not None:
                # A fixed usage reply needs no judge, but only one reply may own a later edit.
                return ResponseAction(kind="individual" if owner == self.deps.matrix_id else "skip")
        if participation is None:
            return None
        if self.deps.matrix_id not in available_responders or (
            not self._unaddressed_stop(dispatch)
            and not self._is_participating_thread_agent(dispatch.context, room_id=dispatch.target.room_id)
        ):
            return ResponseAction(kind="skip")
        # The agent stopped its running response for this message, so it answers it and carries on.
        return ResponseAction(kind="individual", participation=None if dispatch.stopped_reply else participation)

    async def _resolve_response_action(  # noqa: PLR0911
        self,
        dispatch: PreparedDispatch,
        room: nio.MatrixRoom,
        *,
        explicit_members: list[MatrixID] | None,
        has_active_response_for_target: Callable[[MessageTarget], bool],
    ) -> ResponseAction:
        """Decide whether to respond as a team, individually, or not at all."""
        context = dispatch.context
        requester_user_id = dispatch.requester_user_id
        planning_thread_history = context.planning_thread_history
        availability = self._responder_availability()
        candidates = self._only_the_contact_answerer(dispatch, self._classify_candidates(room, requester_user_id))
        available_responders_in_room = self._filter_materializable_responders(candidates.allowed, availability)
        pending_responders_in_room = self._filter_materializable_responders(candidates.pending, availability)
        registry = entity_identity_registry(self.deps.runtime.config, self.deps.runtime_paths)
        agent_matrix_id = registry.current_id(self.deps.agent_name)
        agent_is_responder_candidate = agent_matrix_id in available_responders_in_room
        if not self._has_resolved_planning_candidates(
            context,
            candidates,
            available_responders_in_room,
            pending_responders_in_room,
        ):
            return ResponseAction(kind="skip")

        # Pending members remain possible for team intent and definitive rejection.
        # They never authorize execution; the team action validates that below.
        sender_visible_responders_in_room = [*candidates.allowed, *candidates.pending]
        team_action = (
            self._explicit_configured_team_rejection_action(candidates.allowed, availability)
            if context.am_i_mentioned
            else None
        )
        if context.planning_thread_history_unavailable and self._is_unmentioned(context) and explicit_members is None:
            should_continue_active_thread = agent_is_responder_candidate and (
                self._should_queue_follow_up_in_active_response_thread(
                    context=context,
                    target=dispatch.target,
                    source_envelope=dispatch.envelope,
                    has_active_response_for_target=has_active_response_for_target,
                )
                or self._unaddressed_stop(dispatch)
            )
            single_visible_self = (
                len(available_responders_in_room) == 1 and available_responders_in_room[0] == agent_matrix_id
            )
            if should_continue_active_thread or single_visible_self:
                return ResponseAction(kind="individual")
            self.deps.logger.info(
                "Skipping individual response: thread history unavailable, needs a mention",
                room_id=room.room_id,
                thread_id=context.thread_id,
            )
            return ResponseAction(kind="skip")
        if (
            participation_action := self._adaptive_response_action(
                dispatch,
                available_responders_in_room,
                explicit_team=explicit_members is not None,
            )
        ) is not None:
            return participation_action
        agents_in_thread = get_agents_in_thread(
            planning_thread_history,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            room_id=room.room_id,
        )
        if team_action is None:
            # Use sender-visible responders here so explicit team requests can distinguish
            # hidden members from visible-but-not-materializable members.
            form_team = await self._decide_team_for_sender(
                dispatch,
                room,
                tagged_agents=explicit_members if explicit_members is not None else context.mentioned_agents[:1],
                availability=availability,
                available_responders_in_room=sender_visible_responders_in_room,
            )
            team_action = self._explain_managed_room_team_rejection(
                self._team_response_action(
                    form_team,
                    [*available_responders_in_room, *pending_responders_in_room],
                    candidates.pending,
                ),
                room,
                requester_user_id,
                available_responders_in_room,
            )
        if team_action is not None:
            return team_action

        agent_response_decision = decide_agent_response(
            agent_name=self.deps.agent_name,
            am_i_mentioned=context.am_i_mentioned,
            is_thread=context.is_thread,
            room=room,
            thread_history=planning_thread_history,
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
            membership_index=self.deps.agent_reply_memberships,
            mentioned_agents=context.mentioned_agents,
            has_non_agent_mentions=context.has_non_agent_mentions,
            sender_id=requester_user_id,
            available_responders_in_room=available_responders_in_room,
            agents_in_thread=agents_in_thread,
            require_resolved_membership=True,
            command_event_ids=context.command_event_ids,
        )
        if not agent_response_decision.should_respond and agent_is_responder_candidate:
            reason = agent_response_decision.skip_reason
            active_follow_up = (
                reason != "multiple_agents_in_thread"
                and self._should_queue_follow_up_in_active_response_thread(
                    context=context,
                    target=dispatch.target,
                    source_envelope=dispatch.envelope,
                    has_active_response_for_target=has_active_response_for_target,
                )
            )
            if active_follow_up or (
                self._unaddressed_stop(dispatch)
                and (
                    reason == "multiple_non_agent_users_in_thread"
                    or (
                        reason in ("multiple_agents_in_thread", "not_single_responder")
                        and (
                            not self._routing_admits(requester_user_id, room.room_id, observed_room=room)
                            or await self._is_interactive_text_answer(dispatch, available_responders_in_room)
                        )
                    )
                )
            ):
                return ResponseAction(kind="individual")
            self._log_multi_agent_thread_skip(context, agent_response_decision)
        response = self._unlisted_room_mention_rejection(
            context,
            room,
            agent_response_decision,
            available_responders_in_room,
        ) or ResponseAction(kind="individual" if agent_response_decision.should_respond else "skip")
        return replace(response, independent_response=_separate_direct_answer(context, explicit_members))

    def _listed_for_room(self, room: nio.MatrixRoom) -> bool:
        configured = configured_responder_entities_for_room(room, self.deps.runtime.config, self.deps.runtime_paths)
        return configured is None or self.deps.matrix_id in configured

    def _unlisted_room_mention_rejection(
        self,
        context: MessageContext,
        room: nio.MatrixRoom,
        agent_response_decision: AgentResponseDecision,
        available_responders: list[MatrixID],
    ) -> ResponseAction | None:
        """Explain a direct mention that the configured room's responder boundary excludes."""
        if not context.am_i_mentioned or agent_response_decision.skip_reason != "agent_not_available":
            return None
        if self._listed_for_room(room):
            return None
        self.deps.logger.info("Rejecting mention: agent is not configured for this room", room_id=room.room_id)
        return ResponseAction(
            kind="reject",
            rejection_message=managed_room_notice(available=self._display_names(available_responders)),
        )

    def _explain_managed_room_team_rejection(
        self,
        team_action: ResponseAction | None,
        room: nio.MatrixRoom,
        requester_user_id: str,
        available_responders: list[MatrixID],
    ) -> ResponseAction | None:
        """Use the managed-room note when only that room's responder boundary rejected a team request."""
        if team_action is None or team_action.kind != "reject" or team_action.form_team is None:
            return team_action
        rejected = [
            member for member in team_action.form_team.member_statuses if member.status is not TeamMemberStatus.ELIGIBLE
        ]
        config = self.deps.runtime.config
        configured_responders = configured_responder_entities_for_room(room, config, self.deps.runtime_paths)
        if not rejected or configured_responders is None:
            return team_action
        configured_ids = {responder.full_id for responder in configured_responders}
        joined_ids = cached_joined_member_ids(room)
        if any(
            member.agent.full_id in configured_ids
            or member.agent.full_id not in joined_ids
            or not is_sender_allowed_for_responder(
                requester_user_id,
                member.name,
                room.room_id,
                config,
                self.deps.runtime_paths,
                self.deps.agent_reply_memberships,
            )
            for member in rejected
        ):
            return team_action
        return replace(
            team_action,
            rejection_message=managed_room_notice(
                available=self._display_names(available_responders),
                unavailable=[config.entity_display_name(member.name) for member in rejected],
            ),
        )

    def _display_names(self, responders: list[MatrixID]) -> list[str]:
        """Return the configured display names of responder Matrix IDs."""
        return responder_display_names(responders, self.deps.runtime.config, self.deps.runtime_paths)

    def _has_resolved_planning_candidates(
        self,
        context: MessageContext,
        candidates: ResponderCandidatePermissions,
        available_responders: list[MatrixID],
        pending_responders: list[MatrixID],
    ) -> bool:
        """Require relevant grants while preserving proven absence of this owner."""
        if not context.mentioned_agents and not context.has_non_agent_mentions:
            if self.deps.matrix_id not in available_responders and self.deps.matrix_id not in pending_responders:
                return False
            if pending_responders:
                raise ReplyMembershipPendingError
        elif len(context.mentioned_agents) == 1 and context.mentioned_agents[0] in candidates.pending:
            raise ReplyMembershipPendingError
        return True

    def _log_multi_agent_thread_skip(
        self,
        context: MessageContext,
        agent_response_decision: AgentResponseDecision,
    ) -> None:
        """Log the multi-agent thread branch selected by individual response policy."""
        if agent_response_decision.skip_reason != "multiple_agents_in_thread":
            return

        agents_in_thread = agent_response_decision.sender_visible_thread_agents
        if len(agents_in_thread) < 2:
            return

        self.deps.logger.info(
            "Skipping individual response: multiple agents have participated in thread",
            agent_name=self.deps.agent_name,
            thread_id=context.thread_id,
            agents_in_thread=[agent.full_id for agent in agents_in_thread],
        )

    def _should_queue_follow_up_in_active_response_thread(
        self,
        *,
        context: MessageContext,
        target: MessageTarget,
        source_envelope: MessageEnvelope,
        has_active_response_for_target: Callable[[MessageTarget], bool],
    ) -> bool:
        """Return whether one human follow-up should enter the queued-response path."""
        if not context.is_thread:
            return False
        if context.mentioned_agents or context.has_non_agent_mentions:
            return False
        if not source_envelope.origin.may_answer_interactive_prompt:
            return False
        policy_source_kind = source_envelope.dispatch_policy_source_kind or source_envelope.source_kind
        if policy_source_kind == ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND:
            return True
        return has_active_response_for_target(target)
