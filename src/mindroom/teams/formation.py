"""Forming a team from one Matrix turn: who was asked, who is eligible, and in which mode the team works.

Team formation is pure policy over mentions, the room's responders the sender may see, and configured
access; only the execution-time mode choice for an ad hoc team asks a model.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from mindroom.agent_loop.helper import complete_prompt
from mindroom.agent_policy import unsupported_team_agent_message
from mindroom.config.judgment_resolution import router_judgment
from mindroom.entity_resolution import entity_identity_registry
from mindroom.helper_usage import record_system_usage
from mindroom.judgment.evaluator import create_choice_evaluator
from mindroom.judgment.state import ChoiceQuestion, JudgmentMessage, fit_judgment_request
from mindroom.logging_config import get_logger
from mindroom.providers import registry as provider_registry
from mindroom.room_model_policy import (
    RoomModelPolicyViolation,
    active_lock_policy,
    redirect_model_for_policy,
    resolve_room_model_policy,
    room_model_policy_scope,
)
from mindroom.teams.spec import TeamMode

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.identity import MatrixID
    from mindroom.runtime_protocols import OrchestratorRuntime

logger = get_logger(__name__)


class _TeamModeDecision(BaseModel):
    """AI decision for team collaboration mode."""

    mode: Literal["coordinate", "collaborate"] = Field(
        description="coordinate for delegation and synthesis, collaborate for all working on same task",
    )
    reasoning: str = Field(description="Brief explanation of why this mode was chosen")


class TeamIntent(str, Enum):
    """How one team request was formed."""

    EXPLICIT_MEMBERS = "explicit_members"
    CONFIGURED_TEAM = "configured_team"
    DM_AUTO_TEAM = "dm_auto_team"


class TeamMemberStatus(str, Enum):
    """Eligibility of one requested team member."""

    ELIGIBLE = "eligible"
    HIDDEN_FROM_SENDER = "hidden_from_sender"
    UNSUPPORTED_FOR_TEAM = "unsupported_for_team"
    NOT_MATERIALIZABLE = "not_materializable"


class TeamOutcome(str, Enum):
    """Final resolution outcome for one team request."""

    TEAM = "team"
    INDIVIDUAL = "individual"
    NONE = "none"
    REJECT = "reject"


@dataclass(frozen=True)
class TeamResolutionMember:
    """Status of one requested team member."""

    agent: MatrixID
    name: str
    status: TeamMemberStatus
    private_targets: tuple[str, ...] | None = None


@dataclass(frozen=True)
class TeamResolution:
    """First-class team resolution result consumed across bot and API flows."""

    intent: TeamIntent | None
    requested_members: list[MatrixID]
    member_statuses: list[TeamResolutionMember]
    outcome: TeamOutcome
    reason: str | None = None
    mode: TeamMode | None = None

    @property
    def eligible_members(self) -> list[MatrixID]:
        """Return the Matrix IDs of the members whose status is eligible, in their requested order."""
        return [member.agent for member in self.member_statuses if member.status is TeamMemberStatus.ELIGIBLE]

    @property
    def eligible_member_names(self) -> tuple[str, ...]:
        """Return the entity names of ``eligible_members``, in their order, as member evaluation named them."""
        return tuple(member.name for member in self.member_statuses if member.status is TeamMemberStatus.ELIGIBLE)

    @classmethod
    def none(cls) -> TeamResolution:
        """Return the no-team outcome."""
        return cls(intent=None, requested_members=[], member_statuses=[], outcome=TeamOutcome.NONE)

    @classmethod
    def team(
        cls,
        *,
        intent: TeamIntent,
        requested_members: list[MatrixID],
        member_statuses: list[TeamResolutionMember],
        mode: TeamMode,
    ) -> TeamResolution:
        """Return the successful team outcome."""
        return cls(
            intent=intent,
            requested_members=requested_members,
            member_statuses=member_statuses,
            outcome=TeamOutcome.TEAM,
            mode=mode,
        )

    @classmethod
    def individual(
        cls,
        *,
        intent: TeamIntent,
        requested_members: list[MatrixID],
        member_statuses: list[TeamResolutionMember],
    ) -> TeamResolution:
        """Return the single-agent degraded outcome, whose one eligible member answers alone."""
        return cls(
            intent=intent,
            requested_members=requested_members,
            member_statuses=member_statuses,
            outcome=TeamOutcome.INDIVIDUAL,
        )


@dataclass(frozen=True)
class _SelectedTeamRequest:
    """Normalized team request selected from one message context."""

    intent: TeamIntent
    requested_members: list[MatrixID]


async def select_ad_hoc_team_mode(
    message: str,
    member_names: Sequence[str],
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    room_id: str | None = None,
    fallback_mode: TeamMode = TeamMode.COLLABORATE,
) -> TeamMode:
    """Refine an ad hoc team's mode at execution time, keeping the provisional mode if judgment fails."""
    scope = (
        room_model_policy_scope(resolve_room_model_policy(config, runtime_paths, room_id))
        if room_id is not None
        else nullcontext()
    )
    with scope:
        return await _select_ad_hoc_team_mode(message, member_names, config, runtime_paths, room_id, fallback_mode)


async def _select_ad_hoc_team_mode(
    message: str,
    member_names: Sequence[str],
    config: Config,
    runtime_paths: RuntimePaths,
    room_id: str | None,
    fallback_mode: TeamMode,
) -> TeamMode:
    policy = active_lock_policy()
    if policy is not None and policy.is_fail_closed:
        return fallback_mode
    if (settings := router_judgment(config)) is not None:
        question = ChoiceQuestion(
            id="team_mode",
            instructions="Choose how the listed agents should work together on the user's request.",
            options=(
                ("coordinate", "Delegate distinct tasks to the right specialists and synthesize their results."),
                ("collaborate", "Have all members work on the same task, bringing their perspectives together."),
            ),
        )
        request = fit_judgment_request(
            question,
            (),
            JudgmentMessage("user", message),
            instructions=f"Team members: {', '.join(member_names)}",
            max_context_messages=1,
        )
        evaluate = create_choice_evaluator(
            settings,
            config,
            runtime_paths,
            owner=f"{runtime_paths.storage_root}:team_mode",
            question_id=question.id,
            threshold=config.router.threshold,
        )
        if request is not None and evaluate is not None:
            result = await evaluate(request)
            if result.failure is None and result.decision is not None:
                return TeamMode(result.decision.option)
        return fallback_mode

    model_name = config.router.model
    if policy is not None and not policy.allows_model(model_name):
        model_name = redirect_model_for_policy(config, runtime_paths, room_id, policy)
    prompt = config.render_prompt(
        "TEAM_MODE_SELECTION_PROMPT_TEMPLATE",
        message=message,
        agent_names=", ".join(member_names),
    )
    try:
        result = await asyncio.wait_for(
            complete_prompt(
                provider_registry.build_model_provider(config, runtime_paths, model_name),
                prompt,
                instructions=["Determine team mode"],
                schema=_TeamModeDecision,
            ),
            timeout=5.0,
        )
        await record_system_usage(result.usage, runtime_paths=runtime_paths, kind="team_mode")
    except RoomModelPolicyViolation:
        raise
    except Exception as error:
        logger.warning("team_mode_decision_failed", error_type=type(error).__name__)
        return fallback_mode
    decision = result.content
    if not isinstance(decision, _TeamModeDecision):
        logger.debug("team_mode_decision_unexpected_type", response_type=type(decision).__name__)
        return fallback_mode
    logger.info("team_mode_decided", mode=decision.mode, reasoning=decision.reasoning)
    return TeamMode(decision.mode)


def resolve_live_shared_agent_names(
    orchestrator: OrchestratorRuntime,
    *,
    config: Config | None = None,
) -> set[str]:
    """Return the running shared agent names."""
    active_config = config or orchestrator.config
    return {name for name in orchestrator.running_entity_names() if name in active_config.agents}


def resolve_team_materializable_agent_names(
    config: Config,
    materializable_agent_names: set[str] | None,
    *,
    allow_direct_private_agents: bool,
) -> set[str] | None:
    """Add on-demand private agents to one known live shared-agent set when allowed."""
    if materializable_agent_names is None or not allow_direct_private_agents:
        return materializable_agent_names
    private_agent_names = {
        agent_name for agent_name, agent_config in config.agents.items() if agent_config.private is not None
    }
    return materializable_agent_names | private_agent_names


def decide_team_formation(
    tagged_agents: list[MatrixID],
    runtime_paths: RuntimePaths,
    config: Config,
    *,
    is_dm_room: bool,
    is_thread: bool,
    available_responders_in_room: list[MatrixID],
    materializable_agent_names: set[str] | None,
    allow_direct_private_agents: bool = True,
) -> TeamResolution:
    """Determine if a team should form, purely from mention, thread, and room context.

    ``available_responders_in_room`` are the room's responders the sender may see and ``materializable_agent_names``
    the live agents that can answer now, when known. Explicit tags may enlist requester-private agents; pass
    ``allow_direct_private_agents=False`` when the member list was inferred rather than explicitly tagged.
    The provisional mode is COORDINATE for explicit tags and COLLABORATE for a DM. Execution may refine it with
    ``select_ad_hoc_team_mode``.
    """
    team_request = _select_team_request(
        tagged_agents,
        config,
        runtime_paths,
        is_dm_room=is_dm_room,
        is_thread=is_thread,
        available_responders_in_room=available_responders_in_room,
    )
    if team_request is None:
        return TeamResolution.none()

    allow_direct_private_agents = allow_direct_private_agents and team_request.intent is TeamIntent.EXPLICIT_MEMBERS
    materializable_agent_names = resolve_team_materializable_agent_names(
        config,
        materializable_agent_names,
        allow_direct_private_agents=allow_direct_private_agents,
    )
    member_statuses = _evaluate_team_members(
        team_request.requested_members,
        config,
        runtime_paths,
        sender_visible_responders=available_responders_in_room,
        materializable_agent_names=materializable_agent_names,
        allow_direct_private_agents=allow_direct_private_agents,
    )
    return _resolve_team_request(
        intent=team_request.intent,
        requested_members=team_request.requested_members,
        member_statuses=member_statuses,
        reason_prefix="Team request",
        mode=TeamMode.COORDINATE if team_request.intent is TeamIntent.EXPLICIT_MEMBERS else TeamMode.COLLABORATE,
    )


def _filter_team_request_members(
    agent_ids: list[MatrixID],
    config: Config,
    runtime_paths: RuntimePaths,
) -> list[MatrixID]:
    """Keep only actual teamable agents while preserving the requested order."""
    return [
        agent_id
        for agent_id in agent_ids
        if entity_identity_registry(config, runtime_paths).current_entity_name_for_user_id(
            agent_id.full_id,
            include_router=False,
        )
        in config.agents
    ]


def _normalize_team_request_members(
    agent_ids: list[MatrixID],
    config: Config,
    runtime_paths: RuntimePaths,
) -> list[MatrixID]:
    """Deduplicate ad hoc candidates after filtering out non-teamable agents."""
    unique: dict[str, MatrixID] = {}
    for agent_id in _filter_team_request_members(agent_ids, config, runtime_paths):
        unique.setdefault(agent_id.full_id, agent_id)
    return list(unique.values())


def _select_team_request(
    tagged_agents: list[MatrixID],
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    is_dm_room: bool,
    is_thread: bool,
    available_responders_in_room: list[MatrixID],
) -> _SelectedTeamRequest | None:
    """Return the normalized team request implied by one message context, or None when it implies no team.

    One tagged agent answers alone; with none tagged, only an unthreaded DM can form a team by default.
    """
    tagged_members = _normalize_team_request_members(tagged_agents, config, runtime_paths)
    if len(tagged_members) > 1:
        return _requested_team("tagged_agents", TeamIntent.EXPLICIT_MEMBERS, tagged_members)
    if tagged_members:
        return None
    if not is_dm_room or is_thread:
        return None
    responders = _normalize_team_request_members(available_responders_in_room, config, runtime_paths)
    if len(responders) <= 1:
        return None
    return _requested_team("dm_room_multiple_agents", TeamIntent.DM_AUTO_TEAM, responders)


def _requested_team(trigger: str, intent: TeamIntent, members: list[MatrixID]) -> _SelectedTeamRequest:
    logger.info("team_formation_requested", trigger=trigger, agents=[agent.full_id for agent in members])
    return _SelectedTeamRequest(intent, members)


# How a rejection reads for one agent and for several, by the status that rejected them.
_REJECTION_PHRASES: dict[TeamMemberStatus, tuple[str, str]] = {
    TeamMemberStatus.HIDDEN_FROM_SENDER: (
        "is not available to you in this room",
        "are not available to you in this room",
    ),
    TeamMemberStatus.NOT_MATERIALIZABLE: (
        "could not be materialized for this request",
        "could not be materialized for this request",
    ),
}


def _rejected_agents_message(status: TeamMemberStatus, agent_names: list[str], *, prefix: str) -> str:
    """Return the rejection message for requested agents that ``status`` rejected."""
    one, several = _REJECTION_PHRASES[status]
    if len(agent_names) == 1:
        return f"{prefix} includes agent '{agent_names[0]}' that {one}."
    quoted = ", ".join(f"'{agent_name}'" for agent_name in agent_names)
    return f"{prefix} includes agents {quoted} that {several}."


def not_materializable_team_agents_message(agent_names: list[str], *, prefix: str) -> str:
    """Return the rejection message for members that could not be materialized."""
    return _rejected_agents_message(TeamMemberStatus.NOT_MATERIALIZABLE, agent_names, prefix=prefix)


def _evaluate_team_members(
    requested_members: list[MatrixID],
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    sender_visible_responders: list[MatrixID] | None,
    materializable_agent_names: set[str] | None,
    allow_direct_private_agents: bool,
) -> list[TeamResolutionMember]:
    """Evaluate one status and response capability for each requested member, a teamable agent.

    The sender's view of the room decides visibility when given; a configured team's members are all visible.
    """
    sender_visible_ids = (
        {agent_id.full_id for agent_id in sender_visible_responders} if sender_visible_responders is not None else None
    )
    registry = entity_identity_registry(config, runtime_paths)
    agent_names = [registry.entity_name_or_username(agent_id) for agent_id in requested_members]
    unsupported_agents = config.get_unsupported_team_agents(
        agent_names,
        allow_direct_private_agents=allow_direct_private_agents,
    )

    member_statuses: list[TeamResolutionMember] = []
    for agent_id, agent_name in zip(requested_members, agent_names, strict=True):
        private_targets = unsupported_agents.get(agent_name)
        is_sender_visible = sender_visible_ids is None or agent_id.full_id in sender_visible_ids
        is_materializable = materializable_agent_names is None or agent_name in materializable_agent_names
        if not is_sender_visible:
            status = TeamMemberStatus.HIDDEN_FROM_SENDER
        elif agent_name in unsupported_agents:
            status = TeamMemberStatus.UNSUPPORTED_FOR_TEAM
        elif not is_materializable:
            status = TeamMemberStatus.NOT_MATERIALIZABLE
        else:
            status = TeamMemberStatus.ELIGIBLE
        member_statuses.append(
            TeamResolutionMember(
                agent=agent_id,
                name=agent_name,
                status=status,
                private_targets=private_targets,
            ),
        )
    return member_statuses


def _resolve_team_request(
    *,
    intent: TeamIntent,
    requested_members: list[MatrixID],
    member_statuses: list[TeamResolutionMember],
    reason_prefix: str,
    mode: TeamMode,
) -> TeamResolution:
    """Apply one clear outcome policy after intent and member evaluation.

    An explicit request names at least two members, so with none rejected it always forms a team.
    """
    rejected_members = [member for member in member_statuses if member.status is not TeamMemberStatus.ELIGIBLE]
    eligible_count = len(member_statuses) - len(rejected_members)

    if intent in {TeamIntent.EXPLICIT_MEMBERS, TeamIntent.CONFIGURED_TEAM}:
        if rejected_members:
            return TeamResolution(
                intent=intent,
                requested_members=requested_members,
                member_statuses=member_statuses,
                outcome=TeamOutcome.REJECT,
                reason=_team_resolution_reason(rejected_members, reason_prefix=reason_prefix),
            )
    elif eligible_count == 1:
        return TeamResolution.individual(
            intent=intent,
            requested_members=requested_members,
            member_statuses=member_statuses,
        )
    elif eligible_count == 0:
        return TeamResolution(
            intent=intent,
            requested_members=requested_members,
            member_statuses=member_statuses,
            outcome=TeamOutcome.NONE,
        )
    return TeamResolution.team(
        intent=intent,
        requested_members=requested_members,
        member_statuses=member_statuses,
        mode=mode,
    )


def _team_resolution_reason(
    rejected_members: list[TeamResolutionMember],
    *,
    reason_prefix: str,
) -> str:
    """Return one shared user-facing explanation for a rejected team request."""
    rejection_statuses = {member.status for member in rejected_members}
    if len(rejection_statuses) > 1:
        details = "; ".join(_team_resolution_member_detail(member) for member in rejected_members)
        return f"{reason_prefix} cannot be satisfied: {details}"

    [status] = rejection_statuses
    if status is TeamMemberStatus.UNSUPPORTED_FOR_TEAM:
        first_unsupported_member = rejected_members[0]
        return unsupported_team_agent_message(
            first_unsupported_member.name,
            prefix=reason_prefix,
            private_targets=first_unsupported_member.private_targets,
        )
    return _rejected_agents_message(status, [member.name for member in rejected_members], prefix=reason_prefix)


def _unsupported_team_member_detail(member: TeamResolutionMember) -> str:
    """Return the unsupported-team explanation for one member, a configured agent that reaches a private agent."""
    private_targets = member.private_targets
    # Requested members are configured agents, never unknown ones, so an unsupported member names its private targets.
    assert private_targets is not None
    if member.name in private_targets:
        return (
            f"agent '{member.name}' is private and can only join explicit Matrix ad hoc teams with requester identity"
        )
    if len(private_targets) != 1:
        return (
            f"agent '{member.name}' reaches private agents "
            f"{', '.join(repr(target) for target in private_targets)} via delegation "
            "and private delegation is not supported for teams"
        )
    return (
        f"agent '{member.name}' reaches private agent '{private_targets[0]}' via delegation "
        "and private delegation is not supported for teams"
    )


def _team_resolution_member_detail(member: TeamResolutionMember) -> str:
    """Return a member-specific reason fragment for mixed team-request rejects; ``member`` is not eligible."""
    if member.status is TeamMemberStatus.UNSUPPORTED_FOR_TEAM:
        return _unsupported_team_member_detail(member)
    return f"agent '{member.name}' {_REJECTION_PHRASES[member.status][0]}"


def resolve_configured_team(
    team_name: str,
    team_members: list[MatrixID],
    mode: TeamMode,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    materializable_agent_names: set[str] | None = None,
) -> TeamResolution:
    """Resolve one configured team while preserving the exact configured membership."""
    requested_members = _filter_team_request_members(team_members, config, runtime_paths)
    member_statuses = _evaluate_team_members(
        requested_members,
        config,
        runtime_paths,
        sender_visible_responders=None,
        materializable_agent_names=materializable_agent_names,
        allow_direct_private_agents=False,
    )
    return _resolve_team_request(
        intent=TeamIntent.CONFIGURED_TEAM,
        requested_members=requested_members,
        member_statuses=member_statuses,
        reason_prefix=f"Team '{team_name}'",
        mode=mode,
    )


__all__ = [
    "TeamIntent",
    "TeamMemberStatus",
    "TeamOutcome",
    "TeamResolution",
    "TeamResolutionMember",
    "decide_team_formation",
    "not_materializable_team_agents_message",
    "resolve_configured_team",
    "resolve_live_shared_agent_names",
    "resolve_team_materializable_agent_names",
    "select_ad_hoc_team_mode",
]
