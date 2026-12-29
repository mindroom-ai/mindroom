"""A generated agent is its base agent's raw config plus its owner's edits."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mindroom.config.resolution import authored_tool_entries
from mindroom.config.slack import drop_slack_room
from mindroom.constants import RESERVED_ENTITY_NAMES
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Collection

    from mindroom.config.main import Config
    from mindroom.config.personal_agents import CreatedAgentEntry, GeneratedAgentEdits, PersonalAgentRoster

__all__ = ["GeneratedAgentInfo", "expand_generated_agents", "resolve_generated_tool_choices"]

logger = get_logger(__name__)


@dataclass(frozen=True)
class GeneratedAgentInfo:
    """What the effective config remembers about one personal or created agent."""

    created: bool
    # The base's pass-one tool names, which the owner's tools edit may choose from.
    allowed_tools: tuple[str, ...]
    owners: tuple[str, ...] = ()


def resolve_generated_tool_choices(
    config: Config,
    choices: list[str],
    allowed: Collection[str],
) -> tuple[list[str], list[str]]:
    """Return effective tool names and dropped choices, reading saved names as written."""
    chosen = dict.fromkeys(choices)
    dropped = [name for name in chosen if name not in allowed]
    kept = [name for name in chosen if name in allowed]
    return [name for name in config.expand_tool_names(kept) if name in allowed], dropped


def _generated_agent_data(
    base: Config,
    base_agent: str,
    edits: GeneratedAgentEdits | None,
    *,
    created: CreatedAgentEntry | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build the raw agent entry of a generated agent and the chosen tool names the base does not offer."""
    creator_config = base.agents[base_agent]
    data = creator_config.model_dump(mode="json", exclude_unset=True)
    data.pop("desktop_pairing_users", None)
    dropped: list[str] = []
    if edits is not None:
        for field in ("display_name", "role", "instructions"):
            if (value := getattr(edits, field)) is not None:
                data[field] = value
        if edits.tools is not None:
            offered = {entry.name: entry for entry in authored_tool_entries(base, base_agent)}
            names, dropped = resolve_generated_tool_choices(base, edits.tools, offered)
            # Each entry is copied whole and defaults stay off, so no tool comes back with other settings.
            # Tools that a chosen preset or tool brings along take the base's entry too, or they would run unrestricted.
            # A flag is written only when set, because presets and control-plane tools may not carry one at all.
            data["tools"] = [
                {
                    "name": name,
                    "overrides": deepcopy(offered[name].tool_config_overrides),
                    **{
                        flag: flag_value
                        for flag in ("defer", "initial")
                        if (flag_value := getattr(offered[name], flag))
                    },
                }
                for name in names
            ]
            data["include_default_tools"] = False
    if created is not None:
        owners = created.owners
        # Grant only self-delegation, never the creator's other targets.
        can_self_delegate = base_agent in creator_config.delegate_to
        # credential_managers stays the creator's, because an unscoped agent shares its creator's credentials.
        # matrix_username names the creator's account; a created agent registers its own default one.
        data |= {
            "matrix_username": None,
            "access": {"users": owners, "members_of_rooms": []},
            "accept_invites": owners,
            "rooms": [],
            "automations": None,
            "contacts": None,
            "delegate_to": [created.agent_name] if can_self_delegate else [],
            "dedicated_subagent_workers": bool(can_self_delegate and creator_config.dedicated_subagent_workers),
            "named_workers": 0,
            "thread_workers": False,
            "allow_self_config": False,
            "created_agents_per_owner": 0,
        }
        # A created agent has no rooms, so it keeps the creator's Slack channels to read but never answers mentions.
        if "tools" in data:
            drop_slack_room(data["tools"])
    return data, dropped


def _created_skip_reason(base: Config, created: CreatedAgentEntry, taken: set[str], rank: int) -> str | None:
    """Return why a created entry is left out, given its rank among its owner's active agents from its creator."""
    if created.pending:
        return "pending"
    if (creator := base.agents.get(created.creator)) is None:
        return "creator_missing"
    if rank > creator.created_agents_per_owner:
        return "over_cap"
    return "name_taken" if created.agent_name in taken else None


def expand_generated_agents(
    base: Config,
    data: dict[str, Any],
    roster: PersonalAgentRoster,
) -> tuple[dict[str, Any] | None, dict[str, GeneratedAgentInfo]]:
    """Apply owners' edits and add created agents to the pass-one data; None means nothing changed."""
    infos: dict[str, GeneratedAgentInfo] = {}
    builds: list[tuple[str, str, GeneratedAgentEdits, CreatedAgentEntry | None]] = []
    for entry in roster.entries:
        name = entry.agent_name
        if base.personal_agent_instance(name) is not None:
            infos[name] = GeneratedAgentInfo(
                created=False,
                allowed_tools=base.tool_ceiling(name),
                owners=(entry.user_id,),
            )
            if entry.edits is not None:
                builds.append((name, name, entry.edits, None))

    agents = dict(data.get("agents") or {})
    taken = {
        *agents,
        *base.teams,
        *base.personal_agents,
        *RESERVED_ENTITY_NAMES,
        *(entry.agent_name for entry in roster.entries),
    }
    counts: Counter[tuple[str, str]] = Counter()
    for created in roster.created:
        name, creator = created.agent_name, created.creator
        if not created.pending and creator in base.agents:
            # Active entries count in roster order, so lowering the cap keeps an owner's oldest agents.
            counts[creator, created.owner] += 1
        if (reason := _created_skip_reason(base, created, taken, counts[creator, created.owner])) is not None:
            logger.warning("created_agent_skipped", agent_name=name, creator=creator, reason=reason)
            continue
        taken.add(name)
        infos[name] = GeneratedAgentInfo(
            created=True,
            allowed_tools=base.tool_ceiling(creator),
            owners=tuple(created.owners),
        )
        builds.append((name, creator, created.edits, created))

    for name, base_agent, edits, created in builds:
        agents[name], dropped = _generated_agent_data(base, base_agent, edits, created=created)
        if dropped:
            logger.warning("generated_agent_tool_dropped", agent_name=name, base=base_agent, tools=dropped)
    return ({**data, "agents": agents} if builds else None), infos
