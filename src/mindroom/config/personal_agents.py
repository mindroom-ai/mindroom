"""Personal agent templates, the roster of generated agents, and their pure expansion into raw config data."""

from __future__ import annotations

import json
import re
import unicodedata
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Self, cast

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from mindroom.ai_policy import intersect_allowlists
from mindroom.config.access import validate_concrete_matrix_user_ids
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AITagAllowlist
from mindroom.config.schema_hints import dashboard_hint
from mindroom.config.validation import validate_assigned_call_profiles, validate_matrix_localpart
from mindroom.constants import AGENT_NAME_PATTERN, RESERVED_ENTITY_NAMES, config_relative_path, tracking_dir
from mindroom.workspaces import MIND_TEMPLATE_CONTEXT_FILES, MIND_WORKSPACE_TEMPLATE, validate_workspace_template_dir

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence
    from pathlib import Path

    from mindroom.constants import RuntimePaths

__all__ = [
    "AI_ZONE",
    "TEXT_KEYS",
    "CreatedAgentEntry",
    "GeneratedAgentEdits",
    "PersonalAgentInstance",
    "PersonalAgentRoster",
    "PersonalAgentRosterEntry",
    "PersonalAgentTemplateConfig",
    "apply_user_overrides",
    "expand_personal_agents",
    "is_possible_unexpanded_personal_agent_name",
    "live_generated_agent_owners",
    "personal_agent_data",
    "personal_agent_display_name",
    "personal_agent_roster_lock_path",
    "personal_agent_roster_path",
    "personal_agent_username",
    "read_personal_agent_roster",
    "read_personal_agent_roster_file",
]

_USERNAME_PLACEHOLDER = "{username}"
_PLACEHOLDER_PATTERN = re.compile(r"\{(user|username|user_display_name|user_first_name)\}")
_MAX_USERNAME_LENGTH = 40
_MAX_DISPLAY_NAME_LENGTH = 100
_PROBE_USER_ID = "@personal_agent_probe:example.invalid"
AI_ZONE: TypeAdapter[AITagAllowlist | None] = TypeAdapter(AITagAllowlist | None)


def _require_text_keys(value: object) -> object:
    """Refuse keys expansion would miss: it reads them as written, while pydantic decodes a YAML !!binary key."""
    if isinstance(value, dict) and not all(isinstance(key, str) for key in value):
        msg = "keys must be text, not YAML !!binary or another type"
        raise ValueError(msg)
    return value


TEXT_KEYS = BeforeValidator(_require_text_keys)


def _name_pattern(name: str | None, key: str) -> str:
    return name or f"{key}_{_USERNAME_PLACEHOLDER}"


def _reject_unsupported_fields(
    *,
    private: object,
    allow_self_config: object,
    matrix_username: object,
    where: str,
) -> None:
    if private is not None:
        msg = f"{where}: private is not supported, a personal agent already belongs to one user"
        raise ValueError(msg)
    # Raw overrides are not coerced yet, and pydantic would accept "true" or 1 as true.
    if allow_self_config not in (None, False):
        msg = f"{where}: allow_self_config is not supported, edit the template's users overrides instead"
        raise ValueError(msg)
    if matrix_username is not None:
        msg = f"{where}: matrix_username is not supported, set the template's matrix_username instead"
        raise ValueError(msg)


class PersonalAgentTemplateConfig(BaseModel):
    """Defaults for the agent that every onboarded user gets of their own."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(
        default=None,
        description="Agent key pattern with one {username}; defaults to '<template key>_{username}'",
    )
    matrix_username: str | None = Field(
        default=None,
        description=(
            "Matrix localpart pattern with one {username} and at least one other character; "
            "defaults to the usual mindroom_<agent key> account"
        ),
    )
    agent: AgentConfig = Field(
        description=(
            "Agent fields shared by every user's agent; display_name, role, and instructions accept {user}, "
            "{username}, {user_display_name}, and {user_first_name}, and the template key in delegate_to names "
            "each user's own agent. Only the owner may use each agent, platform administrators included, "
            "unless access admits others, and the owner is always added to access.users and credential_managers"
        ),
    )
    users: Annotated[dict[str, dict[str, Any]], TEXT_KEYS] = Field(
        default_factory=dict,
        description=(
            "Per-user agent field overrides as YAML, such as model: opus, keyed by concrete Matrix user ID; "
            "each replaces the template field whole, so a list or object is not merged, "
            "except allow_ai_tags, which only narrows the template's"
        ),
        json_schema_extra=dashboard_hint(key_placeholder="@alice:example.org"),
    )
    workspace_template: str | None = Field(
        default=MIND_WORKSPACE_TEMPLATE,
        min_length=1,
        description=(
            "Files copied into each user's agent workspace without overwriting any: 'mind' for the starter files "
            "mindroom config init gives the mind agent, whose six context files load unless agent.context_files "
            "is set, a directory relative to the config file, or null for none"
        ),
    )

    def agent_name(self, key: str, username: str) -> str:
        """Render the agent key for one `{username}`, by default '<template key>_<username>'."""
        return _name_pattern(self.name, key).replace(_USERNAME_PLACEHOLDER, username)

    def rendered_matrix_username(self, username: str) -> str | None:
        """Render the custom Matrix localpart for one `{username}`, or None for the usual account."""
        if self.matrix_username is None:
            return None
        return self.matrix_username.replace(_USERNAME_PLACEHOLDER, username)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if value.count(_USERNAME_PLACEHOLDER) != 1:
            msg = f"name must contain {_USERNAME_PLACEHOLDER} exactly once"
            raise ValueError(msg)
        if not AGENT_NAME_PATTERN.fullmatch(value.replace(_USERNAME_PLACEHOLDER, "x")):
            msg = "name must render to letters, digits, and underscores only"
            raise ValueError(msg)
        return value

    @field_validator("matrix_username")
    @classmethod
    def _validate_matrix_username(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if value.count(_USERNAME_PLACEHOLDER) != 1 or value == _USERNAME_PLACEHOLDER:
            msg = f"matrix_username must contain {_USERNAME_PLACEHOLDER} exactly once plus at least one other character"
            raise ValueError(msg)
        validate_matrix_localpart(value.replace(_USERNAME_PLACEHOLDER, "x"), field_name="matrix_username")
        return value

    @field_validator("users")
    @classmethod
    def _validate_users(cls, value: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        validate_concrete_matrix_user_ids(list(value), field_name="users")
        for user_id, overrides in value.items():
            if "desktop_pairing_users" in overrides:
                msg = "desktop_pairing_users is not supported for personal agents"
                raise ValueError(msg)
            if unknown := sorted(set(overrides) - set(AgentConfig.model_fields)):
                msg = f"users[{user_id!r}] has unknown agent fields: {', '.join(unknown)}"
                raise ValueError(msg)
            _reject_unsupported_fields(
                private=overrides.get("private"),
                allow_self_config=overrides.get("allow_self_config"),
                matrix_username=overrides.get("matrix_username"),
                where=f"users[{user_id!r}]",
            )
        return value

    @model_validator(mode="after")
    def _validate_agent(self) -> Self:
        if self.agent.desktop_pairing_users:
            msg = "desktop_pairing_users is not supported for personal agents"
            raise ValueError(msg)
        _reject_unsupported_fields(
            private=self.agent.private,
            allow_self_config=self.agent.allow_self_config,
            matrix_username=self.agent.matrix_username,
            where="agent",
        )
        return self

    @model_validator(mode="after")
    def _validate_workspace_template(self, info: ValidationInfo) -> Self:
        template = self.workspace_template
        if template is None or template == MIND_WORKSPACE_TEMPLATE:
            return self
        runtime_paths = info.context.get("runtime_paths") if isinstance(info.context, dict) else None
        if runtime_paths is None:
            return self
        try:
            validate_workspace_template_dir(config_relative_path(template, runtime_paths))
        except ValueError as exc:
            msg = f"workspace_template is invalid: {exc}"
            raise ValueError(msg) from exc
        return self


class GeneratedAgentEdits(BaseModel):
    """What an owner may change on a generated agent; None keeps the base's value."""

    model_config = ConfigDict(extra="forbid")

    display_name: str | None = None
    role: str | None = None
    instructions: list[str] | None = None
    # Names from the base agent's effective tool list; each is copied with its settings.
    tools: list[str] | None = None


class CreatedAgentEntry(BaseModel):
    """An agent that `creator` made for `owner`: the creator's config with identity fields replaced, plus edits."""

    model_config = ConfigDict(extra="forbid")

    agent_name: str
    creator: str
    owner: str
    co_owners: list[str] = Field(default_factory=list)
    edits: GeneratedAgentEdits
    # Recorded before the account is registered, so no load sees it without one; a failed creation removes it.
    pending: bool = False

    @property
    def owners(self) -> list[str]:
        """Return the people who may change this agent: its owner first, then its co-owners."""
        return [self.owner, *self.co_owners]


class PersonalAgentRosterEntry(BaseModel):
    """One generated agent: the template, its owner, and the names fixed at onboarding."""

    model_config = ConfigDict(extra="forbid")

    template: str
    user_id: str
    username: str
    agent_name: str
    matrix_username: str | None
    user_display_name: str
    source_room_id: str
    # The account whose trigger onboarded the owner, such as a bridge alias; None means user_id.
    source_user_id: str | None = None
    # Recorded before the account is registered, so an interrupted registration resumes under these names.
    pending: bool = False
    edits: GeneratedAgentEdits | None = None

    @property
    def owners(self) -> list[str]:
        """Return the person who may change this agent."""
        return [self.user_id]


@dataclass(frozen=True)
class PersonalAgentInstance:
    """What the effective config remembers about one generated agent."""

    template: str
    user_id: str
    matrix_username: str | None


@dataclass(frozen=True)
class _PersonalAgentExpansion:
    """Raw config data with generated agents added, plus a probe copy covering users without agents yet."""

    data: object
    instances: dict[str, PersonalAgentInstance]
    probe_data: object | None
    # Authored template assignments (and possible instance assignments in offline audits).
    call_templates: dict[str, str]
    # The calls.agents entries expansion added for generated agents, which saving drops again.
    call_agents: dict[str, str]


class PersonalAgentRoster(BaseModel):
    """The roster file: personal agents plus the agents other agents created."""

    model_config = ConfigDict(extra="forbid")

    entries: list[PersonalAgentRosterEntry] = Field(default_factory=list)
    created: list[CreatedAgentEntry] = Field(default_factory=list)


def _localpart(user_id: str) -> str:
    return user_id.removeprefix("@").partition(":")[0]


def personal_agent_username(user_id: str) -> str:
    """Return the `{username}` slug of one Matrix user ID."""
    slug = re.sub(r"[^a-z0-9_]", "_", _localpart(user_id).lower())[:_MAX_USERNAME_LENGTH]
    return slug or "user"


def personal_agent_display_name(user_id: str, display_name: str | None) -> str:
    """Return the `{user_display_name}` value: the sanitized display name, or the localpart when unset."""
    cleaned = "".join(char for char in display_name or "" if unicodedata.category(char) != "Cc")
    return (cleaned or _localpart(user_id))[:_MAX_DISPLAY_NAME_LENGTH]


def _first_name(entry: PersonalAgentRosterEntry) -> str:
    """Return the `{user_first_name}` value: the display name's first word, or the localpart when it has none."""
    words = entry.user_display_name.split(maxsplit=1)
    return words[0] if words else _localpart(entry.user_id)


def _render_placeholders(text: str, values: Mapping[str, str]) -> str:
    return _PLACEHOLDER_PATTERN.sub(lambda match: values[match.group(1)], text)


def _with_owner(users: object, owner: str) -> object:
    """Append the owner to a user list, leaving malformed values for validation to report."""
    if users is None:
        return [owner]
    if isinstance(users, list) and owner not in users:
        return [*users, owner]
    return users


def _narrowed_ai_zone(template: object, user: object) -> object:
    """Intersect two raw allow_ai_tags values, leaving a malformed one for validation to report."""
    try:
        zone = intersect_allowlists(AI_ZONE.validate_python(template), AI_ZONE.validate_python(user))
    except ValidationError:
        return user
    return None if zone is None else sorted(zone)


def apply_user_overrides(agent: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Replace the template agent's fields with one user's, except allow_ai_tags, which a user can only narrow."""
    merged = deepcopy({**agent, **overrides})
    if "allow_ai_tags" in overrides:
        merged["allow_ai_tags"] = _narrowed_ai_zone(agent.get("allow_ai_tags"), overrides["allow_ai_tags"])
    return merged


def personal_agent_data(template: Mapping[str, Any], entry: PersonalAgentRosterEntry) -> dict[str, Any]:
    """Build the raw `agents` entry of one generated agent from its raw template."""
    users = template.get("users")
    overrides = users.get(entry.user_id) if isinstance(users, dict) else None
    agent = apply_user_overrides(template["agent"], overrides if isinstance(overrides, dict) else {})

    values = {
        "user": entry.user_id,
        "username": entry.username,
        "user_display_name": entry.user_display_name,
        "user_first_name": _first_name(entry),
    }
    for field in ("display_name", "role"):
        if isinstance(agent.get(field), str):
            agent[field] = _render_placeholders(agent[field], values)
    if isinstance(agent.get("instructions"), list):
        agent["instructions"] = [
            _render_placeholders(item, values) if isinstance(item, str) else item for item in agent["instructions"]
        ]
    # The template key names each user's own agent, as in personal_rooms.agent, so the agent can run copies of itself.
    if isinstance(agent.get("delegate_to"), list):
        agent["delegate_to"] = [
            entry.agent_name if target == entry.template else target for target in agent["delegate_to"]
        ]

    access = {} if agent.get("access") is None else agent["access"]
    if isinstance(access, dict):
        if access.get("members_of_rooms") is None:
            access["members_of_rooms"] = []
        access["users"] = _with_owner(access.get("users"), entry.user_id)
        agent["access"] = access
    agent["credential_managers"] = _with_owner(agent.get("credential_managers"), entry.user_id)
    if template.get("workspace_template", MIND_WORKSPACE_TEMPLATE) == MIND_WORKSPACE_TEMPLATE:
        agent.setdefault("context_files", list(MIND_TEMPLATE_CONTEXT_FILES))
    # self_config edits agents.<name>, which a generated agent does not have; defaults.allow_self_config must not apply.
    agent["allow_self_config"] = False
    return agent


def _expandable_templates(templates: dict[Any, Any]) -> dict[str, dict[str, Any]]:
    """Keep templates whose shape expansion can read; the schema reports the rest."""
    return {
        key: template
        for key, template in templates.items()
        if isinstance(key, str) and isinstance(template, dict) and isinstance(template.get("agent"), dict)
    }


def _probe_agents(
    templates: dict[str, dict[str, Any]],
    owners: Mapping[str, set[str]],
) -> dict[str, dict[str, Any]]:
    """Probe each template that has no owner without an override, and each override user without an agent."""
    probes: list[tuple[str, str]] = []
    for key, template in templates.items():
        owned = owners.get(key, set())
        overrides = template.get("users")
        override_users = [user for user in overrides if isinstance(user, str)] if isinstance(overrides, dict) else []
        # Overrides on every owner can mask a broken default that the next plain user would get.
        if owned <= set(override_users):
            probes.append((key, _PROBE_USER_ID))
        probes.extend((key, user_id) for user_id in override_users if user_id not in owned)

    agents: dict[str, dict[str, Any]] = {}
    for index, (key, user_id) in enumerate(probes):
        template = templates[key]
        username = f"personal_agent_probe_{index}"
        name = template.get("name")
        pattern = _name_pattern(name if isinstance(name, str) else None, key)
        entry = PersonalAgentRosterEntry(
            template=key,
            user_id=user_id,
            username=username,
            agent_name=pattern.replace(_USERNAME_PLACEHOLDER, username),
            matrix_username=None,
            user_display_name=personal_agent_display_name(user_id, None),
            source_room_id="",
        )
        agents[entry.agent_name] = personal_agent_data(template, entry)
    return agents


def is_possible_unexpanded_personal_agent_name(
    name: str,
    *,
    teams: Collection[str],
    personal_agents: Collection[str],
) -> bool:
    """Check a possible roster name without assuming it matches the current template pattern.

    A roster entry keeps its onboarded agent name even if its template's name pattern later changes.
    """
    return (
        AGENT_NAME_PATTERN.fullmatch(name) is not None
        and name not in teams
        and name not in personal_agents
        and name not in RESERVED_ENTITY_NAMES
    )


def _call_templates(config: Mapping[str, Any], templates: Mapping[str, object], *, offline: bool) -> dict[str, str]:
    """Return the authored call assignments set aside during expansion."""
    calls = config.get("calls")
    if not isinstance(calls, dict) or not isinstance(calls.get("agents"), dict):
        return {}
    concrete = config.get("agents", {})
    teams = config.get("teams")
    raw_templates = config.get("personal_agents")
    assigned = {
        key: profile
        for key, profile in calls["agents"].items()
        if isinstance(key, str)
        and isinstance(profile, str)
        and (
            key in templates
            or (
                offline
                and key not in concrete
                and is_possible_unexpanded_personal_agent_name(
                    key,
                    teams=teams if isinstance(teams, dict) else (),
                    personal_agents=raw_templates if isinstance(raw_templates, dict) else (),
                )
            )
        )
    }
    # Expansion removes these keys, so check their profiles before CallsConfig sees the remaining assignments.
    profiles = calls.get("profiles")
    validate_assigned_call_profiles(assigned.values(), profiles if isinstance(profiles, dict) else ())
    return assigned


def _with_call_agents(
    config: Mapping[str, Any],
    call_templates: Mapping[str, str],
    instances: Mapping[str, PersonalAgentInstance],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Replace each template key in calls.agents with the agents generated from that template, and return those added.

    An agent that calls.agents names itself keeps that profile.
    """
    calls = config["calls"]
    call_agents = {key: profile for key, profile in calls["agents"].items() if key not in call_templates}
    added = {
        agent_name: call_templates[instance.template]
        for agent_name, instance in instances.items()
        if instance.template in call_templates and agent_name not in call_agents
    }
    return {**config, "calls": {**calls, "agents": call_agents | added}}, added


def expand_personal_agents(data: object, roster: Sequence[PersonalAgentRosterEntry] | None) -> _PersonalAgentExpansion:
    """Expand roster entries, or retain possible call assignments when an offline audit has no roster."""
    unexpanded = _PersonalAgentExpansion(data, {}, None, {}, {})
    if not isinstance(data, dict):
        return unexpanded
    config = cast("dict[str, Any]", data)
    raw_templates = config.get("personal_agents")
    authored_agents = config.get("agents", {})
    if not isinstance(raw_templates, dict) or not isinstance(authored_agents, dict):
        return unexpanded
    templates = _expandable_templates(raw_templates)
    teams = config.get("teams")
    taken = {
        "agents": authored_agents,
        "teams": teams if isinstance(teams, dict) else {},
        "personal_agents": raw_templates,
    }

    agents: dict[str, Any] = dict(authored_agents)
    instances: dict[str, PersonalAgentInstance] = {}
    owners: dict[str, set[str]] = {}
    for entry in roster or ():
        template = templates.get(entry.template)
        if template is None:
            continue
        for section, keys in taken.items():
            if entry.agent_name in keys:
                msg = (
                    f"{section}.{entry.agent_name} collides with the agent generated from "
                    f"personal_agents.{entry.template} for {entry.user_id}"
                )
                raise ValueError(msg)
        if entry.pending:
            continue
        agents[entry.agent_name] = personal_agent_data(template, entry)
        instances[entry.agent_name] = PersonalAgentInstance(entry.template, entry.user_id, entry.matrix_username)
        owners.setdefault(entry.template, set()).add(entry.user_id)

    probes = _probe_agents(templates, owners)
    expanded: dict[str, Any] = {**config, "agents": agents} if instances else config
    probe_data: dict[str, Any] | None = {**config, "agents": {**agents, **probes}} if probes else None
    call_templates = _call_templates(config, templates, offline=roster is None and bool(templates))
    call_agents: dict[str, str] = {}
    if call_templates:
        expanded, call_agents = _with_call_agents(expanded, call_templates, instances)
        if probe_data is not None:
            probe_data, _ = _with_call_agents(probe_data, call_templates, instances)
    return _PersonalAgentExpansion(expanded, instances, probe_data, call_templates, call_agents)


def personal_agent_roster_path(runtime_paths: RuntimePaths) -> Path:
    """Return the primary-only roster file of generated agents."""
    return tracking_dir(runtime_paths) / "personal_agents.json"


def personal_agent_roster_lock_path(runtime_paths: RuntimePaths) -> Path:
    """Return the lock file that serializes roster updates and the config writes checked against them."""
    return tracking_dir(runtime_paths) / "personal_agents.lock"


def read_personal_agent_roster_file(runtime_paths: RuntimePaths) -> PersonalAgentRoster:
    """Read the whole roster file, or an empty roster before the first onboarding."""
    path = personal_agent_roster_path(runtime_paths)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return PersonalAgentRoster()
    try:
        return PersonalAgentRoster.model_validate(json.loads(text))
    except ValueError as exc:  # JSON and pydantic errors are both ValueErrors.
        msg = f"Personal agent roster {path} is invalid: {exc}"
        raise ValueError(msg) from exc


def live_generated_agent_owners(runtime_paths: RuntimePaths) -> dict[str, list[str]]:
    """Index live owners, granting no access when the roster cannot be loaded."""
    try:
        roster = read_personal_agent_roster_file(runtime_paths)
    except (OSError, ValueError):
        return {}
    owners: dict[str, list[str]] = {}
    for entry in (*roster.entries, *roster.created):
        # Match Desktop pairing's first-entry lookup, including pending entries.
        owners.setdefault(entry.agent_name, [] if entry.pending else entry.owners)
    return owners


def read_personal_agent_roster(runtime_paths: RuntimePaths) -> list[PersonalAgentRosterEntry]:
    """Read every roster entry, or an empty list before the first onboarding."""
    return read_personal_agent_roster_file(runtime_paths).entries
