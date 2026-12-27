"""Runtime-derived entity resolution helpers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Literal

from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.matrix import state as matrix_state
from mindroom.matrix.identity import MatrixID, managed_account_key, matrix_account_user_id
from mindroom.matrix.invited_rooms_store import should_persist_invited_rooms
from mindroom.matrix_identifiers import (
    agent_username_localpart,
    is_managed_room_key,
    managed_room_alias,
    managed_room_key_for_alias,
)
from mindroom.requester_identity import (
    INTERNAL_USER_ENTITY_NAME,
    IdentityMemo,
    memoized_entity_identities,
    mindroom_user_id,
    runtime_matrix_domain,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from collections.abc import Set as AbstractSet

    from mindroom.config.agent import AgentConfig, TeamConfig
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.state import MatrixState

__all__ = [
    "DuplicateManagedEntityIdentityError",
    "EntityIdentityRegistry",
    "MissingManagedEntityAccountError",
    "configured_bot_user_ids_for_room",
    "configured_call_agent_name_for_room",
    "configured_routable_entity_ids_for_room",
    "configured_routable_entity_names_for_room",
    "current_entity_id",
    "current_internal_sender_ids",
    "entity_identity_registry",
    "is_configured_room",
    "managed_entity_power_user_ids_for_room",
    "names_room",
    "owner_matrix_id",
    "persist_offline_entity_accounts",
    "persisted_bot_user_ids",
    "persisted_owner_matrix_id",
    "prepared_entity_names_by_user_id",
    "resolve_agent_thread_mode",
    "resolve_authored_room_scoped_value",
    "resolve_room_scoped_value",
    "router_agents_for_room",
]


class MissingManagedEntityAccountError(RuntimeError):
    """Raised when runtime entity identity is requested before account preparation."""


class DuplicateManagedEntityIdentityError(RuntimeError):
    """Raised when persisted managed Matrix accounts are ambiguous."""


def _canonical_room_reference(room_ref: str, runtime_paths: RuntimePaths) -> str:
    """Return a configured room reference's room ID in MindRoom's record, else the room key its alias names, else itself."""
    resolved = matrix_state.resolve_room_id(room_ref, runtime_paths)
    if resolved != room_ref:
        return resolved
    return managed_room_key_for_alias(room_ref, runtime_matrix_domain(runtime_paths), runtime_paths) or room_ref


def names_room(
    config: Config,
    room_ref: str,
    runtime_paths: RuntimePaths,
    *,
    extra_managed_rooms: AbstractSet[str] = frozenset(),
) -> bool:
    """Return whether the runtime can map a configured room reference to a room ID, as it does through MindRoom's record.

    A configured room key and the alias MindRoom gives it name a room before the room is created and recorded.
    Offline validation can supply room keys declared by templates that have not been expanded.
    """
    room = _canonical_room_reference(room_ref, runtime_paths)
    return room.startswith("!") or room in config.managed_room_keys() or room in extra_managed_rooms


def configured_call_agent_name_for_room(
    config: Config,
    room_id: str,
    runtime_paths: RuntimePaths,
    *,
    room_aliases: Iterable[str] = (),
    invited_rooms_by_agent: Mapping[str, AbstractSet[str]],
    personal_rooms_by_agent: Mapping[str, AbstractSet[str]],
) -> str | None:
    """Return the sole calls-enabled agent for a live room, failing on ambiguity.

    An agent creates its owners' personal rooms itself, so ``personal_rooms_by_agent`` lists rooms that are neither
    configured nor invited.
    """
    routable_names = configured_routable_entity_names_for_room(
        config,
        room_id,
        runtime_paths,
        room_aliases=room_aliases,
    )
    call_agents = set(routable_names).intersection(config.calls.agents)
    if not call_agents:
        for agent_name in config.calls.agents:
            invited = should_persist_invited_rooms(config, agent_name) and room_id in invited_rooms_by_agent.get(
                agent_name,
                (),
            )
            if invited or room_id in personal_rooms_by_agent.get(agent_name, ()):
                call_agents.add(agent_name)
    resolved = sorted(call_agents)
    if len(resolved) > 1:
        msg = f"calls.agents resolves multiple agents for live room {room_id}: {', '.join(resolved)}"
        raise ValueError(msg)
    return resolved[0] if resolved else None


def configured_bot_user_ids_for_room(
    config: Config,
    room_id: str,
    runtime_paths: RuntimePaths,
) -> set[str]:
    """Return bot Matrix user IDs configured for one Matrix room."""
    configured_names = configured_routable_entity_names_for_room(config, room_id, runtime_paths)
    if not configured_names:
        return set()
    config_ids = entity_identity_registry(config, runtime_paths).current_ids
    return {config_ids[entity_name].full_id for entity_name in (*configured_names, ROUTER_AGENT_NAME)}


def is_configured_room(
    config: Config,
    room_id: str,
    runtime_paths: RuntimePaths,
) -> bool:
    """Return whether one Matrix room is present in the configured room set."""
    return bool(_configured_refs_naming_room(config, room_id, runtime_paths))


def configured_routable_entity_names_for_room(
    config: Config,
    room_id: str,
    runtime_paths: RuntimePaths,
    *,
    room_aliases: Iterable[str] = (),
) -> list[str]:
    """Return non-router agent and team names statically configured for one room."""
    room_refs = _configured_refs_naming_room(config, room_id, runtime_paths, room_aliases=room_aliases)
    configured_names: list[str] = []

    for agent_name, agent_config in config.agents.items():
        if not room_refs.isdisjoint(agent_config.rooms):
            configured_names.append(agent_name)

    for team_name, team_config in config.teams.items():
        if not room_refs.isdisjoint(team_config.rooms):
            configured_names.append(team_name)

    return configured_names


def _configured_refs_naming_room(
    config: Config,
    room_id: str,
    runtime_paths: RuntimePaths,
    *,
    room_aliases: Iterable[str] = (),
) -> set[str]:
    """Return the authored room refs that name a live room, mapping all of them through MindRoom's record at once."""
    room_identifiers = _room_reference_identifiers(room_id, runtime_paths, room_aliases=room_aliases)
    configured_refs = list(config.get_all_configured_rooms())
    resolved_refs = matrix_state.resolve_room_aliases(configured_refs, runtime_paths)
    return {
        ref
        for ref, resolved_ref in zip(configured_refs, resolved_refs, strict=True)
        if ref in room_identifiers or resolved_ref in room_identifiers
    }


def _room_reference_identifiers(
    room_id: str,
    runtime_paths: RuntimePaths,
    *,
    room_aliases: Iterable[str] = (),
) -> set[str]:
    """Return room ID, alias, and managed key identifiers for one live room.

    An alias names a managed room key only when it is exactly the alias MindRoom gives that room.
    ``_configured_refs_naming_room`` maps configured refs through MindRoom's record, so a recorded room matches by its room ID.
    """
    domain = runtime_matrix_domain(runtime_paths)
    room_refs = (room_id, *room_aliases)
    identifiers = set(room_refs)
    for room_ref in room_refs:
        if managed_key := managed_room_key_for_alias(room_ref, domain, runtime_paths):
            identifiers.add(managed_key)
    return identifiers


def configured_routable_entity_ids_for_room(
    config: Config,
    room_id: str,
    runtime_paths: RuntimePaths,
    *,
    room_aliases: Iterable[str] = (),
) -> list[MatrixID]:
    """Return non-router agent and team IDs statically configured for one room."""
    configured_names = configured_routable_entity_names_for_room(
        config,
        room_id,
        runtime_paths,
        room_aliases=room_aliases,
    )
    config_ids = entity_identity_registry(config, runtime_paths).current_ids
    return [config_ids[name] for name in configured_names]


def managed_entity_power_user_ids_for_room(
    room_key: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> list[str]:
    """Return managed bot Matrix IDs that should receive create-time room power."""
    config_ids = entity_identity_registry(config, runtime_paths).current_ids
    entity_ids = [config_ids[ROUTER_AGENT_NAME].full_id]

    for agent_name, agent_config in config.agents.items():
        if room_key in agent_config.rooms:
            entity_ids.append(config_ids[agent_name].full_id)
    for team_name, team_config in config.teams.items():
        if room_key in team_config.rooms:
            entity_ids.append(config_ids[team_name].full_id)
    return entity_ids


@dataclass(frozen=True)
class EntityIdentityRegistry:
    """Current configured entity aliases mapped to actual persisted Matrix IDs.

    One registry is shared by every caller until its inputs change, so it must not be mutated.
    """

    current_ids: dict[str, MatrixID]

    def current_id(self, entity_name: str) -> MatrixID:
        """Return one configured entity's current persisted Matrix ID."""
        return self.current_ids[entity_name]

    @cached_property
    def _entity_names_by_user_id(self) -> dict[str, str]:
        """Return each current Matrix ID's entity, which is unique because the registry was validated."""
        return {matrix_id.full_id: entity_name for entity_name, matrix_id in self.current_ids.items()}

    def current_entity_name_for_user_id(self, user_id: str, *, include_router: bool = True) -> str | None:
        """Return the configured entity currently represented by one Matrix user ID."""
        entity_name = self._entity_names_by_user_id.get(user_id)
        if not include_router and entity_name == ROUTER_AGENT_NAME:
            return None
        return entity_name

    def entity_name_or_username(self, matrix_id: MatrixID) -> str:
        """Return the configured entity, router included, behind one Matrix ID, else the ID's username."""
        return self.current_entity_name_for_user_id(matrix_id.full_id) or matrix_id.username

    def is_managed_user_id(self, user_id: str, *, include_router: bool = True) -> bool:
        """Return whether a Matrix user ID belongs to a current configured entity."""
        return self.current_entity_name_for_user_id(user_id, include_router=include_router) is not None

    @property
    def _internal_sender_ids(self) -> frozenset[str]:
        """Return current Matrix IDs trusted as managed internal senders."""
        return frozenset(matrix_id.full_id for matrix_id in self.current_ids.values())


_REGISTRIES: IdentityMemo[EntityIdentityRegistry] = {}


def entity_identity_registry(config: Config, runtime_paths: RuntimePaths) -> EntityIdentityRegistry:
    """Return current persisted Matrix identities for configured runtime entities."""

    def derive(domain: str, state: MatrixState) -> EntityIdentityRegistry:
        current_ids = _persisted_entity_id_map(config, domain, state)
        _validate_unique_entity_ids(current_ids)
        _validate_internal_user_id_is_unique(config, runtime_paths, current_ids)
        return EntityIdentityRegistry(current_ids=current_ids)

    return memoized_entity_identities(_REGISTRIES, config, runtime_paths, derive)


def persist_offline_entity_accounts(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    usernames: Mapping[str, str] | None = None,
    password: str | None = None,
) -> None:
    """Record a Matrix account for the router, every agent and team, and the internal user, without a homeserver.

    A run that never reaches Matrix still resolves its entities' Matrix IDs. An entity keeps the account it already
    has unless ``usernames`` names it; the others get their generated username, or the one ``usernames`` gives.
    """
    usernames = usernames or {}
    domain = config.get_domain(runtime_paths)
    mindroom_user = config.mindroom_user
    user_key = managed_account_key(INTERNAL_USER_ENTITY_NAME)

    def add_missing(state: MatrixState) -> None:
        for entity_name in [ROUTER_AGENT_NAME, *config.agents, *config.teams]:
            account_key = managed_account_key(entity_name)
            if account_key in state.accounts and entity_name not in usernames:
                continue
            username = usernames.get(entity_name, agent_username_localpart(entity_name, runtime_paths))
            state.add_account(account_key, username, password, domain=domain)
        if mindroom_user is not None and user_key not in state.accounts:
            state.add_account(
                user_key,
                mindroom_user.username,
                password,
                requested_username=mindroom_user.username,
                domain=domain,
            )

    matrix_state.update_matrix_state(runtime_paths, add_missing)


def current_entity_id(entity_name: str, runtime_paths: RuntimePaths) -> MatrixID:
    """Return one persisted Matrix ID without resolving unrelated configured entities."""
    return _persisted_entity_matrix_id(
        entity_name,
        runtime_matrix_domain(runtime_paths),
        matrix_state.matrix_state_for_runtime(runtime_paths),
    )


def prepared_entity_names_by_user_id(config: Config, runtime_paths: RuntimePaths) -> dict[str, str]:
    """Return the configured entities whose Matrix accounts are prepared, keyed by their current user ID."""
    domain = runtime_matrix_domain(runtime_paths)
    state = matrix_state.matrix_state_for_runtime(runtime_paths)
    names: dict[str, str] = {}
    for entity_name in [ROUTER_AGENT_NAME, *config.agents, *config.teams]:
        account = state.get_account(managed_account_key(entity_name))
        if account is not None:
            names[matrix_account_user_id(account, domain)] = entity_name
    return names


def _persisted_entity_id_map(config: Config, domain: str, state: MatrixState) -> dict[str, MatrixID]:
    # The owner account is prepared apart from the agents', only for a config that needs it: listed once persisted.
    owner_known = state.get_account(managed_account_key(ROUTER_AGENT_NAME)) is not None
    return {
        entity_name: _persisted_entity_matrix_id(entity_name, domain, state)
        for entity_name in [*([ROUTER_AGENT_NAME] if owner_known else ()), *config.agents, *config.teams]
    }


def _persisted_entity_matrix_id(entity_name: str, domain: str, state: MatrixState) -> MatrixID:
    account = state.get_account(managed_account_key(entity_name))
    if account is None:
        msg = f"Matrix account for configured entity {entity_name!r} has not been prepared"
        raise MissingManagedEntityAccountError(msg)
    return MatrixID.parse(matrix_account_user_id(account, domain))


def persisted_owner_matrix_id(runtime_paths: RuntimePaths) -> str | None:
    """Return the owner account's Matrix ID once its account is persisted: the only ID that may gain privileges."""
    account = matrix_state.matrix_state_for_runtime(runtime_paths).get_account(managed_account_key(ROUTER_AGENT_NAME))
    return None if account is None else matrix_account_user_id(account, runtime_matrix_domain(runtime_paths))


def owner_matrix_id(runtime_paths: RuntimePaths) -> str:
    """Return the owner account's Matrix ID for bookkeeping: its persisted one, else its generated username's."""
    domain = runtime_matrix_domain(runtime_paths)
    generated = MatrixID.from_username(agent_username_localpart(ROUTER_AGENT_NAME, runtime_paths), domain)
    return persisted_owner_matrix_id(runtime_paths) or generated.full_id


def _validate_unique_entity_ids(current_ids: dict[str, MatrixID]) -> None:
    owners_by_user_id: dict[str, str] = {}
    duplicates: list[tuple[str, str, str]] = []
    for entity_name, matrix_id in current_ids.items():
        previous_owner = owners_by_user_id.get(matrix_id.full_id)
        if previous_owner is not None:
            duplicates.append((matrix_id.full_id, previous_owner, entity_name))
            continue
        owners_by_user_id[matrix_id.full_id] = entity_name
    if duplicates:
        formatted = ", ".join(
            f"{user_id} shared by {first_entity!r} and {second_entity!r}"
            for user_id, first_entity, second_entity in duplicates
        )
        msg = f"Configured entities must have unique Matrix IDs: {formatted}"
        raise DuplicateManagedEntityIdentityError(msg)


def _validate_internal_user_id_is_unique(
    config: Config,
    runtime_paths: RuntimePaths,
    current_ids: dict[str, MatrixID],
) -> None:
    internal_user_id = mindroom_user_id(config, runtime_paths)
    if internal_user_id is None:
        return
    for entity_name, matrix_id in current_ids.items():
        if matrix_id.full_id != internal_user_id:
            continue
        msg = (
            "MindRoom internal user Matrix ID must not match a configured entity Matrix ID: "
            f"{internal_user_id} is also used by {entity_name!r}"
        )
        raise DuplicateManagedEntityIdentityError(msg)


def current_internal_sender_ids(config: Config, runtime_paths: RuntimePaths) -> frozenset[str]:
    """Return current runtime-owned Matrix IDs trusted as internal senders."""
    sender_ids = set(entity_identity_registry(config, runtime_paths)._internal_sender_ids)
    if internal_user_id := mindroom_user_id(config, runtime_paths):
        sender_ids.add(internal_user_id)
    return frozenset(sender_ids)


def persisted_bot_user_ids(runtime_paths: RuntimePaths) -> frozenset[str]:
    """Return every persisted managed bot account's Matrix ID, including entities no longer configured.

    The internal user account is excluded because a human may sign in to it.
    """
    domain = runtime_matrix_domain(runtime_paths)
    internal_user_account_key = managed_account_key(INTERNAL_USER_ENTITY_NAME)
    return frozenset(
        matrix_account_user_id(account, domain)
        for account_key, account in matrix_state.matrix_state_for_runtime(runtime_paths).accounts.items()
        if account_key.startswith("agent_") and account_key != internal_user_account_key
    )


def resolve_agent_thread_mode(
    agent_config: AgentConfig,
    room_id: str | None,
    runtime_paths: RuntimePaths,
) -> Literal["thread", "room"]:
    """Resolve one agent's effective thread mode for an optional room context."""
    default_mode = agent_config.thread_mode
    if room_id is None or not agent_config.room_thread_modes:
        return default_mode

    overrides = agent_config.room_thread_modes
    direct_mode = overrides.get(room_id)
    if direct_mode is not None:
        return direct_mode

    room_alias = matrix_state.get_room_alias_from_id(room_id, runtime_paths)
    if room_alias:
        alias_mode = overrides.get(room_alias)
        if alias_mode is not None:
            return alias_mode

    for override_key, resolved_room_id in zip(
        overrides,
        matrix_state.resolve_room_aliases(list(overrides), runtime_paths),
        strict=False,
    ):
        if resolved_room_id == room_id:
            return overrides[override_key]

    return default_mode


def router_agents_for_room(
    agents: dict[str, AgentConfig],
    teams: dict[str, TeamConfig],
    room_id: str | None,
    runtime_paths: RuntimePaths,
) -> set[str]:
    """Return agents relevant for router mode resolution in one room context."""
    if room_id is None:
        return set(agents)

    router_agents: set[str] = set()
    for agent_name, agent_cfg in agents.items():
        if room_id in set(matrix_state.resolve_room_aliases(agent_cfg.rooms, runtime_paths)):
            router_agents.add(agent_name)
    for team_cfg in teams.values():
        if room_id not in set(matrix_state.resolve_room_aliases(team_cfg.rooms, runtime_paths)):
            continue
        router_agents.update(agent_name for agent_name in team_cfg.agents if agent_name in agents)
    return router_agents or set(agents)


def resolve_room_scoped_value[T](
    by_room: Mapping[str, T],
    room_id: str | None,
    runtime_paths: RuntimePaths,
) -> T | None:
    """Return the value ``by_room`` holds for one room under its Matrix room ID, or its persisted room key or alias."""
    if room_id is None or not by_room:
        return None
    if room_id in by_room:
        return by_room[room_id]
    room_alias = matrix_state.get_room_alias_from_id(room_id, runtime_paths)
    if room_alias and room_alias in by_room:
        return by_room[room_alias]
    for room in matrix_state.matrix_state_for_runtime(runtime_paths).rooms.values():
        if room.room_id == room_id and room.alias in by_room:
            return by_room[room.alias]
    return None


def resolve_authored_room_scoped_value[T](
    by_room: Mapping[str, T],
    room_ref: str,
    runtime_paths: RuntimePaths,
) -> T | None:
    """Resolve an authored room's override even before its managed room has been recorded."""
    room = _canonical_room_reference(room_ref, runtime_paths)
    if room.startswith("!"):
        return resolve_room_scoped_value(by_room, room, runtime_paths)
    # An unrecorded alias cannot change the identity of an already recorded key.
    if not is_managed_room_key(room) or (
        room != room_ref and matrix_state.get_room_id(room, runtime_paths) is not None
    ):
        return by_room.get(room_ref)
    # Before provisioning, anticipate the recorded key-before-alias precedence.
    alias = managed_room_alias(room, runtime_matrix_domain(runtime_paths), runtime_paths)
    return by_room.get(room, by_room.get(alias))
