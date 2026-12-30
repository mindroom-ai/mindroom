"""Canonical human requester identity resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from yaml import YAMLError

from mindroom.constants import ROUTER_AGENT_NAME, runtime_matrix_homeserver, runtime_mindroom_namespace
from mindroom.logging_config import get_logger
from mindroom.matrix.identity import (
    MatrixID,
    managed_account_key,
    managed_account_user_id,
    matrix_account_user_id,
    try_parse_historical_matrix_user_id,
)
from mindroom.matrix.state import matrix_state_for_runtime
from mindroom.matrix_identifiers import agent_username_localpart, extract_server_name_from_homeserver
from mindroom.private_storage.private_instance_identity_store import scan_private_instances_for_agent
from mindroom.tool_system.worker_routing import build_requester_execution_identity

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.state import MatrixState
    from mindroom.private_storage.private_instance_identity_store import PrivateInstance
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "INTERNAL_USER_ENTITY_NAME",
    "AgentInstanceListing",
    "IdentityMemo",
    "agent_execution_instances",
    "agent_instances",
    "canonical_human_requester_id",
    "discover_agent_instances",
    "equivalent_requester_ids",
    "is_access_checked_requester_id",
    "is_historical_managed_entity_id",
    "is_human_requester_id",
    "is_managed_entity_id",
    "is_persisted_managed_entity_id",
    "is_platform_administrator",
    "is_private_instance_requester_id",
    "managed_entity_user_ids",
    "memoized_entity_identities",
    "mindroom_user_id",
    "resolve_human_requester_alias",
    "runtime_matrix_domain",
]

logger = get_logger(__name__)
INTERNAL_USER_ENTITY_NAME = "user"
# How many input combinations one identity memo keeps, enough for the runtime's and the API's configs.
_IDENTITY_MEMO_LIMIT = 8
type IdentityMemo[T] = dict[tuple[object, ...], tuple[MatrixState, T]]
_MANAGED_ENTITY_IDS: IdentityMemo[frozenset[str]] = {}
_PERSISTED_MANAGED_ENTITY_IDS: IdentityMemo[frozenset[str]] = {}
_HISTORICAL_MANAGED_ENTITY_IDS: IdentityMemo[frozenset[str]] = {}


def runtime_matrix_domain(runtime_paths: RuntimePaths) -> str:
    """Return the Matrix domain for one runtime context."""
    return extract_server_name_from_homeserver(
        runtime_matrix_homeserver(runtime_paths),
        runtime_paths,
    )


def mindroom_user_id(config: Config, runtime_paths: RuntimePaths) -> str | None:
    """Return the configured internal user's persisted Matrix ID."""
    if config.mindroom_user is None:
        return None
    return managed_account_user_id(
        managed_account_key(INTERNAL_USER_ENTITY_NAME),
        runtime_matrix_domain(runtime_paths),
        runtime_paths,
    )


def is_managed_entity_id(
    user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Return whether one Matrix user ID is a configured router, agent, or team account."""
    return user_id in _managed_entity_ids(config, runtime_paths)


def is_persisted_managed_entity_id(
    user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Return whether one Matrix user ID matches a persisted/prepared router, agent, or team account.

    Unlike ``is_managed_entity_id``, never matches unconfigured synthetic generated usernames; use this
    for positive privilege grants such as ``include_bots`` exemptions.
    """
    return user_id in _persisted_managed_entity_ids(config, runtime_paths)


def is_historical_managed_entity_id(user_id: str, config: Config, runtime_paths: RuntimePaths) -> bool:
    """Recognize persisted bot accounts for denials only, including ones no longer configured."""

    def derive(domain: str, state: MatrixState) -> frozenset[str]:
        return frozenset(
            matrix_account_user_id(account, domain)
            for key, account in state.accounts.items()
            if key.startswith("agent_") and key != managed_account_key(INTERNAL_USER_ENTITY_NAME)
        )

    return user_id in memoized_entity_identities(_HISTORICAL_MANAGED_ENTITY_IDS, config, runtime_paths, derive)


def _persisted_managed_entity_ids(config: Config, runtime_paths: RuntimePaths) -> frozenset[str]:
    """Return ONLY persisted/prepared Matrix IDs of configured router, agent, and team accounts."""

    def derive(domain: str, state: MatrixState) -> frozenset[str]:
        user_ids: set[str] = set()
        for entity_name in [ROUTER_AGENT_NAME, *config.agents, *config.teams]:
            account = state.get_account(managed_account_key(entity_name))
            if account is not None:
                user_ids.add(matrix_account_user_id(account, domain))
        return frozenset(user_ids)

    return memoized_entity_identities(_PERSISTED_MANAGED_ENTITY_IDS, config, runtime_paths, derive)


def managed_entity_user_ids(
    entity_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> frozenset[str]:
    """Return persisted and generated Matrix user IDs for a configured agent or team (including team members)."""
    entity_names: set[str] = {entity_name}
    team_config = config.teams.get(entity_name)
    if team_config is not None:
        entity_names.update(team_config.agents)
    domain = runtime_matrix_domain(runtime_paths)
    state = matrix_state_for_runtime(runtime_paths)
    user_ids: set[str] = set()
    for name in entity_names:
        account = state.get_account(managed_account_key(name))
        if account is not None:
            user_ids.add(matrix_account_user_id(account, domain))
        if name != ROUTER_AGENT_NAME or account is not None:
            user_ids.add(MatrixID.from_username(agent_username_localpart(name, runtime_paths), domain).full_id)
    return frozenset(user_ids)


def memoized_entity_identities[T](
    memo: IdentityMemo[T],
    config: Config,
    runtime_paths: RuntimePaths,
    derive: Callable[[str, MatrixState], T],
) -> T:
    """Return ``derive(domain, state)`` for the configured entities, deriving it again only when an input changes.

    Every agent authorizes each message once per responder in the room, so deriving the entities' Matrix IDs on
    each check made a burst of messages cost the fourth power of the agent count.
    The inputs are the entity names, the domain, the namespace, whether an internal user is configured, and the
    persisted state, which ``matrix_state_for_runtime`` returns as one shared object until its file changes.
    """
    domain = runtime_matrix_domain(runtime_paths)
    state = matrix_state_for_runtime(runtime_paths, current_domain=domain)
    key = (
        domain,
        runtime_mindroom_namespace(runtime_paths),
        config.mindroom_user is not None,
        ROUTER_AGENT_NAME,
        *config.agents,
        *config.teams,
    )
    cached = memo.get(key)
    if cached is not None and cached[0] is state:
        return cached[1]
    value = derive(domain, state)
    if len(memo) >= _IDENTITY_MEMO_LIMIT:
        memo.clear()
    memo[key] = (state, value)
    return value


def _managed_entity_ids(config: Config, runtime_paths: RuntimePaths) -> frozenset[str]:
    """Return the persisted and the generated Matrix ID of every configured router, agent, and team.

    Not the owner's generated ID while no owner account is persisted: anyone may register that name.
    """

    def derive(domain: str, state: MatrixState) -> frozenset[str]:
        user_ids: set[str] = set()
        for entity_name in [ROUTER_AGENT_NAME, *config.agents, *config.teams]:
            account = state.get_account(managed_account_key(entity_name))
            if account is not None:
                user_ids.add(matrix_account_user_id(account, domain))
            elif entity_name == ROUTER_AGENT_NAME:
                continue
            user_ids.add(MatrixID.from_username(agent_username_localpart(entity_name, runtime_paths), domain).full_id)
        return frozenset(user_ids)

    return memoized_entity_identities(_MANAGED_ENTITY_IDS, config, runtime_paths, derive)


def is_human_requester_id(
    user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Return whether one Matrix user ID represents a human requester."""
    if user_id in config.bot_accounts or is_managed_entity_id(user_id, config, runtime_paths):
        return False
    if config.mindroom_user is None:
        return True
    domain = runtime_matrix_domain(runtime_paths)
    configured_internal_user_id = MatrixID.from_username(config.mindroom_user.username, domain).full_id
    return user_id not in {mindroom_user_id(config, runtime_paths), configured_internal_user_id}


def is_access_checked_requester_id(
    user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Return whether responder access applies to one requester: a human or a configured bot account."""
    return user_id in config.bot_accounts or is_human_requester_id(user_id, config, runtime_paths)


def resolve_human_requester_alias(
    user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> str:
    """Resolve a bridge alias only when both identities represent humans."""
    if not is_human_requester_id(user_id, config, runtime_paths):
        return user_id
    canonical_user_id = config.authorization.resolve_alias(user_id)
    if not is_human_requester_id(canonical_user_id, config, runtime_paths):
        return user_id
    return canonical_user_id


def is_private_instance_requester_id(user_id: str, config: Config, runtime_paths: RuntimePaths) -> bool:
    """Check that a private instance requester still routes to their own scope."""
    return (
        is_access_checked_requester_id(user_id, config, runtime_paths)
        and resolve_human_requester_alias(user_id, config, runtime_paths) == user_id
    )


def canonical_human_requester_id(user_id: str | None, config: Config, runtime_paths: RuntimePaths) -> str | None:
    """Resolve a human credential owner; never grant account access through a bot identity."""
    if user_id is None or not (parsed := try_parse_historical_matrix_user_id(user_id.strip())):
        return None
    if parsed.startswith("@:"):
        return None
    canonical = try_parse_historical_matrix_user_id(resolve_human_requester_alias(parsed, config, runtime_paths))
    if (
        canonical is None
        or canonical.startswith("@:")
        or not is_human_requester_id(canonical, config, runtime_paths)
        or any(is_historical_managed_entity_id(owner, config, runtime_paths) for owner in (parsed, canonical))
    ):
        return None
    return canonical


def is_platform_administrator(user_id: str, config: Config, runtime_paths: RuntimePaths) -> bool:
    """Return whether a requester has platform-wide administrative authority."""
    return resolve_human_requester_alias(user_id, config, runtime_paths) in config.administrators


def equivalent_requester_ids(
    user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> set[str]:
    """Return the resolved requester and its permitted human bridge aliases."""
    canonical_user_id = resolve_human_requester_alias(user_id, config, runtime_paths)
    return {
        canonical_user_id,
        *(
            alias
            for alias in config.authorization.aliases.get(canonical_user_id, ())
            if resolve_human_requester_alias(alias, config, runtime_paths) == canonical_user_id
        ),
    }


def agent_instances(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_names: Iterable[str],
) -> list[tuple[str, str | None]]:
    """Return ``(agent, None)`` for each shared agent and ``(agent, requester)`` for each private instance.

    Only the primary's copy of an owner record names a requester, so an instance worker code created is not listed.
    A requester now aliased to another ID is skipped, because ingress would route that requester to the other ID's
    instance, and so is an instance owned by one of MindRoom's own accounts, which may not own one.
    Exceptions that escape the scan or routing check propagate; diagnostics collected by the scan do not.
    """
    return _instances_or_raise(discover_agent_instances(config, runtime_paths, agent_names))


@dataclass(frozen=True)
class AgentInstanceListing:
    """Verified agent instances and the agents whose discovery should be retried."""

    instances: list[tuple[str, str | None]]
    incomplete_agents: frozenset[str]
    uncertain_scopes: frozenset[tuple[str, Path | None]]
    # Exceptions that escaped a scan or routing check, not the scan's ordinary per-entry diagnostics.
    errors: tuple[Exception, ...] = ()


def _instances_or_raise(listing: AgentInstanceListing) -> list[tuple[str, str | None]]:
    """Return verified instances unless a scan or routing check raised."""
    if listing.errors:
        raise listing.errors[0]
    return listing.instances


def discover_agent_instances(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_names: Iterable[str],
) -> AgentInstanceListing:
    """Find verified instances and identify which scopes discovery could not inspect."""
    instances: list[tuple[str, str | None]] = []
    incomplete_agents: set[str] = set()
    uncertain_scopes: set[tuple[str, Path | None]] = set()
    errors: list[Exception] = []
    for agent_name in agent_names:
        private = config.get_agent(agent_name).private
        if private is None:
            instances.append((agent_name, None))
            continue
        try:
            listing = scan_private_instances_for_agent(runtime_paths.storage_root, agent_name, private.per)
        except (OSError, ValueError, RuntimeError) as exc:
            incomplete_agents.add(agent_name)
            uncertain_scopes.add((agent_name, None))
            errors.append(exc)
            logger.warning("Could not scan private instances", agent=agent_name, error=str(exc))
            continue
        uncertain_scopes.update((agent_name, scope) for scope in listing.uncertain_scopes)
        if scan_errors := listing.errors:
            incomplete_agents.add(agent_name)
            logger.warning(
                "Private instance listing is incomplete",
                agent=agent_name,
                failures=len(scan_errors),
                error=str(scan_errors[0]),
            )
        requesters, routing_failures = _verified_requesters(agent_name, listing.instances, config, runtime_paths)
        if routing_failures:
            incomplete_agents.add(agent_name)
            uncertain_scopes.update((agent_name, scope) for scope, _ in routing_failures)
            errors.extend(exc for _, exc in routing_failures)
        instances.extend((agent_name, requester) for requester in requesters)
    return AgentInstanceListing(instances, frozenset(incomplete_agents), frozenset(uncertain_scopes), tuple(errors))


def _verified_requesters(
    agent_name: str,
    records: Iterable[PrivateInstance],
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[list[str], list[tuple[Path, Exception]]]:
    """Deduplicate owners that still route to their scope, without letting one failed check hide siblings."""
    requesters: set[str] = set()
    failures: list[tuple[Path, Exception]] = []
    for record in records:
        requester = record.requester_id
        if requester is None:
            continue
        try:
            if is_private_instance_requester_id(requester, config, runtime_paths):
                requesters.add(requester)
        except (OSError, ValueError, RuntimeError, YAMLError) as exc:
            # Discovery enumerates each observed leaf directly under its scope, even for normalized aliases.
            failures.append((record.scope_root.parent, exc))
            logger.warning("Could not verify private requester routing", agent=agent_name, error=str(exc))
    return sorted(requesters), failures


def agent_execution_instances(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_names: Iterable[str],
    *,
    on_incomplete: Callable[[], None] | None = None,
) -> Iterator[tuple[str, ToolExecutionIdentity | None]]:
    """Resolve verified instances for background work, optionally reporting incomplete discovery."""
    for agent_name in agent_names:
        try:
            listing = discover_agent_instances(config, runtime_paths, (agent_name,))
            for agent, requester in _instances_or_raise(listing):
                yield (
                    agent,
                    (
                        None
                        if requester is None
                        else build_requester_execution_identity(
                            agent_name=agent,
                            runtime_paths=runtime_paths,
                            requester_id=requester,
                        )
                    ),
                )
        except Exception as exc:
            logger.warning("Could not resolve agent instances for background work", agent=agent_name, error=str(exc))
            if on_incomplete is not None:
                on_incomplete()
        else:
            if listing.incomplete_agents and on_incomplete is not None:
                on_incomplete()
