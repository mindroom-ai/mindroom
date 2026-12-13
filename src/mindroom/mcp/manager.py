"""Runtime MCP session manager owned by the orchestrator."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from contextvars import Context
from dataclasses import asdict, dataclass
from time import monotonic
from typing import TYPE_CHECKING, Annotated, Any, NoReturn, Protocol, cast, runtime_checkable
from uuid import uuid4
from weakref import WeakValueDictionary

import mcp.types as mcp_types
from anyio import ClosedResourceError
from httpx2 import HTTPStatusError
from mcp import ClientSession
from mcp import MCPError as SdkMCPError
from pydantic import BaseModel, BeforeValidator, TypeAdapter

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.failure_text import failure_text
from mindroom.logging_config import get_logger
from mindroom.mcp.config import (
    MCPServerConfig,
    mcp_oauth_bridge_function_names,
    resolved_mcp_tool_prefix,
    validate_mcp_function_name,
)
from mindroom.mcp.errors import (
    MCPConnectionError,
    MCPError,
    MCPProtocolError,
    MCPTimeoutError,
    MCPToolCallError,
    MCPToolUnavailableError,
)
from mindroom.mcp.oauth import mcp_oauth_provider, mcp_oauth_provider_id
from mindroom.mcp.registry import mcp_tool_name
from mindroom.mcp.results import tool_value_from_call_result
from mindroom.mcp.transports import build_transport_handle
from mindroom.mcp.types import (
    MCPDiscoveredTool,
    MCPOAuthCredentialScope,
    MCPOAuthLeaseVersion,
    MCPServerCatalog,
    MCPServerState,
)
from mindroom.oauth.credential_lifecycle import (
    OAuthCredentialContext,
    load_oauth_credentials_snapshot,
    load_oauth_reset_connection_generation,
    oauth_credentials_usable,
    refresh_oauth_credentials_with_result,
    resolve_oauth_credential_context,
)
from mindroom.oauth.credential_store import OAuthCredentialUnreadableError, oauth_credentials_may_exist
from mindroom.oauth.providers import (
    OAuthConnectionRequired,
    OAuthProviderError,
    OAuthRefreshRejectedError,
    oauth_access_token_expires_soon,
)
from mindroom.oauth.service import (
    OAUTH_ACCESS_REJECTED_REASON,
    OAUTH_REFRESH_REJECTED_REASON,
    OAUTH_RESET_REQUIRED_REASON,
    oauth_connection_required,
)
from mindroom.tool_system.filters import tool_name_allowed

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping
    from typing import Self

    from mcp.client._transport import WriteStream
    from mcp.client.session import IncomingMessage, MessageHandlerFnT
    from mcp.shared.dispatcher import ProgressFnT
    from mcp.shared.message import ClientMessageMetadata, SessionMessage

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.tool_system.tool_function import ToolValue
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

    type _SessionStartupResult = tuple[ClientSession, MCPServerCatalog, WriteStream[SessionMessage]]

__all__ = ["MCPServerManager"]

logger = get_logger(__name__)

# The cap matches STARTUP_RETRY_MAX_DELAY_SECONDS so a recovered required server
# unblocks its dependent agents no slower than the bot-start retry loop did.
_DISCOVERY_RETRY_INITIAL_DELAY_SECONDS = 5.0
_DISCOVERY_RETRY_MAX_DELAY_SECONDS = 60.0
# Tool-change notifications refresh one server at most this often, because a server may send them at any rate
# and every changed catalog restarts the entities using it.
_STALE_REFRESH_MIN_INTERVAL_SECONDS = 60.0
# Bound request-local retries when concurrent credential or config publication keeps invalidating leases.
_MAX_REQUEST_STATE_RETRIES = 8
# Keep part of each graceful close budget available to drain cancellation.
_MAX_CLOSE_CANCEL_DRAIN_SECONDS = 0.1


def _bool_annotation(value: object) -> bool | None:
    return value if type(value) is bool else None


def _sanitize_tool_annotations(raw: object) -> object:
    """Discard non-boolean wire hints before the SDK's models can coerce them."""
    if not isinstance(raw, dict) or not isinstance(tools := raw.get("tools"), list):
        return raw
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(annotations := tool.get("annotations"), dict):
            continue
        for key in (
            "readOnlyHint",
            "read_only_hint",
            "destructiveHint",
            "destructive_hint",
            "idempotentHint",
            "idempotent_hint",
            "openWorldHint",
            "open_world_hint",
        ):
            if key in annotations:
                annotations[key] = _bool_annotation(annotations[key])
    return raw


_STRICT_TOOL_LIST = TypeAdapter(Annotated[mcp_types.ListToolsResult, BeforeValidator(_sanitize_tool_annotations)])


class _AnnotationSafeClientSession(ClientSession):
    """Keep SDK tool listing and schema caching, but do not coerce authorization hints."""

    async def send_request[ResultT: BaseModel](
        self,
        request: mcp_types.ClientRequest | mcp_types.Request[Any, Any],
        result_type: type[ResultT] | TypeAdapter[ResultT],
        request_read_timeout_seconds: float | None = None,
        metadata: ClientMessageMetadata | None = None,
        progress_callback: ProgressFnT | None = None,
    ) -> ResultT:
        """Use strict annotation parsing for tools/list without changing other requests."""
        if result_type is mcp_types.ListToolsResult:
            result_type = cast("TypeAdapter[ResultT]", _STRICT_TOOL_LIST)
        return await super().send_request(
            request,
            result_type,
            request_read_timeout_seconds,
            metadata,
            progress_callback,
        )


def _discovery_retry_delay_seconds(consecutive_failures: int) -> float:
    """Return the exponential-backoff delay before the next discovery retry."""
    # Clamp the exponent so a long outage cannot overflow float conversion.
    exponent = min(max(consecutive_failures - 1, 0), 10)
    return min(
        _DISCOVERY_RETRY_INITIAL_DELAY_SECONDS * 2**exponent,
        _DISCOVERY_RETRY_MAX_DELAY_SECONDS,
    )


def _refresh_wait_seconds(state: MCPServerState, retry_delay_seconds: float) -> float:
    """Return a retry's backoff, or the wait until the minimum interval after the last refresh ended."""
    if retry_delay_seconds > 0:
        return retry_delay_seconds
    return max(0.0, state.stale_refresh_not_before - monotonic())


def _healthy_approval_catalog(state: MCPServerState) -> MCPServerCatalog | None:
    # A refresh can consume the stale flag under this lock before publishing its new catalog.
    if (
        state.retired
        or state.stale
        or state.last_error is not None
        or state.lock.locked()
        or not _session_is_alive(state)
    ):
        return None
    return state.catalog


@runtime_checkable
class _CloneableWriteStream(Protocol):
    """Local memory stream operations supported by the built-in MCP transports."""

    def clone(self) -> Self: ...
    def close(self) -> None: ...


def _session_is_alive(state: MCPServerState) -> bool:
    owner_task = state.session_owner_task
    if not state.connected or state.session is None or (owner_task is not None and owner_task.done()):
        return False
    if isinstance(writer := state.session_write_stream, _CloneableWriteStream):
        # The SSE writer can close its channel while the owner and GET reader are still running.
        # Cloning checks the local channel without sending a message or accessing SDK internals.
        try:
            writer.clone().close()
        except ClosedResourceError:
            return False
    return True


def _oauth_lease_version(access_token: str, credential_generation: str) -> MCPOAuthLeaseVersion:
    token_hash = hashlib.sha256(access_token.encode("utf-8")).hexdigest()
    return MCPOAuthLeaseVersion(token_hash=token_hash, credential_generation=credential_generation)


def _request_session_needs_refresh(state: MCPServerState, *, refresh_stale: bool) -> bool:
    if state.catalog is None:
        return True
    if not _session_is_alive(state):
        return state.config.auto_reconnect
    return state.last_error is not None or (refresh_stale and state.stale)


def _fresh_recorded_error(error: MCPError) -> MCPError:
    """Return a same-type copy of one recorded failure for raising again.

    Re-raising the stored instance would append every raise site's frames to its traceback.
    """
    fresh = type(error).__new__(type(error), *error.args)
    fresh.__dict__.update(error.__dict__)
    return fresh


@dataclass(frozen=True)
class _MCPOAuthScopeKey:
    """Provider and credential scope shared across server config generations."""

    provider_id: str
    credential_scope: MCPOAuthCredentialScope


@dataclass(frozen=True)
class _MCPSessionKey:
    """Credential-scoped MCP session cache key."""

    server_id: str
    config_generation: int
    provider_id: str
    credential_scope: MCPOAuthCredentialScope

    @property
    def oauth_scope_key(self) -> _MCPOAuthScopeKey:
        """Return the provider and credential scope used by reset retirement."""
        return _MCPOAuthScopeKey(
            provider_id=self.provider_id,
            credential_scope=self.credential_scope,
        )


@dataclass(frozen=True)
class _MCPAuthorizationLease:
    """Authorization material and identity for one credential-scoped operation."""

    headers: Mapping[str, str]
    version: MCPOAuthLeaseVersion
    credential_context: OAuthCredentialContext
    session_key: _MCPSessionKey


class _MCPAuthorizationChangedError(RuntimeError):
    """Signal that an operation must reacquire authoritative authorization."""


class _MCPConfigurationChangedError(RuntimeError):
    """Signal that an operation resolved against a retired config generation."""


def _resolved_oauth_scope(
    worker_target: ResolvedWorkerTarget | None,
    *,
    provider_id: str,
) -> MCPOAuthCredentialScope:
    """Return the canonical credential scope used to key one MCP OAuth session."""
    if worker_target is None or worker_target.worker_scope is None:
        return MCPOAuthCredentialScope(worker_scope="unscoped", worker_key="global")
    worker_scope = worker_target.worker_scope
    identity = worker_target.execution_identity
    if worker_scope in {"user", "user_agent"} and (identity is None or not identity.requester_id):
        msg = f"MCP OAuth provider '{provider_id}' requires a requester identity"
        raise OAuthConnectionRequired(msg, provider_id=provider_id)
    worker_key = worker_target.worker_key
    if not worker_key:
        msg = f"MCP OAuth provider '{provider_id}' requires a complete credential target"
        raise OAuthConnectionRequired(msg, provider_id=provider_id)
    routing_agent_name = worker_target.routing_agent_name if worker_scope in {"shared", "user_agent"} else None
    if worker_scope in {"shared", "user_agent"} and not routing_agent_name:
        msg = f"MCP OAuth provider '{provider_id}' requires an agent identity"
        raise OAuthProviderError(msg)
    return MCPOAuthCredentialScope(
        worker_scope=worker_scope,
        worker_key=worker_key,
        requester_id=identity.requester_id if identity is not None and worker_scope in {"user", "user_agent"} else None,
        routing_agent_name=routing_agent_name,
    )


def _scope_has_configured_agent(config: Config, server_id: str, credential_scope: MCPOAuthCredentialScope) -> bool:
    """Return whether any configured agent can still reach ``server_id``'s OAuth session for ``credential_scope``."""
    tool_name = mcp_tool_name(server_id)
    worker_scope = credential_scope.worker_scope
    execution_scope = None if worker_scope == "unscoped" else worker_scope
    return any(
        config.agent_has_tool_at_execution_scope(agent_name, tool_name, execution_scope)
        and (worker_scope not in {"shared", "user_agent"} or credential_scope.routing_agent_name == agent_name)
        for agent_name in config.agents
    )


@dataclass(frozen=True, slots=True)
class _DiscoveryRejection:
    """One typed OAuth discovery rejection captured while state locks are held."""

    authorization_lease: _MCPAuthorizationLease
    connection_required: OAuthConnectionRequired
    cause: MCPError


class MCPServerManager:
    """Own one live MCP session per configured server."""

    def __init__(
        self,
        runtime_paths: RuntimePaths,
        *,
        on_catalog_change: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self.runtime_paths = runtime_paths
        self._states: dict[str, MCPServerState] = {}
        self._scoped_states: dict[_MCPSessionKey, MCPServerState] = {}
        self._retiring_states: dict[int, MCPServerState] = {}
        self._abandoned_session_owners: set[tuple[asyncio.Task[None], str, _MCPOAuthScopeKey | None]] = set()
        self._scope_retirement_locks: WeakValueDictionary[_MCPOAuthScopeKey, asyncio.Lock] = WeakValueDictionary()
        self._retired_scope_keys: set[_MCPOAuthScopeKey] = set()
        self._state_lifecycle_lock = asyncio.Lock()
        self._sync_lock = asyncio.Lock()
        self._on_catalog_change = on_catalog_change
        self._config: Config | None = None
        self._last_config_generation = 0
        self._shutdown = False
        self._shutdown_complete = asyncio.Event()

    def has_server(self, server_id: str) -> bool:
        """Return whether one configured server is tracked."""
        return server_id in self._states

    def failed_server_ids(self) -> set[str]:
        """Return servers that do not currently have a usable catalog."""
        return {
            server_id
            for server_id, state in self._states.items()
            if state.last_error is not None or (state.config.auth is None and state.catalog is None)
        }

    def failed_required_server_ids(self) -> set[str]:
        """Return failed servers configured to block dependent agent startup."""
        return {server_id for server_id in self.failed_server_ids() if self._states[server_id].config.required}

    def get_catalog(self, server_id: str) -> MCPServerCatalog:
        """Return the cached catalog for one server."""
        state = self._require_state(server_id)
        if state.last_error is not None:
            raise _fresh_recorded_error(state.last_error) from state.last_error
        if state.catalog is not None:
            return state.catalog
        msg = f"MCP server '{server_id}' is not connected"
        raise MCPConnectionError(server_id, msg)

    def is_configured_for(self, config: Config) -> bool:
        """Return whether this manager still owns the request's configuration."""
        return not self._shutdown and self._config == config

    def _require_expected_config(self, server_id: str, config: Config | None) -> None:
        if config is not None and not self.is_configured_for(config):
            msg = "MCP configuration changed; start a new request"
            raise MCPConnectionError(server_id, msg)

    async def sync_servers(self, config: Config, *, discover: bool = True) -> set[str]:
        """Reconcile live server sessions against the active config."""
        async with self._sync_lock:
            desired_servers = {
                server_id: server_config
                for server_id, server_config in config.mcp_servers.items()
                if server_config.enabled
            }
            retired_states = await self._publish_server_config(config, desired_servers)
            if retired_states is None:
                return set()
            await run_coroutine_until_complete(self._drain_retired_states(tuple(retired_states)))
            if not discover:
                return set()
            async with self._state_lifecycle_lock:
                if self._shutdown:
                    return set()
                desired_states = tuple(
                    (server_id, server_config, self._states.get(server_id))
                    for server_id, server_config in desired_servers.items()
                )
            changed_server_ids: set[str] = set()

            async def _sync_state(
                server_id: str,
                server_config: MCPServerConfig,
                state: MCPServerState | None,
            ) -> None:
                if state is None or state.retired:
                    return
                if server_config.auth is not None:
                    state.stale = False
                    return

                retry_pending = state.refresh_task is not None and not state.refresh_task.done()
                if (
                    (
                        state.catalog is None
                        or state.stale
                        or state.last_error is not None
                        or not _session_is_alive(state)
                    )
                    and not retry_pending
                    and await self._refresh_server_catalog(state, notify=False)
                ):
                    changed_server_ids.add(server_id)

            async with asyncio.TaskGroup() as sync_group:
                for server_id, server_config, state in desired_states:
                    sync_group.create_task(_sync_state(server_id, server_config, state))

            async with self._state_lifecycle_lock:
                if self._shutdown:
                    return set()
            changed_server_ids.difference_update(self.failed_server_ids())
            return changed_server_ids

    def _track_retiring_state(
        self,
        state: MCPServerState,
        retired_states: list[MCPServerState],
    ) -> None:
        """Detach one state into the manager-owned retirement set."""
        if state.retired:
            return
        state.retired = True
        self._retiring_states[id(state)] = state
        retired_states.append(state)

    def _retire_unreachable_scoped_states(
        self,
        config: Config,
        retired_states: list[MCPServerState],
    ) -> None:
        """Detach scoped OAuth states with no agent access in the published config."""
        for key, scoped_state in tuple(self._scoped_states.items()):
            if _scope_has_configured_agent(config, key.server_id, key.credential_scope):
                continue
            self._scoped_states.pop(key)
            self._track_retiring_state(scoped_state, retired_states)

    async def _publish_server_config(
        self,
        config: Config,
        desired_servers: Mapping[str, MCPServerConfig],
    ) -> list[MCPServerState] | None:
        """Atomically replace changed base generations and detach their scoped sessions."""
        retired_states: list[MCPServerState] = []
        previous_config = self._config
        requester_alias_policy_changed = previous_config is not None and (
            previous_config.authorization.aliases != config.authorization.aliases
        )

        async with self._state_lifecycle_lock:
            if self._shutdown:
                return None
            for server_id, state in tuple(self._states.items()):
                server_config = desired_servers.get(server_id)
                if (
                    server_config is not None
                    and state.config == server_config
                    and (state.config.auth is None or not requester_alias_policy_changed)
                ):
                    continue
                self._states.pop(server_id)
                self._track_retiring_state(state, retired_states)
                for key, scoped_state in tuple(self._scoped_states.items()):
                    if key.server_id == server_id:
                        self._scoped_states.pop(key)
                        self._track_retiring_state(scoped_state, retired_states)
            self._retire_unreachable_scoped_states(config, retired_states)
            for server_id, server_config in desired_servers.items():
                if server_id in self._states:
                    continue
                self._last_config_generation += 1
                provider_id = (
                    mcp_oauth_provider_id(server_id, server_config.auth) if server_config.auth is not None else None
                )
                self._states[server_id] = MCPServerState(
                    server_id=server_id,
                    config=server_config,
                    config_generation=self._last_config_generation,
                    oauth_provider_id=provider_id,
                )
            self._config = config
        return retired_states

    async def shutdown(self) -> None:
        """Close all tracked sessions and background refresh tasks."""
        async with self._state_lifecycle_lock:
            if self._shutdown:
                shutdown_complete = self._shutdown_complete
                shutdown_states: tuple[MCPServerState, ...] | None = None
            else:
                self._shutdown = True
                self._config = None
                shutdown_complete = self._shutdown_complete
                seen_state_ids: set[int] = set()
                captured_states: list[MCPServerState] = []
                for state in (
                    *self._states.values(),
                    *self._scoped_states.values(),
                    *self._retiring_states.values(),
                ):
                    if id(state) in seen_state_ids:
                        continue
                    seen_state_ids.add(id(state))
                    captured_states.append(state)
                shutdown_states = tuple(captured_states)
                for state in shutdown_states:
                    state.retired = True
        if shutdown_states is None:
            await shutdown_complete.wait()
            return
        await run_coroutine_until_complete(self._drain_shutdown_states(shutdown_states))

    async def _drain_shutdown_states(self, states: tuple[MCPServerState, ...]) -> None:
        """Drain every captured state before publishing terminal manager shutdown."""

        async def _drain_state(state: MCPServerState) -> None:
            try:
                await self._cancel_refresh_task(state)
            except (asyncio.CancelledError, Exception) as exc:
                logger.warning(
                    "MCP shutdown refresh cleanup failed",
                    server_id=state.server_id,
                    error_type=type(exc).__name__,
                )
            try:
                await self._disconnect_state_when_idle(state)
            except (asyncio.CancelledError, Exception) as exc:
                logger.warning(
                    "MCP shutdown session cleanup failed",
                    server_id=state.server_id,
                    error_type=type(exc).__name__,
                )

        try:
            async with asyncio.TaskGroup() as shutdown_group:
                for state in states:
                    shutdown_group.create_task(_drain_state(state))
        finally:
            async with self._state_lifecycle_lock:
                self._states.clear()
                self._scoped_states.clear()
                self._retiring_states.clear()
                self._scope_retirement_locks.clear()
                self._retired_scope_keys.clear()
                self._shutdown_complete.set()

    async def call_tool(
        self,
        server_id: str,
        remote_tool_name: str,
        arguments: dict[str, object],
        *,
        timeout_seconds: float | None = None,
        credentials_manager: CredentialsManager | None = None,
        worker_target: ResolvedWorkerTarget | None = None,
        include_tools: Collection[str] | None = None,
        exclude_tools: Collection[str] | None = None,
        expected_config: Config | None = None,
        before_dispatch: Callable[[], Awaitable[None]] | None = None,
    ) -> ToolValue:
        """Call one remote MCP tool, checking caller authority after preparation and queueing."""
        self._require_expected_config(server_id, expected_config)
        state = self._require_state(server_id)
        if state.config.auth is not None:
            for _attempt in range(_MAX_REQUEST_STATE_RETRIES):
                self._require_expected_config(server_id, expected_config)
                request_state, authorization_lease = await self._request_state_and_headers(
                    server_id,
                    credentials_manager=credentials_manager,
                    worker_target=worker_target,
                )
                self._require_expected_config(server_id, expected_config)
                try:
                    await self._prepare_request_session(request_state, authorization_lease=authorization_lease)
                    self._require_expected_config(server_id, expected_config)
                    return await self._call_tool_once_or_reconnect(
                        request_state,
                        remote_tool_name,
                        arguments,
                        timeout_seconds=timeout_seconds or request_state.config.call_timeout_seconds,
                        authorization_lease=authorization_lease,
                        include_tools=include_tools,
                        exclude_tools=exclude_tools,
                        before_dispatch=before_dispatch,
                    )
                except _MCPAuthorizationChangedError:
                    continue
            msg = f"MCP server '{server_id}' authorization changed repeatedly during tool dispatch"
            raise MCPConnectionError(server_id, msg)

        await self._prepare_request_session(state, refresh_stale=False)
        self._require_expected_config(server_id, expected_config)
        return await self._call_tool_once_or_reconnect(
            state,
            remote_tool_name,
            arguments,
            timeout_seconds=timeout_seconds or state.config.call_timeout_seconds,
            include_tools=include_tools,
            exclude_tools=exclude_tools,
            before_dispatch=before_dispatch,
        )

    async def get_request_catalog(
        self,
        server_id: str,
        *,
        credentials_manager: CredentialsManager | None,
        worker_target: ResolvedWorkerTarget | None,
        expected_config: Config | None = None,
    ) -> MCPServerCatalog:
        """Discover only the selected server, retaining OAuth credential scope."""
        self._require_expected_config(server_id, expected_config)
        base_state = self._require_state(server_id)
        if base_state.config.auth is None:
            await self._prepare_request_session(base_state)
            catalog = await self._request_catalog_with_lock(base_state)
            self._require_expected_config(server_id, expected_config)
            return catalog
        for _attempt in range(_MAX_REQUEST_STATE_RETRIES):
            self._require_expected_config(server_id, expected_config)
            state, authorization_lease = await self._request_state_and_headers(
                server_id,
                credentials_manager=credentials_manager,
                worker_target=worker_target,
            )
            try:
                await self._prepare_request_session(state, authorization_lease=authorization_lease)
                catalog = await self._request_catalog_with_lock(state, authorization_lease)
                self._require_expected_config(server_id, expected_config)
            except _MCPAuthorizationChangedError:
                continue
            except MCPError as exc:
                try:
                    rejection = await self._oauth_transport_rejection(state, authorization_lease, exc)
                except _MCPAuthorizationChangedError:
                    continue
                if rejection is None:
                    raise
                await run_coroutine_until_complete(
                    self._disconnect_rejected_oauth_scope_state(authorization_lease.session_key, state),
                )
                raise rejection from exc
            else:
                return catalog
        msg = f"MCP server '{server_id}' authorization changed repeatedly during catalog resolution"
        raise MCPConnectionError(server_id, msg)

    def cached_request_catalog(
        self,
        server_id: str,
        *,
        worker_target: ResolvedWorkerTarget | None,
    ) -> MCPServerCatalog | None:
        """Return an already-discovered worker-scoped catalog without network or credential I/O."""
        base_state = self._states.get(server_id)
        if base_state is None or base_state.config.auth is None:
            return None
        try:
            worker_target = self._oauth_credential_context(base_state, worker_target=worker_target).worker_target
        except OAuthConnectionRequired:
            return None
        provider_id = base_state.oauth_provider_id
        if base_state.retired or base_state.last_error is not None or provider_id is None:
            return None
        try:
            self._require_configured_oauth_target(base_state.server_id, worker_target)
            key = self._scope_session_key(base_state, worker_target, provider_id=provider_id)
        except (MCPConnectionError, OAuthProviderError):
            return None
        state = None if key.oauth_scope_key in self._retired_scope_keys else self._scoped_states.get(key)
        if state is None or state.retired or state.stale or state.last_error is not None:
            return None
        return state.catalog

    async def trusted_catalog_for_approval(
        self,
        server_id: str,
        *,
        expected_config: Config,
        worker_target: ResolvedWorkerTarget | None = None,
    ) -> MCPServerCatalog | None:
        """Read a current catalog for this server and OAuth lease, without connecting or refreshing."""
        if (
            self._shutdown
            or self._config is None
            or (expected_server := expected_config.mcp_servers.get(server_id)) is None
            or not expected_server.enabled
            or (base_state := self._states.get(server_id)) is None
            or base_state.retired
            or base_state.config != expected_server
            or base_state.last_error is not None
        ):
            return None
        if expected_server.auth is None:
            return _healthy_approval_catalog(base_state)

        return await self._oauth_catalog_for_approval(base_state, worker_target)

    async def _oauth_catalog_for_approval(
        self,
        base_state: MCPServerState,
        worker_target: ResolvedWorkerTarget | None,
    ) -> MCPServerCatalog | None:
        server_id = base_state.server_id
        try:
            context = self._oauth_credential_context(base_state, worker_target=worker_target)
            self._require_configured_oauth_target(server_id, context.worker_target)
            key = self._scope_session_key(base_state, context.worker_target, provider_id=context.provider.id)
        except (MCPConnectionError, OAuthProviderError, ValueError):
            return None
        scope_key = key.oauth_scope_key
        state = self._scoped_states.get(key)
        if (
            scope_key in self._retired_scope_keys
            or state is None
            or state.oauth_lease_version is None
            or _healthy_approval_catalog(state) is None
        ):
            return None

        try:
            if not await asyncio.to_thread(oauth_credentials_may_exist, context):
                return None
            snapshot = await load_oauth_credentials_snapshot(context)
            credentials = snapshot.credentials or {}
            token = credentials.get("token") or credentials.get("access_token")
            if (
                not isinstance(token, str)
                or not token
                or oauth_access_token_expires_soon(credentials)
                or not await asyncio.to_thread(
                    oauth_credentials_usable,
                    context.provider,
                    self.runtime_paths,
                    credentials,
                )
            ):
                return None
        except OAuthProviderError:
            return None
        current_lease = _oauth_lease_version(token, snapshot.generation)
        still_current = (
            not self._shutdown
            and self._states.get(server_id) is base_state
            and not base_state.retired
            and base_state.last_error is None
            and scope_key not in self._retired_scope_keys
            and self._scoped_states.get(key) is state
            and state.oauth_lease_version == current_lease
        )
        return _healthy_approval_catalog(state) if still_current else None

    @asynccontextmanager
    async def retire_oauth_scope_session(
        self,
        *,
        credential_context: OAuthCredentialContext,
        expected_connection_generation: str | None = None,
    ) -> AsyncIterator[None]:
        """Fence one provider credential lineage across every server config generation."""
        worker_target = credential_context.worker_target
        credential_scope = _resolved_oauth_scope(
            worker_target,
            provider_id=credential_context.provider.id,
        )
        scope_key = _MCPOAuthScopeKey(
            provider_id=credential_context.provider.id,
            credential_scope=credential_scope,
        )
        async with self._state_lifecycle_lock:
            retirement_lock = self._scope_retirement_locks.setdefault(scope_key, asyncio.Lock())
        async with retirement_lock:
            self._retired_scope_keys.add(scope_key)
            try:
                connection_generation = await load_oauth_reset_connection_generation(credential_context)
                if (
                    expected_connection_generation is not None
                    and connection_generation != expected_connection_generation
                ):
                    yield
                    return
                async with self._state_lifecycle_lock:
                    states: list[MCPServerState] = []
                    seen_state_ids: set[int] = set()
                    for key, state in tuple(self._scoped_states.items()):
                        if key.oauth_scope_key != scope_key:
                            continue
                        self._scoped_states.pop(key)
                        state.retired = True
                        self._retiring_states[id(state)] = state
                        states.append(state)
                        seen_state_ids.add(id(state))
                    for state in self._retiring_states.values():
                        if (
                            id(state) in seen_state_ids
                            or state.oauth_provider_id != scope_key.provider_id
                            or state.oauth_credential_scope != scope_key.credential_scope
                        ):
                            continue
                        state.retired = True
                        states.append(state)
                        seen_state_ids.add(id(state))
                await run_coroutine_until_complete(self._drain_retired_oauth_scope_states(tuple(states)))
                # Even a state detached by an earlier reset or reload may still own a transport with these credentials.
                for owner, server_id, owner_scope in self._abandoned_session_owners:
                    if owner_scope == scope_key and not owner.done():
                        msg = f"MCP server '{server_id}' still has a session owner after close timed out"
                        raise MCPTimeoutError(server_id, msg)
                yield
            finally:
                self._retired_scope_keys.discard(scope_key)

    def _oauth_credential_context(
        self,
        state: MCPServerState,
        *,
        worker_target: ResolvedWorkerTarget | None,
        credentials_manager: CredentialsManager | None = None,
    ) -> OAuthCredentialContext:
        return resolve_oauth_credential_context(
            mcp_oauth_provider(state.server_id, state.config),
            self.runtime_paths,
            credentials_manager or get_runtime_credentials_manager(self.runtime_paths),
            worker_target,
            config=self._config,
        )

    def _scope_session_key(
        self,
        state: MCPServerState,
        worker_target: ResolvedWorkerTarget | None,
        *,
        provider_id: str,
    ) -> _MCPSessionKey:
        credential_scope = _resolved_oauth_scope(
            worker_target,
            provider_id=provider_id,
        )
        return _MCPSessionKey(
            server_id=state.server_id,
            config_generation=state.config_generation,
            provider_id=provider_id,
            credential_scope=credential_scope,
        )

    def _require_configured_oauth_target(
        self,
        server_id: str,
        worker_target: ResolvedWorkerTarget | None,
    ) -> None:
        """Reject a stale toolkit whose agent, tool, or execution scope was reconfigured."""
        if worker_target is None or worker_target.routing_agent_name is None:
            return
        agent_name = worker_target.routing_agent_name
        config = self._config
        if config is not None and config.agent_has_tool_at_execution_scope(
            agent_name,
            mcp_tool_name(server_id),
            worker_target.worker_scope,
        ):
            return
        msg = f"MCP server '{server_id}' credential target is no longer configured"
        raise MCPConnectionError(server_id, msg)

    def _log_oauth_refresh_failure(
        self,
        state: MCPServerState,
        provider_id: str,
        exc: OAuthProviderError,
    ) -> None:
        has_refresh_token: bool | None = None
        expires_at: float | None = None
        if isinstance(exc, OAuthRefreshRejectedError):
            has_refresh_token = exc.refresh_had_token
            expires_at = exc.refresh_expires_at
        logger.warning(
            "MCP OAuth token refresh failed",
            provider_id=provider_id,
            server_id=state.server_id,
            has_refresh_token=has_refresh_token,
            expires_at=expires_at,
            error_type=type(exc).__name__,
            refresh_rejected=isinstance(exc, OAuthRefreshRejectedError),
        )

    @staticmethod
    def _oauth_refreshed_expires_at(credentials: Mapping[str, object]) -> float | None:
        expires_at = credentials.get("expires_at")
        if isinstance(expires_at, bool) or not isinstance(expires_at, int | float):
            return None
        return float(expires_at)

    async def _oauth_authorization_material(
        self,
        state: MCPServerState,
        *,
        credential_context: OAuthCredentialContext,
    ) -> tuple[str, str]:
        """Return the usable access token and exact committed credential generation."""
        context = credential_context
        provider = context.provider
        try:
            refresh_result = await refresh_oauth_credentials_with_result(context)
            credentials = refresh_result.credentials
        except OAuthCredentialUnreadableError as exc:
            logger.warning(
                "MCP OAuth credential store is unreadable",
                provider_id=provider.id,
                server_id=state.server_id,
            )
            raise await asyncio.to_thread(
                oauth_connection_required,
                context,
                reason=OAUTH_RESET_REQUIRED_REASON,
            ) from exc
        except OAuthProviderError as exc:
            self._log_oauth_refresh_failure(state, provider.id, exc)
            if isinstance(exc, OAuthRefreshRejectedError):
                raise await asyncio.to_thread(
                    oauth_connection_required,
                    context,
                    reason=OAUTH_REFRESH_REJECTED_REASON,
                ) from exc
            msg = f"MCP server '{state.server_id}' OAuth token refresh failed; retry shortly"
            raise MCPConnectionError(state.server_id, msg) from None
        if not oauth_credentials_usable(provider, self.runtime_paths, credentials):
            raise await asyncio.to_thread(oauth_connection_required, context)
        assert credentials is not None
        if refresh_result.refreshed:
            logger.info(
                "MCP OAuth token refreshed",
                provider_id=provider.id,
                server_id=state.server_id,
                expires_at=self._oauth_refreshed_expires_at(credentials),
            )
        token = credentials.get("token") or credentials.get("access_token")
        if not isinstance(token, str) or not token:
            raise await asyncio.to_thread(oauth_connection_required, context)
        return token, refresh_result.generation

    async def _request_state_and_headers(
        self,
        server_id: str,
        *,
        credentials_manager: CredentialsManager | None,
        worker_target: ResolvedWorkerTarget | None,
    ) -> tuple[MCPServerState, _MCPAuthorizationLease]:
        for _attempt in range(_MAX_REQUEST_STATE_RETRIES):
            try:
                return await self._request_state_and_headers_once(
                    server_id,
                    credentials_manager=credentials_manager,
                    worker_target=worker_target,
                )
            except _MCPConfigurationChangedError:
                continue
        msg = f"MCP server '{server_id}' configuration changed repeatedly during request resolution"
        raise MCPConnectionError(server_id, msg)

    async def _request_state_and_headers_once(
        self,
        server_id: str,
        *,
        credentials_manager: CredentialsManager | None,
        worker_target: ResolvedWorkerTarget | None,
    ) -> tuple[MCPServerState, _MCPAuthorizationLease]:
        """Resolve one credential-scoped session against an exact config generation."""
        base_state = self._require_state(server_id)
        if base_state.config.auth is None:
            msg = f"MCP server '{server_id}' is not OAuth-backed"
            raise MCPConnectionError(server_id, msg)
        if base_state.last_error is not None:
            raise _fresh_recorded_error(base_state.last_error) from base_state.last_error
        credential_context = self._oauth_credential_context(
            base_state,
            worker_target=worker_target,
            credentials_manager=credentials_manager,
        )
        worker_target = credential_context.worker_target
        key = self._scope_session_key(
            base_state,
            worker_target,
            provider_id=credential_context.provider.id,
        )
        scope_key = key.oauth_scope_key
        async with self._state_lifecycle_lock:
            if self._shutdown:
                msg = f"MCP server manager shut down while resolving '{server_id}'"
                raise MCPConnectionError(server_id, msg)
            if (
                self._states.get(server_id) is not base_state
                or base_state.config_generation != key.config_generation
                or base_state.oauth_provider_id != key.provider_id
                or base_state.retired
            ):
                raise _MCPConfigurationChangedError
            self._require_configured_oauth_target(server_id, worker_target)
            if scope_key in self._retired_scope_keys:
                raise oauth_connection_required(credential_context)
            state = self._scoped_states.get(key)
            if state is None:
                state = MCPServerState(
                    server_id=server_id,
                    config=base_state.config,
                    config_generation=key.config_generation,
                    oauth_provider_id=key.provider_id,
                    oauth_credential_scope=key.credential_scope,
                )
                self._scoped_states[key] = state

        try:
            async with state.lock:
                self._require_current_request_state(
                    key,
                    state,
                    credential_context=credential_context,
                )
                access_token, credential_generation = await self._oauth_authorization_material(
                    base_state,
                    credential_context=credential_context,
                )
                self._require_current_request_state(
                    key,
                    state,
                    credential_context=credential_context,
                )
                lease_version = _oauth_lease_version(access_token, credential_generation)
                if state.oauth_lease_version != lease_version:
                    async with state.call_lock.write():
                        await self._disconnect_state(state)
                        state.catalog = None
                        state.last_error = None
                        state.stale = True
                        state.oauth_lease_version = lease_version
        except (OAuthConnectionRequired, asyncio.CancelledError):
            await run_coroutine_until_complete(self._disconnect_rejected_oauth_scope_state(key, state))
            raise
        return state, _MCPAuthorizationLease(
            headers={"Authorization": f"Bearer {access_token}"},
            version=lease_version,
            credential_context=credential_context,
            session_key=key,
        )

    def _require_current_request_state(
        self,
        key: _MCPSessionKey,
        state: MCPServerState,
        *,
        credential_context: OAuthCredentialContext,
    ) -> None:
        """Distinguish reset retirement from ordinary config-generation replacement."""
        if key.oauth_scope_key in self._retired_scope_keys:
            raise oauth_connection_required(credential_context)
        if state.retired or self._scoped_states.get(key) is not state:
            raise _MCPConfigurationChangedError

    async def _disconnect_rejected_oauth_scope_state(
        self,
        key: _MCPSessionKey,
        state: MCPServerState,
    ) -> None:
        """Retire cached bearer state after credentials become unusable or rejected."""
        state.retired = True
        async with self._state_lifecycle_lock:
            if self._scoped_states.get(key) is state:
                self._scoped_states.pop(key)
            self._retiring_states[id(state)] = state
        drained = False
        try:
            async with state.call_lock.write():
                try:
                    await self._disconnect_state(state)
                except asyncio.CancelledError:
                    current_task = asyncio.current_task()
                    if current_task is not None and current_task.cancelling():
                        raise
                    logger.warning(
                        "MCP OAuth rejected-session disconnect failed",
                        server_id=state.server_id,
                        error_type="CancelledError",
                    )
                except Exception as exc:
                    logger.warning(
                        "MCP OAuth rejected-session disconnect failed",
                        server_id=state.server_id,
                        error_type=type(exc).__name__,
                    )
                finally:
                    state.catalog = None
                    state.last_error = None
                    state.stale = True
                    state.oauth_lease_version = None
            drained = True
        finally:
            if drained:
                async with self._state_lifecycle_lock:
                    self._retiring_states.pop(id(state), None)

    async def _call_tool_once_or_reconnect(
        self,
        state: MCPServerState,
        remote_tool_name: str,
        arguments: dict[str, object],
        *,
        timeout_seconds: float,
        authorization_lease: _MCPAuthorizationLease | None = None,
        include_tools: Collection[str] | None = None,
        exclude_tools: Collection[str] | None = None,
        before_dispatch: Callable[[], Awaitable[None]] | None = None,
    ) -> ToolValue:
        self._require_desired_oauth_lease(state, authorization_lease)
        self._require_active_state(state)
        await self._raise_if_oauth_transport_rejected(state, authorization_lease)
        refresh_revision = state.refresh_revision
        ambiguous_dispatch_error: MCPConnectionError | MCPTimeoutError | None = None
        try:
            return await self._call_tool_with_lock(
                state,
                remote_tool_name,
                arguments,
                timeout_seconds=timeout_seconds,
                authorization_lease=authorization_lease,
                include_tools=include_tools,
                exclude_tools=exclude_tools,
                before_dispatch=before_dispatch,
            )
        except (MCPConnectionError, MCPTimeoutError) as dispatch_error:
            if authorization_lease is not None:
                rejection = await self._post_dispatch_oauth_rejection(
                    state,
                    authorization_lease,
                    dispatch_error,
                )
                if rejection is not None:
                    await run_coroutine_until_complete(
                        self._disconnect_rejected_oauth_scope_state(
                            authorization_lease.session_key,
                            state,
                        ),
                    )
                    raise rejection from dispatch_error
            if isinstance(dispatch_error, MCPTimeoutError) and _session_is_alive(state):
                raise
            if state.last_error is not None or not state.config.auto_reconnect:
                raise
            ambiguous_dispatch_error = dispatch_error

        try:
            await self._refresh_server_catalog(
                state,
                notify=True,
                expected_refresh_revision=refresh_revision,
                authorization_lease=authorization_lease,
            )
        except _MCPAuthorizationChangedError as exc:
            msg = f"MCP server '{state.server_id}' authorization changed after remote dispatch; retry manually"
            raise MCPConnectionError(state.server_id, msg) from exc
        assert ambiguous_dispatch_error is not None
        msg = f"MCP server '{state.server_id}' remote call outcome is unknown; retry manually ({ambiguous_dispatch_error})"
        raise MCPConnectionError(state.server_id, msg) from ambiguous_dispatch_error

    async def _call_tool_with_lock(
        self,
        state: MCPServerState,
        remote_tool_name: str,
        arguments: dict[str, object],
        *,
        timeout_seconds: float,
        authorization_lease: _MCPAuthorizationLease | None = None,
        include_tools: Collection[str] | None = None,
        exclude_tools: Collection[str] | None = None,
        before_dispatch: Callable[[], Awaitable[None]] | None = None,
    ) -> ToolValue:
        # Attempt timings exclude initial connection setup and post-failure reconnects.
        started_at = monotonic()
        call_id = uuid4().hex
        acquired_at: float | None = None
        dispatched_at: float | None = None
        first_progress_at: float | None = None
        last_progress_at: float | None = None
        progress_count = 0
        outcome = "success"
        error_type: str | None = None

        async def record_progress(progress: float, total: float | None, message: str | None) -> None:
            # Keep only timing scalars: progress messages can contain tool input/output.
            nonlocal first_progress_at, last_progress_at, progress_count
            del progress, total, message
            last_progress_at = monotonic()
            if first_progress_at is None:
                first_progress_at = last_progress_at
            progress_count += 1

        try:
            async with state.semaphore, state.call_lock.read():
                acquired_at = monotonic()
                self._require_desired_oauth_lease(state, authorization_lease)
                self._require_active_state(state)
                if state.last_error is not None:
                    raise _fresh_recorded_error(state.last_error) from state.last_error  # noqa: TRY301 - record failure at the owning call boundary
                if before_dispatch is not None:
                    await before_dispatch()
                await self._validate_authoritative_oauth_lease(state, authorization_lease)
                self._require_session_oauth_lease(state, authorization_lease)
                if state.catalog is None or not _session_is_alive(state):
                    msg = f"MCP server '{state.server_id}' is not connected"
                    raise MCPConnectionError(state.server_id, msg)  # noqa: TRY301
                self._require_catalog_tool(
                    state,
                    remote_tool_name,
                    include_tools=include_tools,
                    exclude_tools=exclude_tools,
                )
                dispatched_at = monotonic()
                logger.info(
                    "MCP tool call dispatched",
                    server_id=state.server_id,
                    tool_name=remote_tool_name,
                    mcp_call_id=call_id,
                    timeout_seconds=timeout_seconds,
                    queue_wait_ms=(acquired_at - started_at) * 1000,
                    pre_dispatch_ms=(dispatched_at - acquired_at) * 1000,
                )
                return await self._call_tool_once(
                    state,
                    remote_tool_name,
                    arguments,
                    timeout_seconds=timeout_seconds,
                    progress_callback=record_progress,
                )
        except asyncio.CancelledError:
            outcome = "cancelled"
            error_type = "CancelledError"
            raise
        except Exception as exc:
            error_type = type(exc).__name__
            error_outcomes: dict[type[Exception], str] = {
                MCPToolCallError: "tool_error",
                MCPConnectionError: "connection_error",
                MCPTimeoutError: "timeout",
                MCPProtocolError: "protocol_error",
            }
            outcome = next(
                (label for error_class, label in error_outcomes.items() if isinstance(exc, error_class)),
                "error",
            )
            raise
        finally:
            finished_at = monotonic()
            queue_end = acquired_at if acquired_at is not None else finished_at
            pre_dispatch_end = dispatched_at if dispatched_at is not None else finished_at
            logger.info(
                "MCP tool call attempt finished",
                server_id=state.server_id,
                tool_name=remote_tool_name,
                mcp_call_id=call_id,
                timeout_seconds=timeout_seconds,
                queue_wait_ms=(queue_end - started_at) * 1000,
                pre_dispatch_ms=(pre_dispatch_end - acquired_at) * 1000 if acquired_at is not None else 0.0,
                remote_call_ms=(finished_at - dispatched_at) * 1000 if dispatched_at is not None else 0.0,
                attempt_total_ms=(finished_at - started_at) * 1000,
                dispatched=dispatched_at is not None,
                outcome=outcome,
                error_type=error_type,
                progress_count=progress_count,
                first_progress_ms=(first_progress_at - dispatched_at) * 1000
                if first_progress_at is not None and dispatched_at is not None
                else None,
                last_progress_ms=(last_progress_at - dispatched_at) * 1000
                if last_progress_at is not None and dispatched_at is not None
                else None,
            )

    async def _prepare_request_session(
        self,
        state: MCPServerState,
        *,
        authorization_lease: _MCPAuthorizationLease | None = None,
        refresh_stale: bool = True,
    ) -> None:
        """Discover or recover a session before request-time catalog use or dispatch."""
        if _request_session_needs_refresh(state, refresh_stale=refresh_stale):
            # A failed SSE POST can close the writer and latch a 401 that refresh would erase.
            await self._raise_if_oauth_transport_rejected(state, authorization_lease)
            await self._refresh_server_catalog(
                state,
                notify=False,
                authorization_lease=authorization_lease,
                request_refresh_stale=refresh_stale,
            )

    async def _request_catalog_with_lock(
        self,
        state: MCPServerState,
        authorization_lease: _MCPAuthorizationLease | None = None,
    ) -> MCPServerCatalog:
        """Return the live catalog while any connected authorization lease is current."""
        async with state.call_lock.read():
            self._require_desired_oauth_lease(state, authorization_lease)
            self._require_active_state(state)
            if state.last_error is not None:
                raise _fresh_recorded_error(state.last_error) from state.last_error
            await self._validate_authoritative_oauth_lease(state, authorization_lease)
            self._require_session_oauth_lease(state, authorization_lease)
            if state.catalog is not None and _session_is_alive(state):
                return state.catalog
            msg = f"MCP server '{state.server_id}' is not connected"
            raise MCPConnectionError(state.server_id, msg)

    async def _call_tool_once(
        self,
        state: MCPServerState,
        remote_tool_name: str,
        arguments: dict[str, object],
        *,
        timeout_seconds: float,
        progress_callback: ProgressFnT,
    ) -> ToolValue:
        session = state.session
        owner_task = state.session_owner_task
        if session is None or (owner_task is not None and owner_task.done()):
            msg = f"MCP server '{state.server_id}' is not connected"
            raise MCPConnectionError(state.server_id, msg)
        try:
            # The SDK keeps the context each request is sent from until the session's next message, and a
            # turn's contextvars hold its Agent and tools.
            call_task = asyncio.create_task(
                session.call_tool(
                    remote_tool_name,
                    arguments=arguments,
                    read_timeout_seconds=timeout_seconds,
                    progress_callback=progress_callback,
                ),
                context=Context(),
            )
            if owner_task is not None:
                cancel_call = True
                try:
                    done, _ = await asyncio.wait((call_task, owner_task), return_when=asyncio.FIRST_COMPLETED)
                    # Prefer the call's result if both tasks finished in the same loop turn.
                    cancel_call = call_task not in done
                finally:
                    if cancel_call:
                        call_task.cancel()
                        await asyncio.gather(call_task, return_exceptions=True)
                if cancel_call:
                    owner_error = owner_task.exception() if not owner_task.cancelled() else None
                    msg = f"MCP server '{state.server_id}' session owner exited during tool call"
                    if owner_error is not None:
                        msg = f"{msg}: {self._runtime_exception_message(owner_error)}"
                    raise MCPConnectionError(state.server_id, msg) from owner_error  # noqa: TRY301 - normalize SDK errors at one boundary
            result = await call_task
        except SdkMCPError as exc:
            self._raise_sdk_tool_error(state, remote_tool_name, timeout_seconds, exc)
        except Exception as exc:
            self._raise_runtime_exception(state.server_id, exc)
        try:
            return tool_value_from_call_result(state.server_id, result)
        except MCPToolCallError as exc:
            exc.input_schema = self._sent_input_schema(state, remote_tool_name)
            raise

    def _raise_sdk_tool_error(
        self,
        state: MCPServerState,
        remote_tool_name: str,
        timeout_seconds: float,
        exc: SdkMCPError,
    ) -> NoReturn:
        if exc.code == mcp_types.REQUEST_TIMEOUT:
            msg = (
                f"MCP tool call '{remote_tool_name}' timed out (limit {timeout_seconds:g}s); "
                "remote call outcome is unknown"
            )
            raise MCPTimeoutError(state.server_id, msg) from exc
        # Invalid params is always the server's own answer; the SDK raises other codes for transport failures too.
        if exc.code != mcp_types.INVALID_PARAMS:
            self._raise_runtime_exception(state.server_id, exc)
        msg = f"MCP error {exc.code}: {exc.message}"
        schema = self._sent_input_schema(state, remote_tool_name)
        raise MCPToolCallError(state.server_id, msg, input_schema=schema) from exc

    @staticmethod
    def _sent_input_schema(state: MCPServerState, remote_tool_name: str) -> dict[str, Any] | None:
        """Return the input schema a failed call was sent against, since the failure may be about its arguments."""
        tools = state.catalog.tools if state.catalog is not None else ()
        return next((tool.input_schema for tool in tools if tool.remote_name == remote_tool_name), None)

    async def _record_catalog_refresh_error(
        self,
        state: MCPServerState,
        authorization_lease: _MCPAuthorizationLease | None,
        error: MCPError,
    ) -> _DiscoveryRejection | None:
        """Record one refresh error and preserve a typed OAuth rejection for post-lock cleanup."""
        connection_required: OAuthConnectionRequired | None = None
        if authorization_lease is not None:
            try:
                connection_required = await self._oauth_transport_rejection(
                    state,
                    authorization_lease,
                    error,
                )
            except _MCPAuthorizationChangedError:
                await self._disconnect_state(state)
                raise
        await self._record_discovery_failure(state, error)
        if authorization_lease is None or connection_required is None:
            return None
        return _DiscoveryRejection(
            authorization_lease=authorization_lease,
            connection_required=connection_required,
            cause=error,
        )

    async def _refresh_server_catalog(
        self,
        state: MCPServerState,
        *,
        notify: bool,
        expected_refresh_revision: int | None = None,
        authorization_lease: _MCPAuthorizationLease | None = None,
        request_refresh_stale: bool | None = None,
    ) -> bool:
        """Refresh the catalog, rechecking the need under the state lock for request-driven refreshes."""
        self._require_desired_oauth_lease(state, authorization_lease)
        self._require_active_state(state)
        changed = False
        notify_catalog_hash: str | None = None
        discovery_rejection: _DiscoveryRejection | None = None
        async with state.lock:
            self._require_desired_oauth_lease(state, authorization_lease)
            self._require_active_state(state)
            if expected_refresh_revision is not None and state.refresh_revision != expected_refresh_revision:
                return False
            if request_refresh_stale is not None and not _request_session_needs_refresh(
                state,
                refresh_stale=request_refresh_stale,
            ):
                return False
            # Tool-list notifications already have a deferred refresh that will report the change.
            notify = notify or (
                request_refresh_stale is not None
                and authorization_lease is None
                and not _session_is_alive(state)
                and not state.stale
                and state.notified_catalog_hash is not None
            )
            state.refresh_revision += 1
            state.stale = False
            async with state.call_lock.write():
                previous_hash = state.catalog.catalog_hash if state.catalog is not None else None
                try:
                    await self._disconnect_state(state)
                except Exception as exc:
                    # Disconnect already detached the old session; OAuth retirement still fences abandoned owners.
                    logger.warning(
                        "MCP reconnect teardown failed; opening a new session",
                        server_id=state.server_id,
                        transport=state.config.transport,
                        error_type=type(exc).__name__,
                    )
                self._require_desired_oauth_lease(state, authorization_lease)
                try:
                    catalog = await self._connect_and_publish_catalog(state, authorization_lease=authorization_lease)
                except _MCPAuthorizationChangedError:
                    await self._disconnect_state(state)
                    raise
                except MCPError as exc:
                    discovery_rejection = await self._record_catalog_refresh_error(
                        state,
                        authorization_lease,
                        exc,
                    )
                    if discovery_rejection is None:
                        return False
                else:
                    state.consecutive_failures = 0
                    changed = previous_hash != catalog.catalog_hash
                    if state.notified_catalog_hash is None:
                        # Dependents first built from this catalog; a catalog lost to a failed refresh keeps its hash.
                        state.notified_catalog_hash = catalog.catalog_hash
                    # A refresh without notification may have published this catalog first, so also compare it with
                    # the catalog dependents last heard about.
                    if notify and (changed or catalog.catalog_hash != state.notified_catalog_hash):
                        notify_catalog_hash = catalog.catalog_hash
        await self._finish_catalog_refresh(
            state,
            notify_catalog_hash=notify_catalog_hash,
            discovery_rejection=discovery_rejection,
        )
        return changed

    async def _finish_catalog_refresh(
        self,
        state: MCPServerState,
        *,
        notify_catalog_hash: str | None,
        discovery_rejection: _DiscoveryRejection | None,
    ) -> None:
        """Finish refresh cleanup and notifications after state locks are released."""
        if discovery_rejection is not None:
            await run_coroutine_until_complete(
                self._disconnect_rejected_oauth_scope_state(
                    discovery_rejection.authorization_lease.session_key,
                    state,
                ),
            )
            raise discovery_rejection.connection_required from discovery_rejection.cause
        if notify_catalog_hash is not None and self._on_catalog_change is not None:
            state.notified_catalog_hash = notify_catalog_hash
            await self._on_catalog_change(state.server_id)
        if state.config.auth is None and state.stale and state.refresh_task is None and not self._shutdown:
            self._schedule_refresh_task(state)

    async def _connect_and_publish_catalog(
        self,
        state: MCPServerState,
        *,
        authorization_lease: _MCPAuthorizationLease | None,
    ) -> MCPServerCatalog:
        """Discover, revalidate, and atomically publish one candidate catalog."""
        await self._validate_authoritative_oauth_lease(state, authorization_lease)
        auth_headers = authorization_lease.headers if authorization_lease is not None else None
        catalog = await self._connect_and_discover(state, auth_headers=auth_headers)
        try:
            await self._validate_authoritative_oauth_lease(state, authorization_lease)
            self._require_desired_oauth_lease(state, authorization_lease)
            self._require_active_state(state)
            state.oauth_session_lease_version = authorization_lease.version if authorization_lease is not None else None
            state.catalog = catalog
            state.connected = True
            state.last_error = None
        except BaseException:
            try:
                await run_coroutine_until_complete(self._disconnect_state(state))
            except BaseException as close_error:
                logger.warning(
                    "MCP unpublished-session disconnect failed",
                    server_id=state.server_id,
                    error_type=type(close_error).__name__,
                )
            raise
        return catalog

    async def _record_discovery_failure(self, state: MCPServerState, error: MCPError) -> None:
        """Hide and drain one failed candidate while preserving its owning error."""
        try:
            await self._disconnect_state(state)
        except Exception as close_error:
            logger.warning(
                "MCP failed-session disconnect failed",
                server_id=state.server_id,
                error_type=type(close_error).__name__,
            )
        repeated_error = (
            state.consecutive_failures > 0 and state.last_error is not None and str(state.last_error) == str(error)
        )
        state.connected = False
        state.catalog = None
        state.consecutive_failures += 1
        state.last_error = error
        self._log_discovery_failure(state, error, repeated_error=repeated_error)
        if state.config.auth is None:
            self._schedule_refresh_task(
                state,
                delay_seconds=_discovery_retry_delay_seconds(state.consecutive_failures),
            )

    def _log_discovery_failure(
        self,
        state: MCPServerState,
        error: MCPError,
        *,
        repeated_error: bool,
    ) -> None:
        """Report one discovery failure without exposing credentials or transport internals."""
        log = logger.debug if repeated_error else logger.warning
        log(
            "MCP server discovery failed",
            server_id=state.server_id,
            transport=state.config.transport,
            error=str(error),
            required=state.config.required,
            affected_entities=sorted(self._entities_referencing_server(state.server_id)),
            consecutive_failures=state.consecutive_failures,
        )

    async def _connect_and_discover(
        self,
        state: MCPServerState,
        *,
        auth_headers: Mapping[str, str] | None = None,
    ) -> MCPServerCatalog:
        self._require_active_state(state)
        loop = asyncio.get_running_loop()
        ready: asyncio.Future[_SessionStartupResult] = loop.create_future()
        close_request: asyncio.Future[float] = loop.create_future()
        handle = build_transport_handle(
            state.server_id,
            state.config,
            self.runtime_paths,
            extra_headers=auth_headers,
            close_request=close_request,
        )
        state.oauth_transport_authorization_rejected = handle.authorization_rejected

        async def session_owner() -> None:
            # MCP/AnyIO session contexts must exit in the same task that entered them.
            exit_stack = AsyncExitStack()
            try:
                read_stream, write_stream = await exit_stack.enter_async_context(handle.opener())
                session = await exit_stack.enter_async_context(
                    _AnnotationSafeClientSession(
                        read_stream,
                        write_stream,
                        read_timeout_seconds=state.config.call_timeout_seconds,
                        message_handler=self._build_message_handler(state, close_request),
                    ),
                )
                initialize_result = await session.initialize()
                catalog = await self._discover_catalog(state.server_id, state.config, session, initialize_result)
                if not ready.done():
                    ready.set_result((session, catalog, write_stream))
                await asyncio.shield(close_request)
            except asyncio.CancelledError:
                if not ready.done():
                    ready.cancel()
                raise
            except BaseException as exc:
                if not ready.done():
                    ready.set_exception(exc)
                else:
                    logger.warning(
                        "MCP server session owner failed",
                        server_id=state.server_id,
                        transport=state.config.transport,
                        error_type=type(exc).__name__,
                    )
                raise
            finally:
                await exit_stack.aclose()

        # The session outlives the tool call that opens it, and a turn's contextvars hold its Agent and tools.
        owner_task = asyncio.create_task(session_owner(), name=f"mcp_session:{state.server_id}", context=Context())
        state.session_owner_task, state.session_close_request = owner_task, close_request

        try:
            session, catalog, write_stream = await asyncio.wait_for(
                asyncio.shield(ready),
                timeout=state.config.startup_timeout_seconds,
            )
        except BaseException as exc:
            await self._cancel_failed_startup(state, owner_task, ready, close_request)
            if not isinstance(exc, Exception):
                raise
            if isinstance(exc, TimeoutError):
                msg = f"MCP startup timed out after {state.config.startup_timeout_seconds} seconds"
                raise MCPTimeoutError(state.server_id, msg) from exc
            self._raise_runtime_exception(state.server_id, exc)

        state.session, state.session_write_stream = session, write_stream
        logger.info(
            "MCP server connected",
            server_id=state.server_id,
            transport=state.config.transport,
            tool_count=len(catalog.tools),
        )
        return catalog

    async def _cancel_failed_startup(
        self,
        state: MCPServerState,
        owner_task: asyncio.Task[None],
        ready: asyncio.Future[_SessionStartupResult],
        close_request: asyncio.Future[float],
    ) -> None:
        state.session_owner_task = state.session_close_request = None
        ready.cancel()
        with suppress(asyncio.CancelledError):
            ready.exception()
        deadline = asyncio.get_running_loop().time() + state.config.close_timeout_seconds
        close_request.set_result(deadline)
        with suppress(MCPTimeoutError):
            await self._cancel_session_owner_task(state, owner_task, deadline=deadline, phase="startup")

    async def _discover_catalog(
        self,
        server_id: str,
        server_config: MCPServerConfig,
        session: ClientSession,
        initialize_result: mcp_types.InitializeResult,
    ) -> MCPServerCatalog:
        discovered_tools: list[mcp_types.Tool] = []
        cursor: str | None = None
        while True:
            result = await session.list_tools(
                params=mcp_types.PaginatedRequestParams(cursor=cursor) if cursor is not None else None,
            )
            discovered_tools.extend(result.tools)
            cursor = result.next_cursor
            if cursor is None:
                break

        tool_prefix = resolved_mcp_tool_prefix(server_id, server_config)
        include_tools = set(server_config.include_tools)
        exclude_tools = set(server_config.exclude_tools)
        filtered_tools: list[MCPDiscoveredTool] = []
        # An OAuth server's toolkit also offers its connection bridge under the same prefix.
        function_names = set(mcp_oauth_bridge_function_names(server_id, server_config)) if server_config.auth else set()
        for tool in discovered_tools:
            if not tool_name_allowed(
                tool.name,
                include=include_tools or None,
                exclude=exclude_tools or None,
            ):
                continue
            try:
                function_name = validate_mcp_function_name(
                    f"{tool_prefix}_{tool.name}",
                    subject=f"MCP function name for server '{server_id}'",
                )
            except ValueError as exc:
                raise MCPProtocolError(server_id, str(exc)) from exc
            if function_name in function_names:
                msg = f"MCP server '{server_id}' exposes duplicate function name '{function_name}'"
                raise MCPProtocolError(server_id, msg)
            function_names.add(function_name)
            annotations = tool.annotations
            filtered_tools.append(
                MCPDiscoveredTool(
                    remote_name=tool.name,
                    function_name=function_name,
                    description=tool.description,
                    input_schema=tool.input_schema,
                    output_schema=tool.output_schema,
                    title=tool.title or (annotations.title if annotations is not None else None),
                    read_only_hint=_bool_annotation(annotations.read_only_hint if annotations is not None else None),
                    destructive_hint=_bool_annotation(
                        annotations.destructive_hint if annotations is not None else None,
                    ),
                    idempotent_hint=_bool_annotation(annotations.idempotent_hint if annotations is not None else None),
                    open_world_hint=_bool_annotation(annotations.open_world_hint if annotations is not None else None),
                ),
            )

        catalog_payload = [asdict(tool) for tool in filtered_tools]
        catalog_hash = hashlib.sha256(json.dumps(catalog_payload, sort_keys=True).encode("utf-8")).hexdigest()
        return MCPServerCatalog(
            server_id=server_id,
            tool_name=mcp_tool_name(server_id),
            tool_prefix=tool_prefix,
            tools=tuple(filtered_tools),
            instructions=initialize_result.instructions,
            catalog_hash=catalog_hash,
        )

    def _build_message_handler(self, state: MCPServerState, close_request: asyncio.Future[float]) -> MessageHandlerFnT:
        async def handle_message(message: IncomingMessage) -> None:
            if state.retired or state.session_close_request is not close_request:
                return
            if isinstance(message, Exception):
                logger.warning(
                    "MCP server emitted message handler exception",
                    server_id=state.server_id,
                    error=str(message),
                )
                return
            if not isinstance(message, mcp_types.ToolListChangedNotification):
                return
            state.stale = True
            if state.config.auth is None:
                self._schedule_refresh_task(state)

        return handle_message

    def _entities_referencing_server(self, server_id: str) -> set[str]:
        """Return configured entities whose tools reference one MCP server."""
        config = self._config
        if config is None:
            return set()
        return config.get_entities_referencing_tools({mcp_tool_name(server_id)})

    def _schedule_refresh_task(self, state: MCPServerState, *, delay_seconds: float = 0.0) -> None:
        if self._shutdown or state.retired or state.config.auth is not None:
            return
        existing_task = state.refresh_task
        if existing_task is not None and not existing_task.done() and existing_task is not asyncio.current_task():
            return
        wait_seconds = _refresh_wait_seconds(state, delay_seconds)

        async def refresh() -> None:
            current_task = asyncio.current_task()
            cancelled = False
            try:
                if wait_seconds > 0:
                    await asyncio.sleep(wait_seconds)
                changed = await self._refresh_server_catalog(state, notify=True)
                if changed:
                    logger.info(
                        "MCP server catalog changed",
                        server_id=state.server_id,
                        transport=state.config.transport,
                    )
            except asyncio.CancelledError:
                cancelled = True
                raise
            except Exception as exc:
                logger.warning(
                    "MCP server catalog refresh failed",
                    server_id=state.server_id,
                    transport=state.config.transport,
                    error=str(exc),
                )
            finally:
                # Waiting for running calls can delay a refresh long after it was scheduled, so space the next
                # one from this end.
                state.stale_refresh_not_before = monotonic() + _STALE_REFRESH_MIN_INTERVAL_SECONDS
                # A failed refresh schedules its own backoff retry from within this
                # task, so only clear or reschedule when no replacement exists.
                if state.refresh_task is current_task:
                    state.refresh_task = None
                    if state.stale and not cancelled:
                        self._schedule_refresh_task(state)

        # A retry can be scheduled from inside a turn and must not keep that turn alive while it waits.
        state.refresh_task = asyncio.create_task(
            refresh(),
            name=f"mcp_catalog_refresh:{state.server_id}",
            context=Context(),
        )

    async def _drain_retired_states(self, states: tuple[MCPServerState, ...]) -> None:
        """Close atomically detached config generations outside the lifecycle mutex."""
        for state in states:
            try:
                await self._cancel_refresh_task(state)
            except (asyncio.CancelledError, Exception) as exc:
                logger.warning(
                    "MCP retired-state refresh cleanup failed",
                    server_id=state.server_id,
                    error_type=type(exc).__name__,
                )
            try:
                async with state.lock:
                    await self._disconnect_state_when_idle(state)
            except (asyncio.CancelledError, Exception) as exc:
                logger.warning(
                    "MCP retired-state session cleanup failed",
                    server_id=state.server_id,
                    error_type=type(exc).__name__,
                )
            async with self._state_lifecycle_lock:
                self._retiring_states.pop(id(state), None)

    async def _drain_retired_oauth_scope_states(self, states: tuple[MCPServerState, ...]) -> None:
        """Close credential-scoped states before reset, failing closed on teardown errors."""
        first_error: BaseException | None = None
        first_error_state: MCPServerState | None = None
        for state in states:
            cleanup_failed = False
            try:
                await self._cancel_refresh_task(state)
            except (asyncio.CancelledError, Exception) as exc:
                cleanup_failed = True
                first_error = first_error or exc
                first_error_state = first_error_state or state
                logger.warning(
                    "MCP credential-scope refresh cleanup failed",
                    server_id=state.server_id,
                    error_type=type(exc).__name__,
                )
            try:
                async with state.lock:
                    await self._disconnect_state_when_idle(state)
            except (asyncio.CancelledError, Exception) as exc:
                cleanup_failed = True
                first_error = first_error or exc
                first_error_state = first_error_state or state
                logger.warning(
                    "MCP credential-scope session cleanup failed",
                    server_id=state.server_id,
                    error_type=type(exc).__name__,
                )
            if not cleanup_failed:
                async with self._state_lifecycle_lock:
                    self._retiring_states.pop(id(state), None)
        if first_error is not None:
            if isinstance(first_error, asyncio.CancelledError | MCPError):
                raise first_error
            assert first_error_state is not None
            msg = f"MCP credential-scope session cleanup failed for server '{first_error_state.server_id}'"
            raise MCPConnectionError(first_error_state.server_id, msg) from first_error

    @staticmethod
    async def _cancel_refresh_task(state: MCPServerState) -> None:
        task = state.refresh_task
        if task is None:
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if state.refresh_task is task:
            state.refresh_task = None

    async def _disconnect_state_when_idle(self, state: MCPServerState) -> None:
        async with state.call_lock.write():
            await self._disconnect_state(state)

    async def _disconnect_state(self, state: MCPServerState) -> None:
        owner_task = state.session_owner_task
        close_request = state.session_close_request
        state.session_owner_task = None
        state.session_close_request = None
        if state.connected:
            logger.info("MCP server disconnected", server_id=state.server_id, transport=state.config.transport)
        state.session, state.session_write_stream = None, None
        state.connected = False
        state.oauth_session_lease_version = None
        state.oauth_transport_authorization_rejected = None
        if owner_task is None:
            return
        if owner_task.done():
            # A finished owner has already unwound its transport; its old error is not a teardown failure.
            if not owner_task.cancelled() and (owner_error := owner_task.exception()) is not None:
                logger.warning(
                    "MCP session owner failed before disconnect",
                    server_id=state.server_id,
                    transport=state.config.transport,
                    error_type=type(owner_error).__name__,
                )
            return

        loop = asyncio.get_running_loop()
        budget = state.config.close_timeout_seconds
        deadline = loop.time() + budget
        if close_request is None:
            await self._cancel_session_owner_task(state, owner_task, deadline=deadline, phase="disconnect")
            msg = f"MCP server '{state.server_id}' session owner is missing close request"
            raise RuntimeError(msg)
        if not close_request.done():
            close_request.set_result(deadline)
        cancel_drain = min(_MAX_CLOSE_CANCEL_DRAIN_SECONDS, budget / 5)
        try:
            done, _ = await asyncio.wait((owner_task,), timeout=max(0.0, deadline - cancel_drain - loop.time()))
        except asyncio.CancelledError:
            with suppress(MCPTimeoutError):
                await self._cancel_session_owner_task(state, owner_task, deadline=deadline, phase="disconnect")
            raise
        if done:
            owner_task.result()
            return
        await self._cancel_session_owner_task(state, owner_task, deadline=deadline, phase="disconnect")
        if not owner_task.cancelled():
            owner_task.result()

    async def _cancel_session_owner_task(
        self,
        state: MCPServerState,
        owner_task: asyncio.Task[None],
        *,
        deadline: float,
        phase: str,
    ) -> None:
        """Cancel and drain a session owner without letting it keep the caller past the deadline."""
        owner_task.cancel()
        try:
            await asyncio.wait((owner_task,), timeout=max(0.0, deadline - asyncio.get_running_loop().time()))
        finally:
            if not owner_task.done():
                self._retain_abandoned_session_owner(state, owner_task, phase=phase)
            elif not owner_task.cancelled():
                owner_task.exception()
        if not owner_task.done():
            msg = f"MCP server '{state.server_id}' close timed out"
            raise MCPTimeoutError(state.server_id, msg)

    def _retain_abandoned_session_owner(
        self,
        state: MCPServerState,
        owner_task: asyncio.Task[None],
        *,
        phase: str,
    ) -> None:
        scope = None
        if state.oauth_provider_id is not None and state.oauth_credential_scope is not None:
            scope = _MCPOAuthScopeKey(state.oauth_provider_id, state.oauth_credential_scope)
        entry = (owner_task, state.server_id, scope)
        self._abandoned_session_owners.add(entry)

        def finished(task: asyncio.Task[None]) -> None:
            self._abandoned_session_owners.discard(entry)
            if not task.cancelled():
                task.exception()

        owner_task.add_done_callback(finished, context=Context())
        logger.warning(
            "MCP session owner did not close",
            server_id=state.server_id,
            transport=state.config.transport,
            phase=phase,
        )

    def _require_state(self, server_id: str) -> MCPServerState:
        state = self._states.get(server_id)
        if state is None:
            msg = f"Unknown MCP server '{server_id}'"
            raise KeyError(msg)
        return state

    def _require_catalog_tool(
        self,
        state: MCPServerState,
        remote_tool_name: str,
        *,
        include_tools: Collection[str] | None,
        exclude_tools: Collection[str] | None,
    ) -> None:
        self._require_active_state(state)
        catalog = state.catalog
        if catalog is None:
            msg = f"MCP server '{state.server_id}' is not connected"
            raise MCPConnectionError(state.server_id, msg)
        included = set(include_tools or ())
        excluded = set(exclude_tools or ())
        available_tools = tuple(
            sorted(
                tool.remote_name
                for tool in catalog.tools
                if tool_name_allowed(
                    tool.remote_name,
                    include=included or None,
                    exclude=excluded or None,
                )
            ),
        )
        if remote_tool_name not in available_tools:
            raise MCPToolUnavailableError(state.server_id, remote_tool_name, available_tools)

    def _require_desired_oauth_lease(
        self,
        state: MCPServerState,
        authorization_lease: _MCPAuthorizationLease | None,
    ) -> None:
        if state.config.auth is not None and authorization_lease is None:
            raise _MCPAuthorizationChangedError
        if authorization_lease is not None and (
            state.retired
            or state.oauth_lease_version != authorization_lease.version
            or state.config_generation != authorization_lease.session_key.config_generation
            or state.oauth_provider_id != authorization_lease.session_key.provider_id
            or state.oauth_credential_scope != authorization_lease.session_key.credential_scope
            or self._scoped_states.get(authorization_lease.session_key) is not state
            or authorization_lease.session_key.oauth_scope_key in self._retired_scope_keys
        ):
            raise _MCPAuthorizationChangedError

    def _require_session_oauth_lease(
        self,
        state: MCPServerState,
        authorization_lease: _MCPAuthorizationLease | None,
    ) -> None:
        self._require_desired_oauth_lease(state, authorization_lease)
        if authorization_lease is not None and (state.oauth_session_lease_version != authorization_lease.version):
            raise _MCPAuthorizationChangedError

    async def _validate_authoritative_oauth_lease(
        self,
        state: MCPServerState,
        authorization_lease: _MCPAuthorizationLease | None,
    ) -> None:
        """Revalidate durable authorization immediately before publication or remote use."""
        if authorization_lease is None:
            return
        self._require_desired_oauth_lease(state, authorization_lease)
        try:
            snapshot = await load_oauth_credentials_snapshot(authorization_lease.credential_context)
        except OAuthProviderError as exc:
            raise _MCPAuthorizationChangedError from exc
        self._require_desired_oauth_lease(state, authorization_lease)
        credentials = snapshot.credentials or {}
        access_token = credentials.get("token") or credentials.get("access_token")
        if not isinstance(access_token, str):
            raise _MCPAuthorizationChangedError
        authoritative_version = _oauth_lease_version(access_token, snapshot.generation)
        if authoritative_version != authorization_lease.version:
            raise _MCPAuthorizationChangedError

    @staticmethod
    def _require_active_state(state: MCPServerState) -> None:
        if state.retired:
            msg = f"MCP server '{state.server_id}' credential-scope session generation is retired"
            raise MCPConnectionError(state.server_id, msg)

    @classmethod
    def _runtime_exception_message(cls, exc: BaseException) -> str:
        if isinstance(exc, BaseExceptionGroup):
            nested_text = "; ".join(cls._runtime_exception_message(nested) for nested in exc.exceptions)
            return f"{exc.message}: {nested_text}"
        return failure_text(exc)

    async def _oauth_transport_rejection(
        self,
        state: MCPServerState,
        authorization_lease: _MCPAuthorizationLease,
        exc: BaseException | None = None,
    ) -> OAuthConnectionRequired | None:
        """Return reconnect-required only for a same-generation structured bearer rejection."""
        rejected = (
            state.oauth_transport_authorization_rejected is not None and state.oauth_transport_authorization_rejected()
        ) or (exc is not None and self._runtime_exception_has_http_status(exc, 401))
        if not rejected:
            return None
        await self._validate_authoritative_oauth_lease(state, authorization_lease)
        return oauth_connection_required(
            authorization_lease.credential_context,
            reason=OAUTH_ACCESS_REJECTED_REASON,
        )

    async def _raise_if_oauth_transport_rejected(
        self,
        state: MCPServerState,
        authorization_lease: _MCPAuthorizationLease | None,
    ) -> None:
        if authorization_lease is None:
            return
        rejection = await self._oauth_transport_rejection(state, authorization_lease)
        if rejection is not None:
            await run_coroutine_until_complete(
                self._disconnect_rejected_oauth_scope_state(authorization_lease.session_key, state),
            )
            raise rejection

    async def _post_dispatch_oauth_rejection(
        self,
        state: MCPServerState,
        authorization_lease: _MCPAuthorizationLease,
        dispatch_error: MCPConnectionError | MCPTimeoutError,
    ) -> OAuthConnectionRequired | None:
        """Classify bearer rejection without replaying after authorization drift."""
        try:
            return await self._oauth_transport_rejection(
                state,
                authorization_lease,
                dispatch_error,
            )
        except _MCPAuthorizationChangedError as exc:
            msg = f"MCP server '{state.server_id}' authorization changed after remote dispatch; retry manually"
            raise MCPConnectionError(state.server_id, msg) from exc

    @classmethod
    def _runtime_exception_has_http_status(cls, exc: BaseException, status_code: int) -> bool:
        """Return whether a nested structured transport failure carries one HTTP status."""
        if isinstance(exc, HTTPStatusError) and exc.response.status_code == status_code:
            return True
        if isinstance(exc, BaseExceptionGroup) and any(
            cls._runtime_exception_has_http_status(nested, status_code) for nested in exc.exceptions
        ):
            return True
        cause = exc.__cause__
        return cause is not None and cls._runtime_exception_has_http_status(cause, status_code)

    def _raise_runtime_exception(self, server_id: str, exc: Exception) -> NoReturn:
        """Raise ``exc`` as an MCP error: itself when it is one, so its cause chain never loops, else one caused by it."""
        if isinstance(exc, MCPError):
            raise exc
        message = self._runtime_exception_message(exc)
        if isinstance(exc, TimeoutError | asyncio.TimeoutError) or (
            isinstance(exc, SdkMCPError) and exc.code == mcp_types.REQUEST_TIMEOUT
        ):
            raise MCPTimeoutError(server_id, f"MCP operation timed out: {message}") from exc
        raise MCPConnectionError(server_id, f"MCP operation failed: {message}") from exc
