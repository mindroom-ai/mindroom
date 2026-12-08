"""Serialized ownership of MindRoom-managed OAuth credentials."""

from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
from concurrent.futures import Future as ConcurrentFuture
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, NoReturn, cast

import httpx
import httpx2
from requests import exceptions as requests_exceptions

from mindroom.background_tasks import run_coroutine_until_complete, wait_for_future_until_complete
from mindroom.logging_config import get_logger
from mindroom.oauth.credential_store import (
    OAuthCredentialTransaction,
    OAuthCredentialUnreadableError,
    oauth_credential_reader,
    oauth_credential_transaction,
    oauth_credentials_may_exist,
)
from mindroom.oauth.providers import (
    OAuthAccessVerificationContext,
    OAuthAccessVerificationResult,
    OAuthClaimValidationError,
    OAuthProviderError,
    OAuthRefreshRejectedError,
    OAuthTokenEndpointChangedError,
    OAuthTokenResponseBodyError,
    OAuthTokenResult,
    OAuthUserFacingError,
    is_terminal_oauth_refresh_error_code,
)
from mindroom.requester_identity import resolve_human_requester_alias
from mindroom.tool_system.worker_routing import resolve_worker_target

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Coroutine, Iterator, Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.oauth.providers import OAuthClientConfig, OAuthProvider
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, ToolExecutionIdentity, WorkerScope

__all__ = [
    "OAuthCredentialConflictError",
    "OAuthCredentialContext",
    "OAuthCredentialsRefreshResult",
    "OAuthCredentialsSnapshot",
    "OAuthCredentialsStatus",
    "OAuthGroupConnectResult",
    "OAuthGroupMember",
    "OAuthGroupSkipReason",
    "exchange_and_store_oauth_credentials",
    "exchange_and_store_oauth_group_credentials",
    "load_oauth_credentials_snapshot",
    "load_oauth_credentials_snapshot_sync",
    "load_oauth_credentials_status",
    "load_oauth_reset_connection_generation",
    "oauth_account_label",
    "oauth_credential_generation",
    "oauth_credentials_have_required_scopes",
    "oauth_credentials_have_scopes",
    "oauth_credentials_match_client_id",
    "oauth_credentials_satisfy_identity_policy",
    "oauth_credentials_usable",
    "oauth_credentials_worker_target",
    "oauth_reset_operation_result",
    "oauth_verified_claim",
    "refresh_oauth_credentials",
    "refresh_oauth_credentials_blocking",
    "refresh_oauth_credentials_sync",
    "refresh_oauth_credentials_with_result",
    "reset_oauth_credentials",
    "reset_oauth_credentials_blocking",
    "resolve_oauth_credential_context",
    "verify_oauth_access",
]

_OAUTH_ACCESS_TOKEN_EXPIRY_SKEW_SECONDS = 60
_OAUTH_REFRESH_FAILED_MESSAGE = "OAuth credential refresh failed"
_OAUTH_TRANSACTION_REENTRY_MESSAGE = "OAuth provider adapters cannot re-enter the credential lifecycle"
_MISSING_ACCESS_TOKEN = OAuthAccessVerificationResult("reauth_required", "Reconnect to obtain an access token.")
_UNRECOGNIZED_OAUTH_ERROR_CODE = "unrecognized"
# Authlib's token client raises httpx2 errors, endpoint discovery httpx errors, and Google's refresh requests errors.
_OAUTH_REFRESH_TRANSPORT_ERRORS = (
    (httpx2.ConnectTimeout, "timeout"),
    (httpx2.ReadTimeout, "timeout"),
    (httpx2.WriteTimeout, "timeout"),
    (httpx2.PoolTimeout, "timeout"),
    (httpx2.TimeoutException, "timeout"),
    (httpx2.NetworkError, "network"),
    (httpx2.HTTPStatusError, "http_status"),
    (httpx2.HTTPError, "transport"),
    (httpx.ConnectTimeout, "timeout"),
    (httpx.ReadTimeout, "timeout"),
    (httpx.WriteTimeout, "timeout"),
    (httpx.PoolTimeout, "timeout"),
    (httpx.TimeoutException, "timeout"),
    (httpx.NetworkError, "network"),
    (httpx.HTTPStatusError, "http_status"),
    (httpx.HTTPError, "transport"),
    (TimeoutError, "timeout"),
    (json.JSONDecodeError, "invalid_response"),
    (UnicodeDecodeError, "invalid_response"),
    (OAuthTokenResponseBodyError, "invalid_response"),
    (requests_exceptions.ConnectTimeout, "timeout"),
    (requests_exceptions.ReadTimeout, "timeout"),
    (requests_exceptions.Timeout, "timeout"),
    (requests_exceptions.ConnectionError, "network"),
    (requests_exceptions.HTTPError, "http_status"),
    (requests_exceptions.RequestException, "transport"),
)
_LOGGABLE_OAUTH_ERROR_CODES = frozenset(
    {
        "access_denied",
        "authorization_pending",
        "bad_refresh_token",
        "expired_token",
        "invalid_client",
        "invalid_grant",
        "invalid_refresh_token",
        "invalid_request",
        "invalid_scope",
        "invalid_target",
        "invalid_token",
        "server_error",
        "slow_down",
        "temporarily_unavailable",
        "unauthorized_client",
        "unsupported_grant_type",
        "unsupported_token_type",
    },
)
_SCOPE_IMPLICATIONS = {
    "https://www.googleapis.com/auth/calendar": frozenset(
        {
            "https://www.googleapis.com/auth/calendar.readonly",
            "https://www.googleapis.com/auth/calendar.events",
            "https://www.googleapis.com/auth/calendar.calendarlist.readonly",
            "https://www.googleapis.com/auth/calendar.freebusy",
            "https://www.googleapis.com/auth/calendar.settings.readonly",
        },
    ),
    "https://www.googleapis.com/auth/drive": frozenset(
        {
            "https://www.googleapis.com/auth/drive.file",
            "https://www.googleapis.com/auth/drive.readonly",
        },
    ),
    "https://www.googleapis.com/auth/gmail.modify": frozenset(
        {
            "https://www.googleapis.com/auth/gmail.readonly",
            "https://www.googleapis.com/auth/gmail.compose",
        },
    ),
    "https://www.googleapis.com/auth/spreadsheets": frozenset(
        {"https://www.googleapis.com/auth/spreadsheets.readonly"},
    ),
}

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class _OAuthTransactionSubmission[Result]:
    """One transaction result plus cancellation routed to its owner loop."""

    future: ConcurrentFuture[Result]
    cancel: Callable[[], None]


class _OAuthTransactionLoop:
    """Process-local event loop that owns every OAuth credential transaction."""

    def __init__(self) -> None:
        self.pid = os.getpid()
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="mindroom-oauth-transactions",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    def submit[Result](self, coroutine: Coroutine[Any, Any, Result]) -> ConcurrentFuture[Result]:
        """Submit one transaction while preserving the caller's context variables."""
        if threading.get_ident() == self._thread.ident:
            msg = "OAuth transactions cannot synchronously submit to their own event loop"
            raise RuntimeError(msg)
        return copy_context().run(asyncio.run_coroutine_threadsafe, coroutine, self._loop)

    def submit_cancellable[Result](
        self,
        coroutine: Coroutine[Any, Any, Result],
    ) -> _OAuthTransactionSubmission[Result]:
        """Submit work whose source task can be cancelled without losing its final outcome."""
        if threading.get_ident() == self._thread.ident:
            coroutine.close()
            msg = "OAuth transactions cannot synchronously submit to their own event loop"
            raise RuntimeError(msg)
        result: ConcurrentFuture[Result] = ConcurrentFuture()
        task: asyncio.Task[Result] | None = None
        cancel_requested = False

        def complete(completed: asyncio.Task[Result]) -> None:
            if completed.cancelled():
                result.cancel()
                return
            error = completed.exception()
            if error is not None:
                result.set_exception(error)
                return
            result.set_result(completed.result())

        def start() -> None:
            nonlocal task
            task = self._loop.create_task(coroutine)
            task.add_done_callback(complete)
            if cancel_requested:
                task.cancel()

        def cancel() -> None:
            def cancel_on_owner() -> None:
                nonlocal cancel_requested
                cancel_requested = True
                if task is not None:
                    task.cancel()

            self._loop.call_soon_threadsafe(cancel_on_owner)

        self._loop.call_soon_threadsafe(start, context=copy_context())
        return _OAuthTransactionSubmission(future=result, cancel=cancel)

    @property
    def alive(self) -> bool:
        """Return whether this process still has a usable transaction owner."""
        return self.pid == os.getpid() and self._thread.is_alive()


_oauth_transaction_loop: _OAuthTransactionLoop | None = None
_oauth_transaction_loop_guard = threading.Lock()
_oauth_provider_adapter_active: ContextVar[bool] = ContextVar("oauth_provider_adapter_active", default=False)


@contextmanager
def _oauth_provider_adapter_guard() -> Iterator[None]:
    adapter_scope = _oauth_provider_adapter_active.set(True)
    try:
        yield
    finally:
        _oauth_provider_adapter_active.reset(adapter_scope)


def _reset_oauth_transaction_loop_after_fork() -> None:
    """Discard parent-process thread state in a forked child."""
    global _oauth_transaction_loop, _oauth_transaction_loop_guard
    _oauth_transaction_loop = None
    _oauth_transaction_loop_guard = threading.Lock()


if os.name == "posix":
    os.register_at_fork(after_in_child=_reset_oauth_transaction_loop_after_fork)


def _get_oauth_transaction_loop() -> _OAuthTransactionLoop:
    """Return the lazy process-lifetime OAuth transaction owner."""
    global _oauth_transaction_loop
    with _oauth_transaction_loop_guard:
        if _oauth_transaction_loop is None or not _oauth_transaction_loop.alive:
            _oauth_transaction_loop = _OAuthTransactionLoop()
        return _oauth_transaction_loop


async def _run_oauth_transaction[Result](coroutine: Coroutine[Any, Any, Result]) -> Result:
    """Await one transaction without allowing caller cancellation to interrupt its commit."""
    if _oauth_provider_adapter_active.get():
        coroutine.close()
        raise RuntimeError(_OAUTH_TRANSACTION_REENTRY_MESSAGE)

    async def wait_for_transaction() -> Result:
        transaction_loop = await asyncio.to_thread(_get_oauth_transaction_loop)
        future = transaction_loop.submit(coroutine)
        return await asyncio.wrap_future(future)

    return await run_coroutine_until_complete(wait_for_transaction())


async def _run_cancellable_oauth_transaction[Result](
    coroutine_factory: Callable[[], Coroutine[Any, Any, Result]],
) -> Result:
    """Submit work whose transaction defines its own cancellation-safe commit boundary."""
    if _oauth_provider_adapter_active.get():
        raise RuntimeError(_OAUTH_TRANSACTION_REENTRY_MESSAGE)
    transaction_loop = await asyncio.to_thread(_get_oauth_transaction_loop)
    submission = transaction_loop.submit_cancellable(coroutine_factory())
    wrapped_future = asyncio.wrap_future(submission.future)
    return await wait_for_future_until_complete(
        wrapped_future,
        on_cancel=submission.cancel,
        chain_cancelled_result=False,
    )


def _run_oauth_transaction_sync[Result](coroutine: Coroutine[Any, Any, Result]) -> Result:
    """Block a synchronous tool on work owned entirely by the transaction loop."""
    if _oauth_provider_adapter_active.get():
        coroutine.close()
        raise RuntimeError(_OAUTH_TRANSACTION_REENTRY_MESSAGE)
    return _get_oauth_transaction_loop().submit(coroutine).result()


@dataclass(frozen=True, slots=True)
class OAuthCredentialContext:
    """Canonical runtime identity for one OAuth credential scope."""

    provider: OAuthProvider
    runtime_paths: RuntimePaths
    credentials_manager: CredentialsManager
    worker_target: ResolvedWorkerTarget | None


@dataclass(frozen=True, slots=True)
class OAuthCredentialsRefreshResult:
    """Result of one serialized OAuth credential refresh attempt."""

    credentials: dict[str, Any] | None
    refreshed: bool
    generation: str
    connection_generation: str


@dataclass(frozen=True, slots=True)
class OAuthCredentialsSnapshot:
    """Credential data and durable revision read under one operation lock."""

    credentials: dict[str, Any] | None
    generation: str
    connection_generation: str


@dataclass(frozen=True, slots=True)
class OAuthCredentialsStatus:
    """Credential data plus whether recovery requires a decode-free reset."""

    credentials: dict[str, Any] | None
    reset_required: bool


type _OAuthRefreshAdapter = Callable[
    [Mapping[str, Any]],
    Awaitable[dict[str, Any] | None],
]


class OAuthCredentialConflictError(OAuthProviderError):
    """Signal that an OAuth mutation lost its connection-lineage compare-and-swap."""


def oauth_credentials_worker_target(
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    worker_target: ResolvedWorkerTarget | None,
    *,
    execution_identity: ToolExecutionIdentity | None = None,
    config: Config | None = None,
) -> ResolvedWorkerTarget | None:
    """Return one OAuth-only canonical target under the provider identity policy."""
    identity = execution_identity or (worker_target.execution_identity if worker_target is not None else None)
    if identity is not None and identity.requester_id and config is not None:
        identity = replace(
            identity,
            requester_id=resolve_human_requester_alias(identity.requester_id, config, runtime_paths),
        )
    worker_scope: WorkerScope | None
    if provider.requester_scoped_credentials:
        if identity is None or not identity.requester_id:
            return None
        worker_scope = "user"
    elif worker_target is None or identity is None or identity == worker_target.execution_identity:
        return worker_target
    else:
        worker_scope = worker_target.worker_scope
    return resolve_worker_target(
        worker_scope,
        worker_target.routing_agent_name if worker_target is not None else identity.agent_name,
        execution_identity=identity,
        tenant_id=worker_target.tenant_id if worker_target is not None else None,
        account_id=worker_target.account_id if worker_target is not None else None,
        private_agent_names=worker_target.private_agent_names if worker_target is not None else None,
    )


def resolve_oauth_credential_context(
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    credentials_manager: CredentialsManager,
    worker_target: ResolvedWorkerTarget | None,
    *,
    execution_identity: ToolExecutionIdentity | None = None,
    config: Config | None = None,
) -> OAuthCredentialContext:
    """Resolve the canonical identity and storage target for one OAuth credential scope."""
    return OAuthCredentialContext(
        provider=provider,
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=oauth_credentials_worker_target(
            provider,
            runtime_paths,
            worker_target,
            execution_identity=execution_identity,
            config=config,
        ),
    )


def oauth_credential_generation(context: OAuthCredentialContext) -> str:
    """Return the authoritative durable revision fencing materialized clients."""
    return load_oauth_credentials_snapshot_sync(context).generation


async def oauth_reset_operation_result(context: OAuthCredentialContext, operation_id: str) -> bool | None:
    """Return one completed replayable reset result without starting or finishing work."""
    return await _run_cancellable_oauth_transaction(
        lambda: _oauth_reset_operation_result_read(context, operation_id),
    )


async def _oauth_reset_operation_result_read(
    context: OAuthCredentialContext,
    operation_id: str,
) -> bool | None:
    async with oauth_credential_reader(context) as reader:
        return await reader.reset_operation_result(operation_id)


def load_oauth_credentials_snapshot_sync(context: OAuthCredentialContext) -> OAuthCredentialsSnapshot:
    """Load the last committed credentials and durable revision."""
    return _run_oauth_transaction_sync(_load_oauth_credentials_snapshot_read(context))


async def load_oauth_credentials_snapshot(context: OAuthCredentialContext) -> OAuthCredentialsSnapshot:
    """Load the last committed credentials without waiting for provider I/O."""
    return await _run_cancellable_oauth_transaction(lambda: _load_oauth_credentials_snapshot_read(context))


async def load_oauth_credentials_status(
    context: OAuthCredentialContext,
    *,
    create_store: bool = True,
) -> OAuthCredentialsStatus:
    """Load credentials or classify an unreadable payload as requiring reset.

    `create_store=False` reads a scope without a store as having no credentials instead of creating an empty store,
    so a listing of many scopes writes nothing, except for a scope whose legacy tokens its new store adopts.
    """
    if not create_store and not await asyncio.to_thread(oauth_credentials_may_exist, context):
        return OAuthCredentialsStatus(credentials=None, reset_required=False)
    try:
        snapshot = await load_oauth_credentials_snapshot(context)
    except OAuthCredentialUnreadableError:
        return OAuthCredentialsStatus(credentials=None, reset_required=True)
    return OAuthCredentialsStatus(credentials=snapshot.credentials, reset_required=False)


async def load_oauth_reset_connection_generation(context: OAuthCredentialContext) -> str:
    """Load the reset CAS generation without requiring readable credentials."""
    return await _run_cancellable_oauth_transaction(
        lambda: _load_oauth_reset_connection_generation_read(context),
    )


async def _load_oauth_reset_connection_generation_read(context: OAuthCredentialContext) -> str:
    async with oauth_credential_reader(context) as reader:
        return (await reader.generations()).connection_generation


async def _load_oauth_credentials_snapshot_read(
    context: OAuthCredentialContext,
) -> OAuthCredentialsSnapshot:
    async with oauth_credential_reader(context) as reader:
        stored = await reader.snapshot()
        return OAuthCredentialsSnapshot(
            credentials=stored.credentials,
            generation=stored.generation,
            connection_generation=stored.connection_generation,
        )


async def refresh_oauth_credentials(context: OAuthCredentialContext) -> dict[str, Any] | None:
    """Refresh one credential scope and return its committed snapshot."""
    return (await refresh_oauth_credentials_with_result(context)).credentials


async def refresh_oauth_credentials_with_result(
    context: OAuthCredentialContext,
    *,
    scope_validator: Callable[[dict[str, Any]], bool] | None = None,
) -> OAuthCredentialsRefreshResult:
    """Serialize provider refresh and publication for one credential scope."""
    return await _run_cancellable_oauth_transaction(
        lambda: _refresh_oauth_credentials_transaction(context, scope_validator=scope_validator),
    )


async def _refresh_oauth_credentials_transaction(
    context: OAuthCredentialContext,
    *,
    scope_validator: Callable[[dict[str, Any]], bool] | None = None,
) -> OAuthCredentialsRefreshResult:
    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any] | None:
        return await context.provider.refresh_token_data(credentials, context.runtime_paths)

    async with oauth_credential_transaction(context) as transaction:
        operation = _refresh_oauth_credentials_locked(
            context,
            transaction,
            refresh=refresh,
            scope_validator=scope_validator,
        )
        return await run_coroutine_until_complete(operation)


async def _refresh_oauth_credentials_locked(
    context: OAuthCredentialContext,
    transaction: OAuthCredentialTransaction,
    *,
    refresh: _OAuthRefreshAdapter,
    scope_validator: Callable[[dict[str, Any]], bool] | None = None,
    expected_connection_generation: str | None = None,
) -> OAuthCredentialsRefreshResult:
    snapshot = await transaction.snapshot()
    if expected_connection_generation is not None and snapshot.connection_generation != expected_connection_generation:
        msg = "OAuth connection state is stale because this credential changed"
        raise OAuthCredentialConflictError(msg)
    credentials = snapshot.credentials
    if credentials is None:
        skipped_reason = "missing_credentials"
    elif not await asyncio.to_thread(
        oauth_credentials_usable,
        context.provider,
        context.runtime_paths,
        credentials,
        scope_validator=scope_validator,
    ):
        skipped_reason = "unusable_credentials"
    else:
        with _oauth_provider_adapter_guard():
            try:
                refreshed_credentials = await refresh(credentials)
            except OAuthProviderError as exc:
                await _raise_normalized_refresh_error(context, credentials, exc, transaction=transaction)
        result = await _publish_refresh_result(
            context,
            credentials,
            refreshed_credentials,
            transaction=transaction,
        )
        await transaction.commit()
        return result
    _log_oauth_refresh_skipped(context, credentials, reason=skipped_reason)
    result = OAuthCredentialsRefreshResult(
        credentials=credentials,
        refreshed=False,
        generation=snapshot.generation,
        connection_generation=snapshot.connection_generation,
    )
    await transaction.commit()
    return result


def refresh_oauth_credentials_sync(
    context: OAuthCredentialContext,
    refresh: Callable[[Mapping[str, Any]], dict[str, Any] | None],
    *,
    scope_validator: Callable[[dict[str, Any]], bool] | None = None,
    expected_connection_generation: str | None = None,
) -> OAuthCredentialsRefreshResult:
    """Run one synchronous provider adapter on the OAuth transaction owner."""

    async def refresh_transaction() -> OAuthCredentialsRefreshResult:
        async def refresh_adapter(credentials: Mapping[str, Any]) -> dict[str, Any] | None:
            return await asyncio.to_thread(refresh, credentials)

        async with oauth_credential_transaction(context) as transaction:
            return await _refresh_oauth_credentials_locked(
                context,
                transaction,
                refresh=refresh_adapter,
                scope_validator=scope_validator,
                expected_connection_generation=expected_connection_generation,
            )

    return _run_oauth_transaction_sync(refresh_transaction())


def refresh_oauth_credentials_blocking(context: OAuthCredentialContext) -> dict[str, Any] | None:
    """Refresh through the async provider contract for one synchronous tool call."""
    return _run_oauth_transaction_sync(_refresh_oauth_credentials_transaction(context)).credentials


async def exchange_and_store_oauth_credentials(
    context: OAuthCredentialContext,
    code: str,
    code_verifier: str | None,
    *,
    token_url: str,
    expected_connection_generation: str,
    include_optional_scopes: bool = False,
    tool_settings: Mapping[str, object] | None = None,
    egress_flow: bool = False,
) -> dict[str, Any]:
    """Exchange one code at its authorization-bound token endpoint and publish the snapshot atomically."""
    return await _run_oauth_transaction(
        _exchange_and_store_oauth_credentials_transaction(
            context,
            code,
            code_verifier,
            token_url=token_url,
            expected_connection_generation=expected_connection_generation,
            include_optional_scopes=include_optional_scopes,
            tool_settings=tool_settings,
            egress_flow=egress_flow,
        ),
    )


async def _exchange_and_store_oauth_credentials_transaction(
    context: OAuthCredentialContext,
    code: str,
    code_verifier: str | None,
    *,
    token_url: str,
    expected_connection_generation: str,
    include_optional_scopes: bool,
    tool_settings: Mapping[str, object] | None,
    egress_flow: bool,
) -> dict[str, Any]:
    async with oauth_credential_transaction(context) as transaction:
        if (await transaction.generations()).connection_generation != expected_connection_generation:
            msg = "OAuth connection state is stale because this credential changed"
            raise OAuthCredentialConflictError(msg)
        result = await _exchange_oauth_code(
            context.provider,
            context.runtime_paths,
            code,
            code_verifier,
            token_url=token_url,
            include_optional_scopes=include_optional_scopes,
        )
        safe_result = await _safe_token_result(context.provider, result, context.runtime_paths)
        await _verify_callback_access(context.provider, safe_result.token_data, tool_settings, egress_flow=egress_flow)
        published = await _publish_connection_locked(
            transaction,
            context.provider,
            safe_result.token_data,
            require_same_identity=include_optional_scopes,
        )
        if published is None:
            msg = f"The {context.provider.display_name} account did not grant the required permissions. Reconnect and grant them to continue."
            raise OAuthUserFacingError(msg)
        return published


async def verify_oauth_access(
    provider: OAuthProvider,
    token_data: Mapping[str, object],
    tool_settings: Mapping[str, object] | None = None,
    *,
    is_callback: bool = False,
    egress_flow: bool = False,
) -> OAuthAccessVerificationResult:
    """Check destination access without letting a faulty verifier break the credential flow."""
    access_token = token_data.get("token") or token_data.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        return _MISSING_ACCESS_TOKEN
    if provider.access_verifier is None:
        return OAuthAccessVerificationResult("ok")
    context = OAuthAccessVerificationContext(
        access_token,
        tool_settings,
        is_callback=is_callback,
        egress_flow=egress_flow,
    )
    try:
        with _oauth_provider_adapter_guard():
            result = await provider.access_verifier(context)
        if not isinstance(result, OAuthAccessVerificationResult):
            msg = "Expected an OAuthAccessVerificationResult"
            raise TypeError(msg)  # noqa: TRY301 - Malformed returns and exceptions share the same fallback.
    except Exception as exc:
        logger.warning("oauth_access_verification_failed", provider_id=provider.id, error_type=type(exc).__name__)
        return OAuthAccessVerificationResult(
            "temporarily_unavailable",
            "MindRoom could not verify this connection. Try again shortly.",
        )
    return result


async def _verify_callback_access(
    provider: OAuthProvider,
    token_data: Mapping[str, object],
    tool_settings: Mapping[str, object] | None,
    *,
    egress_flow: bool = False,
) -> None:
    if provider.access_verifier is None:
        return
    result = await verify_oauth_access(provider, token_data, tool_settings, is_callback=True, egress_flow=egress_flow)
    if result is _MISSING_ACCESS_TOKEN:
        msg = "The provider did not return an access token. Reconnect to try again."
        raise OAuthUserFacingError(msg)
    if result.status == "destination_mismatch":
        msg = "The connected account cannot access the configured destination. Check the destination or use another account."
        raise OAuthUserFacingError(msg)
    if result.status == "reauth_required":
        msg = "The provider rejected the account's authorization. Reconnect to try again."
        raise OAuthUserFacingError(msg)
    if result.status == "temporarily_unavailable":
        # The single-use code is consumed; keep the grant. The toolkit still enforces its destination pin.
        logger.warning("oauth_callback_access_verification_unavailable", provider_id=provider.id)


async def _exchange_oauth_code(
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    code: str,
    code_verifier: str | None,
    *,
    token_url: str,
    include_optional_scopes: bool = False,
) -> OAuthTokenResult:
    """Exchange one code at its authorization-bound token endpoint under the adapter re-entry guard."""
    with _oauth_provider_adapter_guard():
        return await provider.exchange_code(
            code,
            runtime_paths,
            token_url=token_url,
            code_verifier=code_verifier,
            include_optional_scopes=include_optional_scopes,
        )


async def _safe_token_result(
    provider: OAuthProvider,
    result: OAuthTokenResult,
    runtime_paths: RuntimePaths,
) -> OAuthTokenResult:
    """Apply the provider's account rules and keep only what may be stored, under the adapter re-entry guard."""
    with _oauth_provider_adapter_guard():
        await asyncio.to_thread(provider.validate_claims, result, runtime_paths)
        return provider.token_result_with_safe_claims(result)


async def _publish_connection_locked(
    transaction: OAuthCredentialTransaction,
    provider: OAuthProvider,
    safe_token_data: dict[str, Any],
    *,
    require_same_identity: bool = False,
) -> dict[str, Any] | None:
    """Keep an eligible refresh token, then publish and commit only a grant with the required scopes."""
    try:
        existing_credentials = (await transaction.snapshot()).credentials
    except OAuthCredentialUnreadableError:
        # An unreadable prior grant must not turn a missing-scope refusal into a group callback failure.
        if not oauth_credentials_have_required_scopes(provider, safe_token_data):
            return None
        raise
    if (
        require_same_identity
        and existing_credentials is not None
        and (
            oauth_verified_claim(existing_credentials, "sub") is not None
            or oauth_verified_claim(existing_credentials, "email") is not None
        )
        and not _same_external_identity(existing_credentials, safe_token_data)
    ):
        label = oauth_account_label(existing_credentials)
        account = f"{provider.display_name} account" + (f" ({label})" if label else "")
        msg = f"Sign in with the connected {account} to add permissions, or disconnect first to switch accounts."
        raise OAuthUserFacingError(msg)
    token_data = _token_data_preserving_refresh_token(existing_credentials, safe_token_data)
    if not oauth_credentials_have_required_scopes(provider, token_data):
        return None
    published = await transaction.publish(
        token_data,
        advance_connection_generation=True,
    )
    await transaction.commit()
    return published.credentials or {}


OAuthGroupSkipReason = Literal["changed", "account_not_allowed", "scopes_not_granted", "access_not_verified"]


@dataclass(frozen=True, slots=True)
class OAuthGroupMember:
    """One consent group member and the connection generation it had when the shared sign-in started."""

    context: OAuthCredentialContext
    expected_connection_generation: str


@dataclass(frozen=True, slots=True)
class OAuthGroupConnectResult:
    """Provider IDs a shared sign-in connected or skipped, in member order."""

    connected: tuple[str, ...]
    skipped: tuple[tuple[str, OAuthGroupSkipReason], ...]


async def exchange_and_store_oauth_group_credentials(
    lead: OAuthProvider,
    members: Sequence[OAuthGroupMember],
    code: str,
    code_verifier: str | None,
    *,
    token_url: str,
) -> OAuthGroupConnectResult:
    """Exchange one code at the lead's token endpoint and store the grant for each member that can take it.

    The exchange and each member's access check run outside the credential transactions.
    Each member is stored in its own transaction and skipped, never failed, when it cannot take the grant.
    """
    result = await _exchange_oauth_code(
        lead,
        members[0].context.runtime_paths,
        code,
        code_verifier,
        token_url=token_url,
    )
    connected: list[str] = []
    skipped: list[tuple[str, OAuthGroupSkipReason]] = []
    for member in members:
        provider_id = member.context.provider.id
        skip_reason = await _run_oauth_transaction(_store_oauth_group_member(member, result))
        if skip_reason is None:
            connected.append(provider_id)
        else:
            logger.info("oauth_group_member_skipped", provider_id=provider_id, reason=skip_reason)
            skipped.append((provider_id, skip_reason))
    return OAuthGroupConnectResult(connected=tuple(connected), skipped=tuple(skipped))


async def _store_oauth_group_member(
    member: OAuthGroupMember,
    result: OAuthTokenResult,
) -> OAuthGroupSkipReason | None:
    """Store one shared grant for a member, or return why it was skipped."""
    context = member.context
    provider = context.provider
    try:
        safe_result = await _safe_token_result(provider, result, context.runtime_paths)
    except OAuthClaimValidationError:
        return "account_not_allowed"
    try:
        await _verify_callback_access(provider, safe_result.token_data, tool_settings=None)
    except OAuthUserFacingError:
        return "access_not_verified"
    async with oauth_credential_transaction(context) as transaction:
        if (await transaction.generations()).connection_generation != member.expected_connection_generation:
            return "changed"
        if await _publish_connection_locked(transaction, provider, safe_result.token_data) is None:
            return "scopes_not_granted"
    return None


async def reset_oauth_credentials(
    context: OAuthCredentialContext,
    *,
    operation_id: str | None = None,
    expected_connection_generation: str | None = None,
) -> bool:
    """Delete one credential, propagating cancellation after transaction settlement."""
    return await _run_cancellable_oauth_transaction(
        lambda: _reset_oauth_credentials_transaction(
            context,
            operation_id=operation_id,
            expected_connection_generation=expected_connection_generation,
        ),
    )


def reset_oauth_credentials_blocking(context: OAuthCredentialContext) -> bool:
    """Delete one credential from a synchronous caller; return whether one was stored."""
    return _run_oauth_transaction_sync(
        _reset_oauth_credentials_transaction(context, operation_id=None, expected_connection_generation=None),
    )


async def _reset_oauth_credentials_transaction(
    context: OAuthCredentialContext,
    *,
    operation_id: str | None,
    expected_connection_generation: str | None,
) -> bool:
    async with oauth_credential_transaction(context) as transaction:
        completed = (await transaction.reset_operation_result(operation_id)) if operation_id is not None else None
        if completed is not None:
            await transaction.commit()
            return completed
        generations = await transaction.generations()
        if (
            expected_connection_generation is not None
            and generations.connection_generation != expected_connection_generation
        ):
            msg = "OAuth connection state is stale because this credential changed"
            raise OAuthCredentialConflictError(msg)
        deleted = await transaction.reset(operation_id)
        await transaction.commit()
        return deleted


async def _publish_refresh_result(
    context: OAuthCredentialContext,
    credentials: dict[str, Any],
    refreshed_credentials: dict[str, Any] | None,
    *,
    transaction: OAuthCredentialTransaction,
) -> OAuthCredentialsRefreshResult:
    if refreshed_credentials is None:
        generations = await transaction.generations()
        _log_oauth_refresh_skipped(context, credentials, reason="not_needed")
        return OAuthCredentialsRefreshResult(
            credentials=credentials,
            refreshed=False,
            generation=generations.generation,
            connection_generation=generations.connection_generation,
        )
    published = await transaction.publish(
        refreshed_credentials,
        advance_connection_generation=False,
    )
    logger.info(
        "oauth_credentials_refreshed",
        **_oauth_refresh_log_context(context, published.credentials),
        reason="refreshed",
    )
    return OAuthCredentialsRefreshResult(
        credentials=published.credentials,
        refreshed=True,
        generation=published.generation,
        connection_generation=published.connection_generation,
    )


async def _invalidate_rejected_credentials(
    context: OAuthCredentialContext,
    credentials: dict[str, Any],
    exc: OAuthRefreshRejectedError,
    *,
    provider_error: OAuthProviderError,
    transaction: OAuthCredentialTransaction,
) -> None:
    _attach_oauth_refresh_failure_context(exc, credentials)
    await transaction.reset(None)
    await transaction.commit()
    if isinstance(provider_error, OAuthTokenEndpointChangedError):
        _log_oauth_refresh_failed(
            context,
            credentials,
            exc,
            reason="token_endpoint_changed",
            stored_token_endpoint_origin=provider_error.stored_token_endpoint_origin,
            current_token_endpoint_origin=provider_error.current_token_endpoint_origin,
        )
    else:
        _log_oauth_refresh_failed(context, credentials, exc, reason="refresh_rejected")


async def _raise_normalized_refresh_error(
    context: OAuthCredentialContext,
    credentials: dict[str, Any],
    exc: OAuthProviderError,
    *,
    transaction: OAuthCredentialTransaction,
) -> NoReturn:
    normalized_error = _normalized_refresh_error(exc)
    normalized_error.__cause__ = exc
    if isinstance(normalized_error, OAuthRefreshRejectedError):
        await _invalidate_rejected_credentials(
            context,
            credentials,
            normalized_error,
            provider_error=exc,
            transaction=transaction,
        )
    else:
        await transaction.commit()
        _log_oauth_refresh_failed(context, credentials, normalized_error, reason="provider_refresh_failed")
    if normalized_error is exc:
        raise exc
    raise normalized_error from exc


def _normalized_refresh_error(exc: OAuthProviderError) -> OAuthProviderError:
    """Preserve explicit rejections or classify them from a structured OAuth error code."""
    if isinstance(exc, OAuthRefreshRejectedError) or is_terminal_oauth_refresh_error_code(exc.oauth_error):
        return OAuthRefreshRejectedError(
            _OAUTH_REFRESH_FAILED_MESSAGE,
            oauth_error=exc.oauth_error,
        )
    return OAuthProviderError(
        _OAUTH_REFRESH_FAILED_MESSAGE,
        oauth_error=exc.oauth_error,
    )


def _log_oauth_refresh_skipped(
    context: OAuthCredentialContext,
    credentials: dict[str, Any] | None,
    *,
    reason: str,
) -> None:
    logger.debug(
        "oauth_credentials_refresh_skipped",
        **_oauth_refresh_log_context(context, credentials),
        reason=reason,
    )


def _log_oauth_refresh_failed(
    context: OAuthCredentialContext,
    credentials: dict[str, Any],
    exc: OAuthProviderError,
    *,
    reason: str,
    **fields: str | None,
) -> None:
    logger.warning(
        "oauth_credentials_refresh_failed",
        **_oauth_refresh_log_context(context, credentials),
        reason=reason,
        error_type=type(exc).__name__,
        oauth_error=_safe_oauth_error_code_for_logging(exc.oauth_error),
        **_oauth_refresh_failure_diagnostics(exc),
        **fields,
    )


def _oauth_refresh_failure_diagnostics(exc: BaseException) -> dict[str, str | int]:
    """Extract allowlisted transport facts without logging provider-controlled text."""
    cause: BaseException | None = exc
    for _ in range(8):
        if cause is None:
            break
        for error_type, category in _OAUTH_REFRESH_TRANSPORT_ERRORS:
            if not isinstance(cause, error_type):
                continue
            diagnostics: dict[str, str | int] = {
                "transport_error_category": category,
                "transport_error_type": error_type.__name__,
            }
            if isinstance(cause, httpx2.HTTPStatusError | httpx.HTTPStatusError | requests_exceptions.HTTPError):
                try:
                    response = cause.response
                    status_code = response.status_code if response is not None else None
                    if isinstance(status_code, int) and not isinstance(status_code, bool) and 100 <= status_code <= 599:
                        diagnostics["http_status_code"] = status_code
                except Exception:
                    # Optional provider metadata must not replace the original refresh error.
                    return diagnostics
            return diagnostics
        cause = cause.__cause__
    return {}


def _oauth_refresh_log_context(
    context: OAuthCredentialContext,
    credentials: dict[str, Any] | None,
) -> dict[str, object]:
    return {
        "provider_id": context.provider.id,
        "credential_service": context.provider.credential_service,
        "has_refresh_token": _refresh_token_value(credentials) is not None,
        "expires_at": _oauth_credentials_expires_at(credentials),
    }


def _oauth_credentials_expires_at(credentials: Mapping[str, object] | None) -> float | None:
    """Return one finite stored access-token expiry timestamp."""
    if credentials is None:
        return None
    expires_at = credentials.get("expires_at")
    if isinstance(expires_at, bool) or not isinstance(expires_at, int | float) or not math.isfinite(expires_at):
        return None
    return float(expires_at)


def _attach_oauth_refresh_failure_context(
    exc: OAuthRefreshRejectedError,
    credentials: dict[str, Any],
) -> None:
    exc.refresh_had_token = _refresh_token_value(credentials) is not None
    exc.refresh_expires_at = _oauth_credentials_expires_at(credentials)


def _safe_oauth_error_code_for_logging(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    if len(value) > 64:
        return _UNRECOGNIZED_OAUTH_ERROR_CODE
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized in _LOGGABLE_OAUTH_ERROR_CODES:
        return normalized
    return _UNRECOGNIZED_OAUTH_ERROR_CODE


def _refresh_token_value(credentials: Mapping[str, Any] | None) -> str | None:
    if credentials is None:
        return None
    refresh_token = credentials.get("refresh_token")
    return refresh_token if isinstance(refresh_token, str) and refresh_token else None


def oauth_credentials_usable(
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    credentials: dict[str, object] | None,
    *,
    scope_validator: Callable[[dict[str, Any]], bool] | None = None,
) -> bool:
    """Return whether stored OAuth credentials can currently authenticate provider calls.

    Without credentials it reads nothing: the client config is a credential file read, which listings of many scopes
    that never connected would otherwise repeat on the event loop.
    """
    if not credentials:
        return False
    client_config = provider.client_config(runtime_paths)
    if client_config is None or not oauth_credentials_match_client_id(client_config, credentials):
        return False
    if not (
        scope_validator(credentials)
        if scope_validator is not None
        else oauth_credentials_have_required_scopes(provider, credentials)
    ):
        return False
    if not oauth_credentials_satisfy_identity_policy(provider, runtime_paths, credentials):
        return False

    token = credentials.get("token") or credentials.get("access_token")
    has_refresh_token = _refresh_token_value(credentials) is not None
    expires_at = _oauth_credentials_expires_at(credentials)
    if isinstance(token, str) and token:
        return (
            expires_at is None
            or expires_at > time.time() + _OAUTH_ACCESS_TOKEN_EXPIRY_SKEW_SECONDS
            or has_refresh_token
        )
    return expires_at is not None and has_refresh_token


def oauth_credentials_match_client_id(
    client_config: OAuthClientConfig,
    credentials: dict[str, object],
) -> bool:
    """Return whether token credentials belong to the active OAuth app client."""
    stored_client_id = credentials.get("client_id")
    return isinstance(stored_client_id, str) and stored_client_id.strip() == client_config.client_id


def oauth_credentials_have_scopes(
    credentials: Mapping[str, object],
    required_scopes: Collection[str],
) -> bool:
    """Return whether stored credentials include every requested scope."""
    granted_scopes: set[str] = set()
    raw_scopes = credentials.get("scopes")
    if isinstance(raw_scopes, list):
        granted_scopes.update(scope for scope in raw_scopes if isinstance(scope, str) and scope)
    raw_scope = credentials.get("scope")
    if isinstance(raw_scope, str):
        granted_scopes.update(scope for scope in raw_scope.split() if scope)
    expanded_granted_scopes = set(granted_scopes)
    for scope in granted_scopes:
        expanded_granted_scopes.update(_SCOPE_IMPLICATIONS.get(scope, ()))
    return set(required_scopes).issubset(expanded_granted_scopes)


def oauth_credentials_have_required_scopes(provider: OAuthProvider, credentials: dict[str, object]) -> bool:
    """Return whether stored credentials include every provider-required scope."""
    required_scopes = set(provider.required_scopes)
    if _refresh_token_value(credentials) is not None:
        required_scopes.discard("offline_access")
    return oauth_credentials_have_scopes(credentials, required_scopes)


def oauth_credentials_satisfy_identity_policy(
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    credentials: dict[str, object],
) -> bool:
    """Return whether stored credentials still satisfy configured identity policy."""
    has_identity_policy = (
        bool(provider.resolved_allowed_email_domains(runtime_paths))
        or bool(provider.resolved_allowed_hosted_domains(runtime_paths))
        or provider.claim_validator is not None
    )
    if not has_identity_policy:
        return True

    raw_claims = credentials.get("_oauth_claims")
    if not isinstance(raw_claims, dict) or not raw_claims:
        return False
    if credentials.get("_oauth_claims_verified") is not True:
        return False
    claims = cast("dict[str, Any]", raw_claims)
    try:
        provider.validate_claims(
            OAuthTokenResult(
                token_data=dict(credentials),
                claims=claims,
                claims_verified=True,
            ),
            runtime_paths,
        )
    except OAuthClaimValidationError:
        return False
    return True


def oauth_verified_claim(credentials: dict[str, Any], key: str) -> str | None:
    """Return one non-empty string claim only after provider verification."""
    if credentials.get("_oauth_claims_verified") is not True:
        return None
    claims = credentials.get("_oauth_claims")
    if not isinstance(claims, dict):
        return None
    value = claims.get(key)
    return value if isinstance(value, str) and value else None


def oauth_account_label(credentials: dict[str, Any]) -> str | None:
    """Return how a connected account is shown: its verified email, else its verified login (GitHub)."""
    return oauth_verified_claim(credentials, "email") or oauth_verified_claim(credentials, "login")


def _same_external_identity(existing_credentials: dict[str, Any] | None, token_data: dict[str, Any]) -> bool:
    existing_sub = oauth_verified_claim(existing_credentials or {}, "sub")
    new_sub = oauth_verified_claim(token_data, "sub")
    if existing_sub is not None or new_sub is not None:
        return existing_sub == new_sub

    existing_email = oauth_verified_claim(existing_credentials or {}, "email")
    new_email = oauth_verified_claim(token_data, "email")
    return existing_email is not None and existing_email == new_email


def _same_oauth_client(existing_credentials: dict[str, Any] | None, token_data: dict[str, Any]) -> bool:
    existing_client_id = (existing_credentials or {}).get("client_id")
    if not isinstance(existing_client_id, str) or not existing_client_id.strip():
        return False
    token_client_id = token_data.get("client_id")
    return isinstance(token_client_id, str) and token_client_id.strip() == existing_client_id.strip()


def _token_data_preserving_refresh_token(
    existing_credentials: dict[str, Any] | None,
    safe_token_data: dict[str, Any],
) -> dict[str, Any]:
    token_data = dict(safe_token_data)
    existing_refresh_token = (existing_credentials or {}).get("refresh_token")
    if (
        "refresh_token" not in token_data
        and isinstance(existing_refresh_token, str)
        and existing_refresh_token
        and _same_external_identity(existing_credentials, token_data)
        and _same_oauth_client(existing_credentials, token_data)
        and (existing_credentials or {}).get("token_uri") == token_data.get("token_uri")
    ):
        token_data["refresh_token"] = existing_refresh_token
    return token_data
