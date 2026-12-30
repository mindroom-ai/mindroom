"""Tests for the serialized OAuth credential lifecycle."""

from __future__ import annotations

import asyncio
import base64
import json
import multiprocessing
import shutil
import sqlite3
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import httpx
import httpx2
import pytest
from google.auth.exceptions import TransportError as GoogleTransportError
from requests import exceptions as requests_exceptions

from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.credentials.manager import (
    get_runtime_credentials_manager,
    scoped_credentials_path,
)
from mindroom.oauth import credential_lifecycle, credential_store, providers, reset_execution
from mindroom.oauth.credential_binding import (
    OAuthCredentialBindingParseError,
    oauth_credential_binding,
    oauth_credential_binding_payload,
    parse_oauth_credential_binding_payload,
)
from mindroom.oauth.credential_lifecycle import (
    OAuthCredentialConflictError,
    OAuthCredentialContext,
    OAuthCredentialsSnapshot,
    OAuthGroupConnectResult,
    OAuthGroupMember,
    exchange_and_store_oauth_credentials,
    exchange_and_store_oauth_group_credentials,
    load_oauth_credentials_snapshot,
    refresh_oauth_credentials_sync,
    refresh_oauth_credentials_with_result,
    verify_oauth_access,
)
from mindroom.oauth.credential_store import OAuthCredentialTransaction, _oauth_credential_database_path
from mindroom.oauth.google import google_oauth_provider
from mindroom.oauth.providers import (
    OAuthAccessVerificationContext,
    OAuthAccessVerificationResult,
    OAuthClientConfig,
    OAuthConsentGroup,
    OAuthProvider,
    OAuthProviderError,
    OAuthRefreshRejectedError,
    OAuthTokenResponseBodyError,
    OAuthTokenResult,
    oauth_connection_required_payload,
    oauth_consent_group_provider,
)
from mindroom.oauth.service import (
    OAUTH_RESET_REQUIRED_REASON,
    oauth_connection_required,
    oauth_provider_service_account_configured,
)
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, resolve_worker_target
from tests.oauth_test_utils import (
    DelayedTokenEndpointOutcome,
    corrupt_oauth_credential_payload,
    publish_oauth_credentials,
    rotated_token_response,
    serve_token_endpoint,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
    from multiprocessing.queues import Queue
    from types import ModuleType
    from typing import Any

    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

ACCESS_0 = "access-refresh-0"
CHAIN_0 = "refresh-0"
CHAIN_1 = "refresh-1"
INVALID_ROTATION = "invalid_refresh_token"
FUTURE_EXPIRES_AT = 4_102_444_800.0


class _CapturingLogger:
    def __init__(self) -> None:
        self.debug_calls: list[tuple[str, dict[str, object]]] = []
        self.info_calls: list[tuple[str, dict[str, object]]] = []
        self.warning_calls: list[tuple[str, dict[str, object]]] = []

    def debug(self, event: str, **kwargs: object) -> None:
        self.debug_calls.append((event, kwargs))

    def info(self, event: str, **kwargs: object) -> None:
        self.info_calls.append((event, kwargs))

    def warning(self, event: str, **kwargs: object) -> None:
        self.warning_calls.append((event, kwargs))


class _FakeOAuthProvider:
    id = "demo_provider"
    display_name = "Demo Provider"
    credential_service = "demo_oauth"
    requester_scoped_credentials = False
    scopes: tuple[str, ...] = ()
    required_scopes = scopes
    optional_scopes: Mapping[str, str] = MappingProxyType({})
    claim_validator = None
    token_url = "https://oauth.example.test/token"  # noqa: S105
    legacy_credentials = None
    access_verifier = None

    def __init__(self, refresh: Callable[[Mapping[str, Any]], Awaitable[dict[str, Any] | None]]) -> None:
        self._refresh = refresh

    def client_config(self, _runtime_paths: RuntimePaths) -> OAuthClientConfig:
        return OAuthClientConfig(
            client_id="public-client",
            client_secret=None,
            redirect_uri="http://localhost/callback",
        )

    def resolved_allowed_email_domains(self, _runtime_paths: RuntimePaths) -> tuple[str, ...]:
        return ()

    def resolved_allowed_hosted_domains(self, _runtime_paths: RuntimePaths) -> tuple[str, ...]:
        return ()

    async def refresh_token_data(
        self,
        token_data: Mapping[str, Any],
        _runtime_paths: RuntimePaths,
    ) -> dict[str, Any] | None:
        return await self._refresh(token_data)

    async def exchange_code(
        self,
        _code: str,
        _runtime_paths: RuntimePaths,
        *,
        token_url: str,
        code_verifier: str | None = None,
        include_optional_scopes: bool = False,
    ) -> OAuthTokenResult:
        assert code_verifier is None
        assert not include_optional_scopes
        assert token_url == self.token_url
        return OAuthTokenResult(
            token_data={
                "token": "callback-access",
                "token_uri": token_url,
                "client_id": "public-client",
                "scopes": [],
            },
            claims={"sub": "subject-1"},
            claims_verified=True,
        )

    def validate_claims(self, _result: OAuthTokenResult, _runtime_paths: RuntimePaths) -> None:
        return None

    def token_result_with_safe_claims(self, result: OAuthTokenResult) -> OAuthTokenResult:
        token_data = dict(result.token_data)
        token_data["_oauth_claims"] = dict(result.claims)
        token_data["_oauth_claims_verified"] = result.claims_verified
        return OAuthTokenResult(
            token_data=token_data,
            claims=dict(result.claims),
            claims_verified=result.claims_verified,
        )


def _runtime_paths(tmp_path: Path, *, process_env: Mapping[str, str] | None = None) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env=process_env or {},
    )


def _worker_target(
    requester_id: str = "@alice:example.test",
    *,
    worker_scope: str = "shared",
) -> ResolvedWorkerTarget:
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="code",
        requester_id=requester_id,
        room_id="!room:example.test",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id=None,
        tenant_id="tenant",
        account_id=None,
    )
    return resolve_worker_target(worker_scope, "code", identity)


def _credentials(token: str, refresh_token: str, *, expires_at: float) -> dict[str, Any]:
    return {
        "token": token,
        "refresh_token": refresh_token,
        "token_uri": _FakeOAuthProvider.token_url,
        "client_id": "public-client",
        "scopes": [],
        "expires_at": expires_at,
        "_source": "oauth",
        "_oauth_provider": "demo_provider",
    }


def _context(
    tmp_path: Path,
    provider: _FakeOAuthProvider,
    *,
    worker_target: ResolvedWorkerTarget | None = None,
) -> OAuthCredentialContext:
    runtime_paths = _runtime_paths(tmp_path)
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    credentials_manager.save_credentials("demo_oauth_client", {"client_id": "public-client"})
    return OAuthCredentialContext(
        provider=cast("OAuthProvider", provider),
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=worker_target or _worker_target(),
    )


def _save(context: OAuthCredentialContext, credentials: dict[str, Any]) -> None:
    publish_oauth_credentials(
        context.provider,
        credentials,
        credentials_manager=context.credentials_manager,
        worker_target=context.worker_target,
    )


def _load(context: OAuthCredentialContext) -> dict[str, Any] | None:
    return credential_lifecycle.load_oauth_credentials_snapshot_sync(context).credentials


def _connection_generation(context: OAuthCredentialContext) -> str:
    return credential_lifecycle.load_oauth_credentials_snapshot_sync(context).connection_generation


@pytest.mark.parametrize(
    ("env_file", "configured"),
    [
        pytest.param("GOOGLE_SERVICE_ACCOUNT_FILE=google/sa.json\n", True, id="env-file"),
        pytest.param("", False, id="none"),
    ],
)
def test_a_blank_exported_service_account_file_does_not_hide_the_env_file_path(
    tmp_path: Path,
    env_file: str,
    configured: bool,
) -> None:
    """A blank export, as a compose passthrough of an unset variable produces, counts as unset."""
    (tmp_path / ".env").write_text(env_file, encoding="utf-8")
    runtime_paths = _runtime_paths(tmp_path, process_env={"GOOGLE_SERVICE_ACCOUNT_FILE": ""})

    assert oauth_provider_service_account_configured(google_oauth_provider("google_drive"), runtime_paths) is configured


def test_reset_required_guidance_names_authorized_recovery_paths_for_shared_scope(tmp_path: Path) -> None:
    """Unreadable shared credentials must name a recovery path available outside agent tools."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    context = _context(tmp_path, _FakeOAuthProvider(unused_refresh))

    exc = oauth_connection_required(context, reason=OAUTH_RESET_REQUIRED_REASON)
    payload = oauth_connection_required_payload(exc)
    assert payload["reset_required"] is True
    assert "manage the affected connection in the Connections portal, choose Reset connection there" in payload["error"]
    assert "Tools tab of the authenticated MindRoom dashboard" in payload["error"]
    assert "reset_oauth_connection" not in payload["error"]


def _run_nested_sync_refresh(storage_path: str, result_queue: Queue) -> None:
    """Exercise a caller-supplied sync adapter in an isolated process."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    context = _context(Path(storage_path), _FakeOAuthProvider(unused_refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=1.0))

    def nested_refresh(_credentials: Mapping[str, Any]) -> None:
        refresh_oauth_credentials_sync(context, lambda _nested_credentials: None)

    try:
        refresh_oauth_credentials_sync(context, nested_refresh)
    except Exception as exc:
        result_queue.put(type(exc).__name__)


def _assert_no_token_values_logged(logger: _CapturingLogger) -> None:
    logged_payload = repr(logger.debug_calls + logger.info_calls + logger.warning_calls)
    for token_value in (ACCESS_0, CHAIN_0, CHAIN_1, f"access-{CHAIN_1}"):
        assert token_value not in logged_payload


def test_oauth_credential_binding_round_trips_scoped_target() -> None:
    """A scoped workflow target should have one canonical serialized binding."""
    provider = cast("OAuthProvider", _FakeOAuthProvider(lambda _credentials: asyncio.sleep(0)))
    worker_target = _worker_target(worker_scope="user")

    binding = oauth_credential_binding(provider, worker_target)

    assert oauth_credential_binding_payload(binding) == {
        "provider": "demo_provider",
        "credential_service": "demo_oauth",
        "agent_name": "code",
        "worker_scope": "user",
        "worker_key": worker_target.worker_key,
    }
    assert (
        parse_oauth_credential_binding_payload(
            provider,
            oauth_credential_binding_payload(binding),
            allowed_worker_scopes=frozenset({"user", "user_agent"}),
            require_agent_name=True,
            require_worker_key=True,
        )
        == binding
    )


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (
            {
                "provider": "untrusted-provider-value",
                "credential_service": "demo_oauth",
                "agent_name": "code",
                "worker_scope": "user",
                "worker_key": "worker-key",
            },
            "provider_mismatch",
        ),
        (
            {
                "provider": "demo_provider",
                "credential_service": "untrusted-service-value",
                "agent_name": "code",
                "worker_scope": "user",
                "worker_key": "worker-key",
            },
            "provider_mismatch",
        ),
        (
            {
                "provider": "demo_provider",
                "credential_service": "demo_oauth",
                "agent_name": "code",
                "worker_scope": "untrusted-scope-value",
                "worker_key": "worker-key",
            },
            "invalid_target",
        ),
        pytest.param(
            {
                "provider": "demo_provider",
                "credential_service": "demo_oauth",
                "agent_name": "code",
                "worker_scope": [],
                "worker_key": "worker-key",
            },
            "invalid_target",
            id="unhashable-worker-scope",
        ),
        (
            {
                "provider": "demo_provider",
                "credential_service": "demo_oauth",
                "agent_name": "",
                "worker_scope": "user",
                "worker_key": "worker-key",
            },
            "invalid_target",
        ),
        (
            {
                "provider": "demo_provider",
                "credential_service": "demo_oauth",
                "agent_name": "code",
                "worker_scope": "user",
                "worker_key": "",
            },
            "invalid_target",
        ),
    ],
)
def test_parse_oauth_credential_binding_payload_rejects_malformed_target(
    payload: dict[str, object],
    reason: str,
) -> None:
    """Malformed workflow targets should have sanitized, classified errors."""
    provider = cast("OAuthProvider", _FakeOAuthProvider(lambda _credentials: asyncio.sleep(0)))

    with pytest.raises(OAuthCredentialBindingParseError) as exc_info:
        parse_oauth_credential_binding_payload(
            provider,
            payload,
            allowed_worker_scopes=frozenset({"user", "user_agent"}),
            require_agent_name=True,
            require_worker_key=True,
        )

    assert exc_info.value.reason == reason
    assert "untrusted" not in str(exc_info.value)


def test_unscoped_oauth_credential_binding_serializes_but_is_not_requester_bound() -> None:
    """An unscoped payload should serialize without becoming a valid connect target."""
    provider = cast("OAuthProvider", _FakeOAuthProvider(lambda _credentials: asyncio.sleep(0)))
    binding = oauth_credential_binding(provider, None)
    payload = oauth_credential_binding_payload(binding)

    assert payload == {
        "provider": "demo_provider",
        "credential_service": "demo_oauth",
        "agent_name": "",
        "worker_scope": "unscoped",
        "worker_key": "",
    }
    with pytest.raises(OAuthCredentialBindingParseError) as exc_info:
        parse_oauth_credential_binding_payload(
            provider,
            payload,
            allowed_worker_scopes=frozenset({"shared", "user", "user_agent", "unscoped"}),
            require_agent_name=False,
            require_worker_key=True,
        )

    assert exc_info.value.reason == "invalid_target"


@pytest.mark.asyncio
async def test_same_scope_refresh_serializes_provider_rotation(tmp_path: Path) -> None:
    """A later same-scope refresh observes the first committed rotation."""
    first_started = threading.Event()
    release_first = threading.Event()
    seen: list[str] = []

    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any] | None:
        refresh_token = str(credentials["refresh_token"])
        seen.append(refresh_token)
        if refresh_token == CHAIN_0:
            first_started.set()
            await asyncio.to_thread(release_first.wait)
            return _credentials(f"access-{CHAIN_1}", CHAIN_1, expires_at=FUTURE_EXPIRES_AT)
        assert refresh_token == CHAIN_1
        return None

    context = _context(tmp_path, _FakeOAuthProvider(refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=1.0))
    original_generation = credential_lifecycle.oauth_credential_generation(context)
    first = asyncio.create_task(refresh_oauth_credentials_with_result(context))
    await asyncio.to_thread(first_started.wait)
    second = asyncio.create_task(refresh_oauth_credentials_with_result(context))
    await asyncio.sleep(0)
    assert seen == [CHAIN_0]

    release_first.set()
    first_result, second_result = await asyncio.gather(first, second)

    assert first_result.refreshed is True
    assert first_result.generation != original_generation
    assert second_result.generation == first_result.generation
    assert second_result.credentials == first_result.credentials
    assert seen == [CHAIN_0, CHAIN_1]
    assert _load(context) == first_result.credentials


@pytest.mark.asyncio
async def test_different_scopes_refresh_concurrently(tmp_path: Path) -> None:
    """Independent credential scopes do not share one global transaction."""
    both_started = threading.Event()
    started: set[str] = set()

    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any]:
        started.add(str(credentials["token"]))
        if len(started) == 2:
            both_started.set()
        await asyncio.to_thread(both_started.wait)
        return _credentials("updated", CHAIN_1, expires_at=FUTURE_EXPIRES_AT)

    provider = _FakeOAuthProvider(refresh)
    alice = _context(
        tmp_path,
        provider,
        worker_target=_worker_target("@alice:example.test", worker_scope="user"),
    )
    bob = _context(
        tmp_path,
        provider,
        worker_target=_worker_target("@bob:example.test", worker_scope="user"),
    )
    assert scoped_credentials_path(
        alice.provider.credential_service,
        credentials_manager=alice.credentials_manager,
        worker_target=alice.worker_target,
    ) != scoped_credentials_path(
        bob.provider.credential_service,
        credentials_manager=bob.credentials_manager,
        worker_target=bob.worker_target,
    )
    assert _oauth_credential_database_path(alice) != _oauth_credential_database_path(bob)
    _save(alice, _credentials("alice", CHAIN_0, expires_at=1.0))
    _save(bob, _credentials("bob", CHAIN_0, expires_at=1.0))

    await asyncio.wait_for(
        asyncio.gather(
            refresh_oauth_credentials_with_result(alice),
            refresh_oauth_credentials_with_result(bob),
        ),
        timeout=2,
    )

    assert started == {"alice", "bob"}


class _CallbackAccessTokenClient:
    """Answer every code exchange with one access token, without a token endpoint."""

    def __init__(self, **_kwargs: object) -> None:
        pass

    async def __aenter__(self) -> _CallbackAccessTokenClient:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    def register_compliance_hook(self, _hook_type: str, _hook: object) -> None:
        return None

    async def fetch_token(self, _url: str, **_kwargs: object) -> dict[str, str]:
        return {"access_token": "callback-access"}


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_callback", ["token_parser", "claim_validator"])
async def test_blocked_sync_provider_callback_does_not_block_different_scope(
    blocked_callback: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Provider callbacks in one scope must not stall another scope's transaction."""
    callback_started = threading.Event()
    release_callback = threading.Event()

    def parse_token(
        _provider: OAuthProvider,
        _token_response: Mapping[str, Any],
        _client_config: OAuthClientConfig,
        _runtime_paths: RuntimePaths,
    ) -> OAuthTokenResult:
        if blocked_callback == "token_parser":
            callback_started.set()
            release_callback.wait()
        return OAuthTokenResult(
            token_data={
                "token": "callback-access",
                "client_id": "public-client",
                "scopes": [],
            },
        )

    def validate_claims(_context: object) -> None:
        if blocked_callback == "claim_validator":
            callback_started.set()
            release_callback.wait()

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", _CallbackAccessTokenClient)
    provider = OAuthProvider(
        id="demo_provider",
        display_name="Demo Provider",
        authorization_url="https://auth.example.test/authorize",
        token_url="https://auth.example.test/token",  # noqa: S106
        scopes=(),
        credential_service="demo_oauth",
        client_config_services=("demo_oauth_client",),
        token_endpoint_auth_method="none",  # noqa: S106
        allow_empty_scopes=True,
        token_parser=parse_token,
        claim_validator=validate_claims,
    )
    alice = _context(
        tmp_path,
        cast("_FakeOAuthProvider", provider),
        worker_target=_worker_target("@alice:example.test", worker_scope="user"),
    )
    bob = _context(
        tmp_path,
        cast("_FakeOAuthProvider", provider),
        worker_target=_worker_target("@bob:example.test", worker_scope="user"),
    )
    _save(bob, _credentials("bob", CHAIN_0, expires_at=FUTURE_EXPIRES_AT))
    expected_bob_credentials = _load(bob)
    connection_generation = _connection_generation(alice)

    exchange_task = asyncio.create_task(
        exchange_and_store_oauth_credentials(
            alice,
            "code",
            None,
            token_url=alice.provider.token_url,
            expected_connection_generation=connection_generation,
        ),
    )
    snapshot_task: asyncio.Task[OAuthCredentialsSnapshot] | None = None
    try:
        await asyncio.to_thread(callback_started.wait)
        snapshot_task = asyncio.create_task(load_oauth_credentials_snapshot(bob))
        snapshot = await asyncio.wait_for(asyncio.shield(snapshot_task), timeout=1)
        assert snapshot.credentials == expected_bob_credentials
    finally:
        release_callback.set()
        await exchange_task
        if snapshot_task is not None:
            await snapshot_task


@pytest.mark.asyncio
async def test_credential_database_cannot_be_adopted_by_another_scope(tmp_path: Path) -> None:
    """A copied credential database cannot be adopted by another requester."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    provider = _FakeOAuthProvider(unused_refresh)
    alice = _context(
        tmp_path,
        provider,
        worker_target=_worker_target("@alice:example.test", worker_scope="user"),
    )
    bob = _context(
        tmp_path,
        provider,
        worker_target=_worker_target("@bob:example.test", worker_scope="user"),
    )
    _save(alice, _credentials("alice", CHAIN_0, expires_at=FUTURE_EXPIRES_AT))
    _connection_generation(alice)
    alice_path = _oauth_credential_database_path(alice)
    bob_path = _oauth_credential_database_path(bob)
    bob_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(alice_path, bob_path)

    with pytest.raises(OAuthProviderError, match="different credential scope"):
        await load_oauth_credentials_snapshot(bob)


@pytest.mark.asyncio
async def test_user_scope_publication_is_shared_across_routing_agents(tmp_path: Path) -> None:
    """Routing-agent changes cannot split one requester-wide credential scope."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    provider = _FakeOAuthProvider(unused_refresh)
    code_target = _worker_target("@alice:example.test", worker_scope="user")
    assert code_target.execution_identity is not None
    research_target = replace(
        code_target,
        routing_agent_name="research",
        execution_identity=replace(code_target.execution_identity, agent_name="research"),
    )
    code = _context(tmp_path, provider, worker_target=code_target)
    research = _context(tmp_path, provider, worker_target=research_target)
    expected = _credentials("alice", CHAIN_0, expires_at=FUTURE_EXPIRES_AT)
    _save(code, expected)
    _connection_generation(code)

    snapshot = await load_oauth_credentials_snapshot(research)

    assert snapshot.credentials == expected


def test_sqlite_state_requires_explicit_connection_generation(tmp_path: Path) -> None:
    """The SQLite schema cannot collapse its two revision fences."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    context = _context(tmp_path, _FakeOAuthProvider(unused_refresh))
    _connection_generation(context)
    connection = sqlite3.connect(_oauth_credential_database_path(context))
    try:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "UPDATE oauth_credential_state SET connection_generation = NULL WHERE singleton = 1",
            )
    finally:
        connection.close()


@pytest.mark.parametrize("encrypted", [False, True], ids=("plaintext", "encrypted"))
@pytest.mark.asyncio
async def test_reset_deletes_unreadable_sqlite_credentials_and_allows_reconnect(
    tmp_path: Path,
    *,
    encrypted: bool,
) -> None:
    """Reset must clear current SQLite credentials even when decoding fails."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    process_env = (
        {
            "MINDROOM_CREDENTIALS_ENCRYPTION_KEY": base64.urlsafe_b64encode(b"x" * 32).decode(),
        }
        if encrypted
        else {}
    )
    runtime_paths = _runtime_paths(tmp_path, process_env=process_env)
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    credentials_manager.save_credentials("demo_oauth_client", {"client_id": "public-client"})
    context = OAuthCredentialContext(
        provider=cast("OAuthProvider", _FakeOAuthProvider(unused_refresh)),
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=_worker_target(),
    )
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=FUTURE_EXPIRES_AT))
    corrupt_oauth_credential_payload(_oauth_credential_database_path(context), b"not-a-readable-credential")

    assert await credential_lifecycle.reset_oauth_credentials(context) is True
    assert _load(context) is None

    reconnected = await exchange_and_store_oauth_credentials(
        context,
        "replacement-code",
        None,
        token_url=context.provider.token_url,
        expected_connection_generation=_connection_generation(context),
    )
    assert reconnected["token"] == "callback-access"  # noqa: S105
    assert _load(context) == reconnected


@pytest.mark.asyncio
async def test_wrong_encryption_key_does_not_poison_sqlite_oauth_credentials(tmp_path: Path) -> None:
    """An unreadable SQLite credential remains readable after the correct key is restored."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    correct_key = base64.urlsafe_b64encode(b"a" * 32).decode()
    wrong_key = base64.urlsafe_b64encode(b"b" * 32).decode()
    provider = cast("OAuthProvider", _FakeOAuthProvider(unused_refresh))
    worker_target = _worker_target()
    correct_runtime_paths = _runtime_paths(
        tmp_path,
        process_env={"MINDROOM_CREDENTIALS_ENCRYPTION_KEY": correct_key},
    )
    correct_context = OAuthCredentialContext(
        provider=provider,
        runtime_paths=correct_runtime_paths,
        credentials_manager=get_runtime_credentials_manager(correct_runtime_paths),
        worker_target=worker_target,
    )
    credentials = _credentials(ACCESS_0, CHAIN_0, expires_at=FUTURE_EXPIRES_AT)
    _save(correct_context, credentials)
    wrong_runtime_paths = _runtime_paths(
        tmp_path,
        process_env={"MINDROOM_CREDENTIALS_ENCRYPTION_KEY": wrong_key},
    )
    wrong_context = OAuthCredentialContext(
        provider=provider,
        runtime_paths=wrong_runtime_paths,
        credentials_manager=get_runtime_credentials_manager(wrong_runtime_paths),
        worker_target=worker_target,
    )
    with pytest.raises(OAuthProviderError, match="credentials could not be loaded"):
        await load_oauth_credentials_snapshot(wrong_context)

    assert ACCESS_0.encode() not in _oauth_credential_database_path(wrong_context).read_bytes()
    snapshot = await load_oauth_credentials_snapshot(correct_context)
    assert snapshot.credentials == credentials
    assert _oauth_credential_database_path(correct_context).exists()


@pytest.mark.asyncio
async def test_completed_reset_operation_cannot_delete_later_callback_credentials(tmp_path: Path) -> None:
    """A stale recovery retry must return its original result without resetting a newer account."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    context = _context(tmp_path, _FakeOAuthProvider(unused_refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=FUTURE_EXPIRES_AT))
    operation_id = "browser:reset-operation-1"

    assert await credential_lifecycle.reset_oauth_credentials(context, operation_id=operation_id) is True
    replacement = await exchange_and_store_oauth_credentials(
        context,
        "replacement-code",
        None,
        token_url=context.provider.token_url,
        expected_connection_generation=_connection_generation(context),
    )

    assert await credential_lifecycle.reset_oauth_credentials(context, operation_id=operation_id) is True
    assert _load(context) == replacement


@pytest.mark.asyncio
async def test_completed_browser_reset_replay_skips_mcp_retirement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retried browser confirmation cannot retire a later reconnected session."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    context = _context(tmp_path, _FakeOAuthProvider(unused_refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=FUTURE_EXPIRES_AT))
    operation_id = "browser:stable-reset"
    assert await credential_lifecycle.reset_oauth_credentials(context, operation_id=operation_id) is True
    replacement = await exchange_and_store_oauth_credentials(
        context,
        "replacement-code",
        None,
        token_url=context.provider.token_url,
        expected_connection_generation=_connection_generation(context),
    )
    retirement_entered = False

    @asynccontextmanager
    async def retirement(*_args: object, **_kwargs: object) -> AsyncIterator[None]:
        nonlocal retirement_entered
        retirement_entered = True
        yield

    monkeypatch.setattr(reset_execution, "retire_mcp_oauth_scope_session", retirement)

    deleted = await reset_execution.retire_and_reset_oauth_credentials(
        context,
        mcp_servers={},
        operation_id=operation_id,
        expected_connection_generation="stale-generation",
    )

    assert deleted is True
    assert retirement_entered is False
    assert _load(context) == replacement


@pytest.mark.asyncio
async def test_stale_approved_reset_cannot_delete_reconnected_credentials(tmp_path: Path) -> None:
    """A browser reset intent is valid only for the credential generation shown at confirmation."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    context = _context(tmp_path, _FakeOAuthProvider(unused_refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=FUTURE_EXPIRES_AT))
    approved_generation = _connection_generation(context)
    replacement = await exchange_and_store_oauth_credentials(
        context,
        "replacement-code",
        None,
        token_url=context.provider.token_url,
        expected_connection_generation=approved_generation,
    )

    with pytest.raises(OAuthProviderError, match="credential changed"):
        await credential_lifecycle.reset_oauth_credentials(
            context,
            operation_id="browser:reset-operation-1",
            expected_connection_generation=approved_generation,
        )

    assert _load(context) == replacement
    assert await credential_lifecycle.oauth_reset_operation_result(context, "browser:reset-operation-1") is None


@pytest.mark.asyncio
async def test_direct_resets_do_not_retain_replay_tombstones(tmp_path: Path) -> None:
    """Unkeyed API resets recover pending deletion without growing permanent operation state."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    context = _context(tmp_path, _FakeOAuthProvider(unused_refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=FUTURE_EXPIRES_AT))

    assert await credential_lifecycle.reset_oauth_credentials(context) is True
    assert await credential_lifecycle.reset_oauth_credentials(context) is False
    async with credential_store.oauth_credential_transaction(context) as transaction:
        assert (await transaction.reset_operation_result("direct:unknown")) is None
        await transaction.commit()


@pytest.mark.asyncio
async def test_callback_waits_for_refresh_and_preserves_rotated_refresh_token(tmp_path: Path) -> None:
    """Callback publication preserves the latest committed token chain, not its stale predecessor."""
    refresh_started = threading.Event()
    release_refresh = threading.Event()
    exchange_started = threading.Event()

    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any]:
        assert credentials["refresh_token"] == CHAIN_0
        refresh_started.set()
        await asyncio.to_thread(release_refresh.wait)
        rotated = _credentials(f"access-{CHAIN_1}", CHAIN_1, expires_at=FUTURE_EXPIRES_AT)
        rotated["_oauth_claims"] = {"sub": "subject-1"}
        rotated["_oauth_claims_verified"] = True
        return rotated

    provider = _FakeOAuthProvider(refresh)
    original_exchange = provider.exchange_code

    async def observed_exchange(*args: object, **kwargs: object) -> OAuthTokenResult:
        exchange_started.set()
        return await original_exchange(*args, **kwargs)

    provider.exchange_code = observed_exchange  # type: ignore[method-assign]
    context = _context(tmp_path, provider)
    original = _credentials(ACCESS_0, CHAIN_0, expires_at=1.0)
    original["_oauth_claims"] = {"sub": "subject-1"}
    original["_oauth_claims_verified"] = True
    _save(context, original)
    issued_connection_generation = _connection_generation(context)
    issued_credential_generation = credential_lifecycle.oauth_credential_generation(context)

    refresh_task = asyncio.create_task(refresh_oauth_credentials_with_result(context))
    await asyncio.to_thread(refresh_started.wait)
    callback_task = asyncio.create_task(
        exchange_and_store_oauth_credentials(
            context,
            "code",
            None,
            token_url=context.provider.token_url,
            expected_connection_generation=issued_connection_generation,
        ),
    )
    await asyncio.sleep(0)
    assert not exchange_started.is_set()

    release_refresh.set()
    refresh_result = await refresh_task
    callback_credentials = await callback_task

    assert refresh_result.generation != issued_credential_generation
    assert refresh_result.connection_generation == issued_connection_generation
    assert callback_credentials["token"] == "callback-access"  # noqa: S105
    assert callback_credentials["refresh_token"] == CHAIN_1
    assert _load(context) == callback_credentials


@pytest.mark.asyncio
async def test_snapshot_reads_committed_state_while_refresh_is_in_flight(tmp_path: Path) -> None:
    """Readers should see the last commit without waiting for provider network I/O."""
    refresh_started = threading.Event()
    release_refresh = threading.Event()

    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any]:
        assert credentials["refresh_token"] == CHAIN_0
        refresh_started.set()
        await asyncio.to_thread(release_refresh.wait)
        return _credentials(f"access-{CHAIN_1}", CHAIN_1, expires_at=FUTURE_EXPIRES_AT)

    context = _context(tmp_path, _FakeOAuthProvider(refresh))
    original = _credentials(ACCESS_0, CHAIN_0, expires_at=1.0)
    _save(context, original)
    refresh_task = asyncio.create_task(refresh_oauth_credentials_with_result(context))
    await asyncio.to_thread(refresh_started.wait)

    try:
        snapshot = await asyncio.wait_for(load_oauth_credentials_snapshot(context), timeout=1)
    finally:
        release_refresh.set()
        await refresh_task

    assert snapshot.credentials == original


@pytest.mark.asyncio
async def test_callback_advances_connection_generation_and_rejects_second_callback(tmp_path: Path) -> None:
    """One issued connection generation authorizes exactly one credential replacement."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    context = _context(tmp_path, _FakeOAuthProvider(unused_refresh))
    issued_connection_generation = _connection_generation(context)

    stored = await exchange_and_store_oauth_credentials(
        context,
        "first-code",
        None,
        token_url=context.provider.token_url,
        expected_connection_generation=issued_connection_generation,
    )

    assert stored["token"] == "callback-access"  # noqa: S105
    assert _connection_generation(context) != issued_connection_generation
    with pytest.raises(OAuthProviderError, match="credential changed"):
        await exchange_and_store_oauth_credentials(
            context,
            "second-code",
            None,
            token_url=context.provider.token_url,
            expected_connection_generation=issued_connection_generation,
        )


GROUP_SCOPE_A = "https://example.test/auth/a"
GROUP_SCOPE_B = "https://example.test/auth/b"


@dataclass
class _ConsentGroup:
    """Two consent group members, the lead built from them, and every code exchange the lead served."""

    lead: OAuthProvider
    member_a: OAuthGroupMember
    member_b: OAuthGroupMember
    exchanges: list[str]


def _consent_group(
    tmp_path: Path,
    *,
    granted_scopes: tuple[str, ...] = (GROUP_SCOPE_A, GROUP_SCOPE_B),
    b_allowed_email_domains: tuple[str, ...] = (),
) -> _ConsentGroup:
    """Build members "a" and "b" of one group whose single sign-in grants `granted_scopes` to an example.test account."""
    exchanges: list[str] = []

    async def exchange(
        _provider: OAuthProvider,
        code: str,
        _client_config: OAuthClientConfig,
        _runtime_paths: RuntimePaths,
        _code_verifier: str | None,
    ) -> OAuthTokenResult:
        assert credential_lifecycle._oauth_provider_adapter_active.get()
        exchanges.append(code)
        return OAuthTokenResult(
            token_data={"token": "group-access", "refresh_token": "group-refresh", "scopes": list(granted_scopes)},
            claims={"sub": "subject-1", "email": "user@example.test", "email_verified": True},
            claims_verified=True,
        )

    def provider(provider_id: str, scope: str, allowed_email_domains: tuple[str, ...] = ()) -> OAuthProvider:
        return OAuthProvider(
            id=provider_id,
            display_name=provider_id.upper(),
            authorization_url="https://oauth.example.test/authorize",
            token_url="https://oauth.example.test/token",  # noqa: S106
            scopes=(scope,),
            credential_service=f"{provider_id}_oauth",
            client_config_services=("group_demo_oauth_client",),
            allowed_email_domains=allowed_email_domains,
            token_exchanger=exchange,
            consent_group=OAuthConsentGroup("demo", "Demo"),
        )

    runtime_paths = _runtime_paths(tmp_path)
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    credentials_manager.save_credentials(
        "group_demo_oauth_client",
        {"client_id": "group-client", "client_secret": "group-secret"},
    )

    def member(oauth_provider: OAuthProvider) -> OAuthGroupMember:
        context = OAuthCredentialContext(
            provider=oauth_provider,
            runtime_paths=runtime_paths,
            credentials_manager=credentials_manager,
            worker_target=_worker_target(),
        )
        return OAuthGroupMember(context, expected_connection_generation=_connection_generation(context))

    provider_a = provider("a", GROUP_SCOPE_A)
    provider_b = provider("b", GROUP_SCOPE_B, b_allowed_email_domains)
    return _ConsentGroup(
        lead=oauth_consent_group_provider((provider_a, provider_b)),
        member_a=member(provider_a),
        member_b=member(provider_b),
        exchanges=exchanges,
    )


async def _connect_group(group: _ConsentGroup) -> OAuthGroupConnectResult:
    return await exchange_and_store_oauth_group_credentials(
        group.lead,
        [group.member_a, group.member_b],
        "test-code",
        None,
        token_url=group.lead.token_url,
    )


@pytest.mark.asyncio
async def test_group_exchange_stores_each_member_under_its_own_provider(tmp_path: Path) -> None:
    """One code exchange connects every member, and each stored copy names its own provider."""
    group = _consent_group(tmp_path)

    result = await _connect_group(group)

    assert result == OAuthGroupConnectResult(connected=("a", "b"), skipped=())
    stored_a, stored_b = _load(group.member_a.context), _load(group.member_b.context)
    assert stored_a is not None
    assert stored_b is not None
    assert stored_a["_oauth_provider"] == "a"
    assert stored_b["_oauth_provider"] == "b"
    assert stored_a["refresh_token"] == stored_b["refresh_token"] == "group-refresh"  # noqa: S105
    assert stored_a["_oauth_claims"] == stored_b["_oauth_claims"]
    assert group.exchanges == ["test-code"]
    assert _connection_generation(group.member_a.context) != group.member_a.expected_connection_generation
    assert _connection_generation(group.member_b.context) != group.member_b.expected_connection_generation


@pytest.mark.asyncio
@pytest.mark.parametrize("unreadable", [False, True], ids=["new-member", "unreadable-prior-grant"])
async def test_group_exchange_skips_a_member_whose_scopes_were_not_granted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    unreadable: bool,
) -> None:
    """A skipped member doesn't block the group or replace an existing connection."""
    logger = _CapturingLogger()
    monkeypatch.setattr(credential_lifecycle, "logger", logger)
    group = _consent_group(tmp_path, granted_scopes=(GROUP_SCOPE_A,))
    context_b = group.member_b.context
    if unreadable:
        _save(context_b, {"token": ACCESS_0})
        group.member_b = replace(group.member_b, expected_connection_generation=_connection_generation(context_b))
        corrupt_oauth_credential_payload(_oauth_credential_database_path(context_b), b"not-a-readable-credential")

    result = await _connect_group(group)

    assert result == OAuthGroupConnectResult(connected=("a",), skipped=(("b", "scopes_not_granted"),))
    assert _load(group.member_a.context) is not None
    if unreadable:
        with pytest.raises(credential_store.OAuthCredentialUnreadableError):
            _load(context_b)
    else:
        assert _load(context_b) is None
    assert logger.info_calls == [("oauth_group_member_skipped", {"provider_id": "b", "reason": "scopes_not_granted"})]


@pytest.mark.asyncio
async def test_group_exchange_skips_a_member_that_rejects_the_account(tmp_path: Path) -> None:
    """A member whose allowed-domain rules refuse the signed-in account stays unconnected."""
    group = _consent_group(tmp_path, b_allowed_email_domains=("other.example",))

    result = await _connect_group(group)

    assert result == OAuthGroupConnectResult(connected=("a",), skipped=(("b", "account_not_allowed"),))
    assert _load(group.member_a.context) is not None
    assert _load(group.member_b.context) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["destination_mismatch", "reauth_required", "temporarily_unavailable"])
async def test_group_exchange_verifies_each_member_before_publishing(
    tmp_path: Path,
    status: providers.OAuthConnectionIssue,
) -> None:
    """Deterministic refusals skip just that member without changing its grant; transient failures keep the new grant."""
    group = _consent_group(tmp_path)
    context = group.member_b.context
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=1.0))
    prior = _load(context)
    generation = _connection_generation(context)
    checks: list[OAuthAccessVerificationContext] = []

    async def verify(verification: OAuthAccessVerificationContext) -> OAuthAccessVerificationResult:
        checks.append(verification)
        return OAuthAccessVerificationResult(status)

    group.member_b = OAuthGroupMember(
        replace(context, provider=replace(context.provider, access_verifier=verify)),
        expected_connection_generation=generation,
    )

    result = await _connect_group(group)

    assert checks == [OAuthAccessVerificationContext("group-access", is_callback=True)]
    assert group.exchanges == ["test-code"]
    assert _load(group.member_a.context) is not None
    if status == "temporarily_unavailable":
        assert result == OAuthGroupConnectResult(connected=("a", "b"), skipped=())
        assert _connection_generation(context) != generation
    else:
        assert result == OAuthGroupConnectResult(connected=("a",), skipped=(("b", "access_not_verified"),))
        assert _load(context) == prior
        assert _connection_generation(context) == generation


@pytest.mark.asyncio
async def test_cancelled_access_verifier_propagates_and_releases_the_adapter_guard(tmp_path: Path) -> None:
    """A live verifier cannot re-enter the lifecycle, and cancellation does not poison subsequent calls."""
    context = _consent_group(tmp_path).member_a.context

    async def verify(_: OAuthAccessVerificationContext) -> OAuthAccessVerificationResult:
        with pytest.raises(RuntimeError, match="cannot re-enter the credential lifecycle"):
            await load_oauth_credentials_snapshot(context)
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await verify_oauth_access(replace(context.provider, access_verifier=verify), {"access_token": "test-access"})
    assert (await load_oauth_credentials_snapshot(context)).credentials is None


@pytest.mark.asyncio
async def test_group_exchange_keeps_a_connection_made_meanwhile(tmp_path: Path) -> None:
    """A member connected after the flow started keeps its newer connection."""
    group = _consent_group(tmp_path)
    _save(group.member_b.context, {"token": "made-meanwhile", "_source": "oauth", "_oauth_provider": "b"})

    result = await _connect_group(group)

    assert result == OAuthGroupConnectResult(connected=("a",), skipped=(("b", "changed"),))
    stored_b = _load(group.member_b.context)
    assert stored_b is not None
    assert stored_b["token"] == "made-meanwhile"  # noqa: S105


@pytest.mark.asyncio
async def test_refresh_cancellation_while_waiting_for_lock_does_not_call_provider(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cancellation before lock ownership must abandon an unaccepted refresh."""
    lock_waiting = threading.Event()
    release_lock = threading.Event()
    provider_called = threading.Event()
    real_begin = credential_store._begin_immediate

    async def refresh(_credentials: Mapping[str, Any]) -> None:
        provider_called.set()

    async def blocked_begin(_connection: sqlite3.Connection) -> None:
        lock_waiting.set()
        await asyncio.to_thread(release_lock.wait)

    context = _context(tmp_path, _FakeOAuthProvider(refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=1.0))
    monkeypatch.setattr(credential_store, "_begin_immediate", blocked_begin)

    refresh_task = asyncio.create_task(refresh_oauth_credentials_with_result(context))
    await asyncio.to_thread(lock_waiting.wait)
    refresh_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await refresh_task
    release_lock.set()
    monkeypatch.setattr(credential_store, "_begin_immediate", real_begin)

    assert not provider_called.is_set()
    assert _load(context) == _credentials(ACCESS_0, CHAIN_0, expires_at=1.0)


@pytest.mark.asyncio
async def test_snapshot_cancellation_while_waiting_for_lock_returns_promptly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A read-only snapshot must remain cancellable before it owns the operation lock."""
    lock_waiting = threading.Event()
    release_lock = threading.Event()

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    async def blocked_begin(_connection: sqlite3.Connection) -> None:
        lock_waiting.set()
        await asyncio.to_thread(release_lock.wait)

    context = _context(tmp_path, _FakeOAuthProvider(unused_refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=FUTURE_EXPIRES_AT))
    monkeypatch.setattr(credential_store, "_begin_read", blocked_begin)
    snapshot_task = asyncio.create_task(load_oauth_credentials_snapshot(context))
    await asyncio.to_thread(lock_waiting.wait)
    snapshot_task.cancel()

    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(snapshot_task, timeout=1)
    finally:
        release_lock.set()


@pytest.mark.asyncio
async def test_blocked_storage_does_not_block_another_credential_scope(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A blocked disk operation must leave the OAuth owner free for another scope."""
    entered = threading.Event()
    release = threading.Event()

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    first = _context(tmp_path / "first", _FakeOAuthProvider(unused_refresh))
    second = _context(tmp_path / "second", _FakeOAuthProvider(unused_refresh))
    _save(first, _credentials(ACCESS_0, CHAIN_0, expires_at=FUTURE_EXPIRES_AT))
    _save(second, _credentials(ACCESS_0, CHAIN_0, expires_at=FUTURE_EXPIRES_AT))
    first_path = credential_store._oauth_credential_database_path(first)
    original_prepare = credential_store._prepare_database_path

    def blocked_prepare(path: Path) -> None:
        if path == first_path:
            entered.set()
            assert release.wait(5), "Storage gate was not released"
        original_prepare(path)

    monkeypatch.setattr(credential_store, "_prepare_database_path", blocked_prepare)
    blocked = asyncio.create_task(credential_lifecycle.load_oauth_credentials_snapshot(first))
    unrelated: asyncio.Task | None = None
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        unrelated = asyncio.create_task(credential_lifecycle.load_oauth_credentials_snapshot(second))
        completed, _ = await asyncio.wait({unrelated}, timeout=1)
        assert unrelated in completed, "Unrelated credential scope waited behind blocked storage"
        assert unrelated.result().credentials is not None
        assert not blocked.done()
    finally:
        release.set()
        await blocked
        if unrelated is not None:
            await unrelated


@pytest.mark.asyncio
async def test_refresh_cancellation_during_sqlite_commit_preserves_rotation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An admitted token rotation must finish COMMIT before repeated cancellation escapes."""
    entered = threading.Event()
    release = threading.Event()
    rotations: list[str] = []
    committed: list[bool] = []

    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any]:
        rotations.append(credentials["refresh_token"])
        return _credentials(f"access-{CHAIN_1}", CHAIN_1, expires_at=FUTURE_EXPIRES_AT)

    context = _context(tmp_path, _FakeOAuthProvider(refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=1.0))
    original_connect = sqlite3.connect

    class ObservedConnection(sqlite3.Connection):
        published = False

        def execute(self, sql: str, parameters: object = ()) -> sqlite3.Cursor:
            if sql.lstrip().startswith("UPDATE oauth_credential_state"):
                self.published = True
            publishing_commit = sql == "COMMIT" and self.published
            if publishing_commit:
                entered.set()
                assert release.wait(5), "Commit gate was not released"
            result = super().execute(sql, parameters)
            if publishing_commit:
                committed.append(True)
            return result

    monkeypatch.setattr(sqlite3, "connect", partial(original_connect, factory=ObservedConnection))
    refreshing = asyncio.create_task(refresh_oauth_credentials_with_result(context))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        refreshing.cancel()
        await asyncio.sleep(0)
        refreshing.cancel()
        await asyncio.sleep(0)
        assert not refreshing.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await refreshing
    assert rotations == [CHAIN_0]
    assert committed == [True]
    stored = _load(context)
    assert stored is not None
    assert stored["refresh_token"] == CHAIN_1


@pytest.mark.asyncio
async def test_refresh_publishes_rotation_before_propagating_cancellation(tmp_path: Path) -> None:
    """A remotely rotated refresh grant is committed before cancellation escapes."""
    provider_rotated = threading.Event()
    release_provider_result = threading.Event()

    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any]:
        assert credentials["refresh_token"] == CHAIN_0
        provider_rotated.set()
        await asyncio.to_thread(release_provider_result.wait)
        return _credentials(f"access-{CHAIN_1}", CHAIN_1, expires_at=FUTURE_EXPIRES_AT)

    context = _context(tmp_path, _FakeOAuthProvider(refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=1.0))
    refresh_task = asyncio.create_task(refresh_oauth_credentials_with_result(context))
    await asyncio.to_thread(provider_rotated.wait)

    refresh_task.cancel()
    await asyncio.sleep(0)
    assert not refresh_task.done()
    release_provider_result.set()

    with pytest.raises(asyncio.CancelledError):
        await refresh_task
    stored = _load(context)
    assert stored is not None
    assert stored["refresh_token"] == CHAIN_1


@pytest.mark.asyncio
async def test_reset_generation_rejects_a_callback_that_was_issued_before_reset(tmp_path: Path) -> None:
    """A callback cannot republish credentials after its target generation is reset."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    context = _context(tmp_path, _FakeOAuthProvider(unused_refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=FUTURE_EXPIRES_AT))
    stale_generation = _connection_generation(context)

    assert await credential_lifecycle.reset_oauth_credentials(context) is True
    with pytest.raises(OAuthProviderError, match="credential changed"):
        await exchange_and_store_oauth_credentials(
            context,
            "stale-code",
            None,
            token_url=context.provider.token_url,
            expected_connection_generation=stale_generation,
        )

    assert _load(context) is None


@pytest.mark.asyncio
async def test_reset_cancellation_while_waiting_for_lock_preserves_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cancellation before the reset transaction owns its lock must abort deletion."""
    lock_waiting = threading.Event()
    release_lock = threading.Event()
    real_begin = credential_store._begin_immediate

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    async def blocked_begin(_connection: sqlite3.Connection) -> None:
        lock_waiting.set()
        await asyncio.to_thread(release_lock.wait)

    context = _context(tmp_path, _FakeOAuthProvider(unused_refresh))
    original = _credentials(ACCESS_0, CHAIN_0, expires_at=FUTURE_EXPIRES_AT)
    _save(context, original)
    generation = credential_lifecycle.oauth_credential_generation(context)
    monkeypatch.setattr(credential_store, "_begin_immediate", blocked_begin)

    reset_task = asyncio.create_task(credential_lifecycle.reset_oauth_credentials(context))
    await asyncio.to_thread(lock_waiting.wait)
    reset_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reset_task
    release_lock.set()
    monkeypatch.setattr(credential_store, "_begin_immediate", real_begin)

    assert _load(context) == original
    assert credential_lifecycle.oauth_credential_generation(context) == generation


@pytest.mark.asyncio
async def test_reset_cancellation_before_sqlite_commit_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A cancelled reset remains non-destructive until its SQLite commit succeeds."""
    commit_waiting = threading.Event()
    commit_cancelled = threading.Event()
    release_commit = threading.Event()

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    context = _context(tmp_path, _FakeOAuthProvider(unused_refresh))
    original = _credentials(ACCESS_0, CHAIN_0, expires_at=FUTURE_EXPIRES_AT)
    _save(context, original)
    generation = credential_lifecycle.oauth_credential_generation(context)
    real_commit = OAuthCredentialTransaction.commit

    async def blocked_commit(transaction: OAuthCredentialTransaction) -> None:
        commit_waiting.set()
        try:
            await asyncio.to_thread(release_commit.wait)
        except asyncio.CancelledError:
            commit_cancelled.set()
            raise
        await real_commit(transaction)

    monkeypatch.setattr(OAuthCredentialTransaction, "commit", blocked_commit)

    reset_task = asyncio.create_task(credential_lifecycle.reset_oauth_credentials(context))
    await asyncio.to_thread(commit_waiting.wait)
    reset_task.cancel()
    await asyncio.to_thread(commit_cancelled.wait)
    release_commit.set()

    with pytest.raises(asyncio.CancelledError):
        await reset_task
    assert _load(context) == original
    assert credential_lifecycle.oauth_credential_generation(context) == generation


@pytest.mark.asyncio
async def test_terminal_refresh_rejection_deletes_locked_credentials_without_logging_tokens(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A structured terminal rejection invalidates without exposing token data."""
    logger = _CapturingLogger()
    monkeypatch.setattr(credential_lifecycle, "logger", logger)

    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any]:
        assert credentials["refresh_token"] == CHAIN_0
        message = "dead refresh grant"
        raise OAuthRefreshRejectedError(
            message,
            oauth_error=INVALID_ROTATION,
            oauth_error_description=f"provider detail must not log {CHAIN_0}",
        )

    context = _context(tmp_path, _FakeOAuthProvider(refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=1.0))

    with pytest.raises(OAuthRefreshRejectedError) as exc_info:
        await refresh_oauth_credentials_with_result(context)

    assert str(exc_info.value) == "OAuth credential refresh failed"
    assert exc_info.value.oauth_error == INVALID_ROTATION
    assert exc_info.value.oauth_error_description is None
    assert _load(context) is None
    assert logger.warning_calls == [
        (
            "oauth_credentials_refresh_failed",
            {
                "provider_id": "demo_provider",
                "credential_service": "demo_oauth",
                "reason": "refresh_rejected",
                "has_refresh_token": True,
                "expires_at": 1.0,
                "error_type": "OAuthRefreshRejectedError",
                "oauth_error": INVALID_ROTATION,
            },
        ),
    ]
    _assert_no_token_values_logged(logger)


@pytest.mark.asyncio
async def test_nonterminal_refresh_failure_preserves_credentials_and_bounds_logs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Transient and unknown errors keep credentials and produce bounded logs."""
    logger = _CapturingLogger()
    monkeypatch.setattr(credential_lifecycle, "logger", logger)
    provider_error = f"invalid_grant appears only in provider text with {CHAIN_0} " + ("x" * 10_000)

    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any]:
        assert credentials["refresh_token"] == CHAIN_0
        message = "provider unavailable"
        raise OAuthProviderError(message, oauth_error=provider_error)

    context = _context(tmp_path, _FakeOAuthProvider(refresh))
    original = _credentials(ACCESS_0, CHAIN_0, expires_at=1.0)
    _save(context, original)

    with pytest.raises(OAuthProviderError) as exc_info:
        await refresh_oauth_credentials_with_result(context)

    assert type(exc_info.value) is OAuthProviderError
    assert str(exc_info.value) == "OAuth credential refresh failed"
    assert provider_error not in str(exc_info.value)
    assert _load(context) == original
    assert logger.warning_calls[0][1]["reason"] == "provider_refresh_failed"
    assert logger.warning_calls[0][1]["oauth_error"] == "unrecognized"
    assert provider_error not in repr(logger.warning_calls)
    _assert_no_token_values_logged(logger)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transport_error", "expected_diagnostics"),
    [
        pytest.param(
            httpx2.ConnectTimeout("secret-transport-detail"),
            {"transport_error_category": "timeout", "transport_error_type": "ConnectTimeout"},
            id="connect-timeout",
        ),
        pytest.param(
            httpx2.ReadTimeout("secret-transport-detail"),
            {"transport_error_category": "timeout", "transport_error_type": "ReadTimeout"},
            id="read-timeout",
        ),
        pytest.param(
            type("secret-provider-class", (httpx2.ReadTimeout,), {})("secret-transport-detail"),
            {"transport_error_category": "timeout", "transport_error_type": "ReadTimeout"},
            id="provider-subclass-name-is-not-logged",
        ),
        pytest.param(
            httpx2.ConnectError("secret-transport-detail"),
            {"transport_error_category": "network", "transport_error_type": "NetworkError"},
            id="connect-error",
        ),
        pytest.param(
            httpx.ConnectError("secret-transport-detail"),
            {"transport_error_category": "network", "transport_error_type": "NetworkError"},
            id="discovery-httpx-connect-error",
        ),
        pytest.param(
            requests_exceptions.ReadTimeout("secret-transport-detail"),
            {"transport_error_category": "timeout", "transport_error_type": "ReadTimeout"},
            id="google-requests-timeout",
        ),
        pytest.param(
            json.JSONDecodeError("secret-transport-detail", "secret-response-body", 0),
            {"transport_error_category": "invalid_response", "transport_error_type": "JSONDecodeError"},
            id="non-json-response",
        ),
        pytest.param(
            UnicodeDecodeError("utf-8", b"secret-response-body", 0, 1, "secret-transport-detail"),
            {"transport_error_category": "invalid_response", "transport_error_type": "UnicodeDecodeError"},
            id="non-utf8-response",
        ),
        pytest.param(
            OAuthTokenResponseBodyError("secret-transport-detail"),
            {"transport_error_category": "invalid_response", "transport_error_type": "OAuthTokenResponseBodyError"},
            id="non-object-json-response",
        ),
        pytest.param(
            TimeoutError("secret-transport-detail"),
            {"transport_error_category": "timeout", "transport_error_type": "TimeoutError"},
            id="refresh-deadline",
        ),
    ],
)
async def test_refresh_failure_logs_safe_transport_cause(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    transport_error: Exception,
    expected_diagnostics: dict[str, object],
) -> None:
    """Provider wrappers retain bounded transport diagnostics without leaking their details."""
    logger = _CapturingLogger()
    monkeypatch.setattr(credential_lifecycle, "logger", logger)
    cause = transport_error
    if isinstance(cause, requests_exceptions.RequestException):
        cause = GoogleTransportError("secret-google-detail")
        cause.__cause__ = transport_error

    async def refresh(_credentials: Mapping[str, Any]) -> dict[str, Any]:
        message = f"secret-provider-detail {CHAIN_0}"
        raise OAuthProviderError(message) from cause

    context = _context(tmp_path, _FakeOAuthProvider(refresh))
    original = _credentials(ACCESS_0, CHAIN_0, expires_at=1.0)
    _save(context, original)

    with pytest.raises(OAuthProviderError) as exc_info:
        await refresh_oauth_credentials_with_result(context)

    assert type(exc_info.value) is OAuthProviderError
    assert _load(context) == original
    diagnostics = logger.warning_calls[0][1]
    assert expected_diagnostics.items() <= diagnostics.items()
    assert "secret-" not in repr(logger.warning_calls)
    _assert_no_token_values_logged(logger)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("repeat_seconds", "expected_grants"),
    [
        pytest.param(0.4, 2, id="repeat-succeeds"),
        pytest.param(1.5, 3, id="repeat-exceeds-deadline"),
    ],
)
async def test_repeat_after_lost_refresh_response_releases_lock_before_waiting_caller_gives_up(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    repeat_seconds: float,
    expected_grants: int,
) -> None:
    """Scaled 1:5: a full read timeout plus the repeat must still let a same-credential lock waiter succeed.

    At 1:5 the waiter has 1 second to spare after the grant deadline; 1:10 left half a second, which a busy CI runner
    could spend.
    """
    scale = 0.2
    monkeypatch.setattr(
        credential_store,
        "_LOCK_WAIT_TIMEOUT_SECONDS",
        credential_store._LOCK_WAIT_TIMEOUT_SECONDS * scale,
    )
    monkeypatch.setattr(providers, "_REFRESH_GRANT_DEADLINE_SECONDS", providers._REFRESH_GRANT_DEADLINE_SECONDS * scale)
    monkeypatch.setattr(providers, "_REFRESH_REPEAT_MIN_SECONDS", providers._REFRESH_REPEAT_MIN_SECONDS * scale)
    first_attempt = DelayedTokenEndpointOutcome(
        providers._DEFAULT_AUTHORIZE_TIMEOUT_SECONDS * scale,
        lambda request: httpx2.ReadTimeout("timed out", request=request),
    )
    first_request = threading.Event()
    presented = serve_token_endpoint(
        monkeypatch,
        [
            first_attempt,
            DelayedTokenEndpointOutcome(repeat_seconds, rotated_token_response()),
            rotated_token_response(),
        ],
        request_received=first_request,
    )
    provider = OAuthProvider(
        id="demo_provider",
        display_name="Demo Provider",
        authorization_url="https://oauth.example.test/authorize",
        token_url=_FakeOAuthProvider.token_url,
        scopes=(),
        credential_service="demo_oauth",
        client_config_services=("demo_oauth_client",),
        token_endpoint_auth_method="none",  # noqa: S106
        allow_empty_scopes=True,
    )
    context = _context(tmp_path, cast("_FakeOAuthProvider", provider))
    original = _credentials(ACCESS_0, CHAIN_0, expires_at=1.0)
    _save(context, original)

    first = asyncio.create_task(refresh_oauth_credentials_with_result(context))
    await asyncio.to_thread(first_request.wait)
    waiting = asyncio.create_task(refresh_oauth_credentials_with_result(context))
    first_outcome, waiting_result = await asyncio.gather(first, waiting, return_exceptions=True)

    assert isinstance(waiting_result, credential_lifecycle.OAuthCredentialsRefreshResult)
    assert waiting_result.credentials is not None
    assert waiting_result.credentials["refresh_token"] == "rotated-refresh-token"  # noqa: S105
    assert _load(context) == waiting_result.credentials
    if expected_grants == 2:
        assert isinstance(first_outcome, credential_lifecycle.OAuthCredentialsRefreshResult)
        assert first_outcome.credentials == waiting_result.credentials
        assert waiting_result.refreshed is False
    else:
        assert type(first_outcome) is OAuthProviderError
        assert waiting_result.refreshed is True
    assert presented == [CHAIN_0] * expected_grants


def test_refresh_failure_diagnostics_ignore_unrecognized_cyclic_causes() -> None:
    """An unknown exception cannot spoof a known transport name or cause an endless traversal."""
    error = type("ReadTimeout", (RuntimeError,), {})("secret-provider-detail")
    error.__cause__ = error

    assert credential_lifecycle._oauth_refresh_failure_diagnostics(error) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("http_module", [httpx2, httpx], ids=["authlib-httpx2", "discovery-httpx"])
@pytest.mark.parametrize(("status_code", "oauth_error"), [(429, None), (503, None), (400, "invalid_grant")])
async def test_refresh_failure_logs_http_status_without_provider_response(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status_code: int,
    oauth_error: str | None,
    http_module: ModuleType,
) -> None:
    """HTTP status remains visible without request/response contents or changed invalidation."""
    logger = _CapturingLogger()
    monkeypatch.setattr(credential_lifecycle, "logger", logger)
    request = http_module.Request("POST", "https://provider.example/token?secret=query", content=b"secret-request")
    response = http_module.Response(status_code, request=request, content=b"secret-response")
    transport_error = http_module.HTTPStatusError("secret-transport-detail", request=request, response=response)

    async def refresh(_credentials: Mapping[str, Any]) -> dict[str, Any]:
        message = "secret-provider-detail"
        raise OAuthProviderError(message, oauth_error=oauth_error) from transport_error

    context = _context(tmp_path, _FakeOAuthProvider(refresh))
    original = _credentials(ACCESS_0, CHAIN_0, expires_at=1.0)
    _save(context, original)

    with pytest.raises(OAuthProviderError) as exc_info:
        await refresh_oauth_credentials_with_result(context)

    assert isinstance(exc_info.value, OAuthRefreshRejectedError) is (oauth_error is not None)
    assert _load(context) == (None if oauth_error is not None else original)
    diagnostics = logger.warning_calls[0][1]
    assert diagnostics["transport_error_category"] == "http_status"
    assert diagnostics["transport_error_type"] == "HTTPStatusError"
    assert diagnostics["http_status_code"] == status_code
    assert "secret" not in repr(logger.warning_calls)
    assert "provider.example" not in repr(logger.warning_calls)
    _assert_no_token_values_logged(logger)


@pytest.mark.asyncio
@pytest.mark.parametrize("attribute", ["response", "status_code"])
@pytest.mark.parametrize("oauth_error", [None, "invalid_grant"], ids=["transient", "terminal"])
async def test_refresh_failure_preserves_oauth_error_when_status_metadata_raises(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    attribute: str,
    oauth_error: str | None,
) -> None:
    """Broken diagnostic properties cannot replace the refresh error or change invalidation."""
    logger = _CapturingLogger()
    monkeypatch.setattr(credential_lifecycle, "logger", logger)
    request = httpx2.Request("POST", "https://provider.example/token?secret=query")
    response = httpx2.Response(503, request=request)
    transport_error = httpx2.HTTPStatusError("secret-transport-detail", request=request, response=response)

    def unreadable_metadata(_self: object) -> None:
        message = "secret-metadata-detail"
        raise RuntimeError(message)

    metadata_owner = type(transport_error) if attribute == "response" else type(response)
    monkeypatch.setattr(metadata_owner, attribute, property(unreadable_metadata), raising=False)

    async def refresh(_credentials: Mapping[str, Any]) -> dict[str, Any]:
        message = "secret-provider-detail"
        raise OAuthProviderError(message, oauth_error=oauth_error) from transport_error

    context = _context(tmp_path, _FakeOAuthProvider(refresh))
    original = _credentials(ACCESS_0, CHAIN_0, expires_at=1.0)
    _save(context, original)

    with pytest.raises(OAuthProviderError, match="OAuth credential refresh failed") as exc_info:
        await refresh_oauth_credentials_with_result(context)

    assert isinstance(exc_info.value, OAuthRefreshRejectedError) is (oauth_error is not None)
    assert _load(context) == (None if oauth_error is not None else original)
    diagnostics = logger.warning_calls[0][1]
    assert diagnostics["transport_error_category"] == "http_status"
    assert diagnostics["transport_error_type"] == "HTTPStatusError"
    assert "http_status_code" not in diagnostics
    assert "secret" not in repr(logger.warning_calls)
    _assert_no_token_values_logged(logger)


def test_sync_refresh_uses_same_scope_transaction(tmp_path: Path) -> None:
    """The synchronous provider adapter delegates persistence to the lifecycle."""
    caller_thread = threading.get_ident()
    observed: list[str] = []

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    context = _context(tmp_path, _FakeOAuthProvider(unused_refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=1.0))

    def refresh(credentials: Mapping[str, Any]) -> dict[str, Any]:
        assert threading.get_ident() != caller_thread
        observed.append(str(credentials["refresh_token"]))
        return _credentials(f"access-{CHAIN_1}", CHAIN_1, expires_at=FUTURE_EXPIRES_AT)

    result = refresh_oauth_credentials_sync(context, refresh)

    assert result.refreshed is True
    assert observed == [CHAIN_0]
    assert _load(context) == result.credentials


def test_sync_refresh_adapter_reentrancy_fails_instead_of_deadlocking(tmp_path: Path) -> None:
    """A sync adapter cannot synchronously re-enter the lifecycle owner it blocks."""
    process_context = multiprocessing.get_context("spawn")
    result_queue = process_context.Queue()
    process = process_context.Process(target=_run_nested_sync_refresh, args=(str(tmp_path), result_queue))

    process.start()
    # Starting a fresh interpreter and importing MindRoom takes seconds on a busy machine. The deadline only bounds a
    # hang: it stays 15 s above the credential store's write-lock wait, so a missing reentry guard fails on the result
    # check below with the store's lock timeout instead of being killed here.
    process.join(timeout=credential_store._LOCK_WAIT_TIMEOUT_SECONDS + 15)
    if process.is_alive():
        process.terminate()
        process.join()

    assert process.exitcode == 0
    assert result_queue.get(timeout=1) == "RuntimeError"


@pytest.mark.asyncio
async def test_async_refresh_adapter_reentrancy_fails_instead_of_deadlocking(tmp_path: Path) -> None:
    """An async provider adapter cannot recursively acquire its credential write transaction."""
    context: OAuthCredentialContext

    async def recursive_refresh(_credentials: Mapping[str, Any]) -> None:
        await refresh_oauth_credentials_with_result(context)

    context = _context(tmp_path, _FakeOAuthProvider(recursive_refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=1.0))

    with pytest.raises(RuntimeError, match="cannot re-enter"):
        await asyncio.wait_for(refresh_oauth_credentials_with_result(context), timeout=1)


@pytest.mark.asyncio
async def test_sync_refresh_rejects_changed_connection_generation_before_adapter(tmp_path: Path) -> None:
    """A stale materialized client cannot adopt credentials from a replacement account."""

    async def unused_refresh(_credentials: Mapping[str, Any]) -> None:
        return None

    context = _context(tmp_path, _FakeOAuthProvider(unused_refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=1.0))
    account_a_generation = _connection_generation(context)
    await exchange_and_store_oauth_credentials(
        context,
        "account-b-code",
        None,
        token_url=context.provider.token_url,
        expected_connection_generation=account_a_generation,
    )
    adapter_called = False

    def stale_adapter(_credentials: Mapping[str, Any]) -> None:
        nonlocal adapter_called
        adapter_called = True

    with pytest.raises(OAuthCredentialConflictError):
        refresh_oauth_credentials_sync(
            context,
            stale_adapter,
            expected_connection_generation=account_a_generation,
        )

    assert not adapter_called
    current = _load(context)
    assert current is not None
    assert current["token"] == "callback-access"  # noqa: S105


@pytest.mark.asyncio
async def test_sync_refresh_on_event_loop_cannot_deadlock_behind_async_same_scope_transaction(
    tmp_path: Path,
) -> None:
    """Sync tools wait on an independent transaction loop, never on their blocked caller loop."""
    async_refresh_started = threading.Event()
    release_async_refresh = threading.Event()
    caller_thread = threading.get_ident()
    sync_refresh_thread: list[int] = []

    async def refresh(credentials: Mapping[str, Any]) -> dict[str, Any] | None:
        if credentials["refresh_token"] != CHAIN_0:
            return None
        async_refresh_started.set()
        await asyncio.to_thread(release_async_refresh.wait)
        return _credentials(f"access-{CHAIN_1}", CHAIN_1, expires_at=1.0)

    context = _context(tmp_path, _FakeOAuthProvider(refresh))
    _save(context, _credentials(ACCESS_0, CHAIN_0, expires_at=1.0))
    async_task = asyncio.create_task(refresh_oauth_credentials_with_result(context))
    await asyncio.to_thread(async_refresh_started.wait)

    releaser = threading.Thread(target=release_async_refresh.set)
    releaser.start()

    def sync_refresh(credentials: Mapping[str, Any]) -> None:
        sync_refresh_thread.append(threading.get_ident())
        assert credentials["refresh_token"] == CHAIN_1

    sync_result = refresh_oauth_credentials_sync(context, sync_refresh)
    releaser.join()
    async_result = await async_task

    assert async_result.refreshed is True
    assert sync_result.credentials == async_result.credentials
    assert sync_refresh_thread
    assert sync_refresh_thread[0] != caller_thread
