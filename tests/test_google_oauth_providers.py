"""Tests for built-in Google OAuth provider definitions."""

from __future__ import annotations

import ast
import asyncio
import base64
import hmac
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlparse

import httpx
import httpx2
import jwt
import pytest
from authlib.integrations.httpx_client import AsyncOAuth2Client
from httpx import AsyncClient

from mindroom.constants import resolve_runtime_paths
from mindroom.credentials import manager as credentials_module
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.credentials.policy import RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY
from mindroom.oauth import google_platform_relay
from mindroom.oauth.client import ScopedOAuthClientMixin
from mindroom.oauth.credential_lifecycle import oauth_credentials_have_required_scopes
from mindroom.oauth.google import (
    _GOOGLE_IDENTITY_SCOPES,
    _GOOGLE_PROVISIONED_CLIENT_FETCHED_AT_KEY,
    _GOOGLE_PROVISIONED_CLIENT_TTL_SECONDS,
    _google_runtime_bootstrapper,
    _google_token_parser,
    google_oauth_provider,
    google_oauth_providers,
    google_service_scopes,
)
from mindroom.oauth.providers import (
    OAuthClientConfig,
    OAuthConnectionRequired,
    OAuthConsentGroup,
    OAuthProviderError,
    OAuthRuntimeBootstrapper,
    OAuthTokenEndpointChangedError,
    is_terminal_oauth_refresh_error_code,
    oauth_connection_required_payload,
    oauth_consent_group_provider,
)
from mindroom.oauth.service import (
    _build_oauth_reconnect_instruction,
    build_oauth_connect_instruction,
    oauth_public_base_url,
)
from tests.oauth_test_utils import oauth_authorization_url

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager

GOOGLE_AUTHORIZATION_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"  # noqa: S105
PROVISIONED_CLIENT_ID = "provisioned-client.apps.googleusercontent.com"
PROVISIONED_CLIENT_SECRET = "provisioned-client-secret"  # noqa: S105
GOOGLE_EXTRA_AUTH_PARAMS = {
    "access_type": "offline",
    "include_granted_scopes": "true",
    "prompt": "consent",
}
GOOGLE_NARROW_EXTRA_AUTH_PARAMS = {
    "access_type": "offline",
    "prompt": "consent",
}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("invalid_grant", True),
        (" Invalid_Refresh_Token ", True),
        ("bad_refresh_token", True),
        ("temporarily_unavailable", False),
        (None, False),
    ],
)
def test_terminal_oauth_refresh_error_classification(value: object, expected: bool) -> None:
    """All refresh paths should share one normalized terminal-code policy."""
    assert is_terminal_oauth_refresh_error_code(value) is expected


_CALENDAR_SCOPES = (
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/calendar.calendarlist.readonly",
    "https://www.googleapis.com/auth/calendar.freebusy",
    "https://www.googleapis.com/auth/calendar.settings.readonly",
)


@pytest.mark.parametrize(
    (
        "provider_id",
        "display_name",
        "tool_config_service",
        "service_scopes",
        "status_capabilities",
        "include_granted_scopes",
    ),
    [
        (
            "google_calendar",
            "Google Calendar",
            "google_calendar",
            _CALENDAR_SCOPES,
            ("Calendar event read/write",),
            True,
        ),
        (
            "google_cloud",
            "Google Cloud",
            None,
            ("https://www.googleapis.com/auth/cloud-platform.read-only",),
            ("Read-only Google Cloud API access",),
            False,
        ),
        (
            "google_docs",
            "Google Docs",
            "google_docs",
            ("https://www.googleapis.com/auth/documents",),
            ("Docs create and read", "Docs editing"),
            False,
        ),
        (
            "google_drive",
            "Google Drive",
            "google_drive",
            ("https://www.googleapis.com/auth/drive",),
            ("Drive file search and read", "Drive file upload and organization"),
            True,
        ),
        (
            "google_gmail",
            "Gmail",
            "gmail",
            ("https://www.googleapis.com/auth/gmail.modify", "https://www.googleapis.com/auth/gmail.settings.basic"),
            ("Gmail read, send, draft, and mailbox management", "Gmail filters"),
            True,
        ),
        (
            "google_sheets",
            "Google Sheets",
            "google_sheets",
            ("https://www.googleapis.com/auth/spreadsheets",),
            ("Sheets read/write",),
            True,
        ),
        (
            "google_tasks",
            "Google Tasks",
            "google_tasks",
            ("https://www.googleapis.com/auth/tasks",),
            ("Tasks read/write",),
            False,
        ),
    ],
)
def test_each_google_provider_declares_its_service_on_the_shared_google_contract(
    provider_id: str,
    display_name: str,
    tool_config_service: str | None,
    service_scopes: tuple[str, ...],
    status_capabilities: tuple[str, ...],
    include_granted_scopes: bool,
) -> None:
    """Every built-in Google provider keeps its service-specific metadata and the shared Google OAuth metadata."""
    provider = google_oauth_provider(provider_id)
    provider_prefix = provider_id.upper()

    assert (provider.id, provider.display_name) == (provider_id, display_name)
    assert provider.scopes == (*_GOOGLE_IDENTITY_SCOPES, *service_scopes)
    assert provider.credential_service == f"{provider_id}_oauth"
    assert provider.tool_config_service == tool_config_service
    assert provider.client_config_services == (f"{provider_id}_oauth_client",)
    assert provider.status_capabilities == status_capabilities
    assert provider.authorization_url == GOOGLE_AUTHORIZATION_URL
    assert provider.token_url == GOOGLE_TOKEN_URL
    assert provider.shared_client_config_services == ("google_oauth_client",)
    assert provider.allowed_email_domains_env == (
        f"{provider_prefix}_ALLOWED_EMAIL_DOMAINS",
        f"MINDROOM_OAUTH_{provider_prefix}_ALLOWED_EMAIL_DOMAINS",
    )
    assert provider.allowed_hosted_domains_env == (
        f"{provider_prefix}_ALLOWED_HOSTED_DOMAINS",
        f"MINDROOM_OAUTH_{provider_prefix}_ALLOWED_HOSTED_DOMAINS",
    )
    assert provider.extra_auth_params == (
        GOOGLE_EXTRA_AUTH_PARAMS if include_granted_scopes else GOOGLE_NARROW_EXTRA_AUTH_PARAMS
    )
    assert provider.pkce_code_challenge_method == "S256"
    assert isinstance(provider.runtime_bootstrapper, OAuthRuntimeBootstrapper)
    assert provider.runtime_bootstrapper.resolve is _google_runtime_bootstrapper
    assert provider.token_parser is _google_token_parser


@pytest.mark.parametrize("provider_id", [provider.id for provider in google_oauth_providers()])
def test_google_provider_definitions_compare_equal(provider_id: str) -> None:
    """Rebuilding a provider preserves its value, including its bootstrap callbacks."""
    provider = google_oauth_provider(provider_id)
    rebuilt = google_oauth_provider(provider_id)

    assert isinstance(provider.runtime_bootstrapper, OAuthRuntimeBootstrapper)
    assert provider.runtime_bootstrapper == rebuilt.runtime_bootstrapper
    assert provider == rebuilt


def test_builtin_google_workspace_providers_join_the_google_consent_group() -> None:
    """Providers whose scopes are unverified on the provisioned client keep their own sign-ins."""
    groups = {p.id: p.consent_group for p in google_oauth_providers()}
    assert groups.pop("google_cloud") is None
    assert groups.pop("google_gmail") is None
    assert set(groups.values()) == {OAuthConsentGroup("google", "Google")}


def test_consent_group_provider_asks_for_each_required_scope_once() -> None:
    """The lead drops its optional scope and does not repeat scopes shared by the members."""
    calendar = google_oauth_provider("google_calendar")
    gmail = replace(google_oauth_provider("google_gmail"), consent_group=calendar.consent_group)
    lead = oauth_consent_group_provider((gmail, calendar))
    assert lead.id == "google_gmail"
    assert lead.scopes == (*gmail.required_scopes, *[s for s in calendar.scopes if s not in gmail.scopes])
    assert not lead.optional_scopes


def test_consent_group_provider_refuses_mixed_groups() -> None:
    """A lead provider is built only from a non-empty list of members in one consent group."""
    calendar = google_oauth_provider("google_calendar")
    other = replace(calendar, id="other", consent_group=OAuthConsentGroup("other", "Other"))
    with pytest.raises(OAuthProviderError):
        oauth_consent_group_provider((calendar, other))
    with pytest.raises(OAuthProviderError):
        oauth_consent_group_provider(())
    with pytest.raises(OAuthProviderError):
        oauth_consent_group_provider((calendar, google_oauth_provider("google_gmail")))


@pytest.mark.parametrize(
    ("key", "display_name", "message"),
    [("Not A Service", "Google", "Service name can only include"), ("google", "  ", "must have a display name")],
)
def test_consent_group_rejects_an_invalid_key_or_blank_name(key: str, display_name: str, message: str) -> None:
    """A consent group needs a valid key and a visible name."""
    with pytest.raises(ValueError, match=message):
        OAuthConsentGroup(key, display_name)


def test_a_blank_exported_domain_restriction_does_not_hide_the_env_file_one(tmp_path: Path) -> None:
    """A blank export, as a compose passthrough of an unset variable produces, must not lift a `.env` restriction."""
    (tmp_path / ".env").write_text(
        "GOOGLE_DRIVE_ALLOWED_HOSTED_DOMAINS=example.com\nGOOGLE_DRIVE_ALLOWED_EMAIL_DOMAINS=example.org\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={"GOOGLE_DRIVE_ALLOWED_HOSTED_DOMAINS": "", "GOOGLE_DRIVE_ALLOWED_EMAIL_DOMAINS": " "},
    )
    provider = google_oauth_provider("google_drive")

    assert provider.resolved_allowed_hosted_domains(runtime_paths) == ("example.com",)
    assert provider.resolved_allowed_email_domains(runtime_paths) == ("example.org",)


@pytest.mark.parametrize("scope_field", ["scopes", "scope"])
@pytest.mark.parametrize(
    ("requested_scope", "response_scope", "expected_scope"),
    [
        (None, None, None),
        (
            None,
            "https://www.googleapis.com/auth/calendar.readonly",
            "https://www.googleapis.com/auth/calendar.readonly",
        ),
        ("openid", None, "openid"),
        (
            "openid",
            "https://www.googleapis.com/auth/calendar.readonly",
            "https://www.googleapis.com/auth/calendar.readonly",
        ),
    ],
)
def test_calendar_refresh_preserves_grant_without_requesting_new_scopes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested_scope: str | None,
    response_scope: str | None,
    expected_scope: str | None,
    scope_field: str,
) -> None:
    """Refreshing an older broad grant must not request newly configured scopes."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={},
    )
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "google_oauth_client",
        {"client_id": "client-id", "client_secret": PROVISIONED_CLIENT_SECRET},
    )
    provider = replace(
        google_oauth_provider("google_calendar"),
        extra_token_params={"scope": requested_scope} if requested_scope is not None else {},
    )
    granted_scopes = [*_GOOGLE_IDENTITY_SCOPES, "https://www.googleapis.com/auth/calendar"]
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        response: dict[str, object] = {"access_token": "new-access-token", "expires_in": 3600}
        if response_scope is not None:
            response["scope"] = response_scope
        return httpx2.Response(200, json=response)

    def client_factory(**kwargs: object) -> AsyncOAuth2Client:
        return AsyncOAuth2Client(transport=httpx2.MockTransport(handler), **kwargs)

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", client_factory)
    refreshed = asyncio.run(
        provider.refresh_token_data(
            {
                "token": "old-access-token",
                "refresh_token": "refresh-token",
                "token_uri": GOOGLE_TOKEN_URL,
                "client_id": "client-id",
                "expires_at": 1.0,
                scope_field: granted_scopes if scope_field == "scopes" else " ".join(granted_scopes),
                "_oauth_claims": {"email": "alice@example.test", "email_verified": True, "sub": "subject-1"},
                "_oauth_claims_verified": True,
            },
            runtime_paths,
        ),
    )

    assert len(requests) == 1
    assert requests[0].url == GOOGLE_TOKEN_URL
    body = parse_qs(requests[0].content.decode(), keep_blank_values=True)
    assert body["grant_type"] == ["refresh_token"]
    if requested_scope is None:
        assert "scope" not in body
    else:
        assert body["scope"] == [requested_scope]
    assert refreshed is not None
    assert refreshed["refresh_token"] == "refresh-token"  # noqa: S105
    assert refreshed["scopes"] == (granted_scopes if expected_scope is None else expected_scope.split())


def test_google_exchange_defaults_to_requested_scopes_when_response_omits_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Initial authorization retains configured scopes when Google omits scope."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={},
    )
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "google_oauth_client",
        {"client_id": "client-id", "client_secret": PROVISIONED_CLIENT_SECRET},
    )
    provider = google_oauth_provider("google_calendar")

    def client_factory(**kwargs: object) -> AsyncOAuth2Client:
        assert kwargs["scope"] == provider.scopes
        return AsyncOAuth2Client(
            transport=httpx2.MockTransport(
                lambda _request: httpx2.Response(
                    200,
                    json={"access_token": "access-token", "id_token": "identity-token"},
                ),
            ),
            **kwargs,
        )

    monkeypatch.setattr("authlib.integrations.httpx_client.AsyncOAuth2Client", client_factory)
    monkeypatch.setattr(
        "google.oauth2.id_token.verify_oauth2_token",
        lambda *_args: {"email": "alice@example.test", "email_verified": True, "sub": "subject-1"},
    )

    result = asyncio.run(
        provider.exchange_code(
            "auth-code",
            runtime_paths,
            token_url=provider.token_url,
            code_verifier="pkce-verifier",
        ),
    )

    assert result.token_data["scopes"] == list(provider.scopes)


def test_google_token_parser_bounds_identity_certificate_fetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Identity verification must not outlive the credential transaction lock budget."""
    captured_timeouts: list[object] = []

    class _Request:
        def __call__(
            self,
            _url: str,
            *,
            method: str = "GET",
            timeout: float = 120.0,
        ) -> object:
            assert method == "GET"
            captured_timeouts.append(timeout)
            return object()

    def verify_token(
        _id_token: str,
        request: Callable[..., object],
        _audience: str,
    ) -> dict[str, object]:
        request("https://www.googleapis.com/oauth2/v1/certs", method="GET")
        return {"sub": "subject-1", "email": "alice@example.com", "email_verified": True}

    monkeypatch.setattr("google.auth.transport.requests.Request", _Request)
    monkeypatch.setattr("google.oauth2.id_token.verify_oauth2_token", verify_token)
    provider = google_oauth_provider("google_drive")
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)

    result = _google_token_parser(
        provider,
        {"access_token": "access-token", "id_token": "identity-token"},
        OAuthClientConfig(
            client_id="client-id",
            client_secret=PROVISIONED_CLIENT_SECRET,
            redirect_uri="http://localhost:8765/api/oauth/google_drive/callback",
        ),
        runtime_paths,
    )

    assert result.claims["sub"] == "subject-1"
    assert captured_timeouts == [20.0]


def _install_provisioning_transport(
    monkeypatch: pytest.MonkeyPatch,
    provisioning_url: str = "https://provisioning.example",
    *,
    client_id: str = PROVISIONED_CLIENT_ID,
    client_secret: str = PROVISIONED_CLIENT_SECRET,
    status_code: int = 200,
) -> list[httpx.Request]:
    """Install a provisioning transport that validates paired-client authentication."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url == f"{provisioning_url}/v1/local-mindroom/oauth/google-client"
        assert request.headers["X-Local-MindRoom-Client-Id"] == "local-client"
        assert request.headers["X-Local-MindRoom-Client-Secret"] == "local-secret"
        return httpx.Response(
            status_code,
            json={
                "client_id": client_id,
                "client_secret": client_secret,
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def client_factory(**kwargs: object) -> httpx.AsyncClient:
        return real_async_client(transport=transport, **kwargs)

    monkeypatch.setattr("mindroom.oauth.google.httpx.AsyncClient", client_factory)
    return requests


def _paired_runtime_paths(tmp_path: Path) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MINDROOM_PROVISIONING_URL": "https://provisioning.example",
            "MINDROOM_LOCAL_CLIENT_ID": "local-client",
            "MINDROOM_LOCAL_CLIENT_SECRET": "local-secret",
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("custom_client", "observed_operation"),
    [(True, "read"), (False, "read"), (False, "manager"), (False, "save")],
    ids=["custom-read", "provisioned-read", "provisioned-manager", "provisioned-save"],
)
async def test_google_bootstrap_client_storage_stays_off_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    custom_client: bool,
    observed_operation: str,
) -> None:
    """Custom config reads and provisioned config reads/writes leave the owner loop free."""
    owner_thread = threading.get_ident()
    requests = _install_provisioning_transport(monkeypatch)
    runtime_paths = _paired_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    service = "google_drive_oauth_client" if custom_client else "google_oauth_client"
    manager.save_credentials(
        service,
        {
            "client_id": "previous-client.apps.googleusercontent.com",
            "client_secret": "previous-secret",
            RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: not custom_client,
            _GOOGLE_PROVISIONED_CLIENT_FETCHED_AT_KEY: 0.0,
        },
    )
    client_path = manager.get_credentials_path(service)
    original_read = credentials_module._read_credentials_payload
    original_save = manager.save_credentials
    operations: set[str] = set()

    def observed_read(path: Path) -> bytes | None:
        if path == client_path:
            assert threading.get_ident() != owner_thread, "Google client read blocked the event loop"
            operations.add("read")
        return original_read(path)

    def observed_manager(paths: RuntimePaths) -> CredentialsManager:
        assert threading.get_ident() != owner_thread, "Google client path resolution blocked the event loop"
        operations.add("manager")
        return get_runtime_credentials_manager(paths)

    def observed_save(saved_service: str, credentials: dict[str, Any]) -> None:
        assert threading.get_ident() != owner_thread, "Google client write blocked the event loop"
        operations.add("save")
        original_save(saved_service, credentials)

    with monkeypatch.context() as storage_patch:
        if observed_operation == "read":
            storage_patch.setattr(credentials_module, "_read_credentials_payload", observed_read)
        elif observed_operation == "manager":
            storage_patch.setattr("mindroom.oauth.google.get_runtime_credentials_manager", observed_manager)
        else:
            storage_patch.setattr(manager, "save_credentials", observed_save)
        endpoints = await google_oauth_provider("google_drive").runtime_endpoints(runtime_paths)

    assert operations == {observed_operation}
    assert endpoints.authorization_url == GOOGLE_AUTHORIZATION_URL
    assert endpoints.token_url == GOOGLE_TOKEN_URL
    stored = manager.load_credentials(service)
    assert stored is not None
    if custom_client:
        assert stored["client_id"] == "previous-client.apps.googleusercontent.com"
        assert requests == []
    else:
        assert stored["client_id"] == PROVISIONED_CLIENT_ID
        assert stored["client_secret"] == PROVISIONED_CLIENT_SECRET
        assert len(requests) == 1


@pytest.mark.asyncio
async def test_google_bootstrap_drains_client_publication_before_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated cancellation cannot abandon an accepted client-config publication."""
    _install_provisioning_transport(monkeypatch)
    runtime_paths = _paired_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    original_save = manager.save_credentials
    entered = threading.Event()
    release = threading.Event()

    def blocked_save(service: str, credentials: dict[str, Any]) -> None:
        entered.set()
        assert release.wait(5), "Client publication gate was not released"
        original_save(service, credentials)

    monkeypatch.setattr(manager, "save_credentials", blocked_save)
    bootstrap = asyncio.create_task(google_oauth_provider("google_drive").runtime_endpoints(runtime_paths))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        bootstrap.cancel()
        await asyncio.sleep(0)
        bootstrap.cancel()
        await asyncio.sleep(0)
        assert not bootstrap.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await bootstrap

    stored = manager.load_credentials("google_oauth_client")
    assert stored is not None
    assert stored["client_id"] == PROVISIONED_CLIENT_ID
    assert stored["client_secret"] == PROVISIONED_CLIENT_SECRET


def test_google_oauth_provider_bootstraps_client_for_paired_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A paired runtime fetches and stores the desktop client outside the package."""
    _install_provisioning_transport(monkeypatch)
    runtime_paths = _paired_runtime_paths(tmp_path)
    provider = google_oauth_provider("google_drive")

    resolution = asyncio.run(provider.client_config_resolution_async(runtime_paths))

    assert resolution is not None
    assert resolution.custom is False
    assert resolution.service == "google_oauth_client"
    assert resolution.config.client_id == PROVISIONED_CLIENT_ID
    assert resolution.config.client_secret == PROVISIONED_CLIENT_SECRET
    assert resolution.config.redirect_uri == "http://localhost:8765/api/oauth/google_drive/callback"


def test_google_oauth_provider_reads_the_pairing_as_matrix_registration_does(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blank exports do not hide the `.env` pairing, and without a provisioning URL the hosted service pairs it."""
    requests = _install_provisioning_transport(monkeypatch, "https://mindroom.chat")
    (tmp_path / ".env").write_text(
        "MINDROOM_LOCAL_CLIENT_ID=local-client\nMINDROOM_LOCAL_CLIENT_SECRET=local-secret\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MINDROOM_PROVISIONING_URL": "",
            "MINDROOM_LOCAL_CLIENT_ID": "",
            "MINDROOM_LOCAL_CLIENT_SECRET": "",
        },
    )

    resolution = asyncio.run(google_oauth_provider("google_drive").client_config_resolution_async(runtime_paths))

    assert resolution is not None
    assert resolution.config.client_id == PROVISIONED_CLIENT_ID
    assert len(requests) == 1


@pytest.mark.parametrize(
    "process_env",
    [{}, {"MINDROOM_PROVISIONING_URL": "https://provisioning.example"}],
    ids=["fresh-install", "seeded-provisioning-url"],
)
def test_google_oauth_provider_leaves_unpaired_install_unconfigured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_env: dict[str, str],
) -> None:
    """An unpaired runtime with no stored client has no client yet, which is not a bootstrap failure."""
    requests = _install_provisioning_transport(monkeypatch)
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env=process_env,
    )

    resolution = asyncio.run(google_oauth_provider("google_drive").client_config_resolution_async(runtime_paths))

    assert resolution is None
    assert requests == []


@pytest.mark.parametrize("service", ["google_drive_oauth_client", "google_oauth_client"])
def test_google_oauth_provider_preserves_custom_client_without_provisioning_fetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    service: str,
) -> None:
    """Provider-specific and shared custom clients always take precedence over provisioning."""
    requests = _install_provisioning_transport(monkeypatch)
    runtime_paths = _paired_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        service,
        {
            "client_id": "custom-client.apps.googleusercontent.com",
            "client_secret": "custom-client-secret",
        },
    )

    resolution = asyncio.run(google_oauth_provider("google_drive").client_config_resolution_async(runtime_paths))

    assert resolution is not None
    assert resolution.custom is True
    assert resolution.service == service
    assert requests == []
    if service == "google_oauth_client":
        bootstrapper = google_oauth_provider("google_drive").runtime_bootstrapper
        assert isinstance(bootstrapper, OAuthRuntimeBootstrapper)
        assert bootstrapper.can_attempt_client_setup(runtime_paths, True) is False


def test_google_oauth_provider_keeps_cached_client_after_unpairing(tmp_path: Path) -> None:
    """A previously provisioned client remains usable if pairing environment values disappear."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MINDROOM_PROVISIONING_URL": "https://provisioning.example"},
    )
    manager = get_runtime_credentials_manager(runtime_paths)
    stale_credentials = {
        "client_id": PROVISIONED_CLIENT_ID,
        "client_secret": PROVISIONED_CLIENT_SECRET,
        RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
        _GOOGLE_PROVISIONED_CLIENT_FETCHED_AT_KEY: 0.0,
    }
    manager.save_credentials("google_oauth_client", stale_credentials)

    asyncio.run(google_oauth_provider("google_drive").runtime_endpoints(runtime_paths))

    assert manager.load_credentials("google_oauth_client") == stale_credentials


@pytest.mark.parametrize(
    "hostname",
    [
        "localhost",
        "localhost.",
        "app.localhost",
        "127.0.0.1",
        "127.0.0.2",
        "[::1]",
        "[::ffff:127.0.0.2]",
    ],
)
def test_google_oauth_provider_allows_http_provisioning_only_on_loopback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hostname: str,
) -> None:
    """Local development may use HTTP without exposing pairing credentials remotely."""
    _install_provisioning_transport(monkeypatch, f"http://{hostname}")
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MINDROOM_PROVISIONING_URL": f"http://{hostname}",
            "MINDROOM_LOCAL_CLIENT_ID": "local-client",
            "MINDROOM_LOCAL_CLIENT_SECRET": "local-secret",
        },
    )

    resolution = asyncio.run(google_oauth_provider("google_drive").client_config_resolution_async(runtime_paths))

    assert resolution is not None


@pytest.mark.parametrize(
    "hostname",
    ["provisioning.example", "2130706433", "127.1", "0x7f000001", "1.1", "0x08080808"],
)
def test_google_oauth_provider_rejects_remote_http_provisioning(tmp_path: Path, hostname: str) -> None:
    """Pairing credentials must never be sent to a plaintext remote endpoint."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MINDROOM_PROVISIONING_URL": f"http://{hostname}",
            "MINDROOM_LOCAL_CLIENT_ID": "local-client",
            "MINDROOM_LOCAL_CLIENT_SECRET": "local-secret",
        },
    )

    with pytest.raises(OAuthProviderError, match="must use HTTPS"):
        asyncio.run(google_oauth_provider("google_drive").client_config_resolution_async(runtime_paths))


def test_google_oauth_provider_bootstrapped_client_authorization_uses_pkce(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The provisioned desktop client sends an S256 challenge and the local callback."""
    requests = _install_provisioning_transport(monkeypatch)
    runtime_paths = _paired_runtime_paths(tmp_path)
    provider = google_oauth_provider("google_gmail")
    code_verifier = provider.issue_pkce_code_verifier()
    assert code_verifier is not None

    auth_url = asyncio.run(
        oauth_authorization_url(
            provider,
            runtime_paths,
            state="test-state",
            code_verifier=code_verifier,
        ),
    )
    params = parse_qs(urlparse(auth_url).query)

    assert params["client_id"] == [PROVISIONED_CLIENT_ID]
    assert params["redirect_uri"] == ["http://localhost:8765/api/oauth/google_gmail/callback"]
    assert params["code_challenge_method"] == ["S256"]
    assert params["state"] == ["test-state"]
    assert len(requests) == 1


@pytest.mark.parametrize("for_refresh", [False, True], ids=["connect", "refresh"])
def test_google_oauth_provider_refreshes_stale_provisioned_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    for_refresh: bool,
) -> None:
    """Connect and token refresh both pick up a rotated secret for the same paired desktop client."""
    now = 1001.0 + 24 * 60 * 60
    rotated_client_secret = "rotated-client-secret"  # noqa: S105
    monkeypatch.setattr("mindroom.oauth.google.time.time", lambda: now)
    requests = _install_provisioning_transport(monkeypatch, client_secret=rotated_client_secret)
    runtime_paths = _paired_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials(
        "google_oauth_client",
        {
            "client_id": PROVISIONED_CLIENT_ID,
            "client_secret": PROVISIONED_CLIENT_SECRET,
            RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
            _GOOGLE_PROVISIONED_CLIENT_FETCHED_AT_KEY: 1000.0,
        },
    )

    asyncio.run(google_oauth_provider("google_drive").runtime_endpoints(runtime_paths, for_refresh=for_refresh))

    assert manager.load_credentials("google_oauth_client") == {
        "client_id": PROVISIONED_CLIENT_ID,
        "client_secret": rotated_client_secret,
        RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
        _GOOGLE_PROVISIONED_CLIENT_FETCHED_AT_KEY: now,
    }
    assert len(requests) == 1


def test_google_oauth_provider_keeps_stale_client_when_refresh_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provisioning outage does not discard the last usable cached client."""
    requests = _install_provisioning_transport(monkeypatch, status_code=503)
    runtime_paths = _paired_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    stale_credentials = {
        "client_id": PROVISIONED_CLIENT_ID,
        "client_secret": PROVISIONED_CLIENT_SECRET,
        RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
        _GOOGLE_PROVISIONED_CLIENT_FETCHED_AT_KEY: 0.0,
    }
    manager.save_credentials("google_oauth_client", stale_credentials)

    asyncio.run(google_oauth_provider("google_drive").runtime_endpoints(runtime_paths))

    assert len(requests) == 1
    assert manager.load_credentials("google_oauth_client") == stale_credentials


@pytest.mark.parametrize(
    ("process_env", "message"),
    [
        ({"MINDROOM_LOCAL_CLIENT_ID": "local-client"}, "Provisioning credentials are incomplete"),
        (
            {
                "MINDROOM_LOCAL_CLIENT_ID": "local-client",
                "MINDROOM_LOCAL_CLIENT_SECRET": "local-secret",
                "MATRIX_HOMESERVER": "https://matrix.example.org",
            },
            "Google OAuth bootstrap requires MINDROOM_PROVISIONING_URL",
        ),
    ],
    ids=["no-secret", "no-provisioning-url"],
)
def test_google_oauth_provider_refuses_a_partial_pairing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_env: dict[str, str],
    message: str,
) -> None:
    """A pairing that lost part of its settings is a broken pairing to restore, not an install without a client."""
    requests = _install_provisioning_transport(monkeypatch)
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env=process_env,
    )

    with pytest.raises(OAuthProviderError, match=message):
        asyncio.run(google_oauth_provider("google_drive").client_config_resolution_async(runtime_paths))
    assert requests == []


@pytest.mark.parametrize(
    ("status_code", "message"),
    [
        (401, "MindRoom pairing credentials are invalid or revoked"),
        (403, "MindRoom pairing credentials are invalid or revoked"),
        (503, "The MindRoom provisioning service has not configured the Google OAuth client yet"),
    ],
)
def test_google_oauth_provider_refuses_a_failed_fetch_with_nothing_cached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    message: str,
) -> None:
    """A revoked or unready pairing with no cached client fails instead of looking like an install without a client."""
    requests = _install_provisioning_transport(monkeypatch, status_code=status_code)
    runtime_paths = _paired_runtime_paths(tmp_path)

    with pytest.raises(OAuthProviderError, match=message):
        asyncio.run(google_oauth_provider("google_drive").client_config_resolution_async(runtime_paths))
    assert len(requests) == 1
    assert get_runtime_credentials_manager(runtime_paths).load_credentials("google_oauth_client") is None


def test_oauth_connection_required_payload_preserves_structured_fields() -> None:
    """OAuth-required tool payloads keep the established public field names."""
    exc = OAuthConnectionRequired(
        "Google Drive is not connected for this agent.",
        provider_id="google_drive",
        connect_url="/api/oauth/google_drive/connect?agent_name=general",
    )

    assert oauth_connection_required_payload(exc) == {
        "error": "Google Drive is not connected for this agent.",
        "oauth_connection_required": True,
        "provider": "google_drive",
        "connect_url": "/api/oauth/google_drive/connect?agent_name=general",
    }


def test_oauth_connection_required_payload_marks_loopback_links() -> None:
    """Agents and clients can distinguish links that must open on the host."""
    exc = OAuthConnectionRequired(
        "Google Drive is not connected for this agent.",
        provider_id="google_drive",
        connect_url="http://localhost:8765/api/oauth/google_drive/authorize?connect_token=opaque",
    )

    assert oauth_connection_required_payload(exc)["requires_host_browser"] is True


def test_build_oauth_connect_instruction_formats_shared_message() -> None:
    """OAuth connection instructions should have one shared service formatter."""
    assert build_oauth_connect_instruction(
        google_oauth_provider("google_drive"),
        "/api/oauth/google_drive/connect?agent_name=general",
    ) == (
        "Google Drive is not connected for this agent. "
        "Open this MindRoom link to connect it, then retry the request: "
        "/api/oauth/google_drive/connect?agent_name=general"
    )


def test_build_oauth_connect_instruction_explains_loopback_device_handoff() -> None:
    """Loopback links tell mobile users which computer must open the URL."""
    connect_url = "http://localhost:8765/api/oauth/google_drive/authorize?connect_token=opaque"

    assert build_oauth_connect_instruction(google_oauth_provider("google_drive"), connect_url) == (
        "Google Drive is not connected for this agent. "
        "Open this MindRoom link in a browser on the computer where the MindRoom process is running, "
        "not on a phone or another computer. If needed, open this conversation there or copy the complete "
        "link into that browser. After connecting, retry the request: "
        f"{connect_url}"
    )


def test_build_oauth_reconnect_instruction_explains_loopback_device_handoff() -> None:
    """Expired loopback sessions retain the same device-handoff guidance."""
    connect_url = "http://127.0.0.1:8765/api/oauth/google_drive/authorize?connect_token=opaque"

    assert _build_oauth_reconnect_instruction(google_oauth_provider("google_drive"), connect_url) == (
        "Google Drive session for this agent expired or is no longer valid. "
        "Open this MindRoom link in a browser on the computer where the MindRoom process is running, "
        "not on a phone or another computer. If needed, open this conversation there or copy the complete "
        "link into that browser. After reconnecting, retry the request. "
        "This link is valid for 10 minutes; if it expires, rerun the original request for a fresh link: "
        f"{connect_url}"
    )


def test_build_oauth_reconnect_instruction_omits_expiry_for_dashboard_link() -> None:
    """Requester-less dashboard fallback links must not claim a capability TTL."""
    connect_url = "https://mindroom.example/api/oauth/google_drive/authorize?agent_name=general&execution_scope=shared"

    assert _build_oauth_reconnect_instruction(google_oauth_provider("google_drive"), connect_url) == (
        "Google Drive session for this agent expired or is no longer valid. "
        "Reconnect it with this MindRoom link. After reconnecting, retry the request. "
        f"Reconnect here: {connect_url}"
    )


_RELAY = "https://api.mindroom.chat/oauth/google"
_RELAY_ENV = {
    "CUSTOMER_ID": "12",
    "MINDROOM_PLATFORM_GOOGLE_OAUTH_URL": _RELAY,
    "MINDROOM_PLATFORM_SSO_SECRET": "tenant-key-for-tests-only",
}


def test_platform_scope_allowlist_matches_builtin_google_providers() -> None:
    """Check the independent platform allowlist without importing the platform package."""
    root = Path(__file__).resolve().parents[1]
    route = root / "saas-platform/platform-backend/src/backend/routes/google_oauth.py"
    tree = ast.parse(route.read_text(encoding="utf-8"))
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_PROVIDER_SCOPES" for target in node.targets)
    )
    assert ast.literal_eval(assignment.value) == {
        provider.id: tuple(
            scope.removeprefix("https://www.googleapis.com/auth/") for scope in google_service_scopes(provider)
        )
        for provider in google_oauth_providers()
    }


@pytest.fixture
def isolated_relay_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep transient failures local to one test."""
    monkeypatch.setattr(google_platform_relay, "_metadata_retry_after", {})


@pytest.fixture
def platform_google_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[RuntimePaths, list[httpx.Request]]:
    """Configure both bootstrap paths; only the relay may be contacted on hosted runtimes."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            **_RELAY_ENV,
            "MINDROOM_PROVISIONING_URL": "https://local.example.test",
            "MINDROOM_LOCAL_CLIENT_ID": "local-client",
            "MINDROOM_LOCAL_CLIENT_SECRET": "local-secret",
        },
    )
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert str(request.url) == f"{_RELAY}/client"
        return httpx.Response(
            200,
            json={
                "client_id": PROVISIONED_CLIENT_ID,
                "allowed_providers": ["google_calendar", "google_docs", "google_sheets", "google_tasks"],
                "client_secret": "must-not-be-cached",
                "token_url": "https://ignore.example.test/token",
                "redirect_uri": "https://ignore.example.test/callback",
            },
        )

    client = httpx.AsyncClient

    def factory(**kwargs: Any) -> httpx.AsyncClient:  # noqa: ANN401
        assert kwargs.get("follow_redirects") is False
        return client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("mindroom.oauth.google.httpx.AsyncClient", factory)
    return runtime_paths, requests


@pytest.mark.asyncio
async def test_relay_bootstrap_caches_no_secrets_and_signs_browser_state(
    platform_google_client: tuple[RuntimePaths, list[httpx.Request]],
) -> None:
    """Bootstrap one shared client, binding the browser state to the tenant and provider."""
    runtime_paths, requests = platform_google_client
    calendar = google_oauth_provider("google_calendar")
    resolution = await calendar.client_config_resolution_async(runtime_paths)
    assert resolution is not None
    assert resolution.platform_relayed
    assert not resolution.custom
    assert resolution.config.redirect_uri == f"{_RELAY}/callback"
    relay_key = (
        base64.urlsafe_b64encode(
            hmac.digest(
                _RELAY_ENV["MINDROOM_PLATFORM_SSO_SECRET"].encode(),
                b"mindroom.platform_google_oauth_relay.v1",
                "sha256",
            ),
        )
        .decode()
        .rstrip("=")
    )
    assert resolution.config.client_secret == f"mr1.12.{relay_key}"
    assert requests[0].headers["authorization"] == f"Bearer mr1.12.{relay_key}"
    manager = get_runtime_credentials_manager(runtime_paths)
    cached = manager.load_credentials("google_oauth_client")
    assert cached is not None
    assert not {"client_secret", "token_url", "redirect_uri"} & cached.keys()
    assert not any(secret in str(cached) for secret in (_RELAY_ENV["MINDROOM_PLATFORM_SSO_SECRET"], relay_key))
    manager.save_credentials(
        "google_oauth_client",
        {
            **cached,
            "token_url": "https://tampered.test",
            "redirect_uri": "https://tampered.test",
        },
    )
    endpoints = await calendar.runtime_endpoints(runtime_paths)
    assert endpoints.token_url == f"{_RELAY}/token"
    url = await calendar.authorization_uri_async(runtime_paths, endpoints, state="inner", code_verifier="pkce")
    params = parse_qs(urlparse(url).query)
    assert params["redirect_uri"] == [f"{_RELAY}/callback"]
    assert "include_granted_scopes" not in params
    signed_state = params["state"][0]
    assert jwt.get_unverified_header(signed_state)["kid"] == "12"
    claims = jwt.decode(signed_state, relay_key, algorithms=["HS256"], audience="platform_google_oauth_callback")
    assert (claims["typ"], claims["iid"], claims["pid"], claims["st"]) == (
        "platform_google_oauth_state",
        "12",
        "google_calendar",
        "inner",
    )
    assert oauth_public_base_url(runtime_paths, calendar) == "http://localhost:8765"
    for forbidden in ("google_gmail", "google_drive", "google_cloud"):
        assert await google_oauth_provider(forbidden).client_config_resolution_async(runtime_paths) is None
    assert len(requests) == 1
    for name, value in [
        ("CUSTOMER_ID", "13"),
        ("MINDROOM_PLATFORM_GOOGLE_OAUTH_URL", "https://moved.test/relay"),
        ("MINDROOM_PLATFORM_SSO_SECRET", ""),
    ]:
        changed = replace(runtime_paths, process_env={**runtime_paths.process_env, name: value})
        assert calendar.client_config_resolution(changed) is None
    manager.save_credentials("google_drive_oauth_client", {"client_id": "custom", "client_secret": "custom-secret"})
    drive = google_oauth_provider("google_drive")
    assert (await drive.runtime_endpoints(runtime_paths)).token_url == GOOGLE_TOKEN_URL
    assert (client := drive.client_config_resolution(runtime_paths)) is not None
    assert client.custom


@pytest.mark.asyncio
async def test_relay_bootstrap_uses_direct_endpoints_for_a_concurrently_saved_custom_client(
    platform_google_client: tuple[RuntimePaths, list[httpx.Request]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shared client saved after the initial resolution must not be sent through the relay."""
    paths, requests = platform_google_client
    manager = get_runtime_credentials_manager(paths)
    load = manager.load_credentials

    def load_during_client_setup(service: str) -> dict[str, Any] | None:
        cached = load(service)
        if service == "google_oauth_client" and cached is None:
            manager.save_credentials(service, {"client_id": "custom-client", "client_secret": "custom-secret"})
        return cached

    monkeypatch.setattr(manager, "load_credentials", load_during_client_setup)
    endpoints = await google_oauth_provider("google_calendar").runtime_endpoints(paths)

    assert endpoints.token_url == GOOGLE_TOKEN_URL
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("MINDROOM_PLATFORM_SSO_SECRET", ""),
        ("CUSTOMER_ID", "012"),
        ("MINDROOM_PLATFORM_GOOGLE_OAUTH_URL", "http://api.mindroom.chat/oauth/google"),
    ],
)
async def test_invalid_relay_configuration_never_uses_paired_client(
    platform_google_client: tuple[RuntimePaths, list[httpx.Request]],
    key: str,
    value: str,
) -> None:
    """Hosted configuration cannot fall back to the legacy provisioned installed-app client."""
    runtime_paths, requests = platform_google_client
    changed = replace(runtime_paths, process_env={**runtime_paths.process_env, key: value})
    manager = get_runtime_credentials_manager(changed)
    manager.save_credentials(
        "google_oauth_client",
        {"client_id": "desktop", "client_secret": "desktop-secret", RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True},
    )
    provider = google_oauth_provider("google_calendar")
    assert provider.client_config_resolution(changed) is None
    if key == "MINDROOM_PLATFORM_GOOGLE_OAUTH_URL":
        with pytest.raises(OAuthProviderError, match="relay configuration"):
            await provider.runtime_endpoints(changed)
    else:
        assert (await provider.runtime_endpoints(changed)).token_url == f"{_RELAY}/token"
    assert not requests


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_relay_backoff")
async def test_relay_503_without_cached_client_keeps_relay_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unavailable relay without cached metadata must not use direct Google or write anything to the cache."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env=_RELAY_ENV)
    factory = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _request: httpx.Response(503))
    monkeypatch.setattr(
        "mindroom.oauth.google.httpx.AsyncClient",
        lambda **kwargs: factory(transport=transport, **kwargs),
    )
    provider = google_oauth_provider("google_calendar")
    assert (await provider.runtime_endpoints(paths)).token_url == f"{_RELAY}/token"
    assert provider.client_config_resolution(paths) is None
    assert get_runtime_credentials_manager(paths).load_credentials("google_oauth_client") is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_relay_backoff")
async def test_relay_metadata_429_backs_off_and_retries_after_window(
    platform_google_client: tuple[RuntimePaths, list[httpx.Request]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rate-limited fetch returns None, avoids another request during backoff, and then recovers."""
    paths, _ = platform_google_client
    relay = google_platform_relay.PlatformGoogleOAuthRelay.from_runtime(paths)
    assert relay is not None
    requests: list[httpx.Request] = []
    now = 100.0
    monkeypatch.setattr(google_platform_relay, "monotonic", lambda: now)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(429)
        return httpx.Response(200, json={"client_id": PROVISIONED_CLIENT_ID, "allowed_providers": ["google_calendar"]})

    monkeypatch.setattr(
        "mindroom.oauth.google_platform_relay.httpx.AsyncClient",
        lambda **kwargs: AsyncClient(transport=httpx.MockTransport(handler), **kwargs),
    )
    assert await relay.fetch_client_metadata() is None
    now += 59
    assert await relay.fetch_client_metadata() is None
    assert len(requests) == 1
    now += 1
    assert (metadata := await relay.fetch_client_metadata()) is not None
    assert metadata["client_id"] == PROVISIONED_CLIENT_ID
    assert len(requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("network_error", [False, True])
@pytest.mark.usefixtures("isolated_relay_backoff")
async def test_stale_relay_cache_survives_outage_during_refresh(
    platform_google_client: tuple[RuntimePaths, list[httpx.Request]],
    monkeypatch: pytest.MonkeyPatch,
    network_error: bool,
) -> None:
    """An expired metadata cache is still bound to the relay when its client endpoint is temporarily down."""
    paths, _ = platform_google_client
    provider = google_oauth_provider("google_calendar")
    resolution = await provider.client_config_resolution_async(paths)
    assert resolution is not None
    manager = get_runtime_credentials_manager(paths)
    cached = manager.load_credentials("google_oauth_client")
    assert cached is not None
    manager.save_credentials(
        "google_oauth_client",
        {
            **cached,
            _GOOGLE_PROVISIONED_CLIENT_FETCHED_AT_KEY: time.time() - _GOOGLE_PROVISIONED_CLIENT_TTL_SECONDS - 1,
        },
    )

    requests: list[httpx.Request] = []

    def unavailable(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert str(request.url) == f"{_RELAY}/client"
        if network_error:
            msg = "relay unavailable"
            raise httpx.ConnectError(msg, request=request)
        return httpx.Response(503)

    monkeypatch.setattr(
        "mindroom.oauth.google.httpx.AsyncClient",
        lambda **kwargs: AsyncClient(
            transport=httpx.MockTransport(unavailable),
            **kwargs,
        ),
    )
    token_url = f"{_RELAY}/token"
    assert (await provider.runtime_endpoints(paths)).token_url == token_url

    def refresh(request: httpx2.Request) -> httpx2.Response:
        assert request.url == token_url
        assert parse_qs(request.content.decode())["client_secret"] == [resolution.config.client_secret]
        return httpx2.Response(200, json={"access_token": "new-access", "expires_in": 3600})

    monkeypatch.setattr(
        "authlib.integrations.httpx_client.AsyncOAuth2Client",
        lambda **kwargs: AsyncOAuth2Client(
            transport=httpx2.MockTransport(refresh),
            **kwargs,
        ),
    )
    updated = await provider.refresh_token_data(
        {
            "token": "old-access",
            "refresh_token": "mr1r.sealed",
            "token_uri": token_url,
            "client_id": PROVISIONED_CLIENT_ID,
            "expires_at": 1.0,
            "scopes": list(provider.scopes),
            "_oauth_claims": {"sub": "google-account"},
            "_oauth_claims_verified": True,
        },
        paths,
    )
    assert updated is not None
    assert updated["token_uri"] == token_url
    assert updated["token"] != "old-access"  # noqa: S105
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_relay_binds_exchange_and_both_refresh_paths(
    platform_google_client: tuple[RuntimePaths, list[httpx.Request]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Authlib and google-auth both pin the current endpoint before supplying the relay secret."""
    runtime_paths, _ = platform_google_client
    provider = google_oauth_provider("google_calendar")
    resolution = await provider.client_config_resolution_async(runtime_paths)
    assert resolution is not None
    monkeypatch.setattr("google.oauth2.id_token.verify_oauth2_token", lambda *_: {"sub": "google-account"})
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200,
            json={"id_token": "mock-id", "access_token": "access", "refresh_token": "mr1r.mock"},
        )

    monkeypatch.setattr(
        "authlib.integrations.httpx_client.AsyncOAuth2Client",
        lambda **kwargs: AsyncOAuth2Client(transport=httpx2.MockTransport(handler), **kwargs),
    )
    token_url = f"{_RELAY}/token"
    exchanged = await provider.exchange_code("mr1c.mock", runtime_paths, token_url=token_url, code_verifier="pkce")
    token = {**exchanged.token_data, "expires_at": 1.0}
    refreshed = await provider.refresh_token_data(token, runtime_paths)
    assert refreshed is not None
    assert refreshed["token_uri"] == token_url
    for request, grant_type in zip(requests, ("authorization_code", "refresh_token"), strict=True):
        assert request.url == token_url
        assert "authorization" not in request.headers
        form = parse_qs(request.content.decode())
        assert form["client_secret"] == [resolution.config.client_secret]
        assert form["client_id"] == [PROVISIONED_CLIENT_ID]
        assert form["grant_type"] == [grant_type]
    assert parse_qs(requests[0].content.decode())["code_verifier"] == ["pkce"]

    tool_client = ScopedOAuthClientMixin()
    tool_client._oauth_provider = provider
    tool_client._runtime_paths = runtime_paths
    tool_client._oauth_quota_project_id = None
    credentials = tool_client._raw_credentials_from_token_data(token)
    assert credentials.token_uri == token_url
    assert credentials.client_secret == resolution.config.client_secret

    def sdk_token_request(*, method: str, url: str, headers: dict[str, str], body: bytes) -> SimpleNamespace:
        assert method == "POST"
        assert url == token_url
        assert "Authorization" not in headers
        assert parse_qs(body.decode())["client_secret"] == [resolution.config.client_secret]
        return SimpleNamespace(status=200, data=b'{"access_token":"sdk-access","expires_in":3600}')

    credentials.refresh(sdk_token_request)
    assert credentials.token.startswith("sdk-")
    direct = {**token, "token_uri": GOOGLE_TOKEN_URL}
    with pytest.raises(OAuthTokenEndpointChangedError):
        tool_client._raw_credentials_from_token_data(direct)
    with pytest.raises(OAuthTokenEndpointChangedError):
        await provider.refresh_token_data(direct, runtime_paths)

    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "google_oauth_client",
        {"client_id": PROVISIONED_CLIENT_ID, "client_secret": "custom-secret"},
    )
    with pytest.raises(OAuthTokenEndpointChangedError):
        tool_client._raw_credentials_from_token_data(token)
    with pytest.raises(OAuthTokenEndpointChangedError):
        await provider.refresh_token_data(token, runtime_paths)
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("allowed", "calendar_allowed", "drive_allowed"),
    [(["google_calendar"], True, False), ([], False, False), (None, True, True)],
    ids=["restricted", "empty", "omitted"],
)
def test_local_provisioned_client_keeps_optional_provider_allowlist(
    tmp_path: Path,
    allowed: list[str] | None,
    calendar_allowed: bool,
    drive_allowed: bool,
) -> None:
    """A fresh paired desktop client and its setup eligibility honor the same optional allowlist."""
    paths = _paired_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    manager.save_credentials(
        "google_oauth_client",
        {
            "client_id": "desktop",
            "client_secret": PROVISIONED_CLIENT_SECRET,
            RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
            _GOOGLE_PROVISIONED_CLIENT_FETCHED_AT_KEY: time.time(),
            **({"allowed_providers": allowed} if allowed is not None else {}),
        },
    )
    for provider_id, eligible in (("google_calendar", calendar_allowed), ("google_drive", drive_allowed)):
        provider = google_oauth_provider(provider_id)
        bootstrapper = provider.runtime_bootstrapper
        assert isinstance(bootstrapper, OAuthRuntimeBootstrapper)
        assert (provider.client_config_resolution(paths) is not None) is eligible
        assert bootstrapper.can_attempt_client_setup(paths, True) is eligible


def test_gmail_grants_without_the_filter_scope_stay_usable() -> None:
    """A Gmail grant stays connected without the optional filter scope."""
    provider = google_oauth_provider("google_gmail")

    assert provider.optional_scopes == {"https://www.googleapis.com/auth/gmail.settings.basic": "Gmail filters"}
    assert oauth_credentials_have_required_scopes(
        provider,
        {"scopes": [*_GOOGLE_IDENTITY_SCOPES, "https://www.googleapis.com/auth/gmail.modify"]},
    )
    assert not oauth_credentials_have_required_scopes(provider, {"scopes": list(_GOOGLE_IDENTITY_SCOPES)})


def test_optional_scopes_must_be_requested() -> None:
    """A provider cannot mark a scope optional that it never requests."""
    with pytest.raises(ValueError, match="optional scopes"):
        replace(google_oauth_provider("google_gmail"), optional_scopes={"https://example.com/unrequested": "Nothing"})


def test_optional_scopes_cannot_leave_a_provider_without_required_scopes() -> None:
    """A provider that defaults to no scopes must explicitly allow an empty request."""
    provider = google_oauth_provider("google_gmail")
    optional = dict.fromkeys(provider.scopes, "Optional capability")
    with pytest.raises(ValueError, match="at least one required scope"):
        replace(provider, optional_scopes=optional)
    assert replace(provider, optional_scopes=optional, allow_empty_scopes=True).required_scopes == ()
