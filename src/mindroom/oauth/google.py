"""Built-in Google OAuth providers and their shared helpers."""

from __future__ import annotations

import asyncio
import base64
import hmac
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import httpx

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.logging_config import get_logger
from mindroom.matrix.provisioning_env import (
    local_client_headers,
    local_provisioning_client_credentials_from_env,
    provisioning_url_from_env,
)
from mindroom.oauth.providers import (
    RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY,
    OAuthClaimValidationError,
    OAuthClientConfig,
    OAuthClientConfigResolution,
    OAuthConsentGroup,
    OAuthProvider,
    OAuthProviderError,
    OAuthRuntimeEndpoints,
    OAuthTokenResult,
    is_oauth_loopback_hostname,
    oauth_expires_at_from_response,
)

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

logger = get_logger(__name__)

_GOOGLE_AUTHORIZATION_URL = "https://accounts.google.com/o/oauth2/v2/auth"
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"  # noqa: S105
_GOOGLE_CLIENT_CONFIG_SERVICE = "google_oauth_client"
_RELAY_URL_ENV = "MINDROOM_PLATFORM_GOOGLE_OAUTH_URL"
_RELAY_URL_KEY = "_oauth_platform_relay_url"
_RELAY_INSTANCE_KEY = "_oauth_platform_relay_iid"
_RELAY_MARKER = "_oauth_platform_relay"
_GOOGLE_PROVISIONING_PATH = "/v1/local-mindroom/oauth/google-client"
_GOOGLE_CONSENT_GROUP = OAuthConsentGroup("google", "Google")
_GOOGLE_PROVISIONED_CLIENT_FETCHED_AT_KEY = "_oauth_client_runtime_bootstrap_fetched_at"
_GOOGLE_PROVISIONED_CLIENT_TTL_SECONDS = 60 * 60
_GOOGLE_IDENTITY_VERIFICATION_TIMEOUT_SECONDS = 20.0
_GOOGLE_IDENTITY_SCOPES = (
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
)
GOOGLE_DRIVE_READ_OAUTH_SCOPES = (
    *_GOOGLE_IDENTITY_SCOPES,
    "https://www.googleapis.com/auth/drive.readonly",
)
GOOGLE_DRIVE_WRITE_SCOPE = "https://www.googleapis.com/auth/drive"


@dataclass(frozen=True, slots=True)
class _GoogleProviderSpec:
    """What sets one built-in Google provider apart; every other field comes from the shared Google defaults."""

    display_name: str
    tool_config_service: str | None
    # Requested after `_GOOGLE_IDENTITY_SCOPES`.
    service_scopes: tuple[str, ...]
    status_capabilities: tuple[str, ...]
    include_granted_scopes: bool = True
    # The provisioned client is not verified for this scope, so Google warns about or blocks a request that asks for it;
    # the provider keeps its own sign-in instead of joining the Google consent group.
    provisioned_client_unverified: bool = False


_GOOGLE_PROVIDERS = {
    "google_calendar": _GoogleProviderSpec(
        display_name="Google Calendar",
        tool_config_service="google_calendar",
        service_scopes=(
            "https://www.googleapis.com/auth/calendar.events",
            "https://www.googleapis.com/auth/calendar.calendarlist.readonly",
            "https://www.googleapis.com/auth/calendar.freebusy",
            "https://www.googleapis.com/auth/calendar.settings.readonly",
        ),
        status_capabilities=("Calendar event read/write",),
    ),
    "google_cloud": _GoogleProviderSpec(
        display_name="Google Cloud",
        # Several tools share this connection; each keeps settings under its own tool name.
        tool_config_service=None,
        service_scopes=("https://www.googleapis.com/auth/cloud-platform.read-only",),
        status_capabilities=("Read-only Google Cloud API access",),
        include_granted_scopes=False,
        provisioned_client_unverified=True,
    ),
    "google_docs": _GoogleProviderSpec(
        display_name="Google Docs",
        tool_config_service="google_docs",
        service_scopes=("https://www.googleapis.com/auth/documents",),
        status_capabilities=("Docs create and read", "Docs editing"),
        include_granted_scopes=False,
    ),
    "google_drive": _GoogleProviderSpec(
        display_name="Google Drive",
        tool_config_service="google_drive",
        service_scopes=(GOOGLE_DRIVE_WRITE_SCOPE,),
        status_capabilities=("Drive file search and read", "Drive file upload and organization"),
    ),
    "google_gmail": _GoogleProviderSpec(
        display_name="Gmail",
        tool_config_service="gmail",
        service_scopes=("https://www.googleapis.com/auth/gmail.modify",),
        status_capabilities=("Gmail read, send, draft, and mailbox management",),
    ),
    "google_sheets": _GoogleProviderSpec(
        display_name="Google Sheets",
        tool_config_service="google_sheets",
        service_scopes=("https://www.googleapis.com/auth/spreadsheets",),
        status_capabilities=("Sheets read/write",),
    ),
    "google_tasks": _GoogleProviderSpec(
        display_name="Google Tasks",
        tool_config_service="google_tasks",
        service_scopes=("https://www.googleapis.com/auth/tasks",),
        status_capabilities=("Tasks read/write",),
        include_granted_scopes=False,
    ),
}


@dataclass(frozen=True, slots=True)
class _PlatformRelay:
    url: str
    iid: str
    key: str = field(repr=False)

    @property
    def client_secret(self) -> str:
        return f"mr1.{self.iid}.{self.key}"

    def metadata(self) -> dict[str, object]:
        return {_RELAY_MARKER: True, _RELAY_URL_KEY: self.url, _RELAY_INSTANCE_KEY: self.iid}

    def matches(self, credentials: Mapping[str, object]) -> bool:
        return all(credentials.get(key) == value for key, value in self.metadata().items())

    def wrap_state(self, pid: str, state: str) -> str:
        import jwt  # noqa: PLC0415 - Only needed for hosted authorization.

        now = int(time.time())
        return jwt.encode(
            {
                "typ": "platform_google_oauth_state",
                "aud": "platform_google_oauth_callback",
                "iid": self.iid,
                "pid": pid,
                "iat": now,
                "exp": now + 900,
                "st": state,
            },
            self.key,
            algorithm="HS256",
            headers={"kid": self.iid},
        )


def _platform_relay(runtime_paths: RuntimePaths) -> _PlatformRelay | None:
    base = (runtime_paths.env_value(_RELAY_URL_ENV) or "").strip().rstrip("/")
    iid = runtime_paths.env_value("CUSTOMER_ID") or ""
    secret = runtime_paths.env_value("MINDROOM_PLATFORM_SSO_SECRET")
    if not base or not secret or not re.fullmatch(r"[1-9][0-9]*", iid):
        return None
    try:
        url = httpx.URL(base)
    except httpx.InvalidURL:
        return None
    if (
        not url.host
        or url.userinfo
        or "?" in base
        or "#" in base
        or "\\" in base
        or not (url.scheme == "https" or (url.scheme == "http" and is_oauth_loopback_hostname(url.host)))
    ):
        return None
    digest = hmac.digest(secret.encode(), b"mindroom.platform_google_oauth_relay.v1", "sha256")
    return _PlatformRelay(base, iid, base64.urlsafe_b64encode(digest).decode("ascii").rstrip("="))


class _GoogleOAuthProvider(OAuthProvider):
    __slots__ = ()

    def client_config_resolution(self, runtime_paths: RuntimePaths) -> OAuthClientConfigResolution | None:
        """Bind Google client credentials to their effective token endpoint."""
        resolution = super().client_config_resolution(runtime_paths)
        if resolution is not None and resolution.bound_token_url is None:
            return replace(resolution, bound_token_url=self.token_url)
        return resolution

    def _shared_client_config_resolution(
        self,
        runtime_paths: RuntimePaths,
        service: str,
        credentials: Mapping[str, Any],
    ) -> OAuthClientConfigResolution | None:
        relayed = credentials.get(_RELAY_MARKER) is True
        if not relayed and credentials.get(RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY) is not True:
            return super()._shared_client_config_resolution(runtime_paths, service, credentials)
        if not relayed and runtime_paths.env_value(_RELAY_URL_ENV) is not None:
            return None
        metadata = _provisioned_google_client_metadata(credentials, relayed=relayed)
        if metadata is None or self.id not in metadata.get("allowed_providers", _GOOGLE_PROVIDERS):
            return None
        if not relayed:
            return super()._shared_client_config_resolution(runtime_paths, service, credentials)
        relay = _platform_relay(runtime_paths)
        if relay is None or not relay.matches(credentials):
            return None
        return OAuthClientConfigResolution(
            config=OAuthClientConfig(metadata["client_id"], relay.client_secret, f"{relay.url}/callback"),
            service=service,
            custom=False,
            platform_relayed=True,
            bound_token_url=f"{relay.url}/token",
        )


def _google_runtime_endpoints(provider: OAuthProvider, relay: _PlatformRelay | None = None) -> OAuthRuntimeEndpoints:
    if relay is None:
        return OAuthRuntimeEndpoints(authorization_url=provider.authorization_url, token_url=provider.token_url)
    return OAuthRuntimeEndpoints(
        authorization_url=provider.authorization_url,
        token_url=f"{relay.url}/token",
        token_endpoint_auth_method="client_secret_post",  # noqa: S106
        prepare_authorization_state=partial(relay.wrap_state, provider.id),
        extra_auth_params_overrides={"include_granted_scopes": None},
    )


def _provisioning_client_credentials(runtime_paths: RuntimePaths) -> tuple[str, str, str] | None:
    """Return the paired provisioning endpoint and local client credentials, read as Matrix registration reads them."""
    try:
        credentials = local_provisioning_client_credentials_from_env(runtime_paths)
    except ValueError as exc:
        raise OAuthProviderError(str(exc)) from exc
    if credentials is None:
        return None
    provisioning_url = provisioning_url_from_env(runtime_paths)
    if provisioning_url is None:
        msg = "Google OAuth bootstrap requires MINDROOM_PROVISIONING_URL. Run `mindroom connect` to restore pairing."
        raise OAuthProviderError(msg)
    parsed_url = httpx.URL(provisioning_url)
    if parsed_url.scheme != "https" and not (
        parsed_url.scheme == "http" and is_oauth_loopback_hostname(parsed_url.host)
    ):
        msg = "MINDROOM_PROVISIONING_URL must use HTTPS, except for localhost development."
        raise OAuthProviderError(msg)
    return provisioning_url, *credentials


def _provisioned_google_client_metadata(payload: object, *, relayed: bool) -> dict[str, Any] | None:
    """Select only the cacheable fields; a relay response can never contribute a secret or URL."""
    if not isinstance(payload, Mapping):
        return None
    client_id = payload.get("client_id")
    if not isinstance(client_id, str) or not client_id.strip():
        return None
    metadata = {"client_id": client_id.strip()}
    if not relayed:
        client_secret = payload.get("client_secret")
        if not isinstance(client_secret, str) or not client_secret.strip():
            return None
        metadata["client_secret"] = client_secret.strip()
    if relayed or "allowed_providers" in payload:
        allowed = payload.get("allowed_providers")
        if not isinstance(allowed, list) or not all(isinstance(pid, str) for pid in allowed):
            return None
        return {**metadata, "allowed_providers": allowed}
    return metadata


def _provisioned_google_client_is_fresh(credentials: Mapping[str, object], *, relayed: bool) -> bool:
    """Return whether cached provisioned metadata is complete and recent."""
    if _provisioned_google_client_metadata(credentials, relayed=relayed) is None:
        return False
    fetched_at = credentials.get(_GOOGLE_PROVISIONED_CLIENT_FETCHED_AT_KEY)
    if isinstance(fetched_at, bool) or not isinstance(fetched_at, int | float):
        return False
    return 0 <= time.time() - fetched_at < _GOOGLE_PROVISIONED_CLIENT_TTL_SECONDS


async def _google_runtime_bootstrapper(
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
) -> OAuthRuntimeEndpoints:
    """Provision either platform relay metadata or the paired desktop client, never both."""
    direct = _google_runtime_endpoints(provider)
    resolution = await asyncio.to_thread(provider.client_config_resolution, runtime_paths)
    if resolution is not None and resolution.custom:
        return direct

    manager = await asyncio.to_thread(get_runtime_credentials_manager, runtime_paths)
    existing = await asyncio.to_thread(manager.load_credentials, _GOOGLE_CLIENT_CONFIG_SERVICE) or {}
    relayed = runtime_paths.env_value(_RELAY_URL_ENV) is not None
    relay = _platform_relay(runtime_paths) if relayed else None
    if (existing and existing.get(RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY) is not True) or (relayed and relay is None):
        return direct  # Never overwrite a custom client, or fall back when relay configuration is incomplete.
    endpoints = _google_runtime_endpoints(provider, relay)
    cache_matches = relay.matches(existing) if relay else existing.get(_RELAY_MARKER) is not True
    if cache_matches and _provisioned_google_client_is_fresh(existing, relayed=relayed):
        return endpoints

    try:
        credentials = await _bootstrap_google_client(runtime_paths, relay)
    except OAuthProviderError as exc:
        if not cache_matches or not existing:
            raise
        logger.warning("google_oauth_client_bootstrap_unavailable", error_type=type(exc).__name__)
        return endpoints

    # Do not overwrite a client installed by the operator while the request was in flight.
    latest = await asyncio.to_thread(manager.load_credentials, _GOOGLE_CLIENT_CONFIG_SERVICE)
    if credentials is not None and (not latest or latest.get(RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY) is True):
        credentials.update(
            {
                RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
                _GOOGLE_PROVISIONED_CLIENT_FETCHED_AT_KEY: time.time(),
                **(relay.metadata() if relay else {}),
            },
        )
        await run_blocking_until_complete(manager.save_credentials, _GOOGLE_CLIENT_CONFIG_SERVICE, credentials)
        return endpoints
    return direct


async def _bootstrap_google_client(runtime_paths: RuntimePaths, relay: _PlatformRelay | None) -> dict[str, Any] | None:
    if relay:
        return await _fetch_provisioned_google_client(
            f"{relay.url}/client",
            {"Authorization": f"Bearer {relay.client_secret}"},
            relayed=True,
        )
    provisioning_credentials = _provisioning_client_credentials(runtime_paths)
    if provisioning_credentials is None:
        return None
    provisioning_url, local_client_id, local_client_secret = provisioning_credentials
    return await _fetch_provisioned_google_client(
        f"{provisioning_url}{_GOOGLE_PROVISIONING_PATH}",
        local_client_headers(local_client_id, local_client_secret),
        relayed=False,
    )


async def _fetch_provisioned_google_client(
    url: str,
    headers: Mapping[str, str],
    *,
    relayed: bool,
) -> dict[str, Any] | None:
    """Fetch and validate Google client metadata from the selected provisioning service."""
    source = "platform relay" if relayed else "MindRoom provisioning service"
    try:
        async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
            response = await client.get(url, headers=headers)
    except httpx.HTTPError as exc:
        msg = f"Could not fetch the Google OAuth client configuration from the {source}."
        raise OAuthProviderError(msg) from exc

    if relayed and response.status_code == 503:
        return None  # The Web client is optional; keep custom client setup available when the relay is disabled.
    if not response.is_success:
        if not relayed and response.status_code in {401, 403}:
            msg = "MindRoom pairing credentials are invalid or revoked. Run `mindroom connect` again."
        elif response.status_code == 503:
            msg = f"The {source} has not configured the Google OAuth client yet."
        else:
            msg = f"{source} returned HTTP {response.status_code} for Google OAuth client bootstrap."
        raise OAuthProviderError(msg)

    try:
        provisioned_client = _provisioned_google_client_metadata(response.json(), relayed=relayed)
    except ValueError as exc:
        msg = f"{source} returned invalid JSON for Google OAuth client bootstrap."
        raise OAuthProviderError(msg) from exc
    if provisioned_client is None:
        msg = f"{source} returned an invalid Google OAuth client configuration."
        raise OAuthProviderError(msg)
    return provisioned_client


def _google_token_parser(
    provider: OAuthProvider,
    token_response: Mapping[str, Any],
    client_config: OAuthClientConfig,
    _runtime_paths: RuntimePaths,
) -> OAuthTokenResult:
    """Parse a Google OAuth token response into shared token data."""
    access_token = token_response.get("access_token")
    refresh_token = token_response.get("refresh_token")
    id_token = token_response.get("id_token")
    if not isinstance(access_token, str) or not access_token:
        msg = "Google did not return an access token"
        raise OAuthClaimValidationError(msg)

    existing_claims = token_response.get("_oauth_claims")
    existing_claims_verified = token_response.get("_oauth_claims_verified") is True
    if (
        (not isinstance(id_token, str) or not id_token)
        and isinstance(existing_claims, Mapping)
        and existing_claims_verified
    ):
        claims = dict(existing_claims)
    elif not isinstance(id_token, str) or not id_token:
        msg = "Google did not return a verifiable identity token"
        raise OAuthClaimValidationError(msg)
    else:
        # google-auth and requests load only when a Google sign-in completes.
        from google.auth import exceptions as google_auth_exceptions  # noqa: PLC0415
        from google.auth.transport.requests import Request as GoogleRequest  # noqa: PLC0415
        from google.oauth2 import id_token as google_id_token  # noqa: PLC0415
        from requests import exceptions as requests_exceptions  # noqa: PLC0415

        try:
            claims = google_id_token.verify_oauth2_token(
                id_token,
                partial(GoogleRequest(), timeout=_GOOGLE_IDENTITY_VERIFICATION_TIMEOUT_SECONDS),
                client_config.client_id,
            )
        except (ValueError, google_auth_exceptions.GoogleAuthError, requests_exceptions.RequestException) as exc:
            logger.warning(
                "google_id_token_verification_failed",
                provider_id=provider.id,
                error_type=type(exc).__name__,
            )
            msg = "Google identity token verification failed"
            raise OAuthClaimValidationError(msg) from exc
        if not isinstance(claims, dict):
            msg = "Google identity token verification did not return claims"
            raise OAuthClaimValidationError(msg)

    token_data: dict[str, Any] = {
        "token": access_token,
        "client_id": client_config.client_id,
        "_source": "oauth",
        "_oauth_provider": provider.id,
    }
    response_scope = token_response.get("scope")
    if isinstance(response_scope, str) and response_scope.strip():
        token_data["scopes"] = response_scope.split()
    if isinstance(refresh_token, str) and refresh_token:
        token_data["refresh_token"] = refresh_token
    token_type = token_response.get("token_type")
    if isinstance(token_type, str) and token_type:
        token_data["token_type"] = token_type
    expires_at = oauth_expires_at_from_response(token_response)
    if expires_at is not None:
        token_data["expires_at"] = expires_at

    return OAuthTokenResult(token_data=token_data, claims=claims, claims_verified=True)


def with_google_account_picker(provider: OAuthProvider) -> OAuthProvider:
    """Return `provider` with Google's account picker before consent; any other provider is returned as it is.

    A browser signed in to one Google account otherwise goes straight to consent for it, so a connection meant for
    another account, such as a service's own beside the tools' one, would connect the same account again.
    """
    if provider.authorization_url != _GOOGLE_AUTHORIZATION_URL:
        return provider
    return replace(provider, extra_auth_params={**provider.extra_auth_params, "prompt": "consent select_account"})


def _google_domain_env_names(provider_id: str, suffix: str) -> tuple[str, ...]:
    """Return provider-specific environment variable names for Google domain settings."""
    prefix = provider_id.upper()
    return (f"{prefix}_{suffix}", f"MINDROOM_OAUTH_{prefix}_{suffix}")


def google_oauth_provider(provider_id: str) -> OAuthProvider:
    """Return the built-in Google provider `provider_id` with the shared Google OAuth defaults."""
    spec = _GOOGLE_PROVIDERS[provider_id]
    extra_auth_params = {
        "access_type": "offline",
        "prompt": "consent",
    }
    if spec.include_granted_scopes:
        extra_auth_params["include_granted_scopes"] = "true"
    return _GoogleOAuthProvider(
        id=provider_id,
        display_name=spec.display_name,
        authorization_url=_GOOGLE_AUTHORIZATION_URL,
        token_url=_GOOGLE_TOKEN_URL,
        scopes=(*_GOOGLE_IDENTITY_SCOPES, *spec.service_scopes),
        credential_service=f"{provider_id}_oauth",
        consent_group=None if spec.provisioned_client_unverified else _GOOGLE_CONSENT_GROUP,
        tool_config_service=spec.tool_config_service,
        client_config_services=(f"{provider_id}_oauth_client",),
        shared_client_config_services=(_GOOGLE_CLIENT_CONFIG_SERVICE,),
        allowed_email_domains_env=_google_domain_env_names(provider_id, "ALLOWED_EMAIL_DOMAINS"),
        allowed_hosted_domains_env=_google_domain_env_names(provider_id, "ALLOWED_HOSTED_DOMAINS"),
        extra_auth_params=extra_auth_params,
        pkce_code_challenge_method="S256",
        runtime_bootstrapper=_google_runtime_bootstrapper,
        status_capabilities=spec.status_capabilities,
        token_parser=_google_token_parser,
    )


def google_service_scopes(provider: OAuthProvider) -> tuple[str, ...]:
    """Return a Google provider's API scopes without user sign-in identity scopes."""
    return tuple(scope for scope in provider.scopes if scope not in _GOOGLE_IDENTITY_SCOPES)


def google_oauth_providers() -> tuple[OAuthProvider, ...]:
    """Return every built-in Google provider."""
    return tuple(google_oauth_provider(provider_id) for provider_id in _GOOGLE_PROVIDERS)


def google_cloud_oauth_provider() -> OAuthProvider:
    """Return the shared read-only connection used by every Google Cloud tool."""
    return google_oauth_provider("google_cloud")
