"""Provider contracts for MindRoom-managed OAuth flows."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import ipaddress
import json
import math
import secrets
import time
import warnings
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlparse

import idna
from authlib.common.errors import AuthlibBaseError
from authlib.deprecate import AuthlibDeprecationWarning

from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.credentials.policy import (
    OAUTH_DYNAMIC_CLIENT_REGISTERED_REDIRECT_URI_KEY,
    OAUTH_DYNAMIC_CLIENT_REGISTERED_TOKEN_URL_KEY,
    OAUTH_DYNAMIC_CLIENT_REGISTRATION_SOURCE,
    RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY,
    is_oauth_client_config_service,
    is_oauth_token_service,
)
from mindroom.credentials.service_names import validate_service_name
from mindroom.logging_config import get_logger
from mindroom.origins import configured_public_url, local_api_origin
from mindroom.server_fetch_url import ServerFetchUrlError

if TYPE_CHECKING:
    from typing import Self

    import httpx2

    from mindroom.constants import RuntimePaths
    from mindroom.oauth.credential_store_types import OAuthCredentialStoreContext

__all__ = [
    "OAuthAccessVerificationContext",
    "OAuthAccessVerificationResult",
    "OAuthCallbackRefusedError",
    "OAuthClaimValidationError",
    "OAuthClientConfig",
    "OAuthClientConfigResolution",
    "OAuthClientRegistrationRefusedError",
    "OAuthClientSetupUnavailableError",
    "OAuthConnectionIssue",
    "OAuthConnectionRequired",
    "OAuthConsentGroup",
    "OAuthLegacyCredentials",
    "OAuthProvider",
    "OAuthProviderError",
    "OAuthRefreshRejectedError",
    "OAuthRuntimeBootstrapper",
    "OAuthRuntimeEndpoints",
    "OAuthTokenEndpointChangedError",
    "OAuthTokenResponseBodyError",
    "OAuthTokenResult",
    "OAuthUserFacingError",
    "is_oauth_connection_required_result",
    "is_oauth_loopback_hostname",
    "is_terminal_oauth_refresh_error_code",
    "is_valid_hosted_oauth_callback_for_request",
    "oauth_access_token_expires_soon",
    "oauth_connect_url_requires_host_browser",
    "oauth_connection_required_payload",
    "oauth_consent_group_provider",
    "oauth_expires_at_from_response",
    "token_endpoint_origin",
]

# Silences the OAuth clients, which are imported where a client is built because they pull in requests and joserfc.
warnings.filterwarnings(
    "ignore",
    category=AuthlibDeprecationWarning,
    module="authlib._joserfc_helpers",
)

logger = get_logger(__name__)

_PKCECodeChallengeMethod = Literal["S256"]
_TokenEndpointAuthMethod = Literal["none", "client_secret_post", "client_secret_basic"]
_DEFAULT_AUTHORIZE_TIMEOUT_SECONDS = 20.0
_DEFAULT_REFRESH_SKEW_SECONDS = 60.0
# Wall-clock budget for every refresh grant attempt together. The grant runs inside the credential store's write
# transaction, so it must end well before a waiting same-credential writer gives up on the lock
# (`credential_store._LOCK_WAIT_TIMEOUT_SECONDS`); tests pin that relationship.
_REFRESH_GRANT_DEADLINE_SECONDS = 25.0
# Skip the repeat after a lost response when less than this much of the budget remains.
_REFRESH_REPEAT_MIN_SECONDS = 2.0
_DEFAULT_TOKEN_ENDPOINT_AUTH_METHOD: _TokenEndpointAuthMethod = "client_secret_post"  # noqa: S105
_PUBLIC_TOKEN_ENDPOINT_AUTH_METHOD: _TokenEndpointAuthMethod = "none"  # noqa: S105
_CUSTOM_OAUTH_CLIENT_GUIDANCE = "An administrator can configure a custom OAuth client in the MindRoom dashboard."
_SUPPORTED_TOKEN_ENDPOINT_AUTH_METHODS = frozenset(
    {_PUBLIC_TOKEN_ENDPOINT_AUTH_METHOD, "client_secret_post", "client_secret_basic"},
)
_SUPPORTED_PKCE_CODE_CHALLENGE_METHODS = frozenset({None, "S256"})
_NON_PUBLIC_OAUTH_HOSTNAME_SUFFIXES = (
    "alt",
    "arpa",
    "example",
    "example.com",
    "example.net",
    "example.org",
    "internal",
    "invalid",
    "local",
    "localdomain",
    "localhost",
    "onion",
    "test",
)


def _is_loopback_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return whether an IP address, including an IPv4-mapped address, is loopback."""
    return address.is_loopback or (
        isinstance(address, ipaddress.IPv6Address)
        and address.ipv4_mapped is not None
        and address.ipv4_mapped.is_loopback
    )


def _hostname_ends_in_ipv4_number(hostname: str) -> bool:
    """Return whether browser URL parsing treats the final label as an IPv4 number."""
    final_label = hostname.rsplit(".", maxsplit=1)[-1]
    return final_label.isdigit() or (
        final_label.startswith("0x") and all(character in "0123456789abcdef" for character in final_label[2:])
    )


def is_oauth_loopback_hostname(hostname: str | None) -> bool:
    """Return whether a hostname resolves by definition to the local loopback interface."""
    if hostname is None or "%" in hostname or not hostname.isascii():
        return False
    normalized_hostname = hostname.rstrip(".").casefold()
    if normalized_hostname == "localhost" or normalized_hostname.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(normalized_hostname)
    except ValueError:
        return False
    return _is_loopback_address(address)


def is_valid_hosted_oauth_callback_for_request(callback_uri: str, request_hostname: str | None) -> bool:
    """Return whether a hosted callback uses the initiating public ASCII DNS host."""
    if (
        request_hostname is None
        or not request_hostname.isascii()
        or request_hostname.endswith(".")
        or not callback_uri.isascii()
        or "?" in callback_uri
        or "#" in callback_uri
        or "\\" in callback_uri
        or any(ord(character) <= 0x20 or ord(character) == 0x7F for character in callback_uri)
    ):
        return False
    try:
        parsed_callback = urlparse(callback_uri)
        _ = parsed_callback.port
        callback_hostname = parsed_callback.hostname
    except ValueError:
        return False
    if (
        parsed_callback.scheme.casefold() != "https"
        or not parsed_callback.netloc
        or parsed_callback.username is not None
        or parsed_callback.password is not None
        or "[" in parsed_callback.netloc
        or "]" in parsed_callback.netloc
        or "%" in parsed_callback.netloc
        or callback_hostname is None
        or callback_hostname.endswith(".")
    ):
        return False
    callback_hostname = callback_hostname.casefold()
    try:
        ipaddress.ip_address(callback_hostname)
    except ValueError:
        is_ip_literal = False
    else:
        is_ip_literal = True
    try:
        idna.decode(callback_hostname, strict=True, uts46=False, std3_rules=True)
    except idna.IDNAError:
        is_valid_dns_name = False
    else:
        is_valid_dns_name = True
    return (
        callback_hostname == request_hostname.casefold()
        and len(callback_hostname) <= 253
        and not is_ip_literal
        and is_valid_dns_name
        and "." in callback_hostname
        and not any(
            callback_hostname == suffix or callback_hostname.endswith(f".{suffix}")
            for suffix in _NON_PUBLIC_OAUTH_HOSTNAME_SUFFIXES
        )
        and not _hostname_ends_in_ipv4_number(callback_hostname)
    )


def oauth_connect_url_requires_host_browser(connect_url: str | None) -> bool:
    """Return whether an OAuth link must open beside the MindRoom process."""
    return connect_url is not None and is_oauth_loopback_hostname(urlparse(connect_url).hostname)


class OAuthProviderError(RuntimeError):
    """Base error for provider configuration and OAuth flow failures."""

    def __init__(
        self,
        message: str,
        *,
        oauth_error: str | None = None,
        oauth_error_description: str | None = None,
    ) -> None:
        super().__init__(message)
        self.oauth_error = oauth_error
        self.oauth_error_description = oauth_error_description


class OAuthTokenResponseBodyError(ValueError):
    """Raised when a token endpoint answers a success status with JSON that is not an object."""


# A token endpoint answered a success status with a body that is not a JSON object.
_TOKEN_RESPONSE_DECODE_ERRORS = (json.JSONDecodeError, UnicodeDecodeError, OAuthTokenResponseBodyError)


class OAuthRefreshRejectedError(OAuthProviderError):
    """Raised when a provider rejects a refresh-token grant."""

    refresh_had_token: bool | None = None
    refresh_expires_at: float | None = None


class _OAuthProviderNotConfiguredError(OAuthProviderError):
    """Raised when a provider has no usable OAuth client configuration."""


class OAuthUserFacingError(OAuthProviderError):
    """Raised when a provider cannot connect for a reason the person can act on; the message is safe to show."""


class OAuthClientSetupUnavailableError(OAuthUserFacingError):
    """Automatic setup cannot proceed without administrator action, not a failure to reach the server."""

    public_detail = f"Automatic OAuth client setup is unavailable. {_CUSTOM_OAUTH_CLIENT_GUIDANCE}"

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or self.public_detail)

    @classmethod
    def for_unsupported_method(cls, reason: str) -> Self:
        """Include the reason in the dashboard without exposing it in the Connections portal."""
        return cls(f"{reason.rstrip('.')}. {_CUSTOM_OAUTH_CLIENT_GUIDANCE}")


class OAuthClientRegistrationRefusedError(OAuthClientSetupUnavailableError):
    """Raised on an explicit client registration refusal, not a transport or server failure."""

    public_detail = (
        f"The authorization server refused automatic OAuth client registration. {_CUSTOM_OAUTH_CLIENT_GUIDANCE}"
    )


class OAuthCallbackRefusedError(OAuthClientRegistrationRefusedError):
    """Raised when the authorization server refuses a client for MindRoom's new callback."""


_TERMINAL_REFRESH_ERROR_CODES = frozenset({"bad_refresh_token", "invalid_grant", "invalid_refresh_token"})


def is_terminal_oauth_refresh_error_code(value: object) -> bool:
    """Return whether a provider code permanently rejects token refresh."""
    return isinstance(value, str) and value.strip().lower() in _TERMINAL_REFRESH_ERROR_CODES


def token_endpoint_origin(token_url: object) -> str | None:
    """Return a token endpoint's scheme and host for logs, without userinfo, path, or query."""
    if not isinstance(token_url, str):
        return None
    try:
        parsed = urlparse(token_url)
    except ValueError:
        return None
    host = parsed.netloc.rpartition("@")[2]
    return f"{parsed.scheme}://{host}" if parsed.scheme and host else None


class OAuthTokenEndpointChangedError(OAuthRefreshRejectedError):
    """Raised before a token request whose credentials or client are bound to a different token endpoint."""

    def __init__(self, stored_token_url: object, current_token_url: str) -> None:
        super().__init__("OAuth token endpoint binding is missing or changed since authorization")
        self.stored_token_endpoint_origin = token_endpoint_origin(stored_token_url)
        self.current_token_endpoint_origin = token_endpoint_origin(current_token_url)


class OAuthClaimValidationError(OAuthProviderError):
    """Raised when verified provider claims do not satisfy configured policy."""


class OAuthConnectionRequired(OAuthProviderError):  # noqa: N818
    """Raised by tools when a user must connect an OAuth provider."""

    def __init__(
        self,
        message: str,
        *,
        provider_id: str | None = None,
        connect_url: str | None = None,
        reason: str | None = None,
        reset_required: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider_id = provider_id
        self.connect_url = connect_url
        self.reason = reason
        self.reset_required = reset_required


def is_oauth_connection_required_result(result: object) -> bool:
    """Return whether a tool answered with an OAuth connection prompt: the payload, or its JSON as a tool returns it."""
    if isinstance(result, str):
        # Most tool text is not a prompt; parse only text that could be one.
        if "oauth_connection_required" not in result:
            return False
        try:
            result = json.loads(result)
        except ValueError:
            return False
    return isinstance(result, Mapping) and cast("Mapping[str, object]", result).get("oauth_connection_required") is True


def oauth_connection_required_payload(exc: OAuthConnectionRequired) -> dict[str, object]:
    """Return the structured tool payload for one OAuth connection prompt."""
    payload: dict[str, object] = {
        "error": str(exc),
        "oauth_connection_required": True,
        "provider": exc.provider_id,
        "connect_url": exc.connect_url,
    }
    if exc.reason is not None:
        payload["reason"] = exc.reason
    if exc.reset_required:
        payload["reset_required"] = True
    if oauth_connect_url_requires_host_browser(exc.connect_url):
        payload["requires_host_browser"] = True
    return payload


@dataclass(frozen=True, slots=True)
class OAuthClientConfig:
    """Resolved OAuth client settings for one runtime."""

    client_id: str
    client_secret: str | None
    redirect_uri: str

    def matches_credentials(self, credentials: Mapping[str, object]) -> bool:
        """Return whether token credentials were issued for this OAuth client ID."""
        stored_client_id = credentials.get("client_id")
        return isinstance(stored_client_id, str) and stored_client_id.strip() == self.client_id


@dataclass(frozen=True, slots=True)
class OAuthRuntimeEndpoints:
    """OAuth endpoints resolved for one runtime."""

    authorization_url: str
    token_url: str
    token_endpoint_auth_method: _TokenEndpointAuthMethod | None = None
    # Discovered token endpoints are dialed through the server-fetch address guard; None keeps fixed endpoints unguarded.
    token_fetch_allow_private_networks: bool | None = None
    # Registers a client for the current callback when the stored dynamic registration names another one. Only status
    # and connect, which hand out the callback, run it; a token refresh never needs the callback.
    register_moved_callback: Callable[[], Awaitable[None]] | None = field(default=None, compare=False, repr=False)
    prepare_authorization_state: Callable[[str], str] | None = field(default=None, compare=False, repr=False)
    omitted_auth_params: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OAuthClientConfigResolution:
    """Resolved OAuth client settings plus the credential service that supplied them."""

    config: OAuthClientConfig
    service: str
    custom: bool = True
    dynamically_registered: bool = False
    registered_redirect_uri: str | None = None
    registered_token_url: str | None = None
    platform_relayed: bool = False
    # A fixed-endpoint client may still resolve differently by runtime (e.g. direct Google vs. the platform relay).
    bound_token_url: str | None = None


@dataclass(frozen=True, slots=True)
class OAuthTokenResult:
    """Normalized token payload plus optional verified identity claims."""

    token_data: dict[str, Any]
    claims: dict[str, Any] = field(default_factory=dict)
    claims_verified: bool = False


@dataclass(frozen=True, slots=True)
class _OAuthClaimValidationContext:
    """Inputs passed to a provider-specific claim validator."""

    provider_id: str
    token_data: Mapping[str, Any]
    claims: Mapping[str, Any]
    claims_verified: bool
    runtime_paths: RuntimePaths


_OAuthTokenParser = Callable[["OAuthProvider", Mapping[str, Any], OAuthClientConfig, "RuntimePaths"], OAuthTokenResult]
_OAuthTokenExchanger = Callable[
    ["OAuthProvider", str, OAuthClientConfig, "RuntimePaths", str | None],
    OAuthTokenResult | Awaitable[OAuthTokenResult],
]
_OAuthClaimValidator = Callable[[_OAuthClaimValidationContext], None]
_OAuthAccountClaimsReader = Callable[[Mapping[str, Any]], Mapping[str, Any]]
_OAuthRuntimeResolver = Callable[["OAuthProvider", "RuntimePaths"], Awaitable[OAuthRuntimeEndpoints]]


@dataclass(frozen=True, slots=True)
class OAuthRuntimeBootstrapper:
    """Async endpoint resolver with an offline check for first-time client setup."""

    resolve: _OAuthRuntimeResolver
    can_attempt_client_setup: Callable[[RuntimePaths, bool], bool]
    # Use a separate resolver when connection setup can replace a client that still owns active grants.
    resolve_for_refresh: _OAuthRuntimeResolver | None = None

    async def __call__(self, provider: OAuthProvider, runtime_paths: RuntimePaths) -> OAuthRuntimeEndpoints:
        """Resolve endpoints and provision the client if needed."""
        return await self.resolve(provider, runtime_paths)


def _normalize_env_names(names: str | Sequence[str] | None) -> tuple[str, ...]:
    if names is None:
        return ()
    if isinstance(names, str):
        return (names,)
    return tuple(name for name in names if name)


def _split_csv(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(part.strip().lower() for part in value.split(",") if part.strip())


def _runtime_env_value(runtime_paths: RuntimePaths, names: tuple[str, ...]) -> str | None:
    plain = runtime_paths.plain_env_value(names)
    return None if plain is None else plain[0]


def _decode_jwt_claims_unverified(token: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) < 2:
        return {}
    payload = parts[1]
    payload += "=" * (-len(payload) % 4)
    try:
        decoded = base64.urlsafe_b64decode(payload.encode("ascii"))
        claims = json.loads(decoded.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return claims if isinstance(claims, dict) else {}


def _default_token_parser(
    provider: OAuthProvider,
    token_response: Mapping[str, Any],
    client_config: OAuthClientConfig,
    runtime_paths: RuntimePaths,
) -> OAuthTokenResult:
    del runtime_paths
    access_token = token_response.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        msg = "OAuth provider did not return an access token"
        raise OAuthProviderError(msg)

    token_data: dict[str, Any] = {
        "token": access_token,
        "client_id": client_config.client_id,
        "_source": "oauth",
        "_oauth_provider": provider.id,
    }
    response_scope = token_response.get("scope")
    if isinstance(response_scope, str) and response_scope.strip():
        token_data["scopes"] = response_scope.split()
    refresh_token = token_response.get("refresh_token")
    if isinstance(refresh_token, str) and refresh_token:
        token_data["refresh_token"] = refresh_token
    token_type = token_response.get("token_type")
    if isinstance(token_type, str) and token_type:
        token_data["token_type"] = token_type
    expires_at = oauth_expires_at_from_response(token_response)
    if expires_at is not None:
        token_data["expires_at"] = expires_at

    id_token = token_response.get("id_token")
    claims: dict[str, Any] = {}
    if isinstance(id_token, str) and id_token:
        token_data["_id_token"] = id_token
        claims = _decode_jwt_claims_unverified(id_token)

    return OAuthTokenResult(token_data=token_data, claims=claims, claims_verified=False)


def _token_result_with_core_metadata(
    provider: OAuthProvider,
    result: OAuthTokenResult,
    *,
    client_id: str | None = None,
    fallback_scopes: Sequence[str] | None = None,
    token_url: str | None = None,
) -> OAuthTokenResult:
    token_data = dict(result.token_data)
    if client_id is not None:
        token_data["client_id"] = client_id
    token_data["_source"] = "oauth"
    token_data["_oauth_provider"] = provider.id
    if token_url is not None:
        token_data["token_uri"] = token_url
    if not isinstance(token_data.get("scopes"), list):
        token_data["scopes"] = list(provider.scopes if fallback_scopes is None else fallback_scopes)
    return OAuthTokenResult(
        token_data=token_data,
        claims=dict(result.claims),
        claims_verified=result.claims_verified,
    )


def _refresh_fallback_scopes(
    token_data: Mapping[str, Any],
    token_response: Mapping[str, Any],
    requested_scope: str,
) -> list[Any]:
    """Resolve refresh scopes without inferring grants from current configuration."""
    for scope in (token_response.get("scope"), requested_scope):
        if isinstance(scope, str) and scope.strip():
            return scope.split()
    stored_scopes = token_data.get("scopes")
    if isinstance(stored_scopes, list):
        return list(stored_scopes)
    stored_scope = token_data.get("scope")
    return stored_scope.split() if isinstance(stored_scope, str) else []


def _verified_claims_for_storage(claims: Mapping[str, Any]) -> dict[str, Any]:
    """Return verified claims needed for later identity-policy checks."""
    return dict(claims)


def _claim_email_domain(claims: Mapping[str, Any]) -> str | None:
    email = claims.get("email")
    if not isinstance(email, str) or "@" not in email:
        return None
    return email.rsplit("@", 1)[-1].lower()


def oauth_expires_at_from_response(token_response: Mapping[str, Any]) -> float | None:
    """Return an absolute expiry timestamp from a provider or OAuth client token response."""
    expires_at = token_response.get("expires_at")
    if isinstance(expires_at, int | float) and expires_at > 0:
        return float(expires_at)
    expires_in = token_response.get("expires_in")
    if isinstance(expires_in, int | float) and expires_in > 0:
        return time.time() + float(expires_in)
    return None


def _token_data_needs_refresh(token_data: Mapping[str, Any]) -> bool:
    refresh_token = token_data.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token:
        return False
    token = token_data.get("token") or token_data.get("access_token")
    if not isinstance(token, str) or not token:
        return True
    return oauth_access_token_expires_soon(token_data)


def oauth_access_token_expires_soon(token_data: Mapping[str, object]) -> bool:
    """Check whether a stored access token's expiry falls within the refresh window."""
    expires_at = token_data.get("expires_at")
    if isinstance(expires_at, bool) or not isinstance(expires_at, int | float) or not math.isfinite(expires_at):
        return False
    return float(expires_at) <= time.time() + _DEFAULT_REFRESH_SKEW_SECONDS


def _oauth_error_fields(error: object, description: object) -> tuple[str | None, str | None, str | None]:
    """Return safe OAuth error code and detail from standard non-secret response fields."""
    error_code = error.strip().lower() if isinstance(error, str) and error.strip() else None
    error_description = description.strip() if isinstance(description, str) and description.strip() else None
    parts = [value.strip() for value in (error, description) if isinstance(value, str) and value.strip()]
    return error_code, error_description, ": ".join(parts) if parts else None


def _http_status_oauth_error_fields(exc: httpx2.HTTPStatusError) -> tuple[str | None, str | None, str | None]:
    """Return OAuth error detail from an HTTP error response body, if present."""
    try:
        payload = exc.response.json()
    except (ValueError, UnicodeDecodeError):
        return None, None, None
    if not isinstance(payload, Mapping):
        return None, None, None
    return _oauth_error_fields(payload.get("error"), payload.get("error_description"))


def _require_token_response_json_object(response: httpx2.Response) -> httpx2.Response:
    """Raise a decode error for a success token response whose body is not a JSON object.

    Authlib 1.9 raises a bare ValueError for that body, which callers cannot tell apart from a programming error.
    Error statuses pass through, so Authlib raises their HTTP error.
    """
    if response.is_success and not isinstance(response.json(), dict):
        msg = "OAuth token endpoint response is not a JSON object"
        raise OAuthTokenResponseBodyError(msg)
    return response


def _token_client_transport(endpoints: OAuthRuntimeEndpoints) -> dict[str, Any]:
    """Return the guarded httpx2 transport option for a discovered token endpoint."""
    if endpoints.token_fetch_allow_private_networks is None:
        return {}
    from mindroom.server_fetch_httpx2 import ServerFetchAsyncHTTPX2Transport  # noqa: PLC0415

    return {
        "transport": ServerFetchAsyncHTTPX2Transport(
            allow_private_networks=endpoints.token_fetch_allow_private_networks,
        ),
    }


def _oauth_refresh_error(
    exc: AuthlibBaseError | httpx2.HTTPError | ServerFetchUrlError | TimeoutError | ValueError,
) -> OAuthProviderError:
    """Build a safe refresh failure with provider OAuth reason fields when available."""
    import httpx2  # noqa: PLC0415 - Loaded with Authlib's token client, which raised `exc`.

    error_code: str | None = None
    error_description: str | None = None
    detail: str | None = None
    if isinstance(exc, AuthlibBaseError):
        error_code, error_description, detail = _oauth_error_fields(exc.error, exc.description)
    elif isinstance(exc, httpx2.HTTPStatusError):
        error_code, error_description, detail = _http_status_oauth_error_fields(exc)

    msg = "OAuth token refresh failed"
    if detail is not None:
        if is_terminal_oauth_refresh_error_code(error_code):
            return OAuthRefreshRejectedError(
                msg,
                oauth_error=error_code,
            )
        return OAuthProviderError(
            f"{msg}: {detail}",
            oauth_error=error_code,
            oauth_error_description=error_description,
        )
    return OAuthProviderError(msg)


def _generate_pkce_code_verifier() -> str:
    """Return one high-entropy PKCE verifier."""
    return secrets.token_urlsafe(64)


def _pkce_s256_code_challenge(code_verifier: str) -> str:
    """Return the RFC 7636 S256 challenge for one verifier."""
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


@dataclass(frozen=True, slots=True)
class OAuthLegacyCredentials:
    """Tokens a provider's former routes stored outside the OAuth store, adopted when a scope's store is created.

    `read` returns the scope's tokens in the store's format, or None; `remove` drops them once the store holding
    them committed.
    """

    read: Callable[[OAuthCredentialStoreContext], dict[str, Any] | None]
    remove: Callable[[OAuthCredentialStoreContext], None]


@dataclass(frozen=True, slots=True)
class OAuthConsentGroup:
    """Providers sharing one OAuth app and account that can be connected together with one sign-in."""

    key: str
    display_name: str
    # Dynamic providers may advertise endpoints without running their bootstrapper on a read.
    offline_endpoints: (
        Callable[[OAuthProvider, RuntimePaths, OAuthClientConfigResolution | None], tuple[str, str]] | None
    ) = None

    def __post_init__(self) -> None:
        """Validate the group key and name."""
        validate_service_name(self.key)
        if not self.display_name.strip():
            msg = f"OAuth consent group '{self.key}' must have a display name"
            raise ValueError(msg)


OAuthConnectionIssue = Literal["temporarily_unavailable", "reauth_required", "destination_mismatch"]


@dataclass(frozen=True, slots=True)
class OAuthAccessVerificationContext:
    """The access token and its tool settings, or an Agent Keys flow that verifies independently of the tool."""

    access_token: str = field(repr=False)
    tool_settings: Mapping[str, object] | None = None
    is_callback: bool = False
    egress_flow: bool = field(default=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class OAuthAccessVerificationResult:
    """Whether destination access was verified, with fixed MindRoom-authored copy only."""

    status: Literal["ok", OAuthConnectionIssue]
    detail: str | None = None

    def __post_init__(self) -> None:
        """Reject malformed results before they reach a callback or status response."""
        if not isinstance(self.status, str) or self.status not in {
            "ok",
            "temporarily_unavailable",
            "reauth_required",
            "destination_mismatch",
        }:
            msg = "Invalid OAuth access verification status"
            raise ValueError(msg)
        if self.detail is not None and not isinstance(self.detail, str):
            msg = "OAuth access verification detail must be a string"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class OAuthProvider:
    """Provider definition registered by core or a plugin."""

    id: str
    display_name: str
    authorization_url: str
    token_url: str
    scopes: tuple[str, ...]
    credential_service: str
    tool_config_service: str | None = None
    client_config_services: tuple[str, ...] = ()
    shared_client_config_services: tuple[str, ...] = ()
    default_redirect_path: str | None = None
    extra_auth_params: Mapping[str, str] = field(default_factory=dict)
    extra_token_params: Mapping[str, str] = field(default_factory=dict)
    token_endpoint_auth_method: _TokenEndpointAuthMethod = _DEFAULT_TOKEN_ENDPOINT_AUTH_METHOD
    pkce_code_challenge_method: _PKCECodeChallengeMethod | None = None
    allow_empty_scopes: bool = False
    requester_scoped_credentials: bool = False
    tool_config_oauth_fallback_fields: tuple[str, ...] = ()
    allowed_email_domains: tuple[str, ...] = ()
    allowed_hosted_domains: tuple[str, ...] = ()
    allowed_email_domains_env: str | Sequence[str] | None = None
    allowed_hosted_domains_env: str | Sequence[str] | None = None
    status_capabilities: tuple[str, ...] = ()
    token_parser: _OAuthTokenParser | None = None
    token_exchanger: _OAuthTokenExchanger | None = None
    claim_validator: _OAuthClaimValidator | None = None
    runtime_bootstrapper: _OAuthRuntimeResolver | None = None
    # Reads verified account claims with the token a standard code exchange just returned, for a provider whose
    # token response carries none (GitHub's login). It runs once per connection and never on refresh, which keeps
    # the claims already stored. It is best effort: it may return no claims or raise, and a failed read (an
    # exception is caught and logged by its type only) leaves the connection without them.
    account_claims_reader: _OAuthAccountClaimsReader | None = None
    legacy_credentials: OAuthLegacyCredentials | None = None
    # Set only when this provider's refresh tokens stay valid after use, so one sign-in can connect every member.
    consent_group: OAuthConsentGroup | None = None
    # Opt-in scopes, each naming the capability a reconnect would add.
    optional_scopes: Mapping[str, str] = field(default_factory=dict)
    access_verifier: Callable[[OAuthAccessVerificationContext], Awaitable[OAuthAccessVerificationResult]] | None = (
        field(
            default=None,
            compare=False,
            repr=False,
        )
    )

    def __post_init__(self) -> None:
        """Validate provider identifiers and redirect path shape."""
        validate_service_name(self.id)
        validate_service_name(self.credential_service)
        if is_oauth_client_config_service(self.credential_service):
            msg = (
                f"OAuth provider '{self.id}' credential_service '{self.credential_service}' "
                "must not end with '_oauth_client'"
            )
            raise ValueError(msg)
        if not is_oauth_token_service(self.credential_service):
            msg = f"OAuth provider '{self.id}' credential_service '{self.credential_service}' must end with '_oauth'"
            raise ValueError(msg)
        if self.tool_config_service is not None:
            validate_service_name(self.tool_config_service)
            if is_oauth_token_service(self.tool_config_service):
                msg = (
                    f"OAuth provider '{self.id}' tool_config_service '{self.tool_config_service}' "
                    "must not end with '_oauth'"
                )
                raise ValueError(msg)
            if is_oauth_client_config_service(self.tool_config_service):
                msg = (
                    f"OAuth provider '{self.id}' tool_config_service '{self.tool_config_service}' "
                    "must not end with '_oauth_client'"
                )
                raise ValueError(msg)
        self._validate_client_config_services()
        self._validate_provider_options()
        self._validate_redirect_path()

    def _validate_client_config_services(self) -> None:
        """Validate OAuth client config service names."""
        for service in self.all_client_config_services:
            validate_service_name(service)
            if not is_oauth_client_config_service(service):
                msg = f"OAuth provider '{self.id}' client config service '{service}' must end with '_oauth_client'"
                raise ValueError(msg)
        if not self.all_client_config_services:
            msg = f"OAuth provider '{self.id}' must declare at least one client config service"
            raise ValueError(msg)

    def _validate_provider_options(self) -> None:
        """Validate provider OAuth options."""
        if not set(self.optional_scopes).issubset(self.scopes):
            msg = f"OAuth provider '{self.id}' optional scopes must be among its scopes"
            raise ValueError(msg)
        if not self.required_scopes and not self.allow_empty_scopes:
            msg = f"OAuth provider '{self.id}' must declare at least one required scope"
            raise ValueError(msg)
        if self.token_endpoint_auth_method not in _SUPPORTED_TOKEN_ENDPOINT_AUTH_METHODS:
            msg = f"OAuth provider '{self.id}' has unsupported token endpoint auth method"
            raise ValueError(msg)
        if self.pkce_code_challenge_method not in _SUPPORTED_PKCE_CODE_CHALLENGE_METHODS:
            msg = f"OAuth provider '{self.id}' supports only S256 PKCE"
            raise ValueError(msg)

    def _validate_redirect_path(self) -> None:
        """Validate provider callback path shape."""
        redirect_path = self.redirect_path
        if not redirect_path.startswith("/"):
            msg = f"OAuth provider '{self.id}' default_redirect_path must start with '/'"
            raise ValueError(msg)

    @property
    def required_scopes(self) -> tuple[str, ...]:
        """Return the scopes requested by default and needed to use a stored grant."""
        return tuple(scope for scope in self.scopes if scope not in self.optional_scopes)

    @property
    def all_client_config_services(self) -> tuple[str, ...]:
        """Return provider-specific then shared OAuth client config services."""
        return (*self.client_config_services, *self.shared_client_config_services)

    @property
    def client_config_secret_required(self) -> bool:
        """Return whether an operator-supplied client must have a secret."""
        return self.token_endpoint_auth_method != _PUBLIC_TOKEN_ENDPOINT_AUTH_METHOD

    @property
    def redirect_path(self) -> str:
        """Return the relative MindRoom callback path for this provider."""
        return self.default_redirect_path or f"/api/oauth/{self.id}/callback"

    def client_config(self, runtime_paths: RuntimePaths) -> OAuthClientConfig | None:
        """Return resolved client settings or None when the provider is not configured."""
        resolution = self.client_config_resolution(runtime_paths)
        return resolution.config if resolution is not None else None

    def client_config_resolution(self, runtime_paths: RuntimePaths) -> OAuthClientConfigResolution | None:
        """Return stored OAuth app client settings and their source."""
        manager = get_runtime_credentials_manager(runtime_paths)
        for service in self.client_config_services:
            credentials = manager.load_credentials(service)
            config = self._stored_client_config_from_service(runtime_paths, credentials, True)
            if config is not None:
                credentials = credentials or {}
                runtime_bootstrapped = credentials.get(RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY) is True
                registered_redirect_uri = credentials.get(OAUTH_DYNAMIC_CLIENT_REGISTERED_REDIRECT_URI_KEY)
                registered_token_url = credentials.get(OAUTH_DYNAMIC_CLIENT_REGISTERED_TOKEN_URL_KEY)
                return OAuthClientConfigResolution(
                    config=config,
                    service=service,
                    custom=not runtime_bootstrapped,
                    dynamically_registered=(
                        runtime_bootstrapped and credentials.get("_source") == OAUTH_DYNAMIC_CLIENT_REGISTRATION_SOURCE
                    ),
                    registered_redirect_uri=(
                        registered_redirect_uri if isinstance(registered_redirect_uri, str) else None
                    ),
                    registered_token_url=registered_token_url if isinstance(registered_token_url, str) else None,
                )
        for service in self.shared_client_config_services:
            credentials = manager.load_credentials(service)
            resolution = self._shared_client_config_resolution(runtime_paths, service, credentials or {})
            if resolution is not None:
                return resolution
        return None

    def _shared_client_config_resolution(
        self,
        runtime_paths: RuntimePaths,
        service: str,
        credentials: Mapping[str, Any],
    ) -> OAuthClientConfigResolution | None:
        config = self._stored_client_config_from_service(runtime_paths, credentials, False)
        if config is None:
            return None
        return OAuthClientConfigResolution(
            config=config,
            service=service,
            custom=credentials.get(RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY) is not True,
        )

    async def client_config_resolution_async(
        self,
        runtime_paths: RuntimePaths,
    ) -> OAuthClientConfigResolution | None:
        """Return stored client settings for handing out the callback, after any lazy bootstrap or moved-callback registration."""
        resolution = await asyncio.to_thread(self.client_config_resolution, runtime_paths)
        if self.runtime_bootstrapper is None or (
            resolution is not None and not self.dynamic_client_callback_moved(resolution, runtime_paths)
        ):
            return resolution
        endpoints = await self.runtime_endpoints(runtime_paths)
        if resolution is not None and endpoints.register_moved_callback is not None:
            await endpoints.register_moved_callback()
        return await asyncio.to_thread(self.client_config_resolution, runtime_paths)

    def dynamic_client_callback_moved(
        self,
        resolution: OAuthClientConfigResolution,
        runtime_paths: RuntimePaths,
    ) -> bool:
        """Return whether a dynamic registration names another callback than this runtime's that a browser can use.

        A dynamic client serves only a loopback callback or an HTTPS one on a public DNS name, so a move to any other
        callback, such as an `http://` LAN address, keeps the stored client and the connections it issued.
        """
        redirect_uri = self.default_redirect_uri(runtime_paths)
        hostname = urlparse(redirect_uri).hostname
        return (
            resolution.dynamically_registered
            and resolution.config.redirect_uri != redirect_uri
            and (
                is_oauth_loopback_hostname(hostname)
                or is_valid_hosted_oauth_callback_for_request(redirect_uri, hostname)
            )
        )

    def _stored_client_config_from_service(
        self,
        runtime_paths: RuntimePaths,
        credentials: Mapping[str, Any] | None,
        use_stored_redirect_uri: bool,
    ) -> OAuthClientConfig | None:
        """Return stored OAuth app client settings from one credential document."""
        if not credentials:
            return None
        client_id = credentials.get("client_id")
        client_secret = credentials.get("client_secret")
        if not isinstance(client_id, str) or not client_id.strip():
            return None
        if self.client_config_secret_required and (not isinstance(client_secret, str) or not client_secret.strip()):
            return None
        redirect_uri = credentials.get("redirect_uri") if use_stored_redirect_uri else None
        return OAuthClientConfig(
            client_id=client_id.strip(),
            client_secret=client_secret.strip() if isinstance(client_secret, str) and client_secret.strip() else None,
            redirect_uri=redirect_uri.strip()
            if isinstance(redirect_uri, str) and redirect_uri.strip()
            else self.default_redirect_uri(runtime_paths),
        )

    async def require_client_config_async(
        self,
        runtime_paths: RuntimePaths,
        *,
        token_url: str | None = None,
    ) -> OAuthClientConfig:
        """Return client settings after lazy bootstrap, enforcing endpoint binding if a URL is supplied."""
        resolution = await self.client_config_resolution_async(runtime_paths)
        if resolution is None:
            raise self._missing_client_config_error()
        if token_url is not None and resolution.bound_token_url is not None and resolution.bound_token_url != token_url:
            raise OAuthTokenEndpointChangedError(resolution.bound_token_url, token_url)
        return resolution.config

    async def _require_client_config_for_token_url(
        self,
        runtime_paths: RuntimePaths,
        token_url: str,
    ) -> OAuthClientConfig:
        """Return the stored client settings for a token request, refusing a registration for another token endpoint.

        The caller has resolved `runtime_endpoints`. Token requests never register a client for a moved callback,
        so connections keep refreshing whatever the current callback is.
        """
        resolution = await asyncio.to_thread(self.client_config_resolution, runtime_paths)
        if resolution is None:
            raise self._missing_client_config_error()
        if resolution.dynamically_registered and resolution.registered_token_url != token_url:
            raise OAuthTokenEndpointChangedError(resolution.registered_token_url, token_url)
        if resolution.bound_token_url is not None and resolution.bound_token_url != token_url:
            raise OAuthTokenEndpointChangedError(resolution.bound_token_url, token_url)
        return resolution.config

    def _missing_client_config_error(self) -> _OAuthProviderNotConfiguredError:
        """Build one safe client-configuration error."""
        services = ", ".join(self.all_client_config_services) or "a *_oauth_client credential service"
        required_fields = "client_id and client_secret" if self.client_config_secret_required else "client_id"
        msg = f"OAuth provider '{self.id}' is not configured. Store {required_fields} in {services}."
        return _OAuthProviderNotConfiguredError(msg)

    async def runtime_endpoints(
        self,
        runtime_paths: RuntimePaths,
        *,
        for_refresh: bool = False,
    ) -> OAuthRuntimeEndpoints:
        """Return OAuth endpoints, resolving dynamic provider metadata when configured."""
        bootstrapper = self.runtime_bootstrapper
        if for_refresh and isinstance(bootstrapper, OAuthRuntimeBootstrapper):
            bootstrapper = bootstrapper.resolve_for_refresh or bootstrapper
        if bootstrapper is not None:
            endpoints = await bootstrapper(self, runtime_paths)
        else:
            endpoints = OAuthRuntimeEndpoints(
                authorization_url=self.authorization_url,
                token_url=self.token_url,
                token_endpoint_auth_method=self.token_endpoint_auth_method,
            )
        if not endpoints.authorization_url.strip() or not endpoints.token_url.strip():
            msg = f"OAuth provider '{self.id}' could not resolve authorization and token endpoints."
            raise OAuthProviderError(msg)
        return endpoints

    def _runtime_token_endpoint_auth_method(
        self,
        endpoints: OAuthRuntimeEndpoints,
    ) -> _TokenEndpointAuthMethod:
        """Return the token endpoint auth method after endpoint resolution."""
        return endpoints.token_endpoint_auth_method or self.token_endpoint_auth_method

    def default_redirect_uri(self, runtime_paths: RuntimePaths) -> str:
        """Return this provider's callback on `MINDROOM_PUBLIC_URL`, or on MindRoom's local origin when it is unset."""
        return f"{configured_public_url(runtime_paths) or local_api_origin(runtime_paths)}{self.redirect_path}"

    def issue_pkce_code_verifier(self) -> str | None:
        """Return a new PKCE verifier when this provider requires PKCE."""
        if self.pkce_code_challenge_method is None:
            return None
        return _generate_pkce_code_verifier()

    async def authorization_uri_async(
        self,
        runtime_paths: RuntimePaths,
        endpoints: OAuthRuntimeEndpoints,
        *,
        state: str,
        code_verifier: str | None = None,
        include_optional_scopes: bool = False,
    ) -> str:
        """Build the provider authorization URL from endpoints the caller resolved and bound to the state."""
        client_config = await self.require_client_config_async(runtime_paths, token_url=endpoints.token_url)
        from authlib.integrations.requests_client import OAuth2Session  # noqa: PLC0415

        client = OAuth2Session(
            client_id=client_config.client_id,
            client_secret=client_config.client_secret,
            scope=self.scopes if include_optional_scopes else self.required_scopes,
            redirect_uri=client_config.redirect_uri,
            token_endpoint_auth_method=self._runtime_token_endpoint_auth_method(endpoints),
        )
        auth_params = dict(self.extra_auth_params)
        for key in endpoints.omitted_auth_params:
            auth_params.pop(key, None)
        if endpoints.prepare_authorization_state is not None:
            state = endpoints.prepare_authorization_state(state)
        if self.pkce_code_challenge_method is not None:
            if not code_verifier:
                msg = "OAuth provider requires a PKCE code verifier"
                raise OAuthProviderError(msg)
            auth_params["code_challenge"] = _pkce_s256_code_challenge(code_verifier)
            auth_params["code_challenge_method"] = self.pkce_code_challenge_method
        try:
            authorization_url, _ = client.create_authorization_url(
                endpoints.authorization_url,
                state=state,
                **auth_params,
            )
        finally:
            client.close()
        return authorization_url

    async def exchange_code(
        self,
        code: str,
        runtime_paths: RuntimePaths,
        *,
        token_url: str,
        code_verifier: str | None = None,
        include_optional_scopes: bool = False,
    ) -> OAuthTokenResult:
        """Exchange an authorization code at the token endpoint bound when the authorization URL was built."""
        endpoints = await self.runtime_endpoints(runtime_paths)
        if endpoints.token_url != token_url:
            msg = "OAuth token endpoint changed since authorization"
            raise OAuthProviderError(msg)
        client_config = await self._require_client_config_for_token_url(runtime_paths, token_url)
        if self.pkce_code_challenge_method is not None and not code_verifier:
            msg = "OAuth provider requires a PKCE code verifier"
            raise OAuthProviderError(msg)
        requested_scopes = self.scopes if include_optional_scopes else self.required_scopes
        if self.token_exchanger is not None:
            result = await asyncio.to_thread(
                self.token_exchanger,
                self,
                code,
                client_config,
                runtime_paths,
                code_verifier,
            )
            if not isinstance(result, OAuthTokenResult):
                result = await cast("Awaitable[OAuthTokenResult]", result)
            return _token_result_with_core_metadata(
                self,
                result,
                client_id=client_config.client_id,
                fallback_scopes=requested_scopes,
                token_url=token_url,
            )

        import httpx2  # noqa: PLC0415 - Authlib's token client runs on httpx2.
        from authlib.integrations.httpx_client import AsyncOAuth2Client  # noqa: PLC0415

        async with AsyncOAuth2Client(
            client_id=client_config.client_id,
            client_secret=client_config.client_secret,
            scope=requested_scopes,
            redirect_uri=client_config.redirect_uri,
            token_endpoint_auth_method=self._runtime_token_endpoint_auth_method(endpoints),
            timeout=_DEFAULT_AUTHORIZE_TIMEOUT_SECONDS,
            **_token_client_transport(endpoints),
        ) as client:
            client.register_compliance_hook("access_token_response", _require_token_response_json_object)
            try:
                fetch_kwargs: dict[str, Any] = {
                    "code": code,
                    "grant_type": "authorization_code",
                }
                fetch_kwargs.update(self.extra_token_params)
                if self.pkce_code_challenge_method is not None:
                    fetch_kwargs["code_verifier"] = code_verifier
                token_response = await client.fetch_token(
                    token_url,
                    **fetch_kwargs,
                )
            except (AuthlibBaseError, httpx2.HTTPError, ServerFetchUrlError, *_TOKEN_RESPONSE_DECODE_ERRORS) as exc:
                msg = "OAuth token exchange failed"
                raise OAuthProviderError(msg) from exc
        if not isinstance(token_response, Mapping):
            msg = "OAuth token exchange failed"
            raise OAuthProviderError(msg)
        parser = self.token_parser or _default_token_parser
        token_response = dict(token_response)
        result = await asyncio.to_thread(parser, self, token_response, client_config, runtime_paths)
        if self.account_claims_reader is not None and not result.claims:
            account_claims = await self._read_account_claims(self.account_claims_reader, result.token_data)
            if account_claims:
                result = OAuthTokenResult(
                    token_data=result.token_data,
                    claims=dict(account_claims),
                    claims_verified=True,
                )
        return _token_result_with_core_metadata(
            self,
            result,
            client_id=client_config.client_id,
            fallback_scopes=requested_scopes,
            token_url=token_url,
        )

    async def _read_account_claims(
        self,
        reader: _OAuthAccountClaimsReader,
        token_data: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Run the best-effort claims reader; a reader that raises costs the connection its claims, never the connection."""
        try:
            return await asyncio.to_thread(reader, token_data)
        except Exception as exc:
            logger.warning("oauth_account_claims_read_failed", provider_id=self.id, error_type=type(exc).__name__)
            return {}

    async def _request_refresh_grant(self, request_refresh: Callable[[], Awaitable[object]]) -> object:
        """Send one refresh grant, repeating it once within a shared deadline when its response is lost."""
        import httpx2  # noqa: PLC0415 - Authlib's token client runs on httpx2.

        # The request was sent, so the provider may have redeemed the refresh token even though its response was lost.
        response_lost_errors = (httpx2.ReadTimeout, httpx2.ReadError, httpx2.RemoteProtocolError)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _REFRESH_GRANT_DEADLINE_SECONDS
        try:
            async with asyncio.timeout_at(deadline):
                try:
                    return await request_refresh()
                except response_lost_errors as exc:
                    if deadline - loop.time() < _REFRESH_REPEAT_MIN_SECONDS:
                        raise
                    # Providers that rotate refresh tokens, such as Slack, honor a just-redeemed token only for a
                    # short grace period, so repeat the grant right away to recover the rotated token it returns.
                    logger.info(
                        "oauth_refresh_retrying_after_lost_response",
                        provider_id=self.id,
                        credential_service=self.credential_service,
                        error_type=next(
                            error_type.__name__ for error_type in response_lost_errors if isinstance(exc, error_type)
                        ),
                    )
                    return await request_refresh()
        except (
            AuthlibBaseError,
            httpx2.HTTPError,
            ServerFetchUrlError,
            TimeoutError,
            *_TOKEN_RESPONSE_DECODE_ERRORS,
        ) as exc:
            raise _oauth_refresh_error(exc) from exc

    async def refresh_token_data(
        self,
        token_data: Mapping[str, Any],
        runtime_paths: RuntimePaths,
    ) -> dict[str, Any] | None:
        """Refresh expiring token data and return updated credentials, or None."""
        if not _token_data_needs_refresh(token_data):
            return None
        refresh_token = cast("str", token_data["refresh_token"])

        endpoints = await self.runtime_endpoints(runtime_paths, for_refresh=True)
        stored_token_url = token_data.get("token_uri")
        # LEGACY_COMPAT: OAuth credentials stored without a `token_uri` endpoint binding.
        # Legacy format: stored credentials whose mapping has no `token_uri`, produced by plugin `token_exchanger` or
        # `token_parser` results that core did not stamp; built-in parsers have written `token_uri` since v2026.5.3.
        # Last legacy release: v2026.9.361 for unstamped plugin output (unversioned external input); the replacement,
        # v2026.9.362, stamps the authorization-bound endpoint on every exchange and refresh result.
        # Handling: reject before building a client or sending the refresh token; the lifecycle deletes the
        # credential, logs `token_endpoint_changed`, and the user reconnects.
        # Coverage: tests/test_mcp_oauth.py::test_mcp_oauth_refresh_rejects_token_endpoint_discovered_after_authorization
        if stored_token_url != endpoints.token_url:
            raise OAuthTokenEndpointChangedError(stored_token_url, endpoints.token_url)
        client_config = await self._require_client_config_for_token_url(runtime_paths, endpoints.token_url)
        if not client_config.matches_credentials(token_data):
            msg = "OAuth refresh grant belongs to a different client"
            raise OAuthProviderError(msg)
        from authlib.integrations.httpx_client import AsyncOAuth2Client  # noqa: PLC0415

        async with AsyncOAuth2Client(
            client_id=client_config.client_id,
            client_secret=client_config.client_secret,
            token_endpoint_auth_method=self._runtime_token_endpoint_auth_method(endpoints),
            timeout=_DEFAULT_AUTHORIZE_TIMEOUT_SECONDS,
            **_token_client_transport(endpoints),
        ) as client:
            client.register_compliance_hook("refresh_token_response", _require_token_response_json_object)
            request_refresh = partial(
                client.refresh_token,
                endpoints.token_url,
                refresh_token=refresh_token,
                **self.extra_token_params,
            )
            token_response = await self._request_refresh_grant(request_refresh)
        if not isinstance(token_response, Mapping):
            msg = "OAuth token refresh failed"
            raise OAuthProviderError(msg)

        refresh_response = dict(token_response)
        response_refresh_token = refresh_response.get("refresh_token")
        existing_refresh_token = token_data.get("refresh_token")
        if (
            (not isinstance(response_refresh_token, str) or not response_refresh_token)
            and isinstance(existing_refresh_token, str)
            and existing_refresh_token
        ):
            refresh_response["refresh_token"] = existing_refresh_token

        response_claims = refresh_response.get("_oauth_claims")
        existing_claims = token_data.get("_oauth_claims")
        if (
            (not isinstance(response_claims, Mapping) or not response_claims)
            and isinstance(existing_claims, Mapping)
            and existing_claims
        ):
            refresh_response["_oauth_claims"] = existing_claims
        if (
            refresh_response.get("_oauth_claims_verified") is not True
            and token_data.get("_oauth_claims_verified") is True
        ):
            refresh_response["_oauth_claims_verified"] = True
        parser = self.token_parser or _default_token_parser
        result = await asyncio.to_thread(parser, self, refresh_response, client_config, runtime_paths)
        verified_claims = refresh_response.get("_oauth_claims")
        if (
            not result.claims_verified
            and refresh_response.get("_oauth_claims_verified") is True
            and isinstance(verified_claims, Mapping)
        ):
            result = OAuthTokenResult(
                token_data=result.token_data,
                claims=dict(verified_claims),
                claims_verified=True,
            )
        result = _token_result_with_core_metadata(
            self,
            result,
            client_id=client_config.client_id,
            token_url=endpoints.token_url,
            fallback_scopes=_refresh_fallback_scopes(
                token_data,
                refresh_response,
                self.extra_token_params.get("scope", ""),
            ),
        )
        await asyncio.to_thread(self.validate_claims, result, runtime_paths)
        return self.token_result_with_safe_claims(result).token_data

    def resolved_allowed_email_domains(self, runtime_paths: RuntimePaths) -> tuple[str, ...]:
        """Return email-domain restrictions from provider config and env."""
        configured = tuple(domain.strip().lower() for domain in self.allowed_email_domains if domain.strip())
        env_value = _runtime_env_value(runtime_paths, _normalize_env_names(self.allowed_email_domains_env))
        return tuple(dict.fromkeys((*configured, *_split_csv(env_value))))

    def resolved_allowed_hosted_domains(self, runtime_paths: RuntimePaths) -> tuple[str, ...]:
        """Return hosted-domain restrictions from provider config and env."""
        configured = tuple(domain.strip().lower() for domain in self.allowed_hosted_domains if domain.strip())
        env_value = _runtime_env_value(runtime_paths, _normalize_env_names(self.allowed_hosted_domains_env))
        return tuple(dict.fromkeys((*configured, *_split_csv(env_value))))

    def validate_claims(self, result: OAuthTokenResult, runtime_paths: RuntimePaths) -> None:
        """Apply generic and provider-specific identity restrictions."""
        allowed_email_domains = self.resolved_allowed_email_domains(runtime_paths)
        allowed_hosted_domains = self.resolved_allowed_hosted_domains(runtime_paths)
        if (allowed_email_domains or allowed_hosted_domains) and not result.claims_verified:
            msg = "Configured OAuth identity restrictions require verified provider claims"
            raise OAuthClaimValidationError(msg)

        if allowed_email_domains:
            if result.claims.get("email_verified") is not True:
                msg = "OAuth account email ownership is not verified"
                raise OAuthClaimValidationError(msg)
            email_domain = _claim_email_domain(result.claims)
            if email_domain is None or email_domain not in allowed_email_domains:
                msg = "OAuth account email domain is not allowed"
                raise OAuthClaimValidationError(msg)

        if allowed_hosted_domains:
            hosted_domain = result.claims.get("hd")
            if not isinstance(hosted_domain, str) or hosted_domain.lower() not in allowed_hosted_domains:
                msg = "OAuth hosted domain claim is not allowed"
                raise OAuthClaimValidationError(msg)

        if self.claim_validator is not None:
            context = _OAuthClaimValidationContext(
                provider_id=self.id,
                token_data=result.token_data,
                claims=result.claims,
                claims_verified=result.claims_verified,
                runtime_paths=runtime_paths,
            )
            self.claim_validator(context)

    def token_result_with_safe_claims(self, result: OAuthTokenResult) -> OAuthTokenResult:
        """Return token result with safe claim summary persisted as internal metadata."""
        result = _token_result_with_core_metadata(self, result)
        token_data = dict(result.token_data)
        token_data.pop("_id_token", None)
        token_data.pop("id_token", None)
        token_data.pop("client_secret", None)
        token_data.pop("_oauth_claims", None)
        token_data.pop("_oauth_claims_verified", None)
        if result.claims and result.claims_verified:
            token_data["_oauth_claims"] = _verified_claims_for_storage(result.claims)
            token_data["_oauth_claims_verified"] = True
        return OAuthTokenResult(
            token_data=token_data,
            claims=dict(result.claims),
            claims_verified=result.claims_verified,
        )


def oauth_consent_group_provider(members: Sequence[OAuthProvider]) -> OAuthProvider:
    """Return the first member as the lead provider, asking for each required scope once, in member order."""
    if not members:
        msg = "An OAuth consent group needs at least one provider"
        raise OAuthProviderError(msg)
    group_keys = {member.consent_group.key if member.consent_group else None for member in members}
    if len(group_keys) != 1 or None in group_keys:
        msg = "OAuth consent group members must all belong to the same consent group"
        raise OAuthProviderError(msg)
    scopes = tuple(dict.fromkeys(scope for member in members for scope in member.required_scopes))
    return replace(members[0], scopes=scopes, optional_scopes={})
