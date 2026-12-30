"""Reusable OAuth metadata discovery, client ID metadata documents, and dynamic client registration."""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import ParseResult, urlparse, urlunparse

import httpx

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.credentials.policy import (
    OAUTH_DYNAMIC_CLIENT_REGISTERED_REDIRECT_URI_KEY,
    OAUTH_DYNAMIC_CLIENT_REGISTERED_TOKEN_URL_KEY,
    OAUTH_DYNAMIC_CLIENT_REGISTRATION_SOURCE,
    RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY,
)
from mindroom.logging_config import get_logger
from mindroom.oauth.providers import (
    OAuthCallbackRefusedError,
    OAuthClientConfigResolution,
    OAuthClientRegistrationRefusedError,
    OAuthClientSetupUnavailableError,
    OAuthProvider,
    OAuthProviderError,
    OAuthRuntimeBootstrapper,
    OAuthRuntimeEndpoints,
    is_valid_hosted_oauth_callback_for_request,
    token_endpoint_origin,
)
from mindroom.origins import configured_public_url
from mindroom.outbound_http.server_fetch import (
    ServerFetchAsyncHTTPTransport,
    ServerFetchUrlError,
    validate_server_fetch_url,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.constants import RuntimePaths

__all__ = ["OAuthDiscoveryConfig", "client_id_metadata_document", "oauth_runtime_bootstrapper"]

logger = get_logger(__name__)

_DISCOVERY_TIMEOUT_SECONDS = 5.0
_DISCOVERY_CACHE_TTL_SECONDS = 3600.0
_CROSS_LOOP_LOCK_RETRY_SECONDS = 0.01
_JSON_CONTENT_TYPE = "application/json"
_PUBLIC_TOKEN_ENDPOINT_AUTH_METHOD = "none"  # noqa: S105
_CLIENT_METADATA_PATH = "/api/oauth/{provider_id}/client-metadata.json"
_TokenEndpointAuthMethod = Literal["none", "client_secret_post", "client_secret_basic"]


@dataclass(frozen=True, slots=True)
class OAuthDiscoveryConfig:
    """Configuration for one protected-resource OAuth authorization server."""

    resource: str
    discovery: Literal["auto", "manual"] = "auto"
    authorization_server: str | None = None
    authorization_url: str | None = None
    token_url: str | None = None
    registration_url: str | None = None
    dynamic_client_registration: bool = True
    token_endpoint_auth_method: _TokenEndpointAuthMethod = "client_secret_post"  # noqa: S105
    pkce_code_challenge_method: Literal["S256"] | None = None
    allow_insecure_env: str = "MINDROOM_OAUTH_ALLOW_INSECURE_DISCOVERY"
    allow_private_env: str = "MINDROOM_OAUTH_ALLOW_PRIVATE_DISCOVERY"
    error_label: str = "OAuth"
    client_registration: Literal["auto", "dcr", "cimd"] = "auto"

    def __post_init__(self) -> None:
        """Reject incompatible automatic client registration settings."""
        if self.client_registration not in ("auto", "dcr", "cimd"):
            msg = "client_registration must be auto, dcr, or cimd"
            raise ValueError(msg)
        if self.client_registration != "auto" and not self.dynamic_client_registration:
            msg = f"client_registration: {self.client_registration} requires dynamic_client_registration: true"
            raise ValueError(msg)
        if self.client_registration == "cimd" and (
            self.discovery != "auto" or self.token_endpoint_auth_method != _PUBLIC_TOKEN_ENDPOINT_AUTH_METHOD
        ):
            msg = "client_registration: cimd requires discovery: auto and token_endpoint_auth_method: none"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class _DiscoveredOAuthMetadata:
    authorization_url: str
    token_url: str
    registration_url: str | None
    token_endpoint_auth_method: _TokenEndpointAuthMethod
    client_id_metadata_document_supported: bool


@dataclass(frozen=True, slots=True)
class _CachedDiscovery:
    metadata: _DiscoveredOAuthMetadata
    expires_at: float


_DISCOVERY_CACHE: dict[tuple[object, ...], _CachedDiscovery] = {}
_DYNAMIC_CLIENT_REGISTRATION_LOCKS: dict[str, threading.Lock] = {}
_DYNAMIC_CLIENT_REGISTRATION_LOCKS_GUARD = threading.Lock()


class _MetadataCandidateError(OAuthProviderError):
    """One metadata candidate existed but could not be read."""


@asynccontextmanager
async def _cross_loop_lock(lock: threading.Lock) -> AsyncIterator[None]:
    """Acquire one loop-neutral lock without occupying an executor worker while waiting."""
    # A threading.Lock has no cross-loop notification primitive, so bounded polling
    # is the only wait that neither binds to one loop nor consumes an executor worker.
    while not lock.acquire(blocking=False):  # noqa: ASYNC110
        await asyncio.sleep(_CROSS_LOOP_LOCK_RETRY_SECONDS)
    try:
        yield
    finally:
        lock.release()


def _configured_endpoint(value: str | None) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else ""


def _url_origin(parsed: ParseResult) -> str:
    return urlunparse((parsed.scheme, parsed.netloc, "", "", "", ""))


def _protected_resource_metadata_urls(resource: str) -> tuple[str, ...]:
    parsed = urlparse(resource)
    origin = _url_origin(parsed)
    base_url = f"{origin}/.well-known/oauth-protected-resource"
    path = parsed.path if parsed.path and parsed.path != "/" else ""
    urls = [base_url]
    if path:
        urls.append(f"{base_url}{path}")
    return tuple(dict.fromkeys(urls))


def _authorization_server_metadata_urls(authorization_server: str) -> tuple[str, ...]:
    parsed = urlparse(authorization_server)
    origin = _url_origin(parsed)
    path = parsed.path.rstrip("/")
    urls: list[str] = []
    if path:
        urls.append(f"{origin}/.well-known/oauth-authorization-server{path}")
    urls.append(f"{origin}/.well-known/oauth-authorization-server")
    if path:
        urls.append(f"{authorization_server.rstrip('/')}/.well-known/oauth-authorization-server")
    return tuple(dict.fromkeys(urls))


async def _validate_url(url: str, config: OAuthDiscoveryConfig, runtime_paths: RuntimePaths) -> None:
    parsed = urlparse(url)
    allow_insecure = runtime_paths.env_flag(config.allow_insecure_env)
    allow_private = runtime_paths.env_flag(config.allow_private_env)
    if parsed.scheme != "https" and not allow_insecure:
        msg = f"{config.error_label} discovery requires HTTPS URL: {url}"
        raise OAuthProviderError(msg)
    try:
        await asyncio.to_thread(validate_server_fetch_url, url, allow_private_networks=allow_private)
    except ServerFetchUrlError as exc:
        msg = f"{config.error_label} discovery refused unsafe URL"
        raise OAuthProviderError(msg) from exc


def _http_client(config: OAuthDiscoveryConfig, runtime_paths: RuntimePaths) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=_DISCOVERY_TIMEOUT_SECONDS,
        follow_redirects=False,
        transport=ServerFetchAsyncHTTPTransport(
            allow_private_networks=runtime_paths.env_flag(config.allow_private_env),
        ),
    )


async def _fetch_json(
    client: httpx.AsyncClient,
    url: str,
    config: OAuthDiscoveryConfig,
    runtime_paths: RuntimePaths,
    *,
    optional: bool = False,
) -> dict[str, Any] | None:
    await _validate_url(url, config, runtime_paths)
    try:
        response = await client.get(url, headers={"Accept": _JSON_CONTENT_TYPE})
        if optional and response.status_code in {404, 410}:
            return None
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        msg = f"{config.error_label} metadata request failed for {url}"
        raise _MetadataCandidateError(msg) from exc
    if not isinstance(payload, dict):
        msg = f"{config.error_label} metadata at {url} is not a JSON object"
        raise _MetadataCandidateError(msg)
    return payload


def _metadata_string(metadata: dict[str, Any], key: str) -> str | None:
    value = metadata.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else None


async def _authorization_server(
    client: httpx.AsyncClient,
    config: OAuthDiscoveryConfig,
    runtime_paths: RuntimePaths,
) -> str | None:
    if config.authorization_server:
        return config.authorization_server.strip()
    last_error: _MetadataCandidateError | None = None
    found_metadata = False
    for metadata_url in _protected_resource_metadata_urls(config.resource.strip()):
        try:
            metadata = await _fetch_json(client, metadata_url, config, runtime_paths, optional=True)
        except _MetadataCandidateError as exc:
            last_error = exc
            continue
        if metadata is None:
            continue
        found_metadata = True
        authorization_servers = metadata.get("authorization_servers")
        if isinstance(authorization_servers, list):
            for entry in authorization_servers:
                if isinstance(entry, str) and entry.strip():
                    return entry.strip()
    if last_error is not None and not found_metadata:
        raise last_error
    return None


async def _authorization_metadata(
    client: httpx.AsyncClient,
    config: OAuthDiscoveryConfig,
    runtime_paths: RuntimePaths,
) -> dict[str, Any]:
    authorization_server = await _authorization_server(client, config, runtime_paths)
    metadata_base = authorization_server or _url_origin(urlparse(config.resource.strip()))
    last_error: _MetadataCandidateError | None = None
    for metadata_url in _authorization_server_metadata_urls(metadata_base):
        try:
            metadata = await _fetch_json(client, metadata_url, config, runtime_paths, optional=True)
        except _MetadataCandidateError as exc:
            last_error = exc
            continue
        if metadata is not None:
            return metadata
    if last_error is not None:
        raise last_error
    msg = f"{config.error_label} authorization-server metadata was not found for {metadata_base}"
    raise OAuthProviderError(msg)


def _validate_capabilities(config: OAuthDiscoveryConfig, metadata: dict[str, Any]) -> None:
    supported_auth_methods = metadata.get("token_endpoint_auth_methods_supported")
    if isinstance(supported_auth_methods, list) and config.token_endpoint_auth_method not in supported_auth_methods:
        msg = (
            f"{config.error_label} authorization server does not support configured "
            f"token_endpoint_auth_method '{config.token_endpoint_auth_method}'"
        )
        raise OAuthProviderError(msg)
    supported_pkce_methods = metadata.get("code_challenge_methods_supported")
    if (
        config.pkce_code_challenge_method is not None
        and isinstance(supported_pkce_methods, list)
        and config.pkce_code_challenge_method not in supported_pkce_methods
    ):
        msg = f"{config.error_label} authorization server does not support configured PKCE challenge method"
        raise OAuthProviderError(msg)


def _cache_key(config: OAuthDiscoveryConfig, runtime_paths: RuntimePaths) -> tuple[object, ...]:
    return (
        config,
        runtime_paths.env_flag(config.allow_insecure_env),
        runtime_paths.env_flag(config.allow_private_env),
    )


async def _validate_metadata(
    metadata: _DiscoveredOAuthMetadata,
    config: OAuthDiscoveryConfig,
    runtime_paths: RuntimePaths,
) -> None:
    await _validate_url(metadata.authorization_url, config, runtime_paths)
    await _validate_url(metadata.token_url, config, runtime_paths)
    if metadata.registration_url is not None and config.client_registration != "cimd":
        await _validate_url(metadata.registration_url, config, runtime_paths)


async def _discover_metadata(
    config: OAuthDiscoveryConfig,
    runtime_paths: RuntimePaths,
) -> _DiscoveredOAuthMetadata:
    if config.discovery == "auto":
        resource = config.resource.strip()
        parsed_resource = urlparse(resource)
        if not resource or not parsed_resource.scheme or not parsed_resource.netloc:
            msg = f"{config.error_label} auto discovery requires a protected-resource URL"
            raise OAuthProviderError(msg)
        await _validate_url(resource, config, runtime_paths)

    key = _cache_key(config, runtime_paths)
    cached = _DISCOVERY_CACHE.get(key)
    if cached is not None and cached.expires_at > time.time():
        await _validate_metadata(cached.metadata, config, runtime_paths)
        return cached.metadata

    if config.discovery == "manual":
        authorization_url = _configured_endpoint(config.authorization_url)
        token_url = _configured_endpoint(config.token_url)
        if not authorization_url or not token_url:
            msg = f"{config.error_label} manual discovery requires authorization_url and token_url"
            raise OAuthProviderError(msg)
        metadata = _DiscoveredOAuthMetadata(
            authorization_url=authorization_url,
            token_url=token_url,
            registration_url=_configured_endpoint(config.registration_url) or None,
            token_endpoint_auth_method=config.token_endpoint_auth_method,
            client_id_metadata_document_supported=False,
        )
    else:
        async with _http_client(config, runtime_paths) as client:
            discovered = await _authorization_metadata(client, config, runtime_paths)
        _validate_capabilities(config, discovered)
        authorization_url = _configured_endpoint(config.authorization_url) or _metadata_string(
            discovered,
            "authorization_endpoint",
        )
        token_url = _configured_endpoint(config.token_url) or _metadata_string(discovered, "token_endpoint")
        if authorization_url is None or token_url is None:
            msg = f"{config.error_label} authorization-server metadata did not include required endpoints"
            raise OAuthProviderError(msg)
        metadata = _DiscoveredOAuthMetadata(
            authorization_url=authorization_url,
            token_url=token_url,
            registration_url=_configured_endpoint(config.registration_url)
            or _metadata_string(discovered, "registration_endpoint"),
            token_endpoint_auth_method=config.token_endpoint_auth_method,
            client_id_metadata_document_supported=discovered.get("client_id_metadata_document_supported") is True,
        )

    await _validate_metadata(metadata, config, runtime_paths)
    _DISCOVERY_CACHE[key] = _CachedDiscovery(
        metadata=metadata,
        expires_at=time.time() + _DISCOVERY_CACHE_TTL_SECONDS,
    )
    return metadata


def _registration_payload(provider: OAuthProvider, runtime_paths: RuntimePaths) -> dict[str, Any]:
    payload: dict[str, Any] = {
        # Authorization servers show this name on consent screens as the client asking for access.
        "client_name": "MindRoom",
        "redirect_uris": [provider.default_redirect_uri(runtime_paths)],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": provider.token_endpoint_auth_method,
    }
    if provider.scopes:
        payload["scope"] = " ".join(provider.scopes)
    return payload


def _public_client_metadata_base_url(runtime_paths: RuntimePaths) -> str | None:
    """A client metadata document must be served via HTTPS on a public DNS name."""
    public_url = configured_public_url(runtime_paths)
    if public_url is None:
        return None
    try:
        hostname = urlparse(public_url).hostname
    except ValueError:
        return None
    return public_url if is_valid_hosted_oauth_callback_for_request(public_url, hostname) else None


def _client_id_metadata_document_url(provider: OAuthProvider, runtime_paths: RuntimePaths) -> str | None:
    public_url = _public_client_metadata_base_url(runtime_paths)
    return f"{public_url}{_CLIENT_METADATA_PATH.format(provider_id=provider.id)}" if public_url else None


def _client_id_metadata_document(provider: OAuthProvider, runtime_paths: RuntimePaths, url: str) -> dict[str, Any]:
    return {"client_id": url, **_registration_payload(provider, runtime_paths)}


def client_id_metadata_document(provider: OAuthProvider, runtime_paths: RuntimePaths) -> dict[str, Any] | None:
    """Return the provider's client ID metadata document while its stored client is identified by that document."""
    url = _client_id_metadata_document_url(provider, runtime_paths)
    resolution = provider.client_config_resolution(runtime_paths)
    if url is None or resolution is None or resolution.config.client_id != url:
        return None
    return _client_id_metadata_document(provider, runtime_paths, url)


def _usable_client_id_metadata_document_url(
    provider: OAuthProvider,
    config: OAuthDiscoveryConfig,
    metadata: _DiscoveredOAuthMetadata,
    runtime_paths: RuntimePaths,
) -> str | None:
    """Return the document URL when the configured mode and server capabilities allow it."""
    if (
        not config.dynamic_client_registration
        or config.client_registration == "dcr"
        or not metadata.client_id_metadata_document_supported
        or (config.client_registration == "auto" and metadata.registration_url is not None)
        or provider.token_endpoint_auth_method != _PUBLIC_TOKEN_ENDPOINT_AUTH_METHOD
    ):
        return None
    return _client_id_metadata_document_url(provider, runtime_paths)


def _stored_registration(
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    registration: dict[str, Any],
    token_url: str,
) -> dict[str, Any]:
    client_id = registration.get("client_id")
    if not isinstance(client_id, str) or not client_id.strip():
        msg = f"{provider.display_name} OAuth dynamic client registration did not return client_id"
        raise OAuthProviderError(msg)
    client_secret = registration.get("client_secret")
    if provider.token_endpoint_auth_method != _PUBLIC_TOKEN_ENDPOINT_AUTH_METHOD and (
        not isinstance(client_secret, str) or not client_secret.strip()
    ):
        msg = f"{provider.display_name} OAuth dynamic client registration did not return client_secret"
        raise OAuthProviderError(msg)
    redirect_uri = provider.default_redirect_uri(runtime_paths)
    registered_redirect_uris = registration.get("redirect_uris")
    if not isinstance(registered_redirect_uris, list) or redirect_uri not in registered_redirect_uris:
        msg = f"{provider.display_name} OAuth dynamic client registration did not confirm redirect_uri"
        raise OAuthProviderError(msg)
    stored: dict[str, Any] = {
        "client_id": client_id.strip(),
        "redirect_uri": redirect_uri,
        OAUTH_DYNAMIC_CLIENT_REGISTERED_REDIRECT_URI_KEY: redirect_uri,
        OAUTH_DYNAMIC_CLIENT_REGISTERED_TOKEN_URL_KEY: token_url,
        "_source": OAUTH_DYNAMIC_CLIENT_REGISTRATION_SOURCE,
        "_oauth_provider": provider.id,
        RUNTIME_BOOTSTRAPPED_CLIENT_CONFIG_KEY: True,
    }
    if isinstance(client_secret, str) and client_secret.strip():
        stored["client_secret"] = client_secret.strip()
    for key in (
        "client_id_issued_at",
        "client_secret_expires_at",
        "registration_client_uri",
        "registration_access_token",
        "token_endpoint_auth_method",
    ):
        value = registration.get(key)
        if isinstance(value, str | int | float) and not isinstance(value, bool):
            stored[key] = value
    return stored


def _registration_needed(
    provider: OAuthProvider,
    resolution: OAuthClientConfigResolution | None,
    config: OAuthDiscoveryConfig,
    metadata: _DiscoveredOAuthMetadata,
    document_url: str | None,
) -> bool:
    """Decide whether automatic setup must run, including replacing a client from another mode or endpoint."""
    if resolution is None:
        return (
            config.client_registration != "auto"
            or document_url is not None
            or (config.dynamic_client_registration and metadata.registration_url is not None)
        )
    if not resolution.dynamically_registered:
        return False
    if resolution.registered_token_url != metadata.token_url:
        return True
    if config.client_registration == "cimd":
        return document_url is None or resolution.config.client_id != document_url
    if config.client_registration != "dcr":
        return False
    # Recover the old document URL from the stored callback, even if the public URL has since moved.
    callback = resolution.registered_redirect_uri
    document_path = _CLIENT_METADATA_PATH.format(provider_id=provider.id)
    return metadata.registration_url is None or (
        callback is not None
        and callback.endswith(provider.redirect_path)
        and resolution.config.client_id == callback.removesuffix(provider.redirect_path) + document_path
    )


async def _post_registration(
    provider: OAuthProvider,
    config: OAuthDiscoveryConfig,
    registration_url: str,
    runtime_paths: RuntimePaths,
    *,
    callback_moved: bool,
) -> dict[str, Any]:
    """Register a client; distinguish an explicit refusal from a failed request."""
    await _validate_url(registration_url, config, runtime_paths)
    registration_status = None
    try:
        async with _http_client(config, runtime_paths) as client:
            response = await client.post(
                registration_url,
                json=_registration_payload(provider, runtime_paths),
                headers={"Accept": _JSON_CONTENT_TYPE, "Content-Type": _JSON_CONTENT_TYPE},
            )
            registration_status = response.status_code
            response.raise_for_status()
            registration = response.json()
    except Exception as exc:
        if registration_status is None or not 400 <= registration_status < 500 or registration_status in {408, 429}:
            msg = f"{config.error_label} dynamic client registration failed"
            raise OAuthProviderError(msg) from exc
        # RFC 7591 answers 400 to client metadata the server refuses, such as a callback it does not accept.
        if not callback_moved or registration_status != 400:
            raise OAuthClientRegistrationRefusedError from exc
        redirect_uri = provider.default_redirect_uri(runtime_paths)
        logger.warning("oauth_dynamic_client_callback_refused", provider_id=provider.id, redirect_uri=redirect_uri)
        msg = (
            f"The {provider.display_name} authorization server refused to register MindRoom's new callback "
            f"{redirect_uri}. Existing connections keep working; to connect, set MINDROOM_PUBLIC_URL to an address "
            f"it accepts or save an OAuth client for {provider.display_name}."
        )
        raise OAuthCallbackRefusedError(msg) from exc
    if not isinstance(registration, dict):
        msg = f"{config.error_label} dynamic client registration response is not a JSON object"
        raise OAuthProviderError(msg)
    return registration


async def _register_client(
    provider: OAuthProvider,
    config: OAuthDiscoveryConfig,
    metadata: _DiscoveredOAuthMetadata,
    runtime_paths: RuntimePaths,
    *,
    for_moved_callback: bool = False,
    for_refresh: bool = False,
) -> None:
    """Register a client when none is stored or the stored one belongs to another mode or token endpoint.

    With CIMD, the document URL is the client ID. `for_moved_callback` also replaces a dynamic registration for another
    callback. The server refusing that one keeps the stored client, whose tokens still refresh, and raises
    `OAuthCallbackRefusedError` naming the callback.
    """
    with _DYNAMIC_CLIENT_REGISTRATION_LOCKS_GUARD:
        lock = _DYNAMIC_CLIENT_REGISTRATION_LOCKS.setdefault(provider.id, threading.Lock())
    async with _cross_loop_lock(lock):
        resolution = await asyncio.to_thread(provider.client_config_resolution, runtime_paths)
        bind_legacy = (
            resolution is not None
            and resolution.dynamically_registered
            and resolution.registered_token_url is None
            and (
                for_refresh
                or (
                    config.client_registration != "cimd"
                    and not (config.client_registration == "dcr" and metadata.registration_url is None)
                )
            )
        )
        callback_moved = (
            for_moved_callback
            and resolution is not None
            and provider.dynamic_client_callback_moved(resolution, runtime_paths)
        )
        document_url = _usable_client_id_metadata_document_url(provider, config, metadata, runtime_paths)
        # Refresh can bind the existing client to its endpoint, but must not replace the client that owns the grant.
        needs_setup = not for_refresh and (
            callback_moved or _registration_needed(provider, resolution, config, metadata, document_url)
        )
        if not bind_legacy and not needs_setup:
            return
        if not bind_legacy and config.client_registration == "cimd" and document_url is None:
            reason = (
                "the server does not advertise client_id_metadata_document_supported"
                if not metadata.client_id_metadata_document_supported
                else "set MINDROOM_PUBLIC_URL to a public HTTPS URL and use a public OAuth client"
            )
            msg = f"{config.error_label} requires CIMD (a client ID metadata document): {reason}."
            raise OAuthClientSetupUnavailableError.for_unsupported_method(msg)
        if not provider.client_config_services:
            msg = f"{config.error_label} dynamic client registration requires a provider-specific client config service"
            raise OAuthProviderError(msg)
        credentials_manager = await asyncio.to_thread(get_runtime_credentials_manager, runtime_paths)
        if credentials_manager.current_worker_key is not None:
            msg = f"{config.error_label} dynamic client registration must run in the primary runtime"
            raise OAuthProviderError(msg)
        if bind_legacy and resolution is not None:
            # LEGACY_COMPAT: Dynamic client registrations without a recorded token endpoint.
            # Legacy format: a dynamically registered client config without `OAUTH_DYNAMIC_CLIENT_REGISTERED_TOKEN_URL_KEY`.
            # Last legacy release: v2026.9.361, for records written since v2026.8.37 (earlier records lack the
            # runtime-bootstrap flag and already resolve as operator-configured clients); the replacement, v2026.9.362,
            # records the token endpoint with every registration.
            # Handling: bind the registration once to the token endpoint resolved at first use after upgrade, keeping
            # its client ID and the tokens issued to it; later endpoint changes re-register.
            # Coverage: tests/test_mcp_oauth.py::test_mcp_oauth_binds_legacy_dynamic_registration_to_current_token_endpoint
            stored = await asyncio.to_thread(credentials_manager.load_credentials, resolution.service)
            await run_blocking_until_complete(
                credentials_manager.save_credentials,
                resolution.service,
                {**(stored or {}), OAUTH_DYNAMIC_CLIENT_REGISTERED_TOKEN_URL_KEY: metadata.token_url},
            )
            return
        if document_url is not None:
            registration = _client_id_metadata_document(provider, runtime_paths, document_url)
        elif config.client_registration == "dcr" and metadata.registration_url is None:
            msg = f"{config.error_label} requires dynamic client registration (DCR), but no registration endpoint is available"
            raise OAuthClientSetupUnavailableError.for_unsupported_method(msg)
        elif not config.dynamic_client_registration or metadata.registration_url is None:
            msg = f"{config.error_label} dynamic client registration belongs to a different token endpoint or callback"
            raise OAuthProviderError(msg)
        else:
            registration = await _post_registration(
                provider,
                config,
                metadata.registration_url,
                runtime_paths,
                callback_moved=callback_moved,
            )
        await run_blocking_until_complete(
            credentials_manager.save_credentials,
            provider.client_config_services[0],
            _stored_registration(provider, runtime_paths, registration, metadata.token_url),
        )
        if resolution is not None:
            logger.warning(
                "oauth_dynamic_client_reregistered",
                provider_id=provider.id,
                previous_token_endpoint_origin=token_endpoint_origin(resolution.registered_token_url),
                current_token_endpoint_origin=token_endpoint_origin(metadata.token_url),
                previous_redirect_uri=resolution.config.redirect_uri,
                current_redirect_uri=provider.default_redirect_uri(runtime_paths),
            )


def oauth_runtime_bootstrapper(config: OAuthDiscoveryConfig) -> OAuthRuntimeBootstrapper:
    """Build a provider bootstrapper using OAuth discovery and optional client registration."""

    def can_attempt_client_setup(runtime_paths: RuntimePaths, _on_loopback: bool) -> bool:
        if not config.dynamic_client_registration:
            return False
        if config.client_registration == "cimd":
            return (
                config.discovery == "auto"
                and config.token_endpoint_auth_method == _PUBLIC_TOKEN_ENDPOINT_AUTH_METHOD
                and _public_client_metadata_base_url(runtime_paths) is not None
            )
        # Automatic discovery may find a registration endpoint (or, in auto mode, support for CIMD).
        return config.discovery == "auto" or bool(_configured_endpoint(config.registration_url))

    async def bootstrap(
        provider: OAuthProvider,
        runtime_paths: RuntimePaths,
        *,
        for_refresh: bool = False,
    ) -> OAuthRuntimeEndpoints:
        if config.token_endpoint_auth_method != provider.token_endpoint_auth_method:
            msg = f"{config.error_label} token endpoint auth method must match the OAuth provider"
            raise OAuthProviderError(msg)
        if config.pkce_code_challenge_method != provider.pkce_code_challenge_method:
            msg = f"{config.error_label} PKCE method must match the OAuth provider"
            raise OAuthProviderError(msg)
        metadata = await _discover_metadata(config, runtime_paths)
        await _register_client(provider, config, metadata, runtime_paths, for_refresh=for_refresh)
        return OAuthRuntimeEndpoints(
            authorization_url=metadata.authorization_url,
            token_url=metadata.token_url,
            token_endpoint_auth_method=metadata.token_endpoint_auth_method,
            token_fetch_allow_private_networks=runtime_paths.env_flag(config.allow_private_env),
            register_moved_callback=partial(
                _register_client,
                provider,
                config,
                metadata,
                runtime_paths,
                for_moved_callback=True,
            ),
        )

    return OAuthRuntimeBootstrapper(
        bootstrap,
        can_attempt_client_setup,
        resolve_for_refresh=partial(bootstrap, for_refresh=True),
    )
