"""The Matrix homeserver's device authorization and token endpoints."""

from __future__ import annotations

import asyncio
import secrets
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Annotated
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, PositiveInt, StringConstraints

from mindroom.constants import runtime_matrix_homeserver, runtime_matrix_public_homeserver
from mindroom.origins import is_loopback_host, normalized_origin
from mindroom.tls_trust import verifying_ssl_context

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

__all__ = [
    "MatrixAccountChallenge",
    "MatrixAccountError",
    "MatrixAccountUnavailableError",
    "MatrixGrant",
    "MatrixRefreshRefusedError",
    "discover",
    "http_client",
    "poll",
    "refresh",
    "revoke",
    "start_device",
    "whoami_matches",
]

# Homeservers allowlist this exact redirect; the device flow never opens it.
_DEVICE_REDIRECT = "http://127.0.0.1/mindroom-device-login"
_DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
_NO_DEVICE = "The homeserver does not offer Matrix device login and revocation."
_EXPIRED = "The Matrix login code expired. Start again in Connections."
_NETWORK_ERRORS = (httpx.HTTPError, httpx.InvalidURL, ValueError, RecursionError)
_NonEmpty = Annotated[str, StringConstraints(min_length=1)]


class MatrixAccountError(RuntimeError):
    """A safe-to-display Matrix login failure; never contains upstream response text."""


class MatrixAccountUnavailableError(MatrixAccountError):
    """The configured homeserver does not currently allow this device login."""


class MatrixRefreshRefusedError(MatrixAccountError):
    """The server definitively refused this saved grant."""


@dataclass(frozen=True, slots=True)
class MatrixAccountChallenge:
    """Only the public part of a device login challenge."""

    verification_uri: str
    verification_uri_complete: str | None = field(repr=False)
    user_code: str = field(repr=False)
    expires_at: datetime


def _https_origin(url: object, *, internal_origin: str | None = None) -> str:
    """Require agreement between the HTTP client and browser about the URL's authority."""
    if isinstance(url, str) and not any(ord(char) <= 32 or char in "\\#" for char in url):
        origin = normalized_origin(url)
        if origin is not None:
            parsed = httpx.URL(url)
            if (
                "%" not in parsed.netloc.decode("ascii")
                and normalized_origin(str(parsed)) == origin
                and (parsed.scheme == "https" or is_loopback_host(parsed.host) or origin == internal_origin)
            ):
                return origin
    msg = "The Matrix homeserver advertised an unsafe login URL."
    raise MatrixAccountUnavailableError(msg)


def _endpoint(value: str, origin: str, *, internal_origin: str | None = None) -> str:
    if _https_origin(value, internal_origin=internal_origin) != origin:
        msg = "The Matrix homeserver advertised a login URL outside its issuer's origin."
        raise MatrixAccountUnavailableError(msg)
    return value


def _public_origin(paths: RuntimePaths) -> str | None:
    public_url = runtime_matrix_public_homeserver(paths)
    return _https_origin(public_url) if public_url else None


def _homeserver_origin(homeserver: str, public_origin: str | None) -> str:
    return _https_origin(homeserver, internal_origin=normalized_origin(homeserver) if public_origin else None)


def http_client(paths: RuntimePaths) -> httpx.AsyncClient:
    """Verify TLS and never forward login requests across redirects."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(10.0),
        follow_redirects=False,
        verify=verifying_ssl_context(paths.process_env, shared=False),
        trust_env=False,
    )


class _Metadata(BaseModel):
    issuer: _NonEmpty
    registration_endpoint: _NonEmpty
    device_authorization_endpoint: _NonEmpty
    token_endpoint: _NonEmpty
    revocation_endpoint: _NonEmpty
    grant_types_supported: list[str] | None = None
    token_endpoint_auth_methods_supported: list[str] | None = None


async def discover(client: httpx.AsyncClient, paths: RuntimePaths) -> _Metadata:
    """Read and validate metadata from the configured server before routing any credentials."""
    homeserver = runtime_matrix_homeserver(paths).rstrip("/")
    public_origin = _public_origin(paths)
    home_origin = _homeserver_origin(homeserver, public_origin)
    try:
        response = await client.get(f"{homeserver}/_matrix/client/v1/auth_metadata")
        response.raise_for_status()
        metadata = _Metadata.model_validate(response.json())
        origin = _https_origin(metadata.issuer)
        endpoints = {
            "registration_endpoint": metadata.registration_endpoint,
            "device_authorization_endpoint": metadata.device_authorization_endpoint,
            "token_endpoint": metadata.token_endpoint,
            "revocation_endpoint": metadata.revocation_endpoint,
        }
        internal = urlsplit(homeserver) if origin == public_origin else None
        for name, endpoint in endpoints.items():
            _endpoint(endpoint, origin)
            if internal is not None:
                routed = urlsplit(endpoint)._replace(scheme=internal.scheme, netloc=internal.netloc).geturl()
                endpoints[name] = _endpoint(routed, home_origin, internal_origin=home_origin)
    except _NETWORK_ERRORS:
        raise MatrixAccountUnavailableError(_NO_DEVICE) from None
    if (metadata.grant_types_supported is not None and _DEVICE_GRANT not in metadata.grant_types_supported) or (
        metadata.token_endpoint_auth_methods_supported is not None
        and "none" not in metadata.token_endpoint_auth_methods_supported
    ):
        raise MatrixAccountUnavailableError(_NO_DEVICE)
    return metadata.model_copy(update=endpoints)


class _DeviceCode(BaseModel):
    device_code: _NonEmpty = Field(repr=False)
    user_code: _NonEmpty = Field(repr=False)
    verification_uri: _NonEmpty
    verification_uri_complete: _NonEmpty | None = Field(default=None, repr=False)
    expires_in: PositiveInt = Field(strict=True)
    interval: PositiveInt = Field(default=5, strict=True)


@dataclass(frozen=True, slots=True)
class _PendingDevice:
    device: _DeviceCode
    challenge: MatrixAccountChallenge
    deadline: float
    device_id: str
    client_id: str
    metadata: _Metadata


async def start_device(client: httpx.AsyncClient, metadata: _Metadata) -> _PendingDevice:
    """Register a native public client and request a code for a new device."""
    response = await client.post(
        metadata.registration_endpoint,
        json={
            "client_name": "MindRoom",
            "redirect_uris": [_DEVICE_REDIRECT],
            "application_type": "native",
            "token_endpoint_auth_method": "none",
            "response_types": ["code"],
            "grant_types": ["authorization_code", "refresh_token", _DEVICE_GRANT],
        },
    )
    if response.status_code == 403:
        msg = "The homeserver refused MindRoom's registration (HTTP 403). Its administrator must allow it."
        raise MatrixAccountUnavailableError(msg)
    response.raise_for_status()
    registration = response.json()
    client_id = registration.get("client_id") if isinstance(registration, dict) else None
    if not isinstance(client_id, str) or not client_id:
        msg = "The homeserver did not register MindRoom for Matrix login."
        raise MatrixAccountError(msg)
    device_id = secrets.token_hex(16)
    response = await client.post(
        metadata.device_authorization_endpoint,
        data={"client_id": client_id, "scope": f"urn:matrix:client:api:* urn:matrix:client:device:{device_id}"},
    )
    response.raise_for_status()
    device = _DeviceCode.model_validate_json(response.content)
    origin = _https_origin(metadata.issuer)
    uri = _endpoint(device.verification_uri, origin)
    complete = _endpoint(device.verification_uri_complete, origin) if device.verification_uri_complete else None
    # Bound local polling, even if the remote code would live longer.
    ttl = min(device.expires_in, 1800)
    challenge = MatrixAccountChallenge(uri, complete, device.user_code, datetime.now(UTC) + timedelta(seconds=ttl))
    return _PendingDevice(device, challenge, time.monotonic() + ttl, device_id, client_id, metadata)


class _TokenReply(BaseModel):
    access_token: _NonEmpty = Field(repr=False)
    # Refresh must preserve the current refresh token if the server does not return a replacement (RFC 6749).
    refresh_token: _NonEmpty | None = Field(default=None, repr=False)
    expires_in: PositiveInt | None = Field(default=None, strict=True)

    @property
    def expires_at(self) -> float | None:
        return None if self.expires_in is None else time.time() + self.expires_in


class MatrixGrant(BaseModel):
    """One issued grant, bound to its account, device, homeserver and OAuth endpoints."""

    homeserver: _NonEmpty
    user_id: _NonEmpty
    device_id: _NonEmpty
    client_id: _NonEmpty
    issuer: _NonEmpty
    token_endpoint: _NonEmpty
    revocation_endpoint: _NonEmpty
    access_token: _NonEmpty = Field(repr=False)
    refresh_token: _NonEmpty | None = Field(repr=False)
    expires_at: float | None
    rejected: bool = False

    def validate_endpoints(self, paths: RuntimePaths) -> None:
        """Fail closed if stored destinations no longer match the configured route."""
        if self.homeserver != runtime_matrix_homeserver(paths).rstrip("/"):
            msg = "The configured Matrix homeserver has changed."
            raise MatrixAccountUnavailableError(msg)
        public_origin = _public_origin(paths)
        home_origin = _homeserver_origin(self.homeserver, public_origin)
        issuer_origin = _https_origin(self.issuer)
        internal_origin = home_origin if issuer_origin == public_origin else None
        expected_origin = internal_origin or issuer_origin
        _endpoint(self.token_endpoint, expected_origin, internal_origin=internal_origin)
        _endpoint(self.revocation_endpoint, expected_origin, internal_origin=internal_origin)


async def poll(  # noqa: C901 - keep RFC 8628 timing and provider outcomes together
    client: httpx.AsyncClient,
    pending: _PendingDevice,
    cancelled: asyncio.Event,
    homeserver: str,
    user_id: str,
) -> MatrixGrant | None:
    """Poll respecting the server's interval, expiry and RFC 8628 slow_down response."""
    interval = pending.device.interval
    while (remaining := pending.deadline - time.monotonic()) > 0:
        try:
            async with asyncio.timeout(min(remaining, interval)):
                await cancelled.wait()
                return None
        except TimeoutError:
            if time.monotonic() >= pending.deadline:
                break
        try:
            response = await client.post(
                pending.metadata.token_endpoint,
                data={
                    "grant_type": _DEVICE_GRANT,
                    "client_id": pending.client_id,
                    "device_code": pending.device.device_code,
                },
            )
        except httpx.TransportError:
            response = None
        if response is None or response.is_server_error:
            interval *= 2
            continue
        if response.is_success:
            reply = _TokenReply.model_validate_json(response.content)
            return MatrixGrant(
                homeserver=homeserver,
                user_id=user_id,
                device_id=pending.device_id,
                client_id=pending.client_id,
                issuer=pending.metadata.issuer,
                token_endpoint=pending.metadata.token_endpoint,
                revocation_endpoint=pending.metadata.revocation_endpoint,
                access_token=reply.access_token,
                refresh_token=reply.refresh_token,
                expires_at=reply.expires_at,
            )
        payload = response.json()
        match payload.get("error") if isinstance(payload, dict) else None:
            case "authorization_pending":
                continue
            case "slow_down":
                interval += 5
            case "access_denied":
                msg = "Matrix sign-in was denied."
                raise MatrixAccountError(msg)
            case "expired_token":
                break
            case _:
                msg = "The homeserver did not complete Matrix sign-in."
                raise MatrixAccountError(msg)
    raise MatrixAccountError(_EXPIRED)


async def whoami_matches(client: httpx.AsyncClient, grant: MatrixGrant) -> bool:
    """Confirm both the exact authenticated user and the newly requested device."""
    response = await client.get(
        f"{grant.homeserver}/_matrix/client/v3/account/whoami",
        headers={"Authorization": f"Bearer {grant.access_token}"},
    )
    response.raise_for_status()
    fields = response.json()
    return (
        isinstance(fields, dict)
        and fields.get("user_id") == grant.user_id
        and fields.get("device_id") == grant.device_id
    )


async def refresh(client: httpx.AsyncClient, grant: MatrixGrant) -> MatrixGrant:
    """Exchange one refresh token; the caller owns the exclusive and durable rotation."""
    assert grant.refresh_token is not None
    response = await client.post(
        grant.token_endpoint,
        data={"grant_type": "refresh_token", "client_id": grant.client_id, "refresh_token": grant.refresh_token},
    )
    if response.status_code == 401:
        raise MatrixRefreshRefusedError
    if 400 <= response.status_code < 500 and response.status_code not in {408, 429}:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("error") in (
            "invalid_grant",
            "invalid_client",
            "unauthorized_client",
        ):
            raise MatrixRefreshRefusedError
    response.raise_for_status()
    reply = _TokenReply.model_validate_json(response.content)
    return grant.model_copy(
        update={
            "access_token": reply.access_token,
            "refresh_token": reply.refresh_token or grant.refresh_token,
            "expires_at": reply.expires_at,
        },
    )


async def revoke(client: httpx.AsyncClient, grant: MatrixGrant, paths: RuntimePaths) -> bool:
    """Revoke both tokens (Tuwunel revokes their device when it sees either)."""
    try:
        grant.validate_endpoints(paths)
        tokens = [("access_token", grant.access_token)]
        if grant.refresh_token is not None:
            tokens.insert(0, ("refresh_token", grant.refresh_token))
        responses = [
            await client.post(
                grant.revocation_endpoint,
                data={"client_id": grant.client_id, "token_type_hint": hint, "token": token},
            )
            for hint, token in tokens
        ]
    except (*_NETWORK_ERRORS, MatrixAccountError):
        return False
    return all(response.is_success for response in responses)
