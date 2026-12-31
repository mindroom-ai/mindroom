"""LiveKit focus discovery and SFU credential exchange for MatrixRTC calls.

The MatrixRTC Authorization Service (``lk-jwt-service``) verifies a Matrix
OpenID token and mints a LiveKit JWT scoped to the call's SFU room. The
service URL is advertised on the Matrix server name's
``.well-known/matrix/client`` under ``org.matrix.msc4143.rtc_foci``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from mindroom.logging_config import get_logger
from mindroom.outbound_http.server_fetch import ServerFetchAsyncHTTPTransport

__all__ = ["OpenIDToken", "SfuGrant", "discover_livekit_service_url", "request_sfu_grant"]

logger = get_logger(__name__)

_RTC_FOCI_WELL_KNOWN_KEY = "org.matrix.msc4143.rtc_foci"
_LIVEKIT_SCHEMES = frozenset({"ws", "wss"})
#: How long a discovered service URL is reused. Every call join needs it first, and reading
#: the well-known costs a new HTTPS connection, about half a second to a distant server.
_SERVICE_URL_MAX_AGE_S = 600.0
#: The service URL last discovered and when, by server name and transport settings.
_discovered_service_urls: dict[tuple[str, bool, bool], tuple[str, float]] = {}


@dataclass(frozen=True)
class OpenIDToken:
    """A Matrix OpenID token as returned by the CS API."""

    access_token: str
    expires_in: int
    matrix_server_name: str
    token_type: str


@dataclass(frozen=True)
class SfuGrant:
    """Connection credentials for one LiveKit SFU room."""

    url: str
    jwt: str


def _validate_sfu_url(url: str) -> str:
    """Validate the shape of an operator-trusted LiveKit endpoint."""
    normalized_url = url.strip()
    try:
        parsed = httpx.URL(normalized_url)
    except httpx.InvalidURL as error:
        msg = "MatrixRTC authorization service returned an invalid SFU URL"
        raise ValueError(msg) from error
    if parsed.scheme not in _LIVEKIT_SCHEMES or parsed.host is None or parsed.userinfo or parsed.fragment:
        msg = "MatrixRTC authorization service returned an invalid SFU URL"
        raise ValueError(msg)
    return normalized_url


async def discover_livekit_service_url(
    server_name: str,
    *,
    ssl_verify: bool = True,
    allow_private_networks: bool = False,
    max_age_s: float = _SERVICE_URL_MAX_AGE_S,
) -> str | None:
    """Return the LiveKit service URL from a Matrix server name's client well-known, read at most ``max_age_s`` ago."""
    key = (server_name, ssl_verify, allow_private_networks)
    discovered = _discovered_service_urls.get(key)
    if discovered is not None and time.monotonic() - discovered[1] < max_age_s:
        return discovered[0]
    url = await _read_livekit_service_url(
        server_name,
        ssl_verify=ssl_verify,
        allow_private_networks=allow_private_networks,
    )
    if url is None:
        _discovered_service_urls.pop(key, None)
    else:
        _discovered_service_urls[key] = (url, time.monotonic())
    return url


async def _read_livekit_service_url(
    server_name: str,
    *,
    ssl_verify: bool,
    allow_private_networks: bool,
) -> str | None:
    """Read the LiveKit service URL from a Matrix server name's client well-known."""
    well_known_url = f"https://{server_name}/.well-known/matrix/client"
    transport = ServerFetchAsyncHTTPTransport(
        allow_private_networks=allow_private_networks,
        verify=ssl_verify,
    )
    async with httpx.AsyncClient(transport=transport, timeout=10.0, follow_redirects=True) as client:
        response = await client.get(well_known_url)
        response.raise_for_status()
        payload = response.json()
    if not isinstance(payload, dict):
        logger.warning("rtc_well_known_not_a_dict", url=well_known_url, payload_type=type(payload).__name__)
        return None
    foci = payload.get(_RTC_FOCI_WELL_KNOWN_KEY)
    if not isinstance(foci, list):
        return None
    for focus in foci:
        if isinstance(focus, dict) and focus.get("type") == "livekit":
            url = focus.get("livekit_service_url")
            if isinstance(url, str) and url:
                return url
    return None


async def request_sfu_grant(
    livekit_service_url: str,
    *,
    room_id: str,
    device_id: str,
    openid_token: OpenIDToken,
    ssl_verify: bool = True,
    allow_private_networks: bool = False,
) -> SfuGrant:
    """Exchange a Matrix OpenID token for LiveKit SFU credentials.

    Uses the ``/sfu/get`` endpoint of the MatrixRTC Authorization Service.
    The service derives the SFU room from the Matrix room ID and the LiveKit
    participant identity from the verified Matrix user ID plus ``device_id``.
    """
    endpoint = f"{livekit_service_url.rstrip('/')}/sfu/get"
    request_body = {
        "room": room_id,
        "openid_token": {
            "access_token": openid_token.access_token,
            "token_type": openid_token.token_type,
            "matrix_server_name": openid_token.matrix_server_name,
            "expires_in": openid_token.expires_in,
        },
        "device_id": device_id,
    }
    transport = ServerFetchAsyncHTTPTransport(
        allow_private_networks=allow_private_networks,
        verify=ssl_verify,
    )
    async with httpx.AsyncClient(transport=transport, timeout=30.0) as client:
        response = await client.post(endpoint, json=request_body)
        response.raise_for_status()
        payload = response.json()
    if not isinstance(payload, dict):
        msg = f"MatrixRTC authorization service returned a non-object grant: {type(payload).__name__}"
        # ValueError (not TypeError) is the invalid-grant contract callers catch.
        raise ValueError(msg)  # noqa: TRY004
    url = payload.get("url")
    jwt = payload.get("jwt")
    if not isinstance(url, str) or not url or not isinstance(jwt, str) or not jwt:
        msg = f"MatrixRTC authorization service returned an invalid grant: {sorted(payload)}"
        raise ValueError(msg)
    return SfuGrant(
        url=_validate_sfu_url(url),
        jwt=jwt,
    )
