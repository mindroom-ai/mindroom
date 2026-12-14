"""Trusted-upstream JWKS rotation, refresh isolation, and HTTP behavior."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from base64 import urlsafe_b64encode
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric.padding import PKCS1v15
from cryptography.hazmat.primitives.hashes import SHA256
from fastapi import HTTPException
from structlog.testing import capture_logs

from mindroom.api import auth
from tests.api.conftest import trusted_upstream_jwks, trusted_upstream_jwt, trusted_upstream_jwt_key

if TYPE_CHECKING:
    from collections.abc import Iterator


class _JwksServer:
    def __init__(self) -> None:
        self.jwks: dict[str, Any] | bytes = {"keys": []}
        self.status = 200
        self.fetches = 0
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path.partition("?")[0] == "/moved":
                    self.send_response(302)
                    self.send_header("Location", "/jwks")
                    self.end_headers()
                    return
                server.fetches += 1
                body = server.jwks if isinstance(server.jwks, bytes) else json.dumps(server.jwks).encode()
                self.send_response(server.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                """Keep the request log out of the test output."""

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}"


@pytest.fixture
def jwks_server() -> Iterator[_JwksServer]:
    """Serve a mutable JWKS at `/jwks` and a redirect to it at `/moved`."""
    server = _JwksServer()
    thread = threading.Thread(target=server.httpd.serve_forever, daemon=True)
    thread.start()
    yield server
    server.httpd.shutdown()
    server.httpd.server_close()


@dataclass
class _Clock:
    now: float = 100.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """Advance the JWKS cache clock without affecting event-loop timeouts."""
    clock = _Clock()
    monkeypatch.setattr(auth, "time", SimpleNamespace(monotonic=clock.monotonic, time=time.time))
    return clock


def _client(jwks_url: str) -> auth._TrustedUpstreamJwksCache:
    client = auth._build_trusted_upstream_jwt_client(auth._TrustedUpstreamAuthSettings(enabled=True, jwks_url=jwks_url))
    assert client is not None
    return client


async def _verify(client: auth._TrustedUpstreamJwksCache, token: str) -> dict[str, Any]:
    request = SimpleNamespace(headers={"X-Trusted-Jwt": token})
    return await auth._verified_trusted_upstream_jwt_claims(
        request,
        client,
        header="X-Trusted-Jwt",
        audience="mindroom-dashboard",
        issuer="https://issuer.example",
        required_claims=("exp", "iat"),
        invalid_detail="Invalid trusted upstream JWT",
        algorithms=("RS256",),
    )


async def _reject(client: auth._TrustedUpstreamJwksCache, token: str) -> None:
    with pytest.raises(HTTPException) as error:
        await _verify(client, token)
    assert error.value.status_code == 401


def test_jwks_with_an_array_key_use_still_verifies_valid_keys(jwks_server: _JwksServer) -> None:
    """Ignore a malformed key use without rejecting the other signing keys."""
    key = trusted_upstream_jwt_key()
    jwks = trusted_upstream_jwks(key)
    jwks["keys"].append({**jwks["keys"][0], "kid": "malformed-key", "use": ["sig"]})
    jwks_server.jwks = jwks
    client = _client(f"{jwks_server.base_url}/jwks")

    assert asyncio.run(_verify(client, trusted_upstream_jwt(key)))["sub"] == "user_123"


def test_a_rotated_key_verifies_at_the_cooldown_boundary(jwks_server: _JwksServer, clock: _Clock) -> None:
    """Refresh a still-fresh JWKS once cooldown elapses, keeping the first key per ID."""
    old_key, new_key = trusted_upstream_jwt_key(), trusted_upstream_jwt_key()
    jwks_server.jwks = trusted_upstream_jwks(old_key, kid="old")
    client = _client(f"{jwks_server.base_url}/jwks")
    assert asyncio.run(_verify(client, trusted_upstream_jwt(old_key, kid="old")))["sub"] == "user_123"

    rotated = trusted_upstream_jwks(new_key, kid="new")
    rotated["keys"] += trusted_upstream_jwks(old_key, kid="new")["keys"]
    jwks_server.jwks = rotated
    token = trusted_upstream_jwt(new_key, kid="new")
    asyncio.run(_reject(client, token))
    assert jwks_server.fetches == 1

    clock.now += auth._TRUSTED_UPSTREAM_JWKS_REFRESH_COOLDOWN_SECONDS
    assert asyncio.run(_verify(client, token))["sub"] == "user_123"
    assert jwks_server.fetches == 2


@pytest.mark.asyncio
async def test_concurrent_and_sequential_key_misses_share_a_cooldown(jwks_server: _JwksServer, clock: _Clock) -> None:
    """Different unknown key IDs share one fetch even with a cold cache."""
    key = trusted_upstream_jwt_key()
    jwks_server.jwks = trusted_upstream_jwks(key)
    client = _client(f"{jwks_server.base_url}/jwks")
    unknown = [trusted_upstream_jwt(key, kid=f"unknown-{index}") for index in range(4)]

    for fetches in (1, 2):
        await asyncio.gather(*(_reject(client, token) for token in unknown))
        for token in unknown:
            await _reject(client, token)
        assert jwks_server.fetches == fetches
        clock.now += auth._TRUSTED_UPSTREAM_JWKS_REFRESH_COOLDOWN_SECONDS


@pytest.mark.parametrize(
    ("algorithm", "headers"),
    [(None, {}), ("RS256", {}), ("RS256", {"kid": ""}), ("HS256", {"kid": "test-key"})],
    ids=["non-compact", "missing-kid", "empty-kid", "unexpected-algorithm"],
)
def test_invalid_jwt_headers_do_not_fetch_jwks(
    jwks_server: _JwksServer,
    algorithm: str | None,
    headers: dict[str, str],
) -> None:
    """Reject invalid compact tokens, missing IDs, and disallowed algorithms before fetching."""
    if algorithm is None:
        assertion = "not-a-jwt"
    else:
        signing_key = trusted_upstream_jwt_key() if algorithm == "RS256" else "x" * 32
        assertion = jwt.encode({}, signing_key, algorithm=algorithm, headers=headers)
    asyncio.run(_reject(_client(f"{jwks_server.base_url}/jwks"), assertion))
    assert jwks_server.fetches == 0


def test_jwt_with_padded_base64url_segments_verifies(jwks_server: _JwksServer) -> None:
    """Match the installed PyJWT's handling of padded JWTs."""
    key = trusted_upstream_jwt_key()
    jwks_server.jwks = trusted_upstream_jwks(key)
    header, payload, _signature = trusted_upstream_jwt(key).split(".")
    signing_input = ".".join(segment + "=" * (-len(segment) % 4) for segment in (header, payload)).encode()
    signature = key.sign(signing_input, PKCS1v15(), SHA256())
    token = b".".join((signing_input, urlsafe_b64encode(signature))).decode()
    assert "=" in token

    client = _client(f"{jwks_server.base_url}/jwks")
    try:
        jwt.decode(
            token,
            key.public_key(),
            algorithms=["RS256"],
            audience="mindroom-dashboard",
            issuer="https://issuer.example",
        )
    except jwt.PyJWTError:
        asyncio.run(_reject(client, token))
    else:
        assert asyncio.run(_verify(client, token))["sub"] == "user_123"


@pytest.mark.asyncio
async def test_cancelled_miss_keeps_one_fetch_without_blocking_other_work(
    monkeypatch: pytest.MonkeyPatch,
    clock: _Clock,
) -> None:
    """Fresh hits and unrelated executor work finish before the shared refresh is released."""
    key = trusted_upstream_jwt_key()
    jwks = trusted_upstream_jwks(key)
    cached, unknown = trusted_upstream_jwt(key), trusted_upstream_jwt(key, kid="unknown")
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
    started, release = asyncio.Event(), threading.Event()
    fetches = 0

    def fetch(_client: jwt.PyJWKClient) -> dict[str, Any]:
        nonlocal fetches
        fetches += 1
        if fetches > 1:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(timeout=10)
        return jwks

    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", fetch)
    client = _client("https://issuer.example/jwks")
    await _verify(client, cached)
    clock.now += auth._TRUSTED_UPSTREAM_JWKS_REFRESH_COOLDOWN_SECONDS

    first = asyncio.create_task(_verify(client, unknown))
    waiters: list[asyncio.Task[None]] = []
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        waiters = [asyncio.create_task(_reject(client, unknown)) for _ in range(4)]
        assert (await asyncio.wait_for(_verify(client, cached), timeout=5))["sub"] == "user_123"
        assert await asyncio.wait_for(asyncio.to_thread(lambda: "available"), timeout=5) == "available"
        assert all(not waiter.done() for waiter in waiters)
        assert fetches == 2
    finally:
        release.set()
        await asyncio.gather(first, *waiters, return_exceptions=True)
    await asyncio.gather(*waiters)
    assert fetches == 2


@pytest.mark.parametrize("enc_only", [False, True], ids=["empty", "encryption-only"])
@pytest.mark.asyncio
async def test_jwks_without_signing_keys_revokes_cached_key(
    jwks_server: _JwksServer,
    clock: _Clock,
    enc_only: bool,
) -> None:
    """A valid replacement JWKS withdraws its last signing key before the old TTL expires."""
    key = trusted_upstream_jwt_key()
    cached, unknown = trusted_upstream_jwt(key), trusted_upstream_jwt(key, kid="unknown")
    jwks = trusted_upstream_jwks(key)
    jwks_server.jwks = jwks
    client = _client(f"{jwks_server.base_url}/jwks")
    assert (await _verify(client, cached))["sub"] == "user_123"

    if enc_only:
        jwks["keys"][0]["alg"] = "RSA-OAEP"
        jwks["keys"][0]["use"] = "enc"
    else:
        jwks["keys"] = []
    clock.now += auth._TRUSTED_UPSTREAM_JWKS_REFRESH_COOLDOWN_SECONDS
    await _reject(client, unknown)
    await _reject(client, cached)
    assert jwks_server.fetches == 2


@pytest.mark.parametrize(
    ("status", "response"),
    [
        pytest.param(503, b"", id="unavailable"),
        pytest.param(200, b"<html>Service unavailable</html>", id="html"),
        pytest.param(200, {"error": "unavailable"}, id="non-jwks-json"),
        pytest.param(200, {"keys": [{"kty": "RSA", "kid": "corrupt"}]}, id="corrupt-jwk"),
    ],
)
@pytest.mark.asyncio
async def test_jwks_outage_preserves_fresh_keys_and_throttles_retries(
    jwks_server: _JwksServer,
    clock: _Clock,
    status: int,
    response: dict[str, Any] | bytes,
) -> None:
    """A failed refresh leaves cached keys usable until TTL expiry, without resetting the TTL."""
    key = trusted_upstream_jwt_key()
    cached, unknown = trusted_upstream_jwt(key), trusted_upstream_jwt(key, kid="unknown")
    jwks_server.jwks = trusted_upstream_jwks(key)
    client = _client(f"{jwks_server.base_url}/jwks")
    await _verify(client, cached)

    ttl = auth._TRUSTED_UPSTREAM_JWKS_CACHE_SECONDS
    cooldown = auth._TRUSTED_UPSTREAM_JWKS_REFRESH_COOLDOWN_SECONDS
    clock.now += ttl - 1
    jwks_server.status = status
    jwks_server.jwks = response
    await _reject(client, unknown)
    assert (await _verify(client, cached))["sub"] == "user_123"
    assert jwks_server.fetches == 2

    clock.now += 1
    await _reject(client, cached)
    await _reject(client, unknown)
    assert jwks_server.fetches == 2

    clock.now += cooldown - 1
    await _reject(client, cached)
    await _reject(client, cached)
    assert jwks_server.fetches == 3

    jwks_server.status = 200
    jwks_server.jwks = trusted_upstream_jwks(key)
    clock.now += cooldown
    assert (await _verify(client, cached))["sub"] == "user_123"
    assert jwks_server.fetches == 4


def test_a_redirecting_jwks_url_is_refused_and_named_in_the_log(jwks_server: _JwksServer) -> None:
    """A JWKS URL that redirects fails closed; the log names the setting, asks for the direct URL, and hides the URL."""
    key = trusted_upstream_jwt_key()
    jwks_server.jwks = trusted_upstream_jwks(key)
    moved = f"{jwks_server.base_url}/moved?token=sentinel-jwks-secret"

    with capture_logs() as logs, pytest.raises(HTTPException) as error:
        asyncio.run(_verify(_client(moved), trusted_upstream_jwt(key)))

    assert error.value.status_code == 401
    assert jwks_server.fetches == 0
    fetch_failures = [entry for entry in logs if entry["event"] == "Trusted upstream JWKS fetch failed"]
    assert fetch_failures == [
        {
            "event": "Trusted upstream JWKS fetch failed",
            "setting": "MINDROOM_TRUSTED_UPSTREAM_JWKS_URL",
            "reason": "redirect refused; configure the direct JWKS URL",
            "log_level": "warning",
        },
    ]
    assert "sentinel-jwks-secret" not in repr(logs)
