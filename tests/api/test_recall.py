"""Behavior of the direct-only Find anything embedding API."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import httpx
import httpx2
import pytest
import pytest_asyncio
from structlog.testing import capture_logs

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.api import config_lifecycle, main, recall
from mindroom.api.app_state import app_state
from mindroom.api.client_sessions import client_session_store
from mindroom.api.recall import RecallLimiter
from mindroom.config.main import Config
from mindroom.constants import ROUTER_AGENT_NAME, resolve_runtime_paths
from mindroom.entity_resolution import current_entity_id, persist_offline_entity_accounts
from tests.api.conftest import publish_api_config
from tests.api.test_dictation import _seed_memberships
from tests.runtime_fakes import bind_test_embedded_runtime

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from starlette.types import Message, Receive, Scope, Send

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]

_CHAT = "https://chat.example.org"
_PREFIX = "/api/recall/v1"
_ADMIN = "@admin:localhost"
_ALLOWED = "@allowed:localhost"
_ALIAS = "@alias:localhost"
_BOT = "@bridgebot:localhost"
_GUEST = "@guest:localhost"
_ROOM = "!room:localhost"
_TEXT = "Synthetic kite history"


def _config(
    *,
    enabled: bool = True,
    host: str = "https://embed.example/v1",
    dimensions: int | None = None,
    provider: str = "openai",
    denied: bool = False,
) -> Config:
    embedder = {
        "provider": provider,
        "tags": ["approved"],
        "config": {"model": "fixture"},
    }
    if provider == "openai":
        embedder["config"] = {"model": "fixture", "host": host, "dimensions": dimensions}
    return Config.model_validate(
        {
            "administrators": [_ADMIN],
            "agents": {"assistant": {"display_name": "Assistant", "access": {"users": [_ALLOWED, _BOT]}}},
            "authorization": {"aliases": {_ALLOWED: [_ALIAS]}},
            "bot_accounts": [_BOT],
            "router": {"access": {"current_room_members": True}},
            "recall": {"enabled": enabled},
            "memory": {"backend": "none", "embedder": embedder},
            "ai_policy": {"default": "any", "purposes": {"embedding": []}} if denied else None,
        },
    )


@dataclass
class _Api:
    client: httpx.AsyncClient
    requests: list[httpx2.Request] = field(default_factory=list)
    upstream: Callable[[httpx2.Request], Awaitable[httpx2.Response]] | None = None

    def headers(self, user: str = _ADMIN, *, origin: str = _CHAT) -> dict[str, str]:
        session = client_session_store(main.app).create(user)
        return {"Authorization": f"Bearer {session.token}", "Origin": origin}

    async def status(self, *, headers: dict[str, str] | None = None, room_id: str | None = None) -> httpx.Response:
        return await self.client.get(
            f"{_PREFIX}/status",
            headers=self.headers() if headers is None else headers,
            params={"room_id": room_id} if room_id is not None else None,
        )

    async def embed(
        self,
        signature: str,
        *,
        purpose: str = "query",
        texts: list[str] | None = None,
        user: str = _ADMIN,
    ) -> httpx.Response:
        return await self.client.post(
            f"{_PREFIX}/embed",
            headers=self.headers(user),
            json={"purpose": purpose, "texts": [_TEXT] if texts is None else texts, "expectedSignature": signature},
        )


@pytest_asyncio.fixture
async def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Api]:
    """Use genuine sessions and router admission; replace only the provider and Matrix membership readers."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_COMPUTER_ALLOWED_ORIGINS": f'["{_CHAT}"]', "MATRIX_HOMESERVER": "http://localhost:8008"},
    )
    config = _config()
    main.initialize_api_app(main.app, paths)
    persist_offline_entity_accounts(config, paths)
    publish_api_config(main.app, config)
    state = app_state(main.app)
    router = current_entity_id(ROUTER_AGENT_NAME, paths).full_id
    memberships = AgentReplyMembershipIndex()
    _seed_memberships(memberships, config, [(None, _ROOM, {_GUEST})])
    bind_test_embedded_runtime(main.app, agent_reply_memberships=memberships)
    roster = AsyncMock(return_value={_GUEST: None, router: None})
    no_history = AsyncMock(side_effect=AssertionError("Recall cannot read history"))
    monkeypatch.setattr(state, "room_members", roster)
    monkeypatch.setattr(state, "room_history", no_history)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app),
        base_url="https://mindroom.example",
    ) as client:
        harness = _Api(client)

        async def upstream(_transport: httpx2.AsyncHTTPTransport, request: httpx2.Request) -> httpx2.Response:
            harness.requests.append(request)
            if harness.upstream is not None:
                return await harness.upstream(request)
            inputs = json.loads(request.content)["input"]
            count = 1 if isinstance(inputs, str) else len(inputs)
            return httpx2.Response(
                200,
                json={"data": [{"index": i, "embedding": [i + 1.0, -0.5]} for i in reversed(range(count))]},
            )

        monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", upstream)
        yield harness
    no_history.assert_not_called()


async def test_auth_admission_and_inert_status(api: _Api, monkeypatch: pytest.MonkeyPatch) -> None:
    """Status requires a live session and the same instance or room eligibility as composer editing."""
    response = await api.status(headers=api.headers(_ALLOWED))
    assert response.status_code == 200
    signature = response.json()["signature"]
    assert response.json() == {
        "enabled": True,
        "provider": "openai",
        "model": "fixture",
        "tags": ["approved"],
        "dimensions": None,
        "signature": signature,
        "maxTextsPerRequest": 16,
        "maxCharsPerText": 2000,
        "maxRequestBytes": 131072,
        "maxResponseBytes": 262144,
    }
    assert response.headers["cache-control"] == "no-store"
    assert (await api.status(headers=api.headers(_GUEST), room_id=_ROOM)).status_code == 200
    assert (await api.status(headers=api.headers(_GUEST))).status_code == 403
    assert (await api.status(headers=api.headers(_BOT))).status_code == 403
    assert (await api.status(headers={})).status_code == 401
    headers = api.headers()
    store = client_session_store(main.app)
    session = store.lookup(headers["Authorization"].split()[1])
    assert session is not None
    monkeypatch.setattr(store, "clock", lambda: session.expires_at)
    assert (await api.status(headers=headers)).status_code == 401
    assert not api.requests


async def test_status_and_embed_follow_live_enablement_policy_and_destination(api: _Api) -> None:
    """No inference follows a disabled status, denied policy, unsupported provider or changed destination."""
    signature = (await api.status()).json()["signature"]
    assert (await api.embed("a" * 64)).status_code == 409
    publish_api_config(main.app, _config(host="https://different.example/v1"))
    assert (await api.embed(signature)).status_code == 409
    publish_api_config(main.app, _config(denied=True))
    assert (await api.status()).json() == {"enabled": False}
    assert (await api.embed(signature)).status_code == 403
    publish_api_config(main.app, _config(enabled=False))
    assert (await api.status()).json() == {"enabled": False}
    assert (await api.embed(signature)).status_code == 404
    publish_api_config(main.app, _config(provider="ollama"))
    assert (await api.status()).status_code == 503
    assert (await api.embed(signature)).status_code == 503
    assert not api.requests


@pytest.mark.parametrize(("purpose", "texts"), [("query", ["𐐷" * 2000]), ("document", ["one", "two"])])
async def test_wire_response(api: _Api, purpose: str, texts: list[str]) -> None:
    """Return the actual width and exact ordered little-endian float32 bytes for both purposes."""
    signature = (await api.status()).json()["signature"]
    response = await api.embed(signature, purpose=purpose, texts=texts)
    assert response.status_code == 200
    expected = [base64.b64encode(struct.pack("<ff", i + 1.0, -0.5)).decode() for i in range(len(texts))]
    assert response.json() == {"signature": signature, "dimensions": 2, "vectors": expected}
    assert len(api.requests) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": "arbitrary"},
        {"url": "https://unrelated.example"},
        {"purpose": "query", "texts": ["one", "two"]},
        {"purpose": "summarize"},
        {"texts": ["a" * 2001]},
        {"texts": [" \n "]},
        {"texts": [42]},
        {"texts": "synthetic"},
        {"purpose": "document", "texts": ["x"] * 17},
    ],
)
async def test_invalid_body_is_not_echoed_or_dispatched(api: _Api, overrides: dict[str, object]) -> None:
    """Wrong types, shapes or client-selected provider settings fail with a short generic error."""
    signature = (await api.status()).json()["signature"]
    payload = {"purpose": "query", "texts": [_TEXT], "expectedSignature": signature, **overrides}
    with capture_logs() as logs:
        response = await api.client.post(f"{_PREFIX}/embed", json=payload, headers=api.headers())
    assert response.status_code == 400
    assert _TEXT not in response.text
    assert _TEXT not in str(logs)
    assert not api.requests


async def test_submitted_text_does_not_outlive_its_request() -> None:
    """Parsing the same text twice yields two strings, not one from Pydantic's process-wide cache."""
    raw = json.dumps({"purpose": "query", "texts": [_TEXT], "expectedSignature": "signature"})
    first, second = (recall._EmbedRequest.model_validate_json(raw).texts[0] for _ in range(2))
    assert first == second == _TEXT
    assert first is not second


async def test_body_is_bounded_before_parsing_and_config_is_rechecked_after_stream(api: _Api) -> None:
    """Do not wait for the rest of an oversized upload or send text under a config changed during upload."""
    signature = (await api.status()).json()["signature"]
    headers = {**api.headers(), "Content-Type": "application/json"}

    async def oversized() -> AsyncIterator[bytes]:
        yield b" " * 131072
        yield b" "
        pytest.fail("Read past the request byte cap")

    response = await api.client.post(f"{_PREFIX}/embed", headers=headers, content=oversized())
    assert response.status_code == 413

    async def config_changes() -> AsyncIterator[bytes]:
        yield b"{"
        state = config_lifecycle.require_api_state(main.app)
        state.snapshot = config_lifecycle.ApiSnapshot(
            state.snapshot.generation + 1,
            state.snapshot.runtime_paths,
            runtime_config=_config(denied=True),
        )
        yield json.dumps({"purpose": "query", "texts": [_TEXT], "expectedSignature": signature}).encode()[1:]

    response = await api.client.post(f"{_PREFIX}/embed", headers=headers, content=config_changes())
    assert response.status_code == 403
    assert not api.requests


@pytest.mark.parametrize("vectors", [[[0, -0.0]], [[1e-100, 0]], [[1e100, 1]], [["1", 1]], [[1], [1, 2]], [[]]])
async def test_invalid_vectors_make_meaning_unavailable(api: _Api, vectors: list[list[object]]) -> None:
    """Reject invalid numeric output and mixed widths before returning any of the batch."""

    async def upstream(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)]})

    api.upstream = upstream
    signature = (await api.status()).json()["signature"]
    response = await api.embed(signature, purpose="document", texts=[_TEXT] * len(vectors))
    assert response.status_code == 503
    assert "vectors" not in response.json()


async def test_known_response_size_is_checked_before_dispatch(api: _Api) -> None:
    """A known width that makes the wire response too large is rejected without model work."""
    publish_api_config(main.app, _config(dimensions=4096))
    status = await api.status()
    assert status.json()["dimensions"] == 4096
    response = await api.embed(status.json()["signature"], purpose="document", texts=[_TEXT] * 16)
    assert response.status_code == 413
    assert not api.requests


async def test_cors_only_for_allowlisted_origins_including_retry_after(api: _Api) -> None:
    """The browser may read backoff instructions; a disallowed origin cannot dispatch even with a bearer."""
    for origin, status in ((_CHAT, 200), ("https://outside.example", 400)):
        preflight = await api.client.options(
            f"{_PREFIX}/embed",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        assert preflight.status_code == status
        assert preflight.headers.get("access-control-allow-origin") == (origin if status == 200 else None)
    assert (await api.status(headers=api.headers(origin="https://outside.example"))).status_code == 403
    signature = (await api.status()).json()["signature"]

    async def upstream(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(429, headers={"Retry-After": "3"}, json={"error": _TEXT})

    api.upstream = upstream
    response = await api.embed(signature)
    assert response.status_code == 429
    assert response.headers["retry-after"] == "3"
    assert response.headers["access-control-allow-origin"] == _CHAT
    assert "Retry-After" in response.headers["access-control-expose-headers"]
    assert _TEXT not in response.text


async def test_unadmitted_requests_are_refused_before_reading_the_body(api: _Api) -> None:
    """Anonymous, forbidden and disallowed-origin requests do not even start consuming the upload."""

    async def unread() -> AsyncIterator[bytes]:
        pytest.fail("Read the body without admission")
        yield b""

    for headers, status in (
        ({}, 401),
        (api.headers(_GUEST), 403),
        (api.headers(_BOT), 403),
        (api.headers(origin="https://outside.example"), 403),
    ):
        response = await api.client.post(
            f"{_PREFIX}/embed",
            headers={**headers, "Content-Type": "application/json"},
            content=unread(),
        )
        assert response.status_code == status
        assert response.headers["cache-control"] == "no-store"
    assert not api.requests


async def test_revocation_during_upload_prevents_dispatch(api: _Api) -> None:
    """A request cannot use a session which ended while its text was streaming in."""
    headers = {**api.headers(), "Content-Type": "application/json"}
    signature = (await api.status(headers=headers)).json()["signature"]

    async def revoked() -> AsyncIterator[bytes]:
        yield b"{"
        client_session_store(main.app).revoke(headers["Authorization"].split()[1])
        yield json.dumps({"purpose": "query", "texts": [_TEXT], "expectedSignature": signature}).encode()[1:]

    response = await api.client.post(f"{_PREFIX}/embed", headers=headers, content=revoked())
    assert response.status_code == 401
    assert not api.requests


@pytest.mark.parametrize(("width", "dimensions", "status"), [(50000, None, 413), (3, 4, 503)])
async def test_actual_response_width_is_bounded(api: _Api, width: int, dimensions: int | None, status: int) -> None:
    """A probe with unknown width still has a byte cap, and a provider cannot ignore a declared width."""
    publish_api_config(main.app, _config(dimensions=dimensions))

    async def upstream(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"data": [{"index": 0, "embedding": [1.0] * width}]})

    api.upstream = upstream
    signature = (await api.status()).json()["signature"]
    assert (await api.embed(signature)).status_code == status
    assert len(api.requests) == 1


async def test_document_concurrency_preserves_query_slot_and_cancellation_releases(api: _Api) -> None:
    """Documents cannot occupy every slot or occupy two slots for the same user."""
    users = [f"@viewer{i}:localhost" for i in range(8)]
    config = _config()
    config.administrators.extend(users)
    publish_api_config(main.app, config)
    signature = (await api.status()).json()["signature"]
    arrival = asyncio.Queue[None]()
    release_queries = asyncio.Event()

    async def upstream(request: httpx2.Request) -> httpx2.Response:
        arrival.put_nowait(None)
        if json.loads(request.content)["input"] == _TEXT:
            await release_queries.wait()
            return httpx2.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})
        await asyncio.Future[None]()
        raise AssertionError

    api.upstream = upstream
    async with asyncio.TaskGroup() as tasks, asyncio.timeout(5):
        docs = [
            tasks.create_task(api.embed(signature, user=user, purpose="document", texts=["doc"])) for user in users[:6]
        ]
        for _ in docs:
            await arrival.get()
        assert (await api.embed(signature, user=users[0], purpose="document")).status_code == 429
        docs.append(tasks.create_task(api.embed(signature, user=users[6], purpose="document", texts=["doc"])))
        await arrival.get()
        assert (await api.embed(signature, user=users[7], purpose="document")).status_code == 429
        query = tasks.create_task(api.embed(signature, user=users[0]))
        await arrival.get()
        assert (await api.embed(signature, user=users[7])).status_code == 429
        release_queries.set()
        assert (await query).status_code == 200
        for doc in docs:
            doc.cancel()
    assert (await api.embed(signature, user=users[0], purpose="document")).status_code == 200


async def test_http_disconnect_releases_both_query_slots(api: _Api) -> None:
    """Superseded requests abandon the connection, not the ASGI handler task."""
    headers = api.headers()
    signature = (await api.status(headers=headers)).json()["signature"]
    disconnected = asyncio.Event()
    started = asyncio.Queue[None]()
    cancelled = 0

    async def stall(_request: httpx2.Request) -> httpx2.Response:
        nonlocal cancelled
        started.put_nowait(None)
        try:
            await asyncio.Future[None]()
        finally:
            cancelled += 1
        raise AssertionError

    async def disconnectable_app(scope: Scope, receive: Receive, send: Send) -> None:
        body_read = False

        async def receive_then_disconnect() -> Message:
            nonlocal body_read
            if body_read:
                await disconnected.wait()
                return {"type": "http.disconnect"}
            message = await receive()
            body_read = message["type"] == "http.request" and not message.get("more_body", False)
            return message

        await main.app(scope, receive_then_disconnect, send)

    api.upstream = stall
    transport = httpx.ASGITransport(app=disconnectable_app)
    payload = {"purpose": "query", "texts": [_TEXT], "expectedSignature": signature}
    async with (
        httpx.AsyncClient(transport=transport, base_url="https://mindroom.example", headers=headers) as client,
        asyncio.TaskGroup() as tasks,
        asyncio.timeout(5),
    ):
        abandoned = [tasks.create_task(client.post(f"{_PREFIX}/embed", json=payload)) for _ in range(2)]
        for _ in abandoned:
            await started.get()
        assert (await api.client.post(f"{_PREFIX}/embed", json=payload, headers=headers)).status_code == 429
        disconnected.set()
        _, pending = await asyncio.wait(abandoned, timeout=2)
        assert not pending, "ASGI disconnect did not stop stalled provider calls"
        assert cancelled == 2
    api.upstream = None
    assert (await api.client.post(f"{_PREFIX}/embed", json=payload, headers=headers)).status_code == 200


async def test_timeout_releases_inference_slot(api: _Api, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stalled provider gets cancelled and does not hold the user's document slot."""
    signature = (await api.status()).json()["signature"]
    cancelled = False

    async def stall(_request: httpx2.Request) -> httpx2.Response:
        nonlocal cancelled
        try:
            await asyncio.Future[None]()
        finally:
            cancelled = True
        raise AssertionError

    with monkeypatch.context() as patch, capture_logs() as logs:
        patch.setattr(recall, "_EMBED_TIMEOUT_SECONDS", 0.05)
        api.upstream = stall
        assert (await api.embed(signature, purpose="document")).status_code == 503
    warnings = [entry for entry in logs if entry["event"] == "recall_embedding_failed"]
    assert warnings == [
        {"event": "recall_embedding_failed", "error_kind": "timeout", "text_count": 1, "log_level": "warning"},
    ]
    assert _TEXT not in str(logs)
    assert cancelled
    api.upstream = None
    assert (await api.embed(signature, purpose="document")).status_code == 200


async def test_document_rate_counts_texts_separately_and_recovers(api: _Api, monkeypatch: pytest.MonkeyPatch) -> None:
    """One person shares a document-text budget across their Matrix accounts, separately from queries."""
    now = 100.0
    monkeypatch.setattr(app_state(main.app), "recall_limiter", RecallLimiter(clock=lambda: now))
    signature = (await api.status()).json()["signature"]
    for index in range(37):
        user = _ALIAS if index % 2 else _ALLOWED
        assert (await api.embed(signature, user=user, purpose="document", texts=[_TEXT] * 16)).status_code == 200
    assert (await api.embed(signature, user=_ALLOWED, purpose="document", texts=[_TEXT] * 8)).status_code == 200
    response = await api.embed(signature, user=_ALIAS, purpose="document")
    assert response.status_code == 429
    assert response.headers["retry-after"] == "60"
    assert (await api.embed(signature, user=_ALIAS)).status_code == 200
    assert len(api.requests) == 39
    now += 60
    assert (await api.embed(signature, user=_ALLOWED, purpose="document")).status_code == 200
