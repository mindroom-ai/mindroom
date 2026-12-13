"""Tests for bounded, serial discovery publication from ready Matrix agents."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import httpx
import pytest
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

import scripts.local_mindroom_provisioning_service as provisioning
from mindroom import requester_identity
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.desktop import share_publication as shares
from mindroom.matrix.state import matrix_state_for_runtime
from tests.test_local_mindroom_provisioning_service import (
    _CONNECTIONS_URL,
    _SHARE_AUDIENCE,
    _SHARES_URL,
    BOB_OPENID_HEADERS,
    _pair_local_client,
    _patch_openid_auth,
    _service_config,
    _set_connection_namespace,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.state import MatrixState

_OWNER = "@owner:mindroom.chat"
_GUEST = "@guest:mindroom.chat"
_NAMESPACE = "ab12cd34"
_AGENT = f"@mindroom_lark_{_NAMESPACE}:mindroom.chat"


def _paths(tmp_path: Path, **overrides: str) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={
            "MATRIX_HOMESERVER": "https://mindroom.chat",
            "MINDROOM_OWNER_USER_ID": _OWNER,
            "MINDROOM_NAMESPACE": _NAMESPACE,
            "MINDROOM_LOCAL_CLIENT_ID": "example-id",
            "MINDROOM_LOCAL_CLIENT_SECRET": "example-secret",
            **overrides,
        },
    )


def _config(paths: RuntimePaths, *, guests: list[str], desktop_pairing: str = "self_service") -> Config:
    return validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "fake"}},
            "defaults": {"desktop_pairing": desktop_pairing, "tools": []},
            "agents": {"lark": {"display_name": "Lark", "desktop_pairing_users": guests}},
        },
        paths,
    )


@pytest.mark.parametrize("clear_failure", [404, 405, 503])
@pytest.mark.asyncio
async def test_publisher_reconciles_applied_config_and_ready_agent_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clear_failure: int,
) -> None:
    """Readiness wakes publication, renewal mints fresh proof, and a failed clear is retried."""
    paths = _paths(tmp_path)
    applied = _config(paths, guests=[_OWNER, _GUEST])
    bot = SimpleNamespace(
        running=True,
        first_sync_complete=False,
        client=SimpleNamespace(user_id=_AGENT, access_token="example-matrix-token"),  # noqa: S106 - invented fixture token
    )
    changed = asyncio.Event()
    bodies: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    tokens_minted = 0
    clear_results = iter((clear_failure, 204))
    real_client = httpx.AsyncClient

    def request(req: httpx.Request) -> httpx.Response:
        nonlocal tokens_minted
        assert req.url.host == "mindroom.chat"
        if req.method == "POST":
            assert req.url.path == f"/_matrix/client/v3/user/{_AGENT}/openid/request_token"
            assert req.headers["Authorization"] == "Bearer example-matrix-token"
            assert "X-Local-MindRoom-Client-Secret" not in req.headers
            assert json.loads(req.content) == {"io.mindroom.audience": _SHARE_AUDIENCE}
            tokens_minted += 1
            return httpx.Response(
                200,
                json={
                    "access_token": f"proof-{tokens_minted}",
                    "token_type": "Bearer",
                    "matrix_server_name": "mindroom.chat",
                    "expires_in": 60,
                },
            )
        assert req.method == "PUT"
        assert req.url.path == _SHARES_URL
        assert "Authorization" not in req.headers
        assert req.headers["X-Local-MindRoom-Client-Id"] == "example-id"
        assert req.headers["X-Local-MindRoom-Client-Secret"] == "example-secret"
        assert b"example-matrix-token" not in req.content
        body = json.loads(req.content)
        bodies.put_nowait(body)
        return httpx.Response(204 if body["shares"] else next(clear_results, 204))

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(request), **kw))
    monkeypatch.setattr(shares, "_REFRESH_SECONDS", 0.02)
    task = asyncio.create_task(
        shares.run_desktop_pairing_share_publication(
            paths,
            applied_config=lambda: applied,
            running_bots=lambda: {"lark": cast("AgentBot", bot)},
            changed=changed,
        ),
    )
    try:
        # With no ready agent the recurring reconcile has no HTTP work to do.
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(bodies.get(), timeout=0.05)
        assert tokens_minted == 0
        bot.first_sync_complete = True
        changed.set()
        first = await asyncio.wait_for(bodies.get(), timeout=2)
        assert first == {"shares": [{"user_id": _AGENT, "openid_token": "proof-1", "recipients": [_GUEST]}]}
        # Without a notification another reconcile still renews the lease using fresh proof.
        second = await asyncio.wait_for(bodies.get(), timeout=2)
        assert second == {"shares": [{"user_id": _AGENT, "openid_token": "proof-2", "recipients": [_GUEST]}]}
        applied = _config(paths, guests=[_GUEST], desktop_pairing="disabled")
        changed.set()
        # A failed clear stays pending until the service accepts an empty snapshot.
        for _ in range(2):
            assert await asyncio.wait_for(bodies.get(), timeout=2) == {"shares": []}
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(bodies.get(), timeout=0.05)
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.parametrize(
    "overrides",
    [
        {"MATRIX_HOMESERVER": "https://example.org"},
        {
            "MATRIX_HOMESERVER": "https://matrix.internal.test",
            "MATRIX_SERVER_NAME": "mindroom.chat",
            "MINDROOM_PROVISIONING_URL": "https://mindroom.chat",
        },
        {"MINDROOM_LOCAL_CLIENT_ID": "", "MINDROOM_LOCAL_CLIENT_SECRET": ""},
    ],
)
@pytest.mark.asyncio
async def test_publisher_ignores_unlinked_and_custom_installs(tmp_path: Path, overrides: dict[str, str]) -> None:
    """Unlinked or non-public installs do not start publication."""

    def unexpected_snapshot() -> Config:
        pytest.fail("unlinked/custom publication must stop before reading the projection")

    await shares.run_desktop_pairing_share_publication(
        _paths(tmp_path, **overrides),
        applied_config=unexpected_snapshot,
        running_bots=dict,
        changed=asyncio.Event(),
    )


@pytest.mark.asyncio
async def test_publisher_drops_superseded_proof_before_sending(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A removal applied during OpenID minting cannot publish the old recipient snapshot."""
    paths = _paths(tmp_path)
    applied = _config(paths, guests=[_GUEST])
    bot = SimpleNamespace(
        running=True,
        first_sync_complete=True,
        client=SimpleNamespace(user_id=_AGENT, access_token="example-matrix-token"),  # noqa: S106 - fixture
    )
    changed, minting, mint_done, reevaluated = (asyncio.Event() for _ in range(4))
    requests: list[str] = []
    real_client = httpx.AsyncClient

    async def matrix(request: httpx.Request) -> httpx.Response:
        requests.append(request.method)
        minting.set()
        await mint_done.wait()
        return httpx.Response(
            200,
            json={
                "access_token": "example-proof",
                "token_type": "Bearer",
                "matrix_server_name": "mindroom.chat",
                "expires_in": 60,
            },
        )

    def current_config() -> Config:
        if mint_done.is_set():
            reevaluated.set()
        return applied

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(matrix), **kw))
    task = asyncio.create_task(
        shares.run_desktop_pairing_share_publication(
            paths,
            applied_config=current_config,
            running_bots=lambda: {"lark": cast("AgentBot", bot)},
            changed=changed,
        ),
    )
    try:
        async with asyncio.timeout(2):
            await minting.wait()
            applied = _config(paths, guests=[])
            changed.set()
            mint_done.set()
            await reevaluated.wait()
        assert requests == ["POST"]
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _fail_next_matrix_state_read(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_once(_runtime_paths: RuntimePaths, *, current_domain: str | None = None) -> MatrixState:
        del current_domain
        monkeypatch.setattr(requester_identity, "matrix_state_for_runtime", matrix_state_for_runtime)
        message = "Transient Matrix state read failure"
        raise OSError(message)

    monkeypatch.setattr(requester_identity, "matrix_state_for_runtime", fail_once)


@pytest.mark.parametrize("case", ["ambiguous_plain_name", "restart", "lost_response", "transient_state_read"])
@pytest.mark.asyncio
async def test_publisher_projects_and_withdraws_plain_shares_at_the_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """A valid plain agent publishes independently and its lease can be cleared after a runtime restart."""
    _patch_openid_auth(monkeypatch)
    state_path = tmp_path / "provisioning.sqlite3"
    app = provisioning.create_app(_service_config(state_path))
    with TestClient(app) as service:
        link = _pair_local_client(service)
    _set_connection_namespace(state_path, link["client_id"], "")
    paths = _paths(
        tmp_path,
        MINDROOM_NAMESPACE="",
        MINDROOM_OWNER_USER_ID="@alice:mindroom.chat",
        MINDROOM_LOCAL_CLIENT_ID=link["client_id"],
        MINDROOM_LOCAL_CLIENT_SECRET=link["client_secret"],
    )
    config = _config(paths, guests=["@bob:mindroom.chat"])
    ambiguous = {"web_research", "web_deadbeef"} if case == "ambiguous_plain_name" else set()
    for name in ambiguous:
        config.agents[name] = config.agents["lark"].model_copy()
    bots = {
        name: cast(
            "AgentBot",
            SimpleNamespace(
                running=True,
                first_sync_complete=True,
                client=SimpleNamespace(user_id=f"@mindroom_{name}:mindroom.chat", access_token="matrix-fixture"),  # noqa: S106
            ),
        )
        for name in config.agents
    }
    results: asyncio.Queue[int] = asyncio.Queue()
    minted: list[str] = []
    real_client = httpx.AsyncClient

    async def route(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            user_id = request.url.path.split("/")[5]
            minted.append(user_id)
            return httpx.Response(
                200,
                json={
                    "access_token": user_id,
                    "matrix_server_name": "mindroom.chat",
                    "token_type": "Bearer",
                    "expires_in": 60,
                },
            )
        if request.url.path == "/_matrix/client/versions":
            return httpx.Response(200, json={"unstable_features": {"io.mindroom.openid_audience": True}})
        if request.url.path == "/_matrix/federation/v1/openid/userinfo":
            return httpx.Response(200, json={"sub": request.url.params["access_token"]})
        assert request.method == "PUT"
        assert request.url.path == _SHARES_URL
        response = await asyncio.to_thread(
            service.put,
            _SHARES_URL,
            headers=request.headers,
            content=request.content,
        )
        results.put_nowait(response.status_code)
        if case == "lost_response" and json.loads(request.content)["shares"]:
            message = "simulated lost response after commit"
            raise httpx.ReadTimeout(message)
        return httpx.Response(response.status_code)

    async def publish_until_put(policy: Config) -> int:
        task = asyncio.create_task(
            shares.run_desktop_pairing_share_publication(
                paths,
                applied_config=lambda: policy,
                running_bots=lambda: bots,
                changed=asyncio.Event(),
            ),
        )
        try:
            return await asyncio.wait_for(results.get(), timeout=2)
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    with TestClient(app) as service, capture_logs() as logs:
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(route), **kw))
        assert await publish_until_put(config) == 204
        assert minted == ["@mindroom_lark:mindroom.chat"]
        if case == "transient_state_read":
            _fail_next_matrix_state_read(monkeypatch)
            monkeypatch.setattr(shares, "_REFRESH_SECONDS", 0.02)
            assert await publish_until_put(config) == 204
        assert {log.get("agent") for log in logs if log["log_level"] == "warning"} >= ambiguous
        assert service.get(_CONNECTIONS_URL, headers=BOB_OPENID_HEADERS).json()["desktop_pairing_shares"] == [
            {"agent_name": "lark", "user_id": "@mindroom_lark:mindroom.chat", "namespace": ""},
        ]
        assert await publish_until_put(_config(paths, guests=[])) == 204
        assert service.get(_CONNECTIONS_URL, headers=BOB_OPENID_HEADERS).json()["desktop_pairing_shares"] == []
