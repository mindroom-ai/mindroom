"""Tests for bounded, serial discovery publication from ready Matrix agents."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import httpx
import pytest

from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.matrix import provisioning_desktop_shares as shares
from tests.test_local_mindroom_provisioning_service import _SHARE_AUDIENCE, _SHARES_URL

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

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


@pytest.mark.asyncio
async def test_publisher_reconciles_applied_config_and_ready_agent_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Readiness and applied changes wake publication, retries mint fresh proof, and disabling clears."""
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
    result = 404  # Service-first rollout: the task must survive an older instance.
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
        bodies.put_nowait(json.loads(req.content))
        return httpx.Response(result)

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
        result = 204
        # Without a notification another reconcile still renews the lease using fresh proof.
        second = await asyncio.wait_for(bodies.get(), timeout=2)
        assert second == {"shares": [{"user_id": _AGENT, "openid_token": "proof-2", "recipients": [_GUEST]}]}
        applied = _config(paths, guests=[_GUEST], desktop_pairing="disabled")
        changed.set()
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
