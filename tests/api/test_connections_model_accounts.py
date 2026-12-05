"""The Connections portal authenticates each Codex model-account request and uses the canonical owner."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import base64
from typing import TYPE_CHECKING
from unittest.mock import Mock

import httpx
import pytest

from mindroom.api import main
from mindroom.config.main import Config
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, RequestOverrides, complete
from mindroom.providers.login_notices import disconnected_notice_sent, mark_disconnected_notice_sent
from mindroom.providers.openai.codex_auth import user_codex_home, write_codex_auth
from mindroom.providers.openai.codex_login import CODEX_LOGINS
from mindroom.providers.pipeline import fallback
from mindroom.providers.registry import build_model_provider
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.api.conftest import publish_api_payload, trusted_upstream_env, trusted_upstream_headers
from tests.api.test_oauth_api import _runtime_paths
from tests.providers.openai_family_support import unsigned_jwt
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.test_codex_login import device_auth as device_auth  # noqa: PLC0414
from tests.test_codex_login import mock_auth as mock_auth  # noqa: PLC0414

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

_ORIGIN = "https://portal.example.org"
_PATH = "/api/connections/model-accounts"
_ALICE = "@alice:example.org"
_BOB = "@bob:example.org"
_CODEX = {"provider": "codex", "id": "gpt-6.2-sol", "extra_kwargs": {"auth_scope": "user"}}
_SHARED_CODEX = {"provider": "codex", "id": "gpt-6.2-sol"}


@pytest.fixture
def portal(tmp_path: Path) -> tuple[RuntimePaths, dict[str, dict[str, str]]]:
    """Publish a committed config for the mounted routes and mint signed upstream identities."""
    paths = _runtime_paths(
        tmp_path,
        {
            **trusted_upstream_env(),
            "MINDROOM_PUBLIC_URL": _ORIGIN,
            "MINDROOM_CREDENTIALS_ENCRYPTION_KEY": base64.b64encode(b"p" * 32).decode(),
        },
    )
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    headers = {
        name: trusted_upstream_headers(user_id=name, email=f"{name}@example.org", matrix_user_id=f"@{name}:example.org")
        | {"Origin": _ORIGIN}
        for name in ("alice", "alicealias", "bob")
    }
    return paths, headers


@pytest.mark.asyncio
async def test_auth_and_no_configured_model_accounts(portal: tuple[RuntimePaths, dict[str, dict[str, str]]]) -> None:
    _, headers = portal
    publish_api_payload(main.app, {"models": {"default": {"provider": "codex", "id": "default"}}})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        unauthorized = await client.get(_PATH)
        assert unauthorized.status_code == 401
        assert "no-store" in unauthorized.headers["cache-control"]
        assert (await client.post(f"{_PATH}/codex/disconnect", json={})).status_code == 401
        response = await client.get(_PATH, headers=headers["alice"])
        assert response.json() == {"accounts": []}
        assert (await client.post(f"{_PATH}/codex/connect", headers=headers["alice"], json={})).status_code == 404


@pytest.mark.asyncio
@pytest.mark.usefixtures("device_auth")
async def test_real_portal_flow_keeps_challenges_and_credentials_on_the_canonical_owner(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
) -> None:
    paths, headers = portal
    root = paths.storage_root
    publish_api_payload(
        main.app,
        {
            "models": {"default": {**_CODEX, "display_name": "My Codex"}},
            "authorization": {"aliases": {_ALICE: ["@alicealias:example.org"]}},
        },
    )
    home = user_codex_home(root, _ALICE)
    tokens = {
        "access_token": unsigned_jwt({"exp": 4102444800}),
        "id_token": unsigned_jwt({"https://api.openai.com/auth": {"chatgpt_plan_type": "pro"}}),
    }
    write_codex_auth(
        home,
        {"auth_mode": "chatgpt", "tokens": tokens},
        credentials_manager=get_runtime_credentials_manager(paths),
    )
    auth_file = home / "auth.json"
    original = auth_file.read_bytes()
    mark_disconnected_notice_sent(root, _ALICE, "codex")
    mark_disconnected_notice_sent(root, _BOB, "codex")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:

        async def read(user: str) -> dict[str, object]:
            response = await client.get(_PATH, headers=headers[user])
            assert response.status_code == 200
            assert "no-store" in response.headers["cache-control"]
            return response.json()["accounts"][0]

        async def mutate(action: str, user: str, **updates: str) -> httpx.Response:
            return await client.post(f"{_PATH}/codex/{action}", headers=headers[user] | updates, json={})

        try:
            assert await read("alicealias") == {
                "provider": "codex",
                "display_name": "Codex (ChatGPT)",
                "models": ["My Codex"],
                "connected": True,
                "has_credentials": True,
                "plan_type": "pro",
                "challenge": None,
            }
            for action in ("connect", "cancel", "disconnect"):
                assert (await mutate(action, "alice", Origin="https://other.example.org")).status_code == 403
            started = await mutate("connect", "alicealias")
            assert started.status_code == 200
            assert "no-store" in started.headers["cache-control"]
            challenge = started.json()
            assert challenge["user_code"] == "TEST-CODE"
            assert "device_auth_id" not in challenge
            assert "test-device" not in started.text
            assert challenge["verification_url"] == "https://auth.openai.com/codex/device"
            assert (await read("alice"))["challenge"] == challenge
            bob = await read("bob")
            assert (bob["connected"], bob["challenge"]) == (False, None)
            assert not bob["has_credentials"]
            assert (await mutate("disconnect", "bob")).status_code == 204
            assert (await read("alice"))["challenge"] == challenge
            assert disconnected_notice_sent(root, _ALICE, "codex")
            assert (await mutate("cancel", "alice")).status_code == 204
            preserved = await read("alice")
            assert (preserved["connected"], preserved["challenge"]) == (True, None)
            assert auth_file.read_bytes() == original
            assert (await mutate("disconnect", "alicealias")).status_code == 204
            assert not (home / "auth.json").exists()
            assert not disconnected_notice_sent(root, _ALICE, "codex")
        finally:
            await CODEX_LOGINS.close_all()


@pytest.mark.asyncio
@pytest.mark.usefixtures("device_auth")
@pytest.mark.parametrize("pending", [False, True], ids=["stored-credentials", "pending-challenge"])
async def test_removing_last_user_model_keeps_account_cleanup_available(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    *,
    pending: bool,
) -> None:
    paths, headers = portal
    publish_api_payload(main.app, {"models": {"default": _CODEX}})
    home = user_codex_home(paths.storage_root, _ALICE)
    auth_path = home / "auth.json"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:

        async def mutate(action: str) -> httpx.Response:
            return await client.post(f"{_PATH}/codex/{action}", headers=headers["alice"], json={})

        try:
            challenge = None
            if pending:
                started = await mutate("connect")
                assert started.status_code == 200
                challenge = started.json()
                assert challenge["status"] == "pending"
            else:
                write_codex_auth(
                    home,
                    {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}},
                    credentials_manager=get_runtime_credentials_manager(paths),
                )

            publish_api_payload(main.app, {"models": {"default": _SHARED_CODEX}})
            status = await client.get(_PATH, headers=headers["alice"])
            assert status.status_code == 200
            [account] = status.json()["accounts"]
            assert account["models"] == []
            assert (account["connected"], account["has_credentials"]) == (not pending, not pending)
            assert account["challenge"] == challenge
            assert (await mutate("connect")).status_code == 404
            assert (await mutate("cancel" if pending else "disconnect")).status_code == 204
            assert not auth_path.exists()
            assert (await client.get(_PATH, headers=headers["alice"])).json() == {"accounts": []}
        finally:
            await CODEX_LOGINS.close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("rotated", [False, True], ids=["enabled", "rotated"])
async def test_disconnect_removes_an_unreadable_login(
    tmp_path: Path,
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    *,
    rotated: bool,
) -> None:
    paths, headers = portal
    publish_api_payload(main.app, {"models": {"default": _CODEX}})
    previous_paths = _runtime_paths(
        tmp_path,
        {"MINDROOM_CREDENTIALS_ENCRYPTION_KEY": base64.b64encode(b"o" * 32).decode()},
    )
    home = user_codex_home(paths.storage_root, _ALICE)
    write_codex_auth(
        home,
        {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}},
        credentials_manager=get_runtime_credentials_manager(previous_paths) if rotated else None,
    )
    auth_path = home / "auth.json"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        status = await client.get(_PATH, headers=headers["alice"])
        assert status.status_code == 200
        [account] = status.json()["accounts"]
        assert (account["connected"], account["has_credentials"]) == (False, True)
        assert auth_path.is_file()
        assert (await client.post(f"{_PATH}/codex/disconnect", headers=headers["alice"], json={})).status_code == 204
        assert not auth_path.exists()
        status = await client.get(_PATH, headers=headers["alice"])
        assert not status.json()["accounts"][0]["has_credentials"]


@pytest.mark.asyncio
async def test_connect_replaces_unreadable_plaintext_with_encrypted_login(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    device_auth: tuple[asyncio.Event, list[httpx.AsyncClient]],
) -> None:
    paths, headers = portal
    root = paths.storage_root
    publish_api_payload(main.app, {"models": {"default": _CODEX}})
    home = user_codex_home(root, _ALICE)
    write_codex_auth(home, {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}})
    mark_disconnected_notice_sent(root, _ALICE, "codex")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        try:
            status = await client.get(_PATH, headers=headers["alice"])
            assert status.status_code == 200
            assert not status.json()["accounts"][0]["connected"]
            started = await client.post(f"{_PATH}/codex/connect", headers=headers["alice"], json={})
            assert started.status_code == 200
            device_auth[0].set()
            async with asyncio.timeout(5):
                while True:
                    status = await client.get(_PATH, headers=headers["alice"])
                    assert status.status_code == 200
                    account = status.json()["accounts"][0]
                    if account["challenge"]["status"] != "pending":
                        break
                    await asyncio.sleep(0.01)
            assert account["connected"]
            assert account["challenge"]["status"] == "completed"
            assert account["challenge"]["user_code"] == ""
            published = (home / "auth.json").read_bytes()
            assert published.startswith(b"MINDROOM-CREDENTIALS-V1\n")
            assert b"new-access" not in published
            assert b"new-refresh" not in published
            assert not disconnected_notice_sent(root, _ALICE, "codex")
        finally:
            await CODEX_LOGINS.close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "rejected"),
    [
        pytest.param(httpx.Response(400, json={"error": "invalid_grant"}), True, id="invalid-grant"),
        pytest.param(httpx.Response(400, json={"error": "invalid_request"}), False, id="invalid-request"),
        pytest.param(httpx.Response(401), True, id="unauthorized"),
        pytest.param(httpx.Response(503), False, id="unavailable"),
        pytest.param(httpx.ReadTimeout, False, id="timeout"),
        pytest.param(httpx.ConnectError, False, id="connect-error"),
    ],
)
async def test_portal_distinguishes_rejected_login_from_refresh_outage(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    failure: httpx.Response | type[httpx.HTTPError],
    rejected: bool,
) -> None:
    paths, headers = portal
    config = Config.model_validate(
        {
            "models": {
                "default": {**_CODEX, "fallbacks": ["backup"]},
                "backup": {"provider": "synthetic", "id": "backup", "extra_kwargs": {"chars_per_second": 0}},
            },
        },
    )
    publish_api_payload(main.app, config.model_dump(mode="json"))
    home = user_codex_home(paths.storage_root, _ALICE)
    write_codex_auth(
        home,
        {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 1}), "refresh_token": "saved"}},
        credentials_manager=get_runtime_credentials_manager(paths),
    )
    auth_file = home / "auth.json"
    original = auth_file.read_bytes()

    # Every case must attempt the primary, even if another case left this account on cooldown.
    monkeypatch.setattr(fallback, "_COOLDOWN_UNTIL", {})
    refresh = (
        Mock(return_value=failure)
        if isinstance(failure, httpx.Response)
        else Mock(side_effect=failure("refresh transport error"))
    )
    monkeypatch.setattr(httpx, "post", refresh)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:

        async def connected() -> bool:
            response = await client.get(_PATH, headers=headers["alice"])
            assert response.status_code == 200
            return response.json()["accounts"][0]["connected"]

        assert await connected()
        identity = build_requester_execution_identity(agent_name="agent", runtime_paths=paths, requester_id=_ALICE)
        provider = build_model_provider(config, paths, execution_identity=identity)
        turn = await complete(
            provider,
            ModelRequest(
                messages=(Message(role="user", content="Hello"),),
                overrides=RequestOverrides(transient_retries="fallback"),
            ),
        )
        assert turn.message.meta.fallback_model == "backup"
        refresh.assert_called_once()
        if rejected:
            assert not await connected()
            assert not auth_file.exists()
        else:
            assert await connected()
            assert auth_file.read_bytes() == original
