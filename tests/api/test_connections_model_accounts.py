"""The Connections portal authenticates each Codex model-account request and uses the canonical owner."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import base64
import errno
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from mindroom.api import config_lifecycle, main
from mindroom.config.main import Config
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, complete
from mindroom.providers.login_notices import disconnected_notice_sent, mark_disconnected_notice_sent
from mindroom.providers.openai.codex_auth import shared_codex_home, user_codex_home, write_codex_auth
from mindroom.providers.openai.codex_login import CODEX_LOGINS
from mindroom.providers.pipeline import fallback, retry
from mindroom.providers.registry import _cooldown_key, build_model_provider
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.api.conftest import publish_api_payload, trusted_upstream_env, trusted_upstream_headers
from tests.api.test_oauth_api import _runtime_paths
from tests.providers.openai_family_support import unsigned_jwt
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.test_codex_login import device_auth as device_auth  # noqa: PLC0414
from tests.test_codex_login import mock_auth as mock_auth  # noqa: PLC0414

if TYPE_CHECKING:
    from os import stat_result

    from mindroom.constants import RuntimePaths

_ORIGIN = "https://portal.example.org"
_PATH = "/api/connections/model-accounts"
_SHARED_PATH = "/api/model-accounts"
_ALICE = "@alice:example.org"
_BOB = "@bob:example.org"
_CAROL = "@carol:example.org"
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
            "CODEX_HOME": str(tmp_path / "host-codex"),
            "MINDROOM_CREDENTIALS_ENCRYPTION_KEY": base64.b64encode(b"p" * 32).decode(),
        },
    )
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    headers = {
        name: trusted_upstream_headers(user_id=name, email=f"{name}@example.org", matrix_user_id=f"@{name}:example.org")
        | {"Origin": _ORIGIN}
        for name in ("alice", "alicealias", "bob", "carol")
    }
    return paths, headers


@pytest.mark.asyncio
async def test_shared_status_with_unresolvable_host_home(tmp_path: Path) -> None:
    paths = _runtime_paths(
        tmp_path,
        trusted_upstream_env() | {"CODEX_HOME": "~definitely_nonexistent_mindroom_user"},
    )
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    publish_api_payload(main.app, {"administrators": [_ALICE]})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        response = await client.get(_SHARED_PATH, headers=trusted_upstream_headers())
    assert response.status_code == 200
    [account] = response.json()["accounts"]
    assert account["host_fallback_connected"] is False
    assert account["active_source"] == "none"


@pytest.mark.asyncio
async def test_broken_host_secret_file_does_not_hide_dashboard_status(tmp_path: Path) -> None:
    paths = _runtime_paths(
        tmp_path,
        trusted_upstream_env() | {"CODEX_HOME_FILE": "~definitely_nonexistent_mindroom_user/codex_home"},
    )
    write_codex_auth(
        shared_codex_home(paths.storage_root),
        {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800})}},
        credentials_manager=get_runtime_credentials_manager(paths),
    )
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    publish_api_payload(main.app, {"administrators": [_ALICE]})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        response = await client.get(_SHARED_PATH, headers=trusted_upstream_headers())
    assert response.status_code == 200
    [account] = response.json()["accounts"]
    assert account["connected"] is True
    assert account["active_source"] == "dashboard"
    assert account["host_fallback_connected"] is False


@pytest.mark.asyncio
async def test_personal_disconnect_reports_inaccessible_credentials(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, headers = portal
    publish_api_payload(main.app, {"models": {"default": _CODEX}})
    disconnect = AsyncMock(side_effect=PermissionError(errno.EACCES, "Permission denied", "/private/auth.json"))
    monkeypatch.setattr(CODEX_LOGINS, "disconnect", disconnect)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        response = await client.post(f"{_PATH}/codex/disconnect", headers=headers["alice"])
    disconnect.assert_awaited_once_with(paths, _ALICE)
    assert response.status_code == 503
    assert response.json() == {"detail": "Could not disconnect Codex."}
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["referrer-policy"] == "no-referrer"


@pytest.mark.parametrize("deny_home", [True, False])
@pytest.mark.asyncio
async def test_shared_disconnect_reports_inaccessible_credentials(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    deny_home: bool,
) -> None:
    paths, headers = portal
    publish_api_payload(main.app, {"administrators": [_ALICE]})
    home = shared_codex_home(paths.storage_root)
    auth_path = home / "auth.json"
    home.mkdir(parents=True)
    auth_path.write_bytes(b"stored credentials")
    denied = home if deny_home else auth_path
    original_stat = Path.stat

    def blocked_stat(path: Path, *, follow_symlinks: bool = True) -> stat_result:
        if path == denied:
            raise PermissionError(errno.EACCES, "Permission denied")
        return original_stat(path, follow_symlinks=follow_symlinks)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", blocked_stat)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
            response = await client.post(f"{_SHARED_PATH}/codex/disconnect", headers=headers["alice"])
    assert response.status_code == 503
    assert auth_path.is_file()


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
    # Exercise the normal retry path without waiting for backoff.
    monkeypatch.setattr(retry, "_retry_delay_seconds", lambda _attempt: 0.0)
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
        turn = await complete(provider, ModelRequest(messages=(Message(role="user", content="Hello"),)))
        assert turn.message.meta.fallback_model == "backup"
        assert refresh.call_count == (1 if rejected else 1 + retry._MAX_TRANSIENT_RETRIES)
        if rejected:
            assert not await connected()
            assert not auth_file.exists()
        else:
            assert await connected()
            assert auth_file.read_bytes() == original


@pytest.mark.asyncio
async def test_shared_accounts_require_dashboard_admin_and_reject_overrides(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
) -> None:
    _, headers = portal
    publish_api_payload(main.app, {"administrators": [_ALICE]})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        for method, path in [
            ("GET", _SHARED_PATH),
            *(("POST", f"{_SHARED_PATH}/codex/{action}") for action in ("connect", "cancel", "disconnect")),
        ]:
            for auth, suffix, code in (
                ({}, "", 401),
                (headers["bob"], "", 403),
                (headers["alice"], "?user_id=bob", 400),
            ):
                response = await client.request(method, path + suffix, headers=auth)
                assert response.status_code == code
                assert response.headers["cache-control"] == "private, no-store"
                assert response.headers["referrer-policy"] == "no-referrer"
            if method == "POST":
                invalid = await client.post(path, json={"codex_home": "/not-accepted"}, headers=headers["alice"])
                assert invalid.status_code == 422
                assert invalid.headers["cache-control"] == "private, no-store"
                wrong_origin = await client.post(path, headers=headers["alice"] | {"Origin": "https://other.example"})
                assert wrong_origin.status_code == 403


@pytest.mark.asyncio
async def test_shared_device_flow_preserves_host_and_personal_logins_and_cooldowns(  # noqa: PLR0915 - one end-to-end flow
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device_auth: tuple[asyncio.Event, list[httpx.AsyncClient]],
) -> None:
    paths, headers = portal
    root = paths.storage_root
    publish_api_payload(main.app, {"administrators": [_ALICE]})
    host = tmp_path / "host-codex"
    personal = user_codex_home(root, _ALICE)
    dashboard = shared_codex_home(root)
    auth_file = dashboard / "auth.json"
    payload = {
        "auth_mode": "chatgpt",
        "tokens": {
            "access_token": unsigned_jwt({"exp": 4102444800}),
            "id_token": unsigned_jwt({"https://api.openai.com/auth": {"chatgpt_plan_type": "pro"}}),
        },
    }
    write_codex_auth(host, payload)
    write_codex_auth(personal, payload, credentials_manager=get_runtime_credentials_manager(paths))
    host_saved, personal_saved = (home.joinpath("auth.json").read_bytes() for home in (host, personal))
    mark_disconnected_notice_sent(root, _ALICE, "codex")
    models = {
        "default": _SHARED_CODEX | {"provider": "openai_codex", "display_name": "Shared Sol"},
        "personal": _CODEX,
        "override": _SHARED_CODEX | {"extra_kwargs": {"codex_home": str(host)}},
        "invalid": _SHARED_CODEX | {"extra_kwargs": {"codex_home": 123}},
        "proxy": _SHARED_CODEX | {"extra_kwargs": {"client_params": {"base_url": "https://proxy.example/codex"}}},
    }
    config = Config.model_validate({"models": models})
    scopes = {name: _cooldown_key(config, name, runtime_paths=paths) for name in models}
    assert scopes["default"].endswith(":codex:shared")
    assert not scopes["proxy"].endswith(":codex:shared")
    assert not scopes["invalid"].endswith(":codex:shared")
    for key in scopes.values():
        monkeypatch.setitem(fallback._COOLDOWN_UNTIL, key, 3.0)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app),
        base_url=_ORIGIN,
        headers=headers["alice"],
    ) as client:

        async def read() -> dict[str, object]:
            response = await client.get(_SHARED_PATH)
            assert response.status_code == 200
            assert response.headers["cache-control"] == "private, no-store"
            [entry] = response.json()["accounts"]
            return entry

        async def mutate(action: str) -> httpx.Response:
            return await client.post(f"{_SHARED_PATH}/codex/{action}")

        try:
            assert await read() == {
                "provider": "codex",
                "display_name": "Codex (ChatGPT)",
                "models": [],
                "connected": False,
                "has_credentials": False,
                "plan_type": None,
                "host_fallback_connected": True,
                "host_fallback_plan_type": "pro",
                "active_source": "host",
                "challenge": None,
            }
            started = await mutate("connect")  # Pre-connect with no model configured.
            assert started.status_code == 200
            challenge = started.json()
            assert set(challenge) == {"login_id", "verification_url", "user_code", "expires_at", "status", "error"}
            assert challenge["verification_url"] == "https://auth.openai.com/codex/device"
            assert (await mutate("connect")).json() == challenge
            assert (await read())["challenge"] == challenge
            assert (await mutate("cancel")).status_code == 204
            assert (await read())["challenge"] is None
            assert not auth_file.exists()

            dashboard.mkdir(parents=True, exist_ok=True)
            auth_file.write_bytes(b"corrupt")
            publish_api_payload(main.app, {"administrators": [_ALICE], "models": models})
            entry = await read()
            assert entry["models"] == ["Shared Sol"]
            assert (entry["active_source"], entry["has_credentials"], entry["connected"]) == ("dashboard", True, False)
            assert (await mutate("connect")).status_code == 200
            assert (await mutate("cancel")).status_code == 204
            assert auth_file.read_bytes() == b"corrupt"
            assert (await mutate("connect")).status_code == 200
            device_auth[0].set()
            async with asyncio.timeout(5):
                while not (entry := await read())["connected"]:
                    pass  # Each snapshot reads off-loop, and the device transport is controlled by the test.
            assert entry["active_source"] == "dashboard"
            assert auth_file.read_bytes().startswith(b"MINDROOM-CREDENTIALS-V1\n")
            assert scopes["default"] not in fallback._COOLDOWN_UNTIL
            assert scopes["proxy"] in fallback._COOLDOWN_UNTIL
            monkeypatch.setitem(fallback._COOLDOWN_UNTIL, scopes["default"], 3.0)
            assert (await mutate("disconnect")).status_code == 204
            assert scopes["default"] not in fallback._COOLDOWN_UNTIL
            assert all(
                scopes[name] in fallback._COOLDOWN_UNTIL for name in ("personal", "override", "invalid", "proxy")
            )
            assert (await read())["active_source"] == "host"
            assert not auth_file.exists()
            assert host.joinpath("auth.json").read_bytes() == host_saved
            assert personal.joinpath("auth.json").read_bytes() == personal_saved
            assert disconnected_notice_sent(root, _ALICE, "codex")
        finally:
            await CODEX_LOGINS.close_all()


@pytest.mark.parametrize("next_step", ["complete", "snapshot", "connect"])
@pytest.mark.asyncio
async def test_shared_challenge_is_invalidated_when_its_admin_is_revoked(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    device_auth: tuple[asyncio.Event, list[httpx.AsyncClient]],
    next_step: str,
) -> None:
    paths, headers = portal
    root = paths.storage_root
    connect = f"{_SHARED_PATH}/codex/connect"
    publish_api_payload(main.app, {"administrators": [_ALICE, _CAROL]})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        try:
            old = await client.post(connect, headers=headers["alice"])
            assert old.status_code == 200
            [login] = CODEX_LOGINS._active.values()
            paths.config_path.write_text(f"administrators: ['{_CAROL}']\n", encoding="utf-8")
            assert config_lifecycle.load_config_into_app(paths, main.app).loaded
            assert (await client.get(_SHARED_PATH, headers=headers["alice"])).status_code == 403
            assert (await client.post(connect, headers=headers["alice"])).status_code == 403

            if next_step == "complete":
                # Let the exchange finish untouched, so a GET cannot hide a missing publication check.
                device_auth[0].set()
                assert await asyncio.wait_for(login.task, timeout=5) == "failed"
            if next_step != "connect":
                response = await client.get(_SHARED_PATH, headers=headers["carol"])
                assert response.status_code == 200
                assert response.json()["accounts"][0]["challenge"] is None
                assert not (shared_codex_home(root) / "auth.json").exists()

            fresh = await client.post(connect, headers=headers["carol"])
            assert fresh.status_code == 200
            assert fresh.json()["login_id"] != old.json()["login_id"]
            if next_step != "complete":
                assert login.task.cancelled()
                assert not (shared_codex_home(root) / "auth.json").exists()
        finally:
            await CODEX_LOGINS.close_all()


@pytest.mark.parametrize(
    ("connections_agent", "matrix_user_id", "expected"),
    [("", None, 200), ("personal", None, 403), ("", _BOB, 403), ("personal", _ALICE, 200)],
)
@pytest.mark.asyncio
async def test_trusted_upstream_dashboard_operator_policy(
    tmp_path: Path,
    connections_agent: str,
    matrix_user_id: str | None,
    expected: int,
) -> None:
    paths = _runtime_paths(
        tmp_path,
        {
            **trusted_upstream_env(
                matrix_user_id_claim="matrix_user_id" if matrix_user_id else None,
                user_id_claim=None,
            ),
            "MINDROOM_CONNECTIONS_AGENT": connections_agent,
            "CODEX_HOME": str(tmp_path / "host-codex"),
        },
    )
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    publish_api_payload(main.app, {"administrators": [_ALICE]})
    headers = trusted_upstream_headers(email="operator@example.org", matrix_user_id=matrix_user_id)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url=_ORIGIN) as client:
        assert (await client.get(_SHARED_PATH, headers=headers)).status_code == expected
