"""The Connections portal authenticates each Codex model-account request and uses the canonical owner."""
# ruff: noqa: D103

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import jwt
import pytest

from mindroom.api import main
from mindroom.config.main import Config
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, RequestOverrides, complete
from mindroom.providers.login_notices import claim_disconnected_notice
from mindroom.providers.openai.codex_auth import user_codex_home, write_codex_auth
from mindroom.providers.openai.codex_login import CODEX_LOGINS
from mindroom.providers.registry import build_model_provider
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.api.conftest import (
    publish_api_payload,
    trusted_upstream_env,
    trusted_upstream_jwks,
    trusted_upstream_jwt,
    trusted_upstream_jwt_key,
)
from tests.api.test_oauth_api import _runtime_paths
from tests.providers.openai_family_support import unsigned_jwt
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.test_codex_login import fake_cli as fake_cli  # noqa: PLC0414 - expose the shared pytest fixture

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

_ORIGIN = "https://portal.example.org"
_PATH = "/api/connections/model-accounts"
_ALICE = "@alice:example.org"
_BOB = "@bob:example.org"


@pytest.fixture
def portal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[RuntimePaths, dict[str, dict[str, str]]]:
    """Publish a committed config for the mounted routes and mint signed upstream identities."""
    key = trusted_upstream_jwt_key()
    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", lambda _client: trusted_upstream_jwks(key))
    paths = _runtime_paths(tmp_path, {**trusted_upstream_env(), "MINDROOM_PUBLIC_URL": _ORIGIN})
    main.initialize_api_app(main.app, paths)
    bind_test_embedded_runtime(main.app)
    headers = {
        name: {
            "X-Trusted-Jwt": trusted_upstream_jwt(
                key,
                user_id=name,
                email=f"{name}@example.org",
                matrix_user_id=f"@{name}:example.org",
            ),
            "Origin": _ORIGIN,
        }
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
async def test_real_portal_flow_keeps_challenges_and_credentials_on_the_canonical_owner(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    fake_cli: tuple[Path, Path],  # noqa: ARG001
) -> None:
    paths, headers = portal
    root = paths.storage_root
    publish_api_payload(
        main.app,
        {
            "models": {
                "default": {
                    "provider": "codex",
                    "id": "gpt-6.2-sol",
                    "extra_kwargs": {"auth_scope": "user"},
                    "display_name": "My Codex",
                },
            },
            "authorization": {"aliases": {_ALICE: ["@alicealias:example.org"]}},
        },
    )
    home = user_codex_home(root, _ALICE)
    tokens = {
        "access_token": unsigned_jwt({"exp": 4102444800}),
        "id_token": unsigned_jwt({"https://api.openai.com/auth": {"chatgpt_plan_type": "pro"}}),
    }
    write_codex_auth(home, {"auth_mode": "chatgpt", "tokens": tokens})
    auth_file = home / "auth.json"
    original = auth_file.read_bytes()
    assert claim_disconnected_notice(root, _ALICE, "codex")
    assert claim_disconnected_notice(root, _BOB, "codex")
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
                "plan_type": "pro",
                "cli_available": True,
                "challenge": None,
            }
            for action in ("connect", "cancel", "disconnect"):
                assert (await mutate(action, "alice", Origin="https://other.example.org")).status_code == 403
            started = await mutate("connect", "alicealias")
            assert started.status_code == 200
            assert "no-store" in started.headers["cache-control"]
            challenge = started.json()
            assert challenge["user_code"] == "TEST-CODE"
            assert challenge["verification_url"] == "https://auth.openai.com/codex/device"
            assert (await read("alice"))["challenge"] == challenge
            bob = await read("bob")
            assert (bob["connected"], bob["challenge"]) == (False, None)
            assert (await mutate("disconnect", "bob")).status_code == 204
            assert (await read("alice"))["challenge"] == challenge
            assert not claim_disconnected_notice(root, _ALICE, "codex")
            assert (await mutate("cancel", "alice")).status_code == 204
            preserved = await read("alice")
            assert (preserved["connected"], preserved["challenge"]) == (True, None)
            assert auth_file.read_bytes() == original
            assert (await mutate("disconnect", "alicealias")).status_code == 204
            assert not (home / "auth.json").exists()
            assert claim_disconnected_notice(root, _ALICE, "codex")
        finally:
            await CODEX_LOGINS.close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [400, 401, 503, httpx.ReadTimeout, httpx.ConnectError])
async def test_portal_distinguishes_rejected_login_from_refresh_outage(
    portal: tuple[RuntimePaths, dict[str, dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
    failure: int | type[httpx.HTTPError],
) -> None:
    paths, headers = portal
    config = Config.model_validate(
        {
            "models": {
                "default": {
                    "provider": "codex",
                    "id": "gpt-6.2-sol",
                    "extra_kwargs": {"auth_scope": "user"},
                    "fallbacks": ["backup"],
                },
                "backup": {"provider": "synthetic", "id": "backup", "extra_kwargs": {"chars_per_second": 0}},
            },
        },
    )
    publish_api_payload(main.app, config.model_dump(mode="json"))
    home = user_codex_home(paths.storage_root, _ALICE)
    write_codex_auth(
        home,
        {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 1}), "refresh_token": "saved"}},
    )
    auth_file = home / "auth.json"
    original = auth_file.read_bytes()

    def refresh(*_args: object, **_kwargs: object) -> httpx.Response:
        if isinstance(failure, int):
            return httpx.Response(failure, json={"error": "refresh failure"})
        msg = "refresh transport error"
        raise failure(msg)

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
        if failure in (400, 401):
            assert not await connected()
            assert not auth_file.exists()
        else:
            assert await connected()
            assert auth_file.read_bytes() == original
