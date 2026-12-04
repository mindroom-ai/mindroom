"""Owned Desktop discovery authenticates a Matrix user and only lists their eligible agents."""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING

import httpx
import pytest
import pytest_asyncio
from aiohttp import ClientConnectionError
from aioresponses import aioresponses

from mindroom.api.app_state import ensure_app_state
from mindroom.api.config_lifecycle import ApiSnapshot, ApiState
from mindroom.api.main import app
from mindroom.config.personal_agents import (
    CreatedAgentEntry,
    GeneratedAgentEdits,
    PersonalAgentRoster,
    PersonalAgentRosterEntry,
)
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from tests.identity_helpers import persist_entity_accounts

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

_OWNED_AGENTS = "/v1/desktop/owned-agents"
_ORIGIN = "https://chat.example.org"
_OPENID_HEADER = "X-Matrix-OpenID-Token"
_TOKEN = "test-openid-token"  # noqa: S105 - fake token
_USERINFO_URL = f"https://matrix.example.org/_matrix/federation/v1/openid/userinfo?access_token={_TOKEN}"
_OWNER = "@alice:example.org"
_CO_OWNER = "@bob:example.org"


@pytest_asyncio.fixture
async def ownership_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[httpx.AsyncClient]:
    """Exercise the production router and middleware against a real generated-agent config."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MATRIX_HOMESERVER": "https://matrix.example.org/",
            "MATRIX_SERVER_NAME": "example.org",
            "MINDROOM_PUBLIC_URL": "https://api.example.org",
            "MINDROOM_COMPUTER_ALLOWED_ORIGINS": f'["{_ORIGIN}"]',
        },
    )
    child = CreatedAgentEntry(
        agent_name="research",
        creator="creator",
        owner=_OWNER,
        co_owners=[_CO_OWNER],
        edits=GeneratedAgentEdits(),
    )
    roster = PersonalAgentRoster(
        entries=[
            PersonalAgentRosterEntry(
                template="studio",
                user_id=_OWNER,
                username="alice",
                agent_name="studio_alice",
                matrix_username="z.alice.studio",
                user_display_name="Alice",
                source_room_id="!lobby:example.org",
            ),
        ],
        created=[
            child,
            child.model_copy(update={"agent_name": "notes", "edits": GeneratedAgentEdits(tools=[])}),
            child.model_copy(update={"agent_name": "pending", "pending": True}),
        ],
    )
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "defaults": {"desktop_pairing": "explicit_only", "tools": []},
            "agents": {
                "creator": {
                    "display_name": "Creator",
                    "role": "Create agents",
                    "tools": ["desktop"],
                    "created_agents_per_owner": 2,
                },
            },
            "personal_agents": {
                "studio": {"agent": {"display_name": "Studio", "role": "Operate apps", "tools": ["desktop"]}},
            },
        },
        paths,
        roster=roster,
    )
    persist_entity_accounts(config, paths, usernames={"creator": "service", "studio_alice": "z.alice.studio"})
    monkeypatch.setattr(
        ensure_app_state(app),
        "api_state",
        ApiState(Lock(), ApiSnapshot(1, paths, runtime_config=config)),
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://api.example.org") as client:
        yield client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_id", "owned"),
    [
        (_OWNER, ["@mindroom_research:example.org", "@z.alice.studio:example.org"]),
        (_CO_OWNER, ["@mindroom_research:example.org"]),
        ("@carol:example.org", []),
    ],
    ids=["owner", "co-owner", "unrelated-user"],
)
async def test_owned_agents_accepts_unbound_openid(
    ownership_client: httpx.AsyncClient,
    user_id: str,
    owned: list[str],
) -> None:
    """Resolve only active eligible agents and return their exact Matrix identities."""
    with aioresponses() as upstream:
        upstream.get(_USERINFO_URL, payload={"sub": user_id})
        response = await ownership_client.get(_OWNED_AGENTS, headers={_OPENID_HEADER: _TOKEN, "Origin": _ORIGIN})
    assert response.status_code == 200
    assert response.json() == {"owned_agent_user_ids": owned}
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["access-control-allow-origin"] == _ORIGIN
    assert "access-control-allow-credentials" not in response.headers


@pytest.mark.asyncio
async def test_owned_agents_cors_preflight(ownership_client: httpx.AsyncClient) -> None:
    """Permit the configured client to send its OpenID header without authentication on preflight."""
    response = await ownership_client.options(
        _OWNED_AGENTS,
        headers={
            "Origin": _ORIGIN,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": _OPENID_HEADER,
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == _ORIGIN
    assert response.headers["access-control-allow-headers"] == _OPENID_HEADER


@pytest.mark.asyncio
@pytest.mark.parametrize("header", [None, "", " "])
async def test_owned_agents_requires_a_token(ownership_client: httpx.AsyncClient, header: str | None) -> None:
    """Missing and blank tokens fail before contacting the homeserver."""
    with aioresponses() as upstream:
        headers = {} if header is None else {_OPENID_HEADER: header}
        response = await ownership_client.get(_OWNED_AGENTS, headers=headers)
        assert not upstream.requests
    assert response.status_code == 401
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (400, "", 401),
        (401, "", 401),
        (403, "", 401),
        (200, "not JSON", 401),
        (200, '{"sub":"@a lice:example.org"}', 401),
        (200, '{"sub":"@alice:other.example.org"}', 401),
        (200, '{"sub":"@mindroom_unknown:example.org"}', 403),
        (200, '{"sub":"@service:example.org"}', 403),
        (502, "", 503),
    ],
)
async def test_owned_agents_auth_errors(
    ownership_client: httpx.AsyncClient,
    status: int,
    body: str,
    expected: int,
) -> None:
    """Separate invalid tokens, managed accounts, and verifier errors."""
    with aioresponses() as upstream:
        upstream.get(_USERINFO_URL, status=status, body=body)
        response = await ownership_client.get(_OWNED_AGENTS, headers={_OPENID_HEADER: _TOKEN})
    assert response.status_code == expected
    assert response.headers["cache-control"] == "no-store"
    assert _TOKEN not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ClientConnectionError, TimeoutError])
async def test_owned_agents_homeserver_unreachable(
    ownership_client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
    error: type[Exception],
) -> None:
    """Transport failures do not reveal the query string from the upstream exception."""
    with aioresponses() as upstream:
        upstream.get(_USERINFO_URL, exception=error(_USERINFO_URL))
        response = await ownership_client.get(_OWNED_AGENTS, headers={_OPENID_HEADER: _TOKEN})
    assert response.status_code == 503
    assert _TOKEN not in response.text
    assert _TOKEN not in caplog.text
