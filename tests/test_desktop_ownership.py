"""Owned Desktop discovery authenticates a Matrix user and only lists their eligible agents."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from threading import Lock
from types import SimpleNamespace
from typing import TYPE_CHECKING

import httpx
import pytest
import pytest_asyncio
from aiohttp import ClientConnectionError

from mindroom.api import desktop_ownership
from mindroom.api.app_state import ensure_app_state
from mindroom.api.config_lifecycle import ApiSnapshot, ApiState, require_api_state
from mindroom.api.main import app
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.personal_agents import (
    CreatedAgentEntry,
    GeneratedAgentEdits,
    PersonalAgentRoster,
    PersonalAgentRosterEntry,
    personal_agent_roster_path,
)
from mindroom.config.reload_status import ConfigReloadStatus
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.matrix.identity import MatrixID
from mindroom.personal_agents import _write_personal_agent_roster
from mindroom.response_admission import ResponseAdmissionGate
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fakes import bind_test_embedded_runtime

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from aioresponses import aioresponses

    from mindroom.constants import RuntimePaths

_OWNED_AGENTS = "/v1/desktop/owned-agents"
_ORIGIN = "https://chat.example.org"
_OPENID_HEADER = "X-Matrix-OpenID-Token"
_TOKEN = "test-openid-token"  # noqa: S105 - fake token
_USERINFO_URL = f"https://matrix.example.org/_matrix/federation/v1/openid/userinfo?access_token={_TOKEN}"
_OWNER = "@alice:example.org"
_CO_OWNER = "@bob:example.org"


def _ownership_roster(co_owners: tuple[str, ...] = (_CO_OWNER,)) -> PersonalAgentRoster:
    child = CreatedAgentEntry(
        agent_name="research",
        creator="creator",
        owner=_OWNER,
        co_owners=list(co_owners),
        edits=GeneratedAgentEdits(),
    )
    return PersonalAgentRoster(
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


def _ownership_config(paths: RuntimePaths, *, co_owners: tuple[str, ...] = (_CO_OWNER,)) -> Config:
    return validate_config_with_runtime(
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
        roster=_ownership_roster(co_owners),
    )


@pytest_asyncio.fixture
async def ownership_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[httpx.AsyncClient]:
    """Exercise the production router and middleware against a real generated-agent config."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MATRIX_HOMESERVER": "https://matrix.example.org/",
            "MATRIX_SERVER_NAME": "example.org",
            "MINDROOM_NAMESPACE": "ab12cd34",
            "MINDROOM_PUBLIC_URL": "https://api.example.org",
            "MINDROOM_COMPUTER_ALLOWED_ORIGINS": f'["{_ORIGIN}"]',
        },
    )
    _write_personal_agent_roster(paths, _ownership_roster())
    config = _ownership_config(paths)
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
        (
            _OWNER,
            [
                {"user_id": "@mindroom_research_ab12cd34:example.org", "agent_name": "research"},
                {"user_id": "@z.alice.studio:example.org", "agent_name": "studio_alice"},
            ],
        ),
        (_CO_OWNER, [{"user_id": "@mindroom_research_ab12cd34:example.org", "agent_name": "research"}]),
        ("@carol:example.org", []),
    ],
    ids=["owner", "co-owner", "unrelated-user"],
)
async def test_owned_agents_accepts_unbound_openid(
    ownership_client: httpx.AsyncClient,
    user_id: str,
    owned: list[dict[str, str]],
    aioresponse_factory: type[aioresponses],
) -> None:
    """Return exact Matrix identities and config names, even when the localpart differs."""
    with aioresponse_factory() as upstream:
        upstream.get(_USERINFO_URL, payload={"sub": user_id})
        response = await ownership_client.get(_OWNED_AGENTS, headers={_OPENID_HEADER: _TOKEN, "Origin": _ORIGIN})
    assert response.status_code == 200
    assert response.json() == {"owned_agents": owned}
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["access-control-allow-origin"] == _ORIGIN
    assert "access-control-allow-credentials" not in response.headers


def _live_bot(config: Config) -> SimpleNamespace:
    return SimpleNamespace(
        config=config,
        running=True,
        client=object(),
        first_sync_complete=True,
        observes_room_members=True,
        accepting_work=True,
        ingestion_quiesced=False,
        matrix_id=MatrixID.parse("@research.live:example.org"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("closed", "status", "requester"),
    [
        (True, ConfigReloadStatus(status="applied"), _CO_OWNER),
        (False, ConfigReloadStatus(status="pending"), "@new-owner:example.org"),
        (False, ConfigReloadStatus(status="unavailable"), "@new-owner:example.org"),
    ],
    ids=["admission-closed", "reload-pending", "reload-unavailable"],
)
async def test_owned_agents_retries_until_runtime_is_ready(
    ownership_client: httpx.AsyncClient,
    status: ConfigReloadStatus,
    requester: str,
    *,
    closed: bool,
    aioresponse_factory: type[aioresponses],
) -> None:
    """Synced bots and an old snapshot cannot signal success during startup or reload."""
    config = require_api_state(app).snapshot.runtime_config
    assert config is not None
    gate = ResponseAdmissionGate()
    if closed:
        gate.close()
    bind_test_embedded_runtime(
        app,
        agent_bot={"research": _live_bot(config)}.get,
        response_admission_gate=gate,
        config_reload_status=lambda: status,
    )

    with aioresponse_factory() as upstream:
        upstream.get(_USERINFO_URL, payload={"sub": requester})
        response = await ownership_client.get(_OWNED_AGENTS, headers={_OPENID_HEADER: _TOKEN})
    assert response.status_code == 503
    assert response.json() == {"detail": "Desktop agents are not ready yet. Please retry."}
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
async def test_owned_agents_sees_agent_published_during_openid_verification(
    ownership_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discovery reads the publication that finished while the homeserver verified the token."""
    state = require_api_state(app)
    published = state.snapshot
    config = published.runtime_config
    assert config is not None
    before = validate_config_with_runtime(
        config.authored_model_dump(),
        published.runtime_paths,
        roster=PersonalAgentRoster(),
    )
    state.snapshot = replace(published, runtime_config=before)
    assert "research" not in before.agents

    gate = ResponseAdmissionGate()
    gate.close()
    status = ConfigReloadStatus(status="pending")
    bots: dict[str, SimpleNamespace] = {}
    bind_test_embedded_runtime(
        app,
        agent_bot=bots.get,
        response_admission_gate=gate,
        config_reload_status=lambda: status,
    )
    verifying = asyncio.Event()
    verified = asyncio.Event()

    async def verify(token: str, paths: RuntimePaths) -> str:
        assert token == _TOKEN
        assert paths == published.runtime_paths
        verifying.set()
        await verified.wait()
        return _CO_OWNER

    monkeypatch.setattr(desktop_ownership, "verify_unbound_matrix_openid", verify)
    bot = _live_bot(config)
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        request = tasks.create_task(ownership_client.get(_OWNED_AGENTS, headers={_OPENID_HEADER: _TOKEN}))
        await verifying.wait()
        state.snapshot = replace(published, generation=published.generation + 1, revision=published.revision + 1)
        bots["research"] = bot
        status = ConfigReloadStatus(status="applied")
        gate.reopen()
        verified.set()

    response = request.result()
    assert response.status_code == 200
    assert response.json() == {"owned_agents": [{"user_id": bot.matrix_id.full_id, "agent_name": "research"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [False, True], ids=["revoked-co-owner", "missing-roster"])
async def test_owned_agents_honors_live_revocation_after_failed_reload(
    ownership_client: httpx.AsyncClient,
    *,
    missing: bool,
    aioresponse_factory: type[aioresponses],
) -> None:
    """An eligible bot with stale ownership must not advertise pairing after the roster revokes it."""
    snapshot = require_api_state(app).snapshot
    config = snapshot.runtime_config
    assert config is not None
    paths = snapshot.runtime_paths
    bind_test_embedded_runtime(
        app,
        agent_bot={"research": _live_bot(config)}.get,
        config_reload_status=lambda: ConfigReloadStatus(status="failed"),
    )
    if missing:
        personal_agent_roster_path(paths).unlink()
    else:
        _write_personal_agent_roster(paths, _ownership_roster(co_owners=()))

    with aioresponse_factory() as upstream:
        upstream.get(_USERINFO_URL, payload={"sub": _CO_OWNER})
        response = await ownership_client.get(_OWNED_AGENTS, headers={_OPENID_HEADER: _TOKEN})
    assert response.status_code == 200
    assert response.json() == {"owned_agents": []}


@pytest.mark.asyncio
async def test_owned_agents_waits_for_applied_ownership(
    ownership_client: httpx.AsyncClient,
    aioresponse_factory: type[aioresponses],
) -> None:
    """Discovery stays retryable until the ready bot applies newly committed ownership."""
    snapshot = require_api_state(app).snapshot
    assert snapshot.runtime_config is not None
    bot = _live_bot(_ownership_config(snapshot.runtime_paths, co_owners=()))
    bind_test_embedded_runtime(app, agent_bot={"research": bot}.get)

    with aioresponse_factory() as upstream:
        upstream.get(_USERINFO_URL, payload={"sub": _CO_OWNER}, repeat=True)
        headers = {_OPENID_HEADER: _TOKEN}
        assert (await ownership_client.get(_OWNED_AGENTS, headers=headers)).status_code == 503
        bot.config = snapshot.runtime_config
        response = await ownership_client.get(_OWNED_AGENTS, headers=headers)
    assert response.status_code == 200
    assert response.json() == {"owned_agents": [{"user_id": bot.matrix_id.full_id, "agent_name": "research"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        (None, None),
        ("running", False),
        ("client", None),
        ("observes_room_members", False),  # First sync completed, but the receive loop exited.
        ("accepting_work", False),
        ("ingestion_quiesced", True),
    ],
    ids=["missing", "not-running", "no-client", "receive-loop-backoff", "draining", "ingestion-quiesced"],
)
async def test_owned_agents_retries_unready_owned_agents(
    ownership_client: httpx.AsyncClient,
    field: str | None,
    value: bool | None,
    aioresponse_factory: type[aioresponses],
) -> None:
    """A transiently unavailable eligible agent must not turn into a cacheable omission."""
    config = require_api_state(app).snapshot.runtime_config
    assert config is not None
    bots: dict[str, SimpleNamespace] = {}
    if field is not None:
        bot = _live_bot(config)
        setattr(bot, field, value)
        bots["research"] = bot
    bind_test_embedded_runtime(app, agent_bot=bots.get)

    with aioresponse_factory() as upstream:
        upstream.get(_USERINFO_URL, payload={"sub": _CO_OWNER})
        response = await ownership_client.get(_OWNED_AGENTS, headers={_OPENID_HEADER: _TOKEN})
    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
async def test_owned_agents_omits_unowned_ineligible_and_permanently_disabled_agents(
    ownership_client: httpx.AsyncClient,
    aioresponse_factory: type[aioresponses],
) -> None:
    """Missing bots only matter if they can become pairing targets for this requester."""
    snapshot = require_api_state(app).snapshot
    config = snapshot.runtime_config
    assert config is not None
    # A source-only edit can publish a new API snapshot without replacing the bots' runtime config.
    applied = config.model_copy()
    config_path = snapshot.runtime_paths.config_path
    applied.record_source_metadata(config_path, {config_path: "previous-digest"}, uses_includes=False)
    bot = _live_bot(applied)
    bot.running = False
    bind_test_embedded_runtime(app, agent_bot={"research": bot}.get, agent_is_disabled={"research"}.__contains__)

    with aioresponse_factory() as upstream:
        upstream.get(_USERINFO_URL, payload={"sub": _CO_OWNER})
        response = await ownership_client.get(_OWNED_AGENTS, headers={_OPENID_HEADER: _TOKEN})
    assert response.status_code == 200
    assert response.json() == {"owned_agents": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id", [_CO_OWNER, "@carol:example.org"], ids=["co-owner", "unrelated-user"])
@pytest.mark.parametrize("fleet_wide", [False, True], ids=["agent-edit", "matrix-sync-edit"])
async def test_owned_agents_retries_disabled_agent_with_committed_edit(
    ownership_client: httpx.AsyncClient,
    user_id: str,
    *,
    fleet_wide: bool,
    aioresponse_factory: type[aioresponses],
) -> None:
    """An agent edit or fleet-wide restart retries startup, but only owners need to wait."""
    config = require_api_state(app).snapshot.runtime_config
    assert config is not None
    if fleet_wide:
        old_sync = config.matrix_sync.model_copy(update={"mode": "sliding"})
        old_config = config.model_copy(update={"matrix_sync": old_sync})
    else:
        old_agent = config.agents["research"].model_copy(update={"role": "Previous role"})
        old_config = config.model_copy(update={"agents": {**config.agents, "research": old_agent}})
    bot = _live_bot(old_config)
    bot.running = False
    bind_test_embedded_runtime(app, agent_bot={"research": bot}.get, agent_is_disabled={"research"}.__contains__)

    with aioresponse_factory() as upstream:
        upstream.get(_USERINFO_URL, payload={"sub": user_id}, repeat=True)
        headers = {_OPENID_HEADER: _TOKEN}
        response = await ownership_client.get(_OWNED_AGENTS, headers=headers)
        if user_id == _CO_OWNER:
            assert response.status_code == 503
            assert response.headers["cache-control"] == "no-store"
            bot.config = config  # If the replacement also fails permanently, there is no pending edit to retry.
            response = await ownership_client.get(_OWNED_AGENTS, headers=headers)
    assert response.status_code == 200
    assert response.json() == {"owned_agents": []}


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
async def test_owned_agents_requires_a_token(
    ownership_client: httpx.AsyncClient,
    header: str | None,
    aioresponse_factory: type[aioresponses],
) -> None:
    """Missing and blank tokens fail before contacting the homeserver."""
    with aioresponse_factory() as upstream:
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
    aioresponse_factory: type[aioresponses],
) -> None:
    """Separate invalid tokens, managed accounts, and verifier errors."""
    with aioresponse_factory() as upstream:
        upstream.get(_USERINFO_URL, status=status, body=body)
        response = await ownership_client.get(_OWNED_AGENTS, headers={_OPENID_HEADER: _TOKEN})
    assert response.status_code == expected
    assert response.headers["cache-control"] == "no-store"
    assert _TOKEN not in response.text


@pytest.mark.asyncio
async def test_owned_agents_denies_departed_custom_named_agent(
    ownership_client: httpx.AsyncClient,
    aioresponse_factory: type[aioresponses],
) -> None:
    """An account persisted under an old config does not become a human requester when removed."""
    paths = require_api_state(app).snapshot.runtime_paths
    former = Config(agents={"retired": AgentConfig(display_name="Retired", matrix_username="former.agent")})
    persist_entity_accounts(former, paths, usernames={"retired": "former.agent"})

    with aioresponse_factory() as upstream:
        upstream.get(_USERINFO_URL, payload={"sub": "@former.agent:example.org"})
        response = await ownership_client.get(_OWNED_AGENTS, headers={_OPENID_HEADER: _TOKEN})

    assert response.status_code == 403
    assert response.json() == {"detail": "Only human Matrix accounts can discover owned Desktop agents."}


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ClientConnectionError, TimeoutError])
async def test_owned_agents_homeserver_unreachable(
    ownership_client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
    error: type[Exception],
    aioresponse_factory: type[aioresponses],
) -> None:
    """Transport failures do not reveal the query string from the upstream exception."""
    with aioresponse_factory() as upstream:
        upstream.get(_USERINFO_URL, exception=error(_USERINFO_URL))
        response = await ownership_client.get(_OWNED_AGENTS, headers={_OPENID_HEADER: _TOKEN})
    assert response.status_code == 503
    assert _TOKEN not in response.text
    assert _TOKEN not in caplog.text
