"""Only the frozen client-session HTTP surface can be called over Olm."""

from __future__ import annotations

import re
from contextlib import ExitStack
from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute, APIWebSocketRoute
from fastapi.testclient import TestClient
from starlette.routing import Mount

from mindroom.api import main
from mindroom.api.app_state import app_state
from mindroom.api.auth import verify_user
from mindroom.api.client_api import create_client_api_app
from mindroom.api.client_sessions import router
from mindroom.api.composer import ComposerLimiter
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.matrix.authenticated_user import AUTHENTICATED_USER_SCOPE_KEY, AuthenticatedMatrixUser
from tests.api.test_plugin_room_agents import ALICE, CAROL, ROOM, _paths, _Room

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.dependencies.models import Dependant
    from starlette.types import ASGIApp, Receive, Scope, Send

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

_ROOM = "/api/rooms/{room_id}"
_AGENT = f"{_ROOM}/agents/{{agent_user_id}}"
_WORKSPACE = f"{_AGENT}/workspace"
EXPECTED_CLIENT_API_OPERATIONS = frozenset(
    {
        ("POST", "/api/call-transcripts/v1/rooms/{room_id}/call"),
        ("POST", "/api/call-transcripts/v1/calls/{call_id}/leave"),
        ("POST", "/api/call-transcripts/v1/calls/{call_id}/pause"),
        ("POST", "/api/call-transcripts/v1/calls/{call_id}/speech"),
        ("GET", "/api/call-transcripts/v1/rooms/{room_id}/call"),
        ("GET", "/api/calls/v1/rooms/{room_id}/agents"),
        ("GET", "/api/dictation/v1/status"),
        ("POST", "/api/dictation/v1/transcribe"),
        ("GET", "/api/composer/v1/status"),
        ("POST", "/api/composer/v1/rewrite"),
        ("GET", f"{_ROOM}/workspaces"),
        ("GET", f"{_WORKSPACE}/folder"),
        ("GET", f"{_WORKSPACE}/file"),
        ("PUT", f"{_WORKSPACE}/file"),
        ("POST", f"{_WORKSPACE}/folder"),
        ("POST", f"{_WORKSPACE}/move"),
        ("DELETE", f"{_WORKSPACE}/entry"),
        ("GET", f"{_AGENT}/profile"),
        ("GET", f"{_ROOM}/triggers"),
        ("PATCH", f"{_ROOM}/triggers/{{trigger_id}}"),
        ("DELETE", f"{_ROOM}/triggers/{{trigger_id}}"),
        ("GET", "/api/client/triggers"),
        ("GET", f"{_ROOM}/terminals"),
        ("POST", f"{_AGENT}/terminals"),
        ("DELETE", f"{_AGENT}/terminals/{{terminal_id}}"),
        ("GET", "/api/plugins"),
    },
)


def _operations(app: FastAPI) -> set[tuple[str, str]]:
    return {
        (method, route.path)
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in route.methods - {"HEAD", "OPTIONS"}
    }


def _uses_dashboard_auth(dependency: Dependant) -> bool:
    return dependency.call is verify_user or any(_uses_dashboard_auth(child) for child in dependency.dependencies)


def test_exact_client_http_surface() -> None:
    """The Olm app is a subset, not a prefix filter or the dashboard app mounted separately."""
    client_app = main.client_api_app
    assert len(client_app.routes) == 26
    assert not any(isinstance(route, (Mount, APIWebSocketRoute)) for route in client_app.routes)
    assert _operations(client_app) == EXPECTED_CLIENT_API_OPERATIONS <= _operations(main.app)
    assert not any(_uses_dashboard_auth(route.dependant) for route in client_app.routes if isinstance(route, APIRoute))
    assert app_state(client_app) is app_state(main.app)
    assert re.fullmatch(r"ep_[0-9a-f]{32}", app_state(client_app).boot_epoch)
    assert app_state(create_client_api_app(FastAPI())).boot_epoch != app_state(client_app).boot_epoch


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/api/rooms/%21r%3Aex/secret-requests/id"),
        ("PUT", "/api/github/token"),
        ("POST", "/api/github/request"),
        ("GET", "/api/plugins/example/hello"),
        ("POST", "/api/client-sessions"),
        ("GET", "/v1/desktop/owned-agents"),
        ("POST", "/api/computers/sessions"),
        ("POST", "/api/config/load"),
        ("GET", "/api/credentials"),
        ("GET", "/api/egress-broker"),
        ("GET", "/api/connections"),
        ("GET", "/api/oauth"),
        ("GET", "/api/health"),
        ("GET", "/api/ready"),
        ("GET", "/api/client/ping"),
        ("GET", "/docs"),
        ("GET", "/openapi.json"),
        ("GET", "/"),
    ],
)
def test_n12_excluded_routes(method: str, path: str) -> None:
    """Even a valid Matrix identity cannot reach routes outside the frozen allowlist."""
    response = _client(main.client_api_app, _identity(ALICE)).request(method, path, follow_redirects=False)
    assert response.status_code == 404
    assert response.headers["cache-control"] == "no-store"


def _identity(user_id: str) -> AuthenticatedMatrixUser:
    return AuthenticatedMatrixUser(user_id, "DEVICE", "curve25519")


def _client(app: ASGIApp, identity: object) -> TestClient:
    async def scoped(scope: Scope, receive: Receive, send: Send) -> None:
        scope[AUTHENTICATED_USER_SCOPE_KEY] = identity
        await app(scope, receive, send)

    return TestClient(scoped)


@pytest.mark.parametrize("forgery", [ALICE, {"user_id": ALICE}])
def test_scope_identity_rejects_non_instances(forgery: object) -> None:
    """Neither an asgi string/dict nor identity-like HTTP headers are accepted."""
    for path in (
        "/api/plugins",
        "/api/client/triggers",
        f"/api/rooms/{ROOM}/triggers",
        f"/api/rooms/{ROOM}/workspaces",
    ):
        assert (
            _client(main.client_api_app, forgery).get(path, headers={AUTHENTICATED_USER_SCOPE_KEY: ALICE}).status_code
            == 401
        )
    assert (
        TestClient(main.client_api_app).get("/api/plugins", headers={AUTHENTICATED_USER_SCOPE_KEY: ALICE}).status_code
        == 401
    )


def test_scope_identity_keeps_route_authorization_and_bearer_revocation(tmp_path: Path) -> None:
    """Olm identifies the same Matrix user; membership, per-agent grants and bearer revocation are unchanged."""
    room = _Room(
        Config(agents={"coder": AgentConfig(display_name="Coder", access=ResponderAccessConfig(users=[ALICE]))}),
        _paths(tmp_path),
        ("coder",),
    )
    app = create_client_api_app(room.app)
    alice = _client(app, _identity(ALICE))
    triggers = f"/api/rooms/{ROOM}/triggers"
    profile = f"/api/rooms/{ROOM}/agents/{room.ids['coder']}/profile"
    assert alice.get("/api/plugins").json()["plugins"] == []
    assert alice.get("/api/client/triggers").status_code == 200
    assert alice.get(triggers).status_code == 200
    assert alice.get(profile).status_code == 200
    assert _client(app, _identity("@absent:localhost")).get(triggers).status_code == 403
    assert _client(app, _identity(CAROL)).get(profile).status_code == 403
    room.app.include_router(router)
    assert _client(room.app, _identity(ALICE)).delete("/api/client-sessions").status_code == 401


def test_scope_identity_still_hits_shared_user_rate_limit(tmp_path: Path) -> None:
    """An Olm caller shares the existing app-local per-user composer limiter with the direct API."""
    room = _Room(Config(administrators=[ALICE]), _paths(tmp_path), ())
    state = app_state(room.app)
    limiter = state.composer_limiter = ComposerLimiter()
    alice = _client(create_client_api_app(room.app), _identity(ALICE))
    with ExitStack() as slots:
        slots.enter_context(limiter.slot(ALICE))
        slots.enter_context(limiter.slot(ALICE))
        response = alice.post("/api/composer/v1/rewrite", json={"mode": "fix", "target_text": "hello"})
    assert response.status_code == 429
    assert response.headers["retry-after"] == "2"
    assert response.headers["cache-control"] == "no-store"
