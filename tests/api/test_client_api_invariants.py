"""Only the built-in client-session surface and admitted plugin HTTP routes can be called over Olm."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from contextlib import ExitStack
from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute, APIWebSocketRoute, iter_route_contexts
from fastapi.testclient import TestClient
from starlette.routing import Mount, Route

from mindroom.api import main
from mindroom.api.app_state import app_state
from mindroom.api.auth import verify_user
from mindroom.api.client_api import create_client_api_app
from mindroom.api.client_sessions import router
from mindroom.api.composer import ComposerLimiter
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.matrix.authenticated_user import AUTHENTICATED_USER_SCOPE_KEY
from tests.api.test_plugin_room_agents import ALICE, CAROL, ROOM, _paths, _Room
from tests.matrix_http_routes_contract import build_matrix_http_routes_contract
from tests.support.matrix_http import matrix_http_client, matrix_identity

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.dependencies.models import Dependant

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
        ("GET", "/api/call-transcripts/v1/destination"),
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
        ("GET", "/api/personal-status"),
        ("PUT", "/api/personal-status"),
        ("DELETE", "/api/personal-status"),
        ("GET", "/api/reminders"),
        ("POST", "/api/reminders"),
        ("PATCH", "/api/reminders/{reminder_id}"),
        ("DELETE", "/api/reminders/{reminder_id}"),
        ("GET", "/api/client/agents"),
        ("GET", "/api/client/codex-usage"),
        ("GET", "/api/client/codex-usage/available"),
        ("GET", "/api/audit/agent-actions"),
        ("GET", "/api/audit/agent-actions/{action_id}"),
        ("GET", "/api/client/triggers"),
        ("GET", f"{_ROOM}/terminals"),
        ("POST", f"{_AGENT}/terminals"),
        ("DELETE", f"{_AGENT}/terminals/{{terminal_id}}"),
        ("GET", "/api/plugins"),
        ("GET", "/api/github/status"),
        ("POST", "/api/github/request"),
    },
)


_PINNED_OPERATIONS = {("POST", f"{_ROOM}/secret-requests/{{request_id}}")}
_RECALL_OPERATIONS = {("GET", "/api/recall/v1/status"), ("POST", "/api/recall/v1/embed")}


def _operations(app: FastAPI) -> set[tuple[str, str]]:
    return {
        (method, route.path)
        for route in iter_route_contexts(app.routes)
        if isinstance(route.original_route, Route) and route.path is not None
        for method in route.methods or ()
        if method != "HEAD" or isinstance(route.original_route, APIRoute) or "GET" not in (route.methods or ())
    }


def _uses_dashboard_auth(dependency: Dependant) -> bool:
    return dependency.call is verify_user or any(_uses_dashboard_auth(child) for child in dependency.dependencies)


def test_exact_client_http_surface() -> None:
    """The Olm app is a subset, not a prefix filter or the dashboard app mounted separately."""
    client_app = main.client_api_app
    routes = list(iter_route_contexts(client_app.routes))
    http_routes = [route for route in routes if isinstance(route.original_route, APIRoute)]
    expected = EXPECTED_CLIENT_API_OPERATIONS | _PINNED_OPERATIONS
    assert len(http_routes) == len(expected)
    assert [route.path for route in routes if isinstance(route.original_route, Mount)] == ["/api/plugins"]
    assert not any(isinstance(route.original_route, APIWebSocketRoute) for route in routes)
    assert {
        route.path
        for route in iter_route_contexts(main.app.routes)
        if isinstance(route.original_route, APIWebSocketRoute)
        and route.path is not None
        and route.path.startswith(("/api/calls/", "/api/rooms/"))
    } == {
        "/api/calls/v1/rooms/{room_id}/agents/{agent_user_id}",
        f"{_WORKSPACE}/changes",
        f"{_AGENT}/terminals/{{terminal_id}}",
    }
    assert len(routes) == len(http_routes) + 1
    direct_operations = _operations(main.app)
    assert _operations(client_app) == expected <= direct_operations
    assert {
        operation for operation in direct_operations if operation[1].startswith("/api/recall/")
    } == _RECALL_OPERATIONS
    assert _operations(client_app).isdisjoint(_RECALL_OPERATIONS)
    assert not any(path.startswith((f"{_ROOM}/files", "/api/sharing")) for _, path in direct_operations)
    assert not any(_uses_dashboard_auth(route.dependant) for route in http_routes)
    assert app_state(client_app) is app_state(main.app)
    assert re.fullmatch(r"ep_[0-9a-f]{32}", app_state(client_app).boot_epoch)
    assert app_state(create_client_api_app(FastAPI())).boot_epoch != app_state(client_app).boot_epoch


def _dependency_calls(dependant: Dependant) -> tuple[object, ...]:
    return (dependant.call, *(_dependency_calls(child) for child in dependant.dependencies))


def test_shared_routes_keep_their_metadata_on_both_surfaces() -> None:
    """Shared operations keep their resolved metadata; device-pinned answers intentionally differ."""
    direct_app, matrix_app = main.app, main.client_api_app
    direct_paths, matrix_paths = direct_app.openapi()["paths"], matrix_app.openapi()["paths"]
    direct_routes = {
        (method, route.path): route
        for route in iter_route_contexts(direct_app.routes)
        if isinstance(route.original_route, APIRoute)
        for method in route.methods or ()
    }
    for route in iter_route_contexts(matrix_app.routes):
        if not isinstance(route.original_route, APIRoute) or route.path is None:
            continue
        for method in route.methods or ():
            operation = (method, route.path)
            if operation not in EXPECTED_CLIENT_API_OPERATIONS:
                continue
            direct = direct_routes[operation]
            assert type(route.original_route) is type(direct.original_route), operation
            assert route.dependant is not None, operation
            assert direct.dependant is not None, operation
            assert _dependency_calls(route.dependant) == _dependency_calls(direct.dependant), operation
            assert matrix_paths[route.path][method.lower()] == direct_paths[route.path][method.lower()], operation


def test_matrix_http_route_contract_cli(tmp_path: Path) -> None:
    """The live exporter writes both complete route surfaces in canonical order."""
    output = tmp_path / "contract" / "routes.json"
    subprocess.run([sys.executable, "-m", "tests.matrix_http_routes_contract", "--output", str(output)], check=True)
    serialized = output.read_text(encoding="utf-8")
    contract = json.loads(serialized)
    assert serialized == json.dumps(contract, indent=2, sort_keys=True) + "\n"
    assert contract["version"] == 1
    assert contract["client_api_mounts"] == ["/api/plugins"]
    generic_operations = _operations(main.client_api_app) - _PINNED_OPERATIONS
    for key, expected in (
        ("client_api_routes", generic_operations),
        ("pinned_device_routes", _PINNED_OPERATIONS),
        ("direct_only_routes", _operations(main.app) - generic_operations),
    ):
        routes = contract[key]
        assert [route["path"] for route in routes] == sorted({path for _, path in expected})
        assert {(method, route["path"]) for route in routes for method in route["methods"]} == expected
        assert all(route["methods"] == sorted(set(route["methods"])) for route in routes)


def test_matrix_http_contract_subtracts_operations_not_paths() -> None:
    """A direct-only method on a shared URL is still exported, including explicitly registered HEAD and OPTIONS."""
    direct_app = FastAPI(openapi_url=None)

    async def status() -> None:
        pass

    direct_app.add_api_route("/api/github/status", status, methods=["GET", "HEAD", "OPTIONS"])
    assert build_matrix_http_routes_contract(direct_app)["direct_only_routes"] == [
        {"methods": ["HEAD", "OPTIONS"], "path": "/api/github/status"},
    ]


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/client-sessions/matrix-devices"),
        ("PUT", "/api/github/token"),
        ("DELETE", "/api/github/token"),
        ("GET", "/api/plugins/example/hello"),
        ("POST", "/api/client-sessions"),
        ("GET", "/v1/desktop/owned-agents"),
        ("POST", "/api/computers/sessions"),
        ("POST", "/api/config/load"),
        ("GET", "/api/credentials"),
        ("GET", "/api/egress-broker"),
        ("GET", "/api/connections"),
        ("GET", "/api/model-accounts"),
        ("POST", "/api/model-accounts/codex/connect"),
        ("POST", "/api/model-accounts/codex/cancel"),
        ("POST", "/api/model-accounts/codex/disconnect"),
        ("GET", "/api/oauth"),
        ("GET", "/api/health"),
        ("GET", "/api/ready"),
        ("GET", "/api/recall/v1/status"),
        ("POST", "/api/recall/v1/embed"),
        ("GET", "/api/client/ping"),
        ("GET", f"/api/rooms/{ROOM}/files/status"),
        ("POST", f"/api/rooms/{ROOM}/files/entries"),
        ("GET", "/docs"),
        ("GET", "/openapi.json"),
        ("GET", "/"),
    ],
)
def test_n12_excluded_routes(method: str, path: str) -> None:
    """Even a valid Matrix identity cannot reach routes outside the client HTTP surface."""
    client = matrix_http_client(main.client_api_app, matrix_identity(ALICE))
    response = client.request(method, path, follow_redirects=False)
    assert response.status_code == 404
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    ("method", "suffix", "status"),
    [("GET", "/status", 404), ("POST", "/upload", 405), ("HEAD", "/entries/entry/raw", 404)],
)
def test_retired_room_file_routes_are_denied_on_direct_http(method: str, suffix: str, status: int) -> None:
    """The dashboard fallback cannot expose the retired JSON or raw-transfer routes."""
    client = matrix_http_client(main.app, matrix_identity(ALICE))
    response = client.request(method, f"/api/rooms/{ROOM}/files{suffix}", follow_redirects=False)
    assert response.status_code == status


def test_github_token_routes_on_main_still_require_bearer_sessions() -> None:
    """Only direct routes handle token changes, and an internal identity alone never authorizes them."""
    client = matrix_http_client(main.app, matrix_identity(ALICE))
    assert client.put("/api/github/token", json={"token": "test-token"}).status_code == 401
    assert client.delete("/api/github/token").status_code == 401
    assert sorted(
        (method, route.path)
        for route in iter_route_contexts(main.app.routes)
        if isinstance(route.original_route, APIRoute) and route.path and route.path.startswith("/api/github/")
        for method in route.methods or ()
    ) == [
        ("DELETE", "/api/github/token"),
        ("GET", "/api/github/status"),
        ("POST", "/api/github/request"),
        ("PUT", "/api/github/token"),
    ]


@pytest.mark.parametrize("forgery", [ALICE, {"user_id": ALICE}])
def test_scope_identity_rejects_non_instances(forgery: object) -> None:
    """Neither an asgi string/dict nor identity-like HTTP headers are accepted."""
    client = matrix_http_client(main.client_api_app, forgery)
    for path in (
        "/api/plugins",
        "/api/github/status",
        "/api/client/triggers",
        f"/api/rooms/{ROOM}/triggers",
        f"/api/rooms/{ROOM}/workspaces",
    ):
        response = client.get(path, headers={AUTHENTICATED_USER_SCOPE_KEY: ALICE})
        assert response.status_code == 401
    assert (
        TestClient(main.client_api_app).get("/api/plugins", headers={AUTHENTICATED_USER_SCOPE_KEY: ALICE}).status_code
        == 401
    )


@pytest.mark.usefixtures("fake_plain_member_reads")
def test_scope_identity_keeps_route_authorization_and_bearer_revocation(tmp_path: Path) -> None:
    """Olm identifies the same Matrix user; membership, per-agent grants and bearer revocation are unchanged."""
    room = _Room(
        Config(agents={"coder": AgentConfig(display_name="Coder", access=ResponderAccessConfig(users=[ALICE]))}),
        _paths(tmp_path),
        ("coder",),
    )
    app = create_client_api_app(room.app)
    alice = matrix_http_client(app, matrix_identity(ALICE))
    triggers = f"/api/rooms/{ROOM}/triggers"
    profile = f"/api/rooms/{ROOM}/agents/{room.ids['coder']}/profile"
    assert alice.get("/api/plugins").json()["plugins"] == []
    assert alice.get("/api/client/triggers").status_code == 200
    assert alice.get(triggers).status_code == 200
    assert alice.get(profile).status_code == 200
    assert matrix_http_client(app, matrix_identity("@absent:localhost")).get(triggers).status_code == 403
    assert matrix_http_client(app, matrix_identity(CAROL)).get(profile).status_code == 403
    room.app.include_router(router)
    assert matrix_http_client(room.app, matrix_identity(ALICE)).delete("/api/client-sessions").status_code == 401


def test_scope_identity_still_hits_shared_user_rate_limit(tmp_path: Path) -> None:
    """An Olm caller shares the existing app-local per-user composer limiter with the direct API."""
    room = _Room(Config(administrators=[ALICE]), _paths(tmp_path), ())
    state = app_state(room.app)
    limiter = state.composer_limiter = ComposerLimiter()
    alice = matrix_http_client(create_client_api_app(room.app), matrix_identity(ALICE))
    with ExitStack() as slots:
        slots.enter_context(limiter.slot(ALICE))
        slots.enter_context(limiter.slot(ALICE))
        response = alice.post("/api/composer/v1/rewrite", json={"mode": "fix", "target_text": "hello"})
    assert response.status_code == 429
    assert response.headers["retry-after"] == "2"
    assert response.headers["cache-control"] == "no-store"
