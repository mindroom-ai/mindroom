"""Plugins serve HTTP routes under /api/plugins/<plugin>/, from whichever plugins are published now."""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, quote, unquote, urlsplit

import aiohttp
import nio
import pytest
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from nio import store as nio_store
from nio.durable import RecordKind, SyncRecord
from starlette.testclient import WebSocketDenialResponse

from mindroom.api import config_lifecycle, main
from mindroom.api.app_state import EmbeddedRuntime, ensure_app_state
from mindroom.api.client_api import create_client_api_app
from mindroom.api.client_sessions import ClientSessionStore, client_session_store
from mindroom.api.listener import serve_listener
from mindroom.api.plugin_routes import FramedWebsocketDenials, mount_plugin_routes
from mindroom.config.main import Config
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import AGENT_AUTHORED_KEY, RuntimePaths, resolve_runtime_paths
from mindroom.http_validation import validation_error_response
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.client_visible_messages import RawRoomEventResponse
from mindroom.matrix.http_receiver import MatrixHttpTarget
from mindroom.matrix.room_membership import invalidate_membership_lookups
from mindroom.matrix_content_keys import EVENT_NONCE_KEY, STREAM_STATUS_KEY
from mindroom.plugin_check import check_plugin
from mindroom.plugin_testing import load_plugin
from mindroom.tool_system import plugins as plugins_module
from mindroom.tool_system.plugin_imports import PLUGIN_API_VERSION, PluginValidationError
from mindroom.tool_system.plugins import (
    config_plugins,
    dispose_plugins,
    prepare_plugins,
    publish_plugins,
    refresh_plugins,
)
from mindroom.tool_system.registry import ToolMetadataValidationError
from tests.matrix.http_receiver_support import EPOCH, make_bot
from tests.matrix.http_wire_fixtures import GET_REQUEST
from tests.memory_plugin_support import PROVIDER_SOURCE
from tests.runtime_fixture_helpers import bind_runtime_paths, readable_text_sidecar
from tests.support.matrix_http import matrix_http_client, matrix_identity
from tests.support.plugins import publish_test_plugins
from tests.test_plugins import _bump_mtime

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.tool_system.plugins import ConfigPlugins

ROOM = "!room:example.org"
ALICE = "@alice:example.org"

ROUTES = """
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from mindroom.plugin_http import ClientUser, require_platform_administrator, require_room_member

router = APIRouter()


class Echo(BaseModel):
    text: str


@router.get("/ping")
async def ping() -> dict:
    return {"pong": True}


@router.post("/echo")
async def echo(body: Echo) -> dict:
    return {"echo": body.text}


@router.get("/boom")
async def boom() -> dict:
    raise RuntimeError("plugin secret in a traceback")


@router.get("/where")
async def where(request: Request) -> dict:
    return {"url_path": request.url.path, "root_path": request.scope["root_path"]}


@router.get("/items/{item_id}", name="plugin_item")
async def item(item_id: str) -> dict:
    return {"item": item_id}


@router.get("/link")
async def link(request: Request) -> dict:
    return {"url": str(request.url_for("plugin_item", item_id="123"))}


@router.get("/rooms/{room_id}/me")
async def me(user: Annotated[ClientUser, Depends(require_room_member)]) -> dict:
    return {"user_id": user.user_id}


@router.get("/rooms/{room_id}/topic")
async def topic(room_id: str, request: Request) -> dict:
    user = await require_room_member(request, room_id)
    return {"user_id": user.user_id, "room_id": room_id}


@router.get("/rooms/{room_id}/secret", dependencies=[Depends(require_room_member)])
async def secret(room_id: str) -> dict:
    return {"secret": room_id}


@router.get("/me")
async def me_without_room(user: Annotated[ClientUser, Depends(require_room_member)]) -> dict:
    return {"user_id": user.user_id}


@router.get("/admin")
async def admin(user: Annotated[ClientUser, Depends(require_platform_administrator)]) -> dict:
    return {"user_id": user.user_id}
"""

# FastAPI refuses a route at "" only as a router is included in an app, which MindRoom does as the plugin loads.
EMPTY_PATH_ROUTES = f"""{ROUTES}

@router.get("")
async def root() -> dict:
    return {{"root": True}}
"""

STREAM_ROUTES = """
from fastapi import APIRouter, WebSocket

from mindroom.plugin_http import client_stream

router = APIRouter()


@router.websocket("/stream")
async def stream(websocket: WebSocket) -> None:
    async with client_stream(websocket):
        await websocket.send_text("hello")
"""


MATRIX_ROUTES = """
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Header, HTTPException, Request, WebSocket
from fastapi.routing import APIRoute
from starlette.datastructures import Headers
from starlette.routing import Match

from mindroom.api.auth import verify_user
from mindroom.plugin_http import (
    ClientUser, RoomMessenger, RoomReader, plugin_context, require_client_user,
    require_platform_administrator, require_room_member, require_room_messenger, require_room_reader,
)
from mindroom.tool_system.plugins import PluginInactiveError

router = APIRouter()
room = APIRouter(prefix="/rooms/{room_id}", dependencies=[Depends(require_room_member)])


class MarkedRoute(APIRoute):
    def matches(self, scope):
        if Headers(scope=scope).get("x-omit-plugin-route") == "yes":
            return Match.NONE, {}
        match, child_scope = super().matches(scope)
        if match == Match.FULL:
            child_scope["plugin_matched"] = True
        return match, child_scope

    async def handle(self, scope, receive, send):
        scope["plugin_handled"] = True
        await super().handle(scope, receive, send)


sub_router = APIRouter(
    prefix="/sub", dependencies=[Depends(require_client_user)], form_limits={"max_fields": 1}, route_class=MarkedRoute,
)


@sub_router.get("/marked/{number}")
async def marked(request: Request, number: int) -> dict:
    return {"matched": request.scope.get("plugin_matched"), "handled": request.scope.get("plugin_handled"), "number": number}


@sub_router.get("/jobs/admin", dependencies=[Depends(require_platform_administrator)])
async def admin_job() -> str:
    return "admin"


@sub_router.get("/jobs/{job_id}")
async def sub_job(job_id: str) -> str:
    return job_id


@sub_router.post("/form")
async def sub_form(text: Annotated[str, Form()]) -> str:
    return text


router.include_router(sub_router, prefix="/nested", max_body_size=512)


@router.get("/client/{number}")
async def client(request: Request, number: int, user: Annotated[ClientUser, Depends(require_client_user)]) -> dict:
    context = plugin_context(request)
    return {"app": request.app.title, "plugin": context.plugin_name, "user": user.user_id, "number": number}


async def wrapped(user: Annotated[ClientUser, Depends(require_client_user)]) -> ClientUser:
    return user


@router.get("/wrapped")
async def client_wrapper(user: Annotated[ClientUser, Depends(wrapped)]) -> str:
    return user.user_id


@room.get("/joined")
async def joined(room_id: str) -> str:
    return room_id


router.include_router(room)


@router.get("/rooms/{room_id}/reader")
async def read(reader: Annotated[RoomReader, Depends(require_room_reader)]) -> dict:
    return dict(reader.members)


@router.get("/rooms/{room_id}/messenger")
async def messenger(messenger: Annotated[RoomMessenger, Depends(require_room_messenger)]) -> str:
    return messenger.user.user_id


@router.get("/inactive", dependencies=[Depends(require_client_user)])
async def inactive(request: Request) -> None:
    raise PluginInactiveError(plugin_context(request).plugin_name)


async def custom_auth(x_identity: Annotated[str | None, Header()] = None) -> None:
    if x_identity is None:
        raise HTTPException(401)


async def dashboard(_: Annotated[object, Depends(verify_user)]) -> None:
    pass


@router.get("/public")
@router.get("/custom", dependencies=[Depends(custom_auth)])
@router.get("/admin-only", dependencies=[Depends(require_platform_administrator)])
@router.get("/admin", dependencies=[Depends(require_platform_administrator), Depends(require_client_user)])
@router.get("/dashboard", dependencies=[Depends(require_client_user), Depends(dashboard)])
@router.get("/jobs/latest", dependencies=[Depends(require_platform_administrator)])
@router.post("/preferences", dependencies=[Depends(require_platform_administrator)])
async def excluded() -> str:
    return "direct only"


@router.get("/jobs/{job_id}", dependencies=[Depends(require_client_user)])
async def job(job_id: str) -> str:
    return job_id


@router.get("/preferences", dependencies=[Depends(require_client_user)])
async def preferences() -> dict:
    return {}


@router.get("/stream-link", dependencies=[Depends(require_client_user)])
async def stream_link(request: Request) -> str:
    return str(request.url_for("stream"))


@router.websocket("/stream", dependencies=[Depends(require_client_user)])
async def stream(websocket: WebSocket) -> None:
    await websocket.accept()
"""


TOOLS = """
from mindroom.plugin_api import Toolkit

from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess
from mindroom.tool_system.registration import register_tool_with_metadata


class DemoTool(Toolkit):
    def __init__(self) -> None:
        super().__init__(name="demo", tools=[])


@register_tool_with_metadata(
    name="demo_routes_tool",
    display_name="Demo",
    description="A tool beside the plugin's routes",
    file_access=ToolFileAccess.NONE,
    category=ToolCategory.DEVELOPMENT,
)
def demo_tools():
    return DemoTool
"""


def _write_plugin(
    tmp_path: Path,
    routes_source: str | None,
    *,
    name: str = "demo",
    tools_source: str | None = None,
    **manifest_fields: str,
) -> Path:
    """Write plugin ``name`` under ``tmp_path/plugins`` with the modules and manifest fields given; return its root."""
    root = tmp_path / "plugins" / name
    root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, str] = {"name": name, **manifest_fields}
    for kind, source in (("routes", routes_source), ("tools", tools_source)):
        if source is not None:
            manifest[f"{kind}_module"] = f"{kind}.py"
            (root / f"{kind}.py").write_text(source, encoding="utf-8")
    (root / "mindroom.plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _config(tmp_path: Path, *names: str) -> tuple[Config, RuntimePaths]:
    """Return a config naming the plugins ``names`` under ``tmp_path/plugins``, bound to its runtime paths."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "mindroom_data",
        process_env={"MATRIX_HOMESERVER": "https://example.org", "MINDROOM_NAMESPACE": ""},
    )
    config = bind_runtime_paths(Config(plugins=[f"./plugins/{name}" for name in names or ("demo",)]), runtime_paths)
    return config, runtime_paths


def _api_state(config: Config | None, runtime_paths: RuntimePaths) -> config_lifecycle.ApiState:
    return config_lifecycle.ApiState(
        threading.Lock(),
        config_lifecycle.ApiSnapshot(1, runtime_paths, runtime_config=config),
    )


def _app(config: Config | None, runtime_paths: RuntimePaths) -> FastAPI:
    """Return an API app serving ``config`` with the plugin routes mounted, answering errors as the main app does."""
    app = FastAPI(exception_handlers={RequestValidationError: validation_error_response})
    app.add_middleware(FramedWebsocketDenials)
    ensure_app_state(app).api_state = _api_state(config, runtime_paths)
    mount_plugin_routes(app)
    return app


def _published_client(tmp_path: Path, routes_source: str = ROUTES) -> tuple[FastAPI, TestClient]:
    _write_plugin(tmp_path, routes_source)
    config, runtime_paths = _config(tmp_path)
    publish_test_plugins(config, runtime_paths)
    app = _app(config, runtime_paths)
    return app, TestClient(app)


def test_plugin_get_route_served(tmp_path: Path) -> None:
    """A GET route of the plugin's router answers under the plugin's name."""
    _, client = _published_client(tmp_path)

    response = client.get("/api/plugins/demo/ping")

    assert response.status_code == 200
    assert response.json() == {"pong": True}


def test_plugin_post_route_served(tmp_path: Path) -> None:
    """A POST route gets its JSON body."""
    _, client = _published_client(tmp_path)

    response = client.post("/api/plugins/demo/echo", json={"text": "hi"})

    assert response.status_code == 200
    assert response.json() == {"echo": "hi"}


def test_plugin_validation_errors_leave_out_input(tmp_path: Path) -> None:
    """A rejected body is answered like the main API's, without echoing the rejected value."""
    _, client = _published_client(tmp_path)

    response = client.post("/api/plugins/demo/echo", json={"text": ["secret"]})

    assert response.status_code == 422
    assert "secret" not in response.text
    assert all("input" not in error for error in response.json()["detail"])


def test_plugin_route_sees_its_mount_path(tmp_path: Path) -> None:
    """Inside a plugin route the URL is the full one and the root path ends at the plugin's name."""
    _, client = _published_client(tmp_path)

    response = client.get("/api/plugins/demo/where")

    assert response.json() == {"url_path": "/api/plugins/demo/where", "root_path": "/api/plugins/demo"}


def test_unknown_plugin_404(tmp_path: Path) -> None:
    """A plugin that is not loaded, that has no routes, or a path its router lacks answers 404, to a websocket too."""
    _write_plugin(tmp_path, ROUTES)
    _write_plugin(tmp_path, None, name="plain")
    config, runtime_paths = _config(tmp_path, "demo", "plain")
    publish_test_plugins(config, runtime_paths)
    client = TestClient(_app(config, runtime_paths))

    for path in ("/api/plugins/nope/ping", "/api/plugins/plain/ping", "/api/plugins/", "/api/plugins/demo/nope"):
        response = client.get(path)
        assert response.status_code == 404, path
        assert response.json() == {"detail": "Not Found"}, path
    with pytest.raises(WebSocketDenialResponse) as denied, client.websocket_connect("/api/plugins/nope/ws"):
        pass
    assert denied.value.status_code == 404
    assert denied.value.json() == {"detail": "Not Found"}


def _signed_in(app: FastAPI, user_id: str = ALICE) -> dict[str, str]:
    return {"Authorization": f"Bearer {client_session_store(app).create(user_id).token}"}


def _server_plugin_api() -> str:
    major, minor = PLUGIN_API_VERSION
    return f"{major}.{minor}"


def test_plugin_list_names_each_enabled_plugin_that_loaded_with_the_api_it_needs(tmp_path: Path) -> None:
    """A signed-in client gets the enabled plugins that loaded, in config order, with the plugin API each needs only.

    A disabled plugin and one that failed to load are left out, and nothing names a path, a setting, or an error.
    """
    _write_plugin(tmp_path, ROUTES, mindroom_plugin_api="1.0")
    _write_plugin(tmp_path, None, name="plain")
    _write_plugin(tmp_path, None, name="off", mindroom_plugin_api="1.0")
    _write_plugin(tmp_path, None, name="broken", tools_source="raise RuntimeError('broken secret')\n")
    _, runtime_paths = _config(tmp_path)
    entries = [
        {"path": "./plugins/broken", "settings": {"api_key": "setting secret"}},
        "./plugins/plain",
        {"path": "./plugins/off", "enabled": False},
        {"path": "./plugins/demo", "settings": {"api_key": "setting secret"}},
    ]
    config = validate_config_with_runtime({"plugins": entries}, runtime_paths, tolerate_plugin_load_errors=True)
    generation = prepare_plugins(config, runtime_paths)
    assert [skipped.path for skipped in generation.skipped] == ["./plugins/broken"]
    publish_plugins(generation)
    app = _app(config, runtime_paths)

    response = TestClient(app).get("/api/plugins", headers=_signed_in(app))

    assert response.status_code == 200
    assert response.json() == {
        "plugin_api_version": _server_plugin_api(),
        "plugins": [
            {"name": "plain", "mindroom_plugin_api": None},
            {"name": "demo", "mindroom_plugin_api": "1.0"},
        ],
    }


def test_plugin_list_needs_a_client_session(tmp_path: Path) -> None:
    """Without a live client session the list answers 401 and names no plugin."""
    _, client = _published_client(tmp_path)

    for headers in ({}, {"Authorization": "Bearer nope"}, {"Authorization": "Basic abc"}):
        response = client.get("/api/plugins", headers=headers)
        assert (response.status_code, response.json()) == (
            401,
            {"detail": "Missing, invalid or expired client session."},
        ), headers


def test_plugin_list_is_empty_before_a_config_loads(tmp_path: Path) -> None:
    """Before any config has loaded, the list names no plugin and no plugin route answers."""
    _write_plugin(tmp_path, ROUTES)
    config, runtime_paths = _config(tmp_path)
    publish_test_plugins(config, runtime_paths)
    app = _app(None, runtime_paths)
    client = TestClient(app)

    assert client.get("/api/plugins", headers=_signed_in(app)).json() == {
        "plugin_api_version": _server_plugin_api(),
        "plugins": [],
    }
    assert client.get("/api/plugins/demo/ping").status_code == 404


def test_plugin_list_follows_a_reload(tmp_path: Path) -> None:
    """After a reload the list names the plugins published now, with the plugin API their manifests need now."""
    _write_plugin(tmp_path, ROUTES)
    config, runtime_paths = _config(tmp_path)
    publish_test_plugins(config, runtime_paths)
    app = _app(config, runtime_paths)
    client = TestClient(app)
    headers = _signed_in(app)
    assert client.get("/api/plugins", headers=headers).json()["plugins"] == [
        {"name": "demo", "mindroom_plugin_api": None},
    ]

    _write_plugin(tmp_path, ROUTES, mindroom_plugin_api="1.0")
    publish_test_plugins(config, runtime_paths)

    assert client.get("/api/plugins", headers=headers).json()["plugins"] == [
        {"name": "demo", "mindroom_plugin_api": "1.0"},
    ]


def test_raising_route_answers_an_opaque_500_and_the_app_keeps_serving(tmp_path: Path) -> None:
    """A plugin route that raises gives a 500 that names nothing of the error, and the next request is served."""
    app, _ = _published_client(tmp_path)
    client = TestClient(app, raise_server_exceptions=False)

    response = client.get("/api/plugins/demo/boom")

    assert response.status_code == 500
    assert response.text == "Internal Server Error"
    assert client.get("/api/plugins/demo/ping").json() == {"pong": True}


@pytest.mark.parametrize(
    ("routes_source", "error"),
    [
        ("ROUTER = None\n", r"Plugin routes module must define router: APIRouter"),
        (EMPTY_PATH_ROUTES, r"Plugin router cannot be served: Prefix and path cannot be both empty"),
    ],
    ids=["no-router", "empty-path"],
)
def test_unservable_routes_module_costs_only_the_routes(tmp_path: Path, routes_source: str, error: str) -> None:
    """A router that can't be served costs a reload only the plugin's routes, and the plugin check fails it."""
    root = _write_plugin(tmp_path, ROUTES, tools_source=TOOLS)
    config, runtime_paths = _config(tmp_path)
    publish_test_plugins(config, runtime_paths)
    client = TestClient(_app(config, runtime_paths))
    assert client.get("/api/plugins/demo/ping").status_code == 200

    _write_plugin(tmp_path, routes_source, tools_source=TOOLS)
    [plugin] = publish_test_plugins(config, runtime_paths).loaded_plugins

    assert (set(plugin.tools), plugin.routes_app) == ({"demo_routes_tool"}, None)
    assert client.get("/api/plugins/demo/ping").status_code == 404
    with pytest.raises(PluginValidationError, match=error):
        check_plugin(root)


def test_reload_serves_new_router(tmp_path: Path) -> None:
    """After the plugin is published again, the same app serves the new router's code."""
    _write_plugin(tmp_path, ROUTES)
    config, runtime_paths = _config(tmp_path)
    publish_test_plugins(config, runtime_paths)
    client = TestClient(_app(config, runtime_paths))
    assert client.get("/api/plugins/demo/ping").json() == {"pong": True}

    _write_plugin(tmp_path, ROUTES.replace('{"pong": True}', '{"pong": 2}'))
    publish_test_plugins(config, runtime_paths)

    assert client.get("/api/plugins/demo/ping").json() == {"pong": 2}


@pytest.fixture
def plugin_api_app(tmp_path: Path) -> FastAPI:
    """Publish one mixed-auth router, a WebSocket-only plugin and an origin-only plugin."""
    _write_plugin(tmp_path, MATRIX_ROUTES)
    _write_plugin(tmp_path, STREAM_ROUTES, name="websocket")
    origin = _write_plugin(tmp_path, None, name="origin", origin_module="origin.py")
    (origin / "origin.py").write_text(MATRIX_ROUTES, encoding="utf-8")
    config, paths = _config(tmp_path, "demo", "websocket", "origin")
    publish_test_plugins(config, paths)
    api_app = _app(config, paths)

    async def room_members(room_id: str) -> dict[str, str]:
        return {ALICE: "Alice"} if room_id == ROOM else {}

    state = ensure_app_state(api_app)
    state.room_members = room_members
    # Binding a reader requires these callbacks, but creating it must not read more than membership.
    state.room_power_state = state.room_direct = state.room_history = AsyncMock(side_effect=AssertionError)
    return api_app


@pytest.fixture
def matrix_plugin_app(plugin_api_app: FastAPI) -> FastAPI:
    """Serve the same plugin publication on the Matrix client surface."""
    return create_client_api_app(plugin_api_app)


def test_nested_custom_route_dispatch_matches_direct_http(plugin_api_app: FastAPI, matrix_plugin_app: FastAPI) -> None:
    """Matrix invokes both custom dispatch hooks with the resolved prefix, params, and auth dependencies."""
    path = "/api/plugins/demo/nested/sub/marked/7"
    for app in (plugin_api_app, matrix_plugin_app):
        alice = matrix_http_client(app, matrix_identity(ALICE))
        assert alice.get(path).json() == {"matched": True, "handled": True, "number": 7}
        assert alice.get(path, headers={"x-omit-plugin-route": "yes"}).status_code == 404
        assert TestClient(app).get(path).status_code == 401


def test_matrix_http_admits_client_dependencies(matrix_plugin_app: FastAPI) -> None:
    """Resolved router and wrapper dependencies work on the Matrix app and enforce normal user and room checks."""
    alice = matrix_http_client(matrix_plugin_app, matrix_identity(ALICE))
    absent = matrix_http_client(matrix_plugin_app, matrix_identity("@absent:example.org"))
    anonymous = TestClient(matrix_plugin_app)
    base = "/api/plugins/demo"
    room = quote(ROOM, safe="")
    for path, expected in {
        "client/3": {"app": matrix_plugin_app.title, "plugin": "demo", "user": ALICE, "number": 3},
        "wrapped": ALICE,
        "nested/sub/jobs/42": "42",
        f"rooms/{room}/joined": ROOM,
        f"rooms/{room}/reader": {ALICE: "Alice"},
        f"rooms/{room}/messenger": ALICE,
    }.items():
        url = f"{base}/{path}"
        response = alice.get(url)
        assert response.status_code == 200, (path, response.text)
        assert response.json() == expected
        assert response.headers["cache-control"] == "no-store"
        assert anonymous.get(url).status_code == 401
        if path.startswith("rooms/"):
            assert absent.get(url).status_code == 403

    invalid = alice.get(f"{base}/client/not-an-int")
    assert invalid.status_code == 422
    assert "input" not in invalid.json()["detail"][0]
    inactive = alice.get(f"{base}/inactive")
    assert inactive.status_code == 503
    assert "'demo' is not active" in inactive.json()["detail"]


def test_matrix_http_hides_excluded_plugin_routes(matrix_plugin_app: FastAPI) -> None:
    """Only admitted HTTP routes are dispatched, even in a plugin with working client routes."""
    alice = matrix_http_client(matrix_plugin_app, matrix_identity(ALICE))
    for path in (
        "demo/public",
        "demo/custom",
        "demo/admin-only",
        "demo/admin",
        "demo/dashboard",
        "demo/stream",
        "websocket/stream",
        "origin/client/3",
        "missing/wrapped",
    ):
        response = alice.get(f"/api/plugins/{path}", follow_redirects=False)
        assert response.status_code == 404, (path, response.text)
        assert response.json() == {"detail": "Not Found"}
        assert response.headers["cache-control"] == "no-store"
    with pytest.raises(WebSocketDenialResponse) as denied, alice.websocket_connect("/api/plugins/demo/stream"):
        pytest.fail("The Matrix HTTP plugin mount accepted a websocket")
    assert denied.value.status_code == 404
    assert denied.value.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "jobs/latest"), ("POST", "preferences"), ("GET", "nested/sub/jobs/admin")],
)
def test_matrix_http_rejects_excluded_full_matches(matrix_plugin_app: FastAPI, method: str, path: str) -> None:
    """The first full match determines whether to deny, even if another route matches the path."""
    alice = matrix_http_client(matrix_plugin_app, matrix_identity(ALICE))
    response = alice.request(method, f"/api/plugins/demo/{path}")
    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}
    assert response.headers["cache-control"] == "no-store"


def test_matrix_http_enforces_nested_plugin_body_and_form_limits(matrix_plugin_app: FastAPI) -> None:
    """Resolved nested routes keep both the inclusion body cap and the sub-router's form parsing defaults."""
    alice = matrix_http_client(matrix_plugin_app, matrix_identity(ALICE))
    path = "/api/plugins/demo/nested/sub/form"
    assert alice.post(path, files={"text": (None, "hello")}).json() == "hello"
    too_many_fields = alice.post(path, files={"text": (None, "hello"), "extra": (None, "field")})
    assert too_many_fields.status_code == 400
    assert "Too many fields" in too_many_fields.json()["detail"]
    assert alice.post(path, data={"text": "x" * 512}).status_code == 413


def test_matrix_http_keeps_admitted_matches_and_url_lookup(matrix_plugin_app: FastAPI) -> None:
    """An excluded route cannot hide an admitted method or break URL lookup for direct-only companions."""
    alice = matrix_http_client(matrix_plugin_app, matrix_identity(ALICE))
    base = "/api/plugins/demo"
    assert alice.get(f"{base}/jobs/123").json() == "123"
    assert alice.get(f"{base}/preferences").json() == {}
    wrong_method = alice.patch(f"{base}/preferences")
    assert wrong_method.status_code == 405
    assert wrong_method.headers["allow"] == "GET"
    assert alice.get(f"{base}/stream-link").json() == "ws://testserver/api/plugins/demo/stream"
    assert alice.get(f"{base}/admin-only/", follow_redirects=False).status_code == 404
    assert alice.get(f"{base}/preferences/", follow_redirects=False).status_code == 404


@pytest.mark.asyncio
async def test_matrix_carrier_dispatches_plugin_route(matrix_plugin_app: FastAPI) -> None:
    """A real receiver passes the authenticated Matrix user to a dynamically published route."""
    paths = config_lifecycle.require_api_state(matrix_plugin_app).snapshot.runtime_paths
    bot = make_bot(MatrixHttpTarget(matrix_plugin_app, EPOCH), paths, user=ALICE)
    await bot.receive({**GET_REQUEST, "path": "/api/plugins/demo/wrapped"})
    reply = bot.reply()
    assert reply["status"] == 200
    assert json.loads(base64.b64decode(reply["body_b64"])) == ALICE


def test_matrix_http_plugin_routes_follow_reload(matrix_plugin_app: FastAPI, tmp_path: Path) -> None:
    """A cached subset from the previous publication neither serves old routes nor hides new ones."""
    alice = matrix_http_client(matrix_plugin_app, matrix_identity(ALICE))
    base = "/api/plugins/demo"
    assert alice.get(f"{base}/wrapped").json() == ALICE
    assert alice.get(f"{base}/reloaded").status_code == 404

    _write_plugin(tmp_path, MATRIX_ROUTES.replace('"/wrapped"', '"/reloaded"'))
    snapshot = config_lifecycle.require_api_state(matrix_plugin_app).snapshot
    assert snapshot.runtime_config is not None
    publish_test_plugins(snapshot.runtime_config, snapshot.runtime_paths)

    removed = alice.get(f"{base}/wrapped")
    assert removed.status_code == 404
    assert removed.json() == {"detail": "Not Found"}
    assert removed.headers["cache-control"] == "no-store"
    assert alice.get(f"{base}/reloaded").json() == ALICE


def test_plugin_route_generates_urls_to_its_own_routes(tmp_path: Path) -> None:
    """``request.url_for`` in a plugin route finds the plugin's own routes under its mount path, after a reload too.

    Behind a proxy that serves MindRoom under a root path, the URL keeps that path.
    """
    _write_plugin(tmp_path, ROUTES)
    config, runtime_paths = _config(tmp_path)
    publish_test_plugins(config, runtime_paths)
    app = _app(config, runtime_paths)
    client = TestClient(app)
    assert client.get("/api/plugins/demo/link").json() == {"url": "http://testserver/api/plugins/demo/items/123"}

    _write_plugin(tmp_path, ROUTES.replace('"/items/{item_id}"', '"/things/{item_id}"'))
    publish_test_plugins(config, runtime_paths)

    assert client.get("/api/plugins/demo/link").json() == {"url": "http://testserver/api/plugins/demo/things/123"}
    proxied = TestClient(app, root_path="/mindroom").get("/mindroom/api/plugins/demo/link")
    assert proxied.json() == {"url": "http://testserver/mindroom/api/plugins/demo/things/123"}


def test_worker_load_skips_routes_module(tmp_path: Path) -> None:
    """A worker's load never imports the routes module, which the primary's load does."""
    _write_plugin(tmp_path, "raise RuntimeError('routes module imported')\n")
    config, runtime_paths = _config(tmp_path)

    [plugin] = refresh_plugins(config, runtime_paths).loaded_plugins

    assert (plugin.name, plugin.routes_app) == ("demo", None)
    generation = prepare_plugins(config, runtime_paths)
    dispose_plugins(generation)
    [plugin] = generation.plugins.values()
    assert "routes module imported" in str(plugin.routes_error)


def test_worker_refresh_preserves_primary_routes(tmp_path: Path) -> None:
    """A worker refresh in the primary process must not replace its published router."""
    _write_plugin(tmp_path, ROUTES)
    config, paths = _config(tmp_path)
    before = publish_test_plugins(config, paths)
    [primary] = before.loaded_plugins
    client = TestClient(_app(config, paths))
    assert before.generation.primary_owned
    assert client.get("/api/plugins/demo/ping").status_code == 200

    refreshed = refresh_plugins(config, paths)

    assert client.get("/api/plugins/demo/ping").status_code == 200
    assert refreshed.loaded_plugins[0].routes_app is primary.routes_app
    assert plugins_module._PUBLISHED.primary_owned


def _write_routes_with_memory(tmp_path: Path) -> Path:
    root = _write_plugin(tmp_path, ROUTES, tools_source=TOOLS, memory_module="memory.py")
    (root / "memory.py").write_text(PROVIDER_SOURCE, encoding="utf-8")
    return root


def _assert_primary_routes_and_memory_preserved(
    before: ConfigPlugins,
    refreshed: ConfigPlugins,
    client: TestClient,
) -> None:
    [primary] = before.loaded_plugins
    assert refreshed.generation is plugins_module._PUBLISHED
    assert refreshed.generation.primary_owned
    assert refreshed.generation.memory is before.generation.memory
    assert refreshed.generation.plugins[primary.root].routes_app is primary.routes_app
    assert refreshed.memory_factories() == before.memory_factories()
    assert all(sys.modules.get(name) is module for name, module in before.generation.modules.items())
    assert client.get("/api/plugins/demo/ping").status_code == 200


@pytest.mark.parametrize("edit", ["unchanged", "tools", "manifest"])
def test_worker_refresh_preserves_primary_routes_and_memory(tmp_path: Path, edit: str) -> None:
    """Only a primary reload may replace primary plugins, even when worker refresh sees changed or broken files."""
    root = _write_routes_with_memory(tmp_path)
    with load_plugin(root, tmp_path / "runtime", config={"memory": {"backend": "plugin:demo"}}) as loaded:
        config, paths = loaded.config, loaded.runtime_paths
        client = loaded.client()
        before = config_plugins(config, paths)
        assert before.generation.primary_owned
        assert before.generation.memory is not None
        assert before.memory_factories().keys() == {"demo"}
        assert client.get("/api/plugins/demo/ping").status_code == 200

        if edit != "unchanged":
            changed_file = root / ("tools.py" if edit == "tools" else "mindroom.plugin.json")
            changed_file.write_text(f"{TOOLS}\n# edited\n" if edit == "tools" else "{", encoding="utf-8")
            _bump_mtime(changed_file)

        _assert_primary_routes_and_memory_preserved(before, refresh_plugins(config, paths), client)


def test_worker_refresh_adds_and_reloads_worker_plugin_alongside_primary(tmp_path: Path) -> None:
    """Adding, reloading and dropping a worker-only plugin does not affect the primary's routes or memory."""
    root = _write_routes_with_memory(tmp_path)
    with load_plugin(root, tmp_path / "runtime", config={"memory": {"backend": "plugin:demo"}}) as loaded:
        paths = loaded.runtime_paths
        before = config_plugins(loaded.config, paths)
        assert before.generation.memory is not None
        client = loaded.client()
        assert client.get("/api/plugins/demo/ping").status_code == 200
        fail_if_imported = "raise AssertionError('imported a primary-only module')\n"
        worker_root = _write_plugin(
            tmp_path,
            fail_if_imported,
            name="worker",
            tools_source=TOOLS.replace("demo_routes_tool", "worker_tool"),
            memory_module="memory.py",
        )
        (worker_root / "memory.py").write_text(fail_if_imported, encoding="utf-8")
        worker_config = Config(plugins=[str(root), str(worker_root)])

        refreshed = refresh_plugins(worker_config, paths)
        _, worker = refreshed.loaded_plugins
        assert (worker.name, set(worker.tools)) == ("worker", {"worker_tool"})
        assert worker.routes_app is None
        assert worker.routes_error is None
        assert worker.memory_factory is None
        _assert_primary_routes_and_memory_preserved(before, refreshed, client)

        tools_path = worker_root / "tools.py"
        tools_path.write_text(TOOLS.replace("demo_routes_tool", "worker_tool_v2"), encoding="utf-8")
        _bump_mtime(tools_path)
        refreshed = refresh_plugins(worker_config, paths)
        assert set(refreshed.loaded_plugins[1].tools) == {"worker_tool_v2"}
        _assert_primary_routes_and_memory_preserved(before, refreshed, client)

        tools_path.write_text(fail_if_imported, encoding="utf-8")
        _bump_mtime(tools_path)
        refreshed = refresh_plugins(worker_config, paths)
        assert [plugin.name for plugin in refreshed.loaded_plugins] == ["demo"]
        _assert_primary_routes_and_memory_preserved(before, refreshed, client)


@pytest.mark.parametrize("edit", ["renamed", "broken"])
@pytest.mark.parametrize("worker_name", ["demo", "worker"])
def test_worker_refresh_rejects_collisions_with_the_live_primary(tmp_path: Path, edit: str, worker_name: str) -> None:
    """The primary's published name and tools participate in worker validation even if its manifest changed."""
    root = _write_plugin(tmp_path, ROUTES, tools_source=TOOLS)
    config, paths = _config(tmp_path, "demo")
    before = publish_test_plugins(config, paths)
    manifest = root / "mindroom.plugin.json"
    edited_manifest = manifest.read_text().replace('"demo"', '"renamed"') if edit == "renamed" else "{"
    manifest.write_text(edited_manifest, encoding="utf-8")
    _bump_mtime(manifest)

    worker_root = _write_plugin(tmp_path / "other", None, name=worker_name, tools_source=TOOLS)
    requested = Config(plugins=[str(root), str(worker_root)])
    if worker_name == "demo":
        with pytest.raises(PluginValidationError, match="Duplicate plugin manifest names configured: demo:"):
            refresh_plugins(requested, paths)
    else:
        with pytest.raises(ToolMetadataValidationError, match="conflicts between plugins 'demo' and 'worker'"):
            refresh_plugins(requested, paths)

    assert config_plugins(config, paths).generation is before.generation
    assert all(sys.modules.get(name) is module for name, module in before.generation.modules.items())
    assert TestClient(_app(config, paths)).get("/api/plugins/demo/ping").status_code == 200


def test_worker_refresh_ignores_a_live_primarys_new_manifest_name(tmp_path: Path) -> None:
    """A name written to disk is not reserved by the primary until it is reloaded."""
    root = _write_plugin(tmp_path, ROUTES)
    config, paths = _config(tmp_path, "demo")
    before = publish_test_plugins(config, paths)
    manifest = root / "mindroom.plugin.json"
    manifest.write_text(manifest.read_text().replace('"demo"', '"renamed"'), encoding="utf-8")
    _bump_mtime(manifest)

    worker_root = _write_plugin(tmp_path, None, name="renamed", tools_source=TOOLS)
    refreshed = refresh_plugins(Config(plugins=[str(root), str(worker_root)]), paths)

    assert [plugin.name for plugin in refreshed.loaded_plugins] == ["demo", "renamed"]
    assert refreshed.loaded_plugins[0] is before.loaded_plugins[0]


def test_worker_refresh_reads_a_changed_plugin_api_need(tmp_path: Path) -> None:
    """A worker's refresh keeps a plugin's unchanged modules but takes the plugin API its manifest needs now."""
    root = _write_plugin(tmp_path, None, tools_source=TOOLS)
    config, runtime_paths = _config(tmp_path)
    before = dict(refresh_plugins(config, runtime_paths).generation.modules)

    manifest_path = root / "mindroom.plugin.json"
    manifest = {"name": "demo", "tools_module": "tools.py", "mindroom_plugin_api": "1.0"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    # A refresh rereads a manifest only when its mtime moved, which two quick writes may not do.
    mtime = manifest_path.stat().st_mtime + 5
    os.utime(manifest_path, (mtime, mtime))
    refreshed = refresh_plugins(config, runtime_paths)

    assert refreshed.generation.modules == before
    assert refreshed.loaded_plugins[0].mindroom_plugin_api == "1.0"


def test_plugin_route_reads_the_main_apps_sessions_and_membership(tmp_path: Path) -> None:
    """Plugin routes see the main app's client sessions and room membership, so their checks pass and refuse."""
    app, client = _published_client(tmp_path)
    bearer = _signed_in(app)

    async def room_members(room_id: str) -> frozenset[str]:
        return frozenset({ALICE}) if room_id == ROOM else frozenset()

    ensure_app_state(app).room_members = room_members

    def me(room_id: str, headers: dict[str, str]) -> tuple[int, object]:
        response = client.get(f"/api/plugins/demo/rooms/{quote(room_id, safe='')}/me", headers=headers)
        return response.status_code, response.json()

    assert me(ROOM, bearer) == (200, {"user_id": ALICE})
    assert me(ROOM, {})[0] == 401
    assert me("!other:example.org", bearer) == (403, {"detail": "Not a member of this room."})
    topic = client.get(f"/api/plugins/demo/rooms/{quote(ROOM, safe='')}/topic", headers=bearer)
    assert (topic.status_code, topic.json()) == (200, {"user_id": ALICE, "room_id": ROOM})


_VERIFICATION_ROUTE = """
from fastapi import APIRouter, Request

from mindroom.plugin_http import verified_message_room_state

router = APIRouter()

@router.get("/rooms/{room_id}/verify")
async def verify(request: Request, room_id: str, revision: str, thread: str | None = None):
    return await verified_message_room_state(
        request, room_id, event_id="$message", revision_event_id=revision,
        sender_id="@agent:example.org", thread_id=thread, event_types=("org.example.policy",),
    )
"""
_READER_ID = "@agent:example.org"
_POLICY_TYPE = "org.example.policy"


def _message_row(event_id: str = "$message", *, timestamp: int = 200, **content: object) -> dict:
    return {
        "type": "m.room.message",
        "event_id": event_id,
        "sender": _READER_ID,
        "room_id": ROOM,
        "origin_server_ts": timestamp,
        "content": {"msgtype": "m.text", "body": "Same text", **content},
    }


def _replacement_row(event_id: str, timestamp: int, status: str = "completed") -> dict:
    return _message_row(
        event_id,
        timestamp=timestamp,
        **{
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$message"},
            "m.new_content": {"msgtype": "m.text", "body": "Same text", STREAM_STATUS_KEY: status},
        },
    )


def _state_row(kind: str, key: str = "", *, timestamp: int = 100, **content: object) -> dict:
    return {
        "type": kind,
        "state_key": key,
        "sender": _READER_ID,
        "event_id": f"${kind}:{key}",
        "origin_server_ts": timestamp,
        "content": content,
    }


def _verification_message(case: str) -> tuple[dict, list[dict], str, str | None]:
    """Give the route the original wire row, direct edits, expected revision and expected placement."""
    if case in {"stream-final", "direct-only", "unbundled-newer", "stale", "streaming", "wrong-edit-row"}:
        original = _message_row(**{"m.relates_to": {"rel_type": "m.thread", "event_id": "$root"}})
        final = _replacement_row("$final", 250, "streaming" if case == "streaming" else "completed")
        edits = [final]
        if case != "direct-only":
            original["unsigned"] = {"m.relations": {"m.replace": final}}
        if case == "unbundled-newer":
            edits.append(_replacement_row("$later", 300))
        if case == "wrong-edit-row":
            edits.append({**_replacement_row("$later", 300), "room_id": "!other:example.org"})
        return original, edits, "$message" if case == "stale" else "$final", "$root"
    original = _message_row()
    original.update(
        {
            "wrong-author": {"sender": "@other:example.org"},
            "wrong-event": {"event_id": "$other"},
            "wrong-room": {"room_id": "!other:example.org"},
            "redacted": {"unsigned": {"redacted_because": {}}},
            "non-message": {"type": "org.example.other"},
        }.get(case, {}),
    )
    if case in {"wrong-thread", "unknown-thread"}:
        original["content"]["m.relates_to"] = {
            "rel_type": "m.thread",
            "event_id": "$root" if case == "wrong-thread" else None,
        }
    edits = [{**_replacement_row("$foreign", 300), "sender": "@other:example.org"}] if case == "foreign-edit" else []
    return original, edits, "$message", None


def _verification_state(case: str) -> nio.RoomGetStateResponse:
    """Return one room-state snapshot, corrupting only the evidence named by the case."""
    state = [
        _state_row("m.room.member", ALICE, timestamp=220, membership="join"),
        _state_row("m.room.member", _READER_ID, membership="leave" if case == "reader-left" else "join"),
        _state_row(_POLICY_TYPE, "rule", enabled=True),
    ]
    if case != "no-create":
        state.append(_state_row("m.room.create"))
    if case == "history-floor":
        state.append(_state_row("m.room.history_visibility", history_visibility="joined"))
    elif case == "historical-policy-floor":
        state.append(_state_row("m.room.history_visibility", timestamp=210, history_visibility="shared"))
    elif case == "encrypted-room":
        state.append(_state_row("m.room.encryption", algorithm="m.megolm.v1.aes-sha2"))
    elif case == "malformed-state":
        state[2]["content"] = False
    elif case == "incomplete-state":
        del state[2]["event_id"]
    elif case == "duplicate-state":
        state.append(state[2])
    return nio.RoomGetStateResponse(state, "!other:example.org" if case == "wrong-state-room" else ROOM)


def _verification_bot(tmp_path: Path, matrix: nio.AsyncClient) -> SimpleNamespace:
    config, paths = _config(tmp_path)
    return SimpleNamespace(running=True, client=matrix, config=config, runtime_paths=paths)


@pytest.mark.parametrize(
    ("case", "status"),
    [
        ("original", 200),
        ("stream-final", 200),
        ("direct-only", 200),
        ("foreign-edit", 200),
        ("no-session", 401),
        ("unbundled-newer", None),
        ("stale", None),
        ("streaming", None),
        ("wrong-author", None),
        ("wrong-event", None),
        ("wrong-room", None),
        ("wrong-thread", None),
        ("unknown-thread", None),
        ("redacted", None),
        ("non-message", None),
        ("no-reader", None),
        ("not-joined", None),
        ("reader-left", None),
        ("late-invite", None),
        ("no-create", None),
        ("malformed-state", None),
        ("duplicate-state", None),
        ("incomplete-state", None),
        ("wrong-state-room", None),
        ("history-floor", None),
        ("historical-policy-floor", None),
        ("encrypted-room", None),
        ("relations-unavailable", None),
        ("wrong-edit-row", None),
    ],
)
def test_plugin_verifies_exact_message_revision_and_room_state(tmp_path: Path, case: str, status: int | None) -> None:
    """Use a direct client session and one Matrix reader for the exact message and room-state proof."""
    app, client = _published_client(tmp_path, _VERIFICATION_ROUTE)
    matrix = AsyncMock(spec=nio.AsyncClient, user_id=_READER_ID, access_token="")
    matrix.rooms = {ROOM: nio.MatrixRoom(ROOM, _READER_ID)}
    if case != "no-reader":
        ensure_app_state(app).room_bots = {"agent": _verification_bot(tmp_path, matrix)}
    original, edits, revision, thread = _verification_message(case)

    async def send(response_type: type, _method: str, path: str, **_kwargs: object) -> object:
        target = unquote(urlsplit(path).path)
        if response_type is RawRoomEventResponse:
            assert target.endswith("/event/$message")
            return RawRoomEventResponse.from_dict(original, ROOM)
        assert target.endswith("/relations/$message/m.replace")
        if case == "relations-unavailable":
            msg = "No relations response"
            raise nio.RemoteProtocolError(msg)
        return response_type.from_dict({"chunk": edits})

    matrix._send.side_effect = send
    requests_before_snapshot = []

    async def read_state(_room_id: str) -> nio.RoomGetStateResponse:
        state = _verification_state(case)
        requests_before_snapshot.append(matrix._send.await_count)
        if case == "late-invite":
            state.events[0]["content"]["membership"] = "invite"
        return state

    matrix.room_get_state.side_effect = read_state
    headers = {} if case == "no-session" else _signed_in(app, "@other:example.org" if case == "not-joined" else ALICE)
    params = {"revision": revision, "user_id": ALICE}
    if thread is not None:
        params["thread"] = thread
    response = client.get(f"/api/plugins/demo/rooms/{quote(ROOM, safe='')}/verify", headers=headers, params=params)
    assert response.status_code == (status or 200), response.text
    if status is None:
        assert response.json() is None
        assert case != "late-invite" or requests_before_snapshot == [2]
    elif status == 200:
        assert isinstance(snapshot := response.json(), dict), matrix.mock_calls
        assert set(snapshot) == {"m.room.member", _POLICY_TYPE}
        assert snapshot[_POLICY_TYPE]["rule"]["content"] == {"enabled": True}
        matrix.room_get_state.assert_awaited_once_with(ROOM)
    else:
        matrix._send.assert_not_awaited()


@pytest.mark.parametrize(
    "change",
    ["none", "invite", "policy", "redaction", "bot", "client", "config", "runtime", "revoked", "revoked-with-error"],
)
def test_plugin_rechecks_room_and_caller_after_history_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A predecessor read may finish after a coherent snapshot has already lost authority."""
    app, client = _published_client(tmp_path, _VERIFICATION_ROUTE)
    state = ensure_app_state(app)
    state.embedded = Mock(spec=EmbeddedRuntime)
    matrix = AsyncMock(spec=nio.AsyncClient, user_id=_READER_ID, access_token="")
    room = nio.MatrixRoom(ROOM, _READER_ID)
    room.add_member(ALICE, None, None)
    room.add_member(_READER_ID, None, None)
    matrix.rooms = {ROOM: room}
    bot = _verification_bot(tmp_path, matrix)
    bots = {"agent": bot}
    state.room_bots = bots
    sessions = client_session_store(app)
    session = sessions.create(ALICE)

    snapshot = _verification_state("original")
    snapshot.events[0]["unsigned"] = {"replaces_state": "$previous"}
    matrix.room_get_state.return_value = snapshot

    async def send(response_type: type, _method: str, _path: str, **_kwargs: object) -> object:
        if response_type is RawRoomEventResponse:
            return RawRoomEventResponse.from_dict(_message_row(), ROOM)
        return response_type.from_dict({"chunk": []})

    async def read_predecessor(value: str, event: str) -> nio.RoomGetEventResponse:
        assert (value, event) == (ROOM, "$previous")
        assert matrix.room_get_state.await_count == 1
        events = {
            "invite": _state_row("m.room.member", "@guest:example.org", membership="invite"),
            "policy": _state_row(_POLICY_TYPE, "rule", enabled=False),
            "redaction": {"type": "m.room.redaction", "redacts": "$policy"},
        }
        if change in events:
            invalidate_membership_lookups(
                [SyncRecord(RecordKind.TIMELINE, ROOM, events[change])],
                account_id=_READER_ID,
            )
        elif change == "bot":
            bots["agent"] = SimpleNamespace(**vars(bot))
        elif change.startswith("revoked"):
            sessions.revoke(session.token)
        else:
            replacement = {
                "client": (bot, "client", AsyncMock(spec=nio.AsyncClient, user_id=_READER_ID, rooms={ROOM: room})),
                "config": (bot, "config", bot.config.model_copy()),
                "runtime": (state, "embedded", Mock(spec=EmbeddedRuntime)),
            }.get(change)
            if replacement is not None:
                monkeypatch.setattr(*replacement)
        if change == "revoked-with-error":
            msg = "No predecessor response"
            raise nio.RemoteProtocolError(msg)
        previous = _state_row("m.room.member", ALICE, timestamp=160, membership="join")
        previous.update(event_id="$previous", sender=ALICE)
        result = nio.RoomGetEventResponse.from_dict(previous)
        assert isinstance(result, nio.RoomGetEventResponse)
        return result

    matrix._send.side_effect = send
    matrix.room_get_event.side_effect = read_predecessor
    response = client.get(
        f"/api/plugins/demo/rooms/{quote(ROOM, safe='')}/verify",
        headers={"Authorization": f"Bearer {session.token}"},
        params={"revision": "$message"},
    )

    matrix.room_get_event.assert_awaited_once_with(ROOM, "$previous")
    if change.startswith("revoked"):
        assert response.status_code == 401, response.text
    else:
        assert response.status_code == 200, response.text
        assert (response.json() is not None) == (change == "none")


_PROOF_ROUTE = """
from fastapi import APIRouter, Request
from pydantic import BaseModel

from mindroom.plugin_http import verified_message_room_state

router = APIRouter()

class VerificationBody(BaseModel):
    revision: str
    thread: str | None = None
    proof: str | None = None
    source: str | None = None
    since: int | None = None

@router.post("/rooms/{room_id}/verify")
async def verify(request: Request, room_id: str, body: VerificationBody):
    return await verified_message_room_state(
        request, room_id, event_id="$message", revision_event_id=body.revision,
        sender_id="@agent:example.org", thread_id=body.thread, event_types=("org.example.policy",),
        revision_proof=body.proof, source_event_id=body.source, source_timestamp_ms=body.since,
    )
"""
_ORIGINAL_NONCE = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
_REVISION_NONCE = "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQE"
_ENCRYPTED_PROOF_VECTOR = "4BejdWqoRevUh96uI_UoWAyEAKWnqMgLwARLQVJORco"


@pytest.mark.parametrize(
    "case",
    ["valid", "keyless", "wrong-proof", "wrong-caller", "newer-page", "cursor-loop", "clear-edit", "no-nonce"],
)
def test_plugin_verifies_encrypted_revision_using_responder_self_read(tmp_path: Path, case: str) -> None:
    """Read real encrypted nio events through the sending device without exporting its keys."""
    app, client = _published_client(tmp_path, _PROOF_ROUTE)
    matrix = MindRoomAsyncClient(
        "https://unused.invalid",
        _READER_ID,
        "DEVICE",
        config=nio.AsyncClientConfig(encryption_enabled=True, store=nio_store.SqliteMemoryStore),
    )
    matrix.restore_login(_READER_ID, "DEVICE", "fixture")
    matrix.rooms[ROOM] = nio.MatrixRoom(ROOM, _READER_ID, encrypted=True)
    matrix.rooms[ROOM].members_synced = True
    assert matrix.olm is not None
    matrix.olm.create_outbound_group_session(ROOM)
    matrix.olm.outbound_group_sessions[ROOM].shared = True
    ensure_app_state(app).room_bots = {"agent": _verification_bot(tmp_path, matrix)}
    original = _message_row(**{EVENT_NONCE_KEY: _ORIGINAL_NONCE})
    replacement = _replacement_row("$final", 250)
    if case != "no-nonce":
        replacement["content"][EVENT_NONCE_KEY] = _REVISION_NONCE
    wire = [_encrypt_verification_row(matrix, row) for row in (original, replacement, _replacement_row("$later", 300))]
    if case == "clear-edit":
        wire[1] = replacement

    async def send(response_type: type, _method: str, path: str, **_kwargs: object) -> object:
        parsed = urlsplit(path)
        target = unquote(parsed.path)
        if response_type is RawRoomEventResponse:
            assert target.endswith("/event/$message")
            return RawRoomEventResponse.from_dict(wire[0], ROOM)
        assert target.endswith("/relations/$message/m.replace")
        if case == "cursor-loop":
            return response_type.from_dict({"chunk": [], "next_batch": "second"})
        if case == "newer-page":
            if parse_qs(parsed.query).get("from") == ["second"]:
                return response_type.from_dict({"chunk": [wire[2]]})
            return response_type.from_dict({"chunk": [wire[1]], "next_batch": "second"})
        return response_type.from_dict({"chunk": [wire[1]]})

    params = {"revision": "$final"}
    if case != "keyless":
        params["proof"] = _ORIGINAL_NONCE if case == "wrong-proof" else _ENCRYPTED_PROOF_VECTOR
    caller = "@other:example.org" if case == "wrong-caller" else ALICE
    state = _verification_state("encrypted-room")
    if caller != ALICE:
        state.events.append(_state_row("m.room.member", caller, membership="join"))
    try:
        with (
            patch.object(matrix, "_send", send),
            patch.object(type(matrix), "room_get_filtered_state", AsyncMock(return_value=state)),
        ):
            response = client.post(
                f"/api/plugins/demo/rooms/{quote(ROOM, safe='')}/verify",
                headers=_signed_in(app, caller),
                json=params,
            )
        assert response.status_code == 200, response.text
        assert (response.json() is not None) == (case == "valid")
    finally:
        assert matrix.store is not None
        matrix.store.database.close()


def _encrypt_verification_row(matrix: MindRoomAsyncClient, row: dict) -> dict:
    kind, content = matrix.encrypt(ROOM, row["type"], row["content"])
    assert kind == "m.room.encrypted"
    assert EVENT_NONCE_KEY not in content
    return {**row, "type": kind, "content": content}


def _source_verification_rows(matrix: AsyncMock, case: str) -> tuple[dict, dict]:
    reply = _message_row(timestamp=250, **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$source"}})
    source = _message_row("$source", timestamp=200)
    source["sender"] = "@other:example.org" if case == "wrong-author" else ALICE
    if case == "redacted":
        source["unsigned"] = {"redacted_because": {}}
    elif case == "different-thread":
        source["content"]["m.relates_to"] = {"rel_type": "m.thread", "event_id": "$other"}
    if case == "agent-authored":
        source["content"][AGENT_AUTHORED_KEY] = False  # The owner uses presence, not truthiness.
    if case in {"sidecar-source", "sidecar-reply"}:
        row = source if case == "sidecar-source" else reply
        row["content"].update(readable_text_sidecar(matrix, "A standalone message"))
    return source, reply


@pytest.mark.parametrize(
    "case",
    [
        "root",
        "pair-missing",
        "different-thread",
        "changed-time",
        "redacted",
        "edited",
        "wrong-author",
        "below-floor",
        "agent-authored",
        "sidecar-source",
        "sidecar-reply",
        "observe-message",
        "observe-source",
        "observe-unrelated",
    ],
)
def test_plugin_verifies_the_authenticated_callers_unedited_source(tmp_path: Path, case: str) -> None:
    """A reply may be threaded on its source, but the original source and its author must still match."""
    app, client = _published_client(tmp_path, _PROOF_ROUTE)
    matrix = AsyncMock(spec=nio.AsyncClient, user_id=_READER_ID, access_token="")
    matrix.rooms = {ROOM: nio.MatrixRoom(ROOM, _READER_ID)}
    ensure_app_state(app).room_bots = {"agent": _verification_bot(tmp_path, matrix)}
    source, reply = _source_verification_rows(matrix, case)
    edit = _replacement_row("$edit", 225)
    edit["sender"] = ALICE
    edit["content"]["m.relates_to"]["event_id"] = "$source"

    async def send(response_type: type, _method: str, path: str, **_kwargs: object) -> object:
        target = unquote(urlsplit(path).path)
        if response_type is RawRoomEventResponse:
            return RawRoomEventResponse.from_dict(source if target.endswith("/$source") else reply, ROOM)
        edits = [edit] if target.endswith("/$source/m.replace") and case == "edited" else []
        return response_type.from_dict({"chunk": edits})

    matrix._send.side_effect = send

    async def snapshot(_room_id: str) -> nio.RoomGetStateResponse:
        if case.startswith("observe-"):
            observed_edit = _replacement_row("$later", 300)
            observed_edit["content"]["m.relates_to"]["event_id"] = "$" + case.removeprefix("observe-")
            observed_edit["sender"] = ALICE if case == "observe-source" else _READER_ID
            invalidate_membership_lookups([SyncRecord(RecordKind.TIMELINE, ROOM, observed_edit)], account_id=_READER_ID)
        return _verification_state("history-floor" if case == "below-floor" else "original")

    matrix.room_get_state.side_effect = snapshot
    params: dict[str, str | int] = {"revision": "$message", "thread": "$source", "source": "$source"}
    if case != "pair-missing":
        params["since"] = 201 if case == "changed-time" else 200
    response = client.post(
        f"/api/plugins/demo/rooms/{quote(ROOM, safe='')}/verify",
        headers=_signed_in(app),
        json=params,
    )
    assert response.status_code == 200, response.text
    assert (response.json() is not None) == (case in {"root", "observe-unrelated", "sidecar-reply"})
    if case == "sidecar-source":
        matrix.send.assert_not_awaited()
    elif case == "sidecar-reply":
        matrix.send.assert_awaited_once()


def test_room_member_dependency_cannot_be_told_whose_membership_to_check(tmp_path: Path) -> None:
    """The query string never picks the user nor the room: the user is the session's own, the room the path's."""
    app, client = _published_client(tmp_path)
    bob = _signed_in(app, "@bob:example.org")

    async def room_members(room_id: str) -> frozenset[str]:
        return frozenset({ALICE}) if room_id == ROOM else frozenset()

    ensure_app_state(app).room_members = room_members
    room = quote(ROOM, safe="")
    for path in ("me", "topic", "secret"):
        url = f"/api/plugins/demo/rooms/{room}/{path}?user_id={quote(ALICE)}"
        assert client.get(url).status_code == 401, path
        assert client.get(url, headers=bob).status_code == 403, path
    # A route without ``{room_id}`` never checks a room the query string names, even one the caller is in.
    alice = _signed_in(app)
    assert client.get(f"/api/plugins/demo/me?room_id={quote(ROOM)}", headers=alice).status_code == 422


def test_administrator_route_admits_only_an_administrator_of_the_config_served_now(tmp_path: Path) -> None:
    """Only a signed-in administrator passes, and a reload that removes them from ``administrators`` refuses them."""
    _write_plugin(tmp_path, ROUTES)
    without_alice, runtime_paths = _config(tmp_path)
    config = bind_runtime_paths(Config(plugins=["./plugins/demo"], administrators=[ALICE]), runtime_paths)
    publish_test_plugins(config, runtime_paths)
    app = _app(config, runtime_paths)
    client = TestClient(app)
    alice = _signed_in(app)

    def admin(headers: dict[str, str]) -> tuple[int, object]:
        response = client.get("/api/plugins/demo/admin", headers=headers)
        return response.status_code, response.json()

    assert admin(alice) == (200, {"user_id": ALICE})
    assert admin({})[0] == 401
    assert admin(_signed_in(app, "@bob:example.org")) == (403, {"detail": "Not a platform administrator."})

    state = config_lifecycle.require_api_state(app)
    state.snapshot = config_lifecycle.ApiSnapshot(2, runtime_paths, runtime_config=without_alice)

    assert admin(alice) == (403, {"detail": "Not a platform administrator."})


def test_frontend_catch_all_does_not_shadow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On the real API app, a plugin's GET route and the plugin list win over the frontend's catch-all.

    A route that raises answers its opaque 500 from inside the main app's middleware, so it keeps the forced headers.
    """
    _write_plugin(tmp_path, ROUTES)
    config, runtime_paths = _config(tmp_path)
    publish_test_plugins(config, runtime_paths)
    monkeypatch.setattr(ensure_app_state(main.app), "api_state", _api_state(config, runtime_paths))
    monkeypatch.setattr(ensure_app_state(main.app), "client_sessions", ClientSessionStore())
    client = TestClient(main.app, raise_server_exceptions=False)

    response = client.get("/api/plugins/demo/ping")

    assert response.status_code == 200
    assert response.json() == {"pong": True}
    boom = client.get("/api/plugins/demo/boom")
    assert (boom.status_code, boom.text) == (500, "Internal Server Error")
    assert (boom.headers["cache-control"], boom.headers["x-content-type-options"]) == ("no-store", "nosniff")
    listed = client.get("/api/plugins", headers=_signed_in(main.app))
    assert listed.json()["plugins"] == [{"name": "demo", "mindroom_plugin_api": None}]
    assert (listed.headers["cache-control"], listed.headers["x-content-type-options"]) == ("no-store", "nosniff")


@pytest.mark.asyncio
async def test_a_real_client_reads_a_websocket_refused_before_accept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unused_tcp_port: int,
) -> None:
    """Served as ``mindroom run`` serves it, the API's refusal of a websocket handshake reaches an aiohttp client intact.

    A core stream, a plugin's stream, and a plugin that does not exist each answer with a readable status and reason.
    """
    _write_plugin(tmp_path, STREAM_ROUTES)
    config, runtime_paths = _config(tmp_path)
    publish_test_plugins(config, runtime_paths)
    monkeypatch.setattr(ensure_app_state(main.app), "api_state", _api_state(config, runtime_paths))
    base = f"127.0.0.1:{unused_tcp_port}"
    origin = "https://elsewhere.example"
    # aiohttp's websocket error carries the status only, so a plain request with the same handshake reads the body.
    handshake = {
        "Origin": origin,
        "Connection": "Upgrade",
        "Upgrade": "websocket",
        "Sec-WebSocket-Version": "13",
        "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
    }
    refusals = {
        f"/api/rooms/{quote(ROOM)}/agents/{quote(ALICE)}/terminals/t1": (403, "Origin is not allowed."),
        "/api/plugins/demo/stream": (403, "Origin is not allowed."),
        "/api/plugins/nope/stream": (404, "Not Found"),
    }

    async with (
        serve_listener(
            main.app,
            name="api",
            host="127.0.0.1",
            port=unused_tcp_port,
            log_level="WARNING",
            ws="websockets-sansio",
            access_log=False,
        ),
        aiohttp.ClientSession() as client,
    ):
        for path, (status, detail) in refusals.items():
            with pytest.raises(aiohttp.WSServerHandshakeError) as refused:
                await client.ws_connect(f"ws://{base}{path}", origin=origin)
            assert refused.value.status == status, path
            async with client.get(f"http://{base}{path}", headers=handshake) as response:
                assert (response.status, json.loads(await response.text())) == (status, {"detail": detail}), path
