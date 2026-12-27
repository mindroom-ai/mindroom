"""List the published plugins at ``/api/plugins`` and serve each one's HTTP routes under ``/api/plugins/<plugin>/``.

Both follow plugin reloads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from fastapi import Request  # noqa: TC002 - FastAPI resolves the list route's parameter annotation at runtime.
from fastapi.responses import JSONResponse
from fastapi.routing import RouteContext

from mindroom.api import config_lifecycle
from mindroom.api.client_sessions import authenticated_client_user_id
from mindroom.matrix.http_asgi import ROUTE_TEMPLATE_SCOPE_KEY
from mindroom.tool_system.plugin_imports import PLUGIN_API_VERSION
from mindroom.tool_system.plugins import PLUGIN_NAME_SCOPE_KEY, config_plugins

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastapi import FastAPI
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

    from mindroom.tool_system.plugins import ConfigPlugins, PluginRoutesApp

__all__ = ["FramedWebsocketDenials", "mount_plugin_routes", "published_plugins"]

_MOUNT_PATH = "/api/plugins"
# Uvicorn's websockets-sansio transport frames a websocket's denial response with its own of these and appends the
# app's, and clients reject the duplicates as malformed HTTP. Remove once uvicorn 0.52.1 or later, which stops
# duplicating them, can be locked.
_DENIAL_FRAMING_HEADERS = frozenset({b"content-length", b"content-type"})


def published_plugins(app: FastAPI) -> ConfigPlugins | None:
    """Return the served config's view of the published plugins, or None before any config has loaded."""
    snapshot = config_lifecycle.require_api_state(app).snapshot
    if snapshot.runtime_config is None:
        return None
    return config_plugins(snapshot.runtime_config, snapshot.runtime_paths)


class _PluginRoutesApp:
    """Forward each request to the routes app of the plugin its first path segment names, among those published now.

    Each plugin's routes app is built as the plugin loads, and a reload publishes new ones, so the plugin is looked up
    on every request rather than mounted once.
    """

    def __init__(self, app: FastAPI, http_route_filter: Callable[[RouteContext], bool] | None) -> None:
        self._app = app
        self._http_route_filter = http_route_filter
        # Replacements get a new key. The cache does not keep retired plugin apps alive.
        self._http_subsets: WeakKeyDictionary[PluginRoutesApp, ASGIApp | None] = WeakKeyDictionary()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Answer one request with its plugin's routes, or 404 when no published plugin of that name has routes."""
        # Starlette's Mount keeps the full path in ``path`` and moves the matched prefix into ``root_path``.
        root_path = scope.get("root_path", "")
        name = scope["path"].removeprefix(root_path).removeprefix("/").partition("/")[0]
        routes_app = self._routes_app(name) if self._http_route_filter is None or scope["type"] == "http" else None
        if routes_app is None:
            # A websocket gets the same 404 as its handshake's denial response.
            await JSONResponse({"detail": "Not Found"}, status_code=404)(scope, receive, send)
            return
        plugin_root = f"{root_path}/{name}"
        # Without the outer app's ``router`` the plugin's own takes its place, and ``app_root_path`` is where
        # ``request.url_for`` and ``request.base_url`` start, so URLs a plugin generates reach its own routes.
        sub_scope = {key: value for key, value in scope.items() if key != "router"}
        sub_scope.update(root_path=plugin_root, app_root_path=plugin_root, **{PLUGIN_NAME_SCOPE_KEY: name})
        await routes_app(sub_scope, receive, send)
        # The plugin used a separate scope; carry back the resolved template, not its path params.
        if isinstance(route := sub_scope.get("route"), RouteContext) and route.path_format is not None:
            scope[ROUTE_TEMPLATE_SCOPE_KEY] = f"{plugin_root}{route.path_format}"

    def _routes_app(self, name: str) -> ASGIApp | None:
        plugins = published_plugins(self._app)
        if plugins is None:
            return None
        routes_app = next((plugin.routes_app for plugin in plugins.loaded_plugins if plugin.name == name), None)
        if routes_app is None or self._http_route_filter is None:
            return routes_app
        if routes_app not in self._http_subsets:
            self._http_subsets[routes_app] = routes_app.build_http_subset(self._http_route_filter)
        return self._http_subsets[routes_app]


class FramedWebsocketDenials:
    """Leave each websocket denial's framing headers to the server, so clients can read a refused handshake."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass ``scope`` to the app, dropping the app's framing headers from a websocket's denial response."""
        if scope["type"] != "websocket":
            await self.app(scope, receive, send)
            return

        async def framed(message: Message) -> None:
            if message["type"] == "websocket.http.response.start":
                headers = [
                    (key, value)
                    for key, value in message.get("headers", ())
                    if key.lower() not in _DENIAL_FRAMING_HEADERS
                ]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, framed)


async def _list_plugins(request: Request) -> dict[str, object]:
    """Answer a signed-in client with this MindRoom's plugin API version and each published plugin's name.

    Each plugin also names the plugin API version its manifest needs; nothing else about it is listed, no path, setting,
    or load error.
    """
    authenticated_client_user_id(request)
    plugins = published_plugins(request.app)
    major, minor = PLUGIN_API_VERSION
    return {
        "plugin_api_version": f"{major}.{minor}",
        "plugins": [
            {"name": plugin.name, "mindroom_plugin_api": plugin.mindroom_plugin_api}
            for plugin in (plugins.loaded_plugins if plugins is not None else ())
        ],
    }


def mount_plugin_routes(app: FastAPI, *, http_route_filter: Callable[[RouteContext], bool] | None = None) -> None:
    """Serve the plugin list and live plugin routes before any catch-all, optionally admitting only selected HTTP routes."""
    app.add_api_route(_MOUNT_PATH, _list_plugins, methods=["GET"])
    app.mount(_MOUNT_PATH, _PluginRoutesApp(app, http_route_filter))
