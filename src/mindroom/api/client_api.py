"""The built-in client-session HTTP surface shared by direct HTTPS and Matrix Olm."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from starlette.datastructures import MutableHeaders

from mindroom.api.agent_profiles import router as agent_profiles_router
from mindroom.api.agent_terminals import router as agent_terminals_router
from mindroom.api.app_state import share_app_state
from mindroom.api.composer import router as composer_router
from mindroom.api.dictation import router as dictation_router
from mindroom.api.plugin_routes import register_plugin_list_route
from mindroom.api.request_body_limit import RequestBodyLimitMiddleware
from mindroom.api.room_triggers import client_router as client_triggers_router
from mindroom.api.room_triggers import router as room_triggers_router
from mindroom.api.workspace_files import router as workspace_files_router
from mindroom.call_transcripts.routes import router as call_transcripts_router
from mindroom.http_validation import validation_error_response
from mindroom.voice_calls import router as voice_calls_router

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

__all__ = ["CLIENT_API_ROUTERS", "create_client_api_app", "install_client_api_routes"]

CLIENT_API_ROUTERS = (
    call_transcripts_router,
    voice_calls_router,
    dictation_router,
    composer_router,
    workspace_files_router,
    agent_profiles_router,
    room_triggers_router,
    client_triggers_router,
    agent_terminals_router,
)


class _ClientNoStoreHeaderMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def no_store(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["cache-control"] = "no-store"
            await send(message)

        await self.app(scope, receive, no_store)


def _include_http_only_routes(target_app: FastAPI, router: APIRouter) -> None:
    http = APIRouter(route_class=router.route_class)
    http.routes.extend(route for route in router.routes if isinstance(route, APIRoute))
    target_app.include_router(http)


def install_client_api_routes(target_app: FastAPI, *, include_websockets: bool) -> None:
    """Install the built-in routers, restricting the standalone view to HTTP routes and the plugin list."""
    for router in CLIENT_API_ROUTERS:
        if include_websockets:
            target_app.include_router(router)
        else:
            _include_http_only_routes(target_app, router)
    if not include_websockets:
        register_plugin_list_route(target_app)


def create_client_api_app(main_app: FastAPI) -> FastAPI:
    """Create the isolated client HTTP surface without its own runtime bindings or lifespan."""
    client_app = FastAPI(
        title="MindRoom Client API",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        exception_handlers={RequestValidationError: validation_error_response},
    )
    share_app_state(main_app, client_app)
    client_app.add_middleware(RequestBodyLimitMiddleware, knowledge_uploads=False)
    client_app.add_middleware(_ClientNoStoreHeaderMiddleware)
    install_client_api_routes(client_app, include_websockets=False)
    return client_app
