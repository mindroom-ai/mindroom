"""The client HTTP surface for direct HTTPS and Matrix Olm."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute, iter_route_contexts
from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse
from starlette.routing import Route

from mindroom.api.agent_activity import router as agent_activity_router
from mindroom.api.agent_profiles import router as agent_profiles_router
from mindroom.api.agent_terminals import router as agent_terminals_router
from mindroom.api.app_state import share_app_state
from mindroom.api.auth import verify_user
from mindroom.api.background_jobs import router as background_jobs_router
from mindroom.api.client_agents import router as client_agents_router
from mindroom.api.client_codex_usage import router as client_codex_usage_router
from mindroom.api.composer import router as composer_router
from mindroom.api.dictation import router as dictation_router
from mindroom.api.github_requests import client_router as github_client_router
from mindroom.api.personal_status import router as personal_status_router
from mindroom.api.plugin_routes import mount_plugin_routes
from mindroom.api.recall import router as recall_router
from mindroom.api.reminders import router as reminders_router
from mindroom.api.request_body_limit import RequestBodyLimitMiddleware
from mindroom.api.room_triggers import client_router as client_triggers_router
from mindroom.api.room_triggers import router as room_triggers_router
from mindroom.api.secret_requests import require_olm_secret_answer
from mindroom.api.secret_requests import router as secret_requests_router
from mindroom.api.workspace_files import DIRECT_HTTP_ONLY_ENDPOINTS
from mindroom.api.workspace_files import router as workspace_files_router
from mindroom.call_transcripts.routes import router as call_transcripts_router
from mindroom.http_validation import validation_error_response
from mindroom.matrix.http_asgi import is_secret_answer_path
from mindroom.plugin_http import (
    require_client_user,
    require_platform_administrator,
    require_room_member,
    require_room_messenger,
    require_room_reader,
)
from mindroom.voice_calls import router as voice_calls_router

if TYPE_CHECKING:
    from fastapi.dependencies.models import Dependant
    from fastapi.routing import RouteContext
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

__all__ = ["CLIENT_API_ROUTERS", "create_client_api_app", "install_client_api_routes"]

CLIENT_API_ROUTERS = (
    call_transcripts_router,
    voice_calls_router,
    dictation_router,
    composer_router,
    reminders_router,
    personal_status_router,
    workspace_files_router,
    agent_profiles_router,
    client_agents_router,
    client_codex_usage_router,
    room_triggers_router,
    client_triggers_router,
    agent_terminals_router,
    agent_activity_router,
    background_jobs_router,
)

_MATRIX_PLUGIN_AUTH = (require_client_user, require_room_member, require_room_reader, require_room_messenger)


def _allows_matrix_http(route: APIRoute | RouteContext) -> bool:
    """Require a standard client/room guard and reject dashboard or platform admin guards anywhere in the tree."""
    dependant: Dependant | None = route.dependant
    if dependant is None:
        return False
    pending = [dependant]
    visited: set[int] = set()
    has_client_auth = False
    while pending:
        dependency = pending.pop()
        if id(dependency) in visited:
            continue
        visited.add(id(dependency))
        call = dependency.call
        if call is require_platform_administrator or call is verify_user:
            return False
        # Compare identities: a plugin dependency can be an unhashable callable object.
        has_client_auth = has_client_auth or any(call is guard for guard in _MATRIX_PLUGIN_AUTH)
        pending.extend(dependency.dependencies)
    return has_client_auth


class _ClientNoStoreHeaderMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def no_store(message: Message) -> None:
            if message["type"] in {"http.response.start", "websocket.http.response.start"}:
                MutableHeaders(scope=message)["cache-control"] = "no-store"
            await send(message)

        await self.app(scope, receive, no_store)


def _include_http_only_routes(target_app: FastAPI, router: APIRouter) -> None:
    # Resolve inclusion metadata before filtering, so nested prefixes and dependencies are retained.
    included = APIRouter()
    included.include_router(router)
    for route in iter_route_contexts(included.routes):
        original = route.original_route
        if not isinstance(original, Route) or any(
            route.endpoint is endpoint for endpoint in DIRECT_HTTP_ONLY_ENDPOINTS
        ):
            continue
        assert route.path is not None
        assert route.endpoint is not None
        if not isinstance(original, APIRoute):
            target_app.add_route(
                route.path,
                route.endpoint,
                methods=sorted(route.methods) if route.methods else None,
                name=route.name,
                include_in_schema=route.include_in_schema,
            )
            continue
        target_app.router.add_api_route(
            route.path,
            route.endpoint,
            methods=route.methods,
            name=route.name,
            route_class_override=type(original),
            response_model=route.response_model,
            status_code=route.status_code,
            tags=route.tags,
            dependencies=route.dependencies,
            summary=route.summary,
            description=route.description,
            response_description=route.response_description,
            responses=route.responses,
            deprecated=route.deprecated,
            operation_id=route.operation_id,
            response_model_include=route.response_model_include,
            response_model_exclude=route.response_model_exclude,
            response_model_by_alias=route.response_model_by_alias,
            response_model_exclude_unset=route.response_model_exclude_unset,
            response_model_exclude_defaults=route.response_model_exclude_defaults,
            response_model_exclude_none=route.response_model_exclude_none,
            include_in_schema=route.include_in_schema,
            response_class=route.response_class,
            callbacks=route.callbacks,
            openapi_extra=route.openapi_extra,
            generate_unique_id_function=route.generate_unique_id_function,
            strict_content_type=route.strict_content_type,
            max_body_size=route.max_body_size,
            form_limits=original.form_limits or None,
        )


def install_client_api_routes(target_app: FastAPI, *, include_websockets: bool) -> None:
    """Install the built-in routers, omitting WebSockets and direct-only routes from the Matrix view."""
    if include_websockets:
        target_app.include_router(recall_router)  # Recall is not a Matrix HTTP route.
    for router in CLIENT_API_ROUTERS:
        if include_websockets:
            target_app.include_router(router)
        else:
            _include_http_only_routes(target_app, router)


async def _client_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    if request.method == "POST" and is_secret_answer_path(request.scope["path"]):
        # Validation locations or messages can contain submitted field names, not only values.
        return JSONResponse(status_code=422, content={"detail": "Invalid secret answer."})
    return await validation_error_response(request, exc)


def create_client_api_app(main_app: FastAPI) -> FastAPI:
    """Create the isolated client HTTP surface without its own runtime bindings or lifespan."""
    client_app = FastAPI(
        title="MindRoom Client API",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        exception_handlers={RequestValidationError: _client_validation_error},
    )
    share_app_state(main_app, client_app)
    client_app.add_middleware(RequestBodyLimitMiddleware, knowledge_uploads=False)
    client_app.add_middleware(_ClientNoStoreHeaderMiddleware)
    install_client_api_routes(client_app, include_websockets=False)
    client_app.include_router(github_client_router)
    client_app.include_router(secret_requests_router, dependencies=[Depends(require_olm_secret_answer)])
    mount_plugin_routes(client_app, http_route_filter=_allows_matrix_http)
    return client_app
