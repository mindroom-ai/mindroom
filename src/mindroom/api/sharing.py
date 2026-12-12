"""Private sharing for authenticated clients over HTTPS and Matrix Olm."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, Depends, Path, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException

from mindroom.api.app_state import ensure_app_state
from mindroom.api.client_sessions import authenticated_client_user_id
from mindroom.api.config_lifecycle import bind_current_request_snapshot, rebind_current_request_snapshot
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.http_validation import validation_error_response
from mindroom.plugin_http import ClientUser, require_client_user
from mindroom.room_steward import room_poster
from mindroom.sharing.matrix_access import MatrixSharingAccess
from mindroom.sharing.models import (
    ConflictError,
    Cursor,
    DeliveryUnavailableError,
    ForbiddenError,
    ItemCreate,
    ItemPatch,
    NotFoundError,
    QuotaExceededError,
    RuleCreate,
    RulePatch,
    ShareRequest,
    SharingError,
)
from mindroom.sharing.service import SharingService

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths


__all__ = ["router"]


class _PrivateRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def no_store(request: Request) -> Response:
            try:
                response = await handler(request)
            except SharingError as error:
                status = {
                    NotFoundError: 404,
                    ForbiddenError: 403,
                    ConflictError: 409,
                    QuotaExceededError: 429,
                    DeliveryUnavailableError: 503,
                }
                code = next((value for kind, value in status.items() if isinstance(error, kind)), 500)
                response = JSONResponse({"detail": {"code": error.code, "message": str(error)}}, status_code=code)
            except RequestValidationError as error:
                response = await validation_error_response(request, error)
            except HTTPException as error:
                response = JSONResponse({"detail": error.detail}, status_code=error.status_code, headers=error.headers)
            response.headers["Cache-Control"] = "no-store"
            return response

        return no_store


router = APIRouter(prefix="/api/sharing", tags=["sharing"], route_class=_PrivateRoute)


def _sharing_snapshot(request: Request, *, refresh: bool = False) -> tuple[Config, RuntimePaths]:
    try:
        snapshot = (rebind_current_request_snapshot if refresh else bind_current_request_snapshot)(request)
    except TypeError as error:
        msg = "The sharing runtime is not bound."
        raise DeliveryUnavailableError(msg) from error
    except HTTPException as error:
        msg = "The sharing runtime changed. Retry the operation."
        raise ConflictError(msg) from error
    if snapshot.runtime_config is None:
        msg = "The sharing runtime is not bound."
        raise DeliveryUnavailableError(msg)
    # The API can publish new aliases before active responses drain and the runtime applies them.
    if (embedded := ensure_app_state(request.app).embedded) is not None:
        reload = embedded.config_reload_status()
        published_fingerprint = snapshot.source_fingerprint or snapshot.runtime_config.source_fingerprint
        if (
            embedded.response_admission_gate.closed
            or reload.status not in {"applied", "restart_required"}
            or reload.fingerprint != published_fingerprint
        ):
            msg = "Configuration reload is in progress; retry once applied."
            raise DeliveryUnavailableError(msg)
    return snapshot.runtime_config, snapshot.runtime_paths


async def _service(request: Request, user: Annotated[ClientUser, Depends(require_client_user)]) -> SharingService:
    state = ensure_app_state(request.app)
    config, paths = _sharing_snapshot(request)

    def poster(room_id: str, sender: tuple[str | None, str] | None) -> AgentBot | None:
        if state.room_bots is None or state.room_members is None or state.room_state is None:
            return None
        return room_poster(state.room_bots, room_id, sender=sender)

    async def live[Result](reader: Callable[[str], Awaitable[Result]] | None, room_id: str) -> Result:
        if reader is None:
            msg = "The live Matrix room reader is unavailable."
            raise DeliveryUnavailableError(msg)
        try:
            return await reader(room_id)
        except HTTPException as error:
            msg = "The live Matrix room reader is unavailable."
            raise DeliveryUnavailableError(msg) from error

    def recheck_user() -> None:
        if authenticated_client_user_id(request) != user.user_id:
            msg = "The authenticated sharing requester changed."
            raise ForbiddenError(msg)

    return SharingService(
        user.user_id,
        config,
        paths,
        MatrixSharingAccess(
            paths,
            poster,
            lambda room_id: live(state.room_members, room_id),
            lambda room_id: live(state.room_state, room_id),
        ),
        current_config=lambda: _sharing_snapshot(request, refresh=True)[0],
        recheck_user=recheck_user,
    )


_Service = Annotated[SharingService, Depends(_service)]
_Limit = Annotated[int, Query(ge=1, le=100)]
_RecordID = Annotated[str, Path(max_length=128)]


@router.get("/items")
async def _list_items(service: _Service, cursor: Cursor | None = None, limit: _Limit = 50) -> dict[str, object]:
    """List the client's own private share queue, in stable cursor order."""
    items, next_cursor = await run_blocking_until_complete(service.store.list_items, cursor, limit)
    return {"items": [item.view() for item in items], "next_cursor": next_cursor}


@router.post("/items", status_code=201)
async def _create_item(body: ItemCreate, service: _Service) -> dict[str, object]:
    """Stage a private share item and apply any consented standing rule."""
    return (await service.stage(body)).view()


@router.get("/items/{item_id}")
async def _get_item(item_id: _RecordID, service: _Service) -> dict[str, object]:
    """Read an owned share item."""
    return (await run_blocking_until_complete(service.store.get_item, item_id)).view()


@router.patch("/items/{item_id}")
async def _update_item(item_id: _RecordID, body: ItemPatch, service: _Service) -> dict[str, object]:
    """Edit an unexpired pending item without modifying its source."""
    return (await service.edit_item(item_id, body)).view()


@router.delete("/items/{item_id}", status_code=204)
async def _delete_item(item_id: _RecordID, service: _Service) -> Response:
    """Delete an owned item without discarding a reserved delivery."""
    await run_blocking_until_complete(service.store.delete_item, item_id)
    return Response(status_code=204)


@router.post("/items/{item_id}/share")
async def _share_item(item_id: _RecordID, body: ShareRequest, service: _Service) -> dict[str, object]:
    """Deliver an owned item to an authorized Matrix room or resume its pinned transaction."""
    return (await service.share(item_id, body)).view()


@router.post("/items/{item_id}/dismiss")
async def _dismiss_item(item_id: _RecordID, service: _Service) -> dict[str, object]:
    """Dismiss a draft or an unconfirmed delivery whose lease has expired."""
    return (await run_blocking_until_complete(service.store.dismiss_item, item_id)).view()


@router.get("/rules")
async def _list_rules(service: _Service, cursor: Cursor | None = None, limit: _Limit = 50) -> dict[str, object]:
    """List the client's own standing sharing rules."""
    rules, next_cursor = await run_blocking_until_complete(service.store.list_rules, cursor, limit)
    return {"rules": [rule.view() for rule in rules], "next_cursor": next_cursor}


@router.post("/rules", status_code=201)
async def _create_rule(body: RuleCreate, service: _Service) -> dict[str, object]:
    """Create a standing rule; automatic delivery requires live authorization and confirmation."""
    return (await service.save_rule(body)).view()


@router.patch("/rules/{rule_id}")
async def _update_rule(rule_id: _RecordID, body: RulePatch, service: _Service) -> dict[str, object]:
    """Edit a rule and invalidate or explicitly renew its automatic sharing consent."""
    return (await service.save_rule(body, rule_id=rule_id)).view()


@router.delete("/rules/{rule_id}", status_code=204)
async def _delete_rule(rule_id: _RecordID, service: _Service) -> Response:
    """Delete an owned standing rule."""
    await run_blocking_until_complete(service.store.delete_rule, rule_id)
    return Response(status_code=204)
