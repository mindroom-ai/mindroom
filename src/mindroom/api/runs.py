"""Submit, read, follow and cancel detached agent runs."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from time import monotonic
from typing import TYPE_CHECKING

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from mindroom.api.app_state import app_state
from mindroom.api.config_lifecycle import bind_current_request_snapshot
from mindroom.api.openai_compat import (
    agent_is_offered,
    authenticate_request,
    requester_allows_model,
    requester_authority,
)
from mindroom.api.openai_streaming_protocol import error_response
from mindroom.authorization import ReplyMembershipPendingError
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.event_journal.api_runs import MAX_EVENT_NUMBER
from mindroom.requester_identity import resolve_human_requester_alias

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.api.run_service import RunService
    from mindroom.event_journal.api_runs import ApiRun

__all__ = ["router"]
router = APIRouter(prefix="/v1/runs", tags=["Runs"])


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent: str
    input: str


def _caller(request: Request) -> tuple[str, str | None] | JSONResponse:
    snapshot = bind_current_request_snapshot(request)
    caller = authenticate_request(request, request.headers.get("Authorization"), snapshot.runtime_paths)
    if isinstance(caller, JSONResponse):
        return caller
    person = caller.requester_id
    if person is not None and snapshot.runtime_config is not None:
        person = resolve_human_requester_alias(person, snapshot.runtime_config, snapshot.runtime_paths)
    return person or caller.session_namespace, person


async def _public(service: RunService, row: ApiRun, status: int = 200) -> JSONResponse:
    unknown = await service.store.unknown_calls(row)
    fields = ["id", "agent", "state", "output", "error", "cost_usd", "restarts", "last_event", "created_at", "ended_at"]
    return JSONResponse(
        {**{key: value for key, value in asdict(row).items() if key in fields}, "unknown_calls": unknown},
        status_code=status,
    )


@router.post("")
async def _submit(request: Request) -> JSONResponse:  # noqa: C901, PLR0911 - ordered admission refusals
    """Start one agent independently of the client's connection."""
    caller = _caller(request)
    if isinstance(caller, JSONResponse):
        return caller
    service = app_state(request.app).run_service
    snapshot = bind_current_request_snapshot(request)
    config = snapshot.runtime_config
    if service is None or not service.ready or config is None:
        return error_response(503, "Run service is not ready", error_type="server_error")
    try:
        body = _Input.model_validate_json(await request.body())
    except ValidationError:
        return error_response(400, "Invalid request body")
    key = request.headers.get("Idempotency-Key")
    if not body.input.strip() or "\x00" in body.input or (key is not None and "\x00" in key):
        return error_response(400, "Invalid run input or idempotency key")
    if key is not None and (existing := await service.store.replay(caller[0], key)) is not None:
        if (existing.agent, existing.input) != (body.agent, body.input):
            return error_response(409, "Idempotency key already names a different run")
        return await _public(service, existing)
    if not agent_is_offered(body.agent, config):
        return error_response(404, "Agent is not offered on /v1", code="model_not_found")
    authority = requester_authority(request.app, caller[1], config, snapshot.runtime_paths)
    try:
        if isinstance(authority, JSONResponse) or not requester_allows_model(
            body.agent,
            authority,
            require_resolved_membership=True,
        ):
            return error_response(403, "Requester is not authorized for this agent", code="permission_denied")
    except ReplyMembershipPendingError:
        await app_state(request.app).runtime.refresh_agent_reply_memberships_when_needed()
        return error_response(503, "Room membership is still loading; try again", error_type="server_error")
    try:
        row, created = await run_coroutine_until_complete(service.submit(*caller, key, body.agent, body.input))
    except RuntimeError:
        return error_response(503, "Run service is not ready", error_type="server_error")
    if (row.agent, row.input) != (body.agent, body.input):
        return error_response(409, "Idempotency key already names a different run")
    return await _public(service, row, 202 if created else 200)


async def _lookup(request: Request, run_id: str) -> tuple[RunService, ApiRun] | JSONResponse:
    caller = _caller(request)
    if isinstance(caller, JSONResponse):
        return caller
    service = app_state(request.app).run_service
    if service is None or (row := await service.store.get(run_id, caller[0])) is None:
        return error_response(404, "Run not found")
    return service, row


@router.get("/{run_id}")
async def _get_run(request: Request, run_id: str) -> JSONResponse:
    """Read the caller's run."""
    found = await _lookup(request, run_id)
    return found if isinstance(found, JSONResponse) else await _public(*found)


@router.post("/{run_id}/cancel")
async def _cancel(request: Request, run_id: str) -> JSONResponse:
    """Save the caller's request to stop this run."""
    found = await _lookup(request, run_id)
    if isinstance(found, JSONResponse):
        return found
    service, row = found
    try:
        row = await run_coroutine_until_complete(service.cancel(row))
    except RuntimeError:
        return error_response(503, "Run service is not ready", error_type="server_error")
    return await _public(service, row)


@router.get("/{run_id}/events", response_model=None)
async def _events(request: Request, run_id: str) -> JSONResponse | StreamingResponse:
    """Follow stored and live events without owning the task."""
    found = await _lookup(request, run_id)
    if isinstance(found, JSONResponse):
        return found
    try:
        cursors = (int(request.query_params.get("after", "0")), int(request.headers.get("Last-Event-ID", "0")))
    except ValueError:
        cursors = (-1,)
    if any(not 0 <= cursor <= MAX_EVENT_NUMBER for cursor in cursors):
        return error_response(400, "Invalid event cursor")
    return StreamingResponse(_follow(*found, max(cursors)), media_type="text/event-stream")


async def _follow(service: RunService, row: ApiRun, after: int) -> AsyncIterator[str]:  # noqa: C901, PLR0912
    offset, heartbeat = 0, monotonic() + 15
    while True:
        live = service.live(row.id)
        if live is None:
            current = await service.store.get(row.id, row.caller)
            if current is None:
                return
            through, text, done = current.last_event, "", current.ended_at is not None
        else:
            async with live.condition:
                if live.last_event <= after and len(live.text) == offset and not live.done:
                    try:
                        async with asyncio.timeout(15):
                            await live.condition.wait()
                    except TimeoutError:
                        pass
                through, text, done = live.last_event, live.text, live.done
        if through > after:
            heartbeat = monotonic() + 15
            for event in await service.store.events(row.id, after, through):
                yield f"id: {event.number}\nevent: {event.kind}\ndata: {json.dumps(event.data)}\n\n"
                if event.kind == "ended":
                    return
                if event.kind == "message":
                    offset = 0
            after = through
        if not done and text[offset:]:
            heartbeat = monotonic() + 15
            yield f"event: text\ndata: {json.dumps({'text': text[offset:]})}\n\n"
            offset = len(text)
        if done:
            return
        if live is None:
            await asyncio.sleep(1)
        if monotonic() >= heartbeat:
            heartbeat = monotonic() + 15
            yield ": keep-alive\n\n"
