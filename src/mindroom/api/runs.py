"""Submit, read, follow and cancel detached agent runs."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from typing import TYPE_CHECKING

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from mindroom.api.app_state import app_state
from mindroom.api.config_lifecycle import bind_current_request_snapshot
from mindroom.api.openai_compat import authenticate_request, requester_allows_model, requester_authority
from mindroom.api.openai_streaming_protocol import error_response
from mindroom.api.run_service import agent_is_offered, unknown_calls
from mindroom.authorization import ReplyMembershipPendingError
from mindroom.background_tasks import run_coroutine_until_complete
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
    assert service.store is not None
    events = [event for event in await service.store.events(row.id, 0) if event.number <= row.last_event]
    unknown = (
        unknown_calls(events)
        if row.ended_at
        else next(
            (event.data["unknown_calls"] for event in reversed(events) if event.kind == "restarted"),
            [],
        )
    )
    fields = ["id", "agent", "state", "output", "error", "cost_usd", "restarts", "last_event", "created_at", "ended_at"]
    return JSONResponse(
        {**{key: value for key, value in asdict(row).items() if key in fields}, "unknown_calls": unknown},
        status_code=status,
    )


@router.post("")
async def submit(request: Request) -> JSONResponse:  # noqa: PLR0911 - ordered admission refusals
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
    if not agent_is_offered(body.agent, config):
        return error_response(404, "Agent is not offered on /v1", code="model_not_found")
    authority = requester_authority(request.app, caller[1], config, snapshot.runtime_paths)
    try:
        if isinstance(authority, JSONResponse) or not requester_allows_model(body.agent, authority):
            return error_response(403, "Requester is not authorized for this agent", code="permission_denied")
    except ReplyMembershipPendingError:
        pass  # The task waits for membership before it can run.
    try:
        row, created = await run_coroutine_until_complete(service.submit(*caller, key, body.agent, body.input))
    except RuntimeError:
        return error_response(503, "Run service is not ready", error_type="server_error")
    if (row.agent, row.input) != (body.agent, body.input):
        return error_response(409, "Idempotency key already names a different run")
    return await _public(service, row, 202 if created else 200)


@router.get("/{run_id}", response_model=None)
@router.get("/{run_id}/events", response_model=None)
@router.post("/{run_id}/cancel", response_model=None)
async def run_resource(request: Request, run_id: str) -> JSONResponse | StreamingResponse:
    """Read, follow or cancel a run visible to this caller."""
    caller = _caller(request)
    if isinstance(caller, JSONResponse):
        return caller
    service = app_state(request.app).run_service
    if service is None or service.store is None or (row := await service.store.get(run_id, caller[0])) is None:
        return error_response(404, "Run not found")
    if request.method == "POST":
        row = await run_coroutine_until_complete(service.cancel(row))
    if not request.url.path.endswith("/events"):
        return await _public(service, row)
    try:
        after = int(request.query_params.get("after", request.headers.get("Last-Event-ID", "0")))
    except ValueError:
        after = -1
    if not 0 <= after <= 2**63 - 1:
        return error_response(400, "Invalid event cursor")
    return StreamingResponse(_follow(service, row, after), media_type="text/event-stream")


async def _follow(service: RunService, row: ApiRun, after: int) -> AsyncIterator[str]:
    assert service.store is not None
    offset = 0
    live = service.live(row.id)
    condition = live.condition if live else asyncio.Condition()
    while True:
        frames = []
        async with condition:
            current = await service.store.get(row.id, row.caller)
            for event in await service.store.events(row.id, after):
                after = event.number
                frames.append(f"id: {after}\nevent: {event.kind}\ndata: {json.dumps(event.data)}\n\n")
                if event.kind == "message":
                    offset = 0
            text = live.text if live and service.live(row.id) is live else ""
            if text[offset:]:
                frames.append(f"event: text\ndata: {json.dumps({'text': text[offset:]})}\n\n")
                offset = len(text)
            if service.ready and not frames and current and not current.ended_at:
                try:
                    await asyncio.wait_for(condition.wait(), 15)
                except TimeoutError:
                    frames.append(": keep-alive\n\n")
        for frame in frames:
            yield frame
        if current is None or current.ended_at or not service.ready:
            return
        if live is None and (live := service.live(row.id)) is not None:
            condition = live.condition
