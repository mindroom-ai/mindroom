"""Capability-authenticated routes for a workflow attempt: its run, its nodes, progress and report."""

from __future__ import annotations

import asyncio
import base64
from contextlib import closing, contextmanager
from dataclasses import asdict
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError
from starlette.concurrency import iterate_in_threadpool

from mindroom.bounded_bytes import ByteLimitExceededError, collect_bounded_bytes
from mindroom.json_utils import has_only_finite_numbers
from mindroom.script_runs.broker import (
    ScriptBrokerAuthenticationError,
    ScriptRuntimeUnavailableError,
    WorkflowAttemptRevokedError,
)
from mindroom.script_runs.models import ScriptRunRecord
from mindroom.workflow_runs import amendments, nodes
from mindroom.workflow_runs.engine import WorkflowEngine
from mindroom.workflow_runs.models import NodeRequest
from mindroom.workflow_runs.store import SupersededAttemptError, WorkflowRunStoreError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from mindroom.workflow_runs.models import WorkflowNode

__all__ = [
    "append_log",
    "bind_workflow_engine",
    "finish",
    "node_receipt",
    "node_result",
    "router",
    "run_info",
    "saved_source",
    "set_status",
    "submit_node",
]

_MAX_REQUEST_BYTES = 1024 * 1024
_MAX_REPORT_BYTES = 8 * 1024 * 1024

router = APIRouter(prefix="/api/script-gateway/workflow/{script_run_id}", tags=["script-gateway"])


class _WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _NodeBody(_WireModel):
    key: str = Field(pattern=r"^[^@]*@\d+$", max_length=4096)
    kind: str = Field(min_length=1, max_length=32)
    args: dict[str, JsonValue]
    meta: dict[str, JsonValue] = Field(default_factory=dict)


class _LogBody(_WireModel):
    text: str


class _StatusBody(_WireModel):
    text: str | None = None


class _FinishBody(_WireModel):
    result: JsonValue = None
    error: str | None = None
    skipped_group: str | None = Field(default=None, pattern=r"^[^@]*@\d{1,19}$", max_length=4096)


def bind_workflow_engine(app: FastAPI, engine: WorkflowEngine | None) -> None:
    """Lend one app the lifecycle-owned workflow engine, or withdraw it."""
    app.state.workflow_engine = engine


async def _authenticated(
    request: Request,
    script_run_id: str,
    authorization: Annotated[str | None, Header()] = None,
) -> tuple[WorkflowEngine, ScriptRunRecord]:
    """Return the bound engine and the attempt the bearer capability names; an unknown one reads as no run at all."""
    try:
        engine: WorkflowEngine | None = request.app.state.workflow_engine
    except AttributeError:
        engine = None
    if engine is None:
        raise HTTPException(status_code=503, detail="Workflow gateway is unavailable.")
    try:
        return engine, await asyncio.to_thread(engine.broker.authenticate, script_run_id, authorization)
    except WorkflowAttemptRevokedError as exc:
        # The process proved it is an attempt of ours, and a revoked one is told to exit as a replaced one is.
        raise HTTPException(status_code=409, detail="superseded") from exc
    except ScriptBrokerAuthenticationError as exc:
        raise HTTPException(status_code=404, detail="Workflow run not found.") from exc
    except ScriptRuntimeUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


_Attempt = Annotated[tuple[WorkflowEngine, ScriptRunRecord], Depends(_authenticated)]
_Continuation = Annotated[str | None, Header(alias="X-Workflow-Continuation", max_length=128)]


@contextmanager
def _refusals() -> Iterator[None]:
    """Answer the engine's refusals with the statuses the SDK acts on: 409 makes a superseded script exit."""
    try:
        yield
    except amendments.AmendmentControl as exc:
        raise HTTPException(status_code=412, detail=exc.detail) from exc
    except SupersededAttemptError as exc:
        raise HTTPException(status_code=409, detail="superseded") from exc
    except nodes.SavedSourceMissingError as exc:
        raise HTTPException(status_code=404, detail={"source": "unpinned-missing", "message": str(exc)}) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except WorkflowRunStoreError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ScriptRuntimeUnavailableError as exc:
        # `Try again in a moment`: the SDK does, and it is no fault of the server.
        raise HTTPException(status_code=503, detail=str(exc)) from exc


async def _read[Body: _WireModel](
    request: Request,
    body_type: type[Body],
    limit: int,
    authenticated: _Attempt,
    continuation: str | None,
) -> Body | Response:
    """Parse a bounded request, making malformed candidate requests stickily reject validation."""
    try:
        result = await _parse(request, body_type, limit)
    except HTTPException:
        await _invalid_request(authenticated, continuation)
        raise
    if isinstance(result, Response):
        await _invalid_request(authenticated, continuation)
    return result


async def _invalid_request(authenticated: _Attempt, continuation: str | None) -> None:
    if continuation is not None and continuation.startswith("v:"):
        with _refusals():
            await nodes.invalid_request(*authenticated, continuation)


async def _parse[Body: _WireModel](request: Request, body_type: type[Body], limit: int) -> Body | Response:
    try:
        raw = await collect_bounded_bytes(request.stream(), max_bytes=limit)
    except ByteLimitExceededError:
        return JSONResponse({"limit": limit}, status_code=413)
    try:
        body = body_type.model_validate_json(raw)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_input=False)) from exc
    if not has_only_finite_numbers(body.model_dump()):
        raise HTTPException(status_code=422, detail="Numbers must be finite.")
    return body


@router.get("/run")
async def run_info(
    authenticated: _Attempt,
    x_workflow_skip_cut: Annotated[bool, Header()] = False,
) -> dict[str, object]:
    """Return the run's ID, attempt, arguments, and acknowledgment of skip-cut support if advertised."""
    engine, attempt = authenticated
    with _refusals():
        return await nodes.run_info(engine, attempt, supports_skip_cut=x_workflow_skip_cut)


@router.get("/sources/{name}")
async def saved_source(
    name: str,
    authenticated: _Attempt,
    key: Annotated[str | None, Query(pattern=r"^[^@]*@\d+$", max_length=4096)] = None,
    continuation: _Continuation = None,
) -> dict[str, str]:
    """Return a saved workflow's snapshotted bytes and SHA-256 for the planned call."""
    engine, attempt = authenticated
    with _refusals():
        raw, sha256 = await nodes.saved_source(engine, attempt, name, key=key, continuation=continuation)
    return {"name": name, "source_b64": base64.b64encode(raw).decode("ascii"), "sha256": sha256}


@router.post("/nodes")
async def submit_node(request: Request, authenticated: _Attempt, continuation: _Continuation = None) -> Response:
    """Save and dispatch one call of the script, and return its receipt."""
    engine, attempt = authenticated
    body = await _read(request, _NodeBody, _MAX_REQUEST_BYTES, authenticated, continuation)
    if isinstance(body, Response):
        return body
    with _refusals():
        receipt = await nodes.submit_node(
            engine,
            attempt,
            NodeRequest(body.key, body.kind, dict(body.args), dict(body.meta)),
            continuation=continuation,
        )
    return JSONResponse(asdict(receipt))


@router.get("/nodes/{node_id}")
async def node_receipt(
    node_id: str,
    authenticated: _Attempt,
    wait: Annotated[float, Query(allow_inf_nan=False)] = 0,
    x_workflow_state: Annotated[str | None, Header()] = None,
    continuation: _Continuation = None,
) -> dict[str, object]:
    """Return a node's receipt, held up to `wait` seconds until the node ends."""
    engine, attempt = authenticated
    with _refusals():
        return asdict(
            await nodes.node_receipt(
                engine,
                attempt,
                node_id,
                wait=min(max(wait, 0.0), 30.0),
                known_state=x_workflow_state,
                continuation=continuation,
            ),
        )


@router.get("/results/{node_id}")
async def node_result(node_id: str, authenticated: _Attempt, continuation: _Continuation = None) -> Response:
    """Return a node's whole result as JSON, streaming a spilled result."""
    engine, attempt = authenticated
    with _refusals():
        node = await nodes.node_record(engine, attempt, node_id, continuation=continuation)
    if node.result_file is not None:
        if continuation is not None and continuation.startswith("v:"):
            # No Content-Length: a client must wait for our coverage check before seeing the end of the body.
            body = _validate_spill(engine, attempt, node, continuation)
            return StreamingResponse(body, media_type="application/json")
        if engine.store.is_postgres:
            # Starlette iterates the synchronous generator in its thread pool; the size is already in the row.
            return StreamingResponse(
                engine.store.iter_result_bytes(node),
                media_type="application/json",
                headers={"Content-Length": str(engine.store.result_size(node))},
            )
        return FileResponse(engine.store.directory / node.result_file, media_type="application/json")
    return JSONResponse(node.result)


async def _validate_spill(
    engine: WorkflowEngine,
    attempt: ScriptRunRecord,
    node: WorkflowNode,
    continuation: str,
) -> AsyncIterator[bytes]:
    try:
        with closing(engine.store.iter_result_bytes(node)) as parts:
            async for part in iterate_in_threadpool(parts):
                yield part
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError, PermissionError):
        # The body already started; durably reject so the transport retry gets the control response.
        await nodes.result_delivery(engine, attempt, node, continuation, complete=False)
        raise
    await nodes.result_delivery(engine, attempt, node, continuation, complete=True)


@router.post("/log")
async def append_log(request: Request, authenticated: _Attempt, continuation: _Continuation = None) -> Response:
    """Add one progress line to the run."""
    engine, attempt = authenticated
    body = await _read(request, _LogBody, _MAX_REQUEST_BYTES, authenticated, continuation)
    if isinstance(body, Response):
        return body
    with _refusals():
        await nodes.write_progress(engine, attempt, body.text, status=False, continuation=continuation)
    return JSONResponse({})


@router.post("/status")
async def set_status(request: Request, authenticated: _Attempt, continuation: _Continuation = None) -> Response:
    """Replace or clear the run's live progress text."""
    engine, attempt = authenticated
    body = await _read(request, _StatusBody, _MAX_REQUEST_BYTES, authenticated, continuation)
    if isinstance(body, Response):
        return body
    with _refusals():
        await nodes.write_progress(engine, attempt, body.text, status=True, continuation=continuation)
    return JSONResponse({})


@router.post("/finish")
async def finish(request: Request, authenticated: _Attempt, continuation: _Continuation = None) -> Response:
    """Store what the script's `main` returned or raised."""
    engine, attempt = authenticated
    body = await _read(request, _FinishBody, _MAX_REPORT_BYTES, authenticated, continuation)
    if isinstance(body, Response):
        return body
    with _refusals():
        await nodes.finish(
            engine,
            attempt,
            result=body.result,
            error=body.error,
            continuation=continuation,
            skipped_group=body.skipped_group,
        )
    return JSONResponse({})
