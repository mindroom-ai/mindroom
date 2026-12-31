"""Thin capability-authenticated transport for response-owned CLI operations."""

from __future__ import annotations

__all__ = [
    "bind_agent_cli_registry",
    "cancel_call",
    "get_call",
    "get_call_result",
    "router",
    "stream_call",
    "submit_operation",
    "write_call_stdin",
]

import math
import time
from contextlib import aclosing
from typing import TYPE_CHECKING
from uuid import UUID

from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import ValidationError
from starlette.responses import Response, StreamingResponse

from mindroom.agent_cli.json_io import (
    MAX_ENVELOPE_BYTES,
    STREAM_SHUTDOWN_LINE,
    STREAM_SHUTDOWN_QUERY,
    canonical_json,
    read_json,
)
from mindroom.agent_cli.protocol import parse_operation
from mindroom.agent_cli.session import (
    CliAuthenticationError,
    CliBashWindowRequiredError,
    CliCallConflictError,
    CliOperationError,
    CliShuttingDownError,
)
from mindroom.agent_cli.shell_contract import AGENT_CLI_WINDOW_HEADER
from mindroom.api.app_state import ensure_app_state

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.agent_cli.session import CliOperationOwner, TurnToolRegistry

router = APIRouter(prefix="/api/agent-cli", tags=["agent-cli"])


def bind_agent_cli_registry(app: FastAPI, registry: TurnToolRegistry | None, *, gateway: bool = False) -> None:
    """Expose the orchestrator's registry without taking ownership of its lifetime."""
    state = ensure_app_state(app)
    state.agent_cli_registry = registry
    state.agent_cli_gateway = gateway


def _owner(request: Request, *, failure_status: int = 401) -> CliOperationOwner:
    state = ensure_app_state(request.app)
    registry = state.agent_cli_registry
    try:
        if registry is not None:
            return registry.resolve(
                request.headers.get("authorization"),
                now_ns=time.time_ns(),
                allow_gateway_only=state.agent_cli_gateway,
            )
    except CliAuthenticationError:
        pass
    raise HTTPException(status_code=failure_status, detail="Agent CLI authority is unavailable")


def _response(payload: dict[str, object]) -> Response:
    return Response(canonical_json(payload), media_type="application/json")


def _waited_response(request: Request, receipt: dict[str, object], *, failure_status: int = 401) -> Response:
    """Answer a request that may have waited only if its bearer still holds: it can expire or be revoked meanwhile."""
    _owner(request, failure_status=failure_status)
    return _response(receipt)


async def _bounded_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_ENVELOPE_BYTES:
            raise HTTPException(status_code=413, detail="Agent CLI request exceeds 64 KiB")
        body.extend(chunk)
    return bytes(body)


@router.post("/operations")
async def submit_operation(request: Request) -> Response:
    """Authenticate before streaming/parsing any untrusted discriminated body."""
    owner = _owner(request)
    body = await _bounded_body(request)
    waits = False
    try:
        operation = parse_operation(read_json(body))
        waits = operation.operation == "tools.call" and bool(operation.submit_wait)
        result = await owner.operation(operation, window=request.headers.get(AGENT_CLI_WINDOW_HEADER))
        if waits:
            # The grant can expire during the wait. Hide the receipt without claiming the call never ran.
            return _waited_response(request, result, failure_status=503)
        return _response(result)
    except CliShuttingDownError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except CliAuthenticationError:
        raise HTTPException(status_code=503 if waits else 401, detail="Agent CLI authority is unavailable") from None
    except (CliCallConflictError, CliBashWindowRequiredError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except CliOperationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except (ValidationError, ValueError):
        raise HTTPException(status_code=422, detail="Invalid Agent CLI operation") from None


@router.get("/calls/{call_id}")
async def get_call(
    request: Request,
    call_id: str,
    wait: float = 0.0,
    after_progress: int | None = None,
) -> Response:
    """Hide absent and other-owner receipts behind the identical auth response."""
    owner = _owner(request)
    if not math.isfinite(wait) or wait < 0 or (after_progress is not None and after_progress < 0):
        raise HTTPException(status_code=422, detail="Invalid Agent CLI wait duration")
    try:
        receipt = await owner.get_call(
            str(UUID(call_id)),
            wait=wait,
            after_progress=after_progress,
            window=request.headers.get(AGENT_CLI_WINDOW_HEADER),
        )
    except CliShuttingDownError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (CliAuthenticationError, ValueError):
        raise HTTPException(status_code=401, detail="Agent CLI authority is unavailable") from None
    return _waited_response(request, receipt)


@router.get("/calls/{call_id}/result")
async def get_call_result(request: Request, call_id: str) -> Response:
    """Return a complete structured result without the receipt envelope limit."""
    owner = _owner(request)
    try:
        result = owner.get_call_result(str(UUID(call_id)), window=request.headers.get(AGENT_CLI_WINDOW_HEADER))
    except (CliAuthenticationError, ValueError):
        raise HTTPException(status_code=401, detail="Agent CLI authority is unavailable") from None
    return Response(result, media_type="application/json", headers={"Cache-Control": "no-store"})


@router.post("/calls/{call_id}/cancel")
async def cancel_call(request: Request, call_id: str) -> Response:
    """Idempotently cancel one owned call without requiring a free capacity slot."""
    owner = _owner(request)
    try:
        receipt = await owner.cancel_call(str(UUID(call_id)), window=request.headers.get(AGENT_CLI_WINDOW_HEADER))
    except (CliAuthenticationError, ValueError):
        raise HTTPException(status_code=401, detail="Agent CLI authority is unavailable") from None
    return _waited_response(request, receipt)


@router.get("/calls/{call_id}/stream")
async def stream_call(request: Request, call_id: str) -> Response:
    """Stream one owned call's command output to its only reader as it arrives, then the call's receipt.

    One JSON object per line. The reader sets the pace: MindRoom holds a few frames, and the command waits to
    write more. A reader that leaves cancels the call, unless shutdown hands it back to the owner.
    """
    owner = _owner(request)

    def authorized() -> bool:
        try:
            return _owner(request) is owner
        except HTTPException:
            return False

    try:
        frames = owner.stream_call(
            str(UUID(call_id)),
            window=request.headers.get(AGENT_CLI_WINDOW_HEADER),
            authorize_drain=authorized if request.query_params.get(STREAM_SHUTDOWN_QUERY) == "1" else None,
        )
    except CliCallConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except (CliAuthenticationError, ValueError):
        raise HTTPException(status_code=401, detail="Agent CLI authority is unavailable") from None

    async def lines() -> AsyncIterator[bytes]:
        async with aclosing(frames):
            async for frame in frames:
                if frame is None:
                    # The owner rechecked authority before selecting this non-worker control.
                    yield STREAM_SHUTDOWN_LINE
                elif not authorized():
                    return
                else:
                    yield canonical_json(frame).encode() + b"\n"

    # Proxies must pass each line on as it comes instead of collecting the response.
    headers = {"X-Accel-Buffering": "no", "Cache-Control": "no-store"}
    return StreamingResponse(lines(), media_type="application/x-ndjson", headers=headers)


@router.post("/calls/{call_id}/stdin")
async def write_call_stdin(request: Request, call_id: str) -> Response:
    """Write the next chunk ``{seq, b, eof}`` to the stdin of one owned streamed call's command.

    Answers once the chunk has left for the command, with whether its stdin takes more; 504 means the command
    has not read yet and the same chunk should be sent again.
    """
    owner = _owner(request)
    try:
        call = str(UUID(call_id))
    except ValueError:
        raise HTTPException(status_code=401, detail="Agent CLI authority is unavailable") from None
    try:
        match read_json(await _bounded_body(request)):
            case {"seq": int(seq), "b": str(data), "eof": bool(eof)} if seq >= 0 and not isinstance(seq, bool):
                pass
            case _:
                raise ValueError  # noqa: TRY301 - Every malformed chunk gets the one answer.
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid stdin chunk") from None
    try:
        still_open = await owner.write_stdin(
            call,
            seq,
            data,
            eof=eof,
            window=request.headers.get(AGENT_CLI_WINDOW_HEADER),
        )
    except CliAuthenticationError:
        raise HTTPException(status_code=401, detail="Agent CLI authority is unavailable") from None
    except TimeoutError:
        raise HTTPException(status_code=504, detail="The command has not read its stdin yet") from None
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    return _waited_response(request, {"open": still_open})
