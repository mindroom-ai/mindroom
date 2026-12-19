"""Chat clients' routes to the workspaces of a room's agents: list them, read and change their files, follow changes.

Routes authenticate with a client session or a raw file ticket and check ``RoomReader`` on each request, so a
workspace opens only while the room and the agent's access rules let the caller use that agent there. The agent's user
ID names the workspace; its folder is the one a turn of that agent for this caller in this room uses, never a path
from the request, and file paths are relative to it (see ``mindroom.workspace_files.operations``). The change stream
rechecks the caller as a terminal's stream does.
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import os
import secrets
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal, Self

from anyio import CancelScope
from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, model_validator

from mindroom.api import agent_streams
from mindroom.api.config_lifecycle import bind_current_request_snapshot
from mindroom.plugin_http import ClientUser, RoomReader, client_stream, require_room_reader, stream_room_reader
from mindroom.room_agent_access import AgentWorkspace, room_execution_identity
from mindroom.runtime_resolution import resolve_agent_runtime, resolve_agent_storage
from mindroom.workspace_files import operations, raw
from mindroom.workspace_files.watch import workspace_changes

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from starlette.types import Receive, Scope, Send

__all__ = [
    "DIRECT_HTTP_ONLY_ENDPOINTS",
    "OpenWorkspace",
    "RawTicket",
    "create_raw_ticket",
    "delete",
    "follow_changes",
    "list_folder",
    "list_workspaces",
    "make_folder",
    "move",
    "read_file",
    "read_raw_file",
    "router",
    "save_file",
]

router = APIRouter(prefix="/api/rooms/{room_id}", tags=["workspace-files"])

_Room = Annotated[RoomReader, Depends(require_room_reader)]
_RAW_TICKET_KEY = secrets.token_bytes(32)


@dataclass(frozen=True)
class OpenWorkspace:
    """A workspace the caller may open in the room, named by its agent."""

    agent_user_id: str
    display_name: str
    private: bool
    """Whether the agent is private, so this caller's workspace is their own."""
    files: Literal["read", "write"]
    terminal: Literal["none", "watch", "type"]
    """What the caller may do in the agent's terminals, as the terminal routes allow it."""


@dataclass(frozen=True)
class RawTicket:
    """A temporary credential for requests for one workspace file."""

    ticket: str
    expires_at: int


class _Save(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    content: str
    encoding: Literal["utf-8", "base64"] = "utf-8"
    etag: str | None = None
    create: bool = False

    @model_validator(mode="after")
    def _create_or_etag(self) -> Self:
        if self.create and self.etag is not None:
            msg = "A save that creates the file can't also name its etag."
            raise ValueError(msg)
        return self


class _Path(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str


class _Move(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    to: str


def _with_files(workspace: AgentWorkspace) -> AgentWorkspace:
    if workspace.files == "none":
        raise HTTPException(403, "This agent's tools reach no files.")
    return workspace


async def _opened(room: RoomReader, agent_user_id: str) -> AgentWorkspace:
    return _with_files(await room.agent(agent_user_id))


async def _writable(room: RoomReader, agent_user_id: str) -> AgentWorkspace:
    workspace = await _opened(room, agent_user_id)
    if workspace.files != "write":
        raise HTTPException(403, "You may only read this workspace.")
    return workspace


async def _made_root(request: Request, room: RoomReader, room_id: str, agent_user_id: str) -> Path:
    """Return the root of a workspace the caller may change, made as the agent's first turn for them would make it."""
    workspace = await _writable(room, agent_user_id)
    exists = workspace.root.is_dir()
    if exists and not workspace.private:
        return workspace.root
    paths = bind_current_request_snapshot(request).runtime_paths
    identity = room_execution_identity(workspace.name, room.user.user_id, room_id, workspace.config, paths)
    if exists:
        storage = resolve_agent_storage(workspace.name, workspace.config, paths, identity)
        if not await asyncio.to_thread(storage.workspace_is_reserved, paths):
            return workspace.root
    # The same config, paths and identity the room's check resolved this root from.
    await asyncio.to_thread(resolve_agent_runtime, workspace.name, workspace.config, paths, identity, create=True)
    return workspace.root


@router.get("/workspaces")
async def list_workspaces(room: _Room) -> dict[str, list[OpenWorkspace]]:
    """Return the workspaces the caller may open in the room, in config order, with what they may do in each."""
    return {
        "workspaces": [
            OpenWorkspace(
                workspace.user_id,
                workspace.display_name,
                workspace.private,
                workspace.files,
                workspace.terminal,
            )
            for workspace in await room.agents()
            if workspace.files != "none"
        ],
    }


@router.get("/agents/{agent_user_id}/workspace/folder")
async def list_folder(room: _Room, agent_user_id: str, path: str = "") -> operations.Folder:
    """Return one folder's entries, folders first; a missing workspace root lists empty."""
    workspace = await _opened(room, agent_user_id)
    return await asyncio.to_thread(operations.list_folder, workspace.root, path)


@router.get("/agents/{agent_user_id}/workspace/file")
async def read_file(room: _Room, agent_user_id: str, path: str) -> operations.FileContent:
    """Return a file's content with its etag, answering 413 for one over 5 MiB."""
    workspace = await _opened(room, agent_user_id)
    return await asyncio.to_thread(operations.read_file, workspace.root, path)


async def _file_io[T](call: Callable[..., T], *args: object, discard: Callable[[T], None] | None = None) -> T:
    """Run a raw file operation without leaving its descriptor in use on cancellation."""
    # A cancelled await cannot stop the thread. Wait for it before closing an fd it uses, or discard the fd it opened.
    task = asyncio.create_task(asyncio.to_thread(call, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with CancelScope(shield=True):
            while not task.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.wait({task})
        if not task.cancelled() and task.exception() is None and discard is not None:
            discard(task.result())
        raise


async def _open_raw(
    open_file: Callable[[Path, str], operations.OpenedRawFile],
    root: Path,
    path: str,
) -> operations.OpenedRawFile:
    return await _file_io(open_file, root, path, discard=lambda opened: os.close(opened.fd))


def _raw_root_id(root: Path) -> str:
    """Identify the resolved workspace without exposing its filesystem path in the ticket."""
    return hmac.digest(_RAW_TICKET_KEY, b"workspace-root\0" + os.fsencode(root), "sha256").hex()


@router.post("/agents/{agent_user_id}/workspace/raw-ticket")
async def create_raw_ticket(
    response: Response,
    room: _Room,
    room_id: str,
    agent_user_id: str,
    body: _Path,
) -> RawTicket:
    """Authorize short-lived playback of a file this client session may read."""
    workspace = await _opened(room, agent_user_id)
    opened = await _open_raw(operations.open_raw_file, workspace.root, body.path)
    try:
        ticket, expires_at = raw.sign_raw_ticket(
            _RAW_TICKET_KEY,
            user_id=room.user.user_id,
            room_id=room_id,
            agent_user_id=agent_user_id,
            root_id=_raw_root_id(workspace.root),
            path=opened.path,
            ttl_seconds=raw.DEFAULT_TICKET_TTL_SECONDS,
        )
    finally:
        os.close(opened.fd)
    response.headers["Cache-Control"] = "no-store"
    return RawTicket(ticket, expires_at)


async def _raw_chunks(fd: int, offset: int, length: int) -> AsyncIterator[bytes]:
    while length and (chunk := await _file_io(os.pread, fd, min(length, 65536), offset)):
        yield chunk
        offset += len(chunk)
        length -= len(chunk)


class _RawResponse(StreamingResponse):
    """Own the descriptor even if sending stops before the body iterator starts."""

    def __init__(self, fd: int, start: int, length: int, status_code: int, headers: dict[str, str]) -> None:
        super().__init__(_raw_chunks(fd, start, length), status_code=status_code, headers=headers)
        self._fd = fd

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Stream the response and release its descriptor even if sending fails."""
        try:
            await super().__call__(scope, receive, send)
        finally:
            os.close(self._fd)


def _require_raw_ticket(ticket: str | None) -> raw.RawTicketClaims:
    """Verify a raw file ticket or answer 401."""
    if not ticket:
        raise HTTPException(401, "A raw file ticket is required.")
    try:
        return raw.verify_raw_ticket(_RAW_TICKET_KEY, ticket)
    except raw.InvalidRawTicketError:
        raise HTTPException(401, "The raw file ticket is invalid or expired.") from None


async def _raw_file_response(
    request: Request,
    fd: int,
    size: int,
    name: str,
) -> Response:
    """Prepare a raw file reply, closing the descriptor unless the streaming response takes ownership."""
    streaming = False
    try:
        headers = {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Accept-Ranges": "bytes",
        }
        start, end, status = 0, size - 1, 200
        # Range is for GET only, and this route has no validators that could match If-Range.
        if request.method == "GET" and "if-range" not in request.headers:
            try:
                byte_range = raw.parse_byte_range(request.headers.get("range"), size)
            except raw.UnsatisfiableRangeError:
                headers.update({"Content-Range": f"bytes */{size}", "Content-Length": "0"})
                return Response(status_code=416, headers=headers)
            if byte_range is not None:
                start, end, status = byte_range.start, byte_range.end, 206
                headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        length = end - start + 1
        head = await _file_io(os.pread, fd, 4096, 0)
        media_type, disposition = raw.sniff_safe_media(name, head)
        headers["Content-Type"] = media_type
        headers["Content-Disposition"] = raw.content_disposition(disposition, name)
        headers["Content-Length"] = str(length)
        if request.method == "HEAD" or length == 0:
            return Response(status_code=status, headers=headers)
        response = _RawResponse(fd, start, length, status, headers)
        streaming = True
        return response
    finally:
        if not streaming:
            os.close(fd)


# FastAPI assigns a single OpenAPI operation ID to a multi-method route.
@router.api_route("/agents/{agent_user_id}/workspace/raw", methods=["GET", "HEAD"], include_in_schema=False)
async def read_raw_file(request: Request, room_id: str, agent_user_id: str, ticket: str | None = None) -> Response:
    """Stream a confined file (or a byte range) if the ticket's user can still read it."""
    claims = _require_raw_ticket(ticket)
    if (claims.room_id, claims.agent_user_id) != (room_id, agent_user_id):
        raise HTTPException(403, "The raw file ticket is for another workspace.")
    room = await stream_room_reader(request, ClientUser(claims.user_id), room_id)
    workspace = await _opened(room, agent_user_id)
    if claims.root_id != _raw_root_id(workspace.root):
        raise HTTPException(403, "The agent's workspace moved for you.")
    opened = await _open_raw(operations.reopen_raw_file, workspace.root, claims.path)
    return await _raw_file_response(request, opened.fd, opened.size, opened.name)


DIRECT_HTTP_ONLY_ENDPOINTS: frozenset[object] = frozenset({create_raw_ticket, read_raw_file})


@router.put("/agents/{agent_user_id}/workspace/file", response_model=operations.Saved)
async def save_file(
    request: Request,
    room: _Room,
    room_id: str,
    agent_user_id: str,
    body: _Save,
) -> operations.Saved | JSONResponse:
    """Save a file; given ``etag``, only while the file has it, else 409 with the file's current etag.

    With ``create``, only where nothing is, else 409.
    """
    try:
        payload = body.content.encode() if body.encoding == "utf-8" else base64.b64decode(body.content, validate=True)
    except ValueError:  # Half of a surrogate pair, or text that is not base64.
        raise HTTPException(400, f"content is not valid {body.encoding}.") from None
    root = await _made_root(request, room, room_id, agent_user_id)
    if body.create:
        return await asyncio.to_thread(operations.create_file, root, body.path, payload)
    try:
        return await asyncio.to_thread(operations.save_file, root, body.path, payload, body.etag)
    except operations.StaleEtagError as stale:
        return JSONResponse({"detail": str(stale), "etag": stale.etag}, status_code=409)


@router.post("/agents/{agent_user_id}/workspace/folder", status_code=204)
async def make_folder(request: Request, room: _Room, room_id: str, agent_user_id: str, body: _Path) -> None:
    """Make a folder and the folders above it; 409 when something is already there."""
    root = await _made_root(request, room, room_id, agent_user_id)
    await asyncio.to_thread(operations.make_folder, root, body.path)


@router.post("/agents/{agent_user_id}/workspace/move", status_code=204)
async def move(room: _Room, agent_user_id: str, body: _Move) -> None:
    """Move or rename a file, folder or link; 409 when ``to`` is taken."""
    workspace = await _writable(room, agent_user_id)
    await asyncio.to_thread(operations.move, workspace.root, body.path, body.to)


@router.delete("/agents/{agent_user_id}/workspace/entry", status_code=204)
async def delete(room: _Room, agent_user_id: str, path: str) -> None:
    """Delete a file, a link, or a folder with everything in it."""
    workspace = await _writable(room, agent_user_id)
    await asyncio.to_thread(operations.delete, workspace.root, path)


@router.websocket("/agents/{agent_user_id}/workspace/changes")
async def follow_changes(websocket: WebSocket, room_id: str, agent_user_id: str) -> None:
    """Send ``{"type": "ready"}`` once following, then ``{"type": "changed", "paths": [...]}`` for each batch of changes.

    It closes with 1008 once the workspace is no longer open to the caller or moved, and 1013 while that can't be told.
    """
    async with client_stream(websocket, room_id) as user:
        try:
            workspace = await _opened(await stream_room_reader(websocket, user, room_id), agent_user_id)
            async with workspace_changes(workspace.root) as next_changes:
                await websocket.send_json({"type": "ready"})
                await agent_streams.until_first(
                    _send_changes(websocket, next_changes),
                    _until_closed(websocket),
                    _recheck(agent_streams.rechecked(websocket, user, room_id, agent_user_id), workspace),
                )
        except HTTPException as error:
            await agent_streams.close_answering(websocket, error.status_code, error.detail)
        except WebSocketDisconnect:
            pass


async def _send_changes(websocket: WebSocket, next_changes: Callable[[], Awaitable[list[str]]]) -> None:
    while True:
        paths = await next_changes()
        # A client that stopped reading blocks the send, and with it the follower's own overflow answer.
        try:
            async with asyncio.timeout(agent_streams.RECHECK_SECONDS):
                await websocket.send_json({"type": "changed", "paths": paths})
        except TimeoutError:
            raise HTTPException(503, "The client stopped reading changes; connect again.") from None


async def _until_closed(websocket: WebSocket) -> None:
    """Return once the client closes the stream; what it sends is ignored."""
    while (await websocket.receive())["type"] != "websocket.disconnect":
        pass


async def _recheck(rechecked: AsyncIterator[AgentWorkspace], workspace: AgentWorkspace) -> None:
    async for current in rechecked:
        if _with_files(current).root != workspace.root:
            raise HTTPException(403, "The agent's workspace moved for you.")
