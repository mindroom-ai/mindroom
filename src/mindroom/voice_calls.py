"""Wire API session admission to the MatrixRTC call runtime for direct WebSocket calls.

The application mounts this router at the composition layer, outside either package.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response, WebSocket, WebSocketDisconnect, status
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from mindroom.agent_reply_membership import agent_reply_membership_policy_changed
from mindroom.api import agent_streams
from mindroom.api.app_state import ensure_app_state
from mindroom.api.config_lifecycle import bind_current_request_snapshot
from mindroom.logging_config import get_logger
from mindroom.matrix_rtc.call_manager import (
    CallBusyError,
    CallUnauthorizedError,
    CallUnavailableError,
    WsCallEnd,
    direct_call_room_allowed,
)
from mindroom.matrix_rtc.ws_bridge import (
    WS_AUDIO_CHANNELS,
    WS_AUDIO_FRAME_MS,
    WS_AUDIO_SAMPLE_RATE,
    WS_MAX_INPUT_AUDIO_BYTES,
    WS_MAX_OUTPUT_AHEAD_FRAMES,
    WebSocketVoiceBridge,
)
from mindroom.plugin_http import ClientUser, client_stream, require_room_member
from mindroom.room_agent_access import admission_room_members, admit_room_agent, admitted_room_agents

if TYPE_CHECKING:
    from mindroom.matrix_rtc.call_manager import ActiveWsCall, CallManager

__all__ = ["direct_router", "discover_voice_agents", "router", "stream_voice_call"]

logger = get_logger(__name__)
router = APIRouter(prefix="/api/calls/v1/rooms/{room_id}/agents")
direct_router = APIRouter(prefix=router.prefix)
_START_TIMEOUT_S = 10
_MAX_CONTROL_BYTES = 16_384
# Cap server-side buffering before WebSocket transport handoff; clients filter stale playout by segment_id.
# The initial paced burst can land here before the writer runs; leave room for control frames too.
_OUTBOUND_LIMIT = WS_MAX_OUTPUT_AHEAD_FRAMES + 32


class _Agent(BaseModel):
    agent_name: str
    user_id: str
    display_name: str
    voice_available: bool
    busy: bool


class _Discovery(BaseModel):
    calls_enabled: bool
    agents: list[_Agent]


@router.get("")
async def discover_voice_agents(
    request: Request,
    response: Response,
    room_id: str,
    user: Annotated[ClientUser, Depends(require_room_member)],
) -> _Discovery:
    """List joined agents configured for calls that the caller may use in this room."""
    snapshot = bind_current_request_snapshot(request)
    config = snapshot.runtime_config
    paths = snapshot.runtime_paths
    state = ensure_app_state(request.app)
    response.headers["Cache-Control"] = "no-store"
    if config is None:
        raise HTTPException(503, "Voice calls are unavailable.")
    result = _Discovery(calls_enabled=config.calls.enabled, agents=[])
    if not config.calls.agents:
        return result
    runtime = state.embedded
    if runtime is None or any(
        agent_reply_membership_policy_changed(bot.config, config)
        for bot in (state.room_bots or {}).values()
        if bot.running
    ):
        if not config.calls.enabled:
            return result
        raise HTTPException(503, "Voice calls are unavailable.")
    try:
        async with asyncio.timeout(agent_streams.RECHECK_SECONDS):
            members = await admission_room_members(request, user.user_id, room_id)
            agents = await admitted_room_agents(
                user.user_id,
                room_id,
                members,
                config=config,
                runtime_paths=paths,
                memberships=runtime.agent_reply_memberships,
                refresh_memberships=runtime.refresh_agent_reply_memberships_when_needed,
            )
    except TimeoutError:
        raise HTTPException(503, "Voice call discovery timed out.") from None
    for name, user_id in agents:
        if name not in config.calls.agents or not direct_call_room_allowed(config, paths, room_id, name):
            continue
        bot = (state.room_bots or {}).get(name)
        manager = bot.call_manager if bot is not None and bot.running else None
        result.agents.append(
            _Agent(
                agent_name=name,
                user_id=user_id,
                display_name=config.agents[name].display_name,
                voice_available=(
                    config.calls.enabled
                    and manager is not None
                    and manager.voice_backend_available
                    and manager.is_authorized_call_member(user.user_id, room_id)
                ),
                busy=manager is not None and manager.is_busy_for(user.user_id, room_id),
            ),
        )
    return result


class _Control(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Start(_Control):
    type: Literal["start"]
    version: int = Field(ge=1, le=1)
    sample_rate: int = Field(ge=WS_AUDIO_SAMPLE_RATE, le=WS_AUDIO_SAMPLE_RATE)
    channels: int = Field(ge=WS_AUDIO_CHANNELS, le=WS_AUDIO_CHANNELS)
    frame_ms: int
    thread_id: str | None = Field(default=None, pattern=r"^\$.+$", max_length=1024)


class _Mute(_Control):
    type: Literal["mute"]
    muted: bool


class _Playout(_Control):
    type: Literal["playout"]
    segment_id: int = Field(gt=0)
    event: Literal["started", "progressed", "finished", "interrupted"]
    played_samples: int = Field(ge=0)


class _End(_Control):
    type: Literal["end"]
    reason: str


_controls = TypeAdapter(Annotated[_Mute | _Playout | _End, Field(discriminator="type")])


class _ProtocolError(Exception):
    def __init__(self, code: str, message: str, close_code: int) -> None:
        super().__init__(message)
        self.code, self.close_code = code, close_code


async def _receive_frame(websocket: WebSocket, end: WsCallEnd) -> bytes | str:
    message = await websocket.receive()
    if message["type"] == "websocket.disconnect":
        code = message["code"]
        # Uvicorn disconnects sockets before CallManager.shutdown(). Set the reason before the writer unwinds.
        end.finish("shutdown" if code == status.WS_1012_SERVICE_RESTART else "hangup")
        raise WebSocketDisconnect(code)
    if (pcm := message.get("bytes")) is not None:
        return pcm
    text = message["text"]
    if len(text.encode("utf-8")) > _MAX_CONTROL_BYTES:
        raise _ProtocolError(code="frame_too_large", message="Control frame is too large.", close_code=1009)
    return text


async def _read_start(websocket: WebSocket, end: WsCallEnd) -> _Start:
    try:
        async with asyncio.timeout(_START_TIMEOUT_S):
            frame = await _receive_frame(websocket, end)
        if isinstance(frame, str):
            start = _Start.model_validate_json(frame)
            if start.frame_ms in (20, 40, 50):
                return start
    except (ValidationError, TimeoutError):
        pass
    detail = "Expected a v1 start frame with supported mono PCM audio."
    raise _ProtocolError(code="invalid_start", message=detail, close_code=1008)


async def _fatal(websocket: WebSocket, code: str, message: str, close_code: int) -> None:
    await websocket.send_json({"type": "error", "code": code, "message": message, "fatal": True})
    await agent_streams.close(websocket, close_code, message)


class _VoiceSocket:
    def __init__(self, websocket: WebSocket, end: WsCallEnd) -> None:
        self._socket = websocket
        self._output: asyncio.Queue[bytes | dict[str, object]] = asyncio.Queue(_OUTBOUND_LIMIT)
        self._end = end
        self._call: ActiveWsCall | None = None
        self._bridge = WebSocketVoiceBridge(
            on_control_event=self._enqueue,
            on_audio_frame=self._enqueue,
            on_state_changed=lambda state: self._enqueue({"type": "state", "state": state}),
            on_transcript=lambda role, text: self._enqueue(
                {"type": "transcript", "role": role, "text": text, "final": True},
            ),
        )

    def _enqueue(self, frame: bytes | dict[str, object]) -> None:
        if self._end.reason is not None:
            return
        if isinstance(frame, dict) and frame.get("type") == "clear_output":
            # A clear must not wait behind the very audio it cancels. Keep queued metadata in wire order.
            for _ in range(self._output.qsize()):
                pending = self._output.get_nowait()
                if not isinstance(pending, bytes):
                    self._output.put_nowait(pending)
        if self._output.full():
            self._end.finish("error")
        else:
            self._output.put_nowait(frame)

    async def _receive(self) -> None:
        while True:
            frame = await _receive_frame(self._socket, self._end)
            if isinstance(frame, bytes):
                if len(frame) > WS_MAX_INPUT_AUDIO_BYTES:
                    raise _ProtocolError(code="frame_too_large", message="Audio frame is too large.", close_code=1009)
                if not frame or len(frame) % 2:
                    raise _ProtocolError(
                        code="invalid_audio",
                        message="Expected complete PCM16 samples.",
                        close_code=1003,
                    )
                self._bridge.push_audio(frame)
                continue
            try:
                control = _controls.validate_json(frame)
            except ValidationError:
                raise _ProtocolError(
                    code="invalid_control",
                    message="Invalid call control frame.",
                    close_code=1008,
                ) from None
            if isinstance(control, _Mute):
                self._bridge.set_muted(muted=control.muted)
            elif isinstance(control, _Playout):
                self._bridge.on_playout_ack(control.segment_id, control.event, control.played_samples)
            else:
                self._end.finish("hangup")
                return

    async def _voice(self, manager: CallManager, room_id: str, requester_id: str, start: _Start) -> None:
        async with manager.open_ws_call(
            room_id=room_id,
            requester_id=requester_id,
            thread_id=start.thread_id,
            bridge=self._bridge,
            end=self._end,
        ) as call:
            self._call = call
            await self._socket.send_json(
                {
                    "type": "ready",
                    "version": 1,
                    "call_id": call.call_id,
                    "agent_display_name": call.agent_display_name,
                    "sample_rate": WS_AUDIO_SAMPLE_RATE,
                    "channels": WS_AUDIO_CHANNELS,
                    "frame_ms": WS_AUDIO_FRAME_MS,
                },
            )
            while True:
                frame = await self._output.get()
                if isinstance(frame, bytes):
                    await self._socket.send_bytes(frame)
                else:
                    await self._socket.send_json(frame)

    async def run(self, manager: CallManager, room_id: str, requester_id: str) -> None:
        """Run the call until hangup, disconnect, transport failure or a forced end."""
        try:
            start = await _read_start(self._socket, self._end)
            await agent_streams.until_first(
                self._receive(),
                self._voice(manager, room_id, requester_id, start),
                self._end.wait(),
            )
        except _ProtocolError as error:
            await _fatal(self._socket, error.code, str(error), error.close_code)
            return
        except CallBusyError:
            await _fatal(self._socket, "busy", "The requester or room already has a call.", 1008)
            return
        except CallUnauthorizedError:
            await _fatal(self._socket, "unauthorized", "The call or its origin is not accessible.", 1008)
            return
        except CallUnavailableError:
            if self._end.reason is None:
                await _fatal(self._socket, "unavailable", "The voice agent is unavailable.", 1013)
                return
        except WebSocketDisconnect:
            return
        except Exception as error:
            logger.warning("direct_call_failed", room_id=room_id, error_type=type(error).__name__)
            await _fatal(self._socket, "error", "The voice call could not continue.", 1011)
            return
        reason = self._end.reason or "error"
        await self._socket.send_json(
            {
                "type": "ended",
                "reason": reason,
                "will_writeback": self._end.permits_writeback and self._call is not None and self._call.will_writeback,
            },
        )
        await agent_streams.close(self._socket, 1011 if reason == "error" else 1000, reason)


@direct_router.websocket("/{agent_user_id}")
async def stream_voice_call(websocket: WebSocket, room_id: str, agent_user_id: str) -> None:
    """Authenticate a native or browser session before opening call media."""
    selected: CallManager | None = None
    end = WsCallEnd()

    async def admit(user: ClientUser) -> bool:
        nonlocal selected
        snapshot = bind_current_request_snapshot(websocket)
        config = snapshot.runtime_config
        state = ensure_app_state(websocket.app)
        runtime = state.embedded
        if (
            config is None
            or runtime is None
            or any(
                agent_reply_membership_policy_changed(bot.config, config)
                for bot in (state.room_bots or {}).values()
                if bot.running
            )
        ):
            raise HTTPException(503, "Voice calls are unavailable.")
        if not config.calls.enabled:
            raise HTTPException(403, "Voice calls are disabled.")
        try:
            async with asyncio.timeout(agent_streams.RECHECK_SECONDS):
                name = await admit_room_agent(
                    user.user_id,
                    room_id,
                    agent_user_id,
                    lambda: admission_room_members(websocket, user.user_id, room_id),
                    config=config,
                    runtime_paths=snapshot.runtime_paths,
                    memberships=runtime.agent_reply_memberships,
                    refresh_memberships=runtime.refresh_agent_reply_memberships_when_needed,
                )
        except TimeoutError:
            raise HTTPException(503, "Voice call authorization timed out.") from None
        if name not in config.calls.agents:
            raise HTTPException(403, "This agent is not configured for calls.")
        if not direct_call_room_allowed(config, snapshot.runtime_paths, room_id, name):
            raise HTTPException(403, "Direct voice calls are not available in this room.")
        bot = (state.room_bots or {}).get(name)
        if (
            bot is None
            or not bot.running
            or bot.call_manager is None
            or agent_reply_membership_policy_changed(bot.config, config)
        ):
            raise HTTPException(503, "The voice agent is unavailable.")
        if not bot.call_manager.is_authorized_call_member(user.user_id, room_id):
            raise HTTPException(403, "Requester cannot call this agent.")
        selected = bot.call_manager
        return True

    async with client_stream(
        websocket,
        room_id,
        admit=admit,
        allow_native_bearer=True,
        on_invalidation=lambda: end.finish("revoked"),
    ) as user:
        assert selected is not None
        try:
            await _VoiceSocket(websocket, end).run(selected, room_id, user.user_id)
        except WebSocketDisconnect:
            # A disconnect racing a final send is also a hangup.
            return
