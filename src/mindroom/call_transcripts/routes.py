"""The HTTP routes MindRoom Chat uses for call transcripts and recording destination preflight.

Both reads need a client session first. While call transcripts are off every route answers 404 except the live call
in a room an agent answers calls in; otherwise each needs a client session. The service makes every other decision,
and a refusal answers with its HTTP status, a sentence and a code.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Any
from unicodedata import category

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mindroom.api.app_state import app_state
from mindroom.api.bounded_form import (
    InvalidMultipartFormError,
    RequestBodyTooLargeError,
    parse_multipart_form,
    read_bounded_body,
)
from mindroom.call_transcripts.access import CallRefusedError
from mindroom.call_transcripts.service import MAX_SPEECH_BYTES, iso_time
from mindroom.call_transcripts.store import CallSource  # noqa: TC001 - Pydantic resolves the field at runtime.
from mindroom.plugin_http import ClientUser, require_client_user

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Mapping

    from mindroom.call_transcripts.access import RefusalCode
    from mindroom.call_transcripts.service import Call, CallTranscriptService, LiveCall
    from mindroom.call_transcripts.store import SpeakerRole, StoredLine

__all__ = ["destination", "join_call", "leave_call", "live_call", "pause_call", "router", "upload_speech"]

_STATUS: Mapping[RefusalCode, int] = {
    "invalid": 400,
    "forbidden": 403,
    "not-found": 404,
    "paused": 409,
    "call-in-progress": 409,
    "too-large": 413,
    "unsupported-audio": 415,
    "too-many-requests": 429,
    "unavailable": 503,
}
# Room for the form's boundaries, its parts' headers and `startedAt` around the audio.
_MAX_SPEECH_BODY_BYTES = MAX_SPEECH_BYTES + 16 * 1024
_MAX_CONTROL_BODY_BYTES = 1024
_MAX_APP_NAME_CHARS = 64


class _CallRoute(APIRoute):
    """A route whose refusals answer with their status, their sentence and their code."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def answer(request: Request) -> Response:
            try:
                return await handler(request)
            except CallRefusedError as refusal:
                return _refusal_response(refusal)

        return answer


router = APIRouter(prefix="/api/call-transcripts/v1", route_class=_CallRoute)


@dataclass(frozen=True, slots=True)
class _Caller:
    """The service while call transcripts are on, and the signed-in person asking it."""

    service: CallTranscriptService
    user_id: str


_TRANSCRIPTS_OFF = "Call transcripts are off on this MindRoom."


async def _caller(request: Request) -> _Caller:
    """Answer 404 while call transcripts are off, and then 401 without a client session."""
    service = _enabled_service(request)
    user = await require_client_user(request)
    return _Caller(service, user.user_id)


def _enabled_service(request: Request) -> CallTranscriptService:
    service = app_state(request.app).runtime.call_transcripts()
    if service is None:
        raise CallRefusedError(code="not-found", message=_TRANSCRIPTS_OFF)
    return service


_SignedIn = Annotated[_Caller, Depends(_caller)]


class _PauseRequest(BaseModel):
    model_config = ConfigDict(strict=True)

    paused: bool


class _JoinRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    source: CallSource = "native"
    app_name: str | None = Field(default=None, alias="appName")
    call_id: str | None = Field(default=None, alias="callId", pattern=r"^\S+$")
    personal_only: bool = Field(default=False, alias="personalOnly")


@router.get("/destination")
async def destination(
    request: Request,
    user: Annotated[ClientUser, Depends(require_client_user)],
    room_id: Annotated[str, Query(alias="roomId", pattern=r"^!\S+$")],
) -> dict[str, str | bool]:
    """Check the signed-in person's exact room before asking for recording consent."""
    personal = await _enabled_service(request).destination(room_id, user.user_id)
    return {"id": room_id, "label": room_id, "isPersonalAssistant": personal}


@router.post("/rooms/{room_id}/call")
async def join_call(room_id: str, request: Request, caller: _SignedIn) -> dict[str, object]:
    """Join or renew a native call, start an external call, or renew it by ID."""
    body = await _read_body(request, max_bytes=_MAX_CONTROL_BODY_BYTES)
    try:
        options = _JoinRequest.model_validate_json(body) if body else _JoinRequest()
    except ValidationError:
        raise CallRefusedError(code="invalid", message="Invalid call admission or heartbeat options.") from None
    if "personal_only" in options.model_fields_set and (
        options.source != "external" or "call_id" in options.model_fields_set
    ):
        raise CallRefusedError(
            code="invalid",
            message="Personal consent is only accepted when starting an external call.",
        )
    if options.source == "native" and "app_name" in options.model_fields_set:
        raise CallRefusedError(code="invalid", message="An app name is only accepted on external calls.")
    if "call_id" in options.model_fields_set:
        if options.source != "external" or options.call_id is None:
            raise CallRefusedError(code="invalid", message='Only external heartbeats accept a non-null "callId".')
        call = await caller.service.heartbeat_external(room_id, caller.user_id, options.call_id)
    else:
        call = await caller.service.join(
            room_id,
            caller.user_id,
            source_kind=options.source,
            app_name=_app_name(options.app_name),
            personal_only=options.personal_only,
        )
    response: dict[str, object] = {"call": _call_json(call)}
    if caller.service.accepts_ogg_opus():
        response["acceptedAudioTypes"] = ["audio/wav", "audio/ogg"]
    return response


def _app_name(value: str | None) -> str | None:
    """Reduce an app label to one line of plain text, without control characters or a leading mention."""
    text = "".join(
        " " if char.isspace() else char
        for char in value or ""
        if char.isspace() or category(char) not in {"Cc", "Cf", "Cs"}
    )
    return " ".join(text.split()).lstrip("@ ")[:_MAX_APP_NAME_CHARS].rstrip() or None


@router.post("/calls/{call_id}/leave")
async def leave_call(call_id: str, caller: _SignedIn) -> dict[str, object]:
    """Take the person's app out of the call; the last one out ends it."""
    await caller.service.leave(call_id, caller.user_id)
    return {}


@router.post("/calls/{call_id}/pause")
async def pause_call(call_id: str, request: Request, caller: _SignedIn) -> dict[str, object]:
    """Pause (``{"paused": true}``) or resume (``{"paused": false}``) transcription for everyone in the call."""
    body = await _read_body(request, max_bytes=_MAX_CONTROL_BODY_BYTES)
    try:
        paused = _PauseRequest.model_validate_json(body).paused
    except ValidationError:
        raise CallRefusedError(code="invalid", message='Send {"paused": true} or {"paused": false}.') from None
    return {"call": _call_json(await caller.service.pause(call_id, caller.user_id, paused=paused))}


@router.post("/calls/{call_id}/speech")
async def upload_speech(call_id: str, request: Request, caller: _SignedIn) -> dict[str, object]:
    """Transcribe one stretch of ``audio`` with its start time ``startedAt``.

    Check who sends it and reserve a bounded form read before accepting audio; external forms also name a source.
    Acknowledge with the first persisted line; live polling returns all lines.
    """
    slot = await caller.service.reserve_upload(call_id, caller.user_id)
    try:
        audio, started_at, speaker_role = await _speech_form(request)
        caller.service.upload_received(caller.user_id, slot, speaker_role)
        line = await caller.service.speech(
            call_id,
            caller.user_id,
            audio=audio,
            started_at=started_at,
            speaker_role=speaker_role,
        )
    finally:
        caller.service.release_upload(caller.user_id, slot)
    return {"line": None if line is None else _line_json(line)}


@router.get("/rooms/{room_id}/call")
async def live_call(
    room_id: str,
    request: Request,
    after: str | None = None,
    agent_only: Annotated[bool, Query(alias="agentOnly")] = False,
) -> dict[str, object]:
    """Return the room's live call with its lines, only those after the line ``after`` when given, and names.

    With ``agentOnly``, only read the agent's call, whether or not another call is live or call transcripts are on.
    """
    runtime = app_state(request.app).runtime
    # Signed in first, so nobody without a session learns from the answer whether an agent answers calls here.
    user = await require_client_user(request)
    agent_room = runtime.agent_call_room(room_id)
    if agent_only:
        if agent_room is None:
            raise CallRefusedError(code="not-found", message="No agent answers calls in this room.")
        return _live_json(await agent_room.live(user.user_id, after=after))
    service = runtime.call_transcripts()
    if service is not None:
        return _live_json(await service.live(room_id, user.user_id, after=after, agent_room=agent_room))
    if agent_room is None:
        raise CallRefusedError(code="not-found", message=_TRANSCRIPTS_OFF)
    return _live_json(await agent_room.live(user.user_id, after=after))


def _refusal_response(refusal: CallRefusedError) -> JSONResponse:
    headers = {} if refusal.retry_after is None else {"Retry-After": str(refusal.retry_after)}
    return JSONResponse(
        {"error": refusal.message, "code": refusal.code},
        status_code=_STATUS[refusal.code],
        headers=headers,
    )


async def _read_body(request: Request, *, max_bytes: int) -> bytes:
    """Return the request body, read into memory, refusing one larger than ``max_bytes`` before or while reading it."""
    try:
        return await read_bounded_body(request, max_bytes=max_bytes)
    except RequestBodyTooLargeError as error:
        raise CallRefusedError(code="too-large", message=str(error)) from None


async def _speech_form(request: Request) -> tuple[bytes, float, SpeakerRole]:
    """Return the audio, its start in seconds since the epoch, and its role from the multipart form."""
    try:
        fields = await parse_multipart_form(request, max_bytes=_MAX_SPEECH_BODY_BYTES)
    except InvalidMultipartFormError as error:
        raise CallRefusedError(code="invalid", message=str(error)) from None
    except RequestBodyTooLargeError as error:
        raise CallRefusedError(code="too-large", message=str(error)) from None
    audio = fields.get("audio")
    started_at = fields.get("startedAt")
    if audio is None or started_at is None:
        raise CallRefusedError(code="invalid", message="Send the speech as `audio` and when it began as `startedAt`.")
    match fields.get("source", b"self"):
        case b"self":
            role = "self"
        case b"remote":
            role = "remote"
        case _:
            raise CallRefusedError(code="invalid", message='"source" must be "self" or "remote".')
    return audio, _seconds(started_at), role


def _seconds(value: bytes) -> float:
    """Return an ISO 8601 time that names its time zone as seconds since the epoch."""
    try:
        moment = datetime.fromisoformat(value.decode())
    except (UnicodeDecodeError, ValueError):
        raise CallRefusedError(code="invalid", message="`startedAt` must be an ISO 8601 time.") from None
    if moment.tzinfo is None:
        raise CallRefusedError(code="invalid", message="`startedAt` must name its time zone, such as Z for UTC.")
    return moment.timestamp()


def _call_json(call: Call) -> dict[str, object]:
    return {
        "id": call.id,
        "roomId": call.room_id,
        "rowEventId": call.row_event_id,
        "startedAt": iso_time(call.started_at),
        "endedAt": None if call.ended_at is None else iso_time(call.ended_at),
        "members": list(call.members),
        "pausedBy": call.paused_by,
        **({"source": "external", "appName": call.app_name} if call.source_kind == "external" else {}),
    }


def _line_json(line: StoredLine) -> dict[str, object]:
    said = {
        "id": line.id,
        "callId": line.call_id,
        "userId": line.user_id,
        "saidAt": iso_time(line.said_at),
        "seconds": line.seconds,
        "kind": line.kind,
        **({"speaker": "others"} if line.speaker_role == "remote" else {}),
        **({"remoteSpeaker": line.remote_speaker} if line.remote_speaker is not None else {}),
    }
    return {**said, "text": line.text} if line.kind == "speech" else {**said, "reason": line.reason}


def _live_json(live: LiveCall) -> dict[str, object]:
    return {
        "call": None if live.call is None else _call_json(live.call),
        "lines": [_line_json(line) for line in live.lines],
        "names": dict(live.names),
    }
