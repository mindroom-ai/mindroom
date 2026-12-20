"""Bind a single delegated turn to an authenticated, still-live MatrixRTC publication."""

from __future__ import annotations

import asyncio
import base64
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from mindroom.llm.media import Image
from mindroom.matrix_rtc.audio_protocol import encode_key

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

__all__ = [
    "NATIVE_SCREEN_SHARE_EVENT",
    "SCREEN_SHARE_EVENT",
    "ScreenConsent",
    "ScreenShare",
    "ScreenSource",
    "current_native_control",
    "current_screen_image",
    "current_screen_turn",
    "has_screen_context",
    "ios_publisher_identity",
    "is_ios_source",
    "native_control_action",
    "native_control_requested",
    "parse_screen_share",
    "verified_caller_turn",
]

SCREEN_SHARE_EVENT = "io.mindroom.screen_share.v1"
NATIVE_SCREEN_SHARE_EVENT = "io.mindroom.screen_share.v2"
_NATIVE_MODE = "openai_live_video"
_MAX_BYTES = 256 * 1024
_CONTROL_MAX_AGE_MS = 3000
_PENDING_IOS_S = 15
_VISION_MAX_AGE_MS = 5000

type ScreenSource = Literal["screen", "camera", "ios_app", "ios_screen"]


def is_ios_source(source: ScreenSource) -> bool:
    """Both iOS sources use the same media-only transport."""
    return source in ("ios_app", "ios_screen")


def ios_publisher_identity(parent: str, share_id: str) -> str:
    """Derive the only possible additional SFU identity from a validated grant."""
    return f"{parent}-ios-{share_id}"


def _derive_ios_key(parent_key: bytes, share_id: str) -> bytes:
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=share_id.encode("utf-8"),
        info=b"io.mindroom.ios-screen.v1",
    ).derive(parent_key)


def _now_ms() -> int:
    return time.monotonic_ns() // 1_000_000


@dataclass(frozen=True, slots=True)
class ScreenShare:
    """Identifiers, never authority: must also match the active call, consent and track."""

    room_id: str
    user_id: str
    device_id: str
    share_id: str
    track_sid: str
    source: ScreenSource = "screen"

    @property
    def identity(self) -> str:
        """The authenticated caller, including when a separate SFU connection supplies video."""
        return f"{self.user_id}:{self.device_id}"

    def ack_content(self, device_id: str, *, active: bool, native: bool = False) -> dict[str, object]:
        """Acknowledge the publication from the agent's device without echoing the media mode."""
        return {
            "v": 2 if native else 1,
            **({"mode": _NATIVE_MODE} if native else {}),
            **({"source": self.source} if native and self.source != "screen" else {}),
            "room_id": self.room_id,
            "device_id": device_id,
            "share_id": self.share_id,
            "track_sid": self.track_sid,
            "active": active,
        }


def parse_screen_share(
    content: object,
    sender: str,
    device_id: str,
    *,
    native: bool = False,
) -> tuple[ScreenShare, bool, bool, int | None] | None:
    """Return the authenticated publication, active flag, media mode and optional parent key index."""
    if not isinstance(content, dict):
        return None
    fields = {"v", "room_id", "device_id", "share_id", "track_sid", "active"}
    if native:
        fields.add("mode")
    source: ScreenSource = "screen"
    if native and (candidate := content.get("source")) in ("camera", "ios_app", "ios_screen"):
        source = candidate
        fields.add("source")
    media_e2ee = "media_e2ee" not in content
    if not media_e2ee:
        fields.add("media_e2ee")
    needs_index = media_e2ee and is_ios_source(source) and content.get("active") is True
    parent_key_index = content.get("parent_key_index") if needs_index else None
    if needs_index:
        fields.add("parent_key_index")
    if (
        content.keys() != fields
        or (not media_e2ee and content["media_e2ee"] is not False)
        or (needs_index and (type(parent_key_index) is not int or not 0 <= parent_key_index <= 255))
    ):
        return None
    room, share, sid = content["room_id"], content["share_id"], content["track_sid"]
    if (
        type(content["v"]) is not int
        or content["v"] != (2 if native else 1)
        or (native and content.get("mode") != _NATIVE_MODE)
        or not isinstance(content["active"], bool)
        or content["device_id"] != device_id
        or not isinstance(room, str)
        or not room
        or not isinstance(share, str)
        or not isinstance(sid, str)
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", sid)
    ):
        return None
    try:
        nonce = UUID(share)
        if str(nonce) != share or (source != "screen" and nonce.version != 4):
            return None
    except ValueError:
        return None
    return (
        ScreenShare(room, sender, device_id, share, sid, source),
        content["active"],
        media_e2ee,
        parent_key_index,
    )


@dataclass(slots=True)
class _Turn:
    consent: ScreenConsent
    share: ScreenShare
    captured: int
    image: Image | None = field(repr=False)
    active: bool = True
    native_action: str | None = None

    def current(self) -> bool:
        return (
            self.active
            and 0 <= _now_ms() - self.captured <= _VISION_MAX_AGE_MS
            and self.consent.current(_VISION_MAX_AGE_MS) is self.share
        )


_TURN: ContextVar[_Turn | None] = ContextVar("call_screen_turn", default=None)


# Set by the parent only while running settled native caller words, also during explicit v1 stills.
verified_caller_turn: ContextVar[bool] = ContextVar("verified_caller_turn", default=False)
_CONTROL_INVOCATION = r"mind[ ]?room[,:.]?\s+ask the agent to"
_CONTROL_END = "end request"
_RESERVED_CONTROL = re.compile(rf"\b(?:{_CONTROL_INVOCATION}|{_CONTROL_END})\b", re.IGNORECASE)
_EXPLICIT_CONTROL = re.compile(
    rf"{_CONTROL_INVOCATION}\s+"
    r"(clear annotations|(?:click|drag|annotate) [\w]+(?:[ '\u2019-][\w]+)*)"
    rf"[,.]?\s+{_CONTROL_END}[.!?]?",
    re.IGNORECASE,
)
_COMPOUND_OR_NEGATED = re.compile(
    r"\b(?:and|or|nor|then|but|not|no|never|unless|instead|except|without|don['\u2019]t|"
    r"click|drag|annotate|clear)\b",
    re.IGNORECASE,
)


def native_control_requested(text: str) -> bool:
    """Reserve either delimiter, even when the request cannot authorize an action."""
    return _RESERVED_CONTROL.search(text) is not None


def native_control_action(text: str) -> str | None:
    """Recognize one explicitly delimited action, never a compound, correction or confirmation."""
    if (match := _EXPLICIT_CONTROL.fullmatch(text.strip())) is None:
        return None
    action, target = match[1].lower().split(" ", 1)
    if action == "clear":
        return "clear_annotations"
    return action if not _COMPOUND_OR_NEGATED.search(target) else None


def current_native_control() -> str | None:
    """Return the caller's explicit Desktop action for the exact current delegation."""
    turn = _TURN.get()
    return turn.native_action if turn is not None and turn.current() else None


def has_screen_context() -> bool:
    """Include a retired observation when separating screen turns from voice-only turns."""
    return _TURN.get() is not None


def current_screen_turn() -> ScreenShare | None:
    """Return only the fresh binding of this delegation, never a subsequent publication."""
    turn = _TURN.get()
    return turn.share if turn and turn.current() and turn.consent.current() is turn.share else None


def current_screen_image(room_id: str, requester_id: str) -> Image | None:
    """Provide the original in-memory image only inside the corresponding caller's turn."""
    turn = _TURN.get()
    if turn and (room_id, requester_id) == (turn.share.room_id, turn.share.user_id) and turn.current():
        return turn.image
    return None


class ScreenConsent:
    """Main-process half of a call's screen channel. Never cache pixels between delegations."""

    def __init__(self, send: Callable[[dict[str, Any]], None]) -> None:
        self._send = send
        self._ack: Callable[[bool], None] | None = None
        self._confirmed = False
        self._generation = 0
        self._native: int | None = None
        self._native_ready: Callable[[], None] | None = None
        self._native_admit: Callable[[], None] | None = None
        self._released = False
        self._share: ScreenShare | None = None
        self._allowed: Callable[[], bool] | None = None
        self._captured = 0
        self._expiry: asyncio.TimerHandle | None = None
        self._turn: _Turn | None = None
        self._listener: Callable[[ScreenShare | None], None] | None = None

    @property
    def listener(self) -> Callable[[ScreenShare | None], None] | None:
        """The current offer waiter or active control session."""
        return self._listener

    @listener.setter
    def listener(self, callback: Callable[[ScreenShare | None], None] | None) -> None:
        self._listener = callback
        if callback and self._expiry is None and self.current() is not None:
            self._arm_expiry()

    def _arm_expiry(self) -> None:
        # The sample owns the deadline, even when the offer waiter hands off to live control.
        remaining = self._captured + _CONTROL_MAX_AGE_MS + 1 - _now_ms()
        loop = asyncio.get_running_loop()
        self._expiry = loop.call_later(remaining / 1000, self._expire, self._share, self._captured)

    def _expire(self, share: ScreenShare | None, captured: int) -> None:
        if self._share is share and self._captured == captured:
            if self._native is not None:
                self.clear()
            elif self.listener:
                self.listener(None)

    def update(
        self,
        share: ScreenShare,
        *,
        active: bool,
        allowed: Callable[[], bool],
        ack: Callable[[bool], None] | None = None,
        available: Callable[[], bool | None] = lambda: True,
        native_ready: Callable[[], None] | None = None,
        native_admit: Callable[[], None] | None = None,
        parent_key: bytes | None = None,
    ) -> bool:
        """Apply an authenticated, replay-checked update. Only a pending Start needs a retry."""
        if not allowed():
            return False
        if not active:
            if share == self._share and (native_ready is not None) == (self._native is not None):
                self.clear()
            return True
        self.clear()
        ready = available()
        if ready is None:
            return False
        if not ready:
            if ack:
                ack(False)
            return True
        self._share, self._ack = share, ack
        self._allowed = lambda: allowed() and available() is True
        message: dict[str, Any] = {
            "type": "SetScreen",
            "identity": share.identity,
            "share_id": share.share_id,
            "track_sid": share.track_sid,
            "source": share.source,
        }
        if native_ready is not None:
            assert native_admit is not None
            self._generation += 1
            self._native = self._generation
            self._native_ready, self._native_admit = native_ready, native_admit
            message["generation"] = self._generation
        if is_ios_source(share.source):
            # The client retries Start while the parent key is missing.
            # This deadline starts only for an accepted grant awaiting the child's first sample.
            self._expiry = asyncio.get_running_loop().call_later(_PENDING_IOS_S, self._expire, share, 0)
            if parent_key is not None:
                # Only this local IPC message carries the derived key, never the Olm transcript.
                message["sender_key"] = encode_key(_derive_ios_key(parent_key, share.share_id))
        self._send(message)
        return True

    def clear(self) -> None:
        """Drop authority synchronously before asking the child to stop the reader."""
        if self._share is None:
            return
        self._share = self._allowed = None
        self._native = self._native_ready = self._native_admit = None
        self._released = False
        self._confirmed = False
        self._captured = 0
        self.discard_turn()
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None
        self._send({"type": "ClearScreen"})
        if self._ack is not None:
            self._ack(False)
            self._ack = None
        if self.listener:
            self.listener(None)

    def discard_turn(self) -> None:
        """Supersede the current image without revoking the publication or interrupting speech."""
        if self._turn is not None:
            self._turn.active = False
            self._turn.image = None

    def current(self, max_age_ms: int = _CONTROL_MAX_AGE_MS) -> ScreenShare | None:
        """Recheck participant and media freshness, including when timers are delayed."""
        if self._allowed and not self._allowed():
            self.clear()
        if self._captured and 0 <= _now_ms() - self._captured <= max_age_ms:
            return self._share
        return None

    def pending(self, share: ScreenShare) -> bool:
        """Check the exact validated grant before releasing the publisher from its blank state."""
        self.current()
        return self._share is share and self._released

    def ready(self, share_id: str, generation: int) -> None:
        """Release capture only after the child matched the publication and provider capability."""
        self.current()
        if (
            self._share is not None
            and self._share.share_id == share_id
            and self._native == generation
            and not self._released
            and self._native_ready is not None
        ):
            self._released = True
            self._native_ready()

    def sample(self, share_id: str, captured: int, *, generation: int | None = None) -> None:
        """Receive a pixel-free heartbeat or terminal loss from the exact subscribed track."""
        if self._share is None or self._share.share_id != share_id or self._native != generation:
            return
        age = _now_ms() - captured
        max_age = _CONTROL_MAX_AGE_MS if generation is not None else _VISION_MAX_AGE_MS
        if not captured or not 0 <= age <= max_age:
            self.clear()
            return
        if (generation is not None and not self._released) or captured <= self._captured:
            return
        self._captured = captured
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None
        current = self.current()
        if current is not None and not self._confirmed:
            self._confirmed = True
            if generation is not None:
                assert self._native_admit is not None
                self._native_admit()  # Pin the caller and fence public transcripts before releasing pixels.
                self._send({"type": "AdmitScreen", "generation": generation})
            if self._ack is not None:
                self._ack(True)
        if current is not None and (self.listener or generation is not None):
            self._arm_expiry()
        if self.listener and self._share is not None:
            self.listener(current)

    def _decode(self, data: object) -> _Turn | None:
        share = self.current(_VISION_MAX_AGE_MS)
        if share is None or not isinstance(data, dict):
            return None
        encoded = data.get("data_base64")
        if (
            data.get("share_id") != share.share_id
            or data.get("track_sid") != share.track_sid
            or data.get("mime_type") != "image/jpeg"
            or type(data.get("capture_ts_ms")) is not int
            or data["capture_ts_ms"] != self._captured
            or any(type(data.get(k)) is not int or not 0 < data[k] <= 1280 for k in ("width", "height"))
            or not isinstance(encoded, str)
            or len(encoded) > 4 * ((_MAX_BYTES + 2) // 3)
        ):
            return None
        try:
            jpeg = base64.b64decode(encoded, validate=True)
        except ValueError:
            return None
        if len(jpeg) > _MAX_BYTES or not jpeg.startswith(b"\xff\xd8\xff") or not jpeg.endswith(b"\xff\xd9"):
            return None
        return _Turn(self, share, self._captured, Image(content=jpeg, mime_type="image/jpeg"))

    @contextmanager
    def turn(self, data: object, *, control_action: str | None = None) -> Iterator[ScreenShare | None]:
        """Invalidate even task-local copies when the serialized delegation exits."""
        turn = None
        if self._turn is None:
            if self._native is None:
                turn = self._decode(data)
            elif control_action is not None and (share := self.current()) is not None and share.source == "screen":
                turn = _Turn(self, share, self._captured, None)
        if turn is not None:
            turn.native_action = control_action
            self._turn = turn
        token = _TURN.set(turn)
        try:
            yield turn.share if turn else None
        finally:
            if turn is not None:
                self.discard_turn()
                self._turn = None
            _TURN.reset(token)
