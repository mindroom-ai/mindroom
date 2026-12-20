"""One consent-bound, volatile screen subscription in the MatrixRTC audio child."""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from dataclasses import dataclass, field
from io import BytesIO
from typing import TYPE_CHECKING
from uuid import UUID

from mindroom.matrix_rtc.screen_share import ios_publisher_identity, is_ios_source

if TYPE_CHECKING:
    from collections.abc import Callable

    from livekit import rtc
    from livekit.rtc.room import EventTypes

    from mindroom.matrix_rtc.screen_share import ScreenSource

__all__ = ["LatestScreenFrame", "ScreenTrack", "media_mode_matches", "receiver_enabled"]

_PENDING_MS = 15_000
_MAX_AGE_MS = 5000
_MAX_JPEG_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class LatestScreenFrame:
    """An in-memory snapshot, timestamped on receipt, never by the sender."""

    jpeg_bytes: bytes = field(repr=False)
    width: int
    height: int
    capture_ts_ms: int
    participant_identity: str
    dhash: int
    share_id: str
    track_sid: str


@dataclass(frozen=True, slots=True)
class _Consent:
    identity: str
    share_id: str
    track_sid: str
    on_sample: Callable[[str, int], None] = field(compare=False)
    on_ready: Callable[[], None] | None = field(default=None, compare=False)
    on_video: Callable[[rtc.VideoFrame, int, Callable[[], bool]], None] | None = field(default=None, compare=False)
    source: ScreenSource = "screen"
    parent: rtc.RemoteParticipant | None = field(default=None, compare=False)
    prepare_receiver: Callable[[str], None] | None = field(default=None, compare=False, repr=False)

    @property
    def publisher(self) -> str:
        return ios_publisher_identity(self.identity, self.share_id) if is_ios_source(self.source) else self.identity


def media_mode_matches(room: rtc.Room, *, media_e2ee: bool) -> bool:
    """LiveKit supplies a manager even for plain rooms; a disabled encrypted manager is not plain."""
    with suppress(Exception):
        manager = room.e2ee_manager
        if media_e2ee is True:
            return manager.enabled is True
        return media_e2ee is False and manager.enabled is False and manager.options is None
    return False


def receiver_enabled(room: rtc.Room, identity: str, sid: str, *, media_e2ee: bool) -> bool:
    """After checking publications, require the exact track's encrypted receiver to be enabled."""
    if not media_e2ee:
        return True
    # e2ee_state_changed identifies only the participant, not the track.
    cryptors = [c for c in room.e2ee_manager.frame_cryptors() if c.track_sid == sid]
    return len(cryptors) == 1 and cryptors[0].participant_identity == identity and cryptors[0].enabled


def _now_ms() -> int:
    return time.monotonic_ns() // 1_000_000


def _encode(
    frame: rtc.VideoFrame,
    consent: _Consent,
    received: int,
    previous: tuple[int, int] | None,
) -> LatestScreenFrame | None:
    """Run entirely off the audio loop. None means deduplicated, not an encoding failure."""
    from PIL import Image  # noqa: PLC0415

    width, height = frame.width, frame.height
    if not (0 < width <= 1600 and 0 < height <= 3200 and len(frame.data) == width * height * 4):
        msg = "Invalid screen dimensions or pixel buffer"
        raise ValueError(msg)
    pixels = Image.frombuffer("RGBA", (width, height), frame.data, "raw", "RGBA", 0, 1)
    # Bound the cost of hashing even on unchanged full-resolution frames.
    sample = pixels.resize((90, 80), Image.Resampling.NEAREST)
    gray = sample.convert("L").resize((9, 8), Image.Resampling.BOX).tobytes()
    dhash = 0
    for row in range(0, 72, 9):
        for i in range(row, row + 8):
            dhash = (dhash << 1) | (gray[i] > gray[i + 1])
    if previous is not None:
        timestamp, digest = previous
        if received - timestamp < 1000 and (dhash ^ digest).bit_count() < 4:
            return None

    image = pixels.convert("RGB")
    image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    for quality in (75, 60):
        with BytesIO() as output:
            image.save(output, "JPEG", quality=quality)
            if 0 < output.tell() <= _MAX_JPEG_BYTES:
                return LatestScreenFrame(
                    jpeg_bytes=output.getvalue(),
                    width=image.width,
                    height=image.height,
                    capture_ts_ms=received,
                    participant_identity=consent.identity,
                    dhash=dhash,
                    share_id=consent.share_id,
                    track_sid=consent.track_sid,
                )
    msg = "Screen JPEG exceeds the media budget"
    raise ValueError(msg)


class ScreenTrack:
    """Follow a single consent-bound publication in a manually subscribed LiveKit room.

    The caller owns the authenticated Matrix roster, consent and key lifetime.
    Every authorization is a distinct generation, including across a rapid Stop/Start.
    All methods and LiveKit callbacks run on the room's event loop.
    """

    def __init__(self, room: rtc.Room, *, media_e2ee: bool) -> None:
        from livekit import rtc  # noqa: PLC0415

        self._rtc = rtc
        self._room = room
        self._media_e2ee = media_e2ee
        self._consent: _Consent | None = None
        # The exact peers can outlive video consent while the iOS connection drains.
        self._ios_peers: (
            tuple[rtc.RemoteParticipant, rtc.RemoteParticipant, rtc.RemoteTrackPublication | None] | None
        ) = None
        self._publication: rtc.RemoteTrackPublication | None = None
        self._track: rtc.RemoteTrack | None = None
        self._reader: asyncio.Task[None] | None = None
        self._readers: set[asyncio.Task[None]] = set()
        self._latest: LatestScreenFrame | None = None
        self._expiry: asyncio.TimerHandle | None = None
        self._deadline = 0
        self._video_received = False
        self._closed = False
        self._listeners: dict[EventTypes, Callable[..., None]] = {
            "participant_connected": self._participant_connected,
            "participant_disconnected": self._room_changed,
            "track_published": self._subscribe,
            "track_subscribed": self._subscribed,
            "track_subscription_failed": lambda _p, sid, _error: self._lost(sid),
            "track_unpublished": lambda pub, _p: self._lost(pub.sid),
            "track_unsubscribed": lambda _track, pub, _p: self._lost(pub.sid),
            "track_muted": lambda _p, pub: self._lost(pub.sid),
            "e2ee_state_changed": self._encryption_changed,
            "participant_encryption_status_changed": self._participant_encryption_changed,
            "connection_state_changed": self._connection_changed,
            "reconnecting": self._room_changed,
            "reconnected": self._room_changed,
            "disconnected": self._room_changed,
            "moved": self._room_changed,
        }
        for name, handler in self._listeners.items():
            room.on(name, handler)

    def authorize(
        self,
        identity: str,
        share_id: str,
        track_sid: str,
        *,
        on_sample: Callable[[str, int], None],
        on_ready: Callable[[], None] | None = None,
        on_video: Callable[[rtc.VideoFrame, int, Callable[[], bool]], None] | None = None,
        source: ScreenSource = "screen",
        prepare_receiver: Callable[[str], None] | None = None,
    ) -> None:
        """Accept only a caller-validated Olm opt-in for the current call."""
        if self._closed:
            return
        ios = is_ios_source(source)
        parent = self._room.remote_participants.get(identity) if ios else None
        consent = _Consent(
            identity,
            share_id,
            track_sid,
            on_sample,
            on_ready,
            on_video,
            source,
            parent,
            prepare_receiver,
        )
        if consent == self._consent:
            return  # A duplicate must not extend the deadline.
        self.clear()
        self._consent = consent
        try:
            nonce = UUID(share_id)
            if (
                not identity
                or not track_sid
                or str(nonce) != share_id
                or (source != "screen" and on_video is None)
                or (ios and (nonce.version != 4 or self._media_e2ee != (prepare_receiver is not None)))
            ):
                self.clear()
                return
            self._expire_at(_now_ms() + _PENDING_MS)
            self._subscribe()
        except Exception:
            self.clear()

    def _expire_at(self, deadline: int) -> None:
        if self._expiry is not None:
            self._expiry.cancel()
        self._deadline = deadline
        self._expiry = asyncio.get_running_loop().call_later((deadline - _now_ms()) / 1000, self.clear)

    def _room_changed(self, *_event: object) -> None:
        self._ios_peers = None
        self.clear()

    def _participant_connected(self, participant: rtc.RemoteParticipant) -> None:
        consent = self._consent
        if consent is not None and is_ios_source(consent.source) and participant.identity == consent.publisher:
            self._subscribe()  # A consented iOS publisher may join after its Start.
        else:
            self.clear()

    def _matches(self, pub: rtc.RemoteTrackPublication, consent: _Consent) -> bool:
        sources = self._rtc.TrackSource
        camera = consent.source == "camera"
        label = "camera" if camera else "screen"
        expected = sources.SOURCE_CAMERA if camera else sources.SOURCE_SCREENSHARE
        return (
            pub.sid == consent.track_sid
            and pub.name == f"mindroom.{label}.v1:{consent.share_id}"
            and pub.kind == self._rtc.TrackKind.KIND_VIDEO
            and pub.source == expected
            and not pub.muted
        )

    def _subscribe(self, *_event: object) -> None:
        consent = self._consent
        if consent is None or not self._current(consent) or self._publication is not None:
            return
        try:
            publisher = self._room.remote_participants.get(consent.publisher)
            if publisher is None:
                return  # The separately consented iOS connection has not joined yet.
            pub = publisher.track_publications.get(consent.track_sid)
            if pub is None:
                return  # Olm arrived first. Wait for the exact SID, bounded by the deadline.
            if not self._matches(pub, consent) or pub.subscribed or pub.track is not None:
                self.clear()
                return
            if consent.prepare_receiver is not None:
                consent.prepare_receiver(consent.publisher)
            self._publication = pub
            pub.set_subscribed(True)
            if consent.on_ready is not None and self._consent is consent:
                consent.on_ready()
        except Exception:
            self.clear()

    def _subscribed(
        self,
        track: rtc.RemoteTrack,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        consent = self._consent
        if publication is not self._publication or consent is None:
            if publication.kind == self._rtc.TrackKind.KIND_VIDEO:
                # This can be an in-flight acknowledgement after a Stop.
                with suppress(Exception):
                    publication.set_subscribed(False)
            return
        try:
            if self._track is not None or self._room.remote_participants.get(consent.publisher) is not participant:
                self.clear()
                return
            self._track = track
            if not self._current(consent):
                return
            task = asyncio.create_task(self._read(consent, track), name="matrix_rtc_screen")
            self._reader = task
            self._readers.add(task)
            task.add_done_callback(self._readers.discard)
        except Exception:
            self.clear()

    def _current(self, consent: _Consent) -> bool:
        """Check on admission, before and after encoding, and on every read of the slot."""
        if self._consent is not consent:
            return False
        # Broken SDK state (including a missing cryptor API) means no screen.
        with suppress(Exception):
            if self._bound(consent) and _now_ms() < self._deadline:
                return True
        self.clear()
        return False

    def _bound(self, consent: _Consent) -> bool:
        participants = self._room.remote_participants
        parent = participants.get(consent.identity)
        publisher = participants.get(consent.publisher)
        ios = is_ios_source(consent.source)
        if (
            self._room.connection_state != self._rtc.ConnectionState.CONN_CONNECTED
            or not media_mode_matches(self._room, media_e2ee=self._media_e2ee)
            or parent is None
            or parent.identity != consent.identity
            or len(participants) != (2 if ios and publisher is not None else 1)
        ):
            return False
        expected = self._rtc.EncryptionType.GCM if self._media_e2ee else self._rtc.EncryptionType.NONE
        # NONE is the SDK integer zero, not a missing value or a boolean flag.
        if any(
            type(pub.encryption_type) is not int or pub.encryption_type != expected
            for participant in participants.values()
            for pub in participant.track_publications.values()
        ):
            return False
        if ios and (
            parent is not consent.parent
            or consent.track_sid in parent.track_publications
            or not self._bind_ios_publisher(consent, parent, publisher)
        ):
            return False
        pub = self._publication
        return pub is None or (
            publisher is not None
            and publisher.track_publications.get(consent.track_sid) is pub
            and self._matches(pub, consent)
            and self._receiver_matches(pub, consent.publisher)
        )

    def _receiver_matches(self, pub: rtc.RemoteTrackPublication, identity: str) -> bool:
        track = self._track
        if track is None:
            return not pub.subscribed and pub.track is None
        return (
            pub.subscribed
            and pub.track is track
            and track.sid == pub.sid
            and track.name == pub.name
            and track.kind == pub.kind
            and not track.muted
            and receiver_enabled(self._room, identity, pub.sid, media_e2ee=self._media_e2ee)
        )

    def _bind_ios_publisher(
        self,
        consent: _Consent,
        parent: rtc.RemoteParticipant,
        publisher: rtc.RemoteParticipant | None,
    ) -> bool:
        peers = self._ios_peers
        if publisher is None:
            return peers is None  # Wait only for the first connection, never a reconnect.
        if publisher.identity != consent.publisher or (peers is not None and peers[1] is not publisher):
            return False
        pubs = publisher.track_publications
        if len(pubs) > 1 or any(not self._matches(pub, consent) for pub in pubs.values()):
            return False
        if peers is None or peers[2] is None:
            self._ios_peers = parent, publisher, pubs.get(consent.track_sid)
        return True

    async def _read(self, consent: _Consent, track: rtc.RemoteTrack) -> None:  # noqa: C901 - one cancellable reader lifecycle
        stream = None
        try:
            if not self._current(consent):
                return
            stream = self._rtc.VideoStream(track, capacity=1, format=self._rtc.VideoBufferType.RGBA)
            async for event in stream:
                received = _now_ms()
                if not self._current(consent) or event.frame.type != self._rtc.VideoBufferType.RGBA:
                    break
                if consent.on_video is not None:
                    self._video_received = True
                    self._expire_at(received + 3000)
                    consent.on_video(event.frame, received, lambda: self._current(consent))
                    del event
                    continue
                previous = None if self._latest is None else (self._latest.capture_ts_ms, self._latest.dhash)
                frame = await asyncio.to_thread(_encode, event.frame, consent, received, previous)
                del event
                if not self._current(consent) or not 0 <= _now_ms() - received <= _MAX_AGE_MS:
                    break
                if frame is not None:
                    self._latest = frame
                    self._expire_at(received + _MAX_AGE_MS + 1)
                    consent.on_sample(consent.share_id, received)
                    if self._consent is not consent:
                        break
        except Exception:
            # Media, codec and IPC failures revoke vision without terminating voice.
            # Never log exceptions that could include pixels or SDK event data.
            return
        finally:
            if self._consent is consent:
                self.clear()
            if stream is not None:
                with suppress(Exception):
                    async with asyncio.timeout(2):
                        await stream.aclose()

    def _lost(self, sid: str) -> None:
        if self._consent is not None and self._consent.track_sid == sid:
            self.clear()

    def _connection_changed(self, state: int) -> None:
        if state != self._rtc.ConnectionState.CONN_CONNECTED:
            self._room_changed()

    def _participant_encryption_changed(self, _participant: rtc.Participant, encrypted: bool) -> None:
        if encrypted is not self._media_e2ee:
            self.clear()

    def _encryption_changed(self, _participant: rtc.Participant | None, state: int) -> None:
        states = self._rtc.EncryptionState
        if not self._media_e2ee or (
            state not in (states.OK, states.KEY_RATCHETED)
            and not (state == states.NEW and self._latest is None and not self._video_received)
        ):
            self.clear()

    def active(self) -> bool:
        """Recheck the current binding and media deadline, even before a timer fires."""
        return self._consent is not None and self._current(self._consent)

    def has_video_only_ios_peer(self, identity: str) -> bool:
        """Ignore the bound video-only connection for speech even after its view is revoked."""
        if self._ios_peers is None:
            return False
        parent, publisher, approved = self._ios_peers
        participants = self._room.remote_participants
        return (
            approved is not None
            and len(participants) == 2
            and participants.get(identity) is parent
            and participants.get(publisher.identity) is publisher
            and all(
                pub is approved and pub.kind == self._rtc.TrackKind.KIND_VIDEO
                for pub in publisher.track_publications.values()
            )
        )

    def latest(self) -> LatestScreenFrame | None:
        """Return only a current frame, dropping stale pixels even if timers were delayed."""
        consent = self._consent
        if consent is None or not self._current(consent):
            return None
        if self._latest is not None and not 0 <= _now_ms() - self._latest.capture_ts_ms <= _MAX_AGE_MS:
            self.clear()
        return self._latest

    def clear(self) -> None:
        """Invalidate synchronously, including during a pending subscription or codec job."""
        consent, self._consent = self._consent, None
        self._latest = self._track = None
        self._video_received = False
        publication, self._publication = self._publication, None
        reader, self._reader = self._reader, None
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None
        if reader is not None and reader is not asyncio.current_task():
            reader.cancel()
        if publication is not None:
            with suppress(Exception):
                publication.set_subscribed(False)
        if consent is not None:
            with suppress(Exception):
                consent.on_sample(consent.share_id, 0)

    async def aclose(self) -> None:
        """Detach listeners and wait for the native streams to close, including retired ones."""
        self._closed = True
        self._room_changed()
        for name, handler in self._listeners.items():
            with suppress(Exception):
                self._room.off(name, handler)
        self._listeners.clear()
        await asyncio.gather(*self._readers, return_exceptions=True)
