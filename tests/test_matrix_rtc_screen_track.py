"""Synthetic LiveKit events and frames: no SFU, devices, capture or recording."""

from __future__ import annotations

import asyncio
import io
import threading
import time
from contextlib import aclosing
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, call

import pytest
import pytest_asyncio
from livekit import rtc
from PIL import Image

from mindroom.matrix_rtc import screen_track
from mindroom.matrix_rtc.live_voice_agent import LiveVoiceBridge, _NativeScreen
from mindroom.matrix_rtc.screen_track import ScreenTrack
from mindroom.matrix_rtc.voice_agent import _AuthorizedParticipantAudioInput

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

pytestmark = pytest.mark.asyncio
_CALLER = "@alice:example.org:DEVICE"
_SHARE = "5bab3a27-9c5f-4a58-b996-38f5462331bf"
_SID = "TR_screen"
_NAME = f"mindroom.screen.v1:{_SHARE}"


def _gradient(*, reverse: bool = False) -> rtc.VideoFrame:
    row = b"".join(bytes([x, x, x, 255]) for x in (reversed(range(256)) if reverse else range(256)))
    return rtc.VideoFrame(256, 128, rtc.VideoBufferType.RGBA, row * 128)


class _Stream:
    """Synchronize on actual reads rather than sleeping through thread scheduling."""

    def __init__(self) -> None:
        self.frames: asyncio.Queue[rtc.VideoFrame] = asyncio.Queue()
        self.waiting: asyncio.Queue[None] = asyncio.Queue()
        self.closed = asyncio.Event()

    def __aiter__(self) -> _Stream:
        return self

    async def __anext__(self) -> object:
        self.waiting.put_nowait(None)
        return SimpleNamespace(frame=await self.frames.get(), timestamp_us=1)

    async def aclose(self) -> None:
        self.closed.set()


class _Room(rtc.EventEmitter[str]):
    """Use the SDK emitter, publication interface and cryptor; fake only signaling."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        super().__init__()
        self.now = 123_456
        monkeypatch.setattr(screen_track, "_now_ms", lambda: self.now)
        self.stream = _Stream()
        self.open_stream = MagicMock(return_value=self.stream)
        monkeypatch.setattr(rtc, "VideoStream", self.open_stream)
        self.connection_state = rtc.ConnectionState.CONN_CONNECTED
        self.remote = SimpleNamespace(identity=_CALLER, track_publications={})
        self.remote_participants = {_CALLER: self.remote}
        self.publication = MagicMock(spec_set=rtc.RemoteTrackPublication)
        self.publication.kind = rtc.TrackKind.KIND_VIDEO
        self.publication.source = rtc.TrackSource.SOURCE_SCREENSHARE
        self.publication.encryption_type = rtc.EncryptionType.GCM
        self.publication.name = _NAME
        self.publication.sid = _SID
        self.publication.muted = self.publication.subscribed = False
        self.publication.track = None
        self.cryptors = [rtc.FrameCryptor(0, _CALLER, _SID, 0, enabled=True)]
        self.e2ee_manager = SimpleNamespace(enabled=True, frame_cryptors=lambda: self.cryptors)
        self.notifications: asyncio.Queue[tuple[str, int]] = asyncio.Queue()
        self.screen = ScreenTrack(self, media_e2ee=True)

    def authorize(self) -> None:
        """Install the sample and loss listener with this synthetic grant."""
        self.screen.authorize(
            _CALLER,
            _SHARE,
            _SID,
            on_sample=lambda share, ts: self.notifications.put_nowait((share, ts)),
        )

    def isconnected(self) -> bool:
        """Expose the same connection check used by the canonical microphone source."""
        return self.connection_state == rtc.ConnectionState.CONN_CONNECTED

    def publish(self) -> None:
        """Match Room's publication registration before event dispatch."""
        self.remote.track_publications[self.publication.sid] = self.publication
        self.emit("track_published", self.publication, self.remote)

    def subscribed(self) -> None:
        """Deliver the asynchronous subscription acknowledgement."""
        track = MagicMock(spec_set=rtc.RemoteVideoTrack)
        track.kind, track.name, track.sid, track.muted = rtc.TrackKind.KIND_VIDEO, self.publication.name, _SID, False
        self.publication.track = track
        self.publication.subscribed = True
        self.emit("track_subscribed", track, self.publication, self.remote)

    async def start(self) -> None:
        """Exercise track-first order with manual subscription."""
        self.publish()
        self.publication.set_subscribed.assert_not_called()
        self.authorize()
        self.publication.set_subscribed.assert_called_once_with(True)
        self.subscribed()
        await asyncio.wait_for(self.stream.waiting.get(), 2)

    async def push(self, frame: rtc.VideoFrame) -> None:
        """Return when the reader is ready to take another frame."""
        self.stream.frames.put_nowait(frame)
        await asyncio.wait_for(self.stream.waiting.get(), 2)

    def loss(self) -> None:
        """Check one immediate revocation, even if multiple events describe the loss."""
        assert self.screen.latest() is None
        assert self.notifications.get_nowait() == (_SHARE, 0)
        assert self.notifications.empty()


@pytest_asyncio.fixture
async def room(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Room]:
    """Close readers even when assertions fail."""
    session = _Room(monkeypatch)
    try:
        yield session
    finally:
        await session.screen.aclose()


async def test_olm_first_only_accepts_one_encrypted_track(
    room: _Room,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind the exact SID and nonce, never write pixels, and tear down all listeners."""
    monkeypatch.chdir(tmp_path)
    room.authorize()
    room.publication.set_subscribed.assert_not_called()
    room.publish()
    room.publication.set_subscribed.assert_called_once_with(True)
    room.subscribed()
    await asyncio.wait_for(room.stream.waiting.get(), 2)
    room.open_stream.assert_called_once_with(room.publication.track, capacity=1, format=rtc.VideoBufferType.RGBA)
    await room.push(rtc.VideoFrame(1600, 900, rtc.VideoBufferType.RGBA, b"\xff\x00\x00\xff" * (1600 * 900)))
    current = room.screen.latest()
    assert current is not None
    assert (current.width, current.height) == (1280, 720)
    assert (current.participant_identity, current.share_id, current.track_sid) == (_CALLER, _SHARE, _SID)
    assert current.capture_ts_ms == room.now
    assert room.notifications.get_nowait() == (_SHARE, room.now)
    assert "jpeg_bytes" not in repr(current)
    with Image.open(io.BytesIO(current.jpeg_bytes)) as image:
        assert image.format == "JPEG"
        assert image.size == (1280, 720)
        assert image.getpixel((0, 0))[0] >= 250
    await room.screen.aclose()
    room.loss()
    assert room.stream.closed.is_set()
    room.publication.set_subscribed.assert_called_with(False)
    assert not any(room._events.values())
    assert not list(tmp_path.iterdir())


async def test_dhash_refresh_and_stall_expiry(room: _Room) -> None:
    """A skipped scene never refreshes receipt time, and stale pixels cannot resurrect."""
    await room.start()
    await room.push(_gradient())
    first = room.screen.latest()
    assert first is not None
    assert room.notifications.get_nowait() == (_SHARE, room.now)
    room.now += 999
    await room.push(_gradient())
    assert room.notifications.empty()
    assert room.screen.latest() is first
    room.now += 1
    await room.push(_gradient())
    assert room.notifications.get_nowait() == (_SHARE, room.now)
    room.now += 200
    await room.push(_gradient(reverse=True))
    second = room.screen.latest()
    assert second is not None
    assert (first.dhash ^ second.dhash).bit_count() == 64
    assert room.notifications.get_nowait() == (_SHARE, room.now)
    room.now += 5000
    assert room.screen.latest() is second
    room.now += 1
    room.loss()
    room.publication.set_subscribed.assert_called_with(False)


async def test_four_changed_differences_since_last_encode(room: _Room) -> None:
    """A tiny change is skipped, not used as a new baseline for the next comparison."""

    def bars(count: int) -> rtc.VideoFrame:
        black = b"\x00\x00\x00\xff"
        row = b"\xff\xff\xff\xff" + black * 8
        return rtc.VideoFrame(9, 8, rtc.VideoBufferType.RGBA, row * count + black * 9 * (8 - count))

    await room.start()
    await room.push(bars(0))
    assert room.notifications.get_nowait() == (_SHARE, room.now)
    room.now += 200
    await room.push(bars(3))
    assert room.notifications.empty()
    room.now += 200
    await room.push(bars(4))
    assert room.notifications.get_nowait() == (_SHARE, room.now)
    current = room.screen.latest()
    assert current is not None
    assert current.dhash.bit_count() == 4


@pytest.mark.parametrize(
    "invalid",
    ["participant", "sid", "name", "source", "kind", "muted", "plain", "disabled", "extra"],
)
@pytest.mark.parametrize("source", ["screen", "camera"])
async def test_no_speculative_subscription(room: _Room, invalid: str, source: str) -> None:
    """Neither SFU metadata nor a generic encrypted screen or camera is consent."""
    pub = room.publication
    pub.name = f"mindroom.{source}.v1:{_SHARE}"
    pub.source = rtc.TrackSource.SOURCE_CAMERA if source == "camera" else rtc.TrackSource.SOURCE_SCREENSHARE
    match invalid:
        case "participant":
            room.remote_participants = {"other": SimpleNamespace(identity="other", track_publications={})}
        case "sid":
            pub.sid = "TR_generic"
        case "name":
            pub.name = source
        case "source":
            pub.source = rtc.TrackSource.SOURCE_CAMERA if source == "screen" else rtc.TrackSource.SOURCE_SCREENSHARE
        case "kind":
            pub.kind = rtc.TrackKind.KIND_AUDIO
        case "muted":
            pub.muted = True
        case "plain":
            pub.encryption_type = rtc.EncryptionType.NONE
        case "disabled":
            room.e2ee_manager.enabled = False
        case "extra":
            room.remote_participants["other"] = SimpleNamespace(identity="other")
    room.publish()
    room.screen.authorize(_CALLER, _SHARE, _SID, source=source, on_sample=MagicMock(), on_video=MagicMock())
    pub.set_subscribed.assert_not_called()
    room.open_stream.assert_not_called()
    assert room.screen.latest() is None


async def test_camera_publication_cannot_supply_stills(room: _Room) -> None:
    """Even an exact camera binding is native-only and never enters the JPEG reader."""
    room.publication.name = f"mindroom.camera.v1:{_SHARE}"
    room.publication.source = rtc.TrackSource.SOURCE_CAMERA
    room.publish()
    lost = MagicMock()
    room.screen.authorize(_CALLER, _SHARE, _SID, source="camera", on_sample=lost)
    lost.assert_called_once_with(_SHARE, 0)
    room.publication.set_subscribed.assert_not_called()


@pytest.mark.parametrize(
    "event",
    ["unpublish", "mute", "unsubscribe", "disconnect", "join", "error", "downgrade", "reconnect", "clear"],
)
async def test_revocation_fences_late_events(room: _Room, event: str) -> None:
    """Late tracks do not undo loss, and ordinary microphone events are unrelated."""
    await room.start()
    await room.push(_gradient())
    assert room.notifications.get_nowait() == (_SHARE, room.now)
    pub = room.publication
    room.emit("track_muted", room.remote, SimpleNamespace(sid="TR_mic"))
    assert room.screen.latest() is not None
    match event:
        case "unpublish":
            room.remote.track_publications.clear()
            room.emit("track_unpublished", pub, room.remote)
        case "mute":
            pub.muted = True
            room.emit("track_muted", room.remote, pub)
        case "unsubscribe":
            track = pub.track
            pub.track, pub.subscribed = None, False
            room.emit("track_unsubscribed", track, pub, room.remote)
        case "disconnect":
            room.remote_participants.clear()
            room.emit("participant_disconnected", room.remote)
        case "join":
            other = SimpleNamespace(identity="other")
            room.remote_participants["other"] = other
            room.emit("participant_connected", other)
        case "error":
            room.emit("e2ee_state_changed", room.remote, rtc.EncryptionState.DECRYPTION_FAILED)
        case "downgrade":
            room.emit("participant_encryption_status_changed", room.remote, False)
        case "reconnect":
            room.emit("reconnecting")
            room.emit("reconnected")
        case "clear":
            room.screen.clear()
    room.loss()
    await asyncio.wait_for(room.stream.closed.wait(), 2)
    room.subscribed()
    pub.set_subscribed.assert_called_with(False)
    room.open_stream.assert_called_once()


@pytest.mark.parametrize("mismatch", ["missing", "disabled", "wrong_sid", "wrong_identity"])
async def test_publication_metadata_alone_is_not_encryption(room: _Room, mismatch: str) -> None:
    """A matching *enabled* receiver cryptor is required, not the microphone's or a stale one."""
    room.publish()
    room.authorize()
    room.cryptors = [
        rtc.FrameCryptor(
            0,
            "other" if mismatch == "wrong_identity" else _CALLER,
            "TR_mic" if mismatch == "wrong_sid" else _SID,
            0,
            enabled=mismatch != "disabled",
        ),
    ]
    if mismatch == "missing":
        room.cryptors.clear()
    room.subscribed()
    room.stream.frames.put_nowait(_gradient())
    assert await asyncio.wait_for(room.notifications.get(), 2) == (_SHARE, 0)
    room.publication.set_subscribed.assert_called_with(False)
    assert room.screen.latest() is None


async def test_pending_consent_expires_even_without_polling(room: _Room, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never revive an expired consent when its late publication finally arrives."""
    monkeypatch.setattr(screen_track, "_PENDING_MS", 1)
    room.authorize()
    assert await asyncio.wait_for(room.notifications.get(), 2) == (_SHARE, 0)
    room.publish()
    room.publication.set_subscribed.assert_not_called()


async def test_unsubscribe_even_before_sfu_ack(room: _Room) -> None:
    """SDK subscribed stays False until a track arrives; Stop must cancel the request anyway."""
    room.publish()
    room.authorize()
    room.screen.clear()
    room.loss()
    assert room.publication.set_subscribed.call_args_list == [call(True), call(False)]
    room.subscribed()
    assert room.publication.set_subscribed.call_count == 3
    room.open_stream.assert_not_called()


@pytest.mark.parametrize("size", [256 * 1024, 256 * 1024 + 1])
async def test_jpeg_ceiling_and_retry(room: _Room, monkeypatch: pytest.MonkeyPatch, size: int) -> None:
    """Retry exactly once and reject any still-oversized result."""
    qualities: list[int] = []

    def save(_image: Image.Image, fp: io.BytesIO, _format: str, *, quality: int) -> None:
        assert isinstance(fp, io.BytesIO)
        qualities.append(quality)
        fp.write(b"x" * (size + 1 if quality == 75 else size))

    monkeypatch.setattr(Image.Image, "save", save)
    await room.start()
    room.stream.frames.put_nowait(_gradient())
    assert await asyncio.wait_for(room.notifications.get(), 2) == (_SHARE, room.now if size == 256 * 1024 else 0)
    assert qualities == [75, 60]
    current = room.screen.latest()
    if size == 256 * 1024:
        assert current is not None
        assert len(current.jpeg_bytes) == size
    else:
        assert current is None


async def test_late_encoder_never_revives_pixels(room: _Room, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop fences a worker result even if the codec outlives the reader's cancellation."""
    started, release = asyncio.Event(), threading.Event()
    finished = asyncio.Event()
    loop = asyncio.get_running_loop()
    real_save = Image.Image.save

    def blocked_save(image: Image.Image, fp: io.BytesIO, image_format: str, *, quality: int) -> None:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(2)
        real_save(image, fp, image_format, quality=quality)
        loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(Image.Image, "save", blocked_save)
    await room.start()
    room.stream.frames.put_nowait(_gradient())
    try:
        await asyncio.wait_for(started.wait(), 2)
        room.screen.clear()
        room.loss()
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), 2)
    await room.screen.aclose()
    assert room.screen.latest() is None
    assert room.notifications.empty()


async def test_corrupt_input_fails_silently(room: _Room, caplog: pytest.LogCaptureFixture) -> None:
    """A broken decoder output cannot leak even through an exception or leave earlier pixels visible."""
    await room.start()
    await room.push(_gradient())
    assert room.notifications.get_nowait() == (_SHARE, room.now)
    # The SDK now rejects short buffers at construction; inject the corruption at the reader boundary.
    corrupt = MagicMock(spec_set=rtc.VideoFrame, width=256, height=128, data=memoryview(b"SYNTHETIC-PIXELS"))
    room.stream.frames.put_nowait(corrupt)
    assert await asyncio.wait_for(room.notifications.get(), 2) == (_SHARE, 0)
    assert room.screen.latest() is None
    assert "SYNTHETIC-PIXELS" not in caplog.text


async def test_native_sdk_video_stream_with_generated_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run LiveKit's actual native stream, conversion and shutdown without a room or device."""
    native = rtc.VideoStream
    room = _Room(monkeypatch)
    async with aclosing(rtc.VideoSource(256, 128)) as source, aclosing(room.screen):
        local = rtc.LocalVideoTrack.create_video_track(_NAME, source)
        opened = asyncio.Event()

        def attach(_track: rtc.RemoteVideoTrack, **options: object) -> rtc.VideoStream:
            stream = native(local, **options)
            opened.set()
            return stream

        room.open_stream.side_effect = attach
        room.publish()
        room.authorize()
        room.subscribed()
        await asyncio.wait_for(opened.wait(), 2)
        source.capture_frame(_gradient())
        assert await asyncio.wait_for(room.notifications.get(), 2) == (_SHARE, room.now)
        current = room.screen.latest()
        assert current is not None
        assert current.width == 256
        assert current.height == 128


async def test_no_stale_read_on_silent_sdk_drift(room: _Room) -> None:
    """An enabled cryptor must still exist at delegation, not only at subscription."""
    await room.start()
    await room.push(_gradient())
    assert room.notifications.get_nowait() == (_SHARE, room.now)
    room.cryptors.clear()
    room.loss()
    room.publication.set_subscribed.assert_called_with(False)


async def test_stall_notifies_without_a_delegation(room: _Room, monkeypatch: pytest.MonkeyPatch) -> None:
    """An idle consumer still learns immediately when the last usable frame expires."""
    monkeypatch.setattr(screen_track, "_MAX_AGE_MS", 10)
    await room.start()
    await room.push(_gradient())
    assert room.notifications.get_nowait() == (_SHARE, room.now)
    assert await asyncio.wait_for(room.notifications.get(), 2) == (_SHARE, 0)
    assert room.screen.latest() is None


@pytest.mark.parametrize("encrypted", [True, False])
async def test_actual_screen_and_mixer_must_match_the_call_mode(
    room: _Room,
    monkeypatch: pytest.MonkeyPatch,
    encrypted: bool,
) -> None:
    """Drive both real input owners, including LiveKit's disabled manager and falsey NONE enum."""
    media = LiveVoiceBridge(local_identity="@agent:x:A", e2ee_enabled=encrypted)
    media.set_participant_identities(frozenset({_CALLER}))
    media._room = room
    if encrypted:
        room.e2ee_manager.key_provider = MagicMock()
        media.set_frame_key(_CALLER, b"a" * 16, 0)
        media.set_frame_key("@agent:x:A", b"b" * 16, 0)
    else:
        room.e2ee_manager = rtc.E2EEManager(0, None)
        room.publication.encryption_type = rtc.EncryptionType.NONE
    await room.screen.aclose()
    room.publish()
    media.set_screen(_CALLER, _SHARE, _SID, lambda share, ts: room.notifications.put_nowait((share, ts)))
    room.publication.set_subscribed.assert_called_once_with(True)
    assert media._screen
    room.screen = media._screen
    room.subscribed()
    await asyncio.wait_for(room.stream.waiting.get(), 2)
    await room.push(_gradient())
    assert room.notifications.get_nowait() == (_SHARE, room.now)
    assert media.speaking_screen() is None
    track = SimpleNamespace(sid="TR_mic", muted=False, kind=rtc.TrackKind.KIND_AUDIO)
    mic = SimpleNamespace(
        sid=track.sid,
        kind=track.kind,
        source=rtc.TrackSource.SOURCE_MICROPHONE,
        muted=False,
        subscribed=True,
        track=track,
        encryption_type=room.publication.encryption_type,
    )
    room.remote.track_publications[track.sid] = mic
    source = MagicMock(aclose=AsyncMock())
    source.__anext__.return_value = SimpleNamespace(frame=rtc.AudioFrame.create(24_000, 1, 240))
    monkeypatch.setattr(rtc, "AudioStream", MagicMock(return_value=source))
    async with aclosing(_AuthorizedParticipantAudioInput(room, rtc, frozenset({_CALLER}))) as audio:
        media._audio_input = audio
        assert media.speaking_screen() is None
        stream = audio._streams[track.sid][1]
        await anext(stream)
        if encrypted:
            assert media.speaking_screen() is None
            media._decrypted.add(_CALLER)
            assert media.speaking_screen() is None
            assert (
                media._caller_speech_source() is None
            )  # The participant is decrypted, but only the video receiver is verified.
            room.cryptors.append(rtc.FrameCryptor(0, _CALLER, track.sid, 0, enabled=True))
        assert media.speaking_screen() is not None
        media._screen = None
        assert media._caller_speech_source() == (_CALLER, track.sid)  # Unrelated to an active screen grant.
        media._screen = room.screen
        mic.track = SimpleNamespace(sid=track.sid, kind=track.kind, muted=False)
        assert media.speaking_screen() is None
        assert media._caller_speech_source() is None
        mic.track = track
        mic.encryption_type = rtc.EncryptionType.NONE if encrypted else rtc.EncryptionType.GCM
        assert media.speaking_screen() is None
        room.loss()


@pytest.mark.parametrize("invalid", [None, False, 0.0, rtc.EncryptionType.GCM])
async def test_plain_screen_requires_the_exact_sdk_none(room: _Room, invalid: object) -> None:
    """Neither an absent field nor a false lookalike can select the unencrypted path."""
    await room.screen.aclose()
    room.e2ee_manager = rtc.E2EEManager(0, None)
    room.publication.encryption_type = invalid
    room.screen = ScreenTrack(room, media_e2ee=False)
    room.publish()
    room.authorize()
    room.publication.set_subscribed.assert_not_called()
    room.loss()


@pytest.mark.parametrize("missing", ["sender", "caller", "manager"])
async def test_missing_call_keys_never_select_plain_media(room: _Room, missing: str) -> None:
    """Plain media is a separate session, never a recovery option."""
    media = LiveVoiceBridge(local_identity="@agent:x:A", e2ee_enabled=True)
    media.set_participant_identities(frozenset({_CALLER}))
    media._room = room
    room.e2ee_manager.key_provider = MagicMock()
    if missing != "caller":
        media.set_frame_key(_CALLER, b"a" * 16, 0)
    if missing != "sender":
        media.set_frame_key("@agent:x:A", b"b" * 16, 0)
    if missing == "manager":
        room.e2ee_manager = rtc.E2EEManager(0, None)
    room.publish()
    media.set_screen(_CALLER, _SHARE, _SID, lambda share, ts: room.notifications.put_nowait((share, ts)))
    room.publication.set_subscribed.assert_not_called()
    room.loss()


@pytest.mark.parametrize("was_viewing", [False, True], ids=["first-frame-refused", "later-frame-refused"])
async def test_native_view_instructions_follow_frame_admission(was_viewing: bool) -> None:
    """A refused first frame cannot announce a view; a refused update must retire an existing view."""
    live = LiveVoiceBridge(local_identity="@agent:x:A", e2ee_enabled=True)
    grant = live._native = _NativeScreen(1, admitted=True)
    session = live._native_session = MagicMock(video_ready=True)
    frame = _gradient()
    if was_viewing:
        session.publish_video.return_value = True
        grant.pending = frame, time.monotonic_ns() // 1_000_000, lambda: True
        live._publish_native(grant)
    session.publish_video.return_value = False
    grant.pending = frame, time.monotonic_ns() // 1_000_000, lambda: True
    live._publish_native(grant)
    assert live._native is None
    assert [call[0] for call in session.mock_calls] == (
        ["publish_video", "append_instructions", "publish_video", "clear_video", "append_instructions"]
        if was_viewing
        else ["publish_video", "clear_video"]
    )
    if was_viewing:
        first, last = session.append_instructions.call_args_list
        assert "sharing is on" in first.args[0]
        assert "sharing is off" in last.args[0]


async def test_native_child_cannot_release_retired_sample_after_stop(  # noqa: PLR0915 - one grant lifecycle
    room: _Room,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the real manual subscription and native generation gate, no still encoding or provider I/O."""

    class LateStream(_Stream):
        def __init__(self) -> None:
            super().__init__()
            self.retired = asyncio.Event()
            self.release = asyncio.Event()

        async def __anext__(self) -> object:
            try:
                return await super().__anext__()
            except asyncio.CancelledError:
                self.retired.set()
                await self.release.wait()
                return SimpleNamespace(frame=_gradient(), timestamp_us=1)

    old_stream = LateStream()
    room.open_stream.return_value = room.stream = old_stream
    live = LiveVoiceBridge(local_identity="@agent:x:A", e2ee_enabled=True)
    live.set_participant_identities(frozenset({_CALLER}))
    live._room = room
    live._installed = {_CALLER}
    monkeypatch.setattr(live, "_media_ready", lambda: True)
    monkeypatch.setattr(
        "mindroom.matrix_rtc.live_voice_agent._fresh_native_stamp",
        lambda captured: captured == room.now,
    )
    session = MagicMock(video_ready=True)
    session.publish_video.return_value = True
    live._native_session = session
    events = []
    await room.screen.aclose()
    try:
        live.set_native_screen(
            _CALLER,
            _SHARE,
            _SID,
            1,
            lambda: events.append("ready"),
            lambda *event: events.append(event),
        )
        room.publish()
        assert events == ["ready"]
        room.subscribed()
        await asyncio.wait_for(room.stream.waiting.get(), 2)
        frame = _gradient()
        await room.push(frame)
        assert events[-1] == (_SHARE, room.now)
        session.publish_video.assert_not_called()
        live.clear_screen()  # The parent reply can already be in flight when protection interrupts capture.
        live.admit_native_screen(1)
        session.publish_video.assert_not_called()
        assert events[-1] == (_SHARE, 0)
        await asyncio.wait_for(old_stream.retired.wait(), 2)
        # A new local approval and publication; the session is deliberately the same.
        new_share = "0c34c939-49fd-4d76-bb76-ba5e22dd9786"
        room.publication.name = f"mindroom.camera.v1:{new_share}"
        room.publication.source = rtc.TrackSource.SOURCE_CAMERA
        room.publication.track = None
        room.publication.subscribed = False
        room.open_stream.return_value = room.stream = _Stream()
        live.set_native_screen(
            _CALLER,
            new_share,
            _SID,
            2,
            lambda: events.append("fresh ready"),
            lambda *event: events.append(event),
            source="camera",
        )
        assert events[-1] == "fresh ready"
        room.subscribed()
        await asyncio.wait_for(room.stream.waiting.get(), 2)
        new_frame = _gradient(reverse=True)
        await room.push(new_frame)
        live.admit_native_screen(1)
        session.publish_video.assert_not_called()
        live.admit_native_screen(2)
        assert session.publish_video.call_args.args[0] is new_frame
        predicate = session.publish_video.call_args.args[1]
        assert predicate()
        old_stream.release.set()
        await asyncio.wait_for(old_stream.closed.wait(), 2)
        session.publish_video.assert_called_once()
        assert "camera sharing is on" in session.append_instructions.call_args.args[0]
        live._native_event({"type": "session.resumed"})
        assert "camera sharing is on" in session.append_instructions.call_args.args[0]
        assert predicate()  # A retired read cannot publish or revoke the new grant.
        live.clear_screen()
        assert not predicate()
        assert events[-1] == (new_share, 0)
        live._native_event({"type": "session.resumed"})
        assert "camera sharing is off" in session.append_instructions.call_args.args[0]
        session.aclose.assert_not_called()
    finally:
        old_stream.release.set()
        assert live._screen is not None
        await live._screen.aclose()


async def _assert_fresh_spoken_request(live: LiveVoiceBridge, mic_sid: str) -> None:
    pytest.importorskip("aiortc")
    from mindroom.matrix_rtc.live_webrtc import (  # noqa: PLC0415 - optional native transport
        LiveWebRTCModel,
        LiveWebRTCSession,
    )

    model = LiveWebRTCModel(
        api_key="synthetic",
        voice="marin",
        instructions="Synthetic instructions",
        on_session=lambda _: None,
        caller_speech_source=live._caller_speech_source,
    )
    # Run the real speech gate without starting a provider connection.
    async with aclosing(LiveWebRTCSession(model)) as session:
        session._expected_id = "live_synthetic"
        session._handle_event({"type": "session.started", "session": {"id": "live_synthetic"}})
        request = "Find train times."
        delegated = MagicMock()
        session.on("caller_delegation", delegated)
        session._handle_event(
            {"type": "session.input_transcript.delta", "delta": request, "start_ms": 100, "end_ms": 800},
        )
        session._handle_event(
            {"type": "session.delegation.created", "delegation": {"target": "client", "id": "fresh"}, "offset_ms": 700},
        )
        session._finish_speech()
        delegated.assert_called_once()
        identifier, turn = delegated.call_args.args
        assert (identifier, turn.text, turn.source) == ("fresh", request, (_CALLER, mic_sid))


@pytest.mark.parametrize(
    "drift",
    ["extra_track", "third_peer", "parent", "publisher", "stall", "disconnect", "stop", "stop_before_publish"],
)
async def test_ios_video_sender_is_not_a_speaker_and_loses_its_exact_grant_on_drift(  # noqa: PLR0915 - one synthetic media lifecycle
    room: _Room,
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
) -> None:
    """Start can precede the native SFU connection; only the verified parent supplies speech."""
    await room.screen.aclose()
    local = "@agent:x:A"
    live = LiveVoiceBridge(local_identity=local, e2ee_enabled=True)
    live.set_participant_identities(frozenset({_CALLER}))
    live._room = room
    room.e2ee_manager.key_provider = MagicMock()
    live.set_frame_key(local, b"a" * 16, 1)
    live.set_frame_key(_CALLER, b"b" * 16, 5)
    live._decrypted.add(_CALLER)
    publisher_id = f"{_CALLER}-ios-{_SHARE}"
    publisher = SimpleNamespace(identity=publisher_id, track_publications={})
    screen_key = bytes(range(32))
    room.cryptors = [rtc.FrameCryptor(0, publisher_id, _SID, 0, enabled=True)]
    session = live._native_session = MagicMock(video_ready=True)
    session.publish_video.return_value = True
    mic = SimpleNamespace(sid="TR_mic")
    room.cryptors.append(rtc.FrameCryptor(0, _CALLER, mic.sid, 5, enabled=True))
    live._audio_input = MagicMock(spec_set=_AuthorizedParticipantAudioInput)
    live._audio_input.sole_microphone.side_effect = lambda identity: (
        mic if identity == _CALLER and identity in room.remote_participants else None
    )
    monkeypatch.setattr("mindroom.matrix_rtc.live_voice_agent._fresh_native_stamp", lambda stamp: stamp == room.now)
    ready = MagicMock()
    samples = MagicMock()
    live.set_native_screen(_CALLER, _SHARE, _SID, 1, ready, samples, source="ios_screen", sender_key=screen_key)
    assert live._screen is not None
    try:
        ready.assert_not_called()
        assert live._caller_speech_source() == (_CALLER, mic.sid)
        room.remote_participants[publisher_id] = publisher
        room.emit("participant_connected", publisher)
        ready.assert_not_called()
        if drift == "stop_before_publish":
            live.clear_screen()
            samples.assert_called_once_with(_SHARE, 0)
            assert live._caller_speech_source() is None
            return
        assert live._caller_speech_source() is None
        publisher.track_publications[_SID] = room.publication
        room.emit("track_published", room.publication, publisher)
        ready.assert_called_once_with()
        room.publication.set_subscribed.assert_called_once_with(True)
        installs = room.e2ee_manager.key_provider.set_key.call_args_list
        assert [args for args in installs if args.args[0] == publisher_id] == [call(publisher_id, screen_key, 0)]
        assert installs[-1] == call(local, b"a" * 16, 1)  # Remote install must not change the voice data slot.
        track = SimpleNamespace(kind=rtc.TrackKind.KIND_VIDEO, name=_NAME, sid=_SID, muted=False)
        room.publication.track, room.publication.subscribed = track, True
        room.emit("track_subscribed", track, room.publication, publisher)
        await asyncio.wait_for(room.stream.waiting.get(), 2)
        await room.push(_gradient())
        samples.assert_called_once_with(_SHARE, room.now)
        session.publish_video.assert_not_called()
        live.admit_native_screen(1)
        valid = session.publish_video.call_args.args[1]
        assert valid()
        assert live._caller_speech_source() == (_CALLER, mic.sid)
        room.publication.set_subscribed.assert_called_once_with(True)
        match drift:
            case "extra_track":
                extra = MagicMock(spec_set=rtc.RemoteTrackPublication)
                extra.sid, extra.kind, extra.source, extra.subscribed = (
                    "TR_extra",
                    rtc.TrackKind.KIND_AUDIO,
                    rtc.TrackSource.SOURCE_MICROPHONE,
                    True,
                )
                extra.encryption_type = rtc.EncryptionType.GCM
                publisher.track_publications[extra.sid] = extra
                room.emit("track_published", extra, publisher)
            case "third_peer":
                other = SimpleNamespace(identity="other", track_publications={})
                room.remote_participants[other.identity] = other
                room.emit("participant_connected", other)
            case "parent":
                del room.remote_participants[_CALLER]
                room.emit("participant_disconnected", room.remote)
            case "publisher":
                room.remote_participants[publisher_id] = SimpleNamespace(**vars(publisher))
            case "stall":
                room.now += 3001
            case "disconnect":
                room.emit("reconnecting")
            case "stop":
                live.clear_screen()
        assert not valid()
        assert not live._screen.active()
        samples.assert_called_with(_SHARE, 0)
        assert room.publication.set_subscribed.call_args_list == [call(True), call(False)]
        session.clear_video.assert_called_once_with()
        session.stop.assert_not_called()
        if drift in {"stop", "stall"}:
            # The publisher can remain connected after video is revoked, even after unpublishing.
            await _assert_fresh_spoken_request(live, mic.sid)
            del publisher.track_publications[_SID]
            room.emit("track_unpublished", room.publication, publisher)
            assert live._caller_speech_source() == (_CALLER, mic.sid)
            del room.remote_participants[publisher_id]
            room.emit("participant_disconnected", publisher)
            replacement = SimpleNamespace(**vars(publisher))
            room.remote_participants[publisher_id] = replacement
            room.emit("participant_connected", replacement)
        assert live._caller_speech_source() is None  # No exception for a replacement or unverified peer.
        room.remote_participants.pop(publisher_id, None)
        room.remote_participants.pop("other", None)
        assert live._caller_speech_source() == (None if drift == "parent" else (_CALLER, mic.sid))
    finally:
        await live._screen.aclose()


@pytest.mark.parametrize("invalid", ["alias", "parent_track", "source", "name", "sid"])
async def test_ios_grant_does_not_subscribe_to_a_lookalike(room: _Room, invalid: str) -> None:
    """An iOS grant is not a general authorization to follow videos from the parent or an alias."""
    publisher_id = f"{_CALLER}-ios-{_SHARE}"
    if invalid == "alias":
        publisher_id += "-other"
    if invalid == "source":
        room.publication.source = rtc.TrackSource.SOURCE_CAMERA
    if invalid == "name":
        room.publication.name = f"mindroom.ios_app.v1:{_SHARE}"
    if invalid == "sid":
        room.publication.sid = "TR_wrong"
    room.remote_participants[publisher_id] = SimpleNamespace(identity=publisher_id, track_publications={})
    publisher = room.remote if invalid == "parent_track" else room.remote_participants[publisher_id]
    publisher.track_publications[room.publication.sid] = room.publication
    ready = MagicMock()
    lost, install = MagicMock(), MagicMock()
    room.screen.authorize(
        _CALLER,
        _SHARE,
        _SID,
        on_sample=lost,
        on_video=MagicMock(),
        on_ready=ready,
        source="ios_app",
        prepare_receiver=install,
    )
    room.publication.set_subscribed.assert_not_called()
    ready.assert_not_called()
    lost.assert_called_once_with(_SHARE, 0)
    install.assert_not_called()
