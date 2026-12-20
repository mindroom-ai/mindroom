"""Direct tests for Matrix client delivery: media uploads, message sends, and room joins."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import nio
import pytest
from aiohttp import web
from nio.durable import open_durable_sync
from nio.exceptions import OlmUnverifiedDeviceError
from PIL import Image, JpegImagePlugin, PngImagePlugin
from structlog.testing import capture_logs

from mindroom.matrix.client_delivery import (
    DeliveredMatrixEvent,
    MatrixDeliveryFailure,
    MatrixDeliveryFailureKind,
    _format_media_too_large_detail,
    _msgtype_for_mimetype,
    _upload_file_as_mxc_outcome,
    edit_message_result,
    send_audio_message,
    send_file_message,
    send_file_message_outcome,
    send_message_result,
    send_runtime_encrypted_media_message,
    upload_media_bytes_as_mxc_outcome,
)
from mindroom.matrix.client_room_admin import RoomJoinOutcome, join_room
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.media import cached_homeserver_max_upload_size, extract_media_caption, homeserver_max_upload_size
from mindroom.matrix.runtime_media import RuntimeEncryptedMediaAttachment
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.matrix_content_keys import EVENT_NONCE_KEY

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import BinaryIO

    from nio.durable import DurableSync


def _mock_client(*, encrypted: bool = False) -> AsyncMock:
    """Create a mock nio.AsyncClient with room state."""
    client = AsyncMock(spec=nio.AsyncClient)
    client.user_id = "@mindroom_test:localhost"
    room = MagicMock()
    room.encrypted = encrypted
    client.rooms = {"!room:localhost": room}
    client.olm = MagicMock() if encrypted else None
    client.device_id = "DEVICE"
    if client.olm is not None:
        client.olm.device_id = "DEVICE"
    return client


def _upload_response(content_uri: str = "mxc://localhost/abc123") -> nio.UploadResponse:
    return nio.UploadResponse(content_uri)


_TEST_ENCRYPTION_KEYS = {"key": {"k": "k1"}, "iv": "iv1", "hashes": {"sha256": "h1"}}


def _delivering_client(*, encrypted: bool) -> AsyncMock:
    """Return a cached-room client whose sends succeed, so tests read the exact wire content."""
    client = _mock_client(encrypted=encrypted)
    client.upload.return_value = (_upload_response("mxc://localhost/media"), {})
    client.room_send.return_value = nio.RoomSendResponse("$media:localhost", "!room:localhost")
    return client


def _wire_content(client: AsyncMock) -> dict[str, object]:
    client.room_send.assert_awaited_once()
    return cast("dict[str, object]", client.room_send.await_args.kwargs["content"])


def _assert_encrypted_wire_content(client: AsyncMock, expected: dict[str, object]) -> None:
    actual = _wire_content(client)
    nonce = actual[EVENT_NONCE_KEY]
    assert isinstance(nonce, str)
    assert re.fullmatch(r"[A-Za-z0-9_-]{43}", nonce)
    assert actual == {**expected, EVENT_NONCE_KEY: nonce}


def _encrypted_file(mimetype: str, size: int) -> dict[str, object]:
    return {
        "url": "mxc://localhost/media",
        **_TEST_ENCRYPTION_KEYS,
        "v": "v2",
        "mimetype": mimetype,
        "size": size,
    }


async def _upload_file(client: AsyncMock, file: Path, mimetype: str) -> tuple[str | None, dict[str, Any] | None]:
    outcome = await _upload_file_as_mxc_outcome(client, "!room:localhost", file, mimetype=mimetype, filename=file.name)
    return (None, None) if isinstance(outcome, MatrixDeliveryFailure) else outcome


def _thread_fallback() -> dict[str, object]:
    return {
        "rel_type": "m.thread",
        "event_id": "$thread:localhost",
        "is_falling_back": True,
        "m.in_reply_to": {"event_id": "$latest:localhost"},
    }


class TestUploadFileAsMxc:
    """Tests for _upload_file_as_mxc_outcome."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tuple_response", [False, True])
    async def test_unencrypted_upload_returns_mxc_and_info(self, tmp_path: Path, tuple_response: bool) -> None:
        """Unencrypted upload should return MXC URI and info payload without file key."""
        client = _mock_client(encrypted=False)
        response = _upload_response("mxc://localhost/plain")
        client.upload.return_value = (response, {}) if tuple_response else response

        file = tmp_path / "doc.txt"
        file.write_text("hello", encoding="utf-8")

        mxc_uri, payload = await _upload_file(client, file, "text/plain")

        assert mxc_uri == "mxc://localhost/plain"
        assert payload is not None
        assert "info" in payload
        assert payload["info"]["mimetype"] == "text/plain"
        assert payload["info"]["size"] == 5
        assert "file" not in payload
        kwargs = client.upload.call_args.kwargs
        assert kwargs["data_provider"](None, None).read() == b"hello"
        assert kwargs["content_type"] == "text/plain"
        assert kwargs["filename"] == "doc.txt"
        assert kwargs["filesize"] == 5

    @pytest.mark.asyncio
    @pytest.mark.parametrize("encrypted", [False, True])
    async def test_image_upload_reports_dimensions(self, tmp_path: Path, encrypted: bool) -> None:
        """Image info carries width and height so clients size previews instead of cropping them."""
        client = _mock_client(encrypted=encrypted)
        client.upload.return_value = (_upload_response("mxc://localhost/image"), {})
        file = tmp_path / "chart.png"
        Image.new("RGB", (1600, 900), "white").save(file)

        _mxc_uri, payload = await _upload_file(client, file, "image/png")

        assert payload is not None
        assert payload["info"] == {"size": file.stat().st_size, "mimetype": "image/png", "w": 1600, "h": 900}

    @pytest.mark.asyncio
    async def test_image_upload_reports_exif_rotated_dimensions(self, tmp_path: Path) -> None:
        """A photo stored sideways reports the dimensions a browser displays after EXIF rotation."""
        client = _mock_client(encrypted=False)
        client.upload.return_value = _upload_response()
        file = tmp_path / "photo.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (400, 300), "white").save(file, exif=exif)

        _mxc_uri, payload = await _upload_file(client, file, "image/jpeg")

        assert payload is not None
        assert (payload["info"]["w"], payload["info"]["h"]) == (300, 400)

    @pytest.mark.asyncio
    async def test_image_dimensions_are_read_without_decoding_the_raster(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A PNG without early EXIF and a rotated JPEG report their header dimensions without a pixel decode."""
        client = _mock_client(encrypted=False)
        client.upload.return_value = _upload_response()
        png = tmp_path / "chart.png"
        Image.new("1", (1600, 900)).save(png)
        jpeg = tmp_path / "huge.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("L", (8000, 6000)).save(jpeg, exif=exif)
        loads: list[object] = []

        def record_load(image: object) -> None:
            loads.append(image)

        for image_class in (PngImagePlugin.PngImageFile, JpegImagePlugin.JpegImageFile):
            monkeypatch.setattr(image_class, "load", record_load)

        _mxc_uri, png_payload = await _upload_file(client, png, "image/png")
        _mxc_uri, jpeg_payload = await _upload_file(client, jpeg, "image/jpeg")

        assert png_payload is not None
        assert png_payload["info"] == {"size": png.stat().st_size, "mimetype": "image/png", "w": 1600, "h": 900}
        assert jpeg_payload is not None
        assert (jpeg_payload["info"]["w"], jpeg_payload["info"]["h"]) == (6000, 8000)
        assert loads == []

    @pytest.mark.asyncio
    async def test_undecodable_image_upload_omits_dimensions(self, tmp_path: Path) -> None:
        """Bytes that only claim to be an image still upload, without guessed dimensions."""
        client = _mock_client(encrypted=False)
        client.upload.return_value = _upload_response()
        file = tmp_path / "broken.png"
        file.write_bytes(b"not a png")

        _mxc_uri, payload = await _upload_file(client, file, "image/png")

        assert payload is not None
        assert payload["info"] == {"size": 9, "mimetype": "image/png"}

    @pytest.mark.asyncio
    async def test_encrypted_upload_returns_file_payload(self, tmp_path: Path) -> None:
        """Encrypted uploads retain complete SDK key and hash dictionaries, including extensions."""
        client = _mock_client(encrypted=True)
        client.upload.return_value = (_upload_response("mxc://localhost/enc"), {})

        file = tmp_path / "secret.bin"
        file.write_bytes(b"\x00" * 16)

        with patch(
            "mindroom.matrix.media.crypto.attachments.encrypt_attachment",
            return_value=(
                b"encrypted_bytes",
                {
                    "v": "v2",
                    "key": {
                        "kty": "oct",
                        "alg": "A256CTR",
                        "ext": True,
                        "k": "test_key",
                        "key_ops": ["encrypt", "decrypt"],
                        "kid": "sdk-key-id",
                    },
                    "iv": "test_iv",
                    "hashes": {"sha256": "test_hash", "sha512": "additional_hash"},
                },
            ),
        ):
            mxc_uri, payload = await _upload_file(client, file, "application/octet-stream")

        assert mxc_uri == "mxc://localhost/enc"
        assert payload is not None
        assert "file" in payload
        file_payload = payload["file"]
        assert file_payload["url"] == "mxc://localhost/enc"
        assert file_payload["key"] == {
            "kty": "oct",
            "alg": "A256CTR",
            "ext": True,
            "k": "test_key",
            "key_ops": ["encrypt", "decrypt"],
            "kid": "sdk-key-id",
        }
        assert file_payload["iv"] == "test_iv"
        assert file_payload["hashes"] == {"sha256": "test_hash", "sha512": "additional_hash"}
        assert file_payload["v"] == "v2"
        assert file_payload["mimetype"] == "application/octet-stream"

        # Upload should use octet-stream content type and .enc suffix
        upload_call = client.upload.call_args
        assert upload_call.kwargs["content_type"] == "application/octet-stream"
        assert upload_call.kwargs["filename"] == "secret.bin.enc"
        assert upload_call.kwargs["data_provider"](None, None).read() == b"encrypted_bytes"
        assert upload_call.kwargs["filesize"] == len(b"encrypted_bytes")
        assert file_payload["size"] == 16
        assert payload["info"] == {"size": 16, "mimetype": "application/octet-stream"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("missing_field", ["key", "iv", "hashes"])
    async def test_incomplete_encryption_metadata_raises_before_upload(
        self,
        tmp_path: Path,
        missing_field: str,
    ) -> None:
        """Delivery keeps malformed SDK metadata outside its encryption-failure handler."""
        client = _mock_client(encrypted=True)
        file = tmp_path / "secret.txt"
        file.write_bytes(b"secret")
        encryption = {
            "v": "v2",
            "key": {"kty": "oct", "alg": "A256CTR", "ext": True, "k": "key", "key_ops": ["encrypt", "decrypt"]},
            "iv": "iv",
            "hashes": {"sha256": "hash"},
        }
        del encryption[missing_field]

        with (
            patch(
                "mindroom.matrix.media.crypto.attachments.encrypt_attachment",
                return_value=(b"encrypted", encryption),
            ),
            pytest.raises(KeyError, match=missing_field),
        ):
            await _upload_file(client, file, "text/plain")

        client.upload.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_upload_returns_none_on_read_failure(self, tmp_path: Path) -> None:
        """Should return (None, None) when the file cannot be read."""
        client = _mock_client()
        missing = tmp_path / "nonexistent.txt"

        mxc_uri, payload = await _upload_file(client, missing, "text/plain")

        assert mxc_uri is None
        assert payload is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("encrypted", [False, True])
    async def test_upload_returns_none_on_upload_error(self, tmp_path: Path, encrypted: bool) -> None:
        """Should return (None, None) when the Matrix upload fails."""
        client = _mock_client(encrypted=encrypted)
        error = MagicMock(spec=nio.UploadError)
        client.upload.return_value = (error, {})

        file = tmp_path / "doc.txt"
        file.write_text("content", encoding="utf-8")

        mxc_uri, payload = await _upload_file(client, file, "text/plain")

        assert mxc_uri is None
        assert payload is None

    @pytest.mark.asyncio
    async def test_unknown_room_encryption_prevents_upload(self, tmp_path: Path) -> None:
        """An inconclusive remote encryption lookup must never cause a plaintext upload."""
        client = _mock_client()
        client.rooms.clear()
        client.room_get_state_event.return_value = nio.RoomGetStateEventError("Unavailable", "M_UNKNOWN")
        file = tmp_path / "secret.txt"
        file.write_bytes(b"secret")

        assert await _upload_file(client, file, "text/plain") == (None, None)
        client.upload.assert_not_awaited()


class TestSendFileMessage:
    """Tests for send_file_message."""

    @pytest.mark.asyncio
    async def test_named_upload_uses_given_filename_and_mimetype(self, tmp_path: Path) -> None:
        """A retained copy with an opaque name is sent under its original name and type."""
        client = _delivering_client(encrypted=False)
        file = tmp_path / "att_0123.xsl"
        file.write_bytes(b"<data/>")

        event_id = await send_file_message(
            client,
            "!room:localhost",
            file,
            provenance=SYSTEM_OUTPUT,
            filename="data.xml",
            mimetype="application/xml",
        )

        assert event_id == "$media:localhost"
        sent_content = _wire_content(client)
        assert sent_content["body"] == "data.xml"
        assert sent_content["filename"] == "data.xml"
        assert sent_content["info"] == {"size": 7, "mimetype": "application/xml"}
        assert client.upload.await_args.kwargs["filename"] == "data.xml"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("name", "mimetype"),
        [
            ("report.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
            ("rows.csv.gz", "application/octet-stream"),
        ],
    )
    async def test_an_untyped_upload_is_typed_by_its_name(self, tmp_path: Path, name: str, mimetype: str) -> None:
        """A Word file is typed as Word on every host, and a compressed file by no type its inner name names."""
        client = _delivering_client(encrypted=False)
        file = tmp_path / name
        file.write_bytes(b"PK\x03\x04")

        await send_file_message(client, "!room:localhost", file, provenance=SYSTEM_OUTPUT)

        assert _wire_content(client)["info"] == {"size": 4, "mimetype": mimetype}

    @pytest.mark.asyncio
    async def test_threaded_send_requires_precomputed_latest_thread_event_id(self, tmp_path: Path) -> None:
        """Threaded file sends should require fallback resolution from the conversation-cache seam."""
        client = _delivering_client(encrypted=False)
        file = tmp_path / "data.csv"
        file.write_text("a,b,c", encoding="utf-8")

        with pytest.raises(AssertionError, match="latest_thread_event_id is required for thread fallback"):
            await send_file_message(
                client,
                "!room:localhost",
                file,
                provenance=SYSTEM_OUTPUT,
                thread_id="$root:localhost",
            )
        client.room_send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_returns_none_for_missing_file(self, tmp_path: Path) -> None:
        """Should return None when the file doesn't exist."""
        client = _mock_client()
        result = await send_file_message(
            client,
            "!room:localhost",
            tmp_path / "gone.txt",
            provenance=SYSTEM_OUTPUT,
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_for_encrypted_room_when_e2ee_support_is_unavailable(self, tmp_path: Path) -> None:
        """Encrypted-room file sends should fail before uploading when nio E2EE support is disabled."""
        client = _mock_client(encrypted=True)

        file = tmp_path / "secret.bin"
        file.write_bytes(b"\x00" * 8)

        with patch("mindroom.matrix.client_delivery.crypto.ENCRYPTION_ENABLED", False):
            result = await send_file_message(
                client,
                "!room:localhost",
                file,
                provenance=SYSTEM_OUTPUT,
            )

        assert result is None
        client.upload.assert_not_awaited()
        client.room_send.assert_not_awaited()


class TestSendAudioMessage:
    """Tests for direct Matrix audio voice sends."""

    @pytest.mark.asyncio
    async def test_sends_unencrypted_voice_audio_with_url(self) -> None:
        """A captioned voice note keeps its caption readable by receivers."""
        client = _delivering_client(encrypted=False)

        event_id = await send_audio_message(
            client,
            "!room:localhost",
            b"audio-bytes",
            provenance=SYSTEM_OUTPUT,
            mimetype="audio/mpeg",
            filename="reply.mp3",
            caption="Voice reply",
            duration_ms=1234,
            waveform=[0, 512, 1024],
        )

        assert event_id == "$media:localhost"
        sent_content = _wire_content(client)
        received_event = MagicMock(spec=nio.RoomMessageAudio)
        received_event.body = sent_content["body"]
        received_event.source = {"content": sent_content}
        assert extract_media_caption(received_event, default="[Attached voice message]") == "Voice reply"

    @pytest.mark.asyncio
    async def test_returns_none_for_encrypted_room_when_e2ee_support_is_unavailable(self) -> None:
        """Encrypted-room audio sends should fail before uploading when nio E2EE support is disabled."""
        client = _mock_client(encrypted=True)

        with patch("mindroom.matrix.client_delivery.crypto.ENCRYPTION_ENABLED", False):
            result = await send_audio_message(
                client,
                "!room:localhost",
                b"audio-bytes",
                provenance=SYSTEM_OUTPUT,
                mimetype="audio/mpeg",
            )

        assert result is None
        client.upload.assert_not_awaited()
        client.room_send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_uncached_unencrypted_room_uses_raw_send_fallback(self) -> None:
        """Voice audio sends should match text delivery's uncached-room fallback."""
        client = AsyncMock(spec=nio.AsyncClient)
        client.user_id = "@mindroom_test:localhost"
        client.rooms = {}
        client.olm = None
        client.access_token = "token"  # noqa: S105
        client.upload.return_value = (_upload_response("mxc://localhost/voice"), {})
        client.room_get_state_event.return_value = nio.RoomGetStateEventError(
            "not found",
            status_code="M_NOT_FOUND",
        )
        client._send.return_value = nio.RoomSendResponse("$voice:localhost", "!room:localhost")

        event_id = await send_audio_message(
            client,
            "!room:localhost",
            b"audio-bytes",
            provenance=SYSTEM_OUTPUT,
            mimetype="audio/ogg",
            filename="reply.opus",
            duration_ms=1000,
            waveform=[0],
        )

        assert event_id == "$voice:localhost"
        assert client.room_get_state_event.await_count == 2
        client.room_send.assert_not_awaited()
        client._send.assert_awaited_once()


class TestMsgtypeForMimetype:
    """Tests for _msgtype_for_mimetype."""

    @pytest.mark.parametrize(
        ("mimetype", "expected"),
        [
            ("image/png", "m.image"),
            ("image/jpeg", "m.image"),
            ("video/mp4", "m.video"),
            ("audio/ogg", "m.audio"),
            ("application/pdf", "m.file"),
            ("text/plain", "m.file"),
        ],
    )
    def test_mimetype_mapping(self, mimetype: str, expected: str) -> None:
        """Verify MIME type to Matrix msgtype mapping."""
        assert _msgtype_for_mimetype(mimetype) == expected


class TestSendMessageResult:
    """Tests for send_message_result."""

    @pytest.mark.asyncio
    async def test_returns_none_for_encrypted_room_when_e2ee_support_is_unavailable(self) -> None:
        """Encrypted-room text sends should fail before sidecar prep when nio E2EE support is disabled."""
        client = _mock_client(encrypted=True)

        with (
            patch("mindroom.matrix.client_delivery.crypto.ENCRYPTION_ENABLED", False),
            patch("mindroom.matrix.client_delivery.prepare_large_message", new_callable=AsyncMock) as mock_prepare,
        ):
            result = await send_message_result(
                client,
                "!room:localhost",
                {"body": "hello", "msgtype": "m.text"},
                provenance=SYSTEM_OUTPUT,
            )

        assert result is None
        mock_prepare.assert_not_awaited()
        client.room_send.assert_not_called()

    @pytest.mark.asyncio
    async def test_falls_back_to_raw_send_when_room_missing_from_cache_but_room_is_unencrypted(self) -> None:
        """Unencrypted sends should not depend on nio's room cache."""
        client = AsyncMock(spec=nio.AsyncClient)
        client.user_id = "@mindroom_test:localhost"
        client.rooms = {}
        client.olm = None
        client.access_token = "token"  # noqa: S105
        client.room_send.return_value = nio.RoomSendResponse("$wrong:localhost", "!room:localhost")
        client.room_get_state_event.return_value = nio.RoomGetStateEventError(
            "not found",
            status_code="M_NOT_FOUND",
        )
        client._send.return_value = nio.RoomSendResponse("$evt:localhost", "!room:localhost")

        content = {"body": "hello", "msgtype": "m.text"}
        with patch("mindroom.matrix.client_delivery.prepare_large_message", new_callable=AsyncMock) as mock_prepare:
            mock_prepare.side_effect = lambda _client, _room, payload, **_kwargs: payload
            result = await send_message_result(
                client,
                "!room:localhost",
                content,
                provenance=SYSTEM_OUTPUT,
            )

        assert result is not None
        assert result.event_id == "$evt:localhost"
        assert result.content_sent == content
        mock_prepare.assert_awaited_once_with(
            client,
            "!room:localhost",
            content,
            room_encrypted=False,
            sidecar_required=False,
        )
        client.room_get_state_event.assert_awaited_once_with("!room:localhost", "m.room.encryption")
        client.room_send.assert_not_awaited()
        client._send.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_returns_none_for_uncached_encrypted_room_without_olm(self) -> None:
        """Encrypted sends should fail closed until nio has synced the room cache."""
        client = AsyncMock(spec=nio.AsyncClient)
        client.user_id = "@mindroom_test:localhost"
        client.rooms = {}
        client.olm = None
        client.access_token = "token"  # noqa: S105
        client.room_send.return_value = nio.RoomSendResponse("$wrong:localhost", "!room:localhost")
        client.room_get_state_event.return_value = nio.RoomGetStateEventResponse(
            {"algorithm": "m.megolm.v1.aes-sha2"},
            "m.room.encryption",
            "",
            "!room:localhost",
        )

        result = await send_message_result(
            client,
            "!room:localhost",
            {"body": "hello", "msgtype": "m.text"},
            provenance=SYSTEM_OUTPUT,
        )

        assert result is None
        client.room_get_state_event.assert_awaited_once_with("!room:localhost", "m.room.encryption")
        client.room_send.assert_not_awaited()
        client._send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_returns_none_when_room_send_raises_unverified_device_error(self) -> None:
        """Local E2EE trust failures should not escape text send delivery."""
        client = _mock_client()
        client.room_send.side_effect = OlmUnverifiedDeviceError(
            SimpleNamespace(user_id="@private:localhost", device_id="SECRETDEVICE"),
            "unverified device @private:localhost SECRETDEVICE",
        )

        with patch("mindroom.matrix.client_delivery.logger.error") as mock_error:
            result = await send_message_result(
                client,
                "!room:localhost",
                {"body": "hello", "msgtype": "m.text"},
                provenance=SYSTEM_OUTPUT,
            )

        assert result is None
        mock_error.assert_called_once()
        assert mock_error.call_args.args == ("matrix_message_delivery_exception",)
        assert mock_error.call_args.kwargs["exception_type"] == "OlmUnverifiedDeviceError"
        assert mock_error.call_args.kwargs["error_message"] == (
            "Matrix encrypted delivery rejected by local device trust policy."
        )

    @pytest.mark.asyncio
    async def test_edit_returns_none_when_room_send_raises_unverified_device_error(self) -> None:
        """Local E2EE trust failures should not escape edit delivery."""
        client = _mock_client()
        client.room_send.side_effect = OlmUnverifiedDeviceError(
            SimpleNamespace(user_id="@private:localhost", device_id="SECRETDEVICE"),
            "unverified device @private:localhost SECRETDEVICE",
        )

        with patch("mindroom.matrix.client_delivery.logger.error") as mock_error:
            result = await edit_message_result(
                client,
                "!room:localhost",
                "$placeholder",
                {"body": "hello", "msgtype": "m.text"},
                "hello",
                provenance=SYSTEM_OUTPUT,
            )

        assert result is None
        assert mock_error.call_args.args == ("matrix_message_delivery_exception",)
        assert mock_error.call_args.kwargs["operation"] == "edit_message"
        assert mock_error.call_args.kwargs["exception_type"] == "OlmUnverifiedDeviceError"

    @pytest.mark.asyncio
    async def test_encrypted_sidecar_keeps_cached_state_across_reset_race(self) -> None:
        """A cache reset after inspection cannot downgrade sidecar encryption."""
        client = _mock_client(encrypted=True)
        # nio refuses an encrypted send to a room missing from its cache.
        client.room_send.side_effect = nio.LocalProtocolError("No such room with id !room:localhost found.")

        async def prepare(
            _client: nio.AsyncClient,
            _room_id: str,
            _content: dict[str, object],
            *,
            room_encrypted: bool,
            sidecar_required: bool,
        ) -> dict[str, str]:
            assert (room_encrypted, sidecar_required) == (True, False)
            client.rooms.clear()
            return {"body": "prepared", "msgtype": "m.text"}

        with patch("mindroom.matrix.client_delivery.prepare_large_message", new=prepare):
            result = await send_message_result(
                client,
                "!room:localhost",
                {"body": "hello", "msgtype": "m.text"},
                provenance=SYSTEM_OUTPUT,
            )

        assert result is None
        client.room_send.assert_awaited_once()
        client._send.assert_not_awaited()

    @pytest.mark.parametrize("is_edit", [False, True], ids=["send", "edit"])
    @pytest.mark.asyncio
    async def test_remote_encryption_state_encrypts_oversized_sidecar_for_uncached_room(
        self,
        is_edit: bool,
    ) -> None:
        """Remote encryption state must protect a sidecar when the room is not in nio's cache."""
        client = _mock_client(encrypted=True)
        client.rooms.pop("!room:localhost")
        client.room_get_state_event.return_value = nio.RoomGetStateEventResponse(
            {"algorithm": "m.megolm.v1.aes-sha2"},
            "m.room.encryption",
            "",
            "!room:localhost",
        )
        # nio refuses an encrypted send to a room missing from its cache, so only the attempted payload is checked.
        client.room_send.side_effect = nio.LocalProtocolError("No such room with id !room:localhost found.")
        uploaded: list[tuple[bytes, str, str]] = []

        async def upload(**kwargs: object) -> tuple[nio.UploadResponse, None]:
            data_provider = cast(
                "Callable[[int | None, int | None], BinaryIO]",
                kwargs["data_provider"],
            )
            uploaded.append(
                (
                    data_provider(None, None).read(),
                    str(kwargs["content_type"]),
                    str(kwargs["filename"]),
                ),
            )
            return nio.UploadResponse.from_dict(
                {"content_uri": "mxc://localhost/encrypted-sidecar"},
            ), None

        client.upload.side_effect = upload
        secret_body = "sensitive response " * 10_000
        encrypted_sidecar = b"encrypted-sidecar-bytes"
        encryption_keys = {
            "key": {"k": "sidecar-key"},
            "iv": "sidecar-iv",
            "hashes": {"sha256": "sidecar-hash"},
        }
        with patch(
            "mindroom.matrix.media.crypto.attachments.encrypt_attachment",
            return_value=(encrypted_sidecar, encryption_keys),
        ) as encrypt_attachment:
            if is_edit:
                result = await edit_message_result(
                    client,
                    "!room:localhost",
                    "$original:localhost",
                    {"body": secret_body, "msgtype": "m.text"},
                    secret_body,
                    provenance=SYSTEM_OUTPUT,
                )
            else:
                result = await send_message_result(
                    client,
                    "!room:localhost",
                    {"body": secret_body, "msgtype": "m.text"},
                    provenance=SYSTEM_OUTPUT,
                )

        assert result is None
        client._send.assert_not_awaited()
        assert uploaded == [(encrypted_sidecar, "application/octet-stream", "message-content.json.enc")]
        encrypt_attachment.assert_called_once()
        content_sent = client.room_send.await_args.kwargs["content"]
        inner = content_sent["m.new_content"] if is_edit else content_sent
        file_info = inner["file"]
        assert file_info["url"] == "mxc://localhost/encrypted-sidecar"
        assert file_info["key"] == encryption_keys["key"]
        assert file_info["iv"] == encryption_keys["iv"]
        assert file_info["hashes"] == encryption_keys["hashes"]
        assert file_info["v"] == "v2"
        assert file_info["mimetype"] == "application/json"
        assert isinstance(file_info["size"], int)
        assert file_info["size"] > 0
        assert "url" not in inner

    @pytest.mark.asyncio
    async def test_unexpected_room_send_exception_logs_generic_sanitized_message(self) -> None:
        """Unexpected local delivery exceptions should log type plus a safe generic message."""
        client = _mock_client()
        client.room_send.side_effect = RuntimeError(
            "failed token=supersecret for @private:localhost via https://matrix.example/private",
        )

        with patch("mindroom.matrix.client_delivery.logger.error") as mock_error:
            result = await send_message_result(
                client,
                "!room:localhost",
                {"body": "hello", "msgtype": "m.text"},
                provenance=SYSTEM_OUTPUT,
            )

        assert result is None
        assert mock_error.call_args.args == ("matrix_message_delivery_exception",)
        assert mock_error.call_args.kwargs["exception_type"] == "RuntimeError"
        assert mock_error.call_args.kwargs["error_message"] == "Matrix delivery raised an unexpected local exception."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "log_level"),
    [("stopped", "warning"), ("stopped_mid_send", "warning"), ("poisoned", "error")],
)
async def test_send_refused_by_a_stopped_owner_logs_at_warning(tmp_path: Path, case: str, log_level: str) -> None:
    """An encrypted send its stopping bot's closed sync session refuses, before or during it, logs at warning.

    A send whose own crypto transaction poisons the live session (a malformed keys reply) still logs at error.
    """
    room_id, user_id = "!room:localhost", "@bot:localhost"
    session: DurableSync | None = None

    async def handle(request: web.Request) -> web.Response:
        if request.path.endswith("/joined_members"):
            return web.json_response({"joined": {user_id: {}, "@peer:localhost": {}}})
        if request.path.endswith("/keys/query"):
            if case == "stopped_mid_send":
                assert session is not None
                await session.close()
            return web.json_response({"device_keys": 5} if case == "poisoned" else {"device_keys": {}, "failures": {}})
        return web.json_response({"event_id": "$sent"})

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handle)
    http = web.AppRunner(app)
    await http.setup()
    await web.TCPSite(http, "127.0.0.1", 0).start()
    host, port = http.addresses[0]
    client = MindRoomAsyncClient(f"http://{host}:{port}", user_id, "BOT", store_path=None)
    client.restore_login(user_id, "BOT", "token")
    session = open_durable_sync(client, consumer_id=uuid4(), store_path=tmp_path)
    client.rooms[room_id] = nio.MatrixRoom(room_id, user_id, encrypted=True)
    if case == "stopped":
        await session.close()

    try:
        with capture_logs() as logs:
            result = await send_message_result(
                client,
                room_id,
                {"body": "hello", "msgtype": "m.text"},
                provenance=SYSTEM_OUTPUT,
            )
    finally:
        await session.close()
        await client.close()
        await http.cleanup()

    assert result is None
    assert [log["log_level"] for log in logs if log["event"] == "matrix_message_delivery_exception"] == [log_level]


class TestJoinRoom:
    """Tests for join_room."""

    @pytest.mark.asyncio
    async def test_treats_non_dict_room_cache_as_uninitialized(self) -> None:
        """Join should succeed without mutating when the room cache is not a real dict."""
        client = AsyncMock(spec=nio.AsyncClient)
        client.rooms = AsyncMock()
        client.user_id = "@mindroom_test:localhost"
        client.join.return_value = nio.JoinResponse("!room:localhost")

        joined = await join_room(client, "!room:localhost")

        assert joined is RoomJoinOutcome.JOINED
        client.join.assert_awaited_once_with("!room:localhost")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("response", "expected"),
        [
            (
                nio.JoinError("forbidden", "M_FORBIDDEN"),
                RoomJoinOutcome.ACCESS_DENIED,
            ),
            (
                nio.JoinError("not found", "M_NOT_FOUND"),
                RoomJoinOutcome.RETRYABLE_FAILURE,
            ),
            (
                nio.JoinError("bad state", "M_BAD_STATE"),
                RoomJoinOutcome.TERMINAL_FAILURE,
            ),
            (
                nio.JoinError("busy", "M_LIMIT_EXCEEDED"),
                RoomJoinOutcome.RETRYABLE_FAILURE,
            ),
            (
                nio.RoomInviteError("forbidden", "M_FORBIDDEN"),
                RoomJoinOutcome.RETRYABLE_FAILURE,
            ),
        ],
        ids=[
            "access-denied-join-error",
            "ambiguous-not-found-join-error",
            "terminal-join-error",
            "retryable-join-error",
            "non-join-error",
        ],
    )
    async def test_classifies_join_failures(
        self,
        response: nio.Response,
        expected: RoomJoinOutcome,
    ) -> None:
        """Only explicit terminal JoinError codes may suppress later retries."""
        client = AsyncMock(spec=nio.AsyncClient)
        client.join.return_value = response

        outcome = await join_room(client, "!room:localhost")

        assert outcome is expected


class TestMediaWireContent:
    """Pin the complete content each media send puts on the wire."""

    @pytest.mark.asyncio
    async def test_plaintext_file_unthreaded(self, tmp_path: Path) -> None:
        """A plaintext room gets the MXC URL and the file name."""
        client = _delivering_client(encrypted=False)
        file = tmp_path / "report.pdf"
        file.write_bytes(b"%PDF")

        assert await send_file_message(client, "!room:localhost", file, provenance=SYSTEM_OUTPUT) == "$media:localhost"

        assert _wire_content(client) == {
            "msgtype": "m.file",
            "body": "report.pdf",
            "info": {"size": 4, "mimetype": "application/pdf"},
            "filename": "report.pdf",
            "url": "mxc://localhost/media",
        }

    @pytest.mark.asyncio
    async def test_plaintext_image_threaded_with_extra_content(self, tmp_path: Path) -> None:
        """Images carry no filename, and extra content cannot replace the media URL or thread relation."""
        client = _delivering_client(encrypted=False)
        file = tmp_path / "photo.png"
        file.write_bytes(b"\x89PNG\r\n\x1a\n")

        await send_file_message(
            client,
            "!room:localhost",
            file,
            provenance=SYSTEM_OUTPUT,
            thread_id="$thread:localhost",
            latest_thread_event_id="$latest:localhost",
            extra_content={
                "com.mindroom.skip_mentions": True,
                "body": "renamed",
                "url": "mxc://localhost/forged",
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$forged"},
            },
        )

        assert _wire_content(client) == {
            "msgtype": "m.image",
            "body": "renamed",
            "info": {"size": 8, "mimetype": "image/png"},
            "com.mindroom.skip_mentions": True,
            "url": "mxc://localhost/media",
            "m.relates_to": _thread_fallback(),
        }

    @pytest.mark.asyncio
    async def test_encrypted_file_threaded(self, tmp_path: Path) -> None:
        """An encrypted room gets the encrypted-file object instead of a URL."""
        client = _delivering_client(encrypted=True)
        file = tmp_path / "data.csv"
        file.write_text("a,b,c", encoding="utf-8")

        with (
            patch("mindroom.matrix.client_delivery.crypto.ENCRYPTION_ENABLED", True),
            patch(
                "mindroom.matrix.media.crypto.attachments.encrypt_attachment",
                return_value=(b"encrypted", _TEST_ENCRYPTION_KEYS),
            ),
        ):
            await send_file_message(
                client,
                "!room:localhost",
                file,
                provenance=SYSTEM_OUTPUT,
                thread_id="$thread:localhost",
                latest_thread_event_id="$latest:localhost",
            )

        _assert_encrypted_wire_content(
            client,
            {
                "msgtype": "m.file",
                "body": "data.csv",
                "info": {"size": 5, "mimetype": "text/csv"},
                "filename": "data.csv",
                "file": _encrypted_file("text/csv", 5),
                "m.relates_to": _thread_fallback(),
            },
        )

    @pytest.mark.asyncio
    async def test_plaintext_voice_threaded_with_caption(self) -> None:
        """A captioned voice note names its file and carries voice metadata."""
        client = _delivering_client(encrypted=False)

        await send_audio_message(
            client,
            "!room:localhost",
            b"audio-bytes",
            provenance=SYSTEM_OUTPUT,
            mimetype="audio/ogg",
            filename="reply.opus",
            caption="Voice reply",
            duration_ms=1234,
            waveform=[-5, 512, 2048],
            thread_id="$thread:localhost",
            latest_thread_event_id="$latest:localhost",
        )

        assert _wire_content(client) == {
            "msgtype": "m.audio",
            "body": "Voice reply",
            "info": {"size": 11, "mimetype": "audio/ogg", "duration": 1234},
            "org.matrix.msc3245.voice": {},
            "org.matrix.msc1767.audio": {"duration": 1234, "waveform": [0, 512, 1024]},
            "filename": "reply.opus",
            "url": "mxc://localhost/media",
            "m.relates_to": _thread_fallback(),
        }

    @pytest.mark.asyncio
    async def test_voice_without_waveform_omits_it(self) -> None:
        """A voice note whose audio could not be decoded sends its duration without a waveform."""
        client = _delivering_client(encrypted=False)

        await send_audio_message(
            client,
            "!room:localhost",
            b"audio-bytes",
            provenance=SYSTEM_OUTPUT,
            mimetype="audio/ogg",
            filename="reply.opus",
            duration_ms=1234,
        )

        assert _wire_content(client)["org.matrix.msc1767.audio"] == {"duration": 1234}

    @pytest.mark.asyncio
    async def test_encrypted_audio_unthreaded_without_caption_or_duration(self) -> None:
        """Audio without a caption or duration is a plain m.audio event."""
        client = _delivering_client(encrypted=True)

        with (
            patch("mindroom.matrix.client_delivery.crypto.ENCRYPTION_ENABLED", True),
            patch(
                "mindroom.matrix.media.crypto.attachments.encrypt_attachment",
                return_value=(b"encrypted", _TEST_ENCRYPTION_KEYS),
            ),
        ):
            await send_audio_message(
                client,
                "!room:localhost",
                b"audio-bytes",
                mimetype="audio/mpeg",
                provenance=SYSTEM_OUTPUT,
            )

        _assert_encrypted_wire_content(
            client,
            {
                "msgtype": "m.audio",
                "body": "voice-message.opus",
                "info": {"size": 11, "mimetype": "audio/mpeg"},
                "file": _encrypted_file("audio/mpeg", 11),
            },
        )

    @pytest.mark.asyncio
    async def test_runtime_media_file_threaded_with_caption(self) -> None:
        """Runtime media reuses its encrypted MXC object, captioned, in an encrypted room."""
        client = _delivering_client(encrypted=True)
        attachment = RuntimeEncryptedMediaAttachment(
            attachment_id="att_report",
            filename="report.pdf",
            url="mxc://localhost/existing",
            key="key",
            iv="iv",
            sha256="hash",
            mime_type="application/pdf",
            size=321,
        )

        with patch("mindroom.matrix.client_delivery.crypto.ENCRYPTION_ENABLED", True):
            event_id = await send_runtime_encrypted_media_message(
                client,
                "!room:localhost",
                attachment,
                provenance=SYSTEM_OUTPUT,
                thread_id="$thread:localhost",
                caption="Quarterly report",
                latest_thread_event_id="$latest:localhost",
                extra_content={"com.mindroom.skip_mentions": True},
            )

        assert event_id == "$media:localhost"

        _assert_encrypted_wire_content(
            client,
            {
                "msgtype": "m.file",
                "body": "Quarterly report",
                "info": {"size": 321, "mimetype": "application/pdf"},
                "file": attachment.encrypted_file_content(),
                "filename": "report.pdf",
                "com.mindroom.skip_mentions": True,
                "m.relates_to": _thread_fallback(),
            },
        )
        client.upload.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_runtime_media_image_unthreaded_in_plaintext_room(self) -> None:
        """A plaintext room still receives the existing encrypted object."""
        client = _delivering_client(encrypted=False)
        attachment = RuntimeEncryptedMediaAttachment(
            attachment_id="att_photo",
            filename="photo.png",
            url="mxc://localhost/existing",
            key="key",
            iv="iv",
            sha256="hash",
            mime_type="image/png",
            size=12,
        )

        assert (
            await send_runtime_encrypted_media_message(client, "!room:localhost", attachment, provenance=SYSTEM_OUTPUT)
            == "$media:localhost"
        )

        assert _wire_content(client) == {
            "msgtype": "m.image",
            "body": "photo.png",
            "info": {"size": 12, "mimetype": "image/png"},
            "file": attachment.encrypted_file_content(),
        }
        client.upload.assert_not_awaited()


class TestEncryptionEnabledDuringMediaUpload:
    """A plaintext upload must never be referenced from a room that became encrypted meanwhile."""

    @pytest.mark.asyncio
    async def test_cached_room_file_send_refuses_plaintext_upload(self, tmp_path: Path) -> None:
        """Encryption turning on during the upload stops the send instead of exposing a plaintext URL."""
        client = _delivering_client(encrypted=False)

        async def upload_then_enable_encryption(**_kwargs: object) -> tuple[nio.UploadResponse, None]:
            client.rooms["!room:localhost"].encrypted = True
            client.olm = MagicMock()
            client.olm.device_id = "DEVICE"
            return _upload_response("mxc://localhost/plaintext"), None

        client.upload.side_effect = upload_then_enable_encryption
        file = tmp_path / "secret.txt"
        file.write_text("secret", encoding="utf-8")

        with patch("mindroom.matrix.client_delivery.crypto.ENCRYPTION_ENABLED", True):
            assert await send_file_message(client, "!room:localhost", file, provenance=SYSTEM_OUTPUT) is None

        assert client.upload.await_args.kwargs["content_type"] == "text/plain"
        client.room_send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_uncached_room_audio_send_refuses_plaintext_upload(self) -> None:
        """The post-upload state read decides, so an uncached room is protected too."""
        client = AsyncMock(spec=nio.AsyncClient)
        client.user_id = "@mindroom_test:localhost"
        client.rooms = {}
        client.olm = MagicMock()
        client.olm.device_id = "DEVICE"
        client.access_token = "token"  # noqa: S105
        client.upload.return_value = (_upload_response("mxc://localhost/plaintext"), None)
        client.room_get_state_event.side_effect = [
            nio.RoomGetStateEventError("not found", status_code="M_NOT_FOUND"),
            nio.RoomGetStateEventResponse({"algorithm": "m.megolm.v1.aes-sha2"}, "m.room.encryption", "", "!room"),
        ]

        with patch("mindroom.matrix.client_delivery.crypto.ENCRYPTION_ENABLED", True):
            assert (
                await send_audio_message(
                    client,
                    "!room:localhost",
                    b"audio",
                    mimetype="audio/ogg",
                    provenance=SYSTEM_OUTPUT,
                )
                is None
            )

        assert client.upload.await_args.kwargs["content_type"] == "audio/ogg"
        client.room_send.assert_not_awaited()
        client._send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_unreadable_state_after_upload_refuses_plaintext_upload(self) -> None:
        """A post-upload state read that fails cannot prove the room stayed plaintext."""
        client = AsyncMock(spec=nio.AsyncClient)
        client.user_id = "@mindroom_test:localhost"
        client.rooms = {}
        client.olm = None
        client.access_token = "token"  # noqa: S105
        client.upload.return_value = (_upload_response("mxc://localhost/plaintext"), None)
        client.room_get_state_event.side_effect = [
            nio.RoomGetStateEventError("not found", status_code="M_NOT_FOUND"),
            nio.RoomGetStateEventError("unavailable", status_code="M_UNKNOWN"),
        ]

        assert (
            await send_audio_message(
                client,
                "!room:localhost",
                b"audio",
                mimetype="audio/ogg",
                provenance=SYSTEM_OUTPUT,
            )
            is None
        )

        client.upload.assert_awaited_once()
        client.room_send.assert_not_awaited()
        client._send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_uncached_encrypted_room_never_takes_the_plaintext_raw_send(self) -> None:
        """Prepare an encrypted payload and call nio's room_send, never the plaintext raw send.

        Delivery returns None when nio rejects the uncached room.
        """
        client = AsyncMock(spec=nio.AsyncClient)
        client.user_id = "@mindroom_test:localhost"
        client.rooms = {}
        client.olm = MagicMock()
        client.olm.device_id = "DEVICE"
        client.access_token = "token"  # noqa: S105
        client.upload.return_value = (_upload_response("mxc://localhost/media"), None)
        client.room_get_state_event.return_value = nio.RoomGetStateEventResponse(
            {"algorithm": "m.megolm.v1.aes-sha2"},
            "m.room.encryption",
            "",
            "!room:localhost",
        )
        # nio refuses an encrypted send to a room missing from its cache.
        client.room_send.side_effect = nio.LocalProtocolError("No such room with id !room:localhost found.")

        with (
            patch("mindroom.matrix.client_delivery.crypto.ENCRYPTION_ENABLED", True),
            patch(
                "mindroom.matrix.media.crypto.attachments.encrypt_attachment",
                return_value=(b"encrypted", _TEST_ENCRYPTION_KEYS),
            ),
        ):
            event_id = await send_audio_message(
                client,
                "!room:localhost",
                b"audio",
                mimetype="audio/ogg",
                provenance=SYSTEM_OUTPUT,
            )

        assert event_id is None
        client.room_send.assert_awaited_once()
        assert _wire_content(client)["file"] == _encrypted_file("audio/ogg", 5)
        client._send.assert_not_awaited()


def _assert_too_large(outcome: object, *fragments: str) -> None:
    assert isinstance(outcome, MatrixDeliveryFailure)
    assert outcome.kind is MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE
    assert outcome.status == 413
    for fragment in fragments:
        assert fragment in outcome.detail


async def _warm_cached_limit(tmp_path: Path, limit: int) -> AsyncMock:
    client = _delivering_client(encrypted=False)
    client.content_repository_config.return_value = nio.ContentRepositoryConfigResponse(upload_size=limit)
    seed = tmp_path / "seed.bin"
    seed.write_bytes(b"a" * min(limit, 5))
    assert isinstance(
        await send_file_message_outcome(client, "!room:localhost", seed, provenance=SYSTEM_OUTPUT),
        DeliveredMatrixEvent,
    )
    assert cached_homeserver_max_upload_size(client) == limit
    client.upload.reset_mock()
    return client


class TestHomeserverMaxUploadSize:
    """Tests for homeserver_max_upload_size caching and fail-open behavior."""

    @pytest.mark.asyncio
    async def test_caches_positive_limit_per_client(self) -> None:
        """A valid m.upload.size response is cached so repeated uploads avoid extra config calls."""
        client = _mock_client()
        client.content_repository_config.return_value = nio.ContentRepositoryConfigResponse(
            upload_size=24 * 1024 * 1024,
        )

        assert await homeserver_max_upload_size(client) == 24 * 1024 * 1024
        assert await homeserver_max_upload_size(client) == 24 * 1024 * 1024
        client.content_repository_config.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "first_result",
        [
            nio.ContentRepositoryConfigError("unavailable", status_code="M_UNKNOWN"),
            RuntimeError("network down"),
            nio.ContentRepositoryConfigResponse(upload_size=None),
            nio.ContentRepositoryConfigResponse(upload_size=0),
        ],
        ids=["error-response", "exception", "omitted", "zero"],
    )
    async def test_fails_open_without_caching_and_recovers(self, first_result: object) -> None:
        """Errors, exceptions, or missing limits return None without poisoning the cache."""
        client = _mock_client()
        valid = nio.ContentRepositoryConfigResponse(upload_size=10 * 1024 * 1024)
        client.content_repository_config.side_effect = [first_result, valid]

        assert await homeserver_max_upload_size(client) is None
        assert await homeserver_max_upload_size(client) == 10 * 1024 * 1024
        assert client.content_repository_config.await_count == 2

    @pytest.mark.asyncio
    async def test_client_without_config_method_fails_open(self) -> None:
        """Minimal mock clients lacking content_repository_config fail open to None."""
        minimal_client = MagicMock(spec=[])
        assert await homeserver_max_upload_size(cast("nio.AsyncClient", minimal_client)) is None


class TestMediaUploadTooLarge:
    """Tests for pre-flight and server-side M_TOO_LARGE / HTTP 413 handling."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("encrypted", [False, True])
    async def test_preflight_rejects_oversized_file_without_reading_or_uploading(
        self,
        tmp_path: Path,
        encrypted: bool,
    ) -> None:
        """Files exceeding m.upload.size fail immediately without read_bytes(), upload(), or room_send()."""
        client = _delivering_client(encrypted=encrypted)
        client.content_repository_config.return_value = nio.ContentRepositoryConfigResponse(upload_size=1024)
        oversized = tmp_path / "report.log"
        oversized.write_bytes(b"x" * 2048)

        with patch.object(Path, "read_bytes", side_effect=AssertionError("read_bytes must not be called")):
            outcome = await send_file_message_outcome(client, "!room:localhost", oversized, provenance=SYSTEM_OUTPUT)

        _assert_too_large(outcome, "report.log", "2.0 KiB", "1.0 KiB", "M_TOO_LARGE", "Compress it")
        client.upload.assert_not_awaited()
        client.room_send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_preflight_allows_file_at_exact_upload_limit(self, tmp_path: Path) -> None:
        """A file whose byte size equals m.upload.size is allowed to upload."""
        client = _delivering_client(encrypted=False)
        client.content_repository_config.return_value = nio.ContentRepositoryConfigResponse(upload_size=1024)
        exact = tmp_path / "exact.bin"
        exact.write_bytes(b"x" * 1024)

        outcome = await send_file_message_outcome(client, "!room:localhost", exact, provenance=SYSTEM_OUTPUT)

        assert isinstance(outcome, DeliveredMatrixEvent)
        assert outcome.event_id == "$media:localhost"
        client.upload.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_preflight_rejects_oversized_bytes_without_uploading(self) -> None:
        """upload_media_bytes_as_mxc_outcome rejects payloads over m.upload.size before upload."""
        client = _mock_client(encrypted=True)
        client.content_repository_config.return_value = nio.ContentRepositoryConfigResponse(upload_size=100)

        outcome = await upload_media_bytes_as_mxc_outcome(
            client,
            "!room:localhost",
            b"a" * 150,
            filename="clip.png",
            mimetype="image/png",
        )

        _assert_too_large(outcome, "clip.png", "150 B", "100 B")
        client.upload.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("upload_error", "post_413_limit", "expected_fragment"),
        [
            (
                nio.UploadError("Payload too large", status_code="M_TOO_LARGE"),
                None,
                "was rejected by the homeserver as too large (M_TOO_LARGE)",
            ),
            (
                nio.UploadError("unknown error", http_status=413),
                None,
                "was rejected by the homeserver as too large (M_TOO_LARGE)",
            ),
            (
                nio.UploadError("Payload too large", status_code="M_TOO_LARGE", http_status=413),
                100,
                "exceeds the homeserver upload limit of 100 B (M_TOO_LARGE)",
            ),
        ],
        ids=["m-too-large-no-limit", "http-413-no-limit", "m-too-large-with-recovered-limit"],
    )
    async def test_server_side_too_large_upload_error_returns_typed_failure(
        self,
        upload_error: nio.UploadError,
        post_413_limit: int | None,
        expected_fragment: str,
    ) -> None:
        """Server-side M_TOO_LARGE or HTTP 413 UploadError becomes a PAYLOAD_TOO_LARGE failure."""
        client = _mock_client(encrypted=False)
        client.content_repository_config.side_effect = [
            nio.ContentRepositoryConfigError("temp error"),
            (
                nio.ContentRepositoryConfigResponse(upload_size=post_413_limit)
                if post_413_limit is not None
                else nio.ContentRepositoryConfigError("still unavailable")
            ),
        ]
        client.upload.return_value = (upload_error, None)

        outcome = await upload_media_bytes_as_mxc_outcome(
            client,
            "!room:localhost",
            b"z" * 250,
            filename="big.bin",
            mimetype="application/octet-stream",
        )

        _assert_too_large(outcome, "big.bin", "250 B", expected_fragment, "Compress it")

    @pytest.mark.asyncio
    async def test_non_413_upload_error_keeps_send_file_message_outcome_none(self, tmp_path: Path) -> None:
        """Generic upload errors continue returning None so callers know no event was requested."""
        client = _mock_client(encrypted=False)
        client.upload.return_value = (nio.UploadError("server error", status_code="M_UNKNOWN", http_status=500), None)
        sample = tmp_path / "doc.txt"
        sample.write_text("hello", encoding="utf-8")

        assert await send_file_message_outcome(client, "!room:localhost", sample, provenance=SYSTEM_OUTPUT) is None

    def test_near_boundary_formatting_includes_exact_byte_counts(self) -> None:
        """When file size and limit round to the same MiB string, exact byte counts disambiguate them."""
        limit = 24 * 1024 * 1024
        detail = _format_media_too_large_detail("report.log", limit + 1, limit)
        assert f"{limit + 1} B" in detail
        assert f"{limit} B" in detail
        assert "24.0 MiB" in detail

    @pytest.mark.asyncio
    async def test_stale_cached_limit_refreshes_when_homeserver_raises_limit(self, tmp_path: Path) -> None:
        """Raising m.upload.size on the homeserver unblocks retries on the same client without extra hot-path calls."""
        client = _delivering_client(encrypted=False)
        client.content_repository_config.return_value = nio.ContentRepositoryConfigResponse(upload_size=10)
        fifteen, five, eighteen = tmp_path / "fifteen.bin", tmp_path / "five.bin", tmp_path / "eighteen.bin"
        fifteen.write_bytes(b"a" * 15)
        five.write_bytes(b"b" * 5)
        eighteen.write_bytes(b"c" * 18)

        _assert_too_large(
            await send_file_message_outcome(client, "!room:localhost", fifteen, provenance=SYSTEM_OUTPUT),
            "10 B",
        )
        assert client.content_repository_config.await_count == 1
        client.upload.assert_not_awaited()

        # Hot path: fitting file reuses the cached limit with zero extra config requests.
        assert isinstance(
            await send_file_message_outcome(client, "!room:localhost", five, provenance=SYSTEM_OUTPUT),
            DeliveredMatrixEvent,
        )
        assert client.content_repository_config.await_count == 1

        # Homeserver raises the limit; retrying the 15-byte file refreshes the cache and succeeds.
        client.content_repository_config.return_value = nio.ContentRepositoryConfigResponse(upload_size=20)
        assert isinstance(
            await send_file_message_outcome(client, "!room:localhost", fifteen, provenance=SYSTEM_OUTPUT),
            DeliveredMatrixEvent,
        )
        assert client.content_repository_config.await_count == 2
        assert cached_homeserver_max_upload_size(client) == 20

        # Subsequent fitting file reuses the refreshed limit without another config request.
        assert isinstance(
            await send_file_message_outcome(client, "!room:localhost", eighteen, provenance=SYSTEM_OUTPUT),
            DeliveredMatrixEvent,
        )
        assert client.content_repository_config.await_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "refresh_response",
        [
            nio.ContentRepositoryConfigResponse(upload_size=None),
            nio.ContentRepositoryConfigError("config unavailable"),
        ],
        ids=["limit-omitted", "config-error"],
    )
    async def test_stale_cached_limit_evicts_cache_when_homeserver_drops_limit(
        self,
        tmp_path: Path,
        refresh_response: object,
    ) -> None:
        """If a refresh finds no advertised limit or errors, the stale cached limit is evicted and upload proceeds."""
        client = await _warm_cached_limit(tmp_path, 10)
        fifteen = tmp_path / "fifteen.bin"
        fifteen.write_bytes(b"b" * 15)

        client.content_repository_config.return_value = refresh_response
        outcome = await send_file_message_outcome(client, "!room:localhost", fifteen, provenance=SYSTEM_OUTPUT)

        assert isinstance(outcome, DeliveredMatrixEvent)
        assert cached_homeserver_max_upload_size(client) is None
        assert client.content_repository_config.await_count == 2

    @pytest.mark.asyncio
    async def test_stale_cached_limit_still_rejects_without_reading_when_limit_unchanged(self, tmp_path: Path) -> None:
        """When a cached limit is confirmed unchanged on refresh, the file is still rejected before read_bytes()."""
        client = await _warm_cached_limit(tmp_path, 10)
        fifteen = tmp_path / "fifteen.bin"
        fifteen.write_bytes(b"b" * 15)

        with patch.object(Path, "read_bytes", side_effect=AssertionError("read_bytes must not be called")):
            outcome = await send_file_message_outcome(client, "!room:localhost", fifteen, provenance=SYSTEM_OUTPUT)

        _assert_too_large(outcome, "10 B")
        assert client.content_repository_config.await_count == 2
        client.upload.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_server_413_refreshes_stale_higher_cached_limit(self, tmp_path: Path) -> None:
        """When the homeserver lowers its limit and rejects with 413, the stale higher cache is refreshed."""
        client = await _warm_cached_limit(tmp_path, 20)
        client.content_repository_config.return_value = nio.ContentRepositoryConfigResponse(upload_size=10)
        client.upload.return_value = (nio.UploadError("Too large", status_code="M_TOO_LARGE", http_status=413), None)

        outcome = await upload_media_bytes_as_mxc_outcome(
            client,
            "!room:localhost",
            b"x" * 15,
            filename="trimmed.bin",
            mimetype="application/octet-stream",
        )

        _assert_too_large(outcome, "exceeds the homeserver upload limit of 10 B (M_TOO_LARGE)")
        assert cached_homeserver_max_upload_size(client) == 10
