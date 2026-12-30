"""Tests for large message handling."""

import copy
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import aiohttp
import nio
import pytest
from nio.crypto import OutboundGroupSession
from nio.crypto.attachments import decrypt_attachment
from nio.durable import open_durable_sync
from structlog.testing import capture_logs

from mindroom.constants import (
    AGENT_AUTHORED_KEY,
    ATTACHMENT_IDS_KEY,
    CONFIG_CONFIRMATION_REACTION_KEY,
    HOOK_MESSAGE_RECEIVED_DEPTH_KEY,
    ORIGINAL_SENDER_KEY,
    PER_FIRE_THREAD_ROOT_EVENT_ID_KEY,
    PER_FIRE_THREAD_ROOT_KEY,
    SKIP_MENTIONS_KEY,
    SOURCE_KIND_KEY,
    VISIBLE_ROUTER_VOICE_ECHO_KEY,
    VOICE_RAW_AUDIO_FALLBACK_KEY,
    VOICE_SOURCE_EVENT_ID_KEY,
)
from mindroom.interactive import parse_and_format_interactive
from mindroom.logging_config import tool_payload_log_guard
from mindroom.matrix.client_delivery import edit_message_result, send_message_result
from mindroom.matrix.client_session import MindRoomAsyncClient, _MatrixTransportShutdownError
from mindroom.matrix.event_types import WORKFLOW_RUN_CONTENT_KEY
from mindroom.matrix.large_messages import (
    _MATRIX_EVENT_HARD_LIMIT,
    _NORMAL_MESSAGE_LIMIT,
    _SIDECAR_UPLOAD_FALLBACK_INDICATOR,
    EDIT_MESSAGE_SIZE_LIMIT,
    MatrixEventTooLargeError,
    MatrixSidecarUploadError,
    _calculate_delivery_event_size,
    _create_preview,
    _largest_fitting_limit,
    _oversized_nonterminal_streaming_edit_next_allowed_at,
    calculate_event_size,
    is_edit_message,
    prepare_large_message,
    should_send_oversized_nonterminal_streaming_edit,
    upload_json_sidecar,
)
from mindroom.matrix.media import parse_matrix_media_event_source
from mindroom.matrix.message_builder import markdown_to_html
from mindroom.matrix.message_content import extract_and_resolve_message
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.matrix_content_keys import (
    CALL_TRANSCRIPT_CONTENT_KEY,
    ROUTE_EVENT_TYPE,
    STREAM_STATUS_KEY,
    STREAM_STATUS_STREAMING,
    STREAM_WARMUP_SUFFIX_KEY,
)
from mindroom.matrix_content_keys import TOOL_TRACE_CONTENT_KEY as _TOOL_TRACE_KEY
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.tool_system.events import tool_markers_out_of_text
from tests.runtime_fixture_helpers import (
    TEST_ACCESS_TOKEN,
    FakeMediaResponse,
    make_matrix_client_mock,
    serve_media_download,
)

_SIDECAR_UPLOAD_FALLBACK_TEXT = _SIDECAR_UPLOAD_FALLBACK_INDICATOR.strip()


class _UploadClient:
    olm = None
    user_id = "@sender:server"
    device_id = "DEVICE"

    def __init__(self, upload_result: object | BaseException, *, user_id: str = "@sender:server") -> None:
        self.upload_result = upload_result
        self.user_id = user_id
        self.uploaded_data: bytes | None = None

    async def upload(self, **kwargs) -> tuple[object, None]:  # noqa: ANN003
        if isinstance(self.upload_result, BaseException):
            raise self.upload_result
        data_provider = kwargs.get("data_provider")
        if data_provider:
            data = data_provider(None, None)
            self.uploaded_data = data.read()
        return self.upload_result, None


def _large_text_content(prefix: str) -> dict[str, str]:
    return {"body": prefix + ("x" * 100000), "msgtype": "m.text"}


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [False, True])
async def test_json_sidecar_upload_preserves_bytes_and_metadata(encrypted: bool) -> None:
    """Sidecars retain plaintext size and type while uploading decryptable bytes under the right name."""
    client = MagicMock(spec=nio.AsyncClient)
    client.upload.return_value = (nio.UploadResponse("mxc://server/sidecar"), None)
    text = '{"body":"Sidecar with UTF-8: café"}'
    mimetype = "application/json"
    filename = "message-content.json"

    uri, info = await upload_json_sidecar(
        client,
        "!room:localhost",
        {"body": "Sidecar with UTF-8: café"},
        room_encrypted=encrypted,
    )

    assert uri == "mxc://server/sidecar"
    assert info is not None
    assert info["url"] == uri
    assert info["size"] == len(text.encode())
    assert info["mimetype"] == mimetype
    kwargs = client.upload.call_args.kwargs
    uploaded = kwargs["data_provider"](None, None).read()
    assert kwargs["filesize"] == len(uploaded)
    assert kwargs["filename"] == (f"{filename}.enc" if encrypted else filename)
    assert kwargs["content_type"] == ("application/octet-stream" if encrypted else mimetype)
    if encrypted:
        assert uploaded != text.encode()
        assert info["v"] == "v2"
        assert (
            decrypt_attachment(
                uploaded,
                info["key"]["k"],
                info["hashes"]["sha256"],
                info["iv"],
            )
            == text.encode()
        )
    else:
        assert uploaded == text.encode()
        assert set(info) == {"url", "size", "mimetype"}


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_field", ["key", "iv", "hashes"])
async def test_json_sidecar_upload_rejects_incomplete_encryption_metadata(missing_field: str) -> None:
    """Sidecars handle malformed SDK metadata as an encryption failure before uploading."""
    client = _UploadClient(nio.UploadResponse("mxc://server/sidecar"))
    encryption = {
        "v": "v2",
        "key": {"kty": "oct", "alg": "A256CTR", "ext": True, "k": "key", "key_ops": ["encrypt", "decrypt"]},
        "iv": "iv",
        "hashes": {"sha256": "hash"},
    }
    del encryption[missing_field]

    with patch("mindroom.matrix.media.crypto.attachments.encrypt_attachment", return_value=(b"encrypted", encryption)):
        assert await upload_json_sidecar(client, "!room:localhost", {"body": "secret"}, room_encrypted=True) == (
            None,
            None,
        )

    assert client.uploaded_data is None


def _actual_encrypted_event_size(
    content: dict[str, object],
    *,
    room_id: str,
    device_id: str = "DEVICE",
) -> int:
    """Encrypt one event with Megolm and measure the resulting content envelope."""
    session = OutboundGroupSession()
    session.shared = True
    plaintext = nio.Api.to_json(
        {
            "content": content,
            "type": "m.room.message",
            "room_id": room_id,
        },
    )
    encrypted_content: dict[str, object] = {
        "algorithm": "m.megolm.v1.aes-sha2",
        "sender_key": "s" * 43,
        "ciphertext": session.encrypt(plaintext),
        "session_id": "i" * 43,
        "device_id": device_id,
    }
    relation = content.get("m.relates_to")
    if isinstance(relation, dict):
        encrypted_content["m.relates_to"] = relation
    stream_status = content.get(STREAM_STATUS_KEY)
    if isinstance(stream_status, str):
        encrypted_content[STREAM_STATUS_KEY] = stream_status
    if content.get(VISIBLE_ROUTER_VOICE_ECHO_KEY) is True:
        encrypted_content[VISIBLE_ROUTER_VOICE_ECHO_KEY] = True
    config_reaction_id = content.get(CONFIG_CONFIRMATION_REACTION_KEY)
    if isinstance(config_reaction_id, str):
        encrypted_content[CONFIG_CONFIRMATION_REACTION_KEY] = config_reaction_id
    return calculate_event_size(encrypted_content)


def test_encrypted_event_size_estimate_bounds_real_megolm_output() -> None:
    """The delivery estimate must include Megolm expansion without consuming a live session."""
    content: dict[str, object] = {
        "body": "x" * 45_750,
        "msgtype": "m.text",
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$target"},
        STREAM_STATUS_KEY: "completed",
        VISIBLE_ROUTER_VOICE_ECHO_KEY: True,
        CONFIG_CONFIRMATION_REACTION_KEY: "$reaction",
    }

    estimated = _calculate_delivery_event_size(
        content,
        room_id="!room:server",
        room_encrypted=True,
        device_id="DEVICE",
    )
    actual = _actual_encrypted_event_size(content, room_id="!room:server")

    assert _MATRIX_EVENT_HARD_LIMIT - 256 <= actual <= _MATRIX_EVENT_HARD_LIMIT
    assert actual <= estimated <= actual + 16


@pytest.mark.asyncio
async def test_prepare_encrypted_normal_message_fits_after_megolm_encryption() -> None:
    """A plaintext-sized normal message must be sidecarred when ciphertext would overflow."""
    content = {"body": "x" * 50_000, "msgtype": "m.text"}

    prepared = await prepare_large_message(
        _UploadClient(nio.UploadResponse("mxc://server/encrypted-normal-sidecar")),
        "!room:server",
        content,
        room_encrypted=True,
    )

    assert prepared["msgtype"] == "m.file"
    assert prepared["file"]["url"] == "mxc://server/encrypted-normal-sidecar"
    assert _actual_encrypted_event_size(prepared, room_id="!room:server") <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_oversized_voice_transcript_preview_stays_a_display_only_echo() -> None:
    """The one visible event of a transcript too large for it keeps the marker clients and turn ingress read."""
    content = {"body": "x" * 70_000, "msgtype": "m.text", VISIBLE_ROUTER_VOICE_ECHO_KEY: True}

    prepared = await prepare_large_message(
        _UploadClient(nio.UploadResponse("mxc://server/transcript-sidecar")),
        "!room:server",
        content,
        room_encrypted=False,
    )

    assert "io.mindroom.long_text" in prepared
    assert prepared[VISIBLE_ROUTER_VOICE_ECHO_KEY] is True


@pytest.mark.parametrize("is_edit", [False, True])
@pytest.mark.asyncio
async def test_oversized_interactive_values_do_not_escape_the_matrix_event_limit(is_edit: bool) -> None:
    """Unbounded local selection values must not be copied into the preview event."""
    raw = json.dumps(
        {
            "question": "Choose",
            "options": [{"emoji": "1️⃣", "label": "Huge", "value": "x" * 70_000}],
        },
    )
    parsed = parse_and_format_interactive(f"```interactive\n{raw}\n```", extract_mapping=True)
    assert parsed.interactive_metadata is None
    assert "React with an emoji" not in parsed.formatted_text
    content: dict[str, object] = {"msgtype": "m.text", "body": parsed.formatted_text}
    if is_edit:
        content = {
            "msgtype": "m.text",
            "body": f"* {parsed.formatted_text}",
            "m.new_content": content,
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$target"},
        }

    prepared = await prepare_large_message(
        _UploadClient(nio.UploadResponse("mxc://server/sidecar")),
        "!room:server",
        content,
        room_encrypted=False,
    )

    assert "io.mindroom.interactive" not in prepared
    assert calculate_event_size(prepared) <= _MATRIX_EVENT_HARD_LIMIT


def _assert_text_sidecar_fallback(result: dict[str, object], expected_prefix: str) -> None:
    assert result["msgtype"] == "m.text"
    assert isinstance(result["body"], str)
    assert result["body"].startswith(expected_prefix)
    assert _SIDECAR_UPLOAD_FALLBACK_TEXT in result["body"]
    assert "m.file" not in result.values()
    assert "filename" not in result
    assert "info" not in result
    assert "url" not in result
    assert "file" not in result
    assert "io.mindroom.long_text" not in result
    assert calculate_event_size(result) <= _NORMAL_MESSAGE_LIMIT


def test_calculate_event_size() -> None:
    """Test event size calculation."""
    # Small message
    content = {"body": "Hello", "msgtype": "m.text"}
    size = calculate_event_size(content)
    assert size < 3000  # Small message + overhead

    # Large message
    large_text = "x" * 50000
    content = {"body": large_text, "msgtype": "m.text"}
    size = calculate_event_size(content)
    assert size > 50000
    assert size < 55000  # Text + overhead


def test_is_edit_message() -> None:
    """Test edit message detection."""
    # Regular message
    regular = {"body": "Hello", "msgtype": "m.text"}
    assert not is_edit_message(regular)

    # Edit with m.new_content
    edit1 = {
        "body": "* Hello",
        "m.new_content": {"body": "Hello", "msgtype": "m.text"},
        "msgtype": "m.text",
    }
    assert is_edit_message(edit1)

    # Edit with m.relates_to replace
    edit2 = {
        "body": "* Hello",
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$123"},
        "msgtype": "m.text",
    }
    assert is_edit_message(edit2)


def _oversized_edit_content(original_event_id: str, body: str) -> dict[str, object]:
    return {
        "body": f"* {body}",
        "m.new_content": {
            "body": body,
            "msgtype": "m.text",
            STREAM_STATUS_KEY: STREAM_STATUS_STREAMING,
        },
        "m.relates_to": {"rel_type": "m.replace", "event_id": original_event_id},
        "msgtype": "m.text",
    }


def test_oversized_nonterminal_streaming_edit_rate_limit_prunes_expired_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized streaming-edit rate state should not retain old streams forever."""
    body = "x" * 40000
    interval = max(5.0, calculate_event_size(_oversized_edit_content("$old", body)) / 4096)
    monotonic_values = iter([100.0, 100.0 + interval])
    monkeypatch.setattr("mindroom.matrix.large_messages.monotonic", lambda: next(monotonic_values))

    assert should_send_oversized_nonterminal_streaming_edit(
        room_id="!room:server",
        original_event_id="$old",
        edit_content=_oversized_edit_content("$old", body),
    )
    assert _oversized_nonterminal_streaming_edit_next_allowed_at == {("!room:server", "$old"): 100.0 + interval}

    assert should_send_oversized_nonterminal_streaming_edit(
        room_id="!room:server",
        original_event_id="$new",
        edit_content=_oversized_edit_content("$new", body),
    )

    assert _oversized_nonterminal_streaming_edit_next_allowed_at == {
        ("!room:server", "$new"): 100.0 + 2 * interval,
    }


def test_oversized_nonterminal_streaming_edit_interval_grows_with_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """Large in-progress edits upload sidecars at a bounded average byte rate."""
    edit = _oversized_edit_content("$big", "x" * 1_000_000)
    expected_interval = calculate_event_size(edit) / 4096
    assert expected_interval > 200
    now = {"value": 1000.0}
    monkeypatch.setattr("mindroom.matrix.large_messages.monotonic", lambda: now["value"])

    def allowed() -> bool:
        return should_send_oversized_nonterminal_streaming_edit(
            room_id="!room:server",
            original_event_id="$big",
            edit_content=edit,
        )

    assert allowed()
    now["value"] = 1000.0 + 6.0
    assert not allowed()
    now["value"] = 1000.0 + expected_interval - 1.0
    assert not allowed()
    now["value"] = 1000.0 + expected_interval + 0.001
    assert allowed()


def test__create_preview() -> None:
    """Test preview creation."""
    # Short text - no truncation
    short_text = "Hello world"
    preview = _create_preview(short_text, 1000)
    assert preview == short_text

    # Long text - should truncate
    long_text = "Hello world. " * 1000
    preview = _create_preview(long_text, 1000)
    assert len(preview.encode("utf-8")) <= 1000
    assert "[Message continues in attached file]" in preview

    # Budget too small for any preview text — should return indicator only
    tiny_preview = _create_preview("Hello world. " * 1000, 10)
    assert tiny_preview == "[Message continues in attached file]"

    zero_preview = _create_preview("Hello world", 0)
    assert zero_preview == "[Message continues in attached file]"

    # Test natural break points
    paragraph_text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph." * 100
    preview = _create_preview(paragraph_text, 500)
    assert len(preview.encode("utf-8")) <= 500
    # Should break at paragraph boundary
    assert preview.count("\n\n") >= 1 or "[Message continues in attached file]" in preview


@pytest.mark.asyncio
async def test_an_event_without_text_is_sent_as_it_is_or_refused() -> None:
    """A hidden route in a thread has no body a sidecar could carry: it fits the event limit, or it is too large."""
    client = _UploadClient(nio.UploadResponse("mxc://server/unused"))
    route = {ROUTE_EVENT_TYPE: {"entity": "@agent:server", "event_ids": ["$voice"]}}

    over_the_text_limit = {**route, SOURCE_KIND_KEY: "x" * (_NORMAL_MESSAGE_LIMIT + 1_000)}
    assert await prepare_large_message(client, "!room:server", over_the_text_limit, room_encrypted=False) is (
        over_the_text_limit
    )

    over_the_event_limit = {**route, SOURCE_KIND_KEY: "x" * _MATRIX_EVENT_HARD_LIMIT}
    with pytest.raises(MatrixEventTooLargeError):
        await prepare_large_message(client, "!room:server", over_the_event_limit, room_encrypted=False)


@pytest.mark.asyncio
async def test_prepare_large_message_passthrough() -> None:
    """Test that small messages pass through unchanged."""
    client = _UploadClient(nio.UploadResponse("mxc://server/unused"))

    # Small message should pass through
    small_content = {"body": "Small message", "msgtype": "m.text"}
    result = await prepare_large_message(client, "!room:server", small_content, room_encrypted=False)
    assert result == small_content

    # Message just under limit should pass through
    text = "x" * (_NORMAL_MESSAGE_LIMIT - 3000)
    content = {"body": text, "msgtype": "m.text"}
    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)
    assert result == content


@pytest.mark.asyncio
async def test_prepare_large_message_truncation() -> None:
    """Test that large messages get truncated with MXC upload."""
    client = _UploadClient(nio.UploadResponse("mxc://server/file123"))

    # Large message should get processed
    large_text = "x" * 100000  # 100KB
    content = {"body": large_text, "msgtype": "m.text"}
    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    # Should be an m.file message
    assert result["msgtype"] == "m.file"
    assert "filename" in result
    assert result["filename"] == "message-content.json"

    # Should have file info
    assert "info" in result or "file" in result
    if "info" in result:
        expected_size = len(json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
        assert result["info"]["mimetype"] == "application/json"
        assert result["info"]["size"] == expected_size

    # Should have URL
    assert "url" in result or "file" in result

    # Should have custom metadata
    assert "io.mindroom.long_text" in result
    assert result["io.mindroom.long_text"]["version"] == 2
    assert result["io.mindroom.long_text"]["encoding"] == "matrix_event_content_json"
    assert result["io.mindroom.long_text"]["is_complete_content"] is True

    # Body should be truncated preview
    assert len(result["body"]) < len(large_text)
    assert "[Message continues in attached file]" in result["body"]

    assert client.uploaded_data is not None
    assert json.loads(client.uploaded_data.decode("utf-8")) == content

    # Preview should fit in limit
    assert calculate_event_size(result) <= _NORMAL_MESSAGE_LIMIT


@pytest.mark.asyncio
@pytest.mark.parametrize("vetoed", [False, True], ids=["allowed", "protected"])
@pytest.mark.parametrize(
    ("failure", "status", "event", "level"),
    [
        ("refused", 403, "large_message_sidecar_upload_failed", "error"),
        ("retryable", 503, "large_message_sidecar_upload_failed", "warning"),
        ("upload", None, "Failed to upload text", "error"),
        ("prepare", None, "Failed to encrypt attachment", "error"),
    ],
)
async def test_large_message_upload_failure_delivers_text_with_safe_logs(
    failure: str,
    status: int | None,
    event: str,
    level: str,
    *,
    vetoed: bool,
) -> None:
    """Send the same fallback text under both policies, keeping only safe diagnostics for protected tools."""
    room = "!room:server"
    marker = "synthetic-sidecar-failure"
    client = make_matrix_client_mock()
    client.room_send.return_value = nio.RoomSendResponse("$sent", room)
    content = _large_text_content("upload failure ")
    error = RuntimeError(marker)
    if status is None:
        client.upload.side_effect = error
    else:
        client.upload.return_value = (nio.UploadError(marker, http_status=status), None)

    with capture_logs() as logs, tool_payload_log_guard(lambda: vetoed):
        if failure == "prepare":
            with patch("mindroom.matrix.large_messages.prepare_media_upload", side_effect=error):
                result = await send_message_result(client, room, content, provenance=SYSTEM_OUTPUT)
            client.upload.assert_not_awaited()
        else:
            result = await send_message_result(client, room, content, provenance=SYSTEM_OUTPUT)
            client.upload.assert_awaited_once()

    assert result is not None
    assert result.event_id == "$sent"
    _assert_text_sidecar_fallback(result.content_sent, "upload failure ")
    [entry] = [log for log in logs if log["event"] == event]
    assert entry["log_level"] == level
    assert bool(entry.get("exc_info")) is (status is None and not vetoed), entry
    if status is not None:
        assert entry["room_id"] == room
        assert entry["http_status"] == status
    if vetoed:
        assert marker not in repr(entry)
        assert "error" not in entry
    elif status is not None:
        assert marker in entry["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming_edit", [False, True])
@pytest.mark.parametrize(
    "error",
    [nio.LocalProtocolError("durable sync session is poisoned"), _MatrixTransportShutdownError()],
)
async def test_poisoned_client_aborts_durable_sidecar_preparation(streaming_edit: bool, error: Exception) -> None:
    """Neither a final message nor a progress edit freezes a preview after a local upload exception."""
    client = _UploadClient(error)
    message = _large_text_content("sample ")
    content = _oversized_edit_content("$reply", message["body"]) if streaming_edit else message

    with pytest.raises(MatrixSidecarUploadError, match=r"^Failed to upload Matrix message sidecar$") as raised:
        await prepare_large_message(
            client,
            "!room:server",
            content,
            room_encrypted=False,
            prepare_for_encrypted_delivery=True,
        )
    assert raised.value.__cause__ is error


def _bare_upload_error(status: int) -> nio.UploadError:
    """Return an upload failure as nio parses a proxy's answer that carries no Matrix errcode."""
    error = nio.UploadResponse.from_dict({})
    assert isinstance(error, nio.UploadError)
    error.transport_response = MagicMock(spec=aiohttp.ClientResponse, status=status)
    return error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outage", "error_type", "waited_out"),
    [
        (aiohttp.ClientConnectionError("Connection refused"), "ClientConnectionError", True),
        (TimeoutError(), "TimeoutError", True),
        (nio.UploadError("Too many requests", "M_LIMIT_EXCEEDED"), "M_LIMIT_EXCEEDED", True),
        (_bare_upload_error(429), "HTTP 429", True),
        (_bare_upload_error(502), "HTTP 502", True),
        (_bare_upload_error(503), "HTTP 503", True),
        (_bare_upload_error(504), "HTTP 504", True),
        (_bare_upload_error(500), None, False),
        (_bare_upload_error(507), None, False),
    ],
)
@pytest.mark.parametrize("durable", [True, False])
async def test_durable_preparation_waits_out_an_outage_instead_of_freezing_a_truncated_text(
    monkeypatch: pytest.MonkeyPatch,
    outage: object,
    error_type: str | None,
    waited_out: bool,
    durable: bool,
) -> None:
    """A payload frozen for later delivery keeps its sidecar when uploads fail past nio's retry bound, then recover.

    A non-retryable server error falls back to text.
    """
    waits: list[float] = []

    async def record_wait(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr("mindroom.matrix.media.asyncio.sleep", record_wait)
    client = _UploadClient(nio.UploadResponse("mxc://server/sidecar"))
    recovered_upload = client.upload
    attempts = 0

    async def upload(**kwargs: object) -> tuple[object, None]:
        nonlocal attempts
        attempts += 1
        if attempts > 3:
            return await recovered_upload(**kwargs)
        if isinstance(outage, BaseException):
            raise outage
        return outage, None

    client.upload = upload  # type: ignore[method-assign]
    content = _large_text_content("durable ")
    with capture_logs() as logs:
        result = await prepare_large_message(
            client,
            "!room:server",
            content,
            room_encrypted=False,
            prepare_for_encrypted_delivery=durable,
        )

    wait_logs = [log for log in logs if log["event"] == "matrix_upload_waiting_for_homeserver"]
    if durable and waited_out:
        assert attempts == 4
        assert result["msgtype"] == "m.file"
        assert result["file"]["url"] == "mxc://server/sidecar"
        assert _SIDECAR_UPLOAD_FALLBACK_TEXT not in result["body"]
        assert waits == [10.0] * 3
        assert [(log["log_level"], log["room_id"], log["error_type"]) for log in wait_logs] == [
            ("warning", "!room:server", error_type),
        ] * 3
    else:
        assert attempts == 1
        _assert_text_sidecar_fallback(result, "durable ")
        assert waits == []
        assert wait_logs == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "log_level", "cause"),
    [
        ("stopped", "warning", nio.LocalProtocolError),
        ("poisoned", "error", nio.LocalProtocolError),
        ("logged_out", "error", nio.LocalProtocolError),
        ("shutdown_fenced", "warning", _MatrixTransportShutdownError),
    ],
)
async def test_sidecar_upload_refused_by_a_stopped_owner_logs_at_warning(
    tmp_path: Path,
    case: str,
    log_level: str,
    cause: type[Exception],
) -> None:
    """A closing session or a shutdown transport fence logs its refusal at warning without a traceback.

    A session poisoned by a failure, and a client that never logged in, refuse with the same ``LocalProtocolError``
    and still log at error.
    """
    client = MindRoomAsyncClient("http://127.0.0.1:9", "@bot:server", "BOT", store_path=None)
    session = None
    if case != "logged_out":
        client.restore_login("@bot:server", "BOT", "token")
        session = open_durable_sync(client, consumer_id=uuid4(), store_path=tmp_path)
    if case == "stopped":
        await session.close()
    if case == "poisoned":
        client._dispose()
    if case == "shutdown_fenced":
        client.begin_process_shutdown_transport_fence()

    try:
        with capture_logs() as logs:
            assert await upload_json_sidecar(
                client,
                "!room:server",
                {"body": "full"},
                room_encrypted=False,
                durable=True,
            ) == (
                None,
                None,
            )
            with pytest.raises(MatrixSidecarUploadError) as raised:
                await upload_json_sidecar(
                    client,
                    "!room:server",
                    {"body": "full"},
                    room_encrypted=False,
                    durable=True,
                    raise_on_failure=True,
                )
    finally:
        if session is not None:
            await session.close()
    assert isinstance(raised.value.__cause__, cause)
    assert [(log["event"], log["log_level"], "exc_info" in log) for log in logs] == [
        ("Failed to upload text", log_level, log_level == "error"),
    ] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError("socket read stalled"),
        aiohttp.ClientConnectionError("connection reset"),
        nio.UploadError("rate-limited", http_status=429),
        nio.UploadError("unavailable", http_status=503),
    ],
    ids=["socket-timeout", "connection", "http-429", "http-503"],
)
async def test_nonwaiting_sidecar_reports_transient_upload_failure_without_waiting(
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception | nio.UploadError,
) -> None:
    """A socket stall or transient refusal leaves preparation retryable without an outage loop."""
    client = _UploadClient(failure)
    upload = AsyncMock(wraps=client.upload)
    monkeypatch.setattr(client, "upload", upload)
    sleep = AsyncMock(side_effect=AssertionError("nonwaiting upload entered the outage sleep loop"))
    with (
        capture_logs() as logs,
        patch("mindroom.matrix.media.asyncio.sleep", sleep),
        pytest.raises(MatrixSidecarUploadError) as raised,
    ):
        await prepare_large_message(
            client,
            "!room:server",
            _large_text_content("Sample "),
            room_encrypted=False,
            prepare_for_encrypted_delivery=True,
            wait_for_upload_outage=False,
        )
    assert raised.value.__cause__ is (failure if isinstance(failure, Exception) else None)
    upload.assert_awaited_once()
    sleep.assert_not_awaited()
    assert logs[-1]["log_level"] == "warning"
    assert "exc_info" not in logs[-1]


@pytest.mark.asyncio
async def test_frozen_nonterminal_edit_waits_out_an_outage_for_its_sidecar(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pause row is frozen like a final answer, so its sidecar upload outlasts nio's retry bound too."""
    monkeypatch.setattr("mindroom.matrix.media._DURABLE_UPLOAD_RETRY_SECONDS", 0)
    client = _UploadClient(nio.UploadResponse("mxc://server/sidecar"))
    recovered_upload = client.upload
    outage = aiohttp.ClientConnectionError("Connection refused")
    attempts = 0

    async def upload(**kwargs: object) -> tuple[object, None]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise outage
        return await recovered_upload(**kwargs)

    client.upload = upload  # type: ignore[method-assign]

    result = await prepare_large_message(
        client,
        "!room:server",
        _oversized_edit_content("$reply", "paused " + ("x" * 100000)),
        room_encrypted=False,
        prepare_for_encrypted_delivery=True,
    )

    assert attempts == 2
    assert result["m.new_content"][STREAM_STATUS_KEY] == STREAM_STATUS_STREAMING
    assert "io.mindroom.long_text" in result["m.new_content"]


@pytest.mark.asyncio
async def test_prepare_large_message_missing_content_uri_falls_back_to_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Upload responses without MXC URIs should not create malformed m.file previews."""
    mock_logger = MagicMock()
    monkeypatch.setattr("mindroom.matrix.large_messages.logger", mock_logger)
    client = _UploadClient(nio.UploadResponse(""))
    content = _large_text_content("missing uri ")

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    _assert_text_sidecar_fallback(result, "missing uri ")
    mock_logger.warning.assert_any_call(
        "large_message_sidecar_unavailable_using_text_fallback",
        room_id="!room:server",
        original_size_bytes=calculate_event_size(content),
        is_edit=False,
        has_mxc_uri=False,
        has_file_info=False,
    )
    assert client.uploaded_data is not None
    assert json.loads(client.uploaded_data.decode("utf-8")) == content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "file_info",
    [
        None,
        {},
        {"size": 123},
        {"mimetype": "application/json"},
    ],
)
async def test_prepare_large_message_missing_sidecar_file_metadata_falls_back_to_text(
    monkeypatch: pytest.MonkeyPatch,
    file_info: dict[str, object] | None,
) -> None:
    """Sidecar uploads without usable file metadata should use text instead of broken m.file."""

    async def missing_file_metadata(
        _client: nio.AsyncClient,
        _room_id: str,
        _full_content: dict[str, object],
        *,
        room_encrypted: bool,
        durable: bool,
    ) -> tuple[str, dict[str, object] | None]:
        assert room_encrypted is False
        assert durable is False
        return "mxc://server/missing-metadata", file_info

    monkeypatch.setattr("mindroom.matrix.large_messages.upload_json_sidecar", missing_file_metadata)
    client = _UploadClient(nio.UploadResponse("mxc://server/unused"))
    content = _large_text_content("missing metadata ")

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    _assert_text_sidecar_fallback(result, "missing metadata ")


@pytest.mark.asyncio
async def test_prepare_large_message_encrypted_incomplete_file_metadata_falls_back_to_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Encrypted sidecars need encrypted file metadata, not just size and mimetype."""

    async def incomplete_encrypted_file_metadata(
        _client: nio.AsyncClient,
        _room_id: str,
        _full_content: dict[str, object],
        *,
        room_encrypted: bool,
        durable: bool,
    ) -> tuple[str, dict[str, object]]:
        assert room_encrypted is True
        assert durable is False
        return "mxc://server/incomplete-encrypted-metadata", {
            "size": 123,
            "mimetype": "application/json",
        }

    client = _UploadClient(nio.UploadResponse("mxc://server/unused"))
    monkeypatch.setattr(
        "mindroom.matrix.large_messages.upload_json_sidecar",
        incomplete_encrypted_file_metadata,
    )
    content = _large_text_content("encrypted missing metadata ")

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=True)

    _assert_text_sidecar_fallback(result, "encrypted missing metadata ")


@pytest.mark.asyncio
async def test_prepare_large_message_encrypted_valid_sidecar_keeps_file_preview(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Encrypted sidecars with complete file metadata should keep the m.file preview."""
    mxc_uri = "mxc://server/encrypted-sidecar"
    file_info = {
        "url": mxc_uri,
        "key": {"kty": "oct", "k": "secret"},
        "iv": "iv-value",
        "hashes": {"sha256": "sha256-value"},
        "v": "v2",
        "size": 123,
        "mimetype": "application/json",
    }

    async def encrypted_file_metadata(
        _client: nio.AsyncClient,
        _room_id: str,
        _full_content: dict[str, object],
        *,
        room_encrypted: bool,
        durable: bool,
    ) -> tuple[str, dict[str, object]]:
        assert room_encrypted is True
        assert durable is False
        return mxc_uri, file_info

    client = _UploadClient(nio.UploadResponse("mxc://server/unused"))
    monkeypatch.setattr("mindroom.matrix.large_messages.upload_json_sidecar", encrypted_file_metadata)
    content = _large_text_content("encrypted sidecar ")

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=True)

    assert result["msgtype"] == "m.file"
    assert result["file"] == file_info
    assert "url" not in result
    assert result["io.mindroom.long_text"]["version"] == 2


@pytest.mark.asyncio
async def test_prepare_streaming_edit_encrypted_incomplete_file_metadata_omits_sidecar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming edit previews should not advertise unusable encrypted sidecars."""

    async def incomplete_encrypted_file_metadata(
        _client: nio.AsyncClient,
        _room_id: str,
        _full_content: dict[str, object],
        *,
        room_encrypted: bool,
        durable: bool,
    ) -> tuple[str, dict[str, object]]:
        assert room_encrypted is True
        assert durable is False
        return "mxc://server/incomplete-streaming-sidecar", {
            "size": 123,
            "mimetype": "application/json",
        }

    client = _UploadClient(nio.UploadResponse("mxc://server/unused"))
    monkeypatch.setattr(
        "mindroom.matrix.large_messages.upload_json_sidecar",
        incomplete_encrypted_file_metadata,
    )
    text = "streaming encrypted fallback " + ("z" * 60000)
    edit_content = {
        "body": "* " + text,
        "m.new_content": {
            "body": text,
            "msgtype": "m.text",
            STREAM_STATUS_KEY: STREAM_STATUS_STREAMING,
        },
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$abc"},
        "msgtype": "m.text",
    }

    result = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=True)

    inner = result["m.new_content"]
    assert inner["msgtype"] == "m.text"
    assert "file" not in inner
    assert "url" not in inner
    assert "io.mindroom.long_text" not in inner
    assert "[Streaming preview truncated]" in inner["body"]
    assert calculate_event_size(result) <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_prepare_edit_message_upload_failure_falls_back_to_text() -> None:
    """The whole replacement can survive even when only a short outer fallback fits."""
    client = _UploadClient(RuntimeError("upload failed"))
    text = "edit fallback " + ("y" * 50000)
    relates_to = {"rel_type": "m.replace", "event_id": "$abc"}
    edit_content = {
        "body": "* " + text,
        "m.new_content": {"body": text, "msgtype": "m.text"},
        "m.relates_to": relates_to,
        "msgtype": "m.text",
    }

    result = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)

    assert result["msgtype"] == "m.text"
    assert result["m.relates_to"] == relates_to
    assert isinstance(result["body"], str)
    assert result["body"].startswith("* edit fallback ")
    inner = result["m.new_content"]
    assert inner["msgtype"] == "m.text"
    assert inner["m.relates_to"] == relates_to
    assert inner["body"] == text
    assert _SIDECAR_UPLOAD_FALLBACK_TEXT in result["body"]
    assert "m.file" not in inner.values()
    assert "filename" not in inner
    assert "info" not in inner
    assert "url" not in inner
    assert "file" not in inner
    assert "io.mindroom.long_text" not in inner
    assert calculate_event_size(result) <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_prepare_nonterminal_streaming_edit_double_fallback_preserves_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The last-resort inline edit must keep nonterminal notice semantics."""

    def fail_rich_preview(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(
        "mindroom.matrix.large_messages._build_nonterminal_streaming_edit_preview",
        fail_rich_preview,
    )
    client = _UploadClient(RuntimeError("upload failed"))
    text = "streaming fallback " + ("y" * 50000)
    relates_to = {"rel_type": "m.replace", "event_id": "$abc"}
    edit_content = {
        "body": "* " + text,
        "m.new_content": {
            "body": text,
            "msgtype": "m.notice",
            STREAM_STATUS_KEY: STREAM_STATUS_STREAMING,
        },
        "m.relates_to": relates_to,
        "msgtype": "m.notice",
        STREAM_STATUS_KEY: STREAM_STATUS_STREAMING,
    }

    result = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)

    assert result["msgtype"] == "m.notice"
    assert result[STREAM_STATUS_KEY] == STREAM_STATUS_STREAMING
    assert result["m.relates_to"] == relates_to
    inner = result["m.new_content"]
    assert inner["msgtype"] == "m.notice"
    assert inner[STREAM_STATUS_KEY] == STREAM_STATUS_STREAMING
    assert inner["body"] == text
    assert _SIDECAR_UPLOAD_FALLBACK_TEXT in result["body"]
    assert calculate_event_size(result) <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_prepare_large_message_valid_sidecar_keeps_file_preview() -> None:
    """Successful JSON sidecar uploads should keep the existing m.file preview behavior."""
    client = _UploadClient(nio.UploadResponse("mxc://server/sidecar"))
    content = _large_text_content("successful sidecar ")

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    assert result["msgtype"] == "m.file"
    assert result["url"] == "mxc://server/sidecar"
    assert result["info"]["mimetype"] == "application/json"
    assert result["io.mindroom.long_text"]["version"] == 2
    assert client.uploaded_data is not None
    assert json.loads(client.uploaded_data.decode("utf-8")) == content


@pytest.mark.asyncio
@pytest.mark.parametrize(("msgtype", "preview_msgtype"), [("m.notice", "m.notice"), ("m.text", "m.file")])
async def test_a_notices_sidecar_preview_stays_a_quiet_notice(msgtype: str, preview_msgtype: str) -> None:
    """A notice's preview keeps ``m.notice``, its pointer and its mentions metadata; other messages stay ``m.file``."""
    client = _UploadClient(nio.UploadResponse("mxc://server/sidecar"))
    content = {"body": "n" * 100000, "msgtype": msgtype, "m.mentions": {}, SKIP_MENTIONS_KEY: True}

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    assert result["msgtype"] == preview_msgtype
    assert result["url"] == "mxc://server/sidecar"
    assert result["io.mindroom.long_text"]["is_complete_content"] is True
    assert result["m.mentions"] == {}
    assert result[SKIP_MENTIONS_KEY] is True
    assert client.uploaded_data is not None
    assert json.loads(client.uploaded_data.decode("utf-8")) == content


@pytest.mark.asyncio
async def test_a_long_marked_message_keeps_its_marker_on_the_preview() -> None:
    """The agent-authored marker survives the sidecar rewrite, so the preview still takes no authority."""
    client = _UploadClient(nio.UploadResponse("mxc://server/file789"))
    content = {"body": "z" * 70000, "msgtype": "m.text", AGENT_AUTHORED_KEY: True}

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    assert "io.mindroom.long_text" in result
    assert result[AGENT_AUTHORED_KEY] is True


@pytest.mark.asyncio
async def test_a_long_marked_edit_keeps_its_marker_on_both_layers() -> None:
    """An edit's marker stays at the top level and inside its replacement content."""
    client = _UploadClient(nio.UploadResponse("mxc://server/file790"))
    text = "z" * 30000
    edit_content = {
        "body": "* " + text,
        "m.new_content": {"body": text, "msgtype": "m.text", AGENT_AUTHORED_KEY: True},
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$abc"},
        "msgtype": "m.text",
        AGENT_AUTHORED_KEY: True,
    }

    result = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)

    assert "io.mindroom.long_text" in result["m.new_content"]
    assert result[AGENT_AUTHORED_KEY] is True
    assert result["m.new_content"][AGENT_AUTHORED_KEY] is True


@pytest.mark.asyncio
async def test_a_long_voice_echo_keeps_its_echo_link_on_send_and_edit() -> None:
    """Clients fold a long transcript into its voice message only if the sidecar preview keeps the echo link."""
    echo_keys = {VISIBLE_ROUTER_VOICE_ECHO_KEY: True, VOICE_SOURCE_EVENT_ID_KEY: "$voice:server"}
    text = "🎤 placeholder transcript " * 3000
    client = _UploadClient(nio.UploadResponse("mxc://server/long-echo"))

    sent = await prepare_large_message(
        client,
        "!room:server",
        {"body": text, "msgtype": "m.text", **echo_keys},
        room_encrypted=False,
    )
    edited = await prepare_large_message(
        client,
        "!room:server",
        {
            "body": f"* {text}",
            "m.new_content": {"body": text, "msgtype": "m.text", **echo_keys},
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$placeholder:server"},
            "msgtype": "m.text",
            **echo_keys,
        },
        room_encrypted=False,
    )

    assert "io.mindroom.long_text" in sent
    assert {key: sent[key] for key in echo_keys} == echo_keys
    assert "io.mindroom.long_text" in edited["m.new_content"]
    assert {key: edited["m.new_content"][key] for key in echo_keys} == echo_keys


@pytest.mark.asyncio
async def test_prepare_edit_message() -> None:
    """Oversized edits use a lower threshold without mirroring the workflow card."""
    client = _UploadClient(nio.UploadResponse("mxc://server/file456"))

    # Message that's under normal limit but over edit limit
    text = "y" * 30000  # 30KB
    workflow_card = {"run": "workflow-1"}
    edit_content = {
        "body": "* " + text,
        "m.new_content": {"body": text, "msgtype": "m.text", WORKFLOW_RUN_CONTENT_KEY: workflow_card},
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$abc"},
        "msgtype": "m.text",
    }

    result = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)

    # Should be processed due to edit limit
    # For edits, the structure is different - check for m.new_content
    assert "m.new_content" in result
    assert result["m.new_content"]["msgtype"] == "m.file"
    assert "io.mindroom.long_text" in result["m.new_content"]

    # Body should have preview
    assert len(result["body"]) < len("* " + text)
    # The rewrap rebuilds the fallback from the truncated preview rather than
    # carrying the original body forward. Length alone would pass on a fallback
    # truncated to the wrong text; only the preview it marks is right, and a
    # fallback still holding the full 30 KB would push the event over the limit
    # the truncation exists to stay under.
    assert result["body"] == f"* {result['m.new_content']['body']}"
    assert "[Message continues in attached file]" in result["m.new_content"]["body"]
    assert result["m.new_content"]["io.mindroom.long_text"]["version"] == 2
    assert client.uploaded_data is not None
    assert json.loads(client.uploaded_data.decode("utf-8")) == edit_content
    assert result["m.new_content"][WORKFLOW_RUN_CONTENT_KEY] == workflow_card
    assert WORKFLOW_RUN_CONTENT_KEY not in result


@pytest.mark.asyncio
async def test_prepare_text_edit_with_file_sidecar_keeps_parseable_fallback() -> None:
    """Sidecar conversion must leave the edit fallback parseable by nio."""
    client = _UploadClient(nio.UploadResponse("mxc://server/edit-sidecar"))
    text = "sidecar-backed edit " * 2000
    edit_content = {
        "body": f"* {text}",
        "m.new_content": {"body": text, "msgtype": "m.text"},
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
        "msgtype": "m.text",
    }

    prepared = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)
    parsed = nio.Event.parse_event(
        {
            "content": prepared,
            "event_id": "$replacement",
            "sender": "@agent:server",
            "origin_server_ts": 123,
            "type": "m.room.message",
        },
    )

    assert prepared["m.new_content"]["msgtype"] == "m.file"
    assert isinstance(parsed, nio.Event)


@pytest.mark.asyncio
async def test_prepare_terminal_edit_updates_sidecar_size_after_inner_preview_shrinks() -> None:
    """Fitting the replacement body must keep its sidecar metadata truthful."""
    client = _UploadClient(nio.UploadResponse("mxc://server/fitted-final-edit"))
    text = "final answer " + ("x" * 50_000)
    metadata = "m" * 20_000
    edit_content = {
        "body": f"* {text}",
        "m.new_content": {
            "body": text,
            "msgtype": "m.text",
            "io.mindroom.required_metadata": metadata,
        },
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$target"},
        "msgtype": "m.text",
        "io.mindroom.required_metadata": metadata,
    }

    result = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)

    inner = result["m.new_content"]
    assert len(inner["body"]) < 22_000
    assert inner["io.mindroom.long_text"]["preview_size"] == len(inner["body"])
    assert inner["io.mindroom.required_metadata"] == metadata
    assert calculate_event_size(result) <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_prepare_terminal_edit_uses_empty_previews_at_the_metadata_boundary() -> None:
    """Mandatory metadata may consume the final bytes without making the edit impossible."""
    client = _UploadClient(nio.UploadResponse("mxc://server/boundary-final-edit"))
    text = "x" * 61_400
    metadata = "m" * 30_706
    edit_content = {
        "body": f"* {text}",
        "m.new_content": {
            "body": text,
            "msgtype": "m.text",
            "io.mindroom.required_metadata": metadata,
        },
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$target"},
        "msgtype": "m.text",
        "io.mindroom.required_metadata": metadata,
    }

    result = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)

    assert result["body"] == ""
    assert result["m.new_content"]["body"] == ""
    assert result["m.new_content"]["io.mindroom.required_metadata"] == metadata
    assert calculate_event_size(result) == _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_prepare_terminal_edit_fits_after_megolm_encryption() -> None:
    """Encrypted delivery must fit after nio replaces plaintext with ciphertext."""
    client = _UploadClient(nio.UploadResponse("mxc://server/encrypted-boundary-final-edit"))
    text = "x" * 61_400
    metadata = "m" * 20_000
    edit_content = {
        "body": f"* {text}",
        "m.new_content": {
            "body": text,
            "msgtype": "m.text",
            "io.mindroom.required_metadata": metadata,
        },
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$target"},
        "msgtype": "m.text",
        "io.mindroom.required_metadata": metadata,
    }

    result = await prepare_large_message(
        client,
        "!room:server",
        edit_content,
        room_encrypted=True,
    )

    assert _actual_encrypted_event_size(result, room_id="!room:server") <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_prepare_terminal_edit_keeps_the_largest_outer_preview_that_fits() -> None:
    """A small overflow must trim only the bytes the finished envelope cannot carry."""
    client = _UploadClient(nio.UploadResponse("mxc://server/maximal-preview"))
    text = "x" * 20_500
    metadata = "m" * 10_500
    edit_content = {
        "body": f"* {text}",
        "m.new_content": {
            "body": text,
            "msgtype": "m.text",
            "io.mindroom.test_metadata": metadata,
        },
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$target"},
        "msgtype": "m.text",
        "io.mindroom.test_metadata": metadata,
    }

    result = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)

    assert result["m.new_content"]["body"] == text
    assert calculate_event_size(result) <= _MATRIX_EVENT_HARD_LIMIT
    outer_preview = result["body"][2:]
    assert outer_preview.endswith("[Message continues in attached file]")
    visible_prefix_length = len(outer_preview) - len("\n\n[Message continues in attached file]")
    one_more_byte = dict(result)
    one_more_byte["body"] = f"* {text[: visible_prefix_length + 1]}\n\n[Message continues in attached file]"
    assert calculate_event_size(one_more_byte) > _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_tool_trace_stays_inline_when_only_a_duplicate_would_exceed_edit_limit() -> None:
    """Typical longer previews fit in a single Matrix edit when only the replacement carries them."""
    client = make_matrix_client_mock()
    client.room_send.return_value = nio.RoomSendResponse("$edit", "!room:server")
    text = "Done."
    trace = {
        "version": 2,
        "events": [
            {"type": "tool_call_completed", "tool_name": "read", "result_preview": "r" * 2000} for _ in range(8)
        ],
    }
    delivered = await edit_message_result(
        client,
        "!room:server",
        "$target",
        {"msgtype": "m.text", "body": text},
        text,
        provenance=SYSTEM_OUTPUT,
        extra_content={_TOOL_TRACE_KEY: trace},
    )

    assert delivered is not None
    client.room_send.assert_awaited_once()
    client.upload.assert_not_awaited()
    content = client.room_send.await_args.kwargs["content"]
    assert content["m.new_content"][_TOOL_TRACE_KEY] == trace
    duplicated = {**content, _TOOL_TRACE_KEY: trace}
    assert calculate_event_size(content) <= EDIT_MESSAGE_SIZE_LIMIT < calculate_event_size(duplicated)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_edit", [False, True])
@pytest.mark.parametrize("upload_succeeds", [True, False])
async def test_trace_heavy_message_keeps_its_original_html(is_edit: bool, upload_succeeds: bool) -> None:
    """When only the tool trace is too large, the text and original HTML still fit with or without a sidecar."""
    client = _UploadClient(
        nio.UploadResponse("mxc://server/trace-heavy-reply") if upload_succeeds else _bare_upload_error(507),
    )
    markers = "\n\n".join(f"🔧 `matrix_read_room_recent` [{index}]" for index in range(1, 82))
    text = f"{markers}\n\nAsked @mindroom_code:localhost. All **healthy**:\n\n| Service | Status |\n|---|---|\n| `auth_gateway` | ok |"
    pill = '<a href="https://matrix.to/#/@mindroom_code:localhost">@mindroom_code:localhost</a>'
    formatted_body = markdown_to_html(text).replace("@mindroom_code:localhost", pill)
    tool_trace = {
        "version": 2,
        "events": [
            {"type": "tool_call_completed", "tool_name": "matrix_read_room_recent", "result_preview": "r" * 700}
            for _ in range(81)
        ],
    }
    message = {
        "body": text,
        "format": "org.matrix.custom.html",
        "formatted_body": formatted_body,
        "msgtype": "m.text",
        _TOOL_TRACE_KEY: tool_trace,
    }
    content = (
        {
            **message,
            "body": f"* {text}",
            "m.new_content": message,
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$target"},
        }
        if is_edit
        else message
    )

    with patch("mindroom.matrix.large_messages.markdown_to_html") as render:
        result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    render.assert_not_called()
    inner = result["m.new_content"] if is_edit else result
    assert inner["msgtype"] == ("m.file" if upload_succeeds else "m.text")
    assert ("io.mindroom.long_text" in inner) is upload_succeeds
    assert inner["body"] == text
    assert inner["format"] == "org.matrix.custom.html"
    # The reply's own HTML, pill included, not a re-render of its body.
    assert inner["formatted_body"] == formatted_body
    assert pill in inner["formatted_body"]
    assert "<table>" in inner["formatted_body"]
    assert _TOOL_TRACE_KEY not in inner
    assert calculate_event_size(result) <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
@pytest.mark.parametrize("is_edit", [False, True])
@pytest.mark.parametrize("room_encrypted", [False, True])
@pytest.mark.parametrize("upload_succeeds", [True, False])
async def test_prepare_large_message_preview_html_follows_the_truncated_text(
    room_encrypted: bool,
    is_edit: bool,
    upload_succeeds: bool,
) -> None:
    """A truncated preview renders exactly the text it shows and still fits the event limit."""
    client = _UploadClient(
        nio.UploadResponse("mxc://server/truncated-rich-preview") if upload_succeeds else _bare_upload_error(413),
    )
    text = "Some **bold** words and a `code` span.\n\n" * 3000
    message = {
        "body": text,
        "format": "org.matrix.custom.html",
        "formatted_body": markdown_to_html(text),
        "msgtype": "m.text",
    }
    content = (
        {
            **message,
            "body": f"* {text}",
            "m.new_content": message,
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$target"},
        }
        if is_edit
        else message
    )

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=room_encrypted)

    preview = result["m.new_content"] if is_edit else result
    indicator = "[Message continues in attached file]" if upload_succeeds else _SIDECAR_UPLOAD_FALLBACK_TEXT
    assert preview["body"].endswith(indicator)
    assert preview["format"] == "org.matrix.custom.html"
    assert preview["formatted_body"] == markdown_to_html(preview["body"])

    def size(event: dict[str, object]) -> int:
        if room_encrypted:
            return _actual_encrypted_event_size(event, room_id="!room:server")
        return calculate_event_size(event)

    assert size(result) <= _MATRIX_EVENT_HARD_LIMIT
    # A preview one quarter longer would not fit, even if its outer fallback were empty.
    longer_body = _create_preview(text, int(len(preview["body"].encode("utf-8")) * 1.25))
    longer = {**preview, "body": longer_body, "formatted_body": markdown_to_html(longer_body)}
    assert size({**result, "body": "", "m.new_content": longer} if is_edit else longer) > _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_encrypted_rich_edit_fallback_keeps_all_text_that_fits_on_wire() -> None:
    """Refusing a sidecar must not truncate an edit that only exceeded the soft edit limit."""
    room_id = "!room:server"
    client = _UploadClient(_bare_upload_error(507))
    text = "| Sample | Result |\n|---|---|\n| A | **ok** |\n\n" + "x" * 14_900
    html = markdown_to_html(text)
    message = {"body": text, "msgtype": "m.text", "format": "org.matrix.custom.html", "formatted_body": html}
    edit = {
        "msgtype": "m.text",
        "body": f"* {text}",
        "m.new_content": message,
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$target"},
    }
    assert calculate_event_size(edit) > EDIT_MESSAGE_SIZE_LIMIT
    assert _actual_encrypted_event_size(edit, room_id=room_id) <= _MATRIX_EVENT_HARD_LIMIT

    with patch("mindroom.matrix.large_messages.markdown_to_html") as render:
        result = await prepare_large_message(
            client,
            room_id,
            edit,
            room_encrypted=True,
            prepare_for_encrypted_delivery=True,
        )

    render.assert_not_called()
    assert result["body"] == edit["body"]
    assert result["m.new_content"]["body"] == text
    assert result["m.new_content"]["format"] == "org.matrix.custom.html"
    assert result["m.new_content"]["formatted_body"] == html
    assert "io.mindroom.long_text" not in result["m.new_content"]
    assert _actual_encrypted_event_size(result, room_id=room_id) <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("table_rows", "has_html"),
    [
        pytest.param(220, True, id="table-edit"),
        pytest.param(350, True, id="table-edit-above-preview-cap"),
        pytest.param(350, False, id="unformatted-edit-above-preview-cap"),
        pytest.param(None, True, id="report"),
    ],
)
async def test_refused_sidecar_keeps_complete_plain_text_when_it_fits(table_rows: int | None, has_html: bool) -> None:
    """Without a sidecar, the whole answer beats truncated HTML or the soft preview cap."""
    room_id = "!room:server"
    if table_rows is not None:
        header = "| A | B | C | D | E | F |\n|---|---|---|---|---|---|\n"
        final_row = "| **last** | **row** | `test` | **check** | **next** | **end** |\n"
        body = header + "| **one** | **two** | `test` | **check** | **next** | **end** |\n" * table_rows + final_row
    else:
        body = "Sample **check**: `test` is **ready**.\n\n" * 650
    is_edit = table_rows is not None
    plain = {"msgtype": "m.text", "body": body}
    rich = {**plain, "format": "org.matrix.custom.html", "formatted_body": markdown_to_html(body)}
    if is_edit:
        wrapper = {
            "body": f"* {body}",
            "msgtype": "m.text",
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$target"},
        }
        plain = {**wrapper, "m.new_content": plain}
        rich = {**wrapper, "m.new_content": rich}
    rich_minimum = {**rich, "body": ""} if is_edit else rich
    assert _actual_encrypted_event_size(rich_minimum, room_id=room_id) > _MATRIX_EVENT_HARD_LIMIT
    assert _actual_encrypted_event_size(plain, room_id=room_id) < _MATRIX_EVENT_HARD_LIMIT

    content = rich if has_html else plain
    result = await prepare_large_message(_UploadClient(_bare_upload_error(507)), room_id, content, room_encrypted=True)

    assert result["body"] == plain["body"]
    inner = result["m.new_content"] if is_edit else result
    assert inner["body"] == body
    assert "format" not in inner
    assert "formatted_body" not in inner
    assert _actual_encrypted_event_size(result, room_id=room_id) <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_encrypted_fallback_drops_html_if_only_the_plain_envelope_fits() -> None:
    """Metadata can fit with HTML before encryption, but leave no room for HTML on the wire."""
    client = _UploadClient(_bare_upload_error(507))
    room_id = "!room:server"
    key = "io.mindroom.required_metadata"
    plain = {"msgtype": "m.text", "body": ""}

    def encrypted_size(content: dict[str, object]) -> int:
        return _calculate_delivery_event_size(content, room_id=room_id, room_encrypted=True, device_id=client.device_id)

    metadata_limit = _largest_fitting_limit(
        _MATRIX_EVENT_HARD_LIMIT,
        lambda length: encrypted_size({**plain, key: "m" * length}) <= _MATRIX_EVENT_HARD_LIMIT,
    )
    metadata = "m" * metadata_limit
    plain[key] = metadata
    rich = {**plain, "format": "org.matrix.custom.html", "formatted_body": ""}
    assert calculate_event_size(rich) <= _NORMAL_MESSAGE_LIMIT
    assert encrypted_size(plain) <= _MATRIX_EVENT_HARD_LIMIT < encrypted_size(rich)

    content = {**rich, "body": "**sample**", "formatted_body": "<p><strong>sample</strong></p>"}
    result = await prepare_large_message(client, room_id, content, room_encrypted=True)

    assert result[key] == metadata
    assert result["msgtype"] == "m.text"
    assert "format" not in result
    assert "formatted_body" not in result
    assert _actual_encrypted_event_size(result, room_id=room_id) <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_prepare_terminal_edit_rejects_irreducible_metadata_before_repeated_fitting() -> None:
    """An impossible envelope is detected from its empty-preview form."""
    client = _UploadClient(nio.UploadResponse("mxc://server/impossible-metadata"))
    text = "x" * 30_000
    edit_content = {
        "body": f"* {text}",
        "m.new_content": {
            "body": text,
            "msgtype": "m.text",
            "io.mindroom.required_metadata": "m" * 70_000,
        },
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$target"},
        "msgtype": "m.text",
    }

    with (
        patch(
            "mindroom.matrix.large_messages.calculate_event_size",
            wraps=calculate_event_size,
        ) as calculate_size,
        pytest.raises(ValueError, match="cannot fit within the Matrix event limit"),
    ):
        await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)

    assert calculate_size.call_count <= 3


@pytest.mark.asyncio
async def test_sidecar_locator_overflow_falls_back_without_repreparing() -> None:
    """An unexpectedly large MXC URI must not turn preparation into a retry loop."""
    huge_mxc_uri = f"mxc://server/{'x' * 70_000}"
    encrypted_file = {
        "url": huge_mxc_uri,
        "key": {"kty": "oct", "k": "key"},
        "iv": "iv",
        "hashes": {"sha256": "hash"},
        "v": "v2",
        "mimetype": "application/json",
        "size": 70_000,
    }
    upload_count = 0

    async def upload_sidecar(*_args: object, **_kwargs: object) -> tuple[str, dict[str, object]]:
        nonlocal upload_count
        upload_count += 1
        return huge_mxc_uri, encrypted_file

    content = {"msgtype": "m.text", "body": "x" * 70_000}
    with patch("mindroom.matrix.large_messages.upload_json_sidecar", new=upload_sidecar):
        result = await prepare_large_message(
            _UploadClient(nio.UploadResponse("mxc://server/unused")),
            "!room:server",
            content,
            room_encrypted=False,
        )

    assert upload_count == 1
    assert result["msgtype"] == "m.text"
    assert _SIDECAR_UPLOAD_FALLBACK_TEXT in result["body"]
    for sidecar_key in ("url", "file", "filename", "info", "io.mindroom.long_text"):
        assert sidecar_key not in result
    assert (
        _calculate_delivery_event_size(
            result,
            room_id="!room:server",
            room_encrypted=False,
            device_id=None,
        )
        <= _MATRIX_EVENT_HARD_LIMIT
    )


@pytest.mark.asyncio
async def test_prepare_oversized_file_edit_remains_parseable() -> None:
    """A sidecar-backed file edit must carry a valid outer fallback event."""
    client = _UploadClient(nio.UploadResponse("mxc://server/replacement-sidecar"))
    text = "updated file preview " * 3000
    edit_content = {
        "body": f"* {text}",
        "filename": "previous-message-content.json",
        "info": {"mimetype": "application/json", "size": 123},
        "m.new_content": {
            "body": text,
            "filename": "previous-message-content.json",
            "info": {"mimetype": "application/json", "size": 123},
            "msgtype": "m.file",
            "url": "mxc://server/previous-sidecar",
        },
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
        "msgtype": "m.file",
        "url": "mxc://server/previous-sidecar",
    }

    prepared = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)
    parsed = nio.Event.parse_event(
        {
            "content": prepared,
            "event_id": "$replacement",
            "sender": "@agent:server",
            "origin_server_ts": 123,
            "type": "m.room.message",
        },
    )

    assert isinstance(parsed, nio.RoomMessageFile)
    assert prepared["url"] == prepared["m.new_content"]["url"]
    assert prepared["filename"] == prepared["m.new_content"]["filename"]
    assert prepared["info"] == prepared["m.new_content"]["info"]
    assert calculate_event_size(prepared) <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_prepare_oversized_encrypted_file_edit_remains_parseable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Encrypted sidecar edits must carry their file descriptor on the fallback."""
    encrypted_file = {
        "url": "mxc://server/replacement-sidecar",
        "key": {
            "alg": "A256CTR",
            "ext": True,
            "key_ops": ["encrypt", "decrypt"],
            "kty": "oct",
            "k": "synthetic-key",
        },
        "iv": "synthetic-iv",
        "hashes": {"sha256": "synthetic-hash"},
        "v": "v2",
        "mimetype": "application/json",
        "size": 123,
    }

    async def upload_sidecar(*_args: object, **_kwargs: object) -> tuple[str, dict[str, object]]:
        return "mxc://server/replacement-sidecar", encrypted_file

    monkeypatch.setattr("mindroom.matrix.large_messages.upload_json_sidecar", upload_sidecar)
    text = "updated encrypted file preview " * 3000
    edit_content = {
        "body": f"* {text}",
        "file": {**encrypted_file, "url": "mxc://server/previous-sidecar"},
        "filename": "previous-message-content.json",
        "info": {"mimetype": "application/json", "size": 123},
        "m.new_content": {
            "body": text,
            "file": {**encrypted_file, "url": "mxc://server/previous-sidecar"},
            "filename": "previous-message-content.json",
            "info": {"mimetype": "application/json", "size": 123},
            "msgtype": "m.file",
        },
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
        "msgtype": "m.file",
    }

    prepared = await prepare_large_message(
        _UploadClient(nio.UploadResponse("mxc://server/unused")),
        "!room:server",
        edit_content,
        room_encrypted=True,
    )
    parsed = parse_matrix_media_event_source(
        {
            "content": prepared,
            "event_id": "$replacement",
            "sender": "@agent:server",
            "origin_server_ts": 123,
            "type": "m.room.message",
        },
    )

    assert isinstance(parsed, nio.RoomEncryptedFile)
    assert prepared["file"] == prepared["m.new_content"]["file"]
    assert prepared["filename"] == prepared["m.new_content"]["filename"]
    assert prepared["info"] == prepared["m.new_content"]["info"]
    assert calculate_event_size(prepared) <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.parametrize("room_encrypted", [False, True])
@pytest.mark.asyncio
async def test_prepare_oversized_file_edit_upload_failure_uses_parseable_text_fallback(
    room_encrypted: bool,
) -> None:
    """A failed replacement sidecar upload must not leave an invalid file wrapper."""
    client = _UploadClient(RuntimeError("upload failed"))
    text = "updated file fallback " * 3000
    edit_content = {
        "body": f"* {text}",
        "filename": "previous-message-content.json",
        "info": {"mimetype": "application/json", "size": 123},
        "m.new_content": {
            "body": text,
            "filename": "previous-message-content.json",
            "info": {"mimetype": "application/json", "size": 123},
            "msgtype": "m.file",
            "url": "mxc://server/previous-sidecar",
        },
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$original"},
        "msgtype": "m.file",
        "url": "mxc://server/previous-sidecar",
    }

    prepared = await prepare_large_message(
        client,
        "!room:server",
        edit_content,
        room_encrypted=room_encrypted,
    )

    for event_id, fallback in (("$replacement", prepared), ("$new-content", prepared["m.new_content"])):
        parsed = nio.Event.parse_event(
            {
                "content": fallback,
                "event_id": event_id,
                "sender": "@agent:server",
                "origin_server_ts": 123,
                "type": "m.room.message",
            },
        )
        assert isinstance(parsed, nio.RoomMessageText)
        assert fallback["msgtype"] == "m.text"
        for media_key in ("url", "file", "filename", "info"):
            assert media_key not in fallback

    assert calculate_event_size(prepared) <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_prepare_nonterminal_streaming_edit_uses_rich_inline_preview() -> None:
    """Oversized in-progress stream edits keep an HTML preview and fresh sidecar."""
    client = _UploadClient(nio.UploadResponse("mxc://server/streaming-preview"))
    text = ("streaming **markdown**\n\n🔧 `save_file` [1]\n" * 1000) + "tail"
    formatted_body = "<p>streaming <strong>markdown</strong></p><p>🔧 <code>save_file</code> [1]</p>" * 1000
    tool_trace = {"version": 2, "events": [{"type": "tool_call_started", "tool_name": "save_file"}]}
    edit_content = {
        "body": f"* {text}",
        "format": "org.matrix.custom.html",
        "formatted_body": formatted_body,
        "m.new_content": {
            "body": text,
            "format": "org.matrix.custom.html",
            "formatted_body": formatted_body,
            "msgtype": "m.text",
            STREAM_STATUS_KEY: STREAM_STATUS_STREAMING,
            _TOOL_TRACE_KEY: tool_trace,
        },
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$abc"},
        "msgtype": "m.text",
    }

    result = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)

    assert result["m.new_content"]["msgtype"] == "m.text"
    assert result["m.new_content"][STREAM_STATUS_KEY] == STREAM_STATUS_STREAMING
    assert result[STREAM_STATUS_KEY] == STREAM_STATUS_STREAMING
    assert result["m.new_content"]["format"] == "org.matrix.custom.html"
    assert "<strong>markdown</strong>" in result["m.new_content"]["formatted_body"]
    assert "Streaming preview truncated" in result["m.new_content"]["formatted_body"]
    assert _TOOL_TRACE_KEY not in result["m.new_content"]
    assert result["m.new_content"]["io.mindroom.long_text"]["version"] == 2
    assert result["m.new_content"]["io.mindroom.long_text"]["encoding"] == "matrix_event_content_json"
    assert result["m.new_content"]["url"] == "mxc://server/streaming-preview"
    assert "file" not in result["m.new_content"]
    assert len(result["m.new_content"]["body"]) < len(text)
    assert "[Streaming preview truncated]" in result["m.new_content"]["body"]
    assert "[Message continues in attached file]" not in result["m.new_content"]["body"]
    # The fallback layer is rebuilt from the same truncated preview. It is what
    # a client that ignores m.replace renders, and it is counted in the size
    # this whole path exists to keep under the hard limit -- so an untruncated
    # one is both the wrong text on screen and an event the server refuses.
    assert result["body"] == f"* {result['m.new_content']['body']}"
    assert result["formatted_body"] == result["m.new_content"]["formatted_body"]
    assert client.uploaded_data is not None
    uploaded_payload = json.loads(client.uploaded_data.decode("utf-8"))
    assert uploaded_payload == edit_content
    assert uploaded_payload["m.new_content"][_TOOL_TRACE_KEY] == tool_trace
    assert calculate_event_size(result) <= 64000


@pytest.mark.asyncio
async def test_prepare_nonterminal_streaming_edit_keeps_preview_large_with_huge_sidecar_tool_trace() -> None:
    """Huge tool traces should go to the sidecar instead of shrinking visible preview."""
    client = _UploadClient(nio.UploadResponse("mxc://server/huge-trace"))
    text = ("streaming **markdown**\n" * 2000) + "tail"
    huge_tool_trace = {
        "version": 2,
        "events": [
            {
                "type": "tool_call_completed",
                "tool_name": "save_file",
                "result_preview": "x" * 90000,
            },
        ],
    }
    edit_content = {
        "body": f"* {text}",
        "format": "org.matrix.custom.html",
        "formatted_body": "<p>streaming <strong>markdown</strong></p>" * 2000,
        "m.new_content": {
            "body": text,
            "format": "org.matrix.custom.html",
            "formatted_body": "<p>streaming <strong>markdown</strong></p>" * 2000,
            "msgtype": "m.text",
            STREAM_STATUS_KEY: STREAM_STATUS_STREAMING,
            _TOOL_TRACE_KEY: huge_tool_trace,
        },
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$abc"},
        "msgtype": "m.text",
    }

    result = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)

    assert result["m.new_content"]["msgtype"] == "m.text"
    assert result["m.new_content"]["format"] == "org.matrix.custom.html"
    assert "<strong>markdown</strong>" in result["m.new_content"]["formatted_body"]
    assert "Streaming preview truncated" in result["m.new_content"]["formatted_body"]
    assert len(result["m.new_content"]["body"]) > 5000
    assert _TOOL_TRACE_KEY not in result["m.new_content"]
    assert result["m.new_content"]["io.mindroom.long_text"]["version"] == 2
    assert result["m.new_content"]["url"] == "mxc://server/huge-trace"
    assert client.uploaded_data is not None
    uploaded_payload = json.loads(client.uploaded_data.decode("utf-8"))
    assert uploaded_payload["m.new_content"][_TOOL_TRACE_KEY] == huge_tool_trace
    assert calculate_event_size(result) <= 64000


@pytest.mark.asyncio
async def test_prepare_large_message_moves_tool_trace_to_json_sidecar_regular() -> None:
    """Large-message conversion keeps tool trace in uploaded sidecar, not preview."""
    client = _UploadClient(nio.UploadResponse("mxc://server/file789"))
    content = {
        "body": "z" * 100000,
        "msgtype": "m.text",
        _TOOL_TRACE_KEY: {"version": 1, "events": [{"type": "tool_call_started", "tool_name": "save_file"}]},
    }

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)
    assert _TOOL_TRACE_KEY not in result
    assert client.uploaded_data is not None
    uploaded_payload = json.loads(client.uploaded_data.decode("utf-8"))
    assert _TOOL_TRACE_KEY in uploaded_payload


@pytest.mark.asyncio
async def test_prepare_large_message_moves_call_transcript_to_json_sidecar() -> None:
    """A long call's structured transcript stays in the sidecar, so the preview still fits one event."""
    client = _UploadClient(nio.UploadResponse("mxc://server/call"))
    transcript = {"duration_seconds": 3600, "turns": [{"sender": "@alice:server", "text": "w" * 100000}]}
    content = {"body": "w" * 100000, "msgtype": "m.text", CALL_TRANSCRIPT_CONTENT_KEY: transcript}

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)
    assert CALL_TRANSCRIPT_CONTENT_KEY not in result
    assert client.uploaded_data is not None
    assert json.loads(client.uploaded_data.decode("utf-8"))[CALL_TRANSCRIPT_CONTENT_KEY] == transcript


@pytest.mark.asyncio
async def test_prepare_large_message_preserves_ai_run_metadata() -> None:
    """AI run metadata should remain in the preview event for large messages."""
    client = _UploadClient(nio.UploadResponse("mxc://server/file999"))
    ai_run = {"version": 1, "status": "completed", "ended_for": "steer", "usage": {"total_tokens": 1234}}
    content = {
        "body": "m" * 100000,
        "msgtype": "m.text",
        AI_RUN_METADATA_KEY: ai_run,
    }

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)
    assert result[AI_RUN_METADATA_KEY] == ai_run
    assert client.uploaded_data is not None
    uploaded_payload = json.loads(client.uploaded_data.decode("utf-8"))
    assert uploaded_payload[AI_RUN_METADATA_KEY] == ai_run


@pytest.mark.asyncio
async def test_prepare_large_message_preserves_original_sender_metadata() -> None:
    """Original sender metadata should remain on large preview events for self-resume."""
    client = _UploadClient(nio.UploadResponse("mxc://server/file1001"))
    content = {
        "body": "n" * 100000,
        "msgtype": "m.text",
        ORIGINAL_SENDER_KEY: "@user:localhost",
    }

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    assert result[ORIGINAL_SENDER_KEY] == "@user:localhost"
    assert client.uploaded_data is not None
    uploaded_payload = json.loads(client.uploaded_data.decode("utf-8"))
    assert uploaded_payload[ORIGINAL_SENDER_KEY] == "@user:localhost"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source_kind",
    ["scheduled", "hook", "hook_dispatch", "trusted_internal_relay"],
)
async def test_prepare_large_message_trusted_metadata_round_trips_through_sidecar_hydration(
    source_kind: str,
) -> None:
    """Large-message writer and reader should preserve trusted dispatch metadata."""

    class MockClient(_UploadClient):
        user_id = "@mindroom_agent:localhost"
        access_token = TEST_ACCESS_TOKEN

        async def download(self, *, mxc: str) -> nio.DownloadResponse:
            assert mxc == f"mxc://server/{source_kind}-metadata-sidecar"
            assert self.uploaded_data is not None
            response = MagicMock(spec=nio.DownloadResponse)
            response.body = self.uploaded_data
            return response

        async def send(self, _method: str, path: str, *_args: object, **_kwargs: object) -> FakeMediaResponse:
            return await serve_media_download(self.download, path)

    client = MockClient(nio.UploadResponse(f"mxc://server/{source_kind}-metadata-sidecar"))
    content = {
        "body": "trusted metadata " * 10000,
        "msgtype": "m.text",
        SOURCE_KIND_KEY: source_kind,
        "com.mindroom.hook_source": "message_received",
        SKIP_MENTIONS_KEY: True,
        "formatted_body": '<a href="https://matrix.to/#/@mindroom_agent:localhost">agent</a>',
        "m.mentions": {"user_ids": ["@mindroom_agent:localhost"]},
        ATTACHMENT_IDS_KEY: ["att-sidecar"],
        HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 2,
        ORIGINAL_SENDER_KEY: "@user:localhost",
        PER_FIRE_THREAD_ROOT_KEY: True,
        PER_FIRE_THREAD_ROOT_EVENT_ID_KEY: "$fire-root:localhost",
        VOICE_RAW_AUDIO_FALLBACK_KEY: True,
    }

    preview = await prepare_large_message(client, "!room:server", content, room_encrypted=False)
    assert client.uploaded_data is not None
    assert preview[PER_FIRE_THREAD_ROOT_KEY] is True
    assert preview[PER_FIRE_THREAD_ROOT_EVENT_ID_KEY] == "$fire-root:localhost"
    event = nio.RoomMessageText.from_dict(
        {
            "content": preview,
            "event_id": "$metadata-sidecar",
            "sender": "@mindroom_agent:localhost",
            "origin_server_ts": 123,
            "type": "m.room.message",
            "room_id": "!room:server",
        },
    )
    resolved = await extract_and_resolve_message(event, client)

    assert resolved["body"] == content["body"]
    assert resolved["content"][SOURCE_KIND_KEY] == source_kind
    assert resolved["content"]["com.mindroom.hook_source"] == "message_received"
    assert resolved["content"][SKIP_MENTIONS_KEY] is True
    assert resolved["content"]["formatted_body"] == content["formatted_body"]
    assert resolved["content"]["m.mentions"] == content["m.mentions"]
    assert resolved["content"][ATTACHMENT_IDS_KEY] == ["att-sidecar"]
    assert resolved["content"][HOOK_MESSAGE_RECEIVED_DEPTH_KEY] == 2
    assert resolved["content"][ORIGINAL_SENDER_KEY] == "@user:localhost"
    assert resolved["content"][PER_FIRE_THREAD_ROOT_KEY] is True
    assert resolved["content"][PER_FIRE_THREAD_ROOT_EVENT_ID_KEY] == "$fire-root:localhost"
    assert resolved["content"][VOICE_RAW_AUDIO_FALLBACK_KEY] is True


@pytest.mark.asyncio
async def test_prepare_large_message_moves_visible_body_to_json_sidecar_regular() -> None:
    """Large streamed previews should keep canonical visible body only in the JSON sidecar payload."""
    client = _UploadClient(nio.UploadResponse("mxc://server/file1002"))
    content = {
        "body": "v" * 100000,
        "msgtype": "m.text",
        "io.mindroom.visible_body": "v" * 100000,
    }

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    assert "io.mindroom.visible_body" not in result
    assert client.uploaded_data is not None
    uploaded_payload = json.loads(client.uploaded_data.decode("utf-8"))
    assert uploaded_payload["io.mindroom.visible_body"] == "v" * 100000


@pytest.mark.asyncio
async def test_prepare_large_message_keeps_explicit_warmup_suffix_on_preview() -> None:
    """Large streamed previews should retain the explicit warmup suffix metadata on the preview event."""
    client = _UploadClient(nio.UploadResponse("mxc://server/file1002"))
    warmup_suffix = "⏳ Preparing isolated worker..."
    content = {
        "body": ("v" * 100000) + f"\n\n{warmup_suffix}",
        "msgtype": "m.text",
        "io.mindroom.visible_body": "v" * 100000,
        STREAM_WARMUP_SUFFIX_KEY: warmup_suffix,
    }

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    assert result[STREAM_WARMUP_SUFFIX_KEY] == warmup_suffix
    assert "io.mindroom.visible_body" not in result


@pytest.mark.asyncio
async def test_prepare_large_message_moves_tool_trace_to_json_sidecar_edit() -> None:
    """Edit large-message conversion keeps tool trace in uploaded sidecar, not preview."""
    client = _UploadClient(nio.UploadResponse("mxc://server/file999"))
    edit_content = {
        "body": "* " + "w" * 50000,
        "m.new_content": {
            "body": "w" * 50000,
            "msgtype": "m.text",
            _TOOL_TRACE_KEY: {"version": 1, "events": [{"type": "tool_call_completed", "tool_name": "save_file"}]},
        },
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$abc"},
        "msgtype": "m.text",
    }

    result = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)
    assert "m.new_content" in result
    assert _TOOL_TRACE_KEY not in result["m.new_content"]
    assert client.uploaded_data is not None
    uploaded_payload = json.loads(client.uploaded_data.decode("utf-8"))
    assert _TOOL_TRACE_KEY in uploaded_payload["m.new_content"]


@pytest.mark.asyncio
async def test_prepare_large_message_moves_visible_body_to_json_sidecar_edit() -> None:
    """Large streamed edit previews should keep canonical visible body only in the JSON sidecar payload."""
    client = _UploadClient(nio.UploadResponse("mxc://server/file1003"))
    visible_body = "w" * 50000
    edit_content = {
        "body": "* " + visible_body,
        "m.new_content": {
            "body": visible_body,
            "msgtype": "m.text",
            "io.mindroom.visible_body": visible_body,
        },
        "io.mindroom.visible_body": visible_body,
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$abc"},
        "msgtype": "m.text",
    }

    result = await prepare_large_message(client, "!room:server", edit_content, room_encrypted=False)

    assert "io.mindroom.visible_body" not in result
    assert "io.mindroom.visible_body" not in result["m.new_content"]
    assert client.uploaded_data is not None
    uploaded_payload = json.loads(client.uploaded_data.decode("utf-8"))
    assert uploaded_payload["m.new_content"]["io.mindroom.visible_body"] == visible_body


_AGENT_USER_ID = "@mindroom_worker:localhost"
_PRE_TOOL_WORK = "Investigating workspace state.\n\n" * 1200


def _agent_tool_reply(
    *,
    work: str = _PRE_TOOL_WORK,
    answer: str = "Final answer text.",
    is_edit: bool = True,
    ai_run_status: str | None = "completed",
    stream_status: object = "completed",
    pill: str | None = None,
    formatted_body: str | None = None,
) -> dict[str, object]:
    """Build a v2 marked agent reply for answer-first preview tests."""
    tail = f"\n\n{answer}" if answer else ""
    body = f"{work}\n\n🔧 `read_file` [1]\n\nSecond step notes.\n\n🔧 `run_check` [2]{tail}"
    rendered_html = formatted_body if formatted_body is not None else markdown_to_html(body)
    if pill is not None:
        rendered_html = rendered_html.replace("@mindroom_helper:localhost", pill)
    meta: dict[str, object] = {}
    if ai_run_status is not None:
        meta[AI_RUN_METADATA_KEY] = {"version": 1, "status": ai_run_status}
    if stream_status is not None:
        meta[STREAM_STATUS_KEY] = stream_status
    trace = {
        "version": 2,
        "events": [
            {"type": "tool_call_completed", "tool_name": "read_file", "result_preview": "ok"},
            {"type": "tool_call_completed", "tool_name": "run_check", "result_preview": "ok"},
        ],
    }
    layer: dict[str, object] = {
        "body": body,
        "format": "org.matrix.custom.html",
        "formatted_body": rendered_html,
        "msgtype": "m.text",
        _TOOL_TRACE_KEY: trace,
        **meta,
    }
    if not is_edit:
        return layer
    return {
        "body": f"* {body}",
        "format": "org.matrix.custom.html",
        "formatted_body": rendered_html,
        "m.new_content": layer,
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$target"},
        "msgtype": "m.text",
        **meta,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("is_edit", [True, False], ids=["edit", "message"])
async def test_prepare_finished_agent_sidecar_preview_starts_at_post_tool_answer(is_edit: bool) -> None:
    """Finished agent sidecars upload full v2 content while previews start at the post-tool answer."""
    work = _PRE_TOOL_WORK if is_edit else _PRE_TOOL_WORK * 2
    answer = "Asked @mindroom_helper:localhost. All **checks** passed."
    pill = '<a href="https://matrix.to/#/@mindroom_helper:localhost">@mindroom_helper:localhost</a>'
    content = _agent_tool_reply(work=work, answer=answer, is_edit=is_edit, pill=pill)
    original = copy.deepcopy(content)
    client = _UploadClient(nio.UploadResponse("mxc://server/finished-sidecar"), user_id=_AGENT_USER_ID)

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    assert content == original
    assert client.uploaded_data is not None
    assert json.loads(client.uploaded_data.decode("utf-8")) == original
    preview = result["m.new_content"] if is_edit else result
    assert preview["body"] == answer
    assert preview["format"] == "org.matrix.custom.html"
    assert pill in preview["formatted_body"]
    assert "Investigating workspace state" not in preview["formatted_body"]
    assert preview["io.mindroom.long_text"]["preview_size"] == len(answer)
    assert _TOOL_TRACE_KEY not in preview
    if is_edit:
        assert result["body"] == f"* {answer}"
    assert calculate_event_size(result) <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
async def test_prepare_finished_agent_oversized_answer_truncates_from_answer_start() -> None:
    """When the post-tool answer itself exceeds the event budget, truncation starts at the answer."""
    answer = "Final answer detail line.\n\n" * 1600
    content = _agent_tool_reply(answer=answer, ai_run_status="cached", stream_status={"state": "done"})
    client = _UploadClient(nio.UploadResponse("mxc://server/big-answer-sidecar"), user_id=_AGENT_USER_ID)

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    preview = result["m.new_content"]
    assert preview["body"].startswith("Final answer detail line.")
    assert preview["body"].endswith("[Message continues in attached file]")
    assert preview["formatted_body"] == markdown_to_html(preview["body"])
    assert preview["io.mindroom.long_text"]["preview_size"] == len(preview["body"])
    assert result["body"].startswith("* Final answer detail line.")
    assert calculate_event_size(result) <= _MATRIX_EVENT_HARD_LIMIT


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_mode", ["upload_error", "envelope_overflow"])
async def test_prepare_finished_agent_sidecar_fallbacks_preserve_pre_tool_work(failure_mode: str) -> None:
    """A trace-heavy final edit without a sidecar shows both sides of the last tool call, with its original HTML."""
    pill = '<a href="https://matrix.to/#/@mindroom_helper:localhost">@mindroom_helper:localhost</a>'
    content = _agent_tool_reply(
        work="Sample preparation.",
        answer="Asked @mindroom_helper:localhost.\n\n| Sample | Result |\n|---|---|\n| A | **ok** |",
        pill=pill,
    )
    content["m.new_content"][_TOOL_TRACE_KEY]["events"][0]["result_preview"] = "r" * 70_000
    expected = tool_markers_out_of_text(content)["m.new_content"]
    upload_response = (
        _bare_upload_error(500)
        if failure_mode == "upload_error"
        else nio.UploadResponse(f"mxc://server/{'x' * 70_000}")
    )
    client = _UploadClient(upload_response, user_id=_AGENT_USER_ID)

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    preview = result["m.new_content"]
    assert "io.mindroom.long_text" not in preview
    assert _TOOL_TRACE_KEY not in preview
    assert preview["body"] == expected["body"]
    assert preview["body"].startswith("Sample preparation.")
    assert "🔧" not in preview["body"]
    assert result["body"] == f"* {preview['body']}"
    assert preview["format"] == "org.matrix.custom.html"
    assert preview["formatted_body"] == expected["formatted_body"]
    assert pill in preview["formatted_body"]
    assert "<table>" in preview["formatted_body"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_id", "ai_run_status", "stream_status"),
    [
        (_AGENT_USER_ID, "completed", STREAM_STATUS_STREAMING),
        (_AGENT_USER_ID, "completed", "pending"),
        (_AGENT_USER_ID, "error", "completed"),
        (_AGENT_USER_ID, "failed", None),
        (_AGENT_USER_ID, "stopped", None),
        (_AGENT_USER_ID, "cancelled", "cancelled"),
        (_AGENT_USER_ID, "interrupted", "interrupted"),
        ("@human:localhost", "completed", "completed"),
    ],
)
async def test_prepare_nonterminal_failed_and_non_agent_previews_keep_full_work(
    user_id: str,
    ai_run_status: str,
    stream_status: str | None,
) -> None:
    """Streaming, non-completed, and non-agent replies keep their preview starting at line 0."""
    content = _agent_tool_reply(ai_run_status=ai_run_status, stream_status=stream_status)
    client = _UploadClient(nio.UploadResponse("mxc://server/keep-full"), user_id=user_id)

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    assert result["m.new_content"]["body"].startswith("Investigating workspace state.")
    assert result["body"].startswith("* Investigating workspace state.")


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", ["", "---", "⏳", "---\n\n⏳\u200b"])
async def test_prepare_finished_agent_skips_cut_when_post_tool_answer_has_no_visible_content(tail: str) -> None:
    """Finished replies with empty, thematic-break, or invisible post-tool tails keep the full preview."""
    content = _agent_tool_reply(answer=tail)
    client = _UploadClient(nio.UploadResponse("mxc://server/no-visible-tail"), user_id=_AGENT_USER_ID)

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    assert result["m.new_content"]["body"].startswith("Investigating workspace state.")
    assert result["body"].startswith("* Investigating workspace state.")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "expect_cut"),
    [("work_to_answer", False), ("answer_to_work", False), ("answer_only", True)],
)
async def test_prepare_finished_agent_cross_half_footnote_guard(mode: str, expect_cut: bool) -> None:
    """Cross-half footnotes keep the full preview while self-contained answer footnotes still cut."""
    if mode == "work_to_answer":
        content = _agent_tool_reply(
            work=f"{_PRE_TOOL_WORK}See detail[^1].",
            answer="Final answer summary.\n\n[^1]: Supporting detail from work.",
        )
    elif mode == "answer_to_work":
        work_html = "<p>Investigating workspace state.</p>\n" * 1200
        custom_html = (
            f'{work_html}<p id="fn1">Definition in work.</p>\n'
            "<p>🔧 <code>read_file</code> [1]</p>\n<p>Second step notes.</p>\n"
            '<p>🔧 <code>run_check</code> [2]</p>\n<p>Final answer <a href="#fn1">[1]</a>.</p>\n'
        )
        content = _agent_tool_reply(
            work=f"{_PRE_TOOL_WORK}Definition in work.",
            answer="Final answer [1].",
            formatted_body=custom_html,
        )
    else:
        content = _agent_tool_reply(
            work=_PRE_TOOL_WORK.rstrip(),
            answer="Final answer[^1].\n\n[^1]: Answer-only footnote.",
        )
    client = _UploadClient(nio.UploadResponse("mxc://server/footnotes"), user_id=_AGENT_USER_ID)

    result = await prepare_large_message(client, "!room:server", content, room_encrypted=False)

    expected_prefix = "Final answer" if expect_cut else "Investigating workspace state."
    assert result["m.new_content"]["body"].startswith(expected_prefix)
