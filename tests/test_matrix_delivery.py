"""Tests for Matrix delivery trust behavior."""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from nio import crypto
from nio import store as nio_store
from structlog.testing import capture_logs

from mindroom.delivery_gateway import _matrix_delivery_failure_reason
from mindroom.event_journal.matrix_delivery import MatrixDeliveryWorker, PermanentDeliveryError
from mindroom.matrix.client_delivery import (
    DeliveredMatrixEvent,
    MatrixDeliveryFailure,
    MatrixDeliveryFailureKind,
    build_edit_event_content,
    edit_message_outcome,
    edit_message_result,
    prepare_message_content,
    resolve_room_encryption_outcome,
    send_frozen_outcome,
    send_message_outcome,
    send_message_result,
)
from mindroom.matrix.large_messages import _MATRIX_EVENT_HARD_LIMIT, _calculate_delivery_event_size
from mindroom.matrix.provenance import FrozenContent
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.matrix_content_keys import EVENT_NONCE_KEY
from mindroom.reply_lifecycle import WriteStage as DeliveryStage

if TYPE_CHECKING:
    from collections.abc import Callable
    from io import BytesIO

    from mindroom.event_journal.models import MatrixDelivery, PermanentDeliveryFailure
    from mindroom.event_journal.store import EventJournalStore


def _mock_client(*, encrypted: bool = False) -> AsyncMock:
    """Create a mock Matrix client with one room."""
    client = AsyncMock(spec=nio.AsyncClient)
    client.user_id = "@mindroom_test:localhost"
    room = MagicMock()
    room.encrypted = encrypted
    client.rooms = {"!room:localhost": room}
    client.olm = MagicMock() if encrypted else None
    client.device_id = "DEVICE"
    if client.olm is not None:
        client.olm.device_id = "DEVICE"
    client.room_send.return_value = nio.RoomSendResponse(event_id="$event:localhost", room_id="!room:localhost")
    return client


@pytest.mark.asyncio
async def test_encrypted_frozen_content_reuses_its_private_revision_nonce() -> None:
    """Freeze the nonce once before delivery; a retry does not mutate it or report it as visible content."""
    room_id = "!room:localhost"
    client = _mock_client(encrypted=True)
    content = {"msgtype": "m.text", "body": "hello", EVENT_NONCE_KEY: "untrusted"}
    first = await prepare_message_content(client, room_id, content, provenance=SYSTEM_OUTPUT)
    second = await prepare_message_content(client, room_id, content, provenance=SYSTEM_OUTPUT)
    assert isinstance(first, dict)
    assert isinstance(second, dict)
    assert re.fullmatch(r"[A-Za-z0-9_-]{43}", first[EVENT_NONCE_KEY])
    assert first[EVENT_NONCE_KEY] != second[EVENT_NONCE_KEY]
    for _ in range(2):
        result = await send_frozen_outcome(
            client,
            room_id,
            first,
            transaction_id="same",
            wire_event_type="m.room.encrypted",
        )
        assert isinstance(result, DeliveredMatrixEvent)
        assert EVENT_NONCE_KEY not in result.content_sent
        assert client.room_send.call_args.kwargs["content"][EVENT_NONCE_KEY] == first[EVENT_NONCE_KEY]
    assert content[EVENT_NONCE_KEY] == "untrusted"


@pytest.mark.asyncio
async def test_frozen_nonce_is_never_sent_to_plaintext() -> None:
    """A protected frozen payload must not take the plaintext wire path."""
    room_id = "!room:localhost"
    client = _mock_client(encrypted=True)
    frozen = await prepare_message_content(
        client,
        room_id,
        {"body": "hello", "msgtype": "m.text"},
        provenance=SYSTEM_OUTPUT,
    )
    assert isinstance(frozen, dict)
    client.rooms[room_id].encrypted = False
    outcome = await send_frozen_outcome(client, room_id, frozen, transaction_id="same")
    assert isinstance(outcome, MatrixDeliveryFailure)
    client.room_send.assert_not_awaited()
    client._send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [False, True])
async def test_stream_replacements_stamp_only_the_encrypted_wrapper(*, encrypted: bool) -> None:
    """Every direct stream edit gets its own nonce, and neither input nor nested replacement can set it."""
    client = _mock_client(encrypted=encrypted)
    content = {"body": "hello", "msgtype": "m.text", EVENT_NONCE_KEY: "untrusted"}
    sent = []
    for _ in range(2):
        result = await edit_message_outcome(
            client,
            "!room:localhost",
            "$event",
            content,
            "hello",
            provenance=SYSTEM_OUTPUT,
        )
        assert isinstance(result, DeliveredMatrixEvent)
        wire_input = client.room_send.call_args.kwargs["content"]
        assert EVENT_NONCE_KEY not in wire_input["m.new_content"]
        assert (EVENT_NONCE_KEY in wire_input) == encrypted
        sent.append(wire_input.get(EVENT_NONCE_KEY))
    assert (sent[0] != sent[1]) == encrypted


@pytest.mark.asyncio
async def test_delivery_exception_logs_only_the_safe_innermost_site() -> None:
    """A send that raises in nio identifies the failing check without rendering the exception."""
    room_id = "!room:localhost"
    client = nio.AsyncClient("https://matrix.example.org", "@bot:localhost")
    client.rooms[room_id] = nio.MatrixRoom(room_id, client.user_id)
    try:
        with capture_logs() as logs:
            outcome = await send_message_outcome(
                client,
                room_id,
                {"body": "hello", "msgtype": "m.text"},
                provenance=SYSTEM_OUTPUT,
            )
    finally:
        await client.close()

    assert outcome == MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "local delivery exception")
    (failure,) = [entry for entry in logs if entry["event"] == "matrix_message_delivery_exception"]
    assert re.fullmatch(r"nio\.client\.base_client:\d+ _assert_logged_in", failure["exception_site"])
    assert "Not logged in." not in str(failure)


@pytest.mark.asyncio
async def test_send_message_result_ignores_unverified_devices() -> None:
    """Bots cannot interactively verify devices, so delivery always ignores device trust."""
    client = _mock_client()

    await send_message_result(
        client,
        "!room:localhost",
        {"body": "hello", "msgtype": "m.text"},
        provenance=SYSTEM_OUTPUT,
    )

    assert client.room_send.await_args.kwargs["ignore_unverified_devices"] is True


@pytest.mark.asyncio
async def test_send_message_result_forwards_explicit_event_type_and_defaults_to_message() -> None:
    """The delivery boundary preserves a requested event type while visible callers keep their default."""
    client = _mock_client()
    content = {"body": "scheduled trigger", "msgtype": "m.text"}

    await send_message_result(
        client,
        "!room:localhost",
        content,
        message_type="io.mindroom.scheduled.trigger",
        provenance=SYSTEM_OUTPUT,
    )
    await send_message_result(client, "!room:localhost", content, provenance=SYSTEM_OUTPUT)

    assert client.room_send.await_args_list[0].kwargs["message_type"] == "io.mindroom.scheduled.trigger"
    assert client.room_send.await_args_list[1].kwargs["message_type"] == "m.room.message"


@pytest.mark.asyncio
async def test_send_message_result_ignores_unverified_devices_in_encrypted_room() -> None:
    """Encrypted-room sends must not be blocked by nio's device-trust checks."""
    client = _mock_client(encrypted=True)

    await send_message_result(
        client,
        "!room:localhost",
        {"body": "hello", "msgtype": "m.text"},
        provenance=SYSTEM_OUTPUT,
    )

    assert client.room_send.await_args.kwargs["ignore_unverified_devices"] is True


@pytest.mark.asyncio
async def test_a_hidden_route_sent_to_an_encrypted_room_keeps_its_event_type() -> None:
    """Nio encrypts an event under the type it is given, so a route in an encrypted room decrypts as a route."""
    client = _mock_client(encrypted=True)
    content = {"io.mindroom.route": {"entity": "@mindroom_general:localhost", "event_ids": ["$question"]}}

    delivered = await send_message_result(
        client,
        "!room:localhost",
        content,
        message_type="io.mindroom.route",
        provenance=SYSTEM_OUTPUT,
    )

    assert delivered is not None
    sent = client.room_send.await_args.kwargs
    assert sent["message_type"] == "io.mindroom.route"
    assert sent["content"] == content
    assert sent["ignore_unverified_devices"] is True


def test_edit_fallback_preserves_replacement_message_type() -> None:
    """A notice replacement must also be a notice to suppress edit mention pushes."""
    content = build_edit_event_content(
        event_id="$original:localhost",
        new_content={
            "body": "Streaming answer",
            "msgtype": "m.notice",
            "m.mentions": {"user_ids": ["@user:localhost"]},
        },
        new_text="Streaming answer",
    )

    assert content["msgtype"] == "m.notice"
    assert content["m.new_content"]["msgtype"] == "m.notice"
    assert content["m.mentions"] == {"user_ids": ["@user:localhost"]}
    # The fallback body carries the replacement text too, not just its msgtype:
    # a client that does not understand m.replace renders this and nothing else.
    assert content["body"] == "* Streaming answer"


def test_edit_fallback_body_is_the_new_text_behind_the_edit_marker() -> None:
    """The outer body is what a client that ignores ``m.replace`` renders.

    Two layers carry the replacement: ``m.new_content`` for clients that
    understand edits, and the outer ``body`` for every client that does not.
    Only the second is ever seen by the second group, so a stale, empty, or
    unmarked one is a wrong message on screen rather than a formatting detail.
    Asserted by equality because each way of getting it wrong -- keeping the
    superseded text, blanking it, dropping the ``"* "`` marker -- produces a
    different string, and only equality rejects all three.
    """
    content = build_edit_event_content(
        event_id="$original:localhost",
        new_content={"body": "the corrected answer", "msgtype": "m.text"},
        new_text="the corrected answer",
    )

    assert content["body"] == "* the corrected answer"
    assert content["m.new_content"]["body"] == "the corrected answer"


def test_edit_fallback_body_follows_the_new_text_not_the_replacement_body() -> None:
    """The marked body is built from ``new_text``, which is not the replacement body.

    The two differ in every edit that mentions somebody: the replacement body
    is the mention-resolved text built by ``format_message_with_mentions``,
    while ``new_text`` is the text it was built from. Distinct strings here so
    the assertion identifies which one the fallback tracks instead of passing
    on a value both would produce.
    """
    content = build_edit_event_content(
        event_id="$original:localhost",
        new_content={"body": "hello @mindroom_code:localhost", "msgtype": "m.text"},
        new_text="hello @code",
    )

    assert content["body"] == "* hello @code"
    assert content["m.new_content"]["body"] == "hello @mindroom_code:localhost"


def test_edit_fallback_formatted_body_is_the_new_html_without_the_marker() -> None:
    """Only the plain-text fallback is marked; the HTML one deliberately is not.

    The envelope declares ``org.matrix.custom.html`` at top level, so a client
    that renders the fallback rich shows the replacement's HTML verbatim,
    without the ``"* "`` the plain body gets.
    """
    with_html = build_edit_event_content(
        event_id="$original:localhost",
        new_content={
            "body": "the corrected answer",
            "msgtype": "m.text",
            "format": "org.matrix.custom.html",
            "formatted_body": "<p>the corrected answer</p>",
        },
        new_text="the corrected answer",
    )

    assert with_html["format"] == "org.matrix.custom.html"
    assert with_html["formatted_body"] == "<p>the corrected answer</p>"
    assert with_html["body"] == "* the corrected answer"


@pytest.mark.parametrize("extra_content", [None, {"format": "org.matrix.custom.html", "formatted_body": 42}])
def test_plain_edit_fallback_does_not_treat_raw_markdown_as_html(extra_content: dict[str, object] | None) -> None:
    """A stale format in either input does not make the marked plain body HTML."""
    text = "| col |\n<b>raw</b> **bold**"
    envelope = build_edit_event_content(
        event_id="$original:localhost",
        new_content={"body": text, "msgtype": "m.text", "format": "org.matrix.custom.html"},
        new_text=text,
        extra_content=extra_content,
    )

    assert envelope["body"] == f"* {text}"
    assert envelope["m.new_content"]["body"] == text
    assert "format" not in envelope
    assert "formatted_body" not in envelope


def test_edit_fallback_body_survives_extra_content_metadata() -> None:
    """Custom metadata is merged over the envelope, and merges can overwrite.

    ``extra_content`` is applied to the finished envelope after the fallback is
    installed, so anything it carries wins. Pinned so a future caller adding a
    key cannot silently replace the only text a non-edit-aware client shows.
    """
    content = build_edit_event_content(
        event_id="$original:localhost",
        new_content={"body": "the corrected answer", "msgtype": "m.text"},
        new_text="the corrected answer",
        extra_content={"io.mindroom.stream_status": "complete"},
    )

    assert content["body"] == "* the corrected answer"
    assert content["io.mindroom.stream_status"] == "complete"
    assert content["m.new_content"]["io.mindroom.stream_status"] == "complete"


def test_edit_envelope_discards_thread_relation() -> None:
    """An edit must discard any caller thread relation before adding m.replace."""
    replacement_with_fallback = {
        "msgtype": "m.text",
        "body": "edited",
        "m.relates_to": {
            "rel_type": "m.thread",
            "event_id": "$thread_root",
            "is_falling_back": True,
            "m.in_reply_to": {"event_id": "$latest"},
        },
    }

    edit_content = build_edit_event_content(
        event_id="$original",
        new_content=replacement_with_fallback,
        new_text="edited",
    )

    assert "m.relates_to" not in edit_content["m.new_content"]
    assert edit_content["m.relates_to"] == {"rel_type": "m.replace", "event_id": "$original"}


def _cache_bypass_client(*, encrypted: bool | None) -> AsyncMock:
    """Create a mock client without a cached room; encryption state answers as given."""
    client = AsyncMock(spec=nio.AsyncClient)
    client.user_id = "@mindroom_test:localhost"
    client.rooms = {}
    if encrypted is None:
        encryption_state = MagicMock(spec=nio.RoomGetStateEventError)
        encryption_state.status_code = "M_FORBIDDEN"
    elif encrypted:
        encryption_state = MagicMock(spec=nio.RoomGetStateEventResponse)
    else:
        encryption_state = MagicMock(spec=nio.RoomGetStateEventError)
        encryption_state.status_code = "M_NOT_FOUND"
    client.room_get_state_event = AsyncMock(return_value=encryption_state)
    client.olm = MagicMock() if encrypted else None
    if client.olm is not None:
        client.olm.device_id = "DEVICE"
        client.room_send.side_effect = nio.LocalProtocolError("No such room with id !room:localhost found.")
    return client


@pytest.mark.asyncio
async def test_room_encryption_resolution_names_each_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing E2EE support and an unreadable encryption state are distinct, logged refusals."""
    monkeypatch.setattr(crypto, "ENCRYPTION_ENABLED", False)

    async def resolve(client: AsyncMock) -> bool | MatrixDeliveryFailure:
        return await resolve_room_encryption_outcome(client, "!room:localhost", operation="op")

    with capture_logs() as logs:
        assert await resolve(_mock_client(encrypted=True)) == MatrixDeliveryFailure(
            MatrixDeliveryFailureKind.ENCRYPTION_GUARD,
            "encrypted delivery rejected by local trust policy",
        )
        assert await resolve(_cache_bypass_client(encrypted=None)) == MatrixDeliveryFailure(
            MatrixDeliveryFailureKind.UNKNOWN_ENCRYPTION_STATE,
            "room encryption state unknown without a synced room cache",
        )
    assert [(log["event"], log["operation"]) for log in logs if log["log_level"] == "error"] == [
        ("matrix_e2ee_support_required", "op"),
        ("matrix_delivery_requires_known_encryption_state", "op"),
    ]
    assert await resolve(_mock_client()) is False
    assert await resolve(_cache_bypass_client(encrypted=False)) is False


@pytest.mark.asyncio
async def test_room_encryption_resolution_accepts_uncached_encrypted_room_with_olm() -> None:
    """A state lookup can confirm encryption with Olm active even before nio has cached the room."""
    client = _cache_bypass_client(encrypted=True)

    assert await resolve_room_encryption_outcome(client, "!room:localhost", operation="op") is True
    client.room_get_state_event.assert_awaited_once_with("!room:localhost", "m.room.encryption")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("errcode", "http_status"),
    [("M_NOT_FOUND", 503), ("M_UNRECOGNIZED", 404), (None, 404)],
    ids=["503-m-not-found", "404-m-unrecognized", "404-no-errcode"],
)
async def test_room_encryption_resolution_treats_unproven_absence_as_unknown(
    errcode: str | None,
    http_status: int,
) -> None:
    """Only a 404 M_NOT_FOUND proves a room unencrypted; a 503 body or a proxy's 404 never does."""
    client = _cache_bypass_client(encrypted=None)
    client.room_get_state_event.return_value = nio.RoomGetStateEventError(
        "Service unavailable",
        status_code=errcode,
        room_id="!room:localhost",
        http_status=http_status,
    )

    outcome = await resolve_room_encryption_outcome(client, "!room:localhost", operation="op")

    assert outcome == MatrixDeliveryFailure(
        MatrixDeliveryFailureKind.UNKNOWN_ENCRYPTION_STATE,
        "room encryption state unknown without a synced room cache",
    )


@pytest.mark.asyncio
async def test_send_message_outcome_maps_encryption_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing local E2EE support maps to the encryption-guard failure kind."""
    monkeypatch.setattr(crypto, "ENCRYPTION_ENABLED", False)
    client = _mock_client(encrypted=True)

    outcome = await send_message_outcome(
        client,
        "!room:localhost",
        {"body": "hello", "msgtype": "m.text"},
        provenance=SYSTEM_OUTPUT,
    )

    assert isinstance(outcome, MatrixDeliveryFailure)
    assert outcome.kind is MatrixDeliveryFailureKind.ENCRYPTION_GUARD
    client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_message_outcome_uncached_encrypted_room_fails_without_raw_send() -> None:
    """Nio rejects an uncached encrypted room before any send reaches the transport."""
    room_id = "!room:localhost"
    user_id = "@mindroom_test:localhost"
    config = nio.AsyncClientConfig(encryption_enabled=True, store=nio_store.SqliteMemoryStore)
    client = nio.AsyncClient("https://unused.invalid", user_id, "DEVICE", config=config)
    room_get_state_event = AsyncMock(
        return_value=nio.RoomGetStateEventResponse(
            {"algorithm": "m.megolm.v1.aes-sha2"},
            "m.room.encryption",
            "",
            room_id,
        ),
    )
    raw_send = AsyncMock()
    try:
        client.restore_login(user_id, "DEVICE", "test-token")
        assert client.olm is not None
        assert client.rooms == {}
        with (
            patch.object(client, "room_get_state_event", room_get_state_event),
            patch.object(client, "_send", raw_send),
            capture_logs() as logs,
        ):
            outcome = await send_message_outcome(
                client,
                room_id,
                {"body": "hello", "msgtype": "m.text"},
                provenance=SYSTEM_OUTPUT,
            )
    finally:
        await client.close()
        if client.store is not None:
            client.store.database.close()

    assert outcome == MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "local delivery exception")
    room_get_state_event.assert_awaited_once_with(room_id, "m.room.encryption")
    raw_send.assert_not_awaited()
    (failure,) = [entry for entry in logs if entry["event"] == "matrix_message_delivery_exception"]
    assert failure["exception_type"] == "LocalProtocolError"
    assert failure["cache_bypass"] is False
    assert str(failure["exception_site"]).endswith(" _prepare_room_encryption")


@pytest.mark.asyncio
async def test_send_message_outcome_maps_unknown_encryption_state() -> None:
    """An undeterminable room encryption state maps to the unknown-encryption-state kind."""
    client = _cache_bypass_client(encrypted=None)

    outcome = await send_message_outcome(
        client,
        "!room:localhost",
        {"body": "hello", "msgtype": "m.text"},
        provenance=SYSTEM_OUTPUT,
    )

    assert isinstance(outcome, MatrixDeliveryFailure)
    assert outcome.kind is MatrixDeliveryFailureKind.UNKNOWN_ENCRYPTION_STATE
    client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_message_outcome_maps_send_exception() -> None:
    """A local send exception maps to the send-exception kind."""
    client = _mock_client()
    client.room_send.side_effect = RuntimeError("boom")

    outcome = await send_message_outcome(
        client,
        "!room:localhost",
        {"body": "hello", "msgtype": "m.text"},
        provenance=SYSTEM_OUTPUT,
    )

    assert isinstance(outcome, MatrixDeliveryFailure)
    assert outcome.kind is MatrixDeliveryFailureKind.SEND_EXCEPTION


@pytest.mark.asyncio
async def test_send_message_outcome_maps_an_unrepresentable_payload() -> None:
    """Irreducible metadata is a typed refusal and never reaches Matrix."""
    client = _mock_client()
    client.upload.return_value = (
        nio.UploadResponse.from_dict({"content_uri": "mxc://localhost/impossible-message"}),
        None,
    )
    content = {
        "body": "x" * 70_000,
        "msgtype": "m.text",
        "io.mindroom.required_metadata": "m" * 70_000,
    }

    outcome = await send_message_outcome(client, "!room:localhost", content, provenance=SYSTEM_OUTPUT)

    assert isinstance(outcome, MatrixDeliveryFailure)
    assert outcome.kind is MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE
    client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_prepare_message_content_reports_a_local_sidecar_error_as_retryable() -> None:
    """Callers preparing durable content get a sanitized failure, not a fallback payload to persist."""
    client = _mock_client()
    client.upload.side_effect = nio.LocalProtocolError("local transport detail")
    content = {"body": "x" * 70_000, "msgtype": "m.text"}

    outcome = await prepare_message_content(client, "!room:localhost", content, provenance=SYSTEM_OUTPUT)

    assert outcome == MatrixDeliveryFailure(
        MatrixDeliveryFailureKind.SEND_EXCEPTION,
        "Failed to upload Matrix message sidecar",
    )
    client.upload.assert_awaited_once()
    client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_message_outcome_maps_unexpected_response() -> None:
    """A non-send response maps to the unexpected-response kind."""
    client = _mock_client()
    client.room_send.return_value = MagicMock(spec=nio.RoomSendError)

    outcome = await send_message_outcome(
        client,
        "!room:localhost",
        {"body": "hello", "msgtype": "m.text"},
        provenance=SYSTEM_OUTPUT,
    )

    assert isinstance(outcome, MatrixDeliveryFailure)
    assert outcome.kind is MatrixDeliveryFailureKind.UNEXPECTED_RESPONSE


@pytest.mark.asyncio
async def test_send_message_outcome_maps_server_too_large_response() -> None:
    """A definite homeserver size refusal is distinguishable from retryable failures."""
    client = _mock_client()
    client.room_send.return_value = nio.RoomSendError(
        message="event too large",
        status_code="M_TOO_LARGE",
        room_id="!room:localhost",
    )

    outcome = await send_frozen_outcome(
        client,
        "!room:localhost",
        FrozenContent({"body": "already prepared", "msgtype": "m.text"}),
    )

    assert outcome == MatrixDeliveryFailure(
        MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE,
        "event too large",
    )


@pytest.mark.asyncio
async def test_send_message_outcome_keeps_other_server_refusals_retryable() -> None:
    """A server refusal is not permanent merely because it is a client error."""
    client = _mock_client()
    client.room_send.return_value = nio.RoomSendError(
        message="forbidden",
        status_code="M_FORBIDDEN",
        room_id="!room:localhost",
    )

    outcome = await send_frozen_outcome(
        client,
        "!room:localhost",
        FrozenContent({"body": "already prepared", "msgtype": "m.text"}),
    )

    assert isinstance(outcome, MatrixDeliveryFailure)
    assert outcome.kind is MatrixDeliveryFailureKind.UNEXPECTED_RESPONSE


@pytest.mark.asyncio
# Tuwunel sends the errcode-prefixed form in its `error` field.
@pytest.mark.parametrize("message", ["M_FORBIDDEN: Encryption has been disabled", "Encryption has been disabled"])
async def test_send_message_outcome_maps_a_homeserver_that_refuses_encryption(message: str) -> None:
    """A homeserver that refuses encrypted events will refuse every resend of one."""
    client = _mock_client(encrypted=True)
    client.room_send.return_value = nio.RoomSendError(
        message=message,
        status_code="M_FORBIDDEN",
        room_id="!room:localhost",
    )

    outcome = await send_frozen_outcome(
        client,
        "!room:localhost",
        FrozenContent({"body": "already prepared", "msgtype": "m.text"}),
    )

    assert outcome == MatrixDeliveryFailure(MatrixDeliveryFailureKind.ENCRYPTION_REFUSED, message)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("encrypted", "message"),
    [
        (True, "You are not in this room."),
        (True, "User @encryption-bot:example.org not in room !r:example.org"),
        (True, "Auth check failed: sender does not have enough power (0) for `m.room.encrypted` event type (50)"),
        (False, "Encryption has been disabled"),
    ],
)
async def test_send_message_outcome_keeps_other_forbidden_sends_retryable(encrypted: bool, message: str) -> None:
    """Only an encrypted send refused for its encryption is permanent; other refusals may lift."""
    client = _mock_client(encrypted=encrypted)
    client.room_send.return_value = nio.RoomSendError(
        message=message,
        status_code="M_FORBIDDEN",
        room_id="!room:localhost",
    )

    outcome = await send_frozen_outcome(
        client,
        "!room:localhost",
        FrozenContent({"body": "already prepared", "msgtype": "m.text"}),
    )

    assert isinstance(outcome, MatrixDeliveryFailure)
    assert outcome.kind is MatrixDeliveryFailureKind.UNEXPECTED_RESPONSE


@pytest.mark.asyncio
async def test_send_message_outcome_success_returns_delivered_event() -> None:
    """Successful sends keep returning the delivered event id and sent content."""
    client = _mock_client(encrypted=True)
    content = {"body": "hello", "msgtype": "m.text"}

    outcome = await send_message_outcome(client, "!room:localhost", content, provenance=SYSTEM_OUTPUT)

    assert isinstance(outcome, DeliveredMatrixEvent)
    assert outcome.event_id == "$event:localhost"
    assert outcome.content_sent == content


@pytest.mark.asyncio
async def test_send_message_outcome_fits_for_encryption_enabled_during_sidecar_upload() -> None:
    """A direct plaintext sidecar is rebuilt if encryption turns on during upload."""
    client = _mock_client()
    client.device_id = "D"
    upload_requests: list[tuple[str, str]] = []

    async def upload_and_enable_encryption(**kwargs: object) -> tuple[nio.UploadResponse, None]:
        data_provider = cast("Callable[[object, object], BytesIO]", kwargs["data_provider"])
        data_provider(None, None).read()
        content_type = cast("str", kwargs["content_type"])
        filename = cast("str", kwargs["filename"])
        upload_requests.append((content_type, filename))
        if len(upload_requests) == 1:
            client.rooms["!room:localhost"].encrypted = True
            client.olm = MagicMock()
            client.olm.device_id = "D"
        return nio.UploadResponse(f"mxc://server/direct-sidecar-{len(upload_requests)}"), None

    client.upload.side_effect = upload_and_enable_encryption

    outcome = await send_message_outcome(
        client,
        "!room:localhost",
        {"body": "x" * 100_000, "msgtype": "m.text"},
        provenance=SYSTEM_OUTPUT,
    )

    assert isinstance(outcome, DeliveredMatrixEvent)
    assert upload_requests == [
        ("application/json", "message-content.json"),
        ("application/octet-stream", "message-content.json.enc"),
    ]
    encrypted_file = cast("dict[str, object]", outcome.content_sent["file"])
    assert encrypted_file["url"] == "mxc://server/direct-sidecar-2"
    assert encrypted_file["key"]
    assert encrypted_file["iv"]
    assert encrypted_file["hashes"]
    assert "url" not in outcome.content_sent
    assert (
        _calculate_delivery_event_size(
            outcome.content_sent,
            room_id="!room:localhost",
            room_encrypted=True,
            device_id="D",
        )
        <= _MATRIX_EVENT_HARD_LIMIT
    )


@pytest.mark.asyncio
async def test_uncached_room_encryption_enabled_during_upload_avoids_raw_send() -> None:
    """An uncached room enabling encryption during upload must not use the plaintext fallback."""
    client = AsyncMock(spec=nio.AsyncClient)
    client.user_id = "@mindroom_test:localhost"
    client.rooms = {}
    client.olm = MagicMock()
    client.olm.device_id = "D"
    client.device_id = "D"
    client.access_token = "token"  # noqa: S105
    client.room_get_state_event = AsyncMock(
        side_effect=[
            nio.RoomGetStateEventError("not found", status_code="M_NOT_FOUND"),
            nio.RoomGetStateEventResponse(
                {"algorithm": "m.megolm.v1.aes-sha2"},
                "m.room.encryption",
                "",
                "!room:localhost",
            ),
        ],
    )
    client.upload.side_effect = [
        (nio.UploadResponse("mxc://server/uncached-sidecar-1"), None),
        (nio.UploadResponse("mxc://server/uncached-sidecar-2"), None),
    ]
    client._send.return_value = nio.RoomSendResponse("$raw", "!room:localhost")
    # nio refuses an encrypted send to a room missing from its cache, so only the attempted payload is checked.
    client.room_send.side_effect = nio.LocalProtocolError("No such room with id !room:localhost found.")

    outcome = await send_message_outcome(
        client,
        "!room:localhost",
        {"body": "x" * 100_000, "msgtype": "m.text"},
        provenance=SYSTEM_OUTPUT,
    )

    assert outcome == MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, "local delivery exception")
    content_sent = client.room_send.await_args.kwargs["content"]
    encrypted_file = cast("dict[str, object]", content_sent["file"])
    assert encrypted_file["url"] == "mxc://server/uncached-sidecar-2"
    assert encrypted_file["key"]
    assert encrypted_file["iv"]
    assert encrypted_file["hashes"]
    assert "url" not in content_sent
    assert [call.kwargs["content_type"] for call in client.upload.await_args_list] == [
        "application/json",
        "application/octet-stream",
    ]
    assert [call.kwargs["filename"] for call in client.upload.await_args_list] == [
        "message-content.json",
        "message-content.json.enc",
    ]
    assert client.room_get_state_event.await_count == 2
    client.room_send.assert_awaited_once()
    client._send.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_message_result_still_collapses_failures_to_none() -> None:
    """The public result surface keeps its stable None collapse."""
    client = _mock_client()
    client.room_send.side_effect = RuntimeError("boom")

    delivered = await send_message_result(
        client,
        "!room:localhost",
        {"body": "hello", "msgtype": "m.text"},
        provenance=SYSTEM_OUTPUT,
    )

    assert delivered is None


@pytest.mark.asyncio
async def test_edit_message_result_still_collapses_failures_to_none() -> None:
    """The public edit surface keeps its stable None collapse."""
    client = _mock_client()
    client.room_send.side_effect = RuntimeError("boom")

    delivered = await edit_message_result(
        client,
        "!room:localhost",
        "$original",
        {"body": "updated", "msgtype": "m.text"},
        "updated",
        provenance=SYSTEM_OUTPUT,
    )

    assert delivered is None


@pytest.mark.asyncio
async def test_edit_message_outcome_success_returns_delivered_event() -> None:
    """Successful edits keep returning the delivered event id and edit content."""
    client = _mock_client()

    outcome = await edit_message_outcome(
        client,
        "!room:localhost",
        "$original",
        {"body": "updated", "msgtype": "m.text"},
        "updated",
        provenance=SYSTEM_OUTPUT,
    )

    assert isinstance(outcome, DeliveredMatrixEvent)
    assert outcome.event_id == "$event:localhost"
    assert outcome.content_sent["m.relates_to"] == {"rel_type": "m.replace", "event_id": "$original"}


def test_gateway_failure_vocabulary_covers_every_failure_kind() -> None:
    """The gateway translation maps every typed failure kind and never guesses from None."""
    reasons = {
        kind: _matrix_delivery_failure_reason(MatrixDeliveryFailure(kind, "detail"))
        for kind in MatrixDeliveryFailureKind
    }
    assert len(set(reasons.values())) == len(MatrixDeliveryFailureKind)
    assert all("detail" in reason for reason in reasons.values())
    assert _matrix_delivery_failure_reason(None) == "matrix delivery failed"


@pytest.mark.asyncio
async def test_materialization_cas_protects_against_concurrent_preparers(
    journal_database: Callable[[], EventJournalStore],
) -> None:
    """Only the current intent can be installed or failed, and only one payload can win."""
    first, second = journal_database(), journal_database()
    try:
        one, two = first.principal("@agent:localhost"), second.principal("@agent:localhost")
        key = {"delivery_id": "response", "stage": DeliveryStage.FINAL}
        old = {"content": {"body": "old"}}
        new = {"content": {"body": "new"}}
        await one.enqueue_matrix_delivery(**key, room_id="!room:localhost", thread_id=None, response_intent=old)
        assert await one.claim_matrix_delivery(**key) is None
        await two.enqueue_matrix_delivery(**key, room_id="!room:localhost", thread_id=None, response_intent=new)
        await one.record_permanent_matrix_delivery_failure(**key, expected_response_intent=old, reason="stale refusal")
        assert not await one.materialize_matrix_delivery(
            **key,
            expected_response_intent=old,
            expected_result=None,
            payload={"body": "stale"},
            result=None,
        )
        # Re-enqueueing just the result must invalidate the old preparation too.
        updated_result = {"answer": "new result"}
        await two.enqueue_matrix_delivery(
            **key,
            room_id="!room:localhost",
            thread_id=None,
            response_intent=new,
            result=updated_result,
        )
        assert not await one.materialize_matrix_delivery(
            **key,
            expected_response_intent=new,
            expected_result=None,
            payload={"body": "stale result"},
            result=None,
        )
        pending = await one.load_matrix_delivery(**key)
        assert pending is not None
        assert pending.result == updated_result
        winners = await asyncio.gather(
            *(
                contender.materialize_matrix_delivery(
                    **key,
                    expected_response_intent=new,
                    expected_result=updated_result,
                    payload={"body": label},
                    result={**updated_result, "winner": label},
                )
                for contender, label in ((one, "one"), (two, "two"))
            ),
        )
        winner = "one" if winners == [True, False] else "two"
        assert sum(winners) == 1
        assert not await two.retire_unattempted_intent(pending)  # Even before the winner claims.
        await one.record_permanent_matrix_delivery_failure(**key, expected_response_intent=new, reason="late refusal")
        claimed = await one.claim_matrix_delivery(**key)
        assert claimed is not None
        assert claimed.payload is not None
        assert claimed.response_intent is None
        assert claimed.payload["body"] == winner
        assert claimed.result == {**updated_result, "winner": winner}
        assert not await two.retire_unattempted_intent(pending)
    finally:
        await first.close()
        await second.close()


@pytest.mark.asyncio
async def test_prepare_refusal_reports_an_ack_that_won_after_the_refusal_cas(journal_store: EventJournalStore) -> None:
    """A losing preparer returns the outcome its reread observed, without another send."""
    store = journal_store.principal("agent@alice")
    key = {"delivery_id": "answer", "stage": DeliveryStage.FINAL}
    await store.enqueue_matrix_delivery(
        **key,
        room_id="!room:localhost",
        thread_id=None,
        response_intent={"body": "sample"},
    )
    record_failure = store.record_permanent_matrix_delivery_failure

    async def prepare(pending: MatrixDelivery, *, resolved_edits_event_id: str | None, for_recovery: bool) -> bool:
        assert resolved_edits_event_id is None
        assert not for_recovery
        assert pending.response_intent is not None
        assert await store.materialize_matrix_delivery(
            **key,
            expected_response_intent=pending.response_intent,
            expected_result=None,
            payload={"body": "winner's wire payload"},
            result=None,
        )
        assert await store.claim_matrix_delivery(**key)
        msg = "losing preparer's refusal"
        raise PermanentDeliveryError(msg)

    async def record_then_ack(*, reason: str, **_kwargs: object) -> PermanentDeliveryFailure:
        failure = await record_failure(**key, reason=reason, expected_response_intent={"body": "sample"})
        assert failure.acknowledged_event_id is None
        await store.acknowledge_matrix_delivery(**key, event_id="$winner", delivered_projections=())
        return failure

    send = AsyncMock()
    worker = MatrixDeliveryWorker(store=store, send=send, prepare_before_claim=prepare)
    with patch.object(type(store), "record_permanent_matrix_delivery_failure", side_effect=record_then_ack):
        assert await worker.flush(**key) == "$winner"
    send.assert_not_awaited()
