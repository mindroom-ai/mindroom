"""Exercise native comms dispatch and credential boundaries without contacting providers."""

from __future__ import annotations

import json
import logging
from email import policy
from email.parser import BytesParser
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import httpx
import pytest

from mindroom.constants import resolve_primary_runtime_paths
from mindroom.credentials.manager import CredentialsManager
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tools.aws_ses import aws_ses_tools
from mindroom.tools.discord import discord_tools
from mindroom.tools.email import email_tools
from mindroom.tools.resend import resend_tools
from mindroom.tools.telegram import telegram_tools
from mindroom.tools.twilio import twilio_tools
from mindroom.tools.webex import webex_tools
from mindroom.tools.whatsapp import whatsapp_tools
from mindroom.tools.x import x_tools
from mindroom.tools.zoom import zoom_tools

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from typing import Literal


_CREDENTIAL = "fixture-credential"
_TELEGRAM_KEY = "0:fixture-credential"
_TELEGRAM_CHAT = {"id": 42, "type": "private", "first_name": "Ada"}
_TELEGRAM_MESSAGE = {"message_id": 8, "date": 1, "chat": _TELEGRAM_CHAT}
type _TelegramHTTP = tuple[list[httpx.Request], list[httpx.Response]]


def test_smtp_sends_only_to_configured_recipient() -> None:
    """SMTP constructs a plain-text message for the operator's recipient."""
    tools = email_tools()("reader@example.test", "Sender", "sender@example.test", "fake-passkey")
    with patch("smtplib.SMTP_SSL") as smtp_ssl:
        assert tools.smtp_send_email("Status", "Ready") == "Email sent."
    smtp = smtp_ssl.return_value.__enter__.return_value
    smtp.login.assert_called_once_with("sender@example.test", "fake-passkey")
    message = smtp.send_message.call_args.args[0]
    assert message["To"] == "reader@example.test"
    assert message.get_content().strip() == "Ready"
    assert not email_tools()(enable_email_user=False).functions


def test_resend_uses_each_toolkits_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sending for one toolkit does not change the next toolkit's bearer key."""
    resend = pytest.importorskip("resend")
    monkeypatch.setattr(resend, "api_url", "https://mail.example.test/proxy/")
    (tmp_path / "config.yaml").write_text("agents: {}\n", encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"MINDROOM_NO_AUTO_INSTALL_TOOLS": "1", "RESEND_API_KEY": "environment-example"},
    )
    first = resend_tools()(api_key="explicit-example", from_email="sender@example.test")
    second = get_tool_by_name(
        "resend",
        runtime_paths,
        tools=builtin_tool_registry(),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        tool_config_overrides={"from_email": "other@example.test"},
        runs_in_worker=False,
        worker_target=None,
    )
    with patch("resend.RequestsClient.request", return_value=(b"{}", 200, {})) as request:
        assert first.resend_send_email("reader@example.test", "Status", "<b>Ready</b>") == "Email sent."
        assert second.resend_send_email("reader@example.test", "Status", "Hello") == "Email sent."
    endpoint = "https://mail.example.test/proxy/emails"
    assert [args.args[:2] for args in request.call_args_list] == [("POST", endpoint)] * 2
    assert [args.kwargs["headers"]["Authorization"] for args in request.call_args_list] == [
        "Bearer explicit-example",
        "Bearer environment-example",
    ]
    assert request.call_args_list[0].kwargs["json"]["html"] == "<b>Ready</b>"


def test_ses_sends_via_configured_region() -> None:
    """SES uses the configured region and the SDK's normal credential chain."""
    pytest.importorskip("boto3")
    tools = aws_ses_tools()(sender_email="sender@example.test", region_name="us-west-2")
    with patch("boto3.client") as client:
        assert tools.aws_ses_send_email("Status", "Ready", "reader@example.test") == "Email sent."
    client.assert_called_once_with("ses", region_name="us-west-2")
    assert client.return_value.send_email.call_args.kwargs["Destination"] == {"ToAddresses": ["reader@example.test"]}


def test_twilio_separates_sms_from_reads() -> None:
    """A disabled read action cannot call Twilio even through the consolidated method."""
    pytest.importorskip("twilio")
    tools = twilio_tools()(
        account_sid="ACexample",
        api_key="SKexample",
        api_secret=_CREDENTIAL,
        enable_list_messages=False,
    )
    assert set(tools.functions) == {"twilio_send", "twilio_read"}
    assert set(twilio_tools()(enable_send_sms=False).functions) == {"twilio_read"}
    read = next(function for function in adapt_toolkit(tools).functions if function.name == "twilio_read")
    assert read.description is not None
    assert "`get_call_details`" in read.description
    assert "list_messages" not in read.description
    with patch("twilio.rest.Client") as client:
        assert "error" in tools.twilio_read("list_messages")
        client.assert_not_called()
        client.return_value.calls.return_value.fetch.return_value = SimpleNamespace(
            to="+12025550101",
            _from="+12025550102",
            status="completed",
            duration="60",
            direction="inbound",
            price=None,
            start_time=None,
            end_time=None,
        )
        assert tools.twilio_read("get_call_details", call_sid="CAexample")["from"] == "+12025550102"
        client.assert_called_once_with("SKexample", _CREDENTIAL, "ACexample", region=None, edge=None)


def test_discord_routes_reads_sends_and_deletes_separately() -> None:
    """Read, send, and delete go to their own REST routes and approval names."""
    tools = discord_tools()(bot_token=_CREDENTIAL)
    calls: list[tuple[str, str]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bot {_CREDENTIAL}"
        calls.append((request.method, request.url.path))
        if request.method == "DELETE":
            return httpx.Response(204)
        if request.method == "POST":
            assert json.loads(request.content) == {"content": "Ready"}
            return httpx.Response(200, json={"id": "99"})
        return httpx.Response(200, json=[{"id": "99"}])

    with httpx.Client(transport=httpx.MockTransport(handle)) as client, patch.object(httpx, "request", client.request):
        assert json.loads(tools.discord_read("get_channel_messages", channel_id="12")) == [{"id": "99"}]
        tools.discord_send("12", "Ready")
        tools.discord_manage("12", "99")
    assert calls == [
        ("GET", "/api/v10/channels/12/messages"),
        ("POST", "/api/v10/channels/12/messages"),
        ("DELETE", "/api/v10/channels/12/messages/99"),
    ]


@pytest.fixture
def telegram_http(monkeypatch: pytest.MonkeyPatch) -> Iterator[_TelegramHTTP]:
    """Capture real wire requests and require explicit timeout and redirect settings."""
    requests: list[httpx.Request] = []
    responses: list[httpx.Response] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return responses.pop(0)

    with httpx.Client(transport=httpx.MockTransport(handle), timeout=0, follow_redirects=True) as client:
        monkeypatch.setattr(httpx, "request", client.request)
        yield requests, responses
    assert not responses
    for request in requests:
        assert request.url.scheme == "https"
        assert request.url.host == "api.telegram.org"
        assert all(value > 0 for value in request.extensions["timeout"].values())


def test_telegram_opt_in_media_is_absent_from_default_schema(telegram_http: _TelegramHTTP) -> None:
    """Disabled media never reaches the Telegram bot, even with a direct action dispatch."""
    tools = telegram_tools()(token=_TELEGRAM_KEY, chat_id="1234")
    [send] = adapt_toolkit(tools).functions
    assert send.name == "telegram_send"
    assert send.parameters["properties"]["action"]["enum"] == ["message"]
    assert set(send.parameters["properties"]) == {"action", "message"}
    assert "disabled" in tools.telegram_send("document", media_base64="SGVsbG8=", filename="example.txt")
    assert not telegram_http[0]


def test_telegram_posts_json_actions(telegram_http: _TelegramHTTP) -> None:
    """Each JSON action posts the exact Bot API payload and returns the public result."""
    requests, responses = telegram_http
    responses.extend(
        httpx.Response(200, json={"ok": True, "result": reply})
        for reply in [_TELEGRAM_CHAT, _TELEGRAM_MESSAGE, _TELEGRAM_MESSAGE, True, True, True]
    )
    tools = telegram_tools()(token=_TELEGRAM_KEY, chat_id="1234", all=True)
    success = {"status": "success"}
    assert json.loads(tools.telegram_read("get_chat")) == {
        **success,
        **_TELEGRAM_CHAT,
        "title": None,
        "username": None,
        "last_name": None,
        "description": None,
    }
    assert json.loads(tools.telegram_send("message", message="Hello")) == {**success, "message_id": 8}
    assert json.loads(tools.telegram_manage("edit", 8, text="Hi")) == {**success, "message_id": 8}
    assert json.loads(tools.telegram_manage("delete", 8)) == {**success, "deleted": True}
    assert json.loads(tools.telegram_manage("react", 8, emoji="👍")) == {**success, "message_id": 8, "emoji": "👍"}
    assert json.loads(tools.telegram_manage("pin", 8, disable_notification=True)) == {
        **success,
        "message_id": 8,
        "pinned": True,
    }
    expected: list[tuple[str, dict[str, object]]] = [
        ("getChat", {}),
        ("sendMessage", {"text": "Hello"}),
        ("editMessageText", {"message_id": 8, "text": "Hi"}),
        ("deleteMessage", {"message_id": 8}),
        ("setMessageReaction", {"message_id": 8, "reaction": [{"type": "emoji", "emoji": "👍"}]}),
        ("pinChatMessage", {"message_id": 8, "disable_notification": True}),
    ]
    for request, (method, payload) in zip(requests, expected, strict=True):
        assert (request.method, request.url.path) == ("POST", f"/bot{_TELEGRAM_KEY}/{method}")
        assert request.headers["content-type"] == "application/json"
        assert json.loads(request.content) == {"chat_id": "1234", **payload}


@pytest.mark.parametrize(
    ("reply", "expected_status"),
    [
        (True, "success"),
        (False, "error"),
        ({}, "error"),
        ({"message_id": 8}, "error"),
        ({"message_id": 8, "date": 1, "chat": {}}, "error"),
    ],
)
def test_telegram_validates_edit_result(telegram_http: _TelegramHTTP, reply: object, expected_status: str) -> None:
    """An edit cannot succeed with False or an incomplete Message object."""
    telegram_http[1].append(httpx.Response(200, json={"ok": True, "result": reply}))
    tools = telegram_tools()(token=_TELEGRAM_KEY, chat_id="1234", enable_edit_message=True)
    assert json.loads(tools.telegram_manage("edit", 8, text="Hi"))["status"] == expected_status


@pytest.mark.parametrize("action", ["delete", "react", "pin"])
def test_telegram_manage_requires_acknowledgment(
    telegram_http: _TelegramHTTP,
    action: Literal["delete", "react", "pin"],
) -> None:
    """An ok response with a false result must not report the action as successful."""
    telegram_http[1].append(httpx.Response(200, json={"ok": True, "result": False}))
    tools = telegram_tools()(token=_TELEGRAM_KEY, chat_id="1234", all=True)
    assert json.loads(tools.telegram_manage(action, 8, emoji="👍" if action == "react" else None)) == {
        "status": "error",
        "message": "Invalid Telegram API response.",
    }


@pytest.mark.parametrize("action", ["photo", "document", "video", "audio", "animation", "sticker"])
def test_telegram_uploads_media_as_multipart(
    telegram_http: _TelegramHTTP,
    action: Literal["photo", "document", "video", "audio", "animation", "sticker"],
) -> None:
    """Upload exactly one named file, preserving only the applicable optional fields."""
    requests, responses = telegram_http
    responses.append(httpx.Response(200, json={"ok": True, "result": _TELEGRAM_MESSAGE}))
    tools = telegram_tools()(token=_TELEGRAM_KEY, chat_id="1234", all=True)
    caption = None if action == "video" else ""
    result = tools.telegram_send(
        action,
        media_base64="SGVsbG8=",
        filename=r"C:\drop\report.txt ",
        caption=caption,
        title="Tune",
    )
    assert json.loads(result) == {"status": "success", "message_id": 8}
    [request] = requests
    assert (request.method, request.url.path) == ("POST", f"/bot{_TELEGRAM_KEY}/send{action.title()}")
    mime_header = f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode()
    body = BytesParser(policy=policy.default).parsebytes(mime_header + request.content)
    expected = {"chat_id": (None, b"1234"), action: ("report.txt" if action == "document" else action, b"Hello")}
    if action not in {"video", "sticker"}:
        expected["caption"] = (None, b"")
    if action == "audio":
        expected["title"] = (None, b"Tune")
    assert {
        part.get_param("name", header="content-disposition"): (part.get_filename(), part.get_payload(decode=True))
        for part in body.iter_parts()
    } == expected


@pytest.mark.parametrize("status", [200, 429])
def test_telegram_redacts_api_error_description(
    telegram_http: _TelegramHTTP,
    caplog: pytest.LogCaptureFixture,
    status: int,
) -> None:
    """Telegram masks the token in both its error result and HTTP request log."""
    error = {"ok": False, "error_code": 429, "description": f"Retry {_TELEGRAM_KEY}"}
    telegram_http[1].append(httpx.Response(status, json=error))
    tools = telegram_tools()(token=_TELEGRAM_KEY, chat_id="1234")
    with caplog.at_level(logging.INFO, logger="httpx"):
        assert json.loads(tools.telegram_send("message", message="Hello")) == {
            "status": "error",
            "message": "Telegram API error (429): Retry [REDACTED]",
        }
    [request_log] = [record.getMessage() for record in caplog.records if record.name == "httpx"]
    assert _TELEGRAM_KEY not in request_log
    assert request_log.startswith("HTTP Request: POST https://api.telegram.org/bot[REDACTED]/sendMessage ")


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (200, f"not JSON {_TELEGRAM_KEY}"),
        (200, ["raw body"]),
        (200, {"result": _TELEGRAM_MESSAGE}),
        (200, {"ok": True, "result": True}),
        (200, {"ok": True, "result": {}}),
        pytest.param(200, {"ok": True, "result": {"message_id": 8}}, id="incomplete-message"),
        pytest.param(200, {"ok": True, "result": {**_TELEGRAM_MESSAGE, "message_id": None}}, id="null-message-id"),
        (502, f"raw body {_TELEGRAM_KEY}"),
        (302, {"ok": True, "result": _TELEGRAM_MESSAGE}),
    ],
)
def test_telegram_turns_invalid_json_into_an_error_result(
    telegram_http: _TelegramHTTP,
    status: int,
    body: object,
) -> None:
    """Malformed responses and redirects cannot succeed or echo their response body."""
    requests, responses = telegram_http
    content = body if isinstance(body, str) else json.dumps(body)
    responses.append(httpx.Response(status, content=content, headers={"Location": "https://example.test/"}))
    tools = telegram_tools()(token=_TELEGRAM_KEY, chat_id="1234")
    result = tools.telegram_send("message", message="Hello")
    assert json.loads(result)["status"] == "error"
    assert _TELEGRAM_KEY not in result
    assert "raw body" not in result
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("remote_path", "quoted_path", "save"),
    [
        ("../example.txt", "%2E%2E/example.txt", True),
        (r"files/report?#\.txt", "files/report%3F%23%5C.txt", False),
    ],
)
def test_telegram_download_stays_in_configured_directory(
    telegram_http: _TelegramHTTP,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    remote_path: str,
    quoted_path: str,
    save: bool,
) -> None:
    """Files need no chat ID, stay under the bot URL and download directory, and never log the token."""
    requests, responses = telegram_http
    existing = tmp_path / "example.txt"
    existing.write_text("untouched", encoding="utf-8")
    info = {"file_path": remote_path, "file_id": "abc", "file_size": 5}
    responses.extend([httpx.Response(200, json={"ok": True, "result": info}), httpx.Response(200, content=b"Hello")])
    directory = str(tmp_path) if save else None
    tools = telegram_tools()(token=_TELEGRAM_KEY, output_directory=directory, enable_get_file=True)
    with caplog.at_level(logging.INFO, logger="httpx"):
        result = json.loads(tools.telegram_read("get_file", file_id=" abc "))
    assert [(request.method, request.url.raw_path.decode()) for request in requests] == [
        ("POST", f"/bot{_TELEGRAM_KEY}/getFile"),
        ("GET", f"/file/bot{_TELEGRAM_KEY}/{quoted_path}"),
    ]
    assert json.loads(requests[0].content) == {"file_id": "abc"}
    assert not requests[1].url.fragment
    if save:
        saved = tmp_path / result.pop("saved_filename")
        assert saved.resolve().parent == tmp_path.resolve()
        assert result.pop("local_path") == str(saved.resolve())
        assert saved.read_bytes() == b"Hello"
    else:
        assert result.pop("content_base64") == "SGVsbG8="
    assert result == {"status": "success", "file_id": "abc", "file_size": 5}
    assert existing.read_text(encoding="utf-8") == "untouched"
    assert _TELEGRAM_KEY not in caplog.text
    assert caplog.text.count("[REDACTED]") == 2


@pytest.mark.parametrize(
    ("status", "content"),
    [
        pytest.param(204, b"", id="no-content"),
        pytest.param(206, b'{"ok": true, "result": {}}', id="partial-json"),
    ],
)
def test_telegram_does_not_save_incomplete_downloads(
    telegram_http: _TelegramHTTP,
    tmp_path: Path,
    status: int,
    content: bytes,
) -> None:
    """Non-200 downloads must not save files, even when the body looks like API success."""
    requests, responses = telegram_http
    info = {"file_id": "abc", "file_path": "files/report.txt"}
    responses.extend([httpx.Response(200, json={"ok": True, "result": info}), httpx.Response(status, content=content)])
    tools = telegram_tools()(token=_TELEGRAM_KEY, output_directory=str(tmp_path), enable_get_file=True)
    assert json.loads(tools.telegram_read("get_file", file_id="abc"))["status"] == "error"
    assert [request.method for request in requests] == ["POST", "GET"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("path", [None, "", 123])
def test_telegram_skips_download_without_a_remote_path(telegram_http: _TelegramHTTP, path: object) -> None:
    """A successful getFile reply must still provide a nonempty string path."""
    requests, responses = telegram_http
    responses.append(httpx.Response(200, json={"ok": True, "result": {"file_id": "abc", "file_path": path}}))
    tools = telegram_tools()(token=_TELEGRAM_KEY, enable_get_file=True)
    assert json.loads(tools.telegram_read("get_file", file_id="abc")) == {
        "status": "error",
        "message": "File path not available",
    }
    assert len(requests) == 1


@pytest.mark.parametrize(
    "file_id_fields",
    [
        pytest.param({}, id="missing"),
        pytest.param({"file_id": ""}, id="empty"),
        pytest.param({"file_id": " \t"}, id="whitespace"),
        pytest.param({"file_id": 123}, id="non-string"),
    ],
)
def test_telegram_skips_download_without_a_valid_file_id(
    telegram_http: _TelegramHTTP,
    file_id_fields: dict[str, object],
) -> None:
    """An invalid identifier must stop the download even when a path is available."""
    requests, responses = telegram_http
    info = {"file_path": "files/report.txt", "file_unique_id": "unique", **file_id_fields}
    responses.append(httpx.Response(200, json={"ok": True, "result": info}))
    tools = telegram_tools()(token=_TELEGRAM_KEY, enable_get_file=True)
    result = json.loads(tools.telegram_read("get_file", file_id="abc"))
    assert len(requests) == 1
    assert result == {"status": "error", "message": "Invalid Telegram API response."}


@pytest.mark.parametrize("invalid", [" ", "\t", "\x00", "\x7f", "/", "\\", "?", "#", "@", "%", "\u00a0"])
def test_telegram_rejects_invalid_tokens(invalid: str) -> None:
    """Control characters, whitespace, and URL delimiters cannot be part of the token."""
    with pytest.raises(ValueError, match=r"^Invalid Telegram bot token\.$"):
        telegram_tools()(token=f"{_TELEGRAM_KEY}{invalid}")


@pytest.mark.parametrize(
    "token",
    ["123456", ":secret", "123456:", "123:abc:def", "bot123:dummy", "\u0661\u0662\u0663:secret"],
)
def test_telegram_rejects_malformed_tokens(token: str) -> None:
    """A bot token must contain an ASCII numeric ID and a secret separated by one colon."""
    with pytest.raises(ValueError, match=r"^Invalid Telegram bot token\.$"):
        telegram_tools()(token=token)


def test_telegram_preserves_validation_order(telegram_http: _TelegramHTTP) -> None:
    """Disabled/missing parameters do not require a chat, but a valid chat action does."""
    with pytest.raises(
        ValueError,
        match=r"^TELEGRAM_TOKEN not set\. Please set the TELEGRAM_TOKEN environment variable\.$",
    ):
        telegram_tools()()
    tools = telegram_tools()(token=_TELEGRAM_KEY, all=True)
    for result, message in [
        (tools.telegram_read("get_file"), "`file_id` is required for action 'get_file'."),
        (tools.telegram_send("message"), "`message` is required for action 'message'."),
        (tools.telegram_send("document", media_base64="!"), "Invalid base64 media content."),
        (tools.telegram_send("document", media_base64="SGVsbG8="), "`filename` is required for action 'document'."),
        (tools.telegram_manage("edit", 8), "`text` is required for action 'edit'."),
        (tools.telegram_manage("react", 8, emoji=" "), "`emoji` is required for action 'react'."),
    ]:
        assert json.loads(result) == {"status": "error", "message": message}
    with pytest.raises(ValueError, match=r"^chat_id is required\."):
        tools.telegram_send("message", message="")
    assert not telegram_http[0]


def test_whatsapp_enabled_actions_constrain_schema_and_send() -> None:
    """Default schemas hide opt-in actions and parameters; calls block them too."""
    tools = whatsapp_tools()(access_token=_CREDENTIAL, phone_number_id="123", recipient_waid="12025550101")
    [send] = adapt_toolkit(tools).functions
    props = send.parameters["properties"]
    assert props["action"]["enum"] == ["text", "template"]
    assert set(props) == {"action", "recipient", "text", "preview_url", "template_name", "language_code", "components"}
    assert "media_id" not in (send.description or "")
    with patch.object(httpx, "post") as post:
        assert "disabled" in tools.whatsapp_send("image", media_id="example")
        post.assert_not_called()
        post.return_value = httpx.Response(
            200,
            json={"messages": [{"id": "wamid.example"}]},
            request=httpx.Request("POST", "https://graph.facebook.com"),
        )
        assert json.loads(tools.whatsapp_send("text", text="Ready"))["message_id"] == "wamid.example"
        assert post.call_args.kwargs["json"]["to"] == "12025550101"


def test_whatsapp_removes_a_reaction_with_empty_emoji() -> None:
    """WhatsApp uses an empty emoji, distinct from a missing one, to remove a reaction."""
    tools = whatsapp_tools()(
        access_token=_CREDENTIAL,
        phone_number_id="123",
        recipient_waid="12025550101",
        enable_send_reaction=True,
    )
    response = httpx.Response(200, json={}, request=httpx.Request("POST", "https://graph.facebook.com"))
    with patch.object(httpx, "post", return_value=response) as post:
        result = tools.whatsapp_send("reaction", message_id="wamid.example", emoji="")
    assert json.loads(result)["ok"] is True
    assert post.call_args.kwargs["json"]["reaction"] == {"message_id": "wamid.example", "emoji": ""}


def test_webex_read_and_send_use_separate_functions() -> None:
    """Listing room IDs does not send a message."""
    pytest.importorskip("webexpythonsdk")
    with patch("webexpythonsdk.WebexAPI") as api:
        api.return_value.rooms.list.return_value = [
            SimpleNamespace(id="room-id", title="Example", type="group", isPublic=False, isReadOnly=False),
        ]
        tools = webex_tools()(access_token=_CREDENTIAL)
        assert json.loads(tools.webex_read())["rooms"][0]["id"] == "room-id"
        api.return_value.messages.create.assert_not_called()
        api.return_value.messages.create.return_value = SimpleNamespace(json_data={"id": "message-id"})
        assert json.loads(tools.webex_send("room-id", "Ready"))["id"] == "message-id"
        api.return_value.messages.create.assert_called_once_with(roomId="room-id", text="Ready")


@pytest.mark.parametrize("expires_in", [3600, None])
def test_zoom_mints_private_token_and_reuses_it_for_meetings(expires_in: int | None) -> None:
    """Zoom OAuth never appears as a callable or in a successful tool result."""
    tools = zoom_tools()("account-id", "client-id", "fake-secret")
    hosts: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.path == "/oauth/token":
            assert request.headers["Authorization"].startswith("Basic ")
            assert b"account_id=account-id" in request.content
            return httpx.Response(200, json={"access_token": "fake-zoom-bearer", "expires_in": expires_in})
        assert request.headers["Authorization"] == "Bearer fake-zoom-bearer"
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(200, json={"id": 12, "topic": "Review", "access_token": "fake-zoom-bearer"})

    with (
        httpx.Client(transport=httpx.MockTransport(handle)) as client,
        patch.object(httpx, "post", client.post),
        patch.object(httpx, "request", client.request),
    ):
        meeting = tools.zoom_read("get_meeting", meeting_id="12")
        deleted = tools.zoom_manage("delete_meeting", meeting_id="12")
    assert json.loads(meeting)["topic"] == "Review"
    assert json.loads(deleted)["meeting_id"] == "12"
    assert "fake-zoom-bearer" not in meeting + deleted
    assert hosts == ["zoom.us", "api.zoom.us", "api.zoom.us"]
    assert set(tools.functions) == {"zoom_read", "zoom_manage"}


def test_zoom_list_accepts_and_sends_previous_meetings_filter() -> None:
    """Zoom's exact previous-meetings filter survives schema validation and reaches the API."""
    tools = zoom_tools()("account-id", "client-id", _CREDENTIAL)
    read = next(function for function in adapt_toolkit(tools).functions if function.name == "zoom_read")
    assert "previous_meetings" in read.parameters["properties"]["meeting_type"]["enum"]

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth/token":
            return httpx.Response(200, json={"access_token": "fake-zoom-bearer", "expires_in": 3600})
        assert request.url.path == "/v2/users/me/meetings"
        assert request.url.params["type"] == "previous_meetings"
        return httpx.Response(200, json={"meetings": [{"id": 12}]})

    with (
        httpx.Client(transport=httpx.MockTransport(handle)) as client,
        patch.object(httpx, "post", client.post),
        patch.object(httpx, "request", client.request),
    ):
        result = read.entrypoint(action="list_meetings", meeting_type="previous_meetings")
    assert json.loads(result)["meetings"] == [{"id": 12}]


def test_x_acknowledges_post_and_direct_message() -> None:
    """X reports successful writes without a second API call to look up the sender."""
    pytest.importorskip("tweepy")
    with patch("tweepy.Client") as api:
        api.return_value.create_tweet.return_value = SimpleNamespace(data={"id": "5"})
        api.return_value.create_direct_message.return_value = SimpleNamespace(data={"dm_event_id": "8"})
        tools = x_tools()()
        assert json.loads(tools.x_write("create_post", text="Ready"))["url"].endswith("/5")
        assert json.loads(tools.x_write("send_dm", text="Ready", recipient="42"))["dm_id"] == "8"
    api.return_value.get_me.assert_not_called()
    api.return_value.create_direct_message.assert_called_once_with(participant_id="42", text="Ready")


def test_x_sends_dm_by_username_without_app_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Username lookup and sending both work with OAuth user credentials alone."""
    pytest.importorskip("tweepy")
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    with patch("tweepy.Client") as api:
        api.return_value.get_user.return_value = SimpleNamespace(data=SimpleNamespace(id=42))
        api.return_value.create_direct_message.return_value = SimpleNamespace(data={"dm_event_id": "8"})
        tools = x_tools()(
            consumer_key=_CREDENTIAL,
            consumer_secret=_CREDENTIAL,
            access_token=_CREDENTIAL,
            access_token_secret=_CREDENTIAL,
        )
        result = json.loads(tools.x_write("send_dm", text="Ready", recipient="example"))
    assert api.call_args.kwargs["bearer_token"] is None
    api.return_value.get_user.assert_called_once_with(username="example", user_auth=True)
    api.return_value.create_direct_message.assert_called_once_with(participant_id=42, text="Ready")
    assert result["dm_id"] == "8"


def test_x_home_timeline_requests_author_ids() -> None:
    """Ask X for the author IDs that the timeline includes in its result."""
    pytest.importorskip("tweepy")
    with patch("tweepy.Client") as api:
        api.return_value.get_home_timeline.return_value = SimpleNamespace(
            data=[SimpleNamespace(id=5, text="Ready", created_at=None, author_id=42)],
        )
        result = json.loads(x_tools()().x_read("get_home_timeline"))
    api.return_value.get_home_timeline.assert_called_once_with(max_results=10, tweet_fields=["created_at", "author_id"])
    assert result["home_timeline"][0]["author_id"] == 42
