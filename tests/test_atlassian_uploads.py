"""Multipart attachment uploads through the pinned Atlassian Cloud gateway."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from email import policy
from email.parser import BytesParser
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from mindroom.attachments.storage import register_bytes_attachment
from mindroom.constants import RETAINED_MEDIA_MAX_BYTES
from mindroom.custom_tools import atlassian_client
from mindroom.custom_tools.atlassian import AtlassianTools
from mindroom.matrix.runtime_media import RuntimeEncryptedMediaAttachment
from mindroom.oauth.atlassian import atlassian_oauth_provider
from mindroom.tool_system.runtime_context import register_tool_runtime_media_attachment, tool_runtime_context
from tests.atlassian_test_support import (
    CLOUD_ID,
    OTHER_CLOUD_ID,
    OTHER_SITE_URL,
    SITE_URL,
    FakeGateway,
    bearer,
    gateway_url,
    publish_grant,
    runtime_paths,
    save_client_config,
    site,
    tool_context,
    worker_target,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.attachments.storage import AttachmentRecord
    from mindroom.oauth.atlassian import AtlassianProduct
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

type UploadSetup = tuple[AtlassianTools, FakeGateway, ToolRuntimeContext]

pytestmark = pytest.mark.asyncio

TOKEN = "alice-access-token"  # noqa: S105
ATTACHMENT_ID = "att_0123456789abcdef"
PAYLOAD = b"%PDF-1.7\x00\xff\r\n"
JIRA_URL = gateway_url("jira", "/rest/api/3/issue/PROJ-1/attachments")
CONFLUENCE_URL = gateway_url("confluence", "/wiki/rest/api/content/123/child/attachment")


@pytest.fixture
def upload_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> UploadSetup:
    """Connect a requester to a pinned site and provide a turn with attachment storage."""
    paths = runtime_paths(tmp_path)
    manager = save_client_config(paths)
    publish_grant(atlassian_oauth_provider(), manager, TOKEN)
    gateway = FakeGateway(sites_by_token={TOKEN: [site(OTHER_CLOUD_ID, OTHER_SITE_URL), site()]}).install(monkeypatch)
    tool = AtlassianTools(
        runtime_paths=paths,
        credentials_manager=manager,
        worker_target=worker_target(),
        cloud_id=CLOUD_ID,
    )
    return tool, gateway, tool_context(paths, tmp_path / "storage")


def _stored_attachment(context: ToolRuntimeContext, *, filename: str = "../Report.pdf") -> AttachmentRecord:
    assert context.storage_path is not None
    record = register_bytes_attachment(
        context.storage_path,
        PAYLOAD,
        kind="file",
        mime_type="application/octet-stream",
        attachment_id=ATTACHMENT_ID,
        filename=filename,
        room_id=context.room_id,
        thread_id=context.resolved_thread_id,
        sender=context.requester_id,
    )
    assert record is not None
    return record


async def _upload(
    tool: AtlassianTools,
    context: ToolRuntimeContext | None,
    product: AtlassianProduct,
    **kwargs: object,
) -> dict[str, Any]:
    target = {"issue_key": "proj-1"} if product == "jira" else {"page_id": "123"}
    args = {"action": "upload_attachment", "attachment_id": ATTACHMENT_ID, **target, **kwargs}
    with tool_runtime_context(context):
        return json.loads(await tool.functions[f"{product}_write"](**args))


def _multipart(request: httpx.Request, *, csrf_header: str) -> dict[str, tuple[str | None, str, str | None, bytes]]:
    assert bearer(request) == TOKEN
    assert request.headers["X-Atlassian-Token"] == csrf_header
    assert request.headers["content-type"].startswith("multipart/form-data; boundary=")
    assert request.extensions["timeout"] == {"connect": 20.0, "read": 60.0, "write": 120.0, "pool": 20.0}
    header = request.headers["content-type"].encode("ascii")
    message = BytesParser(policy=policy.default).parsebytes(b"Content-Type: " + header + b"\r\n\r\n" + request.content)
    parts = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        payload = part.get_payload(decode=True)
        assert isinstance(name, str)
        assert isinstance(payload, bytes)
        parts[name] = (part.get_filename(), part.get_content_type(), part.get_content_charset(), payload)
    return parts


@pytest.mark.parametrize("replace_existing", [False, True])
async def test_confluence_upload(upload_setup: UploadSetup, replace_existing: bool) -> None:
    """Create or replace with the expected method, CSRF header, file bytes, and optional comment."""
    tool, gateway, context = upload_setup
    filename = "Updated.pdf" if replace_existing else "Report.pdf"
    version = 2 if replace_existing else 1
    comment = "Mise à jour" if replace_existing else None
    attachment = {
        "id": "att456",
        "title": filename,
        "extensions": {"mediaType": "application/pdf", "fileSize": len(PAYLOAD), "comment": comment},
        "version": {"number": version, "when": "2026-11-29T00:00:00Z"},
    }
    gateway.route("PUT" if replace_existing else "POST", CONFLUENCE_URL, {"results": [attachment]})
    record = _stored_attachment(context)
    overrides = {"replace": True, "filename": "C:\\ignored\\.Up\x00dated.pdf", "comment": comment}
    context = replace(context, attachment_ids=(record.attachment_id,))
    result = await _upload(tool, context, "confluence", **(overrides if replace_existing else {}))

    assert (result["status"], result["page_id"]) == ("ok", "123")
    assert result["attachment"] == {
        "id": "att456",
        "title": filename,
        "media_type": "application/pdf",
        "file_size": len(PAYLOAD),
        "comment": comment,
        "version": version,
        "updated": "2026-11-29T00:00:00Z",
    }
    (request,) = gateway.product_requests()
    parts = {
        "file": (filename, "application/pdf", None, PAYLOAD),
        "minorEdit": (None, "text/plain", "utf-8", b"false"),
    }
    if comment:
        parts["comment"] = (None, "text/plain", "utf-8", comment.encode())
    assert _multipart(request, csrf_header="nocheck") == parts


@pytest.mark.parametrize("filename_override", [None, "../.named\x00.pdf"])
async def test_jira_upload(upload_setup: UploadSetup, filename_override: str | None) -> None:
    """Return a compact issue/attachment reference, using the ID if the stored name sanitizes to empty."""
    tool, gateway, context = upload_setup
    record = _stored_attachment(context, filename="../...")
    filename = "named.pdf" if filename_override else record.attachment_id
    mime_type = "application/pdf" if filename_override else "application/octet-stream"
    attachment = {
        "id": "789",
        "filename": filename,
        "mimeType": mime_type,
        "size": len(PAYLOAD),
        "created": "2026-11-29",
        "content": "https://other.example.org/attachment/789",
    }
    gateway.route("POST", JIRA_URL, [attachment])
    context = replace(context, runtime_attachment_ids=[record.attachment_id])
    result = await _upload(tool, context, "jira", filename=filename_override)

    assert result["status"] == "ok"
    assert result["issue"] == {"key": "PROJ-1", "id": None, "url": f"{SITE_URL}/browse/PROJ-1"}
    assert result["attachment"] == {
        "id": "789",
        "filename": filename,
        "mime_type": mime_type,
        "size_bytes": len(PAYLOAD),
        "created": "2026-11-29",
    }
    (request,) = gateway.product_requests()
    assert _multipart(request, csrf_header="no-check") == {"file": (filename, mime_type, None, PAYLOAD)}


@pytest.mark.parametrize(
    ("product", "arguments", "field"),
    [
        ("jira", {"issue_key": "PROJ-1/2"}, "issue_key"),
        ("confluence", {"page_id": "12/3"}, "page_id"),
        ("jira", {"attachment_id": " "}, "attachment_id"),
        ("confluence", {"attachment_id": None}, "attachment_id"),
        ("jira", {"filename": "../..."}, "filename"),
        ("confluence", {"filename": "../\x00"}, "filename"),
        ("confluence", {"comment": "  "}, "comment"),
        ("confluence", {"replace": 1}, "replace"),
        ("jira", {"summary": "not for uploads"}, "summary"),
        ("confluence", {"body_storage": "<p>not for uploads</p>"}, "body_storage"),
        ("confluence", {"action": "comment", "comment": "wrong field", "body_storage": "<p>OK</p>"}, "comment"),
    ],
)
async def test_upload_arguments_are_validated_before_auth(
    upload_setup: UploadSetup,
    product: AtlassianProduct,
    arguments: dict[str, object],
    field: str,
) -> None:
    """Bad arguments fail even before checking attachment context or looking up the Atlassian site."""
    tool, gateway, _context = upload_setup
    result = await _upload(tool, None, product, **arguments)
    assert result["code"] == "invalid_argument"
    assert field in result["message"]
    assert not gateway.requests


@pytest.mark.parametrize(
    "arguments",
    [
        {"action": "create", "space_key": "DOCS", "title": "Notes"},
        {"action": "update", "page_id": "123", "title": "Notes", "version_number": 2},
        {"action": "comment", "page_id": "123"},
    ],
)
async def test_confluence_non_upload_writes_still_require_body_storage(
    upload_setup: UploadSetup,
    arguments: dict[str, Any],
) -> None:
    """The now-optional schema field is still required at runtime for the three page write actions."""
    tool, gateway, _context = upload_setup
    result = json.loads(await tool.confluence_write(**arguments))
    assert result["code"] == "invalid_argument"
    assert "body_storage" in result["message"]
    assert not gateway.requests


@pytest.mark.parametrize("product", ["jira", "confluence"])
@pytest.mark.parametrize("with_context", [False, True])
async def test_upload_requires_storage_before_auth(
    upload_setup: UploadSetup,
    product: AtlassianProduct,
    with_context: bool,
) -> None:
    """An absent turn or missing attachment storage prevents even site discovery."""
    tool, gateway, context = upload_setup
    result = await _upload(tool, replace(context, storage_path=None) if with_context else None, product)
    assert result["code"] == "attachment_context_unavailable"
    assert not gateway.requests


@pytest.mark.parametrize("product", ["jira", "confluence"])
@pytest.mark.parametrize("source", ["outside_context", "ephemeral", "missing_metadata", "missing_file", "oversized"])
async def test_upload_rejects_unreadable_or_oversized_sources(
    upload_setup: UploadSetup,
    product: AtlassianProduct,
    source: str,
) -> None:
    """Only a context-authorized, retained file within the byte cap can become a multipart body."""
    tool, gateway, context = upload_setup
    if source == "ephemeral":
        register_tool_runtime_media_attachment(
            context,
            RuntimeEncryptedMediaAttachment(
                ATTACHMENT_ID,
                "report.pdf",
                "mxc://matrix.example.org/file",
                "key",
                "iv",
                "sha256",
                "application/pdf",
                1,
            ),
        )
    else:
        if source != "outside_context":
            context = replace(context, attachment_ids=(ATTACHMENT_ID,))
        if source != "missing_metadata":
            record = _stored_attachment(context)
            if source == "missing_file":
                record.local_path.unlink()
            if source == "oversized":
                with record.local_path.open("r+b") as attachment:
                    attachment.truncate(RETAINED_MEDIA_MAX_BYTES + 1)

    result = await _upload(tool, context, product)
    assert not gateway.product_requests()
    if source == "oversized":
        assert (result["code"], result["max_bytes"]) == ("attachment_too_large", RETAINED_MEDIA_MAX_BYTES)
    else:
        assert result["code"] == "attachment_unavailable"


@pytest.mark.parametrize(
    ("product", "url", "body"),
    [
        ("jira", JIRA_URL, {"results": [{"id": "789"}]}),
        ("jira", JIRA_URL, []),
        ("jira", JIRA_URL, [None]),
        ("confluence", CONFLUENCE_URL, [{"id": "att456"}]),
        ("confluence", CONFLUENCE_URL, {"results": []}),
        ("confluence", CONFLUENCE_URL, {"results": [{"id": "att456"}, None]}),
    ],
)
async def test_upload_rejects_invalid_response_shape(
    upload_setup: UploadSetup,
    product: AtlassianProduct,
    url: str,
    body: dict[str, Any] | list[Any],
) -> None:
    """A malformed JSON shape is not a successful upload receipt."""
    tool, gateway, context = upload_setup
    gateway.route("POST", url, body)
    record = _stored_attachment(context)
    result = await _upload(tool, replace(context, attachment_ids=(record.attachment_id,)), product)
    assert result["code"] == "invalid_response"


@pytest.mark.parametrize(
    ("status", "code"),
    [(401, "scope_mismatch"), (413, "request_too_large"), (307, "atlassian_error")],
)
async def test_upload_http_errors_are_safe_and_never_follow_redirects(
    upload_setup: UploadSetup,
    status: int,
    code: str,
) -> None:
    """Upload failures report stable codes without leaking tokens, echoed bodies, or redirect locations."""
    tool, gateway, context = upload_setup
    redirect = "https://untrusted.example.org/location"
    gateway.route(
        "POST",
        JIRA_URL,
        lambda _: httpx.Response(
            status,
            headers={"Location": redirect},
            json={"message": f"scope does not match {TOKEN} {redirect}"},
        ),
    )
    record = _stored_attachment(context)
    result = await _upload(tool, replace(context, attachment_ids=(record.attachment_id,)), "jira")
    assert (result["code"], result["status_code"]) == (code, status)
    rendered = json.dumps(result)
    assert TOKEN not in rendered
    assert redirect not in rendered
    assert "messages" not in result
    assert "oauth_connection_required" not in result
    assert len(gateway.product_requests()) == 1


@pytest.mark.parametrize(
    ("mode", "code"),
    [
        ("deadline", "request_timeout"),
        ("write_timeout", "request_timeout"),
        ("transport", "request_failed"),
        ("too_large", "response_too_large"),
    ],
)
async def test_upload_bounds_response_time_and_size(
    upload_setup: UploadSetup,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    code: str,
) -> None:
    """The total deadline covers the body, and transport errors never expose the exception message."""
    tool, gateway, context = upload_setup
    if mode == "deadline":
        monkeypatch.setattr(atlassian_client, "_UPLOAD_DEADLINE_SECONDS", 0.01)

    async def chunks() -> AsyncIterator[bytes]:
        if mode == "deadline":
            await asyncio.Event().wait()
        yield b'[{"id":"789"}]'

    def respond(_request: httpx.Request) -> httpx.Response:
        if mode == "write_timeout":
            raise httpx.WriteTimeout(TOKEN)
        if mode == "transport":
            raise httpx.ReadError(TOKEN)
        if mode == "too_large":
            monkeypatch.setattr(atlassian_client, "_MAX_JSON_RESPONSE_BYTES", 8)
        return httpx.Response(200, content=chunks())

    gateway.route("POST", JIRA_URL, respond)
    record = _stored_attachment(context)
    result = await _upload(tool, replace(context, attachment_ids=(record.attachment_id,)), "jira")
    assert result["code"] == code
    assert TOKEN not in json.dumps(result)
