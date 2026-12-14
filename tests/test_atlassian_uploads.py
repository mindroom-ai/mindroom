"""Multipart attachment uploads through the pinned Atlassian Cloud gateway."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from email import policy
from email.parser import BytesParser
from itertools import count
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

import httpx
import httpx2
import nio
import pytest

from mindroom.attachments.storage import register_bytes_attachment
from mindroom.config.approval import ToolApprovalConfig
from mindroom.config.models import ToolConfigEntry
from mindroom.constants import ATTACHMENT_IDS_KEY, RETAINED_MEDIA_MAX_BYTES
from mindroom.custom_tools import atlassian as atlassian_module
from mindroom.custom_tools import atlassian_client
from mindroom.custom_tools.atlassian import AtlassianTools
from mindroom.event_journal.approval_calls import CallKey
from mindroom.final_delivery import Completed
from mindroom.matrix.runtime_media import RuntimeEncryptedMediaAttachment
from mindroom.oauth import atlassian_sites
from mindroom.oauth.atlassian import atlassian_oauth_provider
from mindroom.oauth.credential_lifecycle import oauth_credentials_usable
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.runtime_context import register_tool_runtime_media_attachment, tool_runtime_context
from tests.approval_continuation_helpers import resumed_approval
from tests.atlassian_test_support import (
    CLOUD_ID,
    OTHER_CLOUD_ID,
    OTHER_SITE_URL,
    SITE_URL,
    FakeGateway,
    bearer,
    gateway_url,
    grant,
    publish_grant,
    runtime_paths,
    save_client_config,
    site,
    tool_context,
    worker_target,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.oauth_test_utils import serve_token_endpoint
from tests.response_runner_helpers import _bot, _plain_request, _target
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.attachments.storage import AttachmentRecord
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.event_journal.approval_store import ApprovalStore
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


async def test_original_grant_still_works_except_for_confluence_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing Atlassian sign-ins and Agent Keys do not need the optional upload scope."""
    paths = runtime_paths(tmp_path)
    manager = save_client_config(paths)
    provider = atlassian_oauth_provider()
    scopes = list(provider.required_scopes)
    assert oauth_credentials_usable(provider, paths, grant(TOKEN, provider, scopes=scopes))
    publish_grant(provider, manager, TOKEN, scopes=scopes)
    gateway = FakeGateway(sites_by_token={TOKEN: [site(scopes=scopes)]}).install(monkeypatch)
    tool = AtlassianTools(runtime_paths=paths, credentials_manager=manager, worker_target=worker_target())
    context = tool_context(paths, tmp_path / "storage")
    _stored_attachment(context)
    context = replace(context, attachment_ids=(ATTACHMENT_ID,))
    gateway.route("GET", gateway_url("jira", "/rest/api/3/issue/PROJ-1"), {"key": "PROJ-1"})
    gateway.route("POST", gateway_url("jira", "/rest/api/3/issue"), {"key": "PROJ-2"})
    gateway.route("POST", JIRA_URL, [{"id": "7"}])
    gateway.route("GET", gateway_url("confluence", "/wiki/rest/api/search"), {"results": []})
    gateway.route("GET", gateway_url("confluence", "/wiki/api/v2/spaces"), {"results": [{"key": "DOCS", "id": "1"}]})
    gateway.route("POST", gateway_url("confluence", "/wiki/api/v2/pages"), {"id": "123"})
    gateway.route("PUT", gateway_url("confluence", "/wiki/api/v2/pages/123"), {"id": "123"})
    gateway.route("POST", gateway_url("confluence", "/wiki/api/v2/footer-comments"), {"id": "456"})

    results = [
        json.loads(await tool.jira_read(action="get", issue_key="PROJ-1")),
        json.loads(await tool.jira_write(action="create", project_key="PROJ", summary="A task")),
        await _upload(tool, context, "jira"),
        json.loads(await tool.confluence_read(action="search", cql="type = page")),
        json.loads(
            await tool.confluence_write(action="create", space_key="DOCS", title="Page", body_storage="<p>x</p>"),
        ),
        json.loads(
            await tool.confluence_write(
                action="update",
                page_id="123",
                title="Page",
                body_storage="<p>y</p>",
                version_number=2,
            ),
        ),
        json.loads(await tool.confluence_write(action="comment", page_id="123", body_storage="<p>z</p>")),
    ]
    assert all(result["status"] == "ok" for result in results), results
    gateway.requests.clear()
    # Even an access token due for refresh does not contact Atlassian if its grant lacks the upload scope.
    publish_grant(provider, manager, TOKEN, scopes=scopes, expires_at=1.0)
    refreshes = serve_token_endpoint(monkeypatch, [])
    result = await _upload(tool, context, "confluence")
    assert result["oauth_connection_required"] is True
    assert result["reason"] == "missing_write_scope"
    assert "Confluence attachment uploads" in result["error"]
    assert parse_qs(urlsplit(result["connect_url"]).query)["include_optional_scopes"] == ["true"]
    assert not gateway.requests
    assert not refreshes


@pytest.mark.parametrize("reason", [None, "refresh_rejected", "access_rejected"])
async def test_confluence_upload_connect_links_request_optional_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reason: str | None,
) -> None:
    """Initial and replacement sign-ins from an upload request its scope in one flow."""
    paths = runtime_paths(tmp_path)
    manager = save_client_config(paths)
    tool = AtlassianTools(runtime_paths=paths, credentials_manager=manager, worker_target=worker_target())
    gateway = FakeGateway(sites_by_token={TOKEN: [site()]}).install(monkeypatch)
    if reason == "refresh_rejected":
        publish_grant(atlassian_oauth_provider(), manager, TOKEN, expires_at=1.0)
        serve_token_endpoint(monkeypatch, [httpx2.Response(400, json={"error": "invalid_grant"})])
    if reason == "access_rejected":
        publish_grant(atlassian_oauth_provider(), manager, TOKEN)
        gateway.route("POST", CONFLUENCE_URL, lambda _: httpx.Response(401))
    context = tool_context(paths, tmp_path / "storage")
    _stored_attachment(context)
    result = await _upload(tool, replace(context, attachment_ids=(ATTACHMENT_ID,)), "confluence")

    assert result["oauth_connection_required"] is True
    assert result.get("reason") == reason
    assert parse_qs(urlsplit(result["connect_url"]).query)["include_optional_scopes"] == ["true"]


@pytest.mark.parametrize(
    ("status", "replace_existing", "code", "hint"),
    [
        (400, False, "invalid_request", "different filename or set replace=True"),
        (400, True, "invalid_request", "Atlassian rejected the request."),
        (404, False, "not_found", "the site's attachment size limit"),
        (404, True, "not_found", "the site's attachment size limit"),
    ],
)
async def test_confluence_upload_reports_safe_endpoint_specific_errors(
    upload_setup: UploadSetup,
    status: int,
    replace_existing: bool,
    code: str,
    hint: str,
) -> None:
    """Give remediation for Confluence's upload failures without exposing provider messages."""
    tool, gateway, context = upload_setup
    gateway.route(
        "PUT" if replace_existing else "POST",
        CONFLUENCE_URL,
        lambda _: httpx.Response(status, json={"message": f"Echoed {TOKEN}"}),
    )
    _stored_attachment(context)
    result = await _upload(
        tool,
        replace(context, attachment_ids=(ATTACHMENT_ID,)),
        "confluence",
        replace=replace_existing,
    )
    assert (result["code"], result["status_code"]) == (code, status)
    assert hint in result["message"]
    assert TOKEN not in json.dumps(result)
    assert "messages" not in result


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
            monkeypatch.setattr(atlassian_sites, "MAX_JSON_RESPONSE_BYTES", 8)
        return httpx.Response(200, content=chunks())

    gateway.route("POST", JIRA_URL, respond)
    record = _stored_attachment(context)
    result = await _upload(tool, replace(context, attachment_ids=(record.attachment_id,)), "jira")
    assert result["code"] == code
    assert TOKEN not in json.dumps(result)


async def _add_unrestorable_ids() -> None:
    """Put foreign files and an ephemeral handle in the active turn to test resume's filtering."""
    context = get_tool_runtime_context()
    assert context is not None
    assert context.runtime_attachment_ids == [ATTACHMENT_ID]
    assert context.storage_path is not None
    for aid, room_id, thread_id in (
        ("att_foreign_room", "!unrelated:localhost", context.resolved_thread_id),
        ("att_foreign_thread", context.room_id, "$unrelated"),
    ):
        assert (
            register_bytes_attachment(
                context.storage_path,
                PAYLOAD,
                kind="file",
                mime_type="application/pdf",
                attachment_id=aid,
                filename="unrelated.pdf",
                room_id=room_id,
                thread_id=thread_id,
                sender=context.requester_id,
            )
            is not None
        )
        context.runtime_attachment_ids.append(aid)
    register_tool_runtime_media_attachment(
        context,
        RuntimeEncryptedMediaAttachment(
            "att_ephemeral",
            "report.pdf",
            "mxc://matrix.example.org/file",
            "key",
            "iv",
            "sha256",
            "application/pdf",
            1,
        ),
    )


async def test_approved_confluence_upload_keeps_a_file_downloaded_earlier_in_the_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native pause/approve/resume uploads the retained file but does not advertise it as reply metadata."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    target = _target()
    request = _plain_request(target)
    client = runner.locked.client()
    sent = count(1)
    client.room_send.side_effect = lambda **_kwargs: nio.RoomSendResponse(
        event_id=f"$sent-{next(sent)}",
        room_id=target.room_id,
    )

    async def publish_cards(
        continuation: ApprovalContinuation,
        _plan: object,
        *,
        store: ApprovalStore,
        **_kwargs: object,
    ) -> None:
        # The card transport is out of scope; activate the real journal generation before approving it.
        assert (
            await store.activate_approval_continuation(
                continuation.approval_id,
                expected_generation=continuation.generation,
            )
            is not None
        )

    monkeypatch.setattr("mindroom.approval.response._publish_cards", publish_cards)
    config = runner.deps.runtime.config
    config.agents["general"].tools = [ToolConfigEntry(name="atlassian", defer=True)]
    config.background_tool_jobs.enabled = False
    config.tool_approval = ToolApprovalConfig.model_validate(
        {
            "rules": [{"match": "confluence_write", "action": "require_approval"}],
        },
    )
    assert request.user_id is not None
    publish_grant(
        atlassian_oauth_provider(),
        save_client_config(bot.runtime_paths),
        TOKEN,
        requester_id=request.user_id,
    )
    gateway = FakeGateway(sites_by_token={TOKEN: [site()]}).install(monkeypatch)
    download_url = f"{CONFLUENCE_URL}/att456/download"

    async def download_body() -> AsyncIterator[bytes]:
        yield PAYLOAD

    gateway.route(
        "GET",
        download_url,
        lambda _: httpx.Response(
            200,
            content=download_body(),
            headers={
                "Content-Type": "application/pdf",
                "Content-Disposition": 'attachment; filename="Report.pdf"',
            },
        ),
    )
    gateway.route("POST", CONFLUENCE_URL, {"results": [{"id": "att789"}]})
    monkeypatch.setattr(atlassian_module, "uuid4", lambda: UUID(hex="0123456789abcdef" * 2))

    model = ScriptedModel(
        [
            calls(
                tool_call(
                    "call_tool",
                    "download",
                    name="confluence_read",
                    arguments={
                        "action": "download_attachment",
                        "page_id": "123",
                        "attachment_id": "att456",
                    },
                ),
            ),
            [
                Await(_add_unrestorable_ids),
                *calls(
                    tool_call(
                        "call_tool",
                        "upload",
                        name="confluence_write",
                        arguments={
                            "action": "upload_attachment",
                            "page_id": "123",
                            "attachment_id": ATTACHMENT_ID,
                        },
                    ),
                ),
            ],
            answer("Uploaded the report."),
        ],
    )
    install_model_providers(monkeypatch, {"default": model})

    await runner.generate_response(request)
    store = runner.deps.approval_store
    paused = await store.approval_continuation_for_source(request.response_envelope.source_event_id)
    assert paused is not None
    assert paused.state == "waiting"
    assert paused.runtime_attachment_ids == (ATTACHMENT_ID, "att_foreign_room", "att_foreign_thread")
    assert paused.attachment_ids == ()
    assert [str(sent.url) for sent in gateway.product_requests()] == [download_url]
    incoming, runtime_ids, _parents = await runner.approvals._resume_fork_attachments(paused, target=target)
    assert incoming == ()
    assert runtime_ids == (ATTACHMENT_ID,)

    [call] = paused.calls
    approved = await store.resolve_approval_call(
        CallKey(paused.approval_id, paused.generation, call.tool_call_id),
        requested_status="approved",
        reason=None,
    )
    assert approved.recorded
    async with resumed_approval(bot, paused) as claimed:
        outcome = await runner.approvals._run_claimed_approval_lifecycle(claimed, target=target)
    assert isinstance(outcome, Completed), outcome
    uploaded = gateway.product_requests()[-1]
    assert str(uploaded.url) == CONFLUENCE_URL
    assert _multipart(uploaded, csrf_header="nocheck")["file"] == ("Report.pdf", "application/pdf", None, PAYLOAD)
    contents = [sent.kwargs["content"] for sent in client.room_send.await_args_list]
    [final] = [
        content["m.new_content"]
        for content in contents
        if content.get("m.new_content", {})
        .get("body", "")
        .endswith(
            "Uploaded the report.",
        )
    ]
    assert ATTACHMENT_IDS_KEY not in final
