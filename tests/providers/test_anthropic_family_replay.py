"""Stored Claude history replays as a valid request: media within the limits, citations, tool order, compaction."""

from __future__ import annotations

import base64
import codecs
import copy
import json
from dataclasses import replace
from datetime import UTC, datetime
from itertools import takewhile
from typing import TYPE_CHECKING, Any

import pytest
from structlog.testing import capture_logs

from mindroom.attachments.media import attachment_records_to_media
from mindroom.attachments.storage import AttachmentRecord
from mindroom.history.native import restore_native_history
from mindroom.history.request_size import RequestSizer
from mindroom.history.types import ScopeSummary
from mindroom.llm.media import File, Image
from mindroom.llm.messages import Message
from mindroom.llm.provider import DeferredTools, ModelRequest, ToolSpec, TurnCompleted, UsageReported
from mindroom.llm.usage import TokenCounts
from mindroom.model_defaults import ANTHROPIC_OPENROUTER_BASE_URL
from mindroom.model_usage import ContextTokens, metrics_context_tokens
from mindroom.providers.anthropic import prompt_cache
from mindroom.providers.anthropic.native_compaction import COMPACTION_BETA, native_replay_messages_for_route
from mindroom.providers.anthropic.stored_turns import replayed_blocks
from tests.history_helpers import _completed_run, _session, record_native_checkpoint, stamp_request_identity
from tests.providers.anthropic_family_support import (
    claude_events,
    claude_message,
    claude_turn,
    native_settings,
    route_provider,
    sse_reply,
)
from tests.providers.golden_support import Wire, claude_stream_events, sse_response
from tests.providers.openai_family_support import responses_adapter

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.providers.anthropic.messages import ClaudeProvider

_CLAUDE_ROUTES = ("anthropic", "vertexai_claude", "bedrock_claude")
_PDF = b"%PDF-1.4\n%fake report\n"
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
)
_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
_WEBP = b"RIFF\x1a\x00\x00\x00WEBPVP8L\x0d\x00\x00\x00/\x00\x00\x00\x10\x07\x10\x11\x11\x88\x88\xfe\x07\x00"
_UNSUPPORTED_FILES = {
    "deck.pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "sheet.xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "bundle.zip": "application/zip",
    "network.vsdx": "application/vnd.ms-visio.drawing.main+xml",
}
_CHECKPOINT = {"type": "compaction", "content": "Launch port 4321.", "encrypted_content": "opaque"}
_TEXT = {"type": "text", "text": "Ready"}
_POLICY = {"edits": [{"type": "compact_20260112", "instructions": "Keep launch facts."}]}


def _user_blocks(body: dict[str, Any], index: int = 0) -> list[dict[str, Any]]:
    """Return one user turn's blocks without prompt-cache markers."""
    users = [message for message in body["messages"] if message["role"] == "user"]
    return [{key: value for key, value in block.items() if key != "cache_control"} for block in users[index]["content"]]


def _notes(blocks: list[dict[str, Any]]) -> list[str]:
    return [block["text"] for block in blocks if block["type"] == "text" and "not sent inline" in block["text"]]


async def _sent(provider: ClaudeProvider, wire: Wire, messages: list[Message], **request: Any) -> dict[str, Any]:  # noqa: ANN401
    """Send one request and return its wire body."""
    await claude_turn(provider, ModelRequest(messages=messages, **request))
    return wire.body()


# --- Inline media --------------------------------------------------------------------------------------------


def _attachment_turn(tmp_path: Path) -> Message:
    """A user turn carrying uploads converted exactly as inbound attachments are."""
    uploads = {"report.pdf": ("application/pdf", _PDF), "notes.txt": ("text/plain", b"Plain notes.")}
    uploads |= {filename: (mime_type, b"PK\x03\x04binary") for filename, mime_type in _UNSUPPORTED_FILES.items()}
    records = []
    for index, (filename, (mime_type, payload)) in enumerate(uploads.items()):
        local_path = tmp_path / f"att_{index}{filename[filename.rindex('.') :]}"
        local_path.write_bytes(payload)
        records.append(
            AttachmentRecord(
                attachment_id=f"att_{index}",
                local_path=local_path,
                kind="file",
                filename=filename,
                mime_type=mime_type,
            ),
        )
    _, _, files, _ = attachment_records_to_media(records)
    return Message(role="user", content="Summarize the attachments.", files=files)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", _CLAUDE_ROUTES)
async def test_unsupported_documents_become_text_notes_while_pdf_stays_inline(tmp_path: Path, route: str) -> None:
    """Office and archive uploads never reach Claude as base64 documents."""
    wire = Wire(sse_reply([{"type": "text", "text": "Read."}]))

    body = await _sent(route_provider(route, tmp_path, wire), wire, [_attachment_turn(tmp_path)])

    blocks = _user_blocks(body)
    documents = [block for block in blocks if block["type"] == "document"]
    assert [document["source"]["type"] for document in documents] == ["base64", "text"]
    assert documents[0]["source"]["media_type"] == "application/pdf"
    assert base64.b64decode(documents[0]["source"]["data"]) == _PDF
    assert documents[1]["source"]["data"] == "Plain notes."
    notes = _notes(blocks)
    assert len(notes) == len(_UNSUPPORTED_FILES)
    for note, mime_type in zip(notes, _UNSUPPORTED_FILES.values(), strict=True):
        assert mime_type in note
        assert 'attachment(action="get", ...) without view' in note


@pytest.mark.asyncio
async def test_every_text_type_reaches_claude_as_a_plain_text_document(tmp_path: Path) -> None:
    """A text file of any text type, its type's parameters aside, goes as plain text that Claude reads inline.

    Its text is decoded as its byte-order mark says, else as UTF-8, else as Windows-1252.
    """
    texts = [
        ("text/tab-separated-values", b"a\tb\n"),
        ("application/x-yaml", b"key: value\n"),
        ("text/x-log", b"12:00 ERROR crashed\n"),
        ("text/plain; charset=utf-8", b"Plain notes."),
        ("application/json; charset=utf-8", b'{"key": "value"}'),
        ("application/toml", b'name = "app"\n'),
        ("application/sql", b"SELECT 1;\n"),
        ("application/x-sh", b"echo hi\n"),
        ("application/x-shellscript", b"echo hi\n"),
        ("application/x-perl", b"print 1;\n"),
        ("application/x-php", b"<?php echo 1;\n"),
        ("application/x-ruby", b"puts 1\n"),
        ("application/x-tex", b"\\section{Intro}\n"),
        ("application/x-latex", b"\\begin{document}\n"),
        ("application/javascript", b"let a = 1;\n"),
        ("application/ecmascript", b"let a = 1;\n"),
        ("application/ld+json", b'{"@id": "x"}'),
        ("application/x-ipynb+json", b'{"cells": []}'),
        ("application/rss+xml", b"<rss/>"),
    ]
    encoded = [
        ("text/csv", "1;Müller GmbH;3 €\n".encode("cp1252"), "1;Müller GmbH;3 €\n"),
        # Windows-1252 text whose bytes for ß and “ form one valid multibyte UTF-8 character by chance.
        ("text/plain", "„Gruß“ Jürgen Müller".encode("cp1252"), "„Gruß“ Jürgen Müller"),
        ("text/csv", "id;message\n1;„Gruß“\n".encode("cp1252"), "id;message\n1;„Gruß“\n"),
        ("text/x-log", "12:00 ERROR crashed\n".encode("utf-16"), "12:00 ERROR crashed\n"),
        ("text/x-log", codecs.BOM_UTF16_BE + "12:00 ERROR\n".encode("utf-16-be"), "12:00 ERROR\n"),
        ("text/plain", "\ufeffMüller".encode(), "Müller"),
    ]
    cases = [(mime_type, data, data.decode()) for mime_type, data in texts] + encoded
    turn = Message(
        role="user",
        content="Summarize the attachments.",
        files=[File(content=data, mime_type=mime_type) for mime_type, data, _ in cases],
    )
    wire = Wire(sse_reply([{"type": "text", "text": "Read."}]))

    blocks = _user_blocks(await _sent(route_provider("anthropic", tmp_path, wire), wire, [turn]))

    assert [block["source"] for block in blocks if block["type"] == "document"] == [
        {"type": "text", "media_type": "text/plain", "data": text} for _, _, text in cases
    ]
    assert _notes(blocks) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mime_type", ["Application/PDF", "application/pdf; name=report.pdf"])
@pytest.mark.parametrize("source", ["content", "filepath"])
async def test_a_pdf_typed_with_case_or_parameters_reaches_claude_as_a_pdf(
    tmp_path: Path,
    mime_type: str,
    source: str,
) -> None:
    """A tool's PDF typed ``Application/PDF`` or with parameters goes as the PDF document Claude reads."""
    path = tmp_path / "report.bin"
    path.write_bytes(_PDF)
    file = (
        File(content=_PDF, mime_type=mime_type)
        if source == "content"
        else File(filepath=str(path), mime_type=mime_type)
    )
    turn = Message(role="user", content="Read it.", files=[file])
    wire = Wire(sse_reply([{"type": "text", "text": "Read."}]))

    blocks = _user_blocks(await _sent(route_provider("anthropic", tmp_path, wire), wire, [turn]))

    assert [block["source"] for block in blocks if block["type"] == "document"] == [
        {"type": "base64", "media_type": "application/pdf", "data": base64.b64encode(_PDF).decode()},
    ]
    assert _notes(blocks) == []


@pytest.mark.asyncio
async def test_images_are_typed_by_their_bytes_when_claude_does_not_name_their_type(tmp_path: Path) -> None:
    """The bytes decide an image's type, even against its file name; an image of another type is logged."""
    # An upload announced as image/jpg is retained without a usable suffix; a tool saved a PNG under a .jpg name.
    upload = tmp_path / "sha256_upload.bin"
    upload.write_bytes(_JPEG)
    chart = tmp_path / "chart.jpg"
    chart.write_bytes(_PNG)
    heic = tmp_path / "sha256_photo.heic"
    heic.write_bytes(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00")
    turn = Message(
        role="user",
        content="What is in these?",
        images=[
            Image(id="att_upload", filepath=str(upload), mime_type="image/jpg"),
            Image(id="tool_chart", filepath=str(chart)),
            Image(id="tool_webp", content=_WEBP),
            Image(id="att_heic", filepath=str(heic), mime_type="image/heic"),
        ],
    )
    wire = Wire(sse_reply([{"type": "text", "text": "Three images."}]))

    with capture_logs() as logs:
        blocks = _user_blocks(await _sent(route_provider("anthropic", tmp_path, wire), wire, [turn]))

    assert blocks == [
        {"type": "text", "text": "What is in these?"},
        *(
            {
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": base64.b64encode(data).decode()},
            }
            for media_type, data in (("image/jpeg", _JPEG), ("image/png", _PNG), ("image/webp", _WEBP))
        ),
    ]
    assert [log["event"] for log in logs if log["log_level"] == "warning"] == ["claude_image_type_unknown"]


@pytest.mark.asyncio
async def test_inline_media_past_the_request_size_budget_becomes_a_text_note(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A PDF that would push the request past the provider body limit is described instead."""
    monkeypatch.setattr(prompt_cache, "MAX_INLINE_MEDIA_BYTES", 2000)
    large_pdf = _PDF + b"x" * 3000
    turn = Message(
        role="user",
        content="Compare the reports.",
        files=[
            File(content=_PDF, mime_type="application/pdf", filename="small.pdf"),
            File(content=large_pdf, mime_type="application/pdf", filename="large.pdf"),
        ],
    )
    wire = Wire(sse_reply([{"type": "text", "text": "Read."}]))

    blocks = _user_blocks(await _sent(route_provider("anthropic", tmp_path, wire), wire, [turn]))

    [document] = [block for block in blocks if block["type"] == "document"]
    assert base64.b64decode(document["source"]["data"]) == _PDF
    [note] = _notes(blocks)
    assert "size limit" in note
    assert 'attachment(action="get", ...) without view' in note


@pytest.mark.asyncio
async def test_text_documents_count_toward_the_request_size_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plain-text document whose escaped JSON would push the request past the provider body limit is described."""
    monkeypatch.setattr(prompt_cache, "MAX_INLINE_MEDIA_BYTES", 2000)
    turn = Message(
        role="user",
        content="Compare the exports.",
        files=[
            File(content=b"Short notes.", mime_type="text/plain", filename="notes.txt"),
            # 1.8 KB of raw text that escapes to 2.25 KB of JSON on the wire.
            File(content=b"a,b\n" * 450, mime_type="text/csv", filename="export.csv"),
        ],
    )
    wire = Wire(sse_reply([{"type": "text", "text": "Read."}]))

    blocks = _user_blocks(await _sent(route_provider("anthropic", tmp_path, wire), wire, [turn]))

    [document] = [block for block in blocks if block["type"] == "document"]
    assert document["source"] == {"type": "text", "media_type": "text/plain", "data": "Short notes."}
    [note] = _notes(blocks)
    assert "size limit" in note


@pytest.mark.asyncio
async def test_bedrock_uses_a_smaller_inline_media_budget_than_vertex(tmp_path: Path) -> None:
    """A PDF under the Vertex budget but over Bedrock's 20 MB request limit is described on Bedrock only."""
    # 15 MB raw encodes to 20 MB of base64: between the Bedrock and Vertex budgets.
    large_pdf = _PDF + b"x" * 15_000_000

    def turn() -> Message:
        return Message(
            role="user",
            content="Summarize the report and the chart.",
            images=[Image(content=_PNG, mime_type="image/png")],
            files=[File(content=large_pdf, mime_type="application/pdf", filename="large.pdf")],
        )

    bodies = {}
    for route in ("bedrock_claude", "vertexai_claude"):
        wire = Wire(sse_reply([{"type": "text", "text": "Read."}]))
        bodies[route] = _user_blocks(await _sent(route_provider(route, tmp_path, wire), wire, [turn()]))

    assert not [block for block in bodies["bedrock_claude"] if block["type"] == "document"]
    [note] = _notes(bodies["bedrock_claude"])
    assert "size limit" in note
    [document] = [block for block in bodies["vertexai_claude"] if block["type"] == "document"]
    assert base64.b64decode(document["source"]["data"]) == large_pdf
    for blocks in bodies.values():
        [image] = [block for block in blocks if block["type"] == "image"]
        assert base64.b64decode(image["source"]["data"]) == _PNG


@pytest.mark.asyncio
async def test_image_over_the_per_image_limit_becomes_a_text_note_on_bedrock_and_vertex(tmp_path: Path) -> None:
    """Bedrock and Vertex accept 5 MB base64 images and the direct API 10 MB, so only they describe a larger one."""
    # 4 MB raw encodes to about 5.3 MB of base64: over the 5 MB limit, under the direct API's 10 MB.
    large_png = _PNG + b"\0" * 4_000_000

    def turn() -> Message:
        return Message(
            role="user",
            content="Compare the charts.",
            images=[Image(content=_PNG, mime_type="image/png"), Image(content=large_png, mime_type="image/png")],
        )

    bodies = {}
    for route in _CLAUDE_ROUTES:
        wire = Wire(sse_reply([{"type": "text", "text": "Read."}]))
        bodies[route] = _user_blocks(await _sent(route_provider(route, tmp_path, wire), wire, [turn()]))

    assert [base64.b64decode(block["source"]["data"]) for block in bodies["anthropic"] if block["type"] == "image"] == [
        _PNG,
        large_png,
    ]
    for route in ("bedrock_claude", "vertexai_claude"):
        [image] = [block for block in bodies[route] if block["type"] == "image"]
        assert base64.b64decode(image["source"]["data"]) == _PNG
        [note] = _notes(bodies[route])
        assert "per-image limit" in note
        assert 'attachment(action="get", ...) without view' in note


@pytest.mark.asyncio
async def test_openrouter_messages_uses_the_partner_inline_media_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenRouter can route to Bedrock, so oversized images and documents are described rather than sent."""
    monkeypatch.setattr(prompt_cache, "PARTNER_MAX_INLINE_IMAGE_BYTES", 200)
    monkeypatch.setattr(prompt_cache, "BEDROCK_MAX_INLINE_MEDIA_BYTES", 1500)
    turn = Message(
        role="user",
        content="Compare the chart and the document.",
        images=[Image(content=_PNG, mime_type="image/png"), Image(content=_PNG + b"x" * 500, mime_type="image/png")],
        files=[File(content=_PDF + b"x" * 1500, mime_type="application/pdf", filename="large.pdf")],
    )
    wire = Wire(sse_reply([_TEXT]))
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs={"base_url": "https://openrouter.ai/api/"})

    blocks = _user_blocks(await _sent(provider, wire, [turn]))
    assert [block["type"] for block in blocks] == ["text", "image", "text", "text"]
    image_note, document_note = _notes(blocks)
    assert "per-image limit" in image_note
    assert "size limit" in document_note


# --- Citations ------------------------------------------------------------------------------------------------

_CITED_ANSWER = "The grass is green."
_THINKING_BLOCK = {"type": "thinking", "thinking": "Look it up.", "signature": "sig-1"}
_STORED_CITATIONS = {
    "char_location_without_title": {
        "type": "char_location",
        "cited_text": "The grass is green. ",
        "document_index": 0,
        "start_char_index": 0,
        "end_char_index": 20,
    },
    "char_location_with_title": {
        "type": "char_location",
        "cited_text": "The grass is green. ",
        "document_index": 0,
        "document_title": "notes.txt",
        "start_char_index": 0,
        "end_char_index": 20,
        "file_id": None,
    },
    "page_location_without_title": {
        "type": "page_location",
        "cited_text": "The grass is green.",
        "document_index": 0,
        "start_page_number": 1,
        "end_page_number": 2,
    },
    "content_block_location_without_title": {
        "type": "content_block_location",
        "cited_text": "The grass is green.",
        "document_index": 1,
        "start_block_index": 0,
        "end_block_index": 1,
    },
    "web_search_result_location_without_title": {
        "type": "web_search_result_location",
        "cited_text": "The grass is green.",
        "url": "https://example.com/grass",
        "encrypted_index": "enc-1",
    },
}


def _cited_history(citation: dict[str, Any]) -> list[Message]:
    """A thread whose stored assistant turn cites a document that is no longer replayed."""
    return [
        Message(role="user", content="What color is the grass?", from_history=True),
        Message(
            role="assistant",
            content=f"{_CITED_ANSWER} It really is.",
            reasoning_content="Look it up.",
            provider_data={
                "signature": "sig-1",
                "content_blocks": [
                    dict(_THINKING_BLOCK),
                    {"type": "text", "text": _CITED_ANSWER, "citations": [dict(citation)]},
                    {"type": "text", "text": " It really is."},
                ],
            },
            from_history=True,
        ),
        Message(role="user", content="And the sky?"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", _CLAUDE_ROUTES)
@pytest.mark.parametrize("citation", _STORED_CITATIONS.values(), ids=_STORED_CITATIONS.keys())
async def test_cited_answers_replay_as_plain_text(tmp_path: Path, route: str, citation: dict[str, Any]) -> None:
    """A stored cited answer replays as its text, because the cited document is not resent; history stays intact.

    Bedrock sends no thinking binding, so the earlier turn replays there without its thinking.
    """
    wire = Wire(sse_reply([{"type": "text", "text": "Blue."}]))
    messages = _cited_history(citation)
    stored = copy.deepcopy(messages[1].provider_data)

    body = await _sent(route_provider(route, tmp_path, wire), wire, messages)

    [assistant] = [message for message in body["messages"] if message["role"] == "assistant"]
    assert [
        {key: value for key, value in block.items() if key != "cache_control"} for block in assistant["content"]
    ] == [
        *([] if route == "bedrock_claude" else [_THINKING_BLOCK]),
        {"type": "text", "text": _CITED_ANSWER},
        {"type": "text", "text": " It really is."},
    ]
    assert messages[1].provider_data == stored


@pytest.mark.asyncio
async def test_a_turn_stored_without_content_blocks_replays_its_server_tool_blocks(tmp_path: Path) -> None:
    """A web-search answer stored only as its fields and server-tool blocks replays its reasoning and search first."""
    search_use = {"type": "server_tool_use", "id": "srvtoolu_01", "name": "web_search", "input": {"query": "Paris"}}
    search_result = {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_01",
        "content": [
            {
                "type": "web_search_result",
                "url": "https://weather.example/paris",
                "title": "Paris weather",
                "encrypted_content": "opaque",
                "page_age": None,
            },
        ],
    }
    answer = Message(
        role="assistant",
        content="It is sunny in Paris.",
        reasoning_content="Search first.",
        redacted_reasoning_content="opaque",
        provider_data={"signature": "sig-1", "server_tool_blocks": [search_use, search_result]},
        from_history=True,
    )
    wire = Wire(sse_reply([{"type": "text", "text": "Still sunny."}]))
    messages = [
        Message(role="user", content="Weather in Paris?", from_history=True),
        answer,
        Message(role="user", content="And now?"),
    ]

    body = await _sent(route_provider("anthropic", tmp_path, wire), wire, messages)

    # Rebuilt blocks keep the key order the SDK's block models sent, so the request bytes stay as they were.
    assert json.dumps(body["messages"][1]["content"]) == json.dumps(
        [
            {"signature": "sig-1", "thinking": "Search first.", "type": "thinking"},
            {"data": "opaque", "type": "redacted_thinking"},
            search_use,
            search_result,
            {"text": "It is sunny in Paris.", "type": "text"},
        ],
    )


_WEATHER_TOOL = ToolSpec(
    name="get_weather",
    description="Forecast.",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
    strict=None,
)
_TOOL_SEARCH = {
    "type": "server_tool_use",
    "id": "srvtoolu_found",
    "name": "tool_search_tool_regex",
    "input": {"pattern": "weather"},
}
_TOOL_SEARCH_RESULT = {
    "type": "tool_search_tool_result",
    "tool_use_id": "srvtoolu_found",
    "content": {
        "type": "tool_search_tool_search_result",
        "tool_references": [{"type": "tool_reference", "tool_name": "get_weather"}],
    },
}


@pytest.mark.asyncio
async def test_a_turn_stored_with_its_response_blocks_replays_as_a_new_turn_does(tmp_path: Path) -> None:
    """A reply an earlier release stored with the response's own blocks sends what the same reply stored now sends.

    The reply cites a document, runs one tool search that got no result, and gets a search result with a field the
    request schema rejects; this release stores the reply without them, and the earlier shape replays without them.
    """
    cited = {"type": "text", "text": _CITED_ANSWER, "citations": [dict(_STORED_CITATIONS["char_location_with_title"])]}
    unanswered = {**_TOOL_SEARCH, "id": "srvtoolu_unanswered"}
    result_with_text = {**_TOOL_SEARCH_RESULT, "text": "Found 1 tool"}
    reply = [_THINKING_BLOCK, unanswered, _TOOL_SEARCH, result_with_text, cited]
    wire = Wire(sse_reply(copy.deepcopy(reply)))
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs={"thinking": {"type": "adaptive"}})
    question = _user("What color is the grass?")
    stored_now = _assistant(await claude_turn(provider, ModelRequest(messages=[question], tools=[_WEATHER_TOOL])))
    stored_earlier = Message(
        role="assistant",
        content=_CITED_ANSWER,
        reasoning_content="Look it up.",
        provider_data={
            "content_blocks": copy.deepcopy(reply),
            "server_tool_blocks": copy.deepcopy([unanswered, _TOOL_SEARCH, result_with_text]),
            "signature": "sig-1",
            "stop_reason": "end_turn",
        },
    )

    bodies = []
    for stored in (stored_earlier, stored_now):
        wire.replies[:] = [sse_reply([_TEXT])]
        history = [question, stored, _user("And the sky?")]
        bodies.append(await _sent(provider, wire, history, tools=[_WEATHER_TOOL]))

    request_shape = [_THINKING_BLOCK, _TOOL_SEARCH, _TOOL_SEARCH_RESULT, {"type": "text", "text": _CITED_ANSWER}]
    assert (stored_now.provider_data or {})["claude_blocks"] == request_shape
    # The parity goldens pin the byte order of turns earlier releases stored; this authored one has its own key order.
    assert bodies[0] == bodies[1]
    replayed = bodies[1]["messages"][1]["content"]
    assert [
        {key: value for key, value in block.items() if key != "cache_control"} for block in replayed
    ] == request_shape


def test_a_turn_stored_with_its_response_blocks_reads_in_request_shape_outside_a_request() -> None:
    """The reader of stored turns gives an earlier release's turn its request shape wherever it is read."""
    cited = {"type": "text", "text": _CITED_ANSWER, "citations": [dict(_STORED_CITATIONS["char_location_with_title"])]}
    ran = {"type": "tool_use", "id": "toolu_ran", "name": "get_weather", "input": {"city": "Paris"}}
    cut_off = {"type": "tool_use", "id": "toolu_cut_off", "name": "get_weather", "input": {}}
    turn = Message(
        role="assistant",
        content=_CITED_ANSWER,
        reasoning_content="Look it up.",
        tool_calls=[{"id": "toolu_ran", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}],
        provider_data={"content_blocks": [_THINKING_BLOCK, cited, ran, cut_off], "signature": "sig-1"},
    )

    assert replayed_blocks(turn) == [_THINKING_BLOCK, {"type": "text", "text": _CITED_ANSWER}, ran]


@pytest.mark.asyncio
async def test_a_turn_stored_without_content_blocks_replays_its_tool_search_in_request_shape(tmp_path: Path) -> None:
    """A search an older release stored only among the server-tool blocks replays as every stored search does."""
    unanswered = {**_TOOL_SEARCH, "id": "srvtoolu_unanswered"}
    answer = Message(
        role="assistant",
        content="Sunny.",
        provider_data={
            "server_tool_blocks": [unanswered, _TOOL_SEARCH, {**_TOOL_SEARCH_RESULT, "text": "Found 1 tool"}],
        },
    )
    wire = Wire(sse_reply([_TEXT]))

    body = await _sent(
        route_provider("anthropic", tmp_path, wire),
        wire,
        [_user("Weather?"), answer, _user("And now?")],
        tools=[_WEATHER_TOOL],
    )

    assert body["messages"][1]["content"] == [_TOOL_SEARCH, _TOOL_SEARCH_RESULT, {"text": "Sunny.", "type": "text"}]


# --- Tool result order ----------------------------------------------------------------------------------------

# The user message the Agno-era loop appended after a tool batch whose results carried media.
_MEDIA_FOLLOW_UP = "The tool call above generated the attached media."


def _thread_with_media_between_results() -> list[Message]:
    """A stored thread whose approved call resumed after a sibling's media follow-up, as Responses runs saved it."""
    calls = [
        {
            "id": f"fc_{name}",
            "call_id": f"call_{name}",
            "type": "function",
            "function": {"name": name, "arguments": "{}"},
        }
        for name in ("view_image", "run_subagent")
    ]
    return [
        Message(role="user", content="Show the chart and summarize it.", from_history=True),
        Message(role="assistant", tool_calls=calls, from_history=True),
        Message(role="tool", tool_call_id="fc_view_image", tool_name="view_image", content="{}", from_history=True),
        Message(role="user", content=_MEDIA_FOLLOW_UP, from_history=True),
        Message(role="tool", tool_call_id="fc_run_subagent", tool_name="run_subagent", content="ok", from_history=True),
        Message(role="assistant", content="Here is the summary.", from_history=True),
        Message(role="user", content="Thanks, what next?"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", _CLAUDE_ROUTES)
async def test_tool_results_lead_the_user_turn_after_their_calls(tmp_path: Path, route: str) -> None:
    """Anthropic pairs only the tool results that open the next user turn, so stored media follow-ups move after them."""
    wire = Wire(sse_reply([{"type": "text", "text": "Next steps."}]))
    messages = _thread_with_media_between_results()

    body = await _sent(route_provider(route, tmp_path, wire), wire, messages)

    wire_messages = body["messages"]
    for index, message in enumerate(wire_messages):
        tool_use_ids = {block["id"] for block in message["content"] if block["type"] == "tool_use"}
        if message["role"] != "assistant" or not tool_use_ids:
            continue
        next_turn = wire_messages[index + 1]
        leading = takewhile(lambda block: block["type"] == "tool_result", next_turn["content"])
        assert (next_turn["role"], {block["tool_use_id"] for block in leading}) == ("user", tool_use_ids)
    assert [block.get("text") for message in wire_messages for block in message["content"]].count(_MEDIA_FOLLOW_UP) == 1
    assert [message.role for message in messages[:6]] == ["user", "assistant", "tool", "user", "tool", "assistant"]


@pytest.mark.asyncio
async def test_a_tool_result_stored_as_a_list_keeps_its_blocks(tmp_path: Path) -> None:
    """A result the Agno-era runtime stored as a list sends its typed blocks as they are and any other item as text."""
    wire = Wire(sse_reply([{"type": "text", "text": "Done."}]))
    call = {"id": "call_list", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    messages = [
        Message(role="user", content="Look it up."),
        Message(role="assistant", tool_calls=[call]),
        Message(
            role="tool",
            tool_call_id="call_list",
            tool_name="lookup",
            content=[{"type": "text", "text": "first"}, "second"],
        ),
    ]

    body = await _sent(route_provider("anthropic", tmp_path, wire), wire, messages)

    assert _user_blocks(body, 1) == [
        {
            "type": "tool_result",
            "tool_use_id": "call_list",
            "content": [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}],
        },
    ]


_CITATION = [{"type": "char_location", "cited_text": "Paris", "document_index": 0, "start_char_index": 0}]


@pytest.mark.asyncio
async def test_user_text_blocks_and_stored_tool_results_go_without_citations(tmp_path: Path) -> None:
    """API version 2026-10-21 rejects cited user text, in a search result too; a citation setting stays."""
    wire = Wire(sse_reply([{"type": "text", "text": "Done."}]))
    call = {"id": "call_cited", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    cited = {"type": "text", "text": "Paris", "citations": _CITATION}
    search = {
        "type": "search_result",
        "source": "https://example.test",
        "title": "Capitals",
        "content": [cited],
        "citations": {"enabled": True},
    }
    user_content = [cited, search]
    messages = [
        Message(role="user", content=user_content),
        Message(role="assistant", tool_calls=[call]),
        Message(role="tool", tool_call_id="call_cited", tool_name="lookup", content=[cited, search]),
    ]

    body = await _sent(route_provider("anthropic", tmp_path, wire), wire, messages)

    plain = {"type": "text", "text": "Paris"}
    shaped_search = {**search, "content": [plain]}
    assert _user_blocks(body, 0) == [plain, shaped_search]
    assert _user_blocks(body, 1)[0]["content"] == [plain, shaped_search]
    assert user_content == [cited, search]
    assert search["content"] == [cited]


# --- Tool definitions and foreign history --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vertex_strips_provider_level_strict_but_keeps_a_schema_property_named_strict(tmp_path: Path) -> None:
    """Vertex rejects the tool-level strict field, while a parameter that happens to be called strict is valid."""
    parameters = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "strict": {"type": "boolean"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    tool = ToolSpec(
        name="update_profile",
        description="Update profile",
        parameters=parameters,
        strict=True,
    )
    wire = Wire(sse_reply([{"type": "text", "text": "Done."}]))

    body = await _sent(
        route_provider("vertexai_claude", tmp_path, wire, extra_kwargs={"cache_system_prompt": False}),
        wire,
        [Message(role="user", content="Update it.")],
        tools=[tool],
    )

    [sent] = body["tools"]
    assert "strict" not in sent
    assert set(sent["input_schema"]["properties"]) == {"name", "strict"}
    assert tool.parameters["properties"] == {"name": {"type": "string"}, "strict": {"type": "boolean"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("foreign_data", [{"response_id": "response-1"}, {"signature": ""}], ids=["none", "empty"])
async def test_reasoning_without_an_anthropic_signature_never_becomes_a_thinking_block(
    tmp_path: Path,
    foreign_data: dict[str, str],
) -> None:
    """Another provider's reasoning replays as plain history, while Claude's own signed thinking still replays."""
    foreign = Message(
        role="assistant",
        content="Codex answer",
        reasoning_content="Unsigned Codex reasoning",
        provider_data=foreign_data,
        tool_calls=[{"id": "call-1", "type": "function", "function": {"name": "demo_tool", "arguments": "{}"}}],
        from_history=True,
    )
    own = Message(
        role="assistant",
        content="Claude answer",
        reasoning_content="Signed Claude reasoning",
        provider_data={"signature": "signature-1"},
        from_history=True,
    )
    messages = [
        Message(role="user", content="First question", from_history=True),
        foreign,
        Message(role="tool", tool_call_id="call-1", tool_name="demo_tool", content="ok", from_history=True),
        Message(role="user", content="Second question", from_history=True),
        own,
        Message(role="user", content="Current question"),
    ]
    wire = Wire(sse_reply([{"type": "text", "text": "Done."}]))

    body = await _sent(route_provider("vertexai_claude", tmp_path, wire), wire, messages)

    assistants = [message["content"] for message in body["messages"] if message["role"] == "assistant"]
    assert [block["type"] for block in assistants[0]] == ["text", "tool_use"]
    assert [block["type"] for block in assistants[1]] == ["thinking", "text"]
    assert foreign.reasoning_content == "Unsigned Codex reasoning"


# --- Native compaction ----------------------------------------------------------------------------------------

_COMPACTION_USAGE = {
    "input_tokens": 2000,
    "output_tokens": 100,
    "cache_read_input_tokens": 30,
    "cache_creation_input_tokens": 20,
    "iterations": [
        {
            "type": "compaction",
            "input_tokens": 60000,
            "output_tokens": 1000,
            "cache_read_input_tokens": 500,
            "cache_creation_input_tokens": 100,
        },
        {
            "type": "message",
            "model": "claude-sonnet-5-6",
            "input_tokens": 2000,
            "output_tokens": 100,
            "cache_read_input_tokens": 30,
            "cache_creation_input_tokens": 20,
        },
    ],
}


def _compacted(blocks: list[dict[str, Any]], *, stop_reason: str = "end_turn") -> Any:  # noqa: ANN401
    return sse_reply([dict(block) for block in blocks], stop_reason=stop_reason, usage=_COMPACTION_USAGE)


def _assistant(turn: Any) -> Message:  # noqa: ANN401 - the TurnCompleted of one request
    """Return the stored copy of a finished turn's message, as the next request reads it back from history."""
    return Message.from_dict(json.loads(json.dumps(turn.message.to_dict())))


@pytest.mark.asyncio
async def test_a_native_checkpoint_replays_in_place_of_the_prefix_it_summarized(tmp_path: Path) -> None:
    """The edit asks for compaction; the next request starts at the checkpoint; without native replay all is canonical."""
    thinking = {"type": "thinking", "thinking": "Recall the port", "signature": "checkpoint-bound"}
    wire = Wire(
        _compacted([_CHECKPOINT, _TEXT]),
        _compacted([thinking, _TEXT]),
        _compacted([_TEXT]),
    )
    provider = route_provider("vertexai_claude", tmp_path, wire, extra_kwargs={"max_tokens": 4096})
    replay = native_settings(provider)
    assert replay is not None
    messages = [Message(role="user", content="Remember the launch port is 4321.")]
    for index, prompt in enumerate(("What port?", "Repeat the port.")):
        turn = await claude_turn(
            provider,
            ModelRequest(messages=messages, native_compaction=replay),
        )
        messages = [*messages, _assistant(turn), Message(role="user", content=prompt)]
        if index == 1:
            await claude_turn(provider, ModelRequest(messages=messages))

    edit = wire.body(0)["context_management"]["edits"][0]
    assert (edit["type"], edit["trigger"]) == ("compact_20260112", {"type": "input_tokens", "value": 60000})
    assert edit.get("pause_after_compaction", False) is False
    replayed = wire.body(1)["messages"]
    assert replayed[0]["role"] == "assistant"
    assert replayed[0]["content"][0]["type"] == "compaction"
    assert "Remember the launch port" not in json.dumps(replayed)
    assert "What port?" in json.dumps(replayed)
    canonical = [block for message in wire.body(-1)["messages"] for block in message["content"]]
    assert all(block["type"] not in {"compaction", "thinking"} for block in canonical)
    assert "Remember the launch port" in json.dumps(canonical)


@pytest.mark.asyncio
async def test_compaction_iterations_are_billed_and_the_last_one_is_the_context(tmp_path: Path) -> None:
    """Compaction costs stay in the request's usage, while the active context counts only the final iteration."""
    wire = Wire(_compacted([_CHECKPOINT, _TEXT]))
    provider = route_provider("anthropic", tmp_path, wire)
    native = native_settings(provider)

    turn = await claude_turn(provider, ModelRequest(messages=[_user("Hi")], native_compaction=native))

    metrics = turn.message.metrics
    assert (metrics.tokens.input_tokens, metrics.tokens.output_tokens, metrics.tokens.total_tokens) == (
        62000,
        1100,
        63100,
    )
    assert (metrics.tokens.cache_read_tokens, metrics.tokens.cache_write_tokens) == (530, 120)
    assert metrics.context == TokenCounts(input_tokens=2000, cache_read_tokens=30, cache_write_tokens=20)


_SEARCH_USAGE = {
    "input_tokens": 9_100,
    "output_tokens": 140,
    "cache_read_input_tokens": 540,
    "cache_creation_input_tokens": 60,
}
_SEARCH_COUNTS = TokenCounts(input_tokens=9_100, output_tokens=140, cache_read_tokens=540, cache_write_tokens=60)
_LOCAL_USE = {"type": "tool_use", "id": "toolu_weather", "name": "get_weather", "input": {"city": "Paris"}}
_SEARCH_REPLY = [_THINKING_BLOCK, _TOOL_SEARCH, _LOCAL_USE, _TOOL_SEARCH_RESULT]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "split",
    ["ordinary", "beta-missing", "beta-empty", "beta-untyped", "beta-compaction-only", "beta-split"],
)
async def test_openrouter_search_usage_requires_a_message_iteration(tmp_path: Path, split: str) -> None:
    """The terminal partial and final reports separate billable use from a verified context, even after storage."""
    settings: dict[str, Any] = {"base_url": ANTHROPIC_OPENROUTER_BASE_URL, "thinking": {"type": "disabled"}}
    if split != "ordinary":
        settings["betas"] = [COMPACTION_BETA]
    compaction, last_message = _COMPACTION_USAGE["iterations"]
    # A real split names the last sampling iteration even when a later entry bills something else.
    search_pass = {**last_message, **_SEARCH_USAGE}
    iterations = {
        "beta-empty": [],
        "beta-untyped": [_SEARCH_USAGE],
        "beta-compaction-only": [compaction],
        "beta-split": [search_pass, last_message, compaction],
    }
    response = claude_message(_SEARCH_REPLY, stop_reason="tool_use", usage=_SEARCH_USAGE)
    events = claude_stream_events(response)
    events[0]["message"]["usage"] = dict.fromkeys(_SEARCH_USAGE, 0)
    events[-2]["usage"] = dict(_SEARCH_USAGE)
    if split in iterations:
        events[-2]["usage"]["iterations"] = iterations[split]
    wire = Wire(sse_response(events, named=True))
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs=settings)

    events = await claude_events(provider, ModelRequest(messages=[_user("Choose a forecast tool.")]))

    assert (wire.requests[0].url.host, wire.requests[0].url.path) == ("openrouter.ai", "/api/v1/messages")
    assert ("anthropic-beta" in wire.requests[0].headers) == (split != "ordinary")
    start, partial, final = [event for event in events if isinstance(event, UsageReported)]
    assert start.usage.tokens == TokenCounts()
    assert not partial.final
    assert final.final
    compacted = TokenCounts(input_tokens=60_000, output_tokens=1_000, cache_read_tokens=500, cache_write_tokens=100)
    sampled = TokenCounts(input_tokens=2_000, output_tokens=100, cache_read_tokens=30, cache_write_tokens=20)
    billed = {
        "beta-split": (_SEARCH_COUNTS, sampled, compacted),
        "beta-compaction-only": (compacted,),
    }.get(split, (_SEARCH_COUNTS,))
    for report in (partial, final):
        assert report.usage.tokens == sum(billed, TokenCounts()).with_totals()
        assert report.request_tokens == tuple(counts.with_totals() for counts in billed)
    turn = events[-1]
    assert isinstance(turn, TurnCompleted)
    stored = _assistant(turn)
    assert not stored.meta.aggregate_usage
    for metrics in (partial.usage, final.usage, stored.metrics):
        held = metrics_context_tokens(metrics, provider="Anthropic", configured_provider="anthropic", model_id=None)
        assert held == (ContextTokens(2050, 30, 20) if split == "beta-split" else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier_anchor", [False, True])
async def test_openrouter_search_replay_sizes_the_matched_prefix_without_billed_passes(
    tmp_path: Path,
    *,
    earlier_anchor: bool,
) -> None:
    """An unsplit search cannot trigger a false fold, but genuine growth still exceeds the same budget."""
    # With no search result, the local call and the orphan search use cannot invalidate reported context.
    local_reply = [_THINKING_BLOCK, _TOOL_SEARCH, {**_LOCAL_USE, "id": "toolu_previous"}]
    wire = Wire(sse_reply(local_reply, stop_reason="tool_use", usage=_SEARCH_USAGE))
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs={"base_url": ANTHROPIC_OPENROUTER_BASE_URL})
    request = ModelRequest(messages=(_user("Find tomorrow's forecast."),), tools=(_WEATHER_TOOL,))
    sizer = RequestSizer(provider, "anthropic")
    result = Message(role="tool", tool_call_id="toolu_weather", content="Tomorrow will be clear.")
    control = (await claude_turn(provider, request)).message
    stamp_request_identity(control, provider, request)
    after_control = (*request.messages, control, replace(result, tool_call_id="toolu_previous"))
    assert sizer.size(replace(request, messages=after_control)).tokens > 6_000

    if earlier_anchor:
        wire.replies[:] = [
            sse_reply(local_reply, stop_reason="tool_use", usage={"input_tokens": 1_500, "output_tokens": 20}),
        ]
        older = (await claude_turn(provider, request)).message
        stamp_request_identity(older, provider, request)
        request = replace(request, messages=(*request.messages, older, after_control[-1]))
    wire.replies[:] = [sse_reply(_SEARCH_REPLY, stop_reason="tool_use", usage=_SEARCH_USAGE)]
    turn = await claude_turn(provider, request)
    stamp_request_identity(turn.message, provider, request)
    followup = replace(request, messages=(*request.messages, _assistant(turn), result))
    size = sizer.size(followup)
    assert size.tokens < 6_000
    if earlier_anchor:
        assert size.anchor_index == 1
        assert size.tokens == 1_500 + provider.request_tokens(followup, start=1)
    else:
        assert size.anchor_index is None
        assert size.tokens == provider.request_tokens(followup)
    large = replace(followup, messages=(*followup.messages[:-1], replace(result, content="weather map " * 5_000)))
    assert sizer.size(large).tokens > 6_000

    wire.replies[:] = [sse_reply([_TEXT])]
    body = await _sent(provider, wire, list(followup.messages), tools=followup.tools)
    replayed = body["messages"][-2]["content"]
    assert [
        {key: value for key, value in block.items() if key != "cache_control"} for block in replayed
    ] == _SEARCH_REPLY


def _user(text: str) -> Message:
    return Message(role="user", content=text)


async def _recorded_reply(
    provider: ClaudeProvider,
    wire: Wire,
    blocks: list[dict[str, Any]],
    *,
    threshold: int | None = 60000,
    stop_reason: str = "end_turn",
) -> Message:
    """Return the stored assistant message of one reply with ``blocks``, recorded under ``threshold``'s route."""
    wire.replies[:] = [sse_reply(blocks, stop_reason=stop_reason, usage=_COMPACTION_USAGE)]
    replay = native_settings(provider, threshold=threshold) if threshold is not None else None
    request = ModelRequest(messages=[_user("Hi")], native_compaction=replay)
    return _assistant(await claude_turn(provider, request))


@pytest.mark.asyncio
async def test_deferred_tool_sizing_ignores_searches_discarded_by_a_checkpoint(tmp_path: Path) -> None:
    """Only a surviving search can make a deferred definition count, including for incremental tail sizing."""
    wire = Wire(sse_reply([_TEXT]))
    provider = route_provider("anthropic", tmp_path, wire)
    checkpoint = await _recorded_reply(provider, wire, [_CHECKPOINT, _TEXT])
    searching = Message(role="assistant", provider_data={"claude_blocks": [_TOOL_SEARCH, _TOOL_SEARCH_RESULT, _TEXT]})
    prefix = (_user("Look up the weather."), searching, _user("Remember that."))
    tail = (checkpoint, _user("What next?"))
    clean = ModelRequest(
        messages=tail,
        native_compaction=native_settings(provider),
        tools=(ToolSpec(name="get_weather", description="forecast " * 2000, parameters={}, strict=None),),
        deferred_tools=DeferredTools(names=frozenset({"get_weather"})),
    )
    discarded = replace(clean, messages=(*prefix, *tail))
    wire.replies[:] = [sse_reply([_TEXT]), sse_reply([_TEXT])]
    await claude_turn(provider, clean)
    await claude_turn(provider, discarded)

    assert wire.body(-1) == wire.body(-2)
    assert provider.request_tokens(discarded) == provider.request_tokens(clean)
    rediscovered = replace(discarded, messages=(*discarded.messages, searching, _user("Thanks.")))
    assert provider.request_tokens(rediscovered) > provider.request_tokens(clean) + 1000
    assert provider.request_tokens(rediscovered, start=len(prefix)) > 1000
    assert provider.request_tokens(rediscovered, start=len(prefix) + len(tail)) > 1000
    searched_again = replace(rediscovered, messages=(*rediscovered.messages, searching, _user("Thanks again.")))
    assert provider.request_tokens(searched_again, start=len(rediscovered.messages)) < 1000


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [None, ""])
async def test_an_empty_summary_keeps_the_canonical_history(tmp_path: Path, content: str | None) -> None:
    """An unsuccessful summary cannot replace the original conversation."""
    wire = Wire(sse_reply([_TEXT]))
    provider = route_provider("anthropic", tmp_path, wire)
    reply = await _recorded_reply(provider, wire, [{**_CHECKPOINT, "content": content}, _TEXT])
    replay = native_settings(provider)
    assert replay is not None

    projected, _ = native_replay_messages_for_route(
        [_user("Original facts."), reply],
        route=replay.route,
        manual_thinking=False,
    )

    assert projected[0].content == "Original facts."


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("no_op", [False, True])
async def test_an_empty_summary_keeps_the_tool_turn_thinking(tmp_path: Path, *, native: bool, no_op: bool) -> None:
    """A no-op summary leaves the thinking prefix unchanged, so the tool turn keeps its signed thinking."""
    thinking = {"type": "thinking", "thinking": "Need a lookup.", "signature": "unchanged-prefix"}
    tool_use = {"type": "tool_use", "id": "toolu_lookup", "name": "lookup", "input": {}}
    wire = Wire(sse_reply([_TEXT]))
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs={"thinking": {"type": "adaptive"}})
    blocks = [*([{**_CHECKPOINT, "content": None}] if no_op else []), thinking, tool_use]
    reply = await _recorded_reply(provider, wire, blocks, stop_reason="tool_use")
    messages = [_user("Look up the status."), reply, Message(role="tool", tool_call_id="toolu_lookup", content="Found")]
    wire.replies[:] = [sse_reply([_TEXT])]

    replay = native_settings(provider) if native else None
    body = await _sent(provider, wire, messages, native_compaction=replay)

    assert body["messages"][1]["content"] == [thinking, tool_use]


@pytest.mark.asyncio
async def test_a_checkpoint_stored_with_its_response_blocks_replays_as_a_new_one_does(tmp_path: Path) -> None:
    """Checkpoint items an earlier release kept as the response returned them replay without the citations."""
    cited = {"type": "text", "text": _CITED_ANSWER, "citations": [dict(_STORED_CITATIONS["char_location_with_title"])]}
    wire = Wire(sse_reply([_TEXT]))
    provider = route_provider("anthropic", tmp_path, wire)
    stored_now = await _recorded_reply(provider, wire, [_CHECKPOINT, cited])
    provider_data = {key: value for key, value in (stored_now.provider_data or {}).items() if key != "claude_blocks"}
    checkpoint = stored_now.meta.native_compaction
    assert isinstance(checkpoint, dict)
    stored_earlier = replace(
        stored_now,
        provider_data={
            **provider_data,
            "content_blocks": [dict(_CHECKPOINT), copy.deepcopy(cited)],
            "server_tool_blocks": [dict(_CHECKPOINT)],
        },
        meta=replace(
            stored_now.meta,
            native_compaction={**checkpoint, "items": [dict(_CHECKPOINT), copy.deepcopy(cited)]},
        ),
    )

    bodies = []
    for stored in (stored_earlier, stored_now):
        wire.replies[:] = [sse_reply([_TEXT])]
        history = [_user("Hi"), stored, _user("Continue.")]
        bodies.append(await _sent(provider, wire, history, native_compaction=native_settings(provider)))

    assert checkpoint["items"] == [_CHECKPOINT, {"type": "text", "text": _CITED_ANSWER}]
    assert bodies[0] == bodies[1]
    assert [block["type"] for block in bodies[1]["messages"][0]["content"]] == ["compaction", "text"]
    assert "citations" not in json.dumps(bodies[1])


@pytest.mark.asyncio
async def test_checkpoint_replay_drops_the_unsigned_thinking_after_the_checkpoint(tmp_path: Path) -> None:
    """Checkpoint items replace the stored blocks on replay, so they must drop unsigned thinking too."""
    signed = {"type": "thinking", "thinking": "", "signature": "complete"}
    unsigned = {"type": "thinking", "thinking": "", "signature": ""}
    tool_use = {"type": "tool_use", "id": "toolu_lookup", "name": "lookup", "input": {}}
    wire = Wire(sse_reply([_TEXT]))
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs={"thinking": {"type": "adaptive"}})
    reply = await _recorded_reply(provider, wire, [_CHECKPOINT, signed, tool_use, unsigned], stop_reason="tool_use")
    messages = [_user("Look it up."), reply, Message(role="tool", tool_call_id="toolu_lookup", content="Found it")]
    wire.replies[:] = [sse_reply([_TEXT])]

    body = await _sent(
        provider,
        wire,
        messages,
        native_compaction=native_settings(provider),
    )

    blocks = body["messages"][0]["content"]
    assert unsigned not in blocks
    assert signed in blocks
    assert tool_use in blocks


@pytest.mark.asyncio
async def test_native_reactivation_discards_only_mismatched_thinking(tmp_path: Path) -> None:
    """Restoring an old checkpoint drops thinking signed against the canonical prefix and keeps new valid reasoning."""
    native_thinking = {"type": "thinking", "thinking": "", "signature": "native-prefix"}
    canonical_thinking = {"type": "thinking", "thinking": "", "signature": "canonical-prefix"}
    resumed_thinking = {"type": "thinking", "thinking": "", "signature": "resumed-native-prefix"}
    wire = Wire(
        sse_reply([_CHECKPOINT, native_thinking, _TEXT], usage=_COMPACTION_USAGE),
        sse_reply([canonical_thinking, _TEXT]),
        sse_reply([resumed_thinking, _TEXT]),
        sse_reply([_TEXT]),
    )
    provider = route_provider("anthropic", tmp_path, wire, id="claude-fable-5-1")
    native = native_settings(provider)
    messages = [_user("Original facts.")]
    anchor = await claude_turn(provider, ModelRequest(messages=messages, native_compaction=native))
    messages = [*messages, _assistant(anchor), _user("Continue.")]
    canonical = await claude_turn(provider, ModelRequest(messages=messages))
    messages = [*messages, _assistant(canonical), _user("Continue again.")]

    resumed = await claude_turn(provider, ModelRequest(messages=messages, native_compaction=native))
    native_body = wire.body()
    messages = [*messages, _assistant(resumed), _user("Finish.")]
    await claude_turn(provider, ModelRequest(messages=messages, native_compaction=native))

    assert native_thinking in native_body["messages"][0]["content"]
    assert canonical_thinking not in [block for message in native_body["messages"] for block in message["content"]]
    assert resumed_thinking in [block for message in wire.body()["messages"] for block in message["content"]]
    assert canonical_thinking in canonical.message.provider_data["claude_blocks"]


@pytest.mark.asyncio
async def test_switching_the_claude_model_restores_the_canonical_history(tmp_path: Path) -> None:
    """A checkpoint belongs to its model's route, so another model replays the original conversation."""
    wire = Wire(sse_reply([_TEXT]))
    sonnet = route_provider("anthropic", tmp_path, wire)
    reply = await _recorded_reply(sonnet, wire, [_CHECKPOINT, _TEXT])
    opus = route_provider("anthropic", tmp_path, wire, id="claude-opus-5-6")
    wire.replies[:] = [sse_reply([_TEXT])]

    body = await _sent(
        opus,
        wire,
        [_user("Original facts."), reply, _user("Continue.")],
        native_compaction=native_settings(opus),
    )

    assert body["messages"][0]["content"][0]["text"] == "Original facts."
    assert "compaction" not in json.dumps(body["messages"])
    assert reply.provider_data["claude_blocks"][0]["type"] == "compaction"


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["anthropic", "vertexai_claude"])
@pytest.mark.parametrize("native", [False, True])
async def test_canonical_fallback_removes_the_thinking_bound_to_the_checkpoint(
    tmp_path: Path,
    route: str,
    *,
    native: bool,
) -> None:
    """Discarding a checkpoint must not send its signed thinking against the restored prefix."""
    thinking = {"type": "thinking", "thinking": "Internal reasoning.", "signature": "checkpoint-bound"}
    redacted = {"type": "redacted_thinking", "data": "opaque-thinking"}
    later_thinking = {"type": "thinking", "thinking": "Later reasoning.", "signature": "later-bound"}
    later_redacted = {"type": "redacted_thinking", "data": "later-opaque"}
    later_text = {"type": "text", "text": "Later reply."}
    wire = Wire(sse_reply([_TEXT]))
    provider = route_provider(route, tmp_path, wire, id="claude-fable-5-1")
    anchor = await _recorded_reply(provider, wire, [_CHECKPOINT, thinking, _TEXT])
    messages = [
        _user("Original facts."),
        anchor,
        _user("Continue."),
        Message(
            role="assistant",
            content="Ready",
            provider_data={"content_blocks": [redacted, _TEXT]},
            redacted_reasoning_content="opaque-thinking",
        ),
        _user("Continue again."),
        Message(
            role="assistant",
            content="Later reply.",
            reasoning_content="Later reasoning.",
            redacted_reasoning_content="later-opaque",
            provider_data={"claude_blocks": [later_thinking, later_redacted, later_text]},
        ),
        _user("Once more."),
        # A turn with stored blocks replays only them, even when stale thinking leaves none.
        Message(
            role="assistant",
            redacted_reasoning_content="only-opaque",
            provider_data={"claude_blocks": [{"type": "redacted_thinking", "data": "only-opaque"}]},
        ),
        _user("Finish."),
    ]
    original = [message.to_dict() for message in messages]
    wire.replies[:] = [sse_reply([_TEXT])]

    replay = native_settings(provider) if native else None
    body = await _sent(provider, wire, messages, native_compaction=replay)

    assert [message.to_dict() for message in messages] == original
    blocks = [block for message in body["messages"] for block in message["content"]]
    if native:
        assert {**_CHECKPOINT} in blocks
        assert thinking in blocks
        assert redacted in blocks
    else:
        assert all(block["type"] not in {"compaction", "thinking", "redacted_thinking"} for block in blocks)
        unmarked = [{key: value for key, value in block.items() if key != "cache_control"} for block in blocks]
        assert {"type": "text", "text": "Original facts."} in unmarked
        assert later_text in unmarked


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["anthropic", "vertexai_claude"])
@pytest.mark.parametrize("pause", [False, True])
async def test_a_raw_context_management_override_owns_the_compaction_policy(
    tmp_path: Path,
    route: str,
    *,
    pause: bool,
) -> None:
    """An SDK body override turns MindRoom's own trigger off and cannot bypass the pause validation."""
    policy = {"edits": [{"type": "compact_20260112", "pause_after_compaction": pause}]}
    wire = Wire(sse_reply([_TEXT]))
    provider = route_provider(
        route,
        tmp_path,
        wire,
        extra_kwargs={
            "betas": ["compact-2026-01-12"],
            "request_params": {"extra_body": {"context_management": policy}},
        },
    )

    assert provider.capabilities.native_compaction is False
    if pause:
        with pytest.raises(ValueError, match="pause_after_compaction"):
            await claude_turn(provider, ModelRequest(messages=[_user("Continue.")]))
        assert wire.requests == []
    else:
        body = await _sent(provider, wire, [_user("Continue.")])
        assert body["context_management"] == policy


@pytest.mark.parametrize("region", ["global", "us", "eu", "us-central1"])
def test_a_vertex_checkpoint_route_is_stable_for_its_endpoint(tmp_path: Path, region: str) -> None:
    """Two builds of the same Vertex model and region label their checkpoints alike, so a rebuild still replays them."""
    wire = Wire(sse_reply([_TEXT]))
    routes = [
        native_settings(route_provider("vertexai_claude", tmp_path, wire, extra_kwargs={"region": region}))
        for _ in range(2)
    ]
    assert routes[0] is not None
    assert routes[0] == routes[1]


# --- Caller-authored compaction policies ----------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["anthropic", "vertexai_claude"])
@pytest.mark.parametrize("raw", [False, True])
async def test_an_authored_checkpoint_replays_after_a_rebuild_without_a_foreign_one(
    tmp_path: Path,
    route: str,
    *,
    raw: bool,
) -> None:
    """A model with its own compaction policy replays its checkpoint and never another model's."""
    wire = Wire(sse_reply([_TEXT]))
    foreign = route_provider(route, tmp_path, wire, id="claude-opus-5-6")
    foreign_block = {"type": "compaction", "content": "Foreign model summary"}
    old = await _recorded_reply(foreign, wire, [foreign_block, _TEXT])
    policy_kwargs: dict[str, Any] = (
        {"request_params": {"extra_body": {"context_management": _POLICY}}} if raw else {"context_management": _POLICY}
    )
    authored = {"betas": ["compact-2026-01-12"], **policy_kwargs}
    model = route_provider(route, tmp_path, wire, extra_kwargs=authored)
    replay = native_settings(model, threshold=None, allow_authored=True)
    assert replay is not None
    assert replay.threshold is None
    messages = [_user("Original facts"), old, _user("Continue")]
    wire.replies[:] = [sse_reply([_CHECKPOINT, _TEXT], usage=_COMPACTION_USAGE)]
    first = await claude_turn(model, ModelRequest(messages=messages, native_compaction=replay))
    first_body = wire.body()
    rebuilt = route_provider(route, tmp_path, wire, extra_kwargs=authored)
    rebuilt_replay = native_settings(rebuilt, threshold=None, allow_authored=True)
    wire.replies[:] = [sse_reply([_TEXT])]

    second = await _sent(
        rebuilt,
        wire,
        [*messages, _assistant(first), _user("Again")],
        native_compaction=rebuilt_replay,
    )

    assert first_body["context_management"] == _POLICY
    assert "Foreign model summary" not in json.dumps(first_body["messages"])
    assert second["context_management"] == _POLICY
    blocks = [block for message in second["messages"] for block in message["content"]]
    assert _CHECKPOINT in blocks
    assert foreign_block not in blocks


@pytest.mark.parametrize("change", ["none", "model", "summary", "missing_threshold", "openai"])
def test_an_authored_approval_restore_requires_a_compatible_saved_policy(tmp_path: Path, change: str) -> None:
    """A saved authored policy survives a pause without enabling automatic or foreign replay."""
    wire = Wire(sse_reply([_TEXT]))
    authored = {"context_management": _POLICY}
    paused = route_provider("anthropic", tmp_path, wire, extra_kwargs=authored)
    saved = native_settings(paused, threshold=None, allow_authored=True)
    assert saved is not None
    checkpoint = Message(role="assistant", content="Ready", provider_data={"claude_blocks": [_CHECKPOINT, _TEXT]})
    record_native_checkpoint(checkpoint, [_CHECKPOINT, _TEXT], saved)
    latest = Message(role="assistant", content="Waiting for approval")
    record_native_checkpoint(latest, [], saved)
    if change == "missing_threshold":
        assert isinstance(latest.meta.native_compaction, dict)
        latest.meta.native_compaction.pop("threshold")
    run = _completed_run("paused", messages=[checkpoint, _user("Continue"), latest])
    session = _session("session", runs=[run])
    if change == "summary":
        session.summary = ScopeSummary(text="New portable summary", updated_at=datetime.now(UTC))
    rebuilt = (
        responses_adapter(tmp_path)
        if change == "openai"
        else route_provider(
            "anthropic",
            tmp_path,
            wire,
            id="claude-opus-5-6" if change == "model" else "claude-sonnet-5-6",
            extra_kwargs=authored,
        )
    )

    restored = restore_native_history(rebuilt, persisted_run=run, session=session)

    assert restored is not None
    if change == "none":
        assert restored.native_compaction is not None
        assert restored.native_compaction.threshold is None
    else:
        assert restored.native_compaction is None


# --- Legacy manual thinking -----------------------------------------------------------------------------------

_MANUAL = {"type": "enabled", "budget_tokens": 1024}


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore:Using Claude with claude-opus-4-6.*:UserWarning")
@pytest.mark.parametrize("model_id", ["claude-sonnet-4-6", "claude-opus-4-6"])
@pytest.mark.parametrize("route", ["anthropic", "vertexai_claude"])
@pytest.mark.parametrize("source", ["typed", "top", "raw"])
async def test_manual_thinking_survives_a_checkpoint_fallback(
    tmp_path: Path,
    model_id: str,
    route: str,
    source: str,
) -> None:
    """Manual thinking must stay unchanged inside a tool turn, so a fallback to canonical history keeps it."""
    thinking = {"type": "thinking", "thinking": "Need a lookup.", "signature": "original-signature"}
    tool_use = {"type": "tool_use", "id": "toolu_lookup", "name": "lookup", "input": {}}
    settings: dict[str, Any] = {
        "max_tokens": 4096,
        "thinking": _MANUAL if source == "typed" else {"type": "adaptive"},
    }
    if source == "raw":
        settings["request_params"] = {"extra_body": {"thinking": _MANUAL}}
    elif source == "top":
        settings["request_params"] = {"thinking": _MANUAL}
    wire = Wire(sse_reply([_TEXT]))
    provider = route_provider(route, tmp_path, wire, id=model_id, extra_kwargs=settings)
    anchor = await _recorded_reply(provider, wire, [_CHECKPOINT, _TEXT])
    messages = [_user("Original launch facts."), anchor, _user("Look up the status.")]
    wire.replies[:] = [sse_reply([thinking, tool_use], stop_reason="tool_use")]
    native = native_settings(provider)
    lookup = await claude_turn(provider, ModelRequest(messages=messages, native_compaction=native))
    messages = [
        *messages,
        _assistant(lookup),
        Message(role="tool", tool_call_id="toolu_lookup", content="Found it. " * 5000),
    ]
    original = [message.to_dict() for message in messages]
    wire.replies[:] = [sse_reply([_TEXT])]

    # Mid-turn compaction turns native replay off when a checkpoint cannot keep the request in its window.
    body = await _sent(provider, wire, messages)

    effective = body.get("thinking", body.get("extra_body", {}).get("thinking"))
    assert effective == _MANUAL
    latest = next(message for message in reversed(body["messages"]) if message["role"] == "assistant")
    assert latest["content"] == [thinking, tool_use]
    assert "compaction" not in {block["type"] for message in body["messages"] for block in message["content"]}
    assert [message.to_dict() for message in messages] == original


@pytest.mark.parametrize(
    ("request_params", "expected_thinking", "keep_thinking"),
    [
        ({"thinking": {"type": "adaptive"}}, {"type": "adaptive"}, False),
        ({"extra_body": {"thinking": None}}, None, False),
        ({"extra_body": {"thinking": {"type": "adaptive"}}}, {"type": "adaptive"}, False),
        (
            {"thinking": {"type": "adaptive"}, "extra_body": {"thinking": _MANUAL}},
            _MANUAL,
            True,
        ),
    ],
)
@pytest.mark.asyncio
async def test_thinking_overrides_align_the_replay_with_the_effective_mode(
    tmp_path: Path,
    request_params: dict[str, Any],
    expected_thinking: dict[str, Any] | None,
    *,
    keep_thinking: bool,
) -> None:
    """The raw request overrides decide the thinking mode, and with it whether stale thinking may replay."""
    redacted = {"type": "redacted_thinking", "data": "unchanged-redacted-thinking"}
    wire = Wire(sse_reply([_TEXT]))
    provider = route_provider(
        "vertexai_claude",
        tmp_path,
        wire,
        id="claude-sonnet-4-6",
        extra_kwargs={"thinking": _MANUAL, "request_params": request_params},
    )
    reply = await _recorded_reply(provider, wire, [_CHECKPOINT, redacted, _TEXT])

    projected, _ = native_replay_messages_for_route(
        [_user("Original facts."), reply, _user("Continue.")],
        route=None,
        manual_thinking=(provider.settings.effective_thinking() or {}).get("type") == "enabled",
    )

    assert provider.settings.effective_thinking() == expected_thinking
    assert (redacted in (projected[1].provider_data or {})["claude_blocks"]) is keep_thinking
    assert (reply.provider_data or {})["claude_blocks"][1] == redacted
