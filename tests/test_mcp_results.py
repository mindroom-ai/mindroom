"""Tests for MCP tool result conversion."""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING

import pytest
from mcp.types import (
    AudioContent,
    BlobResourceContents,
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
)

from mindroom.mcp import results
from mindroom.mcp.errors import MCPToolCallError
from mindroom.mcp.results import tool_value_from_call_result
from mindroom.tool_system.invocation import client_tool_result
from mindroom.tool_system.output_files import ToolOutputFilePolicy, finalize_tool_output_file, prepare_tool_output_file
from mindroom.tool_system.progress import structured_tool_result

if TYPE_CHECKING:
    from pathlib import Path


def test_tool_value_from_call_result_converts_text_images_and_resources() -> None:
    """Convert mixed MCP content blocks into one tool value."""
    image_bytes = b"fake-image"
    result = tool_value_from_call_result(
        "demo",
        CallToolResult(
            content=[
                TextContent(type="text", text="hello"),
                ImageContent(type="image", data=base64.b64encode(image_bytes).decode("utf-8"), mime_type="image/png"),
                EmbeddedResource(
                    type="resource",
                    resource=TextResourceContents(
                        uri="file:///tmp/demo.txt",
                        text="embedded text",
                        mime_type="text/plain",
                    ),
                ),
                ResourceLink(
                    type="resource_link",
                    uri="file:///tmp/other.txt",
                    name="other",
                    title="Other",
                    description="linked resource",
                ),
            ],
            structured_content={"ok": True},
        ),
    )
    assert result.content == (
        "hello\n\nEmbedded resource file:///tmp/demo.txt: embedded text\n\n"
        'Resource link: file:///tmp/other.txt | title=Other | description=linked resource\n\n{"ok":true}'
    )
    assert result.images
    assert result.images[0].content == image_bytes
    attachments = [{"kind": "image", "mime_type": "image/png"}]
    assert client_tool_result(result) == {"content": result.content, "attachments": attachments}
    assert client_tool_result(result, structured=True) == {"content": {"ok": True}, "attachments": attachments}


@pytest.mark.parametrize("payload", [{}, {"items": [{"name": "café", "value": None}]}])
def test_mcp_explicit_payload_requires_opt_in_at_projection(payload: dict[str, object]) -> None:
    """Keep MCP presentation text unless the client explicitly asks for JSON, regardless of execution scope."""
    presentation = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    blocks: list[ContentBlock] = [TextContent(type="text", text=presentation)]
    result = tool_value_from_call_result("demo", CallToolResult(content=blocks, structured_content=payload))
    text_only = tool_value_from_call_result("demo", CallToolResult(content=blocks))
    assert result.structured_content == payload
    assert client_tool_result(result) == client_tool_result(text_only) == presentation
    with structured_tool_result():
        assert client_tool_result(result) == presentation
    assert client_tool_result(result, structured=True) == payload
    assert client_tool_result(text_only, structured=True) == presentation
    assert client_tool_result(presentation, structured=True) == presentation


def test_mirrored_structured_content_writes_one_json_document(tmp_path: Path) -> None:
    """A pretty JSON mirror is compacted, not repeated, in the presentation and redirected file."""
    payload = {"ok": True, "items": [{"name": "東京 ☕", "count": 1}]}
    mirror = TextContent(type="text", text=json.dumps(payload, indent=2, ensure_ascii=False))
    result = tool_value_from_call_result("demo", CallToolResult(content=[mirror], structured_content=payload))

    assert result.content == '{"items":[{"count":1,"name":"東京 ☕"}],"ok":true}'
    assert result.structured_content == payload
    request = prepare_tool_output_file(ToolOutputFilePolicy(tmp_path), tool_name="demo", output_path="result.json")
    assert not isinstance(request, dict)
    finalize_tool_output_file(request, result)
    assert json.loads((tmp_path / "result.json").read_text()) == payload


@pytest.mark.parametrize("forecast_count", [1, 2])
def test_compact_mirror_stays_with_its_label(forecast_count: int) -> None:
    """Replace only the first mirror, leaving a later section intact even if its value also matches."""
    forecast = json.dumps({"count": forecast_count})
    parts = ["Current:", '{"count": 1}', "Forecast:", forecast]
    blocks: list[ContentBlock] = [TextContent(type="text", text=part) for part in parts]
    result = tool_value_from_call_result("demo", CallToolResult(content=blocks, structured_content={"count": 1}))
    assert result.content.split("\n\n") == ["Current:", '{"count":1}', "Forecast:", forecast]


def test_structured_json_is_decoded_once_for_multiple_text_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A result with many valid JSON text blocks must not reparse the full structured payload for each one."""
    rows = [{"id": index} for index in range(5)]
    payload = {"rows": rows}
    compact = json.dumps(payload, separators=(",", ":"))
    documents: list[str] = []
    decode = results._EXACT_JSON.decode

    def record(text: str) -> object:
        documents.append(text)
        return decode(text)

    monkeypatch.setattr(results._EXACT_JSON, "decode", record)
    blocks: list[ContentBlock] = [TextContent(type="text", text=json.dumps(row)) for row in rows]
    tool_value_from_call_result("demo", CallToolResult(content=blocks, structured_content=payload))
    assert documents.count(compact) == 1


@pytest.mark.parametrize("text", ["The operation completed.", '{"ok": 1}'])
def test_distinct_text_is_preserved_with_structured_content(text: str) -> None:
    """Keep prose and differing JSON values even when another text block mirrors the structured payload."""
    blocks: list[ContentBlock] = [TextContent(type="text", text=text), TextContent(type="text", text='{"ok": true}')]
    result = tool_value_from_call_result("demo", CallToolResult(content=blocks, structured_content={"ok": True}))
    assert result.content == f'{text}\n\n{{"ok":true}}'


@pytest.mark.parametrize("text", ['{"value":0.10000000000000001}', '{"value":9,"value":0.1}', '{"value":1e-1}'])
def test_json_deduplication_does_not_round_or_discard_information(text: str) -> None:
    """Rounding, duplicate keys, and alternate numeric spellings cannot make a block a mirror."""
    payload = {"value": 0.1}
    result = tool_value_from_call_result(
        "demo",
        CallToolResult(content=[TextContent(type="text", text=text)], structured_content=payload),
    )
    assert result.content == f'{text}\n\n{{"value":0.1}}'


def test_compact_json_escapes_lone_surrogates_without_escaping_unicode() -> None:
    """A lone surrogate must not make the tool presentation impossible to encode as UTF-8."""
    payload = {"name": "東京\ud800"}
    result = tool_value_from_call_result("demo", CallToolResult(content=[], structured_content=payload))
    assert result.content == r'{"name":"東京\ud800"}'
    assert json.loads(result.content.encode("utf-8")) == payload


def test_tool_value_from_call_result_raises_on_error() -> None:
    """Do not turn an MCP failure into success even if it includes media and structured data."""
    with structured_tool_result(), pytest.raises(MCPToolCallError) as error:
        tool_value_from_call_result(
            "demo",
            CallToolResult(
                content=[
                    TextContent(type="text", text="tool exploded"),
                    ImageContent(type="image", data="aW1hZ2U=", mime_type="image/png"),
                ],
                is_error=True,
                structured_content={"code": "boom"},
            ),
        )
    assert error.value.server_id == "demo"
    assert str(error.value) == 'tool exploded\nstructuredContent={"code":"boom"}'


def test_tool_value_from_call_result_summarizes_binary_embedded_resources() -> None:
    """Summarize embedded binary resources instead of inlining opaque bytes."""
    result = tool_value_from_call_result(
        "demo",
        CallToolResult(
            content=[
                EmbeddedResource(
                    type="resource",
                    resource=BlobResourceContents(
                        uri="file:///tmp/demo.bin",
                        blob=base64.b64encode(b"abc").decode("utf-8"),
                        mime_type="application/octet-stream",
                    ),
                ),
            ],
        ),
    )
    assert "binary blob" in result.content


def test_tool_value_from_call_result_converts_audio_blocks() -> None:
    """Convert MCP audio content blocks into audio media."""
    audio_bytes = b"fake-audio"
    result = tool_value_from_call_result(
        "demo",
        CallToolResult(
            content=[
                AudioContent(
                    type="audio",
                    data=base64.b64encode(audio_bytes).decode("utf-8"),
                    mime_type="audio/ogg",
                ),
            ],
        ),
    )
    assert result.audios
    assert result.audios[0].content == audio_bytes
    assert result.audios[0].mime_type == "audio/ogg"


def test_tool_value_from_call_result_keeps_invalid_base64_media_as_utf8_bytes() -> None:
    """Keep permissive MCP media decoding for non-base64 payloads."""
    image_data = "not-base64-image"
    audio_data = "not-base64-audio"
    result = tool_value_from_call_result(
        "demo",
        CallToolResult(
            content=[
                ImageContent(type="image", data=image_data, mime_type="image/png"),
                AudioContent(type="audio", data=audio_data, mime_type="audio/wav"),
            ],
        ),
    )
    assert result.images
    assert result.images[0].content == image_data.encode("utf-8")
    assert result.images[0].mime_type == "image/png"
    assert result.audios
    assert result.audios[0].content == audio_data.encode("utf-8")
    assert result.audios[0].mime_type == "audio/wav"
