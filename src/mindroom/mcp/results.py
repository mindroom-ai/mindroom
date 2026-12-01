"""Helpers for converting MCP tool responses into tool values."""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING

from mcp.types import (
    AudioContent,
    BlobResourceContents,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
)

from mindroom.llm.media import Audio, Image
from mindroom.mcp.errors import MCPToolCallError
from mindroom.tool_system.tool_function import ToolValue

if TYPE_CHECKING:
    from collections.abc import Iterable


def _summarize_embedded_resource(block: EmbeddedResource) -> str:
    resource = block.resource
    if isinstance(resource, TextResourceContents):
        preview = resource.text[:500]
        return f"Embedded resource {resource.uri}: {preview}"
    if isinstance(resource, BlobResourceContents):
        return f"Embedded resource {resource.uri} ({resource.mime_type or 'unknown mime'}, binary blob)"
    return f"Embedded resource {resource.uri} ({resource.mime_type or 'unknown mime'})"


def _summarize_resource_link(block: ResourceLink) -> str:
    details: list[str] = [f"Resource link: {block.uri}"]
    if block.title:
        details.append(f"title={block.title}")
    if block.description:
        details.append(f"description={block.description}")
    if block.mime_type:
        details.append(f"mime={block.mime_type}")
    return " | ".join(details)


def _compact_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _mirrors_structured_content(text: str, structured: str) -> bool:
    try:
        # Compare canonical JSON so values such as true and 1 are not treated as equal.
        return text == structured or _compact_json(json.loads(text)) == structured
    except (ValueError, RecursionError):
        return False


def _text_lines_from_blocks(content_blocks: Iterable[object], structured: str | None) -> list[str]:
    lines: list[str] = []
    for block in content_blocks:
        if isinstance(block, TextContent):
            if structured is None or not _mirrors_structured_content(block.text, structured):
                lines.append(block.text)
        elif isinstance(block, EmbeddedResource):
            lines.append(_summarize_embedded_resource(block))
        elif isinstance(block, ResourceLink):
            lines.append(_summarize_resource_link(block))
    return lines


def _mcp_block_data_as_bytes(data: str) -> bytes:
    try:
        return base64.b64decode(data)
    except Exception:
        return data.encode("utf-8")


def tool_value_from_call_result(server_id: str, result: CallToolResult) -> ToolValue:
    """Convert one MCP call result into a tool value."""
    structured = _compact_json(result.structured_content) if result.structured_content is not None else None
    lines = _text_lines_from_blocks(result.content, structured)
    if result.is_error:
        if structured is not None:
            lines.append(f"structuredContent={structured}")
        message = "\n".join(line for line in lines if line) or "MCP tool call failed"
        raise MCPToolCallError(server_id, message)
    if structured is not None:
        lines.append(structured)
    content = "\n\n".join(line for line in lines if line).strip() or "MCP tool completed successfully."
    return ToolValue(
        content=content,
        structured_content=result.structured_content,
        images=tuple(
            Image(content=_mcp_block_data_as_bytes(block.data), mime_type=block.mime_type)
            for block in result.content
            if isinstance(block, ImageContent)
        ),
        audios=tuple(
            Audio(content=_mcp_block_data_as_bytes(block.data), mime_type=block.mime_type)
            for block in result.content
            if isinstance(block, AudioContent)
        ),
    )
