"""Render a cold Claude Code prompt or plan continuation from the matching parked answer."""

from __future__ import annotations

import json
from itertools import groupby
from typing import TYPE_CHECKING, Any

from mindroom.llm.errors import InlineFileRejection, InvalidRequest
from mindroom.llm.media import File
from mindroom.llm.messages import tool_result_view
from mindroom.providers import session_prompt
from mindroom.providers.anthropic.wire import document_block, image_block
from mindroom.providers.claude_code.tool_naming import called_name

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.llm.messages import Message
    from mindroom.providers.session_prompt import Answer, PromptPart

__all__ = [
    "plan_continuation",
    "rebuild_input",
]


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _blocks(parts: Sequence[PromptPart], provider: str, rejected: set[str]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, str):
            block = _text(part)
        elif isinstance(part, File):
            try:
                block = document_block(part, provider, strict=True)
            except InvalidRequest:
                block = None  # The local reader could not read this document.
            if block is None:
                rejected.add(part.id)
        else:
            block = image_block(part, provider)
        if block is not None:
            blocks.append(block)
    return blocks


def _reject_documents(rejected: set[str], provider: str) -> None:
    if rejected:
        ids = frozenset(rejected)
        error = InvalidRequest(
            "Claude Code requires a readable inline PDF or text document.",
            provider=provider,
            rejected_media=ids,
        )
        error.inline_file_rejection = InlineFileRejection(ids, None)
        raise error


def _merged(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return ``blocks`` with each run of text blocks joined into one, a line each."""
    merged: list[dict[str, Any]] = []
    for is_text, run in groupby(blocks, key=lambda block: block["type"] == "text"):
        if is_text:
            merged.append(_text("\n".join(block["text"] for block in run)))
        else:
            merged.extend(run)
    return merged


def rebuild_input(messages: Sequence[Message], provider: str) -> tuple[str, list[dict[str, Any]]]:
    """Render the system prompt and one user message that give a new Claude Code process ``messages``."""
    system, history, current = session_prompt.checkpoint_parts(messages, called_name)
    rejected: set[str] = set()
    blocks = _blocks(history, provider, rejected) + (
        _blocks(current, provider, rejected) or [_text(session_prompt.CONTINUE_TEXT)]
    )
    _reject_documents(rejected, provider)
    return system, _merged(blocks)


def _mcp_images(message: Message, provider: str) -> list[dict[str, Any]]:
    blocks = [block for image in message.images or () if (block := image_block(image, provider)) is not None]
    return [{"type": "image", "data": b["source"]["data"], "mimeType": b["source"]["media_type"]} for b in blocks]


def _mcp_result(message: Message, provider: str) -> dict[str, Any]:
    result = tool_result_view(message)
    text = result.content if isinstance(result.content, str) else json.dumps(result.content)
    return {"content": [_text(text), *_mcp_images(message, provider)], "isError": result.is_error}


def plan_continuation(
    answer: Answer,
    tail: Sequence[Message],
    provider: str,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]] | None:
    """Render the waiting MCP results or new user blocks, or None if the process must be rebuilt."""
    plan = session_prompt.plan_continuation(answer, tail)
    if plan is None:
        return None
    if plan.results:
        results = {call_id: _mcp_result(message, provider) for call_id, message in plan.results.items()}
        if plan.media is not None:
            results[answer.call_ids[0]]["content"] += _mcp_images(plan.media, provider)
        return results, []
    rejected: set[str] = set()
    blocks = _blocks(session_prompt.user_parts(plan.users), provider, rejected)
    _reject_documents(rejected, provider)
    return ({}, _merged(blocks)) if blocks else None
