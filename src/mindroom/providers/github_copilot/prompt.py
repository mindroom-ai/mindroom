"""Copilot's rendering of a checkpoint and a live session's new messages and tool results."""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING

from copilot.tools import ToolBinaryResult, ToolResult

from mindroom.llm.media import image_mime_type
from mindroom.llm.messages import tool_result_view
from mindroom.providers import session_prompt
from mindroom.providers.github_copilot.tool_naming import wire_name
from mindroom.providers.media_files import read_media_bytes

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from copilot.session import Attachment

    from mindroom.llm.media import Image
    from mindroom.llm.messages import Message
    from mindroom.providers.session_prompt import Answer, PromptPart

__all__ = ["plan_continuation", "rebuild_input"]


def _image(image: Image, provider: str, *, log_payloads: bool = True) -> tuple[str, str] | None:
    data = image.content
    if data is None and image.filepath is not None:
        data = read_media_bytes(
            image.filepath,
            media_id=image.id,
            kind="image",
            provider=provider,
            log_payloads=log_payloads,
        )
    return (base64.b64encode(data).decode("ascii"), image_mime_type(image, data)) if data else None


def _render(
    parts: Iterable[PromptPart],
    provider: str,
    attachments: list[Attachment],
    *,
    log_payloads: bool = True,
) -> list[str]:
    lines: list[str] = []
    for part in parts:
        if isinstance(part, str):
            lines.append(part)
        elif (image := _image(part, provider, log_payloads=log_payloads)) is not None:
            name = f"Image {len(attachments) + 1}"
            attachments.append({"type": "blob", "data": image[0], "mimeType": image[1], "displayName": name})
            lines.append(f"[{name}]")
    return lines


def rebuild_input(
    messages: Sequence[Message],
    provider: str,
    *,
    log_payloads: bool = True,
) -> tuple[str, str, list[Attachment]]:
    """Give a fresh session the system text, checkpoint, and current user prompt with its inline images."""
    system, history, current = session_prompt.checkpoint_parts(messages, wire_name)
    attachments: list[Attachment] = []
    lines = _render(history, provider, attachments, log_payloads=log_payloads) + (
        _render(current, provider, attachments, log_payloads=log_payloads) or [session_prompt.CONTINUE_TEXT]
    )
    return system, "\n".join(lines), attachments


def _result(message: Message, media: Message | None, provider: str, *, log_payloads: bool = True) -> ToolResult:
    result = tool_result_view(message)
    text = result.content if isinstance(result.content, str) else json.dumps(result.content)
    images = [*(message.images or ()), *(media.images or () if media is not None else ())]
    binaries = [
        ToolBinaryResult(type="image", data=image[0], mime_type=image[1])
        for item in images
        if (image := _image(item, provider, log_payloads=log_payloads)) is not None
    ]
    return ToolResult(
        text_result_for_llm=text,
        result_type="failure" if result.is_error else "success",
        error=text if result.is_error else None,
        binary_results_for_llm=binaries or None,
        skip_large_output_processing=True,
    )


def plan_continuation(
    answer: Answer,
    tail: Sequence[Message],
    provider: str,
    *,
    log_payloads: bool = True,
) -> tuple[dict[str, ToolResult], str, list[Attachment]] | None:
    """Render new tool results or a new user prompt, or None if the session must be rebuilt."""
    plan = session_prompt.plan_continuation(answer, tail)
    if plan is None:
        return None
    if plan.results:
        return (
            {
                call_id: _result(message, plan.media, provider, log_payloads=log_payloads)
                for call_id, message in plan.results.items()
            },
            "",
            [],
        )
    attachments: list[Attachment] = []
    prompt = "\n".join(_render(session_prompt.user_parts(plan.users), provider, attachments, log_payloads=log_payloads))
    return ({}, prompt, attachments) if prompt else None
