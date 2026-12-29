"""Copilot's rendering of a checkpoint and a live session's new messages and tool results."""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING

from copilot.tools import ToolBinaryResult, ToolResult

from mindroom.llm.errors import InlineFileRejection, InvalidRequest
from mindroom.llm.media import File, canonical_mime_type, image_mime_type, named_mime_type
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

__all__ = ["Documents", "plan_continuation", "rebuild_input"]

# Generic display name -> (scoped media ID, submitted MIME). Neither IDs nor local names go into SDK metadata.
type Documents = dict[str, tuple[str, str]]


def _image(image: Image, provider: str) -> tuple[str, str] | None:
    data = image.content
    if data is None and image.filepath is not None:
        data = read_media_bytes(image.filepath, media_id=image.id, kind="image", provider=provider)
    return (base64.b64encode(data).decode("ascii"), image_mime_type(image, data)) if data else None


def _document(file: File, provider: str) -> tuple[str, str] | None:
    data = file.content.encode("utf-8") if isinstance(file.content, str) else file.content
    if file.filepath is not None:
        data = read_media_bytes(file.filepath, media_id=file.id, kind="file", provider=provider)
    if not data:
        return None
    mime = canonical_mime_type(file.mime_type)
    if mime in {None, "application/octet-stream"}:
        mime = named_mime_type(file.filename or file.filepath or "") or "application/octet-stream"
    return base64.b64encode(data).decode("ascii"), mime


def _render(
    parts: Iterable[PromptPart],
    provider: str,
    attachments: list[Attachment],
    documents: Documents,
    rejected: set[str],
) -> list[str]:
    lines: list[str] = []
    for part in parts:
        if isinstance(part, str):
            lines.append(part)
            continue
        index = len(attachments) + 1
        if isinstance(part, File):
            try:
                document = _document(part, provider)
            except InvalidRequest:
                document = None  # The local reader could not read this document.
            if document is None:
                rejected.add(part.id)
                continue
            data, mime = document
            name = f"Document {index}"
            documents[name] = (part.id, mime)
        elif (image := _image(part, provider)) is not None:
            data, mime = image
            name = f"Image {index}"
        else:
            continue
        attachments.append({"type": "blob", "data": data, "mimeType": mime, "displayName": name})
        lines.append(f"[{name}]")
    return lines


def _reject_documents(rejected: set[str], provider: str) -> None:
    if rejected:
        ids = frozenset(rejected)
        error = InvalidRequest(
            "GitHub Copilot requires readable document bytes for inline input.",
            provider=provider,
            rejected_media=ids,
        )
        error.inline_file_rejection = InlineFileRejection(ids, None)
        raise error


def rebuild_input(messages: Sequence[Message], provider: str) -> tuple[str, str, list[Attachment], Documents]:
    """Give a fresh session its system text, checkpoint, and current user input with inline media."""
    system, history, current = session_prompt.checkpoint_parts(messages, wire_name)
    attachments: list[Attachment] = []
    documents: Documents = {}
    rejected: set[str] = set()
    lines = _render(history, provider, attachments, documents, rejected) + (
        _render(current, provider, attachments, documents, rejected) or [session_prompt.CONTINUE_TEXT]
    )
    _reject_documents(rejected, provider)
    return system, "\n".join(lines), attachments, documents


def _result(message: Message, media: Message | None, provider: str) -> ToolResult:
    result = tool_result_view(message)
    text = result.content if isinstance(result.content, str) else json.dumps(result.content)
    images = [*(message.images or ()), *(media.images or () if media is not None else ())]
    binaries = [
        ToolBinaryResult(type="image", data=image[0], mime_type=image[1])
        for item in images
        if (image := _image(item, provider)) is not None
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
) -> tuple[dict[str, ToolResult], str, list[Attachment], Documents] | None:
    """Render new tool results or a new user prompt, or None if the session must be rebuilt."""
    plan = session_prompt.plan_continuation(answer, tail)
    if plan is None:
        return None
    if plan.results:
        return (
            {call_id: _result(message, plan.media, provider) for call_id, message in plan.results.items()},
            "",
            [],
            {},
        )
    attachments: list[Attachment] = []
    documents: Documents = {}
    rejected: set[str] = set()
    prompt = "\n".join(_render(session_prompt.user_parts(plan.users), provider, attachments, documents, rejected))
    _reject_documents(rejected, provider)
    return ({}, prompt, attachments, documents) if prompt else None
