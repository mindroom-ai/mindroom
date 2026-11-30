"""Bounded CLI projections using the existing workspace and attachment owners."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.agent_cli.json_io import canonical_json
from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.attachments.storage import register_local_attachment
from mindroom.llm.media import Audio, File, Image, Video, named_by_resource
from mindroom.tool_system.output_files import (
    ToolOutputFileRequest,
    finalize_tool_output_file,
    saved_output_envelope,
    write_bytes_to_output_path,
)
from mindroom.tool_system.tool_function import ToolValue, media_reference

if TYPE_CHECKING:
    from mindroom.llm.provider import MediaKind
    from mindroom.tool_system.output_files import ToolOutputFilePolicy
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


# Budget encoded JSON: control characters can expand sixfold on the wire.
_INLINE_BUDGET = 16 * 1024
_TAIL_HEADER = re.compile(
    r"(?:\[worker: [^\n]{1,256}\]\n)?(?:(?:Exit code -?[0-9]+|Stopped after [0-9.e+-]+s\.)\n)?(?:Stderr:\n)?",
)


def _encoded_size(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode())


def _inline_only_result(result: object) -> object:
    if _encoded_size(result) <= _INLINE_BUDGET:
        return result
    if not isinstance(result, str):
        return {"error": "Result exceeds the CLI inline limit and output files are disabled."}
    suffix = "... (truncated)"
    preview = result[: _INLINE_BUDGET - len(suffix) - 2]
    while _encoded_size(preview + suffix) > _INLINE_BUDGET:
        preview = preview[: len(preview) // 2]
    return preview + suffix


def project_cli_result(
    result: object,
    policy: ToolOutputFilePolicy | None,
    tool_name: str,
    allow_output_files: bool = True,
) -> object:
    """Keep CLI results within the receipt budget without writing files for opted-out tools."""
    if not allow_output_files:
        return _inline_only_result(result)
    if policy is None:
        return result
    # ToolExecution already separated media. Don't save an existing receipt as another output file.
    threshold = min(policy.auto_save_threshold_bytes, _INLINE_BUDGET)
    tail_preview = None
    if isinstance(result, str):
        if _encoded_size(result) > _INLINE_BUDGET:
            threshold = 0
        if tool_name == SHELL_FUNCTION:
            header = _tail_header(result)
            body = result[len(header) :].encode()
            tail_preview = header + body[-8192 + len(header.encode()) :].decode(errors="ignore")
    projected = saved_output_envelope(result) or finalize_tool_output_file(
        ToolOutputFileRequest(replace(policy, auto_save_threshold_bytes=threshold), tool_name, None),
        result,
        tail_preview=tail_preview,
    )
    return _bound_saved_preview(projected)


def _tail_header(text: str) -> str:
    match = _TAIL_HEADER.match(text)
    return match[0] if match else ""


def _bound_saved_preview(result: object) -> object:
    if not isinstance(result, dict) or not isinstance(receipt := result.get("mindroom_tool_output"), dict):
        return result
    preview = receipt.get("preview")
    if not isinstance(preview, str) or _encoded_size(result) <= _INLINE_BUDGET:
        return result
    tail = receipt.get("preview_position") == "tail"
    header = _tail_header(preview) if tail else ""
    preview = preview[len(header) :]
    notice = "[Preview shortened for CLI. Saved output file is unchanged.]"
    while _encoded_size(result) > _INLINE_BUDGET:
        half = len(preview) // 2
        preview = preview[len(preview) - half :] if tail else preview[:half]
        receipt["preview"] = f"{header}{notice}\n{preview}" if tail else f"{preview}\n{notice}"
        if not preview:
            break
    return result


def project_tool_search(items: list[dict[str, object]]) -> dict[str, object] | None:
    """Keep the largest ranked prefix that fits the wire budget, or None if no item can fit."""
    size = len(canonical_json({"items": []}))
    truncation_bytes = len(canonical_json({"items": [], "truncated": True})) - size
    fitting = 0
    for index, item in enumerate(items):
        try:
            size += len(canonical_json(item).encode()) + bool(index)  # Comma between items.
        except ValueError:
            break  # This item alone exceeds a whole wire envelope.
        if size > _INLINE_BUDGET:
            break
        if size + truncation_bytes <= _INLINE_BUDGET:
            fitting = index + 1
    else:
        return {"items": items}
    return {"items": items[:fitting], "truncated": True} if fitting else None


def register_cli_media(
    response: ToolValue,
    *,
    context: ToolRuntimeContext | None,
    policy: ToolOutputFilePolicy | None,
    call_id: str,
    deferred: dict[str, ToolValue | None] | None = None,
) -> list[dict[str, object]]:
    """Retain scoped local references while leaving the call's media objects intact."""
    references: list[dict[str, object]] = []
    for kind, item in response.media():
        # Inferred names and types must survive replacing the source with an opaque retained path.
        medium = (
            named_by_resource(item, Path(item.filepath).name)
            if deferred is not None and item.filepath is not None
            else item
        )
        reference = media_reference(kind, medium)
        retained = None
        if not medium.url:
            retained = _register_local_media(
                reference,
                medium,
                kind=kind,
                context=context,
                policy=policy,
                call_id=call_id,
            )
        if deferred is not None:
            # Promotion may happen after the shell has overwritten or removed the original file.
            if retained is not None and medium.filepath is not None:
                medium = replace(medium, filepath=str(retained))
            attachment_id = reference.get("attachment_id")
            if not isinstance(attachment_id, str):
                # URL media (or media that cannot be saved) can still be selected for this shell result.
                attachment_id = f"emit_{uuid4().hex}"
                reference["attachment_id"] = attachment_id
                if not medium.url:
                    reference["error"] = "Only available for media.emit in this shell command"
            deferred[attachment_id] = ToolValue(
                content="",
                images=(medium,) if isinstance(medium, Image) else (),
                audios=(medium,) if isinstance(medium, Audio) else (),
                videos=(medium,) if isinstance(medium, Video) else (),
                files=(medium,) if isinstance(medium, File) else (),
            )
        references.append(reference)
    return references


def _register_local_media(
    reference: dict[str, object],
    item: Image | Audio | Video | File,
    *,
    kind: MediaKind,
    context: ToolRuntimeContext | None,
    policy: ToolOutputFilePolicy | None,
    call_id: str,
) -> Path | None:
    filepath = item.filepath
    content = item.content
    filename = item.filename if isinstance(item, File) else None
    path = Path(filepath) if filepath else None
    if path is None and isinstance(content, bytes) and policy is not None:
        relative = f"mindroom_tool_outputs/media-{uuid4().hex}"
        saved = write_bytes_to_output_path(policy, relative, content)
        if not isinstance(saved, str):
            path = saved.absolute_path
            reference["path"] = relative
    if path is not None and context is not None and context.storage_path is not None:
        record = register_local_attachment(
            context.storage_path,
            path,
            kind=kind,
            filename=filename or path.name,
            mime_type=item.mime_type,
            room_id=context.room_id,
            thread_id=context.resolved_thread_id,
            source_event_id=call_id,
            sender=context.requester_id,
        )
        if record is not None:
            reference["attachment_id"] = record.attachment_id
            if record.attachment_id not in context.runtime_attachment_ids:
                context.runtime_attachment_ids.append(record.attachment_id)
            return record.local_path
    reference["error"] = "Attachment reference unavailable; media retained in Bash result"
    return None


def schema_context_document(result: dict[str, object]) -> str:
    """Serialize a complete authorized descriptor for the existing paged context reader."""
    return json.dumps(result, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
