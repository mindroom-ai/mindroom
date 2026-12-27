"""The typed job result payload and its versioned, non-executable encoding of tool values and their media."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import stat
from dataclasses import asdict, dataclass, field, is_dataclass
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mindroom.llm.media import Audio, File, Image, Video
from mindroom.tool_jobs.legacy_results import LEGACY_TOOL_VALUE_TAG, drop_legacy_payload_fields
from mindroom.tool_system.tool_function import ToolValue

if TYPE_CHECKING:
    from mindroom.tool_jobs.runtime import BackgroundJob, EncodedResultPayload, ToolJobRuntime

__all__ = [
    "SHELL_PREVIEW_HEADER",
    "ToolResultPayload",
    "encode_result_payload",
    "encode_tool_result",
    "read_result_payload",
]

_MEDIA = {kind.__name__: kind for kind in (Image, Audio, Video, File)}
# The media of a tool value under the field names saved payloads use.
_TOOL_VALUE_MEDIA = ("images", "audios", "videos", "files")
_MAX_ENCODED_RESULT_BYTES = 64 * 1024 * 1024
_SHELL_PREVIEW_METADATA: dict[str, object] = {"inspection_preview_safe": True}
# The journal serializes the envelope in insertion order. Inspect the header without loading a full result.
SHELL_PREVIEW_HEADER = json.dumps(_SHELL_PREVIEW_METADATA)[:-1] + ","
_SUMMARY_TRUNCATED_NOTICE = "[Truncated: only the start of this runtime message was saved.]"


@dataclass(frozen=True)
class ToolResultPayload:
    """Everything a consumer reads back from one finished job, stored once."""

    value: Any
    state_delta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    counts_as_tool_failure: bool = True
    project_workflow_budget_stop: bool = True
    inspectable_shell_preview: bool = field(default=False, compare=False)


def _size_error() -> ValueError:
    return ValueError(f"Durable tool result exceeds the {_MAX_ENCODED_RESULT_BYTES}-byte encoded JSON limit.")


@dataclass
class _FileAllowance:
    """Raw artifact bytes one encoding may still read, so many files cannot exhaust memory before the size check."""

    remaining: int


def _file_bytes(path: Path, allowance: _FileAllowance) -> bytes:
    """Read a local artifact within the remaining allowance, even if the file grows meanwhile.

    Worker code can replace a workspace file, so only a regular file whose last component is no link is read, and a
    FIFO cannot stall the read.
    """
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            msg = "A tool result's file must be a regular file."
            raise ValueError(msg)
        if info.st_size > allowance.remaining:
            raise _size_error()
        with os.fdopen(descriptor, "rb", closefd=False) as source:
            raw = source.read(allowance.remaining + 1)
    finally:
        os.close(descriptor)
    if len(raw) > allowance.remaining:
        raise _size_error()
    allowance.remaining -= len(raw)
    return raw


def _self_reference_error() -> ValueError:
    return ValueError("it refers to itself")


def _refuse_self_reference(value: Any, ancestors: frozenset[int]) -> None:  # noqa: ANN401 - Any metadata value.
    """Refuse a value inside itself along the dataclasses, dicts, lists, and tuples that ``asdict`` copies."""
    if id(value) in ancestors:
        raise _self_reference_error()
    if is_dataclass(value) and not isinstance(value, type):
        items = [getattr(value, item.name) for item in dataclass_fields(value)]
    elif isinstance(value, dict):
        items = list(value.values())
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return
    inner = ancestors | {id(value)}
    for item in items:
        _refuse_self_reference(item, inner)


def _encode(value: Any, allowance: _FileAllowance, ancestors: frozenset[int]) -> Any:  # noqa: ANN401, C901, PLR0911 - One explicit branch per supported wire tag.
    if id(value) in ancestors:
        # A container inside itself would never finish encoding.
        raise _self_reference_error()
    if isinstance(value, ToolValue):
        fields: dict[str, Any] = {"content": value.content}
        if value.structured_content is not None:
            fields["structured_content"] = value.structured_content
        fields.update({name: list(getattr(value, name)) for name in _TOOL_VALUE_MEDIA})
        return {"type": "ToolValue", "value": _encode(fields, allowance, ancestors)}
    if isinstance(value, (Image, Audio, Video, File)):
        # asdict() copies the metadata deeply and would never finish copying one inside itself.
        _refuse_self_reference(value.metadata, frozenset())
        fields = asdict(value)
        if value.filepath is not None:
            fields["filepath"] = None
            # Bytes the tool returned stand; its path is read only when they are missing.
            if value.content is None:
                fields["content"] = _file_bytes(Path(value.filepath), allowance)
        return {"type": type(value).__name__, "value": _encode(fields, allowance, ancestors)}
    if isinstance(value, bytes):
        return {"type": "bytes", "value": base64.b64encode(value).decode("ascii")}
    if isinstance(value, Path):
        return {"type": "path", "value": str(value)}
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            # Keys such as 1 and "1" would collide as text, so the whole mapping keeps the text the model reads inline.
            return str(value)
        inner = ancestors | {id(value)}
        return {"type": "dict", "value": {key: _encode(item, allowance, inner) for key, item in value.items()}}
    if isinstance(value, (list, tuple)):
        kind = "tuple" if isinstance(value, tuple) else "list"
        inner = ancestors | {id(value)}
        return {"type": kind, "value": [_encode(item, allowance, inner) for item in value]}
    if value is None or isinstance(value, (str, int, bool)) or (isinstance(value, float) and math.isfinite(value)):
        return value
    # Any other value, such as a datetime or a driver's own type, keeps the text the model reads for it inline.
    return str(value)


def _decode(value: Any) -> Any:  # noqa: ANN401, PLR0911 - One explicit branch per supported wire tag.
    if not isinstance(value, dict):
        return value
    kind, data = value["type"], value["value"]
    if kind == "dict":
        return {key: _decode(item) for key, item in data.items()}
    if kind == "list":
        return [_decode(item) for item in data]
    if kind == "tuple":
        return tuple(_decode(item) for item in data)
    if kind == "bytes":
        return base64.b64decode(data, validate=True)
    if kind == "path":
        return Path(data)
    if kind in {"ToolValue", LEGACY_TOOL_VALUE_TAG}:
        fields = _decode(data)
        # A legacy value saves null in place of an empty media list; see legacy_results.
        media = {name: tuple(fields[name] or ()) for name in _TOOL_VALUE_MEDIA}
        return ToolValue(content=fields["content"], structured_content=fields.get("structured_content"), **media)
    if kind in _MEDIA:
        return _media(_MEDIA[kind], _decode(data))
    msg = f"Unsupported durable tool result tag: {kind}"
    raise ValueError(msg)


def _media(kind: type[Image | Audio | Video | File], saved: dict[str, Any]) -> Image | Audio | Video | File:
    """Rebuild one medium from the fields its type models, ignoring the rest, as every ``mindroom.llm`` codec does."""
    return kind(**{item.name: saved[item.name] for item in dataclass_fields(kind) if saved.get(item.name) is not None})


def encode_tool_result(value: Any) -> dict[str, Any]:  # noqa: ANN401 - Public SDK value boundary.
    """Encode one supported value in a versioned envelope within the 64 MiB encoded-JSON limit."""
    return _encode_envelope(value, {})


def _encode_envelope(value: Any, metadata: dict[str, object]) -> EncodedResultPayload:  # noqa: ANN401 - Typed result values.
    # Base64 turns every 3 raw artifact bytes into 4 encoded bytes.
    allowance = _FileAllowance(3 * (_MAX_ENCODED_RESULT_BYTES // 4))
    envelope = {**metadata, "version": 1, "value": _encode(value, allowance, frozenset())}
    # Default JSON escapes every non-ASCII character, so its length is the saved byte count.
    if len(json.dumps(envelope, allow_nan=False)) > _MAX_ENCODED_RESULT_BYTES:
        raise _size_error()
    return envelope


def encode_result_payload(payload: ToolResultPayload) -> EncodedResultPayload:
    """Encode a job result, keeping optional shell preview provenance in the outer envelope."""
    fields = vars(payload).copy()
    del fields["inspectable_shell_preview"]
    if payload.project_workflow_budget_stop:
        del fields["project_workflow_budget_stop"]  # Preserve the default wire format.
    # Older readers decode only version and value, and neither the collected result nor admission identity changes.
    return _encode_envelope(fields, _SHELL_PREVIEW_METADATA if payload.inspectable_shell_preview else {})


def _decode_result_payload(envelope: EncodedResultPayload) -> ToolResultPayload:
    if envelope["version"] != 1:
        msg = "Unsupported durable tool result version"
        raise ValueError(msg)
    encoded = envelope["value"]
    return ToolResultPayload(**_decode({**encoded, "value": drop_legacy_payload_fields(encoded["value"])}))


async def read_result_payload(runtime: ToolJobRuntime, job: BackgroundJob) -> ToolResultPayload:
    """Read a ready job's full result from its saved payload; an outcome the runtime authored itself has only its summary."""
    if job.has_result_payload:
        return await asyncio.to_thread(_decode_result_payload, await runtime.read_payload(job))
    if job.summary_truncated:
        return ToolResultPayload(value=f"{job.result}\n{_SUMMARY_TRUNCATED_NOTICE}")
    return ToolResultPayload(value=job.result)
