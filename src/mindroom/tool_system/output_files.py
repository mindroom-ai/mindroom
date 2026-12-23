"""Central support for redirecting tool output into workspace files."""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import re
import stat
import uuid
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, is_dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from pydantic import BaseModel

from mindroom.atomic_file import atomic_write_file_at
from mindroom.constants import DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES, DEFAULT_TOOL_OUTPUT_MAX_BYTES
from mindroom.logging_config import get_logger
from mindroom.path_confinement import (
    is_git_metadata_path,
    open_directory_within_root,
    resolve_relative_path_within_root_preserving_leaf,
    sweep_generated_output,
)
from mindroom.tool_system.progress import note_tool_output_write, structured_result_requested
from mindroom.tool_system.tool_function import (
    OUTPUT_PATH_ARGUMENT,
    ToolOutcome,
    normalize_output_path_argument,
    observe_raw_tool_result,
    read_tool_value,
)

if TYPE_CHECKING:
    from typing import BinaryIO

    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = [
    "ToolOutputFileHandled",
    "ToolOutputFilePolicy",
    "ToolOutputFileRequest",
    "active_tool_output_file_request",
    "current_tool_output_file_request",
    "current_tool_workdir",
    "finalize_tool_output_file",
    "finalize_tool_output_file_async",
    "output_delivery_succeeded",
    "output_error_receipt",
    "prepare_tool_output_file",
    "publish_output_stream",
    "saved_output_envelope",
    "saved_tool_output_receipt",
    "tool_workdir",
    "validate_output_path",
    "validate_output_path_syntax",
    "with_optional_output_path",
    "with_output_files",
    "write_bytes_to_output_path",
]

logger = get_logger(__name__)

# Beside a workdir, the path is below the saved outputs, which tools working in the workdir open by absolute path.
_WORKDIR_OUTPUT_PATH_ARGUMENT_DESCRIPTION = "Optional path under saved tool outputs dir: save full supported output and return a receipt with its absolute path."
_MAX_BYTES_ENV = "MINDROOM_TOOL_OUTPUT_REDIRECT_MAX_BYTES"
_AUTO_SAVE_PREVIEW_BYTES = 8192
_AUTO_SAVE_ROOT = "mindroom_tool_outputs"
_AUTO_SAVE_NAME = re.compile(
    r"(?:[A-Za-z0-9_-]{1,80}-auto-[0-9a-f]{32}\.(?:txt|json|bin)|shell-spill-[0-9a-f]{32}\.txt)",
)
_AUTO_SAVE_READ_HINT = (
    "Do not read this whole file into the conversation. If you have file or shell tools that can access it, "
    "inspect only the lines or fields you need (sandboxed code execution cannot open host files directly)."
)
_TEXT_FALLBACK_HEADER = (
    "MindRoom tool output serialized with text fallback because the result was not JSON-normalizable.\n\n"
)


@dataclass(frozen=True)
class ToolOutputFilePolicy:
    """Resolved policy for one toolkit's model-requested output files."""

    workspace_root: Path
    max_bytes: int = DEFAULT_TOOL_OUTPUT_MAX_BYTES
    auto_save_threshold_bytes: int = DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES
    # Whether the agent's tools work in a directory other than its workspace, as in a headless run with a workdir: every
    # saved output then goes to ``saved_output_dir``, which those tools can read, and receipts name it by absolute path.
    tools_use_workdir: bool = False

    @classmethod
    def from_runtime(
        cls,
        workspace_root: Path,
        runtime_paths: RuntimePaths,
        *,
        auto_save_threshold_bytes: int | None = None,
        tools_use_workdir: bool = False,
    ) -> ToolOutputFilePolicy:
        """Build a policy using the runtime-visible byte cap."""
        return cls(
            workspace_root=workspace_root,
            max_bytes=_output_redirect_max_bytes(runtime_paths),
            auto_save_threshold_bytes=(
                DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES
                if auto_save_threshold_bytes is None
                else auto_save_threshold_bytes
            ),
            tools_use_workdir=tools_use_workdir,
        )

    @classmethod
    @overload
    def for_current_tools(
        cls,
        workspace_root: Path,
        runtime_paths: RuntimePaths,
        *,
        auto_save_threshold_bytes: int | None = None,
    ) -> ToolOutputFilePolicy: ...

    @classmethod
    @overload
    def for_current_tools(
        cls,
        workspace_root: Path | None,
        runtime_paths: RuntimePaths,
        *,
        auto_save_threshold_bytes: int | None = None,
    ) -> ToolOutputFilePolicy | None: ...

    @classmethod
    def for_current_tools(
        cls,
        workspace_root: Path | None,
        runtime_paths: RuntimePaths,
        *,
        auto_save_threshold_bytes: int | None = None,
    ) -> ToolOutputFilePolicy | None:
        """Build a policy for the current tool workdir context, or None without a workspace."""
        if workspace_root is None:
            return None
        return cls.from_runtime(
            workspace_root,
            runtime_paths,
            auto_save_threshold_bytes=auto_save_threshold_bytes,
            tools_use_workdir=current_tool_workdir() is not None,
        )

    @property
    def saved_output_dir(self) -> Path:
        """Return the workspace directory that holds automatically saved outputs."""
        return self.workspace_root / _AUTO_SAVE_ROOT


@dataclass(frozen=True)
class _ValidatedOutputPath:
    requested_path: str
    relative_path: Path
    absolute_path: Path
    overwritten: bool


@dataclass(frozen=True)
class ToolOutputFileRequest:
    """Validated output destination for a direct or externally executed tool call."""

    policy: ToolOutputFilePolicy
    tool_name: str
    path: _ValidatedOutputPath | None


@dataclass(frozen=True)
class ToolOutputFileHandled:
    """A tool owner has accepted responsibility for publishing its output file."""

    result: object


_active_output_request: ContextVar[ToolOutputFileRequest | None] = ContextVar("tool_output_file_request", default=None)
# The directory a headless run's caller chose for its agents' tools to work in, in place of their workspaces.
_TOOL_WORKDIR: ContextVar[Path | None] = ContextVar("tool_workdir", default=None)


@contextmanager
def tool_workdir(workdir: Path | None) -> Iterator[None]:
    """Build the tools of the block's turns to work in ``workdir``, or in their agents' workspaces when None."""
    token = _TOOL_WORKDIR.set(workdir)
    try:
        yield
    finally:
        _TOOL_WORKDIR.reset(token)


def current_tool_workdir() -> Path | None:
    """Return the workdir bound for the tools built now, if any."""
    return _TOOL_WORKDIR.get()


def active_tool_output_file_request() -> ToolOutputFileRequest | None:
    """Return the active output-file request for this call, whether explicit redirect or auto-save."""
    return _active_output_request.get()


def current_tool_output_file_request() -> ToolOutputFileRequest | None:
    """Return the current explicit redirect, for tools that capture before returning."""
    request = _active_output_request.get()
    return request if request is not None and request.path is not None else None


@dataclass(frozen=True)
class _SerializedToolOutput:
    payload: bytes
    format: Literal["text", "json", "binary"]


@dataclass(frozen=True)
class _ToolOutputWriteResult:
    """Result from writing caller-managed bytes to a validated output path."""

    absolute_path: Path
    byte_count: int
    overwritten: bool


def _output_redirect_max_bytes(runtime_paths: RuntimePaths) -> int:
    raw_value = runtime_paths.env_value(_MAX_BYTES_ENV)
    if not raw_value:
        return DEFAULT_TOOL_OUTPUT_MAX_BYTES
    try:
        configured_value = int(raw_value)
    except ValueError:
        configured_value = 0
    if configured_value <= 0:
        logger.warning("invalid_tool_output_redirect_max_bytes", value=raw_value)
        return DEFAULT_TOOL_OUTPUT_MAX_BYTES
    return configured_value


def saved_tool_output_receipt(
    *,
    path: str,
    byte_count: int,
    output_format: Literal["text", "json", "binary"],
    overwritten: bool | None = None,
    sha256: str | None = None,
) -> dict[str, object]:
    """Return the canonical inner ``mindroom_tool_output`` saved-file receipt."""
    receipt: dict[str, object] = {
        "status": "saved_to_file",
        "path": path,
        "bytes": byte_count,
        "format": output_format,
    }
    if overwritten is not None:
        receipt["overwritten"] = overwritten
    if sha256 is not None:
        receipt["sha256"] = sha256
    return receipt


def saved_output_envelope(result: object) -> dict[str, object] | None:
    """Return an already saved output receipt, not text or a redirect failure."""
    if not isinstance(result, dict) or result.keys() != {"mindroom_tool_output"}:
        return None
    inner = cast("dict[str, object]", result)["mindroom_tool_output"]
    if isinstance(inner, dict) and inner.get("status") == "saved_to_file" and isinstance(inner.get("path"), str):
        return {"mindroom_tool_output": dict(inner)}
    return None


def output_delivery_succeeded(result: object, finalized: object) -> bool:
    """Whether a finalizer kept the original result or replaced it with a saved-file receipt."""
    saved = finalized.saved_output if isinstance(finalized, ToolOutcome) else saved_output_envelope(finalized)
    return finalized is result or saved is not None


def output_error_receipt(error: str, metadata: Mapping[str, object] | None = None) -> dict[str, object]:
    """Return the canonical envelope for a refused or unsuccessful publication."""
    return {"mindroom_tool_output": {**(metadata or {}), "status": "error", "error": error}}


def with_optional_output_path(parameters: Mapping[str, Any], *, tools_use_workdir: bool = False) -> dict[str, Any]:
    """Return a copy of ``parameters`` offering MindRoom's reserved output-path argument as its last, optional property.

    With ``tools_use_workdir``, the path is described as relative to the saved tool outputs, where such a policy puts it.
    """
    finished = dict(parameters)
    properties = dict(finished.get("properties") or {})
    output_path_schema: dict[str, Any] = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    if tools_use_workdir:
        output_path_schema["description"] = _WORKDIR_OUTPUT_PATH_ARGUMENT_DESCRIPTION
    properties[OUTPUT_PATH_ARGUMENT] = output_path_schema
    finished["type"] = finished.get("type") or "object"
    finished["properties"] = properties
    required = finished.get("required")
    finished["required"] = (
        [name for name in required if name != OUTPUT_PATH_ARGUMENT] if isinstance(required, list) else []
    )
    return finished


def _path_has_environment_expansion(raw_path: str) -> bool:
    return raw_path.startswith("~") or "$" in raw_path or "%" in raw_path


def _relative_output_path_error(relative_path: Path, *, tools_use_workdir: bool = False) -> str | None:
    if relative_path.is_absolute():
        return "mindroom_output_path must be relative to the workspace."
    if relative_path == Path():
        return "mindroom_output_path must name a file, not the workspace root."
    if any(part == ".." for part in relative_path.parts):
        return "mindroom_output_path must stay inside the workspace."
    if is_git_metadata_path(relative_path):
        return "mindroom_output_path must not target Git metadata ('.git')."
    # Reserve generated names at every mount root, including an implicit output directory under a workdir.
    parts = (_AUTO_SAVE_ROOT, *relative_path.parts) if tools_use_workdir else relative_path.parts
    if len(parts) >= 2 and parts[-2] == _AUTO_SAVE_ROOT and _AUTO_SAVE_NAME.fullmatch(relative_path.name):
        return "mindroom_output_path must not use a reserved auto-save filename."
    return None


def _validate_raw_output_path(raw_path: object, *, tools_use_workdir: bool = False) -> tuple[str, Path] | str:
    if not isinstance(raw_path, str):
        return "mindroom_output_path must be a workspace-relative string path."
    if raw_path.strip() == "":
        return "mindroom_output_path must be a non-empty workspace-relative path."
    if "\x00" in raw_path:
        return "mindroom_output_path must not contain NUL bytes."
    if _path_has_environment_expansion(raw_path):
        return (
            f"mindroom_output_path must be a plain path relative to the agent workspace, but got {raw_path!r}. "
            "Paths must not start with `~` or contain `$` or `%`; pass a workspace-relative path like 'output.json', "
            "then copy the file elsewhere with shell tools if needed."
        )
    relative_path = Path(raw_path)
    error = _relative_output_path_error(relative_path, tools_use_workdir=tools_use_workdir)
    return error if error is not None else (raw_path, relative_path)


def _validate_output_path(
    policy: ToolOutputFilePolicy,
    raw_path: object,
) -> _ValidatedOutputPath | str:
    raw_validation = _validate_raw_output_path(raw_path, tools_use_workdir=policy.tools_use_workdir)
    if isinstance(raw_validation, str):
        return raw_validation

    requested_path, relative_path = raw_validation
    if policy.tools_use_workdir:
        relative_path = Path(_AUTO_SAVE_ROOT, relative_path)
    try:
        candidate = resolve_relative_path_within_root_preserving_leaf(
            policy.workspace_root,
            relative_path,
            field_name=OUTPUT_PATH_ARGUMENT,
            root_label="workspace root",
        )
    except ValueError:
        return "mindroom_output_path must stay inside the workspace."

    parent_error = _validate_parent_components(policy.workspace_root, relative_path.parent)
    if parent_error is not None:
        return parent_error
    if candidate.is_symlink():
        return "mindroom_output_path must not target a symlink."
    if candidate.exists() and candidate.is_dir():
        return "mindroom_output_path must name a file, not an existing directory."
    return _ValidatedOutputPath(
        requested_path=requested_path,
        relative_path=relative_path,
        absolute_path=candidate,
        overwritten=candidate.exists(),
    )


def validate_output_path(policy: ToolOutputFilePolicy, raw_path: object) -> str | None:
    """Validate one output path without creating parent directories or writing bytes."""
    validation = _validate_output_path(policy, raw_path)
    return validation if isinstance(validation, str) else None


def validate_output_path_syntax(raw_path: object) -> str | None:
    """Validate output-path syntax when the destination workspace is remote."""
    validation = _validate_raw_output_path(raw_path)
    return validation if isinstance(validation, str) else None


def _validate_parent_components(workspace_root: Path, relative_parent: Path) -> str | None:
    """Retain directory-type diagnostics after shared symlink validation."""
    message = "mindroom_output_path parent components must be directories."
    try:
        mode = (workspace_root.expanduser() / relative_parent).stat().st_mode
    except FileNotFoundError:
        return None
    except NotADirectoryError:
        return message
    return None if stat.S_ISDIR(mode) else message


def _normalize_json_value(value: object) -> object:  # noqa: PLR0911 - One branch per supported value kind.
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _normalize_json_value(value.value)
    if isinstance(value, BaseModel):
        return _normalize_json_value(value.model_dump(mode="json"))
    if is_dataclass(value) and not isinstance(value, type):
        return _normalize_json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _normalize_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_normalize_json_value(item) for item in value]
    if isinstance(value, set | frozenset):
        return sorted((_normalize_json_value(item) for item in value), key=repr)
    msg = f"Value is not JSON-normalizable: {type(value).__name__}"
    raise TypeError(msg)


def _serialize_tool_output(result: object) -> _SerializedToolOutput | str:
    if isinstance(result, ToolOutcome) and result.saved_output is not None and not any(result.media()):
        result = result.saved_output
    if (value := read_tool_value(result)) is not None:
        if any(value.media()):
            return "Tool media results cannot be redirected to workspace files."
        serialized = _SerializedToolOutput(payload=value.content.encode("utf-8"), format="text")
    elif isinstance(result, str):
        serialized = _SerializedToolOutput(payload=result.encode("utf-8"), format="text")
    elif isinstance(result, bytes | bytearray | memoryview):
        return "Binary tool outputs cannot be redirected to workspace files."
    elif inspect.isgenerator(result) or inspect.isasyncgen(result) or isinstance(result, Iterator):
        return "Generator or stream tool outputs cannot be redirected to workspace files."
    else:
        try:
            normalized = _normalize_json_value(result)
            payload = json.dumps(normalized, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
            serialized = _SerializedToolOutput(payload=payload, format="json")
        except (TypeError, ValueError):
            serialized = _SerializedToolOutput(
                payload=f"{_TEXT_FALLBACK_HEADER}{result}".encode(),
                format="text",
            )
    return serialized


def _preview_payload(payload: bytes) -> str:
    preview_bytes = payload[:_AUTO_SAVE_PREVIEW_BYTES]
    preview = preview_bytes.decode("utf-8", errors="replace").rstrip()
    if len(payload) <= _AUTO_SAVE_PREVIEW_BYTES:
        return preview
    return f"{preview}\n\n[Preview truncated. Full tool output was saved to file.]"


def _safe_tool_name(tool_name: str) -> str:
    safe = "".join(
        char if (char.isascii() and char.isalnum()) or char in {"-", "_"} else "_" for char in tool_name.strip()
    )
    return safe[:80] or "tool"


def _auto_output_path(
    policy: ToolOutputFilePolicy,
    tool_name: str,
    output_format: Literal["text", "json", "binary"],
) -> _ValidatedOutputPath:
    suffix = {"text": "txt", "json": "json", "binary": "bin"}[output_format]
    relative = Path(_AUTO_SAVE_ROOT, f"{_safe_tool_name(tool_name)}-auto-{uuid.uuid4().hex}.{suffix}")
    return _ValidatedOutputPath(
        str(relative),
        relative,
        policy.workspace_root.expanduser().absolute() / relative,
        False,
    )


def _output_size_error(size: int, maximum: int, *, auto_save: bool) -> str:
    kind = "Tool output" if auto_save else "Redirected tool output"
    limit = "byte auto-save limit" if auto_save else "byte limit"
    return f"{kind} is {size} bytes, which exceeds the {maximum} {limit}."


type _OutputSource = bytes | Callable[[BinaryIO], object]


def _write_atomic(
    source: _OutputSource,
    policy: ToolOutputFilePolicy,
    relative_path: Path,
    *,
    file_mode: int | None = None,
    auto_save: bool = False,
) -> int | str:
    if isinstance(source, bytes) and len(source) > policy.max_bytes:
        return _output_size_error(len(source), policy.max_bytes, auto_save=auto_save)
    note_tool_output_write()
    try:
        # Open the workspace as spelled so a workspace replaced by a link is refused, not followed.
        with open_directory_within_root(
            policy.workspace_root.expanduser(),
            relative_path.parent,
            create=True,
        ) as dir_fd:
            name = relative_path.name
            with atomic_write_file_at(dir_fd, name, file_mode=file_mode, replace=not auto_save) as target:
                if isinstance(source, bytes):
                    target.write(source)
                else:
                    source(target)
                byte_count = target.tell()
                if byte_count > policy.max_bytes:
                    raise _OutputTooLargeError(  # noqa: TRY301 - Abort the enclosing atomic transaction.
                        _output_size_error(byte_count, policy.max_bytes, auto_save=auto_save),
                    )
            if auto_save:
                sweep_generated_output(dir_fd, name_pattern=_AUTO_SAVE_NAME, active_names={name}, max_files=128)
    except _OutputTooLargeError as exc:
        return str(exc)
    except OSError as exc:
        logger.warning("tool_output_redirect_write_failed", error_type=type(exc).__name__)
        return "Failed to write redirected tool output."
    return byte_count


class _OutputTooLargeError(ValueError):
    """Abort an atomic write before it can publish an oversized output."""


def write_bytes_to_output_path(
    policy: ToolOutputFilePolicy,
    raw_path: object,
    payload: bytes,
    *,
    file_mode: int | None = None,
) -> _ToolOutputWriteResult | str:
    """Validate and atomically write caller-owned bytes to a MindRoom output path."""
    validated_path = _validate_output_path(policy, raw_path)
    if isinstance(validated_path, str):
        return validated_path

    written = _write_atomic(payload, policy, validated_path.relative_path, file_mode=file_mode)
    if isinstance(written, str):
        return written
    return _ToolOutputWriteResult(validated_path.absolute_path, written, validated_path.overwritten)


def publish_output_stream(
    policy: ToolOutputFilePolicy,
    tool_name: str,
    source: _OutputSource,
    *,
    output_path: str | _ValidatedOutputPath | None = None,
    output_format: Literal["text", "json", "binary"] = "text",
    preview: str | None = None,
    metadata: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Atomically publish bytes or stream chunks to an explicit or generated path and return the receipt."""
    auto_save = output_path is None
    destination: _ValidatedOutputPath | str
    try:
        if output_path is None:
            destination = _auto_output_path(policy, tool_name, output_format)
        else:
            destination = _validate_output_path(policy, output_path) if isinstance(output_path, str) else output_path
            if isinstance(destination, str):
                return output_error_receipt(destination, metadata)
        written = _write_atomic(source, policy, destination.relative_path, auto_save=auto_save)
    except (OSError, ValueError, RuntimeError):
        return output_error_receipt("Failed to write redirected tool output.", metadata)
    if isinstance(written, str):
        return output_error_receipt(written, metadata)
    receipt = saved_tool_output_receipt(
        path=str(destination.absolute_path) if policy.tools_use_workdir else destination.requested_path,
        byte_count=written,
        output_format=output_format,
        overwritten=destination.overwritten,
    )
    if auto_save:
        receipt.update(auto_saved=True, threshold_bytes=policy.auto_save_threshold_bytes, hint=_AUTO_SAVE_READ_HINT)
        if preview is None and isinstance(source, bytes):
            preview = _preview_payload(source)
    if preview is not None:
        receipt["preview"] = preview
    return {"mindroom_tool_output": {**(metadata or {}), **receipt}}


def _auto_save_payload(result: object, policy: ToolOutputFilePolicy) -> _SerializedToolOutput | None:
    if (
        structured_result_requested()
        or saved_output_envelope(result) is not None
        or (isinstance(result, ToolOutcome) and result.saved_output is not None and not any(result.media()))
    ):
        return None
    try:
        serialized = _serialize_tool_output(result)
    except Exception as exc:
        logger.warning("tool_output_auto_save_serialization_failed", error_type=type(exc).__name__)
        return None
    if isinstance(serialized, str) or len(serialized.payload) <= policy.auto_save_threshold_bytes:
        return None
    return serialized


def _publish_serialized(
    request: ToolOutputFileRequest,
    serialized: _SerializedToolOutput,
    original: object,
    *,
    tail_preview: str | None = None,
) -> object:
    # Enforce the size limit before attempting a write: a policy refusal is not a publication failure.
    if request.path is None and (size := len(serialized.payload)) > request.policy.max_bytes:
        return output_error_receipt(_output_size_error(size, request.policy.max_bytes, auto_save=True))
    try:
        published = publish_output_stream(
            request.policy,
            request.tool_name,
            serialized.payload,
            output_path=request.path,
            output_format=serialized.format,
            preview=tail_preview,
            metadata={"preview_position": "tail"} if tail_preview is not None else None,
        )
    except Exception as exc:
        if request.path is not None:
            raise
        logger.warning("tool_output_auto_save_write_failed", error_type=type(exc).__name__)
    else:
        if request.path is not None or saved_output_envelope(published) is not None:
            return published
        logger.warning("tool_output_auto_save_write_failed", error_type="ErrorReceipt")
    return original


def prepare_tool_output_file(
    policy: ToolOutputFilePolicy,
    *,
    tool_name: str,
    output_path: object = None,
) -> ToolOutputFileRequest | dict[str, object]:
    """Validate before tool execution, without creating files or directories."""
    normalized = normalize_output_path_argument(output_path)
    validated = _validate_output_path(policy, normalized) if normalized is not None else None
    if isinstance(validated, str):
        return output_error_receipt(validated)
    return ToolOutputFileRequest(policy=policy, tool_name=tool_name, path=validated)


def _wrap_finalized_outcome(result: object, finalized: object) -> object:
    if (
        isinstance(result, ToolOutcome)
        and (result.is_error or result.turn_disposition is not None)
        and finalized is not result
    ):
        return ToolOutcome(
            content=str(finalized),
            is_error=result.is_error,
            stop_after_call=result.stop_after_call,
            turn_disposition=result.turn_disposition,
            refused_by=result.refused_by,
            counts_as_tool_failure=result.counts_as_tool_failure,
            saved_output=saved_output_envelope(finalized),
        )
    return finalized


def _skips_explicit_output_redirect(result: object) -> bool:
    """Keep tool failures out of the requested artifact, but allow output such as a failed shell command's log."""
    return isinstance(result, ToolOutcome) and result.is_error and result.counts_as_tool_failure


def finalize_tool_output_file(
    request: ToolOutputFileRequest,
    result: object,
    *,
    tail_preview: str | None = None,
) -> object:
    """Apply the shared explicit redirect or large-result policy after execution."""
    if isinstance(result, ToolOutputFileHandled):
        return result.result
    if isinstance(result, ToolOutcome) and result.keep_output_inline:
        return result
    if request.path is not None and _skips_explicit_output_redirect(result):
        request = replace(request, path=None)
    serialized = (
        _serialize_tool_output(result) if request.path is not None else _auto_save_payload(result, request.policy)
    )
    if serialized is None:
        return result
    finalized = (
        output_error_receipt(serialized)
        if isinstance(serialized, str)
        else _publish_serialized(request, serialized, result, tail_preview=tail_preview)
    )
    return _wrap_finalized_outcome(result, finalized)


async def finalize_tool_output_file_async(request: ToolOutputFileRequest, result: object) -> object:
    """Apply explicit redirect or large-result auto-save off the event-loop thread."""
    if isinstance(result, ToolOutputFileHandled):
        return result.result
    if isinstance(result, ToolOutcome) and result.keep_output_inline:
        return result
    if request.path is not None:
        return await asyncio.to_thread(finalize_tool_output_file, request, result)
    if (serialized := _auto_save_payload(result, request.policy)) is None:
        return result
    finalized = await asyncio.to_thread(_publish_serialized, request, serialized, result)
    return _wrap_finalized_outcome(result, finalized)


def with_output_files(function: ToolFunction, policy: ToolOutputFilePolicy) -> ToolFunction:
    """Return ``function`` handling output files, with unset ``strict`` made False and ``mindroom_output_path`` offered when ``offer_output_path`` is set.

    When ``offer_output_path`` is True, its schema offers the argument as its last, optional property. When
    ``offer_output_path`` is False, the schema stays unchanged while the entrypoint still wraps calls so large-result
    auto-save remains active and stray/replayed output-path arguments do not fail with unexpected keyword errors;
    ``strict`` still becomes False so OpenAI's Responses API does not default omitted ``strict`` to True on tools with
    optional parameters. A strict function keeps its schema as its author made it, and a function that takes the
    argument itself, by its entrypoint or its schema, stays as it is too. So does a function that can stop the run
    (``controls_run``): its result answers the run, and a saved one would be a receipt that no longer stops it.
    """
    entry_parameters = inspect.signature(function.entrypoint).parameters
    properties = function.parameters.get("properties")
    if function.strict or function.controls_run:
        return function
    if OUTPUT_PATH_ARGUMENT in entry_parameters or (
        isinstance(properties, Mapping) and OUTPUT_PATH_ARGUMENT in properties
    ):
        logger.debug(
            "tool_output_path_argument_collision",
            function_name=function.name,
            argument_name=OUTPUT_PATH_ARGUMENT,
        )
        return function
    parameters = function.parameters
    if function.offer_output_path:
        parameters = with_optional_output_path(parameters, tools_use_workdir=policy.tools_use_workdir)
    return replace(
        function,
        parameters=parameters,
        strict=False,
        entrypoint=_handling_output_files(function.entrypoint, policy, tool_name=function.name),
        output_file_policy=policy,
    )


def _handling_output_files(
    entrypoint: Callable[..., object],
    policy: ToolOutputFilePolicy,
    *,
    tool_name: str,
) -> Callable[..., object]:
    """Return ``entrypoint`` taking ``mindroom_output_path`` out of each call and saving or redirecting its output.

    A synchronous entrypoint stays synchronous, so preparing the path, the call, and writing the file share its thread.
    An async entrypoint offloads filesystem path validation and output writes off the event-loop thread.
    """
    if inspect.iscoroutinefunction(entrypoint):
        async_entrypoint = cast("Callable[..., Awaitable[object]]", entrypoint)

        @functools.wraps(entrypoint)
        async def async_wrapper(*args: object, mindroom_output_path: object = None, **kwargs: object) -> object:
            if normalize_output_path_argument(mindroom_output_path) is None:
                request = ToolOutputFileRequest(policy=policy, tool_name=tool_name, path=None)
            else:
                prepared = await asyncio.to_thread(
                    prepare_tool_output_file,
                    policy,
                    tool_name=tool_name,
                    output_path=mindroom_output_path,
                )
                if isinstance(prepared, dict):
                    return prepared
                request = prepared
            token = _active_output_request.set(request)
            try:
                with observe_raw_tool_result(None) as observe:
                    result = await async_entrypoint(*args, **kwargs)
                if observe is not None and not isinstance(result, ToolOutputFileHandled):
                    observe(result)
            finally:
                _active_output_request.reset(token)
            return await finalize_tool_output_file_async(request, result)

        return async_wrapper

    @functools.wraps(entrypoint)
    def sync_wrapper(*args: object, mindroom_output_path: object = None, **kwargs: object) -> object:
        request = prepare_tool_output_file(policy, tool_name=tool_name, output_path=mindroom_output_path)
        if isinstance(request, dict):
            return request
        token = _active_output_request.set(request)
        try:
            with observe_raw_tool_result(None) as observe:
                result = entrypoint(*args, **kwargs)
            if observe is not None and not isinstance(result, ToolOutputFileHandled):
                observe(result)
        finally:
            _active_output_request.reset(token)
        return finalize_tool_output_file(request, result)

    return sync_wrapper
