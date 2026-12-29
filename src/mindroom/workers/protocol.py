"""The requests and responses the primary and its sandbox runners exchange, shared by both sides.

Every model refuses fields it does not declare, and every request names the protocol it speaks, so a
primary and a worker from different releases fail with an error instead of silently dropping what one
of them added.
"""

from __future__ import annotations

import base64
import binascii
import operator
from dataclasses import fields
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from mindroom.config.tool_aliases import canonical_tool_name
from mindroom.inline_byte_limits import MAX_MEDIA_BYTES, MAX_MEDIA_COUNT, MAX_TOTAL_MEDIA_BYTES
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, WorkerScope

__all__ = [
    "MAX_FILE_RESPONSE_LINE",
    "WORKER_PROTOCOL_VERSION",
    "CallEnvironment",
    "CancelRequest",
    "CancelResponse",
    "ExecuteRequest",
    "ExecuteResponse",
    "FailureKind",
    "KillShellScopeRequest",
    "KillShellScopeResponse",
    "LeaseRequest",
    "LeaseResponse",
    "SaveAttachmentRequest",
    "SaveAttachmentResponse",
    "StdinRequest",
    "StdinResponse",
    "ViewFileRequest",
    "ViewFileResponse",
    "WorkerFailure",
    "WorkerFile",
    "WorkerFileBatch",
    "WorkerFileRequest",
    "WorkerFileSelection",
    "WorkerRoute",
]

# 2: workers mount only agent workspaces and never write private-instance identity records.
# 3: /execute streams progress and keep-alive lines before its result line, and job calls have no time limit.
# 4: a shell call's set and removed variables apply over the worker's own environment and workspace script.
# 5: a shell call's PATH directories go first on the command's PATH.
# 6: requests and responses are these typed models, which refuse unknown fields, and each request names its
#    protocol, so mixed releases fail instead of dropping fields; a request names its workspace in `base_dir`.
# 7: a call's arguments arrive as the model sent them, and the worker validates and coerces them.
# 8: a worker pinned to one subagent (`subagent=<id>` in its key) serves its normal worker's workspaces and credentials.
# 9: so does a worker a reply's calls name (`named=<id>` in its key).
# 10: a shell call with `stream_io` streams its command's raw output as frames before its result line, and
#     /execute/{request_id}/stdin writes the command's stdin.
# 11: a shell call with `sandbox` runs in sandbox mode: empty execution env, no workspace env hook, writable worker HOME.
# 12: scoped shell calls carry `shell_scope_id`, report `shell_backgrounded`, and stop on /execute/shell-scope/kill.
# 13: ExecuteResponse carries `is_error` and `counts_as_tool_failure` so failed tool outcomes cross the worker boundary without raising.
# 14: sandbox requests confine runner-side filesystem tools to file_access="workspace" with no shared directory roots.
# 15: shell execution requests use `kill_after` instead of `timeout` in tool kwargs.
# 16: ExecuteRequest config_snapshot may carry ai_policy for worker-side AI-service tool enforcement.
# 17: agent CLI tools list accepts toolkit filtering and tools describe supports multi-function toolkits.
# 18: /execute progress lines carry intact unclipped reports within the redaction budget, never a raw tail.
# 19: runners recognize `thread=` keys and resolve workspace and credential scope from their normal worker key.
# A wire model change bumps this, except an opt-in field declared with ``exclude_if``;
# `tests/test_worker_protocol_schema.py` pins each version's schema.
# 20: explicit named shell dispatch and bounded inline file transfer on /execute.
WORKER_PROTOCOL_VERSION = 20

FailureKind = Literal["tool", "worker"]


class _WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


_EXECUTION_IDENTITY_FIELDS = frozenset(field.name for field in fields(ToolExecutionIdentity))


class WorkerRoute(_WireModel):
    """Which worker a request reaches and on whose behalf, carried by every routed request.

    ``execution_identity`` is written by ``serialize_tool_execution_identity`` and read back by
    ``parse_tool_execution_identity_payload``. ``config_snapshot`` holds the live config fields runners resolve,
    or just ``ai_policy`` for a Docker worker that reads its projected startup config. ``base_dir`` is the calling
    agent's tool workspace, relative to the shared storage root when the request names a worker, which confines it
    before acting in it.
    """

    protocol: int
    worker_key: str | None = None
    worker_scope: WorkerScope | None = None
    routing_agent_name: str | None = None
    execution_identity: dict[str, Any] | None = None
    private_agent_names: list[str] | None = None
    config_snapshot: dict[str, Any] | None = None
    base_dir: str | None = None

    @field_validator("execution_identity")
    @classmethod
    def _refuse_unknown_identity_fields(cls, identity: dict[str, Any] | None) -> dict[str, Any] | None:
        # The identity crosses as its serialized dict, so a field this release does not know is refused here too.
        if identity is not None and (unknown := sorted(set(identity) - _EXECUTION_IDENTITY_FIELDS)):
            msg = f"unknown execution identity fields: {', '.join(unknown)}"
            raise ValueError(msg)
        return identity


class CallEnvironment(_WireModel):
    """How one shell call's own environment changes the worker's, beyond the values sent in ``execution_env``.

    ``set_names`` are the ``execution_env`` variables the call set itself, from plugin hooks or a CLI grant, and
    ``unset_names`` the variables its hooks removed; both apply over the worker's own environment and the
    workspace's ``.mindroom/worker-env.sh``, except where the worker's own composition changed the name (its
    protected names, HOME and its CA bundle). ``path_prepend`` holds the directories the
    call puts first on the command's ``PATH``.
    """

    set_names: list[str] = Field(default_factory=list)
    unset_names: list[str] = Field(default_factory=list)
    path_prepend: list[str] = Field(default_factory=list)


# JSON framing, the largest base64 file set, and the ordinary shell result envelope.
MAX_FILE_RESPONSE_LINE = 4 * ((MAX_TOTAL_MEDIA_BYTES + 2 * MAX_MEDIA_COUNT) // 3) + 8 * 1024 * 1024


def _file_path(value: str) -> str:
    parts = value.split("/")
    if (
        not value.isprintable()
        or "\\" in value
        or ":" in value
        or any(part in {"", ".", ".."} or len(part.encode()) > 255 for part in parts)
        or len(value.encode()) > 1024
    ):
        msg = "Transfer paths must be literal workspace-relative file paths."
        raise ValueError(msg)
    return value


_WorkerFilePath = Annotated[str, Field(min_length=1, max_length=1024), AfterValidator(_file_path)]


def _distinct_files(paths: list[str]) -> list[str]:
    seen: set[str] = set()
    for path in sorted(paths):
        if path in seen or any(path[:index] in seen for index, char in enumerate(path) if char == "/"):
            msg = "Transfer paths must not repeat or contain another file path."
            raise ValueError(msg)
        seen.add(path)
    return paths


_WorkerFilePaths = Annotated[list[_WorkerFilePath], Field(max_length=MAX_MEDIA_COUNT), AfterValidator(_distinct_files)]


def _visible_outputs(paths: list[str]) -> list[str]:
    if any(part.startswith(".") for path in paths for part in path.split("/")):
        msg = "Output paths must not be hidden."
        raise ValueError(msg)
    return paths


_WorkerOutputPaths = Annotated[_WorkerFilePaths, AfterValidator(_visible_outputs)]


class WorkerFileSelection(_WireModel):
    """Names in the authorized workspace, with the same names in the worker workspace."""

    inputs: _WorkerFilePaths = Field(default_factory=list)
    outputs: _WorkerOutputPaths = Field(default_factory=list)


class WorkerFile(_WireModel):
    """One bounded inline file; bytes are never part of a tool's arguments or result."""

    path: _WorkerFilePath
    data: str = Field(max_length=4 * ((MAX_MEDIA_BYTES + 2) // 3), repr=False)


class WorkerFileBatch(_WireModel):
    """An entire direction of the transfer, validated before making any file visible."""

    files: list[WorkerFile] = Field(max_length=MAX_MEDIA_COUNT, repr=False)

    @model_validator(mode="after")
    def _validate_batch(self) -> WorkerFileBatch:
        _distinct_files([file.path for file in self.files])
        if sum(len(file.data) for file in self.files) > 4 * ((MAX_TOTAL_MEDIA_BYTES + 2 * MAX_MEDIA_COUNT) // 3):
            msg = "Worker files exceed the aggregate transfer limit."
            raise ValueError(msg)
        return self

    def decode(self) -> dict[str, bytes]:
        """Check base64 and exact decoded size in both directions, including zero-byte files."""
        result = {}
        remaining = MAX_TOTAL_MEDIA_BYTES
        for file in self.files:
            limit = min(remaining, MAX_MEDIA_BYTES)
            if len(file.data) > 4 * ((limit + 2) // 3):
                msg = "Worker files exceed the transfer size limit."
                raise ValueError(msg)
            try:
                data = base64.b64decode(file.data, validate=True)
            except (ValueError, binascii.Error):
                data = None
            if data is None or len(data) > limit or base64.b64encode(data).decode("ascii") != file.data:
                msg = "Invalid or oversized worker file data."
                raise ValueError(msg)
            result[file.path] = data
            remaining -= len(data)
        return result


class WorkerFileRequest(_WireModel):
    """Inline inputs and the exact output set to read after successful execution."""

    inputs: WorkerFileBatch = Field(repr=False)
    outputs: _WorkerOutputPaths


class ExecuteRequest(WorkerRoute):
    """One tool call, with credentials by lease and the environment execution tools receive."""

    tool_name: Annotated[str, AfterValidator(canonical_tool_name)]
    function_name: str
    args: list[Any] = Field(default_factory=list)
    kwargs: dict[str, Any] = Field(default_factory=dict)
    lease_id: str | None = None
    tool_config_overrides: dict[str, Any] = Field(default_factory=dict)
    tool_init_overrides: dict[str, Any] = Field(default_factory=dict)
    execution_env: dict[str, str] = Field(default_factory=dict, repr=False)
    environment: CallEnvironment = Field(default_factory=CallEnvironment)
    extra_env_passthrough: str | None = None
    # Lets the primary stop this call through /execute/cancel when it stops waiting for it.
    request_id: str | None = Field(default=None, max_length=64)
    # A background job's call runs as long as its tool does, and its tools know they run as part of a job.
    run_as_job: bool = False
    # A shell call whose command's stdout and stderr stream as raw bytes while it runs, for `workers run`.
    stream_io: bool = False
    # Internal dispatch information, never a model-facing shell argument.
    named_shell: Literal["named", "read_only"] | None = Field(default=None, exclude_if=lambda value: value is None)
    files: WorkerFileRequest | None = Field(default=None, exclude_if=lambda value: value is None, repr=False)
    # A sandboxed named-worker call: strips call env, workspace env hook, and shared credentials, with writable HOME.
    sandbox: bool = False
    # Older runners must reject requested exports rather than start a command without them.
    scratch_exports: dict[str, str] = Field(default_factory=dict, exclude_if=operator.not_, repr=False)
    # Turn-scoped shell background owner ID for auto-backgrounding non-job shell calls.
    shell_scope_id: str | None = Field(default=None, max_length=64)
    # The caller stores the result itself: no size moves it to a workspace file, and the answer carries `metadata`.
    structured_result: bool = Field(default=False, exclude_if=operator.not_)


class SaveAttachmentRequest(WorkerRoute):
    """Attachment bytes to write at one path inside the request's workspace."""

    attachment_id: str
    mindroom_output_path: str
    bytes_b64: str
    sha256: str
    size_bytes: int


class ViewFileRequest(WorkerRoute):
    """One image path inside the request's workspace."""

    path: str


class LeaseRequest(_WireModel):
    """Credentials for one upcoming tool call, held by the worker until the call consumes them."""

    protocol: int
    tool_name: Annotated[str, AfterValidator(canonical_tool_name)]
    function_name: str
    credential_overrides: dict[str, Any] = Field(default_factory=dict)
    ttl_seconds: int
    max_uses: int = 1


class CancelRequest(_WireModel):
    """Stop one execute request the primary no longer waits for."""

    protocol: int
    request_id: str = Field(max_length=64)


class StdinRequest(_WireModel):
    """The next bytes, base64, for the stdin of a streamed execute request's command; ``eof`` closes it after them.

    ``seq`` counts a command's chunks from 0, so a chunk sent twice is written once.
    """

    protocol: int
    seq: int = Field(ge=0)
    b: str = ""
    eof: bool = False


class StdinResponse(_WireModel):
    """Whether the command still takes stdin, answered once the chunk has left for it."""

    open: bool


class WorkerFailure(_WireModel):
    """A request the worker refused or could not finish, and whether the worker itself is at fault."""

    ok: Literal[False] = False
    error: str
    failure_kind: FailureKind


class ExecuteResponse(_WireModel):
    """The result of one tool call, or why it failed."""

    ok: bool
    result: Any | None = None
    error: str | None = None
    failure_kind: FailureKind | None = None
    is_error: bool = False
    counts_as_tool_failure: bool = True
    shell_backgrounded: bool = False
    # What the tool reported about a structured result, such as a command's exit status.
    metadata: dict[str, Any] | None = Field(default=None, exclude_if=operator.not_)

    files: WorkerFileBatch | None = Field(default=None, exclude_if=lambda value: value is None, repr=False)


class SaveAttachmentResponse(_WireModel):
    """Where the bytes landed and the receipt the primary checks against what it sent."""

    ok: bool
    worker_path: str | None = None
    size_bytes: int | None = None
    sha256: str | None = None
    error: str | None = None
    failure_kind: FailureKind | None = None


class ViewFileResponse(_WireModel):
    """The bounded image a worker read, as an encoded media result."""

    ok: bool
    result: Any | None = None
    error: str | None = None
    failure_kind: FailureKind | None = None


class LeaseResponse(_WireModel):
    """The lease a later tool call names to receive its credentials."""

    lease_id: str
    expires_at: float
    max_uses: int


class CancelResponse(_WireModel):
    """Whether the request was running when its cancel arrived."""

    cancelled: bool


class KillShellScopeRequest(_WireModel):
    """Stop every auto-backgrounded shell process owned by one turn scope."""

    protocol: int = WORKER_PROTOCOL_VERSION
    shell_scope_id: str = Field(min_length=1, max_length=64)


class KillShellScopeResponse(_WireModel):
    """Acknowledgment that scoped shell processes were stopped."""

    ok: bool = True
