"""Strict bounded JSON models for the turn-owned agent CLI."""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    model_validator,
)

from mindroom.agent_cli.json_io import MAX_LONG_POLL_SECONDS
from mindroom.agent_cli.json_io import canonical_json as _canonical_json
from mindroom.config.tool_aliases import canonical_tool_name

__all__ = [
    "AgentCliOperation",
    "CallResultAckOperation",
    "ContextListOperation",
    "ContextReadOperation",
    "ToolCallOperation",
    "ToolCallReceipt",
    "ToolDescribeOperation",
    "ToolListOperation",
    "ToolSearchOperation",
    "parse_operation",
]

_SELECTOR = Annotated[str, Field(min_length=1, max_length=128)]
# A toolkit's other names select the one toolkit the turn's catalog offers.
_TOOLKIT = Annotated[_SELECTOR, AfterValidator(canonical_tool_name)]
# Strict models still accept the canonical JSON UUID string.
_WIRE_UUID = Annotated[UUID, BeforeValidator(lambda value: UUID(value) if isinstance(value, str) else value)]


class _Operation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    @model_validator(mode="after")
    def _validate_bounded_json(self) -> _Operation:
        _canonical_json(self.model_dump(mode="json"))
        return self


class ToolListOperation(_Operation):
    """List lightweight metadata with explicit pagination."""

    operation: Literal["tools.list"]
    toolkit: _TOOLKIT | None = None
    cursor: str | None = Field(default=None, max_length=1024)
    limit: int = Field(default=100, ge=1, le=1000)


class ToolSearchOperation(_Operation):
    """Search lightweight tool metadata."""

    operation: Literal["tools.search"]
    query: str = Field(min_length=1, max_length=1024)
    toolkit: _TOOLKIT | None = None
    limit: int = Field(default=20, ge=1, le=100)


class ToolDescribeOperation(_Operation):
    """Describe a toolkit or one function; shorthand calls require a single target."""

    operation: Literal["tools.describe"]
    toolkit: _SELECTOR
    function: _SELECTOR | None = None
    require_single: bool = False


class ToolCallOperation(_Operation):
    """Claim one exact tool invocation with caller-generated identity."""

    operation: Literal["tools.call"]
    call_id: _WIRE_UUID
    toolkit: _TOOLKIT
    function: _SELECTOR
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    # Set by `mindroom-agent workers run` alone: the command of this shell call streams its raw output and takes
    # stdin through the call's stream and stdin routes. No argument, so approval and hooks see the same call.
    stream: bool = False
    worker_env: dict[str, str] | None = Field(default=None, repr=False)
    # Return the structured value to the owning command window, by reference if too large for the receipt.
    raw_result: bool = False
    wait: float | None = Field(default=None, ge=0, le=MAX_LONG_POLL_SECONDS, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_result_mode(self) -> ToolCallOperation:
        if self.stream and (self.toolkit, self.function) != ("shell", "run_worker_command"):
            msg = "Streaming requires shell.run_worker_command"
            raise ValueError(msg)
        if self.worker_env is not None and not self.stream:
            msg = "Worker environment values require workers run"
            raise ValueError(msg)
        if self.raw_result and self.stream:
            msg = "Raw results cannot be used with streaming"
            raise ValueError(msg)
        return self

    @property
    def submit_wait(self) -> float:
        """Long-poll only for calls that do not stream their output."""
        return 0.0 if self.stream else (self.wait or 0.0)

    @property
    def canonical_arguments_json(self) -> str:
        """Return the exact JSON representation retained by the live response owner."""
        return _canonical_json(self.arguments)


class CallResultAckOperation(_Operation):
    """Release a referenced result after its owning command has read it."""

    operation: Literal["calls.result.ack"]
    call_id: _WIRE_UUID


class ContextListOperation(_Operation):
    """List readable context resources with explicit pagination."""

    operation: Literal["context.list"]
    cursor: str | None = Field(default=None, max_length=1024)
    limit: int = Field(default=100, ge=1, le=1000)


class ContextReadOperation(_Operation):
    """Read one bounded context-resource range."""

    operation: Literal["context.read"]
    name: _SELECTOR
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=8000, ge=1, le=65536)


class ToolCallReceipt(_Operation):
    """Bounded caller-safe projection of one live response-owned call."""

    call_id: _WIRE_UUID
    toolkit: _SELECTOR
    function: _SELECTOR
    status: Literal["queued", "running", "waiting", "completed", "failed", "cancelled"]
    parent_bash_call_id: str | None = Field(default=None, max_length=128)
    progress: str | None = Field(default=None, max_length=256)
    progress_revision: int = Field(default=0, ge=0)
    error_kind: Literal["named_worker_refusal", "result_unavailable"] | None = None
    cancel_outcome: Literal["never_ran", "stopped"] | None = None
    outcome: JsonValue = None
    result_ref: bool = False
    attachments: list[dict[str, JsonValue]] = Field(default_factory=list)


AgentCliOperation = Annotated[
    ToolListOperation
    | ToolSearchOperation
    | ToolDescribeOperation
    | ToolCallOperation
    | CallResultAckOperation
    | ContextListOperation
    | ContextReadOperation,
    Field(discriminator="operation"),
]
_OPERATION_ADAPTER = TypeAdapter(AgentCliOperation)


def parse_operation(payload: object) -> AgentCliOperation:
    """Validate one untrusted operation without adding caller identity."""
    return _OPERATION_ADAPTER.validate_python(payload)
