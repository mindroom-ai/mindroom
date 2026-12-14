"""Typed identity and response contracts for the personal gateway."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, NotRequired, TypedDict

__all__ = [
    "GATEWAY_AGENT_NAME_LIMIT",
    "GatewayError",
    "GatewayErrorCode",
    "GatewayErrorDetail",
    "GatewayErrorResponse",
    "GatewayOwner",
    "GatewayPrincipal",
    "GatewayToolResponse",
    "InvocationResponse",
    "InvocationResult",
    "SearchItem",
    "SearchResponse",
    "SearchResult",
    "ToolSchemaResponse",
    "ToolSchemaResult",
]

GATEWAY_AGENT_NAME_LIMIT = 256


@dataclass(frozen=True)
class GatewayOwner:
    """Stable signed identity, canonical requester, and optional provisioned account."""

    authenticated_user_id: str
    requester_id: str
    account_id: str | None = None


@dataclass(frozen=True)
class GatewayPrincipal:
    """Validated grant and authoritative requester for admission and cancellation."""

    grant_id: str
    requester_id: str


class GatewayErrorCode(StrEnum):
    """Error codes emitted by gateway tools and transport."""

    CONNECTION_REQUIRED = "connection_required"
    TOOL_NOT_FOUND = "tool_not_found"
    APPROVAL_REQUIRED = "approval_required"
    TOOL_UNAVAILABLE = "tool_unavailable"
    TOOL_DECLINED = "tool_declined"
    TOOL_FAILED = "tool_failed"
    INVALID_ARGUMENTS = "invalid_arguments"
    RESULT_TOO_LARGE = "result_too_large"
    SCHEMA_TOO_LARGE = "schema_too_large"
    UNAUTHORIZED = "unauthorized"
    DUPLICATE_REQUEST = "duplicate_request"
    BUSY = "busy"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


class GatewayErrorDetail(TypedDict):
    """Safe error detail returned to a gateway client."""

    code: GatewayErrorCode
    message: str
    connection_url: NotRequired[str]


class GatewayErrorResponse(TypedDict):
    """Gateway error envelope."""

    error: GatewayErrorDetail


class SearchItem(TypedDict):
    """One toolkit or function returned by gateway search."""

    agent: str
    toolkit: str
    function: NotRequired[str]
    description: str
    next: NotRequired[str]


class SearchResponse(TypedDict):
    """Successful gateway search envelope."""

    results: list[SearchItem]


class ToolSchemaResponse(TypedDict):
    """Successful gateway schema response."""

    agent: str
    toolkit: str
    function: str
    description: str
    inputSchema: dict[str, Any]


class InvocationResponse(TypedDict):
    """Successful gateway invocation envelope."""

    result: Any


type _GatewayResult[T] = T | GatewayErrorResponse
type SearchResult = _GatewayResult[SearchResponse]
type ToolSchemaResult = _GatewayResult[ToolSchemaResponse]
type InvocationResult = _GatewayResult[InvocationResponse]
type GatewayToolResponse = _GatewayResult[SearchResponse | ToolSchemaResponse | InvocationResponse]


class GatewayError(Exception):
    """Carry a safe typed error code across gateway module boundaries.

    ``message`` replaces the code's own message, for an error whose reason MindRoom wrote, such as a plugin's decline.
    """

    def __init__(self, code: GatewayErrorCode, message: str | None = None) -> None:
        self.code = code
        self.message = message
        super().__init__(code)
