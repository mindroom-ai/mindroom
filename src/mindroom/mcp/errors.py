"""Typed MCP runtime errors."""

from __future__ import annotations

from typing import Any

__all__ = [
    "MCPConnectionError",
    "MCPError",
    "MCPProtocolError",
    "MCPTimeoutError",
    "MCPToolCallError",
    "MCPToolUnavailableError",
]


class MCPError(RuntimeError):
    """Base class for MindRoom MCP failures."""

    def __init__(self, server_id: str, message: str) -> None:
        super().__init__(message)
        self.server_id = server_id

    def __reduce__(self) -> tuple[type[MCPError], tuple[object, ...], dict[str, Any]]:
        """Pickle the server ID as a constructor argument and retain exception state."""
        return type(self), (self.server_id, *self.args), self.__dict__


class MCPConnectionError(MCPError):
    """Raised when a server cannot be reached or reconnects fail."""


class MCPTimeoutError(MCPError):
    """Raised when an MCP operation times out."""


class MCPProtocolError(MCPError):
    """Raised when an MCP response is invalid or inconsistent."""


class MCPToolUnavailableError(MCPProtocolError):
    """Raised when the current filtered catalog does not expose a requested tool."""

    def __init__(self, server_id: str, tool_name: str, available_tools: tuple[str, ...]) -> None:
        super().__init__(server_id, f"MCP tool '{tool_name}' is not available for server '{server_id}'")
        self.tool_name = tool_name
        self.available_tools = available_tools

    def __reduce__(self) -> tuple[type[MCPToolUnavailableError], tuple[object, ...], dict[str, Any]]:
        """Rebuild the tool name, available tools, and message through this subclass's constructor."""
        return type(self), (self.server_id, self.tool_name, self.available_tools), self.__dict__


class MCPToolCallError(MCPError):
    """Raised when the server answers a tool call with an MCP error result or a JSON-RPC invalid-params error.

    ``input_schema`` is the called tool's input schema in the catalog the call was sent with, when that is known.
    The base pickling recipe restores this optional keyword-only field from the exception state.
    """

    def __init__(self, server_id: str, message: str, *, input_schema: dict[str, Any] | None = None) -> None:
        super().__init__(server_id, message)
        self.input_schema = input_schema
