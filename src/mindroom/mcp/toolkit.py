"""MindRoom toolkit wrapper for cached MCP catalogs."""

from __future__ import annotations

import functools
import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, cast

from mindroom.mcp.config import resolved_mcp_tool_prefix
from mindroom.mcp.errors import MCPToolCallError, MCPToolUnavailableError
from mindroom.oauth.providers import OAuthConnectionRequired, oauth_connection_required_payload
from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.authoring import Toolkit, passthrough_tool
from mindroom.tool_system.filters import tool_name_allowed

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Mapping

    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.mcp.config import MCPServerConfig
    from mindroom.mcp.manager import MCPServerManager
    from mindroom.mcp.types import MCPDiscoveredTool, MCPServerCatalog
    from mindroom.tool_system.tool_function import ToolValue
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

_ACTIVE_MCP_SERVER_MANAGER: MCPServerManager | None = None
_UNSET = object()
_SCOPED_MCP_SERVER_MANAGER: ContextVar[MCPServerManager | object | None] = ContextVar(
    "mindroom_scoped_mcp_server_manager",
    default=_UNSET,
)
# How servers word a refusal of a call's arguments: the JSON-RPC invalid-params code, the MCP SDKs' "Input validation
# error", and pydantic's "validation error for".
_ARGUMENT_REJECTION = re.compile(r"-32602|validation error|invalid (?:arguments|params)", re.IGNORECASE)
# The most of an input schema a failed call's error repeats, so a schema with long descriptions or enums cannot fill
# the conversation.
_MAX_SCHEMA_HINT_CHARACTERS = 4000
# The most unlisted argument names a failed call's error names one by one.
_MAX_UNLISTED_NAMES = 20


def bind_mcp_server_manager(manager: MCPServerManager | None) -> None:
    """Bind the runtime manager that configured MCP servers' tool factories build their toolkits with."""
    global _ACTIVE_MCP_SERVER_MANAGER
    _ACTIVE_MCP_SERVER_MANAGER = manager


@contextmanager
def mcp_server_manager_scope(manager: MCPServerManager | None) -> Iterator[None]:
    """Use a turn's MCP manager, masking the process default even when the turn has no servers."""
    token = _SCOPED_MCP_SERVER_MANAGER.set(manager)
    try:
        yield
    finally:
        _SCOPED_MCP_SERVER_MANAGER.reset(token)


def require_mcp_server_manager() -> MCPServerManager | None:
    """Return the active runtime manager when one is bound."""
    manager = _SCOPED_MCP_SERVER_MANAGER.get()
    return _ACTIVE_MCP_SERVER_MANAGER if manager is _UNSET else cast("MCPServerManager | None", manager)


def _normalize_tool_name_filter(value: list[str] | str | None) -> list[str] | None:
    """Normalize filter values passed from tool config and runtime overrides."""
    if value is None:
        return None
    parts = value.replace("\n", ",").split(",") if isinstance(value, str) else value
    normalized = [part.strip() for part in parts if part.strip()]
    return normalized or None


def _catalog_instructions(catalog: MCPServerCatalog | None) -> str | None:
    if catalog is None or not catalog.instructions:
        return None
    return redact_sensitive_text(catalog.instructions, max_length=500).strip() or None


class MindRoomMCPToolkit(Toolkit):
    """Toolkit that exposes cached MCP tools as async functions that take the model's arguments as sent."""

    def __init__(
        self,
        *,
        server_id: str,
        manager: MCPServerManager | None,
        catalog: MCPServerCatalog | None,
        tool_name: str | None = None,
        server_config: MCPServerConfig | None = None,
        include_tools: list[str] | str | None = None,
        exclude_tools: list[str] | str | None = None,
        call_timeout_seconds: float | None = None,
        runtime_paths: RuntimePaths | None = None,
        credentials_manager: CredentialsManager | None = None,
        worker_target: ResolvedWorkerTarget | None = None,
    ) -> None:
        super().__init__(
            name=catalog.tool_name if catalog is not None else (tool_name or server_id),
            instructions=_catalog_instructions(catalog),
        )
        self.server_id = server_id
        self.manager = manager
        self.catalog = catalog
        self.server_config = server_config
        self.runtime_paths = runtime_paths
        self.credentials_manager = credentials_manager
        self.worker_target = worker_target
        self.call_timeout_seconds = float(call_timeout_seconds) if call_timeout_seconds is not None else None
        self.include_tools = _normalize_tool_name_filter(include_tools)
        self.exclude_tools = _normalize_tool_name_filter(exclude_tools)
        if self._is_oauth_backed():
            self._register_oauth_bridge_tools()
            if self.manager is not None:
                cached_catalog = self.manager.cached_request_catalog(
                    self.server_id,
                    worker_target=self.worker_target,
                )
                if cached_catalog is not None:
                    self.catalog = cached_catalog
                    self.instructions = _catalog_instructions(cached_catalog)
                    self._register_catalog_tools(self._filtered_catalog_tools(cached_catalog))
            return
        if self.manager is None or self.catalog is None:
            return
        self._register_catalog_tools(self._filtered_catalog_tools(self.catalog))

    def _is_oauth_backed(self) -> bool:
        return self.server_config is not None and self.server_config.auth is not None

    def _filtered_catalog_tools(self, catalog: MCPServerCatalog) -> list[MCPDiscoveredTool]:
        include_tools = set(self.include_tools) if self.include_tools else None
        exclude_tools = set(self.exclude_tools) if self.exclude_tools else None
        return [
            tool
            for tool in catalog.tools
            if tool_name_allowed(tool.remote_name, include=include_tools, exclude=exclude_tools)
        ]

    def _register_catalog_tools(self, tools: list[MCPDiscoveredTool]) -> None:
        for tool in tools:
            if tool.function_name in self.functions:
                msg = f"Duplicate MCP function name '{tool.function_name}' for server '{self.server_id}'"
                raise ValueError(msg)
            self.functions[tool.function_name] = self._build_function(tool)

    def _register_oauth_bridge_tools(self) -> None:
        if self.server_config is None:
            return
        tool_prefix = resolved_mcp_tool_prefix(self.server_id, self.server_config)
        # Before the credential scope is connected, these bridge functions are the only
        # model-visible surface for the server, so the configured description
        # is the model's only hint about what connecting would unlock.
        suffix = f" {self.server_config.description}" if self.server_config.description else ""
        bridge = {
            "connection_status": (
                f"Check whether MCP server '{self.server_id}' is connected for this agent's credential scope.{suffix}",
                {"type": "object", "properties": {}},
                self._oauth_connection_status,
            ),
            "list_tools": (
                f"List remote tools exposed by MCP server '{self.server_id}' for this agent's credential scope.{suffix}",
                {"type": "object", "properties": {}},
                self._oauth_list_tools,
            ),
            "call_tool": (
                f"Call one remote tool on MCP server '{self.server_id}' for this agent's credential scope.{suffix}",
                {
                    "type": "object",
                    "properties": {
                        "tool_name": {
                            "type": "string",
                            "description": "Remote MCP tool name to call.",
                        },
                        "arguments": {
                            "type": "object",
                            "description": "Arguments to pass to the remote MCP tool.",
                        },
                    },
                    "required": ["tool_name", "arguments"],
                },
                self._oauth_call_tool,
            ),
        }
        for operation, (description, parameters, method) in bridge.items():
            name = f"{tool_prefix}_{operation}"
            self.functions[name] = passthrough_tool(name=name, description=description, parameters=parameters)(
                _forwarding(method),
            )

    def _oauth_payload(self, exc: OAuthConnectionRequired) -> str:
        return json.dumps(oauth_connection_required_payload(exc))

    async def _oauth_request_catalog(self) -> MCPServerCatalog:
        if self.manager is None:
            msg = f"MCP server '{self.server_id}' is not connected"
            raise RuntimeError(msg)
        return await self.manager.get_request_catalog(
            self.server_id,
            credentials_manager=self.credentials_manager,
            worker_target=self.worker_target,
        )

    async def _oauth_connection_status(self) -> str:
        try:
            catalog = await self._oauth_request_catalog()
        except OAuthConnectionRequired as exc:
            return self._oauth_payload(exc)
        return json.dumps(
            {
                "connected": True,
                "server_id": self.server_id,
                "tool_count": len(self._filtered_catalog_tools(catalog)),
            },
        )

    def _catalog_payload(self, catalog: MCPServerCatalog) -> dict[str, object]:
        return {
            "server_id": catalog.server_id,
            "instructions": _catalog_instructions(catalog),
            "tools": [
                {
                    "name": tool.remote_name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                    "output_schema": tool.output_schema,
                    "title": tool.title,
                }
                for tool in self._filtered_catalog_tools(catalog)
            ],
        }

    async def _oauth_list_tools(self) -> str:
        try:
            catalog = await self._oauth_request_catalog()
        except OAuthConnectionRequired as exc:
            return self._oauth_payload(exc)
        return json.dumps(self._catalog_payload(catalog))

    async def _oauth_call_tool(self, *, tool_name: str, arguments: dict[str, object] | None = None) -> ToolValue | str:
        return await self._call_tool_with_error_payload(tool_name, dict(arguments or {}))

    def _argument_hint(self, error: MCPToolCallError, tool_name: str, arguments: Mapping[str, object]) -> str | None:
        """Return what ``error`` gains about the call's arguments from the called tool's input schema, or None.

        The schema is the one the call was sent against, which the error carries. A server's refusal of the arguments
        gets the schema, which the model may not have loaded. So does any failure of a call that sent top-level names
        the schema's ``properties`` do not list, which first names them, since a schema that admits other names lets
        the server fail generically. The call itself was sent as the model made it. The schema is cut at
        ``_MAX_SCHEMA_HINT_CHARACTERS``, saying so.
        """
        schema = error.input_schema
        if schema is None:
            return None
        properties = schema.get("properties")
        unknown = [name for name in arguments if name not in properties] if isinstance(properties, dict) else []
        if not unknown and not _ARGUMENT_REJECTION.search(str(error)):
            return None
        note = ""
        if unknown:
            names = ", ".join(f"'{name}'" for name in unknown[:_MAX_UNLISTED_NAMES])
            if len(unknown) > _MAX_UNLISTED_NAMES:
                names = f"{names}, and {len(unknown) - _MAX_UNLISTED_NAMES} more"
            note = f"Arguments not listed in the properties of the input schema of '{tool_name}': {names}.\n"
        text = json.dumps(schema, ensure_ascii=False)
        if len(text) > _MAX_SCHEMA_HINT_CHARACTERS:
            text = f"{text[:_MAX_SCHEMA_HINT_CHARACTERS]}... [truncated, {len(text)} characters in all]"
        return f"{note}Input schema of '{tool_name}': {text}"

    async def _call_tool_with_error_payload(
        self,
        tool_name: str,
        arguments: dict[str, object],
    ) -> ToolValue | str:
        """Call one manager-owned tool and preserve structured reconnect/catalog errors.

        A failed call's error ends with ``_argument_hint`` when it has one.
        """
        if self.manager is None:
            msg = f"MCP server '{self.server_id}' is not connected"
            raise RuntimeError(msg)
        try:
            return await self.manager.call_tool(
                self.server_id,
                tool_name,
                arguments,
                timeout_seconds=self.call_timeout_seconds,
                credentials_manager=self.credentials_manager,
                worker_target=self.worker_target,
                include_tools=self.include_tools,
                exclude_tools=self.exclude_tools,
            )
        except OAuthConnectionRequired as exc:
            return self._oauth_payload(exc)
        except MCPToolUnavailableError as exc:
            return json.dumps(
                {
                    "error": str(exc),
                    "available_tools": list(exc.available_tools),
                },
            )
        except MCPToolCallError as exc:
            if (hint := self._argument_hint(exc, tool_name, arguments)) is None:
                raise
            msg = f"{exc}\n\n{hint}"
            raise MCPToolCallError(self.server_id, msg) from exc

    def _build_function(self, tool: MCPDiscoveredTool) -> Callable[..., Awaitable[ToolValue | str]]:
        async def _call_tool(**kwargs: object) -> ToolValue | str:
            return await self._call_tool_with_error_payload(tool.remote_name, dict(kwargs))

        return passthrough_tool(
            name=tool.function_name,
            description=tool.description,
            parameters=tool.input_schema,
            output_schema=tool.output_schema,
        )(_call_tool)


def _forwarding[T](method: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
    """Return a function of its own that calls ``method``, so marking it as a tool leaves the method unmarked."""

    @functools.wraps(method)
    async def forward(*args: object, **kwargs: object) -> T:
        return await method(*args, **kwargs)

    return forward
