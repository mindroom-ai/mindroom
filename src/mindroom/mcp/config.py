"""Configuration helpers for MCP client servers."""

from __future__ import annotations

import re
from typing import Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mindroom.config.schema_hints import dashboard_hint
from mindroom.config.validation import OptionalNonBlankStr  # noqa: TC001

__all__ = [
    "MCPOAuthConfig",
    "MCPServerConfig",
    "MCPTransport",
    "mcp_oauth_bridge_function_names",
    "normalize_mcp_server_id",
    "normalize_mcp_tool_name_filter",
    "resolved_mcp_tool_prefix",
    "validate_mcp_agent_overrides",
    "validate_mcp_function_name",
]

MCPTransport = Literal["stdio", "sse", "streamable-http"]
_MCPOAuthDiscoveryMode = Literal["auto", "manual"]
_MCPOAuthTokenEndpointAuthMethod = Literal["none", "client_secret_post", "client_secret_basic"]
_MCP_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")
_MCP_FUNCTION_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_MAX_MCP_FUNCTION_NAME_LENGTH = 64


def _validate_mcp_identifier(value: str, *, subject: str) -> str:
    """Validate one MCP config identifier used in tool and function names."""
    normalized = value.strip()
    if not normalized:
        msg = f"{subject} must not be empty"
        raise ValueError(msg)
    if not _MCP_IDENTIFIER_PATTERN.fullmatch(normalized):
        msg = f"{subject} must contain only letters, numbers, and underscores"
        raise ValueError(msg)
    return normalized


def validate_mcp_function_name(value: str, *, subject: str) -> str:
    """Validate one provider-visible MCP function name."""
    if not value:
        msg = f"{subject} must not be empty"
        raise ValueError(msg)
    if len(value) > _MAX_MCP_FUNCTION_NAME_LENGTH:
        msg = f"{subject} must be at most {_MAX_MCP_FUNCTION_NAME_LENGTH} characters"
        raise ValueError(msg)
    if not _MCP_FUNCTION_NAME_PATTERN.fullmatch(value):
        msg = f"{subject} must contain only letters, numbers, underscores, and dashes"
        raise ValueError(msg)
    return value


def normalize_mcp_tool_name_filter(value: list[str] | str | None) -> list[str] | None:
    """Normalize filter values passed from tool config and runtime overrides."""
    if value is None:
        return None
    parts = value.replace("\n", ",").split(",") if isinstance(value, str) else value
    normalized = [part.strip() for part in parts if part.strip()]
    return normalized or None


def _validate_mcp_tool_filter_overlap(include_tools: list[str], exclude_tools: list[str], *, message: str) -> None:
    """Reject tool names that appear in both include and exclude filters."""
    if overlap := sorted(set(include_tools) & set(exclude_tools)):
        msg = f"{message}: {', '.join(overlap)}"
        raise ValueError(msg)


def validate_mcp_agent_overrides(tool_name: str, overrides: dict[str, object]) -> None:
    """Validate normalized per-agent overrides for one MCP registry tool."""
    if not overrides:
        return

    include_tools = cast("list[str]", overrides.get("include_tools", []))
    exclude_tools = cast("list[str]", overrides.get("exclude_tools", []))
    message = f"Invalid per-agent override for '{tool_name}': include_tools and exclude_tools overlap"
    _validate_mcp_tool_filter_overlap(include_tools, exclude_tools, message=message)

    timeout_seconds = overrides.get("call_timeout_seconds")
    if timeout_seconds is not None and (
        not isinstance(timeout_seconds, int | float) or isinstance(timeout_seconds, bool) or float(timeout_seconds) <= 0
    ):
        msg = f"Invalid per-agent override for '{tool_name}.call_timeout_seconds': expected a number greater than 0"
        raise ValueError(msg)


def normalize_mcp_server_id(server_id: str) -> str:
    """Validate and normalize one MCP server id."""
    return _validate_mcp_identifier(server_id, subject="MCP server id")


class MCPOAuthConfig(BaseModel):
    """OAuth settings for worker-scoped remote MCP servers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["oauth"] = Field(description="Authentication scheme; OAuth is the only supported type")
    provider_id: str | None = Field(default=None, description="OAuth provider id; defaults to mcp_<server_id>")
    display_name: OptionalNonBlankStr = Field(default=None, description="Human-readable OAuth provider name")
    resource: str | None = Field(default=None, description="OAuth protected resource identifier")
    discovery: _MCPOAuthDiscoveryMode = Field(default="auto", description="OAuth metadata discovery mode")
    authorization_server: str | None = Field(default=None, description="Authorization server issuer/base URL")
    authorization_url: str | None = Field(default=None, description="Manual OAuth authorization endpoint")
    token_url: str | None = Field(default=None, description="Manual OAuth token endpoint")
    registration_url: str | None = Field(default=None, description="Dynamic client registration endpoint")
    dynamic_client_registration: bool = Field(
        default=True,
        description="Whether a client may be obtained automatically, by dynamic registration or client ID metadata document",
    )
    # Keep existing timed grant hashes unchanged in the default registration mode.
    client_registration: Literal["auto", "dcr", "cimd"] = Field(
        default="auto",
        exclude_if=lambda value: value == "auto",
        description=(
            "Automatic client setup: auto prefers dynamic client registration (DCR) and uses a client ID metadata "
            "document (CIMD) only without a registration endpoint; dcr or cimd requires that method. "
            "An operator-configured client takes precedence."
        ),
    )
    token_endpoint_auth_method: _MCPOAuthTokenEndpointAuthMethod = Field(
        default="none",
        description="OAuth token endpoint client authentication method",
    )
    pkce_code_challenge_method: Literal["S256"] | None = Field(default="S256", description="PKCE challenge method")
    scopes: list[str] = Field(default_factory=list, description="OAuth scopes")
    extra_auth_params: dict[str, str] = Field(default_factory=dict, description="Extra authorization request params")
    extra_token_params: dict[str, str] = Field(
        default_factory=dict,
        description="Extra token request params; may include credentials",
        json_schema_extra=dashboard_hint(secret=True),
    )
    client_config_services: list[str] = Field(default_factory=list, description="Provider-specific client config")
    shared_client_config_services: list[str] = Field(default_factory=list, description="Shared client config services")

    @model_validator(mode="after")
    def validate_client_registration(self) -> Self:
        """Require settings compatible with the selected client registration mode."""
        if self.client_registration != "auto" and not self.dynamic_client_registration:
            msg = f"client_registration: {self.client_registration} requires dynamic_client_registration: true"
            raise ValueError(msg)
        if self.client_registration == "cimd" and (
            self.discovery != "auto" or self.token_endpoint_auth_method != "none"  # noqa: S105
        ):
            msg = "client_registration: cimd requires discovery: auto and token_endpoint_auth_method: none"
            raise ValueError(msg)
        return self

    @field_validator("provider_id")
    @classmethod
    def validate_provider_id(cls, value: str | None) -> str | None:
        """Validate explicit generated OAuth provider ids."""
        if value is None:
            return None
        return _validate_mcp_identifier(value, subject="MCP OAuth provider_id")

    @field_validator("scopes", mode="before")
    @classmethod
    def normalize_scopes(cls, value: object) -> object:
        """Strip blank scope entries while preserving empty scope lists."""
        if value is None or not isinstance(value, list):
            return value
        normalized: list[str] = []
        for entry in value:
            if not isinstance(entry, str):
                msg = "MCP OAuth scopes must be strings"
                raise TypeError(msg)
            stripped = entry.strip()
            if stripped:
                normalized.append(stripped)
        return normalized


class MCPServerConfig(BaseModel):
    """Config for one MCP server connection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(default=True, description="Whether the server is active")
    display_name: OptionalNonBlankStr = Field(
        default=None,
        description="Human-readable tool name for the dashboard and catalog",
    )
    summary: OptionalNonBlankStr = Field(
        default=None,
        description="Short capability summary for the dashboard and tool catalog",
    )
    icon: OptionalNonBlankStr = Field(
        default=None,
        description="Optional dashboard icon name, such as SiAtlassian or Calendar",
    )
    description: OptionalNonBlankStr = Field(
        default=None,
        description="What the server provides; appended to the OAuth bridge tool descriptions shown to the model. Requires auth.",
    )
    required: bool = Field(
        default=False,
        description="Block dependent agent startup while this server is unavailable instead of degrading",
    )
    transport: MCPTransport = Field(description="Transport type")
    command: str | None = Field(default=None, description="Executable name for stdio transport")
    args: list[str] = Field(default_factory=list, description="Arguments for stdio transport")
    cwd: str | None = Field(default=None, description="Working directory for stdio transport")
    env: dict[str, str] = Field(
        default_factory=dict,
        description="Environment variables for stdio transport",
        json_schema_extra=dashboard_hint(secret=True),
    )
    url: str | None = Field(default=None, description="Remote URL for SSE or streamable HTTP")
    allow_private_network: bool = Field(
        default=False,
        description=(
            "Let a remote server's URL reach private-network addresses (RFC 1918 or IPv6 unique-local), such as a "
            "cluster-internal service; loopback, link-local and cloud metadata addresses stay blocked"
        ),
    )
    allow_loopback: bool = Field(
        default=False,
        description=(
            "Let a remote server's URL reach loopback (localhost, *.localhost, 127.0.0.0/8, ::1), such as a local "
            "sidecar; private networks require a separate opt-in, and link-local and cloud metadata stay blocked"
        ),
    )
    headers: dict[str, str] = Field(
        default_factory=dict,
        description="HTTP headers for remote transports",
        json_schema_extra=dashboard_hint(secret=True),
    )
    tool_prefix: str | None = Field(default=None, description="Prefix for model-visible function names")
    auth: MCPOAuthConfig | None = Field(default=None, description="Optional worker-scoped MCP auth")
    include_tools: list[str] = Field(default_factory=list, description="Optional remote tool allowlist")
    exclude_tools: list[str] = Field(default_factory=list, description="Optional remote tool denylist")
    startup_timeout_seconds: float = Field(default=20.0, gt=0, description="Startup timeout")
    call_timeout_seconds: float = Field(default=120.0, gt=0, description="Default call timeout")
    close_timeout_seconds: float = Field(
        default=5.0,
        gt=0,
        strict=True,
        allow_inf_nan=False,
        description="Close timeout",
    )
    max_concurrent_calls: int = Field(default=1, ge=1, description="Maximum concurrent calls")
    auto_reconnect: bool = Field(default=True, description="Whether to reconnect automatically")

    @field_validator("include_tools", "exclude_tools", mode="before")
    @classmethod
    def normalize_tool_filters(cls, value: object) -> object:
        """Strip tool filter names at parse time so matching stays predictable."""
        if value is None or not isinstance(value, list):
            return value
        normalized: list[str] = []
        for entry in value:
            if not isinstance(entry, str):
                msg = "MCP tool filters must be strings"
                raise TypeError(msg)
            stripped = entry.strip()
            if stripped:
                normalized.append(stripped)
        return normalized

    def _validate_stdio_transport(self) -> None:
        if not self.command or not self.command.strip():
            msg = "stdio MCP servers require a non-empty command"
            raise ValueError(msg)
        if self.url is not None:
            msg = "stdio MCP servers do not allow url"
            raise ValueError(msg)
        if self.headers:
            msg = "stdio MCP servers do not allow headers"
            raise ValueError(msg)
        if self.allow_private_network:
            msg = "stdio MCP servers do not allow allow_private_network"
            raise ValueError(msg)
        if self.allow_loopback:
            msg = "stdio MCP servers do not allow allow_loopback"
            raise ValueError(msg)
        if self.auth is not None:
            msg = "OAuth-backed MCP servers require remote HTTP transport"
            raise ValueError(msg)

    def _validate_remote_transport(self) -> None:
        if not self.url or not self.url.strip():
            msg = f"{self.transport} MCP servers require a non-empty url"
            raise ValueError(msg)
        if self.command is not None:
            msg = f"{self.transport} MCP servers do not allow command"
            raise ValueError(msg)
        if self.args:
            msg = f"{self.transport} MCP servers do not allow args"
            raise ValueError(msg)
        if self.cwd is not None:
            msg = f"{self.transport} MCP servers do not allow cwd"
            raise ValueError(msg)
        if self.env:
            msg = f"{self.transport} MCP servers do not allow env"
            raise ValueError(msg)

    @model_validator(mode="after")
    def validate_transport_fields(self) -> Self:
        """Validate the transport-specific config shape."""
        _validate_mcp_tool_filter_overlap(
            self.include_tools,
            self.exclude_tools,
            message="MCP include_tools and exclude_tools overlap",
        )

        if self.transport == "stdio":
            self._validate_stdio_transport()
        else:
            self._validate_remote_transport()

        if self.description is not None and self.auth is None:
            msg = "MCP description requires OAuth auth; it is only surfaced in OAuth bridge tool descriptions"
            raise ValueError(msg)

        if self.auth is not None and self.auth.discovery == "manual":
            if not self.auth.authorization_url or not self.auth.authorization_url.strip():
                msg = "manual MCP OAuth discovery requires authorization_url"
                raise ValueError(msg)
            if not self.auth.token_url or not self.auth.token_url.strip():
                msg = "manual MCP OAuth discovery requires token_url"
                raise ValueError(msg)

        if self.tool_prefix is not None:
            _validate_mcp_identifier(self.tool_prefix, subject="MCP tool_prefix")
        return self


def resolved_mcp_tool_prefix(server_id: str, server_config: MCPServerConfig) -> str:
    """Return the effective tool prefix for one server."""
    prefix = server_config.tool_prefix if server_config.tool_prefix is not None else normalize_mcp_server_id(server_id)
    return _validate_mcp_identifier(prefix, subject="MCP tool_prefix")


def mcp_oauth_bridge_function_names(server_id: str, server_config: MCPServerConfig) -> tuple[str, str, str]:
    """Return provider-visible bridge function names for one OAuth-backed MCP server."""
    tool_prefix = resolved_mcp_tool_prefix(server_id, server_config)
    subject = f"MCP OAuth bridge function name for server '{server_id}'"
    return (
        validate_mcp_function_name(f"{tool_prefix}_connection_status", subject=subject),
        validate_mcp_function_name(f"{tool_prefix}_list_tools", subject=subject),
        validate_mcp_function_name(f"{tool_prefix}_call_tool", subject=subject),
    )
