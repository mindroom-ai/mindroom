"""Tests for MCP config models and config integration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mindroom.config.main import ConfigRuntimeValidationError
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.mcp.config import MCPServerConfig, resolved_mcp_tool_prefix

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.mcp.config import MCPTransport


def _runtime_paths(tmp_path: Path) -> RuntimePaths:
    return resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})


def test_mcp_server_config_validates_stdio_shape() -> None:
    """Accept stdio server configs with explicit command and args."""
    config = MCPServerConfig(transport="stdio", command="npx", args=["-y", "demo"])
    assert config.transport == "stdio"
    assert config.command == "npx"


def test_mcp_server_call_timeout_defaults_to_five_minutes_and_can_be_overridden() -> None:
    """A slow server can override the default with a YAML integer."""
    assert MCPServerConfig(transport="stdio", command="npx").call_timeout_seconds == 300.0
    config = MCPServerConfig.model_validate({"transport": "stdio", "command": "npx", "call_timeout_seconds": 600})
    assert config.call_timeout_seconds == 600.0


def test_mcp_server_close_timeout_defaults_to_five_seconds_and_can_be_overridden() -> None:
    """A server can set its own teardown budget."""
    assert MCPServerConfig(transport="stdio", command="npx").close_timeout_seconds == 5.0
    assert MCPServerConfig(transport="stdio", command="npx", close_timeout_seconds=0.25).close_timeout_seconds == 0.25


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), -float("inf"), True, False])
def test_mcp_server_close_timeout_requires_a_finite_positive_number(value: float) -> None:
    """Infinite or nonnumeric budgets cannot be used to bound teardown."""
    with pytest.raises(ValueError, match="close_timeout_seconds"):
        MCPServerConfig(transport="stdio", command="npx", close_timeout_seconds=value)


def test_mcp_server_config_rejects_invalid_transport_mix() -> None:
    """Reject fields that do not belong to the selected transport."""
    with pytest.raises(ValueError, match="stdio MCP servers do not allow url"):
        MCPServerConfig(transport="stdio", command="npx", url="http://localhost:8000")

    with pytest.raises(ValueError, match="streamable-http MCP servers do not allow command"):
        MCPServerConfig(transport="streamable-http", url="http://localhost:8000/mcp", command="npx")

    with pytest.raises(ValueError, match="stdio MCP servers do not allow allow_private_network"):
        MCPServerConfig(transport="stdio", command="npx", allow_private_network=True)

    with pytest.raises(ValueError, match="stdio MCP servers do not allow allow_loopback"):
        MCPServerConfig(transport="stdio", command="npx", allow_loopback=True)


def test_mcp_server_config_keeps_private_networks_closed_by_default() -> None:
    """Remote servers reach private networks only when they opt in."""
    assert not MCPServerConfig(transport="sse", url="https://mcp.example/sse").allow_private_network
    assert MCPServerConfig(
        transport="sse",
        url="http://internal:8000/sse",
        allow_private_network=True,
    ).allow_private_network


@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
def test_mcp_server_config_keeps_loopback_closed_by_default(transport: MCPTransport) -> None:
    """Remote servers reach loopback only when they opt in."""
    url = "http://localhost:8000"
    assert MCPServerConfig(transport=transport, url=url).allow_loopback is False
    assert MCPServerConfig(transport=transport, url=url, allow_loopback=True).allow_loopback is True


def test_mcp_server_config_rejects_overlapping_filters() -> None:
    """Reject overlapping include and exclude tool filters."""
    with pytest.raises(ValueError, match="MCP include_tools and exclude_tools overlap") as exc_info:
        MCPServerConfig(
            transport="stdio",
            command="npx",
            include_tools=["ping", "echo"],
            exclude_tools=["echo", "ping"],
        )
    assert str(exc_info.value.errors()[0]["ctx"]["error"]) == "MCP include_tools and exclude_tools overlap: echo, ping"


def test_mcp_server_config_normalizes_tool_filters() -> None:
    """Strip whitespace-only entries and trim stored filter names."""
    config = MCPServerConfig(
        transport="stdio",
        command="npx",
        include_tools=[" echo ", "  ", "ping"],
        exclude_tools=[" pong "],
    )
    assert config.include_tools == ["echo", "ping"]
    assert config.exclude_tools == ["pong"]


@pytest.mark.parametrize(("raw", "expected"), [("  Demo  ", "Demo"), ("   ", None)])
def test_mcp_server_config_normalizes_display_metadata(raw: str, expected: str | None) -> None:
    """Trim server and OAuth display metadata and collapse blank values to None."""
    config = MCPServerConfig(
        transport="streamable-http",
        url="https://mcp.example.test/mcp",
        display_name=raw,
        summary=raw,
        icon=raw,
        description=raw,
        auth={
            "type": "oauth",
            "display_name": raw,
            "discovery": "manual",
            "authorization_url": "https://auth.example.test/authorize",
            "token_url": "https://auth.example.test/token",
        },
    )
    assert config.auth is not None
    values = (config.display_name, config.summary, config.icon, config.description, config.auth.display_name)
    assert values == (expected,) * 5


def test_mcp_server_config_accepts_blank_description_without_auth() -> None:
    """A blank description counts as unset, so it does not require OAuth auth."""
    assert MCPServerConfig(transport="stdio", command="npx", description="   ").description is None


def test_mcp_server_config_rejects_description_without_auth() -> None:
    """A description only surfaces in OAuth bridge tool descriptions, so it requires auth."""
    with pytest.raises(ValueError, match="MCP description requires OAuth auth"):
        MCPServerConfig(transport="stdio", command="npx", description="Demo workspace tools.")

    with pytest.raises(ValueError, match="MCP description requires OAuth auth"):
        MCPServerConfig(
            transport="streamable-http",
            url="https://mcp.example.test/mcp",
            description="Demo workspace tools.",
        )


def test_mcp_server_config_accepts_oauth_auth_for_remote_servers() -> None:
    """Parse OAuth settings for requester-scoped remote MCP servers."""
    config = MCPServerConfig(
        transport="streamable-http",
        url="https://mcp.example.test/mcp",
        tool_prefix="example",
        auth={
            "type": "oauth",
            "provider_id": "mcp_example",
            "display_name": "Example MCP",
            "resource": "https://mcp.example.test/mcp",
            "discovery": "manual",
            "authorization_url": "https://auth.example.test/authorize",
            "token_url": "https://auth.example.test/token",
            "token_endpoint_auth_method": "none",
            "scopes": [],
            "extra_auth_params": {"audience": "example"},
            "extra_token_params": {"resource": "https://mcp.example.test/mcp"},
        },
    )

    assert config.auth is not None
    assert config.auth.type == "oauth"
    assert config.auth.provider_id == "mcp_example"
    assert config.auth.scopes == []
    assert config.auth.extra_token_params == {"resource": "https://mcp.example.test/mcp"}


def test_mcp_server_config_rejects_oauth_auth_for_stdio_servers() -> None:
    """OAuth-backed MCP auth is only meaningful for remote HTTP transports."""
    with pytest.raises(ValueError, match="OAuth-backed MCP servers require remote HTTP transport"):
        MCPServerConfig(
            transport="stdio",
            command="npx",
            auth={
                "type": "oauth",
                "authorization_url": "https://auth.example.test/authorize",
                "token_url": "https://auth.example.test/token",
            },
        )


def test_resolved_mcp_tool_prefix_uses_server_id_when_missing() -> None:
    """Default the model-visible tool prefix to the server id."""
    config = MCPServerConfig(transport="stdio", command="npx")
    assert resolved_mcp_tool_prefix("chrome_devtools", config) == "chrome_devtools"


def test_config_accepts_top_level_mcp_servers(tmp_path: Path) -> None:
    """Parse top-level MCP server config and expose the dynamic tool name."""
    runtime_paths = _runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "mcp_servers": {
                "chrome_devtools": {
                    "transport": "stdio",
                    "command": "npx",
                    "args": ["-y", "chrome-devtools-mcp@latest"],
                    "tool_prefix": "chrome",
                },
            },
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Write code",
                    "tools": ["mcp_chrome_devtools"],
                },
            },
        },
        runtime_paths,
    )
    assert "chrome_devtools" in config.mcp_servers
    assert "mcp_chrome_devtools" in config.resolve_agent("code").tools.tool_names


def test_config_allows_non_oauth_mcp_tools_on_private_per_user_agents(tmp_path: Path) -> None:
    """Private per-user agents may list non-OAuth MCP tools; calls use the shared MCP session."""
    runtime_paths = _runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "mcp_servers": {
                "demo": {
                    "transport": "stdio",
                    "command": "npx",
                },
            },
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Write code",
                    "private": {"per": "user_agent"},
                    "tools": ["mcp_demo"],
                },
            },
        },
        runtime_paths,
    )

    assert config.resolve_agent("code").policy.effective_execution_scope == "user_agent"
    assert "mcp_demo" in config.resolve_agent("code").tools.tool_names


def test_config_allows_non_oauth_mcp_tools_on_user_scoped_agents(tmp_path: Path) -> None:
    """Non-OAuth MCP tools are valid on isolating worker scopes and stay shared-session at runtime."""
    runtime_paths = _runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "mcp_servers": {
                "demo": {
                    "transport": "stdio",
                    "command": "npx",
                },
            },
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Write code",
                    "worker_scope": "user",
                    "tools": ["mcp_demo"],
                },
            },
        },
        runtime_paths,
    )

    assert "mcp_demo" in config.resolve_agent("code").tools.tool_names


def test_config_allows_oauth_mcp_tools_on_user_scoped_agents(tmp_path: Path) -> None:
    """Allow requester-scoped OAuth MCP tools on isolated agents."""
    runtime_paths = _runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "mcp_servers": {
                "demo": {
                    "transport": "streamable-http",
                    "url": "https://mcp.example.test/mcp",
                    "auth": {
                        "type": "oauth",
                        "discovery": "manual",
                        "authorization_url": "https://auth.example.test/authorize",
                        "token_url": "https://auth.example.test/token",
                    },
                },
            },
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Write code",
                    "worker_scope": "user",
                    "tools": ["mcp_demo"],
                },
            },
        },
        runtime_paths,
    )

    assert "mcp_demo" in config.resolve_agent("code").tools.tool_names


def test_config_tracks_initial_deferred_mcp_dependencies_for_agents_and_teams(tmp_path: Path) -> None:
    """Treat initial deferred MCP tools as dependencies for restart planning."""
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "mcp_servers": {
                "demo": {
                    "transport": "stdio",
                    "command": "npx",
                },
            },
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Write code",
                    "tools": [{"mcp_demo": {"defer": True, "initial": True}}],
                },
                "plain": {
                    "display_name": "Plain",
                    "role": "No MCP",
                },
            },
            "teams": {
                "dev_team": {
                    "display_name": "Dev Team",
                    "role": "Collaborate",
                    "agents": ["code"],
                },
            },
        },
        _runtime_paths(tmp_path),
    )

    assert config.get_entities_referencing_tools({"mcp_demo"}) == {"code", "dev_team"}


def test_config_does_not_treat_deferred_only_mcp_tools_as_hard_dependencies(tmp_path: Path) -> None:
    """Deferred-only tools should stay optional for restart and startup dependency tracking."""
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "mcp_servers": {
                "demo": {
                    "transport": "stdio",
                    "command": "npx",
                },
            },
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Write code",
                    "tools": [{"mcp_demo": {"defer": True}}],
                },
            },
            "teams": {
                "dev_team": {
                    "display_name": "Dev Team",
                    "role": "Collaborate",
                    "agents": ["code"],
                },
            },
        },
        _runtime_paths(tmp_path),
    )

    assert config.get_entities_referencing_tools({"mcp_demo"}) == set()


def test_config_rejects_invalid_mcp_assignment_overrides(tmp_path: Path) -> None:
    """Mirror server-level override validation for per-assignment MCP config."""
    runtime_paths = _runtime_paths(tmp_path)

    with pytest.raises(ConfigRuntimeValidationError, match="include_tools and exclude_tools overlap"):
        validate_config_with_runtime(
            {
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "mcp_servers": {
                    "demo": {
                        "transport": "stdio",
                        "command": "npx",
                    },
                },
                "agents": {
                    "code": {
                        "display_name": "Code",
                        "role": "Write code",
                        "tools": [
                            {
                                "mcp_demo": {
                                    "include_tools": ["echo"],
                                    "exclude_tools": ["echo"],
                                },
                            },
                        ],
                    },
                },
            },
            runtime_paths,
        )

    with pytest.raises(ConfigRuntimeValidationError, match="greater than 0"):
        validate_config_with_runtime(
            {
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "mcp_servers": {
                    "demo": {
                        "transport": "stdio",
                        "command": "npx",
                    },
                },
                "agents": {
                    "code": {
                        "display_name": "Code",
                        "role": "Write code",
                        "tools": [
                            {
                                "mcp_demo": {
                                    "call_timeout_seconds": 0,
                                },
                            },
                        ],
                    },
                },
            },
            runtime_paths,
        )
