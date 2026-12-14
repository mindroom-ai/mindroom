"""Warm real manager catalogs with the existing in-process MCP test transport."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mcp.types import ToolAnnotations

from mindroom.config.runtime import validate_config_with_runtime
from mindroom.tool_system.worker_routing import build_requester_execution_identity, resolve_worker_target
from tests.test_mcp_manager import (
    _FakeClientSession,
    _oauth_mcp_config,
    _patch_manager,
    _save_mcp_oauth_credentials,
    _tool,
)

if TYPE_CHECKING:
    import pytest

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.mcp.manager import MCPServerManager
    from mindroom.mcp.types import MCPServerCatalog
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget


def catalog_config(paths: RuntimePaths, *, oauth: bool = False, filtered: bool = False) -> Config:
    """Configure one agent with an OAuth or stdio server and a fallback approval rule."""
    return validate_config_with_runtime(
        {
            "mcp_servers": {
                "demo": _oauth_mcp_config().model_dump() if oauth else {"transport": "stdio", "command": "demo"},
            },
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "code": {
                    "display_name": "Code",
                    "role": "Use MCP",
                    "worker_scope": "user",
                    "tools": [{"mcp_demo": {"exclude_tools": ["inspect"]}}] if filtered else ["mcp_demo"],
                },
            },
            "tool_approval": {
                "default": "require_approval",
                "rules": [{"match": "*", "mcp_read_only": True, "action": "auto_approve"}],
            },
        },
        paths,
    )


def serve_annotated_tool(monkeypatch: pytest.MonkeyPatch, *, hint: bool | None = True) -> None:
    """Serve one tool through the in-process MCP test transport."""
    _patch_manager(monkeypatch)
    tool = _tool("inspect")
    tool.annotations = ToolAnnotations(read_only_hint=hint)
    monkeypatch.setattr(_FakeClientSession, "tool_list", [tool])
    monkeypatch.setattr(_FakeClientSession, "planned_tool_pages", [])


async def warm_catalog(
    manager: MCPServerManager,
    monkeypatch: pytest.MonkeyPatch,
    *,
    requester_id: str | None = None,
    hint: bool | None = True,
    server_id: str = "demo",
) -> tuple[MCPServerCatalog, ResolvedWorkerTarget | None]:
    """Discover one tool for the given server and, for OAuth, one authenticated requester."""
    serve_annotated_tool(monkeypatch, hint=hint)
    target = None
    if requester_id is not None:
        identity = build_requester_execution_identity(
            agent_name="code",
            runtime_paths=manager.runtime_paths,
            requester_id=requester_id,
        )
        target = resolve_worker_target("user", "code", identity)
        _save_mcp_oauth_credentials(manager.runtime_paths, target, "test-access")
    catalog = await manager.get_request_catalog(server_id, credentials_manager=None, worker_target=target)
    return catalog, target
