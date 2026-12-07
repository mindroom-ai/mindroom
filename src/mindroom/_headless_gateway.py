"""Shared loopback listener and CLI setup for headless turns and workflows."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

from fastapi import FastAPI

from mindroom.agent_cli.minimal_mode_preflight import minimal_mode_problems
from mindroom.agent_cli.session import ScopedAgentCliEndpoint, TurnToolRegistry, scoped_agent_cli_endpoint
from mindroom.api.agent_cli import bind_agent_cli_registry
from mindroom.api.agent_cli import router as agent_cli_router
from mindroom.api.listener import serve_listener

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager

    from starlette.types import ASGIApp

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["agent_cli_scope", "cli_reachable", "headless_listener", "include_agent_cli"]


def headless_listener(app: ASGIApp, name: str) -> AbstractAsyncContextManager[int]:
    """Serve an invocation on a private loopback port without changing library logging."""
    return serve_listener(
        app,
        name=name,
        host="127.0.0.1",
        port=0,
        log_level="WARNING",
        ws="none",
        access_log=False,
        configure_logging=False,
    )


def include_agent_cli(app: FastAPI) -> TurnToolRegistry:
    """Mount the agent CLI routes with an invocation-owned registry."""
    registry = TurnToolRegistry()
    app.include_router(agent_cli_router)
    bind_agent_cli_registry(app, registry)
    return registry


def cli_reachable(
    config: Config,
    runtime_paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    *,
    tools: ToolRegistry,
    include_self: bool = False,
    reachable: frozenset[str] | None = None,
) -> bool:
    """Return whether a reachable agent can use a minimal-mode CLI endpoint."""
    delegatees = {
        child
        for name in (config.get_agent_delegation_closure(identity.agent_name) if reachable is None else reachable)
        for child in config.agents[name].delegate_to
    }
    return any(
        not minimal_mode_problems(
            config,
            runtime_paths,
            child,
            replace(identity, agent_name=child),
            require_api_server=False,
            tools=tools,
        )
        for child in (delegatees | {identity.agent_name} if include_self else delegatees)
    )


@asynccontextmanager
async def agent_cli_scope(
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
    *,
    minimal: bool,
    tools: ToolRegistry,
    reachable: frozenset[str] | None = None,
) -> AsyncIterator[None]:
    """Serve the CLI only when a standalone headless turn or a reachable child can use it."""
    if not minimal and not cli_reachable(config, paths, identity, tools=tools, reachable=reachable):
        with scoped_agent_cli_endpoint(None):
            yield
        return
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    registry = include_agent_cli(app)
    async with headless_listener(app, "headless_agent_cli") as port:
        try:
            with scoped_agent_cli_endpoint(ScopedAgentCliEndpoint(registry, f"http://127.0.0.1:{port}")):
                yield
        finally:
            registry.close()
