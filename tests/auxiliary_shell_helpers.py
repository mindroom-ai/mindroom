"""A trusted Docker reply can name an isolated Kubernetes shell without moving its normal tools."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom import agents
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.tool_system import sandbox_proxy
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.worker_routing import resolve_worker_target
from mindroom.workers import named
from tests.access_schema_support import (
    joined_members_response,
    refresh_memberships,
    with_responder_access,
)
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fakes import ready_runtime
from tests.test_named_workers import _FakeBackend, _identity, _tool_context
from tests.test_sandbox_proxy import (
    _static_worker_manager_lease,
)
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


def scratch_runtime_paths(tmp_path: Path) -> RuntimePaths:
    """A Docker runtime with the auxiliary scratch lane explicitly selected."""
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "primary",
        process_env={
            "MINDROOM_WORKER_BACKEND": "docker",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "test-docker",
            "MINDROOM_SCRATCH_WORKER_BACKEND": "kubernetes",
            "MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": "test-scratch",
            "MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://{worker}.scratch.example.org",
        },
    )


@pytest.fixture(name="paths")
def aux_paths(tmp_path: Path) -> RuntimePaths:
    """Bind the scratch runtime paths fixture."""
    return scratch_runtime_paths(tmp_path)


def scratch_config() -> Config:
    """Use the same shared agent scope that Docker and Agent Keys already use."""
    return Config.model_validate(
        {
            "memory": {"backend": "none"},
            "defaults": {"allow_shell_without_worker": True},
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "code": {
                    "display_name": "Code",
                    "tools": ["shell"],
                    "worker_scope": "shared",
                    "worker_tools": [],
                    "named_workers": 2,
                },
            },
        },
    )


@pytest.fixture(name="config")
def aux_config() -> Config:
    """Bind the scratch configuration fixture."""
    return scratch_config()


def _shell(paths: RuntimePaths, config: Config, *, extra_env_passthrough: str | None = None) -> Toolkit:
    return get_tool_by_name(
        "shell",
        paths,
        tools=builtin_tool_registry(),
        runs_in_worker=False,
        runtime_config=config,
        tool_config_overrides={
            "shell_path_prepend": "/local-only/bin",
            **({"extra_env_passthrough": extra_env_passthrough} if extra_env_passthrough is not None else {}),
        },
        worker_target=resolve_worker_target("shared", "code", _identity()),
    )


@pytest.fixture(name="reply")
def aux_reply(paths: RuntimePaths, config: Config) -> ToolRuntimeContext:
    """A reply capability as well as its requester, allowing tests to revoke either independently."""
    return replace(
        _tool_context(paths, config=config),
        config_provider=lambda: config,
        _matrix_reply_available=True,
        _interactive_reply_author=(_identity().requester_id, _identity().requester_id),
    )


async def _room_granted_reply(paths: RuntimePaths, config: Config, reply: ToolRuntimeContext) -> ToolRuntimeContext:
    with_responder_access(config, "code", current_room_members=True)
    persist_entity_accounts(config, paths)
    orchestrator = ready_runtime(config, paths)
    index = orchestrator.agent_reply_memberships
    client = AsyncMock()
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[reply.room_id])
    client.joined_members.return_value = joined_members_response(reply.room_id, reply.requester_id)
    await refresh_memberships(index, config, paths, client)
    return replace(reply, orchestrator=orchestrator, agent_reply_memberships=index)


def route_scratch(monkeypatch: pytest.MonkeyPatch, backend: _FakeBackend) -> None:
    """Put a fake Kubernetes backend behind the real auxiliary worker dispatch and retirement."""

    def lease(_paths: RuntimePaths, *, auxiliary_scratch: bool, **_kwargs: object) -> object:
        assert auxiliary_scratch
        return _static_worker_manager_lease(backend)

    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    monkeypatch.setattr(named, "lease_configured_primary_worker_manager", lease)


def build_agent(paths: RuntimePaths, config: Config, reply: ToolRuntimeContext, *, minimal: bool = False) -> AgentBuild:
    """Build the agent in the configuration and live context of the test reply."""
    return agents.create_agent(
        "code",
        config,
        paths,
        reply.execution_identity,
        agent_mode="minimal" if minimal else "standard",
        knowledge=None,
        model=turn_model(config, paths, "code"),
        plugins=config_plugins(config, paths),
    )
