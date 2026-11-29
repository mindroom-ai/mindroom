"""Which toolkits one agent build offers, for each config rule and per-turn input that decides it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from mindroom.agents import create_agent
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.delegation.state import SubagentPersona
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.agent_tool_helpers import offered_function, source_toolkit
from tests.identity_helpers import persist_entity_accounts
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from pathlib import Path


def _runtime_paths(tmp_path: Path) -> RuntimePaths:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    return resolve_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "mindroom_data",
        process_env={"MATRIX_HOMESERVER": "http://localhost:8008", "MINDROOM_NAMESPACE": ""},
    )


def _identity(*, room: bool) -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name="code",
        requester_id="@user:example.org",
        room_id="!room:example.org" if room else None,
        thread_id=None,
        resolved_thread_id=None,
        session_id="session",
    )


def _offered(tmp_path: Path, agent: dict[str, Any], *, room: bool = True, depth: int = 0, **raw: object) -> list[str]:
    runtime_paths = _runtime_paths(tmp_path)
    data: dict[str, Any] = {
        "defaults": {"tools": [], "allow_self_config": False},
        "agents": {"code": {"display_name": "Code", "role": "Write code", **agent}, "helper": {"display_name": "H"}},
        "models": {"default": {"provider": "openai", "id": "gpt-4o-mini"}},
        **raw,
    }
    config = validate_config_with_runtime(data, runtime_paths)
    persist_entity_accounts(config, runtime_paths)
    build = create_agent(
        "code",
        config,
        runtime_paths,
        execution_identity=_identity(room=room),
        knowledge=None,
        model=turn_model(config, runtime_paths, "code"),
        delegation_depth=depth,
        plugins=config_plugins(config, runtime_paths),
    )
    return sorted(toolkit.name for toolkit in build.spec.toolkits)


@pytest.mark.parametrize(
    ("agent", "kwargs", "expected"),
    [
        pytest.param({"tools": ["calculator"]}, {}, ["calculator", "read_tool_output"], id="plain"),
        pytest.param(
            {"tools": ["calculator", "memory"], "memory_backend": "none"},
            {},
            ["calculator", "read_tool_output"],
            id="memory-none",
        ),
        pytest.param(
            {"tools": ["calculator", "memory"], "memory_backend": "mem0"},
            {},
            ["calculator", "memory", "read_tool_output"],
            id="memory-on",
        ),
        pytest.param(
            {"tools": ["calculator", "knowledge_graph"]},
            {},
            ["calculator", "read_tool_output"],
            id="graph-off-drops-listed",
        ),
        pytest.param({"tools": ["delegate"]}, {}, [], id="delegate-without-targets"),
        pytest.param({"delegate_to": ["helper"]}, {}, ["delegate", "read_tool_output"], id="delegate-injected"),
        pytest.param({"delegate_to": ["helper"]}, {"depth": 3}, [], id="delegate-at-max-depth"),
        pytest.param({"allow_self_config": True}, {}, ["self_config", "read_tool_output"], id="self-config"),
        pytest.param(
            {"skill_learning": {"enabled": True}},
            {},
            ["read_tool_output", "skill_manage"],
            id="skill-learning",
        ),
        pytest.param(
            {"tools": ["matrix_message"]},
            {},
            ["attachments", "matrix_message", "matrix_room", "read_tool_output"],
            id="implied-in-room",
        ),
        pytest.param(
            {"tools": ["matrix_message"], "delegate_to": ["helper"]},
            {"room": False},
            ["attachments", "delegate", "read_tool_output"],
            id="room-tools-need-a-room",
        ),
        pytest.param(
            {"tools": ["sleep", {"calculator": {"defer": True}}]},
            {},
            ["calculator", "dynamic_tools", "read_tool_output", "sleep"],
            id="deferred",
        ),
        pytest.param(
            {"tools": ["sleep", {"calculator": {"defer": True, "initial": True}}]},
            {},
            ["calculator", "read_tool_output", "sleep"],
            id="deferred-initial",
        ),
        pytest.param({"include_default_tools": True}, {}, ["read_tool_output", "sleep"], id="defaults-merged"),
        pytest.param({"include_default_tools": False}, {}, [], id="defaults-skipped"),
    ],
)
def test_one_build_offers_the_toolkits_config_and_turn_decide(
    tmp_path: Path,
    agent: dict[str, Any],
    kwargs: dict[str, Any],
    expected: list[str],
) -> None:
    """Each config rule and per-turn input adds or drops exactly the toolkits it governs."""
    raw = {"defaults": {"tools": ["sleep"], "allow_self_config": False}} if "include_default_tools" in agent else {}
    assert _offered(tmp_path, agent, **kwargs, **raw) == sorted(expected)


@pytest.mark.parametrize("authored", [["/opt/a", "/opt/b"], "/opt/a, /opt/b"])
def test_an_agent_only_tool_setting_reaches_the_toolkit_once_normalized(tmp_path: Path, authored: object) -> None:
    """A per-agent list override reaches the shell toolkit as the comma-joined text its constructor takes."""
    runtime_paths = _runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "defaults": {"tools": [], "allow_self_config": False},
            "agents": {"code": {"display_name": "Code", "tools": [{"shell": {"shell_path_prepend": authored}}]}},
            "models": {"default": {"provider": "openai", "id": "gpt-4o-mini"}},
        },
        runtime_paths,
    )
    persist_entity_accounts(config, runtime_paths)
    build = create_agent(
        "code",
        config,
        runtime_paths,
        execution_identity=_identity(room=True),
        knowledge=None,
        model=turn_model(config, runtime_paths, "code"),
        plugins=config_plugins(config, runtime_paths),
    )
    shell = source_toolkit(offered_function(build, "run_shell_command"))
    assert shell._shell_path_prepend == "/opt/a, /opt/b"


def _docker_runtime_paths(tmp_path: Path) -> RuntimePaths:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    return resolve_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "mindroom_data",
        process_env={
            "MATRIX_HOMESERVER": "http://localhost:8008",
            "MINDROOM_NAMESPACE": "",
            "MINDROOM_WORKER_BACKEND": "docker",
            "MINDROOM_DOCKER_WORKER_IMAGE": "ghcr.io/mindroom-ai/mindroom:latest",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "attachments-test-token",
        },
    )


@pytest.mark.parametrize(
    ("agent", "uses_worker"),
    [
        pytest.param({"tools": ["attachments"]}, False, id="no-workspace-tool"),
        pytest.param({"tools": ["attachments", "shell"]}, True, id="worker-shell"),
        pytest.param({"tools": ["attachments", "shell"], "worker_tools": []}, False, id="everything-in-primary"),
        # Only the agent's own workspace tools count, even when its worker_tools names others.
        pytest.param({"tools": ["attachments"], "worker_tools": ["file"]}, False, id="explicit-list-names-absent-tool"),
        pytest.param(
            {"tools": ["attachments", "shell"], "_persona": ("attachments",)},
            False,
            id="attachments-only-persona",
        ),
    ],
)
def test_attachments_save_where_the_agents_workspace_tools_run(
    tmp_path: Path,
    agent: dict[str, Any],
    uses_worker: bool,
) -> None:
    """Attachments go to the worker only when the agent's workspace-path tools run there."""
    runtime_paths = _docker_runtime_paths(tmp_path)
    persona_tools = agent.pop("_persona", None)
    config = validate_config_with_runtime(
        {
            "defaults": {"tools": [], "allow_self_config": False},
            "agents": {"code": {"display_name": "Code", **agent}},
            "models": {"default": {"provider": "openai", "id": "gpt-4o-mini"}},
        },
        runtime_paths,
    )
    persist_entity_accounts(config, runtime_paths)
    build = create_agent(
        "code",
        config,
        runtime_paths,
        execution_identity=_identity(room=True),
        knowledge=None,
        model=turn_model(config, runtime_paths, "code"),
        persona=None
        if persona_tools is None
        else SubagentPersona(source_kind="inline", source_name="", system_prompt="Attach.", tools=persona_tools),
        plugins=config_plugins(config, runtime_paths),
    )
    attachments = source_toolkit(offered_function(build, "view_file"))
    assert attachments._workspace_in_worker is uses_worker  # type: ignore[attr-defined]
