"""Tests for MindRoom agent functionality."""

from __future__ import annotations

import base64
import os
import re
import shutil
import stat
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

import mindroom.workspaces as workspaces_module
from mindroom import agents as agents_module
from mindroom import path_confinement, prompts
from mindroom.agent_loop.build import AgentBuild, prompt_for_turn
from mindroom.agents import (
    _load_context_files,
    _render_tool_execution_environment,
    agent_build_can_overlap_file_memory,
    create_agent,
)
from mindroom.config.agent import (
    AgentConfig,
    AgentPrivateConfig,
    AgentPrivateKnowledgeConfig,
    TeamConfig,
)
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.knowledge import KnowledgeBaseConfig, KnowledgeGitConfig
from mindroom.config.main import Config, iter_config_validation_messages
from mindroom.config.models import BackgroundToolJobsConfig, DefaultsConfig, ModelConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import ROUTER_AGENT_NAME, RuntimePaths, resolve_runtime_paths
from mindroom.credentials.manager import CredentialsManager, get_runtime_credentials_manager, load_scoped_credentials
from mindroom.custom_tools.thread_model import ThreadModelTools
from mindroom.delegation.state import SubagentPersona
from mindroom.entity_resolution import current_entity_id, managed_entity_power_user_ids_for_room
from mindroom.entity_rooms import get_rooms_for_entity
from mindroom.hooks import EVENT_TOOL_BEFORE_CALL, ToolBeforeCallContext, hook
from mindroom.knowledge.search import AgentKnowledge, KnowledgeSource, KnowledgeSourceDescription
from mindroom.knowledge.utils import resolve_agent_knowledge_access
from mindroom.llm.messages import system_text
from mindroom.matrix.state import MatrixState
from mindroom.memory import build_memory_prompt_parts
from mindroom.private_storage.private_instance_identity import (
    PrivateInstanceIdentity,
    load_private_instance_identity,
    private_instances_for_agent,
)
from mindroom.prompt_templates import render_prompt_template
from mindroom.prompts import (
    HIDDEN_TOOL_CALLS_PROMPT,
    OPENAI_COMPAT_HISTORY_GUIDANCE,
    WORKSPACE_SKILL_AUTHORING_PROMPT,
)
from mindroom.runtime_resolution import (
    resolve_agent_execution,
    resolve_agent_runtime,
)
from mindroom.runtime_resolution import (
    resolve_agent_workspace_from_state_path as resolve_workspace,
)
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.shared_directories.store import (
    PendingInvitation,
    add_shared_directory_member,
    create_shared_directory,
    invite_pending_shared_directory_member,
)
from mindroom.teams.members import resolve_exact_team_members
from mindroom.tool_jobs.execution import agent_tool_middleware
from mindroom.tool_system import toolkit_builder
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess, ToolMetadata
from mindroom.tool_system.invocation import ToolCallContext, execute_tool_call
from mindroom.tool_system.output_files import OUTPUT_PATH_ARGUMENT, tool_workdir
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import detached_tool_scope
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.toolkit_builder import build_agent_toolkit
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    agent_state_root_path,
    agent_workspace_root_path,
    private_instance_scope_root_path,
    requires_explicit_private_agent_visibility,
    resolve_agent_owned_path,
    resolve_agent_state_storage_path,
    resolve_unscoped_worker_key,
    resolve_worker_key,
    shared_storage_root,
    visible_workspace_roots,
    worker_root_path,
)
from mindroom.workspaces import MIND_TEMPLATE_CONTEXT_FILES, _copy_workspace_template, validate_workspace_template_dir
from tests.agent_tool_helpers import toolkit_offers
from tests.conftest import publish_hook_plugin, register_test_tool, runtime_paths_for
from tests.fakes.knowledge import published_index_lookup
from tests.identity_helpers import persist_entity_accounts
from tests.matrix_state_helpers import save_matrix_state
from tests.tool_approval_helpers import gated_functions
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.knowledge.registry import PublishedIndexResolution
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import WorkerScope


def _runtime_paths(storage_path: Path, *, config_path: Path | None = None) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=config_path or storage_path / "config.yaml",
        storage_path=storage_path,
    )


def _test_config() -> Config:
    """Create a self-contained test config with standard agents."""
    runtime_paths = _runtime_paths(Path(tempfile.mkdtemp()))
    return _bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="GeneralAgent",
                    role="General assistant",
                    tools=[],
                    rooms=["lobby"],
                ),
                "summary": AgentConfig(
                    display_name="SummaryAgent",
                    role="Summarize content",
                    tools=[],
                    rooms=["lobby"],
                ),
                "calculator": AgentConfig(
                    display_name="CalculatorAgent",
                    role="Solve math problems",
                    tools=["calculator"],
                    rooms=["lobby", "science", "analysis"],
                ),
                "shell": AgentConfig(
                    display_name="ShellAgent",
                    role="Execute shell commands",
                    tools=["shell"],
                    rooms=["lobby", "dev"],
                ),
                "code": AgentConfig(
                    display_name="CodeAgent",
                    role="Generate code",
                    tools=["coding"],
                    rooms=["lobby", "dev"],
                ),
            },
            models={
                "default": ModelConfig(provider="openai", id="gpt-5.6-luna"),
                "sonnet": ModelConfig(provider="anthropic", id="claude-sonnet-5"),
            },
        ),
        runtime_paths,
    )


def _bind_runtime_paths(config: Config, runtime_paths: RuntimePaths) -> Config:
    """Bind explicit RuntimePaths to a test config."""
    from tests.conftest import bind_runtime_paths  # noqa: PLC0415

    bound_config = bind_runtime_paths(config, runtime_paths)
    persist_entity_accounts(
        bound_config,
        runtime_paths,
        usernames={alias: f"actual_{alias}" for alias in ["router", *bound_config.agents, *bound_config.teams]},
    )
    return bound_config


def _role(build: AgentBuild) -> str:
    """Return the build's rendered role section."""
    role = build.prompt.role
    assert role is not None
    return role


def _offered(build: AgentBuild) -> dict[str, ToolFunction]:
    """Return the functions a run of ``build`` offers the model, by name."""
    return dict(build.spec.functions)


def _toolkit_named(name: str, *_args: object, **_kwargs: object) -> Toolkit:
    """Return a toolkit called ``name`` offering one function of its own, as the registered tool ``name`` would."""
    toolkit = Toolkit(name=name)
    toolkit.functions[f"{name}_probe"] = lambda: None
    return toolkit


def _create_agent_for_test(agent_name: str, config: Config, **kwargs: object) -> AgentBuild:
    """Create an agent with the test config's explicit runtime context."""
    runtime_paths = runtime_paths_for(config)
    execution_identity = cast("ToolExecutionIdentity | None", kwargs.pop("execution_identity", None))
    kwargs.setdefault("supports_native_tool_approval", True)
    if "model" not in kwargs:
        kwargs["model"] = turn_model(config, runtime_paths, agent_name)
    kwargs.setdefault("plugins", config_plugins(config, runtime_paths))
    return create_agent(
        agent_name,
        config,
        runtime_paths,
        execution_identity=execution_identity,
        **({"knowledge": None} | kwargs),
    )


def test_managed_entity_power_user_ids_for_room_includes_configured_teams(tmp_path: Path) -> None:
    """Room creation power users should include team bots configured for that room."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(
        Config(
            agents={"general": AgentConfig(display_name="GeneralAgent", rooms=["lobby"])},
            teams={
                "ops": TeamConfig(
                    display_name="OpsTeam",
                    role="Coordinate operations",
                    agents=["general"],
                    rooms=["ops"],
                ),
            },
            models={"default": ModelConfig(provider="openai", id="gpt-5.6-luna")},
        ),
        runtime_paths,
    )

    assert managed_entity_power_user_ids_for_room("ops", config, runtime_paths) == [
        "@actual_router:localhost",
        "@actual_ops:localhost",
    ]


def test_get_rooms_for_entity_uses_authored_entity_rooms_only(tmp_path: Path) -> None:
    """Tool-managed triggers should not widen static entity room membership."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(
        Config(
            agents={"general": AgentConfig(display_name="GeneralAgent", rooms=["lobby"])},
            models={"default": ModelConfig(provider="openai", id="gpt-5.6-luna")},
        ),
        runtime_paths,
    )

    assert get_rooms_for_entity("general", config) == ["lobby"]
    assert get_rooms_for_entity(ROUTER_AGENT_NAME, config) == ["lobby"]


class _EmptyIndex:
    async def asearch(self, query: str, *, limit: int) -> list[object]:
        _ = (query, limit)
        return []


def _queryable_knowledge_handle() -> _EmptyIndex:
    return _EmptyIndex()


def _knowledge(base_id: str, *, description: str = "Reference docs.") -> AgentKnowledge:
    """Return knowledge over one published source that the test never searches."""
    source = KnowledgeSource(
        description=KnowledgeSourceDescription(base_id=base_id, description=description),
        index=cast("Any", _EmptyIndex()),
    )
    return AgentKnowledge(sources=(source,))


def _patch_published_knowledge(
    monkeypatch: pytest.MonkeyPatch,
    knowledge_by_base: dict[str, _EmptyIndex],
) -> None:
    def _get_published_index(base_id: str, **_kwargs: object) -> PublishedIndexResolution:
        return published_index_lookup(base_id, knowledge_by_base[base_id])

    monkeypatch.setattr("mindroom.knowledge.utils.get_published_index", _get_published_index)


def test_agent_identity_prompt_can_be_overridden_from_config() -> None:
    """Agent identity prompt assembly should honor the configured template override."""
    config = _test_config()
    config.prompts = {
        "AGENT_IDENTITY_CONTEXT_TEMPLATE": (
            "## Custom Identity\n"
            "Name={display_name}; Matrix={matrix_id}; Provider={model_provider}; Model={model_id}.\n"
            "{openai_compat_history_guidance}"
        ),
    }

    agent = _create_agent_for_test("general", config)
    openai_compat_agent = _create_agent_for_test(
        "general",
        config,
        outside_matrix=True,
    )

    assert "## Custom Identity" in _role(agent)
    assert "Name=GeneralAgent;" in _role(agent)
    assert "## Your Identity" not in _role(agent)
    assert "## Custom Identity" in _role(openai_compat_agent)
    assert "Matrix=not available in OpenAI-compatible API" in _role(openai_compat_agent)
    assert "OpenAI-compatible API" in _role(openai_compat_agent)


def test_default_mind_role_includes_effective_matrix_homeserver(tmp_path: Path) -> None:
    """The default Mind should receive the homeserver resolved from its runtime environment."""
    (tmp_path / ".env").write_text("MATRIX_HOMESERVER=https://from-env-file.example\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MATRIX_HOMESERVER": "https://matrix.self-hosted.example"},
    )
    config = _bind_runtime_paths(
        Config(
            agents={
                "mind": AgentConfig(display_name="Mind", role="Setup assistant", tools=[]),
                "general": AgentConfig(display_name="General", role="General assistant", tools=[]),
            },
            models={"default": ModelConfig(provider="openai", id="gpt-5.6-luna")},
        ),
        runtime_paths,
    )

    mind = _create_agent_for_test("mind", config)
    general = _create_agent_for_test("general", config)

    assert "## MindRoom Runtime" in _role(mind)
    assert "Active Matrix homeserver: `https://matrix.self-hosted.example`" in _role(mind)
    assert "## MindRoom Runtime" not in _role(general)


def test_agent_identity_prompt_uses_persisted_current_matrix_id(tmp_path: Path) -> None:
    """Agent identity prompt should describe the live persisted Matrix account ID."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="GeneralAgent",
                    role="General assistant",
                    tools=[],
                    rooms=["lobby"],
                ),
            },
            models={"default": ModelConfig(provider="openai", id="gpt-5.6-luna")},
        ),
        runtime_paths,
    )
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_account("agent_general", "mindroom_general_oldns", "pw", domain="localhost")
    save_matrix_state(state, runtime_paths)

    agent = _create_agent_for_test("general", config)

    assert "@mindroom_general_oldns:localhost" in _role(agent)
    assert "@mindroom_general:localhost" not in _role(agent)


def test_create_agent_includes_openai_compat_guidance_only_when_requested() -> None:
    """OpenAI-compatible prompt guidance should be opt-in at agent construction time."""
    config = _test_config()

    matrix_agent = _create_agent_for_test("general", config)
    openai_compat_agent = _create_agent_for_test(
        "general",
        config,
        outside_matrix=True,
    )

    assert OPENAI_COMPAT_HISTORY_GUIDANCE not in _role(matrix_agent)
    assert OPENAI_COMPAT_HISTORY_GUIDANCE in _role(openai_compat_agent)
    assert "OpenAI-compatible API" in _role(openai_compat_agent)
    assert "Matrix ID:" not in _role(openai_compat_agent)
    assert "MindRoom selects which messages reach you" not in _role(openai_compat_agent)


def test_create_agent_includes_matrix_reply_targeting_policy() -> None:
    """Agents should understand how Matrix messages and reply targeting work."""
    config = _test_config()

    agent = _create_agent_for_test("general", config)
    role = _role(agent)

    assert "MindRoom agent" in role
    assert "Mindroom" not in role
    assert "<conversation>" not in role
    assert "## Matrix Reply Targeting" not in role
    assert (
        "MindRoom selects which messages reach you (explicit Matrix mentions, routing, single-responder rooms, "
        "thread continuation, or enabled automations); plain-text display names are not Matrix mentions. "
        "If asked why an earlier message went unanswered, note you may not have been dispatched for it."
    ) in role


def test_config_round_trips_structured_agent_tool_entries() -> None:
    """Structured tool entries should stay authored while runtime access stays name-based."""
    runtime_paths = _runtime_paths(Path(tempfile.mkdtemp()))
    config = validate_config_with_runtime(
        {
            "agents": {
                "openclaw": {
                    "display_name": "OpenClaw",
                    "role": "Coding agent",
                    "tools": [
                        {
                            "shell": {
                                "extra_env_passthrough": "GITEA_TOKEN, WHISPER_URL",
                                "shell_path_prepend": "/run/wrappers/bin",
                            },
                        },
                        "browser",
                    ],
                    "rooms": ["lobby"],
                },
            },
            "models": {
                "default": {
                    "provider": "openai",
                    "id": "gpt-5.6-luna",
                },
            },
        },
        runtime_paths,
    )

    agent_config = config.agents["openclaw"]
    assert agent_config.tool_names == ["shell", "browser"]
    assert config.authored_model_dump()["agents"]["openclaw"]["tools"] == [
        {
            "shell": {
                "extra_env_passthrough": "GITEA_TOKEN, WHISPER_URL",
                "shell_path_prepend": "/run/wrappers/bin",
            },
        },
        "browser",
    ]
    candidates = {
        entry.name: entry for entry in resolve_agent_tools(config, "openclaw", builtin_tool_registry()).candidates()
    }
    assert candidates["shell"].tool_config_overrides == {
        "extra_env_passthrough": "GITEA_TOKEN, WHISPER_URL",
        "shell_path_prepend": "/run/wrappers/bin",
    }


@pytest.mark.parametrize(
    ("agent_name", "display_name"),
    [
        ("calculator", "CalculatorAgent"),
        ("code", "CodeAgent"),
        ("shell", "ShellAgent"),
        ("summary", "SummaryAgent"),
    ],
)
def test_get_agent_builds_configured_agent(agent_name: str, display_name: str) -> None:
    """Each configured agent builds under its display name."""
    config = _test_config()
    agent = _create_agent_for_test(agent_name, config=config)
    assert isinstance(agent, AgentBuild)
    assert agent.spec.name == display_name


def test_get_agent_general() -> None:
    """Tests that the general agent is created correctly."""
    config = _test_config()
    config.agents["general"].instructions = ["Use the configured instruction."]
    agent = _create_agent_for_test("general", config=config)
    assert isinstance(agent, AgentBuild)
    assert agent.spec.name == "GeneralAgent"
    assert "General assistant" in _role(agent)
    assert "## Core Expertise" not in _role(agent)
    assert "Use the configured instruction." in agent.prompt.instructions


def test_agent_role_describes_local_tool_execution_environment(
    tmp_path: Path,
) -> None:
    """Primary-only non-path tools omit Tool Execution Environment; path tools still report file_access."""
    config = _test_config()
    config.agents["calculator"].include_default_tools = False
    runtime_paths = _runtime_paths(tmp_path)

    agent = _create_agent_for_test("calculator", config=_bind_runtime_paths(config, runtime_paths))

    assert "## Tool Execution Environment" not in _role(agent)
    assert "- All tools run in the primary MindRoom runtime." not in _role(agent)
    assert "Worker backend:" not in _role(agent)

    config.agents["general"].tools = ["filesystem"]
    config.agents["general"].include_default_tools = False
    fs_agent = _create_agent_for_test("general", config=_bind_runtime_paths(config, runtime_paths))
    assert "## Tool Execution Environment" in _role(fs_agent)
    assert "- All tools run in the primary MindRoom runtime." not in _role(fs_agent)
    assert "- File access for path tools: `workspace` (agent workspace and attachments only)." in _role(fs_agent)


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_agent_role_describes_mixed_dedicated_worker_routing(
    mock_get_tool_by_name: MagicMock,
    tmp_path: Path,
) -> None:
    """The prompt should identify mixed local and dedicated-worker tools."""
    mock_get_tool_by_name.side_effect = _toolkit_named
    config = _test_config()
    config.agents["general"].tools = ["shell", "calculator"]
    config.agents["general"].include_default_tools = False
    config.agents["general"].worker_tools = ["shell"]
    config.agents["general"].worker_scope = "user_agent"
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
        },
    )

    agent = _create_agent_for_test("general", config=_bind_runtime_paths(config, runtime_paths))

    assert "Local tools (primary MindRoom runtime): `calculator`." in _role(agent)
    assert "Worker-routed tools: `shell`." in _role(agent)
    assert "Worker backend: `kubernetes`." in _role(agent)
    assert "Worker reuse: one runtime used only by this user-agent pair." in _role(agent)
    expected_idle = (
        "- Worker state persists across turns for that scope "
        "(stopped/scaled down when idle; persisted files and caches are kept)."
    )
    assert expected_idle in _role(agent)
    assert "Execution location is determined per tool; this agent is not sandboxed as a whole." in _role(agent)


@pytest.mark.parametrize(
    ("worker_scope", "expected_reuse"),
    [
        (None, "one runtime for this agent within the current tenant or account"),
        ("shared", "one runtime for this agent, shared by all users"),
        ("user", "one runtime for this user, shared across this user's agents"),
        ("user_agent", "one runtime used only by this user-agent pair"),
    ],
)
def test_tool_execution_environment_explains_dedicated_worker_scope(
    tmp_path: Path,
    worker_scope: WorkerScope | None,
    expected_reuse: str,
) -> None:
    """Each dedicated-worker scope should be translated into its runtime boundary."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MINDROOM_WORKER_BACKEND": "kubernetes"},
    )

    rendered = _render_tool_execution_environment(
        runtime_paths=runtime_paths,
        local_tool_names=(),
        worker_routed_tool_names=("shell",),
        has_path_tools=False,
        worker_scope=worker_scope,
        file_access="workspace",
        workdir=None,
        workspace_root=tmp_path,
        unconfined_tool_names=("shell",),
        primary_only_unconfined_tool_names=(),
        shared_directories=(),
        pending_shared_directory_invitations=(),
    )

    assert f"Worker reuse: {expected_reuse}." in rendered
    assert (
        "- Worker state persists across turns for that scope "
        "(stopped/scaled down when idle; persisted files and caches are kept)."
    ) in rendered


def test_tool_execution_environment_explains_static_runner_without_persistence_claim(tmp_path: Path) -> None:
    """The shared static runner should not claim dedicated persisted state."""
    runtime_paths = _runtime_paths(tmp_path)

    rendered = _render_tool_execution_environment(
        runtime_paths=runtime_paths,
        local_tool_names=(),
        worker_routed_tool_names=("shell",),
        has_path_tools=False,
        worker_scope="user_agent",
        file_access="workspace",
        workdir=None,
        workspace_root=tmp_path,
        unconfined_tool_names=("shell",),
        primary_only_unconfined_tool_names=(),
        shared_directories=(),
        pending_shared_directory_invitations=(),
    )

    assert "Worker backend: `static_runner`." in rendered
    assert "requests use the configured static runner" in rendered
    assert "no per-user or per-agent worker state boundary is selected" in rendered
    assert "Worker state persists across turns" not in rendered


def test_tool_execution_environment_explains_docker_idle_lifecycle(tmp_path: Path) -> None:
    """Docker wording should state exactly what idle cleanup retains."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MINDROOM_WORKER_BACKEND": "docker"},
    )

    rendered = _render_tool_execution_environment(
        runtime_paths=runtime_paths,
        local_tool_names=(),
        worker_routed_tool_names=("shell",),
        has_path_tools=False,
        worker_scope="user_agent",
        file_access="workspace",
        workdir=None,
        workspace_root=tmp_path,
        unconfined_tool_names=("shell",),
        primary_only_unconfined_tool_names=(),
        shared_directories=(),
        pending_shared_directory_invitations=(),
    )

    assert (
        "- Worker state persists across turns for that scope "
        "(stopped/scaled down when idle; persisted files and caches are kept)."
    ) in rendered


@pytest.mark.parametrize(
    ("file_access", "expected"),
    [
        ("workspace", "- File access for path tools: `workspace` (agent workspace and attachments only)."),
        ("unrestricted", "- File access for path tools: `unrestricted` (any path the tool's process can reach)."),
    ],
)
def test_tool_execution_environment_reports_file_access(
    tmp_path: Path,
    file_access: str,
    expected: str,
) -> None:
    """The model should learn which files its path tools may use and which tools are never confined."""
    for worker_routed in ((), ("shell",)):
        rendered = _render_tool_execution_environment(
            runtime_paths=_runtime_paths(tmp_path),
            local_tool_names=("gmail", "python"),
            worker_routed_tool_names=worker_routed,
            has_path_tools=True,
            worker_scope=None,
            file_access=file_access,
            workdir=None,
            workspace_root=tmp_path,
            unconfined_tool_names=("python", "shell"),
            primary_only_unconfined_tool_names=("duckdb",),
            shared_directories=(),
            pending_shared_directory_invitations=(),
        )
        assert expected in rendered
        if file_access == "workspace":
            assert "- Not confined by file_access (only a worker isolates them): `python`, `shell`." in rendered
            assert (
                "- Not confined by file_access and unable to run in a worker (trusted primary runtime only): `duckdb`."
                in rendered
            )
        else:
            assert "Not confined by file_access" not in rendered


def test_agent_role_lists_the_shared_directories_the_agent_reaches(
    tmp_path: Path,
) -> None:
    """An agent learns which shared directories its path tools reach, and each one's access."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    create_shared_directory(runtime_paths, owner="general", name="report")
    create_shared_directory(runtime_paths, owner="calculator", name="sums")
    add_shared_directory_member(runtime_paths, owner="general", name="report", member="calculator")
    shares = runtime_paths.storage_root / "shared_directories"

    calculator = _create_agent_for_test("calculator", config=config)
    general = _create_agent_for_test("general", config=config)

    assert (
        f"- Shared directories: `{shares / 'calculator' / 'sums'}` (yours, read-write), "
        f"`{shares / 'general' / 'report'}` (from general, read-only)."
    ) in _role(calculator)
    assert f"- Shared directories: `{shares / 'general' / 'report'}` (yours, read-write)." in _role(general)
    assert "Pending shared directory invitations" not in _role(calculator)
    file_access_line = "- File access for path tools: `workspace` (agent workspace and attachments only)."
    assert file_access_line in _role(calculator)
    assert file_access_line in _role(general)


def test_agent_role_names_pending_invitations_without_their_path(tmp_path: Path) -> None:
    """An invited agent that has not accepted learns of the invitation, but not the directory's path or who asked."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    create_shared_directory(runtime_paths, owner="general", name="report")
    invite_pending_shared_directory_member(
        runtime_paths,
        owner="general",
        name="report",
        invitation=PendingInvitation(agent="calculator", requester="@a:localhost", requested_at="2026-11-12T10:00Z"),
    )

    role = _role(_create_agent_for_test("calculator", config=config))

    assert (
        "- Pending shared directory invitations; ask your user before accepting or declining: `general/report`."
    ) in role
    assert "@a:localhost" not in role
    assert "shared_directories/general" not in role
    assert "- Shared directories:" not in role


def test_tool_execution_environment_omits_unrestricted_line_without_code_tools(tmp_path: Path) -> None:
    """Without unconfined tools there is no unconfined-tools line."""
    rendered = _render_tool_execution_environment(
        runtime_paths=_runtime_paths(tmp_path),
        local_tool_names=("gmail",),
        worker_routed_tool_names=(),
        has_path_tools=True,
        worker_scope=None,
        file_access="workspace",
        workdir=None,
        workspace_root=tmp_path,
        unconfined_tool_names=(),
        primary_only_unconfined_tool_names=(),
        shared_directories=(),
        pending_shared_directory_invitations=(),
    )
    assert "Not confined by file_access" not in rendered


def test_tool_execution_environment_omits_workdir_without_tools(tmp_path: Path) -> None:
    """A tool-less agent with a workdir does not get shell/filesystem/python workdir instructions."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    config.agents["general"].include_default_tools = False
    workdir = tmp_path / "work"
    workdir.mkdir()

    with tool_workdir(workdir):
        role = _role(_create_agent_for_test("general", config=config))

    assert "## Tool Execution Environment" not in role
    assert "Workdir:" not in role
    assert "File access for path tools:" not in role

    rendered_with_shares = _render_tool_execution_environment(
        runtime_paths=runtime_paths,
        local_tool_names=(),
        worker_routed_tool_names=(),
        has_path_tools=False,
        has_other_tools=False,
        worker_scope=None,
        file_access="workspace",
        workdir=workdir,
        workspace_root=tmp_path,
        unconfined_tool_names=(),
        primary_only_unconfined_tool_names=(),
        shared_directories=("`/shares/general/report` (yours, read-write)",),
        pending_shared_directory_invitations=("`other/notes`",),
    )
    assert rendered_with_shares == (
        "## Tool Execution Environment\n"
        "- Shared directories: `/shares/general/report` (yours, read-write).\n"
        "- Pending shared directory invitations; ask your user before accepting or declining: `other/notes`."
    )


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name", side_effect=ImportError("dependency missing"))
def test_agent_role_omits_tool_that_failed_to_build(
    _mock_get_tool_by_name: MagicMock,  # noqa: PT019
) -> None:
    """The prompt should not advertise a toolkit that is unavailable at runtime."""
    config = _test_config()
    config.agents["calculator"].include_default_tools = False

    agent = _create_agent_for_test("calculator", config=config)

    assert agent.spec.toolkits == ()
    assert "## Tool Execution Environment" not in _role(agent)
    assert "Worker backend:" not in _role(agent)


@pytest.mark.parametrize("tool_name", ["report_publishing", "oauth_connections"])
def test_agent_role_keeps_direct_toolkit_local_when_worker_routing_is_requested(
    tmp_path: Path,
    tool_name: str,
) -> None:
    """Agent-context toolkits should stay local because they bypass registry proxy wrapping."""
    config = _test_config()
    config.agents["general"].tools = [tool_name]
    config.agents["general"].include_default_tools = False
    config.agents["general"].worker_tools = [tool_name]
    config.agents["general"].worker_scope = "user_agent"
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
        },
    )

    agent = _create_agent_for_test("general", config=_bind_runtime_paths(config, runtime_paths))

    assert [tool.name for tool in agent.spec.toolkits] == [tool_name, "read_tool_output"]
    assert "## Tool Execution Environment" not in _role(agent)
    assert "Worker-routed tools:" not in _role(agent)
    assert "Worker backend:" not in _role(agent)


@pytest.mark.parametrize(
    ("tool_name", "credential_service", "credential_agent_scope"),
    [
        pytest.param("github", "github_oauth", None, id="github"),
        pytest.param("google_docs", "google_docs_oauth", "general", id="google-docs"),
    ],
)
@pytest.mark.parametrize("unreadable_kind", ["corrupt_plaintext", "wrong_key"])
def test_unreadable_oauth_credentials_leave_agent_reset_tool_available(
    tmp_path: Path,
    tool_name: str,
    credential_service: str,
    credential_agent_scope: str | None,
    unreadable_kind: str,
) -> None:
    """Unreadable OAuth state must not prevent an agent from exposing its recovery tool."""
    active_key = base64.urlsafe_b64encode(b"a" * 32).decode()
    wrong_key = base64.urlsafe_b64encode(b"b" * 32).decode()
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={
            "MINDROOM_CREDENTIALS_ENCRYPTION_KEY": active_key,
            "MINDROOM_PUBLIC_URL": "https://mindroom.example.test",
        },
    )
    config = _test_config()
    config.agents["general"].tools = [tool_name, "oauth_connections"]
    config.agents["general"].include_default_tools = False
    config.agents["general"].worker_scope = "user_agent"
    config = _bind_runtime_paths(config, runtime_paths)
    scoped_manager = get_runtime_credentials_manager(runtime_paths).for_primary_runtime_scope(
        "@alice:example.org",
        credential_agent_scope,
    )
    credentials_path = scoped_manager.get_credentials_path(credential_service)
    if unreadable_kind == "wrong_key":
        CredentialsManager(
            scoped_manager.base_path,
            shared_base_path=scoped_manager.shared_base_path,
            encryption_key=wrong_key,
        ).save_credentials(
            credential_service,
            {
                "token": "unreadable-access-token",
                "refresh_token": "unreadable-refresh-token",
                "_source": "oauth",
            },
        )
    else:
        credentials_path.parent.mkdir(parents=True, exist_ok=True)
        credentials_path.write_bytes(b"corrupt-plaintext-secret")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-alice",
    )

    agent = create_agent(
        "general",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
        supports_native_tool_approval=True,
        knowledge=None,
        model=turn_model(config, runtime_paths, "general"),
        plugins=config_plugins(config, runtime_paths),
    )

    toolkits = {tool.name: tool for tool in agent.spec.toolkits}
    assert tool_name in toolkits
    assert "reset_oauth_connection" in {function.name for function in toolkits["oauth_connections"].functions}


def test_restricted_agent_omits_tool_execution_environment() -> None:
    """Restricted in-process agents should not advertise unavailable capabilities."""
    config = _test_config()

    agent = _create_agent_for_test("general", config=config, disable_runtime_capabilities=True)

    assert "## Tool Execution Environment" not in _role(agent)


def test_hidden_tool_calls_prompt_is_injected() -> None:
    """Agents with hidden tool calls get a prompt hint to avoid narrating tool usage."""
    config = _test_config()
    config.agents["general"].show_tool_calls = False

    agent = _create_agent_for_test("general", config=config)

    assert HIDDEN_TOOL_CALLS_PROMPT in agent.prompt.instructions


@pytest.mark.parametrize(
    ("factory", "field_name"),
    [
        (lambda: DefaultsConfig(num_history_runs=0), "num_history_runs"),
        (lambda: DefaultsConfig(num_history_messages=0), "num_history_messages"),
        (lambda: AgentConfig(display_name="Agent", num_history_runs=0), "num_history_runs"),
        (lambda: AgentConfig(display_name="Agent", num_history_messages=0), "num_history_messages"),
        (
            lambda: TeamConfig(
                display_name="Team",
                role="Coordinate work",
                agents=["general"],
                num_history_runs=0,
            ),
            "num_history_runs",
        ),
        (
            lambda: TeamConfig(
                display_name="Team",
                role="Coordinate work",
                agents=["general"],
                num_history_messages=0,
            ),
            "num_history_messages",
        ),
    ],
)
def test_history_limits_require_positive_values(factory: Callable[[], object], field_name: str) -> None:
    """Zero history limits are rejected so they cannot diverge from Agno semantics."""
    with pytest.raises(ValidationError, match=field_name):
        factory()


def test_scheduler_tool_enabled_by_default() -> None:
    """All agents should get the scheduler tool even when not explicitly configured."""
    config = _test_config()
    config.agents["summary"].tools = []

    agent = _create_agent_for_test("summary", config=config)
    tool_names = [tool.name for tool in agent.spec.toolkits]

    assert "scheduler" in tool_names


def test_configurable_default_tools_are_applied() -> None:
    """defaults.tools should be merged into every agent's configured tools."""
    config = _test_config()
    config.defaults.tools = ["scheduler", "calculator"]
    config.agents["summary"].tools = []

    agent = _create_agent_for_test("summary", config=config)
    tool_names = [tool.name for tool in agent.spec.toolkits]

    assert "scheduler" in tool_names
    assert "calculator" in tool_names


def test_default_tools_do_not_duplicate_agent_tools() -> None:
    """An agent tool already present should not be duplicated by defaults.tools."""
    config = _test_config()
    config.defaults.tools = ["scheduler"]
    config.agents["summary"].tools = ["scheduler"]

    agent = _create_agent_for_test("summary", config=config)
    tool_names = [tool.name for tool in agent.spec.toolkits]

    assert tool_names.count("scheduler") == 1


def test_agent_include_default_tools_false_skips_config_defaults() -> None:
    """Agent include_default_tools=False should skip defaults.tools entirely."""
    config = _test_config()
    config.defaults.tools = ["scheduler", "calculator"]
    config.agents["summary"].tools = []
    config.agents["summary"].include_default_tools = False

    agent = _create_agent_for_test("summary", config=config)
    tool_names = [tool.name for tool in agent.spec.toolkits]

    assert "scheduler" not in tool_names
    assert "calculator" not in tool_names


def test_openclaw_compat_expands_to_implied_tools() -> None:
    """openclaw_compat should stay in the list and bring its implied tools."""
    config = _test_config()
    config.agents["summary"].tools = ["openclaw_compat"]
    config.agents["summary"].include_default_tools = False

    assert config.resolve_agent("summary").tools.tool_names == (
        "openclaw_compat",
        "shell",
        "filesystem",
        "duckduckgo",
        "website",
        "browser",
        "scheduler",
        "matrix_message",
        "attachments",
        "matrix_room",
    )


def test_openclaw_compat_expansion_dedupes_preserving_order() -> None:
    """Implied tool expansion should preserve first-seen order while deduping entries."""
    config = _test_config()
    config.agents["summary"].tools = [
        "browser",
        "openclaw_compat",
        "shell",
        "coding",
    ]
    config.defaults.tools = ["openclaw_compat", "calculator", "scheduler"]

    assert config.resolve_agent("summary").tools.tool_names == (
        "browser",
        "openclaw_compat",
        "shell",
        "filesystem",
        "calculator",
        "scheduler",
        "duckduckgo",
        "website",
        "matrix_message",
        "attachments",
        "matrix_room",
    )


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_uses_native_tool_lookups_for_openclaw_compat(
    mock_get_tool_by_name: MagicMock,
) -> None:
    """Agent construction should look up openclaw_compat and all its implied tools."""
    mock_get_tool_by_name.return_value = MagicMock()
    config = _test_config()
    config.agents["summary"].tools = ["openclaw_compat"]
    config.agents["summary"].include_default_tools = False

    _create_agent_for_test("summary", config=config)

    looked_up_tools = [call.args[0] for call in mock_get_tool_by_name.call_args_list]
    assert looked_up_tools == list(config.resolve_agent("summary").tools.tool_names)


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_passes_merged_tool_config_overrides_to_registered_tools(
    mock_get_tool_by_name: MagicMock,
) -> None:
    """Agent construction should merge defaults and agent overrides before tool lookup."""
    mock_get_tool_by_name.return_value = MagicMock()
    config = _test_config()
    config.defaults.tools = [
        {"shell": {"extra_env_passthrough": "DAWARICH_*", "enable_run_shell_command": False}},
    ]
    config.agents["general"].tools = [{"shell": {"enable_run_shell_command": True}}]

    _create_agent_for_test("general", config=config)

    shell_call = next(call for call in mock_get_tool_by_name.call_args_list if call.args[0] == "shell")
    assert shell_call.kwargs["tool_config_overrides"] == {
        "extra_env_passthrough": "DAWARICH_*",
        "enable_run_shell_command": True,
    }


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_builds_every_toolkit_from_the_caller_s_plugin_view(
    mock_get_tool_by_name: MagicMock,
) -> None:
    """Agent construction builds each toolkit from the one plugin view its caller captured."""
    mock_get_tool_by_name.return_value = MagicMock()
    config = _test_config()
    config.agents["general"].tools = ["shell", "coding", "duckduckgo", "website"]
    config.agents["general"].include_default_tools = False
    plugins = config_plugins(config, runtime_paths_for(config))

    _create_agent_for_test("general", config=config, plugins=plugins)

    assert len(mock_get_tool_by_name.call_args_list) == 4
    assert all(call.kwargs["tools"] is plugins.tools for call in mock_get_tool_by_name.call_args_list)


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_keeps_runtime_base_dir_separate_from_authored_tool_config(
    mock_get_tool_by_name: MagicMock,
    tmp_path: Path,
) -> None:
    """Workspace base_dir should stay runtime-only while authored config uses its own override channel."""
    mock_get_tool_by_name.return_value = MagicMock()

    workspace = agent_workspace_root_path(tmp_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    config = _test_config()
    config.agents["general"].memory_backend = "file"
    config.agents["general"].tools = [{"shell": {"enable_run_shell_command": False}}]
    config.agents["general"].include_default_tools = False

    _create_agent_for_test("general", config=_bind_runtime_paths(config, _runtime_paths(tmp_path)))

    assert mock_get_tool_by_name.call_args is not None
    assert mock_get_tool_by_name.call_args.kwargs["tool_config_overrides"] == {
        "enable_run_shell_command": False,
    }
    assert mock_get_tool_by_name.call_args.kwargs["tool_init_overrides"] == {"base_dir": str(workspace)}


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_continues_when_implied_tool_import_fails(
    mock_get_tool_by_name: MagicMock,
) -> None:
    """Optional dependency import failures should not abort agent creation with implied tools."""

    def _lookup_tool(
        name: str,
        _runtime_paths: object = None,
        *,
        credentials_manager: object | None = None,
        tool_config_overrides: dict[str, object] | None = None,
        tool_init_overrides: dict[str, object] | None = None,
        runtime_overrides: dict[str, object] | None = None,
        runs_in_worker: bool | None = None,
        workspace_in_worker: bool = False,
        allowed_shared_services: frozenset[str] | None = None,
        tool_output_workspace_root: object | None = None,
        agent_state_root: object | None = None,
        tool_output_auto_save_threshold_bytes: int = 50 * 1024,
        worker_target: object | None = None,
        runtime_config: object | None = None,
        tools: object | None = None,
    ) -> Toolkit:
        del (
            _runtime_paths,
            credentials_manager,
            tool_config_overrides,
            tool_init_overrides,
            runtime_overrides,
            runs_in_worker,
            workspace_in_worker,
            allowed_shared_services,
            tool_output_workspace_root,
            agent_state_root,
            tool_output_auto_save_threshold_bytes,
            worker_target,
            runtime_config,
            tools,
        )
        if name == "browser":
            missing_dependency_message = "No module named 'playwright'"
            raise ImportError(missing_dependency_message)
        return _toolkit_named(name)

    mock_get_tool_by_name.side_effect = _lookup_tool

    config = _test_config()
    config.agents["summary"].tools = ["openclaw_compat"]
    config.agents["summary"].include_default_tools = False

    agent = _create_agent_for_test("summary", config=config)

    tool_names = [tool.name for tool in agent.spec.toolkits]
    assert "browser" not in tool_names
    assert "openclaw_compat" in tool_names
    assert "shell" in tool_names
    assert "matrix_message" in tool_names


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_continues_when_tool_lookup_reports_unknown_tool(
    mock_get_tool_by_name: MagicMock,
) -> None:
    """Unknown or stale tool names should still be warned about and skipped."""

    def _lookup_tool(
        name: str,
        _runtime_paths: object = None,
        *,
        credentials_manager: object | None = None,
        tool_config_overrides: dict[str, object] | None = None,
        tool_init_overrides: dict[str, object] | None = None,
        runtime_overrides: dict[str, object] | None = None,
        runs_in_worker: bool | None = None,
        workspace_in_worker: bool = False,
        allowed_shared_services: frozenset[str] | None = None,
        tool_output_workspace_root: object | None = None,
        agent_state_root: object | None = None,
        tool_output_auto_save_threshold_bytes: int = 50 * 1024,
        worker_target: object | None = None,
        runtime_config: object | None = None,
        tools: object | None = None,
    ) -> Toolkit:
        del (
            _runtime_paths,
            credentials_manager,
            tool_config_overrides,
            tool_init_overrides,
            runtime_overrides,
            runs_in_worker,
            workspace_in_worker,
            allowed_shared_services,
            tool_output_workspace_root,
            agent_state_root,
            tool_output_auto_save_threshold_bytes,
            worker_target,
            runtime_config,
            tools,
        )
        if name == "stale_tool":
            msg = "Unknown tool: stale_tool"
            raise ValueError(msg)
        return _toolkit_named(name)

    mock_get_tool_by_name.side_effect = _lookup_tool

    config = _test_config()
    config.agents["general"].tools = ["stale_tool", "shell"]
    config.agents["general"].include_default_tools = False

    agent = _create_agent_for_test("general", config=config)

    assert [tool.name for tool in agent.spec.toolkits] == ["shell", "read_tool_output"]


def test_create_agent_skips_a_toolkit_whose_construction_raises_unexpectedly(
    tmp_path: Path,
) -> None:
    """A toolkit failing with something other than ValueError or ImportError must not stop the agent."""
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    config.agents["general"].tools = ["file", "calculator"]
    config.agents["general"].include_default_tools = False
    build_agent_toolkit = toolkit_builder.build_agent_toolkit

    def build(tool_name: str, **kwargs: object) -> Toolkit | None:
        if tool_name == "filesystem":
            msg = "toolkit constructor bug"
            raise RuntimeError(msg)
        return build_agent_toolkit(tool_name, **kwargs)

    with patch.object(toolkit_builder, "build_agent_toolkit", side_effect=build):
        agent = _create_agent_for_test("general", config=config)

    assert [tool.name for tool in agent.spec.toolkits] == ["calculator", "read_tool_output"]


def test_create_agent_skips_a_toolkit_whose_function_fails_adaptation(tmp_path: Path) -> None:
    """A plugin function that fails adaptation drops its own toolkit, never the agent."""
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    config.agents["general"].tools = ["file", "calculator"]
    config.agents["general"].include_default_tools = False
    build_agent_toolkit = toolkit_builder.build_agent_toolkit

    def ping(text: str, agent: object = None) -> str:
        del agent
        return text

    def build(tool_name: str, **kwargs: object) -> Toolkit | None:
        if tool_name == "filesystem":
            return Toolkit(name="filesystem", tools=[ping])
        return build_agent_toolkit(tool_name, **kwargs)

    with patch.object(toolkit_builder, "build_agent_toolkit", side_effect=build), capture_logs() as logs:
        agent = _create_agent_for_test("general", config=config)

    assert [tool.name for tool in agent.spec.toolkits] == ["calculator", "read_tool_output"]
    [warning] = [log for log in logs if log["event"] == "Could not load tool for agent construction"]
    assert warning["tool"] == "filesystem"
    assert "'ping' takes agent" in warning["error"]


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_expands_openclaw_compat_for_worker_tool_overrides(
    mock_get_tool_by_name: MagicMock,
) -> None:
    """Worker override list should receive expanded tool names including openclaw_compat."""
    mock_get_tool_by_name.return_value = MagicMock()
    config = _test_config()
    config.agents["summary"].tools = ["openclaw_compat"]
    config.agents["summary"].include_default_tools = False
    config.agents["summary"].worker_tools = ["openclaw_compat"]

    _create_agent_for_test("summary", config=config)

    expected_worker_tools = tuple(config.expand_tool_names(["openclaw_compat"]))
    assert resolve_agent_tools(config, "summary", builtin_tool_registry()).facts.worker_tools == expected_worker_tools
    placement = tool_placement(runtime_paths_for(config), builtin_tool_registry())
    placements = {call.args[0]: call.kwargs["runs_in_worker"] for call in mock_get_tool_by_name.call_args_list}
    assert placements
    assert placements == {
        tool_name: placement.runs_in_worker(tool_name, expected_worker_tools) for tool_name in placements
    }


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_uses_memory_file_workspace_for_base_dir_tools(
    mock_get_tool_by_name: MagicMock,
    tmp_path: Path,
) -> None:
    """Shared file-backed agents should point tools at the canonical workspace root."""
    mock_get_tool_by_name.return_value = MagicMock()

    workspace = agent_workspace_root_path(tmp_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "README.md").write_text("Canonical workspace.\n", encoding="utf-8")
    config = _test_config()
    config.agents["general"].memory_backend = "file"
    config.agents["general"].tools = ["coding", "shell", "duckduckgo"]
    config.agents["general"].include_default_tools = False

    _create_agent_for_test("general", config=_bind_runtime_paths(config, _runtime_paths(tmp_path)))

    overrides_by_tool = {
        call.args[0]: call.kwargs.get("tool_init_overrides") for call in mock_get_tool_by_name.call_args_list
    }
    assert overrides_by_tool["filesystem"] == {"base_dir": str(workspace)}
    assert overrides_by_tool["shell"] == {"base_dir": str(workspace)}
    assert overrides_by_tool["duckduckgo"] is None


def test_direct_agent_toolkit_exposes_output_redirect_for_workspace_agent(tmp_path: Path) -> None:
    """MindRoom-owned direct toolkits should use the same central output-file wrapper."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    config.agents["general"].memory_backend = "file"
    agent_runtime = resolve_agent_runtime(
        "general",
        config,
        runtime_paths,
        execution_identity=None,
        create=True,
    )

    toolkit = build_agent_toolkit(
        "memory",
        agent_tools=resolve_agent_tools(config, "general", builtin_tool_registry()),
        placement=tool_placement(runtime_paths, builtin_tool_registry()),
        runtime_paths=runtime_paths,
        agent_runtime=agent_runtime,
        execution_identity=None,
    )

    assert toolkit is not None
    function = toolkit_offers(toolkit, "memory")
    assert OUTPUT_PATH_ARGUMENT in function.parameters["properties"]


@pytest.mark.parametrize("tool_name", ["memory", "self_config", "skill_manage"])
def test_direct_agent_toolkit_records_its_construction(tmp_path: Path, tool_name: str) -> None:
    """Background tool jobs authorize a direct toolkit's calls only from the construction it records."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    config.agents["general"].memory_backend = "file"
    agent_runtime = resolve_agent_runtime(
        "general",
        config,
        runtime_paths,
        execution_identity=None,
        create=True,
    )

    toolkit = build_agent_toolkit(
        tool_name,
        agent_tools=resolve_agent_tools(config, "general", builtin_tool_registry()),
        placement=tool_placement(runtime_paths, builtin_tool_registry()),
        runtime_paths=runtime_paths,
        agent_runtime=agent_runtime,
        execution_identity=None,
    )

    assert toolkit is not None
    construction = toolkit.tool_construction
    assert construction is not None
    assert construction.name == tool_name


def test_memory_toolkit_is_omitted_when_agent_memory_is_disabled(tmp_path: Path) -> None:
    """Agents with an effective disabled memory backend should not receive MemoryTools."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    config.memory.backend = "mem0"
    config.agents["general"].tools = ["memory"]
    assert "memory" in [
        entry.name for entry in resolve_agent_tools(config, "general", builtin_tool_registry()).candidates()
    ]

    config.agents["general"].memory_backend = "none"

    assert "memory" not in [
        entry.name for entry in resolve_agent_tools(config, "general", builtin_tool_registry()).candidates()
    ]


def test_resolve_agent_workspace_uses_canonical_agent_workspace_for_file_memory(tmp_path: Path) -> None:
    """Shared file-backed agents should resolve to the canonical agent workspace root."""
    config = _test_config()
    config.agents["general"].memory_backend = "file"
    runtime_paths = _runtime_paths(tmp_path, config_path=tmp_path / "cfg" / "config.yaml")
    bound_config = _bind_runtime_paths(config, runtime_paths)

    workspace = resolve_agent_runtime(
        "general",
        bound_config,
        runtime_paths,
        execution_identity=None,
        create=True,
    ).workspace

    expected_workspace = agent_workspace_root_path(tmp_path, "general")
    assert workspace is not None
    assert workspace.root == expected_workspace
    assert not (runtime_paths.config_dir / "workspace").exists()


def _private_runtime_resolution_context(
    tmp_path: Path,
    *,
    requester_id: str | None = "requester-a",
) -> tuple[Config, RuntimePaths, ToolExecutionIdentity]:
    """Return one bound private runtime context with a configurable requester."""
    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(per="user", root="mind_data")
    runtime_paths = _runtime_paths(tmp_path / "storage", config_path=tmp_path / "cfg" / "config.yaml")
    return (
        _bind_runtime_paths(config, runtime_paths),
        runtime_paths,
        ToolExecutionIdentity(
            channel="matrix",
            agent_name="general",
            requester_id=requester_id,
            room_id="room-a",
            thread_id="thread-a",
            resolved_thread_id="thread-a",
            session_id="session-a",
        ),
    )


def test_resolve_agent_runtime_persists_private_instance_identity_on_materialization(tmp_path: Path) -> None:
    """Private workspace materialization must durably record its resolved owner."""
    bound_config, runtime_paths, execution_identity = _private_runtime_resolution_context(tmp_path)
    worker_key = resolve_worker_key("user", execution_identity, agent_name="general")
    assert worker_key is not None

    resolve_agent_runtime(
        "general",
        bound_config,
        runtime_paths,
        execution_identity=execution_identity,
        create=True,
    )

    scope_root = private_instance_scope_root_path(runtime_paths.storage_root, worker_key)
    assert load_private_instance_identity(runtime_paths.storage_root, scope_root) == PrivateInstanceIdentity(
        worker_key=worker_key,
        requester_id="requester-a",
    )


def test_session_storage_records_the_owner_of_a_new_private_instance(tmp_path: Path) -> None:
    """A turn can open its session storage before building the agent; the owner record must come first anyway."""
    bound_config, runtime_paths, execution_identity = _private_runtime_resolution_context(tmp_path)
    worker_key = resolve_worker_key("user", execution_identity, agent_name="general")
    assert worker_key is not None

    create_session_storage("general", bound_config, runtime_paths, execution_identity=execution_identity)
    resolve_agent_runtime("general", bound_config, runtime_paths, execution_identity=execution_identity, create=True)

    scope_root = private_instance_scope_root_path(runtime_paths.storage_root, worker_key)
    assert load_private_instance_identity(runtime_paths.storage_root, scope_root) == PrivateInstanceIdentity(
        worker_key=worker_key,
        requester_id="requester-a",
    )
    owners = private_instances_for_agent(runtime_paths.storage_root, "general", "user")
    assert [owner.requester_id for owner in owners] == ["requester-a"]


def test_resolve_agent_runtime_reconciles_a_populated_legacy_workspace_without_an_identity_record(
    tmp_path: Path,
) -> None:
    """Legacy private workspaces remain usable but are not retrospectively made discoverable."""
    bound_config, runtime_paths, execution_identity = _private_runtime_resolution_context(tmp_path)
    template_dir = tmp_path / "template"
    template_dir.mkdir()
    (template_dir / "SOUL.md").write_text("template\n", encoding="utf-8")
    bound_config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir=str(template_dir),
    )
    worker_key = resolve_worker_key("user", execution_identity, agent_name="general")
    assert worker_key is not None
    scope_root = private_instance_scope_root_path(runtime_paths.storage_root, worker_key)
    workspace_root = scope_root / "general" / "mind_data"
    workspace_root.mkdir(parents=True)
    (workspace_root / "legacy.txt").write_text("keep\n", encoding="utf-8")

    runtime = resolve_agent_runtime(
        "general",
        bound_config,
        runtime_paths,
        execution_identity=execution_identity,
        create=True,
    )

    assert runtime.workspace is not None
    assert runtime.workspace.root == workspace_root
    assert (workspace_root / "legacy.txt").read_text(encoding="utf-8") == "keep\n"
    assert (workspace_root / "SOUL.md").read_text(encoding="utf-8") == "template\n"
    assert load_private_instance_identity(runtime_paths.storage_root, scope_root) is None


def test_resolve_agent_runtime_read_only_private_instance_identity_resolution_does_not_persist(
    tmp_path: Path,
) -> None:
    """Read-only private resolution must not create an identity record or its parent scope."""
    bound_config, runtime_paths, execution_identity = _private_runtime_resolution_context(tmp_path)
    worker_key = resolve_worker_key("user", execution_identity, agent_name="general")
    assert worker_key is not None

    resolve_agent_runtime(
        "general",
        bound_config,
        runtime_paths,
        execution_identity=execution_identity,
        create=False,
    )

    scope_root = private_instance_scope_root_path(runtime_paths.storage_root, worker_key)
    assert not scope_root.exists()
    assert not (runtime_paths.storage_root / "private_instances").exists()


def test_resolve_agent_runtime_persists_private_instance_identity_before_workspace_reconciliation(
    tmp_path: Path,
) -> None:
    """Workspace reconciliation must observe the already-persisted private owner record."""
    bound_config, runtime_paths, execution_identity = _private_runtime_resolution_context(tmp_path)
    worker_key = resolve_worker_key("user", execution_identity, agent_name="general")
    assert worker_key is not None
    scope_root = private_instance_scope_root_path(runtime_paths.storage_root, worker_key)
    expected_identity = PrivateInstanceIdentity(worker_key=worker_key, requester_id="requester-a")

    def verify_identity_before_workspace(*args: object, **kwargs: object) -> object:
        assert load_private_instance_identity(runtime_paths.storage_root, scope_root) == expected_identity
        return resolve_workspace(*args, **kwargs)

    with patch(
        "mindroom.runtime_resolution.resolve_agent_workspace_from_state_path",
        side_effect=verify_identity_before_workspace,
    ):
        resolve_agent_runtime(
            "general",
            bound_config,
            runtime_paths,
            execution_identity=execution_identity,
            create=True,
        )


def test_resolve_agent_runtime_separates_previously_colliding_requesters(
    tmp_path: Path,
) -> None:
    """Distinct requester spellings must resolve to separate private instance scopes."""
    bound_config, runtime_paths, first_identity = _private_runtime_resolution_context(
        tmp_path,
        requester_id="requester/a",
    )
    second_identity = replace(first_identity, requester_id="requester?a")

    first_runtime = resolve_agent_runtime(
        "general",
        bound_config,
        runtime_paths,
        execution_identity=first_identity,
        create=True,
    )
    second_runtime = resolve_agent_runtime(
        "general",
        bound_config,
        runtime_paths,
        execution_identity=second_identity,
        create=True,
    )

    assert first_runtime.execution.worker_key == "v1:default:user:~requester%2Fa"
    assert second_runtime.execution.worker_key == "v1:default:user:~requester%3Fa"
    assert first_runtime.state_root != second_runtime.state_root


def test_resolve_agent_execution_rejects_private_instance_identity_without_requester(tmp_path: Path) -> None:
    """Private execution resolution must reject a missing requester before routing a worker."""
    bound_config, runtime_paths, execution_identity = _private_runtime_resolution_context(tmp_path, requester_id=None)

    with pytest.raises(
        ValueError,
        match=re.escape("Private agent 'general' requires a requester identity to resolve requester-local state"),
    ):
        resolve_agent_execution("general", bound_config, runtime_paths, execution_identity=execution_identity)


def test_session_storage_refuses_a_private_instance_owned_by_a_mindroom_account(tmp_path: Path) -> None:
    """A private agent run as its own account, like an internal todo poke, must not create an instance it owns."""
    bound_config, runtime_paths, execution_identity = _private_runtime_resolution_context(tmp_path)
    agent_identity = replace(execution_identity, requester_id=current_entity_id("general", runtime_paths).full_id)

    with pytest.raises(ValueError, match=re.escape("requires a human or bot-account requester")):
        create_session_storage("general", bound_config, runtime_paths, execution_identity=agent_identity)

    assert private_instances_for_agent(runtime_paths.storage_root, "general", "user") == ()


def test_resolve_agent_runtime_rejects_whitespace_private_instance_requester_before_creation(
    tmp_path: Path,
) -> None:
    """Whitespace-only requester IDs must fail at ingress before private storage is materialized."""
    bound_config, runtime_paths, execution_identity = _private_runtime_resolution_context(
        tmp_path,
        requester_id=" \t ",
    )

    with pytest.raises(
        ValueError,
        match=re.escape("Private agent 'general' requires a requester identity to resolve requester-local state"),
    ):
        resolve_agent_runtime(
            "general",
            bound_config,
            runtime_paths,
            execution_identity=execution_identity,
            create=True,
        )

    assert not (runtime_paths.storage_root / "private_instances").exists()


def test_resolve_agent_runtime_shared_create_does_not_create_private_instance_identity_namespace(
    tmp_path: Path,
) -> None:
    """Shared materialization must not create a private ownership namespace."""
    runtime_paths = _runtime_paths(tmp_path / "storage", config_path=tmp_path / "cfg" / "config.yaml")
    config = _bind_runtime_paths(_test_config(), runtime_paths)

    resolve_agent_runtime("general", config, runtime_paths, execution_identity=None, create=True)

    assert not (runtime_paths.storage_root / "private_instances").exists()


def test_resolve_agent_workspace_rejects_private_root_symlink_escape(tmp_path: Path) -> None:
    """Private roots must not resolve outside the canonical private-instance state root."""
    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(per="user", root="mind_data")
    runtime_paths = _runtime_paths(tmp_path, config_path=tmp_path / "cfg" / "config.yaml")
    bound_config = _bind_runtime_paths(config, runtime_paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="$thread",
    )
    state_root = resolve_agent_runtime(
        "general",
        bound_config,
        runtime_paths,
        execution_identity=identity,
    ).state_root
    state_root.mkdir(parents=True, exist_ok=True)
    outside_root = tmp_path / "outside"
    outside_root.mkdir(parents=True, exist_ok=True)
    (state_root / "mind_data").symlink_to(outside_root, target_is_directory=True)

    with pytest.raises(ValueError, match=re.escape("private.root must stay within the workspace root")):
        resolve_agent_runtime(
            "general",
            bound_config,
            runtime_paths,
            execution_identity=identity,
        )


def test_resolve_agent_workspace_rejects_private_state_root_symlink_escape(tmp_path: Path) -> None:
    """Private state roots must not be symlinked outside their canonical scope root."""
    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(per="user", root="mind_data")
    runtime_paths = _runtime_paths(tmp_path, config_path=tmp_path / "cfg" / "config.yaml")
    bound_config = _bind_runtime_paths(config, runtime_paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="$thread",
    )
    worker_key = resolve_worker_key("user", identity, agent_name="general")
    assert worker_key is not None
    canonical_state_root = private_instance_scope_root_path(runtime_paths.storage_root, worker_key) / "general"
    canonical_state_root.parent.mkdir(parents=True, exist_ok=True)
    outside_root = tmp_path / "outside"
    outside_root.mkdir(parents=True, exist_ok=True)
    canonical_state_root.symlink_to(outside_root, target_is_directory=True)

    with pytest.raises(ValueError, match="Private state root must stay within the private scope root"):
        resolve_agent_runtime(
            "general",
            bound_config,
            runtime_paths,
            execution_identity=identity,
        )


def test_resolve_agent_runtime_rejects_private_scope_root_symlink_escape(tmp_path: Path) -> None:
    """Private state roots must stay under the resolved storage root even if the scope root is symlinked."""
    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(per="user", root="mind_data")
    runtime_paths = _runtime_paths(tmp_path, config_path=tmp_path / "cfg" / "config.yaml")
    bound_config = _bind_runtime_paths(config, runtime_paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="$thread",
    )
    worker_key = resolve_worker_key("user", identity, agent_name="general")
    assert worker_key is not None
    scope_root = private_instance_scope_root_path(runtime_paths.storage_root, worker_key)
    scope_root.parent.mkdir(parents=True, exist_ok=True)
    outside_root = tmp_path / "outside"
    outside_root.mkdir(parents=True, exist_ok=True)
    scope_root.symlink_to(outside_root, target_is_directory=True)

    with pytest.raises(ValueError, match="Private scope root must stay within the canonical root"):
        resolve_agent_runtime(
            "general",
            bound_config,
            runtime_paths,
            execution_identity=identity,
        )


def test_resolve_agent_workspace_rejects_private_context_symlink_escape(tmp_path: Path) -> None:
    """Private context files must not resolve outside the private workspace root."""
    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        context_files=["notes/SOUL.md"],
    )
    runtime_paths = _runtime_paths(tmp_path, config_path=tmp_path / "cfg" / "config.yaml")
    bound_config = _bind_runtime_paths(config, runtime_paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="$thread",
    )
    workspace = resolve_agent_runtime(
        "general",
        bound_config,
        runtime_paths,
        execution_identity=identity,
        create=True,
    ).workspace
    assert workspace is not None
    outside_root = tmp_path / "outside"
    outside_root.mkdir(parents=True, exist_ok=True)
    notes_link = workspace.root / "notes"
    notes_link.symlink_to(outside_root, target_is_directory=True)

    with pytest.raises(
        ValueError,
        match=re.escape("private.context_files must stay within the workspace root"),
    ):
        resolve_agent_runtime(
            "general",
            bound_config,
            runtime_paths,
            execution_identity=identity,
        )


def test_resolve_agent_runtime_uses_shared_agent_roots_for_shared_agents(tmp_path: Path) -> None:
    """Shared agents should resolve one canonical shared state root with no worker key."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)

    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=None, create=True)

    assert runtime.execution.is_private is False
    assert runtime.execution.worker_key is None
    assert runtime.state_root == agent_state_root_path(tmp_path, "general")
    assert runtime.workspace.root == agent_workspace_root_path(tmp_path, "general")
    assert runtime.workspace.file_memory_path is None


def test_resolve_agent_runtime_routes_shared_sessions_to_explicit_session_storage(tmp_path: Path) -> None:
    """Session state may live off the canonical workspace storage root."""
    session_storage = tmp_path / "session-state"
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_SESSION_STORAGE_PATH": str(session_storage)},
    )
    config = _bind_runtime_paths(_test_config(), runtime_paths)

    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=None)

    assert runtime.state_root == agent_state_root_path(runtime_paths.storage_root, "general")
    assert runtime.session_state_root == session_storage / "agents" / "general"


def test_resolve_agent_runtime_routes_private_sessions_to_explicit_session_storage(tmp_path: Path) -> None:
    """Private session paths preserve their stable storage-relative identity."""
    session_storage = tmp_path / "session-state"
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_SESSION_STORAGE_PATH": str(session_storage)},
    )
    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(per="user")
    config = _bind_runtime_paths(config, runtime_paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="s1",
    )

    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=identity)

    relative_state_root = runtime.state_root.relative_to(runtime_paths.storage_root)
    assert runtime.session_state_root == session_storage / relative_state_root


def test_runtime_resolution_exports_public_resolved_agent_execution_contract(tmp_path: Path) -> None:
    """The runtime-resolution seam should return a public result type."""
    from mindroom import runtime_resolution  # noqa: PLC0415

    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)

    assert "ResolvedAgentExecution" in runtime_resolution.__all__

    resolved_execution = runtime_resolution.resolve_agent_execution(
        "general",
        config,
        runtime_paths,
        execution_identity=None,
    )

    assert type(resolved_execution) is runtime_resolution.ResolvedAgentExecution
    assert resolved_execution.agent_name == "general"
    assert resolved_execution.is_private is False


def test_resolve_agent_runtime_keeps_user_scope_worker_key_for_shared_agents(tmp_path: Path) -> None:
    """Shared scoped agents should still resolve their worker key from execution identity."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    config.agents["general"].worker_scope = "user"
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="s1",
    )

    runtime = resolve_agent_runtime(
        "general",
        config,
        runtime_paths,
        execution_identity=identity,
        create=True,
    )

    assert runtime.execution.is_private is False
    assert runtime.execution.execution_scope == "user"
    assert runtime.execution.worker_key == resolve_worker_key("user", identity, agent_name="general")
    assert runtime.state_root == agent_state_root_path(tmp_path, "general")
    assert runtime.workspace.root == agent_workspace_root_path(tmp_path, "general")
    assert runtime.workspace.file_memory_path is None


def test_resolve_agent_runtime_without_identity_keeps_shared_roots_under_the_tenant_worker(tmp_path: Path) -> None:
    """Without a request, a shared agent's execution uses its tenant's shared worker, and its state stays shared."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"CUSTOMER_ID": "tenant-123"},
    )
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    config.agents["general"].worker_scope = "shared"

    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=None, create=True)

    assert runtime.execution.is_private is False
    assert runtime.execution.execution_scope == "shared"
    assert runtime.execution.worker_key == "v1:tenant-123:shared:general"
    assert runtime.state_root == agent_state_root_path(tmp_path, "general")
    assert runtime.workspace.root == agent_workspace_root_path(tmp_path, "general")


def test_resolve_agent_runtime_uses_private_instance_roots_for_private_agents(
    tmp_path: Path,
    build_private_template_dir: Callable[..., Path],
) -> None:
    """Private agents should resolve requester-local state, workspace, and worker key together."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    template_dir = build_private_template_dir("runtime_template")
    config.agents["general"].memory_backend = "file"
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir=str(template_dir),
        context_files=["USER.md"],
    )
    config = _bind_runtime_paths(config, runtime_paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="s1",
    )

    runtime = resolve_agent_runtime(
        "general",
        config,
        runtime_paths,
        execution_identity=identity,
        create=True,
    )
    expected_worker_key = resolve_worker_key("user", identity, agent_name="general")
    assert expected_worker_key is not None
    assert runtime.execution.is_private is True
    assert runtime.execution.worker_key == expected_worker_key
    assert runtime.state_root == (private_instance_scope_root_path(tmp_path, expected_worker_key) / "general")
    assert runtime.workspace.root == runtime.state_root / "mind_data"
    assert runtime.workspace.file_memory_path == runtime.workspace.root


def test_dedicated_worker_runtime_resolution_never_writes_the_private_identity_record(tmp_path: Path) -> None:
    """Workers do not mount the private scope, so only the primary creates or locks its identity record."""
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:localhost",
        room_id="!room:localhost",
        thread_id=None,
        resolved_thread_id=None,
        session_id="s1",
    )
    worker_key = resolve_worker_key("user_agent", identity, agent_name="general")
    assert worker_key is not None
    primary_paths = _runtime_paths(tmp_path)
    worker_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MINDROOM_SANDBOX_RUNNER_MODE": "true",
            "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": worker_key,
        },
    )
    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(per="user_agent", root="mind_data")
    scope_root = private_instance_scope_root_path(tmp_path, worker_key)
    # The worker sees only the private workspace the primary already materialized.
    (scope_root / "general" / "mind_data").mkdir(parents=True)

    runtime = resolve_agent_runtime(
        "general",
        _bind_runtime_paths(config, worker_paths),
        worker_paths,
        execution_identity=identity,
        create=True,
    )

    assert runtime.workspace is not None
    assert runtime.workspace.root == scope_root / "general" / "mind_data"
    assert sorted(entry.name for entry in scope_root.iterdir()) == ["general"]

    resolve_agent_runtime(
        "general",
        _bind_runtime_paths(config, primary_paths),
        primary_paths,
        execution_identity=identity,
        create=True,
    )
    assert load_private_instance_identity(tmp_path, scope_root) is None
    shutil.rmtree(scope_root)
    resolve_agent_runtime(
        "general",
        _bind_runtime_paths(config, primary_paths),
        primary_paths,
        execution_identity=identity,
        create=True,
    )
    assert load_private_instance_identity(tmp_path, scope_root) == PrivateInstanceIdentity(
        worker_key=worker_key,
        requester_id="@alice:localhost",
    )


def test_resolve_agent_runtime_creates_workspace_knowledge_links_for_workspace_local_shared_bases(
    tmp_path: Path,
) -> None:
    """Workspace-local shared knowledge should be exposed through a canonical workspace symlink."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    knowledge_root = tmp_path / "agents" / "general" / "workspace" / "research"
    knowledge_root.mkdir(parents=True, exist_ok=True)
    config.agents["general"].memory_backend = "file"
    config.agents["general"].knowledge_bases = ["research"]
    config.knowledge_bases["research"] = KnowledgeBaseConfig(path=str(knowledge_root))

    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=None, create=True)
    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=None, create=True)

    assert runtime.workspace is not None
    knowledge_link = runtime.workspace.root / "knowledge" / "research"
    assert knowledge_link.is_symlink()
    assert knowledge_link.resolve() == knowledge_root.resolve()


def test_resolve_agent_runtime_skips_workspace_knowledge_links_for_external_shared_bases(tmp_path: Path) -> None:
    """Shared knowledge outside the workspace should not get a misleading in-workspace alias."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    knowledge_root = tmp_path / "research"
    knowledge_root.mkdir(parents=True, exist_ok=True)
    config.agents["general"].memory_backend = "file"
    config.agents["general"].knowledge_bases = ["research"]
    config.knowledge_bases["research"] = KnowledgeBaseConfig(path=str(knowledge_root))

    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=None, create=True)

    assert runtime.workspace is not None
    knowledge_link = runtime.workspace.root / "knowledge" / "research"
    assert not knowledge_link.exists()
    assert not knowledge_link.is_symlink()


def test_resolve_agent_runtime_creates_workspace_knowledge_links_for_private_bases(tmp_path: Path) -> None:
    """PrivateAgentKnowledge should also surface through workspace-local symlinks."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    config.agents["general"].memory_backend = "file"
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        knowledge=AgentPrivateKnowledgeConfig(path="kb_repo"),
    )
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="s1",
    )

    runtime = resolve_agent_runtime(
        "general",
        config,
        runtime_paths,
        execution_identity=identity,
        create=True,
    )
    runtime = resolve_agent_runtime(
        "general",
        config,
        runtime_paths,
        execution_identity=identity,
        create=True,
    )

    assert runtime.workspace is not None
    private_base_id = config.resolve_agent("general").policy.private_knowledge_base_id
    assert private_base_id is not None
    knowledge_link = runtime.workspace.root / "knowledge" / private_base_id
    assert knowledge_link.is_symlink()
    assert knowledge_link.resolve() == (runtime.workspace.root / "kb_repo").resolve()


def test_workspace_knowledge_links_never_follow_a_swapped_knowledge_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A knowledge directory swapped for a link after resolution never receives the primary's links."""
    workspace = tmp_path / "agents" / "general" / "workspace"
    research = workspace / "research"
    research.mkdir(parents=True)
    (workspace / "knowledge").mkdir()
    victim_knowledge = tmp_path / "victim-workspace" / "knowledge"
    victim_knowledge.mkdir(parents=True)
    resolve_workspace_relative_path = workspaces_module.resolve_workspace_relative_path

    def resolve_then_swap(*args: object, **kwargs: object) -> Path:
        resolved = resolve_workspace_relative_path(*args, **kwargs)
        (workspace / "knowledge").rename(workspace / "knowledge-moved")
        (workspace / "knowledge").symlink_to(victim_knowledge, target_is_directory=True)
        return resolved

    monkeypatch.setattr(workspaces_module, "resolve_workspace_relative_path", resolve_then_swap)

    with pytest.raises(OSError, match=r"Too many levels|Not a directory"):
        workspaces_module.ensure_workspace_knowledge_links(workspace, knowledge_paths={"research": research.resolve()})

    assert list(victim_knowledge.iterdir()) == []


def test_workspace_knowledge_links_never_follow_a_replaced_workspace(tmp_path: Path) -> None:
    """A workspace replaced by a link after runtime resolution never receives the primary's knowledge links."""
    workspace = tmp_path / "agents" / "general" / "workspace"
    workspace.mkdir(parents=True)
    victim = tmp_path / "credentials"
    (victim / "research").mkdir(parents=True)
    workspace.rename(tmp_path / "moved-workspace")
    workspace.symlink_to(victim, target_is_directory=True)

    with pytest.raises(OSError, match=r"Too many levels|Not a directory"):
        workspaces_module.ensure_workspace_knowledge_links(workspace, knowledge_paths={"research": victim / "research"})

    assert sorted(entry.name for entry in victim.iterdir()) == ["research"]


def test_resolve_agent_runtime_removes_stale_workspace_knowledge_links(tmp_path: Path) -> None:
    """Removing a bound knowledge base should remove its canonical workspace alias."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    knowledge_root = tmp_path / "agents" / "general" / "workspace" / "research"
    knowledge_root.mkdir(parents=True, exist_ok=True)
    config.agents["general"].memory_backend = "file"
    config.agents["general"].knowledge_bases = ["research"]
    config.knowledge_bases["research"] = KnowledgeBaseConfig(path=str(knowledge_root))

    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=None, create=True)

    assert runtime.workspace is not None
    knowledge_link = runtime.workspace.root / "knowledge" / "research"
    assert knowledge_link.is_symlink()

    config.agents["general"].knowledge_bases = []

    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=None, create=True)

    assert runtime.workspace is not None
    knowledge_link = runtime.workspace.root / "knowledge" / "research"
    assert not knowledge_link.exists()
    assert not knowledge_link.is_symlink()


def test_resolve_agent_runtime_reuses_existing_workspace_local_knowledge_directory(tmp_path: Path) -> None:
    """A knowledge base already rooted at the canonical path should be reused as-is."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    knowledge_root = tmp_path / "agents" / "general" / "workspace" / "knowledge" / "research"
    knowledge_root.mkdir(parents=True, exist_ok=True)
    config.agents["general"].memory_backend = "file"
    config.agents["general"].knowledge_bases = ["research"]
    config.knowledge_bases["research"] = KnowledgeBaseConfig(path=str(knowledge_root))

    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=None, create=True)

    assert runtime.workspace is not None
    knowledge_link = runtime.workspace.root / "knowledge" / "research"
    assert knowledge_link.exists()
    assert not knowledge_link.is_symlink()


def test_resolve_agent_runtime_skips_workspace_knowledge_links_for_targets_below_canonical_alias_path(
    tmp_path: Path,
) -> None:
    """A knowledge base already nested under the canonical alias path should be reused without a new alias."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    knowledge_root = tmp_path / "agents" / "general" / "workspace" / "knowledge" / "research" / "docs"
    knowledge_root.mkdir(parents=True, exist_ok=True)
    config.agents["general"].memory_backend = "file"
    config.agents["general"].knowledge_bases = ["research"]
    config.knowledge_bases["research"] = KnowledgeBaseConfig(path=str(knowledge_root))

    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=None, create=True)

    assert runtime.workspace is not None
    knowledge_link = runtime.workspace.root / "knowledge" / "research"
    assert knowledge_link.exists()
    assert knowledge_link.is_dir()
    assert not knowledge_link.is_symlink()
    assert (knowledge_link / "docs").resolve() == knowledge_root.resolve()


def test_resolve_agent_runtime_preserves_configured_external_workspace_knowledge_symlink(tmp_path: Path) -> None:
    """A configured canonical knowledge symlink should not be deleted just because it points outside the workspace."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    external_root = tmp_path / "external_repo"
    external_root.mkdir(parents=True, exist_ok=True)
    knowledge_root = tmp_path / "agents" / "general" / "workspace" / "knowledge" / "research"
    knowledge_root.parent.mkdir(parents=True, exist_ok=True)
    knowledge_root.symlink_to(external_root, target_is_directory=True)
    config.agents["general"].memory_backend = "file"
    config.agents["general"].knowledge_bases = ["research"]
    config.knowledge_bases["research"] = KnowledgeBaseConfig(path=str(knowledge_root))

    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=None, create=True)

    assert runtime.workspace is not None
    knowledge_link = runtime.workspace.root / "knowledge" / "research"
    assert knowledge_link.is_symlink()
    assert knowledge_link.resolve() == external_root.resolve()


def test_resolve_agent_runtime_preserves_configured_workspace_local_knowledge_symlink_when_unbound(
    tmp_path: Path,
) -> None:
    """A configured canonical knowledge symlink should survive agent unbinding when it is the real knowledge root."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    workspace_root = tmp_path / "agents" / "general" / "workspace"
    target_root = workspace_root / "docs" / "research"
    target_root.mkdir(parents=True, exist_ok=True)
    knowledge_root = workspace_root / "knowledge" / "research"
    knowledge_root.parent.mkdir(parents=True, exist_ok=True)
    knowledge_root.symlink_to(target_root, target_is_directory=True)
    config.agents["general"].memory_backend = "file"
    config.agents["general"].knowledge_bases = ["research"]
    config.knowledge_bases["research"] = KnowledgeBaseConfig(path=str(knowledge_root))

    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=None, create=True)

    assert runtime.workspace is not None
    assert knowledge_root.is_symlink()
    assert knowledge_root.resolve() == target_root.resolve()

    config.agents["general"].knowledge_bases = []

    runtime = resolve_agent_runtime("general", config, runtime_paths, execution_identity=None, create=True)

    assert runtime.workspace is not None
    assert knowledge_root.is_symlink()
    assert knowledge_root.resolve() == target_root.resolve()


def test_resolve_agent_runtime_skips_workspace_knowledge_links_for_private_root_dot_path(tmp_path: Path) -> None:
    """A private knowledge path of '.' should not mirror the whole workspace inside itself."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    config.agents["general"].memory_backend = "file"
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        knowledge=AgentPrivateKnowledgeConfig(path="."),
    )
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="s1",
    )

    runtime = resolve_agent_runtime(
        "general",
        config,
        runtime_paths,
        execution_identity=identity,
        create=True,
    )

    assert runtime.workspace is not None
    private_base_id = config.resolve_agent("general").policy.private_knowledge_base_id
    assert private_base_id is not None
    knowledge_link = runtime.workspace.root / "knowledge" / private_base_id
    assert not knowledge_link.exists()
    assert not knowledge_link.is_symlink()


def test_private_workspace_template_preserves_metadata_and_backfills_missing_files(tmp_path: Path) -> None:
    """Private templates should preserve file metadata and backfill new files without overwriting edits."""
    template_dir = tmp_path / "template"
    template_dir.mkdir(parents=True, exist_ok=True)
    script_path = template_dir / "bootstrap.sh"
    script_path.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    script_path.chmod(0o755)
    template_mtime_ns = 1_700_000_000_000_000_000
    os.utime(script_path, ns=(template_mtime_ns, template_mtime_ns))
    xattrs_supported = False
    if hasattr(os, "setxattr"):
        try:
            os.setxattr(script_path, "user.mindroom-test", b"template")
        except OSError:
            pass
        else:
            xattrs_supported = True

    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir=str(template_dir),
    )
    runtime_paths = _runtime_paths(tmp_path / "storage", config_path=tmp_path / "cfg" / "config.yaml")
    bound_config = _bind_runtime_paths(config, runtime_paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )

    with patch("mindroom.workspaces._copy_workspace_template", wraps=_copy_workspace_template) as copy_template:
        first_workspace = resolve_agent_runtime(
            "general",
            bound_config,
            runtime_paths,
            execution_identity=identity,
            create=True,
        ).workspace
        assert first_workspace is not None
        copied_script = first_workspace.root / "bootstrap.sh"
        assert copied_script.exists()
        assert stat.S_IMODE(copied_script.stat().st_mode) == stat.S_IMODE(script_path.stat().st_mode)
        assert copied_script.stat().st_mtime_ns == template_mtime_ns
        if xattrs_supported:
            assert os.getxattr(copied_script, "user.mindroom-test") == b"template"
        copied_script.write_text("#!/bin/sh\necho edited\n", encoding="utf-8")
        later_file = template_dir / "LATER.md"
        later_file.write_text("later\n", encoding="utf-8")
        second_workspace = resolve_agent_runtime(
            "general",
            bound_config,
            runtime_paths,
            execution_identity=identity,
            create=True,
        ).workspace

    assert second_workspace is not None
    assert first_workspace.root == second_workspace.root
    assert copy_template.call_count == 2
    assert copied_script.read_text(encoding="utf-8") == "#!/bin/sh\necho edited\n"
    assert (first_workspace.root / "LATER.md").read_text(encoding="utf-8") == "later\n"


def test_private_workspace_template_reconciles_missing_files_in_owned_partially_populated_root(
    tmp_path: Path,
) -> None:
    """Owned workspaces should fill missing template files without replacing customized content."""
    template_dir = tmp_path / "template"
    template_dir.mkdir(parents=True, exist_ok=True)
    (template_dir / "SOUL.md").write_text("soul\n", encoding="utf-8")
    (template_dir / "USER.md").write_text("user\n", encoding="utf-8")

    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir=str(template_dir),
    )
    runtime_paths = _runtime_paths(tmp_path / "storage", config_path=tmp_path / "cfg" / "config.yaml")
    bound_config = _bind_runtime_paths(config, runtime_paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )
    first_workspace = resolve_agent_runtime(
        "general",
        bound_config,
        runtime_paths,
        execution_identity=identity,
        create=True,
    ).workspace

    assert first_workspace is not None
    workspace_root = first_workspace.root
    existing_file = workspace_root / "existing.txt"
    existing_file.write_text("keep\n", encoding="utf-8")
    (workspace_root / "SOUL.md").write_text("custom soul\n", encoding="utf-8")
    (workspace_root / "USER.md").unlink()

    workspace = resolve_agent_runtime(
        "general",
        bound_config,
        runtime_paths,
        execution_identity=identity,
        create=True,
    ).workspace

    assert workspace is not None
    assert workspace.root == first_workspace.root
    assert existing_file.read_text(encoding="utf-8") == "keep\n"
    assert (workspace.root / "SOUL.md").read_text(encoding="utf-8") == "custom soul\n"
    assert (workspace.root / "USER.md").read_text(encoding="utf-8") == "user\n"


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_does_not_pass_browser_specific_runtime_overrides(
    mock_get_tool_by_name: MagicMock,
    tmp_path: Path,
) -> None:
    """Agent construction should not special-case browser artifact paths anymore."""
    mock_get_tool_by_name.return_value = MagicMock()

    config = _test_config()
    config.agents["general"].tools = ["browser", "visualization"]
    config.agents["general"].include_default_tools = False

    _create_agent_for_test("general", config=_bind_runtime_paths(config, _runtime_paths(tmp_path)))

    runtime_overrides_by_tool = {
        call.args[0]: call.kwargs.get("runtime_overrides") for call in mock_get_tool_by_name.call_args_list
    }
    assert runtime_overrides_by_tool["browser"] is None
    assert runtime_overrides_by_tool["visualization"] is None


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_passes_authored_shell_runtime_overrides(
    mock_get_tool_by_name: MagicMock,
) -> None:
    """Authored per-agent shell list settings should reach the constructor as validated settings."""
    mock_get_tool_by_name.return_value = MagicMock()

    config = _test_config()
    config.agents["general"].tools = [
        {
            "shell": {
                "extra_env_passthrough": ["GITEA_TOKEN", "WHISPER_URL"],
                "shell_path_prepend": ["/run/wrappers/bin"],
            },
        },
    ]
    config.agents["general"].include_default_tools = False

    _create_agent_for_test("general", config=config)

    settings_by_tool = {
        call.args[0]: call.kwargs.get("tool_config_overrides") for call in mock_get_tool_by_name.call_args_list
    }
    assert settings_by_tool["shell"] == {
        "extra_env_passthrough": "GITEA_TOKEN, WHISPER_URL",
        "shell_path_prepend": "/run/wrappers/bin",
    }


def _run_directory_with_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make a process working directory that holds a runtime secret, as the backend's run directory does."""
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    (run_directory / ".env").write_text("OPENAI_API_KEY=run-directory-secret\n", encoding="utf-8")
    monkeypatch.chdir(run_directory)
    return run_directory


def _agent_offered(tool_name: str, runtime_paths: RuntimePaths, *, file_memory: bool = False) -> AgentBuild:
    """Build the ``general`` agent offered only the tool ``tool_name``."""
    config = _test_config()
    config.agents["general"].tools = [tool_name]
    config.agents["general"].include_default_tools = False
    if file_memory:
        config.agents["general"].memory_backend = "file"
    return _create_agent_for_test("general", config=_bind_runtime_paths(config, runtime_paths))


def _tool_entrypoints(build: AgentBuild) -> dict[str, Callable[..., str]]:
    """Return what the build runs for each call, by function name."""
    return {name: function.entrypoint for name, function in build.spec.functions.items()}


@pytest.mark.parametrize("file_memory", [True, False])
def test_agent_workspace_file_tools_stay_inside_the_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_memory: bool,
) -> None:
    """Whatever its memory backend, an agent's file tools work in its workspace and refuse the run directory."""
    run_directory = _run_directory_with_secret(tmp_path, monkeypatch)
    runtime_paths = _runtime_paths(tmp_path / "storage")
    workspace = agent_workspace_root_path(runtime_paths.storage_root, "general")
    workspace.mkdir(parents=True)
    (workspace / "notes.md").write_text("workspace notes\n", encoding="utf-8")

    agent = _agent_offered("file", runtime_paths, file_memory=file_memory)
    file_tools = _tool_entrypoints(agent)
    coding = _tool_entrypoints(_agent_offered("coding", runtime_paths, file_memory=file_memory))
    assert file_tools["read_file"]("notes.md") == "1| workspace notes"
    assert "workspace notes" in coding["read_file"]("notes.md")
    assert coding["write_file"]("draft.md", "draft\n").startswith("Wrote")
    assert (workspace / "draft.md").read_text(encoding="utf-8") == "draft\n"
    assert file_tools["read_file"](str(run_directory / ".env")).startswith("Error")
    assert "run-directory-secret" not in coding["read_file"](str(run_directory / ".env"))
    assert "- File access for path tools: `workspace` (agent workspace and attachments only)." in _role(agent)


def test_config_rejects_removed_memory_file_path_field() -> None:
    """Legacy memory_file_path should fail fast with a directed migration error."""
    with pytest.raises(ValidationError, match="memory_file_path"):
        Config(
            agents={
                "general": {
                    "display_name": "General",
                    "memory_backend": "file",
                    "memory_file_path": "mind_data",
                },
            },
        )


def test_create_agent_rejects_absolute_context_files(tmp_path: Path) -> None:
    """Absolute context_files should fail fast instead of creating copied state."""
    config = _test_config()

    with pytest.raises(ValidationError, match="workspace-relative"):
        config.agents["general"].context_files = [str(tmp_path / "SOUL.md")]


def test_create_agent_rejects_env_var_context_files() -> None:
    """Env-var context_files should fail fast instead of becoming literal workspace segments."""
    config = _test_config()

    with pytest.raises(ValidationError, match="env-variable references"):
        config.agents["general"].context_files = ["${MINDROOM_STORAGE_PATH}/SOUL.md"]


def test_create_agent_rejects_bare_env_var_context_files() -> None:
    """Agent-owned paths should reject bare `$NAME/...` forms too."""
    config = _test_config()

    with pytest.raises(ValidationError, match="env-variable references"):
        config.agents["general"].context_files = ["$MINDROOM_STORAGE_PATH/SOUL.md"]


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_applies_agent_workspace_override_for_worker_routed_scoped_tools(
    mock_get_tool_by_name: MagicMock,
    tmp_path: Path,
) -> None:
    """Worker-routed scoped tools should receive the same workspace override as local tools."""
    mock_get_tool_by_name.return_value = MagicMock()

    workspace = agent_workspace_root_path(tmp_path, "general")
    config = _test_config()
    config.agents["general"].memory_backend = "file"
    config.agents["general"].tools = ["coding", "shell"]
    config.agents["general"].include_default_tools = False
    config.agents["general"].worker_scope = "user"
    config.agents["general"].worker_tools = ["coding"]

    _create_agent_for_test("general", config=_bind_runtime_paths(config, _runtime_paths(tmp_path)))

    overrides_by_tool = {
        call.args[0]: call.kwargs.get("tool_init_overrides") for call in mock_get_tool_by_name.call_args_list
    }
    assert overrides_by_tool["filesystem"] == {"base_dir": str(workspace)}
    assert overrides_by_tool["shell"] == {"base_dir": str(workspace)}


def test_openclaw_compat_implies_matrix_message_tool() -> None:
    """openclaw_compat should stay in the runtime toolkit list and imply matrix_message."""
    config = _test_config()
    config.agents["summary"].tools = ["openclaw_compat"]
    config.agents["summary"].include_default_tools = False

    effective_tools = config.resolve_agent("summary").tools.tool_names
    assert "openclaw_compat" in effective_tools
    assert "matrix_message" in effective_tools

    runtime_toolkits = [
        entry.name for entry in resolve_agent_tools(config, "summary", builtin_tool_registry()).candidates()
    ]
    assert "openclaw_compat" in runtime_toolkits
    assert "matrix_message" in runtime_toolkits


def test_openclaw_compat_implied_matrix_message_does_not_duplicate() -> None:
    """Implied matrix_message should not duplicate explicit configuration."""
    config = _test_config()
    config.agents["summary"].tools = ["openclaw_compat", "matrix_message"]
    config.agents["summary"].include_default_tools = False

    effective_tools = config.resolve_agent("summary").tools.tool_names
    assert effective_tools.count("matrix_message") == 1


def test_matrix_message_implies_attachments_and_matrix_room_tools() -> None:
    """matrix_message should automatically include its implied companion tools."""
    config = _test_config()
    config.agents["summary"].tools = ["matrix_message"]
    config.agents["summary"].include_default_tools = False

    effective_tools = config.resolve_agent("summary").tools.tool_names
    assert effective_tools == ("matrix_message", "attachments", "matrix_room")


def test_matrix_message_implied_attachments_does_not_duplicate() -> None:
    """Explicit attachments should not duplicate implied attachments."""
    config = _test_config()
    config.agents["summary"].tools = ["matrix_message", "attachments"]
    config.agents["summary"].include_default_tools = False

    effective_tools = config.resolve_agent("summary").tools.tool_names
    assert effective_tools.count("attachments") == 1


def test_get_agent_unknown() -> None:
    """Tests that an unknown agent raises a ValueError."""
    config = _test_config()
    # The turn model names an explicit model, so the build itself is what rejects the unknown agent.
    model = turn_model(config, runtime_paths_for(config), "unknown", "default")
    with pytest.raises(ValueError, match="Unknown agent: unknown"):
        _create_agent_for_test("unknown", config=config, model=model)


def test_agent_session_storage_uses_the_agent_state_root(tmp_path: Path) -> None:
    """Session databases should live under the canonical agent state root."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)

    store = create_session_storage("general", config, runtime_paths, execution_identity=None)

    assert store.path == agent_state_root_path(tmp_path, "general") / "sessions" / "general.db"


def test_agent_session_storage_routes_only_sessions_to_explicit_session_storage(
    tmp_path: Path,
) -> None:
    """Dedicated session storage holds the agent's session database instead of its state root."""
    storage_root = tmp_path / "storage"
    session_storage_root = tmp_path / "session-state"
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=storage_root,
        process_env={"MINDROOM_SESSION_STORAGE_PATH": str(session_storage_root)},
    )
    config = _bind_runtime_paths(_test_config(), runtime_paths)

    store = create_session_storage("general", config, runtime_paths, execution_identity=None)

    assert store.path == session_storage_root / "agents" / "general" / "sessions" / "general.db"


def test_agent_session_storage_ignores_a_user_worker_scope(tmp_path: Path) -> None:
    """Worker scope should not change the canonical session path."""
    config = _test_config()
    config.agents["general"].worker_scope = "user"
    execution_identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )
    worker_key = resolve_worker_key("user", execution_identity, agent_name="general")
    assert worker_key is not None
    runtime_paths = _runtime_paths(tmp_path)

    store = create_session_storage(
        "general",
        _bind_runtime_paths(config, runtime_paths),
        runtime_paths,
        execution_identity=execution_identity,
    )

    assert store.path == agent_state_root_path(tmp_path, "general") / "sessions" / "general.db"


def test_agent_session_storage_ignores_a_shared_worker_scope_without_execution_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared scope should still use canonical agent state before a live request context exists."""
    config = _test_config()
    config.agents["general"].worker_scope = "shared"
    monkeypatch.setenv("CUSTOMER_ID", "tenant-123")
    runtime_paths = _runtime_paths(tmp_path)

    store = create_session_storage(
        "general",
        _bind_runtime_paths(config, runtime_paths),
        runtime_paths,
        execution_identity=None,
    )

    shared_identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id=None,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
        tenant_id="tenant-123",
        account_id=None,
    )
    worker_key = resolve_worker_key("shared", shared_identity, agent_name="general")
    assert worker_key is not None

    assert store.path == agent_state_root_path(tmp_path, "general") / "sessions" / "general.db"


def test_create_agent_loads_shared_worker_scoped_tool_credentials_with_explicit_shared_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared worker credentials should be available when ingress passes explicit shared identity."""
    monkeypatch.setenv("CUSTOMER_ID", "tenant-123")
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"CUSTOMER_ID": "tenant-123"},
    )
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    config.defaults.tools = []
    config.agents["general"].tools = ["credentialed_toolkit"]
    config.agents["general"].worker_scope = "shared"
    register_test_tool(
        monkeypatch,
        ToolMetadata(
            name="credentialed_toolkit",
            display_name="Credentialed Toolkit",
            description="Needs an API key",
            category=ToolCategory.DEVELOPMENT,
            file_access=ToolFileAccess.NONE,
        ),
    )

    credentials_manager = CredentialsManager(tmp_path / "credentials")
    shared_identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id=None,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
        tenant_id="tenant-123",
        account_id=None,
    )
    worker_key = resolve_worker_key("shared", shared_identity, agent_name="general")
    assert worker_key is not None
    credentials_manager.for_worker(worker_key).save_credentials(
        "credentialed_toolkit",
        {"api_key": "worker-key", "_source": "ui"},
    )

    def _get_tool_by_name(
        tool_name: str,
        _runtime_paths: object = None,
        *,
        credentials_manager: object | None = None,
        tool_config_overrides: dict[str, object] | None = None,
        tool_init_overrides: dict[str, object] | None = None,
        runtime_overrides: dict[str, object] | None = None,
        runs_in_worker: bool | None = None,
        workspace_in_worker: bool = False,
        allowed_shared_services: frozenset[str] | None = None,
        tool_output_workspace_root: object | None = None,
        agent_state_root: object | None = None,
        tool_output_auto_save_threshold_bytes: int = 50 * 1024,
        worker_target: object | None = None,
        runtime_config: object | None = None,
        tools: object | None = None,
    ) -> Toolkit:
        del (
            _runtime_paths,
            tool_config_overrides,
            tool_init_overrides,
            runtime_overrides,
            runs_in_worker,
            workspace_in_worker,
            allowed_shared_services,
            tool_output_workspace_root,
            agent_state_root,
            tool_output_auto_save_threshold_bytes,
            runtime_config,
            tools,
        )
        credentials = load_scoped_credentials(
            tool_name,
            credentials_manager=cast("CredentialsManager", credentials_manager),
            worker_target=worker_target,
        )
        if not isinstance(credentials, dict) or "api_key" not in credentials:
            msg = "API key required"
            raise ValueError(msg)
        return _toolkit_named(tool_name)

    monkeypatch.setattr("mindroom.tool_system.toolkit_builder.get_tool_by_name", _get_tool_by_name)

    agent = _create_agent_for_test("general", config=config, execution_identity=shared_identity)

    assert [tool.name for tool in agent.spec.toolkits] == ["credentialed_toolkit", "read_tool_output"]


def test_resolve_worker_key_rejects_unknown_scope() -> None:
    """Unknown worker scopes should fail loudly instead of silently falling back."""
    execution_identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )

    with pytest.raises(ValueError, match="Unknown worker scope"):
        resolve_worker_key(cast("WorkerScope", "bogus"), execution_identity)


@pytest.mark.parametrize(
    ("worker_scope", "expected_keys"),
    [
        (
            "user",
            [
                "v1:default:user:~@alice:example.org",
                "v1:default:user:~@team%2Fmember:example.org",
                "v1:default:user:~@team%252Fmember:example.org",
                "v1:default:user:~@team%3Dmember:example.org",
                "v1:default:user:~@team_member:example.org",
                "v1:default:user:~@team%25member:example.org",
                "v1:default:user:~@%C3%A1l%C3%AE%C3%A7%C3%A9:example.org",
            ],
        ),
        (
            "user_agent",
            [
                "v1:default:user_agent:~@alice:example.org:general",
                "v1:default:user_agent:~@team%2Fmember:example.org:general",
                "v1:default:user_agent:~@team%252Fmember:example.org:general",
                "v1:default:user_agent:~@team%3Dmember:example.org:general",
                "v1:default:user_agent:~@team_member:example.org:general",
                "v1:default:user_agent:~@team%25member:example.org:general",
                "v1:default:user_agent:~@%C3%A1l%C3%AE%C3%A7%C3%A9:example.org:general",
            ],
        ),
    ],
)
def test_requester_scoped_worker_keys_preserve_exact_identity(
    worker_scope: WorkerScope,
    expected_keys: list[str],
    tmp_path: Path,
) -> None:
    """Requester punctuation and Unicode must not collapse into another principal's namespace."""
    requester_ids = [
        "@alice:example.org",
        "@team/member:example.org",
        "@team%2Fmember:example.org",
        "@team=member:example.org",
        "@team_member:example.org",
        "@team%member:example.org",
        "@álîçé:example.org",
    ]
    worker_keys = [
        resolve_worker_key(
            worker_scope,
            ToolExecutionIdentity(
                channel="matrix",
                agent_name="general",
                requester_id=requester_id,
                room_id="!room:example.org",
                thread_id=None,
                resolved_thread_id=None,
                session_id="session-1",
            ),
            agent_name="general",
        )
        for requester_id in requester_ids
    ]

    assert worker_keys == expected_keys
    assert None not in worker_keys
    storage_roots = [worker_root_path(tmp_path, worker_key) for worker_key in worker_keys if worker_key is not None]
    assert len(set(storage_roots)) == len(requester_ids)
    legacy_key = (
        "v1:default:user:@team_member:example.org"
        if worker_scope == "user"
        else "v1:default:user_agent:@team_member:example.org:general"
    )
    assert worker_keys[1] != legacy_key
    assert worker_keys[4] != legacy_key


def test_requester_scoped_worker_key_does_not_trim_identity() -> None:
    """Exact nonempty requester identities must not alias a whitespace-trimmed identity."""

    def worker_key(requester_id: str) -> str | None:
        return resolve_worker_key(
            "user",
            ToolExecutionIdentity(
                channel="matrix",
                agent_name="general",
                requester_id=requester_id,
                room_id=None,
                thread_id=None,
                resolved_thread_id=None,
                session_id=None,
            ),
        )

    assert worker_key(" @alice:example.org ") == "v1:default:user:~%20@alice:example.org%20"
    assert worker_key(" @alice:example.org ") != worker_key("@alice:example.org")


def test_resolve_agent_owned_path_resolves_workspace_relative_path(tmp_path: Path) -> None:
    """Agent-owned paths should resolve directly inside the canonical workspace."""
    resolved = resolve_agent_owned_path(
        "SOUL.md",
        agent_name="general",
        base_storage_path=tmp_path,
    )

    assert resolved.is_relative_to(agent_state_root_path(tmp_path, "general"))
    assert resolved == agent_workspace_root_path(tmp_path, "general") / "SOUL.md"


def test_agent_owned_validation_matches_runtime_resolution(tmp_path: Path) -> None:
    """Validation and runtime resolution should share the same normalization contract."""
    config = _test_config()
    config.agents["general"].context_files = ["./SOUL.md"]

    validated_context = config.agents["general"].context_files[0]

    assert validated_context == "SOUL.md"
    assert (
        resolve_agent_owned_path(
            validated_context,
            agent_name="general",
            base_storage_path=tmp_path,
        )
        == agent_workspace_root_path(tmp_path, "general") / "SOUL.md"
    )


def test_resolve_worker_key_encodes_tenant_parts_that_would_break_round_tripping(tmp_path: Path) -> None:
    """Worker keys should stay parseable even when tenant/account identifiers contain ':'."""
    execution_identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
        tenant_id="tenant:west",
    )

    worker_key = resolve_worker_key("shared", execution_identity, agent_name="general")

    assert worker_key == "v1:tenant_west:shared:general"
    assert visible_workspace_roots(tmp_path, worker_key, {}, private_agent_names=frozenset()) == (
        agent_workspace_root_path(tmp_path, "general"),
    )


def test_worker_visibility_policy_requires_explicit_private_names_only_for_user_agent_scope() -> None:
    """Only user-agent scoped workers need caller-provided private-agent visibility."""
    assert requires_explicit_private_agent_visibility("v1:tenant:user_agent:@alice:example.org:mind")
    assert not requires_explicit_private_agent_visibility("v1:tenant:user:@alice:example.org")
    assert not requires_explicit_private_agent_visibility("v1:tenant:shared:mind")
    assert not requires_explicit_private_agent_visibility("v1:tenant:unscoped:mind")
    assert not requires_explicit_private_agent_visibility("legacy-worker-key")


def test_shared_storage_root_does_not_peel_false_positive_agents_parent(tmp_path: Path) -> None:
    """A storage root nested under a directory named `agents` should remain unchanged."""
    storage_root = tmp_path / "agents" / "mindroom_data"

    assert shared_storage_root(storage_root) == storage_root.resolve()


def test_resolve_agent_state_storage_path_accepts_pre_resolved_agent_root(tmp_path: Path) -> None:
    """Already-resolved canonical agent roots should not gain an extra `agents/<name>` layer."""
    agent_root = agent_state_root_path(tmp_path, "general")

    assert resolve_agent_state_storage_path(agent_name="general", base_storage_path=agent_root) == agent_root


def test_resolve_agent_owned_path_rejects_absolute_paths(tmp_path: Path) -> None:
    """Agent-owned paths must not point outside the canonical workspace."""
    with pytest.raises(ValueError, match="workspace-relative"):
        resolve_agent_owned_path(
            str(tmp_path / "external" / "SOUL.md"),
            agent_name="general",
            base_storage_path=tmp_path,
        )


def test_resolve_agent_owned_path_rejects_path_traversal(tmp_path: Path) -> None:
    """Agent-owned paths must stay inside the canonical agent workspace."""
    with pytest.raises(ValueError, match="stay within the agent workspace"):
        resolve_agent_owned_path(
            "../escape.md",
            agent_name="general",
            base_storage_path=tmp_path,
        )


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_reads_canonical_context_files_and_reloads_from_agent_root(
    mock_get_tool_by_name: MagicMock,
    tmp_path: Path,
) -> None:
    """Context files should be read live from the canonical agent root across scopes."""
    mock_get_tool_by_name.return_value = MagicMock()

    config = _test_config()
    config.agents["general"].memory_backend = "file"
    config.agents["general"].context_files = ["SOUL.md"]
    config.agents["general"].tools = ["coding"]
    config.agents["general"].include_default_tools = False
    config.agents["general"].worker_scope = "user"
    config.agents["general"].worker_tools = ["coding"]

    canonical_workspace = agent_workspace_root_path(tmp_path, "general")
    canonical_workspace.mkdir(parents=True, exist_ok=True)
    canonical_soul = canonical_workspace / "SOUL.md"
    canonical_soul.write_text("Canonical soul context.", encoding="utf-8")

    execution_identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )

    with detached_tool_scope(execution_identity):
        agent = _create_agent_for_test("general", config=_bind_runtime_paths(config, _runtime_paths(tmp_path)))

    assert "Canonical soul context." in _role(agent)
    assert mock_get_tool_by_name.call_args is not None
    assert mock_get_tool_by_name.call_args.kwargs["tool_init_overrides"] == {"base_dir": str(canonical_workspace)}

    canonical_soul.write_text("Updated canonical soul context.", encoding="utf-8")

    with detached_tool_scope(execution_identity):
        updated_agent = _create_agent_for_test("general", config=_bind_runtime_paths(config, _runtime_paths(tmp_path)))

    assert "Updated canonical soul context." in _role(updated_agent)

    canonical_soul.unlink()

    with detached_tool_scope(execution_identity):
        deleted_agent = _create_agent_for_test("general", config=_bind_runtime_paths(config, _runtime_paths(tmp_path)))

    assert not canonical_soul.exists()
    assert "Canonical soul context." not in _role(deleted_agent)
    assert "Updated canonical soul context." not in _role(deleted_agent)


@pytest.mark.parametrize("planted", ["other_instance_link", "primary_file_link", "fifo"])
def test_load_context_files_refuses_planted_workspace_entries(tmp_path: Path, planted: str) -> None:
    """Links out of the workspace and FIFOs are skipped with a warning, never read or waited on."""
    storage_path = tmp_path / "storage"
    runtime_paths = _runtime_paths(storage_path)
    workspace = agent_workspace_root_path(storage_path, "general")
    workspace.mkdir(parents=True)
    victim_file = storage_path / "private_instances" / "victim-scope" / "general" / "mind_data" / "SOUL.md"
    victim_file.parent.mkdir(parents=True)
    victim_file.write_text("victim-only note", encoding="utf-8")
    primary_file = storage_path / "credentials" / "openai_credentials.json"
    primary_file.parent.mkdir(parents=True)
    primary_file.write_text('{"api_key": "primary-only"}', encoding="utf-8")
    (workspace / "USER.md").write_text("own user notes", encoding="utf-8")
    soul = workspace / "SOUL.md"
    if planted == "other_instance_link":
        soul.symlink_to(victim_file)
    elif planted == "primary_file_link":
        soul.symlink_to(primary_file)
    else:
        os.mkfifo(soul)

    with capture_logs() as logs:
        loaded = _load_context_files(
            ["SOUL.md", "USER.md"],
            runtime_paths,
            agent_name="general",
            storage_path=storage_path,
            workspace_root=agent_workspace_root_path(storage_path, "general"),
        )

    assert [chunk.body for chunk in loaded] == ["own user notes"]
    assert [entry["event"] for entry in logs if entry["log_level"] == "warning"] == ["context_file_refused"]


def test_load_context_files_reads_a_huge_workspace_file_up_to_its_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A context file above the read cap is truncated like any long file instead of being dropped."""
    storage_path = tmp_path / "storage"
    workspace = agent_workspace_root_path(storage_path, "general")
    workspace.mkdir(parents=True)
    (workspace / "SOUL.md").write_text("soul " * 64, encoding="utf-8")
    read_regular_file_within_root = path_confinement.read_regular_file_within_root
    monkeypatch.setattr(
        "mindroom.agents.read_regular_file_within_root",
        lambda *args, **kwargs: read_regular_file_within_root(*args, **{**kwargs, "max_bytes": 20}),
    )

    loaded = _load_context_files(
        ["SOUL.md"],
        _runtime_paths(storage_path),
        agent_name="general",
        storage_path=storage_path,
        workspace_root=agent_workspace_root_path(storage_path, "general"),
    )

    assert [chunk.body for chunk in loaded] == ["soul " * 4]


def test_context_files_in_a_workspace_reached_through_a_link_are_refused(tmp_path: Path) -> None:
    """A workspace an older worker replaced with a link is refused, as the mount planner refuses to mount it."""
    storage_path = tmp_path / "storage"
    state_root = storage_path / "agents" / "general"
    (state_root / "elsewhere").mkdir(parents=True)
    (state_root / "elsewhere" / "SOUL.md").write_text("planted soul", encoding="utf-8")
    (state_root / "workspace").symlink_to(state_root / "elsewhere", target_is_directory=True)

    with capture_logs() as logs:
        loaded = _load_context_files(
            ["SOUL.md"],
            _runtime_paths(storage_path),
            agent_name="general",
            storage_path=storage_path,
            workspace_root=agent_workspace_root_path(storage_path, "general"),
        )

    assert loaded == []
    assert [entry["event"] for entry in logs if entry["log_level"] == "warning"] == ["context_file_refused"]


def test_load_context_files_truncates_a_workspace_file_above_one_mebibyte(tmp_path: Path) -> None:
    """A context file above the 1 MiB read cap is truncated with a warning instead of read whole."""
    storage_path = tmp_path / "storage"
    workspace = agent_workspace_root_path(storage_path, "general")
    workspace.mkdir(parents=True)
    (workspace / "SOUL.md").write_text("x" * ((1 << 20) + 10), encoding="utf-8")

    with capture_logs() as logs:
        [chunk] = _load_context_files(
            ["SOUL.md"],
            _runtime_paths(storage_path),
            agent_name="general",
            storage_path=storage_path,
            workspace_root=agent_workspace_root_path(storage_path, "general"),
        )

    assert len(chunk.body) == 1 << 20
    assert [entry["event"] for entry in logs if entry["log_level"] == "warning"] == ["context_file_truncated"]


def test_load_context_files_refuses_a_workspace_file_swapped_after_resolution(tmp_path: Path) -> None:
    """A private context file resolved at runtime resolution and then replaced by a link is not followed."""
    storage_path = tmp_path / "storage"
    runtime_paths = _runtime_paths(storage_path)
    workspace = storage_path / "private_instances" / "attacker-scope" / "general" / "mind_data"
    workspace.mkdir(parents=True)
    context_file = workspace / "SOUL.md"
    context_file.write_text("attacker soul", encoding="utf-8")
    victim_file = storage_path / "private_instances" / "victim-scope" / "general" / "mind_data" / "SOUL.md"
    victim_file.parent.mkdir(parents=True)
    victim_file.write_text("victim-only note", encoding="utf-8")
    context_file.unlink()
    context_file.symlink_to(victim_file)

    loaded = _load_context_files([context_file], runtime_paths, workspace_root=workspace)

    assert loaded == []


def test_load_context_files_keeps_internal_workspace_links(tmp_path: Path) -> None:
    """Links that stay inside the workspace still load under their canonical path."""
    storage_path = tmp_path / "storage"
    workspace = agent_workspace_root_path(storage_path, "general")
    (workspace / "docs").mkdir(parents=True)
    (workspace / "docs" / "soul.md").write_text("Linked soul.\n", encoding="utf-8")
    (workspace / "SOUL.md").symlink_to("docs/soul.md")

    loaded = _load_context_files(
        ["SOUL.md"],
        _runtime_paths(storage_path),
        agent_name="general",
        storage_path=storage_path,
        workspace_root=agent_workspace_root_path(storage_path, "general"),
    )

    assert [(chunk.title, chunk.body) for chunk in loaded] == [
        (str(workspace.resolve() / "docs" / "soul.md"), "Linked soul.\n"),
    ]


def test_load_context_files_prefers_projected_assets_over_workspace_shadows(
    tmp_path: Path,
) -> None:
    """Projected worker assets should stay authoritative even if writable workspace state shadows the same path."""
    storage_path = tmp_path / "storage"
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text("models: {}\nagents: {}\n", encoding="utf-8")
    runtime_paths = _runtime_paths(storage_path, config_path=config_path)
    workspace_context = agent_workspace_root_path(storage_path, "general") / ".mindroom-worker-assets" / "note.md"
    workspace_context.parent.mkdir(parents=True, exist_ok=True)
    workspace_context.write_text("workspace\n", encoding="utf-8")
    projected_context = config_dir / ".mindroom-worker-assets" / "note.md"
    projected_context.parent.mkdir(parents=True, exist_ok=True)
    projected_context.write_text("config\n", encoding="utf-8")

    loaded = _load_context_files(
        [".mindroom-worker-assets/note.md"],
        runtime_paths,
        agent_name="general",
        storage_path=storage_path,
        workspace_root=agent_workspace_root_path(storage_path, "general"),
    )

    assert len(loaded) == 1
    assert loaded[0].body == "config\n"


def test_create_agent_scaffolds_default_mind_workspace_under_runtime_storage_root(
    tmp_path: Path,
) -> None:
    """The default starter Mind profile should materialize its workspace under the active runtime root."""
    runtime_storage = tmp_path / "runtime-storage"
    config = Config(
        agents={
            "mind": AgentConfig(
                display_name="Mind",
                role="Personal assistant",
                model="default",
                rooms=["personal"],
                tools=[],
                include_default_tools=False,
                memory_backend="file",
                context_files=[
                    "SOUL.md",
                    "AGENTS.md",
                    "USER.md",
                    "IDENTITY.md",
                    "TOOLS.md",
                    "HEARTBEAT.md",
                ],
            ),
        },
        models={"default": ModelConfig(provider="openai", id="gpt-6-astra")},
    )

    assert not agent_build_can_overlap_file_memory("mind", config, runtime_storage)
    agent = _create_agent_for_test("mind", config=_bind_runtime_paths(config, _runtime_paths(runtime_storage)))

    workspace = runtime_storage / "agents" / "mind" / "workspace"
    assert (workspace / "SOUL.md").exists()
    assert (workspace / "AGENTS.md").exists()
    assert (workspace / "USER.md").exists()
    assert (workspace / "IDENTITY.md").exists()
    assert (workspace / "TOOLS.md").exists()
    assert (workspace / "HEARTBEAT.md").exists()
    assert (workspace / "MEMORY.md").exists()
    assert "## Personality Context" in _role(agent)
    assert agent_build_can_overlap_file_memory("mind", config, runtime_storage)


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_uses_unscoped_kubernetes_worker_workspace_for_dedicated_tools(
    mock_get_tool_by_name: MagicMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kubernetes-backed unscoped agents should still use the canonical agent workspace."""
    mock_get_tool_by_name.return_value = MagicMock()

    config = _test_config()
    config.agents["general"].memory_backend = "file"
    config.agents["general"].tools = ["coding"]
    config.agents["general"].include_default_tools = False

    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MINDROOM_WORKER_BACKEND", "kubernetes")
    monkeypatch.setenv("CUSTOMER_ID", "tenant-123")
    runtime_paths = _runtime_paths(tmp_path, config_path=config_dir / "config.yaml")
    config = _bind_runtime_paths(config, runtime_paths)

    _create_agent_for_test("general", config=config)

    agent_root = agent_state_root_path(tmp_path, "general")
    canonical_workspace = agent_workspace_root_path(tmp_path, "general")
    store = create_session_storage("general", config, runtime_paths, execution_identity=None)
    assert store.path == agent_root / "sessions" / "general.db"
    assert mock_get_tool_by_name.call_args is not None
    assert mock_get_tool_by_name.call_args.kwargs["tool_init_overrides"] == {"base_dir": str(canonical_workspace)}


@patch("mindroom.tool_system.toolkit_builder.get_tool_by_name")
def test_create_agent_uses_mounted_dedicated_worker_root_for_unscoped_agent_state(
    mock_get_tool_by_name: MagicMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dedicated worker runtime roots should not change the canonical agent-owned paths."""
    mock_get_tool_by_name.return_value = MagicMock()

    config = _test_config()
    config.agents["general"].memory_backend = "file"
    config.agents["general"].tools = ["coding"]
    config.agents["general"].include_default_tools = False

    shared_root = tmp_path / "shared-storage"
    worker_key = resolve_unscoped_worker_key(agent_name="general")
    dedicated_root = worker_root_path(shared_root, worker_key)
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.delenv("MINDROOM_WORKER_BACKEND", raising=False)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(dedicated_root))
    runtime_paths = _runtime_paths(shared_root, config_path=config_dir / "config.yaml")
    config = _bind_runtime_paths(config, runtime_paths)

    _create_agent_for_test("general", config=config)

    agent_root = agent_state_root_path(shared_root, "general")
    canonical_workspace = agent_workspace_root_path(shared_root, "general")
    store = create_session_storage("general", config, runtime_paths, execution_identity=None)
    assert store.path == agent_root / "sessions" / "general.db"
    assert mock_get_tool_by_name.call_args is not None
    assert mock_get_tool_by_name.call_args.kwargs["tool_init_overrides"] == {"base_dir": str(canonical_workspace)}


def test_agent_context_files_are_loaded_into_role(tmp_path: Path) -> None:
    """Context files should load directly from the canonical workspace."""
    config = _test_config()
    workspace = agent_workspace_root_path(tmp_path, "general")
    soul_path = workspace / "SOUL.md"
    user_path = workspace / "USER.md"
    workspace.mkdir(parents=True, exist_ok=True)
    soul_path.write_text("Core personality directive.", encoding="utf-8")
    user_path.write_text("User preference: concise answers.", encoding="utf-8")

    config.agents["general"].context_files = ["SOUL.md", "USER.md"]

    agent = _create_agent_for_test("general", config=_bind_runtime_paths(config, _runtime_paths(tmp_path)))

    assert "## Personality Context" in _role(agent)
    assert f"### {soul_path}" in _role(agent)
    assert "Core personality directive." in _role(agent)
    assert f"### {user_path}" in _role(agent)
    assert "User preference: concise answers." in _role(agent)
    soul_path.write_text("Canonical soul directive.", encoding="utf-8")

    updated_agent = _create_agent_for_test("general", config=_bind_runtime_paths(config, _runtime_paths(tmp_path)))

    assert "Canonical soul directive." in _role(updated_agent)


def _context_files_role(tmp_path: Path, files: dict[str, str], max_chars: int) -> str:
    """Render the role of an agent that preloads ``files``, each cut to ``max_chars`` characters."""
    config = _test_config()
    workspace = agent_workspace_root_path(tmp_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (workspace / name).write_text(text, encoding="utf-8")
    config.agents["general"].context_files = list(files)
    bound = _bind_runtime_paths(config, _runtime_paths(tmp_path))
    bound.defaults.max_preload_file_chars = max_chars
    return _role(_create_agent_for_test("general", config=bound))


def _cut_marker(path: Path, max_chars: int) -> str:
    return render_prompt_template(
        prompts.PRELOAD_FILE_CUT_MARKER_TEMPLATE,
        path=path,
        max_chars=max_chars,
    )


_LONG_FILE = "".join(f"line {index:02} of the file\n" for index in range(10))


def test_preload_keeps_the_first_whole_lines_of_a_file_over_its_limit(tmp_path: Path) -> None:
    """Each line counts with its newline: 3 lines of 21 characters fill 63, so the 4th is left out, marked."""
    with capture_logs() as logs:
        role = _context_files_role(tmp_path, {"SOUL.md": _LONG_FILE}, 70)
    soul = agent_workspace_root_path(tmp_path, "general") / "SOUL.md"

    [cut_log] = [entry for entry in logs if entry["event"] == "context_file_preload_cut"]
    assert (cut_log["agent"], cut_log["path"]) == ("general", str(soul))
    kept = "line 00 of the file\nline 01 of the file\nline 02 of the file"
    assert f"### {soul}\n{kept}\n{_cut_marker(soul, 70)}" in role
    assert "line 03" not in role


def test_preload_cuts_a_first_line_longer_than_the_limit_at_the_limit(tmp_path: Path) -> None:
    """A file whose first line alone is over the limit keeps that line's first characters."""
    role = _context_files_role(tmp_path, {"SOUL.md": "x" * 50 + "\nsecond line\n"}, 20)
    soul = agent_workspace_root_path(tmp_path, "general") / "SOUL.md"

    assert f"### {soul}\n{'x' * 20}\n{_cut_marker(soul, 20)}" in role
    assert "x" * 21 not in role


def test_preload_cuts_each_file_on_its_own(tmp_path: Path) -> None:
    """A growing file never shortens or drops another one; both stay in the prompt."""
    small = {"SOUL.md": "Soul directive.\n", "USER.md": "User fact.\n"}
    grown = {"SOUL.md": "Soul directive.\n", "USER.md": "User fact.\n" + _LONG_FILE * 5}

    role = _context_files_role(tmp_path, small, 70)
    grown_role = _context_files_role(tmp_path, grown, 70)
    soul = agent_workspace_root_path(tmp_path, "general") / "SOUL.md"
    user = agent_workspace_root_path(tmp_path, "general") / "USER.md"

    assert f"### {soul}\nSoul directive." in role
    assert f"### {soul}\nSoul directive.\n\n### {user}\nUser fact." in grown_role
    assert _cut_marker(user, 70) in grown_role
    assert _cut_marker(soul, 70) not in grown_role
    first_grown = {"SOUL.md": "Soul directive.\n" + _LONG_FILE * 5, "USER.md": "User fact.\n"}
    assert f"### {user}\nUser fact." in _context_files_role(tmp_path, first_grown, 70)


def test_preload_is_unchanged_by_lines_added_past_a_cut(tmp_path: Path) -> None:
    """The marker holds no count that grows with the file, so appended lines leave the prompt byte-identical."""
    role = _context_files_role(tmp_path, {"SOUL.md": _LONG_FILE}, 70)

    assert _context_files_role(tmp_path, {"SOUL.md": _LONG_FILE + "appended line\n" * 100}, 70) == role
    edited = _context_files_role(tmp_path, {"SOUL.md": _LONG_FILE.replace("line 01", "line 1")}, 70)
    assert edited != role
    assert "line 1 of the file" in edited


def test_preload_leaves_a_file_within_its_limit_unmarked(tmp_path: Path) -> None:
    """A file that fits its limit exactly is inlined whole, with no marker."""
    role = _context_files_role(tmp_path, {"SOUL.md": _LONG_FILE}, len(_LONG_FILE))

    assert "line 09 of the file" in role
    assert "prompt limit" not in role


async def _memory_preamble(tmp_path: Path, text: str, max_chars: int) -> str:
    """Return the MEMORY.md preamble of an agent whose MEMORY.md is ``text``, cut to ``max_chars`` characters."""
    config = _test_config()
    config.agents["general"].memory_backend = "file"
    workspace = agent_workspace_root_path(tmp_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "MEMORY.md").write_bytes(text.encode())
    bound = _bind_runtime_paths(config, _runtime_paths(tmp_path))
    bound.defaults.max_preload_file_chars = max_chars
    parts = await build_memory_prompt_parts("x", "general", bound, runtime_paths_for(bound))
    return parts.session_preamble


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "max_chars", "kept"),
    [
        (_LONG_FILE, 70, "line 00 of the file\nline 01 of the file\nline 02 of the file"),
        ("aa\r\nbb\r\ncc\r\n", 6, "aa"),
        ("  a\nz", 3, "a"),
    ],
    ids=["lines", "crlf", "leading-space"],
)
async def test_memory_entrypoint_and_a_context_file_get_the_same_cut(
    tmp_path: Path,
    text: str,
    max_chars: int,
    kept: str,
) -> None:
    """One rule cuts every preloaded file: MEMORY.md keeps exactly what a context file of the same text keeps."""
    role = _context_files_role(tmp_path, {"SOUL.md": text}, max_chars)
    preamble = await _memory_preamble(tmp_path, text, max_chars)

    workspace = agent_workspace_root_path(tmp_path, "general")
    assert f"\n{kept}\n{_cut_marker(workspace / 'SOUL.md', max_chars)}" in role
    assert preamble.endswith(f"\n{kept}\n{_cut_marker(workspace / 'MEMORY.md', max_chars)}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "max_chars", "appended"),
    [("aa\nbb\n", 5, "cc\n"), ("x" * ((1 << 20) + 10), 100, "y")],
    ids=["lines", "past-the-read-cap"],
)
async def test_both_preloads_are_unchanged_by_text_added_past_the_cut(
    tmp_path: Path,
    text: str,
    max_chars: int,
    appended: str,
) -> None:
    """Text added past the cut leaves both renders as they were, even for a one-line file past the 1 MiB read."""
    workspace = agent_workspace_root_path(tmp_path, "general")
    role = _context_files_role(tmp_path, {"SOUL.md": text}, max_chars)
    preamble = await _memory_preamble(tmp_path, text, max_chars)

    assert _cut_marker(workspace / "SOUL.md", max_chars) in role
    assert preamble.endswith(_cut_marker(workspace / "MEMORY.md", max_chars))
    assert text[:3] in preamble
    assert _context_files_role(tmp_path, {"SOUL.md": text + appended}, max_chars) == role
    assert await _memory_preamble(tmp_path, text + appended, max_chars) == preamble


def test_agent_context_section_states_files_are_preloaded(
    tmp_path: Path,
) -> None:
    """The context section must tell the model these files are already inlined."""
    config = _test_config()
    workspace = agent_workspace_root_path(tmp_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "SOUL.md").write_text("Core personality directive.", encoding="utf-8")

    config.agents["general"].context_files = ["SOUL.md"]

    agent = _create_agent_for_test("general", config=_bind_runtime_paths(config, _runtime_paths(tmp_path)))

    assert "Preloaded every turn by path" in _role(agent)
    assert "do not re-read unless editing or marked truncated" in _role(agent)


def test_agent_missing_context_file_is_ignored(tmp_path: Path) -> None:
    """Missing context files should not prevent agent creation."""
    config = _test_config()
    config.agents["general"].context_files = ["does-not-exist.md"]

    agent = _create_agent_for_test("general", config=_bind_runtime_paths(config, _runtime_paths(tmp_path)))

    assert "## Personality Context" not in _role(agent)
    assert "does-not-exist.md" not in _role(agent)


def test_agent_relative_context_paths_resolve_from_workspace_not_cwd(tmp_path: Path) -> None:
    """Relative context paths should resolve from the canonical workspace, not CWD."""
    config = _test_config()
    workspace = agent_workspace_root_path(tmp_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    soul_path = workspace / "SOUL.md"
    soul_path.write_text("Relative soul context.", encoding="utf-8")

    config.agents["general"].context_files = ["SOUL.md"]

    original_cwd = Path.cwd()
    other_cwd = tmp_path / "other"
    other_cwd.mkdir(parents=True, exist_ok=True)
    os.chdir(other_cwd)
    try:
        agent = _create_agent_for_test("general", config=_bind_runtime_paths(config, _runtime_paths(tmp_path)))
    finally:
        os.chdir(original_cwd)

    assert "Relative soul context." in _role(agent)


def test_bind_runtime_paths_rejects_missing_private_template_dir(tmp_path: Path) -> None:
    """Runtime-bound config validation should reject missing private template directories."""
    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir="./missing-template",
    )

    with pytest.raises(ValueError, match=re.escape("invalid private.template_dir")):
        _bind_runtime_paths(config, _runtime_paths(tmp_path))


@pytest.mark.parametrize(
    "worker_env",
    [
        {"MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "v1:tenant-123:user:alice"},
        {},
    ],
    ids=["dedicated_worker", "static_runner"],
)
def test_bind_runtime_paths_allows_missing_private_template_dir_for_sandbox_runner(
    tmp_path: Path,
    worker_env: dict[str, str],
) -> None:
    """Sandbox runners should not validate control-plane private template paths the primary already checked."""
    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir="./missing-template",
    )
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MINDROOM_SANDBOX_RUNNER_MODE": "true", **worker_env},
    )

    bound = _bind_runtime_paths(config, runtime_paths)

    assert bound.get_agent("general").private is not None


def test_resolve_agent_runtime_skips_missing_private_template_copy_for_dedicated_sandbox_worker(
    tmp_path: Path,
) -> None:
    """Dedicated workers should not need control-plane-only private templates at tool execution time."""
    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(
        per="user_agent",
        root="mind_data",
        template_dir="./missing-template",
    )
    execution_identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
        tenant_id="tenant-123",
    )
    worker_key = resolve_worker_key("user_agent", execution_identity, agent_name="general")
    assert worker_key is not None
    shared_root = tmp_path / "shared-storage"
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=shared_root,
        process_env={
            "MINDROOM_SANDBOX_RUNNER_MODE": "true",
            "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": worker_key,
        },
    )
    bound = _bind_runtime_paths(config, runtime_paths)

    agent_runtime = resolve_agent_runtime(
        "general",
        bound,
        runtime_paths,
        execution_identity=execution_identity,
        create=True,
    )

    expected_workspace = (private_instance_scope_root_path(shared_root, worker_key) / "general") / "mind_data"
    assert agent_runtime.workspace is not None
    assert agent_runtime.workspace.root == expected_workspace
    assert expected_workspace.is_dir()


def test_bind_runtime_paths_rejects_private_template_dir_with_symlinked_content(tmp_path: Path) -> None:
    """Private templates must reject symlinked content instead of copying host files."""
    template_dir = tmp_path / "mind_template"
    template_dir.mkdir(parents=True, exist_ok=True)
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("secret\n", encoding="utf-8")
    (template_dir / "linked.txt").symlink_to(secret_file)

    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir="./mind_template",
    )

    with pytest.raises(ValueError, match=re.escape("invalid private.template_dir")):
        _bind_runtime_paths(config, _runtime_paths(tmp_path, config_path=tmp_path / "config.yaml"))


def test_bind_runtime_paths_rejects_private_template_dir_when_template_root_is_symlink(tmp_path: Path) -> None:
    """Private templates must reject symlinked template roots before dereferencing them."""
    real_template_dir = tmp_path / "real_template"
    real_template_dir.mkdir(parents=True, exist_ok=True)
    (real_template_dir / "README.md").write_text("template\n", encoding="utf-8")
    (tmp_path / "mind_template").symlink_to(real_template_dir, target_is_directory=True)

    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir="./mind_template",
    )

    with pytest.raises(ValueError, match=re.escape("invalid private.template_dir")):
        _bind_runtime_paths(config, _runtime_paths(tmp_path, config_path=tmp_path / "config.yaml"))


def test_copy_workspace_template_rejects_destination_symlink_escape(tmp_path: Path) -> None:
    """Template backfill must refuse to write through symlinked workspace subdirectories."""
    template_dir = tmp_path / "template"
    (template_dir / "notes").mkdir(parents=True, exist_ok=True)
    (template_dir / "notes" / "NEW.md").write_text("later\n", encoding="utf-8")

    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir(parents=True, exist_ok=True)
    outside_root = tmp_path / "outside"
    outside_root.mkdir(parents=True, exist_ok=True)
    (workspace_root / "notes").symlink_to(outside_root, target_is_directory=True)

    with pytest.raises(ValueError, match="workspace template destination must stay within the workspace root"):
        _copy_workspace_template(workspace_root, template_dir=template_dir)


def test_planted_link_in_the_default_mind_workspace_never_breaks_agent_builds(tmp_path: Path) -> None:
    """Worker code writes the workspace, so a planted template destination is logged and skipped, not fatal."""
    storage_path = tmp_path / "storage"
    workspace = agent_workspace_root_path(storage_path, "mind")
    workspace.mkdir(parents=True)
    outside = tmp_path / "outside.md"
    outside.write_text("outside\n", encoding="utf-8")
    (workspace / "SOUL.md").symlink_to(tmp_path / "missing.md")
    config = Config(
        agents={
            "mind": AgentConfig(
                display_name="Mind",
                memory_backend="file",
                context_files=list(MIND_TEMPLATE_CONTEXT_FILES),
            ),
        },
    )

    with capture_logs() as logs:
        agents_module.ensure_default_agent_workspaces(config, _runtime_paths(storage_path))

    assert any(entry["log_level"] == "warning" for entry in logs)
    assert not (tmp_path / "missing.md").exists()


def test_copy_workspace_template_does_not_follow_predictable_temporary_symlink(tmp_path: Path) -> None:
    """A worker-planted legacy temporary link must not redirect a primary-process scaffold write."""
    template_dir = tmp_path / "template"
    template_dir.mkdir()
    (template_dir / "AGENTS.md").write_text("template\n", encoding="utf-8")

    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("outside\n", encoding="utf-8")
    (workspace_root / ".AGENTS.md.tmp").symlink_to(outside_file)

    _copy_workspace_template(workspace_root, template_dir=template_dir)

    assert outside_file.read_text(encoding="utf-8") == "outside\n"
    assert (workspace_root / "AGENTS.md").read_text(encoding="utf-8") == "template\n"
    assert not (workspace_root / "AGENTS.md").is_symlink()


def test_copy_workspace_template_rejects_dangling_destination_symlink(tmp_path: Path) -> None:
    """A dangling destination link must be rejected instead of preserved or followed."""
    template_dir = tmp_path / "template"
    template_dir.mkdir()
    (template_dir / "AGENTS.md").write_text("template\n", encoding="utf-8")

    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    (workspace_root / "AGENTS.md").symlink_to(tmp_path / "missing.txt")

    with pytest.raises(ValueError, match="workspace template destination must stay within the workspace root"):
        _copy_workspace_template(workspace_root, template_dir=template_dir)


def test_copy_workspace_template_supports_legal_long_filename(tmp_path: Path) -> None:
    """A valid destination basename must not be duplicated into an oversized temporary name."""
    template_dir = tmp_path / "template"
    template_dir.mkdir()
    filename = "a" * 230
    (template_dir / filename).write_text("template\n", encoding="utf-8")
    workspace_root = tmp_path / "workspace"

    _copy_workspace_template(workspace_root, template_dir=template_dir)

    assert (workspace_root / filename).read_text(encoding="utf-8") == "template\n"


def test_workspace_template_rejects_named_pipe(tmp_path: Path) -> None:
    """Special files must fail validation before the mutation lock can be blocked by an open."""
    template_dir = tmp_path / "template"
    template_dir.mkdir()
    os.mkfifo(template_dir / "input")

    with pytest.raises(ValueError, match="must contain only regular files and directories"):
        validate_workspace_template_dir(template_dir)


def test_copy_workspace_template_without_xattr_apis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Platforms without extended-attribute APIs must still scaffold workspaces."""
    template_dir = tmp_path / "template"
    template_dir.mkdir()
    (template_dir / "AGENTS.md").write_text("template\n", encoding="utf-8")
    workspace_root = tmp_path / "workspace"
    for name in ("listxattr", "getxattr", "setxattr"):
        monkeypatch.delattr(os, name, raising=False)

    _copy_workspace_template(workspace_root, template_dir=template_dir)

    assert (workspace_root / "AGENTS.md").read_text(encoding="utf-8") == "template\n"


def test_create_agent_private_root_loads_requester_context_from_isolated_workspace(
    tmp_path: Path,
    build_private_template_dir: Callable[..., Path],
) -> None:
    """Private per-user roots should copy their configured template and isolate private context files."""
    config = _test_config()
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    template_dir = build_private_template_dir(
        "cfg/mind_template",
        files={
            "USER.md": "Template user.\n",
            "MEMORY.md": "# Memory\n",
            "memory/notes.md": "Private note.\n",
        },
    )
    config.agents["general"].memory_backend = "file"
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir="./mind_template",
        context_files=["USER.md"],
    )

    alice_identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-alice",
    )
    bob_identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@bob:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-bob",
    )

    runtime_paths = _runtime_paths(tmp_path, config_path=config_dir / "config.yaml")
    config = _bind_runtime_paths(config, runtime_paths)
    assert template_dir == (config_dir / "mind_template").resolve()

    create_agent(
        "general",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=alice_identity,
        knowledge=None,
        model=turn_model(config, runtime_paths, "general"),
        plugins=config_plugins(config, runtime_paths),
    )
    alice_worker_key = resolve_worker_key("user", alice_identity)
    assert alice_worker_key is not None
    alice_workspace = (private_instance_scope_root_path(tmp_path, alice_worker_key) / "general") / "mind_data"
    assert (alice_workspace / "USER.md").exists()
    assert (alice_workspace / "MEMORY.md").exists()
    (alice_workspace / "USER.md").write_text("Alice private root context.", encoding="utf-8")
    alice_agent = create_agent(
        "general",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=alice_identity,
        knowledge=None,
        model=turn_model(config, runtime_paths, "general"),
        plugins=config_plugins(config, runtime_paths),
    )

    bob_agent = create_agent(
        "general",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=bob_identity,
        knowledge=None,
        model=turn_model(config, runtime_paths, "general"),
        plugins=config_plugins(config, runtime_paths),
    )
    bob_worker_key = resolve_worker_key("user", bob_identity)
    assert bob_worker_key is not None
    bob_workspace = (private_instance_scope_root_path(tmp_path, bob_worker_key) / "general") / "mind_data"

    assert alice_workspace != bob_workspace
    assert "Alice private root context." in _role(alice_agent)
    assert (bob_workspace / "USER.md").exists()
    assert "Alice private root context." not in _role(bob_agent)
    assert alice_workspace.parent == private_instance_scope_root_path(tmp_path, alice_worker_key) / "general"


def test_create_agent_private_template_dir_does_not_imply_context_files(
    tmp_path: Path,
    build_private_template_dir: Callable[..., Path],
) -> None:
    """Private template directories should not implicitly load Mind-style context files."""
    config = _test_config()
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    build_private_template_dir(
        "cfg/mind_template",
        files={
            "USER.md": "Template user.\n",
            "MEMORY.md": "# Memory\n",
        },
    )
    config.agents["general"].memory_backend = "file"
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir="./mind_template",
    )

    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-alice",
    )

    runtime_paths = _runtime_paths(tmp_path, config_path=config_dir / "config.yaml")
    config = _bind_runtime_paths(config, runtime_paths)

    agent = create_agent(
        "general",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
        knowledge=None,
        model=turn_model(config, runtime_paths, "general"),
        plugins=config_plugins(config, runtime_paths),
    )

    assert "Template user." not in _role(agent)


def test_create_agent_loads_private_workspace_skills(
    tmp_path: Path,
) -> None:
    """Private agents should load skills from the resolved requester workspace."""
    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(per="user", root="mind_data")
    runtime_paths = _runtime_paths(tmp_path, config_path=tmp_path / "cfg" / "config.yaml")
    config = _bind_runtime_paths(config, runtime_paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="$thread",
    )
    workspace = resolve_agent_runtime(
        "general",
        config,
        runtime_paths,
        execution_identity=identity,
        create=True,
    ).workspace
    assert workspace is not None
    skill_dir = workspace.root / "skills" / "private-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: private-skill\ndescription: Private workspace skill\n---\n\n# Body\n",
        encoding="utf-8",
    )

    agent = create_agent(
        "general",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
        knowledge=None,
        model=turn_model(config, runtime_paths, "general"),
        plugins=config_plugins(config, runtime_paths),
    )

    assert agent.prompt.skills_block is not None
    assert "<name>private-skill</name>" in agent.prompt.skills_block
    assert "skill" in _offered(agent)


def test_create_agent_private_root_requires_execution_identity(
    tmp_path: Path,
) -> None:
    """Private agents should fail closed instead of falling back to shared config-relative state."""
    config = _test_config()
    config.agents["general"].memory_backend = "file"
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
    )

    with pytest.raises(ValueError, match="requires an active execution identity"):
        create_agent(
            "general",
            config=config,
            runtime_paths=_runtime_paths(tmp_path),
            execution_identity=None,
            knowledge=None,
            model=turn_model(config, _runtime_paths(tmp_path), "general"),
            plugins=config_plugins(config, _runtime_paths(tmp_path)),
        )

    assert not (tmp_path / "mind_data").exists()


def test_tool_function_filter_prunes_resolved_functions(tmp_path: Path) -> None:
    """Channel policies filter actual functions without dropping a safe toolkit peer."""
    config = _test_config()
    config.agents["general"].tools = ["calculator"]
    config = _bind_runtime_paths(config, _runtime_paths(tmp_path))
    toolkit = Toolkit(name="mixed")
    toolkit.functions["safe"] = lambda: "safe"
    toolkit.functions["unsafe"] = lambda: "unsafe"

    with patch("mindroom.tool_system.toolkit_builder.build_agent_toolkit", return_value=toolkit):
        build = _create_agent_for_test("general", config, tool_function_filter=lambda function: function.name == "safe")

    assert set(_offered(build)) == {"safe"}
    # The built toolkit is left as it was built.
    assert set(toolkit.functions) == {"safe", "unsafe"}


def test_native_approval_capability_marks_only_potentially_gated_calls() -> None:
    """Continuation-capable runners expose gated calls through Agno confirmation only."""

    async def dangerous_async() -> None:
        return None

    config = Config.model_validate(
        {
            "tool_approval": {
                "default": "auto_approve",
                "rules": [
                    {"match": "dangerous*", "action": "require_approval"},
                    {"match": "safe", "action": "auto_approve"},
                ],
            },
        },
    )
    toolkit = Toolkit(name="approval-test")
    toolkit.functions["dangerous"] = lambda: None
    toolkit.functions["dangerous_async"] = dangerous_async
    toolkit.functions["safe"] = lambda: None

    functions = gated_functions(toolkit, config)

    assert functions["dangerous"].gate is ToolGate.POLICY
    assert functions["dangerous_async"].gate is ToolGate.POLICY
    assert functions["safe"].gate is None


def test_non_resumable_tool_surface_hides_potentially_gated_calls() -> None:
    """An embedded agent must not receive a gated function it cannot suspend and resume."""

    async def dangerous_async() -> None:
        return None

    config = Config.model_validate(
        {
            "tool_approval": {
                "default": "auto_approve",
                "rules": [
                    {"match": "dangerous*", "action": "require_approval"},
                    {"match": "safe", "action": "auto_approve"},
                ],
            },
        },
    )
    toolkit = Toolkit(name="approval-test")
    toolkit.functions["dangerous"] = lambda: None
    toolkit.functions["dangerous_async"] = dangerous_async
    toolkit.functions["safe"] = lambda: None

    assert set(gated_functions(toolkit, config, resumable=False)) == {"safe"}


class _ConfiguredApprovalToolkit(Toolkit):
    def __init__(
        self,
        name: str,
        functions: dict[str, Callable[..., Any]],
        *,
        confirm_names: frozenset[str] = frozenset(),
        stop_names: frozenset[str] = frozenset(),
        connects: bool = False,
    ) -> None:
        super().__init__(name=name)
        self.functions = dict(functions)
        self._confirm_names = confirm_names
        self._stop_names = stop_names
        self.requires_connect = connects

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        gate = ToolGate.CONFIRM if function.name in self._confirm_names else function.gate
        stop = function.name in self._stop_names or function.stop_after_call
        return replace(function, gate=gate, stop_after_call=stop)


def test_non_resumable_tool_surface_hides_native_confirmation_calls() -> None:
    """A tool-authored confirmation must not escape onto a surface with no resume owner."""
    config = Config.model_validate({"tool_approval": {"default": "auto_approve"}})
    toolkit = _ConfiguredApprovalToolkit(
        "approval-test",
        {"native_confirmation": lambda: None, "safe": lambda: None},
        confirm_names=frozenset({"native_confirmation"}),
    )

    assert set(gated_functions(toolkit, config, resumable=False)) == {"safe"}


def test_native_approval_capability_preserves_tool_authored_confirmation() -> None:
    """MindRoom marks only policy pauses, leaving an authored confirmation distinguishable."""
    config = Config.model_validate({"tool_approval": {"default": "require_approval"}})
    toolkit = _ConfiguredApprovalToolkit(
        "approval-test",
        {"native_confirmation": lambda: None},
        confirm_names=frozenset({"native_confirmation"}),
    )

    function = gated_functions(toolkit, config)["native_confirmation"]

    assert function.gate is ToolGate.CONFIRM


def test_job_approval_capability_marks_only_calls_that_can_become_jobs() -> None:
    """A gated call that can become a managed job asks as its job; a call that must finish in its run still pauses it."""
    config = Config.model_validate({"tool_approval": {"default": "require_approval"}})

    def gated(
        *,
        connects: bool = False,
        requires_confirmation: bool = False,
        stop_after_tool_call: bool = False,
    ) -> ToolFunction:
        toolkit = _ConfiguredApprovalToolkit(
            "approval-test",
            {"gated": lambda: None},
            confirm_names=frozenset({"gated"}) if requires_confirmation else frozenset(),
            stop_names=frozenset({"gated"}) if stop_after_tool_call else frozenset(),
            connects=connects,
        )
        return gated_functions(toolkit, config, approvals_as_jobs=True)["gated"]

    assert gated().gate is ToolGate.JOB
    for paused in (gated(stop_after_tool_call=True), gated(connects=True)):
        assert paused.gate is ToolGate.POLICY
    # A model switch stops the run only when it applies to the current response, which a job could not continue.
    switch = gated_functions(ThreadModelTools(), config, approvals_as_jobs=True)["thread_model"]
    assert switch.gate is ToolGate.POLICY
    # An authored confirmation is the tool's own pause, never a job's approval.
    assert gated(requires_confirmation=True).gate is ToolGate.CONFIRM


@pytest.mark.parametrize(
    ("enabled", "depth", "asks_as_job"),
    [(True, 0, True), (False, 0, False), (True, 1, False)],
    ids=["top-level", "jobs-off", "subagent"],
)
def test_only_a_top_level_job_agent_asks_for_approvals_as_jobs(
    tmp_path: Path,
    *,
    enabled: bool,
    depth: int,
    asks_as_job: bool,
) -> None:
    """A subagent's calls keep pausing their run, as every call does with jobs off."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(
        Config(
            agents={"helper": AgentConfig(display_name="Helper", tools=["calculator", "shell"])},
            models={"default": ModelConfig(provider="openai", id="test-model")},
            tool_approval=ToolApprovalConfig(
                rules=[
                    ApprovalRuleConfig(match="calculate", action="require_approval"),
                    ApprovalRuleConfig(match="run_shell_command", action="require_approval"),
                ],
            ),
            background_tool_jobs=BackgroundToolJobsConfig(enabled=enabled),
        ),
        runtime_paths,
    )

    build = _create_agent_for_test("helper", config, delegation_depth=depth)

    functions = _offered(build)
    expected = ToolGate.JOB if asks_as_job else ToolGate.POLICY
    assert functions["calculate"].gate is expected
    assert functions["run_shell_command"].gate is expected


def test_non_resumable_tool_surface_drops_an_empty_toolkit(tmp_path: Path) -> None:
    """A channel that hides every function must not register an unusable toolkit name."""
    config = _test_config()
    config.agents["general"].tools = ["calculator"]
    config.tool_approval = ToolApprovalConfig(default="require_approval")
    config = _bind_runtime_paths(config, _runtime_paths(tmp_path))
    toolkit = Toolkit(name="approval-test")
    toolkit.functions["dangerous"] = lambda: None

    with patch("mindroom.tool_system.toolkit_builder.build_agent_toolkit", return_value=toolkit):
        build = _create_agent_for_test("general", config, supports_native_tool_approval=False)

    assert _offered(build) == {}
    assert "`calculator`" not in _role(build)


def test_create_agent_tool_filter_applies_to_the_generated_knowledge_function(tmp_path: Path) -> None:
    """The channel's function policy filters the knowledge search the build generates beside its toolkits."""
    config = _test_config()
    config.agents["general"].knowledge_bases = ["docs"]
    config.knowledge_bases = {
        "docs": KnowledgeBaseConfig(description="Reference docs.", path="./knowledge_docs/docs"),
    }
    config = _bind_runtime_paths(config, _runtime_paths(tmp_path))
    seen: list[str] = []

    def allow_call_function(function: ToolFunction) -> bool:
        seen.append(function.name)
        return function.name != "search_knowledge_base"

    agent = _create_agent_for_test(
        "general",
        config,
        knowledge=_knowledge("docs"),
        tool_function_filter=allow_call_function,
    )

    assert "search_knowledge_base" in seen
    assert "search_knowledge_base" not in _offered(agent)


def _config_with_workspace_skill(tmp_path: Path) -> Config:
    config = _test_config()
    config.agents["general"].knowledge_bases = ["docs"]
    config.knowledge_bases = {
        "docs": KnowledgeBaseConfig(description="Reference docs.", path="./knowledge_docs/docs"),
    }
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(config, runtime_paths)
    skill_dir = agent_workspace_root_path(runtime_paths.storage_root, "general") / "skills" / "scripted"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: scripted\ndescription: Scripted skill\n---\n\nSKILL BODY\n",
        encoding="utf-8",
    )
    return config


def test_create_agent_hides_generated_functions_an_approval_rule_may_gate(tmp_path: Path) -> None:
    """Generated functions have no toolkit origin to pause and resume, so gated ones are never exposed."""
    config = _config_with_workspace_skill(tmp_path)
    config.tool_approval = ToolApprovalConfig(
        rules=[
            ApprovalRuleConfig(match="skill", action="require_approval"),
            ApprovalRuleConfig(match="search_knowledge_base", action="require_approval"),
        ],
    )

    functions = _offered(_create_agent_for_test("general", config, knowledge=_knowledge("docs")))

    assert "skill" not in functions
    assert "search_knowledge_base" not in functions


def test_create_agent_prompts_omit_skill_and_knowledge_functions_approval_hides(tmp_path: Path) -> None:
    """The system message never tells the model to call skill or knowledge-search functions it cannot see."""
    config = _config_with_workspace_skill(tmp_path)
    config.tool_approval = ToolApprovalConfig(default="require_approval")
    agent = _create_agent_for_test("general", config, knowledge=_knowledge("docs"))

    prompt = system_text(prompt_for_turn(agent))

    for advertised in ("<skills_system>", "skill(action=", "search_knowledge_base"):
        assert advertised not in prompt


def test_create_agent_scopes_generated_function_hiding_to_matching_agents(tmp_path: Path) -> None:
    """Agent-scoped rules hiding `skill` or `search_knowledge_base` omit tools and prompts only for matching agents."""
    config = _config_with_workspace_skill(tmp_path)
    runtime_paths = runtime_paths_for(config)
    config.agents["guarded"] = AgentConfig(display_name="Guarded", knowledge_bases=["docs"])
    config.agents["free"] = AgentConfig(display_name="Free", knowledge_bases=["docs"])
    config = _bind_runtime_paths(config, runtime_paths)
    for name in ("guarded", "free"):
        skill_dir = agent_workspace_root_path(runtime_paths.storage_root, name) / "skills" / "scripted"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: scripted\ndescription: Scripted skill\n---\n\nSKILL BODY\n",
            encoding="utf-8",
        )
    config.tool_approval = ToolApprovalConfig(
        rules=[
            ApprovalRuleConfig(
                match=["skill", "search_knowledge_base"],
                agents="guarded",
                action="require_approval",
            ),
        ],
    )

    guarded = _create_agent_for_test("guarded", config, knowledge=_knowledge("docs"))
    free = _create_agent_for_test("free", config, knowledge=_knowledge("docs"))
    guarded_prompt = system_text(prompt_for_turn(guarded))
    free_prompt = system_text(prompt_for_turn(free))

    assert "skill" not in _offered(guarded)
    assert "search_knowledge_base" not in _offered(guarded)
    for advertised in ("<skills_system>", "skill(action=", "search_knowledge_base"):
        assert advertised not in guarded_prompt

    assert "skill" in _offered(free)
    assert "search_knowledge_base" in _offered(free)
    assert "<skills_system>" in free_prompt
    assert "search_knowledge_base" in free_prompt


@pytest.mark.asyncio
async def test_create_agent_runs_plugin_tool_hooks_for_generated_functions(tmp_path: Path) -> None:
    """A plugin before-call gate can decline a function the build generates beside its toolkits."""

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def decline(ctx: ToolBeforeCallContext) -> None:
        ctx.decline("blocked by plugin")

    config = _config_with_workspace_skill(tmp_path)
    plugins = publish_hook_plugin(config, _runtime_paths(tmp_path), "gate", [decline])
    agent = _create_agent_for_test("general", config, plugins=plugins)

    skill_result = await execute_tool_call(
        _offered(agent)["skill"],
        {"action": "instructions", "name": "scripted"},
        ToolCallContext(run_id="run", session_id="session", user_id="@alice:localhost", call_id="call-1"),
        middleware=agent_tool_middleware(agent),
    )

    assert "[TOOL CALL DECLINED]" in str(skill_result.content)
    assert "SKILL BODY" not in str(skill_result.content)


def test_create_agent_disable_runtime_capabilities_omits_all_tools_and_skills(
    tmp_path: Path,
) -> None:
    """Restricted in-process agent construction should reuse persona/model without capabilities."""
    config = _test_config()
    config.agents["general"].tools = ["memory", "calculator"]
    workspace = agent_workspace_root_path(tmp_path, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "SOUL.md").write_text("Private workspace directive.", encoding="utf-8")
    config.agents["general"].context_files = ["SOUL.md"]
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(config, runtime_paths)
    built_tools: list[str] = []

    def fake_build_agent_toolkit(tool_name: str, **_kwargs: object) -> None:
        built_tools.append(tool_name)

    with (
        patch("mindroom.tool_system.toolkit_builder.build_agent_toolkit", side_effect=fake_build_agent_toolkit),
        patch("mindroom.agents._load_agent_skills") as load_agent_skills,
    ):
        agent = create_agent(
            "general",
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=None,
            disable_runtime_capabilities=True,
            knowledge=None,
            model=turn_model(config, runtime_paths, "general"),
            plugins=config_plugins(config, runtime_paths),
        )

    assert built_tools == []
    load_agent_skills.assert_not_called()
    assert agent.spec.toolkits == ()
    assert agent.prompt.skills_block is None
    assert "Private workspace directive." not in _role(agent)
    assert "## Personality Context" not in _role(agent)


def test_create_agent_disable_runtime_capabilities_does_not_materialize_private_workspace(
    tmp_path: Path,
) -> None:
    """Restricted in-process agent construction should resolve private paths without creating state."""
    template_dir = tmp_path / "template"
    template_dir.mkdir(parents=True, exist_ok=True)
    (template_dir / "PRIVATE.md").write_text("Private template file.", encoding="utf-8")

    config = _test_config()
    config.agents["general"].private = AgentPrivateConfig(
        per="user",
        root="mind_data",
        template_dir=str(template_dir),
    )
    runtime_paths = _runtime_paths(tmp_path / "storage", config_path=tmp_path / "cfg" / "config.yaml")
    config = _bind_runtime_paths(config, runtime_paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )
    runtime = resolve_agent_runtime(
        "general",
        config,
        runtime_paths,
        execution_identity=identity,
        create=False,
    )
    assert runtime.workspace is not None
    assert not runtime.workspace.root.exists()

    agent = create_agent(
        "general",
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=identity,
        disable_runtime_capabilities=True,
        knowledge=None,
        model=turn_model(config, runtime_paths, "general"),
        plugins=config_plugins(config, runtime_paths),
    )

    assert agent.spec.toolkits == ()
    assert not runtime.workspace.root.exists()


def test_config_rejects_unknown_agent_knowledge_base_assignment() -> None:
    """Agents must not reference unknown knowledge bases."""
    with pytest.raises(ValidationError, match="Agents reference unknown knowledge bases: calculator -> research"):
        Config(
            agents={
                "calculator": AgentConfig(
                    display_name="CalculatorAgent",
                    knowledge_bases=["research"],
                ),
            },
            knowledge_bases={},
        )


def test_config_rejects_legacy_agent_knowledge_base_field() -> None:
    """Legacy singular knowledge_base field must fail fast to avoid silent drops."""
    with pytest.raises(
        ValidationError,
        match=re.escape("Agent field 'knowledge_base' was removed. Use 'knowledge_bases' (list) instead."),
    ):
        Config(
            agents={
                "calculator": {
                    "display_name": "CalculatorAgent",
                    "knowledge_base": "research",
                },
            },
            knowledge_bases={
                "research": KnowledgeBaseConfig(
                    path="./knowledge_docs/research",
                    watch=False,
                ),
            },
        )


def test_config_rejects_removed_knowledge_git_startup_behavior_field() -> None:
    """Removed Git startup behavior field must fail fast to avoid inert config."""
    with pytest.raises(ValidationError, match="startup_behavior"):
        KnowledgeGitConfig.model_validate(
            {
                "repo_url": "https://github.com/example/repo",
                "startup_behavior": "background",
            },
        )


def test_config_rejects_legacy_agent_memory_dir_field() -> None:
    """Legacy memory_dir field must fail fast to avoid silent drops."""
    with pytest.raises(
        ValidationError,
        match=re.escape(
            "Agent field 'memory_dir' was removed. Every agent works in its own workspace: list the files it "
            "always loads in 'context_files', and set memory_backend=file to keep its memory files there.",
        ),
    ):
        Config(
            agents={
                "calculator": {
                    "display_name": "CalculatorAgent",
                    "memory_dir": "./memory",
                },
            },
        )


def test_config_rejects_legacy_agent_sandbox_tools_field() -> None:
    """Legacy sandbox_tools field must fail fast to avoid silent drops."""
    with pytest.raises(
        ValidationError,
        match=re.escape("Agent field 'sandbox_tools' was removed. Use 'worker_tools' instead."),
    ):
        Config(
            agents={
                "calculator": {
                    "display_name": "CalculatorAgent",
                    "sandbox_tools": ["shell"],
                },
            },
        )


def test_config_rejects_legacy_defaults_sandbox_tools_field() -> None:
    """Legacy defaults.sandbox_tools field must fail fast to avoid silent drops."""
    with pytest.raises(
        ValidationError,
        match=re.escape("defaults.sandbox_tools was removed. Use defaults.worker_tools instead."),
    ):
        Config(
            defaults={
                "sandbox_tools": ["shell"],
            },
            agents={
                "calculator": {
                    "display_name": "CalculatorAgent",
                },
            },
        )


def test_config_rejects_legacy_defaults_toolkit_fields() -> None:
    """Removed defaults toolkit knobs should fail fast instead of disappearing."""
    with pytest.raises(
        ValidationError,
        match=re.escape("defaults.allowed_toolkits was removed. Use defaults.tools instead."),
    ):
        Config(
            defaults={"allowed_toolkits": ["shell"]},
            agents={"calculator": {"display_name": "CalculatorAgent"}},
        )

    with pytest.raises(
        ValidationError,
        match=re.escape("defaults.initial_toolkits was removed. Use defaults.tools instead."),
    ):
        Config(
            defaults={"initial_toolkits": ["shell"]},
            agents={"calculator": {"display_name": "CalculatorAgent"}},
        )


def test_config_rejects_retired_auto_resume_after_restart() -> None:
    """The retired restart resume switch fails fast instead of silently doing nothing."""
    with pytest.raises(ValidationError, match=re.escape("defaults.auto_resume_after_restart was removed.")):
        Config(
            defaults={"auto_resume_after_restart": True},
            agents={"calculator": {"display_name": "CalculatorAgent"}},
        )


def test_config_ignores_overrides_of_the_retired_cut_markers() -> None:
    """Overrides of the marker templates the per-file cut replaced still load, and a save drops them."""
    config = Config(
        prompts={
            "CONTEXT_TRUNCATION_MARKER_TEMPLATE": "[{omitted_chars} omitted]",
            "CONTEXT_CHUNK_OMITTED_MARKER_TEMPLATE": "[{title}: {omitted_chars} omitted]",
            "FILE_MEMORY_ENTRYPOINT_TRUNCATION_TEMPLATE": "[{included_lines} of {total_lines}]",
            "PERSONALITY_CONTEXT_SECTION_HEADING": "## Files",
        },
    )

    assert config.prompts == {"PERSONALITY_CONTEXT_SECTION_HEADING": "## Files"}


def test_config_ignores_overrides_of_the_retired_schedule_parse_prompt() -> None:
    """Overrides of the retired WORKFLOW_SCHEDULE_PARSE_PROMPT_TEMPLATE still load, and a save drops them."""
    config = Config(
        prompts={
            "WORKFLOW_SCHEDULE_PARSE_PROMPT_TEMPLATE": "Legacy prompt {request}",
            "PERSONALITY_CONTEXT_SECTION_HEADING": "## Files",
        },
    )

    assert config.prompts == {"PERSONALITY_CONTEXT_SECTION_HEADING": "## Files"}


def test_a_curation_prompt_override_with_retired_placeholders_names_them() -> None:
    """The curation prompt lost its MEMORY.md line and token placeholders; an override still using them says which."""
    with pytest.raises(ValidationError, match=r"Unsupported prompt placeholder.*: max_entrypoint_lines, memory_lines"):
        Config(prompts={"PROMPT_CURATION_PROMPT_TEMPLATE": "{memory_lines} lines, cap {max_entrypoint_lines}"})


def test_config_ignores_the_retired_shared_preload_budget() -> None:
    """A config that still sets the retired total budget loads, keeps the per-file limit, and a save drops it."""
    config = Config.model_validate(
        {
            "defaults": {"max_preload_chars": 65000},
            "memory": {"file": {"max_entrypoint_lines": 200, "max_entrypoint_tokens": 50000}},
            "agents": {"calculator": {"display_name": "CalculatorAgent"}},
        },
    )

    assert config.defaults.max_preload_file_chars == 30000
    dumped = config.model_dump(exclude_unset=True)
    assert "max_preload_chars" not in dumped["defaults"]
    assert "file" not in dumped.get("memory", {})
    assert Config(defaults={"max_preload_file_chars": 500}).defaults.max_preload_file_chars == 500
    with pytest.raises(ValidationError):
        Config(defaults={"max_preload_file_chars": 0})
    # The limit's next character must fit the 1 MiB read even at 4 bytes a character.
    assert Config(defaults={"max_preload_file_chars": 200_000}).defaults.max_preload_file_chars == 200_000
    with pytest.raises(ValidationError):
        Config(defaults={"max_preload_file_chars": 200_001})


@pytest.mark.parametrize("field", ["learning", "learning_mode", "compress_tool_results"])
def test_config_rejects_retired_agno_fields_and_says_to_remove_them(field: str) -> None:
    """A retired Agno field in defaults or on an agent fails validation with a message naming it and saying to remove it."""
    with pytest.raises(ValidationError) as exc_info:
        Config.model_validate(
            {
                "defaults": {field: True},
                "agents": {"general": {"display_name": "GeneralAgent", field: True}},
            },
        )

    assert sorted(iter_config_validation_messages(exc_info.value)) == [
        (f"agents → general → {field}", f"Unknown key '{field}': remove it or correct its spelling"),
        (f"defaults → {field}", f"Unknown key '{field}': remove it or correct its spelling"),
    ]


def test_config_rejects_legacy_agent_toolkit_fields_with_bundle_safe_hint() -> None:
    """Removed agent toolkit knobs should point users to expand presets before lazy flags."""
    with pytest.raises(
        ValidationError,
        match=re.escape(
            "Agent field 'allowed_toolkits' was removed. Expand toolkit/preset/bundle entries into individual "
            "tools before applying per-tool defer flags in tools.",
        ),
    ):
        Config(
            agents={
                "calculator": {
                    "display_name": "CalculatorAgent",
                    "allowed_toolkits": ["shell"],
                },
            },
        )

    with pytest.raises(
        ValidationError,
        match=re.escape(
            "Agent field 'initial_toolkits' was removed. Expand toolkit/preset/bundle entries into individual "
            "tools before applying per-tool initial flags in tools.",
        ),
    ):
        Config(
            agents={
                "calculator": {
                    "display_name": "CalculatorAgent",
                    "initial_toolkits": ["shell"],
                },
            },
        )


def test_config_rejects_duplicate_agent_knowledge_base_assignment() -> None:
    """Each agent knowledge base assignment should be unique."""
    with pytest.raises(ValidationError, match="Duplicate knowledge bases are not allowed: research"):
        Config(
            agents={
                "calculator": AgentConfig(
                    display_name="CalculatorAgent",
                    knowledge_bases=["research", "research"],
                ),
            },
            knowledge_bases={
                "research": KnowledgeBaseConfig(
                    path="./knowledge_docs/research",
                    watch=False,
                ),
            },
        )


def test_config_resolves_per_agent_memory_backend_override() -> None:
    """Per-agent memory backend overrides should take precedence over global defaults."""
    config = Config(
        agents={
            "general": AgentConfig(display_name="General"),
            "writer": AgentConfig(display_name="Writer", memory_backend="file"),
        },
        memory={"backend": "mem0"},
    )

    assert config.resolve_scope("general").memory_backend == "mem0"
    assert config.resolve_scope("writer").memory_backend == "file"


def test_config_reports_mixed_memory_backend_usage() -> None:
    """Config helper methods should report effective mixed backend usage."""
    config = Config(
        agents={
            "general": AgentConfig(display_name="General", memory_backend="file"),
            "writer": AgentConfig(display_name="Writer", memory_backend="mem0"),
        },
        memory={"backend": "mem0"},
    )

    assert config.uses_file_memory() is True
    assert config.resolve_scope("general").memory_backend == "file"
    assert config.resolve_scope("writer").memory_backend == "mem0"


def test_config_rejects_memory_file_path_even_with_mem0_backend() -> None:
    """memory_file_path should fail fast because the field was removed."""
    with pytest.raises(
        ValidationError,
        match="memory_file_path",
    ):
        Config(
            agents={
                "general": {
                    "display_name": "General",
                    "memory_file_path": "./openclaw_data",
                },
            },
            memory={"backend": "mem0"},
        )


def test_config_rejects_memory_file_path_even_with_file_backend() -> None:
    """memory_file_path should stay removed even when the agent uses file memory."""
    with pytest.raises(ValidationError, match="memory_file_path"):
        Config(
            agents={
                "general": {
                    "display_name": "General",
                    "memory_backend": "file",
                    "memory_file_path": "./openclaw_data",
                },
            },
            memory={"backend": "mem0"},
        )


def test_config_accepts_valid_agent_knowledge_base_assignment() -> None:
    """Agent knowledge base assignment is valid when the base is configured."""
    config = Config(
        agents={
            "calculator": AgentConfig(
                display_name="CalculatorAgent",
                knowledge_bases=["research"],
            ),
        },
        knowledge_bases={
            "research": KnowledgeBaseConfig(
                path="./knowledge_docs/research",
                watch=False,
            ),
        },
    )

    assert config.agents["calculator"].knowledge_bases == ["research"]


def test_knowledge_base_config_preserves_description() -> None:
    """Knowledge bases should carry a user-authored description."""
    config = Config(
        agents={
            "calculator": AgentConfig(
                display_name="CalculatorAgent",
                knowledge_bases=["research"],
            ),
        },
        knowledge_bases={
            "research": KnowledgeBaseConfig(
                description="Research plans, experiment notes, and decision records.",
                path="./knowledge_docs/research",
                watch=False,
            ),
        },
    )

    assert config.knowledge_bases["research"].description == ("Research plans, experiment notes, and decision records.")


def test_knowledge_base_config_defaults_to_semantic_mode() -> None:
    """Existing knowledge bases should keep semantic search unless configured otherwise."""
    config = Config(
        agents={"calculator": AgentConfig(display_name="Calculator", knowledge_bases=["research"])},
        models={},
        knowledge_bases={
            "research": KnowledgeBaseConfig(
                path="./knowledge_docs/research",
            ),
        },
    )

    assert config.knowledge_bases["research"].mode == "semantic"


def test_file_mode_agent_instructions_list_workspace_knowledge_path(tmp_path: Path) -> None:
    """File-only knowledge should tell workspace-aware agents where to use grep/read tools."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    workspace_root = tmp_path / "agents" / "general" / "workspace"
    knowledge_root = workspace_root / "research"
    knowledge_root.mkdir(parents=True, exist_ok=True)
    config.agents["general"].memory_backend = "file"
    config.agents["general"].knowledge_bases = ["research"]
    config.knowledge_bases["research"] = KnowledgeBaseConfig(
        description="Research notes and decision records.",
        path=str(knowledge_root),
        mode="files",
    )

    agent = _create_agent_for_test("general", config)

    rendered_instructions = "\n".join(str(instruction) for instruction in agent.prompt.instructions)
    assert "File-only knowledge bases are available in the workspace." in rendered_instructions
    assert "- research: `knowledge/research`" in rendered_instructions
    assert "Research notes and decision records." in rendered_instructions
    assert "search_knowledge_base" in rendered_instructions


@pytest.mark.parametrize("memory_backend", ["file", "mem0"])
def test_workspace_agent_instructions_include_skill_authoring_guidance(tmp_path: Path, memory_backend: str) -> None:
    """An agent with workspace file tools learns how to author workspace skills, whatever its memory backend."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    config.agents["general"].memory_backend = memory_backend
    config.agents["general"].tools = ["filesystem"]

    agent = _create_agent_for_test("general", config)

    assert WORKSPACE_SKILL_AUTHORING_PROMPT in agent.prompt.instructions


@pytest.mark.parametrize("also_valid", [False, True])
def test_agent_instructions_name_each_workspace_skill_that_did_not_load(tmp_path: Path, also_valid: bool) -> None:
    """An agent learns which of its workspace skills did not load and why, even when no other skill loads."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    skills_root = agent_workspace_root_path(runtime_paths.storage_root, "general") / "skills"
    (skills_root / "xl_check").mkdir(parents=True)
    (skills_root / "xl_check" / "SKILL.md").write_text(
        "---\nname: xl_check\ndescription: Use when: the task needs an xlsx check\n---\n\n# Body\n",
    )
    if also_valid:
        (skills_root / "good").mkdir()
        (skills_root / "good" / "SKILL.md").write_text("---\nname: good\ndescription: Good skill\n---\n\n# Body\n")

    agent = _create_agent_for_test("general", config)

    [note] = [instruction for instruction in agent.prompt.instructions if "skills/xl_check/SKILL.md" in instruction]
    assert "mapping values are not allowed in this context" in note
    assert "line 3, column 22" in note
    assert not any("skills/good/" in instruction for instruction in agent.prompt.instructions)
    assert (agent.prompt.skills_block is not None) is also_valid


def test_agent_whose_skill_functions_approval_hides_is_not_told_about_skills_that_did_not_load(
    tmp_path: Path,
) -> None:
    """Approval rules that hide every skill function leave out all skill guidance, including skills that did not load."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    config.tool_approval = ToolApprovalConfig(default="require_approval")
    skill_dir = agent_workspace_root_path(runtime_paths.storage_root, "general") / "skills" / "xl_check"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: xl_check\ndescription: Use when: the task needs an xlsx check\n---\n\n# Body\n",
    )

    agent = _create_agent_for_test("general", config)

    assert not any("skills/xl_check/SKILL.md" in instruction for instruction in agent.prompt.instructions)


@pytest.mark.parametrize("has_memory_tool", [False, True])
def test_agent_knowledge_search_tool_description_lists_configured_sources_by_capability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    has_memory_tool: bool,
) -> None:
    """The knowledge search tool recommends memory search only when that function exists."""
    config = _test_config()
    config.agents["general"].tools = ["memory"] if has_memory_tool else []
    config.agents["general"].knowledge_bases = ["engineering", "product"]
    config.knowledge_bases = {
        "engineering": KnowledgeBaseConfig(
            description="Architecture docs, ADRs, deployment runbooks, and coding conventions.",
            path="./knowledge_docs/engineering",
        ),
        "product": KnowledgeBaseConfig(
            description="Product requirements, feature specs, roadmap notes, and user-facing behavior decisions.",
            path="./knowledge_docs/product",
        ),
    }
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(config, runtime_paths)
    _patch_published_knowledge(
        monkeypatch,
        {
            "engineering": _queryable_knowledge_handle(),
            "product": _queryable_knowledge_handle(),
        },
    )

    knowledge = resolve_agent_knowledge_access("general", config, runtime_paths).knowledge
    assert knowledge is not None
    agent = _create_agent_for_test("general", config, knowledge=knowledge)

    assert ("memory" in _offered(agent)) is has_memory_tool
    description = _offered(agent)["search_knowledge_base"].description
    assert description is not None
    assert "Search this agent's configured knowledge bases" in description
    assert "- engineering: Architecture docs, ADRs, deployment runbooks, and coding conventions." in description
    assert (
        "- product: Product requirements, feature specs, roadmap notes, and user-facing behavior decisions."
        in description
    )
    assert "This list only describes sources available through search_knowledge_base." in description
    recommendation = (
        'For resilient memory search, team-visible memory, and memory IDs, use memory(action="search", ...).'
    )
    assert (recommendation in description) is has_memory_tool


def test_memory_only_agent_gets_semantic_knowledge_search_description(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ready file-memory index should enable and describe knowledge search without authored bases."""
    config = _test_config()
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(config, runtime_paths)
    config.memory.backend = "file"
    config.memory.search.mode = "semantic"
    seen_base_ids: list[str] = []

    def _get_published_index(base_id: str, **kwargs: object) -> PublishedIndexResolution:
        effective_config = kwargs["config"]
        assert isinstance(effective_config, Config)
        base_config = effective_config.knowledge_bases[base_id]
        assert base_config.path == str(agent_workspace_root_path(runtime_paths.storage_root, "general").resolve())
        seen_base_ids.append(base_id)
        return published_index_lookup(base_id, _queryable_knowledge_handle())

    monkeypatch.setattr("mindroom.knowledge.utils.get_published_index", _get_published_index)

    knowledge = resolve_agent_knowledge_access("general", config, runtime_paths).knowledge
    assert knowledge is not None
    agent = _create_agent_for_test("general", config, knowledge=knowledge)
    assert "search_knowledge_base" in _offered(agent)
    assert len(seen_base_ids) == 1
    assert seen_base_ids[0].startswith("file_memory_agent_general_")
    description = _offered(agent)["search_knowledge_base"].description
    assert description is not None
    assert (
        f"- {seen_base_ids[0]}: Configured file memory for this agent. "
        "Read-only semantic search over configured Markdown paths (default: memory/**/*.md)."
    ) in description
    assert "use memory(action=" not in description


@pytest.mark.parametrize("configured_base", [None, "engineering"])
def test_graph_agent_knowledge_search_also_searches_its_graph(configured_base: str | None) -> None:
    """A graph-enabled agent's knowledge search lists its graph beside any configured bases, or alone."""
    config = _test_config()
    config.agents["general"].knowledge_graph = True
    knowledge = _knowledge(configured_base) if configured_base is not None else None

    agent = _create_agent_for_test("general", config, knowledge=knowledge)

    description = _offered(agent)["search_knowledge_base"].description
    assert description is not None
    assert "- knowledge_graph: " in description
    assert (f"- {configured_base}: " in description) is (configured_base is not None)


@pytest.mark.parametrize(("kept", "searches_graph"), [(("engineering",), False), (None, True)])
def test_persona_searches_the_graph_only_when_it_keeps_every_source(
    kept: tuple[str, ...] | None,
    searches_graph: bool,
) -> None:
    """A persona that names the bases it keeps skips the graph, as it skips file memory; one that keeps all searches it."""
    config = _test_config()
    config.agents["general"].knowledge_graph = True
    persona = SubagentPersona(source_kind="inline", source_name="", system_prompt="P", knowledge=kept)

    agent = _create_agent_for_test("general", config, knowledge=_knowledge("engineering"), persona=persona)

    description = _offered(agent)["search_knowledge_base"].description
    assert description is not None
    assert "- engineering: " in description
    assert ("- knowledge_graph: " in description) is searches_graph


def test_agent_knowledge_search_tool_description_preserves_colon_space_source_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid knowledge base ID containing ': ' should render as the same source ID."""
    base_id = "foo: bar"
    config = _test_config()
    config.agents["general"].knowledge_bases = [base_id, "product"]
    config.knowledge_bases = {
        base_id: KnowledgeBaseConfig(
            description="Special source with punctuation in its ID.",
            path="./knowledge_docs/special",
        ),
        "product": KnowledgeBaseConfig(
            description="Product requirements and feature specs.",
            path="./knowledge_docs/product",
        ),
    }
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(config, runtime_paths)
    _patch_published_knowledge(
        monkeypatch,
        {
            base_id: _queryable_knowledge_handle(),
            "product": _queryable_knowledge_handle(),
        },
    )

    knowledge = resolve_agent_knowledge_access("general", config, runtime_paths).knowledge
    assert knowledge is not None
    agent = _create_agent_for_test("general", config, knowledge=knowledge)
    assert "search_knowledge_base" in _offered(agent)
    description = _offered(agent)["search_knowledge_base"].description
    assert description is not None
    assert "- foo: bar: Special source with punctuation in its ID." in description


def test_agent_knowledge_search_tool_description_excludes_unavailable_sources(tmp_path: Path) -> None:
    """The model-facing knowledge search tool should only list queryable sources."""
    config = _test_config()
    config.agents["general"].knowledge_bases = ["engineering", "legal"]
    config.knowledge_bases = {
        "engineering": KnowledgeBaseConfig(
            description="Architecture docs, ADRs, deployment runbooks, and coding conventions.",
            path="./knowledge_docs/engineering",
        ),
        "legal": KnowledgeBaseConfig(
            description="Contracts, regulatory notes, and legal review records.",
            path="./knowledge_docs/legal",
        ),
    }
    config = _bind_runtime_paths(config, _runtime_paths(tmp_path))
    ready_knowledge = _knowledge(
        "engineering",
        description="Architecture docs, ADRs, deployment runbooks, and coding conventions.",
    )

    agent = _create_agent_for_test("general", config, knowledge=ready_knowledge)
    assert "search_knowledge_base" in _offered(agent)
    description = _offered(agent)["search_knowledge_base"].description
    assert description is not None
    assert "- engineering: Architecture docs, ADRs, deployment runbooks, and coding conventions." in description
    assert "legal" not in description


@pytest.mark.parametrize("base_id", ["foo\nbar", "foo\rbar"])
def test_config_rejects_knowledge_base_ids_with_line_breaks(base_id: str) -> None:
    """Knowledge base IDs must not inject extra model-facing source-list lines."""
    with pytest.raises(
        ValidationError,
        match=re.escape(
            f"knowledge_bases keys must not contain line breaks; invalid keys: {base_id}",
        ),
    ):
        Config(
            agents={
                "calculator": AgentConfig(
                    display_name="CalculatorAgent",
                    knowledge_bases=[base_id],
                ),
            },
            knowledge_bases={
                base_id: KnowledgeBaseConfig(
                    path="./knowledge_docs/research",
                    watch=False,
                ),
            },
        )


@pytest.mark.parametrize("base_id", ["", ".", "..", "group/research"])
def test_config_rejects_knowledge_base_ids_that_are_not_normal_single_path_components(base_id: str) -> None:
    """Knowledge base IDs must stay single-component and avoid dot-segment aliases."""
    with pytest.raises(
        ValidationError,
        match=re.escape(
            "knowledge_bases keys must be non-empty single path components without path separators or dot segments; "
            f"invalid keys: {base_id}",
        ),
    ):
        Config(
            agents={
                "calculator": AgentConfig(
                    display_name="CalculatorAgent",
                    knowledge_bases=[base_id],
                ),
            },
            knowledge_bases={
                base_id: KnowledgeBaseConfig(
                    path="./knowledge_docs/research",
                    watch=False,
                ),
            },
        )


def test_config_rejects_reserved_private_knowledge_base_prefix() -> None:
    """Top-level knowledge base IDs must not collide with synthetic private IDs."""
    with pytest.raises(
        ValidationError,
        match=re.escape(
            "knowledge_bases keys must not use the reserved private prefix '__agent_private__:'; "
            "invalid keys: __agent_private__:mind",
        ),
    ):
        Config(
            agents={
                "mind": AgentConfig(display_name="Mind"),
            },
            knowledge_bases={
                "__agent_private__:mind": KnowledgeBaseConfig(path="./company_docs"),
            },
        )


def test_config_private_knowledge_requires_path_without_template_default() -> None:
    """Private knowledge needs an explicit path whenever it is enabled."""
    with pytest.raises(
        ValidationError,
        match=re.escape(
            "agents.<name>.private.knowledge.path is required when private.knowledge is enabled; invalid agents: mind",
        ),
    ):
        Config(
            agents={
                "mind": AgentConfig(
                    display_name="Mind",
                    private=AgentPrivateConfig(
                        per="user",
                        knowledge=AgentPrivateKnowledgeConfig(watch=False),
                    ),
                ),
            },
        )


@pytest.mark.parametrize(
    ("root", "expected_message"),
    [
        ("", "private.root must not be empty"),
        ("   ", "private.root must not be empty"),
        (".", "private.root must not be the workspace root"),
        ("sessions", "private.root must not use reserved runtime directory 'sessions'"),
        ("sessions/nested", "private.root must not use reserved runtime directory 'sessions'"),
        ("learning", "private.root must not use reserved runtime directory 'learning'"),
        ("knowledge_db", "private.root must not use reserved runtime directory 'knowledge_db'"),
        ("chroma", "private.root must not use reserved runtime directory 'chroma'"),
        ("memory_files", "private.root must not use reserved runtime directory 'memory_files'"),
        ("calls/notes", "private.root must not use reserved runtime directory 'calls'"),
        ("agent_modes.json", "private.root must not use reserved runtime directory 'agent_modes.json'"),
        ("agent_modes.lock", "private.root must not use reserved runtime directory 'agent_modes.lock'"),
        (".sessions-recovery.lock", "private.root must not use reserved runtime directory '.sessions-recovery.lock'"),
        ("browser", "private.root must not use reserved runtime directory 'browser'"),
        ("browser-profiles", "private.root must not use reserved runtime directory 'browser-profiles'"),
        ("browser-profiles/mindroom", "private.root must not use reserved runtime directory 'browser-profiles'"),
    ],
)
def test_config_rejects_invalid_private_root_values(root: str, expected_message: str) -> None:
    """Private roots must stay out of runtime-managed directories and the private-instance root itself."""
    with pytest.raises(ValidationError, match=re.escape(expected_message)):
        Config(
            agents={
                "mind": AgentConfig(
                    display_name="Mind",
                    private=AgentPrivateConfig(
                        per="user",
                        root=root,
                    ),
                ),
            },
        )


def test_private_template_dir_is_trimmed_and_must_not_be_blank() -> None:
    """A private template directory keeps no surrounding whitespace and cannot be blank."""
    assert AgentPrivateConfig(per="user", template_dir=" templates ").template_dir == "templates"
    with pytest.raises(ValidationError, match=re.escape("private.template_dir must not be empty")):
        AgentPrivateConfig(per="user", template_dir="   ")


def test_config_rejects_removed_room_thread_private_scope() -> None:
    """Private requester scopes should no longer accept room-thread isolation."""
    with pytest.raises(ValidationError, match="Input should be 'user' or 'user_agent'"):
        Config(
            agents={
                "mind": AgentConfig(
                    display_name="Mind",
                    private=cast("AgentPrivateConfig", {"per": "room_thread"}),
                ),
            },
        )


def test_config_rejects_removed_room_thread_worker_scope() -> None:
    """Worker scope should no longer accept room-thread reuse."""
    with pytest.raises(ValidationError, match="Input should be 'shared', 'user' or 'user_agent'"):
        Config(
            agents={
                "mind": AgentConfig(
                    display_name="Mind",
                    worker_scope=cast("WorkerScope", "room_thread"),
                ),
            },
        )


@pytest.mark.parametrize("path", ["", "   "])
def test_config_rejects_blank_private_knowledge_path(path: str) -> None:
    """Blank private knowledge paths should be rejected explicitly."""
    with pytest.raises(ValidationError, match=re.escape("private.knowledge.path must not be empty")):
        Config(
            agents={
                "mind": AgentConfig(
                    display_name="Mind",
                    private=AgentPrivateConfig(
                        per="user",
                        knowledge=AgentPrivateKnowledgeConfig(path=path),
                    ),
                ),
            },
        )


def test_config_accepts_private_knowledge_path_dot_for_private_root() -> None:
    """A dot path is allowed to index the entire private root explicitly."""
    config = Config(
        agents={
            "mind": AgentConfig(
                display_name="Mind",
                private=AgentPrivateConfig(
                    per="user",
                    root="mind_data",
                    knowledge=AgentPrivateKnowledgeConfig(path="."),
                ),
            ),
        },
    )

    private_base_id = config.resolve_agent("mind").policy.private_knowledge_base_id
    assert private_base_id is not None
    assert config.get_knowledge_base_config(private_base_id).path == "."


def test_config_rejects_private_agents_in_teams() -> None:
    """Configured teams must not include private agents."""
    with pytest.raises(
        ValidationError,
        match="Team 'mixed_team' includes private agent 'mind'; private agents are only supported in explicit Matrix ad hoc teams with requester identity",
    ):
        Config(
            agents={
                "mind": AgentConfig(
                    display_name="Mind",
                    private=AgentPrivateConfig(per="user", root="mind_data"),
                ),
                "calculator": AgentConfig(display_name="Calculator"),
            },
            teams={
                "mixed_team": TeamConfig(
                    display_name="Mixed Team",
                    role="Mixed team",
                    agents=["mind", "calculator"],
                ),
            },
        )


def test_config_rejects_empty_teams() -> None:
    """Configured teams must name at least one member."""
    with pytest.raises(ValidationError, match="List should have at least 1 item"):
        Config(
            agents={"calculator": AgentConfig(display_name="Calculator")},
            teams={
                "empty_team": TeamConfig(
                    display_name="Empty Team",
                    role="Nobody home",
                    agents=[],
                ),
            },
        )


def test_config_rejects_duplicate_team_members() -> None:
    """Configured teams must preserve an exact member set with no duplicates."""
    with pytest.raises(ValidationError, match="Duplicate agents are not allowed in a team: calculator"):
        Config(
            agents={"calculator": AgentConfig(display_name="Calculator")},
            teams={
                "duplicate_team": TeamConfig(
                    display_name="Duplicate Team",
                    role="Repeated member",
                    agents=["calculator", "calculator"],
                ),
            },
        )


def test_config_rejects_teams_with_members_that_delegate_to_private_agents() -> None:
    """Configured teams must reject shared members that reach private agents via delegation."""
    with pytest.raises(
        ValidationError,
        match=(
            "Team 'mixed_team' includes agent 'leader' which reaches private agent 'mind' "
            "via delegation; private delegation is not supported for teams"
        ),
    ):
        Config(
            agents={
                "leader": AgentConfig(display_name="Leader", delegate_to=["mind"]),
                "helper": AgentConfig(display_name="Helper"),
                "mind": AgentConfig(
                    display_name="Mind",
                    private=AgentPrivateConfig(per="user", root="mind_data"),
                ),
            },
            teams={
                "mixed_team": TeamConfig(
                    display_name="Mixed Team",
                    role="Mixed team",
                    agents=["leader", "helper"],
                ),
            },
        )


def test_config_rejects_shared_only_integrations_for_isolating_worker_scope() -> None:
    """Agents with isolating worker scope must not use shared-only integrations."""
    with pytest.raises(
        ValidationError,
        match=r"general -> homeassistant \(worker_scope=user\)",
    ):
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General",
                    tools=["homeassistant"],
                    worker_scope="user",
                ),
            },
        )


def test_config_rejects_shared_only_integrations_inherited_from_defaults() -> None:
    """Shared-only defaults.tools must still be rejected for isolating agents."""
    with pytest.raises(
        ValidationError,
        match=r"mind -> homeassistant \(private\.per=user_agent\)",
    ):
        Config(
            agents={
                "mind": AgentConfig(
                    display_name="Mind",
                    private=AgentPrivateConfig(per="user_agent", root="mind_data"),
                ),
            },
            defaults=DefaultsConfig(tools=["homeassistant"]),
        )


def test_config_private_and_shared_knowledge_coexist() -> None:
    """Agents can combine requester-private knowledge with shared top-level knowledge bases."""
    config = Config(
        agents={
            "mind": AgentConfig(
                display_name="Mind",
                private=AgentPrivateConfig(
                    per="user",
                    template_dir="./mind_template",
                    knowledge=AgentPrivateKnowledgeConfig(path="memory"),
                ),
                knowledge_bases=["company_docs"],
            ),
        },
        knowledge_bases={
            "company_docs": KnowledgeBaseConfig(path="./company_docs"),
        },
    )

    private_base_id = config.resolve_agent("mind").policy.private_knowledge_base_id
    assert private_base_id is not None
    assert config.resolve_agent("mind").knowledge_base_ids == ("company_docs", private_base_id)
    private_config = config.get_knowledge_base_config(private_base_id)
    assert private_config.path == "memory"


def test_template_dir_does_not_imply_private_knowledge() -> None:
    """Copying from a template directory alone should not create a private knowledge base."""
    config = Config(
        agents={
            "mind": AgentConfig(
                display_name="Mind",
                private=AgentPrivateConfig(
                    per="user",
                    template_dir="./mind_template",
                ),
            ),
        },
    )

    assert config.resolve_agent("mind").policy.private_knowledge_base_id is None
    assert config.resolve_agent("mind").knowledge_base_ids == ()


def test_get_private_knowledge_base_agent_requires_active_private_knowledge() -> None:
    """Synthetic private base IDs should resolve only while private knowledge is actually active."""
    config = Config(
        agents={
            "mind": AgentConfig(
                display_name="Mind",
                private=AgentPrivateConfig(
                    per="user",
                    template_dir="./mind_template",
                    knowledge=AgentPrivateKnowledgeConfig(path="memory"),
                ),
            ),
            "assistant": AgentConfig(display_name="Assistant"),
        },
        knowledge_bases={
            "company_docs": KnowledgeBaseConfig(path="./company_docs"),
        },
    )

    assert config.get_private_knowledge_base_agent("__agent_private__:mind") == "mind"
    assert config.get_private_knowledge_base_agent("__agent_private__:assistant") is None
    assert config.get_private_knowledge_base_agent("__agent_private__:missing") is None


def test_config_rejects_duplicate_default_tools() -> None:
    """Default tools should be unique."""
    with pytest.raises(ValidationError, match="Duplicate default tools are not allowed: scheduler"):
        Config(
            defaults={"tools": ["scheduler", "scheduler"]},
        )


def test_config_rejects_git_backed_private_knowledge_inside_private_memory_tree() -> None:
    """Git-backed private knowledge must use a dedicated subtree outside private writable content."""
    with pytest.raises(
        ValidationError,
        match=r"git-backed private knowledge at 'memory'.*dedicated subtree",
    ):
        Config(
            agents={
                "mind": AgentConfig(
                    display_name="Mind",
                    private=AgentPrivateConfig(
                        per="user",
                        root="mind_data",
                        template_dir="./mind_template",
                        knowledge=AgentPrivateKnowledgeConfig(
                            path="memory",
                            git=KnowledgeGitConfig(repo_url="https://github.com/example/repo", branch="main"),
                        ),
                    ),
                    memory_backend="file",
                ),
            },
            models={"default": ModelConfig(provider="openai", id="gpt-5.6-luna")},
        )


def test_config_rejects_git_backed_private_knowledge_at_memory_entrypoint() -> None:
    """Git-backed private knowledge must not target the file-memory entrypoint file."""
    with pytest.raises(
        ValidationError,
        match=r"git-backed private knowledge at 'MEMORY.md'.*dedicated subtree",
    ):
        Config(
            agents={
                "mind": AgentConfig(
                    display_name="Mind",
                    private=AgentPrivateConfig(
                        per="user",
                        root="mind_data",
                        template_dir="./mind_template",
                        knowledge=AgentPrivateKnowledgeConfig(
                            path="MEMORY.md",
                            git=KnowledgeGitConfig(repo_url="https://github.com/example/repo", branch="main"),
                        ),
                    ),
                    memory_backend="file",
                ),
            },
            models={"default": ModelConfig(provider="openai", id="gpt-5.6-luna")},
        )


def test_config_allows_git_backed_private_knowledge_in_dedicated_subtree() -> None:
    """Dedicated private knowledge subtrees remain valid for git-backed sync."""
    config = Config(
        agents={
            "mind": AgentConfig(
                display_name="Mind",
                private=AgentPrivateConfig(
                    per="user",
                    root="mind_data",
                    template_dir="./mind_template",
                    knowledge=AgentPrivateKnowledgeConfig(
                        path="kb_repo",
                        git=KnowledgeGitConfig(repo_url="https://github.com/example/repo", branch="main"),
                    ),
                ),
                memory_backend="file",
            ),
        },
        models={"default": ModelConfig(provider="openai", id="gpt-5.6-luna")},
    )

    assert config.agents["mind"].private is not None
    assert config.agents["mind"].private.knowledge is not None
    assert config.agents["mind"].private.knowledge.path == "kb_repo"


def test_config_rejects_git_backed_private_knowledge_at_private_root() -> None:
    """Git-backed private knowledge must never target the private root itself."""
    with pytest.raises(
        ValidationError,
        match=r"git-backed private knowledge at '\.'.*dedicated subtree",
    ):
        Config(
            agents={
                "mind": AgentConfig(
                    display_name="Mind",
                    private=AgentPrivateConfig(
                        per="user",
                        root="mind_data",
                        knowledge=AgentPrivateKnowledgeConfig(
                            path=".",
                            git=KnowledgeGitConfig(repo_url="https://github.com/example/repo", branch="main"),
                        ),
                    ),
                    memory_backend="mem0",
                ),
            },
            models={"default": ModelConfig(provider="openai", id="gpt-5.6-luna")},
        )


def test_config_rejects_git_backed_private_knowledge_overlapping_template_content(tmp_path: Path) -> None:
    """Git-backed private knowledge must not overlap any template-seeded subtree."""
    from tests.conftest import bind_runtime_paths  # noqa: PLC0415

    template_dir = tmp_path / "mind_template"
    (template_dir / "docs").mkdir(parents=True)
    (template_dir / "docs" / "README.md").write_text("seeded\n", encoding="utf-8")
    runtime_paths = _runtime_paths(tmp_path)

    with pytest.raises(
        ValidationError,
        match=r"git-backed private knowledge at 'docs'.*scaffolded private workspace content",
    ):
        bind_runtime_paths(
            Config(
                agents={
                    "mind": AgentConfig(
                        display_name="Mind",
                        private=AgentPrivateConfig(
                            per="user",
                            root="mind_data",
                            template_dir="./mind_template",
                            knowledge=AgentPrivateKnowledgeConfig(
                                path="docs",
                                git=KnowledgeGitConfig(repo_url="https://github.com/example/repo", branch="main"),
                            ),
                        ),
                    ),
                },
                models={"default": ModelConfig(provider="openai", id="gpt-5.6-luna")},
            ),
            runtime_paths,
        )


def test_a_team_member_build_opens_no_conversation_database(tmp_path: Path) -> None:
    """A member saves through its team's store, so building it leaves its own sessions directory untouched."""
    runtime_paths = _runtime_paths(tmp_path)
    config = _bind_runtime_paths(_test_config(), runtime_paths)
    members = resolve_exact_team_members(
        ["calculator"],
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=None,
        refresh_scheduler=None,
        active_model_names={"calculator": turn_model(config, runtime_paths, "calculator").model_name},
    )

    members.build("calculator", members.model_names["calculator"])

    assert not (agent_state_root_path(tmp_path, "calculator") / "sessions").exists()


def test_team_member_matches_solo_agent_construction() -> None:
    """A team-materialized member must equal the same agent built solo, modulo explicit deltas."""
    config = _test_config()
    runtime_paths = runtime_paths_for(config)

    solo = create_agent(
        "calculator",
        config,
        runtime_paths,
        execution_identity=None,
        knowledge=None,
        model=turn_model(config, runtime_paths, "calculator"),
        plugins=config_plugins(config, runtime_paths),
    )
    members = resolve_exact_team_members(
        ["calculator"],
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=None,
        refresh_scheduler=None,
        active_model_names={"calculator": turn_model(config, runtime_paths, "calculator").model_name},
    )
    member = members.build("calculator", members.model_names["calculator"])
    assert member.prompt.role == solo.prompt.role
    assert (member.spec.id, member.spec.name) == (solo.spec.id, solo.spec.name)
    assert member.spec.model.identity == solo.spec.model.identity
    # Only the solo run owns its conversation replay and offers lookup.
    member_toolkits = [toolkit.name for toolkit in member.spec.toolkits]
    assert [toolkit.name for toolkit in solo.spec.toolkits] == [*member_toolkits, "read_tool_output"]
    assert list(_offered(solo)) == [*_offered(member), "read_tool_output"]
    assert member.prompt.markdown == solo.prompt.markdown
    assert member.history_settings == solo.history_settings
    assert member.prompt.knowledge_block == solo.prompt.knowledge_block

    # Members also omit the Matrix reaction-based interactive question prompt.
    interactive_prompt = config.get_prompt("INTERACTIVE_QUESTION_PROMPT")
    assert interactive_prompt in solo.prompt.instructions
    assert list(member.prompt.instructions) == [
        instruction for instruction in solo.prompt.instructions if instruction != interactive_prompt
    ]
