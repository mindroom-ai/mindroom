"""Test the consolidated ConfigManager tool with fewer methods."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

import nio
import pytest
import yaml
from pydantic import ValidationError

from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.authored_overrides import AUTHORED_OVERRIDE_INHERIT
from mindroom.config.knowledge import KnowledgeBaseConfig
from mindroom.config.main import Config
from mindroom.config.matrix import MindRoomUserConfig
from mindroom.config.models import DefaultsConfig, ToolConfigEntry
from mindroom.config.personal_agents import PersonalAgentRosterEntry
from mindroom.config.runtime import load_config_or_user_error, validate_config_with_runtime
from mindroom.constants import DEFAULT_WORKER_GRANTABLE_CREDENTIALS, RuntimePaths, resolve_runtime_paths
from mindroom.credentials.policy import _UNSUPPORTED_WORKER_GRANTABLE_CREDENTIALS
from mindroom.custom_tools.config_manager import (
    _PLATFORM_ADMIN_REQUIRED_MESSAGE,
    ConfigManagerTools,
    _ConfigPatchError,
    _InfoType,
    _resolve_json_pointer,
    _resolve_patch_parent,
)
from mindroom.matrix.state import MatrixState
from mindroom.mcp.config import MCPServerConfig
from mindroom.message_target import MessageTarget
from mindroom.oauth.google import google_oauth_provider
from mindroom.oauth.service import lookup_oauth_connect_token
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, WorkerScope, resolve_worker_key
from tests.agent_tool_helpers import toolkit_offers
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.identity_helpers import entity_ids
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup, test_runtime_paths
from tests.support.config_reload import (
    assert_refused_for_concurrent_edit,
    load_config_yaml,
    write_concurrent_edit_while_validating,
)
from tests.support.plugins import publish_test_plugins, write_config_yaml, write_demo_tool_plugin
from tests.test_generated_agents import BASE as GENERATED_BASE
from tests.test_generated_agents import _created as created_entry
from tests.test_generated_agents import _load as load_generated

if TYPE_CHECKING:
    from collections.abc import Callable


def _minimal_config_path(tmp_path: Path) -> Path:
    """Write a minimal valid config file for ConfigManager tool tests."""
    config_path = tmp_path / "config.yaml"
    write_config_yaml(Config(models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}}), config_path)
    return config_path


def _runtime_paths() -> RuntimePaths:
    return resolve_runtime_paths(config_path=Path("config.yaml"), process_env={})


def _config_manager(config_path: Path) -> ConfigManagerTools:
    """Construct ConfigManagerTools with explicit RuntimePaths."""
    return ConfigManagerTools(resolve_runtime_paths(config_path=config_path, process_env={}))


def _manage_config(config_manager: ConfigManagerTools, **arguments: object) -> str:
    """Call manage_config as an agent's run does, which validates each change into a patch entry."""
    return toolkit_offers(config_manager, "manage_config").entrypoint(**arguments)


def _caller_context(
    config_manager: ConfigManagerTools,
    config: Config,
    *,
    agent_name: str = "admin",
    requester_id: str = "@alice:example.org",
) -> ToolRuntimeContext:
    """Build a live config-manager caller context with a stable human requester."""
    return make_test_tool_runtime_context(
        agent_name=agent_name,
        target=MessageTarget.resolve(
            room_id="!room:example.org",
            thread_id="$thread",
            reply_to_event_id="$request",
        ),
        requester_id=requester_id,
        client=MagicMock(),
        config=config,
        runtime_paths=config_manager.runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
    )


def _connect_url_from_result(result: str) -> str:
    """Extract the first direct OAuth link from a config-manager result."""
    marker = "`connect_url`: "
    assert marker in result
    return result.split(marker, maxsplit=1)[1].split(";", maxsplit=1)[0]


def _invalid_plugin_config_path(tmp_path: Path, *, with_agent: bool = True) -> Path:
    """Write one config whose plugin manifest fails runtime validation."""
    plugin_root = tmp_path / "plugins" / "bad-name"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "BadName", "tools_module": None, "skills": []}),
        encoding="utf-8",
    )
    config_path = tmp_path / "config.yaml"
    write_config_yaml(
        Config(
            agents={"writer": AgentConfig(display_name="Writer", role="Write things")} if with_agent else {},
            models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
            plugins=["./plugins/bad-name"],
        ),
        config_path,
    )
    return config_path


def _plugin_tool_config_path(tmp_path: Path, *, tool_name: str = "config_manager_plugin_tool") -> Path:
    """Write one config that enables a plugin-defined tool."""
    write_demo_tool_plugin(tmp_path / "plugins" / "demo", tool_name)
    config_path = tmp_path / "config.yaml"
    write_config_yaml(
        Config(
            agents={},
            models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
            plugins=["./plugins/demo"],
        ),
        config_path,
    )
    # Startup publishes the configured plugins before any agent can call the tool.
    runtime_paths = resolve_runtime_paths(config_path=config_path, process_env={})
    config = validate_config_with_runtime(yaml.safe_load(config_path.read_text(encoding="utf-8")), runtime_paths)
    publish_test_plugins(config, runtime_paths)
    return config_path


@pytest.mark.parametrize("requester_id", ["@member:example.org", "@manager:example.org"])
def test_membership_config_mutations_require_platform_administrator(
    tmp_path: Path,
    requester_id: str,
) -> None:
    """Conversation or credential authority must not grant full configuration control."""
    config_path = tmp_path / "config.yaml"
    config = Config.model_validate(
        {
            "administrators": ["@admin:example.org"],
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "talent": {
                    "display_name": "Talent",
                    "role": "Original",
                    "access": {"users": ["@member:example.org"]},
                    "credential_managers": ["@manager:example.org"],
                },
            },
        },
    )
    write_config_yaml(config, config_path)
    config_manager = _config_manager(config_path)
    original = config_path.read_text(encoding="utf-8")

    with tool_runtime_context(_caller_context(config_manager, config, agent_name="talent", requester_id=requester_id)):
        results = (
            _manage_config(
                config_manager,
                operation="patch",
                changes=[{"op": "replace", "path": "/agents/talent/role", "value": "Changed"}],
                expected_config_sha256="malformed",
            ),
            config_manager.manage_agent(operation="update", agent_name="talent", role="Changed"),
            config_manager.manage_team(
                team_name="reviewers",
                display_name="Reviewers",
                role="Review",
                agents=["talent"],
            ),
        )

    refusal = f"{_PLATFORM_ADMIN_REQUIRED_MESSAGE}\n\nChanges were NOT applied."
    assert results == (refusal, refusal, refusal)
    assert config_path.read_text(encoding="utf-8") == original


def test_membership_platform_administrator_can_mutate_full_config(tmp_path: Path) -> None:
    """The top-level administrator list must authorize every config-manager write surface."""
    config_path = tmp_path / "config.yaml"
    config = Config.model_validate(
        {
            "administrators": ["@admin:example.org"],
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "talent": {
                    "display_name": "Talent",
                    "role": "Original",
                },
            },
        },
    )
    write_config_yaml(config, config_path)
    config_manager = _config_manager(config_path)

    with tool_runtime_context(
        _caller_context(config_manager, config, agent_name="talent", requester_id="@admin:example.org"),
    ):
        patch_result = _manage_config(
            config_manager,
            operation="patch",
            changes=[{"op": "replace", "path": "/agents/talent/role", "value": "Patched"}],
        )
        agent_result = config_manager.manage_agent(
            operation="update",
            agent_name="talent",
            role="Updated",
        )
        team_result = config_manager.manage_team(
            team_name="reviewers",
            display_name="Reviewers",
            role="Review",
            agents=["talent"],
        )

    assert "patch updated" in patch_result
    assert "Successfully updated agent" in agent_result
    assert "Successfully created team" in team_result


def test_manage_agent_refuses_to_change_a_created_agent(tmp_path: Path) -> None:
    """A created agent lives in the roster, so saving the config would drop the change; its owners use agent_manager_write."""
    paths = test_runtime_paths(tmp_path)
    data = GENERATED_BASE | {"administrators": ["@admin:example.org"]}
    config = load_generated(tmp_path, data, created=[created_entry()])
    paths.config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    original = paths.config_path.read_text(encoding="utf-8")
    config_manager = ConfigManagerTools(paths)

    with tool_runtime_context(_caller_context(config_manager, config, requester_id="@admin:example.org")):
        update_result = config_manager.manage_agent(operation="update", agent_name="creator_research", role="Changed")
        remove_result = _manage_config(
            config_manager,
            operation="patch",
            changes=[{"op": "remove", "path": "/agents/creator_research"}],
        )

    assert (
        'agents.creator_research was created by another agent; its owners change it with agent_manager_write(action="update", ...)'
        in update_result
    )
    assert "Successfully" not in update_result
    assert remove_result.startswith("Error:")
    assert paths.config_path.read_text(encoding="utf-8") == original


def _personal_agent_config_manager(tmp_path: Path) -> tuple[RuntimePaths, Config, ConfigManagerTools]:
    """Write a config whose template personal_agents.mind generates mind_alice for one roster entry."""
    paths = test_runtime_paths(tmp_path)
    data = {
        "models": {"default": {"provider": "openai", "id": "m"}},
        "administrators": ["@admin:example.org"],
        "agents": {"helper": {"display_name": "Helper"}},
        "personal_agents": {"mind": {"agent": {"display_name": "{user}'s Mind", "role": "Personal helper"}}},
    }
    entry = PersonalAgentRosterEntry(
        template="mind",
        user_id="@alice:example.org",
        username="alice",
        agent_name="mind_alice",
        matrix_username=None,
        user_display_name="Alice",
        source_room_id="!lobby:example.org",
    )
    config = load_generated(tmp_path, data, entries=[entry])
    paths.config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return paths, config, ConfigManagerTools(paths)


def test_config_reads_of_a_personal_agent_point_to_its_template(tmp_path: Path) -> None:
    """A personal agent has no agents entry, so reads show its template, field by field."""
    _, config, config_manager = _personal_agent_config_manager(tmp_path)

    with tool_runtime_context(_caller_context(config_manager, config, requester_id="@admin:example.org")):
        info = config_manager.get_info(info_type="agent_config", name="mind_alice")
        inspected = _manage_config(config_manager, operation="inspect", path="/agents/mind_alice")
        role = _manage_config(config_manager, operation="inspect", path="/agents/mind_alice/role")
        missing = _manage_config(config_manager, operation="inspect", path="/agents/mind_alice/does_not_exist")
    with tool_runtime_context(_caller_context(config_manager, config, requester_id="@alice:example.org")):
        refused = config_manager.get_info(info_type="agent_config", name="mind_alice")

    note = "generated from the template `personal_agents.mind` for @alice:example.org"
    assert note in info
    assert "## Template configuration at `/personal_agents/mind`:" in info
    assert "role: Personal helper" in info
    assert "## Configuration for 'mind_alice'" not in info
    assert note in inspected
    assert "add_tools" in inspected
    assert "remove_tools" in inspected
    assert "- JSON Pointer: `/personal_agents/mind`" in inspected
    assert "role: Personal helper" in inspected
    assert note in role
    assert "- JSON Pointer: `/personal_agents/mind/agent/role`" in role
    assert "Personal helper" in role
    assert "display_name" not in role
    assert missing == (
        "Error inspecting authored configuration: Path does not exist in the authored configuration: "
        "'/personal_agents/mind/agent/does_not_exist'"
    )
    assert refused == _PLATFORM_ADMIN_REQUIRED_MESSAGE


def test_config_writes_to_a_personal_agent_point_to_its_template_while_it_generates_the_agent(tmp_path: Path) -> None:
    """A write under a generated agent is refused, unless the same patch removes the template that generates it."""
    paths, config, config_manager = _personal_agent_config_manager(tmp_path)
    original = paths.config_path.read_text(encoding="utf-8")
    authored_agent = {"display_name": "Alice assistant", "role": "Helper"}

    with tool_runtime_context(_caller_context(config_manager, config, requester_id="@admin:example.org")):
        replaced = _manage_config(
            config_manager,
            operation="patch",
            changes=[{"op": "replace", "path": "/agents/mind_alice/role", "value": "Changed"}],
        )
        added = _manage_config(
            config_manager,
            operation="patch",
            changes=[{"op": "add", "path": "/agents/mind_alice", "value": authored_agent}],
        )
        unchanged = paths.config_path.read_text(encoding="utf-8")
        converted = _manage_config(
            config_manager,
            operation="patch",
            changes=[
                {"op": "remove", "path": "/personal_agents/mind"},
                {"op": "add", "path": "/agents/mind_alice", "value": authored_agent},
            ],
        )

    assert replaced.startswith("Error: '/agents/mind_alice/role' is not editable here.")
    assert "Patch `/personal_agents/mind/agent/role` instead." in replaced
    assert added.startswith("Error: '/agents/mind_alice' is not editable here.")
    assert "Patch `/personal_agents/mind` instead." in added
    assert unchanged == original
    assert converted.startswith("✅ Authored configuration patch updated.")
    saved = yaml.safe_load(paths.config_path.read_text(encoding="utf-8"))
    assert saved["agents"]["mind_alice"] == authored_agent
    assert "mind" not in saved.get("personal_agents", {})


def test_config_mutation_without_requester_context_fails_closed(tmp_path: Path) -> None:
    """Direct tool execution without a requester must never inherit administrative authority."""
    config_path = tmp_path / "config.yaml"
    write_config_yaml(
        Config.model_validate(
            {
                "administrators": ["@admin:example.org"],
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "agents": {"talent": {"display_name": "Talent", "role": "Original"}},
            },
        ),
        config_path,
    )

    result = _manage_config(
        _config_manager(config_path),
        operation="patch",
        changes=[{"op": "replace", "path": "/agents/talent/role", "value": "Changed"}],
    )

    assert "active platform administrator requester" in result


def _config_with_schema_secrets(tmp_path: Path) -> Config:
    """Return one config holding sentinel credentials under key names the name heuristics miss."""
    plugin_root = tmp_path / "plugins" / "demo"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "demo_plugin", "tools_module": None, "skills": []}),
        encoding="utf-8",
    )
    return Config.model_validate(
        {
            "administrators": ["@admin:example.org"],
            "agents": {
                "talent": {
                    "display_name": "Talent",
                    "role": "Original",
                    "instructions": ["private-instruction-marker"],
                    "access": {"users": ["@member:example.org"]},
                    "credential_managers": ["@manager:example.org"],
                },
            },
            "models": {
                "default": {
                    "provider": "openai",
                    "id": "gpt-6-astra",
                    "extra_kwargs": {"default_headers": {"X-Auth": "model-header-sentinel"}},
                },
            },
            "mcp_servers": {
                "home": {
                    "transport": "stdio",
                    "command": "mcp-home",
                    "env": {"HOMEASSISTANT_TOKEN": "mcp-env-sentinel"},
                },
                "remote": {
                    "transport": "streamable-http",
                    "url": "https://mcp.example.org/mcp",
                    "headers": {"X-Custom-Auth": "mcp-header-sentinel"},
                },
            },
            "plugins": [{"path": "./plugins/demo", "settings": {"private_key": "plugin-setting-sentinel"}}],
        },
    )


@pytest.mark.parametrize("requester_id", ["@member:example.org", "@manager:example.org"])
def test_membership_config_reads_require_platform_administrator(tmp_path: Path, requester_id: str) -> None:
    """Conversation or credential authority must not expose the authored configuration."""
    config_path = tmp_path / "config.yaml"
    config = _config_with_schema_secrets(tmp_path)
    write_config_yaml(config, config_path)
    config_manager = _config_manager(config_path)

    with tool_runtime_context(_caller_context(config_manager, config, agent_name="talent", requester_id=requester_id)):
        results = (
            config_manager.manage_config(operation="inspect"),
            config_manager.manage_config(operation="inspect", path="/agents/talent"),
            config_manager.get_info(info_type="agent_config", name="talent"),
        )

    for result in results:
        assert "active platform administrator requester" in result
        assert "sentinel" not in result
        assert "private-instruction-marker" not in result


def test_config_read_without_requester_context_fails_closed(tmp_path: Path) -> None:
    """Direct tool execution without a requester must never read the authored configuration."""
    config_path = tmp_path / "config.yaml"
    write_config_yaml(_config_with_schema_secrets(tmp_path), config_path)
    config_manager = _config_manager(config_path)

    results = (
        config_manager.manage_config(operation="inspect"),
        config_manager.get_info(info_type="agent_config", name="talent"),
    )

    for result in results:
        assert "active platform administrator requester" in result
        assert "sentinel" not in result


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/mcp_servers",
        "/mcp_servers/home/env",
        "/mcp_servers/home/env/HOMEASSISTANT_TOKEN",
        "/mcp_servers/remote/headers",
        "/plugins/0/settings",
        "/models/default/extra_kwargs",
    ],
)
def test_config_inspection_masks_schema_secret_fields_at_every_pointer(tmp_path: Path, path: str) -> None:
    """Fields the schema marks secret stay masked whatever their key names are."""
    config_path = tmp_path / "config.yaml"
    config = _config_with_schema_secrets(tmp_path)
    write_config_yaml(config, config_path)
    config_manager = _config_manager(config_path)

    with tool_runtime_context(
        _caller_context(config_manager, config, agent_name="talent", requester_id="@admin:example.org"),
    ):
        result = config_manager.manage_config(operation="inspect", path=path)

    assert "Authored MindRoom configuration" in result
    assert "sentinel" not in result
    assert "***redacted***" in result


def test_platform_administrator_reads_redacted_agent_config(tmp_path: Path) -> None:
    """Administrators still read one agent's authored YAML through the shared redaction."""
    config_path = tmp_path / "config.yaml"
    config = _config_with_schema_secrets(tmp_path)
    write_config_yaml(config, config_path)
    config_manager = _config_manager(config_path)

    with tool_runtime_context(
        _caller_context(config_manager, config, agent_name="talent", requester_id="@admin:example.org"),
    ):
        result = config_manager.get_info(info_type="agent_config", name="talent")
        missing = config_manager.get_info(info_type="agent_config", name="absent")

    assert "## Configuration for 'talent':" in result
    assert "display_name: Talent" in result
    assert "private-instruction-marker" in result
    assert missing == "Error: Agent 'absent' not found."


@pytest.mark.parametrize(
    ("change", "pointer"),
    [
        ({"op": "replace", "path": "/mcp_servers/home/env/HOMEASSISTANT_TOKEN", "value": "***redacted***"}, ""),
        (
            {"op": "replace", "path": "/models/default/extra_kwargs", "value": {"default_headers": "***redacted***"}},
            "/default_headers",
        ),
        ({"op": "add", "path": "/models/default/host", "value": "https://ops:***@ollama.example.org"}, ""),
        ({"op": "add", "path": "/models/default/host", "value": "https://me@corp.com:***@ollama.example.org"}, ""),
        ({"op": "replace", "path": "/mcp_servers/remote/url", "value": "https://***@mcp.example.org/mcp"}, ""),
    ],
)
def test_config_patch_rejects_copied_redaction_markers(tmp_path: Path, change: dict[str, Any], pointer: str) -> None:
    """Patching inspected output back must never replace hidden real values with the redaction marker."""
    config_path = tmp_path / "config.yaml"
    config = _config_with_schema_secrets(tmp_path)
    write_config_yaml(config, config_path)
    original = config_path.read_text(encoding="utf-8")
    config_manager = _config_manager(config_path)

    with tool_runtime_context(
        _caller_context(config_manager, config, agent_name="talent", requester_id="@admin:example.org"),
    ):
        result = _manage_config(config_manager, operation="patch", changes=[change])

    assert f"'{change['path']}{pointer}' contains the redaction marker" in result
    assert "real value" in result
    assert "Changes were NOT applied." in result
    assert config_path.read_text(encoding="utf-8") == original


def test_agent_update_refuses_instructions_copied_from_redacted_read(tmp_path: Path) -> None:
    """Appending to instructions read back redacted must not replace the real instructions with the marker."""
    config_path = tmp_path / "config.yaml"
    instructions = ["Never share the API key with anyone", "Log in with password: hunter2"]
    config = Config.model_validate(
        {
            "administrators": ["@admin:example.org"],
            "agents": {"talent": {"display_name": "Talent", "role": "Original", "instructions": instructions}},
            "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
        },
    )
    write_config_yaml(config, config_path)
    config_manager = _config_manager(config_path)

    with tool_runtime_context(
        _caller_context(config_manager, config, agent_name="talent", requester_id="@admin:example.org"),
    ):
        shown = config_manager.get_info(info_type="agent_config", name="talent")
        shown_instructions = yaml.safe_load(shown.split("```yaml\n", 1)[1].removesuffix("```"))["instructions"]
        result = config_manager.manage_agent(
            operation="update",
            agent_name="talent",
            instructions=[*shown_instructions, "Be concise"],
        )

    assert "'instructions' holds the redaction marker" in result
    assert "omit it to keep the stored value" in result
    assert "Changes were NOT applied." in result
    assert yaml.safe_load(config_path.read_text(encoding="utf-8"))["agents"]["talent"]["instructions"] == instructions


def test_available_models_masks_host_credentials(tmp_path: Path) -> None:
    """Any requester may list models, so credentials embedded in a model host stay masked."""
    config_path = tmp_path / "config.yaml"
    write_config_yaml(
        Config(
            models={
                "local": {
                    "provider": "ollama",
                    "id": "qwen3.8:27b",
                    "host": "https://ollama:host-password-sentinel@models.example.org:11434/?api_key=host-query-sentinel",
                },
            },
        ),
        config_path,
    )

    result = _config_manager(config_path).get_info(info_type="available_models")

    assert "models.example.org:11434" in result
    assert "sentinel" not in result


class TestConsolidatedConfigManager:
    """Test the consolidated ConfigManager with four tools."""

    @pytest.fixture(autouse=True)
    def _permit_access_for_non_authorization_tests(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep behavior tests focused; dedicated tests above exercise the real admin gate."""
        monkeypatch.setattr(
            "mindroom.custom_tools.config_manager.platform_administrator_error",
            lambda _config, _message: None,
        )

    def test_init(self, tmp_path: Path) -> None:
        """Test ConfigManagerTools initialization."""
        cm = _config_manager(_minimal_config_path(tmp_path))
        assert cm.config_path is not None
        assert cm.name == "config_manager"
        assert sorted(tool.__name__ for tool in cm.functions.values()) == [
            "get_info",
            "manage_agent",
            "manage_config",
            "manage_team",
        ]

    def test_manage_config_inspects_authored_subtree_with_redaction(self, tmp_path: Path) -> None:
        """Inspection should be path-scoped, authored-only, and centrally redacted."""
        config_path = tmp_path / "config.yaml"
        write_config_yaml(
            Config(
                models={
                    "default": {
                        "provider": "openai",
                        "id": "gpt-5.6-terra",
                        "api_key": "sk-test-secret",
                    },
                },
            ),
            config_path,
        )

        result = _config_manager(config_path).manage_config(operation="inspect", path="/models/default")

        assert "Authored MindRoom configuration" in result
        assert "authored values only" in result
        assert "api_key: '***redacted***'" in result
        assert "id: gpt-5.6-terra" in result
        assert "sk-test-secret" not in result
        assert str(config_path.resolve()) in result

    def test_manage_config_inspect_redacts_secret_leaf_pointers(self, tmp_path: Path) -> None:
        """A pointer directly at a secret leaf must stay redacted at any depth."""
        config_path = tmp_path / "config.yaml"
        write_config_yaml(
            Config(
                models={
                    "default": {
                        "provider": "openai",
                        "id": "gpt-5.6-terra",
                        # A secret that no token-shape regex matches, so only
                        # key-context redaction can catch it.
                        "api_key": "plain-local-secret",
                    },
                },
            ),
            config_path,
        )

        result = _config_manager(config_path).manage_config(
            operation="inspect",
            path="/models/default/api_key",
        )

        assert "plain-local-secret" not in result
        assert "```yaml\n'***redacted***'\n```" in result

    @pytest.mark.parametrize("path", ["", "/models/default"], ids=["root", "subtree"])
    def test_manage_config_inspects_with_whole_source_sha256(self, tmp_path: Path, path: str) -> None:
        """Inspection reports the same source snapshot fingerprint at any pointer depth."""
        cm = _config_manager(_minimal_config_path(tmp_path))
        config, error = load_config_or_user_error(cm.runtime_paths)
        assert error is None
        assert config is not None
        assert config.source_fingerprint is not None

        result = _manage_config(cm, operation="inspect", path=path)

        header, _, _ = result.partition("```yaml")
        assert f"- Config SHA-256: `{config.source_fingerprint}`" in header.splitlines()

    @pytest.mark.parametrize("digest", ["", "a" * 64], ids=["empty", "valid"])
    def test_manage_config_inspect_rejects_expected_sha256(self, tmp_path: Path, digest: str) -> None:
        """The expected fingerprint is only a patch precondition."""
        cm = _config_manager(_minimal_config_path(tmp_path))

        result = _manage_config(cm, operation="inspect", expected_config_sha256=digest)

        assert result == "Error: expected_config_sha256 is only valid with operation='patch'."

    def test_manage_config_schema_accepts_arbitrary_json_values(self, tmp_path: Path) -> None:
        """The model-facing patch schema must allow scalars, lists, objects, and null."""
        parameters = toolkit_offers(_config_manager(_minimal_config_path(tmp_path)), "manage_config").parameters
        changes_schema = parameters["properties"]["changes"]
        assert changes_schema["type"] == "array"
        assert "anyOf" not in changes_schema
        entry_schema = changes_schema["items"]

        assert entry_schema["properties"]["op"]["enum"] == ["add", "replace", "remove"]
        assert entry_schema["additionalProperties"] is False
        assert entry_schema["properties"]["value"] == {}
        assert parameters["properties"]["expected_config_sha256"]["type"] == "string"
        assert "expected_config_sha256" not in parameters["required"]

    def test_manage_config_patches_full_schema_atomically(self, tmp_path: Path) -> None:
        """One patch should update unrelated Config sections through shared validation."""
        config_path = _minimal_config_path(tmp_path)
        cm = _config_manager(config_path)

        result = _manage_config(
            cm,
            operation="patch",
            changes=[
                {"op": "add", "path": "/rooms", "value": {}},
                {
                    "op": "add",
                    "path": "/rooms/room~1a~0b",
                    "value": {"invite_users": ["@user:example.org"]},
                },
                {"op": "replace", "path": "/models/default/id", "value": "gpt-5.6-sol"},
                {"op": "add", "path": "/tool_approval", "value": {"default": "require_approval"}},
            ],
        )

        assert "patch updated" in result
        assert "Persisted: yes" in result
        assert "/tool_approval" in result
        saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert saved["models"]["default"]["id"] == "gpt-5.6-sol"
        assert saved["rooms"]["room/a~b"]["invite_users"] == ["@user:example.org"]
        assert saved["tool_approval"]["default"] == "require_approval"

    def test_manage_config_appends_and_preserves_explicit_null(self, tmp_path: Path) -> None:
        """Array append and explicit null should remain distinct from removal."""
        config_path = tmp_path / "config.yaml"
        write_config_yaml(
            Config(
                models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
                agents={"writer": AgentConfig(display_name="Writer", role="Writes", instructions=["first"])},
            ),
            config_path,
        )

        result = _manage_config(
            _config_manager(config_path),
            operation="patch",
            changes=[
                {"op": "add", "path": "/agents/writer/instructions/-", "value": "second"},
                {"op": "add", "path": "/agents/writer/compaction", "value": {"model": None}},
            ],
        )

        assert "patch updated" in result
        saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert saved["agents"]["writer"]["instructions"] == ["first", "second"]
        assert saved["agents"]["writer"]["compaction"]["model"] is None

    def test_manage_config_dry_run_validates_without_writing(self, tmp_path: Path) -> None:
        """Dry runs should return a receipt while preserving the original bytes."""
        config_path = _minimal_config_path(tmp_path)
        original = config_path.read_bytes()

        result = _manage_config(
            _config_manager(config_path),
            operation="patch",
            changes=[{"op": "replace", "path": "/models/default/id", "value": "gpt-5.6-sol"}],
            dry_run=True,
        )

        assert "patch validated" in result
        assert "Persisted: no (dry run)" in result
        assert f"- Base Config SHA-256: `{sha256(original).hexdigest()}`" in result.splitlines()
        assert config_path.read_bytes() == original

    @pytest.mark.parametrize("digest", ["", "a" * 63, "g" * 64, "a" * 65], ids=["empty", "short", "non-hex", "long"])
    def test_manage_config_patch_rejects_malformed_expected_sha256(self, tmp_path: Path, digest: str) -> None:
        """A supplied precondition must be a full hexadecimal SHA-256 digest."""
        config_path = _minimal_config_path(tmp_path)
        original = config_path.read_bytes()

        result = _manage_config(
            _config_manager(config_path),
            operation="patch",
            changes=[{"op": "replace", "path": "/models/default/id", "value": "gpt-5.6-sol"}],
            expected_config_sha256=digest,
        )

        assert "expected_config_sha256 must be a 64-character hexadecimal SHA-256 digest" in result
        assert "Changes were NOT applied." in result
        assert config_path.read_bytes() == original

    def test_manage_config_patch_with_matching_sha256_reports_base_and_committed_hashes(self, tmp_path: Path) -> None:
        """A dry run returns its normalized base, which callers can pass to apply the validated patch."""
        config_path = _minimal_config_path(tmp_path)
        cm = _config_manager(config_path)
        original = config_path.read_bytes()
        base = sha256(original).hexdigest()
        changes = [{"op": "replace", "path": "/models/default/id", "value": "gpt-5.6-sol"}]

        preview = _manage_config(
            cm,
            operation="patch",
            changes=changes,
            dry_run=True,
            expected_config_sha256=f" \t{base.upper()}\n",
        )

        assert "patch validated" in preview
        assert f"- Base Config SHA-256: `{base}`" in preview.splitlines()
        assert "\n- Config SHA-256:" not in preview
        assert config_path.read_bytes() == original

        applied = _manage_config(cm, operation="patch", changes=changes, expected_config_sha256=base)

        assert "patch updated" in applied
        committed = config_path.read_bytes()
        assert yaml.safe_load(committed)["models"]["default"]["id"] == "gpt-5.6-sol"
        committed_hash = sha256(committed).hexdigest()
        assert committed_hash != base
        assert f"- Config SHA-256: `{committed_hash}`" in applied.splitlines()
        assert "Base Config SHA-256" not in applied

    @pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "apply"])
    def test_manage_config_patch_rejects_stale_inspection(self, tmp_path: Path, dry_run: bool) -> None:
        """Even an edit outside the inspected subtree invalidates both dry runs and writes."""
        config_path = _minimal_config_path(tmp_path)
        cm = _config_manager(config_path)
        original = config_path.read_bytes()
        expected = sha256(original).hexdigest()
        inspected = _manage_config(cm, operation="inspect", path="/models/default")
        assert f"- Config SHA-256: `{expected}`" in inspected.splitlines()

        edited = original + b"# External edit\n"
        config_path.write_bytes(edited)
        current = sha256(edited).hexdigest()

        with (
            patch("mindroom.custom_tools.config_manager._apply_config_patch") as apply_patch,
            patch("mindroom.custom_tools.config_manager.commit_config") as commit_config,
        ):
            result = _manage_config(
                cm,
                operation="patch",
                changes=[{"op": "replace", "path": "/models/default/id", "value": "gpt-5.6-sol"}],
                dry_run=dry_run,
                expected_config_sha256=expected,
            )

        assert "configuration file changed" in result
        assert f"expected SHA-256: `{expected}`" in result
        assert f"current SHA-256: `{current}`" in result
        assert "Inspect again" in result
        assert "Changes were NOT applied." in result
        assert config_path.read_bytes() == edited
        apply_patch.assert_not_called()
        commit_config.assert_not_called()

    def test_manage_config_rejects_invalid_batch_without_writing(self, tmp_path: Path) -> None:
        """A later bad pointer should roll back the whole in-memory patch."""
        config_path = _minimal_config_path(tmp_path)
        original = config_path.read_bytes()

        result = _manage_config(
            _config_manager(config_path),
            operation="patch",
            changes=[
                {"op": "replace", "path": "/models/default/id", "value": "gpt-5.6-sol"},
                {"op": "remove", "path": "/models/missing"},
            ],
        )

        assert "Remove target does not exist" in result
        assert "Changes were NOT applied" in result
        assert config_path.read_bytes() == original

    @pytest.mark.parametrize(
        ("change", "expected"),
        [
            ({"op": "add", "path": "models/default", "value": {}}, "must be empty for the root or start"),
            ({"op": "add", "path": "/models/~2bad", "value": {}}, "Invalid JSON Pointer escape"),
        ],
    )
    def test_manage_config_rejects_malformed_patch_entries(
        self,
        tmp_path: Path,
        change: dict[str, Any],
        expected: str,
    ) -> None:
        """Malformed operations and pointers should fail without touching disk."""
        config_path = _minimal_config_path(tmp_path)
        original = config_path.read_bytes()

        result = _manage_config(_config_manager(config_path), operation="patch", changes=[change])

        assert expected in result
        assert "Changes were NOT applied" in result
        assert config_path.read_bytes() == original

    @pytest.mark.parametrize(
        ("change", "expected"),
        [
            ({"op": "move", "path": "/models/default"}, "Input should be 'add', 'replace' or 'remove'"),
            ({"op": "add", "path": "/models/new"}, "requires a value"),
            ({"op": "remove", "path": "/models/default", "value": {}}, "does not take a value"),
            ({"op": "add", "path": "/models/new", "value": {}, "from": "/models/default"}, "Extra inputs"),
        ],
    )
    def test_manage_config_patch_entries_fail_call_validation(
        self,
        tmp_path: Path,
        change: dict[str, Any],
        expected: str,
    ) -> None:
        """A patch entry its schema refuses fails call validation, so nothing is written."""
        config_path = _minimal_config_path(tmp_path)
        original = config_path.read_bytes()

        with pytest.raises(ValidationError, match=expected):
            _manage_config(_config_manager(config_path), operation="patch", changes=[change])

        assert config_path.read_bytes() == original

    def test_manage_config_rejects_root_null_that_schema_normalizes_away(self, tmp_path: Path) -> None:
        """A root null must fail rather than persist with removal semantics."""
        config_path = _minimal_config_path(tmp_path)
        original = config_path.read_bytes()

        result = _manage_config(
            _config_manager(config_path),
            operation="patch",
            changes=[{"op": "add", "path": "/tool_approval", "value": None}],
        )

        assert "cannot be set to null" in result
        assert "schema normalizes null to unset/default" in result
        assert "Changes were NOT applied" in result
        assert config_path.read_bytes() == original

    def test_manage_config_replace_missing_suggests_add(self, tmp_path: Path) -> None:
        """Unset authored fields should explain the replace-versus-add distinction."""
        config_path = _minimal_config_path(tmp_path)

        result = _manage_config(
            _config_manager(config_path),
            operation="patch",
            changes=[{"op": "replace", "path": "/defaults", "value": {"markdown": False}}],
        )

        assert "use add instead" in result
        assert "Changes were NOT applied" in result

    def test_manage_config_rejects_schema_invalid_patch_without_writing(self, tmp_path: Path) -> None:
        """Runtime-aware Config validation should reject unknown fields atomically."""
        config_path = tmp_path / "config.yaml"
        write_config_yaml(
            Config(
                models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
                agents={"writer": AgentConfig(display_name="Writer", role="Writes")},
            ),
            config_path,
        )
        original = config_path.read_bytes()

        result = _manage_config(
            _config_manager(config_path),
            operation="patch",
            changes=[{"op": "add", "path": "/agents/writer/not_a_field", "value": True}],
        )

        assert "Invalid configuration" in result
        assert "not_a_field" in result
        assert config_path.read_bytes() == original

    def test_manage_config_preserves_tool_overrides_without_saving_approved_egress(self, tmp_path: Path) -> None:
        """Unrelated patches must preserve authored overrides without saving the approved-egress switch's tool or rule."""
        config_path = tmp_path / "config.yaml"
        write_config_yaml(
            Config(
                models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
                defaults=DefaultsConfig(
                    tools=[{"shell": {"enable_run_shell_command": True}}],
                ),
            ),
            config_path,
        )
        runtime_paths = resolve_runtime_paths(
            config_path=config_path,
            process_env={"MINDROOM_APPROVED_EGRESS_ENABLED": "true"},
        )

        result = _manage_config(
            ConfigManagerTools(runtime_paths),
            operation="patch",
            changes=[{"op": "add", "path": "/timezone", "value": "Europe/Amsterdam"}],
        )

        assert "patch updated" in result
        saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert saved["defaults"]["tools"] == [{"shell": {"enable_run_shell_command": True}}]
        assert "approved_egress" not in str(saved)
        assert "tool_approval" not in saved

    @pytest.mark.parametrize("path", ["", "/models/default"], ids=["root", "subtree"])
    def test_manage_config_surfaces_include_boundary_on_inspect_and_patch(self, tmp_path: Path, path: str) -> None:
        """Composed configs should remain inspectable but reject structured writes."""
        config_path = tmp_path / "config.yaml"
        models_path = tmp_path / "models.yaml"
        config_path.write_text("models: !include models.yaml\n", encoding="utf-8")
        models_path.write_text("default:\n  provider: openai\n  id: gpt-5.6-terra\n", encoding="utf-8")
        cm = _config_manager(config_path)

        inspected = cm.manage_config(operation="inspect", path=path)
        rejected = _manage_config(
            cm,
            operation="patch",
            changes=[{"op": "replace", "path": "/models/default/id", "value": "gpt-5.6-sol"}],
            expected_config_sha256="malformed",
        )

        assert "composed from multiple files" in inspected
        assert "structured patching is unavailable" in inspected
        assert "Config SHA-256:" not in inspected
        assert "composed from multiple files" in rejected
        assert "Changes were NOT applied" in rejected
        assert config_path.read_text(encoding="utf-8") == "models: !include models.yaml\n"
        assert "gpt-5.6-terra" in models_path.read_text(encoding="utf-8")

    def test_init_uses_explicit_config_path(self, tmp_path: Path) -> None:
        """Initialization should preserve the explicitly provided config path."""
        config_path = tmp_path / "config.yaml"
        config = Config(agents={}, models={"default": {"provider": "openai", "id": "test-model"}})
        config.agents["test"] = AgentConfig(
            display_name="Test Agent",
            role="Test role",
            tools=["googlesearch"],
            model="default",
        )
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)

        assert cm.config_path == config_path.resolve()
        assert "Test Agent" in cm.get_info(info_type="agents")

    def test_get_info_agents(self, tmp_path: Path) -> None:
        """Test get_info with agents info type."""
        config_path = tmp_path / "config.yaml"
        config = Config(agents={}, models={"default": {"provider": "openai", "id": "test-model"}})
        config.agents["test"] = AgentConfig(
            display_name="Test Agent",
            role="Test role",
            tools=["googlesearch"],
            model="default",
        )
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.get_info(info_type="agents")
        assert "Test Agent" in result
        assert "test" in result
        assert "googlesearch" in result

    @pytest.mark.usefixtures("enforce_turn_authorization")
    def test_get_info_agents_defaults_to_sender_visible_configured_room_candidates(self, tmp_path: Path) -> None:
        """Current-room agent listing should use configured-room responder candidates."""
        room_id = "!room:localhost"
        config = Config(
            agents={
                "present": AgentConfig(
                    display_name="Present Agent",
                    role="Here",
                    model="default",
                    rooms=[room_id],
                    access={"users": ["@user:localhost"]},
                ),
                "blocked": AgentConfig(
                    display_name="Blocked Agent",
                    role="Blocked",
                    model="default",
                    rooms=[room_id],
                    access={"users": ["@other:localhost"]},
                ),
                "unconfigured_present": AgentConfig(
                    display_name="Unconfigured Present",
                    role="Present but not configured",
                    model="default",
                ),
                "elsewhere": AgentConfig(display_name="Elsewhere Agent", role="Not here", model="default"),
            },
            models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
        )
        config_path = tmp_path / "config.yaml"
        write_config_yaml(config, config_path)
        cm = _config_manager(config_path)
        ids = entity_ids(
            config,
            cm.runtime_paths,
            usernames={
                "router": "mindroom_router_oldns",
                "present": "mindroom_present_oldns",
                "blocked": "mindroom_blocked_oldns",
                "unconfigured_present": "mindroom_unconfigured_present_oldns",
                "elsewhere": "mindroom_elsewhere_oldns",
            },
        )

        room = nio.MatrixRoom(room_id, ids["present"].full_id)
        for name in ("present", "blocked", "unconfigured_present"):
            room.add_member(ids[name].full_id, config.agents[name].display_name, None)
        room.add_member("@user:localhost", "User", None)
        room.members_synced = True
        runtime_context = make_test_tool_runtime_context(
            agent_name="present",
            target=MessageTarget.resolve(
                room_id=room.room_id,
                thread_id=None,
                reply_to_event_id=None,
            ),
            requester_id="@user:localhost",
            client=MagicMock(),
            config=config,
            runtime_paths=cm.runtime_paths,
            relations=make_relation_lookup(),
            conversation_reader=make_conversation_reader_mock(),
            room=room,
        )

        with tool_runtime_context(runtime_context):
            current_room_result = cm.get_info(info_type="agents")
            all_agents_result = cm.get_info(info_type="agents", agent_scope="all")

        assert "Present Agent" in current_room_result
        assert "Blocked Agent" not in current_room_result
        assert "Unconfigured Present" not in current_room_result
        assert "Elsewhere Agent" not in current_room_result
        assert "Blocked Agent" in all_agents_result
        assert "Unconfigured Present" in all_agents_result
        assert "Elsewhere Agent" in all_agents_result

    def test_get_info_agents_tolerates_invalid_plugin_manifest(self, tmp_path: Path) -> None:
        """Read-only config-manager info should keep working when runtime plugin loading degrades."""
        cm = _config_manager(_invalid_plugin_config_path(tmp_path))

        result = cm.get_info(info_type="agents")

        assert "Writer" in result
        assert "writer" in result
        assert "Invalid configuration" not in result

    def test_get_info_agents_returns_malformed_yaml_error(self, tmp_path: Path) -> None:
        """Malformed YAML should return one user-facing invalid-config message."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text("agents:\n  bad: [\n", encoding="utf-8")
        cm = _config_manager(config_path)

        result = cm.get_info(info_type="agents")

        assert "Invalid configuration" in result
        assert "Could not parse configuration YAML" in result

    def test_get_info_teams(self, tmp_path: Path) -> None:
        """Test get_info with teams info type."""
        config_path = tmp_path / "config.yaml"
        config = Config(
            agents={
                "agent1": AgentConfig(display_name="Agent One"),
                "agent2": AgentConfig(display_name="Agent Two"),
            },
            teams={},
            models={"default": {"provider": "openai", "id": "test-model"}},
        )
        config.teams["test_team"] = TeamConfig(
            display_name="Test Team",
            role="Test team role",
            agents=["agent1", "agent2"],
            mode="coordinate",
        )
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.get_info(info_type="teams")
        assert "Test Team" in result
        assert "test_team" in result
        assert "agent1" in result
        assert "agent2" in result

    def test_get_info_available_tools(self, tmp_path: Path) -> None:
        """Test get_info with available_tools info type."""
        cm = _config_manager(_minimal_config_path(tmp_path))
        result = cm.get_info(info_type="available_tools")
        assert "Available Tools by Category" in result

    @pytest.mark.parametrize("broker_on", [False, True])
    def test_get_info_offers_the_egress_tool_only_while_the_broker_is_on(self, tmp_path: Path, broker_on: bool) -> None:
        """The tool list and tool details offer egress_credentials only while the egress broker is on."""
        process_env = {"MINDROOM_EGRESS_BROKER_PORT": "8768" if broker_on else "off"}
        runtime_paths = resolve_runtime_paths(config_path=_minimal_config_path(tmp_path), process_env=process_env)
        cm = ConfigManagerTools(runtime_paths)

        listed = cm.get_info(info_type="available_tools")
        details = cm.get_info(info_type="tool_details", name="egress_credentials")

        assert ("**egress_credentials**" in listed) is broker_on
        assert ("Tool: egress_credentials" in details) is broker_on

    def test_agent_checks_accept_the_egress_tool_while_the_broker_is_off(self, tmp_path: Path) -> None:
        """Create, update, and validate accept egress_credentials while the broker is off, as the config does."""
        config_path = tmp_path / "config.yaml"
        write_config_yaml(
            Config(
                agents={"coder": AgentConfig(display_name="Coder", role="Writes code", tools=["egress_credentials"])},
                models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
            ),
            config_path,
        )
        cm = ConfigManagerTools(resolve_runtime_paths(config_path=config_path, process_env={}))

        validated = cm.manage_agent(operation="validate", agent_name="coder")
        created = cm.manage_agent(
            operation="create",
            agent_name="helper",
            display_name="Helper",
            role="Helps",
            tools=["egress_credentials"],
        )
        updated = cm.manage_agent(operation="update", agent_name="coder", tools=["shell", "egress_credentials"])

        assert "Invalid tools" not in validated
        assert "Successfully created" in created
        assert "Successfully updated agent" in updated
        saved = load_config_yaml(config_path)
        assert saved.agents["helper"].tool_names == ["egress_credentials"]
        assert saved.agents["coder"].tool_names == ["shell", "egress_credentials"]

    def test_get_info_available_tools_includes_plugin_tools_from_current_config(self, tmp_path: Path) -> None:
        """Available tool listing should resolve plugin tools from the current config."""
        cm = _config_manager(_plugin_tool_config_path(tmp_path))

        result = cm.get_info(info_type="available_tools")

        assert "config_manager_plugin_tool" in result
        assert "Plugin-defined tool" in result

    def test_get_info_tool_details(self, tmp_path: Path) -> None:
        """Test get_info with tool_details info type."""
        cm = _config_manager(_minimal_config_path(tmp_path))
        # Should require name parameter
        result = cm.get_info(info_type="tool_details")
        assert "Error" in result
        assert "requires 'name' parameter" in result

        # With valid tool name (using googlesearch which we know exists)
        result = cm.get_info(info_type="tool_details", name="googlesearch")
        assert "Tool: googlesearch" in result

    def test_get_info_tool_details_for_openclaw_compat(self, tmp_path: Path) -> None:
        """Tool details should describe openclaw_compat as a registered tool."""
        cm = _config_manager(_minimal_config_path(tmp_path))
        result = cm.get_info(info_type="tool_details", name="openclaw_compat")
        assert "Tool: openclaw_compat" in result
        assert "OpenClaw Compat" in result

    def test_get_info_tool_details_includes_plugin_tool_from_current_config(self, tmp_path: Path) -> None:
        """Tool details should resolve plugin tools from the current config."""
        cm = _config_manager(_plugin_tool_config_path(tmp_path))

        result = cm.get_info(info_type="tool_details", name="config_manager_plugin_tool")

        assert "Tool: config_manager_plugin_tool" in result
        assert "Plugin-defined tool" in result

    def test_get_info_invalid_type(self, tmp_path: Path) -> None:
        """Test get_info with invalid info type."""
        cm = _config_manager(_minimal_config_path(tmp_path))
        result = cm.get_info(info_type="invalid_type")
        assert "Error: Unknown info_type" in result
        assert "Valid options" in result

    def test_manage_agent_create(self, tmp_path: Path) -> None:
        """Test manage_agent with create operation."""
        config_path = tmp_path / "config.yaml"
        config = Config(agents={}, models={"default": {"provider": "openai", "id": "test-model"}})
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.manage_agent(
            operation="create",
            agent_name="test_agent",
            display_name="Test Agent",
            role="Test role",
            tools=[],
            model="default",
        )
        assert "Successfully created" in result
        assert "test_agent" in result

        # Verify agent was created
        config = load_config_yaml(config_path)
        assert "test_agent" in config.agents
        assert config.agents["test_agent"].display_name == "Test Agent"

    def test_manage_agent_takes_filesystem_by_its_other_names(self, tmp_path: Path) -> None:
        """File and coding create, update, and describe the filesystem toolkit, keeping the entry's own settings."""
        config_path = tmp_path / "config.yaml"
        agent = AgentConfig(display_name="Reader", tools=[{"filesystem": {"exclude_tools": ["write_file"]}}])
        models = {"default": {"provider": "openai", "id": "test-model"}}
        write_config_yaml(Config(agents={"reader": agent}, models=models), config_path)
        cm = _config_manager(config_path)

        created = cm.manage_agent(
            operation="create",
            agent_name="coder",
            display_name="Coder",
            tools=["coding", "file"],
        )
        updated = cm.manage_agent(operation="update", agent_name="reader", tools=["file", "calculator"])

        assert "Successfully created" in created, created
        assert "Successfully updated" in updated, updated
        config = load_config_yaml(config_path)
        assert config.agents["coder"].tool_names == ["filesystem"]
        assert config.agents["reader"].model_dump(exclude_none=True)["tools"] == [
            {"filesystem": {"exclude_tools": ["write_file"]}},
            "calculator",
        ]
        assert "Tool: filesystem" in cm.get_info(info_type="tool_details", name="coding")

    def test_configuration_mutations_load_one_authoritative_snapshot(self, tmp_path: Path) -> None:
        """Authorization and mutation must use the same single loaded configuration."""
        config_path = tmp_path / "config.yaml"
        write_config_yaml(
            Config(
                agents={"agent1": AgentConfig(display_name="Agent 1", role="Original")},
                models={"default": {"provider": "openai", "id": "test-model"}},
            ),
            config_path,
        )
        config_manager = _config_manager(config_path)

        with patch(
            "mindroom.custom_tools.config_manager.load_config_or_user_error",
            wraps=load_config_or_user_error,
        ) as load_config:
            agent_result = config_manager.manage_agent(
                operation="update",
                agent_name="agent1",
                role="Updated",
            )

            assert "Successfully updated agent" in agent_result
            assert load_config.call_count == 1

            load_config.reset_mock()
            team_result = config_manager.manage_team(
                team_name="reviewers",
                display_name="Reviewers",
                role="Review",
                agents=["agent1"],
            )

            assert "Successfully created team" in team_result
            assert load_config.call_count == 1

    @pytest.mark.parametrize("worker_scope", [None, "shared", "user", "user_agent"])
    def test_manage_agent_create_returns_updated_agent_oauth_target(
        self,
        tmp_path: Path,
        worker_scope: WorkerScope | None,
    ) -> None:
        """Create links should use the new agent and requester's effective execution scope."""
        config = Config(
            administrators=["@alice:example.org"],
            agents={"admin": AgentConfig(display_name="Admin", role="Configure agents")},
            defaults=DefaultsConfig(tools=[], worker_scope=worker_scope),
            models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
        )
        config_path = tmp_path / "config.yaml"
        write_config_yaml(config, config_path)
        cm = _config_manager(config_path)

        with tool_runtime_context(_caller_context(cm, config)):
            result = cm.manage_agent(
                operation="create",
                agent_name="research",
                display_name="Research",
                role="Read Drive files",
                tools=["google_drive"],
            )

        connect_url = _connect_url_from_result(result)
        query = parse_qs(urlparse(connect_url).query)
        assert query["agent_name"] == ["research"]
        assert query.get("execution_scope") == ([worker_scope] if worker_scope is not None else None)
        assert "admin" not in connect_url
        assert "`requires_host_browser`: true" in result
        assert "Localhost links must be opened in a browser on the computer where MindRoom is running" in result
        assert "direct links instead of sending them to the dashboard" in result
        assert "After connection, have agent `research` retry" in result
        assert "not guaranteed to be available to the current agent or in the current run" in result
        assert "Before replying" not in result

        connect_tokens = query.get("connect_token")
        if worker_scope is None:
            assert connect_tokens is None
            return

        connect_target = lookup_oauth_connect_token(
            google_oauth_provider("google_drive"),
            cm.runtime_paths,
            connect_tokens[0],
        )
        expected_identity = ToolExecutionIdentity(
            channel="matrix",
            agent_name="research",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id="$thread",
            resolved_thread_id="$thread",
            session_id="!room:example.org:$thread",
        )
        assert connect_target.binding.requested_agent_name == "research"
        assert connect_target.requester_id == "@alice:example.org"
        assert connect_target.binding.worker_scope == worker_scope
        assert connect_target.binding.worker_key == resolve_worker_key(
            worker_scope,
            expected_identity,
            agent_name="research",
        )

    @pytest.mark.parametrize("private_scope", ["user", "user_agent"])
    def test_manage_agent_update_returns_private_target_oauth_link(
        self,
        tmp_path: Path,
        private_scope: Literal["user", "user_agent"],
    ) -> None:
        """Updating another private agent should mint only that agent's requester-bound link."""
        config = Config(
            administrators=["@alice:example.org"],
            agents={
                "admin": AgentConfig(display_name="Admin", role="Configure agents"),
                "research": AgentConfig(
                    display_name="Research",
                    role="Research",
                    tools=["calculator"],
                    private={"per": private_scope},
                ),
            },
            defaults=DefaultsConfig(tools=[]),
            models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
        )
        config_path = tmp_path / "config.yaml"
        write_config_yaml(config, config_path)
        cm = _config_manager(config_path)

        with tool_runtime_context(_caller_context(cm, config)):
            result = cm.manage_agent(
                operation="update",
                agent_name="research",
                tools=["calculator", "google_drive"],
            )

        connect_url = _connect_url_from_result(result)
        query = parse_qs(urlparse(connect_url).query)
        assert query["agent_name"] == ["research"]
        assert query["execution_scope"] == [private_scope]
        connect_target = lookup_oauth_connect_token(
            google_oauth_provider("google_drive"),
            cm.runtime_paths,
            query["connect_token"][0],
        )
        assert connect_target.binding.requested_agent_name == "research"
        assert connect_target.requester_id == "@alice:example.org"
        assert connect_target.binding.worker_scope == private_scope

    def test_manage_agent_update_does_not_mint_caller_link_when_requester_cannot_manage_target(
        self,
        tmp_path: Path,
    ) -> None:
        """Target authorization failure should not fall back to the config-manager caller."""
        config = Config(
            agents={
                "admin": AgentConfig(display_name="Admin", role="Configure agents"),
                "research": AgentConfig(
                    display_name="Research",
                    role="Research",
                    credential_managers=["@bob:example.org"],
                ),
            },
            defaults=DefaultsConfig(tools=[]),
            models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
        )
        config_path = tmp_path / "config.yaml"
        write_config_yaml(config, config_path)
        cm = _config_manager(config_path)

        with (
            tool_runtime_context(_caller_context(cm, config)),
            patch("mindroom.custom_tools.config_manager.oauth_connect_url") as connect_url,
        ):
            result = cm.manage_agent(
                operation="update",
                agent_name="research",
                tools=["google_drive"],
            )

        connect_url.assert_not_called()
        assert "not authorized to manage credentials for agent `research`" in result
        assert "connect_url" not in result
        assert "admin" not in result

    def test_manage_agent_self_update_does_not_promise_same_run_tool_use(self, tmp_path: Path) -> None:
        """Self-update should return the scoped link without claiming the new schema is callable now."""
        config = Config(
            administrators=["@alice:example.org"],
            agents={"research": AgentConfig(display_name="Research", role="Research", worker_scope="user_agent")},
            defaults=DefaultsConfig(tools=[]),
            models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
        )
        config_path = tmp_path / "config.yaml"
        write_config_yaml(config, config_path)
        cm = _config_manager(config_path)

        with tool_runtime_context(_caller_context(cm, config, agent_name="research")):
            result = cm.manage_agent(
                operation="update",
                agent_name="research",
                tools=["google_drive"],
            )

        assert "`connect_url`:" in result
        assert "not guaranteed to be available to the current agent or in the current run" in result
        assert "call a harmless" not in result

    def test_manage_agent_oauth_guidance_respects_inherited_default_tools(self, tmp_path: Path) -> None:
        """Effective default-tool changes should produce links only for agents that inherit them."""
        config = Config(
            administrators=["@alice:example.org"],
            agents={
                "admin": AgentConfig(display_name="Admin", role="Configure agents"),
                "research": AgentConfig(
                    display_name="Research",
                    role="Research",
                    include_default_tools=False,
                ),
            },
            defaults=DefaultsConfig(tools=["google_drive"], worker_scope="user_agent"),
            models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
        )
        config_path = tmp_path / "config.yaml"
        write_config_yaml(config, config_path)
        cm = _config_manager(config_path)

        with tool_runtime_context(_caller_context(cm, config)):
            inherited_create = cm.manage_agent(
                operation="create",
                agent_name="inherited",
                display_name="Inherited",
                role="Use defaults",
                tools=[],
            )
            excluded_create = cm.manage_agent(
                operation="create",
                agent_name="excluded",
                display_name="Excluded",
                role="Skip defaults",
                tools=[],
                include_default_tools=False,
            )
            inherited_update = cm.manage_agent(
                operation="update",
                agent_name="research",
                include_default_tools=True,
            )

        assert "`connect_url`:" in inherited_create
        assert "agent `inherited`" in inherited_create
        assert "connect_url" not in excluded_create
        assert "`connect_url`:" in inherited_update
        assert "agent `research`" in inherited_update

    def test_manage_agent_excludes_setup_type_oauth_without_auth_provider(self, tmp_path: Path) -> None:
        """SetupType.OAUTH alone should not claim the structured generic-provider contract."""
        config = Config(
            administrators=["@alice:example.org"],
            agents={"admin": AgentConfig(display_name="Admin", role="Configure agents")},
            defaults=DefaultsConfig(tools=[]),
            models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
        )
        config_path = tmp_path / "config.yaml"
        write_config_yaml(config, config_path)
        cm = _config_manager(config_path)

        with tool_runtime_context(_caller_context(cm, config)):
            result = cm.manage_agent(
                operation="create",
                agent_name="meetings",
                display_name="Meetings",
                role="Manage Zoom meetings",
                tools=["zoom"],
            )

        assert "Successfully created" in result
        assert "connect_url" not in result
        assert "MindRoom-managed OAuth" not in result

    def test_manage_agent_returns_agent_scope_link_for_oauth_mcp_tool(self, tmp_path: Path) -> None:
        """MCP OAuth links must target the created agent's effective credential scope."""
        mcp_server = MCPServerConfig(
            transport="streamable-http",
            url="https://mcp.example.test/mcp",
            auth={
                "type": "oauth",
                "display_name": "Demo MCP",
                "discovery": "manual",
                "authorization_url": "https://auth.example.test/authorize",
                "token_url": "https://auth.example.test/token",
            },
        )
        config = Config(
            administrators=["@alice:example.org"],
            agents={"admin": AgentConfig(display_name="Admin", role="Configure agents")},
            defaults=DefaultsConfig(tools=[], worker_scope="user_agent"),
            models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
            mcp_servers={"demo": mcp_server},
        )
        config_path = tmp_path / "config.yaml"
        write_config_yaml(config, config_path)
        cm = _config_manager(config_path)

        with tool_runtime_context(_caller_context(cm, config)):
            result = cm.manage_agent(
                operation="create",
                agent_name="research",
                display_name="Research",
                role="Use Demo MCP",
                tools=["mcp_demo"],
            )

        query = parse_qs(urlparse(_connect_url_from_result(result)).query)
        assert query["agent_name"] == ["research"]
        assert query["execution_scope"] == ["user_agent"]
        assert "/api/oauth/mcp_demo/authorize" in result

    def test_manage_agent_oauth_link_failure_does_not_mask_saved_update(self, tmp_path: Path) -> None:
        """Optional link generation must not report a persisted config change as failed."""
        config = Config(
            administrators=["@alice:example.org"],
            agents={
                "admin": AgentConfig(display_name="Admin", role="Configure agents"),
                "research": AgentConfig(display_name="Research", role="Research"),
            },
            defaults=DefaultsConfig(tools=[]),
            models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
        )
        config_path = tmp_path / "config.yaml"
        write_config_yaml(config, config_path)
        cm = _config_manager(config_path)

        with (
            tool_runtime_context(_caller_context(cm, config)),
            patch("mindroom.custom_tools.config_manager.oauth_connect_url", side_effect=RuntimeError("disk failed")),
        ):
            result = cm.manage_agent(
                operation="update",
                agent_name="research",
                tools=["google_drive"],
            )

        assert "Successfully updated" in result
        assert load_config_yaml(config_path).agents["research"].tool_names == ["google_drive"]

    def test_manage_agent_create_returns_invalid_plugin_manifest_error(self, tmp_path: Path) -> None:
        """Write config-manager flows should keep runtime plugin validation in the invalid-config channel."""
        cm = _config_manager(_invalid_plugin_config_path(tmp_path, with_agent=False))

        result = cm.manage_agent(
            operation="create",
            agent_name="test_agent",
            display_name="Test Agent",
            role="Test role",
            tools=[],
            model="default",
        )

        assert "Invalid configuration" in result
        assert "Invalid plugin name" in result
        assert "Changes were NOT applied." in result

    def test_manage_agent_create_returns_malformed_yaml_error(self, tmp_path: Path) -> None:
        """Malformed YAML should be reported through the invalid-config path for mutating flows."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text("agents:\n  bad: [\n", encoding="utf-8")
        cm = _config_manager(config_path)

        result = cm.manage_agent(
            operation="create",
            agent_name="test_agent",
            display_name="Test Agent",
            role="Test role",
            tools=[],
            model="default",
        )

        assert "Invalid configuration" in result
        assert "Could not parse configuration YAML" in result
        assert "Changes were NOT applied." in result

    def test_manage_agent_create_accepts_plugin_tool_from_current_config(self, tmp_path: Path) -> None:
        """Agent creation should accept plugin tools without relying on ambient registry state."""
        config_path = _plugin_tool_config_path(tmp_path, tool_name="config_manager_plugin_tool")
        cm = _config_manager(config_path)

        result = cm.manage_agent(
            operation="create",
            agent_name="test_agent",
            display_name="Test Agent",
            role="Test role",
            tools=["config_manager_plugin_tool"],
            model="default",
        )

        assert "Successfully created" in result
        saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert saved["agents"]["test_agent"]["tools"] == ["config_manager_plugin_tool"]

    def test_manage_agent_create_accepts_openclaw_preset_tool(self, tmp_path: Path) -> None:
        """Agent create should accept preset entries in tools."""
        config_path = tmp_path / "config.yaml"
        config = Config(agents={}, models={"default": {"provider": "openai", "id": "test-model"}})
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.manage_agent(
            operation="create",
            agent_name="test_agent",
            display_name="Test Agent",
            role="Test role",
            tools=["openclaw_compat"],
        )
        assert "Successfully created" in result

        config = load_config_yaml(config_path)
        assert config.agents["test_agent"].tool_names == ["openclaw_compat"]
        effective = config.resolve_agent("test_agent").tools.tool_names
        assert effective[0] == "openclaw_compat"
        assert "shell" in effective
        assert "matrix_message" in effective

    def test_manage_agent_validate_accepts_openclaw_preset_tool(self, tmp_path: Path) -> None:
        """Validate should not flag preset entries as invalid tools."""
        config_path = tmp_path / "config.yaml"
        config = Config(
            agents={
                "test_agent": AgentConfig(
                    display_name="Test Agent",
                    role="Test role",
                    tools=["openclaw_compat", "calculator"],
                ),
            },
        )
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.manage_agent(operation="validate", agent_name="test_agent")
        assert "Invalid tools" not in result

    def test_manage_agent_validate_accepts_a_model_at_one_of_its_levels(self, tmp_path: Path) -> None:
        """A model reference at a listed reasoning level is a configured model."""
        config_path = tmp_path / "config.yaml"
        reasoning = {"levels": ["low", "high"], "default": "low"}
        config = Config(
            agents={"test_agent": AgentConfig(display_name="Test Agent", role="Test role", model="sol@high")},
            models={
                "default": {"provider": "openai", "id": "m"},
                "sol": {"provider": "codex", "id": "s", "reasoning": reasoning},
            },
        )
        write_config_yaml(config, config_path)

        result = _config_manager(config_path).manage_agent(operation="validate", agent_name="test_agent")

        assert "Model: sol@high" in result
        assert "not in configured models" not in result

    def test_manage_agent_create_rejects_unknown_knowledge_bases(self, tmp_path: Path) -> None:
        """Create must fail when knowledge base IDs are not configured."""
        config_path = tmp_path / "config.yaml"
        config = Config(
            agents={},
            knowledge_bases={
                "docs": KnowledgeBaseConfig(path="./docs"),
            },
        )
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.manage_agent(
            operation="create",
            agent_name="test_agent",
            display_name="Test Agent",
            role="Test role",
            knowledge_bases=["missing_docs"],
        )
        assert result == "Error: Unknown knowledge bases: missing_docs. Available knowledge bases: docs."

        config = load_config_yaml(config_path)
        assert "test_agent" not in config.agents

    def test_manage_agent_create_rejects_runtime_invalid_config(self, tmp_path: Path) -> None:
        """Create must not persist configs that fail runtime-aware validation."""
        config_path = tmp_path / "config.yaml"
        write_config_yaml(
            Config(
                agents={},
                mindroom_user=MindRoomUserConfig(username="mindroom_assistant"),
                models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
            ),
            config_path,
        )

        runtime_paths = resolve_runtime_paths(config_path=config_path, process_env={})
        matrix_state = MatrixState.load(runtime_paths=runtime_paths)
        matrix_state.add_account("agent_assistant", "mindroom_assistant", "pw", domain="localhost")
        save_matrix_state(matrix_state, runtime_paths)
        cm = _config_manager(config_path)
        result = cm.manage_agent(
            operation="create",
            agent_name="assistant",
            display_name="Assistant",
            role="Test role",
            tools=[],
            model="default",
        )

        assert "Invalid configuration" in result
        assert "conflicts" in result
        assert "Changes were NOT applied." in result
        config = load_config_yaml(config_path)
        assert "assistant" not in config.agents

    def test_manage_agent_create_rejects_duplicate_knowledge_bases(self, tmp_path: Path) -> None:
        """Create must fail when duplicate knowledge base IDs are provided."""
        config_path = tmp_path / "config.yaml"
        config = Config(
            agents={},
            knowledge_bases={
                "docs": KnowledgeBaseConfig(path="./docs"),
            },
        )
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.manage_agent(
            operation="create",
            agent_name="test_agent",
            display_name="Test Agent",
            role="Test role",
            knowledge_bases=["docs", "docs"],
        )
        assert result == "Error: Duplicate knowledge bases are not allowed: docs."

        config = load_config_yaml(config_path)
        assert "test_agent" not in config.agents

    def test_manage_agent_update(self, tmp_path: Path) -> None:
        """Test manage_agent with update operation."""
        config_path = tmp_path / "config.yaml"
        config = Config(agents={}, models={"default": {"provider": "openai", "id": "test-model"}})
        config.agents["test_agent"] = AgentConfig(
            display_name="Old Name",
            role="Old role",
        )
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.manage_agent(
            operation="update",
            agent_name="test_agent",
            display_name="New Name",
        )
        assert "Successfully updated" in result
        assert "Display Name -> New Name" in result

        # Verify agent was updated
        config = load_config_yaml(config_path)
        assert config.agents["test_agent"].display_name == "New Name"
        assert config.agents["test_agent"].role == "Old role"  # Unchanged

    def test_tool_config_entries_parse_and_merge(self) -> None:
        """Mixed string and mapping syntax should normalize and merge defaults with agent overrides."""
        config = validate_config_with_runtime(
            {
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "defaults": {
                    "tools": [
                        "scheduler",
                        {"shell": {"extra_env_passthrough": "DAWARICH_*", "enable_run_shell_command": False}},
                    ],
                },
                "agents": {
                    "code": {
                        "display_name": "Code",
                        "tools": [
                            "file",
                            {"shell": {"enable_run_shell_command": True, "extra_env_passthrough": None}},
                        ],
                    },
                },
            },
            _runtime_paths(),
        )

        assert config.defaults.tool_names == ["scheduler", "shell"]
        assert config.agents["code"].tool_names == ["filesystem", "shell"]

        resolved = config.resolve_agent("code").tools.authored
        assert [entry.name for entry in resolved[:3]] == ["filesystem", "shell", "scheduler"]
        resolved_shell = next(entry for entry in resolved if entry.name == "shell")
        assert resolved_shell.tool_config_overrides == {
            "enable_run_shell_command": True,
            "extra_env_passthrough": None,
        }

    def test_tool_config_inherit_sentinel_clears_required_default_override(self) -> None:
        """A per-agent sentinel should remove an inherited required override and fall back to lower layers."""
        config = validate_config_with_runtime(
            {
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "defaults": {
                    "tools": [
                        {"clickup": {"master_space_id": "space-default"}},
                    ],
                },
                "agents": {
                    "code": {
                        "display_name": "Code",
                        "tools": [
                            {"clickup": {"master_space_id": AUTHORED_OVERRIDE_INHERIT}},
                        ],
                    },
                },
            },
            _runtime_paths(),
        )

        resolved = next(entry for entry in config.resolve_agent("code").tools.authored if entry.name == "clickup")
        assert resolved.tool_config_overrides == {}

    def test_tool_approval_null_section_uses_default_config(self) -> None:
        """An uncommented blank tool_approval section should behave like an empty mapping."""
        config = Config.model_validate({"tool_approval": None})

        assert config.tool_approval.default == "auto_approve"
        assert config.tool_approval.timeout_days == 7.0
        assert config.tool_approval.rules == []

    @pytest.mark.parametrize(
        ("authored_defaults", "enabled", "expected_tools"),
        [
            (None, False, ["scheduler"]),
            (None, True, ["scheduler", "approved_egress"]),
            ({}, True, ["scheduler", "approved_egress"]),
            ({"tools": []}, False, []),
            ({"tools": []}, True, ["approved_egress"]),
            ({"tools": ["scheduler"]}, False, ["scheduler"]),
            ({"tools": ["scheduler"]}, True, ["scheduler", "approved_egress"]),
        ],
    )
    def test_runtime_approved_egress_preserves_effective_default_tools(
        self,
        authored_defaults: dict[str, object] | None,
        enabled: bool,
        expected_tools: list[str],
    ) -> None:
        """The approved-egress switch adds its tool without changing default-tool inheritance."""
        data: dict[str, object] = {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "assistant": {"display_name": "Assistant"},
                "standalone": {"display_name": "Standalone", "include_default_tools": False},
            },
        }
        if authored_defaults is not None:
            data["defaults"] = authored_defaults
        runtime_paths = resolve_runtime_paths(
            config_path=Path("config.yaml"),
            process_env={"MINDROOM_APPROVED_EGRESS_ENABLED": str(enabled).lower()},
        )

        config = validate_config_with_runtime(data, runtime_paths)

        assert list(config.resolve_agent("assistant").tools.tool_names) == expected_tools
        assert config.resolve_agent("standalone").tools.tool_names == ()

    def test_tool_output_auto_save_threshold_is_configurable_in_defaults(self) -> None:
        """The automatic tool-output save threshold should be a validated config setting."""
        config = Config.model_validate({"defaults": {"tool_output_auto_save_threshold_bytes": 51200}})

        assert config.defaults.tool_output_auto_save_threshold_bytes == 50 * 1024
        with pytest.raises(ValidationError, match="tool_output_auto_save_threshold_bytes"):
            DefaultsConfig(tool_output_auto_save_threshold_bytes=0)

    def test_large_message_strategy_defaults_to_sidecar(self) -> None:
        """Oversized responses keep the sidecar behavior unless split is configured."""
        assert Config.model_validate({}).defaults.large_message_strategy == "sidecar"

        config = Config.model_validate({"defaults": {"large_message_strategy": "split"}})
        assert config.defaults.large_message_strategy == "split"

        with pytest.raises(ValidationError, match="large_message_strategy"):
            DefaultsConfig(large_message_strategy="chunks")

    def test_matrix_sync_null_section_uses_default_config(self) -> None:
        """An uncommented blank matrix_sync section should behave like an empty mapping."""
        config = Config.model_validate({"matrix_sync": None})

        assert config.matrix_sync.mode == "classic"

    def test_duplicate_tool_entries_are_rejected_for_agents_and_defaults(self) -> None:
        """Duplicate tool names should be rejected even across mixed string and mapping syntax."""
        with pytest.raises(ValueError, match="Duplicate default tools are not allowed: shell"):
            DefaultsConfig(tools=["shell", {"shell": {"enable_run_shell_command": True}}])

        with pytest.raises(ValueError, match="Duplicate agent tools are not allowed: shell"):
            AgentConfig(
                display_name="Code",
                tools=["shell", {"shell": {"enable_run_shell_command": True}}],
            )

    def test_tool_config_roundtrip_preserves_mapping_entries(self, tmp_path: Path) -> None:
        """Saving and reloading should preserve inline override entries for defaults and agents."""
        config_path = tmp_path / "config.yaml"
        config = Config(
            models={"default": {"provider": "openai", "id": "test-model"}},
            defaults=DefaultsConfig(
                tools=[
                    "scheduler",
                    {"shell": {"extra_env_passthrough": "DAWARICH_*"}},
                ],
            ),
            agents={
                "code": AgentConfig(
                    display_name="Code",
                    tools=[
                        "file",
                        {"shell": {"enable_run_shell_command": True}},
                    ],
                ),
            },
        )
        write_config_yaml(config, config_path)

        reloaded = load_config_yaml(config_path)
        assert reloaded.model_dump(exclude_none=True)["defaults"]["tools"] == [
            "scheduler",
            {"shell": {"extra_env_passthrough": "DAWARICH_*"}},
        ]
        assert reloaded.model_dump(exclude_none=True)["agents"]["code"]["tools"] == [
            "filesystem",
            {"shell": {"enable_run_shell_command": True}},
        ]

    def test_defaults_tool_assignment_normalizes_strings(self) -> None:
        """DefaultsConfig assignment validation should still coerce plain strings."""
        config = Config()

        config.defaults.tools = ["shell"]

        assert config.defaults.tool_names == ["shell"]
        assert config.defaults.tools[0].overrides == {}

    def test_implied_tools_do_not_receive_preset_overrides(self) -> None:
        """Only explicit tool entries should carry overrides after preset expansion."""
        config = validate_config_with_runtime(
            {
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "agents": {
                    "code": {
                        "display_name": "Code",
                        "include_default_tools": False,
                        "tools": [
                            {"openclaw_compat": None},
                            {"shell": {"enable_run_shell_command": False}},
                        ],
                    },
                },
            },
            _runtime_paths(),
        )

        resolved = {
            entry.name: entry.tool_config_overrides
            for entry in resolve_agent_tools(config, "code", builtin_tool_registry()).candidates()
        }
        assert resolved["openclaw_compat"] == {}
        assert resolved["shell"] == {"enable_run_shell_command": False}
        assert resolved["filesystem"] == {}
        assert resolved["browser"] == {}

    def test_manage_agent_update_preserves_inline_tool_overrides(self, tmp_path: Path) -> None:
        """String-only tool updates should keep overrides for retained tools."""
        config_path = tmp_path / "config.yaml"
        config = Config(
            models={"default": {"provider": "openai", "id": "test-model"}},
            agents={
                "code": AgentConfig(
                    display_name="Code",
                    tools=[
                        {"shell": {"enable_run_shell_command": False}},
                        {"file": {"enable_delete_file": True}},
                    ],
                ),
            },
        )
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.manage_agent(
            operation="update",
            agent_name="code",
            tools=["shell", "calculator"],
        )

        assert "Successfully updated" in result
        reloaded = load_config_yaml(config_path)
        assert reloaded.agents["code"].model_dump(exclude_none=True)["tools"] == [
            {"shell": {"enable_run_shell_command": False}},
            "calculator",
        ]

    @pytest.mark.parametrize(
        ("tool_entry", "expected_path"),
        [
            pytest.param("does_not_exist", "agents.code.tools[0].does_not_exist", id="string"),
            pytest.param({"does_not_exist": None}, "agents.code.tools[0].does_not_exist", id="null-mapping"),
            pytest.param({"does_not_exist": {}}, "agents.code.tools[0].does_not_exist", id="empty-mapping"),
        ],
    )
    def test_validate_with_runtime_rejects_unknown_tool_names(
        self,
        tool_entry: object,
        expected_path: str,
    ) -> None:
        """Runtime config validation should reject unknown tool names before agent construction."""
        with pytest.raises(ValueError, match=r"Unknown tool 'does_not_exist'") as exc_info:
            validate_config_with_runtime(
                {
                    "models": {"default": {"provider": "openai", "id": "test-model"}},
                    "agents": {
                        "code": {
                            "display_name": "Code",
                            "tools": [tool_entry],
                        },
                    },
                },
                _runtime_paths(),
            )

        assert expected_path in str(exc_info.value)

    def test_tool_config_entry_invalid_scalar_raises_validation_error(self) -> None:
        """Non-string, non-mapping tool entries should surface as structured Pydantic errors."""
        with pytest.raises(ValidationError) as exc_info:
            Config.model_validate(
                {
                    "agents": {
                        "code": {
                            "display_name": "Code",
                            "tools": [123],
                        },
                    },
                },
            )

        errors = exc_info.value.errors()
        assert any(error["loc"] == ("agents", "code", "tools", 0) for error in errors)
        assert "Tool entries must be strings or single-key mappings" in str(exc_info.value)

    def test_tool_config_entry_names_are_trimmed_and_must_not_be_blank(self) -> None:
        """Tool names keep no surrounding whitespace and cannot be blank."""
        assert ToolConfigEntry(name=" shell ").name == "shell"
        with pytest.raises(ValidationError, match="Tool name must not be empty"):
            ToolConfigEntry(name="   ")

    def test_manage_agent_update_rejects_unknown_knowledge_bases(self, tmp_path: Path) -> None:
        """Update must fail when setting unknown knowledge base IDs."""
        config_path = tmp_path / "config.yaml"
        config = Config(
            agents={},
            models={"default": {"provider": "openai", "id": "test-model"}},
            knowledge_bases={
                "docs": KnowledgeBaseConfig(path="./docs"),
            },
        )
        config.agents["test_agent"] = AgentConfig(
            display_name="Test Agent",
            role="Test role",
            knowledge_bases=["docs"],
        )
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.manage_agent(
            operation="update",
            agent_name="test_agent",
            knowledge_bases=["missing_docs"],
        )
        assert result == "Error: Unknown knowledge bases: missing_docs. Available knowledge bases: docs."

        config = load_config_yaml(config_path)
        assert config.agents["test_agent"].knowledge_bases == ["docs"]

    def test_manage_agent_update_rejects_duplicate_knowledge_bases(self, tmp_path: Path) -> None:
        """Update must fail when duplicate knowledge base IDs are provided."""
        config_path = tmp_path / "config.yaml"
        config = Config(
            agents={},
            models={"default": {"provider": "openai", "id": "test-model"}},
            knowledge_bases={
                "docs": KnowledgeBaseConfig(path="./docs"),
            },
        )
        config.agents["test_agent"] = AgentConfig(
            display_name="Test Agent",
            role="Test role",
            knowledge_bases=["docs"],
        )
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.manage_agent(
            operation="update",
            agent_name="test_agent",
            knowledge_bases=["docs", "docs"],
        )
        assert result == "Error: Duplicate knowledge bases are not allowed: docs."

        config = load_config_yaml(config_path)
        assert config.agents["test_agent"].knowledge_bases == ["docs"]

    def test_manage_agent_validate(self, tmp_path: Path) -> None:
        """Test manage_agent with validate operation."""
        config_path = tmp_path / "config.yaml"
        config = Config(agents={}, models={"default": {"provider": "openai", "id": "test-model"}})
        config.agents["test_agent"] = AgentConfig(
            display_name="Test Agent",
            role="Test role",
        )
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.manage_agent(
            operation="validate",
            agent_name="test_agent",
        )
        assert "Validation Results" in result
        assert "test_agent" in result

    def test_manage_agent_invalid_operation(self, tmp_path: Path) -> None:
        """An operation outside create, update, and validate fails call validation."""
        cm = _config_manager(_minimal_config_path(tmp_path))

        with pytest.raises(ValidationError):
            toolkit_offers(cm, "manage_agent").entrypoint(operation="invalid", agent_name="test")

    def test_manage_agent_with_memory_tool(self, tmp_path: Path) -> None:
        """Regression: memory tool must be accepted in create/update/validate."""
        config_path = tmp_path / "config.yaml"
        write_config_yaml(
            Config(agents={}, models={"default": {"provider": "openai", "id": "test-model"}}),
            config_path,
        )

        cm = _config_manager(config_path)

        # Create accepts memory
        result = cm.manage_agent(
            operation="create",
            agent_name="mem_agent",
            display_name="Mem Agent",
            role="Remembers things",
            tools=["memory"],
            model="default",
        )
        assert "Successfully created" in result
        assert "Error" not in result

        # Update accepts memory alongside other tools
        result = cm.manage_agent(
            operation="update",
            agent_name="mem_agent",
            tools=["memory", "calculator"],
        )
        assert "Successfully updated" in result
        assert "Error" not in result

        # Validate does not flag memory as invalid
        result = cm.manage_agent(
            operation="validate",
            agent_name="mem_agent",
        )
        assert "Invalid tools" not in result

    def test_manage_team(self, tmp_path: Path) -> None:
        """Test manage_team tool."""
        config_path = tmp_path / "config.yaml"
        config = Config(agents={}, teams={}, models={"default": {"provider": "openai", "id": "test-model"}})
        # Add agents that the team will reference
        config.agents["agent1"] = AgentConfig(
            display_name="Agent 1",
            role="Role 1",
        )
        config.agents["agent2"] = AgentConfig(
            display_name="Agent 2",
            role="Role 2",
        )
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.manage_team(
            team_name="test_team",
            display_name="Test Team",
            role="Test team role",
            agents=["agent1", "agent2"],
            mode="coordinate",
        )
        assert "Successfully created team" in result
        assert "test_team" in result

        # Verify team was created
        config = load_config_yaml(config_path)
        assert "test_team" in config.teams
        assert config.teams["test_team"].display_name == "Test Team"
        assert config.teams["test_team"].agents == ["agent1", "agent2"]

    def test_info_type_enum_values(self, tmp_path: Path) -> None:
        """Test that all InfoType enum values work."""
        cm = _config_manager(_minimal_config_path(tmp_path))

        for info_type in _InfoType:
            result = cm.get_info(info_type=info_type.value)
            if info_type in [_InfoType.TOOL_DETAILS, _InfoType.AGENT_CONFIG, _InfoType.AGENT_TEMPLATE]:
                assert "requires 'name' parameter" in result
            else:
                assert "Error: Unknown info_type" not in result

    def test_agent_template_generation(self, tmp_path: Path) -> None:
        """Test agent template generation through get_info."""
        cm = _config_manager(_minimal_config_path(tmp_path))

        # Test valid template type
        result = cm.get_info(info_type="agent_template", name="researcher")
        assert "Template for 'researcher' agent" in result
        assert "Research specialist" in result
        assert "**Available tools in research category:**" in result

        result = cm.get_info(info_type="tool_details", name="calculator")
        assert result.startswith("## Tool: calculator\n")
        assert "**Category**: development" in result

        # Test invalid template type
        result = cm.get_info(info_type="agent_template", name="invalid_type")
        assert "Unknown template type" in result
        assert "Available templates" in result

    def test_config_schema_info(self, tmp_path: Path) -> None:
        """Test config schema retrieval."""
        cm = _config_manager(_minimal_config_path(tmp_path))
        result = cm.get_info(info_type="config_schema")
        assert "MindRoom Configuration Schema" in result
        assert "Agent Configuration Fields" in result
        assert "Team Configuration Fields" in result

    def test_available_models_info(self, tmp_path: Path) -> None:
        """Test available models retrieval."""
        config_path = tmp_path / "config.yaml"
        config = Config(
            models={
                "default": {
                    "provider": "openai",
                    "id": "gpt-6-astra",
                },
                "fast": {
                    "provider": "anthropic",
                    "id": "claude-haiku-4-5",
                },
            },
        )
        write_config_yaml(config, config_path)

        cm = _config_manager(config_path)
        result = cm.get_info(info_type="available_models")
        assert "Available Models" in result
        assert "default" in result
        assert "openai" in result
        assert "gpt-6-astra" in result
        assert "fast" in result
        assert "anthropic" in result


class TestAgentWorkerScope:
    """Tests for the resolved per-agent execution scope."""

    def test_worker_scope_prefers_agent_override(self) -> None:
        """Agent-level worker_scope should override defaults."""
        config = Config(
            defaults=DefaultsConfig(worker_scope="shared"),
            agents={
                "code": AgentConfig(display_name="Code", worker_scope="user_agent"),
            },
        )
        assert config.resolve_agent("code").policy.effective_execution_scope == "user_agent"

    def test_worker_scope_falls_back_to_defaults(self) -> None:
        """Worker scope should inherit from defaults when agent config omits it."""
        config = Config(
            defaults=DefaultsConfig(worker_scope="user"),
            agents={
                "code": AgentConfig(display_name="Code"),
            },
        )
        assert config.resolve_agent("code").policy.effective_execution_scope == "user"


class TestWorkerGrantableCredentials:
    """Tests for the worker credential mirror allowlist defaults helper."""

    def test_worker_grantable_credentials_none_uses_builtin_default(self) -> None:
        """An explicit or implicit None should preserve the built-in deny-all default."""
        config = Config(defaults=DefaultsConfig(worker_grantable_credentials=None))

        assert config.get_worker_grantable_credentials() == DEFAULT_WORKER_GRANTABLE_CREDENTIALS == frozenset()

    def test_worker_grantable_credentials_roundtrip_and_helper(self, tmp_path: Path) -> None:
        """Authored worker_grantable_credentials should survive YAML roundtrips and helper resolution."""
        config_path = tmp_path / "config.yaml"
        write_config_yaml(
            Config(
                models={"default": {"provider": "openai", "id": "gpt-5.6-terra"}},
                defaults=DefaultsConfig(worker_grantable_credentials=["openai", "github_private"]),
            ),
            config_path,
        )

        reloaded = load_config_yaml(config_path)

        assert reloaded.defaults.worker_grantable_credentials == ["openai", "github_private"]
        assert reloaded.get_worker_grantable_credentials() == frozenset({"openai", "github_private"})

    def test_worker_grantable_credentials_empty_list_denies_all(self) -> None:
        """An explicit empty worker_grantable_credentials list should deny all worker credential mirroring."""
        config = Config(defaults=DefaultsConfig(worker_grantable_credentials=[]))

        assert config.get_worker_grantable_credentials() == frozenset()

    def test_worker_grantable_credentials_reject_invalid_service_names(self) -> None:
        """worker_grantable_credentials should validate credential service names."""
        with pytest.raises(ValidationError, match="Service name"):
            DefaultsConfig(worker_grantable_credentials=["bad name"])

    def test_worker_grantable_credentials_reject_google_vertex_adc(self) -> None:
        """Worker credential mirroring should reject Google credentials that must stay local."""
        with pytest.raises(ValidationError, match="google_vertex_adc"):
            DefaultsConfig(worker_grantable_credentials=["google_vertex_adc"])

        with pytest.raises(ValidationError, match="google_oauth_client"):
            DefaultsConfig(worker_grantable_credentials=["google_oauth_client"])

    @pytest.mark.parametrize("service", sorted(_UNSUPPORTED_WORKER_GRANTABLE_CREDENTIALS))
    def test_worker_grantable_credentials_reject_unsupported_services(self, service: str) -> None:
        """Worker credential mirroring should reject every unsupported credential service."""
        with pytest.raises(ValidationError, match=service):
            DefaultsConfig(worker_grantable_credentials=[service])


@pytest.mark.parametrize(
    ("resolve", "path", "error"),
    [
        pytest.param(_resolve_json_pointer, "/agents/missing/role", "Path does not exist", id="read-missing-key"),
        pytest.param(
            _resolve_patch_parent,
            "/agents/missing/role",
            "Parent path does not exist",
            id="patch-missing-parent",
        ),
        pytest.param(_resolve_json_pointer, "/tools/1", "Array index 1 is out of range", id="read-index-past-end"),
    ],
)
def test_a_json_pointer_names_where_it_leaves_the_authored_document(
    resolve: Callable[[Any, str], object],
    path: str,
    error: str,
) -> None:
    """Reading and patching name the missing path, or the out-of-range array index, the pointer reached."""
    document = {"agents": {"talent": {"role": "Original"}}, "tools": ["shell"]}

    with pytest.raises(_ConfigPatchError, match=error):
        resolve(document, path)


@pytest.mark.parametrize("writer", ["patch", "update_agent", "create_agent", "create_team"])
def test_config_write_refuses_a_file_edited_while_it_validated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    writer: str,
) -> None:
    """A dashboard save or hand edit landing while a tool change validates is kept, and the tool change is refused."""
    config_path = tmp_path / "config.yaml"
    config = Config.model_validate(
        {
            "administrators": ["@admin:example.org"],
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {"talent": {"display_name": "Talent", "role": "Original"}},
        },
    )
    write_config_yaml(config, config_path)
    expected = sha256(config_path.read_bytes()).hexdigest()
    concurrent_source = write_concurrent_edit_while_validating(monkeypatch, config_path, "talent")
    config_manager = _config_manager(config_path)
    writers = {
        "patch": lambda: _manage_config(
            config_manager,
            operation="patch",
            changes=[{"op": "replace", "path": "/agents/talent/role", "value": "Agent change"}],
            expected_config_sha256=expected,
        ),
        "update_agent": lambda: config_manager.manage_agent(
            operation="update",
            agent_name="talent",
            role="Agent change",
        ),
        "create_agent": lambda: config_manager.manage_agent(
            operation="create",
            agent_name="helper",
            display_name="Helper",
            role="Agent change",
        ),
        "create_team": lambda: config_manager.manage_team(
            team_name="reviewers",
            display_name="Reviewers",
            role="Agent change",
            agents=["talent"],
        ),
    }

    with tool_runtime_context(
        _caller_context(config_manager, config, agent_name="talent", requester_id="@admin:example.org"),
    ):
        result = writers[writer]()

    assert_refused_for_concurrent_edit(result, config_path, concurrent_source)
    if writer == "patch":
        assert "Inspect again" in result
