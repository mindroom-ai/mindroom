"""Catalog authority field classification, fail-closed schema guards, and live-reload tool checks."""
# ruff: noqa: D103

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from mindroom.agent_loop.spec import RunContext
from mindroom.approval import tool_owners
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, AgentThreadExportConfig, RoomConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.automations import DreamingAutomation
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.cold_cache import ColdCacheConfig
from mindroom.config.contacts import ContactsConfig
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.knowledge import KnowledgeBaseConfig, KnowledgeRerankerConfig
from mindroom.config.listening import ListenConfig
from mindroom.config.main import Config
from mindroom.config.matrix import MindRoomUserConfig
from mindroom.config.memory import AgentMemorySearchConfig
from mindroom.config.mid_turn import MidTurnConfig
from mindroom.config.models import (
    CompactionConfig,
    CompactionOverrideConfig,
    DefaultsConfig,
    ModelConfig,
    PromptCacheKeepWarmConfig,
    PromptCacheKeepWarmOverrideConfig,
    RouterConfig,
    ToolTracePreviewConfig,
)
from mindroom.config.participation import ParticipationConfig
from mindroom.config.personal_agents import PersonalAgentRoster, PersonalAgentRosterEntry
from mindroom.config.personal_rooms import PersonalRoomsConfig
from mindroom.config.plugin import PluginEntryConfig
from mindroom.config.room_activity import AgentRoomActivityConfig, RoomActivityConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.config.skill_learning import SkillLearningConfig
from mindroom.custom_tools.scheduler import SchedulerTools
from mindroom.mcp.config import MCPServerConfig
from mindroom.message_target import MessageTarget
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.tool_system.tool_access import ToolKey
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    test_runtime_paths,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.constants import RuntimePaths


def _runtime_context(
    paths: RuntimePaths,
    *,
    config: Config | None = None,
    agent_name: str = "helper",
) -> ToolRuntimeContext:
    if config is None:
        config = bind_runtime_paths(
            Config(
                agents={agent_name: AgentConfig(display_name="Helper", context_files=["SHARED.md"])},
                defaults=DefaultsConfig(tools=[]),
                models={"default": ModelConfig(provider="openai", id="test-model")},
            ),
            paths,
        )
    return replace(
        make_test_tool_runtime_context(
            agent_name=agent_name,
            target=MessageTarget(
                room_id="!room:example.test",
                source_thread_id="$thread:example.test",
                resolved_thread_id="$thread:example.test",
                reply_to_event_id="$reply:example.test",
                session_id="session-1",
            ),
            requester_id="@alice:example.test",
            client=SimpleNamespace(),
            config=config,
            runtime_paths=paths,
            relations=make_relation_lookup(),
            conversation_reader=make_conversation_reader_mock(),
        ),
        correlation_id="correlation-1",
        membership_turn_id="$driving:example.test",
    )


def _catalog(runtime: ToolRuntimeContext) -> PreparedAgentToolCatalog:
    session = ConversationSession(session_id="session-1", kind="agent", owner_id=runtime.agent_name)
    return PreparedAgentToolCatalog(
        run=RunContext(run_id="generation-1", user_id=runtime.requester_id, session=session),
        authority=runtime,
        store=None,
        middleware=(),
        max_tool_calls_per_turn=None,
    )


_NON_CATALOG_EDITS: dict[str, Callable[[Config], object]] = {
    "config.database": lambda c: setattr(c.database, "postgres_schema", "shared"),
    "config.judgments": lambda c: c.judgments.__setitem__("fast", LLMJudgmentConfig(provider="llm", model="default")),
    "config.room_defaults": lambda c: setattr(c.room_defaults, "listed", True),
    "config.rooms": lambda c: c.rooms.__setitem__("lobby", RoomConfig(display_name="Lobby")),
    "config.session_storage": lambda c: setattr(c.session_storage, "postgres_schema", "sessions"),
    "config.timezone": lambda c: setattr(c, "timezone", "America/Los_Angeles"),
    "config.workflow_runs": lambda c: setattr(c.workflow_runs, "postgres_schema", "runs"),
    "defaults.automations": lambda c: setattr(c.defaults, "automations", [DreamingAutomation()]),
    "defaults.cheap_model": lambda c: setattr(c.defaults, "cheap_model", "default"),
    "defaults.coalescing": lambda c: setattr(c.defaults.coalescing, "debounce_ms", 500),
    "defaults.cold_cache": lambda c: setattr(c.defaults, "cold_cache", ColdCacheConfig(enabled=True)),
    "defaults.enable_streaming": lambda c: setattr(c.defaults, "enable_streaming", False),
    "defaults.large_message_strategy": lambda c: setattr(c.defaults, "large_message_strategy", "split"),
    "defaults.markdown": lambda c: setattr(c.defaults, "markdown", False),
    "defaults.max_consecutive_agent_replies": lambda c: setattr(c.defaults, "max_consecutive_agent_replies", 3),
    "defaults.max_preload_file_chars": lambda c: setattr(c.defaults, "max_preload_file_chars", 4096),
    "defaults.max_tool_calls_from_history": lambda c: setattr(c.defaults, "max_tool_calls_from_history", 5),
    "defaults.mid_turn": lambda c: setattr(c.defaults, "mid_turn", MidTurnConfig(enabled=True)),
    "defaults.num_history_messages": lambda c: setattr(c.defaults, "num_history_messages", 20),
    "defaults.num_history_runs": lambda c: setattr(c.defaults, "num_history_runs", 5),
    "defaults.participation": lambda c: setattr(c.defaults, "participation", ParticipationConfig(enabled=True)),
    "defaults.prompt_cache_keep_warm": lambda c: setattr(
        c.defaults,
        "prompt_cache_keep_warm",
        PromptCacheKeepWarmConfig(enabled=False),
    ),
    "defaults.room_activity": lambda c: setattr(c.defaults, "room_activity", RoomActivityConfig(enabled=True)),
    "defaults.show_reasoning": lambda c: setattr(c.defaults, "show_reasoning", False),
    "defaults.show_stop_button": lambda c: setattr(c.defaults, "show_stop_button", False),
    "defaults.show_tool_calls": lambda c: setattr(c.defaults, "show_tool_calls", False),
    "defaults.streaming": lambda c: setattr(c.defaults.streaming, "live_frames", False),
    "defaults.thread_summary_first_threshold": lambda c: setattr(c.defaults, "thread_summary_first_threshold", 9),
    "defaults.thread_summary_subsequent_interval": lambda c: setattr(
        c.defaults,
        "thread_summary_subsequent_interval",
        12,
    ),
    "defaults.thread_summary_temperature": lambda c: setattr(c.defaults, "thread_summary_temperature", 0.7),
    "defaults.tool_trace_preview": lambda c: setattr(
        c.defaults,
        "tool_trace_preview",
        ToolTracePreviewConfig(max_result_chars=256),
    ),
    "agent.automations": lambda c: setattr(c.agents["helper"], "automations", [DreamingAutomation()]),
    "agent.cold_cache": lambda c: setattr(c.agents["helper"], "cold_cache", ColdCacheConfig(enabled=True)),
    "agent.desktop_pairing_users": lambda c: setattr(
        c.agents["helper"],
        "desktop_pairing_users",
        ["@guest:example.test"],
    ),
    "agent.default_subagent_model": lambda c: setattr(c.agents["helper"], "default_subagent_model", "default"),
    "agent.max_tool_calls_from_history": lambda c: setattr(c.agents["helper"], "max_tool_calls_from_history", 4),
    "agent.mid_turn": lambda c: setattr(c.agents["helper"], "mid_turn", MidTurnConfig(enabled=True)),
    "agent.num_history_messages": lambda c: setattr(c.agents["helper"], "num_history_messages", 10),
    "agent.num_history_runs": lambda c: setattr(c.agents["helper"], "num_history_runs", 4),
    "agent.participation": lambda c: setattr(c.agents["helper"], "participation", ParticipationConfig(enabled=True)),
    "agent.prompt_cache_keep_warm": lambda c: setattr(
        c.agents["helper"],
        "prompt_cache_keep_warm",
        PromptCacheKeepWarmOverrideConfig(enabled=False),
    ),
    "agent.room_activity": lambda c: setattr(
        c.agents["helper"],
        "room_activity",
        AgentRoomActivityConfig(enabled=False),
    ),
    "agent.room_thread_modes": lambda c: c.agents["helper"].room_thread_modes.__setitem__("lobby", "room"),
    "agent.show_reasoning": lambda c: setattr(c.agents["helper"], "show_reasoning", False),
    "agent.show_tool_calls": lambda c: setattr(c.agents["helper"], "show_tool_calls", False),
    "agent.thread_exports": lambda c: setattr(c.agents["helper"], "thread_exports", AgentThreadExportConfig()),
    "agent.thread_mode": lambda c: setattr(c.agents["helper"], "thread_mode", "room"),
    "agent.timezone": lambda c: setattr(c.agents["helper"], "timezone", "Europe/Amsterdam"),
    "router.accept_invites": lambda c: setattr(c.router, "accept_invites", False),
    "router.judgment": lambda c: setattr(c.router, "judgment", "fast"),
    "router.threshold": lambda c: setattr(c.router, "threshold", 0.9),
}

_AUTHORITY_EDITS: dict[str, Callable[[Config], object]] = {
    "config.administrators": lambda c: c.administrators.append("@admin:example.test"),
    "config.ai_policy": lambda c: setattr(c, "ai_policy", AIPolicyConfig(default=["internal"])),
    "config.authorization": lambda c: c.authorization.aliases.__setitem__("@a:example.test", ["@b:example.test"]),
    "config.background_tool_jobs": lambda c: setattr(c.background_tool_jobs, "enabled", False),
    "config.bot_accounts": lambda c: c.bot_accounts.append("@bot:example.test"),
    "config.budgets": lambda c: setattr(c, "budgets", BudgetsConfig(monthly_limit_usd=10.0, fallback_model="default")),
    "config.egress_broker": lambda c: setattr(c.egress_broker, "unmatched_hosts", "allow"),
    "config.email_invites": lambda c: c.email_invites.approvers.append("@alice:example.test"),
    "config.knowledge_bases": lambda c: c.knowledge_bases.__setitem__("docs", KnowledgeBaseConfig(path="./docs")),
    "config.knowledge_graph": lambda c: setattr(c.knowledge_graph, "generation", 1),
    "config.matrix_sync": lambda c: setattr(c.matrix_sync, "mode", "sliding"),
    "config.mcp_servers": lambda c: c.mcp_servers.__setitem__(
        "demo",
        MCPServerConfig(transport="stdio", command="npx"),
    ),
    "config.memory": lambda c: setattr(c.memory, "backend", "file"),
    "config.mindroom_user": lambda c: setattr(
        c,
        "mindroom_user",
        MindRoomUserConfig(username="owner", display_name="Owner"),
    ),
    "config.personal_rooms": lambda c: setattr(
        c,
        "personal_rooms",
        PersonalRoomsConfig(agent="helper", onboarding_rooms=["lobby"]),
    ),
    "config.plugins": lambda c: c.plugins.append(PluginEntryConfig(path="./plugin")),
    "config.reranker": lambda c: setattr(c, "reranker", KnowledgeRerankerConfig(provider="cohere", model="rerank-v1")),
    "defaults.allow_self_config": lambda c: setattr(c.defaults, "allow_self_config", True),
    "defaults.allow_shell_without_worker": lambda c: setattr(c.defaults, "allow_shell_without_worker", True),
    "defaults.compaction": lambda c: setattr(
        c.defaults,
        "compaction",
        CompactionConfig(replay_window_tokens=32000),
    ),
    "defaults.desktop_pairing": lambda c: setattr(c.defaults, "desktop_pairing", "disabled"),
    "defaults.file_access": lambda c: setattr(c.defaults, "file_access", "unrestricted"),
    "defaults.knowledge_graph": lambda c: setattr(c.defaults, "knowledge_graph", True),
    "defaults.knowledge_graph_edits": lambda c: setattr(c.defaults, "knowledge_graph_edits", False),
    "defaults.max_tool_calls_per_turn": lambda c: setattr(c.defaults, "max_tool_calls_per_turn", 5),
    "defaults.tool_output_auto_save_threshold_bytes": lambda c: setattr(
        c.defaults,
        "tool_output_auto_save_threshold_bytes",
        1024,
    ),
    "defaults.tools": lambda c: setattr(c.defaults, "tools", ["calculator"]),
    "defaults.worker_grantable_credentials": lambda c: setattr(
        c.defaults,
        "worker_grantable_credentials",
        ["github"],
    ),
    "defaults.worker_scope": lambda c: setattr(c.defaults, "worker_scope", "user"),
    "defaults.worker_tools": lambda c: setattr(c.defaults, "worker_tools", ["shell"]),
    "agent.accept_invites": lambda c: setattr(c.agents["helper"], "accept_invites", False),
    "agent.access": lambda c: setattr(
        c.agents["helper"],
        "access",
        ResponderAccessConfig(users=["@alice:example.test"]),
    ),
    "agent.allow_ai_tags": lambda c: setattr(c.agents["helper"], "allow_ai_tags", ["internal"]),
    "agent.allow_self_config": lambda c: setattr(c.agents["helper"], "allow_self_config", True),
    "agent.allowed_subagent_models": lambda c: setattr(c.agents["helper"], "allowed_subagent_models", ["default"]),
    "agent.compaction": lambda c: setattr(
        c.agents["helper"],
        "compaction",
        CompactionOverrideConfig(replay_window_tokens=32000),
    ),
    "agent.contacts": lambda c: setattr(c.agents["helper"], "contacts", ContactsConfig()),
    "agent.context_files": lambda c: setattr(c.agents["helper"], "context_files", []),
    "agent.created_agents_per_owner": lambda c: setattr(c.agents["helper"], "created_agents_per_owner", 2),
    "agent.credential_managers": lambda c: setattr(
        c.agents["helper"],
        "credential_managers",
        ["@alice:example.test"],
    ),
    "agent.dedicated_subagent_workers": lambda c: setattr(c.agents["helper"], "dedicated_subagent_workers", True),
    "agent.delegate_to": lambda c: setattr(c.agents["helper"], "delegate_to", ["helper"]),
    "agent.file_access": lambda c: setattr(c.agents["helper"], "file_access", "unrestricted"),
    "agent.include_default_tools": lambda c: setattr(c.agents["helper"], "include_default_tools", False),
    "agent.knowledge_bases": lambda c: setattr(c.agents["helper"], "knowledge_bases", ["docs"]),
    "agent.knowledge_graph": lambda c: setattr(c.agents["helper"], "knowledge_graph", True),
    "agent.knowledge_graph_edits": lambda c: setattr(c.agents["helper"], "knowledge_graph_edits", True),
    "agent.listen": lambda c: setattr(c.agents["helper"], "listen", ListenConfig(rooms=["lobby"])),
    "agent.matrix_username": lambda c: setattr(c.agents["helper"], "matrix_username", "helper_bot"),
    "agent.max_tool_calls_per_turn": lambda c: setattr(c.agents["helper"], "max_tool_calls_per_turn", 5),
    "agent.mcp_gateway_shared_credentials": lambda c: setattr(
        c.agents["helper"],
        "mcp_gateway_shared_credentials",
        True,
    ),
    "agent.memory_backend": lambda c: setattr(c.agents["helper"], "memory_backend", "none"),
    "agent.memory_search": lambda c: setattr(
        c.agents["helper"],
        "memory_search",
        AgentMemorySearchConfig(include=["notes/**"]),
    ),
    "agent.named_workers": lambda c: setattr(c.agents["helper"], "named_workers", 2),
    "agent.private": lambda c: setattr(c.agents["helper"], "private", AgentPrivateConfig(per="user")),
    "agent.skill_learning": lambda c: setattr(
        c.agents["helper"],
        "skill_learning",
        SkillLearningConfig(enabled=True),
    ),
    "agent.skills": lambda c: setattr(c.agents["helper"], "skills", ["demo"]),
    "agent.tailnet_ssh": lambda c: setattr(c.agents["helper"], "tailnet_ssh", True),
    "agent.terminals": lambda c: setattr(c.agents["helper"], "terminals", "watch"),
    "agent.thread_workers": lambda c: setattr(c.agents["helper"], "thread_workers", True),
    "agent.tools": lambda c: setattr(c.agents["helper"], "tools", ["calculator"]),
    "agent.worker_scope": lambda c: setattr(c.agents["helper"], "worker_scope", "user"),
    "agent.worker_tools": lambda c: setattr(c.agents["helper"], "worker_tools", ["shell"]),
    "router.access": lambda c: setattr(c.router, "access", ResponderAccessConfig(users=["@alice:example.test"])),
}


def test_non_catalog_field_exclusions_match_model_schemas_and_fail_closed() -> None:
    """Every excluded field name exists on its Pydantic model, and every non-excluded field enters authority."""
    config_fields = set(Config.model_fields)
    defaults_fields = set(DefaultsConfig.model_fields)
    agent_fields = set(AgentConfig.model_fields)
    router_fields = set(RouterConfig.model_fields)
    private_fields = set(Config.__private_attributes__)

    assert tool_owners._SCOPED_CONFIG_FIELDS.isdisjoint(tool_owners._NON_CATALOG_CONFIG_FIELDS)
    assert (tool_owners._SCOPED_CONFIG_FIELDS | tool_owners._NON_CATALOG_CONFIG_FIELDS).issubset(config_fields)
    assert tool_owners._NON_CATALOG_DEFAULTS_FIELDS.issubset(defaults_fields)
    assert "rooms" not in tool_owners._NON_CATALOG_AGENT_FIELDS
    assert tool_owners._NON_CATALOG_AGENT_FIELDS.issubset(agent_fields)
    assert tool_owners._NON_CATALOG_ROUTER_FIELDS.issubset(router_fields)
    assert tool_owners._PROVENANCE_PRIVATE_FIELDS.isdisjoint(tool_owners._PER_AGENT_PRIVATE_FIELDS)
    assert (tool_owners._PROVENANCE_PRIVATE_FIELDS | tool_owners._PER_AGENT_PRIVATE_FIELDS).issubset(private_fields)

    # Fail-closed guard: any field not explicitly excluded (including future fields) appears in `_catalog_authority`.
    # Enable thread workers here: serialization omits false to preserve existing timed grant hashes.
    config = Config(agents={"helper": AgentConfig(display_name="Helper", thread_workers=True)})
    authority = tool_owners._catalog_authority(config, "helper")
    assert authority is not None
    expected_root = config_fields - tool_owners._SCOPED_CONFIG_FIELDS - tool_owners._NON_CATALOG_CONFIG_FIELDS
    assert set(authority) == expected_root | {"agent", "personal_agent_template", "private"}
    assert set(authority["defaults"]) == defaults_fields - tool_owners._NON_CATALOG_DEFAULTS_FIELDS
    assert set(authority["agent"]) == agent_fields - tool_owners._NON_CATALOG_AGENT_FIELDS - {"rooms"}
    assert set(authority["router"]) == router_fields - tool_owners._NON_CATALOG_ROUTER_FIELDS


@pytest.mark.parametrize("edit_name", _NON_CATALOG_EDITS)
def test_non_catalog_config_edits_preserve_catalog_authority(tmp_path: Path, edit_name: str) -> None:
    runtime = _runtime_context(test_runtime_paths(tmp_path))
    current = runtime.config.model_copy(deep=True)
    _NON_CATALOG_EDITS[edit_name](current)
    assert current.model_dump() != runtime.config.model_dump()

    assert tool_owners._catalog_authority(current, "helper") == tool_owners._catalog_authority(runtime.config, "helper")
    catalog = _catalog(replace(runtime, config_provider=lambda: current))
    assert tool_owners.check_prepared_catalog_authority(catalog, key=ToolKey("calculator", "calculate")) is current


@pytest.mark.parametrize("edit_name", _AUTHORITY_EDITS)
def test_security_and_tool_config_edits_invalidate_catalog_authority(tmp_path: Path, edit_name: str) -> None:
    runtime = _runtime_context(test_runtime_paths(tmp_path))
    current = runtime.config.model_copy(deep=True)
    _AUTHORITY_EDITS[edit_name](current)
    assert current.model_dump() != runtime.config.model_dump()

    assert tool_owners._catalog_authority(current, "helper") != tool_owners._catalog_authority(runtime.config, "helper")
    catalog = _catalog(replace(runtime, config_provider=lambda: current))
    with pytest.raises(PermissionError, match="no longer permits"):
        tool_owners.check_prepared_catalog_authority(catalog, key=ToolKey("calculator", "calculate"))

    if edit_name == "agent.thread_workers":
        catalog = _catalog(replace(runtime, config=current, config_provider=lambda: runtime.config))
        with pytest.raises(PermissionError, match="no longer permits"):
            tool_owners.check_prepared_catalog_authority(catalog, key=ToolKey("calculator", "calculate"))


@pytest.mark.parametrize("use_override", [False, True], ids=["template", "user-override"])
@pytest.mark.parametrize("edit", ["drop-other-room", "drop-active-room", "remove-tool"])
def test_personal_agent_prepared_catalog_room_reload(tmp_path: Path, use_override: bool, edit: str) -> None:
    """A roster-backed agent keeps its catalog only while its active room and tools remain permitted."""
    room_a = "!room:example.test"
    room_b = "!room-b:example.test"
    entry = PersonalAgentRosterEntry(
        template="assistant",
        user_id="@alice:example.test",
        username="alice",
        agent_name="assistant_alice",
        matrix_username=None,
        user_display_name="Alice",
        source_room_id=room_a,
    )
    paths = test_runtime_paths(tmp_path)
    roster = PersonalAgentRoster(entries=[entry])
    fields: dict[str, object] = {"rooms": [room_a, room_b], "tools": ["calculator"]}
    agent: dict[str, object] = {"display_name": "Assistant"}
    template: dict[str, object] = {"agent": agent}
    if use_override:
        template["users"] = {entry.user_id: fields}
    else:
        agent.update(fields)
        fields = agent
    data = {
        "models": {"default": {"provider": "openai", "id": "test-model"}},
        "defaults": {"tools": []},
        "personal_agents": {entry.template: template},
    }
    original = validate_config_with_runtime(data, paths, roster=roster)
    runtime = _runtime_context(paths, config=original, agent_name=entry.agent_name)
    assert original.agents[entry.agent_name].rooms == [runtime.room_id, room_b]

    if edit == "remove-tool":
        fields["tools"] = []
    else:
        fields["rooms"] = [room_a] if edit == "drop-other-room" else [room_b]
    current = validate_config_with_runtime(data, paths, roster=roster)
    catalog = _catalog(replace(runtime, config_provider=lambda: current))
    key = ToolKey("calculator", "calculate")
    if edit == "drop-other-room":
        assert tool_owners.check_prepared_catalog_authority(catalog, key=key) is current
    else:
        with pytest.raises(PermissionError, match="no longer permits"):
            tool_owners.check_prepared_catalog_authority(catalog, key=key)


@pytest.mark.asyncio
async def test_scheduler_list_reads_current_config_live(tmp_path: Path) -> None:
    """Scheduler listing reads live `current_config` so `timezone` reloads take effect without invalidating catalogs."""
    runtime = _runtime_context(test_runtime_paths(tmp_path))
    current = runtime.config.model_copy(deep=True)
    current.timezone = "America/Los_Angeles"
    live_runtime = replace(runtime, config_provider=lambda: current)

    scheduler_tools = SchedulerTools()
    seen_list_configs: list[Config] = []

    async def fake_list(**kwargs: object) -> str:
        config = kwargs["config"]
        assert isinstance(config, Config)
        seen_list_configs.append(config)
        return "ok"

    with (
        tool_runtime_context(live_runtime),
        patch("mindroom.custom_tools.scheduler.list_scheduled_tasks", side_effect=fake_list),
    ):
        assert await scheduler_tools.scheduler(action="list") == "ok"
    assert seen_list_configs == [current]
