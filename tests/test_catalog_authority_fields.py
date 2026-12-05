"""Catalog authority field classification, fail-closed schema guards, and live-reload tool behavior."""
# ruff: noqa: D103

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest

from mindroom import ai
from mindroom.agent_loop.model_loop import EMPTY_REQUEST, LoopHooks
from mindroom.agent_loop.run import run_agent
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
from mindroom.config.memory import AgentMemorySearchConfig, MemoryConfig
from mindroom.config.mid_turn import MidTurnConfig
from mindroom.config.models import (
    CompactionConfig,
    CompactionOverrideConfig,
    DefaultsConfig,
    ModelConfig,
    RouterConfig,
    ToolTracePreviewConfig,
)
from mindroom.config.participation import ParticipationConfig
from mindroom.config.personal_rooms import PersonalRoomsConfig
from mindroom.config.plugin import PluginEntryConfig
from mindroom.config.room_activity import AgentRoomActivityConfig, RoomActivityConfig
from mindroom.config.skill_learning import SkillLearningConfig
from mindroom.constants import RuntimePaths
from mindroom.custom_tools.compact_context import CompactContextTools
from mindroom.custom_tools.scheduler import SchedulerTools
from mindroom.history.mid_turn_compaction import mid_turn_compaction_hook
from mindroom.history.storage import has_queued_force_compaction, read_scope_state
from mindroom.history.summary_message import is_scope_summary
from mindroom.history.types import HistoryScope
from mindroom.llm.messages import Message
from mindroom.mcp.config import MCPServerConfig
from mindroom.message_target import MessageTarget
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.tool_system.tool_access import ToolKey
from tests.agent_loop.helpers import collect, context, spec
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.conftest import (
    bind_runtime_paths,
    install_model_providers,
    make_conversation_reader_mock,
    make_relation_lookup,
    make_turn_context,
    prepare_history_for_run_for_test,
    runtime_paths_for,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.fakes.summary_model import summary_model

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _runtime_context(
    tmp_path: Path,
    *,
    config: Config | None = None,
    agent_name: str = "helper",
) -> ToolRuntimeContext:
    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        config_dir=tmp_path,
        env_path=tmp_path / ".env",
        storage_root=tmp_path / "storage",
        control_state_root=tmp_path / "control",
    )
    bound = bind_runtime_paths(
        config
        if config is not None
        else Config(
            agents={agent_name: AgentConfig(display_name="Helper")},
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
            config=bound,
            runtime_paths=runtime_paths_for(bound),
            relations=make_relation_lookup(),
            conversation_reader=make_conversation_reader_mock(),
        ),
        correlation_id="correlation-1",
        membership_turn_id="$driving:example.test",
    )


def _catalog(runtime: ToolRuntimeContext) -> PreparedAgentToolCatalog:
    session = ConversationSession(session_id="session-1", kind="agent", owner_id="helper")
    return PreparedAgentToolCatalog(
        run=RunContext(run_id="generation-1", user_id=runtime.requester_id, session=session),
        authority=runtime,
        store=None,
        middleware=(),
        max_tool_calls_per_turn=None,
    )


_NON_CATALOG_EDITS: dict[str, Callable[[Config], object]] = {
    "config.judgments": lambda c: c.judgments.__setitem__("fast", LLMJudgmentConfig(provider="llm", model="default")),
    "config.room_defaults": lambda c: setattr(c.room_defaults, "listed", True),
    "config.rooms": lambda c: c.rooms.__setitem__("lobby", RoomConfig(display_name="Lobby")),
    "config.timezone": lambda c: setattr(c, "timezone", "America/Los_Angeles"),
    "defaults.automations": lambda c: setattr(c.defaults, "automations", [DreamingAutomation()]),
    "defaults.cheap_model": lambda c: setattr(c.defaults, "cheap_model", "default"),
    "defaults.coalescing": lambda c: setattr(c.defaults.coalescing, "debounce_ms", 500),
    "defaults.cold_cache": lambda c: setattr(c.defaults, "cold_cache", ColdCacheConfig(enabled=True)),
    "defaults.compaction": lambda c: setattr(
        c.defaults,
        "compaction",
        CompactionConfig(replay_window_tokens=32000),
    ),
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
    "agent.compaction": lambda c: setattr(
        c.agents["helper"],
        "compaction",
        CompactionOverrideConfig(replay_window_tokens=32000),
    ),
    "agent.context_files": lambda c: setattr(c.agents["helper"], "context_files", ["NOTES.md"]),
    "agent.max_tool_calls_from_history": lambda c: setattr(c.agents["helper"], "max_tool_calls_from_history", 4),
    "agent.mid_turn": lambda c: setattr(c.agents["helper"], "mid_turn", MidTurnConfig(enabled=True)),
    "agent.num_history_messages": lambda c: setattr(c.agents["helper"], "num_history_messages", 10),
    "agent.num_history_runs": lambda c: setattr(c.agents["helper"], "num_history_runs", 4),
    "agent.participation": lambda c: setattr(c.agents["helper"], "participation", ParticipationConfig(enabled=True)),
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
    "agent.contacts": lambda c: setattr(c.agents["helper"], "contacts", ContactsConfig()),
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
    config = Config(agents={"helper": AgentConfig(display_name="Helper")})
    authority = tool_owners._catalog_authority(config, "helper")
    assert authority is not None
    expected_root = config_fields - tool_owners._SCOPED_CONFIG_FIELDS - tool_owners._NON_CATALOG_CONFIG_FIELDS
    assert set(authority) == expected_root | {"agent", "personal_agent_template", "private"}
    assert set(authority["defaults"]) == defaults_fields - tool_owners._NON_CATALOG_DEFAULTS_FIELDS
    assert set(authority["agent"]) == agent_fields - tool_owners._NON_CATALOG_AGENT_FIELDS - {"rooms"}
    assert set(authority["router"]) == router_fields - tool_owners._NON_CATALOG_ROUTER_FIELDS


@pytest.mark.parametrize("edit_name", _NON_CATALOG_EDITS)
def test_non_catalog_config_edits_preserve_catalog_authority(tmp_path: Path, edit_name: str) -> None:
    runtime = _runtime_context(tmp_path)
    current = runtime.config.model_copy(deep=True)
    _NON_CATALOG_EDITS[edit_name](current)
    assert current.model_dump() != runtime.config.model_dump()

    assert tool_owners._catalog_authority(current, "helper") == tool_owners._catalog_authority(runtime.config, "helper")
    catalog = _catalog(replace(runtime, config_provider=lambda: current))
    assert tool_owners.check_prepared_catalog_authority(catalog, key=ToolKey("calculator", "calculate")) is current


@pytest.mark.parametrize("edit_name", _AUTHORITY_EDITS)
def test_security_and_tool_config_edits_invalidate_catalog_authority(tmp_path: Path, edit_name: str) -> None:
    runtime = _runtime_context(tmp_path)
    current = runtime.config.model_copy(deep=True)
    _AUTHORITY_EDITS[edit_name](current)
    assert current.model_dump() != runtime.config.model_dump()

    assert tool_owners._catalog_authority(current, "helper") != tool_owners._catalog_authority(runtime.config, "helper")
    catalog = _catalog(replace(runtime, config_provider=lambda: current))
    with pytest.raises(PermissionError, match="no longer permits"):
        tool_owners.check_prepared_catalog_authority(catalog, key=ToolKey("calculator", "calculate"))


@pytest.mark.asyncio
async def test_compact_context_next_reply_and_scheduler_list_read_current_config_live(tmp_path: Path) -> None:
    """Next-reply compaction scheduling and scheduler listing observe live `current_config` edits."""
    runtime = _runtime_context(tmp_path)
    current = runtime.config.model_copy(deep=True)
    current.defaults.compaction = CompactionConfig(enabled=False)
    current.timezone = "America/Los_Angeles"
    live_runtime = replace(runtime, config_provider=lambda: current)

    compact_tools = CompactContextTools("helper", runtime.config, runtime.runtime_paths, None)
    seen_compact_configs: list[Config] = []

    async def fake_schedule(**kwargs: object) -> str:
        config = kwargs["config"]
        assert isinstance(config, Config)
        seen_compact_configs.append(config)
        return "disabled"

    with (
        tool_runtime_context(live_runtime),
        patch("mindroom.custom_tools.compact_context.schedule_compaction_before_next_reply", side_effect=fake_schedule),
    ):
        result = await compact_tools.compact_context()
    assert "disabled" in result
    assert seen_compact_configs == [current]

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


@pytest.mark.asyncio
@pytest.mark.parametrize("reload_target", ["defaults.compaction", "agent.compaction"])
async def test_compact_context_after_hot_reload_enabling_compaction_never_drops_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reload_target: str,
) -> None:
    """When a hot-reload adds a summary model mid-turn, `compact_context` schedules for the next reply instead of dropping."""
    initial = Config(
        agents={
            "helper": AgentConfig(
                display_name="Helper",
                tools=["calculator", "compact_context"],
                model="default",
            ),
        },
        defaults=DefaultsConfig(tools=[]),
        memory=MemoryConfig(backend="none"),
        models={
            "default": ModelConfig(provider="openai", id="chat-model", context_window=None),
            "summary": ModelConfig(provider="openai", id="summary-model", context_window=48_000),
        },
    )
    initial.background_tool_jobs.enabled = False
    runtime = _runtime_context(tmp_path, config=initial)
    paths = runtime.runtime_paths

    reloaded = runtime.config.model_copy(deep=True)
    if reload_target == "defaults.compaction":
        reloaded.defaults.compaction = CompactionConfig(model="summary", reserve_tokens=500)
    else:
        reloaded.agents["helper"].compaction = CompactionOverrideConfig(model="summary", reserve_tokens=500)
    assert tool_owners._catalog_authority(reloaded, "helper") == tool_owners._catalog_authority(
        runtime.config,
        "helper",
    )

    # Simulate hot-reloading compaction config while the turn is already running with the initial hook policy (None).
    live_runtime = replace(runtime, config_provider=lambda: reloaded)
    chat_model = ScriptedModel(
        [
            calls(tool_call("calculate", "calc-1", action="add", a=2, b=3)),
            calls(tool_call("compact_context", "compact-1", focus="Keep API details")),
            answer("Done."),
        ],
    )
    install_model_providers(monkeypatch, {"default": chat_model, "summary": summary_model()})
    turn_ctx = replace(
        make_turn_context(
            "helper",
            session_id="session-1",
            room_id="!room:example.test",
            thread_id="$thread:example.test",
            requester_id="@alice:example.test",
        ),
        prompt="Compute then compact",
        execution_identity=live_runtime.execution_identity,
    )

    with tool_runtime_context(live_runtime):
        result = await ai.ai_response(turn_ctx, paths, runtime.config)

    assert result.text.endswith("Done.")
    [tool_message] = [m for m in chat_model.requests[-1].messages if m.tool_call_id == "compact-1"]
    assert tool_message.get_content_string() == "Compaction will run before the next reply in this conversation scope."

    storage = create_session_storage("helper", reloaded, paths, execution_identity=live_runtime.execution_identity)
    assert has_queued_force_compaction(storage, "session-1")
    stored = storage.load_session("session-1")
    assert stored is not None
    assert read_scope_state(stored).compaction_focus == "Keep API details"

    # Verify the queued request actually executes on the next reply under the reloaded config.
    summarize = AsyncMock(return_value="reloaded next-reply summary")
    with patch("mindroom.history.summarizer.generate_compaction_summary", new=summarize):
        prepared = await prepare_history_for_run_for_test(
            agent_name="helper",
            full_prompt="Next question",
            session_id="session-1",
            runtime_paths=paths,
            config=reloaded,
            execution_identity=live_runtime.execution_identity,
            storage=storage,
        )

    assert prepared.compaction_reply_outcome == "success"
    assert summarize.await_count == 1
    assert "Keep API details" in summarize.await_args.kwargs["summary_prompt"]
    after = storage.load_session("session-1")
    assert after is not None
    assert after.summary is not None
    assert after.summary.text == "reloaded next-reply summary"
    assert not has_queued_force_compaction(storage, "session-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reload_kind",
    ["replace_and_remove_alias", "edit_summary_model_in_place", "change_replay_window"],
)
async def test_compact_context_after_compaction_or_summary_model_reload_never_calls_stale_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reload_kind: str,
) -> None:
    """Replacing or editing the compaction model/policy mid-turn keeps the turn alive and schedules under live_config."""
    initial = Config(
        agents={
            "helper": AgentConfig(
                display_name="Helper",
                tools=["calculator", "compact_context"],
                model="default",
            ),
        },
        defaults=DefaultsConfig(
            tools=[],
            compaction=CompactionConfig(model="old_summary", replay_window_tokens=16_000, reserve_tokens=500),
        ),
        memory=MemoryConfig(backend="none"),
        models={
            "default": ModelConfig(provider="openai", id="chat-model", context_window=48_000),
            "old_summary": ModelConfig(provider="openai", id="old-model", context_window=48_000),
        },
    )
    initial.background_tool_jobs.enabled = False
    runtime = _runtime_context(tmp_path, config=initial)
    paths = runtime.runtime_paths

    reloaded = runtime.config.model_copy(deep=True)
    if reload_kind == "replace_and_remove_alias":
        del reloaded.models["old_summary"]
        reloaded.models["new_summary"] = ModelConfig(provider="anthropic", id="new-model", context_window=48_000)
        reloaded.defaults.compaction = CompactionConfig(
            model="new_summary",
            replay_window_tokens=16_000,
            reserve_tokens=500,
        )
        expected_next_alias = "new_summary"
    elif reload_kind == "edit_summary_model_in_place":
        reloaded.models["old_summary"] = ModelConfig(
            provider="anthropic",
            id="replaced-model",
            host="https://new.example.test",
            context_window=48_000,
        )
        expected_next_alias = "old_summary"
    else:
        reloaded.defaults.compaction = CompactionConfig(
            model="old_summary",
            replay_window_tokens=32_000,
            reserve_tokens=500,
        )
        expected_next_alias = "old_summary"

    # Subagent stays alive across the reload (catalog authority does not change).
    assert tool_owners._catalog_authority(reloaded, "helper") == tool_owners._catalog_authority(
        runtime.config,
        "helper",
    )
    live_runtime = replace(runtime, config_provider=lambda: reloaded)
    catalog = _catalog(live_runtime)
    assert (
        tool_owners.check_prepared_catalog_authority(catalog, key=ToolKey("compact_context", "compact_context"))
        is reloaded
    )

    chat_model = ScriptedModel(
        [
            calls(tool_call("calculate", "calc-1", action="add", a=20, b=22)),
            calls(tool_call("compact_context", "compact-1", focus="Keep migration plan")),
            answer("All done."),
        ],
    )
    stale_provider = summary_model(
        AssertionError("stale summary provider must not be called mid-turn"),
        model_id="old-model",
        provider="openai",
        default=None,
    )
    install_model_providers(monkeypatch, {"default": chat_model, "old_summary": stale_provider})
    turn_ctx = replace(
        make_turn_context(
            "helper",
            session_id="session-1",
            room_id="!room:example.test",
            thread_id="$thread:example.test",
            requester_id="@alice:example.test",
        ),
        prompt="Compute then compact",
        execution_identity=live_runtime.execution_identity,
    )

    with tool_runtime_context(live_runtime):
        result = await ai.ai_response(turn_ctx, paths, runtime.config)

    assert result.text.endswith("All done.")
    assert stale_provider.requests == []
    [tool_message] = [m for m in chat_model.requests[-1].messages if m.tool_call_id == "compact-1"]
    assert tool_message.get_content_string() == "Compaction will run before the next reply in this conversation scope."

    storage = create_session_storage(
        "helper",
        reloaded,
        paths,
        execution_identity=live_runtime.execution_identity,
    )
    assert has_queued_force_compaction(storage, "session-1")
    stored = storage.load_session("session-1")
    assert stored is not None
    assert read_scope_state(stored).compaction_focus == "Keep migration plan"

    # Next reply runs under reloaded config and sends history only to the replacement summary model.
    replacement_provider = summary_model("summary from reloaded provider", model_id="new-model", provider="anthropic")
    install_model_providers(
        monkeypatch,
        {
            "default": chat_model,
            expected_next_alias: replacement_provider,
            **({"old_summary": stale_provider} if expected_next_alias != "old_summary" else {}),
        },
    )
    prepared = await prepare_history_for_run_for_test(
        agent_name="helper",
        full_prompt="Next question",
        session_id="session-1",
        runtime_paths=paths,
        config=reloaded,
        execution_identity=live_runtime.execution_identity,
        storage=storage,
    )

    assert prepared.compaction_reply_outcome == "success"
    assert stale_provider.requests == []
    assert len(replacement_provider.requests) == 1
    assert any("Keep migration plan" in str(m.content) for m in replacement_provider.requests[0].messages)
    after = storage.load_session("session-1")
    assert after is not None
    assert after.summary is not None
    assert after.summary.text == "summary from reloaded provider"
    assert not has_queued_force_compaction(storage, "session-1")


@pytest.mark.asyncio
async def test_compact_context_after_hot_reload_removing_compaction_budget_returns_live_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If a hot-reload removes the summary model and context window, `compact_context` refuses without calling the old provider."""
    initial = Config(
        agents={
            "helper": AgentConfig(
                display_name="Helper",
                tools=["calculator", "compact_context"],
                model="default",
            ),
        },
        defaults=DefaultsConfig(
            tools=[],
            compaction=CompactionConfig(model="old_summary", reserve_tokens=500),
        ),
        memory=MemoryConfig(backend="none"),
        models={
            "default": ModelConfig(provider="openai", id="chat-model", context_window=48_000),
            "old_summary": ModelConfig(provider="openai", id="old-model", context_window=48_000),
        },
    )
    initial.background_tool_jobs.enabled = False
    runtime = _runtime_context(tmp_path, config=initial)
    paths = runtime.runtime_paths

    reloaded = runtime.config.model_copy(deep=True)
    del reloaded.models["old_summary"]
    reloaded.defaults.compaction = CompactionConfig()
    reloaded.models["default"] = ModelConfig(provider="openai", id="chat-model", context_window=None)
    live_runtime = replace(runtime, config_provider=lambda: reloaded)

    chat_model = ScriptedModel(
        [
            calls(tool_call("calculate", "calc-1", action="add", a=1, b=2)),
            calls(tool_call("compact_context", "compact-1", focus="Keep notes")),
            answer("Handled."),
        ],
    )
    stale_provider = summary_model(
        AssertionError("removed summary provider must not be called"),
        model_id="old-model",
        provider="openai",
        default=None,
    )
    install_model_providers(monkeypatch, {"default": chat_model, "old_summary": stale_provider})
    turn_ctx = replace(
        make_turn_context(
            "helper",
            session_id="session-1",
            room_id="!room:example.test",
            thread_id="$thread:example.test",
            requester_id="@alice:example.test",
        ),
        prompt="Compute then try compacting",
        execution_identity=live_runtime.execution_identity,
    )

    with tool_runtime_context(live_runtime):
        result = await ai.ai_response(turn_ctx, paths, runtime.config)

    assert result.text.endswith("Handled.")
    assert stale_provider.requests == []
    [tool_message] = [m for m in chat_model.requests[-1].messages if m.tool_call_id == "compact-1"]
    assert "no context_window is configured on the active model" in tool_message.get_content_string()
    storage = create_session_storage(
        "helper",
        reloaded,
        paths,
        execution_identity=live_runtime.execution_identity,
    )
    assert not has_queued_force_compaction(storage, "session-1")


@pytest.mark.asyncio
async def test_compact_context_mid_turn_hook_still_runs_after_unrelated_non_catalog_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unrelated non-catalog reloads (timezone, judgments, unrelated models) still allow immediate mid-turn compaction."""
    initial = Config(
        agents={
            "helper": AgentConfig(
                display_name="Helper",
                tools=["calculator", "compact_context"],
                model="default",
            ),
        },
        defaults=DefaultsConfig(
            tools=[],
            compaction=CompactionConfig(model="summary", replay_window_tokens=16_000, reserve_tokens=500),
        ),
        memory=MemoryConfig(backend="none"),
        models={
            "default": ModelConfig(provider="openai", id="chat-model", context_window=48_000),
            "summary": ModelConfig(provider="openai", id="summary-model", context_window=48_000),
        },
    )
    initial.background_tool_jobs.enabled = False
    runtime = _runtime_context(tmp_path, config=initial)
    paths = runtime.runtime_paths

    reloaded = runtime.config.model_copy(deep=True)
    reloaded.timezone = "America/Los_Angeles"
    reloaded.judgments["fast"] = LLMJudgmentConfig(provider="llm", model="default")
    reloaded.models["unrelated"] = ModelConfig(provider="openai", id="other-model", context_window=16_000)
    live_runtime = replace(runtime, config_provider=lambda: reloaded)

    chat_model = ScriptedModel(
        [
            calls(tool_call("calculate", "calc-1", action="add", a=20, b=22)),
            calls(tool_call("compact_context", "compact-1", focus="Keep decisions")),
            answer("All done."),
        ],
    )
    summary_provider = summary_model("mid-turn summary after unrelated reload")
    install_model_providers(monkeypatch, {"default": chat_model, "summary": summary_provider})
    turn_ctx = replace(
        make_turn_context(
            "helper",
            session_id="session-1",
            room_id="!room:example.test",
            thread_id="$thread:example.test",
            requester_id="@alice:example.test",
        ),
        prompt="Compute then compact mid-turn",
        execution_identity=live_runtime.execution_identity,
    )

    with tool_runtime_context(live_runtime):
        result = await ai.ai_response(turn_ctx, paths, runtime.config)

    assert result.text.endswith("All done.")
    assert len(summary_provider.requests) == 1
    assert any("Keep decisions" in str(m.content) for m in summary_provider.requests[0].messages)
    assert any(
        is_scope_summary(message) and "mid-turn summary after unrelated reload" in str(message.content)
        for message in chat_model.requests[-1].messages
    )
    storage = create_session_storage(
        "helper",
        runtime.config,
        paths,
        execution_identity=live_runtime.execution_identity,
    )
    persisted = storage.load_session("session-1")
    assert persisted is not None
    assert persisted.summary is not None
    assert persisted.summary.text == "mid-turn summary after unrelated reload"
    assert not has_queued_force_compaction(storage, "session-1")


@pytest.mark.asyncio
async def test_mid_turn_compaction_hook_without_policy_preserves_pending_request(tmp_path: Path) -> None:
    """A mid-turn hook built with no usable compaction policy does not consume pending requests it cannot execute."""
    runtime = _runtime_context(
        tmp_path,
        config=Config(
            agents={"helper": AgentConfig(display_name="Helper")},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="openai", id="chat-model", context_window=None)},
        ),
    )
    scope = HistoryScope(kind="agent", scope_id="helper")
    model = ScriptedModel([answer("ok")])
    hook = mid_turn_compaction_hook(
        config=runtime.config,
        runtime_paths=runtime.runtime_paths,
        scope=scope,
        model_name="default",
        model=model,
        history_settings=runtime.config.resolve_scope("helper").history_settings,
        storage=None,
        replay_plan=None,
        prompt_id=None,
        lifecycle=None,
        turn_recorder=None,
    )
    run = replace(context(), compaction_requests={scope: "Keep errors"})

    await collect(
        run_agent(
            spec(model),
            [Message(role="user", content="Hello")],
            ctx=run,
            persist=None,
            request_template=EMPTY_REQUEST,
            hooks=LoopHooks(before_request=(hook,)),
        ),
    )

    assert run.compaction_requests == {scope: "Keep errors"}
