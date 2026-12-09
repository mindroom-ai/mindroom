"""Authorization and registration for the retained usage tool."""

from __future__ import annotations

import inspect
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

import mindroom.tools  # noqa: F401
from mindroom.config.agent import AgentConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ToolConfigEntry
from mindroom.custom_tools.usage_stats import UsageStatsTools
from mindroom.llm.runs import RunRecord
from mindroom.llm.usage import RunMetrics, TokenCounts
from mindroom.message_target import MessageTarget
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext
from mindroom.tool_system.toolkits import adapt_toolkit
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.support.sessions import persist_session, seed_session_metrics

if TYPE_CHECKING:
    from pathlib import Path


class _Report:
    def __init__(self, scope: str) -> None:
        self.scope = scope

    def to_dict(self) -> dict[str, object]:
        return {"scope": self.scope, "totals": {"total_tokens": 10}}


def test_usage_endpoints_only_accept_optional_daily_breakdown() -> None:
    """Callers can request daily detail without redirecting the report's scope."""
    parameters = inspect.signature(UsageStatsTools.usage_stats).parameters
    assert tuple(parameters) == ("self", "action", "include_daily")
    assert parameters["include_daily"].default is False


def _context(
    tmp_path: Path,
    *,
    requester_id: str = "@alice:example.test",
    administrators: list[str] | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> ToolRuntimeContext:
    config = bind_runtime_paths(
        Config(
            agents={"usage": AgentConfig(display_name="Usage")},
            administrators=administrators or [],
            authorization=AuthorizationConfig(
                aliases=aliases or {},
            ),
        ),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    return ToolRuntimeContext(
        agent_name="usage",
        target=MessageTarget.resolve(
            room_id="!usage:example.test",
            thread_id="$thread:example.test",
            reply_to_event_id=None,
        ),
        requester_id=requester_id,
        client=AsyncMock(),
        config=config,
        runtime_paths=runtime_paths,
        plugins=config_plugins(config, runtime_paths),
        conversation_reader=make_conversation_reader_mock(),
        relations=make_relation_lookup(),
    )


def _offered_actions(toolkit: UsageStatsTools) -> tuple[list[str], str]:
    [function] = adapt_toolkit(toolkit).functions
    assert function.name == "usage_stats"
    return list(function.parameters["properties"]["action"]["enum"]), function.description or ""


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [False, True])
@pytest.mark.parametrize("include_daily", [None, False, True])
async def test_usage_tool_optionally_returns_daily_tokens_from_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    admin: bool,
    include_daily: bool | None,
) -> None:
    """Both tool entry points expose daily tokens only when explicitly requested."""
    context = _context(tmp_path, administrators=["@alice:example.test"])
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.get_tool_runtime_context", lambda: context)
    storage = create_agent_state_storage(
        "usage",
        context.runtime_paths.storage_root / "agent_state" / "agents" / "usage",
    )
    persist_session(
        storage,
        ConversationSession(
            kind="agent",
            session_id="session-1",
            owner_id="usage",
            runs=[
                RunRecord(
                    run_id="run-1",
                    user_id="@alice:example.test",
                    model_provider="test-provider",
                    model="test-model",
                    created_at=int(datetime(2026, 9, 15, tzinfo=UTC).timestamp()),
                    metrics=RunMetrics(
                        tokens=TokenCounts(
                            input_tokens=12,
                            output_tokens=8,
                            total_tokens=20,
                            cache_read_tokens=9,
                            cache_write_tokens=2,
                        ),
                    ),
                ),
            ],
        ),
    )
    seed_session_metrics(storage, "session-1", {"total_tokens": 100})
    toolkit = UsageStatsTools(agent_name="usage", admin_scope=admin)
    action = "all" if admin else "self"

    payload = json.loads(
        await toolkit.usage_stats(action)
        if include_daily is None
        else await toolkit.usage_stats(action, include_daily=include_daily),
    )

    assert payload["status"] == "ok"
    assert payload["totals"]["total_tokens"] == (100 if admin else 20)
    if include_daily:
        assert len(payload["daily_breakdown"]) == 1
        assert payload["daily_breakdown"][0]["date"] == "2026-09-15"
        assert payload["daily_breakdown"][0]["totals"]["total_tokens"] == 20
        assert payload["daily_breakdown"][0]["run_count"] == 1
        assert payload["daily_breakdown"][0]["model_breakdown"] == payload["model_breakdown"]
        model = payload["daily_breakdown"][0]["model_breakdown"][0]
        assert (model["provider"], model["model"]) == ("test-provider", "test-model")
        assert model["totals"]["input_tokens"] == 12
        assert model["totals"]["output_tokens"] == 8
        assert model["totals"]["cache_read_tokens"] == 9
        assert model["totals"]["cache_write_tokens"] == 2
        assert payload["daily_coverage"]["unavailable_sources"] == 0
        if admin:
            assert payload["user_breakdown"][0]["daily_breakdown"] == payload["daily_breakdown"]
    else:
        assert "daily_breakdown" not in payload
        assert "daily_coverage" not in payload
        if admin:
            assert "daily_breakdown" not in payload["user_breakdown"][0]


@pytest.mark.asyncio
async def test_get_my_usage_uses_bound_agent_and_canonical_requester(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Callers cannot redirect a self report to another agent or alias identity."""
    context = _context(
        tmp_path,
        requester_id="@telegram-alice:example.test",
        aliases={"@alice:example.test": ["@telegram-alice:example.test"]},
    )
    collect = Mock(return_value=_Report("self"))
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.collect_self_usage", collect)

    payload = json.loads(await UsageStatsTools(agent_name="usage").usage_stats("self"))

    assert payload == {
        "status": "ok",
        "tool": "usage_stats",
        "scope": "self",
        "totals": {"total_tokens": 10},
    }
    assert collect.call_args.kwargs["agent_name"] == "usage"
    assert collect.call_args.kwargs["requester_id"] == "@alice:example.test"
    assert collect.call_args.kwargs["execution_identity"].agent_name == "usage"


@pytest.mark.asyncio
async def test_private_usage_requires_a_requester(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A call that runs for no requester gets no usage report."""
    context = _context(tmp_path, requester_id="")
    collect = Mock(return_value=_Report("private"))
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.collect_private_usage", collect)

    payload = json.loads(await UsageStatsTools(agent_name="usage").usage_stats("private"))

    assert payload["code"] == "context_unavailable"
    collect.assert_not_called()


def test_admin_action_is_offered_only_when_configured() -> None:
    """The `all` action is narrowed out of the schema and description unless `admin_scope=True`."""
    standard_enum, standard_desc = _offered_actions(UsageStatsTools(agent_name="usage"))
    admin_enum, admin_desc = _offered_actions(UsageStatsTools(agent_name="usage", admin_scope=True))

    assert standard_enum == ["self", "private"]
    assert "- `all`:" not in standard_desc
    assert "- `self`:" in standard_desc
    assert "- `private`:" in standard_desc
    assert admin_enum == ["self", "private", "all"]
    assert "- `all`:" in admin_desc


def test_registration_keeps_usage_stats_local_and_configurable() -> None:
    """Tool metadata preserves the local primary execution boundary."""
    metadata = builtin_tool_registry().entries["usage_stats"]

    assert metadata.function_names == ("usage_stats",)
    assert metadata.default_execution_target.value == "primary"
    assert metadata.config_fields is None
    assert [field.name for field in metadata.agent_override_fields or []] == ["admin_scope"]


def test_admin_scope_requires_an_agent_override(tmp_path: Path) -> None:
    """A deployment-wide stored value cannot grant an ordinary agent admin scope."""
    runtime_paths = test_runtime_paths(tmp_path)

    ordinary_toolkit = get_tool_by_name(
        "usage_stats",
        runtime_paths,
        credential_overrides={"admin_scope": True},
        runs_in_worker=False,
        worker_target=None,
        tools=builtin_tool_registry(),
    )
    admin_toolkit = get_tool_by_name(
        "usage_stats",
        runtime_paths,
        tool_config_overrides={"admin_scope": True},
        runs_in_worker=False,
        worker_target=None,
        tools=builtin_tool_registry(),
    )

    assert _offered_actions(ordinary_toolkit)[0] == ["self", "private"]
    assert _offered_actions(admin_toolkit)[0] == ["self", "private", "all"]


def test_admin_scope_is_rejected_from_default_tools(tmp_path: Path) -> None:
    """A default tool entry cannot grant an agent-only authorization field."""
    config = Config(
        agents={"usage": AgentConfig(display_name="Usage")},
        defaults=DefaultsConfig(
            tools=[ToolConfigEntry(name="usage_stats", overrides={"admin_scope": True})],
        ),
    )

    with pytest.raises(ValueError, match=r"defaults.tools.*admin_scope"):
        bind_runtime_paths(config, test_runtime_paths(tmp_path))


def test_admin_scope_is_valid_on_an_agent_tool_entry(tmp_path: Path) -> None:
    """The admin authorization field remains available on one explicit agent."""
    config = Config(
        agents={
            "usage": AgentConfig(
                display_name="Usage",
                tools=[ToolConfigEntry(name="usage_stats", overrides={"admin_scope": True})],
            ),
        },
    )

    bound = bind_runtime_paths(config, test_runtime_paths(tmp_path))

    usage_entry = next(entry for entry in bound.resolve_agent("usage").tools.authored if entry.name == "usage_stats")
    assert usage_entry.tool_config_overrides == {"admin_scope": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("include_daily", [False, True])
async def test_admin_rejects_non_global_requester_before_collection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    include_daily: bool,
) -> None:
    """An admin-scoped tool still requires a canonical global user."""
    context = _context(tmp_path, requester_id="@outsider:example.test", administrators=["@admin:example.test"])
    collect = Mock()
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.collect_admin_usage", collect)

    payload = json.loads(
        await UsageStatsTools(agent_name="usage", admin_scope=True).usage_stats("all", include_daily=include_daily),
    )

    assert payload["code"] == "authorization_error"
    collect.assert_not_called()


@pytest.mark.asyncio
async def test_admin_rejects_a_mismatched_runtime_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An admin-scoped toolkit remains bound to the agent that received the override."""
    context = _context(tmp_path, requester_id="@admin:example.test", administrators=["@admin:example.test"])
    collect = Mock()
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.collect_admin_usage", collect)

    payload = json.loads(await UsageStatsTools(agent_name="other", admin_scope=True).usage_stats("all"))

    assert payload["code"] == "authorization_error"
    collect.assert_not_called()


@pytest.mark.asyncio
async def test_admin_allows_canonical_global_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured global user alias can use the aggregate endpoint."""
    context = _context(
        tmp_path,
        requester_id="@telegram-admin:example.test",
        administrators=["@admin:example.test"],
        aliases={"@admin:example.test": ["@telegram-admin:example.test"]},
    )
    collect = Mock(return_value=_Report("admin"))
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.collect_admin_usage", collect)

    payload = json.loads(await UsageStatsTools(agent_name="usage", admin_scope=True).usage_stats("all"))

    assert payload["status"] == "ok"
    assert collect.call_args.kwargs["config"] is context.current_config
    assert collect.call_args.kwargs["runtime_paths"] == context.runtime_paths


@pytest.mark.asyncio
async def test_admin_rejects_alias_only_global_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a canonical ID in administrators grants the established admin role."""
    context = _context(
        tmp_path,
        requester_id="@admin:example.test",
        administrators=["@telegram-admin:example.test"],
        aliases={"@admin:example.test": ["@telegram-admin:example.test"]},
    )
    collect = Mock()
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.collect_admin_usage", collect)

    payload = json.loads(await UsageStatsTools(agent_name="usage", admin_scope=True).usage_stats("all"))

    assert payload["code"] == "authorization_error"
    collect.assert_not_called()


@pytest.mark.asyncio
async def test_usage_stats_defense_in_depth_for_all_without_admin_scope_and_invalid_action(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling action='all' without admin_scope still fails with authorization_error; unknown actions return invalid_action."""
    context = _context(tmp_path, requester_id="@admin:example.test", administrators=["@admin:example.test"])
    collect = Mock()
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr("mindroom.custom_tools.usage_stats.collect_admin_usage", collect)
    toolkit = UsageStatsTools(agent_name="usage", admin_scope=False)

    denied = json.loads(await toolkit.usage_stats("all"))
    invalid = json.loads(await toolkit.usage_stats("unknown"))  # type: ignore[arg-type]

    assert denied["code"] == "authorization_error"
    assert invalid["code"] == "invalid_action"
    collect.assert_not_called()
