"""Turn-owned CLI authority and untrusted protocol contracts."""
# ruff: noqa: D103

from __future__ import annotations

import weakref
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import nio
import pytest
from pydantic import ValidationError

from mindroom.agent_cli.lifetime import response_cli_lifetime
from mindroom.agent_cli.protocol import ToolCallOperation, ToolCallReceipt, ToolDescribeOperation, parse_operation
from mindroom.agent_cli.response_owner import bind_response_owner
from mindroom.agent_cli.session import (
    CONFIG_RELOAD_CALL,
    CliAuthenticationError,
    CliCatalogReloadedError,
    CliOperationError,
    TurnToolBridge,
    cli_turn_owner,
)
from mindroom.agent_loop.spec import RunContext
from mindroom.approval import tool_owners
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, AgentThreadExportConfig, RoomConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.approval import ApprovalRuleConfig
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
from mindroom.mcp.config import MCPServerConfig
from mindroom.message_target import MessageTarget
from mindroom.response_turn import ResponseTurnContext
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.agent_tool_calls import DeferredAgentToolkit, PreparedAgentToolCatalog
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.toolkits import adapt_toolkit
from tests.access_schema_support import (
    OBSERVER_USER_ID,
    joined_members_response,
    member_event,
    refresh_memberships,
    with_responder_access,
)
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.conftest import (
    bind_runtime_paths,
    gc_paused,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
)
from tests.minimal_agent_fixtures import (  # noqa: F401 - agent_cli_api is a pytest fixture
    agent_cli_api,
    settled_receipt,
)
from tests.runtime_fakes import ready_runtime

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.agent_cli.lifetime import CliTurnLifetime
    from mindroom.agent_cli.session import TurnToolRegistry
    from mindroom.agent_cli.turn import LiveTurnTools
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.toolkits import AdaptedToolkit


def _runtime_context(tmp_path: Path, *, cli_registry: TurnToolRegistry | None = None) -> ToolRuntimeContext:
    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        config_dir=tmp_path,
        env_path=tmp_path / ".env",
        storage_root=tmp_path / "storage",
        control_state_root=tmp_path / "control",
    )
    config = bind_runtime_paths(
        Config(
            agents={"helper": AgentConfig(display_name="Helper")},
            defaults=DefaultsConfig(tools=[]),
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
        paths,
    )
    orchestrator = None
    if cli_registry is not None:
        orchestrator = SimpleNamespace(config=config, agent_cli_registry=cli_registry, budgets=None)
    return replace(
        make_test_tool_runtime_context(
            agent_name="helper",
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
            runtime_paths=runtime_paths_for(config),
            relations=make_relation_lookup(),
            conversation_reader=make_conversation_reader_mock(),
            orchestrator=orchestrator,
        ),
        correlation_id="correlation-1",
        membership_turn_id="$driving:example.test",
    )


def _turn_context() -> ResponseTurnContext:
    return ResponseTurnContext(
        entity_label="helper",
        session_id="session-1",
        run_id="generation-1",
        correlation_id="correlation-1",
        reply_to_event_id="$reply:example.test",
        room_id="!room:example.test",
        thread_id="$thread:example.test",
        requester_id="@alice:example.test",
        matrix_run_metadata=None,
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


def _bound_owner(
    catalog: PreparedAgentToolCatalog,
    lifetime: CliTurnLifetime,
    tmp_path: Path,
    *,
    reload_ends_run: bool = False,
) -> LiveTurnTools:
    return bind_response_owner(
        catalog,
        lifetime=lifetime,
        response_context=_turn_context(),
        context_documents={},
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
        delegation_depth=0,
        refresh_scheduler=None,
        reload_ends_run=reload_ends_run,
    )


def test_owner_factory_binds_exact_runtime_and_turn_identity(tmp_path: Path) -> None:
    owner = cli_turn_owner(_runtime_context(tmp_path), _turn_context())

    assert owner.turn_id == "$driving:example.test"
    assert owner.generation == "generation-1"
    assert owner.execution_identity.agent_name == "helper"
    assert owner.execution_identity.requester_id == "@alice:example.test"


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("reload_ends_run", [False, True], ids=["standard", "minimal"])
async def test_a_reload_that_changed_the_agents_tools_refuses_a_cli_call_before_binding_its_toolkit(
    tmp_path: Path,
    reload_ends_run: bool,
) -> None:
    """A catalog a reload invalidated builds no toolkit for a CLI call; the call fails as unavailable.

    Only a minimal turn's refusal also reports the control call that stops its run.
    """
    runtime = _runtime_context(tmp_path)
    current = runtime.config.model_copy(deep=True)
    current.agents["helper"].tools = ["calculator"]
    runtime = replace(
        runtime,
        orchestrator=ready_runtime(runtime.config, runtime.runtime_paths),
        config_provider=lambda: current,
    )
    catalog = _catalog(runtime)
    catalog.bind = AsyncMock()
    async with response_cli_lifetime() as lifetime:
        owner = _bound_owner(catalog, lifetime, tmp_path, reload_ends_run=reload_ends_run)
        async with owner._window("bash") as window:
            receipt = await owner.operation(
                window=window,
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="calculator",
                    function="calculate",
                ),
            )
            receipt = await settled_receipt(owner, receipt["call_id"])

    assert receipt["status"] == "failed"
    assert "This MindRoom call did not run: the configuration was reloaded" in receipt["outcome"]
    # No receipt says the turn stopped; only a minimal turn's refusal stops its run.
    assert "turn stopped" not in receipt["outcome"]
    assert [call.tool_name for call in owner.control_calls] == ([CONFIG_RELOAD_CALL] if reload_ends_run else [])
    catalog.bind.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize(
    ("initial_rules", "reloaded_rules", "should_refuse"),
    [
        ([], [ApprovalRuleConfig(match="google_drive_*", script="approval_other_agent_only.py")], False),
        ([], [ApprovalRuleConfig(match="calculate", script="approval_other_agent_only.py")], True),
        ([], [ApprovalRuleConfig(match="calculate", agents="other_agent", action="require_approval")], False),
        (
            [ApprovalRuleConfig(match="calculate", arguments={"flag": True}, action="require_approval")],
            [ApprovalRuleConfig(match="calculate", arguments={"flag": 1}, action="require_approval")],
            True,
        ),
    ],
    ids=[
        "unrelated_rule_survives",
        "matching_rule_refuses_before_bind",
        "other_agent_rule_survives",
        "bool_to_int_argument_edit_refuses_before_bind",
    ],
)
async def test_a_reload_adding_approval_rules_checks_only_the_called_tool_before_binding(
    tmp_path: Path,
    initial_rules: list[ApprovalRuleConfig],
    reloaded_rules: list[ApprovalRuleConfig],
    should_refuse: bool,
) -> None:
    runtime = _runtime_context(tmp_path)
    runtime.config.tool_approval.rules = initial_rules
    current = runtime.config.model_copy(deep=True)
    current.tool_approval.rules = reloaded_rules
    runtime = replace(
        runtime,
        orchestrator=ready_runtime(runtime.config, runtime.runtime_paths),
        config_provider=lambda: current,
    )
    catalog = _catalog(runtime)
    catalog.bind = AsyncMock(side_effect=ValueError("reached bind"))
    async with response_cli_lifetime() as lifetime:
        owner = _bound_owner(catalog, lifetime, tmp_path, reload_ends_run=True)
        async with owner._window("bash") as window:
            receipt = await owner.operation(
                window=window,
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="calculator",
                    function="calculate",
                ),
            )
            receipt = await settled_receipt(owner, receipt["call_id"])

    if should_refuse:
        assert "This MindRoom call did not run: the configuration was reloaded" in receipt["outcome"]
        assert [call.tool_name for call in owner.control_calls] == [CONFIG_RELOAD_CALL]
        catalog.bind.assert_not_awaited()
    else:
        assert owner.control_calls == []
        catalog.bind.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_a_closed_response_owner_is_freed_without_a_garbage_collection(tmp_path: Path) -> None:
    """The owner's authorization holds no reference cycle, so once its response ends the owner and its catalog go."""
    runtime = _runtime_context(tmp_path)
    catalog = _catalog(replace(runtime, orchestrator=ready_runtime(runtime.config, runtime.runtime_paths)))
    async with response_cli_lifetime() as lifetime:
        owner = _bound_owner(catalog, lifetime, tmp_path)
    released = [weakref.ref(owner), weakref.ref(catalog)]
    with gc_paused():
        del owner, catalog
        assert [reference() for reference in released] == [None, None]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("entity_label", "other"),
        ("session_id", "other"),
        ("run_id", None),
        ("correlation_id", "other"),
        ("reply_to_event_id", "$other"),
        ("room_id", "!other:example.test"),
        ("thread_id", "$other"),
        ("requester_id", "@mallory:example.test"),
    ],
)
def test_owner_factory_rejects_mismatched_or_missing_turn_identity(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError, match="CLI turn owner"):
        cli_turn_owner(_runtime_context(tmp_path), replace(_turn_context(), **{field: value}))


def test_owner_factory_rejects_team_context_and_missing_turn(tmp_path: Path) -> None:
    runtime = _runtime_context(tmp_path)

    with pytest.raises(ValueError, match="agent dispatch"):
        cli_turn_owner(replace(runtime, agent_name="team"), replace(_turn_context(), entity_label="team"))
    with pytest.raises(ValueError, match="turn"):
        cli_turn_owner(replace(runtime, membership_turn_id=None), _turn_context())


def test_owner_factory_falls_back_to_runtime_turn_id_when_membership_turn_id_is_missing(tmp_path: Path) -> None:
    runtime = _runtime_context(tmp_path)

    fallback = cli_turn_owner(replace(runtime, membership_turn_id=None, turn_id="child-turn-1"), _turn_context())
    assert fallback.turn_id == "child-turn-1"

    preferred = cli_turn_owner(replace(runtime, turn_id="child-turn-1"), _turn_context())
    assert preferred.turn_id == "$driving:example.test"


@pytest.mark.parametrize("revoke_first", [False, True])
def test_bridge_cannot_issue_another_grant(tmp_path: Path, revoke_first: bool) -> None:
    owner = cli_turn_owner(_runtime_context(tmp_path), _turn_context())
    bridge = TurnToolBridge(owner)
    bridge.issue(now_ns=10, expires_at_ns=20)
    if revoke_first:
        bridge.revoke()
    with pytest.raises(RuntimeError, match="grant"):
        bridge.issue(now_ns=30, expires_at_ns=100)


def test_bridge_hashes_tokens_caps_expiry_and_authenticates_bearer(tmp_path: Path) -> None:
    owner = cli_turn_owner(_runtime_context(tmp_path), _turn_context())
    bridge = TurnToolBridge(owner)

    grant = bridge.issue(now_ns=10, expires_at_ns=10 + 48 * 60 * 60 * 1_000_000_000)

    assert grant.raw_token
    assert grant.raw_token not in repr(grant)
    assert grant.expires_at_ns == 10 + 24 * 60 * 60 * 1_000_000_000
    assert grant.raw_token not in repr(bridge._grant)
    assert bridge.authenticate(grant.raw_token, now_ns=11) == owner
    with pytest.raises(CliAuthenticationError):
        bridge.authenticate("wrong-token", now_ns=11)


def test_bridge_expiry_revocation_resume_and_restart_fail_closed(tmp_path: Path) -> None:
    owner = cli_turn_owner(_runtime_context(tmp_path), _turn_context())
    bridge = TurnToolBridge(owner)
    expired = bridge.issue(now_ns=10, expires_at_ns=20)
    with pytest.raises(CliAuthenticationError):
        bridge.authenticate(expired.raw_token, now_ns=20)

    bridge = TurnToolBridge(owner)
    revoked = bridge.issue(now_ns=30, expires_at_ns=100)
    bridge.revoke()
    with pytest.raises(CliAuthenticationError):
        bridge.authenticate(revoked.raw_token, now_ns=31)

    resumed_owner = replace(owner, generation="generation-2")
    resumed_bridge = TurnToolBridge(resumed_owner)
    resumed = resumed_bridge.issue(now_ns=40, expires_at_ns=100)
    assert resumed_bridge.authenticate(resumed.raw_token, now_ns=41) == resumed_owner
    with pytest.raises(CliAuthenticationError):
        TurnToolBridge(resumed_owner).authenticate(resumed.raw_token, now_ns=41)


def test_call_payload_cannot_choose_identity_or_worker() -> None:
    base = {
        "operation": "tools.call",
        "call_id": "12345678-1234-4234-8234-123456789abc",
        "toolkit": "calculator",
        "function": "calculate",
        "arguments": {"a": 1, "nested": {"requester_id": "legitimate-tool-data"}},
    }
    for forbidden in ("requester_id", "agent_name", "worker_id", "turn_id", "generation", "room_id"):
        with pytest.raises(ValidationError):
            ToolCallOperation.model_validate({**base, forbidden: "forged"})
    assert ToolCallOperation.model_validate(base).arguments["nested"] == {"requester_id": "legitimate-tool-data"}


def test_protocol_requires_uuid_object_arguments_and_known_operation() -> None:
    base = {
        "operation": "tools.call",
        "call_id": "12345678-1234-4234-8234-123456789abc",
        "toolkit": "calculator",
        "function": "calculate",
        "arguments": {},
    }
    assert isinstance(parse_operation(base), ToolCallOperation)
    assert isinstance(parse_operation({**base, "call_id": "12345678-1234-1234-8234-123456789abc"}), ToolCallOperation)
    with pytest.raises(ValidationError):
        parse_operation({**base, "call_id": "not-a-uuid"})
    with pytest.raises(ValidationError):
        parse_operation({**base, "arguments": [1, 2]})
    with pytest.raises(ValidationError):
        parse_operation({"operation": "arbitrary.method"})


def test_call_canonical_arguments_reject_nonfinite_values_and_have_stable_serialization() -> None:
    operation = ToolCallOperation.model_validate(
        {
            "operation": "tools.call",
            "call_id": "12345678-1234-4234-8234-123456789abc",
            "toolkit": "calculator",
            "function": "calculate",
            "arguments": {"b": 2, "a": 1},
        },
    )
    assert operation.canonical_arguments_json == '{"a":1,"b":2}'
    with pytest.raises(ValidationError, match="strict JSON"):
        ToolCallOperation.model_validate(
            {
                "operation": "tools.call",
                "call_id": "12345678-1234-4234-8234-123456789abc",
                "toolkit": "calculator",
                "function": "calculate",
                "arguments": {"value": float("nan")},
            },
        )
    with pytest.raises(ValidationError, match="64 KiB"):
        ToolCallOperation.model_validate(
            {
                "operation": "tools.call",
                "call_id": "12345678-1234-4234-8234-123456789abc",
                "toolkit": "calculator",
                "function": "calculate",
                "arguments": {"value": "x" * (64 * 1024)},
            },
        )


def test_receipt_model_forbids_identity_and_routing_fields() -> None:
    receipt = {
        "call_id": "12345678-1234-4234-8234-123456789abc",
        "toolkit": "calculator",
        "function": "calculate",
        "status": "queued",
    }
    assert ToolCallReceipt.model_validate(receipt).status == "queued"
    with pytest.raises(ValidationError):
        ToolCallReceipt.model_validate({**receipt, "requester_id": "@mallory:example.test"})


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize(
    ("change", "should_refuse"),
    [
        ("tool_approval_rule", True),
        ("tool_approval_bool_to_int", True),
        ("catalog_tools", True),
        ("prompt_and_model", False),
    ],
)
async def test_reload_refuses_shorthand_describe_before_materializing_deferred_toolkit(
    tmp_path: Path,
    change: str,
    should_refuse: bool,
) -> None:
    runtime = _runtime_context(tmp_path)
    if change == "tool_approval_bool_to_int":
        runtime.config.tool_approval.rules = [
            ApprovalRuleConfig(match="other", arguments={"flag": True}, action="require_approval"),
        ]
    current = runtime.config.model_copy(deep=True)
    if change == "tool_approval_rule":
        current.tool_approval.rules = [ApprovalRuleConfig(match="other", action="require_approval")]
    elif change == "tool_approval_bool_to_int":
        current.tool_approval.rules = [
            ApprovalRuleConfig(match="other", arguments={"flag": 1}, action="require_approval"),
        ]
    elif change == "catalog_tools":
        current.agents["helper"].tools = ["calculator"]
    else:
        current.agents["helper"].role = "Updated role"
        current.agents["helper"].model = "other"

    runtime = replace(
        runtime,
        orchestrator=ready_runtime(runtime.config, runtime.runtime_paths),
        config_provider=lambda: current,
    )
    catalog = _catalog(runtime)
    factory_calls = 0

    def pull_requests() -> str:
        return "ok"

    async def factory() -> AdaptedToolkit:
        nonlocal factory_calls
        factory_calls += 1
        return adapt_toolkit(Toolkit(name="pull_requests", tools=[pull_requests]))

    catalog.add_deferred(DeferredAgentToolkit("pull_requests", "PRs", factory))
    async with response_cli_lifetime() as lifetime:
        owner = _bound_owner(catalog, lifetime, tmp_path, reload_ends_run=True)
        async with owner._window("bash") as window:
            op = ToolDescribeOperation(operation="tools.describe", toolkit="pull_requests")
            if should_refuse:
                with pytest.raises(CliCatalogReloadedError, match="configuration was reloaded"):
                    await owner.operation(window=window, operation=op)
            else:
                described = await owner.operation(window=window, operation=op)
                assert (described["toolkit"], described["function"]) == ("pull_requests", "pull_requests")

    if should_refuse:
        assert factory_calls == 0
        assert [call.tool_name for call in owner.control_calls] == [CONFIG_RELOAD_CALL]
    else:
        assert factory_calls == 1
        assert owner.control_calls == []


def test_protocol_allows_omitted_describe_function_and_still_requires_call_function() -> None:
    parsed = parse_operation({"operation": "tools.describe", "toolkit": "pull_requests"})
    assert isinstance(parsed, ToolDescribeOperation)
    assert (parsed.toolkit, parsed.function) == ("pull_requests", None)
    assert ToolDescribeOperation(operation="tools.describe", toolkit="pull_requests").function is None

    with pytest.raises(ValidationError):
        parse_operation({"operation": "tools.describe", "toolkit": "pull_requests", "function": ""})
    base_call = {
        "operation": "tools.call",
        "call_id": "12345678-1234-4234-8234-123456789abc",
        "toolkit": "pull_requests",
        "arguments": {},
    }
    with pytest.raises(ValidationError):
        parse_operation(base_call)
    with pytest.raises(ValidationError):
        parse_operation({**base_call, "function": None})


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "enforce_turn_authorization")
async def test_toolkit_typo_suggestions_follow_live_membership(tmp_path: Path) -> None:
    runtime = _runtime_context(tmp_path)
    config = with_responder_access(runtime.config, "helper", current_room_members=True)
    runtime = replace(runtime, orchestrator=ready_runtime(config, runtime.runtime_paths))
    memberships = runtime.require_agent_reply_memberships()
    client = AsyncMock()
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[runtime.room_id])
    client.joined_members.return_value = joined_members_response(runtime.room_id, runtime.requester_id)
    await refresh_memberships(memberships, config, runtime.runtime_paths, client)
    catalog = _catalog(runtime)

    def check() -> None:
        pytest.fail("a misspelled toolkit must never run a function")

    await catalog.prepare([adapt_toolkit(Toolkit(name="mcp_ops", tools=[check]), key="mcp_ops")])
    describe = ToolDescribeOperation(operation="tools.describe", toolkit="ops")
    async with response_cli_lifetime() as lifetime:
        owner = _bound_owner(catalog, lifetime, tmp_path)
        async with owner._window("bash") as window:
            for authorized in (True, False):
                hint = "; did you mean 'mcp_ops'?" if authorized else ""
                with pytest.raises(CliOperationError) as error:
                    await owner.operation(window=window, operation=describe)
                assert str(error.value) == f"No toolkit 'ops'{hint}"
                receipt = await owner.operation(
                    window=window,
                    operation=ToolCallOperation(
                        operation="tools.call",
                        call_id=uuid4(),
                        toolkit="mcp_osp",
                        function="check",
                    ),
                )
                receipt = await settled_receipt(owner, receipt["call_id"])
                assert receipt["outcome"] == f"No toolkit 'mcp_osp'{hint}"
                if authorized:
                    assert memberships.apply_member_event(
                        config,
                        runtime.room_id,
                        member_event(runtime.requester_id, "leave", previous="join"),
                        control_user_id=OBSERVER_USER_ID,
                    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_unrelated_approval_reload_allows_prepared_singleton_shorthand_but_refuses_deferred(
    tmp_path: Path,
) -> None:
    runtime = _runtime_context(tmp_path)
    current = runtime.config.model_copy(deep=True)
    current.tool_approval.rules = [
        ApprovalRuleConfig(match="google_drive_*", agents="other_agent", action="require_approval"),
    ]
    runtime = replace(
        runtime,
        orchestrator=ready_runtime(runtime.config, runtime.runtime_paths),
        config_provider=lambda: current,
    )
    catalog = _catalog(runtime)

    def attachment() -> str:
        return "ok"

    await catalog.prepare([adapt_toolkit(Toolkit(name="attachments", tools=[attachment]), key="attachments")])

    factory_calls = 0

    async def deferred_factory() -> AdaptedToolkit:
        nonlocal factory_calls
        factory_calls += 1
        return adapt_toolkit(Toolkit(name="pull_requests", tools=[attachment]))

    catalog.add_deferred(DeferredAgentToolkit("pull_requests", "PRs", deferred_factory))
    async with response_cli_lifetime() as lifetime:
        owner = _bound_owner(catalog, lifetime, tmp_path, reload_ends_run=True)
        async with owner._window("bash") as window:
            explicit = await owner.operation(
                window=window,
                operation=ToolDescribeOperation(
                    operation="tools.describe",
                    toolkit="attachments",
                    function="attachment",
                ),
            )
            shorthand = await owner.operation(
                window=window,
                operation=ToolDescribeOperation(operation="tools.describe", toolkit="attachments"),
            )
            assert (explicit["toolkit"], explicit["function"]) == ("attachments", "attachment")
            assert (shorthand["toolkit"], shorthand["function"]) == ("attachments", "attachment")
            assert owner.control_calls == []

            with pytest.raises(CliCatalogReloadedError, match="configuration was reloaded"):
                await owner.operation(
                    window=window,
                    operation=ToolDescribeOperation(operation="tools.describe", toolkit="pull_requests"),
                )

    assert factory_calls == 0
    assert [call.tool_name for call in owner.control_calls] == [CONFIG_RELOAD_CALL]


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
@pytest.mark.usefixtures("agent_cli_api")
async def test_minimal_turn_cli_call_survives_compaction_and_non_catalog_reloads(tmp_path: Path) -> None:
    """Editing `defaults.compaction.replay_window_tokens` and other non-catalog settings does not trigger RELOAD_STOPPED."""
    runtime = _runtime_context(tmp_path)
    current = runtime.config.model_copy(deep=True)
    current.defaults.compaction = CompactionConfig(replay_window_tokens=32000)
    current.timezone = "America/Los_Angeles"
    current.judgments["fast"] = LLMJudgmentConfig(provider="llm", model="default")
    current.rooms["lobby"] = RoomConfig(display_name="Lobby")
    runtime = replace(
        runtime,
        orchestrator=ready_runtime(runtime.config, runtime.runtime_paths),
        config_provider=lambda: current,
    )
    catalog = _catalog(runtime)

    def calculate() -> str:
        return "42"

    await catalog.prepare([adapt_toolkit(Toolkit(name="calculator", tools=[calculate]), key="calculator")])
    async with response_cli_lifetime() as lifetime:
        owner = _bound_owner(catalog, lifetime, tmp_path, reload_ends_run=True)
        async with owner._window("bash") as window:
            receipt = await owner.operation(
                window=window,
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="calculator",
                    function="calculate",
                ),
            )
            receipt = await settled_receipt(owner, receipt["call_id"])

    assert receipt["status"] == "completed"
    assert receipt["outcome"] == "42"
    assert owner.control_calls == []


@pytest.mark.asyncio
async def test_compact_context_and_scheduler_list_read_current_config_live(tmp_path: Path) -> None:
    """Live-config reads keep excluded `compaction` and `timezone` edits immediately effective on tool calls."""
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
