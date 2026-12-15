"""Turn-owned CLI authority and untrusted protocol contracts."""
# ruff: noqa: D103

from __future__ import annotations

import weakref
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from uuid import uuid4

import nio
import pytest
import pytest_asyncio
from pydantic import ValidationError

from mindroom.agent_cli.lifetime import response_cli_lifetime
from mindroom.agent_cli.protocol import (
    ToolCallOperation,
    ToolCallReceipt,
    ToolDescribeOperation,
    ToolListOperation,
    ToolSearchOperation,
    parse_operation,
)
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
from mindroom.config.agent import AgentConfig, RoomConfig
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig
from mindroom.constants import RuntimePaths
from mindroom.message_target import MessageTarget
from mindroom.response_turn import ResponseTurnContext
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.agent_tool_calls import DeferredAgentToolkit, PreparedAgentToolCatalog
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.toolkits import adapt_toolkit
from tests.access_schema_support import (
    OBSERVER_USER_ID,
    joined_members_response,
    member_event,
    refresh_memberships,
    with_responder_access,
)
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.minimal_agent_fixtures import (  # noqa: F401 - agent_cli_api is a pytest fixture
    agent_cli_api,
    settled_receipt,
)
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
)
from tests.support.common import gc_paused

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.agent_cli.lifetime import CliTurnLifetime
    from mindroom.agent_cli.session import TurnToolRegistry
    from mindroom.agent_cli.turn import LiveTurnTools
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction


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
                room_id="!room-a:example.test",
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
        room_id="!room-a:example.test",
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


@pytest_asyncio.fixture
async def room_member_runtime(tmp_path: Path) -> ToolRuntimeContext:
    """Provide an agent restricted to live members, including the requesting user."""
    runtime = _runtime_context(tmp_path)
    config = with_responder_access(runtime.config, "helper", current_room_members=True)
    client = AsyncMock()
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[runtime.room_id])
    client.joined_members.return_value = joined_members_response(runtime.room_id, runtime.requester_id)
    await refresh_memberships(runtime.require_agent_reply_memberships(), config, runtime.runtime_paths, client)
    return replace(runtime, orchestrator=ready_runtime(config, runtime.runtime_paths))


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "enforce_turn_authorization")
@pytest.mark.parametrize("hidden", [False, True], ids=["absent", "denied"])
async def test_toolkit_typo_suggestions_follow_live_membership(
    tmp_path: Path,
    room_member_runtime: ToolRuntimeContext,
    hidden: bool,
) -> None:
    runtime = replace(room_member_runtime, tool_function_filter=lambda function: function.name != "ops")
    memberships = runtime.require_agent_reply_memberships()
    catalog = _catalog(runtime)

    def check() -> None:
        pytest.fail("a misspelled toolkit must never run a function")

    def ops() -> None:
        pytest.fail("a denied tool must never run")

    await catalog.prepare([adapt_toolkit(Toolkit(name="mcp_ops", tools=[check]), key="mcp_ops")])
    if hidden:
        await catalog.prepare([adapt_toolkit(Toolkit(name="logbook", tools=[ops]), key="logbook")])
    async with response_cli_lifetime() as lifetime:
        owner = _bound_owner(catalog, lifetime, tmp_path)
        async with owner._window("bash") as window:
            for authorized in (True, False):
                hint = "; did you mean 'mcp_ops'?" if authorized else ""
                for single in (False, True):
                    with pytest.raises(CliOperationError) as error:
                        await owner.operation(
                            window=window,
                            operation=ToolDescribeOperation(
                                operation="tools.describe",
                                toolkit="ops",
                                require_single=single,
                            ),
                        )
                    assert str(error.value) == f"No toolkit 'ops'{hint}"
                if hidden:
                    with pytest.raises(CliOperationError, match=r"^Tool is unavailable$"):
                        await owner.operation(
                            window=window,
                            operation=ToolDescribeOperation(
                                operation="tools.describe",
                                toolkit="logbook",
                                function="ops",
                            ),
                        )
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
                        runtime.config,
                        runtime.room_id,
                        member_event(runtime.requester_id, "leave", previous="join"),
                        control_user_id=OBSERVER_USER_ID,
                    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "enforce_turn_authorization")
@pytest.mark.parametrize("failure", ["filter", "membership", "absent", "stale"])
async def test_bare_denied_lazy_function_does_not_suggest_its_just_bound_owner(
    tmp_path: Path,
    room_member_runtime: ToolRuntimeContext,
    failure: str,
) -> None:
    runtime = replace(
        room_member_runtime,
        tool_function_filter=lambda function: failure != "filter" or function.name != "gazette",
    )
    memberships = runtime.require_agent_reply_memberships()
    catalog = _catalog(runtime)
    factory_calls = 0

    def gazette() -> str:
        pytest.fail("a denied tool must never run")

    def read_index() -> str:
        return "index"

    async def materialize() -> AdaptedToolkit:
        nonlocal factory_calls
        factory_calls += 1
        tools = [read_index] if failure in {"absent", "stale"} else [gazette, read_index]
        return adapt_toolkit(Toolkit(name="mcp_gazette", tools=tools), key="mcp_gazette")

    functions = frozenset({"read_index"} if failure == "absent" else {"gazette", "read_index"})
    catalog.add_deferred(DeferredAgentToolkit("mcp_gazette", "Gazette", materialize, functions))
    async with response_cli_lifetime() as lifetime:
        owner = _bound_owner(catalog, lifetime, tmp_path)
        async with owner._window("bash") as window:
            discovery = (
                ToolListOperation(operation="tools.list"),
                ToolSearchOperation(operation="tools.search", query="gazette"),
            )
            before = [await owner.operation(window=window, operation=op) for op in discovery]
            if failure == "membership":
                assert memberships.apply_member_event(
                    runtime.config,
                    runtime.room_id,
                    member_event(runtime.requester_id, "leave", previous="join"),
                    control_user_id=OBSERVER_USER_ID,
                )
            describe = ToolDescribeOperation(operation="tools.describe", toolkit="gazette", require_single=True)
            for _ in range(2):
                with pytest.raises(CliOperationError, match=r"^No toolkit 'gazette'$"):
                    await owner.operation(window=window, operation=describe)
            assert [await owner.operation(window=window, operation=op) for op in discovery] == before
            if failure == "membership":
                assert memberships.apply_member_event(
                    runtime.config,
                    runtime.room_id,
                    member_event(runtime.requester_id, "join", previous="leave"),
                    control_user_id=OBSERVER_USER_ID,
                )
            qualified = describe.model_copy(update={"toolkit": "mcp_gazette", "function": "read_index"})
            assert (await owner.operation(window=window, operation=qualified))["function"] == "read_index"
            if failure != "membership":
                published = [await owner.operation(window=window, operation=op) for op in discovery]
                with pytest.raises(CliOperationError, match=r"^No toolkit 'gazette'; did you mean 'mcp_gazette'\?$"):
                    await owner.operation(window=window, operation=describe)
                assert [await owner.operation(window=window, operation=op) for op in discovery] == published
    assert factory_calls == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("failure", ["denied", "empty", "duplicate", "reload"])
async def test_exact_function_collision_cannot_skip_authorized_deferred_binding(tmp_path: Path, failure: str) -> None:
    """A refused same-named toolkit must not redirect a bare selector to a different owner."""
    loaded = 0
    checked: list[str] = []

    def authorize(function: ToolFunction) -> bool:
        checked.append(function.name)
        return function.name != "read_index"

    def mcp_almanac() -> None:
        pytest.fail("describing a tool must not invoke it")

    def read_index() -> None:
        pytest.fail("describing a tool must not invoke it")

    def read_entry() -> None:
        pytest.fail("describing a tool must not invoke it")

    runtime = _runtime_context(tmp_path)
    current = runtime.config
    runtime = replace(
        runtime,
        orchestrator=ready_runtime(runtime.config, runtime.runtime_paths),
        config_provider=lambda: current,
        tool_function_filter=authorize,
    )
    catalog = _catalog(runtime)
    await catalog.prepare([adapt_toolkit(Toolkit(name="mcp_library", tools=[mcp_almanac]), key="mcp_library")])

    async def materialize() -> AdaptedToolkit:
        nonlocal current, loaded
        loaded += 1
        tools = [] if failure == "empty" else [read_index]
        if failure == "duplicate":
            tools.append(mcp_almanac)
        elif failure == "reload":
            tools.append(read_entry)
            current = runtime.config.model_copy(deep=True)
            current.tool_approval.rules = [ApprovalRuleConfig(match="read_index", action="require_approval")]
        return adapt_toolkit(Toolkit(name="mcp_almanac", tools=tools))

    catalog.add_deferred(
        DeferredAgentToolkit("mcp_almanac", "Almanac", materialize, frozenset({"read_index", "read_entry"})),
    )
    async with response_cli_lifetime() as lifetime:
        owner = _bound_owner(catalog, lifetime, tmp_path, reload_ends_run=True)
        async with owner._window("bash") as window:
            selector = ToolDescribeOperation(operation="tools.describe", toolkit="mcp_almanac", require_single=True)
            qualified = selector.model_copy(update={"toolkit": "mcp_library", "function": "mcp_almanac"})
            assert (await owner.operation(window=window, operation=qualified))["function"] == "mcp_almanac"
            checked.clear()
            error = CliCatalogReloadedError if failure == "reload" else CliOperationError
            pattern = {
                "duplicate": (
                    r"^Toolkit 'mcp_almanac' has multiple functions: "
                    r"mcp_almanac, read_index; specify TOOLKIT\.FUNCTION$"
                ),
                "reload": "configuration was reloaded",
            }.get(failure, r"^Tool is unavailable$")
            for _ in range(2 if failure == "empty" else 1):
                with pytest.raises(error, match=pattern):
                    await owner.operation(window=window, operation=selector)
            assert failure != "duplicate" or not catalog.prepared_keys("mcp_almanac")
            if failure == "empty":
                assert not checked
                assert (await owner.operation(window=window, operation=qualified))["function"] == "mcp_almanac"
    assert checked == {"denied": ["read_index"], "empty": ["mcp_almanac"]}.get(failure, [])
    assert loaded == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_unrelated_approval_reload_allows_prepared_descriptions_but_refuses_deferred(
    tmp_path: Path,
) -> None:
    runtime = _runtime_context(tmp_path)
    current = runtime.config
    runtime = replace(
        runtime,
        orchestrator=ready_runtime(runtime.config, runtime.runtime_paths),
        config_provider=lambda: current,
    )
    catalog = _catalog(runtime)

    def attachment() -> str:
        return "ok"

    def google_drive_read() -> str:
        return "contents"

    def google_drive_list() -> str:
        return "items"

    await catalog.prepare(
        [
            adapt_toolkit(Toolkit(name="attachments", tools=[attachment]), key="attachments"),
            adapt_toolkit(
                Toolkit(name="google_drive", tools=[google_drive_read, google_drive_list]),
                key="google_drive",
            ),
        ],
    )

    factory_calls = 0

    async def deferred_factory() -> AdaptedToolkit:
        nonlocal factory_calls
        factory_calls += 1
        return adapt_toolkit(Toolkit(name="pull_requests", tools=[attachment]))

    catalog.add_deferred(DeferredAgentToolkit("pull_requests", "PRs", deferred_factory))
    async with response_cli_lifetime() as lifetime:
        owner = _bound_owner(catalog, lifetime, tmp_path, reload_ends_run=True)
        async with owner._window("bash") as window:
            current = runtime.config.model_copy(deep=True)
            current.tool_approval.rules = [
                ApprovalRuleConfig(match="google_drive_*", agents="other_agent", action="require_approval"),
            ]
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

            grouped = await owner.operation(
                window=window,
                operation=ToolDescribeOperation(operation="tools.describe", toolkit="google_drive"),
            )
            assert grouped["toolkit"] == "google_drive"
            functions = grouped["functions"]
            assert isinstance(functions, list)
            assert [function["function"] for function in functions] == ["google_drive_list", "google_drive_read"]
            assert owner.control_calls == []

            with pytest.raises(CliCatalogReloadedError, match="configuration was reloaded"):
                await owner.operation(
                    window=window,
                    operation=ToolDescribeOperation(operation="tools.describe", toolkit="pull_requests"),
                )

    assert factory_calls == 0
    assert [call.tool_name for call in owner.control_calls] == [CONFIG_RELOAD_CALL]


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api", "enforce_turn_authorization")
@pytest.mark.parametrize("edit", ["presentation", "unrelated_room", "delegated_unrelated_room"])
async def test_minimal_turn_cli_call_survives_non_catalog_reloads(tmp_path: Path, edit: str) -> None:
    """An active minimal turn keeps its prepared tools after edits unrelated to its authority."""
    runtime = _runtime_context(tmp_path)
    runtime.config.agents["helper"].rooms = [runtime.room_id, "!room-b:example.test"]
    current = with_responder_access(runtime.config, "helper", users=[runtime.requester_id])
    runtime = replace(
        runtime,
        orchestrator=ready_runtime(runtime.config, runtime.runtime_paths),
        config_provider=lambda: current,
        parent_turn_id="parent-turn" if edit == "delegated_unrelated_room" else None,
    )
    reloaded = current.model_copy(deep=True)
    if edit == "presentation":
        reloaded.timezone = "America/Los_Angeles"
        reloaded.judgments["fast"] = LLMJudgmentConfig(provider="llm", model="default")
        reloaded.rooms["lobby"] = RoomConfig(display_name="Lobby")
        reloaded.defaults.markdown = False
        reloaded.defaults.num_history_messages = 20
    else:
        reloaded.agents["helper"].rooms.remove("!room-b:example.test")
    catalog = _catalog(runtime)

    def calculate() -> str:
        return "42"

    await catalog.prepare([adapt_toolkit(Toolkit(name="calculator", tools=[calculate]), key="calculator")])
    async with response_cli_lifetime() as lifetime:
        owner = _bound_owner(catalog, lifetime, tmp_path, reload_ends_run=True)
        async with owner._window("bash") as window:
            for config in (runtime.config, reloaded):
                current = config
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
                assert (receipt["status"], receipt["outcome"]) == ("completed", "42")
                assert owner.control_calls == []
