"""Tests for triggers(action="watch_script"): authoring guards, router relay, in-place updates, and voice responder."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from fastapi.testclient import TestClient

from mindroom.agent_loop.tools import RefusedCall, plan_tool_batch
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.agents import _apply_tool_approval_capability, create_agent
from mindroom.api import room_triggers
from mindroom.api.app_state import ExternalTriggerRuntime, ensure_app_state
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.main import Config
from mindroom.constants import (
    AUTOMATION_ORIGIN_KEY,
    ORIGINAL_SENDER_KEY,
    ROUTER_AGENT_NAME,
    SOURCE_KIND_KEY,
    resolve_primary_runtime_paths,
)
from mindroom.custom_tools.desktop import DesktopTools
from mindroom.custom_tools.triggers import (
    _READ_ALLOWED_PARAMS,
    _WRITE_ALLOWED_PARAMS,
    TriggersTools,
)
from mindroom.delegation.state import SubagentPersona
from mindroom.dispatch_source import SCHEDULED_SOURCE_KIND, TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.entity_resolution import entity_identity_registry
from mindroom.hooks.context import HookBindings, MessageEnvelope
from mindroom.hooks.registry import HookRegistry
from mindroom.ingress_validation import IngressValidator
from mindroom.journal_dispatch import _route_as_message
from mindroom.matrix.state import update_matrix_state
from mindroom.matrix_content_keys import ROUTE_EVENT_TYPE
from mindroom.matrix_rtc.call_tools import _TEXT_CHAT_REQUIRED_MESSAGE, _refuse_text_chat_functions
from mindroom.message_target import MessageTarget
from mindroom.reactive_triggers.models import (
    GitHubPRSourceSpec,
    ReactiveTriggerRecord,
    ScriptCheckCheckpoint,
    ScriptCheckSourceSpec,
    TriggerEvent,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.monty_check import (
    MontyScriptCheckError,
    _probe_monty_script_check_source,
    resolve_script_check_source,
)
from mindroom.reactive_triggers.script_check import check_script_check_access, validate_script_check_source
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from mindroom.router.relay import _router_handoff_extra_content
from mindroom.script_runs import manager as script_manager_module
from mindroom.script_runs.manager import ScriptRunManager
from mindroom.script_runs.store import ScriptRunStore
from mindroom.script_runs.worker_client import ScriptWorkerClient
from mindroom.tool_approval_grants import grant_operation
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.execution import agent_tool_middleware
from mindroom.tool_jobs.follow_ups import follow_up_envelope
from mindroom.tool_system.invocation import DETACHED_SESSION_ID, ToolCallContext, run_tool_call
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeSupport, tool_runtime_context
from mindroom.tool_system.tool_function import ToolGate, ToolOutcome, check_turn_restrictions
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tools.triggers import _NON_CODE_TRIGGER_ACTIONS
from mindroom.turn_model import ModelScope, resolve_turn_model
from mindroom.turn_origin import SenderKind, TurnIntent, TurnOrigin, TurnTrust
from mindroom.turn_restrictions import (
    _MALFORMED_TURN_RESTRICTIONS,
    AUTOMATION_WRITE_CAPABILITY,
    DENY_ALL,
    NO_TOOLS_DENIAL_MESSAGE,
    SCRIPT_CHECK_WRITE_CAPABILITY,
    TurnRestrictions,
    default_capability_denial_message,
)
from tests.access_schema_support import joined_members_response
from tests.agent_tool_helpers import toolkit_offers
from tests.api.test_plugin_room_readers import _bound, _client
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
    runtime_paths_for,
)
from tests.support.delivery import parsed_route
from tests.test_plugin_routes import _api_state, _signed_in

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi import FastAPI
    from httpx import Response

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

_OWNER = "@alice:example.org"
_OTHER = "@admin:example.org"
_ROOM = "!room:example.org"
_SRC = "def check():\n    return None\n"


@pytest.fixture(autouse=True)
def _enable_local_script_supervision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(script_manager_module, "background_script_supervision_supported", lambda: True)


def _make_ctx(
    tmp_path: Path,
    *,
    agent_name: str = "coder",
    requester_id: str = _OWNER,
    allow_local: bool = True,
    with_manager: bool = True,
    joined_users: tuple[str, ...] = (_OWNER,),
    tool_approval: ToolApprovalConfig | None = None,
    worker_placement_mode: bool = False,
    extra_agents: dict[str, dict[str, Any]] | None = None,
    extra_env: dict[str, str] | None = None,
    script_check_runtime: str = "worker",
    **ctx_kwargs: object,
) -> tuple[ToolRuntimeContext, MagicMock]:
    storage = tmp_path / "data"
    env = {"MATRIX_HOMESERVER": "https://example.org", "MATRIX_SERVER_NAME": "example.org"}
    if allow_local and not worker_placement_mode and not extra_env:
        env["MINDROOM_ALLOW_UNSAFE_LOCAL_SCRIPTS"] = "1"
    if worker_placement_mode:
        env["MINDROOM_WORKER_BACKEND"] = "docker"
        env["MINDROOM_SCRIPT_GATEWAY_URL"] = "http://script-gateway.test/api/script-gateway"
    if extra_env:
        env.update(extra_env)
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=storage, process_env=env)
    agents: dict[str, dict[str, Any]] = {
        "coder": {
            "display_name": "Coder",
            "rooms": [_ROOM],
            "tools": ["triggers", "script"],
            "model": "default",
        },
        "planner": {
            "display_name": "Planner",
            "rooms": [_ROOM],
            "tools": ["triggers", "workflow"],
            "model": "default",
        },
        "both": {
            "display_name": "Both",
            "rooms": [_ROOM],
            "tools": ["triggers", "script", "workflow"],
            "model": "default",
        },
        "watcher": {"display_name": "Watcher", "rooms": [_ROOM], "tools": ["triggers"], "model": "default"},
    }
    if extra_agents:
        agents.update(extra_agents)
    cfg = bind_runtime_paths(
        Config.model_validate(
            {
                "defaults": {"allow_shell_without_worker": allow_local},
                "models": {"default": {"provider": "openai", "id": "gpt-4o-mini"}},
                "agents": agents,
                "teams": {
                    "ops_team": {
                        "display_name": "Ops",
                        "role": "Ops team",
                        "agents": ["coder", "watcher"],
                        "rooms": [_ROOM],
                        "mode": "coordinate",
                    },
                },
                "administrators": [_OTHER],
                "triggers": {
                    "enabled": True,
                    "admin_users": [_OTHER],
                    "script_check_runtime": script_check_runtime,
                },
            },
        ),
        paths,
    )
    if tool_approval is not None:
        cfg = bind_runtime_paths(cfg.model_copy(update={"tool_approval": tool_approval}), paths)
    notify = MagicMock()
    manager = (
        ScriptRunManager(
            store=ScriptRunStore(paths),
            broker=SimpleNamespace(),  # type: ignore[arg-type]
            worker_client=ScriptWorkerClient(),
            worker_backend=None,
            gateway_url="http://127.0.0.1:8765",
        )
        if with_manager
        else None
    )
    orch = SimpleNamespace(
        config=cfg,
        reactive_triggers=SimpleNamespace(
            notify_work=notify,
            notify_github_pr_rules_changed=MagicMock(),
            notify_script_check_rules_changed=notify,
            event_sources=None,
        ),
        script_runtime=SimpleNamespace(tool_manager=manager),
        event_sources=None,
        agent_bots={},
    )
    client = make_matrix_client_mock(user_id=f"@mindroom_{agent_name}:example.org")
    client.rooms = {_ROOM: SimpleNamespace(users=dict.fromkeys(joined_users))}
    client.room_get_state = AsyncMock(
        return_value=nio.RoomGetStateResponse(
            events=[{"type": "m.room.member", "state_key": u, "content": {"membership": "join"}} for u in joined_users],
            room_id=_ROOM,
        ),
    )
    memberships = AgentReplyMembershipIndex()
    session_id = ctx_kwargs.pop("session_id", "session-1")  # type: ignore[arg-type]
    target = MessageTarget(
        room_id=_ROOM,
        source_thread_id="$thread:example.org",
        resolved_thread_id="$thread:example.org",
        reply_to_event_id="$e:example.org",
        session_id=session_id or "placeholder",
    )
    if session_id is None:
        object.__setattr__(target, "session_id", None)
    ctx = make_test_tool_runtime_context(
        agent_name=agent_name,
        target=target,
        requester_id=requester_id,
        client=client,
        config=cfg,
        runtime_paths=runtime_paths_for(cfg),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        hooks=HookBindings(registry=HookRegistry.empty()),
        orchestrator=orch,
        agent_reply_memberships=memberships,
        **ctx_kwargs,  # type: ignore[arg-type]
    )
    return ctx, notify


async def _call(tool: TriggersTools, ctx: ToolRuntimeContext, **kwargs: object) -> dict[str, Any]:
    fn = tool.triggers_read if kwargs.get("action") in _READ_ALLOWED_PARAMS else tool.triggers_write
    with tool_runtime_context(ctx):
        return json.loads(await fn(**kwargs))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "restrictions",
    [
        pytest.param(TurnRestrictions(frozenset({SCRIPT_CHECK_WRITE_CAPABILITY})), id="only-script-check"),
        pytest.param(
            TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, SCRIPT_CHECK_WRITE_CAPABILITY})),
            id="both",
        ),
        pytest.param(DENY_ALL, id="wildcard"),
        pytest.param(_MALFORMED_TURN_RESTRICTIONS, id="malformed"),
    ],
)
@pytest.mark.parametrize("action", ["watch_script", "update"])
def test_script_check_code_write_is_refused_before_approval(
    tmp_path: Path,
    restrictions: TurnRestrictions,
    action: str,
) -> None:
    """An approval rule cannot turn a forbidden watch_script into a prompt for the user."""
    context, _ = _make_ctx(tmp_path, turn_restrictions=restrictions)
    function = replace(toolkit_offers(TriggersTools(), "triggers_write"), gate=ToolGate.POLICY)
    arguments = {"action": action, "prompt": "Notify me", "source": _SRC}
    if action == "update":
        arguments["trigger_id"] = "check"
    message = (
        NO_TOOLS_DENIAL_MESSAGE
        if restrictions.no_tools
        else default_capability_denial_message(SCRIPT_CHECK_WRITE_CAPABILITY)
    )
    assert (
        check_turn_restrictions(restrictions, function=function, arguments=arguments, runtime_context=context)
        == message
    )
    with tool_runtime_context(context):
        batch = plan_tool_batch(
            [{"id": "call", "function": {"name": function.name, "arguments": json.dumps(arguments)}}],
            {function.name: function},
            calls_so_far=0,
            max_tool_calls_per_turn=None,
            entity=context.agent_name,
            failing_tools={},
        )
    assert not batch.paused
    (denied,) = batch.calls
    assert isinstance(denied, RefusedCall)
    assert denied.execution.is_error
    payload = json.loads(denied.answer.get_content_string())
    assert (payload["status"], payload["message"]) == ("error", message)


@pytest.mark.asyncio
async def test_watch_script_create_source_path_team_target_and_authoring_guards(tmp_path: Path) -> None:
    """watch_script supports inline/path source & team targets while enforcing capability, direct-agent, and context guards."""
    tool = TriggersTools()
    ctx, notify = _make_ctx(tmp_path / "ok")

    res = await _call(
        tool,
        ctx,
        action="watch_script",
        trigger_id="sc_team",
        prompt="Notify ops",
        source=_SRC,
        target_agent="ops_team",
        poll_interval_seconds=120,
    )
    assert (res["status"], res["trigger"]["source"]["agent"], res["trigger"]["target"]["agent"], notify.call_count) == (
        "ok",
        "coder",
        "ops_team",
        1,
    )

    ws_file = ctx.agent_workspace_root(create=True) / "check_feed.py"
    ws_file.write_text("def check():\n    return {'found': 1}\n")
    res_path = await _call(tool, ctx, action="watch_script", trigger_id="sc_path", prompt="Ping", path="check_feed.py")
    assert (res_path["status"], res_path["trigger"]["source"]["source_digest"]) == (
        "ok",
        hashlib.sha256(ws_file.read_bytes()).hexdigest(),
    )

    # Direct-agent-only authoring (Astra #5): team-transport authoring (recipient != agent_name) is rejected
    ctx_team, _ = _make_ctx(tmp_path / "team_auth", transport_agent_name="ops_team")
    err_team = await _call(tool, ctx_team, action="watch_script", prompt="Alert", source=_SRC)
    assert err_team["status"] == "error"
    assert "direct agent turn" in err_team["message"]

    guard_cases: list[tuple[dict[str, Any], str]] = [
        ({"agent_name": "watcher"}, "requires 'triggers' plus 'script' or 'workflow'"),
        ({"allow_local": False}, "Route this agent to a worker"),
        ({"tool_function_filter": lambda _f: True}, "tool-filtered"),
        (
            {
                "persona": SubagentPersona(
                    source_kind="configured",
                    source_name="p",
                    system_prompt="s",
                    tools=("triggers",),
                ),
            },
            "tool-restricted persona",
        ),
        ({"correlation_id": "background-script:1"}, "background script or workflow"),
        ({"session_id": DETACHED_SESSION_ID}, "detached"),
        ({"with_manager": False}, "not ready"),
    ]
    for idx, (kwargs, needle) in enumerate(guard_cases):
        bad_ctx, _ = _make_ctx(tmp_path / f"g_{idx}", **kwargs)
        err = await _call(tool, bad_ctx, action="watch_script", prompt="Alert", source=_SRC)
        assert err["status"] == "error"
        assert needle in err["message"]

    # Source that parses into an AST but cannot compile (e.g. await inside sync def check()) fails immediately.
    ctx_bad_compile, _ = _make_ctx(tmp_path / "bad_compile")
    bad_store = ReactiveTriggerStore(ctx_bad_compile.runtime_paths)
    err_compile = await _call(
        tool,
        ctx_bad_compile,
        action="watch_script",
        trigger_id="sc_bad_compile",
        prompt="Alert",
        source='def check():\n    return await tool("feed", "fetch_items")\n',
    )
    assert err_compile["status"] == "error"
    assert "Invalid Python syntax" in err_compile["message"]
    assert bad_store.list_triggers(include_disabled=True) == []
    assert bad_store.get_script_check_checkpoint("sc_bad_compile") is None
    err_tool = await _call(
        tool,
        ctx,
        action="watch_script",
        prompt="Alert",
        source='def check():\n    tool("thread_tags", action="list")',
    )
    assert err_tool["status"] == "error"
    assert "Line 2:" in err_tool["message"]
    assert "tool('thread_tags', 'thread_tags', ...) or tool('thread_tags.thread_tags', ...)" in err_tool["message"]
    assert notify.call_count == 2


def test_undefined_name_diagnostic_points_to_unbound_use() -> None:
    """A bound name in a helper must not steal the line number from an undefined global."""
    source = b"""\
def helper(codec):
    return codec.decode()

def check():
    return codec.decode()
"""
    with pytest.raises(ValueError, match=r"^Line 5: undefined name 'codec'\."):
        validate_script_check_source(source)


@pytest.mark.asyncio
async def test_automation_router_relay_and_event_source_watch_turn_guards(tmp_path: Path) -> None:
    """Direct automation, router-routed scheduled turns (Astra #3), and event_source watch turns (#4423) block watch_script."""
    tool = TriggersTools()
    for kind in ("external_trigger", "reactive_trigger", "scheduled", "hook_dispatch"):
        ctx_auto, _ = _make_ctx(tmp_path / f"auto_{kind}", source_kind=kind)
        res = await _call(tool, ctx_auto, action="watch_script", prompt="Alert", source=_SRC)
        assert res["status"] == "error"
        assert "unattended automation" in res["message"]

    # Astra #3: Router relay preserves SOURCE_KIND_KEY=trusted_internal_relay AND carries AUTOMATION_ORIGIN_KEY
    ctx_base, _ = _make_ctx(tmp_path / "relay")
    cfg, paths = ctx_base.config, ctx_base.runtime_paths
    ids = entity_identity_registry(cfg, paths)
    router_uid = ids.current_id(ROUTER_AGENT_NAME).full_id
    ingress = IngressValidator(
        SimpleNamespace(
            agent_name="coder",
            matrix_id=ids.current_id("coder"),
            runtime=SimpleNamespace(config=cfg),
            runtime_paths=paths,
            logger=MagicMock(),
            resolver=SimpleNamespace(),
            turn_store=SimpleNamespace(),
        ),  # type: ignore[arg-type]
    )
    relay_deps = SimpleNamespace(ingress=ingress)

    sched_event = SimpleNamespace(
        sender=router_uid,
        source={
            "content": {"body": "Run scheduled", SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND, ORIGINAL_SENDER_KEY: _OWNER},
        },
    )
    routed_sched = _router_handoff_extra_content(
        relay_deps,  # type: ignore[arg-type]
        event=sched_event,  # type: ignore[arg-type]
        extra_content={ORIGINAL_SENDER_KEY: _OWNER},
        requester_user_id=_OWNER,
        thread_event_id="$sched_root",
    )
    assert (routed_sched[SOURCE_KIND_KEY], routed_sched[AUTOMATION_ORIGIN_KEY]) == (
        TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
        SCHEDULED_SOURCE_KIND,
    )
    coder_uid = ids.current_id("coder").full_id
    sched_route_msg = _route_as_message(
        parsed_route(
            {
                **routed_sched,
                ROUTE_EVENT_TYPE: {"entity": coder_uid, "event_ids": ["$sched_ev"], "thread_id": "$sched_root"},
                "body": "Run scheduled",
            },
            sender=router_uid,
            event_id="$route_sched",
        ),
    )
    assert sched_route_msg.source["content"][AUTOMATION_ORIGIN_KEY] == SCHEDULED_SOURCE_KIND
    sched_facts = ingress.classify(sched_route_msg, room_id=_ROOM)
    assert (sched_facts.source_kind, sched_facts.origin.automation_origin) == (
        TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
        SCHEDULED_SOURCE_KIND,
    )
    err_sched = await _call(
        tool,
        replace(ctx_base, source_kind=sched_facts.source_kind, automation_origin=sched_facts.origin.automation_origin),
        action="watch_script",
        prompt="Alert",
        source=_SRC,
    )
    assert err_sched["status"] == "error"
    assert "unattended automation" in err_sched["message"]

    # Ordinary routed human turn strips spoofed AUTOMATION_ORIGIN_KEY through _route_as_message and SUCCEEDS
    human_event = SimpleNamespace(
        sender=_OWNER,
        source={"content": {"body": "Monitor", AUTOMATION_ORIGIN_KEY: SCHEDULED_SOURCE_KIND}},
    )
    routed_human = _router_handoff_extra_content(
        relay_deps,  # type: ignore[arg-type]
        event=human_event,  # type: ignore[arg-type]
        extra_content={AUTOMATION_ORIGIN_KEY: SCHEDULED_SOURCE_KIND},
        requester_user_id=_OWNER,
        thread_event_id="$human_root",
    )
    assert routed_human[SOURCE_KIND_KEY] == TRUSTED_INTERNAL_RELAY_SOURCE_KIND
    assert AUTOMATION_ORIGIN_KEY not in routed_human
    human_route_msg = _route_as_message(
        parsed_route(
            {
                **routed_human,
                ROUTE_EVENT_TYPE: {"entity": coder_uid, "event_ids": ["$human_ev"], "thread_id": "$human_root"},
                "body": "Monitor",
            },
            sender=router_uid,
            event_id="$route_human",
        ),
    )
    assert AUTOMATION_ORIGIN_KEY not in human_route_msg.source["content"]
    human_facts = ingress.classify(human_route_msg, room_id=_ROOM)
    assert human_facts.origin.automation_origin is None
    ok_human = await _call(
        tool,
        replace(ctx_base, source_kind=human_facts.source_kind, automation_origin=human_facts.origin.automation_origin),
        action="watch_script",
        prompt="Alert",
        source=_SRC,
    )
    assert ok_human["status"] == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_path", [False, True], ids=["inline", "workspace-path"])
async def test_update_script_source_in_place(tmp_path: Path, use_path: bool) -> None:
    """Validate replacements and change runtime atomically without losing identity, state, or wake budget."""
    pytest.importorskip("pydantic_monty")
    tool = TriggersTools()
    ctx, _ = _make_ctx(tmp_path)
    tid = "sc_replace"
    assert (await _call(tool, ctx, action="watch_script", trigger_id=tid, prompt="Alert", source=_SRC))[
        "status"
    ] == "ok"
    store = ReactiveTriggerStore(ctx.runtime_paths)
    old = store.get_trigger(tid)
    cp = store.get_script_check_checkpoint(tid)
    assert old is not None
    assert cp is not None
    failed = cp.model_copy(
        update={"state": {"cursor": 9}, "consecutive_errors": 2, "last_error_code": "invalid_result"},
    )
    assert store.record_script_check_error(
        tid,
        failed,
        error_code="invalid_result",
        error_message="Expected dict",
        expected_rule_uid=old.rule_uid,
        expected_revision=cp.revision,
    )
    (notice,) = store.list_due_health_notices()
    assert notice.delivery_mode == "auto_wake"
    wrong_agent, _ = _make_ctx(tmp_path, agent_name="planner")
    for context, args, error in (
        (ctx, {"source": _SRC, "path": "check.py"}, "exactly one"),
        (ctx, {"source": "def check(): return unavailable()"}, "undefined name"),
        (wrong_agent, {"source": _SRC}, "executing agent"),
    ):
        result = await _call(tool, context, action="update", trigger_id=tid, **args)
        assert result["status"] == "error"
        assert error in result["message"]
    assert store.get_trigger(tid) == old
    assert store.list_due_health_notices() == [notice]

    replacement = 'parsed = json.loads("42")\ndef check(): return {"value": parsed}\n'
    ctx, notify = _make_ctx(tmp_path, script_check_runtime="monty")
    if use_path:
        update_matrix_state(ctx.runtime_paths, lambda state: state.add_room("dev", _ROOM, "#dev:example.org", "Dev"))
        ctx = replace(ctx, target=replace(ctx.target, room_id="dev"))
    (ctx.agent_workspace_root(create=True) / "check.py").write_text(replacement, encoding="utf-8")
    args = {"path": "check.py"} if use_path else {"source": replacement}
    result = await _call(tool, ctx, action="update", trigger_id=tid, **args)
    assert result["status"] == "ok", result
    updated, after = store.get_trigger(tid), store.get_script_check_checkpoint(tid)
    assert updated is not None
    assert after is not None
    assert updated.rule_uid == old.rule_uid
    assert updated.target == old.target
    assert updated.source == old.source.model_copy(
        update={
            "runtime": "monty",
            "source_digest": hashlib.sha256(replacement.encode()).hexdigest(),
        },
    )
    assert after == failed.model_copy(
        update={
            "revision": cp.revision + 1,
            "source_utf8": replacement,
            "next_poll_at": updated.updated_at,
            "updated_at": updated.updated_at,
            "consecutive_errors": 0,
            "last_error_code": None,
            "auto_wake_count": 1,
        },
    )
    assert store.list_due_health_notices() == []
    assert not store.upsert_script_check_checkpoint(
        tid,
        failed,
        expected_rule_uid=old.rule_uid,
        expected_revision=cp.revision,
    )
    notify.assert_called_once()


@pytest.mark.asyncio
async def test_metadata_only_update_list_redaction_history_and_test(tmp_path: Path) -> None:
    """An interval edit bumps the revision; list/history redact private state and health."""
    tool = TriggersTools()
    ctx, _ = _make_ctx(tmp_path)
    created = await _call(
        tool,
        ctx,
        action="watch_script",
        trigger_id="sc_u",
        prompt="Alert",
        source=_SRC,
        poll_interval_seconds=300,
    )
    assert created["status"] == "ok"

    store = ReactiveTriggerStore(ctx.runtime_paths)
    rule = store.get_trigger("sc_u")
    cp = store.get_script_check_checkpoint("sc_u")
    assert rule is not None
    assert cp is not None
    store.upsert_script_check_checkpoint(
        "sc_u",
        cp.model_copy(
            update={
                "state": {"secret_cursor": "tok-1"},
                "consecutive_errors": 2,
                "last_error_code": "timeout",
                "last_error_message": "Script check exceeded its time limit.",
                "last_run_at": 900.0,
            },
        ),
        expected_rule_uid=rule.rule_uid,
    )
    ev = TriggerEvent(
        source_type="script_check",
        source_id="sc_u",
        kind="script_check.match",
        event_id="sc:r1",
        timestamp=1000.0,
        data={"hits": 3},
    )
    store.update_script_check_checkpoint_and_enqueue(
        "sc_u",
        store.get_script_check_checkpoint("sc_u"),
        event=ev,
        expected_rule_uid=rule.rule_uid,
        expected_revision=1,
    )  # type: ignore[arg-type]

    ok_upd = await _call(tool, ctx, action="update", trigger_id="sc_u", prompt="Updated", poll_interval_seconds=90)
    assert (ok_upd["status"], ok_upd["trigger"]["source"]["poll_interval_seconds"]) == ("ok", 90)
    cp_after = store.get_script_check_checkpoint("sc_u")
    assert cp_after is not None
    assert (cp_after.revision, cp_after.state) == (3, {"secret_cursor": "tok-1"})

    owner_list = await _call(tool, ctx, action="list")
    owner_health = owner_list["reactive_triggers"][0]["health"]
    assert owner_health["consecutive_errors"] == 2
    assert owner_health["last_error_message"] == "Script check exceeded its time limit."
    assert "tok-1" not in json.dumps(owner_list)
    assert "def check" not in json.dumps(owner_list)

    admin_ctx, _ = _make_ctx(tmp_path, requester_id=_OTHER, joined_users=(_OTHER,))
    admin_list = await _call(tool, admin_ctx, action="list")
    admin_hist = await _call(tool, admin_ctx, action="history", trigger_id="sc_u")
    assert "health" not in admin_list["reactive_triggers"][0]
    assert admin_hist["firings"][0]["event"] is None

    owner_hist = await _call(tool, ctx, action="history", trigger_id="sc_u")
    dry = await _call(tool, ctx, action="test", trigger_id="sc_u", text="urgent", sample_data={"hits": 3})
    assert (owner_hist["firings"][0]["event"]["event_id"], dry["status"], dry["health"]) == (
        "sc:r1",
        "ok",
        owner_health,
    )
    admin_dry = await _call(tool, admin_ctx, action="test", trigger_id="sc_u", text="urgent", sample_data={"hits": 3})
    assert admin_dry["status"] == "ok"
    assert "health" not in admin_dry
    assert store.get_script_check_checkpoint("sc_u") == cp_after

    ctx_left, _ = _make_ctx(tmp_path, joined_users=())
    denied_hist = await _call(tool, ctx_left, action="history", trigger_id="sc_u")
    assert (denied_hist["status"], "no longer have access" in denied_hist["message"]) == ("error", True)

    store.create_trigger(
        ReactiveTriggerRecord(
            trigger_id="gh_u",
            owner_user_id=_OWNER,
            source=GitHubPRSourceSpec(repo="org/repo", number=7, poll_interval_seconds=300),
            target=TriggerTargetSpec(room_id=_ROOM, agent="coder", prompt="PR update"),
            created_at=1000.0,
            updated_at=1000.0,
        ),
    )
    bad_gh_poll = await _call(tool, ctx, action="update", trigger_id="gh_u", poll_interval_seconds=120)
    assert (
        bad_gh_poll["status"],
        "only valid for script_check triggers" in bad_gh_poll["message"],
    ) == ("error", True)
    gh_after = store.get_trigger("gh_u")
    assert gh_after is not None
    assert isinstance(gh_after.source, GitHubPRSourceSpec)
    assert gh_after.source.poll_interval_seconds == 300


@pytest.mark.asyncio
async def test_approval_alias_grants_non_resumable_and_voice_responder(tmp_path: Path) -> None:
    """Script write policy covers creation and source replacement, but not metadata-only edits."""
    assert _NON_CODE_TRIGGER_ACTIONS | {"watch_script"} == set(_WRITE_ALLOWED_PARAMS)
    registry = builtin_tool_registry()
    triggers_alias = registry.entries["triggers"].approval_aliases["triggers_write"]
    desktop_alias = registry.entries["desktop"].approval_aliases["run_desktop_shell"]
    assert (triggers_alias.allow_non_resumable_passthrough, desktop_alias.allow_non_resumable_passthrough) == (
        True,
        False,
    )
    assert triggers_alias.judged_as == "script_write"
    script_calls = (
        {"action": "watch_script", "prompt": "Alert", "source": _SRC},
        {"action": "update", "trigger_id": "t1", "source": _SRC},
        {"action": "update", "trigger_id": "t1", "path": "check.py"},
    )
    for arguments in script_calls:
        assert triggers_alias.judge(arguments) == [
            {
                "action": "start",
                "source": arguments.get("source"),
                "path": arguments.get("path"),
                "name": arguments.get("trigger_id"),
            },
        ]
    assert (
        triggers_alias.judge({"action": "update", "trigger_id": "t1"}),
        triggers_alias.judge({"action": "list"}),
        triggers_alias.judge({"action": "history"}),
        triggers_alias.judge({"action": "test"}),
        triggers_alias.judge({"action": "bogus"}),
    ) == (
        [],
        None,
        None,
        None,
        None,
    )

    approval_cfg = ToolApprovalConfig(
        default="auto_approve",
        rules=[ApprovalRuleConfig(match="script_write", action="require_approval")],
    )
    ctx, _ = _make_ctx(tmp_path, tool_approval=approval_cfg)
    for arguments in script_calls:
        assert grant_operation(ctx.config, "triggers_write", arguments, tools=registry, toolkit_name="triggers") is None
        assert grant_operation(ctx.config, "triggers_write", arguments) is None
    assert (
        grant_operation(ctx.config, "triggers_read", {"action": "list"}, tools=registry, toolkit_name="triggers")
        is not None
    )
    assert (
        grant_operation(
            ctx.config,
            "triggers_write",
            {"action": "update", "trigger_id": "t1"},
            tools=registry,
            toolkit_name="triggers",
        )
        is not None
    )

    toolkit = TriggersTools()
    offered = _apply_tool_approval_capability(
        adapt_toolkit(toolkit, key="triggers", registered="triggers"),
        toolkit,
        ctx.config,
        tools=registry,
        registered_tool_name="triggers",
        resumable=False,
        approvals_as_jobs=False,
    )
    by_name = {f.name: f for f in offered.functions}
    assert list(by_name) == ["triggers_read", "triggers_write"]
    call_ctx = ToolCallContext(run_id="nonres-1", session_id="sess-1", user_id=_OWNER)
    with tool_runtime_context(ctx):
        ok_list = await run_tool_call(by_name["triggers_read"], {"action": "list"}, call_ctx, middleware=())
        for arguments in script_calls:
            denied = await run_tool_call(by_name["triggers_write"], arguments, call_ctx, middleware=())
            assert isinstance(denied.value, ToolOutcome)
            assert (denied.status, denied.value.refused_by) == ("denied", "approval")
    assert ok_list.status == "ok"

    def _cfg_with(*rule_matches: str) -> Config:
        return bind_runtime_paths(
            ctx.config.model_copy(
                update={
                    "tool_approval": ToolApprovalConfig(
                        default="auto_approve",
                        rules=[
                            ApprovalRuleConfig(match=rule_match, action="require_approval")
                            for rule_match in rule_matches
                        ],
                    ),
                },
            ),
            ctx.runtime_paths,
        )

    desk_offered = _apply_tool_approval_capability(
        adapt_toolkit(DesktopTools(), key="desktop", registered="desktop"),
        DesktopTools(),
        _cfg_with("desktop", "desktop_read", "desktop_control"),
        tools=registry,
        registered_tool_name="desktop",
        resumable=False,
        approvals_as_jobs=False,
    )
    assert desk_offered.functions == ()

    # The voice responder can still offer the tool, but must refuse code-bearing calls.
    def _voice_build(cfg: Config, *, read_gated: bool = False) -> AgentBuild:
        chat = create_agent(
            "coder",
            cfg,
            ctx.runtime_paths,
            execution_identity=ctx.execution_identity,
            knowledge=None,
            model=resolve_turn_model(cfg, ctx.runtime_paths, ModelScope(entity="coder"), None),
            plugins=config_plugins(cfg, ctx.runtime_paths),
            supports_native_tool_approval=True,
            eager_deferred_tools=True,
            inline_tools=True,
        )
        assert chat.spec.functions["triggers_write"].gate is ToolGate.POLICY
        assert chat.spec.functions["triggers_read"].gate is (ToolGate.POLICY if read_gated else None)
        voice, _ = _refuse_text_chat_functions(chat, cfg, agent_name="coder", tools=registry)
        return voice

    voice = _voice_build(ctx.config)
    vread, vwrite, vmw = (
        voice.spec.functions["triggers_read"],
        voice.spec.functions["triggers_write"],
        agent_tool_middleware(voice),
    )
    assert vwrite.gate is None
    with tool_runtime_context(ctx):
        v_list = await run_tool_call(vread, {"action": "list"}, call_ctx, middleware=vmw)
        for arguments in script_calls:
            v_denied = await run_tool_call(vwrite, arguments, call_ctx, middleware=vmw)
            assert v_denied.status == "failed"
            assert v_denied.value == ToolOutcome(
                content=_TEXT_CHAT_REQUIRED_MESSAGE,
                is_error=True,
                counts_as_tool_failure=False,
            )
    assert (v_list.status, json.loads(str(v_list.value))["status"]) == ("ok", "ok")

    # When triggers_read and triggers_write themselves require approval, voice responder refuses list too
    cfg_trig = _cfg_with("triggers_read", "triggers_write")
    voice_trig = _voice_build(cfg_trig, read_gated=True)
    with tool_runtime_context(replace(ctx, config=cfg_trig)):
        refused = await run_tool_call(
            voice_trig.spec.functions["triggers_read"],
            {"action": "list"},
            call_ctx,
            middleware=agent_tool_middleware(voice_trig),
        )
    assert refused.value == _TEXT_CHAT_REQUIRED_MESSAGE


@pytest.mark.asyncio
async def test_workflow_only_agent_rejects_script_check_when_workflow_launch_requires_approval(tmp_path: Path) -> None:
    """Astra fresh P1 #1: workflow-only agents fail closed when workflow_write may require approval."""
    tool = TriggersTools()
    for idx, rule_match in enumerate(("workflow_write", "*workflow*")):
        approval_cfg = ToolApprovalConfig(
            default="auto_approve",
            rules=[ApprovalRuleConfig(match=rule_match, action="require_approval")],
        )
        ctx_wf, _ = _make_ctx(tmp_path / f"wf_{idx}", agent_name="planner", tool_approval=approval_cfg)
        err = await _call(tool, ctx_wf, action="watch_script", prompt="Alert", source=_SRC)
        assert err["status"] == "error"
        assert "'workflow_write'" in err["message"]
        tick_failure = check_script_check_access(
            ctx_wf.config,
            ctx_wf.runtime_paths,
            "planner",
            owner_user_id=_OWNER,
            require_placement=False,
        )
        assert tick_failure is not None
        assert (tick_failure.code, tick_failure.category) == ("workflow_approval_required", "agent")

        # Re-enabling a previously stored script_check for that workflow-only agent also fails closed.
        store = ReactiveTriggerStore(ctx_wf.runtime_paths)
        store.create_trigger(
            ReactiveTriggerRecord(
                trigger_id="sc_wf_reenable",
                owner_user_id=_OWNER,
                source=ScriptCheckSourceSpec(
                    agent="planner",
                    room_id=_ROOM,
                    source_digest=hashlib.sha256(_SRC.encode()).hexdigest(),
                ),
                target=TriggerTargetSpec(agent="planner", room_id=_ROOM, prompt="Alert"),
                enabled=False,
                disabled_reason="manual",
                created_at=1000.0,
                updated_at=1000.0,
            ),
            initial_script_check_checkpoint=ScriptCheckCheckpoint(
                source_utf8=_SRC,
                identity_json={"channel": "matrix"},
                next_poll_at=1000.0,
                updated_at=1000.0,
            ),
        )
        reenable_err = await _call(tool, ctx_wf, action="set_enabled", trigger_id="sc_wf_reenable", enabled=True)
        assert reenable_err["status"] == "error"
        assert "'workflow_write'" in reenable_err["message"]

        # An agent that ALSO has 'script' is judged by script_write and remains allowed.
        ctx_both, _ = _make_ctx(tmp_path / f"both_{idx}", agent_name="both", tool_approval=approval_cfg)
        ok_both = await _call(tool, ctx_both, action="watch_script", prompt="Alert", source=_SRC)
        assert ok_both["status"] == "ok"

    # Approval rules targeting action="start" (including partial argument matchers) still reject workflow-only agents.
    for idx, args_rule in enumerate(({"action": "start"}, {"action": "start", "source": "*"})):
        start_cfg = ToolApprovalConfig(
            default="auto_approve",
            rules=[ApprovalRuleConfig(match="workflow_write", arguments=args_rule, action="require_approval")],
        )
        ctx_start, _ = _make_ctx(tmp_path / f"wf_start_{idx}", agent_name="planner", tool_approval=start_cfg)
        err_start = await _call(tool, ctx_start, action="watch_script", prompt="Alert", source=_SRC)
        assert err_start["status"] == "error"
        assert "'workflow_write'" in err_start["message"]

    # Rules scoped to another agent, non-start workflow actions, or explicit action="start" auto-approval allow it.
    allowed_cfgs = (
        (
            "wf_other_agent",
            ToolApprovalConfig(
                default="auto_approve",
                rules=[ApprovalRuleConfig(match="workflow_write", agents="other_agent", action="require_approval")],
            ),
        ),
        (
            "wf_cancel_only",
            ToolApprovalConfig(
                default="auto_approve",
                rules=[
                    ApprovalRuleConfig(
                        match="workflow_write",
                        arguments={"action": "cancel"},
                        action="require_approval",
                    ),
                ],
            ),
        ),
        (
            "wf_start_auto",
            ToolApprovalConfig(
                default="require_approval",
                rules=[
                    ApprovalRuleConfig(match="workflow_write", arguments={"action": "start"}, action="auto_approve"),
                ],
            ),
        ),
        ("wf_ok", None),
    )
    for label, approval_cfg in allowed_cfgs:
        ctx_ok, _ = _make_ctx(tmp_path / label, agent_name="planner", tool_approval=approval_cfg)
        assert (await _call(tool, ctx_ok, action="watch_script", prompt="Alert", source=_SRC))["status"] == "ok"


@pytest.mark.asyncio
async def test_job_follow_up_envelope_cannot_author_script_check(tmp_path: Path) -> None:
    """Astra fresh P1 #2: non-silent follow_up_envelope turns (JOB_FOLLOW_UP) cannot author watch_script."""
    tool = TriggersTools()
    ctx_base, _ = _make_ctx(tmp_path / "followup")
    support = ToolRuntimeSupport(
        runtime=SimpleNamespace(
            client=ctx_base.client,
            config=ctx_base.config,
            orchestrator=ctx_base.orchestrator,
            agent_reply_memberships=ctx_base.agent_reply_memberships,
        ),  # type: ignore[arg-type]
        runtime_paths=ctx_base.runtime_paths,
        storage_path=ctx_base.storage_path or (tmp_path / "followup" / "data"),
        agent_name="coder",
        matrix_id=entity_identity_registry(ctx_base.config, ctx_base.runtime_paths).current_id("coder"),
        resolver=SimpleNamespace(
            deps=SimpleNamespace(conversation_reader=ctx_base.conversation_reader, relations=ctx_base.relations),
            cached_room=lambda _room_id: ctx_base.room,
        ),  # type: ignore[arg-type]
        hook_context=SimpleNamespace(bindings=lambda: ctx_base.hooks),  # type: ignore[arg-type]
        membership=None,  # type: ignore[arg-type]
    )

    key = ConversationKey(
        recipient="coder",
        room_id=_ROOM,
        thread_id="$thread:example.org",
        requester_id=_OWNER,
        silent=False,
    )
    env = follow_up_envelope(
        key,
        follow_up_id="job-follow-up:1",
        sender_id="@mindroom_coder:example.org",
        prompt="Background job completed.",
    )
    assert (env.source_kind, env.origin.intent, env.origin.automation_origin) == (
        "message",
        TurnIntent.JOB_FOLLOW_UP,
        "job_follow_up",
    )
    follow_up_ctx = support.build_context(ctx_base.target, user_id=_OWNER, source_envelope=env)
    assert follow_up_ctx is not None
    assert (follow_up_ctx.source_kind, follow_up_ctx.automation_origin) == ("message", "job_follow_up")
    err = await _call(tool, follow_up_ctx, action="watch_script", prompt="Alert", source=_SRC)
    assert err["status"] == "error"
    assert "unattended automation" in err["message"]

    # Even a pre-upgrade TurnOrigin with intent=JOB_FOLLOW_UP and automation_origin=None is blocked via build_context.
    legacy_env = replace(env, origin=replace(env.origin, automation_origin=None))
    legacy_ctx = support.build_context(ctx_base.target, user_id=_OWNER, source_envelope=legacy_env)
    assert legacy_ctx is not None
    assert legacy_ctx.automation_origin == "job_follow_up"
    err_legacy = await _call(tool, legacy_ctx, action="watch_script", prompt="Alert", source=_SRC)
    assert err_legacy["status"] == "error"
    assert "unattended automation" in err_legacy["message"]

    # Ordinary direct human MessageEnvelope built through the same ToolRuntimeSupport still succeeds.
    human_env = MessageEnvelope(
        source_event_id="$human-ev",
        target=ctx_base.target,
        body="Watch this",
        attachment_ids=(),
        mentioned_agents=(),
        agent_name="coder",
        origin=TurnOrigin(
            transport_sender_id=_OWNER,
            requester_id=_OWNER,
            sender_entity_name=None,
            requester_entity_name=None,
            sender_kind=SenderKind.USER,
            requester_kind=SenderKind.USER,
            intent=TurnIntent.USER_MESSAGE,
            source_kind="message",
            trust=TurnTrust.EXTERNAL,
        ),
    )
    human_ctx = support.build_context(ctx_base.target, user_id=_OWNER, source_envelope=human_env)
    assert human_ctx is not None
    assert human_ctx.automation_origin is None
    ok_human = await _call(tool, human_ctx, action="watch_script", prompt="Alert", source=_SRC)
    assert ok_human["status"] == "ok"


@pytest.mark.asyncio
async def test_private_per_user_worker_scope_rejected_at_create_and_reenable(tmp_path: Path) -> None:
    """Astra fresh P2 #4: private.per=user under worker placement fails immediately on create and re-enable."""
    tool = TriggersTools()
    private_agents = {
        "priv_user": {
            "display_name": "PrivUser",
            "rooms": [_ROOM],
            "tools": ["triggers", "script"],
            "model": "default",
            "private": {"per": "user"},
        },
        "priv_user_agent": {
            "display_name": "PrivUserAgent",
            "rooms": [_ROOM],
            "tools": ["triggers", "script"],
            "model": "default",
            "private": {"per": "user_agent"},
        },
    }
    ctx_worker_bad, _ = _make_ctx(
        tmp_path / "worker_bad",
        agent_name="priv_user",
        allow_local=False,
        worker_placement_mode=True,
        extra_agents=private_agents,
    )
    err_create = await _call(tool, ctx_worker_bad, action="watch_script", prompt="Alert", source=_SRC)
    assert err_create["status"] == "error"
    assert "private.per=user_agent" in err_create["message"]

    # Pre-seed a disabled rule and verify both set_enabled and update(enabled=True) reject it immediately.
    store = ReactiveTriggerStore(ctx_worker_bad.runtime_paths)
    store.create_trigger(
        ReactiveTriggerRecord(
            trigger_id="sc_priv_disabled",
            owner_user_id=_OWNER,
            source=ScriptCheckSourceSpec(
                agent="priv_user",
                room_id=_ROOM,
                source_digest=hashlib.sha256(_SRC.encode()).hexdigest(),
            ),
            target=TriggerTargetSpec(agent="priv_user", room_id=_ROOM, prompt="Alert"),
            enabled=False,
            disabled_reason="manual",
            created_at=1000.0,
            updated_at=1000.0,
        ),
        initial_script_check_checkpoint=ScriptCheckCheckpoint(
            source_utf8=_SRC,
            identity_json={"channel": "matrix"},
            next_poll_at=1000.0,
            updated_at=1000.0,
        ),
    )
    err_set = await _call(tool, ctx_worker_bad, action="set_enabled", trigger_id="sc_priv_disabled", enabled=True)
    err_upd = await _call(tool, ctx_worker_bad, action="update", trigger_id="sc_priv_disabled", enabled=True)
    assert err_set["status"] == "error"
    assert "private.per=user_agent" in err_set["message"]
    assert err_upd["status"] == "error"
    assert "private.per=user_agent" in err_upd["message"]

    # private.per=user_agent under worker placement succeeds.
    ctx_worker_ok, _ = _make_ctx(
        tmp_path / "worker_ok",
        agent_name="priv_user_agent",
        allow_local=False,
        worker_placement_mode=True,
        extra_agents=private_agents,
    )
    ok_worker = await _call(tool, ctx_worker_ok, action="watch_script", prompt="Alert", source=_SRC)
    assert ok_worker["status"] == "ok"

    # private.per=user under local placement succeeds (no worker placement constraint).
    ctx_local_ok, _ = _make_ctx(
        tmp_path / "local_ok",
        agent_name="priv_user",
        allow_local=True,
        worker_placement_mode=False,
        extra_agents=private_agents,
    )
    ok_local = await _call(tool, ctx_local_ok, action="watch_script", prompt="Alert", source=_SRC)
    assert ok_local["status"] == "ok"


def _room_triggers_app(ctx: ToolRuntimeContext) -> FastAPI:
    client = _client(joined_rooms=(_ROOM,))
    client.joined_members.side_effect = lambda rid: (
        joined_members_response(rid, client.user_id, _OWNER, _OTHER)
        if rid == _ROOM
        else nio.JoinedMembersError("not joined")
    )
    app = _bound(client)
    app.include_router(room_triggers.router)
    state = ensure_app_state(app)
    state.api_state = _api_state(ctx.config, ctx.runtime_paths)
    state.external_trigger_runtime = ExternalTriggerRuntime(
        target_bot=lambda _name: None,
        config_generation=1,
        on_reactive_event=MagicMock(),
    )
    return app


def _patch_room_trigger(ctx: ToolRuntimeContext, trigger_id: str, *, enabled: bool) -> Response:
    app = _room_triggers_app(ctx)
    return TestClient(app).patch(
        f"/api/rooms/{_ROOM}/triggers/{trigger_id}",
        headers=_signed_in(app, _OWNER),
        json={"enabled": enabled},
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_plain_member_reads")
async def test_room_trigger_health_shows_wake_budget_only_to_owner(tmp_path: Path) -> None:
    """Room members, even trigger admins, do not see an owner's check health."""
    ctx, _ = _make_ctx(tmp_path)
    created = await _call(TriggersTools(), ctx, action="watch_script", prompt="Alert", source=_SRC)
    assert created["status"] == "ok", created
    tid = created["trigger"]["trigger_id"]
    store = ReactiveTriggerStore(ctx.runtime_paths)
    cp = store.get_script_check_checkpoint(tid)
    assert cp is not None
    assert store.upsert_script_check_checkpoint(tid, cp.model_copy(update={"auto_wake_count": 2}))

    app = _room_triggers_app(ctx)
    with TestClient(app) as client:
        for user, count in ((_OWNER, 2), (_OTHER, None)):
            response = client.get(f"/api/rooms/{_ROOM}/triggers", headers=_signed_in(app, user))
            assert response.status_code == 200, response.text
            (row,) = response.json()["triggers"]
            assert row["trigger_id"] == tid
            assert row["script_check"]["auto_wake_count"] == count


@pytest.mark.asyncio
async def test_unsupported_worker_backend_rejected_at_create_and_reenable(tmp_path: Path) -> None:
    """Static worker-backend launch check rejects static_runner and non-isolated Kubernetes at create and re-enable."""
    tool = TriggersTools()
    rejected_cases = [
        ("static_default_selective", {"MINDROOM_SANDBOX_EXECUTION_MODE": "selective"}, "shared static sandbox runner"),
        (
            "static_explicit_selective",
            {"MINDROOM_WORKER_BACKEND": "static_runner", "MINDROOM_SANDBOX_EXECUTION_MODE": "selective"},
            "shared static sandbox runner",
        ),
        ("k8s_no_gateway", {"MINDROOM_WORKER_BACKEND": "kubernetes"}, "gateway-only listener"),
        (
            "k8s_flag_without_url",
            {"MINDROOM_WORKER_BACKEND": "kubernetes", "MINDROOM_SCRIPT_GATEWAY_ISOLATED": "true"},
            "gateway-only listener",
        ),
        (
            "docker_no_gateway",
            {"MINDROOM_WORKER_BACKEND": "docker"},
            "MINDROOM_SCRIPT_GATEWAY_URL or MINDROOM_PUBLIC_URL",
        ),
    ]
    for label, env_overrides, expected_error in rejected_cases:
        ctx, _ = _make_ctx(tmp_path / label, allow_local=False, extra_env=env_overrides)
        store = ReactiveTriggerStore(ctx.runtime_paths)
        resolve_spy = AsyncMock(side_effect=AssertionError("resolve_source must not read path when placement fails"))
        with patch.object(ScriptRunManager, "resolve_source", resolve_spy):
            err_create = await _call(
                tool,
                ctx,
                action="watch_script",
                prompt="Alert",
                path="checks/secret.py",
            )
        assert err_create["status"] == "error", label
        assert expected_error in err_create["message"], (label, err_create["message"])
        assert not resolve_spy.called, label
        assert store.list_triggers(include_disabled=True) == [], label
        assert store.get_script_check_checkpoint("sc_never_created") is None

        # Pre-seed a disabled rule and verify set_enabled, update(enabled=True), and Room Triggers PATCH all reject it.
        tid = f"sc_disabled_{label}"
        store.create_trigger(
            ReactiveTriggerRecord(
                trigger_id=tid,
                owner_user_id=_OWNER,
                source=ScriptCheckSourceSpec(
                    agent="coder",
                    room_id=_ROOM,
                    source_digest=hashlib.sha256(_SRC.encode()).hexdigest(),
                ),
                target=TriggerTargetSpec(agent="coder", room_id=_ROOM, prompt="Alert"),
                enabled=False,
                disabled_reason="manual",
                created_at=1000.0,
                updated_at=1000.0,
            ),
            initial_script_check_checkpoint=ScriptCheckCheckpoint(
                revision=2,
                source_utf8=_SRC,
                identity_json={"channel": "matrix"},
                next_poll_at=1000.0,
                updated_at=1000.0,
            ),
        )
        err_set = await _call(tool, ctx, action="set_enabled", trigger_id=tid, enabled=True)
        err_upd = await _call(tool, ctx, action="update", trigger_id=tid, enabled=True)
        patch_resp = _patch_room_trigger(ctx, tid, enabled=True)

        assert err_set["status"] == "error", label
        assert expected_error in err_set["message"], (label, err_set["message"])
        assert err_upd["status"] == "error", label
        assert expected_error in err_upd["message"], (label, err_upd["message"])
        assert patch_resp.status_code == 409, (label, patch_resp.text)
        assert expected_error in patch_resp.json()["detail"], (label, patch_resp.json())

        after = store.get_trigger(tid)
        cp_after = store.get_script_check_checkpoint(tid)
        assert after is not None, label
        assert not after.enabled, label
        assert cp_after is not None, label
        assert cp_after.revision == 2, label

    # Positive controls: dedicated Docker with gateway/public URL and isolated Kubernetes succeed.
    allowed_cases = [
        (
            "docker_gateway_url_ok",
            {
                "MINDROOM_WORKER_BACKEND": "docker",
                "MINDROOM_SCRIPT_GATEWAY_URL": "http://script-gateway.test/api/script-gateway",
            },
        ),
        (
            "docker_public_url_ok",
            {
                "MINDROOM_WORKER_BACKEND": "docker",
                "MINDROOM_PUBLIC_URL": "https://mindroom.example.org",
            },
        ),
        (
            "k8s_isolated_ok",
            {
                "MINDROOM_WORKER_BACKEND": "kubernetes",
                "MINDROOM_SCRIPT_GATEWAY_ISOLATED": "true",
                "MINDROOM_SCRIPT_GATEWAY_URL": "http://script-gateway.test/api/script-gateway",
            },
        ),
    ]
    for label, env_overrides in allowed_cases:
        ctx_ok, _ = _make_ctx(tmp_path / label, allow_local=False, extra_env=env_overrides)
        created = await _call(tool, ctx_ok, action="watch_script", prompt="Alert", source=_SRC)
        assert created["status"] == "ok", (label, created)
        tid = created["trigger"]["trigger_id"]
        assert (await _call(tool, ctx_ok, action="set_enabled", trigger_id=tid, enabled=False))["status"] == "ok"
        assert (await _call(tool, ctx_ok, action="set_enabled", trigger_id=tid, enabled=True))["status"] == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setting", "dedicated", "allow_local", "source", "expected"),
    [
        ("auto", False, False, "poll_tool = tool\n" + _SRC, "monty"),
        ("auto", True, False, _SRC, "monty"),
        ("auto", True, False, "import socket\n" + _SRC, "worker"),
        ("auto", True, False, "def check():\n    if not state:\n        return None\n", "worker"),
        ("auto", True, False, "def check():\n    import socket\n", "worker"),
        ("monty", True, False, "def check():\n    import socket\n", "monty"),
        ("auto", False, False, "def check():\n    return len(state)\n", "monty"),
        ("auto", False, False, "def check():\n    state = {}\n    return len(state)\n", "monty"),
        (
            "auto",
            True,
            False,
            "def check():\n"
            "    import json\n"
            "    if 'x' not in state:\n"
            "        state['x'] = state.get('x') or json.loads(tool('feed.read'))\n",
            "monty",
        ),
        ("monty", True, False, _SRC, "monty"),
        ("worker", False, False, _SRC, "Route this agent to a worker"),
        ("worker", True, False, "builtins_ref = __builtins__\n" + _SRC, "worker"),
        ("monty", False, True, "builtins_ref = __builtins__\n" + _SRC, "__builtins__"),
        ("auto", False, True, "import socket\n" + _SRC, "worker"),
        ("auto", False, False, "import socket\n" + _SRC, "No module named 'socket'"),
        ("monty", False, True, "def check():\n    seen = {}\n    del seen['a']\n", "'del' statement"),
        ("monty", False, True, "tool('feed', 'read')\n" + _SRC, "tool() is not allowed during module load"),
        ("monty", False, True, "state.set('x', True)\n" + _SRC, "state mutations are not allowed during module load"),
        ("monty", False, True, "state['x'] = 1\n" + _SRC, "state mutations are not allowed during module load"),
        ("monty", False, True, "state.update({'x': 1})\n" + _SRC, "state mutations are not allowed during module load"),
        (
            "monty",
            False,
            True,
            "state.setdefault('x', 1)\n" + _SRC,
            "state mutations are not allowed during module load",
        ),
    ],
)
async def test_watch_script_runtime_selection(
    tmp_path: Path,
    setting: str,
    dedicated: bool,
    allow_local: bool,
    source: str,
    expected: str,
) -> None:
    """Authoring alone selects the runtime, and the stored rule retains it on enable."""
    pytest.importorskip("pydantic_monty")
    ctx, _ = _make_ctx(
        tmp_path,
        allow_local=allow_local,
        worker_placement_mode=dedicated,
        script_check_runtime=setting,
    )
    tool = TriggersTools()
    result = await _call(tool, ctx, action="watch_script", trigger_id="check", prompt="Notify", source=source)
    store = ReactiveTriggerStore(ctx.runtime_paths)
    if expected not in {"monty", "worker"}:
        assert result["status"] == "error"
        assert expected in result["message"]
        assert store.list_triggers(include_disabled=True) == []
        return
    assert result["status"] == "ok", result
    assert result["trigger"]["source"]["runtime"] == expected
    assert store.get_trigger("check").source.runtime == expected
    if expected == "monty" and not dedicated:
        assert (await _call(tool, ctx, action="set_enabled", trigger_id="check", enabled=False))["status"] == "ok"
        assert _patch_room_trigger(ctx, "check", enabled=True).status_code == 200


@pytest.mark.asyncio
async def test_auto_script_check_validates_backend_only_on_fallback(tmp_path: Path) -> None:
    """An invalid worker backend is irrelevant to Monty, but explained when CPython is needed."""
    pytest.importorskip("pydantic_monty")
    ctx, _ = _make_ctx(
        tmp_path,
        allow_local=False,
        extra_env={"MINDROOM_WORKER_BACKEND": "invalid"},
        script_check_runtime="auto",
    )
    _, _, runtime = await resolve_script_check_source(
        ctx.config,
        ctx.runtime_paths,
        ctx.agent_name,
        AsyncMock(return_value=_SRC.encode()),
    )
    assert runtime == "monty"
    with pytest.raises(ValueError, match="Unsupported worker backend: invalid"):
        await resolve_script_check_source(
            ctx.config,
            ctx.runtime_paths,
            ctx.agent_name,
            AsyncMock(return_value=("import socket\n" + _SRC).encode()),
        )


@pytest.mark.asyncio
async def test_monty_authoring_probe_reports_module_load_timeout() -> None:
    """A module-load deadline is explained without launching an actual tick."""
    pytest.importorskip("pydantic_monty")
    with pytest.raises(MontyScriptCheckError, match="exceeded its time limit during module load"):
        await _probe_monty_script_check_source("while True: pass\n" + _SRC, timeout_seconds=1)


@pytest.mark.asyncio
async def test_shared_room_can_author_a_local_script_check(tmp_path: Path) -> None:
    """A shared multi-user room can watch a check written for its own agent and room."""
    context, _ = _make_ctx(tmp_path, joined_users=(_OWNER, _OTHER))
    created = await _call(TriggersTools(), context, action="watch_script", prompt="Watch", source=_SRC)
    assert created["status"] == "ok", created
    trigger = created["trigger"]
    assert trigger["source"]["room_id"] == trigger["target"]["room_id"] == context.room_id
    assert trigger["source"]["agent"] == trigger["target"]["agent"] == context.agent_name
