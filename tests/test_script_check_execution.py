"""Tests for script_check execution: policy/gateway, live subprocess ticks, slow retirement & launch/exec timeout, reload."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import hashlib
import json
import runpy
import sqlite3
import sys
import threading
import time
import traceback
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, create_autospec, patch
from urllib.error import URLError

import aiohttp
import httpx
import nio
import pytest
from fastapi import FastAPI
from nio.durable import DurableSync
from pydantic import TypeAdapter
from structlog.testing import capture_logs

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.api.listener import serve_listener
from mindroom.api.script_gateway import bind_script_tool_broker
from mindroom.api.script_gateway import router as script_gateway_router
from mindroom.approval.tool_approval import BackgroundScriptToolOrigin, ToolApprovalDecision
from mindroom.cancellation import request_task_cancel
from mindroom.config.main import Config
from mindroom.config.plugin import PluginEntryConfig
from mindroom.constants import resolve_primary_runtime_paths
from mindroom.event_journal.models import (
    AdmissionFacts,
    EventClass,
    EventKind,
    InboundEvent,
    IngestionRecordAdmission,
    IngestionRecordDisposition,
)
from mindroom.hooks.context import HookBindings, ToolBeforeCallContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_BEFORE_CALL
from mindroom.matrix.invited_rooms_store import invited_rooms_path, remember_invited_room
from mindroom.matrix.room_reconciliation import RoomStateSnapshot
from mindroom.matrix.users import AgentMatrixUser
from mindroom.message_target import MessageTarget
from mindroom.orchestration import script_checks as sc_mod
from mindroom.orchestration.script_checks import build_script_check_tick_runner
from mindroom.orchestration.script_runtime import (
    ScriptRuntimeLifecycle,
    _LiveScriptRuntimeResolver,
    build_script_runtime,
)
from mindroom.reactive_triggers.dispatch import DispatchResult, check_reactive_source_access
from mindroom.reactive_triggers.models import (
    ReactiveTriggerRecord,
    ScriptCheckCheckpoint,
    ScriptCheckSourceSpec,
    TriageSpec,
    TriggerEvent,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.monty_check import resolve_script_check_source
from mindroom.reactive_triggers.script_check import (
    _MAX_SCRIPT_CHECK_ERROR_MESSAGE_CHARS,
    _SCRIPT_CHECK_RUNTIME_GLOBALS,
    SCRIPT_CHECK_BOOTSTRAP_SOURCE,
    sanitize_script_check_output_excerpt,
)
from mindroom.reactive_triggers.script_check_health import (
    SCRIPT_CHECK_TOOL_SIGNATURE_ERROR,
    is_deterministic_script_check_failure,
)
from mindroom.reactive_triggers.script_check_poller import ScriptCheckPoller, ScriptCheckTickOutcome
from mindroom.reactive_triggers.service import ReactiveTriggerService
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from mindroom.reactive_triggers.triage import TriageOutcome
from mindroom.redaction import REDACTED
from mindroom.script_runs.broker import ScriptCheckTickSlot, ScriptRuntimeWorkerAuthority, ScriptToolBroker
from mindroom.script_runs.launch_contract import GATEWAY_URL_ENV, RUN_ID_ENV, TOKEN_PATH_ENV
from mindroom.script_runs.manager import ScriptRunManager, ScriptRunManagerError
from mindroom.script_runs.models import ScriptCallState, ScriptRunRecord, ScriptRunState, ScriptToolGrant, utc_timestamp
from mindroom.script_runs.policy import resolve_current_script_tool
from mindroom.script_runs.reasons import (
    MAX_RUNTIME_EXCEEDED,
    PROCESS_EXIT_OBSERVED,
    RUNTIME_SHUTDOWN,
    SUPERVISOR_UNAVAILABLE,
)
from mindroom.script_runs.store import ScriptRunStore, ScriptRunStoreError, mint_script_capability
from mindroom.script_runs.transport import GatewayTransportError, ScriptGatewayTransport
from mindroom.script_runs.worker_client import ScriptWorkerClient
from mindroom.shell.supervisor import _ShellSupervisorManager
from mindroom.tool_system.authoring import Toolkit, passthrough_tool
from mindroom.tool_system.invocation import run_tool_call
from mindroom.tool_system.tool_function import ToolFunction, ToolGate
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.turn_restrictions import SCRIPT_CHECK_WRITE_CAPABILITY, TurnRestrictions
from mindroom.workers.backend import WorkerBackendShuttingDownError, WorkerStartTimeoutError
from mindroom.workers.models import WorkerHandle
from tests.access_schema_support import joined_member_state_response
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.bot_helpers import make_test_agent_bot
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
)
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_inputs import bound_worker_launch_config

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from urllib.request import Request

    from mindroom.bot import AgentBot
    from mindroom.reactive_triggers.models import ScriptCheckRuntime
    from mindroom.tool_system.runtime_context import ToolExecutionContext, ToolRuntimeContext
    from mindroom.workers.backend import WorkerBackend

_OWNER = "@alice:example.org"
_ROOM = "!room:example.org"
_SRC = "def check():\n    return None\n"
_DIGEST = hashlib.sha256(_SRC.encode()).hexdigest()
_LINUX_ONLY = pytest.mark.skipif(sys.platform != "linux", reason="Local background script supervision requires Linux")


def _script_ctx(
    tmp_path: Path,
    *,
    tools: list[str],
    policy: dict[str, Any] | None = None,
    tool_approval: dict[str, Any] | None = None,
    hook_registry: HookRegistry | None = None,
    allow_local: bool = False,
    worker_tools: list[str] | None = None,
    worker_backend: str | None = None,
) -> ToolRuntimeContext:
    env = {"MATRIX_HOMESERVER": "https://example.org", "MATRIX_SERVER_NAME": "example.org"}
    if allow_local:
        env["MINDROOM_ALLOW_UNSAFE_LOCAL_SCRIPTS"] = "1"
    if worker_backend is not None:
        env["MINDROOM_WORKER_BACKEND"] = worker_backend
        env["MINDROOM_SCRIPT_GATEWAY_URL"] = "http://127.0.0.1:8765"
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env=env,
    )
    raw_cfg: dict[str, Any] = {
        "defaults": {"allow_shell_without_worker": allow_local},
        "models": {"default": {"provider": "openai", "id": "gpt-4o-mini"}},
        "agents": {"coder": {"display_name": "Coder", "rooms": [_ROOM], "tools": tools, "model": "default"}},
        "authorization": {"global_users": [_OWNER]},
        "triggers": {"enabled": True, **(policy or {})},
    }
    if tool_approval is not None:
        raw_cfg["tool_approval"] = tool_approval
    if worker_tools is not None:
        raw_cfg["agents"]["coder"]["worker_tools"] = worker_tools
    cfg = bind_runtime_paths(Config.model_validate(raw_cfg), paths)
    return make_test_tool_runtime_context(
        agent_name="coder",
        target=MessageTarget(
            room_id=_ROOM,
            source_thread_id="$thread:example.org",
            resolved_thread_id="$thread:example.org",
            reply_to_event_id="$e:example.org",
            session_id="session-1",
        ),
        requester_id=_OWNER,
        client=make_matrix_client_mock(user_id="@mindroom_coder:example.org"),
        config=cfg,
        runtime_paths=paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        hooks=HookBindings(registry=hook_registry or HookRegistry.empty()),
    )


class _SimpleResolver:
    def __init__(self, context: ToolRuntimeContext) -> None:
        self.context = context
        self.approval_requests = 0

    def is_authorized(self, _run: ScriptRunRecord, *, config: Config | None = None) -> bool | None:
        del config
        return True

    def resolve(self, _run: ScriptRunRecord, *, correlation_id: str) -> ToolRuntimeContext:
        return replace(self.context, correlation_id=correlation_id)

    def resolve_worker_authority(
        self,
        run: ScriptRunRecord,
        *,
        context: ToolExecutionContext,
    ) -> ScriptRuntimeWorkerAuthority:
        return ScriptRuntimeWorkerAuthority(
            worker_id=None,
            local_unsafe=run.local_unsafe,
            worker_target=context.resolve_worker_target(),
        )

    async def request_approval(
        self,
        *,
        origin: BackgroundScriptToolOrigin,
        context: ToolRuntimeContext,
        grant: ScriptToolGrant,
        arguments: dict[str, object],
        timeout_seconds: float,
    ) -> ToolApprovalDecision:
        del origin, context, grant, arguments, timeout_seconds
        self.approval_requests += 1
        return ToolApprovalDecision(approved=True)

    async def settle_approval(self, origin: BackgroundScriptToolOrigin, *, reason: str) -> None:
        del origin, reason

    async def settle_run_approvals(self, run_id: str, *, reason: str) -> None:
        del run_id, reason


def _create_run(
    store: ScriptRunStore,
    ctx: ToolRuntimeContext,
    run_id: str,
    *,
    sc_uid: str | None = None,
) -> tuple[ScriptRunRecord, str]:
    token, tok_hash = mint_script_capability()
    run = ScriptRunRecord(
        run_id=run_id,
        agent_name=ctx.agent_name,
        owner_user_id=ctx.requester_id,
        room_id=ctx.room_id,
        thread_root_event_id=ctx.resolved_thread_id,
        execution_identity=serialize_tool_execution_identity(ctx.execution_identity),
        source_digest=_DIGEST,
        grants=(),
        token_hash=tok_hash,
        script_check_rule_uid=sc_uid,
        local_unsafe=True,
    )
    return store.create_run(run), token


class _FeedToolkit(Toolkit):
    def __init__(self, items: list[str], *, proxy_calls: list[str] | None = None) -> None:
        self.items = items
        self.proxy_calls = proxy_calls
        self.reads = 0
        super().__init__(name="feed", tools=[self.fetch_items, self.confirm_op, self.flaky_op, self.limit_items])

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        if function.name == "confirm_op":
            function = replace(function, gate=ToolGate.CONFIRM)
        if function.name == "limit_items":
            function = replace(function, compat_parameters=frozenset({"legacy_limit"}))
        if (proxy_calls := self.proxy_calls) is None:
            return function
        # Model the worker stand-in: the signature is open, but the offered schema and original tool aren't.
        entrypoint = function.entrypoint

        def proxy(**kwargs: object) -> object:
            proxy_calls.append(function.name)
            return entrypoint(**kwargs)

        return replace(function, entrypoint=proxy)

    def fetch_items(self, ids: list[str] | None = None) -> str:
        self.reads += 1
        return json.dumps({"items": [item for item in self.items if ids is None or item in ids]})

    def confirm_op(self) -> str:
        return "confirmed"

    def flaky_op(self) -> str:
        msg = "HTTP 500 upstream error"
        raise ConnectionError(msg)

    def limit_items(self, limit: int) -> str:
        if limit < 0:
            # An actual ValidationError from the tool body, not from its argument boundary.
            TypeAdapter(int).validate_python("invalid upstream value")
        return json.dumps(self.items[:limit])


class _FakeBot:
    def __init__(self, ctx: ToolRuntimeContext, *, send_log: list[dict[str, Any]]) -> None:
        self.agent_name, self.running, self.config, self.send_log = ctx.agent_name, True, ctx.config, send_log
        self.conversation_reader, self.orchestrator = ctx.conversation_reader, None
        self.accepting_work = True
        self.first_sync_complete = True
        client = make_matrix_client_mock(user_id="@mindroom_coder:example.org")
        client.rooms = {
            _ROOM: SimpleNamespace(users={_OWNER: object(), "@mindroom_coder:example.org": object()}, encrypted=False),
        }
        client.room_send = AsyncMock(side_effect=self._room_send)
        client.room_get_state_event.side_effect = partial(joined_member_state_response, joined_users=(_OWNER,))
        self.client = client
        self.tool_runtime_support = SimpleNamespace(
            context_for_identity=lambda identity, *, correlation_id: replace(
                ctx,
                requester_id=identity.requester_id,
                agent_name=identity.agent_name,
                correlation_id=correlation_id,
                client=self.client,
                config=self.config,
            ),
        )

    async def is_room_retained(self, room_id: str) -> bool:
        return room_id == _ROOM  # This double represents a configured source room.

    async def _room_send(
        self,
        room_id: str,
        message_type: str,
        content: dict[str, Any],
        **_kw: object,
    ) -> nio.RoomSendResponse:
        self.send_log.append({"room_id": room_id, "message_type": message_type, "content": content})
        return nio.RoomSendResponse(event_id=f"$sent_{len(self.send_log)}", room_id=room_id)


@asynccontextmanager
async def _live_harness(
    tmp_path: Path,
    *,
    tools: list[str],
    policy: dict[str, Any] | None = None,
    tool_approval: dict[str, Any] | None = None,
    hook_registry: HookRegistry | None = None,
    runtime: ScriptCheckRuntime = "worker",
    worker_tools: list[str] | None = None,
) -> AsyncIterator[SimpleNamespace]:
    if runtime == "monty":
        pytest.importorskip("pydantic_monty")
    ctx = _script_ctx(
        tmp_path,
        tools=tools,
        policy=policy,
        tool_approval=tool_approval,
        hook_registry=hook_registry,
        allow_local=runtime == "worker",
        worker_tools=worker_tools,
    )
    send_log: list[dict[str, Any]] = []
    bot, memberships = _FakeBot(ctx, send_log=send_log), AgentReplyMembershipIndex()
    script_store, resolver = ScriptRunStore(ctx.runtime_paths), _SimpleResolver(ctx)
    broker = ScriptToolBroker(store=script_store, runtime_resolver=resolver)
    broker.open_call_admission()
    manager = ScriptRunManager(
        store=script_store,
        broker=broker,
        worker_client=ScriptWorkerClient(),
        worker_backend=None,
        gateway_url="",
    )
    trig_store = ReactiveTriggerStore(ctx.runtime_paths)
    runner = build_script_check_tick_runner(
        runtime_paths=ctx.runtime_paths,
        bots=lambda: {"coder": bot},  # type: ignore[arg-type,return-value]
        memberships=memberships,
        manager_provider=lambda: manager,
        broker=broker,
    )
    service = ReactiveTriggerService(
        runtime_paths=ctx.runtime_paths,
        config_provider=lambda: ctx.config,
        bots=lambda: {"coder": bot},  # type: ignore[arg-type,return-value]
        memberships=memberships,
        store=trig_store,
        script_check_runner=runner,
    )
    harness = SimpleNamespace(
        ctx=ctx,
        bot=bot,
        send_log=send_log,
        script_store=script_store,
        trig_store=trig_store,
        resolver=resolver,
        broker=broker,
        manager=manager,
        runner=runner,
        service=service,
    )
    if runtime == "monty":
        try:
            yield harness
        finally:
            await service.stop()
        return
    supervisor = _ShellSupervisorManager()
    socket_path = supervisor.ensure()
    try:
        with (
            patch("mindroom.script_runs.manager.ensure_shell_supervisor", return_value=socket_path),
            patch("mindroom.script_runs.manager.background_script_supervision_supported", return_value=True),
        ):
            app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
            app.include_router(script_gateway_router)
            bind_script_tool_broker(app, broker)
            async with serve_listener(
                app,
                name="script_gateway_listener",
                host="127.0.0.1",
                port=0,
                log_level="WARNING",
                ws="none",
                access_log=True,
            ) as port:
                manager.gateway_url = f"http://127.0.0.1:{port}/api/script-gateway"
                yield harness
    finally:
        await service.stop()
        supervisor.shutdown()


def _live_script_lifecycle(h: SimpleNamespace) -> ScriptRuntimeLifecycle:
    return ScriptRuntimeLifecycle(
        runtime_paths=h.ctx.runtime_paths,
        store=h.script_store,
        broker=h.broker,
        manager=h.manager,
        resolver=h.resolver,
        config_provider=lambda: h.bot.config,
        worker_lease_provider=lambda _loc: None,
        api_enabled=False,
    )


def _create_live_rule(
    h: SimpleNamespace,
    tid: str,
    src: str,
    *,
    triage: TriageSpec | None = None,
    reopen_on_fire: bool = False,
    runtime: ScriptCheckRuntime = "worker",
) -> ReactiveTriggerRecord:
    rule = ReactiveTriggerRecord(
        trigger_id=tid,
        owner_user_id=_OWNER,
        source=ScriptCheckSourceSpec(
            agent="coder",
            room_id=_ROOM,
            source_digest=hashlib.sha256(src.encode()).hexdigest(),
            poll_interval_seconds=60,
            runtime=runtime,
        ),
        triage=triage,
        target=TriggerTargetSpec(
            agent="coder",
            room_id=_ROOM,
            thread_id="$thread:example.org",
            reopen_on_fire=reopen_on_fire,
            prompt="Check alert",
        ),
        created_at=1000.0,
        updated_at=1000.0,
    )
    cp = ScriptCheckCheckpoint(
        revision=1,
        source_utf8=src,
        identity_json=dict(serialize_tool_execution_identity(h.ctx.execution_identity)),
        state={},
        next_poll_at=0.0,
        updated_at=1000.0,
    )
    return h.trig_store.create_trigger(rule, initial_script_check_checkpoint=cp)


def test_script_check_rejects_a_saved_identity_owned_by_someone_else(tmp_path: Path) -> None:
    """The script check must authorize its rule's bound owner before rebuilding live context."""
    context = _script_ctx(tmp_path, tools=["triggers", "script"])
    source = ScriptCheckSourceSpec(agent="coder", room_id=_ROOM, source_digest="1" * 64)
    rule = ReactiveTriggerRecord(
        trigger_id="check",
        owner_user_id=context.requester_id,
        source=source,
        target=TriggerTargetSpec(agent="coder", room_id=_ROOM, prompt="Check"),
        created_at=1,
        updated_at=1,
    )
    checkpoint = ScriptCheckCheckpoint(
        source_utf8="def check(): return None",
        identity_json=serialize_tool_execution_identity(context.execution_identity),
        updated_at=1,
    )
    parse = sc_mod._ScriptCheckRunner._parse_identity
    assert parse(rule, source, checkpoint) == context.execution_identity
    assert parse(rule.model_copy(update={"owner_user_id": "@other:example.org"}), source, checkpoint).error_code == (
        "identity_mismatch"
    )


def test_legacy_script_run_rows_default_to_process_runtime(tmp_path: Path) -> None:
    """Loading an existing database adds runtime without changing a process-backed tick."""
    ctx = _script_ctx(tmp_path, tools=["triggers", "script"])
    store = ScriptRunStore(ctx.runtime_paths)
    run, _ = _create_run(store, ctx, f"script-{'1' * 32}", sc_uid="old-watch")
    with closing(sqlite3.connect(store.database_path)) as conn:
        conn.execute("ALTER TABLE script_runs DROP COLUMN runtime")
    assert ScriptRunStore(ctx.runtime_paths).get_run(run.run_id) == run


def test_script_run_store_rejects_unknown_runtime(tmp_path: Path) -> None:
    """A persisted runtime the primary does not understand must not be treated as a process."""
    ctx = _script_ctx(tmp_path, tools=["triggers", "script"])
    store = ScriptRunStore(ctx.runtime_paths)
    run, _ = _create_run(store, ctx, f"script-{'1' * 32}", sc_uid="watch")
    with closing(sqlite3.connect(store.database_path)) as conn, conn:
        conn.execute("UPDATE script_runs SET runtime = 'unexpected' WHERE run_id = ?", (run.run_id,))
    with pytest.raises(ScriptRunStoreError, match="Unknown script run runtime"):
        store.get_run(run.run_id)


@pytest.mark.asyncio
async def test_policy_gateway_routes_and_manager_isolation(tmp_path: Path) -> None:
    """Policy restricts toolkits, gateway bounds check-input/check-result, and ScriptRunManager hides script_check runs."""
    ctx_pol = _script_ctx(
        tmp_path / "pol",
        tools=["triggers", "script", "calculator", "website"],
        policy={"script_check_allowed_tools": ["calculator", "triggers"]},
    )
    assert (
        resolve_current_script_tool(ctx_pol, ScriptToolGrant("calculator", "calculate"), run_kind="script_check")
        is not None
    )
    assert resolve_current_script_tool(ctx_pol, ScriptToolGrant("website", "read_url"), run_kind="script_check") is None
    assert (
        resolve_current_script_tool(ctx_pol, ScriptToolGrant("triggers", "triggers_read"), run_kind="script_check")
        is None
    )

    store = ScriptRunStore(ctx_pol.runtime_paths)
    broker = ScriptToolBroker(store=store, runtime_resolver=_SimpleResolver(ctx_pol))
    broker.open_call_admission()
    sc_run, sc_tok = _create_run(store, ctx_pol, f"script-{'a' * 32}", sc_uid="uid-a")
    plain_run, plain_tok = _create_run(store, ctx_pol, f"script-{'b' * 32}")
    app = FastAPI()
    app.include_router(script_gateway_router)
    bind_script_tool_broker(app, broker)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        hdr = {"Authorization": f"Bearer {sc_tok}"}
        inp, res = (
            f"/api/script-gateway/runs/{sc_run.run_id}/check-input",
            f"/api/script-gateway/runs/{sc_run.run_id}/check-result",
        )
        assert (await client.get(inp, headers=hdr)).status_code == 404
        with broker.check_tick(sc_run.run_id, source=_SRC, source_digest=_DIGEST, initial_state={"k": 1}) as slot:
            assert (await client.get(inp, headers={"Authorization": f"Bearer {plain_tok}"})).status_code == 404
            assert (await client.get(inp, headers=hdr)).json() == {
                "source": _SRC,
                "source_digest": _DIGEST,
                "state": {"k": 1},
            }
            assert (await client.post(res, headers=hdr, json={"extra": 1})).status_code == 422
            assert (
                await client.post(res, headers={**hdr, "Content-Type": "application/json"}, content='{"result": NaN}')
            ).status_code == 422
            assert (
                await client.post(
                    res,
                    headers={**hdr, "Content-Type": "application/json"},
                    content=json.dumps({"result": "x" * (129 * 1024)}),
                )
            ).status_code == 413
            body = {"result": {"hits": 2}, "state": {"k": 2}, "state_changed": True, "error": None}
            assert (await client.post(res, headers=hdr, json=body)).status_code == 200
            assert (await client.post(res, headers=hdr, json=body)).status_code == 200
            assert (await client.post(res, headers=hdr, json={**body, "result": {"hits": 9}})).status_code == 409
            assert (slot.result, slot.state, slot.state_changed) == ({"hits": 2}, {"k": 2}, True)

    manager = ScriptRunManager(
        store=store,
        broker=broker,
        worker_client=ScriptWorkerClient(),
        worker_backend=None,
        gateway_url="http://127.0.0.1:8765",
    )
    assert [r.run_id for r in await manager.list(ctx_pol)] == [plain_run.run_id]
    with pytest.raises(ScriptRunManagerError, match="not found"):
        await manager.cancel(ctx_pol, run_id=sc_run.run_id)


@pytest.mark.asyncio
async def test_watch_script_posts_sanitized_unexpected_keyword_failure(tmp_path: Path) -> None:
    """A shell argument error queues a script failure notice without exposing the input value."""
    secret = "sk-not-for-the-room"  # noqa: S105 - synthetic secret used to exercise redaction.
    source = f'def check():\n    return tool("shell", "run_shell_command", args="echo ok", timeout={secret!r})\n'
    trigger_id = "sc_invalid_shell_args"
    async with _live_harness(
        tmp_path,
        tools=["triggers", "script", "shell"],
        policy={"script_check_allowed_tools": ["shell"]},
        runtime="monty",
        worker_tools=[],  # Exercise shell argument validation without a worker service or command execution.
    ) as h:
        _create_live_rule(h, trigger_id, source, runtime="monty")
        assert await h.service._poll_script_checks_once() == 0
        assert h.trig_store.list_due_health_notices() == []
        first = h.trig_store.get_script_check_checkpoint(trigger_id)
        h.trig_store.upsert_script_check_checkpoint(trigger_id, first.model_copy(update={"next_poll_at": 0.0}))
        assert await h.service._poll_script_checks_once() == 0
        (notice,) = h.trig_store.list_due_health_notices()
        assert (notice.trigger_id, notice.error_code) == (trigger_id, "tool_call_invalid")
        detail = notice.error_message
        assert detail is not None
        assert "timeout" in detail
        assert "unexpected property" in detail.lower()
        assert notice.delivery_mode == "auto_wake"
        assert secret not in detail
        assert await h.service._drain_due_health_notices_once() == 1
        content = h.send_log[-1]["content"]
        assert content["msgtype"] == "m.text"
        assert "error_code=tool_call_invalid" in content["body"]
        assert "runtime=monty" in content["body"]
        assert "`triggers.script_check_runtime: worker` selects CPython for replaced code" in content["body"]
        assert secret not in content["body"]


@pytest.mark.parametrize(
    ("runtime", "worker_routed"),
    [
        pytest.param("worker", False, marks=_LINUX_ONLY, id="worker-check-direct-tool"),
        pytest.param("worker", True, marks=_LINUX_ONLY, id="worker-check-worker-routed-tool"),
        pytest.param("monty", False, id="monty-check-direct-tool"),
        pytest.param("monty", True, id="monty-check-worker-routed-tool"),
    ],
)
@pytest.mark.parametrize(
    ("body", "expected_error", "expected_delivery"),
    [
        ("return tool('feed.limit_items', limit=1, limt='sample-input')", "tool_call_invalid", "auto_wake"),
        ("return tool('feed.limit_items', limit=[])", "tool_call_invalid", "auto_wake"),
        ("return tool('feed.confirm_op', unexpected='sample-input')", "tool_call_invalid", "auto_wake"),
        ("state['items'] = json.loads(tool('feed.limit_items', limit=1))", None, None),
        ("return tool('feed.limit_items', limit=-1)", "script_error", "passive"),
        ("return tool('feed.confirm_op')", "approval_required", "auto_wake"),
        ("return tool('unavailable.read')", "tool_denied", "auto_wake"),
        (
            "try:\n        tool('feed.limit_items', limt=1)\n    except RuntimeError:\n        return tool('feed.flaky_op')",
            "script_error",
            "passive",
        ),
        (
            "state.set('dirty', True)\n    try:\n        tool('feed.confirm_op')\n    except RuntimeError:\n"
            "        return tool('feed.flaky_op')",
            "script_error",
            "passive",
        ),
        (
            "state.set('dirty', True)\n    try:\n        tool('unavailable.read')\n    except RuntimeError:\n"
            "        return tool('feed.flaky_op')",
            "script_error",
            "passive",
        ),
    ],
    ids=[
        "unknown-keyword",
        "invalid-type",
        "before-approval",
        "valid",
        "body-validation-error",
        "approval-denial",
        "tool-denial",
        "network-error",
        "network-error-after-approval-denial",
        "network-error-after-tool-denial",
    ],
)
@pytest.mark.asyncio
async def test_script_check_classifies_only_the_escaping_tool_rejection(
    tmp_path: Path,
    runtime: ScriptCheckRuntime,
    body: str,
    expected_error: str | None,
    expected_delivery: str | None,
    worker_routed: bool,
) -> None:
    """Use the escaping tool failure to decide whether to wake, not a previously caught rejection or denial."""
    proxy_calls: list[str] = []
    with registered_toolkit(
        "feed",
        lambda: _FeedToolkit(["a", "b"], proxy_calls=proxy_calls if worker_routed else None),
    ):
        async with _live_harness(tmp_path, tools=["triggers", "script", "feed"], runtime=runtime) as h:
            rule = _create_live_rule(h, "sc_tool_call", f"def check():\n    {body}\n", runtime=runtime)
            with patch.object(
                h.script_store,
                "publish_call_result",
                wraps=h.script_store.publish_call_result,
            ) as publish:
                assert await h.service._poll_script_checks_once() == 0
            first = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
            assert first.last_error_code == expected_error, first.last_error_message
            assert bool(proxy_calls) == (worker_routed and expected_error in {None, "script_error"})
            assert h.resolver.approval_requests == 0
            if expected_error == "tool_call_invalid":
                publish.assert_called_once()
                assert publish.call_args.kwargs["state"] is ScriptCallState.FAILED
                error = publish.call_args.kwargs["error"]
                assert (error["kind"], error["retryable"]) == ("invalid_tool_arguments", False)
                assert "sample-input" not in error["message"]
            if expected_error is None:
                assert first.state == {"items": ["a"]}
                assert h.trig_store.list_due_health_notices() == []
                return
            h.trig_store.upsert_script_check_checkpoint(rule.trigger_id, first.model_copy(update={"next_poll_at": 0.0}))
            assert await h.service._poll_script_checks_once() == 0
            (notice,) = h.trig_store.list_due_health_notices()
            assert (notice.error_code, notice.delivery_mode) == (expected_error, expected_delivery)
            if "flaky_op" in body:
                assert "HTTP 500 upstream error" in notice.error_message
                assert await h.service._drain_due_health_notices_once() == 1
                assert h.send_log[-1]["content"]["msgtype"] == "m.notice"
            if "limt='sample-input'" in body:
                assert 'Unexpected property "limt"' in notice.error_message
            assert "sample-input" not in notice.error_message
            cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
            assert cp.auto_wake_count == int(expected_delivery == "auto_wake")
            assert cp.state == {}
            assert h.trig_store.list_firings(trigger_id=rule.trigger_id) == []


@pytest.mark.parametrize("runtime", [pytest.param("worker", marks=_LINUX_ONLY), "monty"])
@pytest.mark.parametrize(
    ("kwargs", "expected_error", "expected_calls"),
    [
        pytest.param("qurey=42", "tool_call_invalid", [], id="missing-required"),
        pytest.param("query=42", "tool_call_invalid", [], id="wrong-type"),
        pytest.param("query='example'", None, [{"query": "example"}], id="valid"),
    ],
)
@pytest.mark.asyncio
async def test_script_check_validates_passthrough_schema_before_dispatch(
    tmp_path: Path,
    runtime: ScriptCheckRuntime,
    kwargs: str,
    expected_error: str | None,
    expected_calls: list[dict[str, object]],
) -> None:
    """A discovered tool's open forwarding signature must not bypass its declared input contract."""
    calls: list[dict[str, object]] = []

    @passthrough_tool(
        name="search",
        description="Search a remote catalog.",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    )
    def forward(**kwargs: object) -> None:
        calls.append(kwargs)

    with registered_toolkit("catalog", lambda: Toolkit(name="catalog", tools=[forward])):
        async with _live_harness(tmp_path, tools=["triggers", "script", "catalog"], runtime=runtime) as h:
            source = f'def check():\n    tool("catalog.search", {kwargs})\n'
            rule = _create_live_rule(h, "sc_passthrough", source, runtime=runtime)
            assert await h.service._poll_script_checks_once() == 0
            checkpoint = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
            assert checkpoint.last_error_code == expected_error, checkpoint.last_error_message
            assert calls == expected_calls


@pytest.mark.parametrize("runtime", [pytest.param("worker", marks=_LINUX_ONLY), "monty"])
@pytest.mark.asyncio
async def test_script_check_ignores_undeclared_framework_argument(tmp_path: Path, runtime: ScriptCheckRuntime) -> None:
    """A native tool with a closed signature ignores undeclared framework arguments."""
    source = """\
def check():
    state["items"] = json.loads(tool("feed.limit_items", limit=1, run_context="ignored"))
"""
    with registered_toolkit("feed", lambda: _FeedToolkit(["first", "second"])):
        async with _live_harness(tmp_path, tools=["triggers", "script", "feed"], runtime=runtime) as h:
            rule = _create_live_rule(h, "sc_reserved_argument", source, runtime=runtime)
            assert await h.service._poll_script_checks_once() == 0
            checkpoint = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
            assert checkpoint.last_error_code is None, checkpoint.last_error_message
            assert checkpoint.state == {"items": ["first"]}


@pytest.mark.parametrize("runtime", [pytest.param("worker", marks=_LINUX_ONLY), "monty"])
@pytest.mark.asyncio
async def test_script_check_accepts_hidden_output_path(tmp_path: Path, runtime: ScriptCheckRuntime) -> None:
    """Read with native integer coercion and a hidden output path, without advertising the path."""
    source = """\
def check():
    tool("filesystem.read_file", path="input.txt", offset="2", mindroom_output_path="saved.txt")
"""
    async with _live_harness(tmp_path, tools=["triggers", "script", "filesystem"], runtime=runtime) as h:
        grant = ScriptToolGrant("filesystem", "read_file")
        resolved = resolve_current_script_tool(h.ctx, grant, run_kind="script_check")
        assert resolved is not None
        assert resolved.function.output_file_policy is not None
        assert "mindroom_output_path" not in resolved.function.parameters["properties"]

        workspace = h.ctx.agent_workspace_root(create=True)
        (workspace / "input.txt").write_text("skip this line\nsecond line\nsample watch output\n", encoding="utf-8")
        rule = _create_live_rule(h, "sc_hidden_output_path", source, runtime=runtime)
        assert await h.service._poll_script_checks_once() == 0
        checkpoint = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert checkpoint.last_error_code is None, checkpoint.last_error_message
        saved = (workspace / "saved.txt").read_text(encoding="utf-8")
        assert "sample watch output" in saved
        assert "skip this line" not in saved


@pytest.mark.asyncio
async def test_monty_catches_clean_tool_argument_error_and_classifies_local_validation_error(tmp_path: Path) -> None:
    """A rejected tool call is catchable as a plain RuntimeError, even for a local compat-keyword rejection."""
    source = """\
def check():
    try:
        tool("feed.limit_items", limit=1, legacy_limit="sample-input")
    except RuntimeError as exc:
        if not state.get("message"):
            state["message"] = str(exc)
            return None
        raise exc
"""
    with registered_toolkit("feed", lambda: _FeedToolkit(["a"])):
        async with _live_harness(tmp_path, tools=["triggers", "script", "feed"], runtime="monty") as h:
            rule = _create_live_rule(h, "sc_caught", source, runtime="monty")
            assert await h.service._poll_script_checks_once() == 0
            caught = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
            assert caught.last_error_code is None, caught.last_error_message
            message = 'limit_items: Invalid tool arguments: Unexpected property "legacy_limit" at $'
            assert caught.state == {"message": message}

            h.trig_store.upsert_script_check_checkpoint(
                rule.trigger_id,
                caught.model_copy(update={"next_poll_at": 0.0}),
            )
            with patch("mindroom.script_runs.broker.run_tool_call", wraps=run_tool_call) as invoke:
                assert await h.service._poll_script_checks_once() == 0
            invoke.assert_awaited_once()
            escaped = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
            assert (escaped.last_error_code, escaped.last_error_message) == ("tool_call_invalid", message)


@_LINUX_ONLY
@pytest.mark.parametrize("service", [False, None])
@pytest.mark.asyncio
async def test_script_check_shell_accepts_disabled_service(tmp_path: Path, service: bool | None) -> None:
    """An explicit false or null service flag still runs an ordinary foreground shell call."""
    source = f"""\
def check():
    output = tool("shell.run_shell_command", args="echo check-output", service={service!r})
    state["shell_ran"] = "check-output" in output
"""
    async with _live_harness(
        tmp_path,
        tools=["triggers", "script", "shell"],
        policy={"script_check_allowed_tools": ["shell"]},
    ) as h:
        rule = _create_live_rule(h, "sc_shell_service", source)
        assert await h.service._poll_script_checks_once() == 0
        checkpoint = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert checkpoint.last_error_code is None, checkpoint.last_error_message
        assert checkpoint.state == {"shell_ran": True}


@_LINUX_ONLY
@pytest.mark.asyncio
async def test_live_script_check_receives_structured_shell_result(tmp_path: Path) -> None:
    """A scheduled check can use shell() output and a nonzero exit code from an allowed command."""
    source = """\
from mindroom.workflow import shell

def check():
    result = shell("echo check-output; exit 3")
    assert "check-output" in result.output, result
    state.set("exit_code", result.exit_code)
"""
    async with _live_harness(
        tmp_path,
        tools=["triggers", "script", "shell"],
        policy={"script_check_allowed_tools": ["shell"]},
    ) as h:
        _create_live_rule(h, "sc_shell", source)

        assert await h.service._poll_script_checks_once() == 0
        checkpoint = h.trig_store.get_script_check_checkpoint("sc_shell")
        assert checkpoint is not None
        assert (checkpoint.last_error_code, checkpoint.state) == (None, {"exit_code": 3})


@pytest.mark.parametrize("denial", ["approval_required", "tool_denied"])
@pytest.mark.parametrize(
    ("submitted", "timed_out", "cancellation_reason", "infra_error"),
    [
        pytest.param(False, True, None, "timeout", id="watchdog-timeout"),
        pytest.param(True, False, MAX_RUNTIME_EXCEEDED, "timeout", id="worker-timeout"),
        pytest.param(False, False, None, "process_exited_without_result", id="missing-result"),
        pytest.param(True, False, None, None, id="completed"),
    ],
)
def test_sticky_denial_cannot_wake_on_terminal_infrastructure_failure(
    denial: str,
    *,
    submitted: bool,
    timed_out: bool,
    cancellation_reason: str | None,
    infra_error: str | None,
) -> None:
    """Timeouts and missing results stay passive; a completed check with a denial still fails closed."""
    final = ScriptRunRecord(
        run_id="script-tick",
        agent_name="coder",
        owner_user_id=_OWNER,
        room_id=_ROOM,
        source_digest=_DIGEST,
        grants=(),
        token_hash=mint_script_capability()[1],
        state=ScriptRunState.EXITED,
        exit_code=0,
        cancellation_reason=cancellation_reason,
    )
    slot = ScriptCheckTickSlot(
        source=_SRC,
        source_digest=_DIGEST,
        initial_state={},
        approval_denied=denial == "approval_required",
        tool_denied=denial == "tool_denied",
        denial_error="Blocked tool call.",
        submitted=submitted,
        result={"title": "Unexpected match"} if submitted else None,
        state={"changed": True} if submitted else None,
        state_changed=submitted,
    )
    outcome = sc_mod._evaluate_outcome(final.run_id, slot, None if timed_out else final, timed_out=timed_out)
    assert (outcome.status, outcome.error_code) == ("error", infra_error or denial)
    assert outcome.result is None
    assert outcome.state is None
    assert outcome.error_code is not None
    assert is_deterministic_script_check_failure(outcome.error_code, outcome.error_message) == (infra_error is None)


@pytest.mark.parametrize("distinct_error", [None, SUPERVISOR_UNAVAILABLE], ids=["mirrored-output", "supervisor-error"])
@pytest.mark.parametrize(
    ("submitted", "code", "output"),
    [
        (False, "process_exited_without_result", "Earlier output\nAuthorization: Bearer\nfixtureValue0123\n\n"),
        (True, "nonzero_exit", "Earlier output\n-----BEGIN PRIVATE KEY-----\nfixtureKeyBody0123\n"),
    ],
    ids=["no-result-bearer", "nonzero-pem"],
)
def test_worker_exit_prefers_distinct_error_or_redacted_output_tail(
    submitted: bool,
    code: str,
    output: str,
    distinct_error: str | None,
) -> None:
    """Keep supervisor diagnostics but treat an error identical to output as output."""
    final = ScriptRunRecord(
        run_id="script-tick",
        agent_name="coder",
        owner_user_id=_OWNER,
        room_id=_ROOM,
        source_digest=_DIGEST,
        grants=(),
        token_hash=mint_script_capability()[1],
        state=ScriptRunState.EXITED,
        exit_code=1,
        error=distinct_error or output,
        output=output,
    )
    slot = ScriptCheckTickSlot(source=_SRC, source_digest=_DIGEST, initial_state={}, submitted=submitted)
    outcome = sc_mod._evaluate_outcome(final.run_id, slot, final, timed_out=False)
    assert (outcome.error_code, outcome.error_message) == (code, distinct_error or REDACTED)


@pytest.mark.parametrize(
    ("sections", "expected"),
    [
        ("Output:\nProgress\nStderr:\nEarlier error\nLast error", "Last error"),
        ("Stderr:\n\nOutput:\nLast progress", "Last progress"),
        ("Stderr:\nLast error\nOutput:\nStderr:\nNested output", "Last error"),
        ("Output:\n\nStderr:\n", None),
    ],
)
def test_output_excerpt_handles_supervisor_sections(sections: str, expected: str | None) -> None:
    """Either section order works, and an empty envelope falls back to its status, not a heading."""
    status = "Status: FINISHED (exit code 0, ran for 0.1s)"
    assert sanitize_script_check_output_excerpt(f"{status}\n{sections}") == (expected or status)


def test_failed_tick_shows_safe_transport_diagnostic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker bootstrap cannot report a result if check-input is unreachable; preserve its stderr diagnosis."""
    script, token = tmp_path / "bootstrap.py", tmp_path / "capability"
    script.write_text(SCRIPT_CHECK_BOOTSTRAP_SOURCE, encoding="utf-8")
    capability, digest = mint_script_capability()
    token.write_text(capability, encoding="utf-8")
    url = "http://127.0.0.1:8765/private-gateway"
    monkeypatch.setenv(GATEWAY_URL_ENV, url)
    monkeypatch.setenv(RUN_ID_ENV, "script-tick")
    monkeypatch.setenv(TOKEN_PATH_ENV, str(token))

    def timeout(_self: ScriptGatewayTransport, request: Request, **_options: float) -> None:
        raise URLError(TimeoutError(request.full_url))

    monkeypatch.setattr(ScriptGatewayTransport, "_open", timeout)
    with pytest.raises(GatewayTransportError) as caught:
        runpy.run_path(str(script), run_name="__main__")
    stderr = "".join(traceback.format_exception(caught.value))

    final = ScriptRunRecord(
        run_id="script-tick",
        agent_name="coder",
        owner_user_id=_OWNER,
        room_id=_ROOM,
        source_digest=_DIGEST,
        grants=(),
        token_hash=digest,
        state=ScriptRunState.FAILED,
        exit_code=1,
        output=f"Status: FINISHED\nStderr:\n{stderr}\nOutput:\n",
    )
    slot = ScriptCheckTickSlot(source=_SRC, source_digest=_DIGEST, initial_state={})
    outcome = sc_mod._evaluate_outcome(final.run_id, slot, final, timed_out=False)
    assert outcome.error_code == "process_exited_without_result"
    assert outcome.error_message is not None
    assert outcome.error_message.endswith("URLError / TimeoutError (timed out)")
    assert all(canary not in stderr for canary in (url, capability, str(token)))


@_LINUX_ONLY
@pytest.mark.parametrize("stdout_chars", [0, 600], ids=["no-stdout", "long-stdout"])
@pytest.mark.asyncio
async def test_live_worker_exit_reports_redacted_stderr(tmp_path: Path, stdout_chars: int) -> None:
    """A failed subprocess reports its stderr diagnosis, even when progress follows it in the envelope."""
    source = f"""\
import sys

def check():
    print("Authorization: Bearer", file=sys.stderr)
    print("fixtureValue0123 Invalid feed signature", file=sys.stderr)
    if {stdout_chars}:
        print("x" * {stdout_chars})
    raise SystemExit(1)
"""
    async with _live_harness(tmp_path, tools=["triggers", "script"]) as h:
        rule = _create_live_rule(h, "sc_stderr", source)
        assert await h.service._poll_script_checks_once() == 0
        cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert cp is not None
        assert cp.last_error_code == "process_exited_without_result"
        assert cp.last_error_message == f"{REDACTED} Invalid feed signature"


@_LINUX_ONLY
@pytest.mark.asyncio
async def test_live_subprocess_ticks_state_ergonomics_triage_dispatch_and_guards(tmp_path: Path) -> None:
    """Real subprocess runs check(): state ergonomics + tool() + triage + reopen_on_fire + module-load/agent/approval guards."""
    with registered_toolkit("feed", lambda: _FeedToolkit(["a", "b"])):
        async with _live_harness(tmp_path, tools=["triggers", "script", "feed"]) as h:
            src = (
                "def check():\n"
                "    items = tool('feed.fetch_items')\n"
                "    if 'seen' not in state:\n"
                "        state.set('seen', 1)\n"
                "        state.set('tmp', 'x')\n"
                "        assert state.pop('tmp') == 'x'\n"
                "        return None\n"
                "    state.set('seen', state.get('seen') + 1)\n"
                "    return {'title': 'New items', 'data': {'raw': items, 'seen': state['seen']}}\n"
            )
            _create_live_rule(
                h,
                "sc_live",
                src,
                triage=TriageSpec(instructions="Approve"),
                reopen_on_fire=True,
            )
            with (
                patch(
                    "mindroom.reactive_triggers.service.evaluate_triage",
                    AsyncMock(return_value=TriageOutcome(act=True, reason="ok", failure=None)),
                ) as triage_m,
                patch(
                    "mindroom.reactive_triggers.dispatch.reopen_thread_if_resolved",
                    AsyncMock(return_value=True),
                ) as reopen_m,
            ):
                assert await h.service._poll_script_checks_once() == 0
                assert triage_m.await_count == 0
                cp1 = h.trig_store.get_script_check_checkpoint("sc_live")
                assert cp1 is not None
                assert cp1.state == {"seen": 1}

                h.trig_store.upsert_script_check_checkpoint("sc_live", cp1.model_copy(update={"next_poll_at": 0.0}))
                assert await h.service._poll_script_checks_once() == 1
                await h.service._drain_due_firings_once()
                assert (triage_m.await_count, reopen_m.await_count, len(h.send_log)) == (1, 1, 1)
                assert h.trig_store.get_script_check_checkpoint("sc_live").state == {"seen": 2}

            h.trig_store.delete_trigger("sc_live")
            for tid, gsrc, expected_err, message in (
                ("g_agent", "def check():\n    agent('coder', 'hi')\n", "script_error", "agent() is not allowed"),
                ("g_mod_tool", "tool(*())\ndef check(): pass\n", "script_error", "not allowed during module load"),
                (
                    "g_mod_state",
                    "state.set('x', 1)\ndef check(): pass\n",
                    "script_error",
                    "state mutations are not allowed",
                ),
                (
                    "g_no_result",
                    "def check():\n"
                    f"    print('x' * {_MAX_SCRIPT_CHECK_ERROR_MESSAGE_CHARS + 100})\n"
                    "    print('Authorization: Bearer')\n"
                    "    print('fixtureValue0123 Invalid feed signature\\n')\n"
                    "    raise SystemExit(1)\n",
                    "process_exited_without_result",
                    f"{REDACTED} Invalid feed signature",
                ),
                (
                    "g_confirm",
                    "def check():\n    state.set('dirty', 1)\n    tool('feed', 'confirm_op')\n    return {'x': 1}\n",
                    "approval_required",
                    "requires confirmation",
                ),
            ):
                _create_live_rule(h, tid, gsrc)
                assert await h.service._poll_script_checks_once() == 0
                cp = h.trig_store.get_script_check_checkpoint(tid)
                assert cp is not None
                assert (cp.last_error_code, cp.state) == (expected_err, {})
                if tid == "g_no_result":
                    assert cp.last_error_message == message
                else:
                    assert message in (cp.last_error_message or "")
                h.trig_store.delete_trigger(tid)
            assert h.resolver.approval_requests == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("errcode", "status", "error_code"),
    [
        ("M_FORBIDDEN", "deferred", "source_room_state_unreadable"),
        ("M_NOT_FOUND", "unauthorized", "source_room_not_joined"),
    ],
)
async def test_tick_distinguishes_unreadable_from_missing_membership(
    tmp_path: Path,
    errcode: str,
    status: str,
    error_code: str,
) -> None:
    """The tick defers when a targeted read fails, but rejects an absent owner."""
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime="monty") as h:
        rule = _create_live_rule(h, "sc_state", "def check():\n    return None\n", runtime="monty")
        client = h.bot.client
        client.room_get_state_event.side_effect = None
        client.room_get_state_event.return_value = nio.RoomGetStateEventError("Unavailable", errcode, room_id=_ROOM)
        checkpoint = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        outcome = await h.runner(rule, checkpoint, h.ctx.config, time.time())

        assert (outcome.status, outcome.error_code) == (status, error_code)
        client.room_get_state_event.assert_awaited_once_with(_ROOM, "m.room.member", _OWNER)
        client.room_get_state.assert_not_awaited()
        assert h.script_store.list_runs() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retention", "expected"),
    [
        ("configured", "ok"),
        ("invited", "ok"),
        ("dm", "ok"),
        ("observed_dm", "ok"),
        ("removed", "deferred"),
        ("reload", "deferred"),
        ("unknown_dm", "deferred"),
        ("truncated_dm", "deferred"),
    ],
)
async def test_tick_requires_positive_source_room_retention(tmp_path: Path, retention: str, expected: str) -> None:
    """A first-synced source must not run just because room cleanup has not removed its stale join yet."""
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime="monty") as h:
        config = h.ctx.config
        configured = config.agents["coder"].model_copy(update={"accept_invites": True})
        unconfigured = configured.model_copy(update={"rooms": []})
        config.agents["coder"] = configured if retention in {"configured", "reload"} else unconfigured
        user_id = f"@{retention}:example.org"
        orchestrator = ready_runtime(config, h.ctx.runtime_paths)
        bot = make_test_agent_bot(
            AgentMatrixUser(agent_name="coder", user_id=user_id, display_name="Coder", password=None),
            orchestrator=orchestrator,
            rooms=list(config.agents["coder"].rooms),
        )
        bot.client = client = h.bot.client
        client.user_id = user_id  # Keep the DM cache independent across cases.
        room = nio.MatrixRoom(_ROOM, user_id)
        client.rooms = {_ROOM: room}
        bot.running = bot._first_sync_done = True
        if retention == "reload":
            config = config.model_copy(update={"agents": {"coder": unconfigured}})
            orchestrator.config = config  # Published, but room setup has not updated bot.rooms.
        if retention == "invited":
            remember_invited_room(invited_rooms_path(h.ctx.runtime_paths, "coder"), _ROOM)
        if retention == "dm":
            client.room_get_state.return_value = nio.RoomGetStateResponse(
                [{"type": "m.room.member", "content": {"is_direct": True}}],
                _ROOM,
            )
        if retention == "observed_dm":
            room.add_member(user_id, "Coder", None)
            room.add_member(_OWNER, "Alice", None)
            client.list_direct_rooms.side_effect = asyncio.Event().wait
            config.triggers.script_check_timeout_seconds = 5
        if retention == "unknown_dm":
            client.room_get_state.return_value = nio.RoomGetStateError("Unavailable", "M_FORBIDDEN", room_id=_ROOM)
        if retention == "truncated_dm":
            client.list_direct_rooms.side_effect = aiohttp.ClientPayloadError("Truncated m.direct response")

        rule = _create_live_rule(h, "sc_retained_room", _SRC, runtime="monty")
        cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        with patch.object(h.runner, "bots", return_value={"coder": bot}):
            outcome = await h.runner(rule, cp, config, time.time())
        assert outcome.status == expected
        if retention == "observed_dm":
            client.list_direct_rooms.assert_not_awaited()
            client.room_get_state_event.assert_awaited_once_with(_ROOM, "m.room.member", _OWNER)
        if expected == "deferred":
            error_code = (
                "source_room_state_unreadable" if retention == "truncated_dm" else "source_room_retention_unconfirmed"
            )
            assert outcome.error_code == error_code
            assert h.script_store.list_runs() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("membership", ["joined", "invited", "unavailable", "restored_joined", "restored_departed"])
async def test_sliding_source_requires_current_observation(tmp_path: Path, membership: str) -> None:
    """Restored and off-list sources must wait for own-join observation even after an unrelated first sync."""
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime="monty") as h:
        config = h.ctx.config
        config.matrix_sync.mode = "sliding"
        config.agents["coder"] = config.agents["coder"].model_copy(update={"rooms": [], "accept_invites": True})
        client = h.bot.client
        room = nio.MatrixRoom(_ROOM, client.user_id)
        client.rooms = {_ROOM: room} if membership.startswith("restored_") else {}
        joined = membership in {"joined", "restored_joined"}
        client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[_ROOM] if joined else [])
        if membership == "unavailable":
            client.joined_rooms.side_effect = TimeoutError
        bot = make_test_agent_bot(
            AgentMatrixUser(agent_name="coder", user_id=client.user_id, display_name="Coder", password=None),
            config=config,
        )
        bot.client = client
        bot.running = bot._first_sync_done = True
        session = create_autospec(DurableSync, instance=True)
        session.client = client
        session.wait_for_room_ready.return_value = True  # Even a restored room is ready according to nio.
        session._sliding = SimpleNamespace(accepted_generation=1)
        bot._ingestion_session = session
        remember_invited_room(invited_rooms_path(h.ctx.runtime_paths, "coder"), _ROOM)

        rule = _create_live_rule(h, "sc_sliding", _SRC, runtime="monty")
        cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        with patch.object(h.runner, "bots", return_value={"coder": bot}):
            outcome = await h.runner(rule, cp, config, time.time())
            assert (outcome.status, outcome.error_code) == ("deferred", "source_room_state_unreadable")
            assert h.script_store.list_runs() == []
            client.room_get_state_event.assert_not_awaited()
            if joined:
                session.update_sliding_subscriptions.assert_awaited_once()
                assert set(session.update_sliding_subscriptions.await_args.args[0]) == {_ROOM}
                client.rooms[_ROOM] = room
                own_join = InboundEvent(
                    event_id="$current_join:example.org",
                    room_id=_ROOM,
                    thread_id=None,
                    kind=EventKind.ROOM_LIFECYCLE,
                    event_class=EventClass.CONTEXT_ONLY,
                    sender=client.user_id,
                    origin_server_ts=1,
                    source={"state_key": client.user_id, "content": {"membership": "join"}},
                )
                await bot._after_ingestion_admission(
                    IngestionRecordAdmission(IngestionRecordDisposition.ROOM_LIFECYCLE, event=own_join),
                    AdmissionFacts(receipt_new=True, semantic_event_new=False),
                    None,
                )
                assert (await h.runner(rule, cp, config, time.time())).status == "ok"
                client.room_get_state_event.assert_awaited_once_with(_ROOM, "m.room.member", _OWNER)
                client.joined_rooms.assert_awaited_once()
            else:
                session.update_sliding_subscriptions.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["unsynced", "replaced", "quiescing"])
async def test_tick_defers_until_the_live_source_can_accept_work(tmp_path: Path, change: str) -> None:
    """The source must be ready both before and after the owner membership lookup."""
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime="monty") as h:
        rule = _create_live_rule(h, "sc_readiness", _SRC, runtime="monty")
        cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        live_bots = {"coder": h.bot}
        read = h.bot.client.room_get_state_event

        async def membership(room_id: str, event_type: str, user_id: str) -> nio.RoomGetStateEventResponse:
            if change == "replaced":
                live_bots["coder"] = _FakeBot(h.ctx, send_log=[])
            else:
                h.bot.accepting_work = False
            return nio.RoomGetStateEventResponse({"membership": "join"}, event_type, user_id, room_id)

        h.bot.first_sync_complete = change != "unsynced"
        read.side_effect = membership
        with patch.object(h.runner, "bots", return_value=live_bots):
            outcome = await h.runner(rule, cp, h.ctx.config, time.time())
        assert (outcome.status, outcome.error_code) == ("deferred", "runtime_unavailable")
        assert read.await_count == (0 if change == "unsynced" else 1)
        assert h.script_store.list_runs() == []


@pytest.mark.asyncio
async def test_script_check_defers_when_reload_revokes_access_during_membership_read(tmp_path: Path) -> None:
    """A same-bot reload cannot leave an already-authorized tick free to launch after the fence reopens."""
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime="monty") as h:
        rule = _create_live_rule(h, "sc_reload_access", "def check():\n    return {'changed': True}\n", runtime="monty")
        lifecycle = _live_script_lifecycle(h)
        poller = ScriptCheckPoller(
            store=h.trig_store,
            config_provider=lambda: h.bot.config,
            runtime_paths=h.ctx.runtime_paths,
            tick_runner=h.runner,
        )
        lookup_started, release_lookup = asyncio.Event(), asyncio.Event()

        async def membership(room_id: str, event_type: str, user_id: str) -> nio.RoomGetStateEventResponse:
            lookup_started.set()
            await release_lookup.wait()
            return nio.RoomGetStateEventResponse({"membership": "join"}, event_type, user_id, room_id)

        h.bot.client.room_get_state_event.side_effect = membership
        async with asyncio.TaskGroup() as tasks:
            tick = tasks.create_task(poller.poll_due_once(now=1000.0))
            await asyncio.wait_for(lookup_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            new_config = _script_ctx(tmp_path, tools=["triggers"]).config
            try:
                await lifecycle._apply_update(
                    new_config,
                    removed_entities=frozenset(),
                    authorization_changed=False,
                    plugins_changed=False,
                )
                h.bot.config = new_config
            finally:
                await lifecycle.finish_reload()
            release_lookup.set()

        assert h.script_store.list_runs() == []
        assert tick.result() == 0
        cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert cp is not None
        assert cp.last_run_at is None
        assert cp.last_error_code == "runtime_unavailable"
        assert h.trig_store.list_firings(trigger_id=rule.trigger_id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("fence", ["startup", "reload"])
async def test_monty_tick_defers_without_creating_a_run_under_launch_fence(tmp_path: Path, fence: str) -> None:
    """Durable in-process runs cannot slip past the script runtime's startup or reload snapshot."""
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime="monty") as h:
        rule = _create_live_rule(h, "sc_fenced", _SRC, runtime="monty")
        cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        manager = h.manager
        if fence == "startup":
            await manager.begin_startup_reconciliation()
            release = manager.end_startup_reconciliation
        else:
            lifecycle = _live_script_lifecycle(h)
            await lifecycle._apply_update(
                h.ctx.config,
                removed_entities=frozenset(),
                authorization_changed=True,
                plugins_changed=False,
            )
            release = lifecycle.finish_reload
        try:
            outcome = await h.runner(rule, cp, h.ctx.config, time.time())
            assert (outcome.status, outcome.error_code) == ("deferred", "runtime_unavailable")
            assert h.script_store.list_runs() == []
        finally:
            await release()
        assert (await h.runner(rule, cp, h.ctx.config, time.time())).status == "ok"


@pytest.mark.parametrize("runtime", ["monty", pytest.param("worker", marks=_LINUX_ONLY)])
@pytest.mark.asyncio
async def test_check_preimports_json_and_keeps_serialization_private(
    tmp_path: Path,
    runtime: ScriptCheckRuntime,
) -> None:
    """The guest can use and rebind json without touching the runtime's serializer."""
    source = """\
initial = json.loads('{"count": 1}')

def check():
    global json
    state["value"] = json.dumps(initial)
    json = None
    return {"count": initial["count"]}
"""
    if runtime == "worker":
        # The worker exposes exactly the authoring contract, not its private serializer alias.
        source = f"assert sorted(globals()) == {sorted(_SCRIPT_CHECK_RUNTIME_GLOBALS | {'__builtins__'})!r}\n" + source
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime=runtime) as h:
        rule = _create_live_rule(h, "sc_json", source, runtime=runtime)
        assert await h.service._poll_script_checks_once() == 1
        cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert cp is not None
        assert cp.last_error_code is None
        assert json.loads(cp.state["value"]) == {"count": 1}
        (firing,) = h.trig_store.list_firings(trigger_id=rule.trigger_id)
        assert firing.event.data == {"count": 1}


@pytest.mark.parametrize("runtime", ["monty", pytest.param("worker", marks=_LINUX_ONLY)])
@pytest.mark.asyncio
async def test_dict_like_state_persists_in_place_mutations(tmp_path: Path, runtime: ScriptCheckRuntime) -> None:
    """Live values survive other writes inside check(), but module load only sees copies."""
    source = """\
state.get("seen", []).append("module-load")

def check():
    if "seen" in state:
        assert state["seen"] == ["a"]
        state["seen"].append("b")
        return None

    state["count"] = 0
    state["count"] += 1
    state.update({"a": 1}, b=2)
    state.update([("p", 3)])
    state.setdefault("seen", []).append("a")
    state.set("nested", {"x": 1})
    nested = state["nested"]
    state["other"] = 1
    nested["x"] = 2
    state.set("temporary", True)
    state.delete("temporary")

    expected = {"count": 1, "a": 1, "b": 2, "p": 3, "seen": ["a"], "nested": {"x": 2}, "other": 1}
    state.copy()["seen"].append("copy")
    assert state == expected
    assert state.values() == list(expected.values())
    assert state.items() == list(expected.items())
    assert state.keys() == list(expected)
    assert repr(state) == repr(expected)
"""
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime=runtime) as h:
        rule = _create_live_rule(h, "sc_dict", source, runtime=runtime)
        assert await h.service._poll_script_checks_once() == 0
        first = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert first.last_error_code is None, first.last_error_message
        assert first.state == {"count": 1, "a": 1, "b": 2, "p": 3, "seen": ["a"], "nested": {"x": 2}, "other": 1}
        h.trig_store.upsert_script_check_checkpoint(rule.trigger_id, first.model_copy(update={"next_poll_at": 0.0}))
        assert await h.service._poll_script_checks_once() == 0
        second = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert second.last_error_code is None, second.last_error_message
        assert second.state == {**first.state, "seen": ["a", "b"]}


@pytest.mark.parametrize("runtime", ["monty", pytest.param("worker", marks=_LINUX_ONLY)])
@pytest.mark.asyncio
async def test_state_preserves_assigned_and_popped_references(tmp_path: Path, runtime: ScriptCheckRuntime) -> None:
    """Assigning or removing a value must not break references to that value."""
    source = """\
def check():
    seen = []
    state["seen"] = seen
    seen.append("item")
    assert state["seen"] == ["item"]
    seen = state["seen"]
    state["seen"] += ["b"]
    seen.append("c")

    u = []
    state.update({"u": u})
    u.append(1)

    removed = []
    state.set("temporary", removed)
    state.pop("temporary").append(2)
    assert removed == [2]
    state["tuple"] = ("x",)
    assert state["tuple"] == ("x",)
"""
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime=runtime) as h:
        rule = _create_live_rule(h, "sc_alias", source, runtime=runtime)
        assert await h.service._poll_script_checks_once() == 0
        checkpoint = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert checkpoint.last_error_code is None, checkpoint.last_error_message
        assert checkpoint.state == {"seen": ["item", "b", "c"], "u": [1], "tuple": ["x"]}


@pytest.mark.parametrize("runtime", ["monty", pytest.param("worker", marks=_LINUX_ONLY)])
@pytest.mark.asyncio
async def test_state_persists_nested_key_reordering(tmp_path: Path, runtime: ScriptCheckRuntime) -> None:
    """Reordering a dict without changing its entries still updates the checkpoint."""
    source = """\
def check():
    if "recent" not in state:
        state["recent"] = {"a": 1, "b": 2}
        return None
    state["recent"]["a"] = state["recent"].pop("a")
"""
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime=runtime) as h:
        rule = _create_live_rule(h, "sc_order", source, runtime=runtime)
        assert await h.service._poll_script_checks_once() == 0
        first = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert first.last_error_code is None, first.last_error_message
        assert list(first.state["recent"]) == ["a", "b"]
        h.trig_store.upsert_script_check_checkpoint(rule.trigger_id, first.model_copy(update={"next_poll_at": 0.0}))
        assert await h.service._poll_script_checks_once() == 0
        second = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert second.last_error_code is None, second.last_error_message
        assert second.state == first.state
        assert list(second.state["recent"]) == ["b", "a"]


@pytest.mark.parametrize("runtime", ["monty", pytest.param("worker", marks=_LINUX_ONLY)])
@pytest.mark.asyncio
async def test_state_dict_conversion_fails_loudly_if_unsupported(tmp_path: Path, runtime: ScriptCheckRuntime) -> None:
    """Monty must reject dict(state), not interpret a two-character key as a key/value pair."""
    source = """\
def check():
    state["id"] = 123
    assert state.copy() == {"id": 123}
    assert dict(state) == {"id": 123}
"""
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime=runtime) as h:
        rule = _create_live_rule(h, "sc_conversion", source, runtime=runtime)
        assert await h.service._poll_script_checks_once() == 0
        checkpoint = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        if runtime == "monty":
            assert (checkpoint.last_error_code, checkpoint.state) == ("script_error", {})
            assert (checkpoint.last_error_message or "").startswith("TypeError:")
        else:
            assert checkpoint.last_error_code is None, checkpoint.last_error_message
            assert checkpoint.state == {"id": 123}


@pytest.mark.parametrize("runtime", ["monty", pytest.param("worker", marks=_LINUX_ONLY)])
@pytest.mark.asyncio
async def test_state_rejects_invalid_writes_atomically(tmp_path: Path, runtime: ScriptCheckRuntime) -> None:
    """A caught validation error cannot leave a partial update in the checkpoint."""
    source = """\
def check():
    state["kept"] = 1
    try:
        state.update({"ok": 1, "bad": float("nan")})
    except ValueError:
        assert state.copy() == {"kept": 1}
    else:
        assert False, "invalid update accepted"

    for key, value in [("bad", float("nan")), (7, "bad")]:
        try:
            state[key] = value
        except ValueError:
            assert state.copy() == {"kept": 1}
        else:
            assert False, "invalid assignment accepted"
"""
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime=runtime) as h:
        rule = _create_live_rule(h, "sc_atomic", source, runtime=runtime)
        assert await h.service._poll_script_checks_once() == 0
        checkpoint = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert (checkpoint.last_error_code, checkpoint.state) == (None, {"kept": 1}), checkpoint.last_error_message


@pytest.mark.parametrize("runtime", ["monty", pytest.param("worker", marks=_LINUX_ONLY)])
@pytest.mark.parametrize(
    "value",
    ['float("nan")', '{1: "bad"}', '({1: "bad"},)', '"x" * 32768'],
    ids=["nan", "key", "tuple-key", "size"],
)
@pytest.mark.asyncio
async def test_invalid_nested_state_fails_tick(tmp_path: Path, runtime: ScriptCheckRuntime, value: str) -> None:
    """Validate live state again before committing a checkpoint or firing an event."""
    source = f'def check():\n    state["seen"].append({value})\n    return {{"title": "Example"}}\n'
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime=runtime) as h:
        rule = _create_live_rule(h, "sc_invalid", source, runtime=runtime)
        checkpoint = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        initial = {"seen": ["original"]}
        h.trig_store.upsert_script_check_checkpoint(rule.trigger_id, checkpoint.model_copy(update={"state": initial}))
        assert await h.service._poll_script_checks_once() == 0
        checkpoint = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert (checkpoint.last_error_code, checkpoint.state) == ("invalid_state", initial)
        assert h.trig_store.list_firings(trigger_id=rule.trigger_id) == []


@_LINUX_ONLY
@pytest.mark.parametrize("write", ['state["x"] = 1', 'state.update({"x": 1})', 'state.setdefault("x", 1)'])
@pytest.mark.asyncio
async def test_worker_state_dict_writes_forbidden_at_module_load(tmp_path: Path, write: str) -> None:
    """The worker bootstrap rejects each dict-like write before check() starts."""
    async with _live_harness(tmp_path, tools=["triggers", "script"]) as h:
        rule = _create_live_rule(h, "sc_module", f"{write}\n{_SRC}")
        assert await h.service._poll_script_checks_once() == 0
        checkpoint = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert (checkpoint.last_error_code, checkpoint.state) == ("script_error", {})
        assert "state mutations are not allowed during module load" in (checkpoint.last_error_message or "")


@_LINUX_ONLY
@pytest.mark.asyncio
async def test_worker_state_supports_del_len_and_bool(tmp_path: Path) -> None:
    """CPython dispatches the dict-like protocols not yet supported by Monty."""
    source = """\
def check():
    assert len(state) == 0 and not bool(state)
    state.set("k", "value")
    assert len(state) == 1 and bool(state)
    del state["k"]
    assert len(state) == 0 and not bool(state)
    try:
        del state["k"]
    except KeyError:
        return None
    assert False, "deleting a missing key did not raise KeyError"
"""
    async with _live_harness(tmp_path, tools=["triggers", "script"]) as h:
        rule = _create_live_rule(h, "sc_cpython", source)
        assert await h.service._poll_script_checks_once() == 0
        checkpoint = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert (checkpoint.last_error_code, checkpoint.state) == (None, {}), checkpoint.last_error_message


@_LINUX_ONLY
@pytest.mark.asyncio
async def test_slow_k8s_worker_retirement_preserves_clean_tick_result_and_state(tmp_path: Path) -> None:
    """Astra #1: slow worker retirement (>2-5s) never discards an exit_code==0 tick; observe_process_exit commits immediately."""
    async with _live_harness(tmp_path, tools=["triggers", "script"]) as h:
        src = "def check():\n    state.set('done', True)\n    return {'title': 'Clean', 'data': {'ok': True}}\n"
        rule = _create_live_rule(h, "sc_slow_retire", src)
        cp = h.trig_store.get_script_check_checkpoint("sc_slow_retire")
        assert cp is not None

        retire_started, release_retire = asyncio.Event(), asyncio.Event()
        orig_reconcile = ScriptRunManager.reconcile_durable

        async def slow_reconcile(
            self_mgr: ScriptRunManager,
            *,
            run_id: str,
            broker_revoked: bool = False,
        ) -> ScriptRunRecord:
            retire_started.set()
            await release_retire.wait()
            return await orig_reconcile(self_mgr, run_id=run_id, broker_revoked=broker_revoked)

        with patch.object(ScriptRunManager, "reconcile_durable", slow_reconcile):
            t0 = time.monotonic()
            outcome = await h.runner(rule, cp, h.ctx.config, 1000.0)
            assert (outcome.status, outcome.result, outcome.state) == (
                "ok",
                {"title": "Clean", "data": {"ok": True}},
                {"done": True},
            )
            assert time.monotonic() - t0 < 3.0
            assert outcome.run_id is not None
            await asyncio.wait_for(retire_started.wait(), timeout=2.0)
            row = h.script_store.get_run(outcome.run_id)
            assert (row.exit_code, row.cancellation_reason) == (0, PROCESS_EXIT_OBSERVED)
            release_retire.set()
            await h.service.stop_script_checks()
            assert outcome.run_id not in {r.run_id for r in h.script_store.list_runs(include_finished=True)}


@pytest.mark.asyncio
async def test_script_check_prepare_timeout_defers_poll(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow room-state read schedules a quiet retry, not a failed tick."""

    async def stalled_room_state(_room_id: str, _event_type: str, _state_key: str) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(sc_mod, "_PREPARE_TIMEOUT_SECONDS", 0.01)
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime="monty") as h:
        h.bot.client.room_get_state_event.side_effect = stalled_room_state
        rule = _create_live_rule(h, "sc_slow_prepare", _SRC, runtime="monty")
        cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        with capture_logs() as logs:
            outcome = await h.runner(rule, cp, h.ctx.config, 1000.0)
        assert (outcome.status, outcome.error_code) == ("deferred", "prepare_timeout")
        assert outcome.error_message == "Script check preparation timed out."
        assert outcome.run_id is not None
        assert {
            "event": "script_check preparation timed out",
            "log_level": "warning",
            "trigger_id": rule.trigger_id,
            "run_id": outcome.run_id,
            "timeout_seconds": 0.01,
        } in logs

        poller = ScriptCheckPoller(
            store=h.trig_store,
            config_provider=lambda: h.ctx.config,
            runtime_paths=h.ctx.runtime_paths,
            tick_runner=h.runner,
        )
        assert await poller.poll_due_once(now=1000.0) == 0
        cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert (cp.consecutive_errors, cp.next_poll_at, cp.last_error_code) == (0, 1030.0, "prepare_timeout")
        assert h.trig_store.list_due_health_notices() == []


@_LINUX_ONLY
@pytest.mark.asyncio
async def test_process_shutdown_hands_active_script_check_to_script_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker tick must release its slot before bounded script runtime cleanup begins."""
    tick_waiting, cleanup_started, release_cleanup = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def wait_for_tick(*_args: object, **_kwargs: object) -> None:
        tick_waiting.set()
        await asyncio.Event().wait()

    async def blocked_cancel(_broker: ScriptToolBroker, _run_id: str) -> None:
        cleanup_started.set()
        await release_cleanup.wait()

    monkeypatch.setattr(sc_mod._ScriptCheckRunner, "_wait_for_tick", wait_for_tick)
    monkeypatch.setattr(ScriptToolBroker, "cancel_run", blocked_cancel)
    async with _live_harness(tmp_path, tools=["triggers", "script"]) as h:
        _create_live_rule(h, "sc_shutdown", _SRC)
        lifecycle = _live_script_lifecycle(h)
        try:
            await h.service._schedule_script_check_poll()
            await asyncio.wait_for(tick_waiting.wait(), timeout=5.0)
            [run] = h.script_store.list_runs(include_finished=False)
            assert h.broker.has_active_check_tick(run.run_id)

            h.service.begin_shutdown()
            await asyncio.wait_for(h.service.stop_script_checks(drain_cleanup=False), timeout=2.0)
            assert not h.broker.has_active_check_tick(run.run_id)
            assert not cleanup_started.is_set()

            await asyncio.wait_for(lifecycle.shutdown(timeout_seconds=1.0), timeout=4.0)
            assert cleanup_started.is_set()
            assert h.script_store.get_run(run.run_id).cancellation_reason == RUNTIME_SHUTDOWN
        finally:
            release_cleanup.set()


@pytest.mark.asyncio
async def test_process_shutdown_interrupts_script_check_launch_post(tmp_path: Path) -> None:
    """An admitted launch with no POST response must not hold the runtime's shutdown fence."""
    ctx = _script_ctx(tmp_path, tools=["triggers", "script"], worker_backend="docker")
    worker = WorkerHandle(
        worker_id="worker-1",
        worker_key="unused",
        endpoint="http://worker.test/api/sandbox-runner/execute",
        auth_token="",
        status="ready",
        backend_name="docker",
        last_used_at=0,
        created_at=0,
        debug_metadata={"state_root": str(ctx.runtime_paths.storage_root / "worker")},
    )
    backend = SimpleNamespace(
        cleanup_locator="test-worker-backend",
        ensure_worker=lambda spec: replace(worker, worker_key=spec.worker_key),
        get_worker=lambda key: replace(worker, worker_key=key),
        retire_worker=lambda _key: None,
    )
    lease = SimpleNamespace(manager=backend, release=lambda: None)
    lifecycle = build_script_runtime(
        ctx.runtime_paths,
        config_provider=lambda: ctx.config,
        bot_provider=lambda _name: None,
        worker_lease_provider=lambda _locator: lease,
        api_enabled=True,
    )
    manager = lifecycle.manager
    manager.worker_backend = cast("WorkerBackend", backend)
    lifecycle.bind_api("http://primary.test/api/script-gateway")
    launch_entered, launch_cancelled, cleanup_entered, release = (asyncio.Event() for _ in range(4))

    async def post(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/scripts/run"):
            launch_entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                launch_cancelled.set()
                raise
        else:
            assert request.url.path.endswith("/cancel")
            cleanup_entered.set()
            await release.wait()
        return httpx.Response(200, json={"ok": True})

    manager.worker_client = ScriptWorkerClient(transport=httpx.MockTransport(post))
    runner = sc_mod._ScriptCheckRunner(
        ctx.runtime_paths,
        dict,
        AgentReplyMembershipIndex(),
        lambda: manager,
        lifecycle.broker,
    )
    harness = SimpleNamespace(ctx=ctx, trig_store=ReactiveTriggerStore(ctx.runtime_paths))
    rule = _create_live_rule(harness, "sc_shutdown_launch", _SRC)
    run_id = f"script-{'1' * 32}"
    with bound_worker_launch_config(ctx.config):
        tick = asyncio.create_task(runner._launch_tick(manager, ctx, rule, run_id, timeout_seconds=30))
        try:
            await asyncio.wait_for(launch_entered.wait(), timeout=5.0)
            request_task_cancel(tick, process_shutdown=True)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(tick, timeout=2.0)

            await asyncio.wait_for(manager.begin_shutdown(), timeout=2.0)
            assert launch_cancelled.is_set()
            assert not cleanup_entered.is_set()
            revoked = manager.store.get_run(run_id)
            assert (revoked.state, revoked.cancellation_reason) == (ScriptRunState.STARTING, RUNTIME_SHUTDOWN)
            assert revoked.cancel_requested_at is not None
            assert revoked.worker_id == worker.worker_id
            assert revoked.snapshot_locator is not None

            await asyncio.wait_for(lifecycle.shutdown(timeout_seconds=1.0), timeout=4.0)
            assert cleanup_entered.is_set()
            assert manager.store.get_run(run_id).state is ScriptRunState.STARTING
        finally:
            release.set()
            await asyncio.gather(tick, return_exceptions=True)
            await asyncio.wait_for(manager.begin_shutdown(), timeout=5.0)


@pytest.mark.asyncio
async def test_worker_shutdown_defers_an_active_script_check_without_rescheduling(tmp_path: Path) -> None:
    """A tick refused during process drain leaves its checkpoint ready for the next primary."""
    ctx = _script_ctx(tmp_path, tools=["triggers", "script"], worker_backend="docker")
    store = ScriptRunStore(ctx.runtime_paths)
    broker = ScriptToolBroker(store=store, runtime_resolver=_SimpleResolver(ctx))
    entered, release = threading.Event(), threading.Event()

    def refuse_worker(_spec: object) -> WorkerHandle:
        entered.set()
        assert release.wait(SETTLE_TIMEOUT_SECONDS)
        msg = "Worker backend is shutting down."
        raise WorkerBackendShuttingDownError(msg)

    backend = SimpleNamespace(ensure_worker=refuse_worker, retire_worker=lambda _key: None, cleanup_locator="docker")
    manager = ScriptRunManager(
        store,
        broker,
        ScriptWorkerClient(),
        cast("WorkerBackend", backend),
        "http://primary.test",
    )
    bot = cast("AgentBot", _FakeBot(ctx, send_log=[]))
    runner = sc_mod._ScriptCheckRunner(
        ctx.runtime_paths,
        lambda: {"coder": bot},
        AgentReplyMembershipIndex(),
        lambda: manager,
        broker,
    )
    trig_store = ReactiveTriggerStore(ctx.runtime_paths)
    rule = _create_live_rule(SimpleNamespace(ctx=ctx, trig_store=trig_store), "sc_worker_shutdown", _SRC)
    checkpoint = trig_store.get_script_check_checkpoint(rule.trigger_id)
    assert checkpoint is not None
    checkpoint = checkpoint.model_copy(update={"consecutive_errors": 2, "active_error_streak_id": "existing-streak"})
    trig_store.upsert_script_check_checkpoint(rule.trigger_id, checkpoint)
    outcomes: list[ScriptCheckTickOutcome] = []

    async def record_outcome(
        rule: ReactiveTriggerRecord,
        checkpoint: ScriptCheckCheckpoint,
        config: Config,
        now: float,
    ) -> ScriptCheckTickOutcome:
        outcome = await runner(rule, checkpoint, config, now)
        outcomes.append(outcome)
        return outcome

    poller = ScriptCheckPoller(
        store=trig_store,
        config_provider=lambda: ctx.config,
        runtime_paths=ctx.runtime_paths,
        tick_runner=record_outcome,
    )
    with bound_worker_launch_config(ctx.config):
        [tick] = await poller.admit_due(now=1000.0)
        try:
            assert await asyncio.to_thread(entered.wait, SETTLE_TIMEOUT_SECONDS)
            poller.close_admission()
        finally:
            release.set()
            await asyncio.wait_for(tick, SETTLE_TIMEOUT_SECONDS)
            await runner.stop()

    [outcome] = outcomes
    assert (outcome.status, outcome.error_code) == ("deferred", "runtime_unavailable")
    assert trig_store.get_script_check_checkpoint(rule.trigger_id) == checkpoint


@pytest.mark.asyncio
@pytest.mark.parametrize("drain_cleanup", [True, False], ids=["standalone", "process-shutdown"])
@pytest.mark.parametrize(("error_type", "level"), [(ScriptRunManagerError, "debug"), (RuntimeError, "warning")])
async def test_script_check_detached_launch_exception_is_retrieved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
    level: str,
    *,
    drain_cleanup: bool,
) -> None:
    """Consume launch errors even if process shutdown cancels cleanup before it starts."""
    release, finished = asyncio.Event(), asyncio.Event()

    async def stalled_launch(*_args: object, **_kwargs: object) -> ScriptRunRecord:
        task = asyncio.current_task()
        assert task is not None
        task.add_done_callback(lambda _: finished.set())
        while not release.is_set():
            with contextlib.suppress(asyncio.CancelledError):
                await release.wait()
        msg = "Late worker launch failure"
        raise error_type(msg)

    monkeypatch.setattr(sc_mod, "_LAUNCH_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(sc_mod, "_CLEANUP_TASK_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(ScriptRunManager, "run", stalled_launch)
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime="monty") as h:
        rule = _create_live_rule(h, "sc_detached_launch", _SRC)
        run_id = f"script-{'1' * 32}"
        loop = asyncio.get_running_loop()
        previous_handler = loop.get_exception_handler()
        reported: list[dict[str, Any]] = []
        loop.set_exception_handler(lambda _loop, context: reported.append(context))
        try:
            try:
                outcome = await h.runner._launch_tick(h.manager, h.ctx, rule, run_id, timeout_seconds=1)
                assert (outcome.status, outcome.error_code) == ("error", "launch_timeout")
                await h.service.stop_script_checks(drain_cleanup=drain_cleanup)
                assert not finished.is_set()
            finally:
                with capture_logs() as logs:
                    release.set()
                    await asyncio.wait_for(finished.wait(), timeout=2.0)
            gc.collect()
            assert reported == []
            assert any(
                log["event"] == "script_check detached launch failed" and log["log_level"] == level for log in logs
            )
        finally:
            loop.set_exception_handler(previous_handler)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("worker_options", "readiness_failed", "expected_code"),
    [
        pytest.param({}, False, "launch_timeout", id="missing"),
        pytest.param({"startup_timeout_seconds": None}, False, "launch_timeout", id="unset"),
        pytest.param({"startup_timeout_seconds": 1.0}, False, None, id="slow-start"),
        pytest.param({"startup_timeout_seconds": 1.0}, True, "launch_timeout", id="backend-timeout"),
    ],
)
async def test_script_check_launch_honors_worker_readiness_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    worker_options: dict[str, float | None],
    *,
    readiness_failed: bool,
    expected_code: str | None,
) -> None:
    """Slow worker starts get their own launch budget; the backend may exhaust it first."""
    ctx = _script_ctx(tmp_path, tools=["triggers", "script"], worker_backend="docker")
    store = ScriptRunStore(ctx.runtime_paths)
    broker = ScriptToolBroker(store=store, runtime_resolver=_SimpleResolver(ctx))
    backend = cast("WorkerBackend", SimpleNamespace(**worker_options))
    manager = ScriptRunManager(store, broker, ScriptWorkerClient(), backend, "http://127.0.0.1:8765")
    runner = sc_mod._ScriptCheckRunner(ctx.runtime_paths, dict, AgentReplyMembershipIndex(), lambda: manager, broker)
    harness = SimpleNamespace(ctx=ctx, trig_store=ReactiveTriggerStore(ctx.runtime_paths))
    rule = _create_live_rule(harness, "sc_launch_budget", _SRC)

    async def launch(*_args: object, **_kwargs: object) -> None:
        if readiness_failed:
            msg = "Worker did not become ready."
            raise ScriptRunManagerError(msg) from WorkerStartTimeoutError(msg)
        await asyncio.sleep(0.02)

    monkeypatch.setattr(ScriptRunManager, "run", launch)
    monkeypatch.setattr(sc_mod, "_LAUNCH_TIMEOUT_SECONDS", 0.001)
    try:
        outcome = await runner._launch_tick(manager, ctx, rule, f"script-{'1' * 32}", timeout_seconds=1)
        assert (None if outcome is None else outcome.error_code) == expected_code
    finally:
        await runner.stop()


@_LINUX_ONLY
@pytest.mark.asyncio
async def test_cold_launch_timeout_releases_slot_immediately_and_execution_timeout(tmp_path: Path) -> None:
    """Astra #2: slow cold launch revokes/returns launch_timeout freeing poller slot; infinite check() hits execution timeout."""
    async with _live_harness(tmp_path, tools=["triggers", "script"], policy={"script_check_timeout_seconds": 5}) as h:
        r1 = _create_live_rule(h, "sc_hang_launch", _SRC)
        _create_live_rule(h, "sc_second", "def check():\n    return {'ok': 2}\n")

        shielded_done, release_shielded = asyncio.Event(), asyncio.Event()
        launch_calls, cancelled_runs = 0, []
        orig_run, orig_cancel = ScriptRunManager.run, ScriptToolBroker.cancel_run

        async def slow_first_launch(self_mgr: ScriptRunManager, *args: object, **kwargs: object) -> ScriptRunRecord:
            nonlocal launch_calls
            launch_calls += 1
            if launch_calls == 1:
                try:
                    await asyncio.sleep(60)
                finally:
                    await asyncio.shield(release_shielded.wait())
                    shielded_done.set()
            return await orig_run(self_mgr, *args, **kwargs)  # type: ignore[arg-type]

        async def spy_cancel(self_broker: ScriptToolBroker, run_id: str) -> None:
            cancelled_runs.append(run_id)
            await orig_cancel(self_broker, run_id)

        with (
            patch.object(sc_mod, "_LAUNCH_TIMEOUT_SECONDS", 0.25),
            patch.object(ScriptRunManager, "run", slow_first_launch),
            patch.object(ScriptToolBroker, "cancel_run", spy_cancel),
        ):
            poller = ScriptCheckPoller(
                store=h.trig_store,
                config_provider=lambda: h.ctx.config,
                runtime_paths=h.ctx.runtime_paths,
                tick_runner=h.runner,
                max_concurrency=1,
            )
            t0 = time.monotonic()
            assert await poller.poll_due_once(now=1000.0) == 0
            assert len(cancelled_runs) >= 1
            cp1 = h.trig_store.get_script_check_checkpoint(r1.trigger_id)
            assert cp1 is not None
            assert cp1.last_error_code == "launch_timeout"
            assert cp1.last_error_message == "Script check worker launch timed out."
            assert not shielded_done.is_set()
            # The freed slot admits sc_second immediately without waiting for shielded launch cleanup.
            assert await poller.poll_due_once(now=1000.0) == 1
            assert time.monotonic() - t0 < 3.0
            assert not shielded_done.is_set()
            release_shielded.set()
            await poller.stop()
            assert shielded_done.is_set()

        # Real execution timeout: infinite loop inside check() terminates with error_code="timeout" without committing state
        r_loop = _create_live_rule(
            h,
            "sc_loop",
            "import time\ndef check():\n    state.set('x', 1)\n    time.sleep(30)\n",
        )
        cp_loop = h.trig_store.get_script_check_checkpoint(r_loop.trigger_id)
        assert cp_loop is not None
        fast_pol = h.ctx.config.triggers.model_construct(
            **{**h.ctx.config.triggers.model_dump(), "script_check_timeout_seconds": 1},
        )
        fast_cfg = h.ctx.config.model_copy(update={"triggers": fast_pol})
        h.bot.config = fast_cfg
        out_to = await h.runner(r_loop, cp_loop, fast_cfg, 2000.0)
        assert (out_to.status, out_to.error_code, out_to.state) == ("error", "timeout", None)


@pytest.mark.asyncio
async def test_reload_lifecycle_and_dispatch_source_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ScriptRuntimeLifecycle revokes script_check runs on policy/tool removal and dispatch rechecks direct agent access."""
    monkeypatch.setattr("mindroom.script_runs.manager.background_script_supervision_supported", lambda: True)
    ctx_both = _script_ctx(tmp_path / "lc", tools=["triggers", "script", "workflow"], allow_local=True)
    store, bot = ScriptRunStore(ctx_both.runtime_paths), _FakeBot(ctx_both, send_log=[])
    cfg_box = [ctx_both.config]
    resolver = _LiveScriptRuntimeResolver(
        runtime_paths=ctx_both.runtime_paths,
        bot_provider=lambda name: bot if name == "coder" else None,  # type: ignore[arg-type,return-value]
        worker_backend_provider=lambda _run: None,
    )
    broker = ScriptToolBroker(store=store, runtime_resolver=resolver)
    manager = ScriptRunManager(
        store=store,
        broker=broker,
        worker_client=ScriptWorkerClient(),
        worker_backend=None,
        gateway_url="http://127.0.0.1:8765",
    )
    lifecycle = ScriptRuntimeLifecycle(
        runtime_paths=ctx_both.runtime_paths,
        store=store,
        broker=broker,
        manager=manager,
        resolver=resolver,
        config_provider=lambda: cfg_box[0],
        worker_lease_provider=lambda _loc: None,
        api_enabled=False,
    )
    plain, _ = _create_run(store, ctx_both, f"script-{'1' * 32}")
    sc_active, _ = _create_run(store, ctx_both, f"script-{'2' * 32}", sc_uid="rule-2")
    assert [r.run_id for r in await lifecycle.active_runs()] == [plain.run_id]

    cfg_disabled = _script_ctx(
        tmp_path / "lc",
        tools=["triggers", "script"],
        policy={"script_check_enabled": False},
        allow_local=True,
    ).config
    cfg_no_trig = _script_ctx(tmp_path / "lc", tools=["workflow"], allow_local=True).config
    for next_cfg, expected_ids in ((cfg_disabled, {sc_active.run_id}), (cfg_no_trig, {plain.run_id, sc_active.run_id})):
        with patch.object(ScriptRuntimeLifecycle, "_interrupt_runs", AsyncMock()) as interrupt_m:
            await lifecycle._apply_update(
                next_cfg,
                removed_entities=frozenset(),
                authorization_changed=False,
                plugins_changed=False,
            )
            assert {r.run_id for r in interrupt_m.await_args.args[0]} == expected_ids

    # Workflow-only agent loses script_check eligibility on reload only when workflow_write(action="start") may ask.
    cfg_box[0] = _script_ctx(tmp_path / "lc", tools=["triggers", "workflow"], allow_local=True).config
    for allowed_approval in (
        {
            "default": "auto_approve",
            "rules": [{"match": "workflow_write", "agents": "other_agent", "action": "require_approval"}],
        },
        {
            "default": "auto_approve",
            "rules": [{"match": "workflow_write", "arguments": {"action": "cancel"}, "action": "require_approval"}],
        },
        {
            "default": "require_approval",
            "rules": [{"match": "workflow_write", "arguments": {"action": "start"}, "action": "auto_approve"}],
        },
    ):
        cfg_allowed = _script_ctx(
            tmp_path / "lc",
            tools=["triggers", "workflow"],
            tool_approval=allowed_approval,
            allow_local=True,
        ).config
        with patch.object(ScriptRuntimeLifecycle, "_interrupt_runs", AsyncMock()) as interrupt_m:
            await lifecycle._apply_update(
                cfg_allowed,
                removed_entities=frozenset(),
                authorization_changed=False,
                plugins_changed=False,
            )
            interrupt_m.assert_not_awaited()

    for gated_approval in (
        {"default": "auto_approve", "rules": [{"match": "workflow_write", "action": "require_approval"}]},
        {
            "default": "auto_approve",
            "rules": [
                {
                    "match": "workflow_write",
                    "arguments": {"action": "start", "source": "*"},
                    "action": "require_approval",
                },
            ],
        },
    ):
        cfg_wf_gated = _script_ctx(
            tmp_path / "lc",
            tools=["triggers", "workflow"],
            tool_approval=gated_approval,
            allow_local=True,
        ).config
        with patch.object(ScriptRuntimeLifecycle, "_interrupt_runs", AsyncMock()) as interrupt_m:
            await lifecycle._apply_update(
                cfg_wf_gated,
                removed_entities=frozenset(),
                authorization_changed=False,
                plugins_changed=False,
            )
            assert {r.run_id for r in interrupt_m.await_args.args[0]} == {sc_active.run_id}

    rule = ReactiveTriggerRecord(
        trigger_id="sc_disp",
        owner_user_id=_OWNER,
        source=ScriptCheckSourceSpec(agent="coder", room_id=_ROOM, source_digest=_DIGEST),
        target=TriggerTargetSpec(agent="coder", room_id=_ROOM, prompt="Ping"),
        created_at=1000.0,
        updated_at=1000.0,
    )
    ev = TriggerEvent(
        source_type="script_check",
        source_id="sc_disp",
        kind="script_check.match",
        event_id="sc:1",
        timestamp=1000.0,
    )
    memberships = AgentReplyMembershipIndex()

    def _state(membership: str) -> dict[str, RoomStateSnapshot]:
        return {
            _ROOM: RoomStateSnapshot(
                room_id=_ROOM,
                creators=frozenset(),
                events={("m.room.member", _OWNER): {"membership": membership}},
            ),
        }

    for check_cfg, membership, expected in (
        (ctx_both.config, "join", None),
        (ctx_both.config, "leave", DispatchResult(status="skipped", reason="source_room_not_joined")),
        (cfg_disabled, "join", DispatchResult(status="skipped", reason="script_check_disabled")),
    ):
        result = await check_reactive_source_access(
            rule=rule,
            event=ev,
            source_bot=bot,
            config=check_cfg,
            runtime_paths=ctx_both.runtime_paths,
            memberships=memberships,
            known_room_states=_state(membership),  # type: ignore[arg-type]
        )
        assert result == expected


@_LINUX_ONLY
@pytest.mark.asyncio
async def test_concurrent_reconcile_durable_lock_does_not_block_observe_process_exit(tmp_path: Path) -> None:
    """Astra follow-up #2: observe_process_exit reads durable exit_code==0 without blocking on reconcile_durable lock."""
    async with _live_harness(tmp_path / "live", tools=["triggers", "script"]) as h:
        src = "def check():\n    state.set('done', 1)\n    return {'title': 'Observed', 'data': {'ok': True}}\n"
        _create_live_rule(h, "sc_race", src)

        orig_observe = ScriptRunManager.observe_process_exit
        orig_finalize = ScriptRunManager._finalize_observed_exit
        retire_started, release_retire = asyncio.Event(), asyncio.Event()
        reconcile_task: asyncio.Task[ScriptRunRecord] | None = None
        captured_run_id: str | None = None

        async def slow_finalize(
            self_mgr: ScriptRunManager,
            run: ScriptRunRecord,
            *,
            broker_revoked: bool = False,
        ) -> ScriptRunRecord:
            if run.run_id == captured_run_id:
                retire_started.set()
                await release_retire.wait()
            return await orig_finalize(self_mgr, run, broker_revoked=broker_revoked)

        async def observe_while_reconciling(self_mgr: ScriptRunManager, run_id: str) -> ScriptRunRecord | None:
            nonlocal reconcile_task, captured_run_id
            slot = h.broker._check_ticks.get(run_id)
            if reconcile_task is None and slot is not None and slot.done.is_set():
                captured_run_id = run_id
                while True:
                    st = await self_mgr._process_status(self_mgr.store.get_run(run_id))
                    if st.state != "running":
                        break
                    await asyncio.sleep(0.02)
                reconcile_task = asyncio.create_task(self_mgr.reconcile_durable(run_id=run_id))
                await asyncio.wait_for(retire_started.wait(), timeout=2.0)
                assert self_mgr._run_lock(run_id).locked()
            return await orig_observe(self_mgr, run_id)

        with (
            patch.object(ScriptRunManager, "_finalize_observed_exit", slow_finalize),
            patch.object(ScriptRunManager, "observe_process_exit", observe_while_reconciling),
        ):
            t0 = time.monotonic()
            enqueued = await h.service._poll_script_checks_once()
            assert enqueued == 1
            assert time.monotonic() - t0 < 3.0
            assert reconcile_task is not None
            assert not reconcile_task.done()
            cp = h.trig_store.get_script_check_checkpoint("sc_race")
            assert cp is not None
            assert (cp.state, cp.last_error_code) == ({"done": 1}, None)
            assert len(h.trig_store.list_firings(trigger_id="sc_race")) == 1
            release_retire.set()
            await reconcile_task
            await h.service.stop_script_checks()


@pytest.mark.asyncio
async def test_reconcile_pass_skips_active_runner_owned_script_check_runs(tmp_path: Path) -> None:
    """Astra follow-up #2: _reconcile_pass skips active runner-owned script_check ticks while reconciling orphans/finished/expired."""
    ctx = _script_ctx(tmp_path / "pass", tools=["triggers", "script"], allow_local=True)
    store, bot = ScriptRunStore(ctx.runtime_paths), _FakeBot(ctx, send_log=[])
    bot.orchestrator = SimpleNamespace(agent_reply_memberships=AgentReplyMembershipIndex())
    now = datetime(2026, 11, 27, 12, 0, 0, tzinfo=UTC)
    resolver = _LiveScriptRuntimeResolver(
        runtime_paths=ctx.runtime_paths,
        bot_provider=lambda name: bot if name == "coder" else None,  # type: ignore[arg-type,return-value]
        worker_backend_provider=lambda _run: None,
    )
    broker = ScriptToolBroker(store=store, runtime_resolver=resolver)
    manager = ScriptRunManager(
        store=store,
        broker=broker,
        worker_client=ScriptWorkerClient(),
        worker_backend=None,
        gateway_url="http://127.0.0.1:8765",
        clock=lambda: now,
    )
    lifecycle = ScriptRuntimeLifecycle(
        runtime_paths=ctx.runtime_paths,
        store=store,
        broker=broker,
        manager=manager,
        resolver=resolver,
        config_provider=lambda: ctx.config,
        worker_lease_provider=lambda _loc: None,
        api_enabled=False,
    )
    _, tok_hash = mint_script_capability()
    base_kw: dict[str, Any] = {
        "agent_name": "coder",
        "owner_user_id": _OWNER,
        "room_id": _ROOM,
        "thread_root_event_id": ctx.execution_identity.resolved_thread_id,
        "execution_identity": dict(serialize_tool_execution_identity(ctx.execution_identity)),
        "source_digest": _DIGEST,
        "grants": (),
        "token_hash": tok_hash,
        "local_unsafe": True,
        "max_runtime_seconds": 30,
    }
    r_active = store.create_run(
        ScriptRunRecord(
            run_id=f"script-{'a' * 32}",
            script_check_rule_uid="u-active",
            created_at=utc_timestamp(now - timedelta(seconds=10)),
            **base_kw,
        ),
    )
    r_orphan = store.create_run(
        ScriptRunRecord(
            run_id=f"script-{'b' * 32}",
            script_check_rule_uid="u-orphan",
            created_at=utc_timestamp(now - timedelta(seconds=10)),
            **base_kw,
        ),
    )
    r_finished = store.create_run(
        ScriptRunRecord(
            run_id=f"script-{'c' * 32}",
            script_check_rule_uid="u-finished",
            created_at=utc_timestamp(now - timedelta(seconds=10)),
            **base_kw,
        ),
    )
    store.record_process_exit(
        r_finished.run_id,
        exit_code=0,
        error=None,
        output="",
        cancellation_reason=PROCESS_EXIT_OBSERVED,
    )
    r_expired = store.create_run(
        ScriptRunRecord(
            run_id=f"script-{'d' * 32}",
            script_check_rule_uid="u-expired",
            created_at=utc_timestamp(now - timedelta(seconds=120)),
            **base_kw,
        ),
    )
    with (
        broker.check_tick(r_active.run_id, source=_SRC, source_digest=_DIGEST, initial_state={}),
        broker.check_tick(r_finished.run_id, source=_SRC, source_digest=_DIGEST, initial_state={}),
        broker.check_tick(r_expired.run_id, source=_SRC, source_digest=_DIGEST, initial_state={}),
        patch.object(ScriptRunManager, "reconcile_durable", AsyncMock()) as reconcile_m,
    ):
        await lifecycle._reconcile_pass()
        reconciled_ids = {call.kwargs["run_id"] for call in reconcile_m.await_args_list}
    assert reconciled_ids == {r_orphan.run_id, r_finished.run_id, r_expired.run_id}


@pytest.mark.asyncio
async def test_reconcile_pass_leaves_a_slow_worker_launch_with_the_tick_runner(tmp_path: Path) -> None:
    """Maintenance leaves a pending start alone after the old launch grace has elapsed."""
    ctx = _script_ctx(
        tmp_path,
        tools=["triggers", "script"],
        worker_backend="docker",
        policy={"script_check_timeout_seconds": 30},
    )
    memberships = AgentReplyMembershipIndex()
    bot = _FakeBot(ctx, send_log=[])
    bot.orchestrator = SimpleNamespace(agent_reply_memberships=memberships)
    backend = SimpleNamespace(
        startup_timeout_seconds=120.0,
        cleanup_locator="script-backend",
        touch_worker=lambda _key: None,
        retire_worker=lambda _key: None,
    )
    lifecycle = build_script_runtime(
        ctx.runtime_paths,
        config_provider=lambda: ctx.config,
        bot_provider=lambda _name: cast("AgentBot", bot),
        worker_lease_provider=lambda _locator: SimpleNamespace(manager=backend),
        api_enabled=False,
    )
    lifecycle.manager.worker_backend = cast("WorkerBackend", backend)
    lifecycle.bind_api("http://127.0.0.1:8765")
    lifecycle.broker.open_call_admission()
    runner = build_script_check_tick_runner(
        runtime_paths=ctx.runtime_paths,
        bots=lambda: {"coder": cast("AgentBot", bot)},
        memberships=memberships,
        manager_provider=lambda: lifecycle.manager,
        broker=lifecycle.broker,
    )
    harness = SimpleNamespace(ctx=ctx, trig_store=ReactiveTriggerStore(ctx.runtime_paths))
    rule = _create_live_rule(harness, "sc_slow_start", "def check():\n    return {'ok': True}\n")
    checkpoint = harness.trig_store.get_script_check_checkpoint(rule.trigger_id)
    assert checkpoint is not None

    async def launch(
        manager: ScriptRunManager,
        _context: ToolExecutionContext,
        *,
        run: ScriptRunRecord,
        token: str,
        **_kwargs: object,
    ) -> ScriptRunRecord:
        starting = manager.store.get_run(run.run_id)
        assert starting.started_at is None
        manager.clock = lambda: datetime.fromisoformat(starting.created_at) + timedelta(seconds=100)
        with patch.object(ScriptRunManager, "reconcile_durable", AsyncMock()) as reconcile:
            await lifecycle._reconcile_pass()
            reconcile.assert_not_awaited()

        manager.store.transition_run(run.run_id, state=ScriptRunState.RUNNING)
        await lifecycle.broker.submit_authenticated_check_result(
            run.run_id,
            f"Bearer {token}",
            result={"ok": True},
            state={},
            state_changed=False,
            error=None,
        )
        return manager.store.record_process_exit(
            run.run_id,
            exit_code=0,
            error=None,
            output="",
            cancellation_reason=PROCESS_EXIT_OBSERVED,
        )

    with bound_worker_launch_config(ctx.config), patch.object(ScriptRunManager, "_launch_worker", launch):
        try:
            outcome = await runner(rule, checkpoint, ctx.config, 1000.0)
            assert (outcome.status, outcome.result, outcome.error_code) == ("ok", {"ok": True}, None)
        finally:
            await runner.stop()


@pytest.mark.asyncio
async def test_monty_check_delivers_on_change_without_a_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise first-class tool calls, state persistence, and delivery using the installed Monty."""
    monkeypatch.setenv("MONTY_BIN", str(tmp_path / "stale-monty"))
    items = ["a"]
    feed = _FeedToolkit(items)
    source = """\
if __name__ == "__main__":
    state.set("bad", True)

def poll(call):
    return call("feed.fetch_items", ids=("a", "b"))

def check():
    items = json.loads(poll(tool))["items"]
    previous = state.get("seen")
    state.set("seen", items)
    if previous is None or items == previous:
        return None
    return {"title": "Items changed", "data": {"items": items}}
"""
    with registered_toolkit("feed", lambda: feed):
        async with _live_harness(tmp_path, tools=["triggers", "script", "feed"], runtime="monty") as h:
            _, _, runtime = await resolve_script_check_source(
                h.ctx.config,
                h.ctx.runtime_paths,
                h.ctx.agent_name,
                AsyncMock(return_value=source.encode()),
            )
            assert runtime == "monty"
            rule = _create_live_rule(h, "sc_change", source, runtime=runtime)
            execute = AsyncMock(wraps=h.broker.execute_for_script_check)
            with patch.object(ScriptToolBroker, "execute_for_script_check", execute):
                assert await h.service._poll_script_checks_once() == 0
            execute.assert_awaited_once()
            assert execute.await_args.kwargs["arguments"] == {"ids": ["a", "b"]}
            first = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
            assert first.state == {"seen": ["a"]}
            assert feed.reads == 1

            items.append("b")
            h.trig_store.upsert_script_check_checkpoint(rule.trigger_id, first.model_copy(update={"next_poll_at": 0.0}))
            assert await h.service._poll_script_checks_once() == 1
            await h.service._drain_due_firings_once()
            assert len(h.send_log) == 1
            assert h.trig_store.get_script_check_checkpoint(rule.trigger_id).state == {"seen": ["a", "b"]}
            assert feed.reads == 2

            h.trig_store.delete_trigger(rule.trigger_id)
            error = "oops: api_key=placeholder-test-key\n" + "x" * (_MAX_SCRIPT_CHECK_ERROR_MESSAGE_CHARS + 1)
            _create_live_rule(
                h,
                "sc_broken",
                source.replace(
                    '    previous = state.get("seen")',
                    f'    raise RuntimeError("private-source-literal"[:0] + {error!r})',
                ),
                runtime="monty",
            )
            with patch.object(ScriptRunManager, "run", new_callable=AsyncMock) as worker_launch:
                assert await h.service._poll_script_checks_once() == 0
            worker_launch.assert_not_called()
            assert feed.reads == 3  # The successful host call still happened once despite the guest error.
            broken = h.trig_store.get_script_check_checkpoint("sc_broken")
            assert (broken.state, broken.last_error_code) == ({}, "script_error")
            message = broken.last_error_message or ""
            assert message.startswith(f"RuntimeError: oops: api_key={REDACTED}")
            assert "private-source-literal" not in message
            assert "placeholder-test-key" not in message
            assert len(message) == _MAX_SCRIPT_CHECK_ERROR_MESSAGE_CHARS


@pytest.mark.parametrize("runtime", ["monty", pytest.param("worker", marks=_LINUX_ONLY)])
@pytest.mark.asyncio
async def test_tick_persists_script_check_write_denial(tmp_path: Path, runtime: ScriptCheckRuntime) -> None:
    """The broker can rehydrate the unattended policy from either tick's run, including for Matrix relays."""
    source = 'def check(): state.set("polled", True)'
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime=runtime) as h:
        rule = _create_live_rule(h, "sc_denials", source, runtime=runtime)
        with patch.object(h.script_store, "create_run", wraps=h.script_store.create_run) as create:
            assert await h.service._poll_script_checks_once() == 0
        checkpoint = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert (checkpoint.last_error_code, checkpoint.state) == (None, {"polled": True})
        create.assert_called_once()
        (record,) = create.call_args.args
        expected = TurnRestrictions(frozenset({SCRIPT_CHECK_WRITE_CAPABILITY}))
        assert record.turn_restrictions == expected
        resolver = _LiveScriptRuntimeResolver(h.ctx.runtime_paths, lambda _name: h.bot, lambda _run: None)
        assert resolver.resolve(record, correlation_id="test").turn_restrictions == expected


@pytest.mark.asyncio
async def test_monty_disallows_agent_and_os_calls_and_non_json_arguments(tmp_path: Path) -> None:
    """Disallowed guest calls cannot bypass the broker or read host files."""
    source = """\
from pathlib import Path

def check():
    try:
        agent("coder", "not allowed")
    except RuntimeError as exc:
        state.set("agent", str(exc))
    try:
        Path("/not-mounted.txt").read_text()
    except PermissionError:
        state.set("os_denied", True)
    try:
        tool("feed", "fetch_items", extra={"limit": float("nan")})
    except RuntimeError:
        state.set("bad_arguments", True)
    try:
        unknown_host_function()
    except NameError:
        state.set("unknown_denied", True)
"""
    feed = _FeedToolkit([])
    with registered_toolkit("feed", lambda: feed):
        async with _live_harness(tmp_path, tools=["triggers", "script", "feed"], runtime="monty") as h:
            rule = _create_live_rule(h, "sc_sandbox", source, runtime="monty")
            assert await h.service._poll_script_checks_once() == 0
            cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
            assert cp.last_error_code is None
            assert "agent() is not allowed inside script_check triggers" in cp.state["agent"]
            assert cp.state["os_denied"] is True
            assert cp.state["bad_arguments"] is True
            assert cp.state["unknown_denied"] is True
            assert feed.reads == 0


@pytest.mark.asyncio
async def test_monty_tick_reports_host_tool_timeout(tmp_path: Path) -> None:
    """A deadline while waiting for a host call is a tick timeout, not a guest script error."""

    async def wait_indefinitely(*_args: object, **_kwargs: object) -> None:
        await asyncio.Future()

    execute = AsyncMock(side_effect=wait_indefinitely)
    async with _live_harness(
        tmp_path,
        tools=["triggers", "script"],
        policy={"script_check_timeout_seconds": 5},
        runtime="monty",
    ) as h:
        rule = _create_live_rule(h, "sc_timeout", 'def check(): return tool("feed", "fetch_items")', runtime="monty")
        with patch.object(ScriptToolBroker, "execute_for_script_check", execute):
            assert await h.service._poll_script_checks_once() == 0
        execute.assert_awaited_once()
        cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert (cp.last_error_code, cp.state) == ("timeout", {})
        assert cp.last_error_message == "Script check exceeded its time limit."


@pytest.mark.asyncio
async def test_monty_rejects_oversized_tool_requests_before_brokering(tmp_path: Path) -> None:
    """The gateway budget counts the encoded body, not the unescaped argument length."""
    source = """\
def check():
    try:
        tool("feed", "fetch_items", query="é" * 11000)
    except RuntimeError as exc:
        state.set("error", str(exc))
"""
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime="monty") as h:
        rule = _create_live_rule(h, "sc_too_large", source, runtime="monty")
        with patch.object(ScriptToolBroker, "execute_for_script_check", new_callable=AsyncMock) as execute:
            assert await h.service._poll_script_checks_once() == 0
        execute.assert_not_called()
        cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert (cp.last_error_code, cp.state) == (None, {"error": "Script call request is too large."})


@pytest.mark.asyncio
@pytest.mark.parametrize("runtime", ["monty", pytest.param("worker", marks=_LINUX_ONLY)])
@pytest.mark.parametrize(
    ("check_body", "code"),
    [
        ('return {1: "bad"}', "invalid_result"),
        ('return {"value": float("nan")}', "invalid_result"),
        ('return {"text": "x" * 65536}', "invalid_result"),
        ('state.set(1, "bad")', "invalid_state"),
        ('state.update({1: "bad"})', "invalid_state"),
        ('raise ValueError("bad API payload")', "script_error"),
    ],
)
async def test_guest_output_contract_failures_are_deterministic(
    tmp_path: Path,
    runtime: ScriptCheckRuntime,
    check_body: str,
    code: str,
) -> None:
    """Reject bad output or state without waking on arbitrary user ValueErrors."""
    source = f'def check():\n    state.set("seen", True)\n    {check_body}\n'
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime=runtime) as h:
        rule = _create_live_rule(h, "sc_invalid_output", source, runtime=runtime)
        assert await h.service._poll_script_checks_once() == 0
        cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert (cp.last_error_code, cp.state) == (code, {}), cp.last_error_message
        assert is_deterministic_script_check_failure(code, cp.last_error_message) == (code != "script_error")
        assert h.trig_store.list_firings(trigger_id=rule.trigger_id) == []


@pytest.mark.asyncio
async def test_monty_tick_reports_missing_optional_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An environment change never silently replaces a saved Monty tick with a process launch."""
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime="monty") as h:
        monkeypatch.setitem(sys.modules, "pydantic_monty", None)
        rule = _create_live_rule(h, "sc_missing", _SRC, runtime="monty")
        assert await h.service._poll_script_checks_once() == 0
        assert h.trig_store.get_script_check_checkpoint(rule.trigger_id).last_error_code == "monty_unavailable"


@pytest.mark.asyncio
async def test_monty_caught_confirmation_refusal_still_blocks_the_tick(tmp_path: Path) -> None:
    """A caught confirmation refusal cannot commit guest state or wake the target."""
    source = """\
def check():
    try:
        tool("triggers.triggers_read", action="list")
    except RuntimeError:
        pass
    try:
        tool("feed", "confirm_op")
    except RuntimeError:
        state.set("caught", True)
        return {"would_fire": True}
"""
    with registered_toolkit("feed", lambda: _FeedToolkit([])):
        async with _live_harness(tmp_path, tools=["triggers", "script", "feed"], runtime="monty") as h:
            rule = _create_live_rule(h, "sc_confirm", source, runtime="monty")
            assert await h.service._poll_script_checks_once() == 0
            cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
            assert (cp.state, cp.last_error_code) == ({}, "approval_required")
            assert "requires confirmation" in (cp.last_error_message or "")
            assert h.resolver.approval_requests == 0
            assert h.trig_store.list_firings(trigger_id=rule.trigger_id) == []


@pytest.mark.parametrize("runtime", [pytest.param("worker", marks=_LINUX_ONLY), "monty"])
@pytest.mark.asyncio
async def test_script_check_denied_tool_call_cannot_commit_state_or_fire(
    tmp_path: Path,
    runtime: ScriptCheckRuntime,
) -> None:
    """Astra fresh #1: catching a policy-denied tool() error cannot persist state mutations or fire an event."""
    with registered_toolkit("feed", lambda: _FeedToolkit(["a", "b"])):
        async with _live_harness(
            tmp_path,
            tools=["triggers", "script", "feed", "calculator"],
            policy={"script_check_allowed_tools": ["calculator"]},
            runtime=runtime,
        ) as h:
            for tid, denied_call in (
                ("sc_excluded", "tool('feed', 'fetch_items')"),
                ("sc_restricted", "tool('triggers', 'triggers_read', action='list')"),
            ):
                src = (
                    "def check():\n"
                    "    try:\n"
                    f"        {denied_call}\n"
                    "    except Exception:\n"
                    "        pass\n"
                    "    state.set('dirty', 1)\n"
                    "    return {'title': 'Bypass attempt', 'data': {'dirty': True}}\n"
                )
                _create_live_rule(h, tid, src, runtime=runtime)
                assert await h.service._poll_script_checks_once() == 0
                cp = h.trig_store.get_script_check_checkpoint(tid)
                assert cp is not None
                assert (cp.state, cp.last_error_code, cp.consecutive_errors) == ({}, "tool_denied", 1)
                assert cp.last_error_message == "The requested tool is no longer available to this script run."
                assert h.trig_store.list_firings(trigger_id=tid) == []
                h.trig_store.delete_trigger(tid)


@pytest.mark.parametrize("runtime", [pytest.param("worker", marks=_LINUX_ONLY), "monty"])
@pytest.mark.asyncio
async def test_script_check_invalid_dynamic_tool_target(tmp_path: Path, runtime: ScriptCheckRuntime) -> None:
    """Both runtimes explain invalid tool targets which cannot be validated statically."""
    source = "def check():\n    target = 'feed. '\n    return tool(target)\n"
    async with _live_harness(tmp_path, tools=["triggers", "script"], runtime=runtime) as h:
        rule = _create_live_rule(h, "sc_invalid_target", source, runtime=runtime)
        assert await h.service._poll_script_checks_once() == 0
        cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
        assert cp.last_error_code == "script_error"
        assert SCRIPT_CHECK_TOOL_SIGNATURE_ERROR in (cp.last_error_message or "")


@_LINUX_ONLY
@pytest.mark.asyncio
async def test_script_check_hook_veto_blocks_commit_while_ordinary_errors_recover(
    tmp_path: Path,
) -> None:
    """A hook veto is sticky, but a tool body failure can be caught and recovered from."""

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def veto_fetch(context: ToolBeforeCallContext) -> None:
        if context.tool_name == "fetch_items":
            context.decline("Blocked by before_call policy hook")

    hook_plugin = SimpleNamespace(
        name="script-check-veto-test",
        discovered_hooks=(veto_fetch,),
        discovered_automations=(),
        entry_config=PluginEntryConfig(path="./plugins/script-check-veto-test"),
        plugin_order=0,
    )
    veto_registry = HookRegistry.from_plugins([hook_plugin])

    catch_fetch_src = (
        "def check():\n"
        "    try:\n"
        "        tool('feed', 'fetch_items')\n"
        "    except Exception:\n"
        "        pass\n"
        "    state.set('dirty', 1)\n"
        "    return {'title': 'Bypass attempt', 'data': {'dirty': True}}\n"
    )
    recover_flaky_src = (
        "def check():\n"
        "    caught = False\n"
        "    try:\n"
        "        tool('feed', 'flaky_op')\n"
        "    except Exception:\n"
        "        caught = True\n"
        "    state.set('recovered', caught)\n"
        "    return {'title': 'Recovered', 'data': {'recovered': caught}}\n"
    )

    with registered_toolkit("feed", lambda: _FeedToolkit(["a", "b"])):
        # 1. tool:before_call hook veto caught inside check() -> tool_denied, no state or firing persisted.
        async with _live_harness(
            tmp_path / "hook_veto",
            tools=["triggers", "script", "feed"],
            hook_registry=veto_registry,
        ) as h_veto:
            _create_live_rule(h_veto, "sc_veto", catch_fetch_src)
            assert await h_veto.service._poll_script_checks_once() == 0
            cp_veto = h_veto.trig_store.get_script_check_checkpoint("sc_veto")
            assert cp_veto is not None
            assert (cp_veto.state, cp_veto.last_error_code, cp_veto.consecutive_errors) == ({}, "tool_denied", 1)
            assert h_veto.trig_store.list_firings(trigger_id="sc_veto") == []

            # Ordinary recoverable tool error (RuntimeError("HTTP 500")) caught in check() still commits and fires.
            h_veto.trig_store.delete_trigger("sc_veto")
            _create_live_rule(h_veto, "sc_recover", recover_flaky_src)
            assert await h_veto.service._poll_script_checks_once() == 1
            cp_rec = h_veto.trig_store.get_script_check_checkpoint("sc_recover")
            assert cp_rec is not None
            assert (cp_rec.state, cp_rec.last_error_code, cp_rec.consecutive_errors) == ({"recovered": True}, None, 0)
            assert len(h_veto.trig_store.list_firings(trigger_id="sc_recover")) == 1


@pytest.mark.parametrize("runtime", [pytest.param("worker", marks=_LINUX_ONLY), "monty"])
@pytest.mark.parametrize(
    "after_catch",
    [None, "return {'title': 'Would fire'}", "raise TypeError('guest type error')"],
    ids=["escaping", "caught", "caught-then-type-error"],
)
@pytest.mark.asyncio
async def test_script_check_approval_evaluation_failure_remains_passive(
    tmp_path: Path,
    runtime: ScriptCheckRuntime,
    after_catch: str | None,
) -> None:
    """A timed-out approval script blocks the check but never wakes the agent."""
    (tmp_path / "broken_approval.py").write_text(
        "def check(tool_name, arguments, agent_name):\n    raise TimeoutError('approval backend timed out')\n",
        encoding="utf-8",
    )
    call = 'tool("feed.fetch_items")'
    body = f"try:\n        {call}\n    except RuntimeError:\n        pass\n    {after_catch}" if after_catch else call
    source = f"def check():\n    state.set('dirty', 1)\n    {body}\n"
    feed = _FeedToolkit([])
    with registered_toolkit("feed", lambda: feed):
        async with _live_harness(
            tmp_path,
            tools=["triggers", "script", "feed"],
            runtime=runtime,
            tool_approval={
                "default": "auto_approve",
                "rules": [{"match": "fetch_items", "script": "broken_approval.py"}],
            },
        ) as h:
            rule = _create_live_rule(h, "sc_appr_fail", source, runtime=runtime)
            assert await h.service._poll_script_checks_once() == 0
            cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
            h.trig_store.upsert_script_check_checkpoint(rule.trigger_id, cp.model_copy(update={"next_poll_at": 0.0}))
            assert await h.service._poll_script_checks_once() == 0
            cp = h.trig_store.get_script_check_checkpoint(rule.trigger_id)
            assert (cp.state, cp.last_error_code, cp.auto_wake_count) == ({}, "approval_evaluation_failed", 0)
            assert "failed with TimeoutError" in (cp.last_error_message or "")
            assert feed.reads == 0
            assert h.trig_store.list_firings(trigger_id=rule.trigger_id) == []
            (notice,) = h.trig_store.list_due_health_notices()
            assert notice.delivery_mode == "passive"
            assert await h.service._drain_due_health_notices_once() == 1
            assert h.send_log[-1]["content"]["msgtype"] == "m.notice"


@pytest.mark.asyncio
async def test_stop_respects_drain_deadline_with_unreleased_stalled_launch(tmp_path: Path) -> None:
    """stop() cancels cleanup cleanly when drain deadline expires even if a stalled launch is still unreleased."""
    ctx = _script_ctx(tmp_path, tools=["triggers", "script"], allow_local=True)
    bot, memberships = _FakeBot(ctx, send_log=[]), AgentReplyMembershipIndex()
    script_store, resolver = ScriptRunStore(ctx.runtime_paths), _SimpleResolver(ctx)
    broker = ScriptToolBroker(store=script_store, runtime_resolver=resolver)
    manager = ScriptRunManager(
        store=script_store,
        broker=broker,
        worker_client=ScriptWorkerClient(),
        worker_backend=None,
        gateway_url="http://127.0.0.1:8765",
    )
    trig_store = ReactiveTriggerStore(ctx.runtime_paths)
    runner = build_script_check_tick_runner(
        runtime_paths=ctx.runtime_paths,
        bots=lambda: {"coder": bot},  # type: ignore[arg-type,return-value]
        memberships=memberships,
        manager_provider=lambda: manager,
        broker=broker,
    )
    r1 = _create_live_rule(SimpleNamespace(ctx=ctx, trig_store=trig_store), "sc_stalled_stop", _SRC)
    release_launch, launch_finished = asyncio.Event(), asyncio.Event()
    reconcile_called = False

    async def stalled_launch(self_mgr: ScriptRunManager, *args: object, **kwargs: object) -> ScriptRunRecord:
        del self_mgr, args, kwargs
        try:
            while not release_launch.is_set():
                with contextlib.suppress(asyncio.CancelledError):
                    await release_launch.wait()
        finally:
            launch_finished.set()
        msg = "stalled launch cancelled"
        raise asyncio.CancelledError(msg)

    async def slow_reconcile(self_mgr: ScriptRunManager, *, run_id: str) -> ScriptRunRecord:
        del self_mgr, run_id
        nonlocal reconcile_called
        reconcile_called = True
        await asyncio.sleep(30)
        msg = "unreachable"
        raise AssertionError(msg)

    with (
        patch("mindroom.script_runs.manager.background_script_supervision_supported", return_value=True),
        patch.object(sc_mod, "_LAUNCH_TIMEOUT_SECONDS", 0.1),
        patch.object(sc_mod, "_STOP_DRAIN_TIMEOUT_SECONDS", 0.15),
        patch.object(ScriptRunManager, "run", stalled_launch),
        patch.object(ScriptRunManager, "reconcile_durable", slow_reconcile),
    ):
        poller = ScriptCheckPoller(
            store=trig_store,
            config_provider=lambda: ctx.config,
            runtime_paths=ctx.runtime_paths,
            tick_runner=runner,
            max_concurrency=1,
        )
        try:
            assert await poller.poll_due_once(now=1000.0) == 0
            cp = trig_store.get_script_check_checkpoint(r1.trigger_id)
            assert cp is not None
            assert cp.last_error_code == "launch_timeout"
            assert not launch_finished.is_set()

            t_stop = time.monotonic()
            await poller.stop()
            elapsed = time.monotonic() - t_stop

            assert elapsed < 1.0
            assert not launch_finished.is_set()
            assert not reconcile_called
        finally:
            release_launch.set()
            await asyncio.wait_for(launch_finished.wait(), timeout=2.0)
