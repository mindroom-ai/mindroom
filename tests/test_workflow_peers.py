"""Tests for workflow peer messages, shared state, slot-freeing waits, deadlock notice, and SDK/tool integration."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio

from mindroom import ai, authorization, secret_requests
from mindroom import workflow as workflow_sdk
from mindroom.agents import create_agent
from mindroom.api.listener import serve_listener
from mindroom.approval import manager as approval_manager
from mindroom.approval.tool_owners import required_approval_tool_names
from mindroom.config.approval import ToolApprovalConfig
from mindroom.config.models import CompactionConfig, CompactionOverrideConfig, ModelConfig
from mindroom.custom_tools.workflow import WorkflowTools
from mindroom.custom_tools.workflow_peers import WorkflowPeerTools
from mindroom.delegation.background import delegation_child
from mindroom.delegation.lifecycle import (
    _CHILD_RUN,
    ChildRunObservation,
    child_run_context,
    observe_child_event,
    prepare_child_turn,
    start_child_turn,
)
from mindroom.delegation.recovery import read_child_run
from mindroom.delegation.state import DelegationChild, child_execution_identity
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision, BackgroundApprovalDecision
from mindroom.history.conversation_text import utterances
from mindroom.history.request_size import request_sizer
from mindroom.history.summary_message import is_compaction_summary
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import EVENT_TOOL_BEFORE_BATCH, EVENT_TOOL_BEFORE_CALL
from mindroom.llm.errors import (
    CodexIncludedUsageExhausted,
    ContextWindowExceeded,
    ModelSafeguardRefusal,
    ProviderUnavailable,
)
from mindroom.llm.messages import Message
from mindroom.llm.provider import ReasoningDelta, ReasoningReset, TurnCompleted, UsageReported
from mindroom.orchestration import tool_job_runtime as coordinator_module
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.redaction import REDACTED
from mindroom.tool_jobs.execution import wait_mode
from mindroom.tool_jobs.runtime import JobAccessError
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import current_execution_identity, tool_runtime_context
from mindroom.tool_system.tool_function import ToolGate, ToolOutcome
from mindroom.turn_model import ModelScope, resolve_turn_model
from mindroom.workflow_runs import agent_nodes, peers
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs import interactions as interactions_module
from mindroom.workflow_runs import nodes as workflow_nodes
from mindroom.workflow_runs import store as workflow_store
from mindroom.workflow_runs.graph import graph_rows
from mindroom.workflow_runs.models import (
    TERMINAL_RUN_STATES,
    WorkflowNode,
    WorkflowNodeState,
    WorkflowRun,
    WorkflowRunState,
    new_workflow_run_id,
)
from mindroom.workflow_runs.peers import (
    NodeRef,
    PeerTooLargeError,
    PeerUnreachableError,
    peer_op_id,
)
from mindroom.workflow_runs.store import WorkflowRunNotFoundError, WorkflowRunStore, WorkflowRunStoreError
from tests.fakes.scripted_model import Await, ScriptedModel, ScriptStep, answer, calls, tool_call, usage
from tests.fakes.summary_model import formatted_summary, summary_model
from tests.minimal_agent_fixtures import agent_cli_api  # noqa: F401 - pytest fixture
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.plugins import publish_hook_plugin
from tests.support.turn_inputs import bound_worker_launch_config
from tests.support.turn_mocks import install_model_providers
from tests.test_workflow_local_integration import LocalWorkflowStack
from tests.tool_job_helpers import JobApprovalCards, toolkit_job_tools
from tests.workflow_helpers import NodeFailed, WorkflowStack, set_run, workflow_stack
from tests.workflow_live import blind_authoring
from tests.workflow_live.kill_after_write import Deployment

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.hooks.context import ToolBeforeBatchContext, ToolBeforeCallContext
    from mindroom.llm.events import RunEvent
    from mindroom.llm.provider import ModelRequest, StreamEvent
    from mindroom.llm.runs import RunRecord
    from mindroom.tool_jobs.runtime import JobGrant


@pytest_asyncio.fixture
async def stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """Engine harness with real delegation, job runtime, scripted agents, and one started run."""
    monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
    monkeypatch.setattr(agent_nodes, "RECHECK_SECONDS", 0.05)
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=()) as stack:
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        yield stack
        await stack.close()


@pytest_asyncio.fixture
async def local_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[LocalWorkflowStack]:
    """Real child-process SDK over a live local HTTP gateway with scripted agents."""
    monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
    monkeypatch.setattr(agent_nodes, "RECHECK_SECONDS", 0.05)
    with (
        workflow_stack(
            tmp_path,
            stack_type=LocalWorkflowStack,
            extra_tools=("workflow",),
            require_approval=(),
        ) as stack,
        bound_worker_launch_config(stack.context.config),
    ):
        assert isinstance(stack, LocalWorkflowStack)
        stack.show()
        stack.served = stack.app()
        stack.continues = coordinator_module._continues
        stack.engine.agents = stack._agents
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        async with serve_listener(
            stack.served,
            name="workflow_peers_test_gateway",
            host="127.0.0.1",
            port=0,
            log_level="WARNING",
            ws="none",
            access_log=False,
        ) as port:
            stack.gateway_url = stack.scripts.gateway_url = f"http://127.0.0.1:{port}/api/script-gateway"
            yield stack
        await stack.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["send", "state", "inbox", "delayed-inbox"])
async def test_script_peer_effect_and_outcome_commit_together(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """Crash after the node outcome reaches SQL but before commit; a new connection sees neither write."""
    with workflow_stack(tmp_path, database=workflow_database) as stack:
        run = await stack.start()
        inbox = kind.endswith("inbox")
        delayed = kind == "delayed-inbox"
        reader = NodeRef("script", 1, "script")
        if delayed:
            waiting = _waiting_inbox(run)
            waiting = stack.store.put_node(waiting, run.epoch)
        if inbox:
            peers.steer(stack.store, run.run_id, op_id="owner-mail", text="next", epoch=run.epoch)
        request = (
            {"wait_seconds": 0}
            if inbox
            else {"to": "script", "text": "hello"}
            if kind == "send"
            else {"op": "set", "key": "sample", "value": "hello"}
        )

        async def execute() -> None:
            if delayed:
                await interactions_module.wait_inbox(stack.engine, waiting, run.epoch, 60)
            else:
                await stack.submit("@0", kind, request)

        def crash(*_args: object) -> None:
            msg = "simulated crash before commit"
            raise RuntimeError(msg)

        with monkeypatch.context() as patch:
            patch.setattr(workflow_store, "_write_spill", crash)
            with pytest.raises(RuntimeError, match="simulated crash before commit"):
                await execute()
        with closing(WorkflowRunStore.from_database(workflow_database, sqlite_path=stack.store.database_path)) as read:
            assert read.get_node(run.run_id, "@0") == (waiting if delayed else None)
            assert len(peers.all_messages(read, run.run_id)) == int(inbox)
            assert peers.all_state(read, run.run_id) == {}
            if inbox:
                with peers.peek_unread(read, run.run_id, reader, ("script",)) as rows:
                    assert [mail["text"] for _, mail in rows] == ["next"]
        await execute()
        node = stack.store.get_node(run.run_id, "@0")
        assert node is not None
        assert node.state is WorkflowNodeState.COMPLETED
        # The original SDK retry gets the same receipt, not a second peer effect or settlement notification.
        assert (await stack.submit("@0", node.kind, node.request)).id == f"n{node.seq}"
        assert stack.store.settlement_revision(run.run_id) == 1
        with closing(WorkflowRunStore.from_database(workflow_database, sqlite_path=stack.store.database_path)) as read:
            assert read.get_node(run.run_id, node.key) == node
            if inbox:
                assert isinstance(node.result, dict)
                assert [mail["text"] for mail in node.result["messages"]] == ["next"]
                with peers.peek_unread(read, run.run_id, reader, ("script",)) as rows:
                    assert list(rows) == []
            elif kind == "send":
                assert [mail["text"] for mail in peers.all_messages(read, run.run_id)] == ["hello"]
            else:
                assert peers.all_state(read, run.run_id) == {"sample": "hello"}
                assert peers.get_state(read, run.run_id, op_id="observe", key="sample")["version"] == 1
        await stack.engine.close()


@pytest.mark.asyncio
async def test_session_turn_mail_rolls_back_with_the_turn(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Between-turn mail is not acknowledged before the consuming turn owns a durable node."""
    with workflow_stack(tmp_path, database=workflow_database, extra_tools=("workflow",), require_approval=()) as stack:
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        run = await stack.start()
        _route_agents(stack, lambda _request: answer("done"))
        await stack.result("@0", "session", {"name": "reviewer"})
        await stack.result("@1", "turn", {"session": "@0", "turn": 1, "message": "first"})
        await stack.result("@2", "send", {"to": "reviewer", "text": "check this"})
        request = {"session": "@0", "turn": 2, "message": "second"}

        def crash(*_args: object) -> None:
            msg = "simulated crash before commit"
            raise RuntimeError(msg)

        with monkeypatch.context() as patch:
            patch.setattr(workflow_store, "_write_spill", crash)
            with pytest.raises(RuntimeError, match="simulated crash before commit"):
                await stack.submit("@3", "turn", request)
        with closing(WorkflowRunStore.from_database(workflow_database, sqlite_path=stack.store.database_path)) as read:
            assert read.get_node(run.run_id, "@3") is None
            with read.read_connection() as conn:
                mail = conn.execute("SELECT was_read FROM workflow_messages WHERE run_id = ?", (run.run_id,)).fetchone()
            assert mail is not None
            assert not mail["was_read"]
        assert await stack.result("@3", "turn", request) == "done"
        turn = stack.store.get_node(run.run_id, "@3")
        assert turn is not None
        assert turn.request["effective_message"] == (
            "Messages received since your last turn:\nscript: check this\n\nsecond"
        )
        await stack.close()


def _waiting_inbox(run: WorkflowRun) -> WorkflowNode:
    return WorkflowNode(
        run_id=run.run_id,
        key="@0",
        kind="inbox",
        lane="",
        idx=0,
        attempt=run.attempt,
        state=WorkflowNodeState.WAITING,
        waiting_on="peer",
        digest="legacy",
        request={"wait_seconds": 60},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_receipt", [False, True], ids=["late-after-stop", "legacy-receipt"])
async def test_waiting_inbox_reconciliation(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
    *,
    legacy_receipt: bool,
) -> None:
    """A late waiter cannot consume after cancellation; an older committed receipt is not lost on restart."""
    with workflow_stack(tmp_path, database=workflow_database) as stack:
        run = await stack.start()
        node = stack.store.put_node(_waiting_inbox(run), run.epoch)
        reader = NodeRef("script", 1, "script")
        peers.steer(stack.store, run.run_id, op_id="owner-mail", text="next", epoch=run.epoch)
        if legacy_receipt:
            reply = peers.read_call(stack.store, run.run_id, op_id="@0:1", reader=reader, names=("script",))
            assert reply is not None
            async with stack.engine.condition(run.run_id):
                assert not await workflow_nodes.reconcile(stack.engine, run, node, run.epoch)
        else:
            assert stack.store.settle_node(
                run.run_id,
                node.key,
                node.generation,
                run.epoch,
                state=WorkflowNodeState.CANCELLED,
            )
            await interactions_module.wait_inbox(stack.engine, node, run.epoch, 60)
        with closing(WorkflowRunStore.from_database(workflow_database, sqlite_path=stack.store.database_path)) as read:
            persisted = read.get_node(run.run_id, node.key)
            assert persisted is not None
            if legacy_receipt:
                assert (persisted.state, persisted.result, persisted.wire_digest) == (
                    WorkflowNodeState.COMPLETED,
                    reply,
                    None,
                )
            else:
                assert persisted.state is WorkflowNodeState.CANCELLED
                with peers.peek_unread(read, run.run_id, reader, ("script",)) as rows:
                    assert [mail["text"] for _, mail in rows] == ["next"]
        await stack.engine.close()


def _ref(stack: WorkflowStack, key: str) -> NodeRef:
    node = stack.store.get_node(stack.run_id, key)
    assert node is not None
    return NodeRef(key=node.key, generation=node.generation, name=node.name or f"n{node.seq}")


def _unwrap_prompt(text: str) -> str:
    if "<![CDATA[" in text and "]]></msg>" in text:
        return text.split("<![CDATA[", 1)[1].rsplit("]]></msg>", 1)[0]
    return text


def _user_texts(request: ModelRequest) -> list[str]:
    return [_unwrap_prompt(str(message.content)) for message in request.messages if message.role == "user"]


def _delivered_mail(request: ModelRequest | RunRecord) -> list[str]:
    return [
        mail["text"]
        for message in request.messages
        if message.meta.runtime_event == "workflow_peer"
        for mail in json.loads(message.get_content_string().split("\n", 1)[1])
    ]


def _unread_texts(stack: WorkflowStack, key: str, name: str) -> list[str]:
    with peers.peek_unread(stack.store, stack.run_id, _ref(stack, key), (name, "*")) as unread:
        return [mail["text"] for _, mail in unread]


def _enable_compaction(stack: WorkflowStack, monkeypatch: pytest.MonkeyPatch) -> ScriptedModel:
    config = stack.context.config
    config.models["default"] = ModelConfig(provider="openai", id="child-model", context_window=12_000)
    config.models["summary"] = ModelConfig(provider="openai", id="summary-model", context_window=16_000)
    config.defaults.compaction = CompactionConfig(model="summary", replay_window_tokens=4_000, reserve_tokens=0)
    summary = summary_model(formatted_summary("Report summary"), default=None)
    install_model_providers(monkeypatch, {"summary": summary})
    return summary


def _tool_outputs(request: ModelRequest) -> list[dict[str, Any]]:
    return [json.loads(m.content) for m in request.messages if m.role == "tool" and isinstance(m.content, str)]


class _RoutingModel(ScriptedModel):
    """Deterministic scripted model that chooses each turn's steps from the request's prompt and tool history."""

    def __init__(self, handler: Callable[[ModelRequest], list[ScriptStep]]) -> None:
        super().__init__(turns=[])
        self._handler = handler

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        self.turns.append(self._handler(request))
        async for event in super().stream(request):
            yield event


def _route_agents(stack: WorkflowStack, handler: Callable[[ModelRequest], list[ScriptStep]]) -> _RoutingModel:
    model = _RoutingModel(handler)
    stack.models["watcher"] = model
    return model


@pytest.mark.asyncio
async def test_message_to_a_name_nobody_has_yet_is_held_and_delivered_when_it_starts(stack: WorkflowStack) -> None:
    """A message to a name with no agent yet is held and delivered once that agent starts."""
    assert await stack.result("@0", "send", {"to": "frontend", "text": "contract v1"}) == {
        "delivered": 0,
        "held": True,
    }
    model = stack.child_script(answer("frontend done"))

    assert await stack.result("@1", "agent", {"prompt": "Build UI", "name": "frontend"}, {"name": "frontend"}) == (
        "frontend done"
    )

    (request,) = model.requests
    assert sum("script" in text and "contract v1" in text for text in _user_texts(request)) == 1


@pytest.mark.asyncio
async def test_approval_gated_peer_read_does_not_deliver_mail_implicitly(stack: WorkflowStack) -> None:
    """Offering a gated peer tool does not let its Matrix child skip approval."""
    stack.context.config.tool_approval = ToolApprovalConfig(
        rules=[{"match": "read_peer_messages", "action": "require_approval"}],
    )
    await stack.result("@0", "send", {"to": "reviewer", "text": "Review the appendix"})
    model = stack.child_script(answer("done"))
    args = {"prompt": "Review the draft", "name": "reviewer"}
    assert await stack.result("@1", "agent", args, {"name": "reviewer"}) == "done"
    (request,) = model.requests
    assert "read_peer_messages" in {tool.name for tool in request.tools}
    assert not _delivered_mail(request)
    assert _unread_texts(stack, "@1", "reviewer") == ["Review the appendix"]


@pytest.mark.asyncio
@pytest.mark.parametrize("event", [EVENT_TOOL_BEFORE_CALL, EVENT_TOOL_BEFORE_BATCH])
async def test_peer_delivery_defers_to_the_matrix_tool_read_hook(stack: WorkflowStack, event: str) -> None:
    """Hooks that can decline the read keep waiting and newly arrived mail behind the explicit tool."""

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def decline_read(ctx: ToolBeforeCallContext) -> None:
        if ctx.tool_name == "read_peer_messages":
            ctx.decline("Inbox read declined")

    @hook(EVENT_TOOL_BEFORE_BATCH)
    async def decline_batch_read(ctx: ToolBeforeBatchContext) -> None:
        for call in ctx.calls:
            if call.tool_name == "read_peer_messages":
                call.decline("Inbox read declined")

    context = stack.context
    hooks = [decline_read] if event == EVENT_TOOL_BEFORE_CALL else [decline_batch_read]
    plugins = publish_hook_plugin(context.config, context.runtime_paths, "inbox-policy", hooks)
    stack.context = replace(context, plugins=plugins, hooks=replace(context.hooks, registry=plugins.hooks))
    await stack.result("@0", "send", {"to": "reviewer", "text": "Review the appendix"})

    async def send_update() -> None:
        await stack.result("@2", "send", {"to": "reviewer", "text": "Check the references"})

    model = stack.child_script(
        calls(tool_call("read_peer_messages", "read")),
        [Await(send_update), *answer("done")],
        answer("done"),
    )
    args = {"prompt": "Review the draft", "name": "reviewer"}
    assert await stack.result("@1", "agent", args, {"name": "reviewer"}) == "done"
    first, final = model.requests
    assert not _delivered_mail(first)
    assert not _delivered_mail(final)
    assert "Inbox read declined" in final.messages[-1].get_content_string()
    assert _unread_texts(stack, "@1", "reviewer") == ["Review the appendix", "Check the references"]


def _script_peer_fallbacks(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *routes: tuple[ScriptedModel, int | None],
) -> None:
    key = f"workflow-peer-fallback-{stack.run_id}"
    chain = tuple(
        ChainModel(f"backup-{i}", window, lambda model=model: model, f"{key}-{i}")
        for i, (model, window) in enumerate(routes)
    )
    stack.script_agents(
        monkeypatch,
        provider=lambda model: WrappedProvider(
            model,
            partial(
                fallback_stream,
                model_name="default",
                chain=chain,
                cooldown_key=key,
            ),
        ),
    )


async def _primary_unavailable() -> None:
    msg = "Primary unavailable"
    raise ProviderUnavailable(msg, provider="primary")


@pytest.mark.asyncio
@pytest.mark.parametrize("fits_fallback", [False, True])
async def test_failover_acknowledges_peer_mail_only_if_it_fits_the_answering_route(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fits_fallback: bool,
) -> None:
    """Optional mail cannot make an otherwise usable fallback ineligible or enter replay when omitted."""
    stack.context.config.models["default"] = ModelConfig(provider="openai", id="child-model", context_window=24_000)
    stack.context.config.defaults.compaction = CompactionConfig(reserve_tokens=0)
    note = "Supporting detail. " * 2_000
    await stack.result("@0", "send", {"to": "reviewer", "text": note})

    primary = stack.child_script([Await(_primary_unavailable)])
    fallback = ScriptedModel([answer("done")])
    window = 20_000 if fits_fallback else 4_000
    _script_peer_fallbacks(stack, monkeypatch, (fallback, window))
    args = {"prompt": "Review the draft", "name": "reviewer"}
    assert await stack.result("@1", "agent", args, {"name": "reviewer"}) == "done"

    (attempted,) = primary.requests
    (answered,) = fallback.requests
    assert _delivered_mail(attempted) == [note]
    assert (fallback.request_tokens(attempted) <= window) is fits_fallback
    assert fallback.request_tokens(answered) <= window
    delivered = [note] if fits_fallback else []
    assert _delivered_mail(answered) == delivered
    child = delegation_child(stack.node_job("@1"))
    record = await read_child_run(child, stack.context.config, stack.context.runtime_paths)
    assert record is not None
    assert _delivered_mail(record) == delivered
    assert _unread_texts(stack, "@1", "reviewer") == ([] if fits_fallback else [note])


@pytest.mark.asyncio
@pytest.mark.parametrize("fits_fallback", [False, True])
async def test_mail_only_continuation_keeps_fallback_answer_if_mail_does_not_fit(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fits_fallback: bool,
) -> None:
    """A fallback must not replace a valid structured answer without seeing the mail it would revise it for."""
    stack.context.config.models["default"] = ModelConfig(provider="openai", id="child-model", context_window=24_000)
    stack.context.config.defaults.compaction = CompactionConfig(reserve_tokens=0)
    note = "Use green. " + "Supporting detail. " * 2_000

    async def send_mail() -> None:
        await stack.result("@1", "send", {"to": "designer", "text": note})

    primary = stack.child_script([Await(_primary_unavailable)], [Await(_primary_unavailable)])
    first, *rest = answer('{"color": "blue"}')
    fallback = ScriptedModel([[first, Await(send_mail), *rest], answer('{"color": "green"}')])
    window = 20_000 if fits_fallback else 4_000
    _script_peer_fallbacks(stack, monkeypatch, (fallback, window))
    args = {"prompt": "Pick a color", "name": "designer", "schema": {"type": "object", "required": ["color"]}}

    assert await stack.result("@0", "agent", args, {"name": "designer"}) == {
        "color": "green" if fits_fallback else "blue",
    }

    assert not _delivered_mail(fallback.requests[0])
    if fits_fallback:
        _, revision = fallback.requests
        assert _delivered_mail(revision) == [note]
    else:
        assert len(fallback.requests) == 1
        _, attempted = primary.requests
        assert _delivered_mail(attempted) == [note]
        assert fallback.request_tokens(attempted.without_optional_tail()) <= window
        assert fallback.request_tokens(attempted) > window
    assert _unread_texts(stack, "@0", "designer") == ([] if fits_fallback else [note])


@pytest.mark.asyncio
@pytest.mark.parametrize("codex_exhausted", [False, True], ids=["no-codex", "exhausted-codex"])
async def test_mail_only_continuation_discards_a_refused_revision(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    codex_exhausted: bool,
) -> None:
    """Reasoning on a declined continuation leaves the original answer and unread mail intact."""
    stack.context.config.models["default"] = ModelConfig(provider="openai", id="child-model", context_window=24_000)
    stack.context.config.defaults.compaction = CompactionConfig(reserve_tokens=0)
    note = "Use green. " + "Supporting detail. " * 2_000

    async def send_mail() -> None:
        await stack.result("@1", "send", {"to": "designer", "text": note})

    async def refuse() -> None:
        raise ModelSafeguardRefusal(provider="scripted", usage=usage(90, 2))

    async def exhaust() -> None:
        msg = "Included usage exhausted; request not sent"
        raise CodexIncludedUsageExhausted(msg, provider="Codex")

    primary = stack.child_script(
        [Await(send_mail), *answer('{"color": "blue"}')],
        [ReasoningDelta("Abandoned revision."), Await(refuse)],
    )
    small = ScriptedModel([])
    codex = ScriptedModel([[Await(exhaust)]])
    routes = [(small, 4_000), (codex, None)] if codex_exhausted else [(small, 4_000)]
    _script_peer_fallbacks(stack, monkeypatch, *routes)
    args = {"prompt": "Pick a color", "name": "designer", "schema": {"type": "object", "required": ["color"]}}
    reasoning: list[ReasoningDelta | ReasoningReset] = []

    async def observe(event: RunEvent) -> None:
        if isinstance(event, ReasoningDelta | ReasoningReset):
            reasoning.append(event)
        await observe_child_event(event)

    monkeypatch.setattr(ai, "observe_child_event", observe)
    assert await stack.result("@0", "agent", args, {"name": "designer"}) == {"color": "blue"}
    assert reasoning == [ReasoningDelta("Abandoned revision."), ReasoningReset()]

    _, attempted = primary.requests
    assert attempted.requires_optional_tail
    assert _delivered_mail(attempted) == [note]
    assert len(codex.requests) == int(codex_exhausted)
    assert _unread_texts(stack, "@0", "designer") == [note]
    child = delegation_child(stack.node_job("@0"))
    record = await read_child_run(child, stack.context.config, stack.context.runtime_paths)
    assert record is not None
    assert not _delivered_mail(record)
    [accepted] = [message for message in record.messages if message.role == "assistant"]
    assert accepted.content == '{"color": "blue"}'
    assert accepted.reasoning_content is None


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_answer", [False, True], ids=["rejected-mail", "valid-replacement"])
async def test_peer_continuation_does_not_promote_a_cutoff_draft(stack: WorkflowStack, *, replace_answer: bool) -> None:
    """A rejected optional tail leaves the initial output_limit in force; a valid revision clears it."""

    async def send_mail() -> None:
        await stack.result("@1", "send", {"to": "designer", "text": "Use green"})

    async def reject_mail() -> None:
        msg = "The request exceeds the provider's context window"
        raise ContextWindowExceeded(msg, provider="scripted", status_code=400)

    draft = TurnCompleted(message=Message(role="assistant", content="Use blu"), stop_reason="output_limit")
    model = stack.child_script(
        [Await(send_mail), draft],
        answer("Use green") if replace_answer else [Await(reject_mail)],
    )
    args = {"prompt": "Pick a color", "name": "designer"}
    if replace_answer:
        assert await stack.result("@0", "agent", args, {"name": "designer"}) == "Use green"
    else:
        with pytest.raises(NodeFailed, match="output_limit"):
            await stack.result("@0", "agent", args, {"name": "designer"})
    assert _delivered_mail(model.requests[1]) == ["Use green"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_count", [0, 1, 2], ids=["single-route", "exhausted", "another-route"])
@pytest.mark.parametrize("terminal_stop", [False, True], ids=["exception", "terminal-stop"])
async def test_mail_only_continuation_handles_provider_context_rejection(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    fallback_count: int,
    *,
    terminal_stop: bool,
) -> None:
    """A route that rejects the mail does not invalidate the draft or prevent another route from seeing the update."""
    note = "Use green. " + "Supporting detail. " * 2_000

    async def send_mail() -> None:
        await stack.result("@1", "send", {"to": "designer", "text": note})

    async def reject_mail() -> None:
        msg = "The request exceeds the provider's context window"
        raise ContextWindowExceeded(msg, provider="scripted", status_code=400)

    first, *rest = answer('{"color": "blue"}')
    billed = usage(90, 2)
    rejected: list[ScriptStep] = [Await(reject_mail)]
    if terminal_stop:
        rejected = [UsageReported(usage(90, 0), final=False)]
        # Match the adapter's final report in one case, and test a turn that alone carries final usage in the others.
        if fallback_count == 2:
            rejected.append(UsageReported(billed))
        rejected.append(
            TurnCompleted(
                message=Message(role="assistant", metrics=billed),
                stop_reason="output_limit",
                raw_stop_reason="model_context_window_exceeded",
            ),
        )
    turns = [[first, Await(send_mail), *rest], rejected]
    final_route = ScriptedModel([answer('{"color": "green"}')])
    if fallback_count:
        stack.child_script([Await(_primary_unavailable)], [Await(_primary_unavailable)])
        draft_route = ScriptedModel(turns)
        routes = [(draft_route, None), (final_route, None)][:fallback_count]
        _script_peer_fallbacks(stack, monkeypatch, *routes)
    else:
        draft_route = stack.child_script(*turns)
    args = {"prompt": "Pick a color", "name": "designer", "schema": {"type": "object", "required": ["color"]}}

    revised = fallback_count == 2
    assert await stack.result("@0", "agent", args, {"name": "designer"}) == {"color": "green" if revised else "blue"}

    first_request, rejected_request = draft_route.requests
    assert not _delivered_mail(first_request)
    assert _delivered_mail(rejected_request) == [note]
    if revised:
        (accepted_request,) = final_route.requests
        assert _delivered_mail(accepted_request) == [note]
    assert _unread_texts(stack, "@0", "designer") == ([] if revised else [note])
    if terminal_stop:
        child = delegation_child(stack.node_job("@0"))
        record = await read_child_run(child, stack.context.config, stack.context.runtime_paths)
        assert record is not None
        assert record.metrics is not None
        assert record.metrics.tokens.input_tokens == billed.tokens.input_tokens
        assert record.metrics.tokens.output_tokens == billed.tokens.output_tokens
        assert all(message.role != "assistant" or message.content for message in record.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_calls", [None, 1], ids=["unlimited", "one-call"])
async def test_ordinary_peer_delivery_retries_without_mail_on_context_rejection(
    stack: WorkflowStack,
    max_calls: int | None,
) -> None:
    """An oversized inbox does not spend another logical step, even when both attempts report usage."""
    stack.context.config.agents["watcher"].max_model_calls_per_turn = max_calls
    note = "Supporting detail"
    await stack.result("@0", "send", {"to": "reviewer", "text": note})

    async def reject_mail() -> None:
        msg = "Request too large"
        raise ContextWindowExceeded(msg, provider="scripted")

    rejected = [UsageReported(usage(20, 0), final=False), Await(reject_mail)]
    model = stack.child_script(rejected, answer("done", usage(12, 4)))
    args = {"prompt": "Review the draft", "name": "reviewer"}
    assert await stack.result("@1", "agent", args, {"name": "reviewer"}) == "done"
    attempted, answered = model.requests
    assert _delivered_mail(attempted) == [note]
    assert not _delivered_mail(answered)
    assert answered.messages == attempted.messages[:-1]
    assert _unread_texts(stack, "@1", "reviewer") == [note]
    child = delegation_child(stack.node_job("@1"))
    record = await read_child_run(child, stack.context.config, stack.context.runtime_paths)
    assert record is not None
    assert record.model_calls == 1
    assert record.metrics is not None
    assert record.metrics.tokens.total_tokens == 36
    assert not _delivered_mail(record)


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_minimal_peer_delivery_requires_resolved_requester_membership(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pending room membership defers a minimal read even if the managed job itself may proceed."""
    decisions = authorization._ReplyAuthorizationDecision
    decision = decisions.ALLOWED

    async def membership_refresh() -> None:
        nonlocal decision
        decision = decisions.PENDING

    monkeypatch.setattr(authorization, "_responder_reply_authorization", lambda *_args, **_kwargs: decision)
    note = "Review the appendix"
    await stack.result("@0", "send", {"to": "reviewer", "text": note})
    model = stack.child_script([Await(membership_refresh), *answer("")], answer("done"))
    args = {"prompt": "Review the draft", "name": "reviewer", "minimal": True}
    assert await stack.result("@1", "agent", args, {"name": "reviewer"}) == "done"

    first, retry = model.requests
    assert _delivered_mail(first) == [note]
    assert not _delivered_mail(retry)
    assert _unread_texts(stack, "@1", "reviewer") == [note]


@pytest.mark.asyncio
async def test_peer_delivery_masks_credentials_before_sending_and_saving(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mask exact copies in JSON values without changing acknowledgement of the stored mail."""
    store = secret_requests._TemporarySecrets()
    monkeypatch.setattr(secret_requests, "_TEMPORARY_SECRETS", store)
    sample = 'sample "quoted" value with a \\ path'
    token = "mrcli_" + "x" * 32

    async def send_mail() -> None:
        holder = secret_requests.secret_holder(current_execution_identity())
        assert holder is not None
        paths = stack.context.runtime_paths
        await asyncio.to_thread(
            store.give,
            holder,
            "SAMPLE",
            sample,
            keep="memory",
            now=time.time(),
            storage_root=paths.storage_root,
        )
        await stack.result("@1", "send", {"to": "reviewer", "text": f"Values: {token} and {sample}."})

    model = stack.child_script(
        [Await(send_mail), *answer("draft")],
        calls(tool_call("read_peer_messages", "read")),
        answer("done"),
    )
    args = {"prompt": "Review the draft", "name": "reviewer"}
    assert await stack.result("@0", "agent", args, {"name": "reviewer"}) == "done"

    masked = [f"Values: {REDACTED} and {REDACTED}."]
    assert _delivered_mail(model.requests[1]) == masked
    child = delegation_child(stack.node_job("@0"))
    record = await read_child_run(child, stack.context.config, stack.context.runtime_paths)
    assert record is not None
    assert _delivered_mail(record) == masked
    assert _tool_outputs(model.requests[-1]) == [{"messages": []}]
    assert _unread_texts(stack, "@0", "reviewer") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("first_stop", ["tool", "text"])
async def test_peer_delivery_rechecks_approval_after_reload(stack: WorkflowStack, first_stop: str) -> None:
    """A live approval change blocks both next-step delivery and a mail-only continuation."""
    orchestrator = stack.context.orchestrator
    assert orchestrator is not None
    config = orchestrator.config
    note = "Review the appendix"

    async def reload_and_send() -> None:
        approval = ToolApprovalConfig(rules=[{"match": "read_peer_messages", "action": "require_approval"}])
        orchestrator.config = config.model_copy(update={"tool_approval": approval})
        await stack.result("@1", "send", {"to": "reviewer", "text": note})

    first = calls(tool_call("get_shared_state", "check")) if first_stop == "tool" else answer("done")
    model = stack.child_script([Await(reload_and_send), *first], answer("done"))
    args = {"prompt": "Review the draft", "name": "reviewer"}
    assert await stack.result("@0", "agent", args, {"name": "reviewer"}) == "done"
    assert "read_peer_messages" in {tool.name for tool in model.requests[0].tools}
    assert len(model.requests) == (2 if first_stop == "tool" else 1)
    assert not _delivered_mail(model.requests[-1])
    assert _unread_texts(stack, "@0", "reviewer") == [note]


@pytest.mark.asyncio
async def test_peer_delivery_rechecks_requester_access_without_reload(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The managed tool's live requester denial blocks delivery without a new config snapshot."""
    coordinator = stack.coordinator
    assert coordinator is not None
    stack.jobs.authorize_execution = coordinator._authorize_execution
    access: JobGrant = "allowed"

    def requester_access(*_args: object) -> JobGrant:
        return access

    monkeypatch.setattr("mindroom.delegation.lifecycle.requester_access", requester_access)
    note = "Review the appendix"

    async def revoke_and_send() -> None:
        nonlocal access
        access = "denied"
        await stack.result("@1", "send", {"to": "reviewer", "text": note})

    model = stack.child_script([Await(revoke_and_send), *answer("")], answer("done"))
    args = {"prompt": "Review the draft", "name": "reviewer"}
    assert await stack.result("@0", "agent", args, {"name": "reviewer"}) == "done"
    _, retry = model.requests
    assert "read_peer_messages" in {tool.name for tool in retry.tools}
    assert not _delivered_mail(retry)
    assert _unread_texts(stack, "@0", "reviewer") == [note]


@pytest.mark.asyncio
async def test_peer_delivery_stops_at_the_first_message_that_does_not_fit(stack: WorkflowStack) -> None:
    """Leave both the oversized message and later mail for an explicit read."""
    config = stack.context.config
    config.models["default"] = ModelConfig(provider="openai", id="child-model", context_window=8_000)
    config.defaults.compaction = CompactionConfig(reserve_tokens=1_000)
    oversized = "A long peer message. " * 4_000
    for i, text in enumerate(("First note", oversized, "Later note")):
        await stack.result(f"@{i}", "send", {"to": "reviewer", "text": text})
    model = stack.child_script(answer("done"))
    args = {"prompt": "Review the draft", "name": "reviewer"}
    assert await stack.result("@3", "agent", args, {"name": "reviewer"}) == "done"
    (request,) = model.requests  # No continuation: the next message still does not fit.
    assert _delivered_mail(request) == ["First note"]
    assert model.request_tokens(request) <= 7_000
    assert _unread_texts(stack, "@3", "reviewer") == [oversized, "Later note"]


@pytest.mark.asyncio
async def test_peer_delivery_fits_against_reported_usage_and_the_replay_limit(stack: WorkflowStack) -> None:
    """Only the first note fits the replay budget once the model's reported prefix is counted."""
    config = stack.context.config
    config.models["default"] = ModelConfig(provider="openai", id="child-model", context_window=12_000)
    config.defaults.compaction = CompactionConfig(replay_window_tokens=4_000, reserve_tokens=0)
    notes = ["First note", "Supporting detail. " * 70]
    payloads: list[dict[str, str]] = []

    async def send() -> None:
        for i, text in enumerate(notes, 1):
            await stack.result(f"@{i}", "send", {"to": "reviewer", "text": text})
        with peers.peek_unread(stack.store, stack.run_id, _ref(stack, "@0"), ("reviewer", "*")) as unread:
            payloads.extend(mail for _, mail in unread)

    model = stack.child_script(
        [Await(send), *calls(tool_call("get_shared_state", "check"), metrics=usage(3_750, 20))],
        answer("done"),
    )
    args = {"prompt": "Review the draft", "name": "reviewer"}
    assert await stack.result("@0", "agent", args, {"name": "reviewer"}) == "done"
    _, request = model.requests  # The second note must not trigger a mail-only continuation either.
    assert _delivered_mail(request) == notes[:1]
    mail = request.messages[-1]
    header = mail.get_content_string().split("\n", 1)[0]
    both = replace(
        request,
        messages=(
            *request.messages[:-1],
            replace(mail, content=f"{header}\n{json.dumps(payloads, separators=(',', ':'))}"),
        ),
    )
    sizer = request_sizer(model, config, "default")
    assert model.request_tokens(both) < 4_000
    assert (fit := sizer.size(request)).anchor_index is not None
    assert (overflow := sizer.size(both)).anchor_index == fit.anchor_index
    assert fit.tokens <= 4_000 < overflow.tokens < 12_000
    assert _unread_texts(stack, "@0", "reviewer") == notes[1:]


@pytest.mark.asyncio
@pytest.mark.parametrize("first_stop", ["tool", "text"])
async def test_peer_delivery_rechecks_replay_budget_after_reload(stack: WorkflowStack, first_stop: str) -> None:
    """A smaller live replay budget leaves oversized mail unread and does not trigger a continuation."""
    orchestrator = stack.context.orchestrator
    assert orchestrator is not None
    config = orchestrator.config
    config.models["default"] = ModelConfig(provider="openai", id="child-model", context_window=16_000)
    config.defaults.compaction = CompactionConfig(replay_window_tokens=12_000, reserve_tokens=0)
    oversized = "Supporting detail. " * 1_600

    async def reload_and_send() -> None:
        agent = config.agents["watcher"].model_copy(
            update={"compaction": CompactionOverrideConfig(replay_window_tokens=4_000)},
        )
        orchestrator.config = config.model_copy(update={"agents": {**config.agents, "watcher": agent}})
        await stack.result("@1", "send", {"to": "reviewer", "text": oversized})

    first = calls(tool_call("get_shared_state", "check")) if first_stop == "tool" else answer("done")
    model = stack.child_script([Await(reload_and_send), *first], answer("done"))
    args = {"prompt": "Review the draft", "name": "reviewer"}
    result = await stack.result("@0", "agent", args, {"name": "reviewer"})
    assert len(model.requests) == (2 if first_stop == "tool" else 1)
    assert result == "done"
    assert not _delivered_mail(model.requests[-1])
    assert _unread_texts(stack, "@0", "reviewer") == [oversized]


@pytest.mark.asyncio
async def test_peer_mail_joins_the_request_after_tool_results_and_advances_the_tool_cursor(
    stack: WorkflowStack,
) -> None:
    """Use the same mailbox for automatic delivery and an explicit read on the following step."""
    generating, resume = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        generating.set()
        await resume.wait()

    model = stack.child_script(
        [Await(hold), *calls(tool_call("get_shared_state", "check"))],
        calls(tool_call("read_peer_messages", "read")),
        answer("finished"),
    )
    args, meta = {"prompt": "Build UI", "name": "frontend"}, {"name": "frontend"}
    await stack.submit("@0", "agent", args, meta)
    try:
        await asyncio.wait_for(generating.wait(), SETTLE_TIMEOUT_SECONDS)
        assert await stack.result("@1", "send", {"to": "frontend", "text": "New contract"}) == {
            "delivered": 1,
            "held": False,
        }
    finally:
        resume.set()
    assert await stack.result("@0", "agent", args, meta) == "finished"

    first, next_step, last = model.requests
    assert not any("New contract" in text for text in _user_texts(first))
    tool_result, delivered = next_step.messages[-2:]
    assert tool_result.tool_name == "get_shared_state"
    assert (delivered.role, "New contract" in str(delivered.content)) == ("user", True)
    assert sum(message.id == delivered.id for message in last.messages) == 1
    assert _tool_outputs(last) == [{}, {"messages": []}]
    sender = _ref(stack, "@1")
    with stack.store.write_transaction(run_id=stack.run_id) as conn:
        assert workflow_store.withdraw_unread(conn, stack.run_id, sender.key, sender.generation) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("request_limited", [False, True])
async def test_mail_during_final_text_continues_once_with_the_latest_structured_answer(
    stack: WorkflowStack,
    request_limited: bool,
) -> None:
    """Use one peer continuation at most, do not consume unsent mail, and validate the latest JSON reply."""
    if request_limited:
        stack.context.config.agents["watcher"].max_model_calls_per_turn = 1
    generating: asyncio.Queue[asyncio.Event] = asyncio.Queue()

    async def hold() -> None:
        resume = asyncio.Event()
        generating.put_nowait(resume)
        await resume.wait()

    def held_answer(text: str) -> list[ScriptStep]:
        first, *rest = answer(text)
        return [first, Await(hold), *rest]

    model = stack.child_script(held_answer('{"color": "blue"}'), held_answer('{"color": "green"}'))
    args = {"prompt": "Pick a color", "name": "designer", "schema": {"type": "object", "required": ["color"]}}
    meta = {"name": "designer"}
    await stack.submit("@0", "agent", args, meta)
    updates = ["Use green"] if request_limited else ["Use green", "Use red"]
    for i, text in enumerate(updates, 1):
        resume = await asyncio.wait_for(generating.get(), SETTLE_TIMEOUT_SECONDS)
        try:
            await stack.result(f"@{i}", "send", {"to": "designer", "text": text})
        finally:
            resume.set()

    assert await stack.result("@0", "agent", args, meta) == {"color": "blue" if request_limited else "green"}
    assert len(model.requests) == len(updates)
    assert not any("Use green" in text for text in _user_texts(model.requests[0]))
    if not request_limited:
        assert any("Use green" in text for text in _user_texts(model.requests[1]))
    assert _unread_texts(stack, "@0", "designer") == updates[-1:]


@pytest.mark.asyncio
@pytest.mark.parametrize("continued_text", [None, '{"color": "green"}'])
async def test_mail_continuation_keeps_latest_text_when_a_tool_stops_the_structured_run(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    continued_text: str | None,
) -> None:
    """A terminal tool cannot erase JSON from this request or the preceding reply."""

    async def get_shared_state(_self: WorkflowPeerTools) -> ToolOutcome:
        return ToolOutcome(content="Stopped", stop_after_call=True)

    monkeypatch.setattr(WorkflowPeerTools, "get_shared_state", get_shared_state)

    async def send_mail() -> None:
        await stack.result("@1", "send", {"to": "designer", "text": "Use green"})

    model = stack.child_script(
        [Await(send_mail), *answer('{"color": "blue"}')],
        calls(tool_call("get_shared_state", "stop"), content=continued_text),
        answer('{"color": "red"}'),  # An erroneous schema retry would replace valid JSON with this.
    )
    args = {"prompt": "Pick a color", "name": "designer", "schema": {"type": "object", "required": ["color"]}}
    assert await stack.result("@0", "agent", args, {"name": "designer"}) == {
        "color": "green" if continued_text else "blue",
    }
    _, continuation = model.requests
    assert _delivered_mail(continuation) == ["Use green"]


@pytest.mark.asyncio
@pytest.mark.parametrize("continued_text", [None, '{"color": "green"}'])
async def test_mail_continuation_keeps_structured_answer_after_compaction_and_terminal_tool(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    continued_text: str | None,
) -> None:
    """After compaction folds the draft and any revision, a textless tool stop still returns the latest JSON."""
    _enable_compaction(stack, monkeypatch)

    async def get_shared_state(_self: WorkflowPeerTools) -> ToolOutcome:
        return ToolOutcome(content="Stopped", stop_after_call=True)

    monkeypatch.setattr(WorkflowPeerTools, "get_shared_state", get_shared_state)

    async def send_mail() -> None:
        await stack.result("@1", "send", {"to": "designer", "text": "Use green"})

    draft = '{"color": "blue"}'
    model = stack.child_script(
        [Await(send_mail), *answer(draft)],
        calls(tool_call("list_peers", "check")),
        # No new mail is staged on the request that may revise the draft.
        calls(tool_call("list_peers", "recheck"), content=continued_text, metrics=usage(4_500, 10)),
        calls(tool_call("get_shared_state", "stop")),
        answer('{"color": "red"}'),  # An erroneous schema retry would replace valid JSON with this.
    )
    args = {"prompt": "Pick a color", "name": "designer", "schema": {"type": "object", "required": ["color"]}}
    result = await stack.result("@0", "agent", args, {"name": "designer"})
    _, continuation, _, compacted, *_ = model.requests
    assert _delivered_mail(continuation) == ["Use green"]
    assert any(is_compaction_summary(message) for message in compacted.messages)
    assert not any(message.get_content_string() in (draft, continued_text) for message in compacted.messages)
    assert result == {"color": "green" if continued_text else "blue"}
    assert len(model.requests) == 4


@pytest.mark.asyncio
async def test_empty_provider_reply_retries_with_delivered_mail_and_persists_its_provenance(
    stack: WorkflowStack,
) -> None:
    """The empty attempt leaves the mail unread for the successful retry, which then owns delivery."""
    await stack.result("@0", "send", {"to": "designer", "text": "Use green"})
    model = stack.child_script(answer(""), calls(tool_call("read_peer_messages", "read")), answer("Green it is"))
    assert await stack.result("@1", "agent", {"prompt": "Pick a color", "name": "designer"}, {"name": "designer"}) == (
        "Green it is"
    )

    assert len(model.requests) == 3
    deliveries = [
        [m for m in request.messages if m.role == "user" and "Use green" in m.get_content_string()]
        for request in model.requests
    ]
    assert all(len(batch) == 1 for batch in deliveries)
    assert deliveries[1][0].id == deliveries[2][0].id
    assert _tool_outputs(model.requests[-1]) == [{"messages": []}]

    node = stack.store.get_node(stack.run_id, "@1")
    assert node is not None
    job = stack.jobs.retained_job(node.links["job_id"])
    assert job is not None
    record = await read_child_run(delegation_child(job), stack.context.config, stack.context.runtime_paths)
    assert record is not None
    assert [(u.kind, u.unredacted) for u in utterances(record) if "Use green" in u.unredacted] == []
    (mail,) = [u for u in utterances(record, agent_work=True) if "Use green" in u.unredacted]
    assert (mail.kind, mail.message.id) == ("runtime", deliveries[1][0].id)


@pytest.mark.asyncio
async def test_empty_provider_retry_does_not_compact_or_acknowledge_withdrawn_mail(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sender rerun withdraws near-budget mail before it can influence compaction of the retry."""
    summary = _enable_compaction(stack, monkeypatch)
    stale = "Use green. " * 65

    async def send_mail() -> None:
        await stack.result("@0", "send", {"to": "designer", "text": stale})

    async def rerun_sender() -> None:
        # Replay just this node while the receiving child is still running.
        sender = _ref(stack, "@0")
        epoch = stack.store.get_run(stack.run_id).epoch
        assert stack.store.update_node(stack.run_id, sender.key, sender.generation, epoch, stale=True)
        await stack.result("@0", "send", {"to": "designer", "text": "Use blue"})
        assert _ref(stack, "@0").generation == sender.generation + 1

    model = stack.child_script(
        [Await(send_mail), *calls(tool_call("get_shared_state", "check"), metrics=usage(3_750, 5))],
        [Await(rerun_sender), TurnCompleted(message=Message(role="assistant"), stop_reason="output_limit")],
        answer("Blue it is"),
    )
    args = {"prompt": "Pick a color", "name": "designer"}
    assert await stack.result("@1", "agent", args, {"name": "designer"}) == "Blue it is"
    _, first_delivery, retry = model.requests
    assert _delivered_mail(first_delivery) == [stale]
    assert _delivered_mail(retry) == ["Use blue"]
    assert not summary.requests
    notice = next(m for m in retry.messages if "hit the output token limit" in m.get_content_string())
    with_stale_mail = replace(first_delivery, messages=(*first_delivery.messages, notice))
    sizer = request_sizer(model, stack.context.config, "default")
    assert sizer.size(first_delivery).tokens <= 4_000 < sizer.size(with_stale_mail).tokens
    with stack.store.read_connection() as conn:
        rows = conn.execute(
            "SELECT text, withdrawn, was_read FROM workflow_messages WHERE run_id = ? ORDER BY seq",
            (stack.run_id,),
        ).fetchall()
    assert [tuple(row) for row in rows] == [(stale, 1, 0), ("Use blue", 0, 1)]


@pytest.mark.asyncio
async def test_output_limit_retry_adds_new_mail_without_duplicating_the_staged_prefix(stack: WorkflowStack) -> None:
    """A retry within the same loop can add mail, and its successful turn acknowledges both messages."""
    await stack.result("@0", "send", {"to": "designer", "text": "Use green"})

    async def add_mail() -> None:
        await stack.result("@2", "send", {"to": "designer", "text": "Use a lighter shade"})

    model = stack.child_script(
        [Await(add_mail), TurnCompleted(message=Message(role="assistant"), stop_reason="output_limit")],
        calls(tool_call("read_peer_messages", "read")),
        answer("Green it is"),
    )
    args = {"prompt": "Pick a color", "name": "designer"}
    assert await stack.result("@1", "agent", args, {"name": "designer"}) == "Green it is"
    first, retry, followup = model.requests
    assert _delivered_mail(first) == ["Use green"]
    assert _delivered_mail(retry) == _delivered_mail(followup) == ["Use green", "Use a lighter shade"]
    assert _tool_outputs(followup) == [{"messages": []}]


@pytest.mark.asyncio
async def test_empty_peer_inbox_owns_the_optional_slot_after_a_fold(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mail arriving during a post-fold answer still triggers the required continuation."""
    summary = _enable_compaction(stack, monkeypatch)
    note = "Check the appendix"

    async def send_mail() -> None:
        await stack.result("@1", "send", {"to": "reviewer", "text": note})

    async def reject_handoff() -> None:
        msg = "Extra input did not fit"
        raise ContextWindowExceeded(msg, provider="scripted")

    def respond(request: ModelRequest) -> list[ScriptStep]:
        if request.requires_optional_tail:
            return answer("Revised review")
        if not any(is_compaction_summary(message) for message in request.messages):
            return calls(tool_call("get_shared_state", "check"), content="Report entry. " * 1_250)
        if request.optional_tail_id is not None:
            return [Await(reject_handoff)]
        return [Await(send_mail), *answer("Draft review")]

    model = _route_agents(stack, respond)
    args = {"prompt": "Review", "name": "reviewer"}
    assert (await stack.result("@0", "agent", args, {"name": "reviewer"})).endswith("Revised review")

    _, folded, continuation = model.requests
    assert len(summary.requests) == 1
    assert any(is_compaction_summary(message) for message in folded.messages)
    assert folded.optional_tail_id is None
    assert continuation.requires_optional_tail
    assert _delivered_mail(continuation) == [note]
    assert not _unread_texts(stack, "@0", "reviewer")


@pytest.mark.asyncio
async def test_peer_mail_survives_compaction_until_a_request_has_seen_it(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fold earlier deliveries into a summary but keep the new mail verbatim in the next request."""
    summary = _enable_compaction(stack, monkeypatch)

    await stack.result("@0", "send", {"to": "reviewer", "text": "Earlier criteria"})
    generating, resume = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        generating.set()
        await resume.wait()

    first = calls(tool_call("get_shared_state", "check"), content="Report entry. " * 1_250)
    model = stack.child_script([Await(hold), *first], answer("Review complete"))
    args, meta = {"prompt": "Review", "name": "reviewer"}, {"name": "reviewer"}
    await stack.submit("@1", "agent", args, meta)
    try:
        await asyncio.wait_for(generating.wait(), SETTLE_TIMEOUT_SECONDS)
        await stack.result("@2", "send", {"to": "reviewer", "text": "Check the appendix"})
    finally:
        resume.set()
    assert (await stack.result("@1", "agent", args, meta)).endswith("Review complete")

    first, compacted = model.requests
    assert _delivered_mail(first) == ["Earlier criteria"]
    assert any(is_compaction_summary(message) for message in compacted.messages)
    assert _delivered_mail(compacted) == ["Check the appendix"]
    (fold,) = summary.requests
    transcript = "\n".join(message.get_content_string() for message in fold.messages)
    assert "Earlier criteria" in transcript
    assert "Check the appendix" not in transcript


@pytest.mark.asyncio
async def test_a_retried_tool_call_sends_once_and_reads_the_same_messages(stack: WorkflowStack) -> None:
    """A provider retry with the same op_id sends once and reads the exact same message batch."""
    hold = asyncio.Event()
    stack.child_script([Await(hold.wait), *answer("a done")], [Await(hold.wait), *answer("b done")])
    await stack.submit("/0:p0@0", "agent", {"prompt": "a", "name": "a"}, meta={"name": "a"})
    await stack.submit("/0:p1@0", "agent", {"prompt": "b", "name": "b"}, meta={"name": "b"})
    a, b = _ref(stack, "/0:p0@0"), _ref(stack, "/0:p1@0")

    send_op = peer_op_id(a.key, a.generation, "mrun-1", "call-1", "send_peer_message", {"to": "b", "text": "hello"})
    first_send = peers.send(stack.store, stack.run_id, op_id=send_op, sender=a, to="b", text="hello")
    second_send = peers.send(stack.store, stack.run_id, op_id=send_op, sender=a, to="b", text="hello")
    assert first_send == second_send == {"delivered": 1, "held": False}
    assert len(peers.all_messages(stack.store, stack.run_id)) == 1

    read_op1 = peer_op_id(b.key, b.generation, "mrun-2", "call-2", "read_peer_messages", {"wait_seconds": 0})
    read_op2 = peer_op_id(b.key, b.generation, "mrun-2", "call-3", "read_peer_messages", {"wait_seconds": 0})
    first_read = peers.read_call(stack.store, stack.run_id, op_id=read_op1, reader=b, names=("b", "*"))
    assert first_read is not None
    assert peers.read_call(stack.store, stack.run_id, op_id=read_op1, reader=b, names=("b", "*")) == first_read
    assert peers.read_call(stack.store, stack.run_id, op_id=read_op2, reader=b, names=("b", "*")) == {"messages": []}
    assert [m["text"] for m in first_read["messages"]] == ["hello"]

    hold.set()
    await stack.result("/0:p0@0", "agent", {"prompt": "a", "name": "a"}, meta={"name": "a"})
    await stack.result("/0:p1@0", "agent", {"prompt": "b", "name": "b"}, meta={"name": "b"})


@pytest.mark.asyncio
async def test_script_send_is_not_repeated_on_resume_and_inbox_replays(stack: WorkflowStack) -> None:
    """On resume, a cached script send sends nothing and a cached inbox returns its saved list."""
    stack.child_script(
        calls(tool_call("send_peer_message", "c1", to="script", text="ping from worker")),
        answer("worker done"),
    )
    sent = await stack.result("@0", "send", {"to": "worker", "text": "start"})
    assert sent == {"delivered": 0, "held": True}
    assert (
        await stack.result("@1", "agent", {"prompt": "work", "name": "worker"}, meta={"name": "worker"})
        == "worker done"
    )
    msgs = await stack.result("@2", "inbox", {"wait_seconds": 0})
    assert [m["text"] for m in msgs["messages"]] == ["ping from worker"]
    assert len(peers.all_messages(stack.store, stack.run_id)) == 2

    await stack.finish_attempt(result="done")
    await stack.resume(stack.run_id)
    replayed_send = await stack.submit("@0", "send", {"to": "worker", "text": "start"})
    assert replayed_send.cached is True
    assert len(peers.all_messages(stack.store, stack.run_id)) == 2

    replayed_inbox = await stack.submit("@2", "inbox", {"wait_seconds": 0})
    assert replayed_inbox.cached is True
    assert replayed_inbox.result == msgs


@pytest.mark.asyncio
async def test_state_write_is_not_reapplied_on_resume_over_a_newer_value(stack: WorkflowStack) -> None:
    """Replayed state reads, writes, and conflicts return the original results on resume."""
    key = "phase"
    write = {"op": "set_versioned", "key": key, "value": "initial", "expected_version": 0}
    steps = (
        ({"op": "get_versioned", "key": key}, {"found": False, "value": None, "version": 0}),
        (write, {"key": key, "saved": True, "version": 1}),
        (write | {"value": "ignored"}, {"key": key, "saved": False, "conflict": True, "version": 1}),
    )
    for index, (request, expected) in enumerate(steps):
        assert await stack.result(f"@{index}", "state", request) == expected
    stack.child_script(
        calls(tool_call("set_shared_state", "c1", key=key, value="updated")),
        answer("updated"),
    )
    assert (
        await stack.result("@3", "agent", {"prompt": "update", "name": "worker"}, meta={"name": "worker"}) == "updated"
    )

    await stack.finish_attempt(result="done")
    await stack.resume(stack.run_id)
    for index, (request, expected) in enumerate(steps):
        replayed = await stack.submit(f"@{index}", "state", request)
        assert replayed.cached is True
        assert replayed.result == expected
    assert peers.get_state(stack.store, stack.run_id, op_id="final", key=key) == {
        "found": True,
        "value": "updated",
        "version": 2,
    }


@pytest.mark.asyncio
async def test_resume_after_migration_separates_versioned_calls_from_orphaned_receipts(stack: WorkflowStack) -> None:
    """An edited resume cannot inherit a v5 receipt from before the matching node was saved."""
    run_id = stack.run_id
    key = "phase"
    old_read = {"found": True, "value": "earlier"}
    old_write = {"key": key, "saved": True}
    await stack.finish_attempt(error="interrupted")
    with stack.store.write_transaction() as conn:
        conn.execute("ALTER TABLE workflow_state DROP COLUMN version")
        conn.execute("UPDATE workflow_schema SET version = 5")
        conn.execute("INSERT INTO workflow_state VALUES (?, ?, ?)", (run_id, key, '"latest"'))
        conn.executemany(
            "INSERT INTO workflow_peer_calls VALUES (?, ?, ?)",
            [(run_id, f"@{i}:1", json.dumps(result)) for i, result in enumerate((old_read, old_write) * 2)],
        )

    await stack.restart()
    await stack.resume(run_id)
    assert await stack.result("@0", "state", {"op": "get", "key": key}) == old_read
    assert await stack.result("@1", "state", {"op": "set", "key": key, "value": "earlier"}) == old_write
    assert await stack.result("@2", "state", {"op": "get_versioned", "key": key}) == {
        "found": True,
        "value": "latest",
        "version": 1,
    }
    write = {"op": "set_versioned", "key": key, "value": "earlier", "expected_version": 0}
    assert await stack.result("@3", "state", write) == {
        "key": key,
        "saved": False,
        "conflict": True,
        "version": 1,
    }
    assert peers.all_state(stack.store, run_id) == {key: "latest"}


@pytest.mark.asyncio
async def test_waiting_reader_frees_the_only_slot_for_its_sender(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At max_concurrent=1, a reader waiting in read_peer_messages(600) frees its slot so the queued sender runs."""
    monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
    monkeypatch.setattr(agent_nodes, "RECHECK_SECONDS", 0.05)
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=()) as stack:
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start(max_concurrent=1)
        both_submitted = asyncio.Event()

        def _handle(req: ModelRequest) -> list[ScriptStep]:
            prompt = _user_texts(req)[0]
            outs = _tool_outputs(req)
            if prompt == "fe":
                if not outs:
                    return [Await(both_submitted.wait), *calls(tool_call("read_peer_messages", "r1", wait_seconds=600))]
                assert [m["text"] for m in outs[0]["messages"]] == ["contract v1"]
                return answer("frontend got contract")
            if not outs:
                return calls(tool_call("send_peer_message", "s1", to="frontend", text="contract v1"))
            return answer("backend sent contract")

        _route_agents(stack, _handle)
        r_fe = await stack.submit("/0:p0@0", "agent", {"prompt": "fe", "name": "frontend"}, meta={"name": "frontend"})
        r_be = await stack.submit("/0:p1@0", "agent", {"prompt": "be", "name": "backend"}, meta={"name": "backend"})
        assert (r_fe.state, r_be.state) == ("running", "queued")
        both_submitted.set()

        fe_done, be_done = await asyncio.wait_for(
            asyncio.gather(
                stack.result("/0:p0@0", "agent", {"prompt": "fe", "name": "frontend"}, meta={"name": "frontend"}),
                stack.result("/0:p1@0", "agent", {"prompt": "be", "name": "backend"}, meta={"name": "backend"}),
            ),
            timeout=SETTLE_TIMEOUT_SECONDS,
        )
        assert (fe_done, be_done) == ("frontend got contract", "backend sent contract")
        await stack.close()


@pytest.mark.asyncio
async def test_waiting_reader_returns_timeout_note_and_retries_persist_it(stack: WorkflowStack) -> None:
    """A reader whose sender never sends returns the timeout note at wait_seconds (fake clock), persisted under op_id."""
    seen_tool_results: list[dict[str, Any]] = []

    def _handle(request: ModelRequest) -> list[ScriptStep]:
        outs = _tool_outputs(request)
        if not outs:
            return calls(tool_call("read_peer_messages", "r-timeout", wait_seconds=30))
        seen_tool_results.extend(outs)
        return answer("timed-out")

    _route_agents(stack, _handle)
    receipt = await stack.submit("@0", "agent", {"prompt": "wait", "name": "reader"}, meta={"name": "reader"})
    await stack.until(
        lambda: (n := stack.store.get_node(stack.run_id, "@0")) is not None and n.waiting_on == "peer",
    )
    # Before wait_seconds elapses, no deadlock notice fires; advancing fake clock past 30s ends the wait with the note.
    stack.now += 10.0
    async with stack.engine.condition(stack.run_id):
        stack.engine.condition(stack.run_id).notify_all()
    await asyncio.sleep(0.02)
    assert not seen_tool_results

    stack.now += 25.0
    async with stack.engine.condition(stack.run_id):
        stack.engine.condition(stack.run_id).notify_all()
    await stack.until(
        lambda: (n := stack.store.get_node(stack.run_id, "@0")) is not None and n.state is WorkflowNodeState.COMPLETED,
    )
    assert receipt.id == "n1"
    assert seen_tool_results == [{"messages": [], "note": "No message arrived within 30 s."}]

    # Retrying an identical timed-out wait op_id returns the exact persisted outcome including note (Astra round 2 Medium).
    reader = _ref(stack, "@0")
    retry_op = peer_op_id(
        reader.key,
        reader.generation,
        "mrun-retry",
        "call-retry",
        "read_peer_messages",
        {"wait_seconds": 15},
    )
    wait_task = asyncio.create_task(
        interactions_module.wait_for_messages(
            stack.engine,
            stack.run_id,
            reader,
            15.0,
            op_id=retry_op,
            names=("reader", "*"),
        ),
    )
    await asyncio.sleep(0.02)
    stack.now += 20.0
    async with stack.engine.condition(stack.run_id):
        stack.engine.condition(stack.run_id).notify_all()
    first = await asyncio.wait_for(wait_task, timeout=SETTLE_TIMEOUT_SECONDS)
    expected = {"messages": [], "note": "No message arrived within 15 s."}
    assert first == expected
    replayed = await interactions_module.wait_for_messages(
        stack.engine,
        stack.run_id,
        reader,
        15.0,
        op_id=retry_op,
        names=("reader", "*"),
    )
    assert replayed == expected

    # Script inbox(wait_seconds=12) also returns the timeout note when no message arrives.
    inbox_receipt = await stack.submit("@1", "inbox", {"wait_seconds": 12})
    assert inbox_receipt.state is WorkflowNodeState.WAITING
    stack.now += 15.0
    async with stack.engine.condition(stack.run_id):
        stack.engine.condition(stack.run_id).notify_all()
    await stack.until(
        lambda: (n := stack.store.get_node(stack.run_id, "@1")) is not None and n.state is WorkflowNodeState.COMPLETED,
    )
    inbox_node = stack.store.get_node(stack.run_id, "@1")
    assert inbox_node is not None
    assert inbox_node.result == {"messages": [], "note": "No message arrived within 12 s."}


@pytest.mark.asyncio
async def test_rerun_agent_sees_the_messages_its_predecessor_read_and_its_old_unread_messages_are_withdrawn(
    stack: WorkflowStack,
) -> None:
    """A rerun agent starts at cursor 0 (sees predecessor messages) and its old unread sends are withdrawn."""
    # Script sends a message to "a" before "a" starts.
    await stack.result("@0", "send", {"to": "a", "text": "briefing"})
    # Gen 1 of "a" reads "briefing", then sends an unread message to "b", then finishes.
    m1 = stack.child_script(
        calls(tool_call("read_peer_messages", "a-r1", wait_seconds=0)),
        calls(tool_call("send_peer_message", "a-s1", to="b", text="stale from gen1")),
        answer("a done"),
    )
    assert await stack.result("@1", "agent", {"prompt": "a", "name": "a"}, meta={"name": "a"}) == "a done"
    assert any("briefing" in text for text in _user_texts(m1.requests[0]))
    gen1_reads = [o for o in _tool_outputs(m1.requests[-1]) if "messages" in o]
    assert [[m["text"] for m in o["messages"]] for o in gen1_reads] == [[]]

    # Resume and explicitly rerun "a" (n2): its old unread message to "b" must be withdrawn,
    # and gen 2 of "a" must see "briefing" again.
    await stack.finish_attempt(result="r1")
    await stack.resume(stack.run_id, rerun=["n2"])
    m2 = stack.child_script(
        calls(tool_call("read_peer_messages", "a-r2", wait_seconds=0)),
        answer("a done"),
    )
    await stack.submit("@0", "send", {"to": "a", "text": "briefing"})
    assert await stack.result("@1", "agent", {"prompt": "a", "name": "a"}, meta={"name": "a"}) == "a done"
    assert any("briefing" in text for text in _user_texts(m2.requests[0]))
    gen2_reads = [o for o in _tool_outputs(m2.requests[-1]) if "messages" in o]
    assert [[m["text"] for m in o["messages"]] for o in gen2_reads] == [[]]

    # Now "b" starts and reads: it must NOT see "stale from gen1"!
    b_model = stack.child_script(
        calls(tool_call("read_peer_messages", "b-r2", wait_seconds=0)),
        answer("b done"),
    )
    await stack.result("@2", "agent", {"prompt": "b", "name": "b"}, meta={"name": "b"})
    b_tool_outputs = [
        json.loads(m.content)
        for req in b_model.requests
        for m in req.messages
        if m.role == "tool" and isinstance(m.content, str)
    ]
    assert not any(_delivered_mail(req) for req in b_model.requests)
    assert b_tool_outputs == [{"messages": []}]


@pytest.mark.asyncio
async def test_two_agents_sharing_a_name_each_get_a_copy_and_star_reaches_all_unfinished(stack: WorkflowStack) -> None:
    """Two agents sharing a name each receive a copy; '*' reaches every unfinished agent other than sender."""
    hold = asyncio.Event()
    stack.child_script(
        [Await(hold.wait), *answer("r1")],
        [Await(hold.wait), *answer("r2")],
        [Await(hold.wait), *answer("lead")],
    )
    await stack.submit("/0:p0@0", "agent", {"prompt": "r1", "name": "reviewer"}, meta={"name": "reviewer"})
    await stack.submit("/0:p1@0", "agent", {"prompt": "r2", "name": "reviewer"}, meta={"name": "reviewer"})
    await stack.submit("/0:p2@0", "agent", {"prompt": "lead", "name": "lead"}, meta={"name": "lead"})
    r1, r2, lead = _ref(stack, "/0:p0@0"), _ref(stack, "/0:p1@0"), _ref(stack, "/0:p2@0")

    assert peers.send(stack.store, stack.run_id, op_id="s1", sender=lead, to="reviewer", text="check diff") == {
        "delivered": 2,
        "held": False,
    }
    assert peers.send(stack.store, stack.run_id, op_id="s2", sender=lead, to="*", text="all hands") == {
        "delivered": 2,
        "held": False,
    }
    rd1 = peers.read_call(stack.store, stack.run_id, op_id="rd1", reader=r1, names=("reviewer", "*"))
    rd2 = peers.read_call(stack.store, stack.run_id, op_id="rd2", reader=r2, names=("reviewer", "*"))
    assert rd1 is not None
    assert rd2 is not None
    assert [m["text"] for m in rd1["messages"]] == ["check diff", "all hands"]
    assert [m["text"] for m in rd2["messages"]] == ["check diff", "all hands"]
    # Sender does not receive its own broadcast.
    assert peers.read_call(stack.store, stack.run_id, op_id="rd3", reader=lead, names=("lead", "*")) == {
        "messages": [],
    }

    hold.set()
    for key, name in (("/0:p0@0", "reviewer"), ("/0:p1@0", "reviewer"), ("/0:p2@0", "lead")):
        await stack.result(key, "agent", {"prompt": name, "name": name}, meta={"name": name})


@pytest.mark.asyncio
async def test_message_to_a_finished_agent_is_refused_with_the_hint(stack: WorkflowStack) -> None:
    """Sending to a name whose agents have all finished fails with the spec spawn() hint."""
    stack.child_script(answer("critic done"))
    assert (
        await stack.result("@0", "agent", {"prompt": "critique", "name": "critic"}, meta={"name": "critic"})
        == "critic done"
    )

    expected = "'critic' has finished and will not read this. Use spawn() to keep an agent you want to talk to."
    with pytest.raises(PeerUnreachableError, match=r"'critic' has finished and will not read this\. Use spawn\(\)"):
        peers.send(
            stack.store,
            stack.run_id,
            op_id="s-dead",
            sender=NodeRef(key="@1", generation=1, name="script"),
            to="critic",
            text="hello?",
        )

    # Through script send() node too: node fails with the exact hint.
    with pytest.raises(NodeFailed) as exc_info:
        await stack.result("@1", "send", {"to": "critic", "text": "hello?"})
    assert exc_info.value.receipt.error is not None
    assert exc_info.value.receipt.error["message"] == expected


@pytest.mark.asyncio
async def test_session_gets_queued_messages_in_front_of_its_next_turn(stack: WorkflowStack) -> None:
    """The first request reads the new session inbox; a follow-up shares the cursor seeded between turns."""
    model = stack.child_script(
        answer("turn 1 done"),
        calls(tool_call("read_peer_messages", "check")),
        answer("turn 2 done"),
    )
    meta = {"name": "dev"}
    await stack.result("@0", "session", {"name": "dev"}, meta)
    await stack.result("@1", "send", {"to": "*", "text": "Initial context"})
    assert await stack.result("@2", "turn", {"session": "@0", "turn": 1, "message": "Step one"}, meta) == "turn 1 done"
    assert sum("Initial context" in text for text in _user_texts(model.requests[0])) == 1

    res = await stack.result("@3", "send", {"to": "dev", "text": "Watch out for edge case"})
    assert res == {"delivered": 1, "held": False}
    await stack.result("@4", "send", {"to": "dev", "text": "Also add tests"})
    assert await stack.result("@5", "turn", {"session": "@0", "turn": 2, "message": "Step two"}, meta) == "turn 2 done"

    second_turn = _user_texts(model.requests[1])
    assert second_turn[-1].startswith(
        "Messages received since your last turn:\nscript: Watch out for edge case\nscript: Also add tests\n\nStep two",
    )
    assert sum("Watch out for edge case" in text for text in second_turn) == 1
    assert _tool_outputs(model.requests[-1])[-1] == {"messages": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow_database", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("delivery", ["automatic", "explicit", "between-turns"])
async def test_owner_steering_uses_script_inbox_not_peer_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow_database: ResolvedStoreDatabase,
    delivery: str,
) -> None:
    """Peers named script advance only over ordinary mail; the real script still sees owner steering."""
    with workflow_stack(tmp_path, database=workflow_database, extra_tools=("workflow",), require_approval=()) as stack:
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        try:
            await _read_with_script_name(stack, delivery)
        finally:
            await stack.close()


async def _read_with_script_name(stack: WorkflowStack, delivery: str) -> None:
    generating, continue_read = asyncio.Event(), asyncio.Event()
    model = stack.child_script(answer("done"))
    named = {"name": "script"}
    if delivery == "explicit":

        async def hold() -> None:
            generating.set()
            await continue_read.wait()

        model = stack.child_script([Await(hold), *calls(tool_call("read_peer_messages", "read"))], answer("done"))
        await stack.submit("@0", "agent", {"prompt": "Read your inbox", **named}, named)
        await asyncio.wait_for(generating.wait(), SETTLE_TIMEOUT_SECONDS)
    elif delivery == "between-turns":
        model = stack.child_script(answer("first"), answer("done"))
        await stack.result("@0", "session", named, named)
        await stack.result("@1", "turn", {"session": "@0", "turn": 1, "message": "First turn"}, named)

    await stack.call("workflow_write", action="steer", run_id=stack.run_id, message="owner steering")
    await asyncio.to_thread(
        peers.send,
        stack.store,
        stack.run_id,
        op_id="peer-to-script",
        sender=NodeRef("!peer", 1, "peer"),
        to="script",
        text="ordinary mail",
    )
    if delivery == "between-turns":
        key = "@2"
        await stack.result(key, "turn", {"session": "@0", "turn": 2, "message": "Read your inbox"}, named)
        received = _user_texts(model.requests[-1])[-1]
    else:
        key = "@0"
        continue_read.set()
        await stack.result(key, "agent", {"prompt": "Read your inbox", **named}, named)
        received = (
            str(_tool_outputs(model.requests[-1]))
            if delivery == "explicit"
            else str(_delivered_mail(model.requests[0]))
        )
    assert "ordinary mail" in received
    assert "owner steering" not in received
    assert not any(
        "owner steering" in str(message.content) for request in model.requests for message in request.messages
    )
    assert _unread_texts(stack, key, "script") == []
    inbox = await stack.result("@3", "inbox", {"wait_seconds": 0})
    assert [(m["text"], m.get("origin")) for m in inbox["messages"]] == [
        ("owner steering", "owner"),
        ("ordinary mail", None),
    ]
    assert await stack.result("@4", "inbox", {"wait_seconds": 0}) == {"messages": []}


@pytest.mark.asyncio
async def test_peer_tools_reach_only_the_childs_own_run(stack: WorkflowStack) -> None:
    """A child of another workflow run resolves only its own run and cannot read this run state or messages."""
    await stack.result("@0", "state", {"op": "set", "key": "secret", "value": "run1-only"})
    run1_id = stack.run_id

    run2 = await stack.start()
    assert run2.run_id != run1_id
    model = stack.child_script(
        calls(tool_call("get_shared_state", "g1")),
        answer("checked"),
    )
    assert await stack.result("@0", "agent", {"prompt": "read state", "name": "spy"}, meta={"name": "spy"}) == "checked"
    assert _tool_outputs(model.requests[-1]) == [{}]


@pytest.mark.asyncio
async def test_child_tools_expose_versioned_shared_state(stack: WorkflowStack) -> None:
    """An actual child can read a version, update it, and observe a stale-write conflict."""
    key = "status"
    model = stack.child_script(
        calls(tool_call("get_shared_state", "read-missing", key=key)),
        calls(tool_call("set_shared_state", "create", key=key, value="draft", expected_version=0)),
        calls(tool_call("get_shared_state", "read-draft", key=key)),
        calls(tool_call("set_shared_state", "publish", key=key, value="ready", expected_version=1)),
        calls(tool_call("set_shared_state", "stale", key=key, value="outdated", expected_version=1)),
        calls(tool_call("get_shared_state", "read-all")),
        answer("done"),
    )
    assert await stack.result("@0", "agent", {"prompt": "Update the status"}) == "done"
    assert _tool_outputs(model.requests[-1]) == [
        {"key": key, "found": False, "value": None, "version": 0},
        {"key": key, "saved": True, "version": 1},
        {"key": key, "found": True, "value": "draft", "version": 1},
        {"key": key, "saved": True, "version": 2},
        {"key": key, "saved": False, "conflict": True, "version": 2},
        {key: "ready"},
    ]


@pytest.mark.asyncio
async def test_workflow_children_get_the_peer_tools_and_other_children_do_not(stack: WorkflowStack) -> None:
    """Workflow children receive workflow_peers automatically; plain subagents and top-level agents do not."""
    config, paths = stack.context.config, stack.context.runtime_paths
    plugins = config_plugins(config, paths)
    owner = stack.context.execution_identity

    turn_model = resolve_turn_model(config, paths, ModelScope(entity="watcher"), None)
    provider = ScriptedModel([])

    # Top-level agent: no workflow_peers.
    top_build = create_agent(
        "watcher",
        config,
        paths,
        execution_identity=owner,
        plugins=plugins,
        knowledge=None,
        model=turn_model,
        provider=provider,
    )
    top_names = {fn.name for tk in top_build.spec.toolkits for fn in tk.functions}
    assert "send_peer_message" not in top_names

    # Plain subagent (workflow_run_id is None): no workflow_peers.
    plain_child = prepare_child_turn(
        "watcher",
        "watcher",
        "plain task",
        owner=owner,
        config=config,
        runtime_paths=paths,
        depth=0,
        budget_monitor=None,
        model=None,
        agent_mode="standard",
        previous=None,
        persona=None,
    )
    token = _CHILD_RUN.set(ChildRunObservation(child=plain_child, audit=None))
    try:
        plain_build = create_agent(
            "watcher",
            config,
            paths,
            execution_identity=owner,
            plugins=plugins,
            knowledge=None,
            model=turn_model,
            provider=provider,
            delegation_depth=1,
        )
    finally:
        _CHILD_RUN.reset(token)
    plain_names = {fn.name for tk in plain_build.spec.toolkits for fn in tk.functions}
    assert "send_peer_message" not in plain_names

    # Workflow child (workflow_run_id is set): gets workflow_peers!
    wf_child = prepare_child_turn(
        "watcher",
        "watcher",
        "wf task",
        owner=owner,
        config=config,
        runtime_paths=paths,
        depth=0,
        budget_monitor=None,
        model=None,
        agent_mode="standard",
        previous=None,
        persona=None,
    )
    wf_child.workflow_run_id, wf_child.workflow_node_key, wf_child.workflow_generation = stack.run_id, "@0", 1
    token = _CHILD_RUN.set(ChildRunObservation(child=wf_child, audit=None))
    try:
        wf_build = create_agent(
            "watcher",
            config,
            paths,
            execution_identity=owner,
            plugins=plugins,
            knowledge=None,
            model=turn_model,
            provider=provider,
            delegation_depth=1,
        )
    finally:
        _CHILD_RUN.reset(token)
    wf_names = {fn.name for tk in wf_build.spec.toolkits for fn in tk.functions}
    assert {
        "send_peer_message",
        "read_peer_messages",
        "list_peers",
        "get_shared_state",
        "set_shared_state",
    } <= wf_names


@pytest.mark.asyncio
async def test_message_edges_carry_counts_and_the_full_history_is_owner_checked(stack: WorkflowStack) -> None:
    """Frames and cards carry redacted bounded message previews and never shared_state; workflow(action="get", ..., messages=True) is owner-checked."""
    views = stack.show()
    payload_text = "contract api_key=sk-inventedinventedinvented1234 " + "p" * 240
    secret_state = {"token": "SUPER-SECRET-STATE-VALUE"}
    started, hold = asyncio.Event(), asyncio.Event()

    async def wait_for_mail() -> None:
        started.set()
        await hold.wait()

    def _handle(req: ModelRequest) -> list[ScriptStep]:
        if _user_texts(req)[0] == "fe":
            if not _delivered_mail(req):
                return [Await(wait_for_mail), *answer("fe started")]
            return answer("fe done")
        if not _tool_outputs(req):
            return [
                Await(started.wait),
                *calls(
                    tool_call("send_peer_message", "s1", to="frontend", text=payload_text),
                    tool_call("send_peer_message", "s2", to="frontend", text="second message"),
                    tool_call("set_shared_state", "st1", key="contract", value=secret_state),
                ),
            ]
        return answer("be done")

    _route_agents(stack, _handle)
    await stack.submit("/0:p0@0", "agent", {"prompt": "be", "name": "backend"}, meta={"name": "backend"})
    await stack.submit("/0:p1@0", "agent", {"prompt": "fe", "name": "frontend"}, meta={"name": "frontend"})
    assert (
        await stack.result("/0:p0@0", "agent", {"prompt": "be", "name": "backend"}, meta={"name": "backend"})
        == "be done"
    )
    hold.set()
    assert (
        await stack.result("/0:p1@0", "agent", {"prompt": "fe", "name": "frontend"}, meta={"name": "frontend"})
        == "fe done"
    )
    await stack.finish_attempt(result="all done")
    await views.show(stack.run_id)

    assert stack.room is not None
    # Room events/cards must redact credentials, bound preview length, and NEVER leak shared_state.
    raw_room = json.dumps(stack.room.events) + json.dumps(stack.room.sent)
    assert "sk-invented" not in raw_room
    assert "SUPER-SECRET-STATE-VALUE" not in raw_room
    built = views._build(stack.run_id)
    assert built is not None
    _run, _nodes, _usage, graph, _show_status = built
    assert graph.edges == [{"from": "n1", "to": "n2", "kind": "message", "count": 2}]
    assert len(graph.messages) == 2
    for preview in graph.messages:
        assert (preview["from"], preview["from_name"], preview["to"], preview["to_name"]) == (
            "n1",
            "backend",
            "n2",
            "frontend",
        )
        assert isinstance(preview["seq"], int)
        assert isinstance(preview["sent_at"], int)
        assert "sk-invented" not in preview["text"]
        assert len(preview["text"]) <= 200
    assert [preview["seq"] for preview in graph.messages] == [1, 2]
    assert "second message" in {preview["text"] for preview in graph.messages}
    assert any(preview["text"].startswith("contract ") for preview in graph.messages)

    # workflow(action="get", ..., messages=True) returns full uncapped text and state to owner.
    tools = WorkflowTools()
    with tool_runtime_context(stack.context):
        without_msgs = json.loads(await tools.workflow_read("get", run_id=stack.run_id))
        assert "messages" not in without_msgs
        assert "shared_state" not in without_msgs
        with_msgs = json.loads(await tools.workflow_read("get", run_id=stack.run_id, messages=True))
    assert {m["text"] for m in with_msgs["messages"]} == {payload_text, "second message"}
    assert len(with_msgs["messages"]) == 2
    assert with_msgs["shared_state"] == {"contract": secret_state}

    # Another requester gets WorkflowRunNotFoundError (reads as unknown).
    other = stack.context.__class__(**{**stack.context.__dict__, "requester_id": "@mallory:example.test"})
    with tool_runtime_context(other), pytest.raises(WorkflowRunNotFoundError):
        await tools.workflow_read("get", run_id=stack.run_id, messages=True)


@pytest.mark.asyncio
async def test_reused_call_id_in_a_continued_turn_or_with_other_arguments_is_a_new_operation(
    stack: WorkflowStack,
) -> None:
    """Reusing tool_call_id under a different model run ID or different arguments creates a distinct op_id."""
    op_a = peer_op_id("@0", 1, "model-run-1", "call-1", "send_peer_message", {"to": "b", "text": "one"})
    op_continued = peer_op_id("@0", 1, "model-run-2", "call-1", "send_peer_message", {"to": "b", "text": "one"})
    op_other_args = peer_op_id("@0", 1, "model-run-1", "call-1", "send_peer_message", {"to": "b", "text": "two"})
    assert len({op_a, op_continued, op_other_args}) == 3

    sender = NodeRef(key="@0", generation=1, name="a")
    peers.send(stack.store, stack.run_id, op_id=op_a, sender=sender, to="b", text="one")
    peers.send(stack.store, stack.run_id, op_id=op_continued, sender=sender, to="b", text="one")
    peers.send(stack.store, stack.run_id, op_id=op_other_args, sender=sender, to="b", text="two")
    assert [m["text"] for m in peers.all_messages(stack.store, stack.run_id)] == ["one", "one", "two"]


@pytest.mark.skipif(sys.platform != "linux", reason="Local workflow runs are Linux only.")
@pytest.mark.asyncio
async def test_sender_lane_not_yet_started_is_not_a_deadlock(local_stack: LocalWorkflowStack) -> None:
    """Real SDK foreach(..., max_concurrent=1): reader waits before sender lane submits; no false deadlock."""
    script = """\
from mindroom.workflow import agent, foreach


def run_role(role):
    if role == "reader":
        return agent("wait for contract", name="reader")
    return agent("send contract", name="sender")


def main(args):
    return foreach(["reader", "sender"], run_role, max_concurrent=1)
"""
    got_messages: list[dict[str, Any]] = []

    def _handle(req: ModelRequest) -> list[ScriptStep]:
        prompt = _user_texts(req)[0]
        outs = _tool_outputs(req)
        if "wait for contract" in prompt:
            if not outs:
                return calls(tool_call("read_peer_messages", "r1", wait_seconds=600))
            got_messages.extend(outs)
            return answer("reader done")
        if not outs:
            return calls(tool_call("send_peer_message", "s1", to="reader", text="from-sender"))
        return answer("sender done")

    _route_agents(local_stack, _handle)
    run = await local_stack.start(source=script, max_concurrent=1)
    await asyncio.wait_for(
        local_stack.until(lambda: local_stack.store.get_run(run.run_id).state is WorkflowRunState.COMPLETED),
        timeout=SETTLE_TIMEOUT_SECONDS,
    )
    ended = local_stack.store.get_run(run.run_id)
    assert ended.result == ["reader done", "sender done"]
    assert len(got_messages) == 1
    assert "note" not in got_messages[0]
    assert [m["text"] for m in got_messages[0]["messages"]] == ["from-sender"]


@pytest.mark.asyncio
async def test_oversized_text_is_refused_with_the_file_hint(stack: WorkflowStack) -> None:
    """A message or state value over 1 MiB is refused with the workspace-file hint."""
    big = "x" * (1024 * 1024 + 1)
    sender = NodeRef(key="@0", generation=1, name="a")
    with pytest.raises(
        PeerTooLargeError,
        match=r"Too large \(1,048,577 bytes, limit 1 MiB\)\. Write it to a workspace file and send the path\.",
    ):
        peers.send(stack.store, stack.run_id, op_id="big-msg", sender=sender, to="b", text=big)

    with pytest.raises(
        PeerTooLargeError,
        match=r"Too large \(.*bytes, limit 1 MiB\)\. Write it to a workspace file and send the path\.",
    ):
        peers.set_state(stack.store, stack.run_id, op_id="big-state", key="k", value=big)


@pytest.mark.asyncio
async def test_prune_removes_peer_tables(stack: WorkflowStack) -> None:
    """Pruning an old finished run deletes its rows in all four peer tables."""
    sender = NodeRef(key="@0", generation=1, name="a")
    reader = NodeRef(key="@1", generation=1, name="b")
    peers.send(stack.store, stack.run_id, op_id="p1", sender=sender, to="b", text="hi")
    peers.read_call(stack.store, stack.run_id, op_id="p2", reader=reader, names=("b", "*"))
    peers.set_state(stack.store, stack.run_id, op_id="p3", key="k", value=1)

    old_time = (datetime.now(UTC) - timedelta(days=40)).isoformat()
    cutoff = (datetime.now(UTC) - timedelta(days=30)).isoformat()
    set_run(stack.store, stack.run_id, state=WorkflowRunState.COMPLETED, finished_at=old_time)
    assert stack.store.prune(cutoff, held=set()) == 1

    with closing(sqlite3.connect(stack.store.database_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM workflow_messages").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM workflow_cursors").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM workflow_state").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM workflow_peer_calls").fetchone()[0] == 0


@pytest.mark.asyncio
async def test_woken_peer_waiting_for_slot_or_unread_message_is_not_deadlock(stack: WorkflowStack) -> None:
    """Ping-pong between two peers at max_concurrent=1 never falsely triggers deadlock when the reader starts first."""
    set_run(stack.store, stack.run_id, max_concurrent=1)
    both_submitted = asyncio.Event()
    got_backend: list[dict[str, Any]] = []
    got_frontend: list[dict[str, Any]] = []

    def _handle(req: ModelRequest) -> list[ScriptStep]:
        prompt = _user_texts(req)[0]
        outs = _tool_outputs(req)
        if prompt == "frontend":
            if len(outs) == 0:
                return [Await(both_submitted.wait), *calls(tool_call("read_peer_messages", "f1", wait_seconds=600))]
            got_frontend.append(outs[0])
            if len(outs) == 1:
                return calls(tool_call("send_peer_message", "f2", to="backend", text="ack"))
            return answer("fe-done")
        if len(outs) == 0:
            return calls(tool_call("send_peer_message", "b1", to="frontend", text="proposal"))
        if len(outs) == 1:
            return calls(tool_call("read_peer_messages", "b2", wait_seconds=600))
        got_backend.append(outs[1])
        return answer("be-done")

    _route_agents(stack, _handle)
    # Submit frontend FIRST (holds the sole slot), then backend (queued); once frontend waits, backend sends and
    # immediately waits before frontend finishes reacquiring the slot.
    r_fe = await stack.submit("/0:p0@0", "agent", {"prompt": "frontend", "name": "frontend"}, meta={"name": "frontend"})
    r_be = await stack.submit("/0:p1@0", "agent", {"prompt": "backend", "name": "backend"}, meta={"name": "backend"})
    assert (r_fe.state, r_be.state) == ("running", "queued")
    both_submitted.set()

    fe_done, be_done = await asyncio.wait_for(
        asyncio.gather(
            stack.result("/0:p0@0", "agent", {"prompt": "frontend", "name": "frontend"}, meta={"name": "frontend"}),
            stack.result("/0:p1@0", "agent", {"prompt": "backend", "name": "backend"}, meta={"name": "backend"}),
        ),
        timeout=SETTLE_TIMEOUT_SECONDS,
    )
    assert (fe_done, be_done) == ("fe-done", "be-done")
    assert [m["text"] for m in got_frontend[0]["messages"]] == ["proposal"]
    assert "note" not in got_frontend[0]
    assert [m["text"] for m in got_backend[0]["messages"]] == ["ack"]
    assert "note" not in got_backend[0]


@pytest.mark.skipif(sys.platform != "linux", reason="Local workflow runs are Linux only.")
@pytest.mark.asyncio
@pytest.mark.parametrize("pause", [0.0, 0.3])
async def test_real_sdk_script_sends_after_agent_finishes_no_false_deadlock(
    local_stack: LocalWorkflowStack,
    pause: float,
) -> None:
    """Opus B1: a script lane finishing agent() and then calling send() does not falsely deadlock a waiting peer."""
    seen: list[dict[str, Any]] = []
    b_started = asyncio.Event()

    def _handle(req: ModelRequest) -> list[ScriptStep]:
        prompt = _user_texts(req)[0]
        outs = _tool_outputs(req)
        if prompt == "quick a":
            return [Await(b_started.wait), *answer("a-done")]
        if not outs:
            b_started.set()  # B has already staged its empty inbox for this request.
            return calls(tool_call("read_peer_messages", "r1", wait_seconds=600))
        seen.append(outs[0])
        return answer("b-done")

    _route_agents(local_stack, _handle)
    script = (
        "import time\n"
        "from mindroom.workflow import agent, parallel, send\n"
        "def lane_a():\n"
        "    r = agent('quick a', name='a')\n"
        f"    time.sleep({pause})\n"
        "    send('b', 'hi from script')\n"
        "    return r\n"
        "def main(args):\n"
        "    return parallel([lane_a, lambda: agent('wait b', name='b')])\n"
    )
    run = await local_stack.start(source=script)
    await asyncio.wait_for(
        local_stack.until(lambda: local_stack.store.get_run(run.run_id).state in TERMINAL_RUN_STATES),
        timeout=SETTLE_TIMEOUT_SECONDS,
    )
    ended = local_stack.store.get_run(run.run_id)
    assert ended.state is WorkflowRunState.COMPLETED, ended.error
    assert len(seen) == 1
    assert "note" not in seen[0], seen
    assert [m["text"] for m in seen[0]["messages"]] == ["hi from script"]


@pytest.mark.skipif(sys.platform != "linux", reason="Local workflow runs are Linux only.")
@pytest.mark.asyncio
async def test_nested_foreach_reader_releases_outer_slot_for_sender(local_stack: LocalWorkflowStack) -> None:
    """Astra blocker 3: a nested foreach whose reader parks on peer releases the outer max_concurrent=1 slot."""
    got: list[dict[str, Any]] = []

    def _handle(req: ModelRequest) -> list[ScriptStep]:
        outs = _tool_outputs(req)
        if not outs:
            return calls(tool_call("read_peer_messages", "r1", wait_seconds=600))
        got.append(outs[0])
        return answer("read-ok")

    _route_agents(local_stack, _handle)
    script = (
        "from mindroom.workflow import agent, foreach, send\n"
        "def role(kind):\n"
        "    if kind == 'read':\n"
        "        return foreach([1], lambda _: agent('wait', name='reader'))[0]\n"
        "    send('reader', 'go')\n"
        "    return 'sent'\n"
        "def main(args):\n"
        "    return foreach(['read', 'send'], role, max_concurrent=1)\n"
    )
    run = await local_stack.start(source=script, max_concurrent=1)
    await asyncio.wait_for(
        local_stack.until(lambda: local_stack.store.get_run(run.run_id).state in TERMINAL_RUN_STATES),
        timeout=SETTLE_TIMEOUT_SECONDS,
    )
    ended = local_stack.store.get_run(run.run_id)
    assert ended.state is WorkflowRunState.COMPLETED, ended.error
    assert ended.result == ["read-ok", "sent"]
    assert len(got) == 1
    assert "note" not in got[0]
    assert [m["text"] for m in got[0]["messages"]] == ["go"]


@pytest.mark.asyncio
async def test_opening_pre_peer_v1_store_adds_peer_tables_idempotently(stack: WorkflowStack) -> None:
    """Astra blocker 1: opening a v1 store without the 4 peer tables adds them so viewing a plain run's graph and sending work."""
    _route_agents(stack, lambda _req: answer("plain-ok"))
    assert await stack.result("@0", "agent", {"prompt": "hi", "name": "solo"}, meta={"name": "solo"}) == "plain-ok"
    await stack.finish_attempt(result="done")
    db_path = stack.store.database_path

    # Simulate a DB created by an earlier v1 build (no peer tables, schema version still 1).
    with closing(sqlite3.connect(db_path)) as conn:
        for table in ("workflow_messages", "workflow_cursors", "workflow_state", "workflow_peer_calls"):
            conn.execute(f"DROP TABLE {table}")
        conn.commit()

    reopened = WorkflowRunStore(db_path)
    nodes = reopened.nodes(stack.run_id, light=True)
    graph = graph_rows(
        nodes,
        reopened.usage_summary(stack.run_id).by_node,
        peers.message_edges(reopened, stack.run_id, nodes),
        reopened.log(stack.run_id, 50),
    )
    assert graph.edges == []
    assert any(row["label"] for row in graph.nodes)
    sent = peers.send(
        reopened,
        stack.run_id,
        op_id="post-upgrade",
        sender=NodeRef("@s", 1, "script"),
        to="future",
        text="hi",
    )
    assert sent == {
        "delivered": 0,
        "held": True,
    }
    with closing(sqlite3.connect(db_path)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"workflow_messages", "workflow_cursors", "workflow_state", "workflow_peer_calls"} <= tables


@pytest.mark.asyncio
async def test_session_turn_rerun_preserves_consumed_between_turn_mail(stack: WorkflowStack) -> None:
    """Astra blocker 4: rerunning turn 2 keeps the between-turn mail batch and replays it in later transcripts."""
    prompts_seen: list[str] = []

    def _handle(req: ModelRequest) -> list[ScriptStep]:
        prompts_seen.append(_user_texts(req)[-1])
        return answer(f"reply-{len(prompts_seen)}")

    _route_agents(stack, _handle)
    await stack.result("@0", "session", {"name": "coder"}, meta={"name": "coder"})
    assert await stack.result("@1", "turn", {"session": "@0", "turn": 1, "message": "one"}) == "reply-1"
    await stack.result("@2", "send", {"to": "coder", "text": "use format v2"})
    assert await stack.result("@3", "turn", {"session": "@0", "turn": 2, "message": "two"}) == "reply-2"
    assert "use format v2" in prompts_seen[-1]

    # Finish attempt 1, then resume with only turn 2 in rerun.
    turn2_node = stack.store.get_node(stack.run_id, "@3")
    assert turn2_node is not None
    await stack.finish_attempt(result="done-1")
    await stack.resume(stack.run_id, rerun=[f"n{turn2_node.seq}"])

    await stack.result("@0", "session", {"name": "coder"}, meta={"name": "coder"})
    assert await stack.result("@1", "turn", {"session": "@0", "turn": 1, "message": "one"}) == "reply-1"
    await stack.result("@2", "send", {"to": "coder", "text": "use format v2"})
    assert await stack.result("@3", "turn", {"session": "@0", "turn": 2, "message": "two"}) == "reply-3"
    assert "use format v2" in prompts_seen[-1]
    assert "Earlier conversation:" in prompts_seen[-1]


@pytest.mark.asyncio
async def test_star_broadcast_freezes_recipients_at_send_time(stack: WorkflowStack) -> None:
    """Astra Medium: '*' delivers and draws edges only to peers live at send time, never finished or later peers."""
    gate_live = asyncio.Event()
    gate_later = asyncio.Event()

    def _handle(req: ModelRequest) -> list[ScriptStep]:
        p = _user_texts(req)[0]
        if p == "done":
            return answer("done-ok")
        if p == "live":
            return [Await(gate_live.wait), *answer("live-ok")]
        return [Await(gate_later.wait), *answer("later-ok")]

    _route_agents(stack, _handle)
    assert (
        await stack.result("/0:p0@0", "agent", {"prompt": "done", "name": "done"}, meta={"name": "done"}) == "done-ok"
    )
    await stack.submit("/0:p1@0", "agent", {"prompt": "live", "name": "live"}, meta={"name": "live"})
    await stack.until(lambda: stack.store.get_node(stack.run_id, "/0:p1@0") is not None)

    sender = NodeRef(key="@send", generation=1, name="script")
    # Put a real send node so message_edges has a sender id.
    receipt = await stack.result("@5", "send", {"to": "*", "text": "freeze-check"})
    assert receipt == {"delivered": 1, "held": False}
    # Also test held named delivery still works alongside frozen '*'.
    assert peers.send(stack.store, stack.run_id, op_id="named-hold", sender=sender, to="later", text="for-later") == {
        "delivered": 0,
        "held": True,
    }

    # Start 'later' AFTER the '*' broadcast.
    await stack.submit("/0:p2@0", "agent", {"prompt": "later", "name": "later"}, meta={"name": "later"})
    await stack.until(lambda: stack.store.get_node(stack.run_id, "/0:p2@0") is not None)

    live_msgs = peers.read_call(
        stack.store,
        stack.run_id,
        op_id="r-live",
        reader=_ref(stack, "/0:p1@0"),
        names=("live", "*"),
    )
    later_msgs = peers.read_call(
        stack.store,
        stack.run_id,
        op_id="r-later",
        reader=_ref(stack, "/0:p2@0"),
        names=("later", "*"),
    )
    assert live_msgs is not None
    assert later_msgs is not None
    assert [m["text"] for m in live_msgs["messages"]] == ["freeze-check"]
    assert [m["text"] for m in later_msgs["messages"]] == ["for-later"]

    send_node = stack.store.get_node(stack.run_id, "@5")
    live_node = stack.store.get_node(stack.run_id, "/0:p1@0")
    assert send_node is not None
    assert live_node is not None
    edges = peers.message_edges(stack.store, stack.run_id, stack.store.nodes(stack.run_id))
    assert [(f, t, c) for f, t, c in edges if f == f"n{send_node.seq}"] == [
        (f"n{send_node.seq}", f"n{live_node.seq}", 1),
    ]

    gate_live.set()
    gate_later.set()
    await stack.result("/0:p1@0", "agent", {"prompt": "live", "name": "live"}, meta={"name": "live"})
    await stack.result("/0:p2@0", "agent", {"prompt": "later", "name": "later"}, meta={"name": "later"})


@pytest.mark.asyncio
async def test_blind_authoring_harness_smoke_without_live_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The harness gives authors the tool description and workflow help, then checks for peer exchange."""
    slot_dir = tmp_path / "slot-9"
    storage_dir = slot_dir / "storage"
    (storage_dir / "agents" / "helper" / "workspace").mkdir(parents=True)
    (slot_dir / "config.yaml").write_text(
        """models:
  default:
    provider: anthropic
    id: claude-test
agents:
  helper:
    display_name: Helper
    role: Helper agent
    model: default
    rooms: ["!lobby:test"]
    tools: [workflow]
  deckhand:
    display_name: Deckhand
    role: Peer agent
    model: default
    rooms: ["!lobby:test"]
""",
        encoding="utf-8",
    )
    deployment = Deployment(
        slot=9,
        live={
            "homeserver": "http://127.0.0.1:8008",
            "lobby": {"roomId": "!lobby:test"},
            "userId": "@u:test",
            "accessToken": "tok",
        },
        directory=slot_dir,
    )

    config, runtime_paths, guide = await blind_authoring._load_authoring_guide(deployment)
    assert "MindRoom calls main(args)." in guide
    assert "send(to, text)" in guide
    assert "read_peer_messages" in guide
    assert "Models: default (claude-test) [self-copy default]: unknown ctx, unknown rates." in guide
    assert "Agents you can run with agent_name=: deckhand." in guide

    class _FakeProvider:
        async def stream(self, request: ModelRequest) -> AsyncIterator[TurnCompleted]:
            assert guide in str(request.messages[-1].content)
            yield TurnCompleted(
                message=Message(
                    role="assistant",
                    content="```python\nfrom mindroom.workflow import agent\ndef main(args):\n    return 'ok'\n```",
                ),
            )

    monkeypatch.setattr(blind_authoring, "build_model_provider", lambda *_a, **_kw: _FakeProvider())
    negotiate = next(t for t in blind_authoring.TASKS if t.name == "negotiate")
    script = await blind_authoring._author_script(config, runtime_paths, guide, "default", negotiate)
    assert script.startswith("from mindroom.workflow import agent")

    # Exercise _start_with_args with a real SQLite store containing the marked source + peer messages + contract state.
    db_path = storage_dir / "workflow_runs" / "workflow_runs.sqlite3"
    store = WorkflowRunStore(db_path)
    run_id = new_workflow_run_id()
    marker = "blind_negotiate_abcd"

    def _fake_ask(text: str, _dev: Path | None) -> str:
        written = (deployment.workspace / f"blind_{marker}.py").read_text(encoding="utf-8")
        assert f"# blind_token={marker}\n" in written
        assert f'path="blind_{marker}.py"' in text
        store.reserve_run(
            WorkflowRun(
                run_id=run_id,
                agent_name="helper",
                owner_user_id="@u:test",
                room_id="!lobby:test",
                thread_root_event_id=None,
                execution_identity={},
                persona=None,
                title=None,
                source=written,
                source_digest=hashlib.sha256(written.encode()).hexdigest(),
                args=negotiate.args,
                max_concurrent=4,
                max_cost_usd=None,
                resource_profile=None,
                runtime_seconds_left=None,
                origin_job_id="job-1",
                state=WorkflowRunState.COMPLETED,
                epoch=1,
                attempt=1,
                result="ok",
                created_at="2026-01-01T00:00:00Z",
                finished_at="2026-01-01T00:00:01Z",
            ),
        )
        with store.write_transaction() as conn:
            for seq, (key, name) in enumerate([("@0", "backend"), ("@1", "frontend"), ("@2", "integrator")], start=1):
                conn.execute(
                    "INSERT INTO workflow_nodes (run_id, key, seq, kind, lane, idx, digest, request_json, generation, "
                    "attempt, state, waiting_on, handle_json, stale, label, name, phase, members_json, session_key, "
                    "cached, started_at, ended_at, result_json, result_file, error_json, links_json) VALUES "
                    "(?, ?, ?, 'agent', '', ?, 'd', '{}', 1, 1, 'running', NULL, '{}', 0, ?, ?, NULL, '[]', NULL, 0, "
                    "'2026-01-01T00:00:00Z', '2026-01-01T00:00:01Z', ?, NULL, '{}', '{}')",
                    (run_id, key, seq, seq, name, name, json.dumps("ok")),
                )
        peers.send(store, run_id, op_id="m1", sender=NodeRef("@0", 1, "backend"), to="frontend", text="propose v1")
        peers.send(store, run_id, op_id="m2", sender=NodeRef("@1", 1, "frontend"), to="backend", text="accept v1")
        peers.set_state(store, run_id, op_id="s1", key="contract", value={"endpoint": "/avatar"})
        with store.write_transaction() as conn:
            conn.execute("UPDATE workflow_nodes SET state = 'completed' WHERE run_id = ?", (run_id,))
        return "$ev1"

    monkeypatch.setattr(deployment, "ask", _fake_ask)
    run, nodes = blind_authoring._start_with_args(deployment, script, negotiate.args, marker, None)
    messages, state = blind_authoring._peer_activity(deployment, str(run["run_id"]))
    assert blind_authoring._verify_task(negotiate, run, nodes, messages, state) == (True, "ok")

    # A no-op completed run or one-way exchange must fail verification for negotiate.
    passed_noop, _ = blind_authoring._verify_task(negotiate, run, nodes, [], {})
    assert not passed_noop
    passed_one_way, _ = blind_authoring._verify_task(negotiate, run, nodes, messages[:1], state)
    assert not passed_one_way


@pytest.mark.asyncio
async def test_resume_edited_send_resolves_reachability_against_current_attempt(stack: WorkflowStack) -> None:
    """On resume, a send resolves reachability and broadcasts against the current attempt's nodes only."""
    model = stack.child_script(answer("reviewed"), answer("reviewed"))
    assert await stack.result("@0", "send", {"to": "reviewer", "text": "draft 1"}) == {"delivered": 0, "held": True}
    assert (
        await stack.result("@1", "agent", {"prompt": "review", "name": "reviewer"}, meta={"name": "reviewer"})
        == "reviewed"
    )
    assert _delivered_mail(model.requests[0]) == ["draft 1"]

    # Resume as attempt 2 with an edited send BEFORE the reviewer node is reached in attempt 2.
    await stack.finish_attempt(result="done-1")
    await stack.resume(stack.run_id)
    assert await stack.result("@0", "send", {"to": "reviewer", "text": "draft 2"}) == {"delivered": 0, "held": True}
    assert await stack.result("@2", "send", {"to": "*", "text": "bcast-before-start"}) == {"delivered": 0, "held": True}

    # Reviewer runs as generation 2 in attempt 2 and reads the new draft (not the broadcast frozen before it started).
    assert (
        await stack.result("@1", "agent", {"prompt": "review", "name": "reviewer"}, meta={"name": "reviewer"})
        == "reviewed"
    )
    assert _delivered_mail(model.requests[1]) == ["draft 1", "draft 2"]

    # After the current attempt's reviewer finishes, sending to it still fails with PeerUnreachableError.
    with pytest.raises(NodeFailed, match=r"'reviewer' has finished and will not read this\. Use spawn\(\)"):
        await stack.result("@3", "send", {"to": "reviewer", "text": "too late"})


@pytest.mark.asyncio
async def test_refused_replacement_send_withdraws_held_mail_only_on_commit(
    tmp_path: Path,
    workflow_database: ResolvedStoreDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rolling back a refused generation keeps the original mail; committing it retires unread mail."""
    with workflow_stack(tmp_path, database=workflow_database, extra_tools=("workflow",), require_approval=()) as stack:
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        run = await stack.start()
        model = _route_agents(stack, lambda _request: answer("done"))
        await stack.result("@1", "send", {"to": "reviewer", "text": "old instruction"})
        await stack.finish_attempt(result="done")
        await stack.resume(run.run_id)
        await stack.result("@0", "agent", {"prompt": "Finish", "name": "finished"}, meta={"name": "finished"})
        replacement = {"to": "finished", "text": "new instruction"}
        reader = NodeRef("@2", 1, "reviewer")

        def crash(*_args: object) -> None:
            msg = "crash before replacement commit"
            raise RuntimeError(msg)

        with monkeypatch.context() as patch:
            patch.setattr(workflow_store, "_write_spill", crash)
            with pytest.raises(RuntimeError, match="crash before replacement commit"):
                await stack.submit("@1", "send", replacement)
        with closing(WorkflowRunStore.from_database(workflow_database, sqlite_path=stack.store.database_path)) as read:
            original = read.get_node(run.run_id, "@1")
            assert original is not None
            assert original.generation == 1
            with peers.peek_unread(read, run.run_id, reader, ("reviewer",)) as rows:
                assert [mail["text"] for _, mail in rows] == ["old instruction"]

        with pytest.raises(NodeFailed, match="has finished and will not read this"):
            await stack.result("@1", "send", replacement)
        refused = stack.store.get_node(run.run_id, "@1")
        assert refused is not None
        assert (refused.generation, refused.state) == (2, WorkflowNodeState.FAILED)
        await stack.result("@2", "agent", {"prompt": "Review", "name": "reviewer"}, meta={"name": "reviewer"})
        assert _delivered_mail(model.requests[-1]) == []
        await stack.close()


@pytest.mark.asyncio
async def test_rerunning_first_session_turn_delivers_its_mail_again(stack: WorkflowStack) -> None:
    """A follow-up inherits the cursor of the previous turn, but a rerun of turn 1 starts fresh."""
    model = stack.child_script(answer("t1-ok"), answer("t2-ok"), answer("t1-ok"))
    await stack.result("@0", "session", {"name": "coder"}, meta={"name": "coder"})
    await stack.result("@1", "send", {"to": "coder", "text": "draft 1"})
    assert await stack.result("@2", "turn", {"session": "@0", "turn": 1, "message": "turn-1"}) == "t1-ok"
    assert _delivered_mail(model.requests[0]) == ["draft 1"]

    await stack.result("@3", "send", {"to": "coder", "text": "draft 2"})
    assert await stack.result("@4", "turn", {"session": "@0", "turn": 2, "message": "turn-2"}) == "t2-ok"
    assert _user_texts(model.requests[1])[-1] == "Messages received since your last turn:\nscript: draft 2\n\nturn-2"

    # The new generation re-reads "draft 1" from cursor 0.
    turn1 = stack.store.get_node(stack.run_id, "@2")
    assert turn1 is not None
    await stack.finish_attempt(result="done-1")
    await stack.resume(stack.run_id, rerun=[f"n{turn1.seq}"])

    await stack.result("@0", "session", {"name": "coder"}, meta={"name": "coder"})
    await stack.result("@1", "send", {"to": "coder", "text": "draft 1"})
    assert await stack.result("@2", "turn", {"session": "@0", "turn": 1, "message": "turn-1"}) == "t1-ok"
    assert "draft 1" in _delivered_mail(model.requests[-1])


@pytest.mark.asyncio
async def test_workflow_peers_authorized_under_live_tool_job_runtime(stack: WorkflowStack) -> None:
    """Live path: workflow_peers calls succeed when ToolJobRuntime enforces coordinator._authorize_execution."""
    assert stack.coordinator is not None
    assert stack.context.config.background_tool_jobs.enabled
    stack.jobs.authorize_execution = stack.coordinator._authorize_execution

    raw_outputs: dict[str, list[str]] = {"backend": [], "frontend": []}
    frontend_key = "/0:p1@0"

    async def frontend_waiting() -> None:
        await stack.until(
            lambda: (n := stack.store.get_node(stack.run_id, frontend_key)) is not None and n.waiting_on == "peer",
        )

    def _handle(req: ModelRequest) -> list[ScriptStep]:
        prompt = _user_texts(req)[0]
        tool_msgs = [m.content for m in req.messages if m.role == "tool" and isinstance(m.content, str)]
        role = "backend" if "backend-role" in prompt else "frontend"
        if role == "backend":
            if len(tool_msgs) == 0:
                return calls(
                    tool_call("list_peers", "lp1"),
                    tool_call("set_shared_state", "st1", key="contract", value={"v": 1}),
                )
            if len(tool_msgs) == 2:
                return [
                    Await(frontend_waiting),
                    *calls(tool_call("send_peer_message", "s1", to="frontend", text="hello-fe")),
                ]
            raw_outputs["backend"] = list(tool_msgs)
            return answer("backend-done")
        if len(tool_msgs) == 0:
            return calls(tool_call("read_peer_messages", "r1", wait_seconds=5))
        if len(tool_msgs) == 1:
            return calls(tool_call("get_shared_state", "g1", key="contract"))
        raw_outputs["frontend"] = list(tool_msgs)
        return answer("frontend-done")

    _route_agents(stack, _handle)
    await stack.submit("/0:p0@0", "agent", {"prompt": "backend-role", "name": "backend"}, meta={"name": "backend"})
    await stack.submit("/0:p1@0", "agent", {"prompt": "frontend-role", "name": "frontend"}, meta={"name": "frontend"})
    assert (
        await stack.result("/0:p0@0", "agent", {"prompt": "backend-role", "name": "backend"}, meta={"name": "backend"})
        == "backend-done"
    )
    assert (
        await stack.result(
            "/0:p1@0",
            "agent",
            {"prompt": "frontend-role", "name": "frontend"},
            meta={"name": "frontend"},
        )
        == "frontend-done"
    )
    for role, outputs in raw_outputs.items():
        assert outputs, f"{role} produced no tool outputs"
        for out in outputs:
            assert "Tool execution is no longer authorized" not in out, f"{role} got unauthorized: {out}"
    fe_msgs = json.loads(raw_outputs["frontend"][0])
    assert [m["text"] for m in fe_msgs["messages"]] == ["hello-fe"]
    fe_state = json.loads(raw_outputs["frontend"][1])
    assert fe_state == {"key": "contract", "found": True, "value": {"v": 1}, "version": 1}


async def _start_workflow_child(
    stack: WorkflowStack,
    *,
    run_id: str,
    node_key: str,
    parent_run_id: str,
) -> DelegationChild:
    config, paths, parent_owner = stack.context.config, stack.context.runtime_paths, stack.context.execution_identity
    child = prepare_child_turn(
        "watcher",
        "watcher",
        f"{run_id}:{node_key}",
        owner=parent_owner,
        config=config,
        runtime_paths=paths,
        depth=0,
        budget_monitor=None,
        model=None,
        agent_mode="standard",
        previous=None,
        persona=None,
    )
    child.workflow_run_id, child.workflow_node_key, child.workflow_generation = run_id, node_key, 1
    await start_child_turn(
        child,
        parent_run_id=parent_run_id,
        config=config,
        runtime_paths=paths,
        caller_execution_identity=parent_owner,
    )
    return child


@pytest.mark.asyncio
async def test_workflow_peers_refuses_caller_outside_bound_run(stack: WorkflowStack) -> None:
    """Security: a peer toolkit bound to one run/node refuses callers outside it or from another run."""
    assert stack.coordinator is not None
    config, paths = stack.context.config, stack.context.runtime_paths
    child_a = await _start_workflow_child(stack, run_id=stack.run_id, node_key="@0", parent_run_id="parent-a")
    child_b = await _start_workflow_child(
        stack,
        run_id=f"{stack.run_id}-other",
        node_key="@0",
        parent_run_id="parent-b",
    )
    child_sibling = await _start_workflow_child(stack, run_id=stack.run_id, node_key="@1", parent_run_id="parent-s")
    owner_a, owner_b, owner_s = (
        child_execution_identity(child_a),
        child_execution_identity(child_b),
        child_execution_identity(child_sibling),
    )

    with tool_runtime_context(stack.context):
        async with child_run_context(child_a, config=config, runtime_paths=paths):
            peer_tools = WorkflowPeerTools.build(enabled=True)
            assert peer_tools is not None
            tools = toolkit_job_tools(peer_tools, authored_name="workflow_peers")
            job_tool = tools["send_peer_message"]
            assert wait_mode(job_tool, depth=0, context=stack.context) == "native"
            stack.coordinator._authorize_execution(owner_a, job_tool)
            stack.coordinator._authorize_execution(owner_a, tools["ask_user"])
            with pytest.raises(JobAccessError, match="no longer authorized"):
                stack.coordinator._authorize_execution(replace(owner_a, session_id="other-session"), job_tool)

        # Outside any workflow run: refused by both coordinator and toolkit itself.
        with pytest.raises(JobAccessError, match="no longer authorized"):
            stack.coordinator._authorize_execution(owner_a, job_tool)
        with pytest.raises(WorkflowRunStoreError, match="inside a workflow run"):
            await peer_tools.get_shared_state("contract")

        # Inside a different workflow run or different node: refused by both coordinator and toolkit itself.
        for wrong_child, wrong_owner in ((child_b, owner_b), (child_sibling, owner_s)):
            async with child_run_context(wrong_child, config=config, runtime_paths=paths):
                with pytest.raises(JobAccessError, match="no longer authorized"):
                    stack.coordinator._authorize_execution(wrong_owner, job_tool)
                with pytest.raises(WorkflowRunStoreError, match="bound workflow node"):
                    await peer_tools.set_shared_state("contract", {"stolen": True})
                with pytest.raises(WorkflowRunStoreError, match="bound workflow node"):
                    await peer_tools.send_peer_message("frontend", "spoofed")

        # Revoking the caller's workflow tool still revokes peer execution.
        original_tools = list(config.agents["watcher"].tools)
        try:
            config.agents["watcher"].tools = [t for t in original_tools if getattr(t, "name", t) != "workflow"]
            async with child_run_context(child_a, config=config, runtime_paths=paths):
                with pytest.raises(JobAccessError, match="no longer authorized"):
                    stack.coordinator._authorize_execution(owner_a, job_tool)
        finally:
            config.agents["watcher"].tools = original_tools

        # Removing the agent from config mid-run refuses peer execution directly in _authorize_execution.
        async with child_run_context(child_a, config=config, runtime_paths=paths):
            removed_agent = config.agents.pop("watcher")
            try:
                with pytest.raises(JobAccessError, match="no longer authorized"):
                    stack.coordinator._authorize_execution(owner_a, job_tool)
            finally:
                config.agents["watcher"] = removed_agent
        with pytest.raises(ValueError, match="non-empty"):
            WorkflowPeerTools(run_id="", node_key="@0")


@pytest.mark.asyncio
async def test_workflow_peers_approval_gates_and_withholding(stack: WorkflowStack) -> None:
    """Operator tool_approval rules gate workflow_peers identically to configured tools, and withhold when non-resumable."""
    config = stack.context.config.model_copy(
        update={
            "tool_approval": ToolApprovalConfig(
                default="auto_approve",
                rules=[
                    {"match": "append", "action": "require_approval"},
                    {"match": "set_shared_state", "action": "require_approval"},
                ],
            ),
        },
    )
    wildcard_config = config.model_copy(update={"tool_approval": ToolApprovalConfig(default="require_approval")})
    paths = stack.context.runtime_paths
    child = await _start_workflow_child(stack, run_id=stack.run_id, node_key="@check", parent_run_id="p-chk")
    owner = child_execution_identity(child)
    plugins = config_plugins(config, paths)
    turn_model = resolve_turn_model(config, paths, ModelScope(entity="watcher"), None)
    provider = ScriptedModel(lambda _req: answer("ok"))

    async def _build_fns(cfg: Any, *, resumable: bool) -> dict[str, Any]:  # noqa: ANN401
        async with child_run_context(child, config=cfg, runtime_paths=paths):
            built = create_agent(
                "watcher",
                cfg,
                paths,
                execution_identity=owner,
                plugins=plugins,
                knowledge=None,
                model=turn_model,
                provider=provider,
                delegation_depth=1,
                supports_native_tool_approval=resumable,
            )
        return {fn.name: fn for tk in built.spec.toolkits for fn in tk.functions}

    resumable_fns = await _build_fns(config, resumable=True)
    non_resumable_fns = await _build_fns(config, resumable=False)
    assert resumable_fns["append"].gate is ToolGate.POLICY
    assert resumable_fns["set_shared_state"].gate is ToolGate.POLICY
    assert resumable_fns["send_peer_message"].gate is None
    assert "append" not in non_resumable_fns
    assert "set_shared_state" not in non_resumable_fns
    assert "send_peer_message" in non_resumable_fns

    wildcard_fns = await _build_fns(wildcard_config, resumable=True)
    wildcard_non_resumable = await _build_fns(wildcard_config, resumable=False)
    for peer_fn in ("send_peer_message", "set_shared_state", "ask_user"):
        assert wildcard_fns[peer_fn].gate is ToolGate.POLICY
        assert peer_fn not in wildcard_non_resumable

    # Outside a workflow child (default runtime_toolkits=()), required_approval_tool_names refuses workflow_peers.
    saved = ApprovalCall(
        tool_call_id="c1",
        tool_name="set_shared_state",
        invoking_agent="watcher",
        toolkit_name="workflow_peers",
        arguments_digest="d",
        expires_at_ns=0,
        decision=ApprovalDecision.APPROVED,
    )
    with pytest.raises(RuntimeError, match="workflow_peers"):
        await required_approval_tool_names(
            "watcher",
            (saved,),
            config=config,
            runtime_paths=paths,
            tools=plugins.tools,
            execution_identity=owner,
            delegation_depth=1,
        )


@pytest.mark.asyncio
async def test_workflow_peers_respects_tool_approval_policy_pause_approve_deny(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live workflow child pauses gated peer writes until approved, and leaves state untouched before approval or on denial."""
    monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
    monkeypatch.setattr(agent_nodes, "RECHECK_SECONDS", 0.05)

    with workflow_stack(
        tmp_path,
        extra_tools=("workflow",),
        require_approval=("append", "set_shared_state"),
    ) as gated:
        await gated.open_jobs()
        assert gated.coordinator is not None
        gated.jobs.authorize_execution = gated.coordinator._authorize_execution
        gated.script_agents(monkeypatch)
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), gated.jobs.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
        await gated.start()
        try:
            # 1. Pause + approve: no state changes before approval; executes once after approval.
            gated.child_script(
                calls(tool_call("set_shared_state", "st1", key="contract", value={"v": 1})),
                answer("saved"),
            )
            await gated.submit("@0", "agent", {"prompt": "save contract", "name": "backend"}, meta={"name": "backend"})
            await asyncio.wait_for(cards.posted.wait(), 10)
            await gated.until(lambda: gated.store.get_run(gated.run_id).state is WorkflowRunState.WAITING)

            node0 = gated.store.get_node(gated.run_id, "@0")
            assert node0 is not None
            assert (node0.state, node0.waiting_on) == (WorkflowNodeState.WAITING, "approval")
            assert peers.all_state(gated.store, gated.run_id) == {}

            cards.decision.set_result(BackgroundApprovalDecision("approved", None))
            assert (
                await gated.result(
                    "@0",
                    "agent",
                    {"prompt": "save contract", "name": "backend"},
                    meta={"name": "backend"},
                )
                == "saved"
            )
            assert peers.all_state(gated.store, gated.run_id) == {"contract": {"v": 1}}

            # 2. Deny: state remains untouched and the child finishes cleanly.
            cards2 = JobApprovalCards(asyncio.get_running_loop().create_future(), gated.jobs.journal)
            cards2.decision.set_result(BackgroundApprovalDecision("denied", "No overwrite"))
            monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards2)
            gated.child_script(
                calls(tool_call("set_shared_state", "st2", key="contract", value={"v": 2})),
                answer("denied-ok"),
            )
            assert (
                await gated.result(
                    "@1",
                    "agent",
                    {"prompt": "overwrite contract", "name": "backend2"},
                    meta={"name": "backend2"},
                )
                == "denied-ok"
            )
            assert peers.all_state(gated.store, gated.run_id) == {"contract": {"v": 1}}
        finally:
            if not cards.decision.done():
                cards.decision.cancel()
            await gated.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_wait", [float("nan"), float("inf"), float("-inf"), -1.0])
async def test_non_finite_peer_wait_seconds_is_refused_and_records_nothing(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    bad_wait: float,
) -> None:
    """Non-finite or negative peer wait times are refused before touching the store or event loop timers."""
    reader = NodeRef("@0", 1, "reader")
    with pytest.raises(WorkflowRunStoreError, match="finite"):
        await asyncio.wait_for(
            interactions_module.wait_for_messages(
                stack.engine,
                stack.run_id,
                reader,
                bad_wait,
                op_id="bad-wait-op",
                names=("reader", "*"),
            ),
            timeout=0.5,
        )
    with closing(sqlite3.connect(stack.store.database_path)) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM workflow_peer_calls WHERE run_id = ?",
            (stack.run_id,),
        ).fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM workflow_cursors WHERE run_id = ?", (stack.run_id,)).fetchone() == (
            0,
        )
    # SDK inbox() also rejects bool (as well as non-finite values) inside a lane.
    monkeypatch.setattr(workflow_sdk._local, "lane", workflow_sdk._Lane(path=""))
    with pytest.raises(workflow_sdk.WorkflowError, match="finite"):
        workflow_sdk.inbox(True)
    with pytest.raises(workflow_sdk.WorkflowError, match="finite"):
        workflow_sdk.inbox(bad_wait)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_wait", [float("nan"), float("inf"), float("-inf"), -1.0, True, "bad"])
async def test_raw_gateway_inbox_rejects_invalid_wait_seconds_and_records_nothing(
    stack: WorkflowStack,
    bad_wait: object,
) -> None:
    """Raw inbox node submissions reject non-finite, negative, bool, and non-numeric wait_seconds without waiting."""
    receipt = await stack.submit("@0", "inbox", {"wait_seconds": bad_wait})
    assert receipt.state == WorkflowNodeState.FAILED
    assert receipt.error is not None
    assert "finite" in str(receipt.error["message"])
    with closing(sqlite3.connect(stack.store.database_path)) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM workflow_peer_calls WHERE run_id = ?",
            (stack.run_id,),
        ).fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM workflow_cursors WHERE run_id = ?", (stack.run_id,)).fetchone() == (
            0,
        )


@pytest.mark.asyncio
async def test_visible_messages_resolves_targets_redacts_and_caps_limit(stack: WorkflowStack) -> None:
    """visible_messages resolves single targets, sets broadcast/script to None, redacts, truncates, and respects limit."""
    gate = asyncio.Event()
    _route_agents(stack, lambda _req: [Await(gate.wait), *answer("ok")])
    await stack.submit("/0:p0@0", "agent", {"prompt": "a", "name": "alpha"}, meta={"name": "alpha"})
    await stack.submit("/0:p1@0", "agent", {"prompt": "b", "name": "beta"}, meta={"name": "beta"})
    await stack.submit("/0:p2@0", "agent", {"prompt": "c", "name": "gamma"}, meta={"name": "gamma"})
    await stack.until(lambda: all(stack.store.get_node(stack.run_id, f"/0:p{i}@0") for i in range(3)))

    alpha_ref = _ref(stack, "/0:p0@0")
    peers.send(
        stack.store,
        stack.run_id,
        op_id="m1",
        sender=NodeRef(alpha_ref.key, alpha_ref.generation, "alpha api_key=sk-inventedinventedinvented1234"),
        to="beta",
        text="secret api_key=sk-inventedinventedinvented1234 " + "z" * 250,
    )
    peers.send(stack.store, stack.run_id, op_id="m2", sender=alpha_ref, to="*", text="broadcast to both")
    peers.send(stack.store, stack.run_id, op_id="m3", sender=alpha_ref, to="script", text="report to script")

    nodes = stack.store.nodes(stack.run_id)
    msgs = peers.visible_messages(stack.store, stack.run_id, nodes, limit=50)
    beta_node = stack.store.get_node(stack.run_id, "/0:p1@0")
    assert beta_node is not None
    assert len(msgs) == 3
    assert set(msgs[0]) == {"seq", "from", "from_name", "to", "to_name", "text", "sent_at"}
    assert [m["seq"] for m in msgs] == [1, 2, 3]
    assert msgs[0]["to"] == f"n{beta_node.seq}"
    assert "sk-invented" not in msgs[0]["from_name"]
    assert "sk-invented" not in msgs[0]["text"]
    assert len(msgs[0]["text"]) <= 200
    assert (msgs[1]["to"], msgs[1]["to_name"]) == (None, "*")
    assert (msgs[2]["to"], msgs[2]["to_name"]) == (None, "script")
    capped = peers.visible_messages(stack.store, stack.run_id, nodes, limit=2)
    assert [(m["seq"], m["text"]) for m in capped] == [
        (2, "broadcast to both"),
        (3, "report to script"),
    ]
    assert peers.visible_messages(stack.store, stack.run_id, nodes, limit=0) == []

    # A URL with credentials spanning past char 712 (and even >64 KiB) must never leak its password.
    peers.send(
        stack.store,
        stack.run_id,
        op_id="m4",
        sender=alpha_ref,
        to="beta",
        text="see https://user:splitsecret-" + "a" * 710 + "@example.test/api",
    )
    peers.send(
        stack.store,
        stack.run_id,
        op_id="m5",
        sender=alpha_ref,
        to="beta",
        text="huge https://user:giantsecret-" + "b" * 70_000 + "@example.test/api",
    )
    peers.send(
        stack.store,
        stack.run_id,
        op_id="m6",
        sender=alpha_ref,
        to="beta",
        text='{"name": "PASSWORD", "value": "example-private-value"}',
    )
    tail_msgs, tail_omitted = peers.visible_messages_with_omitted(stack.store, stack.run_id, nodes, limit=3)
    assert tail_omitted == 3
    assert [(m["seq"], "splitsecret" in m["text"], "giantsecret" in m["text"]) for m in tail_msgs[:2]] == [
        (4, False, False),
        (5, False, False),
    ]
    assert "example-private-value" not in tail_msgs[2]["text"]
    assert tail_msgs[2]["text"] == '{"name":"PASSWORD","value":"***redacted***"}'

    # 52 eligible messages with limit=50 reports omitted=2 end-to-end through graph_rows + fit_snapshot.
    for extra in range(46):
        peers.send(stack.store, stack.run_id, op_id=f"pad-{extra}", sender=alpha_ref, to="beta", text=f"m{extra}")
    window_msgs, window_omitted = peers.visible_messages_with_omitted(stack.store, stack.run_id, nodes, limit=50)
    assert (len(window_msgs), window_omitted) == (50, 2)

    gate.set()
    for index, name in enumerate(("alpha", "beta", "gamma")):
        await stack.result(f"/0:p{index}@0", "agent", {"prompt": "abc"[index], "name": name}, meta={"name": name})


@pytest.mark.asyncio
async def test_rerun_generation_excludes_superseded_read_messages_from_edges_and_previews(stack: WorkflowStack) -> None:
    """Read messages from a superseded sender generation do not double edge counts or leak into visible_messages."""
    attempt_num = 1
    sent_gate = asyncio.Event()

    def _handle(req: ModelRequest) -> list[ScriptStep]:
        prompt = _user_texts(req)[0]
        if prompt == "be":
            if not _tool_outputs(req):
                return calls(tool_call("send_peer_message", "s1", to="frontend", text=f"v{attempt_num} contract"))
            sent_gate.set()
            return answer(f"be-{attempt_num}")
        if not _tool_outputs(req):
            return [Await(sent_gate.wait), *calls(tool_call("read_peer_messages", "r1"))]
        return answer(f"fe-{attempt_num}")

    _route_agents(stack, _handle)
    await stack.submit("/0:p0@0", "agent", {"prompt": "be", "name": "backend"}, meta={"name": "backend"})
    await stack.submit("/0:p1@0", "agent", {"prompt": "fe", "name": "frontend"}, meta={"name": "frontend"})
    assert (
        await stack.result("/0:p0@0", "agent", {"prompt": "be", "name": "backend"}, meta={"name": "backend"}) == "be-1"
    )
    assert (
        await stack.result("/0:p1@0", "agent", {"prompt": "fe", "name": "frontend"}, meta={"name": "frontend"})
        == "fe-1"
    )
    be_node = stack.store.get_node(stack.run_id, "/0:p0@0")
    fe_node = stack.store.get_node(stack.run_id, "/0:p1@0")
    assert be_node is not None
    assert fe_node is not None
    await stack.finish_attempt(result="done-1")

    # Rerun both peers so backend advances to generation 2; gen-1 message was read (withdrawn = 0).
    attempt_num = 2
    sent_gate = asyncio.Event()
    await stack.resume(stack.run_id, rerun=[f"n{be_node.seq}", f"n{fe_node.seq}"])
    await stack.submit("/0:p0@0", "agent", {"prompt": "be", "name": "backend"}, meta={"name": "backend"})
    await stack.submit("/0:p1@0", "agent", {"prompt": "fe", "name": "frontend"}, meta={"name": "frontend"})
    assert (
        await stack.result("/0:p0@0", "agent", {"prompt": "be", "name": "backend"}, meta={"name": "backend"}) == "be-2"
    )
    assert (
        await stack.result("/0:p1@0", "agent", {"prompt": "fe", "name": "frontend"}, meta={"name": "frontend"})
        == "fe-2"
    )

    nodes = stack.store.nodes(stack.run_id)
    assert peers.message_edges(stack.store, stack.run_id, nodes) == [(f"n{be_node.seq}", f"n{fe_node.seq}", 1)]
    assert [(m["seq"], m["text"]) for m in peers.visible_messages(stack.store, stack.run_id, nodes)] == [
        (2, "v2 contract"),
    ]
    assert [m["text"] for m in peers.all_messages(stack.store, stack.run_id)] == ["v1 contract", "v2 contract"]
