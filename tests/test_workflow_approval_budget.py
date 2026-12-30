"""Cost admission for the paused workflow turns in the real approval and job runtimes."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from mindroom.budgets.run_budget import current_run_cost_budget, lookup_workflow_budget_binding
from mindroom.config.models import ModelConfig, ModelPricing, ModelPricingTier
from mindroom.delegation import execution, lifecycle, recovery
from mindroom.delegation.background import delegation_child
from mindroom.delegation.continuation import continued_subagent_job
from mindroom.delegation.lifecycle import (
    DelegationPendingError,
    NodeAdmission,
    NodeAdmissionRefusal,
    child_own_usage,
    child_run_context,
)
from mindroom.delegation.sessions import load_retained_subagent_turn
from mindroom.delegation.state import child_execution_identity, child_scope
from mindroom.delegation.storage import open_child_storage, probe_child_storage
from mindroom.history.storage import new_scope_session
from mindroom.llm.provider import UsageReported
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import Decoded, ProviderCall, RunMetrics
from mindroom.providers.identity import model_identity
from mindroom.run_metadata_keys import (
    CONTINUED_RUNS_METADATA_KEY,
    PRIOR_USAGE_BY_RUN_METADATA_KEY,
    PRIOR_USAGE_RUN_METADATA_KEY,
)
from mindroom.session_storage.store import ConversationStore
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.usage.turn import predecessor_run_ids, prior_usage_by_run
from mindroom.workflow_runs import agent_nodes
from mindroom.workflow_runs.agent_nodes import settle_agent
from mindroom.workflow_runs.limits import run_usage
from mindroom.workflow_runs.models import LIVE_NODE_STATES, WorkflowNodeState
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.providers.golden_support import pipeline_provider
from tests.test_workflow_approval_restart import _PROMPT, _Cards, _node, _paused_run, approval_stack
from tests.workflow_helpers import NodeFailed

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationChild
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.workflow_runs.agent_nodes import AgentRuntime, BudgetCheckpoint
    from mindroom.workflow_runs.models import WorkflowNode
    from mindroom.workflow_runs.store import UsageSummary
    from tests.workflow_helpers import WorkflowStack


@pytest_asyncio.fixture
async def gated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """Use a priced model to make provider and descendant charges visible to the cap."""
    async with approval_stack(tmp_path, monkeypatch, pricing=ModelPricing(input=1, output=2)) as stack:
        yield stack


@pytest_asyncio.fixture
async def billed_predecessor(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[DelegationChild, RunRecord]:
    """Pause a node at $1.05 on a $1 node-only cap, with $0.60 recoverable only from its predecessor's ledger."""
    return await _pause_with_billed_predecessor(gated, monkeypatch, (600_000, 450_000), node_cap=True)


async def _pause_after_model_switch(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    input_tokens: tuple[int, int],
    *,
    node_cap: bool,
) -> tuple[DelegationChild, RunRecord]:
    config, paths = gated.context.config, gated.context.runtime_paths
    config.agents["watcher"].tools = [*config.agents["watcher"].tools, "thread_model"]
    config.agents["watcher"].allowed_subagent_models = ["default", "alternate"]
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate", pricing=ModelPricing(input=1, output=2))
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(
        calls(
            tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall"),
            metrics=usage(input_tokens[0], 0),
        ),
        calls(tool_call("append", "held", line="approved"), metrics=usage(input_tokens[1], 0)),
        answer("sent"),
    )
    gated.script_agents(monkeypatch, provider=pipeline_provider)
    await gated.submit("@0", "agent", _PROMPT | ({"max_cost_usd": 1.0} if node_cap else {}))
    await gated.until(lambda: cards.asked == ["held"] and _node(gated).waiting_on == "approval")
    child = await load_retained_subagent_turn(delegation_child(gated.node_job("@0")), paths)
    assert child is not None
    assert child.cost_usd == pytest.approx(sum(input_tokens) / 1_000_000)
    paused = await recovery.paused_for_approval(child, config, paths)
    assert paused is not None
    return child, paused


async def _pause_with_billed_predecessor(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    input_tokens: tuple[int, int],
    *,
    node_cap: bool,
) -> tuple[DelegationChild, RunRecord]:
    child, paused = await _pause_after_model_switch(gated, monkeypatch, input_tokens, node_cap=node_cap)
    config, paths = gated.context.config, gated.context.runtime_paths
    [prior_id] = prior_usage_by_run(paused.metadata)
    storage = open_child_storage(config, paths, child_execution_identity(child))
    # Model an attempt whose provider billed it but did not return metrics for the continuation to carry.
    assert storage.patch_run_metadata(
        child.session_id,
        child.run_id,
        {
            CONTINUED_RUNS_METADATA_KEY: [prior_id],
            PRIOR_USAGE_BY_RUN_METADATA_KEY: {},
            PRIOR_USAGE_RUN_METADATA_KEY: None,
        },
    )
    paused = await recovery.paused_for_approval(child, config, paths)
    assert paused is not None
    return child, paused


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [True, False], ids=["busy", "storage-loss"])
@pytest.mark.parametrize("site", ["get_run_checkpoint", "run_provider_calls"])
async def test_approval_budget_stop_does_not_drop_retained_spend_on_a_read_error(
    gated: WorkflowStack,
    billed_predecessor: tuple[DelegationChild, RunRecord],
    monkeypatch: pytest.MonkeyPatch,
    *,
    busy: bool,
    site: str,
) -> None:
    """Contention defers admission; other storage loss charges the known floor as partial spend."""
    child, paused = billed_predecessor
    config, paths = gated.context.config, gated.context.runtime_paths
    error = sqlite3.OperationalError("database is locked") if busy else sqlite3.DatabaseError("unreadable")
    with monkeypatch.context() as patch:
        read = Mock(side_effect=error)
        patch.setattr(ConversationStore, site, read)
        async with child_run_context(child, config=config, runtime_paths=paths, resume=True) as observation:
            if busy:
                with pytest.raises(DelegationPendingError, match="checkpoint is temporarily unavailable"):
                    await observation.approval_budget_stop(paused, config, paths)
                assert child.cost_usd == pytest.approx(1.05)
                patch.undo()
            stop = await observation.approval_budget_stop(paused, config, paths)
            assert stop is not None
            limit, workflow_scope = stop
            assert limit is not None
            assert not workflow_scope
            assert (limit.spent_usd, limit.cap_usd, child.cost_usd) == pytest.approx((1.05, 1.0, 1.05))
            if not busy:
                assert child.own_cost_unknown
                budget = current_run_cost_budget()
                assert budget is not None
                meter = budget.meter_snapshot()
                assert meter.partial
                assert meter.spent_usd == pytest.approx(1.05)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["transient-busy", "persistent-busy", "storage-loss"])
async def test_node_approval_preserves_spend_through_predecessor_read_faults(
    gated: WorkflowStack,
    billed_predecessor: tuple[DelegationChild, RunRecord],
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    """Never dispatch over the cap or lose known spend when predecessor reads fail through settlement."""
    child, _ = billed_predecessor
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    read = ConversationStore.run_provider_calls
    blocked = 0
    holding = True

    def read_with_fault(
        store: ConversationStore,
        session_id: str,
        run_ids: Sequence[str],
        *,
        include_members: bool,
    ) -> Decoded[tuple[ProviderCall, ...]]:
        nonlocal blocked
        if holding and session_id == child.session_id and (fault != "transient-busy" or not blocked):
            blocked += 1
            if fault == "storage-loss":
                msg = "unreadable"
                raise sqlite3.DatabaseError(msg)
            msg = "database is busy"
            error = sqlite3.OperationalError(msg)
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        return read(store, session_id, run_ids, include_members=include_members)

    with monkeypatch.context() as patch:
        patch.setattr(ConversationStore, "run_provider_calls", read_with_fault)
        await cards.decide("held")
        if fault == "persistent-busy":
            await gated.until(lambda: blocked > 5)
            assert _node(gated).state in LIVE_NODE_STATES
            assert not gated.counting_tool.lines
            holding = False
        # A terminal job is not enough: wait until the node has posted its usage row with the fault active.
        await gated.until(lambda: _node(gated).state not in LIVE_NODE_STATES)
        [entry] = gated.tree_usage_entries()
        totals = gated.store.usage_summary(gated.run_id).totals

    job = gated.node_job("@0")
    settled = delegation_child(job)
    assert job.status == "cancelled"
    stopped = await _paused_run(gated)
    assert stopped is not None
    assert stopped.status is RunStatus.cancelled
    assert [tool.tool_call_id for tool in stopped.tools or () if tool.never_started] == ["held"]
    assert blocked
    assert gated.counting_tool.calls == 0
    assert len(gated.models["watcher"].requests) == 2
    assert (settled.cost_usd, entry["cost_usd"], totals["cost_usd"]) == pytest.approx((1.05, 1.05, 1.05))
    if fault == "storage-loss":
        assert settled.own_cost_unknown
        assert entry["cost_unknown"] is True
        assert totals["cost_unknown"] is True
    facts = settled.budget_status
    assert facts is not None
    assert (facts["binding_spend_usd"], facts["binding_cap_usd"]) == pytest.approx((1.05, 1.0))


@pytest.mark.asyncio
@pytest.mark.parametrize("restart_at", [None, "same-approval", "sibling-approval"])
async def test_missing_predecessor_usage_keeps_approval_over_cap(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    restart_at: str | None,
) -> None:
    """Losing just the usage row cannot turn $1.05 of retained spend into $0.45 of verified spend."""
    run = gated.store.get_run(gated.run_id)
    if restart_at == "sibling-approval":
        gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.50)
    child, paused = await _pause_with_billed_predecessor(gated, monkeypatch, (600_000, 450_000), node_cap=True)
    config, paths = gated.context.config, gated.context.runtime_paths
    storage = open_child_storage(config, paths, child_execution_identity(child))
    [prior_id] = predecessor_run_ids(paused.metadata)
    with storage.transaction(write=True) as connection:
        connection.execute(
            f"DELETE FROM {storage.names.usage} WHERE session_id = ? AND run_id = ?",  # noqa: S608 - storage table name
            (child.session_id, prior_id),
        )
    assert storage.get_run(prior_id) is not None
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    if restart_at == "same-approval":
        await gated.kill()
        await gated.continue_agents()
        assert cards.asked == ["held"]
        assert await cards.decision("held") == "denied"
        retained, evidence = await recovery.read_child_checkpoint(child, config, paths, latest=False)
        assert retained.cost_usd == pytest.approx(1.05)
        assert evidence.value is not None
        assert not evidence.complete
        await settle_agent(gated.engine, run, _node(gated), run.epoch, block=False)
    else:
        await cards.decide("held")
        await gated.until(lambda: _node(gated).state not in LIVE_NODE_STATES)
    job = gated.node_job("@0")
    assert job.status == "cancelled"
    settled = delegation_child(job)
    facts = settled.budget_status
    assert facts is not None
    assert (facts["binding_spend_usd"], facts["binding_cap_usd"]) == pytest.approx((1.05, 1.0))
    [entry] = gated.tree_usage_entries()
    summary = gated.store.usage_summary(run.run_id)

    if restart_at == "sibling-approval":
        gated.child_script(calls(tool_call("append", "sibling", line="never written"), metrics=usage(550_000, 0)))
        gated.script_agents(monkeypatch, provider=pipeline_provider)
        await gated.submit("@1", "agent", _PROMPT)
        await gated.until(lambda: cards.asked == ["held", "sibling"] and _node(gated, "@1").waiting_on == "approval")
        await gated.kill()
        await gated.continue_agents()
        assert cards.saved()["sibling"][1] == "denied"
        assert cards.asked == ["held", "sibling"]
        sibling_stop = delegation_child(gated.node_job("@1")).budget_status
        assert sibling_stop is not None
        assert (sibling_stop["binding_spend_usd"], sibling_stop["binding_cap_usd"]) == pytest.approx((1.60, 1.50))

    assert (settled.cost_usd, entry["cost_usd"]) == pytest.approx((1.05, 1.05))
    assert settled.own_cost_unknown is True
    assert entry["cost_unknown"] is entry["cost_unreadable"] is summary.has_unreadable_usage is True
    assert "mutation_unknown" not in entry
    assert gated.counting_tool.lines == []


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True], ids=["before-execution", "before-card-reopens"])
@pytest.mark.parametrize("cap", ["node", "workflow"])
async def test_approval_spend_floor_does_not_prove_headroom(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    cap: str,
    *,
    restart: bool,
) -> None:
    """Readable paused rows with unreadable predecessors cannot authorize work under a cap."""
    run = gated.store.get_run(gated.run_id)
    if cap == "workflow":
        gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    child, _ = await _pause_with_billed_predecessor(gated, monkeypatch, (50_000, 400_000), node_cap=cap == "node")
    config, paths = gated.context.config, gated.context.runtime_paths
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    if restart:
        await gated.kill()

    unreadable = Mock(side_effect=sqlite3.DatabaseError("predecessor usage unreadable"))
    with monkeypatch.context() as patch:
        patch.setattr(ConversationStore, "run_provider_calls", unreadable)
        paused = await recovery.read_child_run(child, config, paths)
        assert paused is not None
        assert paused.status is RunStatus.paused
        if restart:
            await gated.continue_agents()
            assert await cards.decision("held") == "denied"
            assert cards.asked == ["held"]
            await settle_agent(gated.engine, run, _node(gated), run.epoch, block=False)
        else:
            await cards.decide("held")
            await gated.until(lambda: _node(gated).state not in LIVE_NODE_STATES)

    assert unreadable.called
    job = gated.node_job("@0")
    child = delegation_child(job)
    assert (job.status, child.status, child.budget_status) == ("failed", "failed", None)
    stopped = await _paused_run(gated)
    assert stopped is not None
    assert stopped.status is RunStatus.error
    assert [tool.tool_call_id for tool in stopped.tools or () if tool.never_started] == ["held"]
    assert gated.counting_tool.lines == []
    [entry] = gated.tree_usage_entries()
    assert entry["cost_usd"] == pytest.approx(0.45)
    assert entry["cost_unknown"] is True


def _corrupt_provider_calls(
    storage: ConversationStore,
    run: RunRecord,
    *,
    predecessor: bool,
    request_tokens: list[dict[str, int]] | None = None,
) -> None:
    assert run.session_id is not None
    if predecessor:
        [run_id] = predecessor_run_ids(run.metadata)
        original = storage.run_provider_calls(run.session_id, [run_id], include_members=False)
        assert original.complete
        table, column = storage.names.usage, "usage_data"
        provider_calls = original.value
    else:
        run_id, table, column = run.run_id, storage.names.log_runs, "record"
        provider_calls = tuple(run.provider_calls)
    [call] = provider_calls
    calls = [{}] if request_tokens is None else [call.to_dict() | {"request_tokens": request_tokens}]
    with storage.transaction(write=True) as connection:
        updated = connection.execute(
            f"UPDATE {table} SET {column} = json_set({column}, '$.provider_calls', json(?)) "  # noqa: S608 - storage table name
            "WHERE session_id = ? AND run_id = ?",
            (json.dumps(calls), run.session_id, run_id),
        )
        assert updated.rowcount == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_tokens",
    [None, [{"input_tokens": -1}], [{"input_tokens": 25_000}, {"input_tokens": 26_000}]],
    ids=["attempt", "negative-request-counter", "request-sum-exceeds-aggregate"],
)
@pytest.mark.parametrize("predecessor", [True, False], ids=["predecessor", "current-only"])
@pytest.mark.parametrize("restart", [False, True], ids=["before-execution", "before-card-reopens"])
async def test_approval_refuses_malformed_checkpoint_provider_calls(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    request_tokens: list[dict[str, int]] | None,
    predecessor: bool,
    restart: bool,
) -> None:
    """The same billing corruption refuses a capped approval in either of the stored shapes."""
    prior = [answer("", usage(50_000, 0))] if predecessor else []
    gated.child_script(*prior, calls(tool_call("append", "held", line="never written"), metrics=usage(50_000, 0)))
    gated.script_agents(monkeypatch, provider=pipeline_provider)
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    await gated.submit("@0", "agent", _PROMPT | {"max_cost_usd": 1.0})
    await gated.until(lambda: cards.asked == ["held"] and _node(gated).waiting_on == "approval")
    child = delegation_child(gated.node_job("@0"))
    config, paths = gated.context.config, gated.context.runtime_paths
    paused = await recovery.paused_for_approval(child, config, paths)
    assert paused is not None
    assert bool(predecessor_run_ids(paused.metadata)) == predecessor
    storage = open_child_storage(config, paths, child_execution_identity(child))
    _corrupt_provider_calls(storage, paused, predecessor=predecessor, request_tokens=request_tokens)

    _, evidence = await recovery.read_child_checkpoint(child, config, paths, latest=True)
    assert evidence.value is not None
    assert not evidence.complete
    if request_tokens is not None:
        owned_calls = evidence.value.prior_provider_calls.value if predecessor else evidence.value.provider_calls
        [call] = [call for call in owned_calls if call.request_tokens == ()]
        assert call.tokens == usage(50_000, 0).tokens

    if restart:
        await gated.kill()
        await gated.continue_agents()
        assert await cards.decision("held") == "denied"
        assert cards.asked == ["held"]
        run = gated.store.get_run(gated.run_id)
        await settle_agent(gated.engine, run, _node(gated), run.epoch, block=False)
    else:
        await cards.decide("held")
        await gated.until(lambda: _node(gated).state not in LIVE_NODE_STATES)
    assert gated.node_job("@0").status == "failed"
    assert gated.counting_tool.lines == []
    stopped = storage.get_run(paused.run_id)
    assert stopped is not None
    assert stopped.status is RunStatus.error
    assert "Could not verify child spend" in (stopped.error or "")
    assert [tool.tool_call_id for tool in stopped.tools or () if tool.never_started] == ["held"]
    node = _node(gated)
    assert node.state is WorkflowNodeState.FAILED
    assert node.error is not None
    assert node.error["kind"] == "failed"
    [entry] = gated.tree_usage_entries()
    assert entry["cost_unreadable"] is entry["cost_unknown"] is True
    assert entry["cost_usd"] == pytest.approx(0.10 if predecessor else 0.05)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["malformed-predecessor", "malformed-current", "sqlite-error"])
async def test_completed_node_preserves_answer_when_cost_is_unreadable(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    """Without a cap, bad cost data must not discard a completed node's saved outcome."""
    child, paused = await _pause_with_billed_predecessor(gated, monkeypatch, (50_000, 400_000), node_cap=False)
    config, paths = gated.context.config, gated.context.runtime_paths
    if fault != "sqlite-error":
        _corrupt_provider_calls(
            open_child_storage(config, paths, child_execution_identity(child)),
            paused,
            predecessor=fault == "malformed-predecessor",
        )
    else:
        read = Mock(side_effect=sqlite3.OperationalError("database is locked"))
        monkeypatch.setattr(ConversationStore, "run_provider_calls", read)
        with pytest.raises(DelegationPendingError, match="checkpoint is temporarily unavailable"):
            await recovery.read_child_checkpoint(child, config, paths, latest=False)
        read.side_effect = sqlite3.OperationalError("disk I/O error")
        _, evidence = await recovery.read_child_checkpoint(child, config, paths, latest=False)
        assert evidence.value is not None
        assert not evidence.complete

    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    await cards.decide("held")
    await gated.until(lambda: _node(gated).state not in LIVE_NODE_STATES)

    assert gated.node_job("@0").status == "completed"
    node = _node(gated)
    assert (node.state, node.result) == (WorkflowNodeState.COMPLETED, "sent")
    [entry] = gated.tree_usage_entries()
    assert entry["cost_unreadable"] is True
    assert entry["tool_calls"] == 2  # Both the predecessor's model switch and the approved append.


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["attempts-on-replay-row", "no-attempt-field"])
async def test_restarted_approval_needs_no_current_usage_snapshot(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    legacy: bool,
) -> None:
    """A readable current replay checkpoint alone suffices for a first attempt under its cap."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(
        calls(tool_call("append", "held", line="approved"), metrics=usage(100_000, 0)),
        answer("sent"),
    )
    gated.script_agents(monkeypatch, provider=pipeline_provider)
    args = _PROMPT | {"max_cost_usd": 1.0}
    await gated.submit("@0", "agent", args)
    await gated.until(lambda: cards.asked == ["held"] and _node(gated).waiting_on == "approval")
    child = delegation_child(gated.node_job("@0"))
    config, paths = gated.context.config, gated.context.runtime_paths
    storage = open_child_storage(config, paths, child_execution_identity(child))
    await gated.kill()
    with storage.transaction(write=True) as connection:
        connection.execute(
            f"DELETE FROM {storage.names.usage} WHERE run_id = ?",  # noqa: S608 - storage table name
            (child.run_id,),
        )
        if legacy:
            connection.execute(
                f"UPDATE {storage.names.log_runs} SET record = json_remove(record, '$.provider_calls') WHERE run_id = ?",  # noqa: S608 - storage table name
                (child.run_id,),
            )
    assert not storage.run_provider_calls(child.session_id, [child.run_id], include_members=False).complete
    _, evidence = await recovery.read_child_checkpoint(child, config, paths, latest=True)
    assert evidence.complete
    assert evidence.value is not None
    assert not predecessor_run_ids(evidence.value.metadata)
    assert bool(evidence.value.provider_calls) is not legacy

    await gated.continue_agents()
    await gated.until(lambda: cards.asked == ["held", "held"])
    await cards.decide("held")
    assert await gated.recover() == [gated.run_id]
    assert await gated.result("@0", "agent", args) == "sent"
    assert gated.counting_tool.lines == ["approved"]


@pytest.mark.parametrize(
    "case",
    ["workflow", "node", "earlier-write", "unstarted-only", "within-budget", "live-within-budget", "corrupt-own"],
)
@pytest.mark.asyncio
async def test_approval_accounts_for_own_and_received_spend(  # noqa: PLR0915 - assert both sides of restart
    gated: WorkflowStack,
    case: str,
) -> None:
    """Across an approval (with or without restart), check cumulative spend without rebilling receipts."""
    run = gated.store.get_run(gated.run_id)
    if case != "node":
        gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    args = _PROMPT | ({"max_cost_usd": 1.0} if case == "node" else {})
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    earlier = case == "earlier-write"
    within_budget = case in ("within-budget", "live-within-budget")
    received = within_budget or case in ("workflow", "node", "corrupt-own")
    prior = [calls(tool_call("append", "first", line="earlier"))] if earlier else []
    if received:
        gated.child_script(answer("helped", usage(350_000, 0)), agent="helper")
        prior.append(
            calls(tool_call("run_subagent", "help", task="Help", agent_name="helper"), metrics=usage(100_000, 0)),
        )
    spent = 150_000 if within_budget else 600_000 if received else 1_050_000
    gated.child_script(*prior, calls(tool_call("append", "last", line="new"), metrics=usage(spent, 0)))
    await gated.submit("@0", "agent", args)
    if earlier:
        await gated.until(lambda: cards.asked == ["first"])
        await cards.decide("first")
    await gated.until(lambda: "last" in cards.asked and _node(gated).state is WorkflowNodeState.WAITING)
    if case == "corrupt-own":
        child = delegation_child(gated.node_job("@0"))
        config, paths = gated.context.config, gated.context.runtime_paths
        storage = open_child_storage(config, paths, child_execution_identity(child))
        # The handle still knows $0.70 own and $0.35 received, but the replay row lost its billable evidence.
        with storage.transaction(write=True) as connection:
            connection.execute(
                f"UPDATE {storage.names.log_runs} "  # noqa: S608 - storage table name
                "SET record = json_set(json_remove(record, '$.metrics'), '$.provider_calls', json('[{}]')) "
                "WHERE run_id = ?",
                (child.run_id,),
            )
    if case == "live-within-budget":
        binding = lookup_workflow_budget_binding(gated.run_id)
        assert binding is not None
        assert binding.budget.total_spend_usd == pytest.approx(0.60)
        gated.child_script(answer("sent", usage(50_000, 0)))
        await cards.decide("last")
        assert await gated.result("@0", "agent", args) == "sent"
        assert gated.counting_tool.lines == ["new"]
        assert binding.budget.total_spend_usd == pytest.approx(0.65)
        assert run_usage(gated.store, gated.run_id)["cost_usd"] == pytest.approx(0.65)
        return
    await gated.restart()
    assert await cards.decision("last") is None  # Shutdown itself must preserve the pause.
    before = cards.asked.copy()
    continued = gated.child_script(answer("sent", usage(50_000, 0)))
    await gated.continue_agents()
    if case == "within-budget":
        binding = lookup_workflow_budget_binding(gated.run_id)
        assert binding is not None
        assert binding.budget.total_spend_usd == pytest.approx(0.60)
        await gated.until(lambda: len(cards.asked) == len(before) + 1)
        await cards.decide("last")
        assert await gated.recover() == [gated.run_id]
        assert await gated.result("@0", "agent", args) == "sent"
        assert gated.counting_tool.lines == ["new"]
        assert binding.budget.total_spend_usd == pytest.approx(0.65)
    else:
        assert await cards.decision("last") == "denied"
        assert cards.asked == before
        job = gated.node_job("@0")
        assert job.status == "cancelled"
        facts = delegation_child(job).budget_status
        assert facts is not None
        assert (facts["binding_spend_usd"], facts["binding_cap_usd"]) == pytest.approx((1.05, 1.0))
        stopped = await _paused_run(gated)
        assert stopped is not None
        assert stopped.status is RunStatus.cancelled
        assert not stopped.requirements
        assert stopped.child_budget_stop == "stop"
        assert stopped.child_workflow_budget_stop == (case != "node")
        assert [tool.tool_call_id for tool in stopped.tools or () if tool.never_started] == ["last"]
        run = gated.store.get_run(gated.run_id)
        await settle_agent(gated.engine, run, _node(gated), run.epoch, block=False)
        assert _node(gated).state == (
            WorkflowNodeState.INDETERMINATE if earlier or received else WorkflowNodeState.CANCELLED
        )
        assert gated.counting_tool.lines == (["earlier"] if earlier else [])
        assert not continued.requests
        if case == "node":
            assert await gated.recover() == [gated.run_id]
            gated.child_script(answer("healthy sibling"))
            assert await gated.result("@1", "agent", _PROMPT) == "healthy sibling"
    assert run_usage(gated.store, gated.run_id)["cost_usd"] == pytest.approx(0.65 if within_budget else 1.05)
    if case == "corrupt-own":
        own, descendants = sorted(gated.tree_usage_entries(), key=lambda entry: -entry["cost_usd"])
        assert (own["cost_usd"], descendants["cost_usd"]) == pytest.approx((0.70, 0.35))
        assert own["cost_unreadable"] is True


@pytest.mark.asyncio
async def test_refusing_restarted_approval_retries_a_busy_cleanup(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The paused checkpoint can be readable at admission but busy when its cleanup reopens it."""
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "held", line="never written"), metrics=usage(1_050_000, 0)))
    await gated.submit("@0", "agent", _PROMPT | {"max_cost_usd": 1.0})
    await gated.until(lambda: cards.asked == ["held"] and _node(gated).state is WorkflowNodeState.WAITING)
    await gated.restart()
    job = gated.node_job("@0")
    busy = Mock(side_effect=sqlite3.OperationalError("database is locked"))

    with monkeypatch.context() as patch, tool_runtime_context(gated.context):

        def lock_after_admission(_child: DelegationChild, run: RunRecord) -> None:
            assert run.status is RunStatus.paused
            patch.setattr(recovery, "probe_child_storage", busy)

        with pytest.raises(DelegationPendingError, match="checkpoint is temporarily unavailable"):
            await continued_subagent_job(job, gated.jobs, reconcile_run=AsyncMock(side_effect=lock_after_admission))

    assert gated.jobs.awaiting_continuation() == (job,)
    assert await cards.decision("held") is None
    await gated.continue_agents()
    assert gated.node_job("@0").status == "cancelled"
    assert await cards.decision("held") == "denied"
    stopped = await _paused_run(gated)
    assert stopped is not None
    assert stopped.status is RunStatus.cancelled
    assert gated.counting_tool.lines == []


@pytest.mark.asyncio
async def test_approval_replaces_retained_spend_when_session_storage_returns(gated: WorkflowStack) -> None:
    """A startup snapshot counts until the paused turn can supply its actual receipts."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(answer("helped", usage(350_000, 0)), agent="helper")
    gated.child_script(
        calls(tool_call("run_subagent", "help", task="Help", agent_name="helper"), metrics=usage(100_000, 0)),
        calls(tool_call("append", "held", line="approved"), metrics=usage(300_000, 0)),
    )
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"] and _node(gated).state is WorkflowNodeState.WAITING)
    await gated.restart()

    child = delegation_child(gated.node_job("@0"))
    context = gated.context
    path = open_child_storage(context.config, context.runtime_paths, child_execution_identity(child)).path
    missing = path.rename(path.with_suffix(".offline"))
    try:
        assert await gated.recover() == [gated.run_id]
        binding = lookup_workflow_budget_binding(gated.run_id)
        assert binding is not None
        meter = binding.budget.meter_snapshot()
        assert meter.partial
        assert meter.spent_usd == pytest.approx(0.75)
    finally:
        missing.rename(path)

    spend_at_tool: list[float] = []
    gated.counting_tool.before_effect = lambda: spend_at_tool.append(binding.budget.total_spend_usd)
    gated.child_script(answer("sent", usage(50_000, 0)))
    await cards.decide("held")
    await gated.continue_agents()

    assert await gated.result("@0", "agent", _PROMPT) == "sent"
    assert spend_at_tool == pytest.approx([0.75])
    assert gated.counting_tool.lines == ["approved"]
    assert run_usage(gated.store, gated.run_id)["cost_usd"] == pytest.approx(0.80)


@pytest.mark.asyncio
async def test_restarted_approval_preserves_predecessor_request_tiers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A predecessor above the tier threshold in total can contain two below-threshold requests."""
    pricing = ModelPricing(
        input=1,
        output=2,
        tiers=[ModelPricingTier(above_input_tokens=100_000, input=6, output=2)],
    )
    async with approval_stack(tmp_path, monkeypatch, pricing=pricing) as gated:
        run = gated.store.get_run(gated.run_id)
        gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
        empty = answer("", usage(180_000, 0))
        reported = empty[0]
        assert isinstance(reported, UsageReported)
        split = (usage(90_000, 0).tokens,) * 2
        empty[0] = replace(reported, request_tokens=split)
        gated.child_script(
            empty,
            calls(tool_call("append", "held", line="approved"), metrics=usage(70_000, 0)),
            answer("sent", usage(30_000, 0)),
        )
        gated.script_agents(monkeypatch, provider=pipeline_provider)
        cards: _Cards = gated.cards  # type: ignore[attr-defined]
        await gated.submit("@0", "agent", _PROMPT)
        await gated.until(lambda: cards.asked == ["held"] and _node(gated).waiting_on == "approval")

        await gated.restart()
        await gated.continue_agents()
        await gated.until(lambda: cards.asked == ["held", "held"])
        assert await gated.recover() == [gated.run_id]
        binding = lookup_workflow_budget_binding(gated.run_id)
        assert binding is not None
        assert binding.budget.total_spend_usd == pytest.approx(0.25)
        await cards.decide("held")
        assert await gated.result("@0", "agent", _PROMPT) == "sent"
        assert gated.counting_tool.lines == ["approved"]
        [entry] = gated.tree_usage_entries()
        [predecessor] = [call for call in entry["provider_calls"] if "request_tokens" in call]
        assert predecessor["request_tokens"] == [tokens.to_dict() for tokens in split]
        assert predecessor["cost_usd"] == pytest.approx(0.18)
        assert entry["cost_usd"] == pytest.approx(0.28)
        assert entry["cost_unknown"] is False


@pytest.mark.asyncio
async def test_empty_response_retry_spend_does_not_block_sibling_approval(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dropped empty run has billable usage even though it has no replayable tool evidence."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    gated.child_script(
        answer("", usage(200_000, 0)),
        answer("retried", usage(100_000, 0)),
        calls(tool_call("append", "held", line="approved"), metrics=usage(400_000, 0)),
        answer("sent"),
    )
    gated.script_agents(monkeypatch, provider=pipeline_provider)
    assert await gated.result("@1", "agent", _PROMPT) == "retried"
    child = delegation_child(gated.node_job("@1"))
    storage = open_child_storage(gated.context.config, gated.context.runtime_paths, child_execution_identity(child))
    completed = storage.get_run(child.run_id)
    assert isinstance(completed, RunRecord)
    [empty_run_id] = predecessor_run_ids(completed.metadata)
    assert storage.get_run(empty_run_id) is None
    evidence = storage.run_provider_calls(child.session_id, [empty_run_id], include_members=False)
    assert evidence.complete
    assert evidence.value

    summary = gated.store.usage_summary(run.run_id)
    assert summary.totals["cost_usd"] == pytest.approx(0.30)
    assert not summary.has_unreadable_usage
    binding = lookup_workflow_budget_binding(run.run_id)
    assert binding is not None
    assert not binding.budget.has_unreadable_spend()

    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"] and _node(gated).waiting_on == "approval")
    await cards.decide("held")
    assert await gated.result("@0", "agent", _PROMPT) == "sent"
    assert gated.counting_tool.lines == ["approved"]


@pytest.mark.asyncio
async def test_billed_empty_response_retry_settles_approval_at_workflow_cap(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dropped attempt billed tokens but could not have made a mutating call."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(
        answer("", usage(200_000, 0)),
        calls(tool_call("append", "held", line="never written"), metrics=usage(400_000, 0)),
        answer("sibling used the remainder", usage(450_000, 0)),
    )
    gated.script_agents(monkeypatch, provider=pipeline_provider)
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"] and _node(gated).waiting_on == "approval")
    child = delegation_child(gated.node_job("@0"))
    config, paths = gated.context.config, gated.context.runtime_paths
    paused = await recovery.paused_for_approval(child, config, paths)
    assert paused is not None
    [empty_run_id] = predecessor_run_ids(paused.metadata)
    storage = open_child_storage(config, paths, child_execution_identity(child))
    assert storage.get_run(empty_run_id) is None
    evidence = storage.run_provider_calls(child.session_id, [empty_run_id], include_members=False)
    assert evidence.complete
    assert evidence.value

    assert await gated.result("@1", "agent", _PROMPT) == "sibling used the remainder"
    await cards.decide("held")
    await gated.until(lambda: _node(gated).state not in LIVE_NODE_STATES)

    assert _node(gated).state is WorkflowNodeState.CANCELLED
    assert delegation_child(gated.node_job("@0")).budget_stopped
    stopped = await _paused_run(gated)
    assert stopped is not None
    assert [tool.tool_call_id for tool in stopped.tools or () if tool.never_started] == ["held"]
    assert gated.counting_tool.lines == []
    summary = gated.store.usage_summary(run.run_id)
    assert not summary.has_unreadable_usage
    assert summary.by_node["@0"]["cost_usd"] == pytest.approx(0.60)
    assert summary.totals["cost_usd"] == pytest.approx(1.05)


@pytest.mark.asyncio
async def test_sibling_can_exhaust_workflow_while_card_is_open(gated: WorkflowStack) -> None:
    """A saved approval is not proof of dispatch: recheck spend before executing the approved call."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    model = gated.child_script(
        calls(tool_call("append", "held", line="never written"), metrics=usage(400_000, 0)),
        answer("sibling used the remainder", usage(650_000, 0)),
    )
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"])
    assert await gated.result("@1", "agent", _PROMPT) == "sibling used the remainder"
    await cards.decide("held")
    with pytest.raises(NodeFailed) as failed:
        await gated.result("@0", "agent", _PROMPT)
    assert failed.value.receipt.state == "cancelled"
    assert gated.counting_tool.lines == []
    assert len(model.requests) == 2
    frame = await _paused_run(gated)
    assert frame is not None
    assert frame.status is RunStatus.cancelled
    assert frame.tools is not None
    assert frame.tools[0].never_started
    facts = gated.store.get_run(run.run_id).budget_stop
    assert facts is not None
    assert (facts["binding_spend_usd"], facts["binding_cap_usd"]) == pytest.approx((1.05, 1.0))


@pytest.mark.asyncio
async def test_sibling_can_exhaust_workflow_during_approval_setup(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recheck the live cap after the approved child's resume setup yields to a sibling."""
    cards = await _pause_under_shared_cap(gated)
    gated.child_script(answer("sent"))
    release = asyncio.Event()
    model = gated.child_script([Await(release.wait), *answer("Sibling answer", usage(600_000, 0))], agent="helper")
    sibling = await gated.submit("@1", "agent", _PROMPT | {"agent": "helper"})
    await gated.until(lambda: model.requests)

    async def resolve_after_sibling(*_args: object, **_kwargs: object) -> Mock:
        budget = current_run_cost_budget()
        assert budget is not None
        assert budget.total_spend_usd == pytest.approx(0.45)
        release.set()
        assert (await gated.settled(sibling)).state == "completed"
        return Mock(knowledge=None, unavailable=())

    monkeypatch.setattr("mindroom.ai.resolve_agent_knowledge_access_async", resolve_after_sibling)
    await cards.decide("held")
    await gated.until(lambda: _node(gated).state not in LIVE_NODE_STATES)

    assert gated.counting_tool.calls == 0
    assert _node(gated).state is WorkflowNodeState.CANCELLED
    stopped = await _paused_run(gated)
    assert stopped is not None
    assert [tool.tool_call_id for tool in stopped.tools or () if tool.never_started] == ["held"]
    assert stopped.child_workflow_budget_stop
    assert delegation_child(gated.node_job("@0")).budget_stopped
    facts = gated.store.get_run(gated.run_id).budget_stop
    assert facts is not None
    assert (facts["binding_spend_usd"], facts["binding_cap_usd"]) == pytest.approx((1.05, 1.0))


async def _pause_under_shared_cap(gated: WorkflowStack) -> _Cards:
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "held", line="approved"), metrics=usage(450_000, 0)))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"] and _node(gated).waiting_on == "approval")
    return cards


@pytest.mark.asyncio
@pytest.mark.parametrize("sibling", ["unreadable", "unpriced", "started-without-checkpoint"])
async def test_restarted_approval_distinguishes_unreadable_sibling_spend(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    sibling: str,
) -> None:
    """A readable unpriced sibling isn't a storage loss like a failed read or a missing started turn."""
    cards = await _pause_under_shared_cap(gated)
    config, paths = gated.context.config, gated.context.runtime_paths
    model = gated.child_script([Await(asyncio.Event().wait)], agent="helper")
    await gated.submit("@1", "agent", _PROMPT | {"agent": "helper"})
    await gated.until(lambda: model.requests)
    child = delegation_child(gated.node_job("@1"))
    assert await recovery.read_child_run(child, config, paths) is None
    retained = await load_retained_subagent_turn(child, paths)
    assert retained is not None
    assert retained.record_locator
    assert retained.cost_usd is None

    # A crash can leave the run and its provider charges saved, but no cost in the sibling's retained snapshot.
    if sibling != "started-without-checkpoint":
        tokens = usage(800_000, 0).tokens
        record = RunRecord(
            run_id=child.run_id,
            session_id=child.session_id,
            user_id=child_execution_identity(child).requester_id,
            status=RunStatus.completed,
            content="Sibling answer",
            model_provider="openai",
            model="unpriced",
            metrics=RunMetrics(tokens=tokens),
            provider_calls=[
                ProviderCall(
                    provider_attempt_id="sibling-call",
                    provider="openai",
                    started_at=0,
                    duration_ms=20,
                    outcome="completed",
                    tokens=tokens,
                    cost_usd=0.80 if sibling == "unreadable" else None,
                ),
            ],
        )
        store = open_child_storage(config, paths, child_execution_identity(child))
        store.save_run(
            new_scope_session(session_id=child.session_id, scope=child_scope(child)),
            record,
            record_usage=True,
        )
        assert child_own_usage(record, config)[1] == (0.80 if sibling == "unreadable" else None)

    with monkeypatch.context() as patch:
        if sibling == "unreadable":
            _break_sibling_reads(patch, child.session_id)
        await gated.kill()
        gated.child_script(answer("sent"))
        await gated.continue_agents()
        if sibling != "unpriced":
            assert await cards.decision("held") == "denied"
            assert cards.asked == ["held"]
            run = gated.store.get_run(gated.run_id)
            await settle_agent(gated.engine, run, _node(gated), run.epoch, block=False)
            await _assert_unstarted_approval_failed(gated)
        else:
            await gated.until(lambda: cards.asked == ["held", "held"])
            await cards.decide("held")
            assert await gated.recover() == [gated.run_id]
            assert await gated.result("@0", "agent", _PROMPT) == "sent"
            assert gated.counting_tool.lines == ["approved"]


def _break_sibling_reads(monkeypatch: pytest.MonkeyPatch, session_id: str, *, missing: bool = False) -> None:
    def unreadable(config: Config, paths: RuntimePaths, identity: ToolExecutionIdentity) -> ConversationStore | None:
        if identity.session_id == session_id:
            if missing:
                return None
            msg = "sibling session unreadable"
            raise sqlite3.DatabaseError(msg)
        return probe_child_storage(config, paths, identity)

    monkeypatch.setattr(recovery, "probe_child_storage", unreadable)


async def _assert_unstarted_approval_failed(gated: WorkflowStack) -> None:
    assert _node(gated).state is WorkflowNodeState.FAILED
    assert gated.node_job("@0").status == "failed"
    stopped = await _paused_run(gated)
    assert stopped is not None
    assert stopped.status is RunStatus.error
    assert [tool.tool_call_id for tool in stopped.tools or () if tool.never_started] == ["held"]
    assert gated.counting_tool.lines == []


@pytest.mark.asyncio
@pytest.mark.parametrize("started", [False, True], ids=["never-started", "missing-started-run"])
async def test_restarted_approval_checks_missing_sibling_before_node_settlement(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    started: bool,
) -> None:
    """A failed sibling can still hide spend until replay posts its outcome."""
    cards = await _pause_under_shared_cap(gated)

    async def fail_sibling(*_args: object, **_kwargs: object) -> None:
        msg = "Sibling failed."
        raise OSError(msg)

    gated.child_script([Await(fail_sibling)], agent="helper")
    with monkeypatch.context() as patch:
        if not started:
            patch.setattr(execution, "start_child_turn", fail_sibling)
        patch.setattr(agent_nodes, "write_turn_usage", lambda *_args: asyncio.Event().wait())
        await gated.submit("@1", "agent", _PROMPT | {"agent": "helper"})
        await gated.until(lambda: gated.node_job("@1").status == "failed")
        child = delegation_child(gated.node_job("@1"))
        assert bool(child.record_locator) is started
        assert child.cost_usd is child.subagents_cost_usd is None
        assert _node(gated, "@1").state in LIVE_NODE_STATES
        config, paths = gated.context.config, gated.context.runtime_paths
        if started:
            storage = open_child_storage(config, paths, child_execution_identity(child))
            with storage.transaction(write=True) as connection:
                connection.execute(
                    f"DELETE FROM {storage.names.log_runs} WHERE run_id = ?",  # noqa: S608 - storage table name
                    (child.run_id,),
                )
        assert await recovery.read_child_run(child, config, paths) is None
        await gated.kill()

    gated.child_script(answer("sent"))
    await gated.continue_agents()
    await gated.until(lambda: len(cards.asked) == 2 or gated.node_job("@0").status == "failed")
    if started:
        assert cards.asked == ["held"]
        assert await cards.decision("held") == "denied"
        assert gated.counting_tool.lines == []
    else:
        assert cards.asked == ["held", "held"]
        await cards.decide("held")
        assert await gated.recover() == [gated.run_id]
        assert await gated.result("@0", "agent", _PROMPT) == "sent"


async def _settle_sibling(gated: WorkflowStack, monkeypatch: pytest.MonkeyPatch, *, unreadable: bool) -> None:
    release = asyncio.Event()
    model = gated.child_script([Await(release.wait), *answer("Sibling answer", usage(100_000, 0))], agent="helper")
    with monkeypatch.context() as patch:
        if not unreadable:
            config = gated.context.config
            unpriced = ModelConfig(provider="openai", id="unpriced")
            patch.setitem(config.models, "unpriced", unpriced)
            patch.setattr(config.agents["helper"], "model", "unpriced")
            model.identity = model_identity(unpriced)
        await gated.submit("@1", "agent", _PROMPT | {"agent": "helper"})
        if unreadable:
            _break_sibling_reads(patch, delegation_child(gated.node_job("@1")).session_id)
        release.set()
        await gated.until(lambda: _node(gated, "@1").state not in LIVE_NODE_STATES)
    sibling = _node(gated, "@1")
    assert sibling.state is (WorkflowNodeState.INDETERMINATE if unreadable else WorkflowNodeState.COMPLETED)
    assert gated.store.node_usage(gated.run_id, sibling.key, sibling.generation)["cost_unknown"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("remaining_fault", [None, "durable-floor", "sibling-checkpoint"])
async def test_recovered_approval_clears_only_its_own_checkpoint_fault(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    remaining_fault: str | None,
) -> None:
    """The admission reread replaces the pause's transient fault, not other missing spend."""
    await _pause_under_shared_cap(gated)
    paths = gated.context.runtime_paths
    child = await load_retained_subagent_turn(delegation_child(gated.node_job("@0")), paths)
    assert child is not None
    assert child.cost_usd == pytest.approx(0.45)
    if remaining_fault == "durable-floor":
        await _settle_sibling(gated, monkeypatch, unreadable=True)
    elif remaining_fault == "sibling-checkpoint":
        model = gated.child_script([Await(asyncio.Event().wait)], agent="helper")
        await gated.submit("@1", "agent", _PROMPT | {"agent": "helper"})
        await gated.until(lambda: model.requests)
    await gated.kill()
    run = gated.store.get_run(gated.run_id)

    def unreadable(*_args: object, **_kwargs: object) -> None:
        msg = "checkpoint storage temporarily unreadable"
        raise sqlite3.DatabaseError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(recovery, "probe_child_storage", unreadable)
        assert await gated.engine.ensure_run_budget(run)
    binding = lookup_workflow_budget_binding(run.run_id)
    assert binding is not None
    assert binding.budget.has_unreadable_spend()

    node = _node(gated)
    admission = await gated.engine.admit_node_turn(run.run_id, node.key, node.generation, child=child)
    assert binding.budget.total_spend_usd == pytest.approx(0.55 if remaining_fault == "durable-floor" else 0.45)
    assert binding.budget.has_unreadable_spend() is (remaining_fault is not None)
    if remaining_fault is None:
        assert isinstance(admission, NodeAdmission)
    else:
        assert isinstance(admission, NodeAdmissionRefusal)
        assert admission.limit is None


@pytest.mark.asyncio
async def test_budget_recovery_retries_when_a_sibling_posts_zero_cost(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even a free settlement invalidates an unreadable checkpoint collected during recovery."""
    cards = await _pause_under_shared_cap(gated)
    gated.child_script(answer("Free sibling answer"), agent="helper")
    with monkeypatch.context() as patch:
        patch.setattr(agent_nodes, "write_turn_usage", lambda *_args: asyncio.Event().wait())
        await gated.submit("@1", "agent", _PROMPT | {"agent": "helper"})
        await gated.until(lambda: gated.node_job("@1").status == "completed")
        await gated.kill()

    run = gated.store.get_run(gated.run_id)
    read = agent_nodes.AgentRuntime.budget_checkpoints

    async def settle_during_scan(
        runtime: AgentRuntime,
        node: WorkflowNode,
        summary: UsageSummary,
    ) -> list[BudgetCheckpoint] | None:
        if node.key == "@1":
            # The scan sees a missing checkpoint, but another reader settles the job before validation.
            assert gated.store.add_usage(run.run_id, node.key, node.generation, 1, node.attempt, {"cost_usd": 0.0})
            assert await gated.engine.settle_node(node, run.epoch, state=WorkflowNodeState.COMPLETED, result="Free")
            return None
        return await read(runtime, node, summary)

    with monkeypatch.context() as patch:
        patch.setattr(agent_nodes.AgentRuntime, "budget_checkpoints", settle_during_scan)
        with pytest.raises(DelegationPendingError, match="moved while recovering"):
            await gated.engine.ensure_run_budget(run)

    sibling = _node(gated, "@1")
    posted = gated.store.node_usage(run.run_id, sibling.key, sibling.generation)
    assert (posted["cost_usd"], posted["cost_unknown"]) == (0.0, False)
    assert lookup_workflow_budget_binding(run.run_id) is None
    await gated.continue_agents()
    await gated.until(lambda: cards.asked == ["held", "held"] or gated.node_job("@0").status == "failed")
    assert cards.asked == ["held", "held"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sibling_tokens", "durable_fault", "already_posted"),
    [(100_000, False, False), (700_000, False, False), (100_000, True, False), (300_000, False, True)],
    ids=["affordable", "over-cap", "durable-floor", "already-posted"],
)
async def test_settled_sibling_replaces_unreadable_checkpoint(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    sibling_tokens: int,
    *,
    durable_fault: bool,
    already_posted: bool,
) -> None:
    """Settling a readable sibling charges its spend and clears only its transient fault."""
    cards = await _pause_under_shared_cap(gated)
    if durable_fault:
        await _settle_sibling(gated, monkeypatch, unreadable=True)
    gated.child_script(answer("Sibling answer", usage(sibling_tokens, 0)), agent="helper")
    with monkeypatch.context() as patch:
        # Model the completed run having provider usage but no cost on the retained job/handle snapshots.
        patch.setattr(lifecycle, "price_child", AsyncMock(return_value=(None, None)))
        target, method = (gated.engine, "settle_node") if already_posted else (agent_nodes, "write_turn_usage")
        patch.setattr(target, method, lambda *_args, **_kwargs: asyncio.Event().wait())
        await gated.submit("@2", "agent", _PROMPT | {"agent": "helper"})
        await gated.until(lambda: gated.node_job("@2").status == "completed")
        if already_posted:
            await gated.until(lambda: gated.store.usage_summary(gated.run_id).totals["cost_usd"] > 0)
        assert _node(gated, "@2").state in LIVE_NODE_STATES
        child = delegation_child(gated.node_job("@2"))
        assert child.cost_usd is None
        await gated.kill()

    run = gated.store.get_run(gated.run_id)
    with monkeypatch.context() as patch:
        _break_sibling_reads(patch, child.session_id)
        assert await gated.engine.ensure_run_budget(run)
    binding = lookup_workflow_budget_binding(run.run_id)
    assert binding is not None
    assert binding.budget.has_unreadable_spend()
    await settle_agent(gated.engine, run, _node(gated, "@2"), run.epoch, block=False)
    sibling = _node(gated, "@2")
    assert sibling.state is WorkflowNodeState.COMPLETED
    posted = gated.store.node_usage(run.run_id, sibling.key, sibling.generation)
    assert posted["cost_usd"] == pytest.approx(sibling_tokens / 1_000_000)
    assert posted["cost_unknown"] is False
    assert gated.store.usage_summary(run.run_id).has_unreadable_usage is durable_fault
    assert binding.budget.has_unreadable_spend() is durable_fault
    spend = 0.45 + sibling_tokens / 1_000_000 + (0.10 if durable_fault else 0)
    assert binding.budget.total_spend_usd == pytest.approx(spend)

    await gated.continue_agents()
    if spend < 1.00 and not durable_fault:
        await gated.until(lambda: cards.asked == ["held", "held"])
        assert await cards.decision("held") is None
    else:
        assert cards.asked == ["held"]
        assert await cards.decision("held") == "denied"
        facts = delegation_child(gated.node_job("@0")).budget_status
        if durable_fault:
            assert facts is None
        else:
            assert facts is not None
            assert (facts["binding_spend_usd"], facts["binding_cap_usd"]) == pytest.approx((1.15, 1.00))


@pytest.mark.asyncio
async def test_open_approval_refuses_when_a_sibling_outcome_becomes_unreadable(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Approval rechecks shared spend immediately before executing, even without a restart."""
    cards = await _pause_under_shared_cap(gated)
    await _settle_sibling(gated, monkeypatch, unreadable=True)
    gated.child_script(answer("sent"))
    await cards.decide("held")
    await gated.until(lambda: _node(gated).state not in LIVE_NODE_STATES)
    await _assert_unstarted_approval_failed(gated)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("turn", "used"),
    [
        (1, {"cost_usd": 0.60, "cost_unknown": True}),
        (1, {"cost_usd": None, "cost_unknown": True}),
        ("cut:legacy", {"cost_usd": 0.60, "cost_unknown": True, "mutation_unknown": True}),
    ],
    ids=["inclusive", "indeterminate-null", "earlier-turn"],
)
async def test_restarted_approval_preserves_legacy_unreadable_spend(
    gated: WorkflowStack,
    turn: int | str,
    used: dict[str, object],
) -> None:
    """Legacy fallbacks omitted cost_unreadable but cannot prove headroom under a capped workflow."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    gated.child_script(calls(tool_call("append", "held", line="never written"), metrics=usage(200_000, 0)))
    await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"] and _node(gated).waiting_on == "approval")
    assert gated.store.add_usage(run.run_id, "@1", 1, turn, run.attempt, used)

    await gated.kill()
    summary = gated.store.usage_summary(run.run_id)
    assert summary.totals["cost_usd"] == pytest.approx(0.0 if used["cost_usd"] is None else 0.60)
    await gated.continue_agents()
    await gated.until(lambda: len(cards.asked) == 2 or gated.node_job("@0").status == "failed")

    assert cards.asked == ["held"]
    assert summary.has_unreadable_usage
    assert await cards.decision("held") == "denied"
    await settle_agent(gated.engine, run, _node(gated), run.epoch, block=False)
    await _assert_unstarted_approval_failed(gated)


@pytest.mark.asyncio
@pytest.mark.parametrize("unreadable", [True, False], ids=["unreadable", "unpriced"])
async def test_restart_preserves_settled_sibling_spend_provenance(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    unreadable: bool,
) -> None:
    """Only an unreadable terminal sibling, not a readable unpriced one, blocks reopening an approval."""
    cards = await _pause_under_shared_cap(gated)
    await _settle_sibling(gated, monkeypatch, unreadable=unreadable)
    assert await cards.decision("held") is None

    await gated.kill()
    gated.child_script(answer("sent"))
    await gated.continue_agents()
    await gated.until(lambda: len(cards.asked) == 2 or gated.node_job("@0").status == "failed")
    if unreadable:
        assert cards.asked == ["held"]
        assert await cards.decision("held") == "denied"
        run = gated.store.get_run(gated.run_id)
        await settle_agent(gated.engine, run, _node(gated), run.epoch, block=False)
        await _assert_unstarted_approval_failed(gated)
    else:
        assert cards.asked == ["held", "held"]
        await cards.decide("held")
        assert await gated.recover() == [gated.run_id]
        assert await gated.result("@0", "agent", _PROMPT) == "sent"
        assert gated.counting_tool.lines == ["approved"]


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True], ids=["live", "restart"])
@pytest.mark.parametrize("started", [False, True], ids=["startup-failure", "missing-started-run"])
async def test_failed_sibling_blocks_approval_only_if_it_started(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    restart: bool,
    started: bool,
) -> None:
    """A fresh startup failure spends nothing; a missing run that reached execution may have spent the headroom."""
    cards = await _pause_under_shared_cap(gated)
    release = asyncio.Event()

    async def fail_sibling(*_args: object, **_kwargs: object) -> None:
        msg = "Sibling failed."
        raise OSError(msg)

    model = gated.child_script([Await(release.wait), Await(fail_sibling)], agent="helper")
    with monkeypatch.context() as patch:
        if not started:
            patch.setattr(execution, "start_child_turn", fail_sibling)
        sibling = await gated.submit("@1", "agent", _PROMPT | {"agent": "helper"})
        if started:
            await gated.until(lambda: model.requests)
            _break_sibling_reads(patch, delegation_child(gated.node_job("@1")).session_id, missing=True)
            release.set()
        assert (await gated.settled(sibling)).state == "failed"
        child = delegation_child(gated.node_job("@1"))
        assert bool(child.record_locator) is started
        assert child.cost_usd is child.subagents_cost_usd is None
        assert len(model.requests) == int(started)
        assert await recovery.read_child_run(child, gated.context.config, gated.context.runtime_paths) is None

    if restart:
        await gated.kill()
    assert gated.tree_usage_entries() == [{"cost_usd": None, "cost_unknown": True, "cost_unreadable": started}]
    assert gated.store.usage_summary(gated.run_id).has_unreadable_usage is started
    gated.child_script(answer("sent"))
    if restart:
        await gated.continue_agents()
        await gated.until(lambda: len(cards.asked) == 2 or gated.node_job("@0").status == "failed")
        if started:
            assert await cards.decision("held") == "denied"
            run = gated.store.get_run(gated.run_id)
            await settle_agent(gated.engine, run, _node(gated), run.epoch, block=False)
        else:
            assert cards.asked == ["held", "held"]
            await gated.recover()
    if not (restart and started):
        await cards.decide("held")
    if started:
        await gated.until(lambda: _node(gated).state not in LIVE_NODE_STATES)
        await _assert_unstarted_approval_failed(gated)
    else:
        assert await gated.result("@0", "agent", _PROMPT) == "sent"
        assert gated.counting_tool.lines == ["approved"]


@pytest.mark.asyncio
@pytest.mark.parametrize("unreadable_sibling", [False, True], ids=["read-recovers", "sibling-unresolved"])
async def test_approval_rechecks_transiently_unreadable_pause_spend(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    unreadable_sibling: bool,
) -> None:
    """A complete pre-dispatch read clears the pause's fault, but not an unresolved sibling's fault."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    error = sqlite3.OperationalError("database is busy")
    error.sqlite_errorcode = sqlite3.SQLITE_BUSY
    with monkeypatch.context() as patch:
        # This storage opener is used only by price_child, not when saving the pause or reading it for approval.
        patch.setattr(lifecycle, "open_child_storage", Mock(side_effect=error))
        await _pause_after_model_switch(gated, monkeypatch, (50_000, 400_000), node_cap=False)
    binding = lookup_workflow_budget_binding(gated.run_id)
    assert binding is not None
    assert binding.budget.has_unreadable_spend()
    if unreadable_sibling:
        await _settle_sibling(gated, monkeypatch, unreadable=True)

    await cards.decide("held")
    if unreadable_sibling:
        await gated.until(lambda: _node(gated).state not in LIVE_NODE_STATES)
        assert gated.node_job("@0").status == "failed"
        stopped = await _paused_run(gated)
        assert stopped is not None
        assert [tool.tool_call_id for tool in stopped.tools or () if tool.never_started] == ["held"]
        assert gated.counting_tool.lines == []
    else:
        assert await gated.result("@0", "agent", _PROMPT) == "sent"
        assert gated.counting_tool.lines == ["approved"]


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True], ids=["before-execution", "before-card-reopens"])
@pytest.mark.parametrize("crosses_after_approval", [False, True], ids=["already-exhausted", "exhausted-after-resume"])
async def test_approval_prices_billed_predecessor_after_model_switch(
    gated: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    restart: bool,
    crosses_after_approval: bool,
) -> None:
    """Billed predecessor calls count even when the carried metrics do not include their cost."""
    run = gated.store.get_run(gated.run_id)
    gated.store.update_run(run.run_id, run.epoch, max_cost_usd=1.0)
    config, paths = gated.context.config, gated.context.runtime_paths
    config.agents["watcher"].tools = [*config.agents["watcher"].tools, "thread_model"]
    config.agents["watcher"].allowed_subagent_models = ["default", "alternate"]
    config.models["alternate"] = ModelConfig(provider="openai", id="alternate", pricing=ModelPricing(input=1, output=2))
    cards: _Cards = gated.cards  # type: ignore[attr-defined]
    model = gated.child_script(
        calls(
            tool_call("thread_model", "switch", action="switch", model_name="alternate", when="after-toolcall"),
            metrics=usage(50_000, 0),
        ),
        calls(
            tool_call("append", "held", line="approved"),
            metrics=usage(200_000 if crosses_after_approval else 400_000, 0),
        ),
        calls(tool_call("text", "inspect", size=1), metrics=usage(300_000, 0)),
        answer("The cap should block this request."),
    )
    gated.script_agents(monkeypatch, provider=pipeline_provider)
    held = await gated.submit("@0", "agent", _PROMPT)
    await gated.until(lambda: cards.asked == ["held"])
    child = delegation_child(gated.node_job("@0"))
    paused = await recovery.paused_for_approval(child, config, paths)
    assert paused is not None
    [prior_id] = prior_usage_by_run(paused.metadata)
    storage = open_child_storage(config, paths, child_execution_identity(child))
    billed = ProviderCall(
        provider_attempt_id="billed-retry",
        provider="openai",
        started_at=0,
        duration_ms=20,
        outcome="failed",
        cost_usd=0.60,
        tokens=usage(600_000, 0).tokens,
    )
    with storage.transaction(write=True) as connection:
        connection.execute(
            f"UPDATE {storage.names.usage} SET usage_data = json_insert(usage_data, '$.provider_calls[#]', json(?)) "  # noqa: S608 - storage table name
            "WHERE session_id = ? AND run_id = ?",
            (json.dumps(billed.to_dict()), child.session_id, prior_id),
        )
    if restart:
        await gated.kill()
        await gated.continue_agents()
        if crosses_after_approval:
            await gated.until(lambda: cards.asked == ["held", "held"])
            assert await gated.recover() == [gated.run_id]
            held = await gated.submit("@0", "agent", _PROMPT)
        else:
            assert cards.asked == ["held"]
            assert await cards.decision("held") == "denied"
    if not restart or crosses_after_approval:
        await cards.decide("held")
        await gated.settled(held)
    assert gated.counting_tool.lines == (["approved"] if crosses_after_approval else [])
    assert len(model.requests) == (3 if crosses_after_approval else 2)
    facts = delegation_child(gated.node_job("@0")).budget_status
    assert facts is not None
    assert (facts["binding_spend_usd"], facts["binding_cap_usd"]) == pytest.approx(
        (1.15 if crosses_after_approval else 1.05, 1.0),
    )
