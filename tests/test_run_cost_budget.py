"""Live cost accounting, branch fairness, and scope isolation."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from mindroom.budgets.run_budget import (
    BudgetLimit,
    RunCostBudget,
    RunCostMeterSnapshot,
    WallTimeBudget,
    caller_budget_headroom,
    current_run_cost_budget,
    lookup_workflow_budget_binding,
    register_workflow_budget,
    run_cost_budget_scope,
    unregister_workflow_budget,
)


@pytest.mark.parametrize(("limit", "fraction"), [(0, 0.75), (float("inf"), 0.75), (1, 0), (1, 1.01), (1, True)])
def test_budget_rejects_invalid_limits(limit: float, fraction: float) -> None:
    """The run and child pool both have a valid finite limit."""
    with pytest.raises(ValueError, match=r"max_cost_usd|child_budget_fraction"):
        RunCostBudget(limit, fraction)


@pytest.mark.parametrize("invalid", [False, float("nan"), float("inf"), -1, 10**400])
def test_observed_spend_validation(invalid: float) -> None:
    """Observed spend can be zero, but cannot be negative, infinite, or a boolean."""
    with pytest.raises(ValueError, match="Observed total USD"):
        RunCostBudget(1).record_observed_total_usd(invalid)


def test_observed_spend_is_a_floor_only_on_the_outer_ledger() -> None:
    """Observed dollars constrain run headroom but are never added to local or child charges."""
    session = RunCostBudget(1)
    send = session.for_send(0.4, 1)
    send.register_child("node", None, 0.3)
    send.record_spend("node", 0.1, is_child=True, unknown=True)
    send.record_observed_total_usd(0.6)
    send.record_observed_total_usd(0.5)
    assert send.meter_snapshot() == RunCostMeterSnapshot(
        spent_usd=0.1,
        limit_usd=0.4,
        remaining_usd=pytest.approx(0.3),
        self_usd=0.0,
        subagents_usd=0.1,
        partial=True,
        child_pool_usd=0.4,
        child_pool_spent_usd=0.1,
        headroom_partial=True,
    )
    assert send.remaining_for_child("node") == pytest.approx(0.2)
    send.record_observed_total_usd(0.9)
    assert send.meter_snapshot() == RunCostMeterSnapshot(
        spent_usd=0.9,
        limit_usd=1,
        remaining_usd=pytest.approx(0.1),
        self_usd=0.0,
        subagents_usd=0.1,
        partial=True,
        child_pool_usd=0.4,
        child_pool_spent_usd=0.1,
        headroom_partial=True,
    )
    assert send.meter_snapshot().unattributed_usd == pytest.approx(0.8)
    assert send.meter_snapshot().child_remaining_usd == pytest.approx(0.1)
    send.record_spend("root", 1, is_child=False)
    assert session.total_spend_usd == pytest.approx(1.1)
    assert session.child_spend_usd == send.child_spend_usd == 0.1
    assert session.meter_snapshot().unattributed_usd == 0.0
    assert send.child_limit_decision("node", request_index=1)[0] == "stop"


def test_meter_finds_the_exhausted_pool_separately_from_the_run_ledger() -> None:
    """A grandparent pool can be exhausted while the innermost run cap still has headroom."""
    host = RunCostBudget(4, child_budget_fraction=0.25)
    host.record_spend("earlier", 0.75, is_child=True)
    send = host.for_send(3, 0.75).for_send(2, 0.75)
    send.record_spend("child", 0.25, is_child=True)
    send.record_spend("root", 0.25, is_child=False)

    meter = send.meter_snapshot()
    assert (meter.spent_usd, meter.limit_usd, meter.remaining_usd) == (0.5, 2, 1.5)
    assert (meter.self_usd, meter.subagents_usd) == (0.25, 0.25)
    assert (meter.child_pool_spent_usd, meter.child_pool_usd) == (1, 1)
    assert meter.child_remaining_usd == send.remaining_for_child(None) == 0
    assert send.remaining_child_usd == 0
    assert send.children_exhausted
    status = send.format_budget_status(stop=send.child_admission_limit(None))
    assert status["limiting_scope"] == "child_pool"
    assert (status["child_spend_usd"], status["child_pool_cap_usd"], status["child_remaining_usd"]) == (1, 1, 0)


def test_unknown_spend_on_a_nonbinding_ledger_still_bounds_effective_headroom() -> None:
    """A priced send does not make the session's remaining budget exact."""
    session = RunCostBudget(1)
    session.record_spend("earlier", None, is_child=False, unknown=True)
    send = session.for_send(0.5, 1)
    send.record_spend("root", 0.125, is_child=False)

    meter = send.meter_snapshot()
    assert (meter.spent_usd, meter.remaining_usd, meter.child_remaining_usd) == (0.125, 0.375, 0.375)
    assert not meter.partial
    assert meter.headroom_partial


def test_lower_reconciled_price_clears_partial_without_reducing_spend() -> None:
    """A lower final price clears the provisional plus marker on both send and session ledgers."""
    session = RunCostBudget(2)
    send = session.for_send(1, 1)
    send.record_spend("request", 0.25, is_child=False, unknown=True)
    assert send.meter_snapshot().partial
    assert send.meter_snapshot().headroom_partial

    send.record_spend("request", 0.20, is_child=False)
    for budget in (send, session):
        meter = budget.meter_snapshot()
        assert meter.spent_usd == 0.25
        assert not meter.partial
        assert not meter.headroom_partial


def test_meter_distinguishes_unpriced_spend_from_observed_zero() -> None:
    """Unknown spend still reports the cap; a zero observation is not the absence of one."""
    budget = RunCostBudget(1)
    budget.record_spend("root", None, is_child=False, unknown=True)
    assert budget.meter_snapshot().spent_usd is None
    budget.record_observed_total_usd(0)
    assert budget.meter_snapshot().spent_usd == 0.0
    assert budget.meter_snapshot().partial


def test_partial_spend_clears_only_when_its_source_reconciles() -> None:
    """A no-usage observation and another key cannot clear a partial cost."""
    budget = RunCostBudget(1)
    budget.record_spend("root", 0.1, is_child=False, unknown=True)
    budget.record_spend("root", None, is_child=False)
    budget.record_spend("child", 0.2, is_child=True)
    assert budget.meter_snapshot().partial
    budget.record_spend("root", 0.1, is_child=False)
    assert not budget.meter_snapshot().partial

    budget.record_spend("root", 0.1, is_child=False, unknown=True)
    budget.record_spend("child", None, is_child=True, unknown=True)
    budget.record_spend("child", 0.3, is_child=True)
    assert budget.meter_snapshot().partial
    budget.record_spend("root", 0.1, is_child=False)
    meter = budget.meter_snapshot()
    assert not meter.partial
    assert (meter.spent_usd, meter.self_usd, meter.subagents_usd) == (0.4, 0.1, 0.3)


@pytest.mark.parametrize(("start", "seconds"), [(True, 1), (float("inf"), 1), (0, True), (0, 0), (0, float("nan"))])
def test_wall_time_requires_a_valid_window(start: float, seconds: float) -> None:
    """A finite monotonic window has positive length."""
    with pytest.raises(ValueError, match="WallTimeBudget"):
        WallTimeBudget(start, seconds)
    wall = WallTimeBudget(1, 3)
    assert wall.elapsed_seconds(now=0) == 0
    assert wall.elapsed_seconds(now=7) == 6


def test_cumulative_own_spend_is_monotonic_across_parallel_branches() -> None:
    """A final or out-of-order report never re-charges a root, sibling, or grandchild."""
    budget = RunCostBudget(1)
    budget.record_spend("root", 0.1, is_child=False)
    for key, branch in [("left", None), ("right", None), ("grandchild", "left")]:
        budget.register_child(key, branch, None)
    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = [("left", 0.3), ("left", 0.25), ("right", 0.3), ("right", 0.3), ("grandchild", 0.15)]
        list(pool.map(lambda report: budget.record_spend(*report, is_child=True), reports))
    budget.record_spend("root", 0.08, is_child=False)

    assert budget.child_spend_usd == pytest.approx(0.75)
    assert budget.total_spend_usd == pytest.approx(0.85)
    assert budget.remaining_for_child(None) == 0
    assert budget.remaining_run_usd == pytest.approx(0.15)


def test_fair_share_includes_grandchildren_and_moves_when_siblings_finish() -> None:
    """One branch cannot use its sibling's share, even by delegating farther down."""
    budget = RunCostBudget(1)
    for key, branch in [("left", None), ("right", None), ("grandchild", "left")]:
        budget.register_child(key, branch, None)
    budget.record_spend("left", 0.15, is_child=True)
    budget.record_spend("grandchild", 0.24, is_child=True)
    assert budget.remaining_for_child(None) > 0
    assert budget.child_limit_decision("grandchild", request_index=1)[0] == "wrap_up"
    assert budget.child_limit_decision("grandchild", request_index=2)[0] == "stop"
    assert budget.child_limit_decision("left", request_index=1)[0] == "wrap_up"
    assert budget.child_limit_decision("right", request_index=0)[0] == "allow"
    budget.unregister_child("left")
    budget.record_spend("right", 0.35, is_child=True)
    assert budget.child_limit_decision("right", request_index=1)[0] == "allow"


def test_explicit_cap_limits_only_its_own_subtree() -> None:
    """A cap on a nested delegate includes its descendants, not the rest of its branch."""
    budget = RunCostBudget(1)
    budget.register_child("branch", None, None)
    budget.register_child("capped", "branch", 0.1)
    budget.register_child("leaf", "capped", None)
    budget.record_spend("branch", 0.2, is_child=True)
    budget.record_spend("capped", 0.08, is_child=True)
    assert budget.remaining_for_child("leaf") == pytest.approx(0.02)
    budget.record_spend("leaf", 0.03, is_child=True)
    assert budget.remaining_for_child("capped") == 0
    assert budget.child_limit_decision("leaf", request_index=1)[0] == "stop"
    assert budget.child_limit_decision("branch", request_index=1)[0] == "allow"
    refused = json.loads(budget.child_refusal("leaf"))["budget_stopped"]
    assert refused["limiting_scope"] == "explicit_cap"
    assert refused["explicit_cap_usd"] == 0.1
    assert refused["explicit_spend_usd"] == pytest.approx(0.11)
    assert refused["explicit_remaining_usd"] == 0
    assert refused["child_spend_usd"] == pytest.approx(0.31)
    assert refused["can_admit_children"] is False
    assert budget.remaining_for_child("branch") == pytest.approx(0.44)


def test_child_cap_meter_uses_only_the_current_attempt_and_its_descendants() -> None:
    """Historical or unrelated unknown costs do not make the current cap meter partial."""
    budget = RunCostBudget(2)
    budget.register_child("previous", None, 1)
    budget.record_spend("previous", 0.80, is_child=True, unknown=True)
    budget.register_child("continued", None, 0.20)
    budget.register_child("descendant", "continued", None)
    assert budget.child_cap_meter("descendant") == (BudgetLimit("explicit_cap", 0, 0.20), False)

    budget.record_spend("continued", 0.01, is_child=True)
    budget.record_spend("descendant", 0.01, is_child=True)
    cap, partial = budget.child_cap_meter("continued")
    assert cap is not None
    assert (cap.spent_usd, cap.cap_usd, cap.remaining_usd) == pytest.approx((0.02, 0.20, 0.18))
    assert not partial

    budget.record_spend("descendant", 0.01, is_child=True, unknown=True)
    assert budget.child_cap_meter("continued") == (cap, True)


@pytest.mark.parametrize(
    ("node_cap", "binding"),
    [
        (None, BudgetLimit("explicit_cap", 0.1875, 0.30)),
        (0.25, BudgetLimit("explicit_cap", 0.1875, 0.30)),
        (0.125, BudgetLimit("explicit_cap", 0.0625, 0.125)),
    ],
    ids=["no-node-cap", "workflow-tighter", "node-tighter"],
)
def test_child_cap_meter_uses_the_binding_workflow_or_node_cap(node_cap: float | None, binding: BudgetLimit) -> None:
    """The workflow cap counts sibling spend; the node cap counts only its subtree."""
    budget = RunCostBudget(2)
    budget.register_workflow_scope("workflow", parent=None, explicit_cap_usd=0.30)
    budget.register_child("node", None, node_cap, cap_parent="workflow")
    budget.register_child("sibling", None, None, cap_parent="workflow")
    budget.record_spend("node", 0.0625, is_child=True)
    budget.record_spend("sibling", 0.125, is_child=True)

    assert budget.child_cap_meter("node") == (binding, False)
    assert budget.child_admission_limit("node") == binding


def test_child_cap_meter_reads_the_session_ledger_and_its_spend_completeness() -> None:
    """A session-only workflow cap sees sibling spend that never belonged to the current send."""
    session = RunCostBudget(2)
    budget = session.for_send(1, 0.75)
    budget.register_child("node", None, 0.50, cap_parent="workflow")
    session.register_workflow_scope("workflow", parent=None, explicit_cap_usd=0.30)
    session.register_child("sibling", None, None, cap_parent="workflow")
    budget.record_spend("node", 0.0625, is_child=True)
    session.record_spend("sibling", 0.125, is_child=True, unknown=True)

    assert budget.child_cap_meter("node") == (BudgetLimit("explicit_cap", 0.1875, 0.30), True)


@pytest.mark.parametrize("sibling_partial", [False, True], ids=["closest", "partial"])
def test_child_cap_meter_breaks_headroom_ties_by_completeness_then_distance(*, sibling_partial: bool) -> None:
    """At equal headroom prefer the partial cap, otherwise the nearest cap even on an outer ledger."""
    session = RunCostBudget(2)
    budget = session.for_send(1, 0.75)
    budget.register_workflow_scope("workflow", parent=None, explicit_cap_usd=0.375)
    budget.register_child("node", None, None, cap_parent="workflow")
    session.register_child("node", None, 0.25, cap_parent="workflow")
    budget.register_child("sibling", None, None, cap_parent="workflow")
    budget.record_spend("node", 0.0625, is_child=True)
    budget.record_spend("sibling", 0.125, is_child=True, unknown=sibling_partial)

    if sibling_partial:
        expected = BudgetLimit("explicit_cap", 0.1875, 0.375)
    else:
        expected = BudgetLimit("explicit_cap", 0.0625, 0.25)
    assert budget.child_cap_meter("node") == (expected, sibling_partial)


def test_workflow_cap_spans_parallel_nodes_without_taking_a_branch_share() -> None:
    """Parallel nodes keep independent shares while they and their delegates share one workflow cap."""
    session = RunCostBudget(1)
    budget = session.for_send(None, 0.75)
    budget.register_workflow_scope("outer", parent=None, explicit_cap_usd=0.6)
    budget.register_workflow_scope("inner", parent="outer", explicit_cap_usd=0.5)
    left, right = ("wf", "left", 1), ("wf", "right", 1)
    budget.register_child("left", None, 0.4, workflow_branch=left, cap_parent="outer")
    budget.register_child("right", None, None, workflow_branch=right, cap_parent="inner")
    budget.register_child("grandchild", "right", None)
    budget.record_spend("left", 0.31, is_child=True)
    assert budget.child_limit_decision("left", request_index=1)[0] == "allow"
    assert budget.remaining_for_child("left") == pytest.approx(0.09)
    assert budget.remaining_for_child("grandchild") == pytest.approx(0.29)

    budget.record_spend("grandchild", 0.29, is_child=True)
    assert session.remaining_for_child("inner") == 0
    assert budget.child_limit_decision("left", request_index=1)[0] == "stop"
    assert budget.child_limit_decision("grandchild", request_index=1)[0] == "stop"
    assert budget.child_admission_limit("inner").remaining_usd == 0


@pytest.mark.parametrize(
    ("spend", "request_index", "expected"),
    [(0.089, 1, "allow"), (0.095, 1, "wrap_up"), (0.095, 0, "wrap_up"), (0.10, 1, "stop")],
)
def test_full_child_pool_wraps_below_the_hard_cap(spend: float, request_index: int, expected: str) -> None:
    """A standalone child gets one synthesis request between the soft and hard limits, even on resume."""
    budget = RunCostBudget(0.10, child_budget_fraction=1)
    budget.register_child("child", None, 0.10)
    budget.record_spend("child", spend, is_child=True)
    decision, stop = budget.child_limit_decision("child", request_index=request_index)
    assert decision == expected
    if expected != "allow":
        status = budget.format_budget_status(stop=stop, scope_key="child")
        assert status["limiting_scope"] == "explicit_cap"
        assert status["explicit_cap_usd"] == 0.10
        assert status["explicit_spend_usd"] == spend
        assert status["explicit_remaining_usd"] == pytest.approx(0.10 - spend)
    if expected == "wrap_up":
        assert budget.child_limit_decision("child", request_index=request_index + 1)[0] == "stop"


def test_restoring_receipts_skips_subtrees_the_ledger_already_tracks() -> None:
    """Restoring a pause adds missing receipts once, not inclusive totals for live-accounted descendants."""
    budget = RunCostBudget(2)
    budget.register_child("parent", None, 1.0)
    budget.register_child("child", "parent", None)
    budget.register_child("grandchild", "child", None)
    budget.record_spend("parent", 0.2, is_child=True)
    budget.record_spend("child", 0.15, is_child=True)
    budget.record_spend("grandchild", 0.15, is_child=True)
    budget.unregister_child("child")

    receipts = {"child": 0.3, "recovered": 0.4}
    budget.restore_child_receipts("parent", receipts, unknown=True)
    assert budget.meter_snapshot().partial
    budget.restore_child_receipts("parent", receipts, unknown=False)

    assert not budget.meter_snapshot().partial
    assert budget.child_spend_usd == pytest.approx(0.9)
    assert budget.remaining_for_child("parent") == pytest.approx(0.1)


@pytest.mark.parametrize("receipts", [{"child": 0.35}, {}], ids=["real-receipt", "no-receipts"])
def test_readable_receipts_replace_the_retained_fallback(receipts: dict[str, float]) -> None:
    """Readable records supersede the unreadable snapshot, even when they contain no receipts."""
    budget = RunCostBudget(1)
    budget.register_child("parent", None, 0.9)
    budget.record_spend("parent", 0.40, is_child=True)

    budget.restore_child_receipts("parent", {}, unknown=True, retained_fallback_usd=0.35)
    assert budget.total_spend_usd == pytest.approx(0.75)
    assert budget.meter_snapshot().partial

    budget.restore_child_receipts("parent", receipts, unknown=False)
    assert budget.total_spend_usd == pytest.approx(0.40 + sum(receipts.values()))
    assert not budget.meter_snapshot().partial


def test_retained_fallback_does_not_add_to_a_known_receipt() -> None:
    """An unreadable snapshot cannot introduce a second charge for a known descendant."""
    budget = RunCostBudget(1)
    budget.register_child("parent", None, 0.9)
    budget.restore_child_receipts("parent", {"child": 0.35}, unknown=False)

    budget.restore_child_receipts("parent", {}, unknown=True, retained_fallback_usd=0.35)
    assert budget.total_spend_usd == pytest.approx(0.35)


def test_retained_fallback_does_not_rebill_a_workflow_scope() -> None:
    """A scoped workflow's charges are already attributed to its parent agent."""
    budget = RunCostBudget(1)
    budget.register_child("parent", None, None)
    budget.register_workflow_scope("workflow:resumed", parent="parent", explicit_cap_usd=None)
    budget.register_child("workflow-node", "parent", None, cap_parent="workflow:resumed")
    budget.record_spend("workflow-node", 0.35, is_child=True)

    budget.restore_child_receipts("parent", {}, unknown=True, retained_fallback_usd=0.35)

    assert budget.total_spend_usd == pytest.approx(0.35)


def test_retained_fallback_charges_only_the_shortfall_under_a_live_workflow() -> None:
    """A partially represented subtotal can exhaust the run cap without rebilling live spend."""
    budget = RunCostBudget(0.65, child_budget_fraction=1)
    budget.register_child("parent", None, None)
    budget.record_spend("parent", 0.15, is_child=True)
    budget.register_workflow_scope("workflow:resumed", parent="parent", explicit_cap_usd=None)
    budget.register_child("workflow-node", "parent", None, cap_parent="workflow:resumed")
    budget.record_spend("workflow-node", 0.45, is_child=True)

    for _ in range(2):
        budget.restore_child_receipts("parent", {}, unknown=True, retained_fallback_usd=0.55)
        assert budget.total_spend_usd == pytest.approx(0.70)
        assert budget.remaining_run_usd == 0
        assert budget.remaining_for_child("workflow:resumed") == 0


def test_zero_retained_fallback_does_not_make_unknown_spend_priced() -> None:
    """A fallback snapshot with no known receipt dollars doesn't establish a priced zero."""
    budget = RunCostBudget(1)
    budget.register_child("parent", None, 0.9)
    budget.restore_child_receipts("parent", {}, unknown=True, retained_fallback_usd=0.0)

    meter = budget.meter_snapshot()
    assert meter.spent_usd is None
    assert meter.partial


@pytest.mark.parametrize(("spend", "expected"), [(0.089, "allow"), (0.092, "wrap_up"), (0.10, "stop"), (0.11, "stop")])
def test_explicit_cap_stops_even_when_outer_run_has_headroom(spend: float, expected: str) -> None:
    """An enclosing session's explicit cap allows synthesis only below that cap, even across sends."""
    session = RunCostBudget(1)
    session.register_workflow_scope("scope", parent=None, explicit_cap_usd=0.10)
    session.register_child("child", None, None, cap_parent="scope")
    session.record_spend("child", spend, is_child=True)
    send = session.for_send(0.4, 0.75)
    assert send.child_limit_decision("child", request_index=1)[0] == expected


def test_explicit_wrap_reports_the_cap_that_triggered_it() -> None:
    """The soft stop is not caused by a smaller cap with less headroom but no spend yet."""
    session = RunCostBudget(1)
    session.register_child("parent", None, 0.10)
    session.record_spend("parent", 0.092, is_child=True)
    send = session.for_send(0.5, 1)
    send.register_child("child", "parent", 0.005)

    decision, stop = send.child_limit_decision("child", request_index=1)
    assert decision == "wrap_up"
    status = send.format_budget_status(stop=stop, scope_key="child")
    assert status["limiting_scope"] == "explicit_cap"
    assert (status["explicit_cap_usd"], status["explicit_spend_usd"]) == (0.10, 0.092)
    assert status["explicit_remaining_usd"] == pytest.approx(0.008)
    assert status["child_remaining_usd"] == 0.005


def test_outer_explicit_hard_stop_takes_precedence_over_inner_branch_share() -> None:
    """A branch could otherwise synthesize, but its enclosing explicit cap forbids another request."""
    session = RunCostBudget(2)
    session.register_child("parent", None, 0.4)
    session.record_spend("parent", 0.35, is_child=True)
    send = session.for_send(0.5, 0.5)
    send.register_child("child", "parent", None)
    send.register_child("sibling", None, None)
    send.record_spend("child", 0.125, is_child=True)

    decision, stop = send.child_limit_decision("child", request_index=1)
    assert decision == "stop"
    status = send.format_budget_status(stop=stop, scope_key="child")
    assert status["limiting_scope"] == "explicit_cap"
    assert status["explicit_cap_usd"] == 0.4
    assert status["explicit_spend_usd"] == pytest.approx(0.475)
    assert status["explicit_remaining_usd"] == 0


def test_budget_refusal_explains_the_pool_and_lead_headroom_without_guidance() -> None:
    """A full child pool does not spend the headroom still available to the lead."""
    budget = RunCostBudget(4)
    budget.record_spend("child", 3, is_child=True)

    assert budget.format_budget_status()["limiting_scope"] == "none"
    assert json.loads(budget.child_refusal())["budget_stopped"] == {
        "limiting_scope": "child_pool",
        "binding_spend_usd": 3,
        "binding_cap_usd": 3,
        "binding_remaining_usd": 0,
        "run_spend_usd": 3,
        "run_cap_usd": 4,
        "run_remaining_usd": 1,
        "child_spend_usd": 3,
        "child_pool_cap_usd": 3,
        "child_remaining_usd": 0,
        "lead_remaining_usd": 1,
        "cost_unknown": False,
        "can_admit_children": False,
    }


@pytest.mark.parametrize("refusal", [False, True], ids=["status", "refusal"])
def test_standalone_workflow_status_has_no_child_pool_or_lead_reserve(*, refusal: bool) -> None:
    """A standalone workflow can spend the entire cap on its nodes."""
    budget = RunCostBudget(4)
    budget.register_workflow_scope("workflow", parent=None, explicit_cap_usd=1, standalone=True)
    budget.register_child("node", None, None, cap_parent="workflow")
    budget.record_spend("node", 1, is_child=True)

    status = (
        json.loads(budget.child_refusal(scope_key="workflow"))["budget_stopped"]
        if refusal
        else budget.format_budget_status(scope_key="workflow")
    )

    assert status["child_pool_cap_usd"] is None
    assert status["lead_remaining_usd"] == 0.0
    assert status["child_remaining_usd"] == 0.0


@pytest.mark.parametrize(
    "receipt",
    [(None, True), (0.0, True), (0.5, True), (None, False), (0.25, False)],
)
def test_pending_receipts_match_committed_spend_and_completeness(receipt: tuple[float | None, bool]) -> None:
    """Only the ledger with a live scope deduplicates the receipt, both before and after delivery."""
    session = RunCostBudget(2)
    session.register_workflow_scope("live-workflow", parent=None, explicit_cap_usd=None)
    send = session.for_send(1, 0.75)
    send.record_spend("earlier", 0.5, is_child=True, unknown=True)
    receipts = {"earlier": receipt, "live-workflow": (0.9, True)}
    before = [ledger.meter_snapshot() for ledger in (send, session)]
    projected = [ledger.meter_snapshot(pending_receipts=receipts) for ledger in (send, session)]
    admission = send.child_admission_limit(None, pending_receipts=receipts)
    assert [ledger.meter_snapshot() for ledger in (send, session)] == before

    for key, (usd, unknown) in receipts.items():
        send.record_spend(key, usd, is_child=True, unknown=unknown)

    assert projected == [ledger.meter_snapshot() for ledger in (send, session)]
    assert admission == send.child_admission_limit(None)


def test_a_pending_unknown_only_receipt_has_no_priced_spend() -> None:
    """An unpriced receipt has no subtotal until a priced entry is present, even if its price is zero."""
    budget = RunCostBudget(1)
    unknown_only = {"unpriced": (None, True)}
    assert budget.meter_snapshot(pending_receipts=unknown_only).spent_usd is None
    priced_zero = budget.meter_snapshot(pending_receipts=unknown_only | {"free": (0.0, False)})
    assert priced_zero.spent_usd == 0.0
    assert priced_zero.partial


def test_session_cap_is_distinct_from_a_send_cap() -> None:
    """A bounded send can have room of its own while the session cap has already bound it."""
    session = RunCostBudget(4)
    session.record_spend("earlier", 4, is_child=False)
    send = session.for_send(1, 0.75)

    status = json.loads(send.child_refusal())["budget_stopped"]
    assert status["limiting_scope"] == "session_cap"
    assert (status["run_spend_usd"], status["run_cap_usd"], status["run_remaining_usd"]) == (4, 4, 0)
    assert status["can_admit_children"] is False
    assert json.loads(session.child_refusal())["budget_stopped"]["limiting_scope"] == "run_cap"


def test_binding_stop_facts_do_not_change_when_branch_headroom_recovers() -> None:
    """A decision records the exhausted share even after the active cohort shrinks."""
    budget = RunCostBudget(4)
    budget.register_child("left", None, None)
    budget.register_child("right", None, None)
    budget.record_spend("left", 1.6, is_child=True)
    decision, stop = budget.child_limit_decision("left", request_index=1)
    assert decision == "wrap_up"
    assert stop is not None
    status = budget.format_budget_status(stop=stop)
    budget.unregister_child("right")
    budget.record_spend("left", 1.7, is_child=True)
    assert status["limiting_scope"] == "branch_share"
    assert (status["binding_spend_usd"], status["binding_cap_usd"], status["binding_remaining_usd"]) == (1.6, 1.5, 0)
    assert status["child_spend_usd"] == 1.6
    status |= caller_budget_headroom(budget.remaining_for_child(None))
    assert status["child_remaining_usd"] == pytest.approx(1.3)
    assert status["can_admit_children"] is True


def test_binding_stop_facts_keep_node_cap_and_caller_headroom_separate() -> None:
    """A node's explicit cap is distinct from the caller's scope."""
    budget = RunCostBudget(1)
    budget.register_child("caller", None, 0.5)
    budget.register_workflow_scope("scope", parent="caller", explicit_cap_usd=0.2)
    budget.register_child("node", "caller", 0.1, cap_parent="scope")
    budget.record_spend("node", 0.092, is_child=True)
    decision, stop = budget.child_limit_decision("node", request_index=1)
    assert decision == "wrap_up"
    assert stop is not None
    status = budget.format_budget_status(stop=stop)
    budget.record_spend("node", 0.095, is_child=True)
    budget.unregister_child("node")
    status |= caller_budget_headroom(budget.remaining_for_child("caller"))
    assert status["limiting_scope"] == "explicit_cap"
    assert (status["explicit_cap_usd"], status["explicit_spend_usd"]) == (0.1, 0.092)
    assert status["explicit_remaining_usd"] == pytest.approx(0.008)
    assert status["child_remaining_usd"] == pytest.approx(0.405)
    assert status["can_admit_children"] is True


@pytest.mark.asyncio
async def test_scopes_and_registry_do_not_replace_other_executions() -> None:
    """Tasks inherit scope; explicit isolation and cleanup leave other bindings untouched."""
    first, second = RunCostBudget(1), RunCostBudget(2)

    async def active() -> RunCostBudget | None:
        return current_run_cost_budget()

    with run_cost_budget_scope(first):
        task = asyncio.create_task(active())
        with run_cost_budget_scope(None):
            assert current_run_cost_budget() is None
            assert await task is first
    assert current_run_cost_budget() is None
    old = register_workflow_budget("wf", first)
    new = register_workflow_budget("wf", second)
    try:
        unregister_workflow_budget("wf", old)
        assert (binding := lookup_workflow_budget_binding("wf")) is not None
        assert binding.budget is second
    finally:
        unregister_workflow_budget("wf", new)
    assert lookup_workflow_budget_binding("wf") is None


@pytest.mark.parametrize("dedicated", [False, True], ids=["attached-caller", "dedicated-ledger"])
def test_workflow_prior_spend_is_cumulative_at_each_scope_without_rebilling(dedicated: bool) -> None:
    """The outer floor is inclusive; the inner floor constrains only its own cap."""
    budget = RunCostBudget(2 if dedicated else 5, child_budget_fraction=1)
    if not dedicated:
        budget.record_spend("caller", 0.1, is_child=False)
    budget.register_workflow_scope(
        "outer",
        parent=None,
        explicit_cap_usd=2,
        prior_spend_usd=1.4,
        dedicated=dedicated,
    )
    budget.register_workflow_scope(
        "inner",
        parent="outer",
        explicit_cap_usd=0.6,
        prior_spend_usd=0.4,
        prior_cost_unknown=True,
    )
    assert budget.meter_snapshot().spent_usd == pytest.approx(1.4 if dedicated else 0.1)
    budget.register_child("turn", parent="inner", explicit_cap_usd=None)
    budget.record_spend("turn", 0.25, is_child=True)

    outer = budget.child_admission_limit("outer")
    assert (outer.spent_usd, outer.cap_usd) == pytest.approx((1.65, 2))
    inner, partial = budget.child_cap_meter("turn")
    assert inner is not None
    assert partial
    assert (inner.spent_usd, inner.cap_usd) == pytest.approx((0.65, 0.6))
    assert inner.remaining_usd == 0
    assert budget.total_spend_usd == pytest.approx(1.65 if dedicated else 0.35)
