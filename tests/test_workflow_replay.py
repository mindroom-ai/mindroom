"""Tests for the replay rules of workflow runs.

Level: pure (functions with no I/O).
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from mindroom.script_runs.models import ScriptCallRecord, ScriptCallState, ScriptToolGrant
from mindroom.workflow_runs.models import NodeProtection, NodeRequest, WorkflowNode, WorkflowNodeState
from mindroom.workflow_runs.replay import (
    DIRTY_AGENT_PREFIX,
    DIRTY_DIGEST,
    Prefix,
    call_outcome,
    decide,
    is_direct_agent,
    node_digest,
    ordinary_digest,
    parent_group,
    split_key,
)


def _node(key: str, digest: str, attempt: int, state: WorkflowNodeState, generation: int = 1) -> WorkflowNode:
    lane, idx = split_key(key)
    return WorkflowNode(
        run_id="wf-" + "a" * 32,
        key=key,
        kind="tool",
        lane=lane,
        idx=idx,
        digest=digest,
        request={},
        attempt=attempt,
        state=state,
        generation=generation,
    )


def _done(key: str, digest: str, attempt: int) -> WorkflowNode:
    return _node(key, digest, attempt, WorkflowNodeState.COMPLETED)


def _failed_node(key: str, digest: str, attempt: int) -> WorkflowNode:
    return _node(key, digest, attempt, WorkflowNodeState.FAILED)


def _waiting(key: str, digest: str, attempt: int) -> WorkflowNode:
    return _node(key, digest, attempt, WorkflowNodeState.WAITING)


def _running(key: str, digest: str, attempt: int) -> WorkflowNode:
    return _node(key, digest, attempt, WorkflowNodeState.RUNNING)


def _indeterminate(key: str, digest: str, attempt: int) -> WorkflowNode:
    return _node(key, digest, attempt, WorkflowNodeState.INDETERMINATE)


def test_completed_same_digest_hits_and_live_attaches() -> None:
    """A finished call returns its saved result, and work that is still alive is joined."""
    assert decide(_done("@0", "d", attempt=1), "d", cached=True) == "hit"
    assert decide(_waiting("@0", "d", attempt=1), "d", cached=True) == "attach"
    assert decide(_running("@0", "d", attempt=1), "d", cached=True) == "attach"


@pytest.mark.parametrize("projected", [False, True])
def test_dirty_agent_identity_only_reuses_a_settled_skip(*, projected: bool) -> None:
    """Placement projection does not lose direct identity or allow a dirty live call to attach."""
    args = {"prompt": "Review", "dedicated_worker": True}
    digest = node_digest("agent", args)
    saved = replace(
        _failed_node("@0", f"{DIRTY_AGENT_PREFIX}{digest}", attempt=1),
        kind="agent",
        request=args | ({"sandbox": True} if projected else {}),
        error={"kind": "skipped"},
    )
    assert is_direct_agent(saved)
    assert decide(saved, digest, cached=True) == "hit"
    assert decide(saved, node_digest("agent", args | {"prompt": "Review again"}), cached=True) == "run"
    assert decide(replace(saved, digest=""), digest, cached=True) == "run"
    assert decide(replace(saved, state=WorkflowNodeState.COMPLETED, error=None), digest, cached=True) == "run"
    live = replace(saved, state=WorkflowNodeState.RUNNING, error=None)
    assert decide(live, digest, cached=True, reconciled=False) == "reconcile"
    assert decide(live, digest, cached=True) == "run"


def test_dirty_bare_delegation_keeps_its_tool_identity() -> None:
    """A brokered delegation displays as an agent but cannot replay as a skipped direct agent."""
    bare = NodeRequest("@0", "tool", {"function": "run_subagent", "arguments": {"task": "Review"}}, {})
    digest = node_digest("tool", bare.args | {"toolkit": "delegate"})
    saved = replace(
        _failed_node("@0", f"{DIRTY_AGENT_PREFIX}{digest}", attempt=1),
        kind="agent",
        request={"prompt": "Review"},
        error={"kind": "skipped"},
    )
    assert not is_direct_agent(saved)
    assert ordinary_digest(bare, saved) == digest
    assert decide(saved, digest, cached=True) == "run"


def test_indeterminate_raises_until_rerun_names_it() -> None:
    """A call whose end is unknown is never issued again unless a person names it."""
    assert decide(_indeterminate("@0", "d", attempt=1), "d", cached=True) == "raise_indeterminate"
    assert decide(_indeterminate("@0", "", attempt=1), "d", cached=True) == "run"


def test_indeterminate_raises_with_a_changed_digest_and_in_a_dirty_lane() -> None:
    """Neither an edited call nor a dirty lane nor `cached=False` turns an unknown end into a retry."""
    for saved_digest, digest, cached in (
        ("d", "other", True),
        (DIRTY_DIGEST, "d", True),
        (DIRTY_DIGEST, "other", False),
    ):
        assert decide(_indeterminate("@0", saved_digest, attempt=1), digest, cached=cached) == "raise_indeterminate"
        assert decide(_indeterminate("@0", "", attempt=1), digest, cached=cached) == "run"


def test_live_node_with_changed_digest_dirty_or_rerun_runs() -> None:
    """A reconciled live node whose call changed, is dirty, or was named for rerun is replaced."""
    for saved_digest, digest in (("d", "other"), (DIRTY_DIGEST, "d"), ("", "d"), ("", "other")):
        assert decide(_running("@0", saved_digest, attempt=1), digest, cached=True) == "run"


def test_changed_digest_dirty_lane_and_failed_node_run_as_the_next_generation() -> None:
    """A call that must run replaces its saved node, and a first call has nothing to replace."""
    assert decide(None, "d", cached=True) == "run"
    assert decide(_done("@0", "d", attempt=1), "other", cached=True) == "run"
    assert decide(_done("@0", DIRTY_DIGEST, attempt=1), "d", cached=True) == "run"
    assert decide(_done("@0", "", attempt=1), "d", cached=True) == "run"
    for ended in (_failed_node("@0", "d", attempt=1), _node("@0", "d", 1, WorkflowNodeState.CANCELLED)):
        assert decide(ended, "d", cached=True) == "run"


def test_cached_false_runs_a_completed_node() -> None:
    """`cached=False` runs a finished call again, and still joins one that is alive."""
    assert decide(_done("@0", "d", attempt=1), "d", cached=False) == "run"
    assert decide(_waiting("@0", "d", attempt=1), "d", cached=False) == "attach"


@pytest.mark.parametrize("state", [ScriptCallState.FAILED, ScriptCallState.INDETERMINATE])
def test_started_broker_call_without_result_is_indeterminate(state: ScriptCallState) -> None:
    """A broker receipt without an outcome carries no proof the call can be retried."""
    call = ScriptCallRecord(
        run_id="script-" + "a" * 32,
        call_id="call",
        grant=ScriptToolGrant("example", "lookup"),
        arguments_digest="digest",
        state=state,
        created_at="2026-11-01T00:00:00Z",
        effect_started_at="2026-11-01T00:00:01Z",
        error={"message": "The call lost its connection."},
    )
    node = _running("@0", "d", attempt=1)
    outcome, abandoned = call_outcome(node, call)
    assert (outcome[0], abandoned) == (WorkflowNodeState.INDETERMINATE, False)


def test_keys_split_into_lane_and_index_and_lanes_name_their_group() -> None:
    """A key is `lane@index`, and a lane is its parent lane plus `/<group index>:<item>`."""
    assert split_key("@0") == ("", 0)
    assert split_key("/0:ab12@3") == ("/0:ab12", 3)
    assert split_key("/0:ab12/2:p0@11") == ("/0:ab12/2:p0", 11)
    assert parent_group("") is None
    assert parent_group("/0:ab12") == "@0"
    assert parent_group("/0:ab12/2:p0") == "/0:ab12@2"
    assert parent_group("/12:ab12") == "@12"


def test_digest_covers_name_and_ignores_key_order() -> None:
    """The digest is over the kind and the canonical arguments, the mailbox name included."""
    digest = node_digest("agent", {"prompt": "Check it", "name": "checker", "tools": ["shell"]})
    assert digest == node_digest("agent", {"tools": ["shell"], "name": "checker", "prompt": "Check it"})
    assert digest != node_digest("agent", {"prompt": "Check it", "name": "critic", "tools": ["shell"]})
    assert digest != node_digest("agent", {"prompt": "Check it", "tools": ["shell"]})
    assert digest != node_digest("session", {"prompt": "Check it", "name": "checker", "tools": ["shell"]})
    assert digest != node_digest("agent", {"prompt": "Check it", "name": "checker", "tools": ["shell", "file"]})
    assert node_digest("value", {}) == "9a49f22227188a1075ac17b9a2f8b637ede6532e06eaa1c09bf911d192a26f0a"


def test_read_only_policy_replays_the_recorded_failure_not_a_new_effect() -> None:
    """An exact failed outcome remains a failure, while ordinary resume may deliberately rerun it."""
    node = replace(_done("@0", "d", attempt=1), state=WorkflowNodeState.FAILED, wire_digest="wire-v1:exact")
    assert decide(node, "d", cached=False, strict=True, wire="wire-v1:exact") == "recorded"
    assert decide(node, "d", cached=False, strict=True, wire="wire-v1:changed") == "mismatch"
    assert decide(replace(node, wire_digest=None), "d", cached=False, strict=True, wire="wire-v1:exact") == "mismatch"
    assert decide(node, "d", cached=False, attempt=2) == "run"
    assert decide(node, "changed", cached=False, attempt=1) == "current"


def test_missing_wire_recovers_but_cannot_prove_an_edit() -> None:
    """Pre-feature rows can recover from released ordinary identity, not supply amendment proof."""
    row = replace(_done("@0", "d", attempt=1), protected=NodeProtection.RECOVERING)
    assert decide(row, "d", cached=True, strict=True, wire="wire-v1:current") == "mismatch"
    assert decide(row, "d", cached=True, wire="wire-v1:current") == "recorded"
    assert decide(row, "changed", cached=True, wire="wire-v1:current") == "mismatch"


@pytest.mark.parametrize("later_lane", ["", "/1:p1"])
def test_group_join_uses_its_lanes_highest_index_not_allocation_order(later_lane: str) -> None:
    """Replacing an older logical key may allocate its row after a later position in that lane."""
    group = replace(_done("@0", "group", 1), kind="group", seq=2, protected=NodeProtection.RECOVERING)
    later = replace(_done(f"{later_lane}@1", "later", 1), seq=1, protected=NodeProtection.RECOVERING, abandoned=True)
    prefix = Prefix.load([later, group])
    assert prefix.closed_parent("/0:p0@0") == (None if later_lane else group)
    assert prefix.omitted() == group
