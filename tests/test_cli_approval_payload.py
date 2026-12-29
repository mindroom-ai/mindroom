"""Persisted CLI approval fields are decoded once before recovery."""

import pytest

from mindroom.agent_cli.approval import CliApprovalCall
from mindroom.llm.runs import RunRequirement, ToolExecution


def test_cli_approval_payload_requires_and_retains_delegation_depth() -> None:
    """A recovery payload cannot silently reset a missing delegation depth."""
    call = ToolExecution(tool_call_id="call", tool_name="load_tool", requires_confirmation=True)
    payload: dict[str, object] = {
        "kind": "agent_cli",
        "toolkit": "dynamic_tools",
        "function": "load_tool",
        "arguments": {"tool_name": "sleep"},
        "call_id": "call",
        "parent_bash_call_id": "bash",
        "pending_calls": [call.to_dict()],
    }
    with pytest.raises(ValueError, match="delegation_depth"):
        CliApprovalCall.from_dict(payload)
    payload["delegation_depth"] = 2
    decoded = CliApprovalCall.from_dict(payload)
    assert decoded.delegation_depth == 2
    assert decoded.requirements == (RunRequirement(call),)
    assert decoded.to_dict() == payload
    payload["arguments"]["tool_name"] = "changed"  # type: ignore[index]
    assert decoded.arguments == {"tool_name": "sleep"}


def test_an_older_payload_reads_its_pending_calls() -> None:
    """A payload a release up to v2026.10.752 saved held each pending call as a requirement, rather than a plain call."""
    pending = {"tool_call_id": "call", "tool_name": "run_subagent", "requires_confirmation": True}
    older: dict[str, object] = {
        "kind": "agent_cli",
        "toolkit": "delegate",
        "function": "run_subagent",
        "arguments": {"task": "x"},
        "call_id": "call",
        "parent_bash_call_id": "bash",
        "requirements": [{"id": "req-1", "created_at": "2026-10-01T00:00:00+00:00", "tool_execution": pending}],
        "delegation_depth": 0,
    }

    decoded = CliApprovalCall.from_dict(older)

    assert decoded.requirements == (RunRequirement(ToolExecution.from_dict(pending)),)
    with pytest.raises(ValueError, match="pending calls"):
        CliApprovalCall.from_dict({**older, "requirements": [1]})
