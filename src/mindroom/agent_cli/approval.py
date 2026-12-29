"""Typed CLI approval state at the builders and recovery boundary."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast

from mindroom.llm.runs import RunRequirement, ToolExecution

__all__ = ["CliApprovalCall"]


@dataclass(frozen=True)
class CliApprovalCall:
    """One exact hidden call; the journal retains its JSON wire shape.

    ``toolkit`` is the toolkit the call is approved under, which the resumed agent attaches and finds the binding of
    ``function`` by. ``requirements`` stores the hidden call the approval asks about.
    """

    toolkit: str
    function: str
    arguments: dict[str, object]
    call_id: str
    parent_bash_call_id: str
    requirements: tuple[RunRequirement, ...]
    delegation_depth: int
    uses_bash_exports: bool = False

    def to_dict(self) -> dict[str, object]:
        """Take an independent wire snapshot before handing ownership to the journal."""
        return {
            "kind": "agent_cli",
            "toolkit": self.toolkit,
            "function": self.function,
            "arguments": deepcopy(self.arguments),
            "call_id": self.call_id,
            "parent_bash_call_id": self.parent_bash_call_id,
            "pending_calls": [item.tool_execution.to_dict() for item in self.requirements],
            "delegation_depth": self.delegation_depth,
            **({"uses_bash_exports": True} if self.uses_bash_exports else {}),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> CliApprovalCall:
        """Reject incomplete persisted identity instead of resetting delegation limits."""
        if payload.get("kind") != "agent_cli":
            msg = "CLI approval requires its agent_cli payload"
            raise ValueError(msg)
        names = ("toolkit", "function", "call_id", "parent_bash_call_id")
        for name in names:
            if not isinstance(payload.get(name), str) or not payload[name]:
                msg = f"CLI approval requires {name}"
                raise ValueError(msg)
        depth = payload.get("delegation_depth")
        if type(depth) is not int or depth < 0:
            msg = "CLI approval requires a nonnegative delegation_depth"
            raise ValueError(msg)
        arguments = payload.get("arguments")
        pending = _pending_calls(payload)
        if (
            not isinstance(arguments, dict)
            or not isinstance(pending, list)
            or any(not isinstance(item, dict) for item in pending)
        ):
            msg = "CLI approval requires its exact arguments and pending calls"
            raise ValueError(msg)
        return cls(
            toolkit=cast("str", payload["toolkit"]),
            function=cast("str", payload["function"]),
            arguments=deepcopy(cast("dict[str, object]", arguments)),
            call_id=cast("str", payload["call_id"]),
            parent_bash_call_id=cast("str", payload["parent_bash_call_id"]),
            requirements=tuple(
                RunRequirement(ToolExecution.from_dict(item)) for item in cast("list[dict[str, object]]", pending)
            ),
            delegation_depth=depth,
            uses_bash_exports=payload.get("uses_bash_exports") is True,
        )


def _pending_calls(payload: dict[str, object]) -> object:
    """Return the pending calls as stored or as an older payload holds them."""
    if "pending_calls" in payload:
        return payload["pending_calls"]
    # LEGACY_COMPAT: CLI approval payloads that store each pending call as a requirement.
    # Legacy format: an `agent_cli` payload whose `requirements` list wraps each call in `tool_execution`.
    # Last legacy release: v2026.10.752; the next release writes `pending_calls` instead.
    # Handling: read each requirement's `tool_execution`; reject incomplete entries as before.
    # Coverage: tests/test_cli_approval_payload.py::test_an_older_payload_reads_its_pending_calls
    requirements = payload.get("requirements")
    return (
        [cast("dict[str, Any]", item).get("tool_execution") for item in requirements]
        if isinstance(requirements, list) and all(isinstance(item, dict) for item in requirements)
        else requirements
    )
