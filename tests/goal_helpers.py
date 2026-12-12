"""Model-facing assertions shared by the agent and team goal tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.goal_mode import GOAL_INSTRUCTIONS
from mindroom.llm.messages import system_text
from mindroom.owner_run_options import restore_owner_run

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.llm.messages import Message
    from mindroom.llm.runs import AnyRunRecord


def goal_context(messages: Sequence[Message]) -> str:
    """Read only standing private context, never the cacheable system prefix."""
    assert GOAL_INSTRUCTIONS not in system_text(messages)
    return "\n".join(m.get_content_string() for m in messages if m.is_turn_context)


def assert_completed(run: AnyRunRecord, invocation: str, objective: str) -> str:
    """A Matrix receipt refers to one actual persisted goal, not inferred authority."""
    owner = restore_owner_run(run)
    assert owner is not None
    assert owner.invocation == invocation
    assert owner.goal_id
    assert owner.objective == objective
    assert owner.fulfilled
    assert owner.goal_action == "complete"
    assert owner.goal_status == "achieved"
    return owner.goal_id
