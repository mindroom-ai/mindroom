"""Queued-message notices at the owned loop's approval continuation boundaries.

The team continuation still runs through Agno until the team runtime cutover; its notices are tested with it.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pytest

from mindroom.agent_loop.model_loop import EMPTY_REQUEST, LoopHooks
from mindroom.agent_loop.output_limit import OutputLimitPolicy
from mindroom.agent_loop.run import resume_agent, run_agent
from mindroom.ai_runtime import (
    queued_message_signal_context,
    queued_notice_after_tool_batch,
    queued_notice_on_resume_entry,
)
from mindroom.approval.receipt import approval_receipt_hook
from mindroom.approval.receipt_readers import approval_receipt_context
from mindroom.event_journal.approval_calls import ApprovalCall, approval_arguments_digest
from mindroom.history.request_messages import build_resume_request
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunStatus
from mindroom.loop_hooks import _answer_tool_calls
from mindroom.mid_turn import QueuedMessage
from tests.agent_loop.helpers import collect, context, gated, spec
from tests.approval_continuation_helpers import RECEIPT_CALLS, RECEIPT_TEXT
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.tool_job_helpers import answer_of

if TYPE_CHECKING:
    from typing import Any

_NOTICE = "Pause tool use and summarize before handling the newer message."


@dataclass
class _QueuedState:
    pending: bool = False

    def has_interrupting_messages(self) -> bool:
        return self.pending

    def interrupting_snapshot(self) -> tuple[QueuedMessage, ...]:
        return (QueuedMessage("$pending", None),) if self.pending else ()

    def queued_snapshot(self) -> tuple[QueuedMessage, ...]:
        return ()

    def requester_steer_snapshot(self) -> tuple[QueuedMessage, ...]:
        return ()

    async def wait_for_requester_steer(self) -> None:
        await asyncio.Event().wait()


def _tool_calls() -> list[dict[str, Any]]:
    return [tool_call("read_item", f"call-{item}", item=item) for item in (1, 2)]


def _hooks() -> LoopHooks:
    """Return the notice and receipt hooks an agent run and its resume install."""
    return LoopHooks(
        before_request=(approval_receipt_hook,),
        after_tool_batch=(queued_notice_after_tool_batch(_NOTICE),),
        on_resume_entry=(queued_notice_on_resume_entry(_NOTICE),),
    )


@pytest.mark.asyncio
async def test_approved_batch_notifies_next_real_model_request() -> None:
    """A queued follow-up reaches the model once, after every resumed tool result, and the receipt follows it.

    The model read that notice, though the receipt came after it, so a call it makes next is answered unrun.
    """
    state = _QueuedState()
    executed: list[int] = []

    def read_item(item: int) -> str:
        """Read one item.

        Args:
            item: Which item.

        """
        executed.append(item)
        state.pending = True
        return f"Result {item}"

    model = ScriptedModel([calls(*_tool_calls()), calls(tool_call("read_item", "call-3", item=3))])
    agent = spec(model, gated(read_item))
    hooks = replace(_hooks(), answer_tool_calls=_answer_tool_calls(OutputLimitPolicy().answer_tool_calls))
    approved = [
        ApprovalCall(
            tool_call_id=f"call-{item}",
            tool_name="read_item",
            invoking_agent="code",
            expires_at_ns=2**62,
            toolkit_name="gated",
            arguments_digest=approval_arguments_digest({"item": item}),
        )
        for item in (1, 2)
    ]

    with queued_message_signal_context(state):
        _events, paused = await collect(
            run_agent(
                agent,
                [Message(role="user", content="Read both items.")],
                ctx=context(),
                hooks=hooks,
                persist=None,
                request_template=EMPTY_REQUEST,
            ),
        )
        assert paused.status is RunStatus.paused
        assert len(paused.requirements or []) == 2
        assert not executed
        with approval_receipt_context(RECEIPT_CALLS, run_id=paused.run_id):
            _events, resumed = await collect(
                resume_agent(
                    agent,
                    paused,
                    build_resume_request(paused=paused.messages, summary=None, history=[]),
                    approved=approved,
                    denied={},
                    external_results={},
                    context=lambda run_id: context(run_id=run_id),
                    hooks=hooks,
                    persist=None,
                    request_template=EMPTY_REQUEST,
                ),
            )

    assert resumed.status is RunStatus.completed
    assert executed == [1, 2]
    assert "newer message" in str(answer_of(resumed, "call-3").content)
    [_, request] = model.requests
    messages = request.messages
    assert [message.role for message in messages] == ["system", "user", "assistant", "tool", "tool", "user", "user"]
    assert [message.tool_call_id for message in messages if message.role == "tool"] == ["call-1", "call-2"]
    assert [message.content for message in messages[-2:]] == [_NOTICE, RECEIPT_TEXT]


@pytest.mark.parametrize(
    "boundary",
    ["resolved", "unresolved", "newer-input", "no-queue"],
)
@pytest.mark.asyncio
async def test_resume_entry_only_notifies_a_resolved_current_batch(boundary: str) -> None:
    """Resume entry must not split a batch or revisit history; a batch that stops the run never reaches it."""
    messages = [
        Message(role="system", content="You are a helpful agent."),
        Message(role="user", content="Read both items."),
        Message(role="assistant", tool_calls=_tool_calls()),
        Message(role="tool", tool_call_id="call-1", content="Result 1"),
    ]
    if boundary != "unresolved":
        messages.append(Message(role="tool", tool_call_id="call-2", content="Result 2"))
    if boundary == "newer-input":
        messages.append(Message(role="user", content="A different request."))

    with queued_message_signal_context(_QueuedState(pending=boundary != "no-queue")):
        await queued_notice_on_resume_entry(_NOTICE)(messages, messages[-1:])

    notices = [message for message in messages if message.content == _NOTICE]
    assert len(notices) == (1 if boundary == "resolved" else 0)


@pytest.mark.asyncio
async def test_a_second_batch_moves_the_notice_instead_of_repeating_it() -> None:
    """Each tool batch of one response turn carries the notice once, at the end of the live messages."""
    messages = [Message(role="assistant", tool_calls=_tool_calls())]
    results = [Message(role="tool", tool_call_id=f"call-{item}", content=f"Result {item}") for item in (1, 2)]
    messages.extend(results)
    hook = queued_notice_after_tool_batch(_NOTICE)

    with queued_message_signal_context(_QueuedState(pending=True)):
        await hook(messages, results)
        assert [message.content for message in messages[-2:]] == ["Result 2", _NOTICE]
        later = [Message(role="assistant", tool_calls=[tool_call("read_item", "call-3", item=3)])]
        later_results = [Message(role="tool", tool_call_id="call-3", content="Result 3")]
        messages.extend([*later, *later_results])
        await hook(messages, later_results)

    assert sum(message.content == _NOTICE for message in messages) == 1
    assert messages[-1].content == _NOTICE


@pytest.mark.asyncio
async def test_a_later_reply_resuming_a_paused_run_drops_the_notice_of_the_reply_that_paused() -> None:
    """The paused run stores the notice its reply appended; the reply that resumes it, with no message waiting, has none."""

    def read_item(item: int) -> str:
        """Read one item.

        Args:
            item: Which item.

        """
        return f"Result {item}"

    model = ScriptedModel([calls(*_tool_calls()), answer("Both items read.")])
    agent = spec(model, gated(read_item))
    approved = [
        ApprovalCall(
            tool_call_id=f"call-{item}",
            tool_name="read_item",
            invoking_agent="code",
            expires_at_ns=2**62,
            toolkit_name="gated",
            arguments_digest=approval_arguments_digest({"item": item}),
        )
        for item in (1, 2)
    ]

    with queued_message_signal_context(_QueuedState(pending=True)):
        _events, paused = await collect(
            run_agent(
                agent,
                [Message(role="user", content="Read both items.")],
                ctx=context(),
                hooks=_hooks(),
                persist=None,
                request_template=EMPTY_REQUEST,
            ),
        )
    assert paused.status is RunStatus.paused
    assert [message.content for message in paused.messages if message.content == _NOTICE] == [_NOTICE]

    with (
        queued_message_signal_context(_QueuedState(pending=False)),
        approval_receipt_context(RECEIPT_CALLS, run_id=paused.run_id),
    ):
        _events, resumed = await collect(
            resume_agent(
                agent,
                paused,
                build_resume_request(paused=paused.messages, summary=None, history=[]),
                approved=approved,
                denied={},
                external_results={},
                context=lambda run_id: context(run_id=run_id),
                hooks=_hooks(),
                persist=None,
                request_template=EMPTY_REQUEST,
            ),
        )

    assert resumed.status is RunStatus.completed
    [_, request] = model.requests
    assert all(message.content != _NOTICE for message in [*request.messages, *resumed.messages])
