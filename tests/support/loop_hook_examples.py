"""The published model-loop plugins and a shared transcript check for both hosts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.llm.provider import ModelRequest
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from tests.fakes.scripted_model import ScriptStep


def loop_hook_examples() -> str:
    """Return the two complete model-loop examples exactly as published."""
    docs = (Path(__file__).resolve().parents[2] / "docs/hooks.md").read_text(encoding="utf-8")
    return "\n".join(
        next(block for block in re.findall(r"```python\n(.*?)```", docs, re.DOTALL) if f"async def {name}(" in block)
        for name in ("compact", "stop_when_checked")
    )


def capture_summary_provider(
    helper: ScriptedModel,
    identities: list[tuple[str, str | None] | None],
) -> Callable[..., ScriptedModel]:
    """Return the example's model provider and record whose login it is asked to use."""

    def build(*_args: object, execution_identity: ToolExecutionIdentity | None) -> ScriptedModel:
        identities.append(
            (execution_identity.agent_name, execution_identity.requester_id)
            if execution_identity is not None
            else None,
        )
        return helper

    return build


FIRST_REQUEST = "Review the draft word for word."
NEXT_REQUEST = "Review the notes now."


def review_steps(*, split_second_fold: bool = False) -> list[list[ScriptStep]]:
    """Make the first result cross the threshold, then finish after two more tool batches."""
    return [
        calls(tool_call("echo", "big", text="draft detail " * (500 if split_second_fold else 305))),
        calls(tool_call("echo", "small", text="Small result")),
        calls(tool_call("echo", "last", text="Last result")),
        answer("Review in progress."),
        answer("Review passed."),
        answer("Review passed. Notes checked."),
    ]


def summary_model(*, split_second_fold: bool = False) -> ScriptedModel:
    """Script both folds and an intermediate summary if the second fold takes two calls."""
    return ScriptedModel(
        [
            answer("First fold."),
            *([answer("Second fold, first part.")] if split_second_fold else []),
            answer("Second fold, retaining First fold."),
        ],
    )


def assert_compacted_review(
    requests: Sequence[ModelRequest],
    helper: ScriptedModel,
    *,
    room: bool = False,
    split_second_fold: bool = False,
) -> None:
    """Every request keeps valid pairs and user order; the second turn reuses the saved fold."""
    summary_inputs = [request.messages[-1].authored_text() for request in helper.requests]
    assert len(summary_inputs) == (3 if split_second_fold else 2)
    assert summary_inputs[0].startswith("<earlier_summary>\n\n</earlier_summary>\n<transcript>\n")
    assert FIRST_REQUEST in summary_inputs[0]
    assert summary_inputs[1].startswith("<earlier_summary>\nFirst fold.\n</earlier_summary>\n<transcript>\n")
    assert "call: echo(" in summary_inputs[1]
    assert FIRST_REQUEST not in summary_inputs[1]
    if split_second_fold:
        assert summary_inputs[2].startswith("<earlier_summary>\nSecond fold, first part.\n</earlier_summary>\n")
        assert all(helper.request_tokens(request) <= 3072 for request in helper.requests)
    assert len(requests) == 6
    original = requests[0].messages[-1]
    assert original.role == "user"
    assert FIRST_REQUEST in original.authored_text()
    follow_up = requests[-1].messages[-1]
    assert follow_up.role == "user"
    assert NEXT_REQUEST in follow_up.authored_text()
    for request in requests[:5]:
        current = [m.authored_text() for m in request.messages if m.id == original.id]
        assert current == [original.authored_text()], [
            (m.role, m.is_turn_context, m.authored_text()[:140]) for m in request.messages
        ]

    labels = {original.id: FIRST_REQUEST, follow_up.id: NEXT_REQUEST}

    def history(request: ModelRequest) -> list[str]:
        visible = []
        for message in request.messages:
            if message.tool_calls:
                visible.extend(f"call:{call['id']}" for call in message.tool_calls)
            elif message.role == "tool":
                visible.append(f"result:{message.tool_call_id}")
            elif message.role != "system" and not message.is_turn_context:
                text = message.authored_text()
                if room and text.startswith("<msg ") and f"/goal {FIRST_REQUEST}" in text:
                    text = "Goal's Matrix source event"
                visible.append(labels.get(message.id, text))
        return visible

    first, second = (
        "Summary of the conversation so far:\nFirst fold.",
        "Summary of the conversation so far:\nSecond fold, retaining First fold.",
    )
    observed = [history(request) for request in requests]
    expected = [
        [FIRST_REQUEST],
        [first, FIRST_REQUEST, "call:big", "result:big"],
        [second, FIRST_REQUEST, "call:small", "result:small"],
        [second, FIRST_REQUEST, "call:small", "result:small", "call:last", "result:last"],
        [second, FIRST_REQUEST, "call:small", "result:small", "call:last", "result:last", "Review in progress."],
        [
            second,
            "call:small",
            "result:small",
            "call:last",
            "result:last",
            "Review in progress.",
            "Review passed.",
            *(["Goal's Matrix source event"] if room else []),
            NEXT_REQUEST,
        ],
    ]
    assert observed == expected, [[text[:200] for text in row] for row in observed]
