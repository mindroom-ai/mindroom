"""The published model-loop plugins and a shared transcript check for both hosts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.llm.provider import ModelRequest
    from tests.fakes.scripted_model import ScriptStep


def loop_hook_examples() -> str:
    """Return the two complete model-loop examples exactly as published."""
    docs = (Path(__file__).resolve().parents[2] / "docs/hooks.md").read_text(encoding="utf-8")
    return "\n".join(
        next(
            block for block in re.findall(r"```python\n(.*?)```", docs, re.DOTALL) if f"async def {name}(ctx):" in block
        )
        for name in ("compact", "stop_when_checked")
    )


FIRST_REQUEST = "Review the draft word for word."
NEXT_REQUEST = "Review the notes now."


def review_steps() -> list[list[ScriptStep]]:
    """Make the first result cross the threshold, then finish after two more tool batches."""
    return [
        calls(tool_call("echo", "big", text="draft detail " * 850)),
        calls(tool_call("echo", "small", text="Small result")),
        calls(tool_call("echo", "last", text="Last result")),
        answer("Review in progress."),
        answer("Review passed."),
        answer("Review passed. Notes checked."),
    ]


def summary_model() -> ScriptedModel:
    """A second fold keeps the earlier summary's text; a third helper call is not allowed."""
    return ScriptedModel([answer("First fold."), answer("Second fold, retaining First fold.")])


def assert_compacted_review(requests: Sequence[ModelRequest], helper: ScriptedModel, *, room: bool = False) -> None:
    """Every request keeps valid pairs and user order; the second turn reuses the saved fold."""
    assert len(helper.requests) == 2
    summary_inputs = [request.messages[-1].authored_text() for request in helper.requests]
    assert FIRST_REQUEST in summary_inputs[0]
    assert "First fold." in summary_inputs[1]
    assert "call: echo(" in summary_inputs[1]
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
