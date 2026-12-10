"""Child handoffs project a terminal message without rewriting the transcript."""

from __future__ import annotations

import pytest

from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.runs import RUN_LOOP_STOP_REASON, RunRecord, RunStatus

_MODEL = ModelProvenance("test-model", "test-provider")


@pytest.mark.parametrize("text", ["done", '  {"ok":true}\n', [{"text": "one"}, {"image": {}}, {"text": "two"}]])
def test_terminal_answer_preserves_authored_text_and_original_record(text: str | list[dict[str, object]]) -> None:
    """Only the final own message counts; carried history and pre-tool narration are still stored."""
    draft = Message(role="assistant", content="Narration", tool_calls=[{"id": "call"}], meta=MessageMeta(model=_MODEL))
    latest = Message(role="assistant", content=text, meta=MessageMeta(model=_MODEL))
    historical = Message(role="assistant", content="Old reply", meta=MessageMeta(model=_MODEL), from_history=True)
    run = RunRecord(
        run_id="resumed",
        status=RunStatus.completed,
        carried_content="Narration",
        content="Narration\n\nFinal answer",
        messages=[draft, latest, historical],
    )
    before = run.to_dict()

    assert run.terminal_answer() == (text if isinstance(text, str) else "one\n\ntwo")
    assert run.to_dict() == before


@pytest.mark.parametrize("ending", ["tool", "cut_off", "cancelled", "error", "limit"])
def test_unfinished_handoff_does_not_promote_pre_tool_prose(ending: str) -> None:
    """Even with an earlier own answer, a later interruption has no terminal answer."""
    run = RunRecord(
        run_id="unfinished",
        status=RunStatus.completed,
        content="Earlier prose",
        messages=[Message(role="assistant", content="Earlier prose", meta=MessageMeta(model=_MODEL))],
    )
    if ending == "tool":
        run.messages.append(Message(role="assistant", tool_calls=[{"id": "call"}], meta=MessageMeta(model=_MODEL)))
    elif ending == "cut_off":
        run.messages.append(Message(role="assistant", meta=MessageMeta(model=_MODEL, cut_off_text="Cut-off prose")))
    elif ending == "cancelled":
        run.status = RunStatus.cancelled
    elif ending == "error":
        run.status, run.error = RunStatus.error, "Provider failed"
    else:
        run.metadata = {RUN_LOOP_STOP_REASON: "max_model_calls"}

    assert run.terminal_answer(folded_answer="Folded answer") is None
    reason, partial = run.unfinished_handoff().split("\n\nPartial text (not a final answer):\n")
    assert "Earlier prose" in partial
    if ending == "error":
        assert reason == "Provider failed"
    elif ending == "cut_off":
        assert "Cut-off prose" in partial
    elif ending == "limit":
        assert reason == "Run stopped: max_model_calls."


def test_a_folded_answer_is_used_only_if_no_own_answer_survives() -> None:
    """An explicitly accepted peer answer can outlive a fold; carried cumulative content cannot."""
    run = RunRecord(run_id="folded", status=RunStatus.completed, content="Earlier prose", carried_content="Earlier")
    assert run.terminal_answer() is None
    assert run.terminal_answer(folded_answer="done") == "done"
