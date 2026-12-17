"""The team reply document: member slots, consensus, tool markers, the durable snapshot, finished runs.

The finished runs are the records a team run hands over.
"""
# ruff: noqa: D103

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mindroom.approval.response import require_ordered_pause_presentation
from mindroom.llm.events import ReportedCall, RunFinished, ToolCompleted, ToolStarted
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import RunRecord, RunRequirement, RunStatus, ToolExecution
from mindroom.matrix.message_builder import markdown_to_html
from mindroom.redaction import redact_sensitive_text
from mindroom.response_turn import PausedAttempt
from mindroom.teams.attempt import TeamAttempt
from mindroom.teams.presentation import (
    TeamStreamPresentation,
    _render_team_member_slots,
    apply_team_event,
    format_team_header,
    strip_team_display,
)
from mindroom.teams.resume import continued_team_pause
from mindroom.teams.runtime import MemberEvent
from tests.teams.squad import resolved_members, scripted, team_spec

if TYPE_CHECKING:
    from mindroom.tool_system.events import ToolTraceEntry


def _presentation(*, show_tool_calls: bool = False) -> TeamStreamPresentation:
    return TeamStreamPresentation.new(["ledger_agent", "scout"], ["Ledger", "Scout"], show_tool_calls=show_tool_calls)


def test_member_and_leader_events_land_in_their_slots() -> None:
    presentation = _presentation()
    apply_team_event(presentation, MemberEvent("ledger_agent", "Ledger", "run-1", TextDelta("Three ")))
    apply_team_event(presentation, MemberEvent("ledger_agent", "Ledger", "run-1", TextDelta("vendors.")))
    apply_team_event(presentation, MemberEvent("scout", "Scout", "run-2", TextDelta("Two more.")))
    apply_team_event(presentation, TextDelta("Five in all."))

    assert presentation.per_member == {"ledger_agent": "Three vendors.", "scout": "Two more."}
    assert presentation.consensus == "Five in all."
    assert presentation.render_body(finished=True) == (
        "🤝 **Team Response** (Ledger, Scout):\n\n"
        "**Ledger**: Three vendors.\n\n**Scout**: Two more.\n\n\n**Team Consensus**:\n\nFive in all."
    )
    assert strip_team_display(presentation.render_body(finished=True)) == (
        "**Ledger**: Three vendors.\n\n**Scout**: Two more.\n\n\n**Team Consensus**:\n\nFive in all."
    )


def test_an_event_for_an_unknown_member_is_refused() -> None:
    with pytest.raises(RuntimeError, match="no frozen member slot"):
        apply_team_event(_presentation(), MemberEvent("stranger", "Stranger", "run-9", TextDelta("hi")))


def test_a_member_run_that_names_no_member_has_no_slot() -> None:
    with pytest.raises(RuntimeError, match="no frozen member slot for 'Scout'"):
        _presentation().resolve_member_id(None, "Scout")


@pytest.mark.parametrize(
    "content",
    [
        "| Model | Revenue |\n|---|---|\n| Per seat | predictable |",
        "Model | Revenue\n---|---\nPer seat | predictable",
        "## Findings\nThree vendors price per seat.",
        "Findings\n========\nThree vendors price per seat.",
        "---\nThree vendors price per seat.",
        "- Per seat\n- Usage",
        "1. Per seat\n2. Usage",
        "> Quoted from the brief",
        "```python\nprint(1)\n```",
    ],
)
def test_member_content_that_opens_a_block_starts_its_own_paragraph(content: str) -> None:
    """A table or other block right after the member's name would not render, so it gets its own paragraph."""
    [part] = _render_team_member_slots(
        ["ledger"],
        display_names_by_id={"ledger": "ledger"},
        per_member={"ledger": content},
        consensus="x",
        finished=True,
    )[:1]
    assert part == f"**ledger**:\n\n{content}"


@pytest.mark.parametrize("content", ["2026 pricing: seat | usage, three vendors in four.", "[1]: https://example.com"])
def test_member_prose_stays_on_the_name_line(content: str) -> None:
    """Prose with a pipe or a number, and a link definition that renders nothing, stay right after the name."""
    [part] = _render_team_member_slots(
        ["scout"],
        display_names_by_id={"scout": "scout"},
        per_member={"scout": content},
        consensus="x",
        finished=True,
    )[:1]
    assert part == f"**scout**: {content}"


@pytest.mark.parametrize("finished", [True, False])
def test_members_without_a_consensus_get_the_no_consensus_note_once_finished_and_a_lone_consensus_renders_alone(
    *,
    finished: bool,
) -> None:
    """Only a finished reply whose leader said nothing ends with the no-consensus note; one still running does not."""
    note = ["\n*No team consensus - showing individual responses only*"] if finished else []
    assert _render_team_member_slots(
        ["a"],
        display_names_by_id={"a": "agent1"},
        per_member={"a": "Response 1"},
        consensus="",
        finished=finished,
    ) == ["**agent1**: Response 1", *note]
    assert _render_team_member_slots(
        ["a"],
        display_names_by_id={"a": "agent1"},
        per_member={"a": ""},
        consensus="Team consensus only",
        finished=finished,
    ) == ["\n**Team Consensus**:", "Team consensus only"]
    assert format_team_header(["Ledger", "Scout"]) == "🤝 **Team Response** (Ledger, Scout):\n\n"


_RAW_FAILURE = "checker provider down: api_key=example-secret"


@pytest.mark.parametrize("source", ["current", "stored-before-errors"])
def test_a_failed_member_shows_its_redacted_reason_in_the_team_document(source: str) -> None:
    """A member whose run failed shows why, credentials redacted, whether its record carries an error or predates it.

    A current record carries the reason the loop recorded, though its model wrote text first; one stored before
    failed runs stored their error holds only its content, the raw error, since the model wrote nothing.
    """
    reason = redact_sensitive_text(_RAW_FAILURE)
    checker = RunRecord(
        run_id="checker-run",
        agent_id="checker",
        agent_display_name="Checker",
        status=RunStatus.error,
        content="I will check." if source == "current" else _RAW_FAILURE,
        error=reason if source == "current" else None,
    )

    presentation = TeamStreamPresentation.new(["checker"], ["Checker"], show_tool_calls=False)
    attempt = TeamAttempt(
        run_id="team-run",
        members=resolved_members({"checker": "Checker"}),
        team=team_spec("squad", "Squad", scripted("leader-model"), "You lead the squad.", ()),
        presentation=presentation,
        team_name="squad",
        configured_team_name=None,
        runtime_model_name="default",
        prepared_history=None,
    )
    apply_team_event(presentation, TextDelta("Unchecked."))

    attempt.apply(MemberEvent("checker", "Checker", checker.run_id, RunFinished(checker)))
    document = presentation.document(progress=False).text_without_tool_markers(finished=True)
    assert document == f"**Checker**: {reason}\n\n\n**Team Consensus**:\n\nUnchecked."
    assert "example-secret" not in document


def test_quiet_team_progress_hides_split_no_report_markers_before_rendering_labels() -> None:
    presentation = TeamStreamPresentation.new(["writer"], ["Writer"], show_tool_calls=False)
    attempt = TeamAttempt(
        run_id="team-run",
        members=resolved_members({"writer": "Writer"}),
        team=team_spec("squad", "Squad", scripted("leader-model"), "You lead the squad.", ()),
        presentation=presentation,
        team_name="squad",
        configured_team_name=None,
        runtime_model_name="default",
        prepared_history=None,
    )
    empty_state = presentation.to_state()
    for delta, raw in [("NO_RE", "NO_RE"), ("PLY", "NO_REPLY")]:
        attempt.apply(MemberEvent("writer", "Writer", "writer-run", TextDelta(delta)))
        attempt.apply(TextDelta(delta))
        chunk = attempt.chunk(finished=False, quiet=True)
        assert chunk.content == ""
        assert chunk.presentation_state == empty_state
        assert presentation.per_member["writer"] == presentation.consensus == raw
        if raw == "NO_RE":
            assert "**Writer**: NO_RE" in attempt.chunk(finished=True, quiet=True).content

    attempt.apply(MemberEvent("writer", "Writer", "writer-run", TextDelta("\nNo")))
    assert attempt.chunk(finished=False, quiet=True).content == ""
    attempt.apply(MemberEvent("writer", "Writer", "writer-run", TextDelta(" alerts today.")))
    assert "**Writer**: No alerts today." in attempt.chunk(finished=False, quiet=True).content


def test_hidden_tool_calls_separate_the_text_that_follows_them_and_survive_the_snapshot() -> None:
    """With tool calls hidden, text after a member's tool call starts a new paragraph; the snapshot restores that."""
    presentation = _presentation(show_tool_calls=False)
    tool = ToolExecution(tool_call_id="call-1", tool_name="lookup", tool_args={"q": "seats"}, result="4")
    apply_team_event(presentation, MemberEvent("scout", "Scout", "run-2", TextDelta("Looking.")))
    apply_team_event(presentation, MemberEvent("scout", "Scout", "run-2", ToolStarted(tool.call)))
    state = presentation.to_state()
    assert state["separate_next_slots"] == ["scout"]

    restored = TeamStreamPresentation.restore(
        config_names=["ledger_agent", "scout"],
        show_tool_calls=False,
        state=state,
        tool_trace=presentation.tool_trace,
    )
    apply_team_event(restored, MemberEvent("scout", "Scout", "run-2", ToolCompleted(tool.call)))
    apply_team_event(restored, MemberEvent("scout", "Scout", "run-2", TextDelta("Four seats.")))

    assert restored.per_member["scout"] == "Looking.\n\nFour seats."
    assert [entry.type for entry in restored.tool_trace] == ["tool_call_completed"]
    assert restored.tool_tracker.pending_tools == []


def _hidden_pause_state() -> tuple[dict[str, object], list[ToolTraceEntry]]:
    """Return the snapshot and trace of a hidden pause: scout's call and the leader's wait after their text."""
    presentation = _presentation(show_tool_calls=False)
    apply_team_event(presentation, MemberEvent("scout", "Scout", "run-2", TextDelta("Looking.")))
    apply_team_event(
        presentation,
        MemberEvent("scout", "Scout", "run-2", ToolStarted(ReportedCall("call-1", "lookup", {}))),
    )
    apply_team_event(presentation, TextDelta("Summing up."))
    apply_team_event(presentation, ToolStarted(ReportedCall("call-2", "lookup", {})))
    state = presentation.to_state()
    assert state["separate_next_slots"] == ["scout", None]
    return state, presentation.tool_trace


def test_a_shown_tool_call_separates_the_text_that_follows_it_and_survives_the_snapshot() -> None:
    """With tool calls shown, text after the leader's marker starts a new paragraph; the snapshot restores that."""
    presentation = _presentation(show_tool_calls=True)
    tool = ToolExecution(tool_call_id="call-1", tool_name="lookup", tool_args={"q": "total"}, result="4")
    apply_team_event(presentation, TextDelta("Summing up."))
    apply_team_event(presentation, ToolStarted(tool.call))
    state = presentation.to_state()
    assert state["consensus"] == "Summing up.\n\n🔧 `lookup` [1] ⏳"
    assert state["separate_next_slots"] == [None]

    restored = TeamStreamPresentation.restore(
        config_names=["ledger_agent", "scout"],
        show_tool_calls=True,
        state=state,
        tool_trace=presentation.tool_trace,
    )
    apply_team_event(restored, ToolCompleted(tool.call))
    apply_team_event(restored, TextDelta("\r\n"))
    apply_team_event(restored, TextDelta("Four in all."))

    assert restored.consensus == "Summing up.\n\n🔧 `lookup` [1]\n\nFour in all."
    assert "separate_next_slots" not in restored.to_state()


@pytest.mark.parametrize("opening", ["\n", "\n\n", "\r\n"])
def test_a_member_run_that_opens_with_newlines_still_starts_a_paragraph_below_another_runs_text(opening: str) -> None:
    """A delta of newlines alone does not use up the paragraph break between two runs' text in one slot."""
    presentation = _presentation(show_tool_calls=True)
    for run_id, text in (("run-1", "First."), ("run-2", opening), ("run-2", "Second.")):
        apply_team_event(presentation, MemberEvent("scout", "Scout", run_id, TextDelta(text)))

    assert presentation.per_member["scout"] == "First.\n\nSecond."


def test_newlines_appended_as_a_paragraph_of_their_own_keep_the_break_for_the_text_after_them() -> None:
    """Whoever asks for the break, a run switch or a caller, a delta of newlines alone does not use it up."""
    presentation = _presentation()
    presentation.append_member("scout", "First.")
    presentation.append_member("scout", "\n", separate=True)
    presentation.append_member("scout", "Second.")
    presentation.append_consensus("Summing up.")
    presentation.append_consensus("\r\n", separate=True)
    presentation.append_consensus("Four in all.")

    assert presentation.per_member["scout"] == "First.\n\nSecond."
    assert presentation.consensus == "Summing up.\n\nFour in all."


@pytest.mark.parametrize(
    ("separators", "trace_member"),
    [
        ({"scout": True}, "scout"),
        ([["scout"]], "scout"),
        (["stranger"], "scout"),
        (["scout", "scout"], "scout"),
        (["ledger_agent"], "scout"),
        (["scout", None], "stranger"),
    ],
)
def test_a_snapshot_that_names_a_slot_it_cannot_hold_is_refused(separators: object, trace_member: str) -> None:
    """Separators name a slot with text at most once; every call is in a slot."""
    state, trace = _hidden_pause_state()
    trace[0].member_id = trace_member

    with pytest.raises(RuntimeError, match=r"snapshot is invalid|not in a frozen presentation slot"):
        TeamStreamPresentation.restore(
            config_names=["ledger_agent", "scout"],
            show_tool_calls=False,
            state={**state, "separate_next_slots": separators},
            tool_trace=trace,
        )


def test_an_empty_delta_keeps_the_paragraph_break_a_hidden_call_left_for_the_next_text() -> None:
    """Providers stream empty text deltas; one must not use up the break before the text after a hidden call."""
    presentation = _presentation(show_tool_calls=False)
    member_tool = ToolExecution(tool_call_id="call-1", tool_name="lookup", tool_args={"q": "seats"})
    leader_tool = ToolExecution(tool_call_id="call-2", tool_name="lookup", tool_args={"q": "total"})
    apply_team_event(presentation, MemberEvent("scout", "Scout", "run-2", TextDelta("Looking.")))
    apply_team_event(presentation, MemberEvent("scout", "Scout", "run-2", ToolStarted(member_tool.call)))
    apply_team_event(presentation, MemberEvent("scout", "Scout", "run-2", TextDelta("")))
    apply_team_event(presentation, MemberEvent("scout", "Scout", "run-2", TextDelta("Four seats.")))
    apply_team_event(presentation, TextDelta("Summing up."))
    apply_team_event(presentation, ToolStarted(leader_tool.call))
    apply_team_event(presentation, TextDelta(""))
    apply_team_event(presentation, TextDelta("Four in all."))

    assert presentation.per_member["scout"] == "Looking.\n\nFour seats."
    assert presentation.consensus == "Summing up.\n\nFour in all."


def test_a_snapshot_for_other_members_is_refused() -> None:
    presentation = _presentation()
    with pytest.raises(RuntimeError, match="snapshot is invalid"):
        TeamStreamPresentation.restore(
            config_names=["ledger_agent", "someone_else"],
            show_tool_calls=False,
            state=presentation.to_state(),
            tool_trace=(),
        )


@pytest.mark.parametrize("version", [1, 4])
def test_a_snapshot_of_another_version_is_refused(version: int) -> None:
    with pytest.raises(RuntimeError, match="snapshot is invalid"):
        TeamStreamPresentation.restore(
            config_names=["ledger_agent", "scout"],
            show_tool_calls=False,
            state={**_presentation().to_state(), "version": version},
            tool_trace=(),
        )


@pytest.mark.parametrize(
    "member",
    [
        "ledger_agent",
        {"id": "ledger_agent", "display_name": "Ledger"},
        {"id": "ledger_agent", "display_name": None, "content": ""},
    ],
)
def test_a_snapshot_with_a_malformed_member_slot_is_refused(member: object) -> None:
    with pytest.raises(RuntimeError, match="snapshot is invalid"):
        TeamStreamPresentation.restore(
            config_names=["ledger_agent"],
            show_tool_calls=False,
            state={"kind": "team_stream", "version": 3, "members": [member], "consensus": ""},
            tool_trace=(),
        )


def test_members_with_the_same_display_name_keep_their_own_slots() -> None:
    """Slots are keyed by config name, so equal display names share neither text nor tools."""
    presentation = TeamStreamPresentation.new(["member_a", "member_b"], ["Same", "Same"], show_tool_calls=True)

    presentation.append_member("member_a", "First answer.")
    presentation.append_member("member_b", "Second answer.")
    presentation.start_tool(
        ToolExecution(tool_call_id="call-1", tool_name="inspect", tool_args={}).call,
        member_id="member_b",
    )

    assert presentation.per_member == {
        "member_a": "First answer.",
        "member_b": "Second answer.\n\n🔧 `inspect` [1] ⏳",
    }
    assert presentation.tool_trace[0].member_id == "member_b"
    assert presentation.render_body(finished=True).count("**Same**:") == 2


def test_a_pause_renumbers_interleaved_member_calls_in_document_order() -> None:
    """The trace and the markers follow the slots' order, not the order the calls started in."""
    presentation = TeamStreamPresentation.new(["first", "second"], ["First", "Second"], show_tool_calls=True)
    first = ToolExecution(tool_call_id="call-first", tool_name="inspect_first", requires_confirmation=True)
    second = ToolExecution(tool_call_id="call-second", tool_name="inspect_second", requires_confirmation=True)
    presentation.start_tool(second.call, member_id="second")
    presentation.start_tool(first.call, member_id="first")
    paused = PausedAttempt(
        session_id="session-1",
        run_id="run-1",
        requirements=(
            RunRequirement(first, member_agent_id="first"),
            RunRequirement(second, member_agent_id="second"),
        ),
        response_text=presentation.render_body(finished=False),
        tool_trace=tuple(presentation.tool_trace),
        response_presentation_state=presentation.to_state(),
        toolkit_owners={("first", "inspect_first"): "test_toolkit", ("second", "inspect_second"): "test_toolkit"},
    )

    require_ordered_pause_presentation(paused, show_tool_calls=True)

    assert [entry.tool_call_id for entry in presentation.tool_trace] == ["call-first", "call-second"]
    assert "🔧 `inspect_first` [1] ⏳" in presentation.per_member["first"]
    assert "🔧 `inspect_second` [2] ⏳" in presentation.per_member["second"]
    presentation.complete_tool(
        ToolExecution(tool_call_id="call-second", tool_name="inspect_second", result="done").call,
        member_id="second",
    )
    assert [entry.type for entry in presentation.tool_trace] == ["tool_call_started", "tool_call_completed"]
    assert presentation.per_member["second"] == "🔧 `inspect_second` [2]"


def _paused_on_inspect(member_id: str, display_name: str) -> PausedAttempt:
    """Return a pause on one ``inspect`` call of the member ``member_id``."""
    tool = ToolExecution(tool_call_id="call-1", tool_name="inspect", requires_confirmation=True)
    return PausedAttempt(
        session_id="session-1",
        run_id="run-1",
        requirements=(RunRequirement(tool, member_agent_id=member_id, member_display_name=display_name),),
        toolkit_owners={},
    )


def test_a_pause_on_a_call_of_a_member_the_document_has_no_slot_for_is_refused() -> None:
    presentation = TeamStreamPresentation.new(["first"], ["First"], show_tool_calls=True)

    with pytest.raises(RuntimeError, match="no frozen member slot for 'Stranger'"):
        continued_team_pause(presentation, _paused_on_inspect("stranger", "Stranger"), quiet=False)


@pytest.mark.parametrize(
    ("quiet", "show_tool_calls", "waiting"),
    [
        pytest.param(True, True, "**Checker**:\n\n🔧 `inspect` [1] ⏳", id="quiet-calls-shown"),
        pytest.param(True, False, None, id="quiet-calls-hidden"),
        pytest.param(False, True, "**Checker**: NO_REPLY\n\n🔧 `inspect` [1] ⏳", id="message-calls-shown"),
        pytest.param(False, False, "**Checker**: NO_REPLY", id="message-calls-hidden"),
    ],
)
def test_only_a_quiet_turn_s_waiting_document_drops_the_no_report_line_its_frozen_document_keeps(
    quiet: bool,
    show_tool_calls: bool,
    waiting: str | None,
) -> None:
    """A quiet turn's waiting document hides a slot's no-report line, which its frozen document keeps for the resume.

    The member's call after that line waits in its slot. With calls hidden the frozen document separates the member's
    next text from that line, so a waiting document that drops the line must not drop it from the frozen one.
    """
    presentation = TeamStreamPresentation.new(["checker"], ["Checker"], show_tool_calls=show_tool_calls)
    presentation.append_member("checker", "NO_REPLY")

    shown = continued_team_pause(presentation, _paused_on_inspect("checker", "Checker"), quiet=quiet)

    assert shown.response_text == ("" if waiting is None else f"{format_team_header(['Checker'])}{waiting}")
    assert presentation.per_member["checker"].startswith("NO_REPLY")
    restored = TeamStreamPresentation.restore(
        config_names=["checker"],
        show_tool_calls=show_tool_calls,
        state=shown.response_presentation_state,
        tool_trace=shown.tool_trace,
    )
    assert restored.per_member == presentation.per_member


def test_a_hidden_snapshot_keeps_the_call_identity_without_markers() -> None:
    """With tool calls hidden, the restored document completes its pending call by id and still shows no marker."""
    presentation = TeamStreamPresentation.new(["general"], ["GeneralAgent"], show_tool_calls=False)
    presentation.append_member("general", "Before.")
    presentation.start_tool(
        ToolExecution(tool_call_id="call-1", tool_name="inspect", tool_args={"query": "value"}).call,
        member_id="general",
    )

    restored = TeamStreamPresentation.restore(
        config_names=["general"],
        show_tool_calls=False,
        state=presentation.to_state(),
        tool_trace=presentation.tool_trace,
    )
    restored.complete_tool(
        ToolExecution(tool_call_id="call-1", tool_name="inspect", result="done").call,
        member_id="general",
    )
    restored.append_member("general", " After.")

    assert "🔧" not in restored.render_body(finished=True)
    assert (restored.tool_trace[0].tool_call_id, restored.tool_trace[0].type) == ("call-1", "tool_call_completed")


def test_two_members_may_reuse_one_call_id() -> None:
    """Members' providers number calls independently; a call id is scoped to its member's slot."""
    presentation = TeamStreamPresentation.new(["first", "second"], ["First", "Second"], show_tool_calls=True)
    presentation.start_tool(
        ToolExecution(tool_call_id="call-1", tool_name="inspect", tool_args={"item": "first"}).call,
        member_id="first",
    )
    presentation.start_tool(
        ToolExecution(tool_call_id="call-1", tool_name="inspect", tool_args={"item": "second"}).call,
        member_id="second",
    )
    presentation.complete_tool(
        ToolExecution(tool_call_id="call-1", tool_name="inspect", result="first done").call,
        member_id="first",
    )

    assert [(entry.member_id, entry.type) for entry in presentation.tool_trace] == [
        ("first", "tool_call_completed"),
        ("second", "tool_call_started"),
    ]
    assert "🔧 `inspect` [1]" in presentation.per_member["first"]
    assert "🔧 `inspect` [2] ⏳" in presentation.per_member["second"]


@pytest.mark.parametrize("restored", [False, True])
def test_a_hidden_leader_call_separates_the_consensus_that_follows_it(*, restored: bool) -> None:
    """The consensus after a hidden leader call starts a new paragraph, also when a resume restored the pause."""
    presentation = TeamStreamPresentation.new([], [], show_tool_calls=False)
    tool = ToolExecution(tool_call_id="call-1", tool_name="inspect", tool_args={})
    apply_team_event(presentation, TextDelta("Before approval."))
    apply_team_event(presentation, ToolStarted(tool.call))
    if restored:
        presentation = TeamStreamPresentation.restore(
            config_names=[],
            show_tool_calls=False,
            state=presentation.to_state(),
            tool_trace=presentation.tool_trace,
        )
    apply_team_event(
        presentation,
        ToolCompleted(ToolExecution(tool_call_id="call-1", tool_name="inspect", result="ok").call),
    )
    apply_team_event(presentation, TextDelta("After approval."))

    assert presentation.consensus == "Before approval.\n\nAfter approval."


def test_a_chained_pause_keeps_the_hidden_separators_of_every_slot() -> None:
    """A pause in one member's slot keeps the pending separator another member's finished call left."""
    prior = TeamStreamPresentation.new(["first", "second"], ["First", "Second"], show_tool_calls=False)
    prior.append_member("first", "Before tool.")
    prior.start_tool(ToolExecution(tool_call_id="call-1", tool_name="inspect", tool_args={}).call, member_id="first")
    prior.complete_tool(
        ToolExecution(tool_call_id="call-1", tool_name="inspect", result="done").call,
        member_id="first",
    )
    prior.append_member("second", "Waiting.")
    prior.start_tool(ToolExecution(tool_call_id="call-2", tool_name="approve", tool_args={}).call, member_id="second")

    restored = TeamStreamPresentation.restore(
        config_names=["first", "second"],
        show_tool_calls=False,
        state=prior.to_state(),
        tool_trace=prior.tool_trace,
    )
    restored.append_member("first", "After tool.")

    assert restored.per_member["first"] == "Before tool.\n\nAfter tool."


def test_a_restored_visible_marker_keeps_one_paragraph_break_before_the_consensus() -> None:
    """Completing a restored leader marker and continuing the consensus adds no second blank paragraph."""
    prior = TeamStreamPresentation.new([], [], show_tool_calls=True)
    prior.append_consensus("Before approval.")
    prior.start_tool(ToolExecution(tool_call_id="call-1", tool_name="inspect", tool_args={}).call)
    presentation = TeamStreamPresentation.restore(
        config_names=[],
        show_tool_calls=True,
        state=prior.to_state(),
        tool_trace=prior.tool_trace,
    )

    apply_team_event(
        presentation,
        ToolCompleted(ToolExecution(tool_call_id="call-1", tool_name="inspect", result="ok").call),
    )
    apply_team_event(presentation, TextDelta("After approval."))

    assert presentation.consensus == "Before approval.\n\n🔧 `inspect` [1]\n\nAfter approval."


@pytest.mark.parametrize("show_tool_calls", [False, True])
def test_the_recorded_text_is_the_document_without_tool_markers(show_tool_calls: bool) -> None:
    """The text a streamed reply records is its document's slots, a blank line where a tool call split them."""
    presentation = TeamStreamPresentation.new(["general"], ["GeneralAgent"], show_tool_calls=show_tool_calls)
    member_call = ReportedCall(tool_call_id="call-1", tool_name="lookup", tool_args={})
    leader_call = ReportedCall(tool_call_id="call-2", tool_name="lookup", tool_args={})

    for event in (
        MemberEvent("general", "GeneralAgent", "run-1", TextDelta("Looking.")),
        MemberEvent("general", "GeneralAgent", "run-1", ToolStarted(member_call)),
        MemberEvent("general", "GeneralAgent", "run-1", TextDelta("Four seats.")),
        MemberEvent("general", "GeneralAgent", "run-2", TextDelta("Five now.")),
        TextDelta("Checking."),
        ToolStarted(leader_call),
        TextDelta("Done."),
    ):
        apply_team_event(presentation, event)

    assert presentation.text_without_tool_markers(finished=True) == (
        "**GeneralAgent**: Looking.\n\nFour seats.\n\nFive now.\n\n\n**Team Consensus**:\n\nChecking.\n\nDone."
    )
    assert ("🔧" in presentation.render_body(finished=True)) is show_tool_calls


@pytest.mark.parametrize(
    ("alice_text", "bob_text"),
    [
        ("Policy[^1].\n\n[^1]: Handbook", "Budget[^1].\n\n[^1]: Grant"),
        ("- Policy[^1].\n- [^1]: Handbook", "- Budget[^1].\n- [^1]: Grant"),
        ("- Policy[^1].\n\n    [^1]: Handbook", "- Budget[^1].\n\n    [^1]: Grant"),
    ],
    ids=["top-level", "list-item", "list-continuation"],
)
def test_colliding_team_member_footnotes_keep_both_sources_visible(alice_text: str, bob_text: str) -> None:
    """When two members define ``[^1]`` (top-level or inside lists), both definitions stay visible without mutation."""
    parts = _render_team_member_slots(
        ["alice", "bob"],
        display_names_by_id={"alice": "Alice", "bob": "Bob"},
        per_member={"alice": alice_text, "bob": bob_text},
        consensus="",
        finished=False,
    )
    body = "\n\n".join(parts)
    html = markdown_to_html(body)

    assert "[^m1-1]" not in body
    assert 'class="footnote-ref"' not in html
    assert "[^1]: Handbook" in html
    assert "[^1]: Grant" in html


def test_team_member_footnote_preserves_four_space_indented_code_block() -> None:
    """A 4-space indented code block containing ``[^1]`` is never treated as a footnote or mutated."""
    parts = _render_team_member_slots(
        ["alice", "bob"],
        display_names_by_id={"alice": "Alice", "bob": "Bob"},
        per_member={
            "alice": 'Policy[^1].\n\n    regex = "[^1]+"\n\n[^1]: Handbook',
            "bob": "Sample:\n\n    [^1]: not a footnote",
        },
        consensus="",
        finished=False,
    )
    body = "\n\n".join(parts)
    html = markdown_to_html(body)

    assert '    regex = "[^1]+"' in body
    assert "regex = &quot;[^1]+&quot;" in html
    assert "[^1]: not a footnote" in html
    assert '<sup class="footnote-ref"><a href="#fn1" id="fnref1">[1]</a></sup>' in html
    assert '<li id="fn1" class="footnote-item"><p>Handbook <a href="#fnref1" class="footnote-backref">↩︎</a></p>' in html


def test_disjoint_team_member_footnotes_render_as_html_footnotes() -> None:
    """Team members with distinct footnote labels render full interactive HTML footnotes."""
    parts = _render_team_member_slots(
        ["alice", "bob"],
        display_names_by_id={"alice": "Alice", "bob": "Bob"},
        per_member={
            "alice": "Policy[^1].\n\n[^1]: Handbook",
            "bob": "Budget[^2].\n\n[^2]: Grant",
        },
        consensus="",
        finished=False,
    )
    html = markdown_to_html("\n\n".join(parts))

    assert '<sup class="footnote-ref"><a href="#fn1" id="fnref1">[1]</a></sup>' in html
    assert '<sup class="footnote-ref"><a href="#fn2" id="fnref2">[2]</a></sup>' in html
    assert '<li id="fn1" class="footnote-item"><p>Handbook <a href="#fnref1" class="footnote-backref">↩︎</a></p>' in html
    assert '<li id="fn2" class="footnote-item"><p>Grant <a href="#fnref2" class="footnote-backref">↩︎</a></p>' in html
