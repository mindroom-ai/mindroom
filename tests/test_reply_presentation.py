"""Reply presentations render the same bodies and statuses main's streamer writes."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from mindroom.delivery_gateway import _with_note
from mindroom.llm.events import ReportedCall
from mindroom.matrix_content_keys import STREAM_STATUS_CANCELLED, STREAM_STATUS_COMPLETED, STREAM_STATUS_ERROR
from mindroom.reply_lifecycle import NoteKind
from mindroom.reply_presentation import (
    _CANCELLED_RESPONSE_NOTE,
    _RESTART_INTERRUPTED_RESPONSE_NOTE,
    AGENT_PLACEHOLDER,
    INTERRUPTED_RESPONSE_NOTE,
    TEAM_PLACEHOLDER,
    Presentation,
    Segment,
    _format_stream_error_note,
    after_restart,
    continued_by,
    decode_presentation,
    encode_presentation,
    format_error_note,
    note_segment,
    pending_span_ids,
    project_answer,
    render,
    render_body,
    with_answer,
    with_display_body,
    with_trailing_note,
)
from mindroom.tool_system.events import (
    ToolTraceEntry,
    deserialize_tool_trace,
    format_tool_combined,
    format_tool_completed_event,
    format_tool_started_event,
    serialize_tool_trace,
)
from mindroom.turn_restrictions import (
    _MALFORMED_TURN_RESTRICTIONS,
    AUTOMATION_WRITE_CAPABILITY,
    UNRESTRICTED,
    GitHubPRScope,
    TurnRestrictions,
)


def _trace(name: str, *, call_id: str | None = None) -> ToolTraceEntry:
    return ToolTraceEntry(
        type="tool_call_completed",
        tool_name=name,
        args_preview="{}",
        result_preview="ok",
        tool_call_id=call_id,
        member_id="member" if call_id else None,
    )


def _answer(text: str, *traces: ToolTraceEntry, span_id: str = "span-1") -> Segment:
    return Segment(kind="answer", text=text, span_id=span_id, tool_trace=traces)


def test_codec_round_trips_every_field() -> None:
    """A stored presentation restores segments, notes, internal trace identity, and team state."""
    presentation = Presentation(
        segments=(
            _answer("first\n\n🔧 `search` [1]", _trace("search", call_id="call-1")),
            note_segment(NoteKind.RESTART),
            Segment(
                kind="answer",
                text="team body",
                span_id="span-2",
                team_state={"kind": "team_stream", "version": 3, "members": ["a"]},
            ),
        ),
        trailing_note=note_segment(NoteKind.ERROR, format_error_note("boom")),
        placeholder=TEAM_PLACEHOLDER,
        show_tool_calls=False,
    )

    wire = json.loads(encode_presentation(presentation))
    assert wire["version"] == 1
    assert [(part["kind"], "subtype" in part) for part in wire["segments"]] == [
        ("answer", False),
        ("note", False),
        ("answer", False),
    ]
    assert "subtype" not in wire["trailing_note"]
    restored = decode_presentation(json.dumps(wire))

    assert restored == presentation
    assert restored.segments[0].tool_trace[0].tool_call_id == "call-1"
    assert restored.segments[0].tool_trace[0].member_id == "member"


def test_progress_kind_survives_checkpoint_and_restart() -> None:
    """Keep the v1 wire readable on rollback while the subtype distinguishes progress on replay."""
    marker = "🔧 `search` [1]"
    held = project_answer(_answer(f"No\n\n{marker}", _trace("search")), hold_no_reply="prefix")
    assert (held.kind, held.text) == ("progress", marker)
    assert project_answer(_answer(marker), hold_no_reply="prefix").kind == "answer"
    current = encode_presentation(Presentation(segments=(held,)))
    wire = json.loads(current)
    assert wire["version"] == 1
    [part] = wire["segments"]
    assert (part["kind"], part.pop("subtype"), part["text"]) == ("answer", "progress", marker)
    assert decode_presentation(json.dumps(wire)).segments == (_answer(marker, _trace("search")),)
    replay = after_restart(decode_presentation(current))
    assert replay.segments[0] == held
    assert replay.segments[1].note is NoteKind.RESTART


def test_codec_rejects_unknown_versions_and_malformed_segments() -> None:
    """A presentation written by another version is never guessed at."""
    with pytest.raises(ValueError, match="version"):
        decode_presentation('{"version": 99}')
    with pytest.raises(TypeError, match="malformed"):
        decode_presentation(
            '{"version": 1, "segments": [{"kind": "answer"}], "placeholder": "x", "show_tool_calls": true}',
        )


def test_codec_stores_only_derived_denials() -> None:
    """Absent policy is unrestricted; no stored presentation can grant a scoped allowance."""
    empty = json.loads(encode_presentation(Presentation()))
    assert "turn_restrictions" not in empty
    assert decode_presentation(json.dumps(empty)).turn_restrictions == UNRESTRICTED

    policy = TurnRestrictions(
        frozenset({AUTOMATION_WRITE_CAPABILITY, "plugin:charge"}),
        GitHubPRScope("github", "@user:localhost", "general", "!room:localhost", "$thread", "1" * 64),
    )
    presentation = Presentation(turn_restrictions=policy)
    assert presentation.turn_restrictions == policy.derived()
    assert json.loads(encode_presentation(presentation))["turn_restrictions"] == policy.derived().to_dict()
    assert decode_presentation(json.dumps({**empty, "turn_restrictions": policy.to_dict()})) == presentation


@pytest.mark.parametrize("invalid", [None, {}, {"denied": []}, {"denied": [1]}])
def test_codec_fails_closed_on_present_malformed_restrictions(invalid: object) -> None:
    """A malformed stored restriction cannot be interpreted as no restrictions."""
    stored = json.loads(encode_presentation(Presentation()))
    stored["turn_restrictions"] = invalid
    denials = decode_presentation(json.dumps(stored)).turn_restrictions
    assert denials == _MALFORMED_TURN_RESTRICTIONS
    assert denials.denies("plugin:charge")


@pytest.mark.parametrize(
    "visible",
    ["partial answer", "partial answer\n\n🔧 `search` [1]", ""],
)
def test_cancel_and_interruption_bodies_match_main(visible: str) -> None:
    """A trailing cancel or interruption note renders exactly main's terminal text."""
    for kind, note in (
        (NoteKind.CANCELLED, _CANCELLED_RESPONSE_NOTE),
        (NoteKind.INTERRUPTED, INTERRUPTED_RESPONSE_NOTE),
    ):
        presentation = Presentation(segments=(_answer(visible),) if visible else ())
        body, _trace_entries = render_body(with_trailing_note(presentation, note_segment(kind)))
        assert body == (f"{visible}\n\n{note}" if visible else note)


def test_error_note_matches_main() -> None:
    """An error note uses main's wording and truncation."""
    long_error = "x" * 400
    assert format_error_note(long_error) == _format_stream_error_note(long_error)
    assert format_error_note("") == _format_stream_error_note("")
    presentation = with_trailing_note(
        Presentation(segments=(_answer("text"),)),
        note_segment(NoteKind.ERROR, format_error_note("boom")),
    )
    assert render_body(presentation)[0] == f"text\n\n{_format_stream_error_note('boom')}"


def test_restart_continuation_matches_main_and_numbers_tools_across_segments() -> None:
    """A replay continues below the shown work and the restart note, numbering its tools after the stopped ones."""
    shown = Presentation(segments=(_answer("before\n\n🔧 `search` [1]", _trace("search")),))
    resumed = after_restart(shown)
    resumed = with_answer(resumed, _answer("🔧 `fetch` [1]\n\nafter", _trace("fetch"), span_id="span-2"))

    body, trace = render_body(resumed)

    # As main continued: below what the stopped attempt showed and the restart note.
    assert body == f"before\n\n🔧 `search` [1]\n\n{_RESTART_INTERRUPTED_RESPONSE_NOTE}\n\n🔧 `fetch` [2]\n\nafter"
    assert [entry.tool_name for entry in trace] == ["search", "fetch"]


def test_restart_of_a_placeholder_replaces_it() -> None:
    """A reply that showed only its placeholder is replaced, not annotated."""
    assert after_restart(Presentation()) == Presentation()
    assert after_restart(Presentation(segments=(_answer(AGENT_PLACEHOLDER),))).segments == ()


def test_restart_retains_an_emoji_only_finding() -> None:
    """A shown finding survives the checkpoint even when it contains no letters or digits."""
    shown = Presentation(segments=(project_answer(_answer("✅")),))
    recovered = after_restart(decode_presentation(encode_presentation(shown)))
    assert render_body(recovered)[0] == f"✅\n\n{_RESTART_INTERRUPTED_RESPONSE_NOTE}"


def test_approval_wait_note_shows_only_without_an_answer() -> None:
    """A paused reply keeps its answer visible; the wait text replaces only the placeholder."""
    wait = note_segment(NoteKind.APPROVAL_WAIT, "Waiting for approval: `shell`")
    assert render_body(with_trailing_note(Presentation(), wait))[0] == "Waiting for approval: `shell`"
    assert render_body(with_trailing_note(Presentation(segments=(_answer("partial"),)), wait))[0] == "partial"


def test_continued_by_hands_the_paused_answer_to_the_resume() -> None:
    """An approval resume continues the paused answer segment and drops the wait note."""
    paused = with_trailing_note(
        Presentation(segments=(_answer("partial", _trace("shell")),)),
        note_segment(NoteKind.APPROVAL_WAIT, "Waiting"),
    )
    resumed = continued_by(paused, "span-2")
    assert resumed.trailing_note is None
    assert resumed.segments[-1].span_id == "span-2"
    assert resumed.segments[-1].text == "partial"


def test_with_answer_leaves_a_continued_answer_until_the_span_has_output() -> None:
    """An empty span cannot replace a resumed answer; team state and nonblank text can."""
    presentation = continued_by(Presentation(segments=(_answer("partial"),)), "resume")
    for text in ("", " \t\n"):
        assert with_answer(presentation, _answer(text, span_id="resume")) is presentation

    team_answer = Segment(kind="answer", text="", span_id="resume", team_state={})
    assert with_answer(presentation, team_answer).segments == (team_answer,)
    answer = _answer("continued  ", span_id="resume")
    assert with_answer(presentation, answer).segments == (answer,)


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ("completed", STREAM_STATUS_COMPLETED),
        ("cancelled", STREAM_STATUS_CANCELLED),
        ("failed", STREAM_STATUS_ERROR),
    ],
)
def test_terminal_wire_status_per_state(state: str, expected: str) -> None:
    """A terminal write carries the wire status earlier releases sent for its reply state."""
    assert render(Presentation(segments=(_answer("answer"),)), state=state).stream_status == expected


def test_terminal_write_of_a_non_terminal_state_is_refused() -> None:
    """A terminal write needs a terminal reply state."""
    with pytest.raises(ValueError, match="terminal"):
        render(Presentation(), state="active")


def test_render_hides_trace_when_tool_calls_are_hidden() -> None:
    """Hidden traces stay off the wire while the body keeps its text."""
    rendered = render(Presentation(segments=(_answer("raw", _trace("search")),), show_tool_calls=False), state="failed")
    assert rendered.body == "raw"
    assert rendered.tool_trace == ()


def test_render_of_an_empty_reply_is_its_placeholder() -> None:
    """A reply with nothing to show renders its kind's placeholder."""
    assert render(Presentation(placeholder=TEAM_PLACEHOLDER), state="cancelled").body == TEAM_PLACEHOLDER


def test_restart_after_a_noted_interruption_carries_one_note() -> None:
    """Notes a stopped reply already showed are dropped before the restart note, as they read back from Matrix."""
    interrupted = with_trailing_note(Presentation(segments=(_answer("partial"),)), note_segment(NoteKind.INTERRUPTED))
    once = after_restart(interrupted)
    assert render_body(once)[0] == "partial\n\n**[Response interrupted by service restart]**"
    twice = after_restart(once)
    assert render_body(twice)[0] == render_body(once)[0]


_RUNNING = ToolTraceEntry(type="tool_call_started", tool_name="counter", tool_call_id="call-1")


def test_codec_round_trips_frozen_card_provenance_only_while_pending() -> None:
    """Freezing display text keeps per-card provenance without claiming the segment belongs to one span."""
    earlier = Segment(kind="answer", text="Earlier work", tool_trace=(_trace("search"),))
    paused = Presentation(segments=(earlier, _answer("🔧 `counter` [1] ⏳", _RUNNING)))
    body = "Earlier work\n\nFormatted question\n\n🔧 `counter` [2] ⏳"
    frozen = with_display_body(paused, body, render_body(paused)[1])

    stored = json.loads(encode_presentation(frozen))
    [part] = stored["segments"]
    assert "span_id" not in part
    assert part["trace_span_ids"] == [None, "span-1"]
    restored = decode_presentation(json.dumps(stored))
    assert restored == frozen
    assert pending_span_ids(restored) == ("span-1",)

    completed = _trace("counter", call_id="call-1")
    unrelated = after_restart(restored, recorded_by_span={"another-span": (completed,)})
    assert unrelated.segments[0].tool_trace[-1].is_error
    ended = after_restart(restored, recorded_by_span={"span-1": (completed,)})
    assert ended.segments[0].tool_trace[-1].result_preview == "ok"
    assert ended.segments[0].trace_span_ids == ()
    assert "trace_span_ids" not in json.loads(encode_presentation(ended))["segments"][0]

    # A formatted display with only completed cards never needs the field.
    finished = Presentation(segments=(_answer("Done", completed),))
    formatted = with_display_body(finished, "Formatted answer", (completed,))
    encoded = encode_presentation(formatted)
    assert "trace_span_ids" not in json.loads(encoded)["segments"][0]
    assert decode_presentation(encoded).segments[0].trace_span_ids == ()


def test_a_restart_no_longer_shows_the_stopped_attempts_running_call_as_running() -> None:
    """Nothing completes a stopped attempt's running call, so the work a replay continues below drops its hourglass."""
    stopped = _answer("before\n\n🔧 `search` [1]\n\n🔧 `counter` [2] ⏳", _trace("search"), _RUNNING)
    shown = Presentation(segments=(stopped,))

    body, trace = render_body(with_answer(after_restart(shown), _answer("after", span_id="span-2")))

    assert body == f"before\n\n🔧 `search` [1]\n\n🔧 `counter` [2]\n\n{_RESTART_INTERRUPTED_RESPONSE_NOTE}\n\nafter"
    assert [(entry.type, entry.tool_call_id) for entry in trace] == [
        ("tool_call_completed", None),
        ("tool_call_completed", "call-1"),
    ]


@pytest.mark.parametrize("kind", [NoteKind.CANCELLED, NoteKind.INTERRUPTED])
def test_an_ending_note_no_longer_shows_a_running_call_as_running(kind: NoteKind) -> None:
    """A note that ends the reply's work settles its running calls; the approval wait keeps them pending."""
    paused = Presentation(segments=(_answer("🔧 `counter` [1] ⏳", _RUNNING),))

    ended = render(with_trailing_note(paused, note_segment(kind)), state="cancelled")
    waiting = render_body(with_trailing_note(paused, note_segment(NoteKind.APPROVAL_WAIT, "Waiting")))

    assert ended.body == f"🔧 `counter` [1]\n\n{note_segment(kind).text}"
    assert [entry.type for entry in ended.tool_trace] == ["tool_call_completed"]
    assert waiting[0] == "🔧 `counter` [1] ⏳"
    assert [entry.type for entry in waiting[1]] == ["tool_call_started"]


@pytest.mark.parametrize("kind", [NoteKind.RESTART, NoteKind.CANCELLED, NoteKind.INTERRUPTED])
def test_a_cut_short_reply_marks_only_unconfirmed_calls_as_errors(kind: NoteKind) -> None:
    """A stopped card says its outcome is unknown, without rewriting finished results or exposing private previews."""
    success = ToolTraceEntry(type="tool_call_completed", tool_name="noop")
    failure = ToolTraceEntry(type="tool_call_completed", tool_name="fetch", result_preview="Not found", is_error=True)
    confidential = ToolTraceEntry(
        type="tool_call_started",
        tool_name="sharing_write",
        args_preview="action=stage_item",
        result_preview="Unconfirmed",
    )
    shown = Presentation(segments=(_answer("🔧 `counter` [3] ⏳", success, failure, _RUNNING, confidential),))

    def end(presentation: Presentation) -> Presentation:
        if kind is NoteKind.RESTART:
            return after_restart(presentation)
        return with_trailing_note(presentation, note_segment(kind))

    ended = end(shown)
    body, trace = render_body(ended)
    assert "⏳" not in body
    assert all(entry.type == "tool_call_completed" for entry in trace)
    succeeded, failed, interrupted, hidden = trace
    assert succeeded.is_error is False
    assert succeeded.result_preview is None
    assert failed.is_error is True
    assert failed.result_preview == "Not found"
    assert interrupted.is_error is True
    assert interrupted.result_preview == "Interrupted before returning a result; outcome unknown."
    assert hidden.is_error is True
    assert hidden.result_preview == "Unconfirmed"
    assert hidden.public_previews() == (None, None)
    assert _RUNNING.type == "tool_call_started"
    assert _RUNNING.is_error is False

    wire = serialize_tool_trace(trace)
    assert wire[2]["is_error"] is True
    assert wire[2]["result_preview"] == interrupted.result_preview
    assert wire[3] == {"type": "tool_call_completed", "tool_name": "sharing_write", "is_error": True}
    restored = deserialize_tool_trace(wire)
    assert restored[2].is_error is True
    assert restored[2].result_preview == interrupted.result_preview
    repeated_body, repeated_trace = render_body(end(ended))
    assert repeated_body == body
    internal_wire = serialize_tool_trace(trace, include_internal=True)
    assert serialize_tool_trace(repeated_trace, include_internal=True) == internal_wire


def test_a_stopped_segment_recovers_tool_results_from_its_own_span() -> None:
    """A stale display marker is not evidence that a matching recorded completion was interrupted."""
    pending = tuple(
        ToolTraceEntry(
            type="tool_call_started",
            tool_name=name,
            tool_call_id=call_id,
            args_preview="shown",
            started_at=1,
        )
        for name, call_id in (("write", "1"), ("fetch", "2"), ("counter", "3"))
    )
    shown = Presentation(segments=(_answer("Partial", *pending),))
    recorded = {
        "span-1": (
            ToolTraceEntry(type="tool_call_completed", tool_name="write", tool_call_id="1", args_preview="recorded"),
            ToolTraceEntry(
                type="tool_call_completed",
                tool_name="fetch",
                tool_call_id="2",
                result_preview="Offline",
                truncated=True,
                is_error=True,
            ),
            ToolTraceEntry(type="tool_call_completed", tool_name="other", tool_call_id="3"),
        ),
        "another-span": (ToolTraceEntry(type="tool_call_completed", tool_name="counter", tool_call_id="3"),),
    }

    _, (succeeded, failed, interrupted) = render_body(after_restart(shown, recorded_by_span=recorded))

    assert [entry.type for entry in (succeeded, failed, interrupted)] == ["tool_call_completed"] * 3
    assert all(entry.started_at is None for entry in (succeeded, failed, interrupted))
    assert succeeded.is_error is False
    assert succeeded.result_preview is None
    assert succeeded.args_preview == "shown"
    assert failed.is_error is True
    assert failed.result_preview == "Offline"
    assert failed.truncated
    assert interrupted.is_error is True
    assert interrupted.result_preview == "Interrupted before returning a result; outcome unknown."


@pytest.mark.parametrize("duplicate_in", ["recorded", "displayed", "both"])
def test_a_reused_call_id_does_not_apply_an_earlier_result_to_a_pending_card(duplicate_in: str) -> None:
    """A repeated ID in either trace makes it unsafe to match the pending card to the recorded success."""
    completed = _trace("counter", call_id="call-1")
    recorded = (completed, _RUNNING) if duplicate_in != "displayed" else (completed,)
    shown = (
        _answer("🔧 `counter` [1]\n\n🔧 `counter` [2] ⏳", completed, _RUNNING)
        if duplicate_in != "recorded"
        else _answer("🔧 `counter` [1] ⏳", _RUNNING)
    )

    body, (*earlier, interrupted) = render_body(
        after_restart(Presentation(segments=(shown,)), recorded_by_span={"span-1": recorded}),
    )

    assert "⏳" not in body
    assert [(card.is_error, card.result_preview) for card in earlier] == (
        [(False, "ok")] if duplicate_in != "recorded" else []
    )
    assert interrupted.type == "tool_call_completed"
    assert interrupted.is_error is True
    assert interrupted.result_preview == "Interrupted before returning a result; outcome unknown."


@pytest.mark.parametrize("kind", [NoteKind.DELIVERY_FAILED, NoteKind.CANCELLED])
def test_a_delivery_failed_note_shows_alone_where_a_cancellation_keeps_the_answer(kind: NoteKind) -> None:
    """Matrix refused the answer, so its delivery-failed note replaces it; a cancellation keeps the answer above it.

    So what live frames showed past the last saved edit never reaches a delivery-failed note.
    """
    body, _trace = render_body(_with_note(Presentation(segments=(_answer("Partial answer"),)), note_segment(kind)))

    assert body.endswith(str(note_segment(kind).text))
    assert ("Partial answer" in body) is (kind is NoteKind.CANCELLED)


def test_codec_round_trips_ai_run_and_decodes_legacy_json_without_ai_run() -> None:
    """Presentation.ai_run round-trips through JSON, stays omitted when unset, and survives notes/resumes."""
    provisional = {
        "version": 1,
        "model": {"config": "default", "id": "gpt-primary", "provider": "OpenAI"},
        "usage": {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100},
        "cost": {"usd": "0.0028"},
        "context": {"input_tokens": 1000, "window_tokens": 100000},
        "tools": {"count": 1},
    }
    presentation = Presentation(
        segments=(_answer("partial"),),
        trailing_note=note_segment(NoteKind.APPROVAL_WAIT, "Waiting"),
        ai_run=provisional,
    )

    encoded = encode_presentation(presentation)
    assert '"ai_run":' in encoded
    restored = decode_presentation(encoded)
    assert restored == presentation
    assert restored.ai_run == provisional

    # Unset ai_run stays absent from serialized JSON, and legacy JSON without ai_run decodes as None.
    assert '"ai_run"' not in encode_presentation(Presentation())
    legacy = '{"placeholder":"Thinking...","segments":[],"show_tool_calls":true,"version":1}'
    assert decode_presentation(legacy).ai_run is None

    # Non-object ai_run is rejected as malformed.
    with pytest.raises(TypeError, match="malformed"):
        decode_presentation(
            '{"version": 1, "segments": [], "placeholder": "x", "show_tool_calls": true, "ai_run": "bad"}',
        )

    # Notes and approval resumes preserve ai_run; restart clears it only when replacing an empty placeholder.
    assert with_trailing_note(presentation, note_segment(NoteKind.CANCELLED)).ai_run == provisional
    assert continued_by(presentation, "span-2").ai_run == provisional
    assert after_restart(presentation).ai_run == provisional
    assert after_restart(Presentation(ai_run=provisional)).ai_run is None


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("workflow_write", {"action": "amend", "source": "opaque-text", "reason": "opaque-text"}),
        ("workflow_write", {"action": "steer", "message": "opaque-text"}),
        ("workflow_write", {"action": "skip", "node_id": "n10", "reason": "opaque-text"}),
        ("workflow_read", {"action": "get", "messages": True}),
        ("call_tool", {"name": "workflow.workflow_write", "arguments": {"action": "steer", "message": "opaque-text"}}),
    ],
)
def test_live_workflow_control_survives_trace_restore_without_private_previews(
    tool: str,
    arguments: dict[str, object],
) -> None:
    """Both fresh and restored presentation entries omit private workflow arguments and receipts."""
    _, entry = format_tool_combined(tool, arguments, "opaque-text")
    live = format_tool_completed_event(ReportedCall("private-call", tool, arguments, result="opaque-text"))
    assert live.public_previews() == (None, None)
    persisted = serialize_tool_trace([entry], include_internal=True)
    assert "opaque-text" not in json.dumps(persisted)
    assert deserialize_tool_trace(persisted)[0].public_previews() == (None, None)


def test_public_workflow_cancel_previews_survive_trace_restore() -> None:
    """A safe workflow action keeps its run ID and result both live and after decoding."""
    args = {"action": "cancel", "run_id": "wf-example"}
    result = json.dumps({"run_id": "wf-example", "status": "cancelled"})
    call = ReportedCall("cancel-call", "workflow_write", args, result=result)
    _, started = format_tool_started_event(call)
    completed = format_tool_completed_event(call)
    stored = serialize_tool_trace([started, completed], include_internal=True)
    fresh = serialize_tool_trace([started, completed])
    assert fresh == serialize_tool_trace(deserialize_tool_trace(stored))
    assert fresh[0]["args_preview"] == fresh[1]["args_preview"] == "action=cancel, run_id=wf-example"
    assert fresh[1]["result_preview"] == result


def test_restart_keeps_a_recorded_shell_handoff_in_a_stale_pending_slot() -> None:
    """Cutting short a pending display keeps the recorded handoff, not a false interruption."""
    pending = ToolTraceEntry("tool_call_started", "demo", tool_call_id="nested", args_preview="hello")
    handed_off = replace(pending, type="tool_call_completed", background_job_id="0123456789abcdef")
    shown = Presentation(segments=(_answer("🔧 `demo` [1] ⏳", pending),))
    ended = after_restart(shown, recorded_by_span={"span-1": (handed_off,)})
    body, (tool,) = render_body(decode_presentation(encode_presentation(ended)))
    assert "⏳" not in body
    assert serialize_tool_trace((tool,)) == serialize_tool_trace((handed_off,))
