"""The toolkit speaks both stable and unstable MSC3381 wire formats."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from mindroom.matrix.event_types import (
    STABLE_POLL_RESPONSE_TYPE,
    STABLE_POLL_START_TYPE,
    UNSTABLE_POLL_END_TYPE,
    UNSTABLE_POLL_RESPONSE_TYPE,
    UNSTABLE_POLL_START_TYPE,
)
from mindroom.matrix.polls import (
    PollAnswer,
    PollKind,
    PollStart,
    build_poll_edit_content,
    build_poll_end_content,
    build_poll_response_content,
    build_poll_start_content,
    format_poll_context_summary,
    new_answer_id,
    parse_poll_response_content,
    parse_poll_start_content,
    validate_poll_draft,
)


@pytest.mark.parametrize(
    ("wire_type", "kind", "text", "message"),
    [
        (STABLE_POLL_START_TYPE, "m.poll.disclosed", "m.text", "m.message"),
        (
            UNSTABLE_POLL_START_TYPE,
            "org.matrix.msc3381.poll.disclosed",
            "org.matrix.msc1767.text",
            "org.matrix.msc1767.message",
        ),
    ],
)
def test_minimal_start(wire_type: str, kind: str, text: str, message: str) -> None:
    """Read extensible text without a legacy top-level body."""
    content = {
        wire_type: {
            "question": {message: [{"body": "<b>Wrong</b>", "mimetype": "text/html"}, {"body": "  Lunch? "}]},
            "answers": [{"id": "a", text: " Pizza "}, {"id": "b", text: "Tacos"}],
            "kind": kind,
            "max_selections": 99,
        },
    }
    assert parse_poll_start_content(content, wire_type) == PollStart(
        "Lunch?",
        (PollAnswer("a", "Pizza"), PollAnswer("b", "Tacos")),
        PollKind.DISCLOSED,
        2,
        wire_type,
    )
    content[wire_type]["kind"] = "some.future.kind"
    content[wire_type]["max_selections"] = True
    start = parse_poll_start_content(content)
    assert start is not None
    assert start.kind is PollKind.UNDISCLOSED
    assert start.max_selections == 1
    content[wire_type]["answers"][1]["id"] = "a"
    assert parse_poll_start_content(content) is None


def test_authoring_and_parse_limits(draft: PollStart) -> None:
    """Incoming SDK polls can be larger than the agent can author."""
    options = tuple(PollAnswer(str(i), f"Option {i}") for i in range(21))
    content = {
        STABLE_POLL_START_TYPE: {
            "question": {"m.text": draft.question},
            "answers": [{"id": opt.id, "m.text": opt.text} for opt in options],
            "max_selections": 21,
        },
    }
    parsed = parse_poll_start_content(content)
    assert parsed is not None
    assert parsed.answers == options[:20]
    assert parsed.max_selections == 20
    for n in (2, 10):
        validate_poll_draft(replace(draft, answers=options[:n]))
    for n in (0, 1, 11, 20):
        with pytest.raises(ValueError, match="2-10"):
            validate_poll_draft(replace(draft, answers=options[:n]))


def test_reject_invalid_drafts(draft: PollStart) -> None:
    """Validate the actual question, text, identity, and selection invariants."""
    for invalid in (
        replace(draft, question="  "),
        replace(draft, answers=(PollAnswer("p", "  PIZZA "), draft.answers[0])),
        replace(draft, answers=(PollAnswer("a", "Salad"), draft.answers[0])),
        replace(draft, answers=(PollAnswer("", "Salad"), draft.answers[0])),
        replace(draft, answers=(PollAnswer("p", "  "), draft.answers[0])),
        replace(draft, max_selections=0),
        replace(draft, max_selections=4),
        replace(draft, max_selections=True),
    ):
        with pytest.raises(ValueError, match=r"question|answers|max_selections"):
            build_poll_start_content(invalid)


def test_builders_and_context(draft: PollStart) -> None:
    """Old readers get fallback text; the context shows definition and poll ID, not results."""
    relation = {"rel_type": "m.thread", "event_id": "$thread"}
    start = build_poll_start_content(draft, thread_relation=relation)
    assert start["m.relates_to"] == relation
    assert start["body"] == start["m.text"] == start["org.matrix.msc1767.text"] == "Lunch?\n1. Pizza\n2. Tacos\n3. Soup"
    assert parse_poll_start_content(start) == draft
    assert start[UNSTABLE_POLL_START_TYPE]["kind"] == "org.matrix.msc3381.poll.disclosed"
    replacement = replace(draft, event_type=STABLE_POLL_START_TYPE, kind=PollKind.UNDISCLOSED)
    edit = build_poll_edit_content("$root", replacement)
    assert edit[STABLE_POLL_START_TYPE]["kind"] == "m.poll.undisclosed"
    assert UNSTABLE_POLL_START_TYPE not in edit
    assert edit["body"] == edit["m.text"] == edit["org.matrix.msc1767.text"] == f"* {start['body']}"
    assert edit["m.relates_to"] == {"rel_type": "m.replace", "event_id": "$root"}
    assert parse_poll_start_content(edit["m.new_content"]) == replacement
    assert format_poll_context_summary(replacement, "$root").splitlines() == [
        "[poll, undisclosed, choose up to 1]",
        "Lunch?",
        "1. Pizza (ID: a)",
        "2. Tacos (ID: b)",
        "3. Soup (ID: c)",
        "poll $root; call polls(action=\"get\", event_id='$root') for live status/tallies",
    ]
    end = build_poll_end_content("$root")
    assert end == {
        "body": "Poll closed.",
        "m.text": "Poll closed.",
        "org.matrix.msc1767.text": "Poll closed.",
        UNSTABLE_POLL_END_TYPE: {},
        "m.relates_to": {"rel_type": "m.reference", "event_id": "$root"},
    }
    ids = {new_answer_id() for _ in range(10)}
    assert len(ids) == 10
    assert all(re.fullmatch("[0-9a-f]{16}", answer_id) for answer_id in ids)


@pytest.mark.parametrize("wire_type", [STABLE_POLL_RESPONSE_TYPE, UNSTABLE_POLL_RESPONSE_TYPE])
def test_retraction_is_distinct_from_malformed_response(wire_type: str) -> None:
    """An explicit empty answers array is a valid MSC3381 response."""
    assert parse_poll_response_content({wire_type: {"answers": []}}) == []
    assert parse_poll_response_content({wire_type: {"answers": ["a", "b"]}}) == ["a", "b"]
    assert parse_poll_response_content({wire_type: {"answers": ["a", 42]}}) is None
    assert parse_poll_response_content({wire_type: {}}) is None
    assert parse_poll_response_content(build_poll_response_content("$root", [])) == []
