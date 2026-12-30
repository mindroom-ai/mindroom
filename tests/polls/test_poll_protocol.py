"""The toolkit speaks both stable and unstable MSC3381 wire formats."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING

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
    build_poll_start_content,
    format_poll_context_summary,
    new_answer_id,
    parse_poll_response_content,
    parse_poll_start_content,
    validate_poll_draft,
)
from tests.polls.conftest import build_poll_response_content

if TYPE_CHECKING:
    from typing import Any


@pytest.mark.parametrize(
    ("wire_type", "key", "id_key", "kind", "message", "answers"),
    [
        (
            "m.poll.start",
            "m.poll",
            "m.id",
            "m.disclosed",
            "m.text",
            [{"m.id": "a", "m.text": [{"body": " Pizza "}]}, {"m.id": "b", "m.text": [{"body": "Tacos"}]}],
        ),
        (
            "m.poll.start",
            "m.poll.start",
            "id",
            "m.poll.disclosed",
            "m.message",
            [{"id": "a", "m.text": " Pizza "}, {"id": "b", "m.text": "Tacos"}],
        ),
        (
            "org.matrix.msc3381.poll.start",
            "org.matrix.msc3381.poll.start",
            "id",
            "org.matrix.msc3381.poll.disclosed",
            "org.matrix.msc1767.message",
            [{"id": "a", "org.matrix.msc1767.text": " Pizza "}, {"id": "b", "org.matrix.msc1767.text": "Tacos"}],
        ),
    ],
)
def test_minimal_start(
    wire_type: str,
    key: str,
    id_key: str,
    kind: str,
    message: str,
    answers: list[dict[str, Any]],
) -> None:
    """Read extensible text without a legacy top-level body."""
    content = {
        key: {
            "question": {message: [{"body": "<b>Wrong</b>", "mimetype": "text/html"}, {"body": "  Lunch? "}]},
            "answers": answers,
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
    other_type = UNSTABLE_POLL_START_TYPE if wire_type == STABLE_POLL_START_TYPE else STABLE_POLL_START_TYPE
    assert parse_poll_start_content(content, other_type) is None
    content[key]["kind"] = "some.future.kind"
    content[key]["max_selections"] = True
    start = parse_poll_start_content(content, wire_type)
    assert start is not None
    assert start.kind is PollKind.UNDISCLOSED
    assert start.max_selections == 1
    answers[1][id_key] = "a"
    assert parse_poll_start_content(content, wire_type) is None


def test_authoring_and_parse_limits(draft: PollStart) -> None:
    """Incoming SDK polls can be larger than the agent can author."""
    options = tuple(PollAnswer(str(i), f"Option {i}") for i in range(21))
    content = {
        "m.poll": {
            "question": {"m.text": [{"body": draft.question}]},
            "answers": [{"m.id": opt.id, "m.text": [{"body": opt.text}]} for opt in options],
            "max_selections": 21,
        },
    }
    parsed = parse_poll_start_content(content, STABLE_POLL_START_TYPE)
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


def test_builders_and_context(draft: PollStart, stable_content: dict[str, Any]) -> None:
    """Old readers get fallback text; the context shows definition and poll ID, not results."""
    relation = {"rel_type": "m.thread", "event_id": "$thread"}
    start = build_poll_start_content(draft, thread_relation=relation)
    assert start["m.relates_to"] == relation
    assert start["body"] == start["m.text"] == start["org.matrix.msc1767.text"] == "Lunch?\n1. Pizza\n2. Tacos\n3. Soup"
    assert parse_poll_start_content(start, draft.event_type) == draft
    assert start[UNSTABLE_POLL_START_TYPE]["kind"] == "org.matrix.msc3381.poll.disclosed"
    replacement = replace(draft, event_type=STABLE_POLL_START_TYPE, kind=PollKind.UNDISCLOSED)
    edit = build_poll_edit_content("$root", replacement)
    stable_content["m.poll"]["kind"] = "m.undisclosed"
    assert edit == {
        "body": f"* {start['body']}",
        "m.text": [{"body": f"* {start['body']}"}],
        "m.poll": stable_content["m.poll"],
        "m.new_content": {"body": start["body"], **stable_content},
        "m.relates_to": {"rel_type": "m.replace", "event_id": "$root"},
    }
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


@pytest.mark.parametrize(
    ("wire_type", "ballot", "retraction", "malformed"),
    [
        (STABLE_POLL_RESPONSE_TYPE, {"m.selections": ["a", "b"]}, {"m.selections": []}, {"m.selections": [42]}),
        (
            UNSTABLE_POLL_RESPONSE_TYPE,
            {"org.matrix.msc3381.poll.response": {"answers": ["a", "b"]}},
            {"org.matrix.msc3381.poll.response": {"answers": []}},
            {"org.matrix.msc3381.poll.response": {"answers": [42]}},
        ),
    ],
)
def test_retraction_is_distinct_from_malformed_response(
    wire_type: str,
    ballot: dict[str, object],
    retraction: dict[str, object],
    malformed: dict[str, object],
) -> None:
    """An explicit empty selections array is a valid MSC3381 response."""
    assert parse_poll_response_content(retraction, wire_type) == []
    assert parse_poll_response_content(ballot, wire_type) == ["a", "b"]
    assert parse_poll_response_content(malformed, wire_type) is None
    other_type = UNSTABLE_POLL_RESPONSE_TYPE if wire_type == STABLE_POLL_RESPONSE_TYPE else STABLE_POLL_RESPONSE_TYPE
    assert parse_poll_response_content(ballot, other_type) is None
    assert build_poll_response_content("$root", ["a", "b"], event_type=wire_type) == {
        **ballot,
        "m.relates_to": {"rel_type": "m.reference", "event_id": "$root"},
    }


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ({"m.poll.response": {"answers": []}}, []),
        ({"m.poll.response": {"answers": [42]}}, None),
        ({"m.selections": [], "m.poll.response": {"answers": ["a"]}}, []),
        ({"m.selections": None, "m.poll.response": {"answers": ["a"]}}, None),
    ],
)
def test_stable_response_alias_preserves_canonical_precedence(
    content: dict[str, object],
    expected: list[str] | None,
) -> None:
    """Use the SDK alias only when canonical selections are absent, retaining ballot validation."""
    assert parse_poll_response_content(content, STABLE_POLL_RESPONSE_TYPE) == expected
