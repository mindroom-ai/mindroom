"""Reduction stays deterministic across arrival order and malformed votes."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mindroom.matrix.event_types import STABLE_POLL_END_TYPE, UNSTABLE_POLL_END_TYPE, UNSTABLE_POLL_RESPONSE_TYPE
from mindroom.matrix.polls import (
    PollAnswer,
    PollKind,
    PollRelationEvent,
    PollStart,
    build_poll_edit_content,
    build_poll_end_content,
    build_poll_start_content,
    derive_poll_state,
)
from tests.polls.conftest import build_poll_response_content, wire_event


@pytest.fixture
def root(draft: PollStart) -> PollRelationEvent:
    """A readable original poll."""
    event = PollRelationEvent.from_source(wire_event("$poll", build_poll_start_content(draft)))
    assert event is not None
    return event


def vote(event_id: str, sender: str, ts: int, *ids: str) -> PollRelationEvent:
    """One response, including spoiled ballots and retractions."""
    return PollRelationEvent(
        event_id,
        sender,
        ts,
        UNSTABLE_POLL_RESPONSE_TYPE,
        build_poll_response_content("$poll", ids),
    )


def test_chat_stable_wire_interop() -> None:
    """Chat's wire-interop.spec.ts fixture closes on the first vote, ignoring the late change."""
    sender = "@alice:example.org"
    root = PollRelationEvent(
        "$stable",
        sender,
        10,
        "m.poll.start",
        {
            "m.poll.start": {
                "question": {"m.text": "Unstable poll test"},
                "kind": "m.poll.disclosed",
                "max_selections": 1,
                "answers": [
                    {"id": "first", "m.text": "First response"},
                    {"id": "second", "m.text": "Second response"},
                ],
            },
        },
    )
    reference = {"rel_type": "m.reference", "event_id": "$stable"}
    response = PollRelationEvent(
        "$vote",
        sender,
        11,
        "m.poll.response",
        {"m.poll.response": {"answers": ["first"]}, "m.relates_to": reference},
    )
    end = PollRelationEvent(
        "$end",
        sender,
        12,
        "m.poll.end",
        {"m.poll.end": {}, "m.text": "Poll closed", "m.relates_to": reference},
    )
    late = PollRelationEvent(
        "$late",
        sender,
        13,
        "m.poll.response",
        {"m.poll.response": {"answers": ["second"]}, "m.relates_to": reference},
    )

    opened = derive_poll_state(root, [], [response], [], may_close=lambda user: user == sender)
    assert not opened.ended
    assert opened.show_results
    assert opened.counts == {"first": 1, "second": 0}

    state = derive_poll_state(root, [], [response, late], [end], may_close=lambda user: user == sender)

    assert state.start.question == "Unstable poll test"
    assert state.start.answers == (PollAnswer("first", "First response"), PollAnswer("second", "Second response"))
    assert state.ended
    assert state.end_event_id == "$end"
    assert state.total_voters == 1
    assert state.counts == {"first": 1, "second": 0}
    assert state.winner_ids == ("first",)


def test_latest_response_wins_before_answer_validation(root: PollRelationEvent) -> None:
    """Duplicate and over-cap picks are trimmed, but even an out-of-cap unknown pick spoils the ballot."""
    responses = [
        vote("$old-ann", "ann", 11, "c"),
        vote("$new-ann", "ann", 12, "a", "unknown"),
        vote("$new-bob", "bob", 12),
        vote("$old-bob", "bob", 11, "c"),
        vote("$y-cid", "cid", 12, "c"),
        vote("$z-cid", "cid", 12, "a", "a", "b"),
        vote("$old-deb", "deb", 12, "c"),
        replace(
            vote("$new-deb", "deb", 13),
            content={"m.relates_to": {"rel_type": "m.reference", "event_id": "$poll"}},
        ),
    ]
    tally = derive_poll_state(root, [], responses, [], may_close=lambda _: False)
    assert tally == derive_poll_state(root, [], reversed(responses), [], may_close=lambda _: False)
    assert tally.counts == {"a": 1, "b": 0, "c": 0}
    assert tally.total_voters == 1
    assert tally.has_responses
    assert tally.show_results
    empty = derive_poll_state(root, [], responses[:4], [], may_close=lambda _: False)
    assert empty.has_responses
    assert empty.total_voters == 0


def test_latest_same_sender_valid_edit_and_earliest_authorized_end(root: PollRelationEvent, draft: PollStart) -> None:
    """Ties use IDs, and responses at the end timestamp itself still count."""

    def editing(event_id: str, question: str) -> PollRelationEvent:
        new = replace(draft, question=question, kind=PollKind.UNDISCLOSED, max_selections=2)
        return PollRelationEvent(
            event_id,
            root.sender,
            12,
            root.event_type,
            build_poll_edit_content(root.event_id, new),
        )

    end_content = build_poll_end_content(root.event_id)
    stable_end_content = build_poll_end_content(root.event_id, event_type=STABLE_POLL_END_TYPE)
    ends = [
        PollRelationEvent("$late", root.sender, 20, UNSTABLE_POLL_END_TYPE, end_content),
        PollRelationEvent("$ignored", "outsider", 11, STABLE_POLL_END_TYPE, stable_end_content),
        PollRelationEvent("$z", root.sender, 14, UNSTABLE_POLL_END_TYPE, end_content),
        PollRelationEvent("$a", "moderator", 14, STABLE_POLL_END_TYPE, stable_end_content),
    ]
    edits = [
        editing("$b", "Winning edit"),
        editing("$a", "Older edit"),
        replace(editing("$c", "Wrong sender"), sender="outsider"),
        replace(editing("$d", "Malformed"), content={"m.relates_to": {"rel_type": "m.replace", "event_id": "$poll"}}),
    ]
    responses = [vote("$prior", "voter", 14, "a", "a", "b", "c"), vote("$late-vote", "voter", 15, "c")]
    tally = derive_poll_state(
        root,
        edits,
        responses,
        ends,
        may_close={root.sender, "moderator"}.__contains__,
        unreadable_count=3,
        unreadable_edit=True,
        complete=False,
    )
    assert tally.start.question == "Winning edit"
    assert tally.start.kind is PollKind.UNDISCLOSED
    assert (tally.ended, tally.end_event_id) == (True, "$a")
    assert tally.counts == {"a": 1, "b": 1, "c": 0}
    assert tally.winner_ids == ("a", "b")
    assert tally.total_voters == 1
    assert tally.show_results
    assert (tally.unreadable_count, tally.unreadable_edit, tally.complete) == (3, True, False)
    assert not derive_poll_state(root, edits, [], [], may_close=lambda _: False).show_results


def test_closed_poll_uses_only_edits_before_first_authorized_end(root: PollRelationEvent, draft: PollStart) -> None:
    """Post-close edits, including one that sorts after the end on a tie, cannot invalidate ballots."""
    before = replace(draft, question="Dinner?")
    after = replace(before, answers=(PollAnswer("d", "Pasta"), draft.answers[1]), max_selections=2)
    edits = [
        replace(root, event_id=event_id, origin_server_ts=ts, content=build_poll_edit_content(root.event_id, start))
        for event_id, ts, start in [("$edit", 14, after), ("$z-edit", 13, after), ("$a-edit", 13, before)]
    ]
    ends = [
        PollRelationEvent(event_id, sender, ts, UNSTABLE_POLL_END_TYPE, build_poll_end_content(root.event_id))
        for event_id, sender, ts in [("$later", root.sender, 15), ("$end", root.sender, 13), ("$fake", "bob", 11)]
    ]
    tally = derive_poll_state(root, edits, [vote("$vote", "bob", 12, "a")], ends, may_close=lambda s: s == root.sender)
    assert tally.end_event_id == "$end"
    assert tally.start == before
    assert tally.winner_ids == ("a",)


def test_redacted_and_contentless_wire_events_do_not_vote_or_end() -> None:
    """Redaction markers matter even if a server still includes a cached body."""
    redacted = wire_event("$vote", build_poll_response_content("$poll", ["a"]), event_type=UNSTABLE_POLL_RESPONSE_TYPE)
    redacted["unsigned"] = {"redacted_because": {}}
    assert PollRelationEvent.from_source(redacted) is None
    assert PollRelationEvent.from_source(wire_event("$end", {}, event_type=STABLE_POLL_END_TYPE)) is None


@pytest.mark.parametrize(
    ("event_type", "malformed_text", "valid_payload"),
    [
        (STABLE_POLL_END_TYPE, {}, {"m.text": [{"body": "Closed"}]}),
        (STABLE_POLL_END_TYPE, {"m.text": "Closed"}, {"m.text": [{"body": "Closed"}]}),
        (STABLE_POLL_END_TYPE, {STABLE_POLL_END_TYPE: [], "m.text": "Closed"}, {"m.text": [{"body": "Closed"}]}),
        (STABLE_POLL_END_TYPE, {STABLE_POLL_END_TYPE: {}, "m.text": "  "}, {"m.text": [{"body": "Closed"}]}),
        (
            UNSTABLE_POLL_END_TYPE,
            {"org.matrix.msc1767.text": "Closed"},
            {"org.matrix.msc1767.text": "Closed", UNSTABLE_POLL_END_TYPE: {"extension": True}},
        ),
        *[
            (
                UNSTABLE_POLL_END_TYPE,
                {"org.matrix.msc1767.text": "Closed", UNSTABLE_POLL_END_TYPE: non_mapping},
                {"org.matrix.msc1767.text": "Closed", UNSTABLE_POLL_END_TYPE: {}},
            )
            for non_mapping in ([], "end", None)
        ],
        (
            UNSTABLE_POLL_END_TYPE,
            {UNSTABLE_POLL_END_TYPE: {}},
            {"org.matrix.msc1767.text": "Closed", UNSTABLE_POLL_END_TYPE: {}},
        ),
    ],
)
def test_malformed_end_does_not_reveal_results_or_cut_off_votes(
    root: PollRelationEvent,
    draft: PollStart,
    event_type: str,
    malformed_text: dict[str, object],
    valid_payload: dict[str, object],
) -> None:
    """A reference and an authorized sender are not a valid end without the wire payload."""
    root = replace(root, content=build_poll_start_content(replace(draft, kind=PollKind.UNDISCLOSED)))
    relation = {"m.relates_to": {"rel_type": "m.reference", "event_id": root.event_id}}
    malformed = PollRelationEvent("$malformed", root.sender, 11, event_type, {**relation, **malformed_text})
    valid = PollRelationEvent("$valid", root.sender, 13, event_type, {**relation, **valid_payload})
    responses = [vote("$between", "bob", 12, "b")]
    open_state = derive_poll_state(root, [], responses, [malformed], may_close=lambda _: True)
    assert not open_state.ended
    assert not open_state.show_results
    closed_state = derive_poll_state(root, [], responses, [malformed, valid], may_close=lambda _: True)
    assert closed_state.end_event_id == "$valid"
    assert closed_state.show_results
    assert closed_state.winner_ids == ("b",)
