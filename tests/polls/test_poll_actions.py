"""Poll tool actions preserve Matrix wire payloads and bound transport reads."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom.constants import ACTING_REQUESTER_KEY
from mindroom.custom_tools import poll_snapshot
from mindroom.matrix.event_types import (
    STABLE_POLL_END_TYPE,
    STABLE_POLL_RESPONSE_TYPE,
    STABLE_POLL_START_TYPE,
    UNSTABLE_POLL_END_TYPE,
)
from mindroom.matrix.polls import PollKind, build_poll_edit_content, build_poll_end_content, build_poll_start_content
from tests.polls.conftest import wire_event
from tests.polls.toolkit_harness import (
    _ALICE,
    _POLL,
    _restrict_history,
    _vote,
    room_fixture,  # noqa: F401 - pytest fixture.
)

if TYPE_CHECKING:
    from typing import Any, Literal

    from mindroom.matrix.polls import PollStart
    from tests.polls.toolkit_harness import _Room

pytestmark = pytest.mark.asyncio


async def test_create_stamps_requester_and_thread_fallback(room: _Room) -> None:
    """Send a single native poll in the inherited thread and return its generated answer IDs."""
    room.context.conversation_reader.latest_thread_event_id = AsyncMock(return_value="$latest")
    result = await room.run("create", question="Pick lunch", answers=[" Pizza ", "Tacos"], max_selections=2)
    assert result["status"] == "ok"
    assert result["event_id"] == "$sent1"
    assert result["room_id"] == room.context.room_id
    assert result["thread_id"] == room.context.resolved_thread_id
    [(kind, content)] = room.sent
    assert kind == "org.matrix.msc3381.poll.start"
    assert content[ACTING_REQUESTER_KEY] == _ALICE
    assert content["m.relates_to"] == {
        "rel_type": "m.thread",
        "event_id": room.context.resolved_thread_id,
        "is_falling_back": True,
        "m.in_reply_to": {"event_id": "$latest"},
    }
    assert result["answers"] == [{"id": answer["id"], "text": answer["m.text"]} for answer in content[kind]["answers"]]
    assert [answer["text"] for answer in result["answers"]] == ["Pizza", "Tacos"]
    assert room.reads == ["state", "m.room.power_levels", "m.room.create", "joined_members", "m.room.encryption"]


@pytest.mark.parametrize("action", ["create", "edit"])
@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"question": 3}, "question must be a string."),
        ({"answers": "AB"}, "answers must be a list."),
        ({"answers": ["A", 3]}, "Each answer must be a string or an object with string text."),
        ({"answers": ["A", {"text": 3}]}, "Each answer must be a string or an object with string text."),
        ({"answers": ["A", {"text": "B", "id": 3}]}, "Answer IDs must be strings."),
        ({"answers": ["A", {"text": "B", "id": []}]}, "Answer IDs must be strings."),
    ],
)
async def test_poll_draft_rejects_malformed_tool_arguments(
    room: _Room,
    action: Literal["create", "edit"],
    fields: dict[str, object],
    message: str,
) -> None:
    """Invalid runtime arguments must produce a structured error instead of escaping the tool."""
    result = await room.run(action, **{"question": "Q?", "answers": ["A", "B"], **fields})
    assert result["status"] == "error"
    assert result["message"] == message
    assert not room.sent


@pytest.mark.parametrize("visibility", ["joined", "invited"])
async def test_create_checks_explicit_target_root_and_fallback_history(
    room: _Room,
    draft: PollStart,
    visibility: str,
) -> None:
    """A visible reply cannot authorize its hidden root or leak a hidden fallback event ID."""
    _restrict_history(room, visibility)
    room.thread_events = {
        "$old-root": wire_event("$old-root", build_poll_start_content(draft), ts=7),
        "$visible-reply": wire_event(
            "$visible-reply",
            {"msgtype": "m.text", "body": "reply", "m.relates_to": {"rel_type": "m.thread", "event_id": "$old-root"}},
            event_type="m.room.message",
            ts=19,
        ),
        "$hidden-reply": wire_event(
            "$hidden-reply",
            {"msgtype": "m.text", "body": "old reply"},
            event_type="m.room.message",
            ts=8,
        ),
        "$new-edit": wire_event(
            "$new-edit",
            {
                "msgtype": "m.text",
                "body": "edited",
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$hidden-reply"},
            },
            event_type="m.room.message",
            ts=20,
        ),
    }
    reader = room.context.conversation_reader
    latest = AsyncMock(return_value="$new-edit")
    reader.latest_thread_event_id = latest
    denied = await room.run("create", thread_id="$visible-reply", question="Q?", answers=["A", "B"])
    assert denied["status"] == "error"
    assert "readable room history" in denied["message"]
    assert not room.sent
    latest.assert_not_awaited()

    room.thread_events["$old-root"]["origin_server_ts"] = 10
    created = await room.run("create", thread_id="$visible-reply", question="Q?", answers=["A", "B"])
    assert created["status"] == "ok"
    assert created["thread_id"] == "$old-root"
    [(_, content)] = room.sent
    assert content["m.relates_to"]["m.in_reply_to"] == {"event_id": "$old-root"}


async def test_get_paginates_and_decrypts_before_tally(room: _Room, draft: PollStart) -> None:
    """Decrypt the root and references, keep the latest ballot, and hide undisclosed counts."""
    hidden = replace(draft, kind=PollKind.UNDISCLOSED)
    room.root = room.encrypt(wire_event(_POLL, build_poll_start_content(hidden), sender=room.bot), with_key=True)
    vote = _vote("$vote", ["a"], ts=15)
    room.pages = [
        [room.encrypt(vote, with_key=True)],
        [_vote("$old", ["b"], ts=14)],
    ]
    result = await room.run("get")
    assert result["has_responses"]
    assert "total_voters" not in result
    assert result["complete"]
    assert result["results_hidden"]
    assert "counts" not in result
    assert "winner_ids" not in result
    assert room.reads == ["root", "state", "relations:0", "relations:1"]
    room.pages[1].append(
        wire_event("$end", build_poll_end_content(_POLL), event_type=UNSTABLE_POLL_END_TYPE, sender=room.bot, ts=16),
    )
    result = await room.run("get")
    assert result["ended"]
    assert result["end_event_id"] == "$end"
    assert result["winner_ids"] == ["a"]
    assert result["total_voters"] == 1
    assert result["counts"] == {"a": 1, "b": 0, "c": 0}
    assert "m.room.power_levels" not in room.reads  # Root sender's end needs no current powers.


async def test_edit_keeps_exact_stable_namespace_and_ids(room: _Room, stable_content: dict[str, Any]) -> None:
    """Use the root's event type, not the default unstable start, when replacing a poll."""
    room.use_stable_root(stable_content)
    result = await room.run(
        "edit",
        question="Dinner?",
        answers=[{"id": "a", "text": "Pie"}, "Tacos"],
        kind="undisclosed",
    )
    assert result["status"] == "ok"
    [(event_type, edit)] = room.sent
    assert event_type == STABLE_POLL_START_TYPE
    assert edit["m.relates_to"] == {"rel_type": "m.replace", "event_id": _POLL}
    new = edit["m.new_content"]["m.poll"]
    assert new["kind"] == "m.undisclosed"
    assert new["question"] == {"m.text": [{"body": "Dinner?"}]}
    assert new["answers"] == [
        {"m.id": "a", "m.text": [{"body": "Pie"}]},
        {"m.id": "b", "m.text": [{"body": "Tacos"}]},
    ]
    assert room.reads.count("m.room.power_levels") == 1


async def test_get_and_close_standard_name_poll(room: _Room, stable_content: dict[str, Any]) -> None:
    """Tally a literal MSC3381 ballot and emit the matching end format."""
    room.use_stable_root(stable_content)
    relation = {"rel_type": "m.reference", "event_id": _POLL}
    room.pages = [
        [
            wire_event(
                "$vote",
                {"m.relates_to": relation, "m.selections": ["b"]},
                event_type=STABLE_POLL_RESPONSE_TYPE,
                ts=14,
            ),
        ],
    ]
    result = await room.run("get")
    assert result["counts"] == {"a": 0, "b": 1, "c": 0}
    assert result["total_voters"] == 1
    assert (await room.run("close"))["status"] == "ok"
    [(event_type, content)] = room.sent
    assert event_type == STABLE_POLL_END_TYPE
    assert content["m.relates_to"] == relation
    assert content["body"] == "Poll closed. Top answer: Tacos (1 vote)."
    assert content["m.text"] == [{"body": content["body"]}]
    assert UNSTABLE_POLL_END_TYPE not in content
    assert STABLE_POLL_END_TYPE not in content


async def test_edit_preserves_the_effective_poll_settings_unless_explicitly_changed(
    room: _Room,
    draft: PollStart,
) -> None:
    """Omitting settings preserves the latest definition, not the root's disclosed single-select defaults."""
    updated = replace(draft, kind=PollKind.UNDISCLOSED, max_selections=2)
    room.pages = [[wire_event("$edit", build_poll_edit_content(_POLL, updated), sender=room.bot, ts=12)]]
    fields = {"question": "Dinner?", "answers": ["Pizza", "Tacos"]}
    assert (await room.run("edit", **fields))["status"] == "ok"
    assert (await room.run("edit", **fields, kind="disclosed", max_selections=1))["status"] == "ok"
    first, second = [content["m.new_content"][event_type] for event_type, content in room.sent]
    assert (first["kind"], first["max_selections"]) == ("org.matrix.msc3381.poll.undisclosed", 2)
    assert (second["kind"], second["max_selections"]) == ("org.matrix.msc3381.poll.disclosed", 1)


@pytest.mark.parametrize("unreadable", [False, True], ids=["retraction", "undecryptable-edit"])
async def test_edit_fails_with_existing_activity(room: _Room, unreadable: bool) -> None:
    """Even a retraction or an undecryptable same-sender replacement seals the definition."""
    if unreadable:
        edit = wire_event(
            "$hidden-edit",
            {"m.relates_to": {"rel_type": "m.replace", "event_id": _POLL}},
            sender=room.bot,
            ts=15,
        )
        room.pages = [[room.encrypt(edit, with_key=False)]]
    else:
        room.pages = [[_vote("$retracted", [])]]
    result = await room.run("get")
    assert result["unreadable_count"] == int(unreadable)
    if unreadable:
        assert "has_responses" not in result
    else:
        assert result["has_responses"]
    result = await room.run("edit", question="Dinner?", answers=["Pizza", "Tacos"])
    assert result["status"] == "error"
    assert not room.sent


async def test_relation_ceiling_refuses_writes(room: _Room, monkeypatch: pytest.MonkeyPatch) -> None:
    """A still-continuing paginated read never authorizes an edit or end."""
    monkeypatch.setattr(poll_snapshot, "_MAX_RELATION_EVENTS", 1)
    room.pages = [[wire_event("$one", {}, event_type="m.reaction")], [wire_event("$two", {}, event_type="m.reaction")]]
    result = await room.run("get")
    assert result["status"] == "ok"
    assert not result["complete"]
    assert "relations:1" in room.reads
    assert (await room.run("edit", question="Dinner?", answers=["Pizza", "Tacos"]))["status"] == "error"
    assert (await room.run("close"))["status"] == "error"
    assert not room.sent


async def test_unreadable_retraction_withholds_stale_tally_but_does_not_block_close(room: _Room) -> None:
    """An unreadable newer reference from an ordinary voter can change the tally but cannot end the poll."""
    vote, retraction = _vote("$vote", ["a"], ts=14), _vote("$retraction", [], ts=15)
    room.pages = [[vote, room.encrypt(retraction, with_key=False)]]
    result = await room.run("get")
    assert result["status"] == "ok"
    assert not result["complete"]
    assert result["unreadable_count"] == 1
    assert {"counts", "winner_ids", "total_voters", "has_responses"}.isdisjoint(result)
    assert (await room.run("close"))["status"] == "ok"
    [(_, content)] = room.sent
    assert content["body"] == content["m.text"] == "Poll closed."


async def test_single_event_size_and_encryption_guards(room: _Room) -> None:
    """A native poll cannot spill into sidecars or leak through a stale plaintext room cache."""
    oversized = await room.run("create", thread_id="room", question="x" * 65000, answers=["A", "B"])
    assert oversized["status"] == "error"
    assert "size" in oversized["message"]
    room.encrypted = True  # State says encrypted, but the sync cache still says plaintext.
    sealed = await room.run("create", thread_id="room", question="Q?", answers=["A", "B"])
    assert sealed["status"] == "error"
    assert "encryption" in sealed["message"]
    assert not room.sent
