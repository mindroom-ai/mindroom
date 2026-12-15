"""Linked threads use the registered tool and actual Matrix send operations."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, patch

import nio
import pytest
from nio.crypto.attachments import decrypt_attachment
from nio.responses import RoomEventRelationsResponse

from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.matrix.thread_links import ORIGIN_KEY
from mindroom.matrix_content_keys import SUPPRESS_PUSH_KEY
from mindroom.message_target import MessageTarget
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.matrix_state_helpers import room_state_from_room
from tests.support.thread_links import server as server  # noqa: PLC0414
from tests.test_matrix_agent_discovery import context as context  # noqa: PLC0414

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from nio.events import BadEventType

    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from tests.support.thread_links import ThreadLinksMatrix

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]


async def test_catalog_offers_action_scoped_thread_links(context: ToolRuntimeContext) -> None:
    """The tool runs under normal room-scoped approval, not a standalone action."""
    registry = builtin_tool_registry()
    assert "thread_links" in registry
    entry = registry.entries["thread_links"]
    assert entry.requires_room_context
    assert "thread_links" in (entry.action_scoped_grants or ())
    assert (toolkit := get_tool_by_name("thread_links", context.runtime_paths, worker_target=None, tools=registry))
    assert set(toolkit.functions) == {"thread_links"}


async def test_manual_pairing_writes_two_local_halves_and_no_duplicate(server: ThreadLinksMatrix) -> None:
    """Each side can read and remove the link; partial linking remains invisible."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    target = {"room_id": notes, "thread_id": "$notes"}
    server.fail_room = notes
    assert (await server.tool("link", **target))["status"] == "error"
    assert (await server.tool())["links"] == []
    server.fail_room = None
    assert (await server.tool("link", **target))["changed"]
    assert (await server.tool("link", **target))["changed"] is False
    first, second = [record[2] for record in server.attempts[-2:]]
    assert first["id"] == second["id"]
    assert len(bytes.fromhex(first["id"])) == 32
    assert first[SUPPRESS_PUSH_KEY]
    assert second[SUPPRESS_PUSH_KEY]
    assert first["m.relates_to"] == {"rel_type": "m.reference", "event_id": "$planning"}
    assert second["m.relates_to"] == {"rel_type": "m.reference", "event_id": "$notes"}
    assert "$notes" not in json.dumps(first)
    assert "$planning" not in json.dumps(second)
    listing = await server.tool()
    assert listing["coverage"] == "partial"
    assert listing["links"] == [
        {
            "room_id": notes,
            "thread_id": "$notes",
            "evidence": [
                {
                    "kind": "manual",
                    "direction": "both",
                    "here_event_id": "$planning",
                    "there_event_id": "$notes",
                },
            ],
        },
    ]
    # A separate device/author may have linked the same endpoints with a second random ID.
    for event in server.fixture["manualHalves"]:
        await server.ingest(event)
    server.context = replace(
        server.context,
        target=MessageTarget.resolve(room_id=notes, thread_id="$notes", reply_to_event_id=None),
    )
    server.fail_room = work
    assert (await server.tool("unlink", room_id=work, thread_id="$planning"))["changed"]
    assert (await server.tool())["links"] == []


async def test_plain_reply_to_unindexed_root_supports_links_and_permalinks(server: ThreadLinksMatrix) -> None:
    """A readable native child proves the root even before the bot has indexed the thread."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes", echo=False)
    await server.message(
        notes,
        "$native",
        echo=False,
        **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$notes"}},
    )
    await server.message(notes, "$plain", echo=False, **{"m.relates_to": {"m.in_reply_to": {"event_id": "$notes"}}})
    await server.message(
        work,
        "$reference",
        f"https://matrix.to/#/{notes}/$plain",
        **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}},
    )
    target = {"room_id": notes, "thread_id": "$plain"}
    linked = await server.tool("link", **target)
    assert linked["status"] == "ok", linked
    assert linked["changed"]
    [pair] = (await server.tool("list", **target))["links"]
    assert pair == {
        "room_id": notes,
        "thread_id": "$notes",
        "evidence": [
            {"kind": "manual", "direction": "both", "here_event_id": "$planning", "there_event_id": "$notes"},
            {"kind": "reference", "direction": "out", "here_event_id": "$reference", "there_event_id": "$plain"},
        ],
    }
    assert (await server.tool("unlink", **target))["changed"]
    [remaining] = (await server.tool())["links"]
    assert remaining == {**pair, "evidence": pair["evidence"][1:]}
    history = await server.context.conversation_reader.read(room_id=notes, thread_id="$notes", limit=8)
    assert not history.messages


@pytest.mark.parametrize("complete_envelope", [True, False])
async def test_malformed_relation_event_does_not_hide_a_valid_manual_pair(
    server: ThreadLinksMatrix,
    complete_envelope: bool,
) -> None:
    """A nio decoder sentinel must not abort the rest of the relation page."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    first, other = server.fixture["manualHalves"]
    for event in (first, other):
        await server.ingest(event)
    malformed = {
        **first,
        "event_id": "$malformed",
        "origin_server_ts": -1,
        "content": {**first["content"], "op": "unlink"},
    }

    async def relations(room_id: str, event_id: str, **kwargs: object) -> AsyncIterator[nio.Event | BadEventType]:
        if room_id == work:
            if complete_envelope:
                page = RoomEventRelationsResponse.from_dict({"chunk": [malformed]}, room_id, event_id)
                assert isinstance(page, RoomEventRelationsResponse)
                (bad_event,) = page.events
                assert isinstance(bad_event, nio.BadEvent)
            else:
                # A normal nio parse can also supply the minimal sentinel to this boundary.
                bad_event = nio.Event.parse_event({"type": "io.mindroom.thread.link"})
                assert isinstance(bad_event, nio.UnknownBadEvent)
            yield bad_event
        async for event in server.relations(room_id, event_id, **kwargs):
            yield event

    with patch.object(server.context.client, "room_get_event_relations", side_effect=relations):
        result = await server.tool("link", room_id=notes, thread_id="$notes")
    assert result["status"] == "ok", result
    assert result["changed"] is False
    assert not server.attempts


async def test_fixture_evidence_edits_redaction_and_original_metadata(server: ThreadLinksMatrix) -> None:
    """One counterpart can have several reasons, which are independently retractable."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    await server.ingest(server.fixture["sameRoomOrigin"])
    await server.ingest(server.fixture["crossRoomOrigin"])
    await server.ingest(server.fixture["crossRoomMarker"])
    await server.ingest(server.fixture["unlink"])  # Before the matching two link halves.
    for event in server.fixture["manualHalves"]:
        await server.ingest(event)
    await server.message(
        work,
        "$mention",
        "[There](https://matrix.to/#/!notes:example.org/$crossSent)",
        **{
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"},
        },
    )
    await server.message(work, "$fork", **{"io.mindroom.fork": {"thread_id": "$planning", "event_id": "$suggestion"}})
    links = {row["thread_id"]: row["evidence"] for row in (await server.tool())["links"]}
    assert [(r["kind"], r["here_event_id"], r["there_event_id"]) for r in links["$notes"]] == [
        ("sent", "$suggestion", "$crossSent"),
        ("reference", "$mention", "$crossSent"),
    ]
    assert links["$started"][0]["kind"] == "started"
    assert links["$fork"][0]["kind"] == "fork"
    await server.message(
        work,
        "$edit",
        "* revised",
        **{
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$mention"},
            "m.new_content": {
                "msgtype": "m.text",
                "body": "> <@casey:example.org> https://matrix.to/#/!notes:example.org/$notes\n\nNo reference now",
            },
        },
    )
    started = {
        **server.fixture["sameRoomOrigin"],
        "event_id": "$edit-started",
        "content": {
            "msgtype": "m.text",
            "body": "* New wording",
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$started"},
            "m.new_content": {"msgtype": "m.text", "body": "New wording"},
        },
    }
    await server.ingest(started)
    links = {row["thread_id"]: row["evidence"] for row in (await server.tool())["links"]}
    assert [r["kind"] for r in links["$notes"]] == ["sent"]
    assert links["$started"][0]["kind"] == "started"
    await server.ingest(
        {
            "type": "m.room.redaction",
            "room_id": work,
            "event_id": "$redact",
            "sender": "@casey:example.org",
            "redacts": "$suggestion",
            "content": {"redacts": "$suggestion"},
        },
    )
    assert (await server.tool())["links"] == []


async def test_distinct_same_millisecond_origin_markers_are_ambiguous(server: ThreadLinksMatrix) -> None:
    """Relations and history can replay one marker, but two Matrix events are ambiguous."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    await server.ingest(server.fixture["crossRoomOrigin"])
    marker = {**server.fixture["crossRoomMarker"], "origin_server_ts": 120}
    await server.ingest(marker)
    assert (await server.tool())["links"]
    await server.ingest({**marker, "event_id": "$duplicate"})
    assert (await server.tool())["links"] == []


@pytest.mark.parametrize("indexed", ["original", "edit", "wrong-sender", "encrypted-bundle"])
async def test_bundled_replacement_hides_stale_references_before_sync(server: ThreadLinksMatrix, indexed: str) -> None:
    """A fresh bundle can invalidate projected URLs without reading history or changing other evidence."""
    work = server.context.room_id
    await server.message(work, "$planning")
    body = f"https://matrix.to/#/{work}/$planning"
    origin = {"v": 1, "thread_id": "$planning", "event_id": "$planning"}
    await server.message(work, "$mentions", body, **{ORIGIN_KEY: origin})
    original = server.events[work, "$mentions"]
    edit = {
        **original,
        "event_id": "$old-edit",
        "origin_server_ts": original["origin_server_ts"] + 1,
        "content": {
            "msgtype": "m.text",
            "body": f"* {body}",
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$mentions"},
            "m.new_content": {"msgtype": "m.text", "body": body},
        },
    }
    if indexed == "edit":
        await server.ingest(edit)
        original["unsigned"] = {"m.relations": {"m.replace": edit}}
    assert [entry["kind"] for entry in (await server.tool())["links"][0]["evidence"]] == ["started", "reference"]
    replacement = {
        **edit,
        "event_id": "$newer-edit",
        "sender": "@different:example.org" if indexed == "wrong-sender" else original["sender"],
        "origin_server_ts": edit["origin_server_ts"] + 1,
        "content": {**edit["content"], "body": "* No link", "m.new_content": {"msgtype": "m.text", "body": "No link"}},
    }
    if indexed == "encrypted-bundle":
        replacement["type"] = "m.room.encrypted"
        replacement["content"] = {"m.relates_to": {"rel_type": "m.replace", "event_id": "$mentions"}}
    await server.ingest(replacement, echo=False)
    original["unsigned"] = {"m.relations": {"m.replace": replacement}}
    listed = (await server.tool())["links"][0]["evidence"]
    assert [entry["kind"] for entry in listed] == (
        ["started", "reference"] if indexed == "wrong-sender" else ["started"]
    )


async def test_older_large_origin_stays_discoverable_after_hydration(server: ThreadLinksMatrix) -> None:
    """Discovery still point-reads a hydrated reply that fell out of the room's recent raw page."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    body = "x" * 80_000
    with tool_runtime_context(server.context):
        receipt = json.loads(
            await MatrixMessageTools().matrix_message(
                action="send",
                room_id=notes,
                thread_id="$notes",
                message=body,
                idempotency_key="large-origin",
            ),
        )
    assert receipt["status"] == "ok", receipt
    wire = server.events[notes, receipt["event_id"]]["content"]
    assert ORIGIN_KEY in wire
    upload = cast("AsyncMock", server.context.client.upload)
    sidecar = upload.call_args.kwargs["data_provider"](None, None).read()
    file = wire["file"]
    decoded = decrypt_attachment(sidecar, file["key"]["k"], file["hashes"]["sha256"], file["iv"])
    assert ORIGIN_KEY not in json.loads(decoded)
    for i in range(41):
        await server.message(notes, f"$noise-{i}")
    before = (await server.tool(room_id=notes, thread_id="$notes"))["links"]
    assert before[0]["evidence"][0]["there_event_id"] == receipt["event_id"]
    reader = server.context.conversation_reader
    page = await reader.read(room_id=notes, thread_id="$notes", limit=10)
    assert len(page.refresh_pending) == 1
    with patch("mindroom.matrix.message_content.download_mxc_bytes", AsyncMock(return_value=sidecar)):
        await reader.hydrator.resolve_refreshes(page.refresh_pending)
    page = await reader.read(room_id=notes, thread_id="$notes", limit=10)
    assert next(row for row in page.messages if row.logical_event_id == receipt["event_id"]).content["body"] == body
    assert (await server.tool(room_id=notes, thread_id="$notes"))["links"] == before


async def test_unlink_outside_counterpart_discovery_page_is_respected(server: ThreadLinksMatrix) -> None:
    """A bounded history page cannot resurrect a link absent from the current relations snapshot."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    for event in server.fixture["manualHalves"]:
        await server.ingest(event)
    assert (await server.tool())["links"]
    event = server.fixture["unlink"]
    await server.ingest(event)
    server.hidden_history_events.add(event["event_id"])
    assert (await server.tool())["links"] == []


@pytest.mark.parametrize("damage", ["sender", "redacted", "extra-endpoint", "state-event"])
async def test_manual_links_require_exactly_two_live_same_sender_halves(server: ThreadLinksMatrix, damage: str) -> None:
    """A third observed root, unmatched sender, redaction or state event cannot form a link."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    first, other = server.fixture["manualHalves"]
    await server.ingest(first)
    if damage == "sender":
        other["sender"] = "@robin:example.org"
    if damage == "state-event":
        other["state_key"] = ""
    await server.ingest(other)
    if damage == "extra-endpoint":
        await server.message(notes, "$third")
        await server.ingest(
            {
                **other,
                "event_id": "$thirdHalf",
                "content": {
                    **other["content"],
                    "m.relates_to": {"rel_type": "m.reference", "event_id": "$third"},
                },
            },
        )
    if damage == "redacted":
        await server.ingest(
            {
                "type": "m.room.redaction",
                "room_id": notes,
                "event_id": "$redact",
                "sender": other["sender"],
                "redacts": other["event_id"],
                "content": {"redacts": other["event_id"]},
            },
        )
    assert (await server.tool())["links"] == []


@pytest.mark.parametrize(
    "origin",
    [
        {"v": 1, "thread_id": "$planning", "event_id": "$wrongThread"},
        {"v": 1, "thread_id": "$started", "event_id": "$started"},
        {"v": True, "thread_id": "$planning", "event_id": "$planning"},
        {"v": 1, "thread_id": "$planning", "event_id": "not-an-id"},
        {"v": 1, "thread_id": "$planning", "event_id": "$planning", "room_id": "!notes:example.org"},
    ],
)
async def test_invalid_origin_markers_are_not_evidence(server: ThreadLinksMatrix, origin: dict[str, object]) -> None:
    """An origin must name an actual anchor in a different thread and exactly match the v1 wire."""
    work = server.context.room_id
    await server.message(work, "$planning")
    await server.message(work, "$wrongThread")
    await server.message(work, "$started", **{"io.mindroom.origin": origin})
    assert (await server.tool())["links"] == []


@pytest.mark.parametrize(
    "href",
    [
        "https://chat.mindroom.chat/home/%21notes%3Aexample.org/%24legacy?threadId=%24notes",
        "https://chat.mindroom.chat/room/%21notes%3Aexample.org/%24legacy?threadId=%24notes",
        "https://matrix.to/#/!notes:example.org/$legacy?via=example.org",
    ],
    ids=["home-route", "room-route", "matrix-to"],
)
async def test_html_permalinks_resolve_replies_but_ignore_quotes(server: ThreadLinksMatrix, href: str) -> None:
    """Both supported host formats resolve to one exact jump, without detecting fallback quotations."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    await server.message(notes, "$quoted")
    await server.message(notes, "$reply", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$notes"}})
    await server.message(notes, "$legacy", **{"m.relates_to": {"m.in_reply_to": {"event_id": "$reply"}}})
    await server.message(
        work,
        "$ref",
        "> https://matrix.to/#/!notes:example.org/$quoted\n\nLook there",
        **{
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"},
            "format": "org.matrix.custom.html",
            "formatted_body": (
                '<mx-reply><blockquote><p><a href="https://matrix.to/#/!notes:example.org/$quoted">Quoted</a>'
                f'</blockquote></mx-reply><a href="{href}">Look there</a>'
            ),
        },
    )
    assert (await server.tool())["links"] == [
        {
            "room_id": notes,
            "thread_id": "$notes",
            "evidence": [
                {
                    "kind": "reference",
                    "direction": "out",
                    "here_event_id": "$ref",
                    "there_event_id": "$legacy",
                },
            ],
        },
    ]


@pytest.mark.parametrize(
    ("fallback", "kind", "edited", "quoted_visible"),
    [
        pytest.param("> <@reader:example.org> {url}\r\n> Another line\r\n\r\n", "thread", False, False, id="crlf"),
        pytest.param(">{url}\n\n", "reply", True, False, id="legacy-edited-reply"),
        pytest.param(">\n> {url}\n\n", "reply", False, False, id="empty-quoted-line"),
        pytest.param(">{url}\n\ncomment\n", "thread-fallback", False, True, id="legacy-thread-fallback-is-not-a-reply"),
        pytest.param("> <@reader:example.org> {url}\nNo blank separator\n", "thread", False, True, id="not-a-fallback"),
        pytest.param("> {url}\n\ncomment\n", "root", False, True, id="ordinary-root-quote"),
        pytest.param("> {url}\n\ncomment\n", "thread", True, True, id="ordinary-edited-thread-quote"),
    ],
)
async def test_plain_text_permalinks_exclude_only_the_reply_fallback(
    server: ThreadLinksMatrix,
    fallback: str,
    kind: str,
    edited: bool,
    quoted_visible: bool,
) -> None:
    """Only the visible part of a plain Matrix reply can supply a link."""
    work, notes = server.rooms
    await server.message(notes, "$quoted")
    await server.message(notes, "$visible")
    event_id = "$planning" if kind == "root" else "$ref"
    extra: dict[str, object] = {}
    if kind != "root":
        await server.message(work, "$planning")
        relation: dict[str, object] = {"rel_type": "m.thread", "event_id": "$planning"}
        if kind in {"reply", "thread-fallback"}:
            relation["m.in_reply_to"] = {"event_id": "$planning"}
            relation["is_falling_back"] = kind == "thread-fallback"
        extra["m.relates_to"] = relation
    body = fallback.format(url=f"https://matrix.to/#/{notes}/$quoted") + f"https://matrix.to/#/{notes}/$visible"
    await server.message(work, event_id, "First version" if edited else body, **extra)
    if edited:
        await server.message(
            work,
            "$replacement",
            f"* {body}",
            **{
                "m.relates_to": {"rel_type": "m.replace", "event_id": event_id},
                "m.new_content": {"msgtype": "m.text", "body": body},
            },
        )
    expected = {"$quoted", "$visible"} if quoted_visible else {"$visible"}
    assert {row["thread_id"] for row in (await server.tool())["links"]} == expected


@pytest.mark.parametrize("targeted", [False, True])
async def test_malformed_html_does_not_hide_references(server: ThreadLinksMatrix, targeted: bool) -> None:
    """Keep the malformed message's plain-text link and continue scanning to the older link."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    url = f"https://matrix.to/#/{notes}/$notes"
    relation = {"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}}
    await server.message(work, "$older", url, **relation)
    digits = "1" * 5000
    await server.message(
        work,
        "$newer",
        url,
        format="org.matrix.custom.html",
        formatted_body=f'<a href="&#{digits};">Malformed</a>',
        **relation,
    )

    result = await server.tool(room_id=notes, thread_id="$notes") if targeted else await server.tool()
    [link] = result["links"]
    assert {evidence["here_event_id"] for evidence in link["evidence"]} == {"$older", "$newer"}


async def test_visible_html_references_use_links_not_hidden_fallback(server: ThreadLinksMatrix) -> None:
    """Match Chat's visible destinations, including links with spoiled labels."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    await server.message(notes, "$hidden")
    hidden = f"https://matrix.to/#/{notes}/$hidden"
    folded_blocks = "".join(
        f'<{tag}><a href="{hidden}">Folded link</a></{tag}>'
        for tag in ("think", "debug", "system", "plan", "analysis", "research")
    )
    await server.message(
        work,
        "$citation",
        hidden,
        format="org.matrix.custom.html",
        formatted_body=(
            f'<span data-mx-spoiler><em><a href="{hidden}">{hidden}</a></em></span>'
            f'<a href="{hidden}"><em><span data-mx-spoiler>Secret</span></em></a>'
            f"<details><summary>Hidden</summary>{hidden}</details>"
            f"<code>{hidden}</code>"
            f"{folded_blocks}"
            f'<a href="matrix:roomid/{notes[1:]}/e/notes?via=example.org">{hidden}</a>'
        ),
        **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}},
    )
    assert [row["thread_id"] for row in (await server.tool())["links"]] == ["$notes"]


async def test_closed_details_only_exposes_first_direct_summary_references(server: ThreadLinksMatrix) -> None:
    """Only the first direct summary is visible, and its own spoiler rules still apply."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    for root in ("$closed", "$open", "$hidden"):
        await server.message(notes, root)
    hidden = f"https://matrix.to/#/{notes}/$hidden"
    await server.message(
        work,
        "$citation",
        "Details",
        format="org.matrix.custom.html",
        formatted_body=(
            f"<details><div></summary><summary>{hidden}</summary></div>"
            f'<summary><b><a href="https://matrix.to/#/{notes}/$closed">Visible</a></b>'
            f"<span data-mx-spoiler>{hidden}</span></summary>"
            f"<summary>{hidden}</summary><details><summary>{hidden}</summary></details><p>{hidden}</details>"
            f"<details><summary data-mx-spoiler>{hidden}</summary><summary>{hidden}</summary></details>"
            f"<details open><summary>Heading</summary><p>https://matrix.to/#/{notes}/$open</p></details>"
        ),
        **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}},
    )
    assert {row["thread_id"] for row in (await server.tool())["links"]} == {"$closed", "$open"}


async def test_matrix_uri_in_plain_text_is_reference(server: ThreadLinksMatrix) -> None:
    """A native Matrix citation uses the same point and audience checks as matrix.to."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    await server.message(notes, "$citation", f"See matrix:roomid/{work[1:]}/e/planning.")
    assert [row["thread_id"] for row in (await server.tool())["links"]] == ["$citation"]


async def test_a_focused_counterpart_reveals_historical_projected_evidence(server: ThreadLinksMatrix) -> None:
    """An old backlink appears after backfill, even if a busy room's recent page does not reach it."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    historical = {
        "room_id": notes,
        "event_id": "$old",
        "sender": "@casey:example.org",
        "origin_server_ts": 90,
        "type": "m.room.message",
        "content": {
            "msgtype": "m.text",
            "body": "See https://matrix.to/#/!work:example.org/$planning",
            "m.relates_to": {"rel_type": "m.thread", "event_id": "$notes"},
        },
    }
    for index in range(45):
        await server.message(notes, f"$noise-{index}")
    server.events[notes, "$old"] = historical
    counterpart = {"room_id": notes, "thread_id": "$notes"}
    assert (await server.tool(**counterpart))["links"] == []
    await server.ingest(historical, provenance=nio.TimelineEventProvenance.HISTORY)
    assert (await server.tool())["links"] == []
    focused = await server.tool(**counterpart)
    assert focused["coverage"] == "partial"
    assert focused["links"][0]["evidence"] == [
        {
            "kind": "reference",
            "direction": "in",
            "here_event_id": "$planning",
            "there_event_id": "$old",
        },
    ]


@pytest.mark.parametrize(
    "unrelated",
    ["requester-not-joined", "encrypted-room", "encrypted-id", "contact", "wider-output"],
)
async def test_unrelated_rooms_do_not_create_discovery_pages(server: ThreadLinksMatrix, unrelated: str) -> None:
    """Rooms ruled out by discovery must not count towards the page budget."""
    ctx = server.context
    await server.message(ctx.room_id, "$planning")
    room_ids = [f"!unrelated-{i}:example.org" for i in range(9)]
    for room_id in room_ids:
        room = server.add_room(room_id)
        if unrelated == "requester-not-joined":
            room.users.pop(ctx.requester_id)
        elif unrelated == "encrypted-room":
            room.encrypted = True
        elif unrelated == "encrypted-id":
            ctx.client.encrypted_rooms.add(room_id)
    if unrelated == "contact":
        records = [
            ContactRecord(
                id=f"contact-{i}",
                status="active",
                reason="Example",
                room_id=room_id,
                requester=ContactParty(kind="remote_agent", id="@remote:example.org", owner=None),
                target=ContactParty(kind="person", id=ctx.requester_id, owner=ctx.requester_id),
                requester_side=ContactSide(),
                target_side=ContactSide(),
                origin_room_id=None,
                origin_thread_id=None,
            )
            for i, room_id in enumerate(room_ids)
        ]
        update_contacts(ctx.runtime_paths, lambda book: book.contacts.extend(records))
    elif unrelated == "wider-output":
        server.rooms[ctx.room_id].add_member("@output-only:example.org", "Output only", None)

    result = await server.tool()
    assert result["status"] == "ok"
    assert result["links"] == []
    assert result["next_room_page"] is None
    state_reads = {call.args[0] for call in cast("AsyncMock", ctx.client.room_get_state).await_args_list}
    assert state_reads.isdisjoint(room_ids)


async def test_manual_discovery_pages_rooms_and_prioritizes_the_just_linked_pair(server: ThreadLinksMatrix) -> None:
    """A fresh link is visible now and can be found from a room page after losing the turn hint."""
    work = server.context.room_id
    await server.message(work, "$planning")
    for i in range(10):
        server.add_room(f"!a{i}:example.org")
    target = "!z:example.org"
    server.add_room(target)
    await server.message(target, "$far")
    assert (await server.tool("link", room_id=target, thread_id="$far"))["changed"]
    assert [row["thread_id"] for row in (await server.tool())["links"]] == ["$far"]
    server.context = replace(server.context, _recent_thread_link=[])
    first = await server.tool()
    assert first["links"] == []
    second = await server.tool(room_page=first["next_room_page"])
    assert [row["thread_id"] for row in second["links"]] == ["$far"]


async def test_target_and_turn_hint_bypass_partial_discovery(server: ThreadLinksMatrix) -> None:
    """Live access can prove a counterpart when its sync roster is incomplete."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    member = "@other:example.org"
    for room in server.rooms.values():
        room.add_member(member, "Other", None)
    state = room_state_from_room(server.rooms[notes])
    server.rooms[notes].users.pop(member)
    server.state_overrides[notes] = state
    target = {"room_id": notes, "thread_id": "$notes"}
    assert (await server.tool("link", **target))["changed"]
    assert (await server.tool())["links"]
    server.context = replace(server.context, _recent_thread_link=[])
    assert (await server.tool())["links"] == []
    assert (await server.tool(**target))["links"]


async def test_busy_relation_threads_can_link_list_and_unlink(server: ThreadLinksMatrix) -> None:
    """The relations request size is not a lifetime maximum for a thread."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(notes, "$notes")
    for half in server.fixture["manualHalves"]:
        for i in range(101):
            await server.ingest(
                {
                    **half,
                    "event_id": f"$extra-{i}",
                    "content": {**half["content"], "id": f"{i + (200 if half['room_id'] == notes else 0):064x}"},
                },
            )
    target = {"room_id": notes, "thread_id": "$notes"}
    assert (await server.tool("link", **target))["changed"]
    assert (await server.tool(**target))["links"][0]["evidence"][0]["kind"] == "manual"
    assert not (await server.tool("link", **target))["changed"]
    assert (await server.tool("unlink", **target))["changed"]
    assert (await server.tool(**target))["links"] == []


async def test_pending_edit_repair_does_not_hide_originals_or_unrelated_evidence(server: ThreadLinksMatrix) -> None:
    """Origin and fork metadata are immutable; skip references pending general (possibly encrypted) repair."""
    work, notes = server.rooms
    await server.message(work, "$planning")
    await server.message(work, "$suggestion", **{"m.relates_to": {"rel_type": "m.thread", "event_id": "$planning"}})
    await server.message(notes, "$notes")
    await server.message(work, "$unrelated-reference", f"https://matrix.to/#/{work}/$planning")
    origin = server.fixture["sameRoomOrigin"]
    await server.ingest(origin)
    await server.message(work, "$fork", **{"io.mindroom.fork": {"thread_id": "$planning", "event_id": "$suggestion"}})
    await server.message(work, "$edited-reference", f"https://matrix.to/#/{work}/$planning")
    for event_id in ("$started", "$fork", "$edited-reference"):
        await server.message(
            work,
            f"{event_id}-edit",
            "* Now with no link",
            **{
                "m.relates_to": {"rel_type": "m.replace", "event_id": event_id},
                "m.new_content": {"msgtype": "m.text", "body": "Now with no link"},
            },
        )
        await server.ingest(
            {
                "type": "m.room.redaction",
                "room_id": work,
                "event_id": f"{event_id}-redaction",
                "sender": "@casey:example.org",
                "redacts": f"{event_id}-edit",
                "content": {},
            },
        )
        server.hidden_history_events.add(event_id)
    with patch.object(
        server.context.conversation_reader.hydrator,
        "resolve_refreshes",
        new_callable=AsyncMock,
    ) as repair:
        result = await server.tool()
    repair.assert_not_awaited()
    links = {row["thread_id"]: row["evidence"][0]["kind"] for row in result["links"]}
    assert links == {
        "$started": "started",
        "$fork": "fork",
        "$unrelated-reference": "reference",
    }


async def test_list_paginates_results(server: ThreadLinksMatrix, monkeypatch: pytest.MonkeyPatch) -> None:
    """A result budget does not permanently hide another counterpart in the same batch."""
    monkeypatch.setattr("mindroom.custom_tools.thread_link_reads._LINK_LIMIT", 1)
    work = server.context.room_id
    await server.message(work, "$planning")
    origin = {"v": 1, "thread_id": "$planning", "event_id": "$planning"}
    for root in ("$first", "$second"):
        await server.message(work, root, **{"io.mindroom.origin": origin})
    first = await server.tool()
    assert [row["thread_id"] for row in first["links"]] == ["$first"]
    second = await server.tool(result_page=first["next_result_page"])
    assert [row["thread_id"] for row in second["links"]] == ["$second"]
    assert second["next_result_page"] is None
