"""Activity filtering, pagination, and search."""

from __future__ import annotations

import pytest

from mindroom.agent_activity.models import ActivityRecord, now_ms
from mindroom.agent_activity.recorder import ActivityContext, AgentActivityRecorder, record_activity
from mindroom.tool_system.events import tool_args_chat_preview
from tests.agent_activity.helpers import ALICE, NONMEMBER, OTHER, ROOM, AuditAPI, action


def test_list_filters_search_visible_columns_and_treats_wildcards_as_literals(audit: AuditAPI) -> None:
    """Filters compose across rooms; results and errors cannot be searched through the list."""
    clock = now_ms() - 10_000
    first = action(
        "with-wildcards",
        timestamp=clock,
        redacted_args_preview=r"path=C:\notes_100%",
        summary="Exported notes",
    )
    second = action(
        "write",
        room_id=OTHER,
        agent_name="planner",
        timestamp=clock + 500,
        category="external_write",
        status="failed",
        redacted_error_preview="detail-error-only",
        redacted_result_preview="detail-result-only",
        summary="Exported report",
    )
    third = action("without-wildcards", timestamp=clock + 1000, redacted_args_preview="path=C:notesA100X")
    audit.store.write([first, second, third])

    def ids(**params: str | int) -> list[str]:
        response = audit.get(**params)
        assert response.status_code == 200
        assert all(
            "redacted_result_preview" not in item and "metadata" not in item for item in response.json()["items"]
        )
        return [item["action_id"] for item in response.json()["items"]]

    first_id, second_id, third_id = (row.detail.action_id for row in (first, second, third))
    assert ids() == [third_id, second_id, first_id]
    assert ids(room_id=ROOM) == [third_id, first_id]
    assert ids(agent_name="planner") == [second_id]
    assert ids(category="external_write", status="failed", q="EXPORTED") == [second_id]
    assert ids(since=ActivityRecord.timestamp_at(clock + 1).isoformat(), until=second.detail.timestamp.isoformat()) == [
        second_id,
    ]
    assert ids(q="read_notes") == [third_id, second_id, first_id]
    assert ids(q="detail-result-only") == ids(q="detail-error-only") == []
    for q in ("%", "_100%", "\\", r"C:\notes_100%"):
        assert ids(q=q) == [first_id]
    assert ids(limit=0) == [third_id]
    assert audit.get(q="x" * 129).status_code == 422
    assert (
        audit.get(since=third.detail.timestamp.isoformat(), until=first.detail.timestamp.isoformat()).status_code == 422
    )


def test_cursor_orders_timestamp_ties_and_has_more_counts_only_authorized_rows(audit: AuditAPI) -> None:
    """Scan past a SQL chunk of unauthorized rows; those rows cannot create a continuation."""
    stamp = now_ms() - 2000
    visible = [action(f"visible{i}", timestamp=stamp) for i in range(3)]
    hidden = [action(f"hidden{i}", timestamp=stamp + 1000, room_id=NONMEMBER) for i in range(135)]
    hidden += [action("last-hidden", timestamp=stamp - 1, room_id=NONMEMBER)]
    audit.store.write([*visible, *hidden])
    expected = sorted((record.detail.action_id for record in visible), reverse=True)
    assert audit.get(limit=999).json()["has_more"] is False
    first = audit.get(limit=1).json()
    cursor = first["next_cursor"]
    assert first["has_more"] is True
    assert [item["action_id"] for item in first["items"]] == expected[:1]
    rest = audit.get(limit=2, cursor=cursor).json()
    assert rest["has_more"] is False
    assert rest["next_cursor"] is None
    assert [item["action_id"] for item in rest["items"]] == expected[1:]
    for params in (
        {"cursor": "%!"},
        {"cursor": "YWJj"},
        {"cursor": cursor, "room_id": ROOM},
        {"cursor": cursor, "q": "read"},
    ):
        assert audit.get(**params).status_code == 400


@pytest.mark.asyncio
async def test_search_cannot_detect_a_credential_in_a_recorded_tool_call(audit: AuditAPI) -> None:
    """Exercise the same input-to-preview boundary as tool execution, then search through the public API."""
    recorder = AgentActivityRecorder(audit.paths.storage_root)
    await recorder.start()
    try:
        record_activity(
            audit.config,
            audit.paths,
            ActivityContext("helper", ALICE, ROOM),
            "tool",
            ("privacy",),
            "completed",
            "Tool call completed",
            arguments={"api_key": "fixture-credential", "file": "agenda.txt"},
            render_arguments=tool_args_chat_preview,
        )
    finally:
        await recorder.stop()
    assert len(audit.get(q="agenda.txt").json()["items"]) == 1
    assert audit.get(q="fixture-credential").json() == {"items": [], "next_cursor": None, "has_more": False}
