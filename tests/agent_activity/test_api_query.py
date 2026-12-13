"""Activity filtering, pagination, and search."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from mindroom.agent_activity import query, store
from mindroom.agent_activity.approvals import record_approval_activity
from mindroom.agent_activity.models import RETENTION_MS, ActivityRecord, now_ms
from mindroom.agent_activity.store import ActivityStore
from mindroom.event_journal.approval_signals import ShownCard
from mindroom.matrix.history_visibility import RoomHistory
from tests.agent_activity.helpers import ALICE, BOB, NONMEMBER, OTHER, ROOM, AuditAPI, action, recording
from tests.runtime_fakes import bind_test_embedded_runtime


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


@pytest.mark.parametrize("tool_name", ["write_room_file", "sharing_write"])
def test_historical_tool_outcome_survives_toolkit_removal(audit: AuditAPI, tool_name: str) -> None:
    """List and detail use the stored outcome, even when the tool is no longer registered."""
    record = action("old-write", tool_name=tool_name, category="external_write", status="failed")
    audit.store.write([record])

    [listed] = audit.get(category="external_write", status="failed").json()["items"]
    assert listed["action_id"] == record.detail.action_id
    detail = audit.get(f"/{record.detail.action_id}").json()
    assert (detail["tool_name"], detail["category"], detail["status"]) == (
        tool_name,
        "external_write",
        "failed",
    )


def test_search_rejects_nul(audit: AuditAPI) -> None:
    """SQLite LIKE and the masked-row name matcher must not disagree about search text."""
    response = audit.get(q="read\x00ignored")
    assert response.status_code == 422
    assert response.json() == {"detail": "Search query cannot contain NUL characters"}


@pytest.mark.parametrize("error_type", [sqlite3.OperationalError, OSError])
def test_read_errors_return_503(audit: AuditAPI, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]) -> None:
    """List and detail report an unavailable index without exposing the storage error."""
    monkeypatch.setattr(ActivityStore, "read", AsyncMock(side_effect=error_type("private storage diagnostic")))
    for suffix in ("", f"/{action('unreadable').detail.action_id}"):
        response = audit.get(suffix)
        assert response.status_code == 503
        assert response.json() == {"detail": "Agent activity is unavailable."}


def test_since_excludes_the_millisecond_containing_a_fractional_boundary(audit: AuditAPI) -> None:
    """The first matching row sits on the next millisecond, not just before since."""
    clock = now_ms() - 1000
    early, included = action("early", timestamp=clock), action("included", timestamp=clock + 1)
    audit.store.write([early, included])
    since = early.detail.timestamp + timedelta(microseconds=1)
    page = audit.get(since=since.isoformat(), until=included.detail.timestamp.isoformat()).json()
    assert [item["action_id"] for item in page["items"]] == [included.detail.action_id]
    until = included.detail.timestamp - timedelta(microseconds=1)
    assert audit.get(since=since.isoformat(), until=until.isoformat()).json()["items"] == []


def test_until_before_retention_floor_excludes_even_the_floor_row(
    audit: AuditAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An upper bound before retention must not be raised to include the oldest retained row."""
    clock = now_ms()
    monkeypatch.setattr(query, "now_ms", lambda: clock)
    monkeypatch.setattr(store, "now_ms", lambda: clock)
    oldest = action("floor", timestamp=clock - RETENTION_MS)
    audit.store.write([oldest])
    response = audit.get(until=oldest.detail.timestamp.isoformat())
    assert [item["action_id"] for item in response.json()["items"]] == [oldest.detail.action_id]
    until = oldest.detail.timestamp - timedelta(microseconds=1)
    response = audit.get(until=until.isoformat())
    assert response.status_code == 200
    assert response.json() == {"items": [], "next_cursor": None, "has_more": False}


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
async def test_status_filter_pages_current_and_legacy_expired_approvals(audit: AuditAPI) -> None:
    """The first-class expiry status includes upgraded rows, but not actual denials."""
    bind_test_embedded_runtime(
        audit.https_app,
        activity_store=audit.store,
        redacted_event_ids=AsyncMock(return_value=set()),
    )
    stamp = now_ms() - 1000
    legacy = action(
        "legacy-expired",
        timestamp=stamp - 1,
        source_kind="approval",
        category="approval",
        status="denied",
        summary="Tool approval decided",
        metadata={"raw_status": "expired"},
    )
    denied = action("denied", timestamp=stamp + 1, source_kind="approval", category="approval", status="denied")
    audit.store.write([legacy, denied])
    card = ShownCard(
        "expiry",
        "$card",
        ROOM,
        {
            "agent_name": "helper",
            "tool_name": "read_notes",
            "requested_at": ActivityRecord.timestamp_at(stamp).isoformat(),
        },
    )
    async with recording(audit.paths.storage_root):
        record_approval_activity(audit.config, audit.paths, card, decision_status=None, related_agents=())
    [running] = audit.get(category="approval", status="running").json()["items"]
    async with recording(audit.paths.storage_root):
        record_approval_activity(audit.config, audit.paths, card, decision_status="expired", related_agents=())

    response = audit.get(category="approval", status="expired", limit=1)
    assert response.status_code == 200, response.text
    first = response.json()
    [current] = first["items"]
    assert (current["action_id"], current["status"], current["summary"]) == (
        running["action_id"],
        "expired",
        "Tool approval expired",
    )
    assert first["has_more"] is True
    second = audit.get(category="approval", status="expired", limit=1, cursor=first["next_cursor"]).json()
    [upgraded] = second["items"]
    assert (upgraded["action_id"], upgraded["status"], upgraded["summary"]) == (
        legacy.detail.action_id,
        "expired",
        "Tool approval expired",
    )
    assert second["has_more"] is False
    assert second["next_cursor"] is None
    assert [item["action_id"] for item in audit.get(status="denied").json()["items"]] == [denied.detail.action_id]


@pytest.mark.asyncio
async def test_approval_arguments_are_not_returned_or_searchable(audit: AuditAPI) -> None:
    """Shared history visibility makes the row visible, not the Matrix card's argument text."""
    bind_test_embedded_runtime(
        audit.https_app,
        activity_store=audit.store,
        redacted_event_ids=AsyncMock(return_value=set()),
    )
    requested_at = now_ms() - 1000
    audit.history[ROOM] = RoomHistory("shared", now_ms(), 0)
    card = ShownCard(
        "privacy",
        "$card",
        ROOM,
        {
            "agent_name": "helper",
            "tool_name": "read_notes",
            "requester_id": ALICE,
            "requested_at": datetime.fromtimestamp(requested_at / 1000, UTC).isoformat(),
            "arguments": {"file": "agenda.txt", "api_key": "fixture-credential"},
        },
    )
    async with recording(audit.paths.storage_root):
        record_approval_activity(audit.config, audit.paths, card, decision_status=None, related_agents=())
    [item] = audit.get(user=BOB, q="read_notes").json()["items"]
    detail = audit.get(f"/{item['action_id']}", user=BOB).json()
    assert detail["event_id"] == "$card"
    assert item["redacted_args_preview"] is detail["redacted_args_preview"] is None
    for value in ("agenda.txt", "fixture-credential"):
        assert audit.get(user=BOB, q=value).json() == {"items": [], "next_cursor": None, "has_more": False}
