"""Masking activity event references against the live Matrix journal."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import nio
import pytest

from mindroom.agent_activity.models import now_ms
from mindroom.api.app_state import app_state
from mindroom.event_journal.store import EventJournalStore
from mindroom.matrix.conversation_hydration import ConversationHydrator
from mindroom.matrix.history_visibility import RoomHistory
from mindroom.orchestrator import _MultiAgentOrchestrator
from tests.agent_activity.helpers import ALICE, API_PATH, OTHER, ROOM, AuditAPI, action
from tests.journal_helpers import record_room_history_recovery
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.support.config_reload import install_bots

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def _install_audit_bot(runtime: _MultiAgentOrchestrator, name: str, client: AsyncMock) -> MagicMock:
    user_id = f"@{name}:localhost"
    client.user_id = user_id
    client.rooms = {ROOM: nio.MatrixRoom(ROOM, user_id)}
    principal = runtime.event_journal_store().principal(f"{name}@{user_id}")
    hydrator = ConversationHydrator(store=principal, runtime=MagicMock(client=client), self_sender=user_id)
    bot = MagicMock(
        agent_name=name,
        matrix_id=SimpleNamespace(full_id=user_id),
        running=True,
        client=client,
        first_sync_complete=True,
        conversation_reader=SimpleNamespace(hydrator=hydrator),
        quiesce_matrix_ingestion=AsyncMock(),
        stop=AsyncMock(),
        deferred_stop_required=False,
        pending_response_owner_count=0,
    )
    bot.journal_principal.return_value = principal
    install_bots(runtime, {name: bot})
    return bot


@pytest.mark.asyncio
@pytest.mark.parametrize("repair_available", [True, False])
async def test_audit_masks_approval_preview_after_a_sync_gap(
    audit: AuditAPI,
    *,
    repair_available: bool,
) -> None:
    """A known redaction and an unrepaired gap both suppress approval content and its search matches."""
    runtime = _MultiAgentOrchestrator(runtime_paths=audit.paths, config=audit.config, api_enabled=False)
    await runtime._bind_event_journal()
    journal = runtime.event_journal_store()
    ref = (ROOM, "$card")
    row = action("approval", category="approval", event_id=ref[1], redacted_args_preview="fixture-preview")
    client = AsyncMock()
    redaction = nio.Event.parse_event(
        {
            "event_id": "$redaction",
            "sender": ALICE,
            "origin_server_ts": now_ms(),
            "type": "m.room.redaction",
            "redacts": ref[1],
            "content": {},
        },
    )
    assert isinstance(redaction, nio.Event)
    if repair_available:
        client.room_messages.return_value = nio.RoomMessagesResponse(ROOM, [redaction], "start", None)
    else:
        client.room_messages.side_effect = TimeoutError
    try:
        bot = _install_audit_bot(runtime, "helper", client)
        assert await record_room_history_recovery(bot.journal_principal(), ROOM) is not None
        assert await journal.redacted_event_ids([ref]) == set()
        await asyncio.to_thread(audit.store.write, [row])
        bind_test_embedded_runtime(
            audit.https_app,
            activity_store=audit.store,
            redacted_event_ids=runtime.embedded_runtime().redacted_event_ids,
        )
        async with audit.http() as http:
            [item] = (await http.get(API_PATH)).json()["items"]
            assert item["redacted_args_preview"] is None
            detail = (await http.get(f"{API_PATH}/{row.detail.action_id}")).json()
            assert detail["summary"] == "[redacted]"
            assert detail["redacted_args_preview"] is None
            assert (await http.get(API_PATH, params={"q": "fixture-preview"})).json()["items"] == []
        assert await journal.redacted_event_ids([ref]) == ({ref} if repair_available else set())
        assert client.room_messages.await_count == (1 if repair_available else 3)
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_other_principals_gap_masks_audit_until_repaired(audit: AuditAPI) -> None:
    """The healthy room poster cannot vouch for a joined observer's missing history."""
    runtime = _MultiAgentOrchestrator(runtime_paths=audit.paths, config=audit.config, api_enabled=False)
    await runtime._bind_event_journal()
    try:
        poster_client, observer_client = AsyncMock(), AsyncMock()
        poster = _install_audit_bot(runtime, "helper", poster_client)
        observer = _install_audit_bot(runtime, "planner", observer_client)
        assert runtime.room_poster(ROOM) is poster
        audit.history[ROOM] = RoomHistory("joined", 0, 0)
        row = action("approval", category="approval", event_id="$card", redacted_args_preview="fixture-preview")
        await asyncio.to_thread(audit.store.write, [row])
        bind_test_embedded_runtime(
            audit.https_app,
            activity_store=audit.store,
            redacted_event_ids=runtime.embedded_runtime().redacted_event_ids,
        )
        async with audit.http() as http:

            async def card_preview() -> str | None:
                response = await http.get(f"{API_PATH}/{row.detail.action_id}")
                assert response.status_code == 200
                return response.json()["redacted_args_preview"]

            assert await card_preview() == "fixture-preview"
            observer.first_sync_complete = False
            assert await card_preview() is None
            observer.first_sync_complete = True
            observer_client.room_messages.assert_not_awaited()

            principal = observer.journal_principal()
            assert await record_room_history_recovery(principal, ROOM) is not None
            observer_client.room_messages.side_effect = TimeoutError
            assert await card_preview() is None
            observer_client.room_messages.assert_awaited()

            observer.running = False
            observer_client.room_messages.reset_mock(side_effect=True)
            assert await card_preview() is None
            observer_client.room_messages.assert_not_awaited()

            observer.running = True
            observer_client.room_messages.return_value = nio.RoomMessagesResponse(ROOM, [], "start", None)
            assert await card_preview() == "fixture-preview"
            observer_client.room_messages.assert_awaited_once()
            assert await principal.room_history_recovery(ROOM) is None
            assert await card_preview() == "fixture-preview"
            observer_client.room_messages.assert_awaited_once()
        poster_client.room_messages.assert_not_awaited()
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_new_gap_in_another_room_is_masked_after_repair(audit: AuditAPI) -> None:
    """The post-repair snapshot checks even rooms that were covered before the repairs started."""
    runtime = _MultiAgentOrchestrator(runtime_paths=audit.paths, config=audit.config, api_enabled=False)
    await runtime._bind_event_journal()
    try:
        client = AsyncMock()
        bot = _install_audit_bot(runtime, "helper", client)
        client.rooms[OTHER] = nio.MatrixRoom(OTHER, client.user_id)
        principal = bot.journal_principal()
        assert await record_room_history_recovery(principal, OTHER) is not None
        assert await principal.room_history_recovery(ROOM) is None

        async def repair_other(room_id: str, **_kwargs: object) -> nio.RoomMessagesResponse:
            assert room_id == OTHER
            assert await record_room_history_recovery(principal, ROOM) is not None
            return nio.RoomMessagesResponse(OTHER, [], "start", None)

        client.room_messages.side_effect = repair_other
        rows = [action(room, room_id=room, event_id="$card") for room in (ROOM, OTHER)]
        await asyncio.to_thread(audit.store.write, rows)
        bind_test_embedded_runtime(
            audit.https_app,
            activity_store=audit.store,
            redacted_event_ids=runtime.embedded_runtime().redacted_event_ids,
        )
        async with audit.http() as http:
            response = await http.get(API_PATH)
            assert response.status_code == 200
            assert {item["room_id"]: item["summary"] for item in response.json()["items"]} == {
                ROOM: "[redacted]",
                OTHER: "Read notes",
            }
        client.room_messages.assert_awaited_once()
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_journal_redaction_masks_event_and_thread_without_a_search_oracle(
    audit: AuditAPI,
    tmp_path: Path,
) -> None:
    """Use the actual journal redaction table through its batch reader, never direct SQLite from the API."""
    now = now_ms()
    visible = action(
        "safe",
        timestamp=now - 1000,
        summary="public text",
        event_id="$public",
        redacted_result_preview="ok",
    )
    by_event = action(
        "redact-by-event",
        timestamp=now,
        event_id="$removed",
        summary="withheld sentence",
        redacted_args_preview="sensitive text",
        redacted_result_preview="result",
        redacted_error_preview="error",
    )
    by_thread = action("redact-by-thread", timestamp=now, thread_id="$thread", summary="withheld sentence")
    await asyncio.to_thread(audit.store.write, [visible, by_event, by_thread])
    journal = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite")
    calls: list[set[tuple[str, str]]] = []

    async def redactions(refs: Sequence[tuple[str, str]]) -> set[tuple[str, str]]:
        calls.append(set(refs))
        return await journal.redacted_event_ids(refs)

    try:
        for event in ("$removed", "$thread"):
            await journal.backend.write(
                lambda tx, event=event: tx.execute(
                    "INSERT INTO event_redactions (agent_name, room_id, event_id) VALUES (?, ?, ?)",
                    ("planner", ROOM, event),
                ),
            )
        await journal.backend.write(
            lambda tx: tx.execute(
                "INSERT INTO event_redactions (agent_name, room_id, event_id) VALUES (?, ?, ?)",
                ("helper", OTHER, "$public"),
            ),
        )
        state = app_state(audit.https_app)
        assert state.embedded is not None
        state.embedded = replace(state.embedded, redacted_event_ids=redactions)
        async with audit.http(base_url="https://mindroom.example.org") as client:
            page = (await client.get(API_PATH)).json()
            assert calls == [{(ROOM, "$removed"), (ROOM, "$thread"), (ROOM, "$public")}]
            assert [item["summary"] for item in page["items"]] == ["[redacted]", "[redacted]", "public text"]
            detail = (await client.get(f"{API_PATH}/{by_event.detail.action_id}")).json()
            assert detail["summary"] == "[redacted]"
            assert all(
                detail[field] is None
                for field in ("redacted_args_preview", "redacted_result_preview", "redacted_error_preview")
            )
            for q in ("withheld", "sensitive text"):
                assert (await client.get(API_PATH, params={"q": q})).json() == {
                    "items": [],
                    "has_more": False,
                    "next_cursor": None,
                }
            assert len((await client.get(API_PATH, params={"q": "helper"})).json()["items"]) == 3
            searched = (await client.get(API_PATH, params={"q": "text", "limit": 1})).json()
            assert [item["action_id"] for item in searched["items"]] == [visible.detail.action_id]
            assert searched["has_more"] is False
    finally:
        await journal.close()
