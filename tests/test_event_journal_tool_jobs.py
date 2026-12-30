"""Background tool jobs live in the event journal, written only by the runtime generation that owns them."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom.event_journal import tool_jobs as event_journal_tool_jobs
from mindroom.event_journal.approval_calls import JOB_ENDED_REASON, BackgroundApprovalDecision, CallKey, tool_job_run_id
from mindroom.event_journal.approval_cards import ApprovalCardReservation
from mindroom.event_journal.schema import TOOL_JOB_HOT, TOOL_JOB_METADATA_COLUMNS
from mindroom.event_journal.store import EventJournalStore, ToolJobStore
from mindroom.event_journal.tool_jobs import ToolJobExistsError, ToolJobSnapshotUpdate, _ToolJobOwnershipLostError
from mindroom.event_journal.write_queue import CLOSED_MESSAGE
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.tool_jobs.runtime import ToolJobRuntime
from tests.approval_card_helpers import pending_card, terminal_edit
from tests.journal_helpers import PlanRecorder, sqlite_plan_database
from tests.support.postgres import postgres_schema_target

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.event_journal.backend import Transaction


@pytest.mark.asyncio
async def test_snapshot_and_payload_round_trip(journal_store: EventJournalStore) -> None:
    """A later snapshot keeps the payload its outcome saved; deletion forgets both."""
    jobs = journal_store.tool_jobs("first")
    await jobs.take_ownership()
    await jobs.accept("job", '{"status": "running"}')
    assert await jobs.load_payload("job") is None
    await jobs.save("job", '{"status": "completed"}', '{"value": "full result"}', approval_end_reason=JOB_ENDED_REASON)
    await jobs.save("job", '{"status": "completed", "consumed": true}', approval_end_reason=JOB_ENDED_REASON)
    assert [(job.job_id, job.job_json) for job in await jobs.load_all()] == [
        ("job", '{"status": "completed", "consumed": true}'),
    ]
    assert await jobs.load_payload("job") == '{"value": "full result"}'
    assert [job.job_id for job in await journal_store.tool_jobs("reader").load_all()] == ["job"]
    await jobs.delete("job")
    assert await jobs.load_all() == ()
    assert await jobs.load_payload("job") is None


@pytest.mark.asyncio
async def test_an_accepted_id_is_never_accepted_again(journal_store: EventJournalStore) -> None:
    """Admission refuses an ID any runtime accepted, even after a later runtime took over."""
    first = journal_store.tool_jobs("first")
    await first.take_ownership()
    await first.accept("job", "{}")
    second = journal_store.tool_jobs("second")
    await second.take_ownership()
    with pytest.raises(ToolJobExistsError):
        await second.accept("job", "{}")


@pytest.mark.asyncio
async def test_a_newer_runtime_fences_the_older_one(journal_database: Callable[[], EventJournalStore]) -> None:
    """Once another process takes over, every write of the older runtime is refused and changes nothing."""
    older = journal_database().tool_jobs("older")
    await older.take_ownership()
    await older.accept("job", '{"status": "running"}')
    newer = journal_database().tool_jobs("newer")
    await newer.take_ownership()
    for write in (
        older.require_ownership(),
        older.accept("other", "{}"),
        older.save("job", '{"status": "completed"}', '{"value": "late"}', approval_end_reason=JOB_ENDED_REASON),
        older.delete("job"),
    ):
        with pytest.raises(_ToolJobOwnershipLostError):
            await write
    assert [(job.job_id, job.job_json) for job in await newer.load_all()] == [("job", '{"status": "running"}')]
    assert await newer.load_payload("job") is None
    await newer.save("job", '{"status": "interrupted"}', approval_end_reason=JOB_ENDED_REASON)
    assert [job.job_json for job in await newer.load_all()] == ['{"status": "interrupted"}']


@pytest.mark.asyncio
async def test_writes_need_ownership(journal_store: EventJournalStore) -> None:
    """A runtime that never took ownership cannot write."""
    with pytest.raises(_ToolJobOwnershipLostError, match=r"Another tool job runtime took over this journal\."):
        await journal_store.tool_jobs("unowned").accept("job", "{}")


@pytest.mark.asyncio
async def test_the_save_of_a_jobs_end_denies_its_pending_cards(journal_store: EventJournalStore) -> None:
    """An ended job leaves no answerable card, without an approval runtime to deny it, and its running saves leave one."""
    router = journal_store.principal("router@shared")
    call = CallKey.detached(tool_job_run_id("job"), "call")
    delivery_id = "script-approval:tool-job:job:call"
    assert await router.approvals.reserve_detached_card(
        call=call,
        owner_kind="job",
        tool_name="write_report",
        toolkit_name="reports",
        invoking_agent="code",
        room_id="!room:test",
        thread_id="$thread",
        expires_at_ns=time.time_ns() + 60_000_000_000,
        card=ApprovalCardReservation(
            delivery_id=delivery_id,
            tool_call_id="call",
            event_type="io.mindroom.tool_approval",
            approver_user_id="@human:test",
            approvable=True,
            payload={"approval_id": delivery_id, "tool_name": "write_report", "status": "pending"},
        ),
    )
    await router.acknowledge_matrix_delivery(
        delivery_id=delivery_id,
        stage=DeliveryStage.INITIAL,
        event_id="$card",
        delivered_projections=(),
    )
    jobs = journal_store.tool_jobs("owner")
    await jobs.take_ownership()
    await jobs.accept("job", '{"status": "running"}')

    await jobs.save("job", '{"status": "awaiting_approval"}', approval_end_reason=None)
    waiting = await pending_card(router.approvals, room_id="!room:test", card_event_id="$card")
    assert waiting is not None
    assert not waiting.decided
    await jobs.save("job", '{"status": "cancelled"}', approval_end_reason=JOB_ENDED_REASON)

    ended = await pending_card(router.approvals, room_id="!room:test", card_event_id="$card")
    assert ended is not None
    assert ended.decided
    assert await router.approvals.detached_decision(call) == BackgroundApprovalDecision("denied", JOB_ENDED_REASON)
    edit = await terminal_edit(router, delivery_id)
    assert (edit["status"], edit["resolution_reason"]) == ("denied", JOB_ENDED_REASON)


@pytest.mark.asyncio
async def test_save_many_updates_atomically_respects_ownership_and_denies_ended_cards(
    journal_database: Callable[[], EventJournalStore],
) -> None:
    """Batched saves fence stale writers cleanly, update all rows in one transaction, and deny ended jobs' cards."""
    store = journal_database()
    router = store.principal("router@shared")
    for suffix in ("a", "b"):
        delivery_id = f"script-approval:tool-job:job-{suffix}:call"
        assert await router.approvals.reserve_detached_card(
            call=CallKey.detached(tool_job_run_id(f"job-{suffix}"), "call"),
            owner_kind="job",
            tool_name="write_report",
            toolkit_name="reports",
            invoking_agent="code",
            room_id="!room:test",
            thread_id="$thread",
            expires_at_ns=time.time_ns() + 60_000_000_000,
            card=ApprovalCardReservation(
                delivery_id=delivery_id,
                tool_call_id="call",
                event_type="io.mindroom.tool_approval",
                approver_user_id="@human:test",
                approvable=True,
                payload={"approval_id": delivery_id, "tool_name": "write_report", "status": "pending"},
            ),
        )
        await router.acknowledge_matrix_delivery(
            delivery_id=delivery_id,
            stage=DeliveryStage.INITIAL,
            event_id=f"$card-{suffix}",
            delivered_projections=(),
        )

    older = store.tool_jobs("older")
    await older.take_ownership()
    await older.accept("job-a", '{"status": "running"}')
    await older.accept("job-b", '{"status": "running"}')
    newer = journal_database().tool_jobs("newer")
    await newer.take_ownership()

    updates = (
        ToolJobSnapshotUpdate("job-a", '{"status": "completed", "consumed": true}', '{"value": "a"}', JOB_ENDED_REASON),
        ToolJobSnapshotUpdate("job-b", '{"status": "awaiting_approval"}', None, None),
    )
    with pytest.raises(_ToolJobOwnershipLostError):
        await older.save_many(updates)
    assert [(job.job_id, job.job_json) for job in await newer.load_all()] == [
        ("job-a", '{"status": "running"}'),
        ("job-b", '{"status": "running"}'),
    ]
    assert await newer.load_payload("job-a") is None
    card_a_before = await pending_card(router.approvals, room_id="!room:test", card_event_id="$card-a")
    assert card_a_before is not None
    assert not card_a_before.decided

    await newer.save_many(())
    await newer.save_many(updates)
    assert [(job.job_id, job.job_json) for job in await newer.load_all()] == [
        ("job-a", '{"status": "completed", "consumed": true}'),
        ("job-b", '{"status": "awaiting_approval"}'),
    ]
    assert await newer.load_payload("job-a") == '{"value": "a"}'
    card_a = await pending_card(router.approvals, room_id="!room:test", card_event_id="$card-a")
    card_b = await pending_card(router.approvals, room_id="!room:test", card_event_id="$card-b")
    assert card_a is not None
    assert card_a.decided
    assert card_b is not None
    assert not card_b.decided
    edit = await terminal_edit(router, "script-approval:tool-job:job-a:call")
    assert (edit["status"], edit["resolution_reason"]) == ("denied", JOB_ENDED_REASON)

    await newer.save_many((ToolJobSnapshotUpdate("job-a", '{"status": "completed", "v": 2}', None, JOB_ENDED_REASON),))
    assert await newer.load_payload("job-a") == '{"value": "a"}'


def _legacy_row(job_id: str, **overrides: object) -> tuple[str, str]:
    payload: dict[str, object] = {
        "job_id": job_id,
        "status": "completed",
        "consumed": True,
        "returned_inline": False,
        "kind": "tool",
        "owner": {"agent_name": "code", "room_id": "!hot:test", "session_id": "session"},
        **overrides,
    }
    return job_id, json.dumps(payload)


@pytest.mark.asyncio
async def test_private_memory_store_owns_and_updates_its_jobs_atomically() -> None:
    """In-memory jobs honor ownership, preserve payloads and roll back a failed batch."""
    job_id, completed = _legacy_row("job")
    async with ToolJobStore.private_memory("owner") as store:
        with pytest.raises(_ToolJobOwnershipLostError):
            await store.accept(job_id, "{}")
        await store.take_ownership()
        await store.require_ownership()
        await store.accept(job_id, '{"status": "running"}')
        with pytest.raises(ToolJobExistsError):
            await store.accept(job_id, completed)

        await store.save(job_id, completed, '"first"', approval_end_reason=JOB_ENDED_REASON)
        await store.save(job_id, completed, approval_end_reason=None)
        assert await store.load_payload(job_id) == '"first"'
        await store.save(job_id, completed, '"updated"', approval_end_reason=None)
        with pytest.raises(UnicodeEncodeError):
            await store.save_many(
                (
                    ToolJobSnapshotUpdate(job_id, "{}", '"rolled back"', None),
                    ToolJobSnapshotUpdate(job_id, completed, "\ud800", None),
                ),
            )
        assert await store.load_payload(job_id) == '"updated"'
        [listed] = await store.load_listable(recipient="code", room_id="!hot:test", session_id="session")
        assert (listed.job_id, listed.job_json) == (job_id, completed)
        await store.delete(job_id)
        assert await store.load_all() == ()
        assert await store.load_payload(job_id) is None


@pytest.mark.asyncio
async def test_private_memory_stores_do_not_share_jobs_or_ownership() -> None:
    """The same job ID can be accepted independently by two live stores."""
    async with ToolJobStore.private_memory("first") as first, ToolJobStore.private_memory("second") as second:
        await first.take_ownership()
        await first.accept("job", '{"status": "running"}')
        assert await second.load_all() == ()
        await second.take_ownership()
        await second.accept("job", '{"status": "completed"}')
        await first.require_ownership()
        assert [job.job_json for job in await first.load_all()] == ['{"status": "running"}']
        assert [job.job_json for job in await second.load_all()] == ['{"status": "completed"}']


@pytest.mark.asyncio
async def test_private_memory_close_drains_serial_reads_and_writes() -> None:
    """A blocked read holds the worker while a write and a read queue; close drains all three."""
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def held_read(tx: Transaction) -> None:
        event_journal_tool_jobs.accept(tx, "owner", "discarded", "{}")
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)

    async with AsyncExitStack() as stack:
        store = await stack.enter_async_context(ToolJobStore.private_memory("owner"))
        await store.take_ownership()
        backend = store._backend
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(backend.read(held_read))
            try:
                async with asyncio.timeout(5):
                    await entered.wait()
                tasks.create_task(store.accept("kept", "{}"))
                queued_read = tasks.create_task(store.load_all())
                closing = tasks.create_task(stack.aclose())
                await asyncio.sleep(0)  # Let the queued transactions and close register in order.
                assert not closing.done()
                assert not queued_read.done()
                for transact in (backend.read, backend.write):
                    with pytest.raises(RuntimeError, match=CLOSED_MESSAGE):
                        await transact(lambda _: None)
            finally:
                release.set()
        assert [job.job_id for job in queued_read.result()] == ["kept"]
        for transact in (backend.read, backend.write):
            with pytest.raises(RuntimeError, match=CLOSED_MESSAGE):
                await transact(lambda _: None)


@pytest.mark.asyncio
async def test_load_cold_ids_filters_by_length_and_includes_inline_jobs(journal_store: EventJournalStore) -> None:
    """The recovery projection includes cold legacy keys even if their results were returned inline."""
    jobs = journal_store.tool_jobs("owner")
    await jobs.take_ownership()
    legacy_inline, legacy_detached = "a" * 64, "b" * 64
    await jobs.accept(*_legacy_row("c" * 16))
    await jobs.accept(*_legacy_row("d" * 64, consumed=False))
    assert await jobs.load_cold_ids(length=64) == set()
    await jobs.accept(*_legacy_row(legacy_inline, returned_inline=True))
    await jobs.accept(*_legacy_row(legacy_detached))
    assert await jobs.load_cold_ids(length=64) == {legacy_inline, legacy_detached}


def _create_legacy_tool_jobs_table(tx: Transaction) -> None:
    tx.execute("DROP TABLE tool_jobs")
    tx.execute(
        "CREATE TABLE tool_jobs (job_id TEXT NOT NULL PRIMARY KEY, job_json TEXT NOT NULL, result_payload_json TEXT)",
    )


@pytest.mark.asyncio
async def test_tool_jobs_upgrade_preserves_fallback_schema_indexes(postgres_journal_url: str) -> None:
    """An upgrade must not drop another journal's indexes via the PostgreSQL search path."""
    from psycopg import connect, sql  # noqa: PLC0415 - optional postgres extra
    from psycopg.conninfo import make_conninfo  # noqa: PLC0415 - optional postgres extra

    primary = postgres_schema_target(postgres_journal_url, prefix="journal_primary")
    fallback = postgres_schema_target(postgres_journal_url, prefix="journal_fallback")
    obsolete = (
        "tool_jobs_list",
        "tool_jobs_startup",
        "tool_jobs_ended_rooms",
        "tool_jobs_expiry",
        "tool_jobs_prefix",
    )
    with connect(postgres_journal_url) as db:
        for target in (primary, fallback):
            db.execute(
                sql.SQL(
                    "CREATE TABLE {} (job_id TEXT PRIMARY KEY, job_json TEXT NOT NULL, result_payload_json TEXT)",
                ).format(sql.Identifier(target.schema, "tool_jobs")),
            )
        for name in obsolete:
            db.execute(
                sql.SQL("CREATE INDEX {} ON {} (job_id)").format(
                    sql.Identifier(name),
                    sql.Identifier(fallback.schema, "tool_jobs"),
                ),
            )

    dsn = make_conninfo(postgres_journal_url, options=f"-csearch_path={primary.schema},{fallback.schema}")
    upgraded = EventJournalStore.open_postgres(dsn)
    try:
        assert await upgraded.tool_jobs("reader").load_startup() == ()
        indexes = await upgraded.backend.read(
            lambda tx: tx.fetchset(
                "SELECT indexname FROM pg_indexes WHERE schemaname = ? AND tablename = 'tool_jobs'",
                (fallback.schema,),
            ),
        )
        assert indexes == {(name,) for name in (*obsolete, "tool_jobs_pkey")}
    finally:
        await upgraded.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("has_metadata", [False, True], ids=["legacy", "metadata"])
async def test_legacy_tool_jobs_table_upgrades_and_backfills_metadata(
    has_metadata: bool,
    journal_database: Callable[[], EventJournalStore],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both previous schemas backfill the session and replace the room-wide listing index on either backend."""
    now = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
    old_inline = (now - timedelta(days=2)).isoformat()
    old_ended = (now - timedelta(days=31)).isoformat()
    recent = (now - timedelta(hours=1)).isoformat()
    team_owner = {"agent_name": "member", "transport_agent_name": "team", "room_id": "!team:test", "session_id": "team"}
    wf_owner = {"channel": "matrix", "agent_name": "code", "room_id": "!wf:test"}
    rows_to_seed = (
        _legacy_row("00000001active", status="running", consumed=False, updated_at=recent),
        _legacy_row("00000002unconsumed", consumed=False, updated_at=recent),
        _legacy_row(
            "abcdef01coldinline",
            returned_inline=True,
            updated_at=old_inline,
            owner={"agent_name": "code", "room_id": "!inline:test"},
        ),
        _legacy_row("abcdef01coldfuture", updated_at="2500-01-01T00:00:00+00:00", owner=team_owner),
        _legacy_row("abcdef01coldlist", status="failed", updated_at=old_ended, owner=team_owner),
        _legacy_row(
            "abcdef02deleg",
            kind="delegation",
            updated_at=recent,
            adapter={"child": {"delegation_id": "deleg-cold-1"}},
            owner={"agent_name": "code", "room_id": None, "session_id": "detached"},
        ),
        _legacy_row("wf000001main", kind="workflow", updated_at=recent, owner=wf_owner),
        _legacy_row(
            "wf000002node",
            kind="delegation",
            tool_name="worker",
            depth=0,
            updated_at=recent,
            adapter={"child": {"delegation_id": "deleg-wf-1", "workflow_run_id": "run-1"}},
            owner=wf_owner,
        ),
        ("zzzzcorrupt", "{not valid json"),
        (
            "zzzzliststatus",
            '{"job_id": "zzzzliststatus", "status": [], "consumed": true, "owner": {"agent_name": "code"}}',
        ),
        ("zzzzmissingowner", '{"status": "completed", "consumed": true}'),
        (
            "zzzznul",
            '{"job_id": "zzzznul", "status": "completed", "consumed": true, '
            '"owner": {"agent_name": "code", "room_id": "\\u0000"}}',
        ),
        (
            "zzzzsurrogate",
            '{"job_id": "zzzzsurrogate", "status": "completed", "consumed": true, '
            '"owner": {"agent_name": "code", "room_id": "\\ud800"}}',
        ),
        _legacy_row("zzzzbadsession", owner={"agent_name": "code", "session_id": 1}),
        _legacy_row("zzzznulsession", owner={"agent_name": "code", "session_id": "bad\x00session"}),
        _legacy_row("zzzzsurrogatesession", owner={"agent_name": "code", "session_id": "bad\ud800session"}),
    )

    def seed(tx: Transaction) -> None:
        _create_legacy_tool_jobs_table(tx)
        if has_metadata:
            for name, ddl in TOOL_JOB_METADATA_COLUMNS:
                if name not in {"session_id", "cold_node"}:
                    tx.execute(f"ALTER TABLE tool_jobs ADD COLUMN {name} {ddl}")
            tx.execute(
                "CREATE INDEX tool_jobs_list ON tool_jobs (recipient, room_id, updated_at_us DESC, job_id/*bytes*/) "
                "WHERE cold AND NOT returned_inline",
            )
        for row in rows_to_seed:
            tx.execute("INSERT INTO tool_jobs (job_id, job_json) VALUES (?, ?)", row)

    seed_store = journal_database()
    try:
        await seed_store.backend.write(seed)
    finally:
        await seed_store.close()

    monkeypatch.setattr(event_journal_tool_jobs, "_BACKFILL_BATCH_SIZE", 2)
    upgraded = journal_database()
    try:
        jobs = upgraded.tool_jobs("reader")
        assert [row.job_id for row in await jobs.load_startup()] == [
            "00000001active",
            "00000002unconsumed",
            "wf000001main",
            "zzzzcorrupt",
            "zzzzliststatus",
            "zzzzmissingowner",
            "zzzznul",
            "zzzzsurrogate",
        ]
        rooms = {("code", "!inline:test"), ("code", "!wf:test"), ("team", "!team:test")}
        assert await jobs.load_ended_rooms() == frozenset(rooms)
        assert [row.job_id for row in await jobs.load_by_prefix("abcdef01")] == [
            "abcdef01coldfuture",
            "abcdef01coldlist",
        ]
        assert [
            row.job_id for row in await jobs.load_listable(recipient="team", room_id="!team:test", session_id="team")
        ] == [
            "abcdef01coldfuture",
            "abcdef01coldlist",
        ]
        assert [
            row.job_id for row in await jobs.load_listable(recipient="code", room_id=None, session_id="detached")
        ] == [
            "abcdef02deleg",
        ]
        if has_metadata:
            # The old name must be free on both backends after the upgrade.
            await upgraded.backend.write(lambda tx: tx.execute("CREATE INDEX tool_jobs_list ON tool_jobs (job_id)"))
        assert {
            row.job_id
            for row in await jobs.load_expirable(
                inline_before=now - timedelta(days=1),
                ended_before=now - timedelta(days=30),
            )
        } == {"abcdef01coldinline", "abcdef01coldlist", "zzzzbadsession", "zzzznulsession", "zzzzsurrogatesession"}
        assert [row.job_id for row in await jobs.load_by_delegation_ids(("deleg-cold-1", "missing"))] == [
            "abcdef02deleg",
        ]
        assert await jobs.load_by_id("abcdef01coldinline", cold_only=True) is not None
        assert await jobs.load_by_id("zzzzbadsession", cold_only=True) is not None
        assert await jobs.load_by_id("00000001active", cold_only=True) is None
        assert await jobs.load_by_id("00000001active") is not None
        assert await jobs.load_by_prefix("a\U0010ffff") == ()
    finally:
        await upgraded.close()

    # Surrogates in recipient or delegation_id also demote the row to hot with NULL metadata instead of raising.
    bad_recipient = '{"job_id": "x", "status": "completed", "consumed": true, "owner": {"agent_name": "\\ud800", "room_id": "!r:t"}}'
    bad_deleg = (
        '{"job_id": "x", "status": "completed", "consumed": true, "kind": "delegation", '
        '"adapter": {"child": {"delegation_id": "\\ud800"}}, "owner": {"agent_name": "a"}}'
    )
    assert event_journal_tool_jobs._extract_metadata("x", bad_recipient)[:4] == (False, False, 0, None)
    assert event_journal_tool_jobs._extract_metadata("x", bad_deleg)[0] is False
    assert event_journal_tool_jobs._extract_metadata("x", bad_deleg)[5] is None


@pytest.mark.asyncio
async def test_tool_jobs_reupgrade_backfills_rows_written_after_rollback(
    journal_database: Callable[[], EventJournalStore],
) -> None:
    """A rolled-back writer leaves session metadata NULL even though the column still exists."""
    rolled_back = journal_database()
    job_id, job_json = _legacy_row("after-rollback")

    def legacy_write(tx: Transaction) -> None:
        tx.execute(
            "CREATE INDEX tool_jobs_list ON tool_jobs (recipient, room_id, updated_at_us DESC, job_id/*bytes*/) "
            "WHERE cold AND NOT returned_inline",
        )
        tx.execute(
            "INSERT INTO tool_jobs (job_id, job_json, cold, recipient, room_id) VALUES (?, ?, ?, ?, ?)",
            (job_id, job_json, True, "code", "!hot:test"),
        )

    await rolled_back.backend.write(legacy_write)
    await rolled_back.close()

    reupgraded = journal_database()
    jobs = reupgraded.tool_jobs("reader")
    rows = await jobs.load_listable(recipient="code", room_id="!hot:test", session_id="session")
    assert [row.job_id for row in rows] == [job_id]
    # The old name is free on both backends after re-upgrade.
    await reupgraded.backend.write(lambda tx: tx.execute("CREATE INDEX tool_jobs_list ON tool_jobs (job_id)"))


@pytest.mark.asyncio
@pytest.mark.parametrize("rollback", [False, True], ids=["upgrade", "rollback"])
async def test_tool_jobs_upgrades_session_indexed_hot_nodes_once(
    rollback: bool,
    journal_database: Callable[[], EventJournalStore],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An old session-indexed writer keeps nodes hot; upgrade reads only those hot rows, once per upgrade."""
    initial = journal_database()
    job_id = "a" * 64
    _, snapshot = _legacy_row(
        job_id,
        kind="delegation",
        depth=0,
        tool_name="worker",
        owner={"channel": "matrix", "agent_name": "code", "room_id": "!node:test", "session_id": "session"},
        adapter={"child": {"delegation_id": "delegation", "workflow_run_id": "run"}},
    )

    def old_write(tx: Transaction) -> None:
        if not rollback:
            _create_legacy_tool_jobs_table(tx)
            for name, ddl in TOOL_JOB_METADATA_COLUMNS:
                if name != "cold_node":
                    tx.execute(f"ALTER TABLE tool_jobs ADD COLUMN {name} {ddl}")
        tx.execute("CREATE INDEX tool_jobs_startup ON tool_jobs (job_id/*bytes*/) WHERE NOT cold")
        tx.execute(
            "INSERT INTO tool_jobs (job_id, job_json, session_id, cold) VALUES (?, ?, ?, TRUE)",
            (*_legacy_row("unrelated-cold"), "session"),
        )
        tx.execute(
            "INSERT INTO tool_jobs (job_id, job_json, result_payload_json, recipient, room_id, session_id, delegation_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (job_id, snapshot, '"answer"', "code", "!node:test", "session", "delegation"),
        )

    await initial.backend.write(old_write)
    await initial.close()

    extracted = []
    extract = event_journal_tool_jobs._extract_metadata

    def record_extract(job_id: str, job_json: str) -> tuple[object, ...]:
        extracted.append(job_json)
        return extract(job_id, job_json)

    monkeypatch.setattr(event_journal_tool_jobs, "_extract_metadata", record_extract)
    for _ in range(2):
        upgraded = journal_database()
        reader = upgraded.tool_jobs("reader")
        try:
            assert await reader.load_startup() == ()
            (saved,) = await reader.load_by_prefix(job_id[:8])
            assert (saved.job_id, saved.job_json) == (job_id, snapshot)
            assert await reader.load_by_id(job_id, cold_only=True) == saved
            assert await reader.load_payload(job_id) == '"answer"'
            assert await reader.load_cold_ids(length=64) == {job_id}
            assert ("code", "!node:test") in await reader.load_ended_rooms()
            assert await reader.load_listable(recipient="code", room_id="!node:test", session_id="session") == ()
        finally:
            await upgraded.close()
        assert extracted == [snapshot]


@pytest.mark.asyncio
async def test_corrupt_consumed_node_stays_hot(journal_store: EventJournalStore) -> None:
    """Moving a snapshot out of startup recovery must not bypass its validation."""
    jobs = journal_store.tool_jobs("writer")
    await jobs.take_ownership()
    node = _legacy_row(
        "broken-node",
        kind="delegation",
        depth=0,
        tool_name="worker",
        owner={"channel": "matrix", "agent_name": "code", "session_id": "session"},
        adapter={"child": {"workflow_run_id": "run"}, "source_turn": {}},
    )
    await jobs.accept(*node)
    assert [saved.job_id for saved in await jobs.load_startup()] == [node[0]]
    assert await jobs.load_by_id(node[0], cold_only=True) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("job_id", "session_id"),
    [("zzzzbadsession", 1), ("zzzznulsession", "bad\x00session"), ("zzzzsurrogatesession", "bad\ud800session")],
    ids=["non-string", "nul", "surrogate"],
)
async def test_recover_ignores_cold_legacy_job_with_unindexable_session(
    job_id: str,
    session_id: object,
    journal_database: Callable[[], EventJournalStore],
) -> None:
    """An unindexable session ID must not make an already consumed job block startup after upgrade."""
    row = _legacy_row(
        job_id,
        owner={"agent_name": "code", "room_id": "!hot:test", "session_id": session_id},
        tool_name="search",
        depth=0,
    )

    def seed(tx: Transaction) -> None:
        _create_legacy_tool_jobs_table(tx)
        tx.execute("INSERT INTO tool_jobs (job_id, job_json) VALUES (?, ?)", row)

    seed_store = journal_database()
    await seed_store.backend.write(seed)
    await seed_store.close()

    upgraded = journal_database()
    jobs = upgraded.tool_jobs("runtime")
    await jobs.take_ownership()
    runtime = ToolJobRuntime(jobs, grant=lambda _: "allowed", authorize_execution=lambda *_: None, cancel=AsyncMock())
    await runtime.recover()
    assert runtime.retained_jobs() == ()
    assert await jobs.load_by_id(job_id, cold_only=True) is not None
    metadata = await upgraded.backend.read(lambda tx: tx.fetchone("SELECT session_id FROM tool_jobs"))
    assert metadata is not None
    assert metadata["session_id"] is None


@pytest.mark.asyncio
async def test_listable_keyset_pages_order_by_instant_and_then_id(journal_store: EventJournalStore) -> None:
    """Keys use exact microseconds and byte-ordered IDs, including across a page boundary at a tie."""
    jobs = journal_store.tool_jobs("owner")
    await jobs.take_ownership()
    owner = {"agent_name": "code", "room_id": "!r:test", "session_id": "here"}
    for job_id, timestamp in (
        ("ä", "1970-01-01T01:00:00.000001+01:00"),
        ("z", "1970-01-01T00:00:00.000001Z"),
        ("older", "1970-01-01T00:00:00+00:00"),
    ):
        await jobs.accept(*_legacy_row(job_id, owner=owner, updated_at=timestamp))
    await jobs.accept(*_legacy_row("other", owner={**owner, "session_id": "elsewhere"}, updated_at="2026-01-01"))

    load = partial(jobs.load_listable, recipient="code", room_id="!r:test", session_id="here")
    (first,) = await load(limit=1)
    assert (first.job_id, first.updated_at_us) == ("z", 1)
    rest = await load(limit=2, after_updated_at_us=first.updated_at_us, after_job_id=first.job_id)
    assert [(row.job_id, row.updated_at_us) for row in rest] == [("ä", 1), ("older", 0)]
    with pytest.raises(ValueError, match="cursor"):
        await load(after_job_id="z")
    with pytest.raises(ValueError, match="positive"):
        await load(limit=0)


def test_tool_jobs_cold_queries_use_targeted_indexes_without_stat1(tmp_path: Path) -> None:
    """Every targeted tool_jobs query uses its index on an un-ANALYZEd SQLite journal, and prefix bounds are exact."""
    ej = event_journal_tool_jobs
    now = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
    pk_idx = "sqlite_autoindex_tool_jobs_1"
    legacy_page = ej._BACKFILL_NEXT_PAGE_SQL.format(predicate="session_id IS NULL", key="job_id")
    hot_page = ej._BACKFILL_NEXT_PAGE_SQL.format(predicate=TOOL_JOB_HOT, key="job_id/*bytes*/")
    cases: tuple[tuple[str, Callable[[Transaction], object], str, int], ...] = (
        ("load_startup", ej.load_startup, "tool_jobs_hot", 1),
        ("load_cold_ids", partial(ej.load_cold_ids, length=64), "tool_jobs_lazy_expiry", 1),
        ("load_ended_rooms", ej.load_ended_rooms, "tool_jobs_lazy_ended_rooms", 1),
        (
            "list_room",
            lambda tx: ej.load_listable(tx, recipient="agent", room_id="!r:test", session_id="session", limit=20),
            "tool_jobs_list_session",
            1,
        ),
        (
            "list_null",
            lambda tx: ej.load_listable(
                tx,
                recipient="agent",
                room_id=None,
                session_id="session",
                limit=20,
                after_updated_at_us=1,
                after_job_id="a",
            ),
            "tool_jobs_list_session",
            1,
        ),
        (
            "expirable",
            lambda tx: ej.load_expirable(
                tx,
                inline_before=now - timedelta(days=1),
                ended_before=now - timedelta(days=30),
            ),
            "tool_jobs_lazy_expiry",
            2,
        ),
        ("deleg", lambda tx: ej.load_by_delegation_ids(tx, ("d-5", "d-10")), "tool_jobs_delegation", 1),
        ("prefix", lambda tx: ej.load_by_prefix(tx, "abcdef01"), "tool_jobs_lazy_prefix", 1),
        ("by_id", lambda tx: ej.load_by_id(tx, "abcdef010001"), pk_idx, 1),
        ("by_id_cold", lambda tx: ej.load_by_id(tx, "abcdef010001", cold_only=True), pk_idx, 1),
        ("legacy_session_backfill", lambda tx: tx.fetchall(legacy_page, ("abcdef010001", 10)), pk_idx, 1),
        ("hot_node_backfill", lambda tx: tx.fetchall(hot_page, ("abcdef010001", 10)), "tool_jobs_hot", 1),
    )

    with sqlite_plan_database(tmp_path / "tool-jobs-plan.db") as database:
        assert database.execute("SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'").fetchone() is None
        recorder = PlanRecorder(database)
        for name, query, expected_index, expected_count in cases:
            captured = recorder.record(query)
            assert len(captured) == expected_count, (name, captured)
            assert all(
                f"USING INDEX {expected_index}" in plan or f"USING COVERING INDEX {expected_index}" in plan
                for plan in captured
            ), (name, captured)
            assert all("USE TEMP B-TREE" not in plan for plan in captured), (name, captured)
            if name == "list_null":
                assert "updated_at_us<?" in captured[0]

    assert event_journal_tool_jobs._prefix_upper_bound("a\U0010ffff") == "b"
    assert event_journal_tool_jobs._prefix_upper_bound("\U0010ffff") is None
    assert event_journal_tool_jobs._prefix_upper_bound("a\ud7ff\U0010ffff") == "a\ue000"
