"""Durable coordination contracts shared by SQLite and PostgreSQL."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.coordination.models import (
    BudgetExhaustedError,
    CoordEventKind,
    CoordinationError,
    MemberNotFoundError,
    MemberStatus,
    ScopeClosedError,
    StaleActivationError,
    StateWriteResult,
    WakeClaim,
    calls_owner,
)
from mindroom.coordination.store import CoordinationStore
from mindroom.tool_jobs.conversation_key import ConversationKey
from tests.support.postgres import postgres_schema_target

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase


@pytest.fixture(params=["sqlite", "postgres"])
def database(request: pytest.FixtureRequest, tmp_path: Path) -> Path | ResolvedStoreDatabase:
    """Use a disposable database on either backend."""
    if request.param == "sqlite":
        return tmp_path / "coord.sqlite3"
    return postgres_schema_target(request.getfixturevalue("postgres_journal_url"), prefix="coord").store_database()


@pytest.fixture
def store(database: Path | ResolvedStoreDatabase) -> Iterator[CoordinationStore]:
    """Open a store for the current backend."""
    with closing(CoordinationStore(database)) as opened:
        yield opened


def new_scope(store: CoordinationStore, **kwargs: Any) -> str:  # noqa: ANN401 - Overrides use the store signature.
    """Open the usual test conversation."""
    return store.open_scope("agent", "room", "user", recipient="team", authority={"depth": 1}, **kwargs).scope_id


def worker(store: CoordinationStore, scope: str, name: str, *, max_cost_usd: float | None = None) -> str:
    """Register and run a worker."""
    store.add_member(scope, name, "helper", request={"task": name}, max_cost_usd=max_cost_usd)
    claim = activation_of(store, scope, name)
    store.mark_running(scope, name, claim.activation_id, subagent_id=name)
    return claim.activation_id


def activation_of(store: CoordinationStore, scope: str, name: str) -> WakeClaim:
    """Read a queued claim, including one blocked by settlement."""
    member = store.get_member(scope, name)
    assert member.status == MemberStatus.QUEUED
    assert member.active_activation_id is not None
    return WakeClaim(scope, name, member.active_activation_id)


def test_host_metadata_and_waiting_key(database: Path | ResolvedStoreDatabase, store: CoordinationStore) -> None:
    """A team owns the conversation key, and wake jobs can load their request on restart."""
    scope = new_scope(store, thread_id="thread", silent=True)
    store.add_member(scope, "queued", "helper", request={"task": "work", "tools": ["search"]})
    turn = worker(store, scope, "waiting")
    assert store.get_scope(scope).requester_user_id == "user"
    assert store.get_member(scope, "owner").agent_name == "agent"
    assert store.get_member(scope, "waiting").active_activation_id == turn
    assert store.check_and_park(scope, "waiting", ("direct",), activation_id=turn)
    assert not store.owner_calls()
    assert store.has_waiting_scope(ConversationKey("team", "room", "thread", "user", True))
    assert not store.has_waiting_scope(ConversationKey("agent", "room", "thread", "user", True))
    assert not store.has_waiting_scope(ConversationKey("team", "room", "thread", "other", True))
    assert not store.has_waiting_scope(ConversationKey("team", "room", None, "user", True))
    assert not store.has_waiting_scope(ConversationKey("team", "room", "thread", "user", False))
    store.close()
    with closing(CoordinationStore(database)) as reopened:
        assert reopened.get_scope(scope).authority == {"depth": 1}
        assert reopened.get_member(scope, "owner").request == {}
        assert reopened.get_member(scope, "queued").request == {"task": "work", "tools": ["search"]}


def test_send_park_race(database: Path | ResolvedStoreDatabase, store: CoordinationStore) -> None:
    """On either side of the lock, a send ends the wait."""
    barrier = Barrier(2, timeout=15)
    with closing(CoordinationStore(database)) as other, ThreadPoolExecutor(2) as pool:
        for _ in range(50):
            scope = new_scope(store)
            turn = worker(store, scope, "w")

            def send(scope: str = scope) -> None:
                barrier.wait()
                other.send(scope, "owner", ("w",), "hello")

            pending = pool.submit(send)
            barrier.wait()
            park = store.check_and_park(scope, "w", ("direct",), activation_id=turn)
            pending.result(timeout=15)
            if park:
                assert store.get_member(scope, "w").status == MemberStatus.QUEUED
            else:
                assert [event.body for event in store.read_inbox(scope, "w")] == ["hello"]


def test_visibility_and_full_fast_path(store: CoordinationStore) -> None:
    """A match beyond the first page leaves the cursor untouched and mail intact."""
    scope = new_scope(store)
    store.add_member(scope, "elsewhere", "helper", request={})
    store.send(scope, "owner", ("elsewhere",), "private", topic="ready")
    turn = worker(store, scope, "w")
    for index in range(60):
        store.send(scope, "owner", ("*",), str(index))
    awaited = store.send(scope, "owner", ("w",), "match", topic="ready").event
    park = store.check_and_park(scope, "w", ("topic:ready",), activation_id=turn)
    assert not park
    with pytest.raises(CoordinationError, match="staged cursor"):
        store.commit_cursor(scope, "w", 2, activation_id=turn)
    first = store.read_inbox(scope, "w")
    assert [event.body for event in first] == [str(i) for i in range(50)]
    with pytest.raises(CoordinationError, match="staged cursor"):
        store.commit_cursor(scope, "w", awaited.seq, activation_id=turn)
    store.commit_cursor(scope, "w", first[-1].seq, activation_id=turn)
    second = store.read_inbox(scope, "w")
    assert [event.body for event in second] == [*(str(i) for i in range(50, 60)), "match"]
    store.commit_cursor(scope, "w", awaited.seq, activation_id=turn)
    assert store.check_and_park(scope, "w", ("topic:ready",), activation_id=turn)
    store.send(scope, "owner", ("elsewhere",), "private", topic="ready")
    assert store.get_member(scope, "w").status == MemberStatus.PARKED


def test_cursor_replays_after_reopen(database: Path | ResolvedStoreDatabase, store: CoordinationStore) -> None:
    """Staged reads and history never commit mail; a new activation resets staging."""
    scope = new_scope(store)
    turn = worker(store, scope, "w")
    event = store.send(scope, "owner", ("w",), "mail").event
    assert store.read_inbox(scope, "w") == (event,)
    assert store.read_history(scope) == (event,)
    store.close()
    with closing(CoordinationStore(database)) as reopened:
        assert reopened.read_inbox(scope, "w", stage=False) == (event,)
        reopened.settle_activation(scope, "w", turn, outcome="completed")
        next_turn = activation_of(reopened, scope, "w")
        reopened.send(scope, "owner", ("w",), "again")
        reopened.mark_running(scope, "w", next_turn.activation_id, subagent_id="id")
        with pytest.raises(CoordinationError):
            reopened.commit_cursor(scope, "w", event.seq, activation_id=next_turn.activation_id)
        assert reopened.read_inbox(scope, "w")[0] == event
        reopened.commit_cursor(scope, "w", event.seq, activation_id=next_turn.activation_id)
        assert [message.body for message in reopened.read_inbox(scope, "w")] == ["again"]


def test_park_wake_settle(store: CoordinationStore) -> None:
    """A wake queues during settlement but cannot start or count cost twice."""
    scope = new_scope(store)
    turn = worker(store, scope, "w")
    assert store.check_and_park(scope, "w", ("direct",), activation_id=turn)
    store.send(scope, "owner", ("w",), "wake")
    claim = activation_of(store, scope, "w")
    with pytest.raises(StaleActivationError):
        store.mark_running(scope, "w", claim.activation_id, subagent_id="id")
    assert store.queued_claims() == ()
    store.settle_activation(scope, "w", turn, outcome="failed", cost_usd=0.5)
    assert store.queued_claims() == (claim,)
    store.mark_running(scope, "w", claim.activation_id, subagent_id="id")
    store.mark_running(scope, "w", claim.activation_id, subagent_id="id")
    with pytest.raises(StaleActivationError):
        store.settle_activation(scope, "w", turn, outcome="failed", cost_usd=0.5)
    assert store.get_member(scope, "w").spent_cost_usd == 0.5
    assert not any(event.event_kind == CoordEventKind.MEMBER_FAILED for event in store.read_history(scope))


def test_cancel_fences_every_write(store: CoordinationStore) -> None:
    """A cancelled activation cannot act; a closed scope still permits reads."""
    scope = new_scope(store)
    turn = worker(store, scope, "w")
    store.cancel_member(scope, "w")
    before = store.read_history(scope)
    for call in (
        lambda: store.send(scope, "w", ("*",), "stale", activation_id=turn, op_id="new"),
        lambda: store.set_state(scope, "w", "key", 1, activation_id=turn),
        lambda: store.commit_cursor(scope, "w", 0, activation_id=turn),
        lambda: store.check_and_park(scope, "w", ("direct",), activation_id=turn),
        lambda: store.settle_activation(scope, "w", turn, outcome="completed"),
    ):
        with pytest.raises(StaleActivationError):
            call()
    assert store.read_history(scope) == before
    store.close_scope(scope)
    with pytest.raises(StaleActivationError):
        store.send(scope, "w", ("*",), "stale", activation_id=turn)
    with pytest.raises(ScopeClosedError):
        store.send(scope, "owner", ("*",), "closed")


def test_replay_before_fence(store: CoordinationStore) -> None:
    """A successful park clears the fence but not its replay record."""
    scope = new_scope(store)
    turn = worker(store, scope, "w")
    sent = store.send(scope, "w", ("*",), "hi", activation_id=turn, op_id="send")
    state = store.set_state(scope, "w", "key", {"ready": True}, activation_id=turn, op_id="state")
    park = store.check_and_park(scope, "w", ("direct",), activation_id=turn, op_id="park")
    assert store.check_and_park(scope, "w", ("direct",), activation_id=turn, op_id="park") == park
    assert store.send(scope, "w", ("*",), "hi", activation_id=turn, op_id="send") == sent
    assert store.set_state(scope, "w", "key", None, activation_id=turn, op_id="state") == state
    assert store.get_state(scope, "key").version == 1
    with pytest.raises(CoordinationError, match="op_id"):
        store.set_state(scope, "w", "key", None, activation_id=turn, op_id="send")
    wake = store.send(scope, "owner", ("w",), "wake", op_id="wake")
    claim = activation_of(store, scope, "w")
    assert store.send(scope, "owner", ("w",), "wake", op_id="wake") == wake
    store.settle_activation(scope, "w", turn, outcome="completed")
    store.mark_running(scope, "w", claim.activation_id, subagent_id="id")
    with pytest.raises(CoordinationError, match="op_id"):
        store.send(scope, "w", ("*",), "hi", activation_id=claim.activation_id, op_id="send")
    assert [event.seq for event in store.read_history(scope)] == [1, 2, 3, 4]


def test_cas_contention(store: CoordinationStore) -> None:
    """Exactly one caller can write against a given version."""
    scope = new_scope(store)
    barrier = Barrier(8, timeout=15)
    with ThreadPoolExecutor(8) as pool:
        for version in range(2):

            def update(index: int, version: int = version) -> StateWriteResult:
                barrier.wait()
                return store.set_state(scope, "owner", "k", index, expected_version=version)

            results = list(pool.map(update, range(8)))
            assert sum(result.saved for result in results) == 1
            assert sum(result.conflict for result in results) == 7
            assert {result.version for result in results} == {version + 1}
    assert [entry.version for entry in store.list_state(scope)] == [2]
    assert len(store.read_history(scope)) == 2


def test_quiescence_once_after_last_worker(store: CoordinationStore) -> None:
    """A quiet scope calls once even when every worker has ended."""
    scope = new_scope(store)
    turns = {name: worker(store, scope, name) for name in ("a", "b", "c")}
    for name in ("a", "b"):
        store.settle_activation(scope, name, turns[name], outcome="completed")
        assert not store.owner_calls()
    store.settle_activation(scope, "c", turns["c"], outcome="completed")
    store.cancel_member(scope, "c")
    event = store.read_history(scope)[-1]
    assert event.event_kind == CoordEventKind.SCOPE_QUIESCENT
    assert store.owner_calls() == ((scope, event.seq),)
    owner_mail = store.read_inbox(scope, "owner")
    store.commit_cursor(scope, "owner", owner_mail[-1].seq)
    assert not store.owner_calls()
    store.send(scope, "owner", ("c",), "again")
    claim = activation_of(store, scope, "c")
    store.mark_running(scope, "c", claim.activation_id, subagent_id="c")
    store.commit_cursor(scope, "c", store.read_inbox(scope, "c")[-1].seq, activation_id=claim.activation_id)
    store.settle_activation(scope, "c", claim.activation_id, outcome="completed")
    assert store.owner_calls()


def test_cancel_last_running(store: CoordinationStore) -> None:
    """Cancelling the last running worker delivers its event before checking quiescence."""
    scope = new_scope(store)
    runner = worker(store, scope, "runner")
    waiter = worker(store, scope, "waiter")
    store.mark_awaiting_approval(scope, "runner", runner)
    assert store.check_and_park(scope, "waiter", ("finished:runner",), activation_id=waiter)
    assert not store.owner_calls()
    store.resume_from_approval(scope, "runner", runner)
    store.cancel_member(scope, "runner")
    assert store.get_member(scope, "waiter").status == MemberStatus.QUEUED
    assert not store.owner_calls()
    store.cancel_member(scope, "runner")
    assert [event.event_kind for event in store.read_history(scope)] == [
        CoordEventKind.APPROVAL_NEEDED,
        CoordEventKind.MEMBER_CANCELLED,
    ]
    assert store.read_inbox(scope, "waiter", stage=False)[0].event_kind == CoordEventKind.MEMBER_CANCELLED
    scope = new_scope(store)
    worker(store, scope, "runner")
    waiter = worker(store, scope, "waiter")
    store.check_and_park(scope, "waiter", ("direct",), activation_id=waiter)
    store.cancel_member(scope, "runner")
    assert store.owner_calls()


def test_initial_denial_rolls_back_and_later_denial_deduplicates(store: CoordinationStore) -> None:
    """First-claim denial leaves no member or event; later denial calls the owner once."""
    scope = new_scope(store, max_total_wakes=1)
    turn = worker(store, scope, "w")
    with pytest.raises(BudgetExhaustedError, match="scope_wake_limit"):
        store.add_member(scope, "rejected", "helper", request={})
    assert [member.member_name for member in store.list_members(scope)] == ["owner", "w"]
    assert not store.read_history(scope)
    assert store.check_and_park(scope, "w", ("direct",), activation_id=turn)
    for _ in range(3):
        result = store.send(scope, "owner", ("w",), "mail")
        assert [wake.reason for wake in result.denied_wakes] == ["scope_wake_limit"]
    denials = [
        event.payload for event in store.read_history(scope) if event.event_kind == CoordEventKind.BUDGET_EXHAUSTED
    ]
    assert denials == [{"member": "w", "reason": "scope_wake_limit", "wake_count": 1}]
    assert store.get_member(scope, "w").wake_count == 1


@pytest.mark.parametrize(
    ("kwargs", "member_cost", "why"),
    [
        ({"max_cost_usd": 1.0}, None, "scope_cost_exhausted"),
        ({}, 1.0, "member_cost_exhausted"),
        ({"max_wakes_per_member": 1}, None, "member_wake_limit"),
    ],
)
def test_cost_and_member_limits(
    store: CoordinationStore,
    kwargs: dict[str, float],
    member_cost: float | None,
    why: str,
) -> None:
    """Put a completed worker over a ceiling and refuse to restart it."""
    scope = new_scope(store, **kwargs)
    turn = worker(store, scope, "w", max_cost_usd=member_cost)
    store.settle_activation(scope, "w", turn, outcome="completed", cost_usd=1.0)
    denied = store.send(scope, "owner", ("w",), "again")
    assert not store.queued_claims()
    assert [entry.reason for entry in denied.denied_wakes] == [why]
    assert store.get_member(scope, "w").status == MemberStatus.COMPLETED


def test_ordered_claims_and_no_extra_turns(store: CoordinationStore) -> None:
    """One budget slot goes to the first waiter in name order."""
    scope = new_scope(store, max_total_wakes=4)
    sender = worker(store, scope, "m")
    for name in ("z", "a"):
        turn = worker(store, scope, name)
        store.check_and_park(scope, name, ("message",), activation_id=turn)
        store.settle_activation(scope, name, turn, outcome="completed")
    burst = store.send(scope, "m", ("*",), "one", activation_id=sender)
    (claim,) = store.queued_claims()
    assert claim.member_name == "a"
    assert [(entry.member_name, entry.reason) for entry in burst.denied_wakes] == [("z", "scope_wake_limit")]
    store.send(scope, "owner", ("a",), "two")
    assert store.queued_claims() == (claim,)
    store.mark_running(scope, "a", claim.activation_id, subagent_id="id")
    store.send(scope, "owner", ("a",), "three")
    assert not store.queued_claims()
    assert [event.body for event in store.read_inbox(scope, "a")] == ["one", "two", "three"]


def test_direct_restarts_and_ping_pong_limit(store: CoordinationStore) -> None:
    """Direct mail can start an ended worker, but cannot bypass pair limits."""
    scope = new_scope(store, max_ping_pong_turns=1)
    first = worker(store, scope, "a")
    second = worker(store, scope, "b")
    third = worker(store, scope, "c")
    store.settle_activation(scope, "b", second, outcome="failed")
    store.settle_activation(scope, "c", third, outcome="failed")
    store.send(scope, "a", ("*",), "broadcast", activation_id=first)
    assert not store.queued_claims()
    assert calls_owner(store.send(scope, "a", ("owner",), "owner", activation_id=first).event)
    store.send(scope, "a", ("b",), "begin", activation_id=first)
    claim = activation_of(store, scope, "b")
    store.settle_activation(scope, "a", first, outcome="completed")
    store.mark_running(scope, "b", claim.activation_id, subagent_id="b")
    result = store.send(scope, "b", ("a",), "reply", activation_id=claim.activation_id)
    assert [wake.reason for wake in result.denied_wakes] == ["ping_pong_limit"]
    store.send(scope, "b", ("c",), "switch partner", activation_id=claim.activation_id)
    third = activation_of(store, scope, "c").activation_id
    store.mark_running(scope, "c", third, subagent_id="c")
    assert store.get_member(scope, "c").ping_pong_streak == 1
    store.send(scope, "c", ("a",), "intervene", activation_id=third)
    new = activation_of(store, scope, "a")
    assert store.get_member(scope, "a").ping_pong_streak == 1
    store.settle_activation(scope, "a", new.activation_id, outcome="failed")
    store.send(scope, "owner", ("a",), "restart")
    assert store.get_member(scope, "a").ping_pong_streak == 0
    store.cancel_member(scope, "b")
    with pytest.raises(CoordinationError, match="cancelled"):
        store.send(scope, "owner", ("b",), "too late")


def test_denied_timer_reaches_quiescence(database: Path | ResolvedStoreDatabase) -> None:
    """A denied deadline ends the timer, not the subscription or its quiescence check."""
    now = 1_000
    with closing(CoordinationStore(database, clock_ms=lambda: now)) as store:
        scope = new_scope(store, max_total_wakes=1)
        turn = worker(store, scope, "w")
        with pytest.raises(CoordinationError):
            store.check_and_park(scope, "w", (), activation_id=turn)
        park = store.check_and_park(scope, "w", (), activation_id=turn, deadline_ms=1_001)
        assert park
        assert not store.owner_calls()
        assert store.earliest_deadline_ms() == 1_001
    now += 1
    with closing(CoordinationStore(database, clock_ms=lambda: now)) as reopened:
        assert reopened.due_scopes() == (scope,)
        reopened.fire_timers(scope)
        assert reopened.owner_calls()
        assert reopened.earliest_deadline_ms() is None
        assert reopened.due_scopes() == ()
        assert reopened.get_member(scope, "w").status == MemberStatus.PARKED
        assert [event.event_kind for event in reopened.read_history(scope)] == [
            CoordEventKind.TIMER_FIRED,
            CoordEventKind.BUDGET_EXHAUSTED,
            CoordEventKind.SCOPE_QUIESCENT,
        ]


def test_activation_transition_fences(store: CoordinationStore) -> None:
    """Only running turns can write, but queued and approval turns can settle."""
    scope = new_scope(store)
    turn = worker(store, scope, "w")
    store.mark_awaiting_approval(scope, "w", turn)
    for action in (
        lambda: store.send(scope, "w", ("*",), "not running", activation_id=turn),
        lambda: store.set_state(scope, "w", "k", None, activation_id=turn),
        lambda: store.check_and_park(scope, "w", ("any",), activation_id=turn),
        lambda: store.commit_cursor(scope, "w", 0, activation_id=turn),
    ):
        with pytest.raises(StaleActivationError):
            action()
    store.settle_activation(scope, "w", turn, outcome="failed")
    store.send(scope, "owner", ("w",), "reopen")
    claim = activation_of(store, scope, "w")
    store.settle_activation(scope, "w", claim.activation_id, outcome="cancelled")
    assert store.get_member(scope, "w").status == MemberStatus.CANCELLED


def test_text_parity(store: CoordinationStore) -> None:
    """Invalid code points are replaced in text, nested JSON and replay records."""
    scope = new_scope(store, title="a\x00\ud800b")
    assert store.get_scope(scope).title == "a\ufffd\ufffdb"
    result = store.send(scope, "owner", ("*",), "\ud800", topic="\x00", op_id="\udfff")
    assert store.send(scope, "owner", ("*",), "ignored", op_id="\ufffd") == result
    assert store.read_history(scope, topic="\x00")[0] == result.event
    store.set_state(scope, "owner", "x\x00", {"\ud800": ["\x00"]})
    assert store.get_state(scope, "x\ufffd").value == {"\ufffd": ["\ufffd"]}
    with pytest.raises(MemberNotFoundError, match="w\ufffd"):
        store.send(scope, "owner", ("w\x00",), "no recipient")


@pytest.mark.parametrize("commit", [False, True])
def test_late_mail_is_claimed_at_settlement(store: CoordinationStore, *, commit: bool) -> None:
    """Mail addressed to a running worker survives settlement unless already committed."""
    scope = new_scope(store)
    turn = worker(store, scope, "w")
    assert store.read_inbox(scope, "w") == ()
    message = store.send(scope, "owner", ("w",), "late")
    assert not store.queued_claims()
    if commit:
        (event,) = store.read_inbox(scope, "w")
        store.commit_cursor(scope, "w", event.seq, activation_id=turn)
    store.settle_activation(scope, "w", turn, outcome="completed")
    assert bool(store.owner_calls()) == commit
    assert store.read_history(scope)[1].event_kind == CoordEventKind.MEMBER_FINISHED
    if commit:
        assert not store.queued_claims()
    else:
        (claim,) = store.queued_claims()
        store.mark_running(scope, "w", claim.activation_id, subagent_id="w")
        assert store.read_inbox(scope, "w") == (message.event,)


def test_owner_calls_mark_running_and_source(store: CoordinationStore) -> None:
    """Only designated events call; the owner never runs as a worker."""
    scope = new_scope(store, source_event_id="open")
    assert store.get_scope(scope).source_event_id == "open"
    store.add_member(scope, "other", "helper", request={})
    assert store.get_scope(scope).source_event_id == "open"
    with pytest.raises(CoordinationError, match="owner"):
        store.check_and_park(scope, "owner", ("direct",), activation_id="no-turn")
    with pytest.raises(CoordinationError, match="owner", check=lambda error: type(error) is CoordinationError):
        store.cancel_member(scope, "owner")
    store.add_member(scope, "w", "helper", request={}, source_event_id="add")
    claim = activation_of(store, scope, "w")
    assert store.get_scope(scope).source_event_id == "add"
    store.mark_running(scope, "w", claim.activation_id, subagent_id="original")
    store.mark_running(scope, "w", claim.activation_id, subagent_id="ignore")
    assert store.get_member(scope, "w").subagent_id == "original"
    store.send(scope, "owner", ("*",), "owner send", source_event_id="send")
    assert store.get_scope(scope).source_event_id == "send"
    store.send(scope, "owner", ("*",), "follow-up")
    assert store.get_scope(scope).source_event_id == "send"
    broadcast = store.send(scope, "w", ("*",), "to all", activation_id=claim.activation_id)
    dm = store.send(scope, "w", ("owner",), "question", activation_id=claim.activation_id)
    assert not calls_owner(broadcast.event)
    assert calls_owner(dm.event)
    assert store.owner_calls() == ((scope, dm.event.seq),)
    store.close_scope(scope)
    assert not store.owner_calls()


def test_eventless_worker_claim_rearms_quiescence(store: CoordinationStore) -> None:
    """Adding a worker re-arms quiescence even though it writes no event."""
    scope = new_scope(store)
    first = worker(store, scope, "a")
    assert store.check_and_park(scope, "a", ("direct",), activation_id=first)
    second = worker(store, scope, "b")
    assert store.check_and_park(scope, "b", ("direct",), activation_id=second)
    assert [event.event_kind for event in store.read_history(scope)] == [CoordEventKind.SCOPE_QUIESCENT] * 2


def test_worker_cannot_write_without_activation(store: CoordinationStore) -> None:
    """A worker must present its running activation for every turn write."""
    scope = new_scope(store)
    worker(store, scope, "w")
    for operation in (
        lambda: store.send(scope, "w", ("owner",), "mail"),
        lambda: store.set_state(scope, "w", "key", 1),
        lambda: store.commit_cursor(scope, "w", 0),
    ):
        with pytest.raises(StaleActivationError):
            operation()
    assert not store.read_history(scope)
