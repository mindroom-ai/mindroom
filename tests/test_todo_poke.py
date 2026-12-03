"""Tests for the native todo auto-poke scanner."""

from __future__ import annotations

import asyncio
import itertools
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock

import pytest
from structlog.testing import capture_logs

from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.custom_tools import todo_poke as todo_poke_module
from mindroom.custom_tools.todo_poke import (
    ThreadHumanActivity,
    TodoPokeDeliveryUnavailableError,
    TodoPokeDeps,
    TodoPokePolicy,
    TodoPokeRequesterKind,
    TodoPokeWorker,
    scan_todo_pokes,
    todo_poke_policy,
)
from mindroom.custom_tools.todo_state import parse_todo_item
from mindroom.entity_resolution import current_entity_id
from mindroom.matrix.mentions import parse_mentions_in_text
from mindroom.matrix.message_builder import markdown_to_html
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    UNRESTRICTED,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.conftest import bind_runtime_paths, test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path
    from typing import Any

_NOW = datetime(2026, 7, 18, 12, 0, tzinfo=UTC)
_AGENT_REQUESTER = "@mindroom_planner:localhost"
_BOT_ACCOUNT = "@bridge:localhost"
_LOST_ACCESS = "@former:localhost"
# Omits the requester, as every release before requester attribution wrote items.
_UNRECORDED = object()
_POKE_HINT = (
    "(mark blocked items `waiting`; unchanged items won't be poked again until they change or a human replies):"
)


def _requester_kind(requester_id: str, _agent_name: str, _room_id: str) -> TodoPokeRequesterKind:
    if requester_id == _AGENT_REQUESTER:
        return TodoPokeRequesterKind.INTERNAL
    if requester_id in {_BOT_ACCOUNT, _LOST_ACCESS}:
        return TodoPokeRequesterKind.REFUSED
    return TodoPokeRequesterKind.HUMAN


def _item(
    item_id: str,
    *,
    assigned_agent: str = "code",
    title: str | None = None,
    status: str = "open",
    priority: str = "medium",
    depends_on: list[str] | None = None,
    updated_at: datetime = _NOW - timedelta(minutes=10),
    requester_id: object = _AGENT_REQUESTER,
) -> dict[str, object]:
    item: dict[str, object] = {
        "id": item_id,
        "title": title or f"Task {item_id}",
        "status": status,
        "priority": priority,
        "depends_on": depends_on or [],
        "assigned_agent": assigned_agent,
        "created_at": updated_at.isoformat(),
        "updated_at": updated_at.isoformat(),
        "completed_at": None,
    }
    if requester_id is not _UNRECORDED:
        item["requester_id"] = requester_id
    return item


def _write_thread(
    todo_root: Path,
    directory: str,
    *,
    room_id: str = "!room:localhost",
    thread_id: str = "$thread",
    items: list[dict[str, object]] | None = None,
) -> Path:
    path = todo_root / "threads" / directory / "todos.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "room_id": room_id,
                "thread_id": thread_id,
                "created_at": (_NOW - timedelta(hours=1)).isoformat(),
                "updated_at": (_NOW - timedelta(minutes=10)).isoformat(),
                "items": items or [_item(directory)],
            },
        ),
        encoding="utf-8",
    )
    return path


def _deps(
    todo_root: Path,
    *,
    clock: Callable[[], datetime] = lambda: _NOW,
    idle_check: Callable[[str], bool] = lambda _agent_name: True,
    suppressed_threads: frozenset[str | None] | None = frozenset(),
    room_state_error: Exception | None = None,
    send_results: list[str | None] | None = None,
    sent_requesters: list[str | None] | None = None,
    sent_metadata: list[dict[str, Any]] | None = None,
) -> tuple[TodoPokeDeps, list[str], list[tuple[str, str, str | None]]]:
    queried_rooms: list[str] = []
    sent: list[tuple[str, str, str | None]] = []
    remaining_results = list(send_results) if send_results is not None else []

    async def suppressed_threads_query(room_id: str, _agent_names: tuple[str, ...]) -> frozenset[str | None] | None:
        queried_rooms.append(room_id)
        if room_state_error is not None:
            raise room_state_error
        return suppressed_threads

    async def sender(
        _agent_name: str,
        room_id: str,
        body: str,
        thread_id: str | None,
        requester_id: str | None,
        metadata: Mapping[str, Any],
        _turn_restrictions: TurnRestrictions,
    ) -> str | None:
        sent.append((room_id, body, thread_id))
        if sent_requesters is not None:
            sent_requesters.append(requester_id)
        if sent_metadata is not None:
            sent_metadata.append(dict(metadata))
        if remaining_results:
            return remaining_results.pop(0)
        return f"$event-{len(sent)}"

    return (
        TodoPokeDeps(
            state_root=todo_root,
            suppressed_threads_query=suppressed_threads_query,
            thread_activity_query=AsyncMock(return_value=ThreadHumanActivity(None)),
            idle_check=idle_check,
            sender=sender,
            requester_kind=_requester_kind,
            clock=clock,
        ),
        queried_rooms,
        sent,
    )


@pytest.mark.asyncio
async def test_scan_skips_malformed_unassigned_and_unconfigured_items(tmp_path: Path) -> None:
    """One bad file or irrelevant assignee must not prevent valid work from being poked."""
    todo_root = tmp_path / "todo"
    malformed = todo_root / "threads" / "a-malformed" / "todos.json"
    malformed.parent.mkdir(parents=True)
    malformed.write_text("{bad json", encoding="utf-8")
    invalid_item = _item("invalid")
    invalid_item["title"] = "   "
    _write_thread(
        todo_root,
        "b-valid",
        items=[
            invalid_item,
            _item("unassigned", assigned_agent=""),
            _item("removed", assigned_agent="removed"),
            _item("ready", assigned_agent="code"),
            _item("blocked", depends_on=["ready"]),
        ],
    )
    idle_checks: list[str] = []

    def idle_check(agent_name: str) -> bool:
        idle_checks.append(agent_name)
        return agent_name == "code"

    deps, queried_rooms, sent = _deps(todo_root, idle_check=idle_check)

    delivered = await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps)

    assert delivered == 1
    assert queried_rooms == ["!room:localhost"]
    assert [entry[2] for entry in sent] == ["$thread"]
    assert sent[0][1].splitlines() == [
        f"@code **1 todo ready** — continue with this actionable item {_POKE_HINT}",
        "- Task ready — Medium · `ready`",
    ]
    assert "removed" in idle_checks


@pytest.mark.asyncio
async def test_poke_message_lists_actionable_items_by_priority_then_id(tmp_path: Path) -> None:
    """The most urgent work comes first, so the visible items are the ones to start with."""
    todo_root = tmp_path / "todo"
    _write_thread(
        todo_root,
        "scope",
        items=[
            _item("b", priority="low"),
            _item("d", priority="critical"),
            _item("c", priority="high"),
            _item("a", priority="high"),
        ],
    )
    sent_metadata: list[dict[str, Any]] = []
    deps, _queried_rooms, sent = _deps(todo_root, sent_metadata=sent_metadata)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 1

    assert sent[0][1].splitlines() == [
        f"@code **4 todos ready** — continue with these actionable items {_POKE_HINT}",
        "- Task d — Critical · `d`",
        "- Task a — High · `a`",
        "- Task c — High · `c`",
        "- Task b — Low · `b`",
    ]
    assert sent_metadata == [
        {
            "version": 1,
            "assigned_agent": "code",
            "items": [
                {"id": "d", "title": "Task d", "priority": "critical"},
                {"id": "a", "title": "Task a", "priority": "high"},
                {"id": "c", "title": "Task c", "priority": "high"},
                {"id": "b", "title": "Task b", "priority": "low"},
            ],
            "total_count": 4,
        },
    ]


@pytest.mark.asyncio
async def test_scan_routes_room_io_through_assigned_candidates(tmp_path: Path) -> None:
    """One room query gets every assignee candidate while each poke keeps its owner."""
    todo_root = tmp_path / "todo"
    _write_thread(
        todo_root,
        "scope",
        items=[
            _item("ready", assigned_agent="code"),
            _item("review", assigned_agent="reviewer"),
        ],
    )
    schedule_calls: list[tuple[str, tuple[str, ...]]] = []
    send_calls: list[tuple[str, str, str, str | None]] = []

    async def suppressed_threads_query(room_id: str, agent_names: tuple[str, ...]) -> frozenset[str | None]:
        schedule_calls.append((room_id, agent_names))
        return frozenset()

    async def sender(
        agent_name: str,
        room_id: str,
        body: str,
        thread_id: str | None,
        _requester_id: str | None,
        _metadata: Mapping[str, Any],
        _turn_restrictions: TurnRestrictions,
    ) -> str:
        send_calls.append((agent_name, room_id, body, thread_id))
        return "$event"

    deps = TodoPokeDeps(
        state_root=todo_root,
        suppressed_threads_query=suppressed_threads_query,
        thread_activity_query=AsyncMock(return_value=ThreadHumanActivity(None)),
        idle_check=lambda _agent_name: True,
        sender=sender,
        requester_kind=_requester_kind,
        clock=lambda: _NOW,
    )

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 2
    assert schedule_calls == [("!room:localhost", ("code", "reviewer"))]
    assert [(agent, room, thread) for agent, room, _body, thread in send_calls] == [
        ("code", "!room:localhost", "$thread"),
        ("reviewer", "!room:localhost", "$thread"),
    ]
    assert "@code **1 todo ready**" in send_calls[0][2]
    assert "@reviewer **1 todo ready**" in send_calls[1][2]


@pytest.mark.asyncio
async def test_scan_skips_only_room_without_joined_candidate(tmp_path: Path) -> None:
    """Room-local I/O unavailability must not suppress another deliverable room."""
    todo_root = tmp_path / "todo"
    _write_thread(
        todo_root,
        "a-unavailable",
        room_id="!unavailable:localhost",
        items=[_item("unavailable", assigned_agent="code")],
    )
    _write_thread(
        todo_root,
        "b-ready",
        room_id="!ready:localhost",
        items=[_item("ready", assigned_agent="reviewer")],
    )
    send_calls: list[tuple[str, str]] = []

    async def suppressed_threads_query(room_id: str, _agent_names: tuple[str, ...]) -> frozenset[str | None] | None:
        return None if room_id == "!unavailable:localhost" else frozenset()

    async def sender(
        agent_name: str,
        room_id: str,
        _body: str,
        _thread_id: str | None,
        _requester_id: str | None,
        _metadata: Mapping[str, Any],
        _turn_restrictions: TurnRestrictions,
    ) -> str:
        send_calls.append((agent_name, room_id))
        return "$event"

    deps = TodoPokeDeps(
        state_root=todo_root,
        suppressed_threads_query=suppressed_threads_query,
        thread_activity_query=AsyncMock(return_value=ThreadHumanActivity(None)),
        idle_check=lambda _agent_name: True,
        sender=sender,
        requester_kind=_requester_kind,
        clock=lambda: _NOW,
    )

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 1
    assert send_calls == [("reviewer", "!ready:localhost")]


@pytest.mark.asyncio
async def test_unavailable_delivery_does_not_consume_attempt_or_cooldown(tmp_path: Path) -> None:
    """An unjoined owner is skipped while a later deliverable owner uses the attempt budget."""
    todo_root = tmp_path / "todo"
    _write_thread(
        todo_root,
        "scope",
        items=[
            _item("unavailable", assigned_agent="code"),
            _item("ready", assigned_agent="reviewer"),
        ],
    )
    sender_calls: list[str] = []

    async def suppressed_threads_query(_room_id: str, _agent_names: tuple[str, ...]) -> frozenset[str | None]:
        return frozenset()

    async def sender(
        agent_name: str,
        _room_id: str,
        _body: str,
        _thread_id: str | None,
        _requester_id: str | None,
        _metadata: Mapping[str, Any],
        _turn_restrictions: TurnRestrictions,
    ) -> str:
        sender_calls.append(agent_name)
        if agent_name == "code":
            raise TodoPokeDeliveryUnavailableError
        return "$event"

    deps = TodoPokeDeps(
        state_root=todo_root,
        suppressed_threads_query=suppressed_threads_query,
        thread_activity_query=AsyncMock(return_value=ThreadHumanActivity(None)),
        idle_check=lambda _agent_name: True,
        sender=sender,
        requester_kind=_requester_kind,
        clock=lambda: _NOW,
    )

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0, max_pokes_per_scan=1), deps) == 1
    assert sender_calls == ["code", "reviewer"]
    poke_state = json.loads((todo_root / "poke_state.json").read_text(encoding="utf-8"))
    assert len(poke_state["scopes"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_kind",
    ["duplicate-id", "naive-updated-at", "overflow-updated-at", "list-requester", "empty-requester"],
)
async def test_scan_skips_duplicate_or_invalid_timestamp_items(
    tmp_path: Path,
    invalid_kind: str,
) -> None:
    """A duplicate identity, invalid timestamp, or invalid requester invalidates only the affected item."""
    todo_root = tmp_path / "todo"
    valid_item = _item("ready", title="Valid item")
    if invalid_kind == "duplicate-id":
        invalid_item = _item("ready", title="Duplicate item")
    elif invalid_kind == "naive-updated-at":
        invalid_item = _item("invalid", title="Naive item")
        invalid_item["updated_at"] = "2026-07-18T11:50:00"
    elif invalid_kind == "list-requester":
        invalid_item = _item("invalid", title="Requester item", requester_id=["@alice:localhost"])
    elif invalid_kind == "empty-requester":
        invalid_item = _item("invalid", title="Requester item", requester_id="")
    else:
        invalid_item = _item("invalid", title="Overflow item")
        invalid_item["updated_at"] = "9999-12-31T23:00:00-05:00"
    _write_thread(todo_root, "scope", items=[valid_item, invalid_item])
    deps, _queried_rooms, sent = _deps(todo_root)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 1
    assert "- Valid item — Medium · `ready`" in sent[0][1]
    assert "Duplicate item" not in sent[0][1]
    assert "Naive item" not in sent[0][1]
    assert "Overflow item" not in sent[0][1]
    assert "Requester item" not in sent[0][1]


@pytest.mark.asyncio
async def test_scan_never_pokes_items_without_a_recorded_requester(tmp_path: Path) -> None:
    """Work nobody is recorded as writing may come from a human the assignee refuses, so it never pokes as internal work."""
    todo_root = tmp_path / "todo"
    _write_thread(
        todo_root,
        "scope",
        items=[
            _item("unrecorded", title="Unrecorded work", requester_id=_UNRECORDED),
            _item("agent", title="Agent work"),
        ],
    )
    _write_thread(
        todo_root,
        "only-unrecorded",
        thread_id="$other",
        items=[_item("alone", title="Lone unrecorded work", requester_id=_UNRECORDED)],
    )
    sent_requesters: list[str | None] = []
    deps, _queried_rooms, sent = _deps(todo_root, sent_requesters=sent_requesters)

    with capture_logs() as logs:
        assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 1
    assert sent_requesters == [None]
    assert sent[0][2] == "$thread"
    assert "Agent work" in sent[0][1]
    assert "Unrecorded work" not in sent[0][1]
    warnings = [log["event"] for log in logs if log["log_level"] == "warning"]
    assert warnings == ["todo_poke_requester_unrecorded", "todo_poke_requester_unrecorded"]


@pytest.mark.asyncio
async def test_scan_rotates_requester_pokes_without_starvation(tmp_path: Path) -> None:
    """Each requester's work is poked as that requester, churn cannot starve others, and each scope keeps its limits."""
    todo_root = tmp_path / "todo"
    alice_item = _item("alice", title="Alice work", requester_id="@alice:localhost")
    items = [alice_item, _item("bob", title="Bob work", requester_id="@bob:localhost"), _item("internal")]
    current_time = [_NOW]
    sent_requesters: list[str | None] = []
    deps, _queried_rooms, sent = _deps(todo_root, clock=lambda: current_time[0], sent_requesters=sent_requesters)
    policy = TodoPokePolicy(interval_seconds=120, quiet_seconds=0, cooldown_seconds=300)
    remembered_pokes = {}
    poke_times: dict[str | None, list[datetime]] = {}

    for _ in range(12):
        # Alice's work changes before every scan, which is the most a requester can compete for pokes.
        alice_item["updated_at"] = (current_time[0] - timedelta(seconds=1)).isoformat()
        _write_thread(todo_root, "scope", items=items)
        before = len(sent_requesters)
        assert await scan_todo_pokes(policy, deps, session_poke_records=remembered_pokes) <= 1
        poke_times.setdefault(sent_requesters[-1] if len(sent_requesters) > before else "none", []).append(
            current_time[0],
        )
        current_time[0] += timedelta(seconds=policy.interval_seconds)

    assert sent_requesters[:3] == [None, "@alice:localhost", "@bob:localhost"]
    assert sent_requesters.count(None) == 1
    assert sent_requesters.count("@bob:localhost") == 1
    alice_times = poke_times["@alice:localhost"]
    assert len(alice_times) == 4
    assert all(later - earlier >= timedelta(seconds=300) for earlier, later in itertools.pairwise(alice_times))
    for requester, body in zip(sent_requesters, (body for _room, body, _thread in sent), strict=True):
        assert ("Alice work" in body, "Bob work" in body, "Task internal" in body) == (
            requester == "@alice:localhost",
            requester == "@bob:localhost",
            requester is None,
        )
    poke_state = json.loads((todo_root / "poke_state.json").read_text(encoding="utf-8"))
    assert sorted(poke_state["scopes"]) == [
        '["code","!room:localhost","$thread","@alice:localhost"]',
        '["code","!room:localhost","$thread","@bob:localhost"]',
        '["code","!room:localhost","$thread"]',
    ]


async def _poke_history_with_thread_churn(
    todo_root: Path,
    items: list[dict[str, object]],
) -> tuple[list[tuple[datetime, str | None]], list[str]]:
    current_time = [_NOW]
    sent_requesters: list[str | None] = []
    deps, _queried_rooms, sent = _deps(todo_root, clock=lambda: current_time[0], sent_requesters=sent_requesters)
    policy = TodoPokePolicy(quiet_seconds=0, cooldown_seconds=300)
    remembered_pokes = {}
    seen_warning_keys: set[tuple[str, str]] = set()
    history: list[tuple[datetime, str | None]] = []
    for index in range(20):
        # Unrelated finished work must not change the eligible scopes.
        done_items = [_item(f"done-{done}", status="done", assigned_agent="") for done in range(index)]
        _write_thread(todo_root, "scope", items=[*items, *done_items])
        before = len(sent_requesters)
        await scan_todo_pokes(
            policy,
            deps,
            session_poke_records=remembered_pokes,
            seen_warning_keys=seen_warning_keys,
        )
        history.extend((current_time[0], requester) for requester in sent_requesters[before:])
        current_time[0] += timedelta(seconds=120)
    return history, [body for _room, body, _thread in sent]


@pytest.mark.asyncio
async def test_scan_skips_refused_requesters_without_reducing_other_pokes(tmp_path: Path) -> None:
    """Work from a human who lost access or a bot account is never poked, is logged once, and costs no poke slots."""
    with capture_logs() as logs:
        baseline, _baseline_bodies = await _poke_history_with_thread_churn(tmp_path / "baseline", [_item("internal")])
        history, bodies = await _poke_history_with_thread_churn(
            tmp_path / "refused",
            [
                _item("internal"),
                _item("former", title="Former work", requester_id=_LOST_ACCESS),
                _item("bridged", title="Bridged work", requester_id=_BOT_ACCOUNT),
            ],
        )

    assert len(baseline) == 1
    assert history == baseline
    assert not any("Former work" in body or "Bridged work" in body for body in bodies)
    warnings = [log["event"] for log in logs if log["log_level"] == "warning"]
    assert warnings == ["todo_poke_requester_refused", "todo_poke_requester_refused"]


@pytest.mark.asyncio
async def test_scan_skips_when_requesters_cannot_be_classified(tmp_path: Path) -> None:
    """Attributed work waits, without pruning dedup state, until the runtime can classify its requester."""
    todo_root = tmp_path / "todo"
    _write_thread(todo_root, "scope", items=[_item("alice", requester_id="@alice:localhost")])
    poke_state_path = todo_root / "poke_state.json"
    poke_state_path.write_text(json.dumps({"scopes": {"stale": {}}}), encoding="utf-8")
    base_deps, _queried_rooms, sent = _deps(todo_root)

    def unavailable(_requester_id: str, _agent_name: str, _room_id: str) -> TodoPokeRequesterKind:
        raise TodoPokeDeliveryUnavailableError

    deps = replace(base_deps, requester_kind=unavailable)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 0
    assert sent == []
    assert json.loads(poke_state_path.read_text(encoding="utf-8")) == {"scopes": {"stale": {}}}


@pytest.mark.asyncio
async def test_dependency_on_skipped_malformed_item_stays_blocked(tmp_path: Path) -> None:
    """A dependent must not become actionable when its malformed dependency is skipped."""
    todo_root = tmp_path / "todo"
    malformed_dependency = _item("dependency")
    malformed_dependency["updated_at"] = "2026-07-18T11:50:00"
    _write_thread(
        todo_root,
        "scope",
        items=[
            malformed_dependency,
            _item("dependent", depends_on=["dependency"]),
            _item("healthy"),
        ],
    )
    deps, _queried_rooms, sent = _deps(todo_root)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 1
    assert "`healthy`" in sent[0][1]
    assert "dependent" not in sent[0][1]


@pytest.mark.asyncio
async def test_waiting_items_do_not_poke_and_keep_dependents_blocked(tmp_path: Path) -> None:
    """A waiting item is neither actionable nor terminal."""
    waiting = _item("approval", status="waiting")
    items = [waiting, _item("ship", depends_on=["approval"])]
    _write_thread(tmp_path, "scope", items=items)
    deps, rooms, sent = _deps(tmp_path)
    policy = TodoPokePolicy()

    assert await scan_todo_pokes(policy, deps) == 0
    assert rooms == []
    waiting["status"] = "cancelled"
    _write_thread(tmp_path, "scope", items=items)
    assert await scan_todo_pokes(policy, deps) == 1
    assert "`ship`" in sent[0][1]
    assert "`approval`" not in sent[0][1]


@pytest.mark.asyncio
async def test_scan_rejects_unsafe_assignee_identifiers_before_idle_check(tmp_path: Path) -> None:
    """Persisted assignees that could alter the mention line never reach runtime callbacks."""
    todo_root = tmp_path / "todo"
    _write_thread(
        todo_root,
        "scope",
        items=[
            _item("unsafe", assigned_agent="code @reviewer"),
            _item("safe", assigned_agent="code"),
        ],
    )
    idle_checks: list[str] = []

    def idle_check(agent_name: str) -> bool:
        idle_checks.append(agent_name)
        return True

    deps, _queried_rooms, sent = _deps(
        todo_root,
        idle_check=idle_check,
    )

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 1
    assert idle_checks == ["code", "code"]
    assert "@code **1 todo ready**" in sent[0][1]
    assert "unsafe" not in sent[0][1]


@pytest.mark.asyncio
async def test_poke_titles_cannot_inject_agent_team_or_matrix_mentions(tmp_path: Path) -> None:
    """Only the intentional assignee mention may enter dispatch mention parsing."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                "code": AgentConfig(display_name="Code"),
                "reviewer": AgentConfig(display_name="Reviewer"),
            },
            teams={
                "dev": TeamConfig(
                    display_name="Dev",
                    role="Develop",
                    agents=["reviewer"],
                ),
            },
        ),
        runtime_paths,
    )
    todo_root = runtime_paths.storage_root / "todo"
    _write_thread(
        todo_root,
        "scope",
        items=[
            _item("agent", title="Ask @reviewer"),
            _item("team", title="Ask @dev"),
            _item("matrix", title="Ask @outside:localhost"),
        ],
    )
    sent_metadata: list[dict[str, Any]] = []
    deps, _queried_rooms, sent = _deps(todo_root, sent_metadata=sent_metadata)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 1

    body = sent[0][1]
    _plain_text, mentioned_user_ids, _markdown_text = parse_mentions_in_text(body, config, runtime_paths)
    assert mentioned_user_ids == [current_entity_id("code", runtime_paths).full_id]
    assert "- Ask @\u200breviewer — Medium · `agent`" in body
    assert "- Ask @\u200bdev — Medium · `team`" in body
    assert "- Ask @\u200boutside:localhost — Medium · `matrix`" in body
    assert [item["title"] for item in sent_metadata[0]["items"]] == [
        "Ask @reviewer",
        "Ask @outside:localhost",
        "Ask @dev",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("plain", "`plain`"),
        ("inside`tick", "``inside`tick``"),
        ("inside``ticks", "```inside``ticks```"),
        ("`leading", "`` `leading ``"),
        ("trailing`", "`` trailing` ``"),
        ("multi\n\nline\t title", "`multi line title`"),
    ],
    ids=["plain", "fence-growth", "double-fence-growth", "leading-edge", "trailing-edge", "multiline"],
)
def test_literal_code_text_uses_safe_fences_and_edge_padding(text: str, expected: str) -> None:
    """Literal todo text must normalize whitespace, grow its fence, and pad ambiguous backtick edges."""
    assert todo_poke_module._literal_code_text(text) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("total_items", "expected_overflow"),
    [
        (6, "- …and 1 more actionable item."),
        (7, "- …and 2 more actionable items."),
    ],
    ids=["single-overflow", "plural-overflow"],
)
async def test_poke_overflow_formats_singular_and_plural_and_caps_metadata(
    tmp_path: Path,
    total_items: int,
    expected_overflow: str,
) -> None:
    """Overflow uses singular/plural prose and keeps structured metadata capped to visible items with total_count."""
    todo_root = tmp_path / "todo"
    _write_thread(
        todo_root,
        "scope",
        items=[_item(f"t{index}", title=f"Task {index}") for index in range(1, total_items + 1)],
    )
    sent_metadata: list[dict[str, Any]] = []
    deps, _queried_rooms, sent = _deps(todo_root, sent_metadata=sent_metadata)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 1

    # MindRoom Chat's Markdown fallback accepts only item and overflow bullets after the header.
    assert sent[0][1].splitlines() == [
        f"@code **{total_items} todos ready** — continue with these actionable items {_POKE_HINT}",
        *(f"- Task {index} — Medium · `t{index}`" for index in range(1, 6)),
        expected_overflow,
    ]
    assert sent_metadata[0]["total_count"] == total_items
    assert [item["id"] for item in sent_metadata[0]["items"]] == ["t1", "t2", "t3", "t4", "t5"]


@pytest.mark.asyncio
async def test_poke_escapes_markdown_prose_while_keeping_metadata_plain(tmp_path: Path) -> None:
    """Untrusted titles escape Markdown and @mentions in fallback prose but stay plain normalized text in metadata."""
    todo_root = tmp_path / "todo"
    raw_title = (
        "  Check\n\t`code` *em* _sub_ [link](https://example.test) ~~del~~ <tag> > quote "
        "&amp; $BUILD_DIR/$FILE_NAME \\ @reviewer  "
    )
    _write_thread(todo_root, "scope", items=[_item("t1", title=raw_title, priority="high")])
    sent_metadata: list[dict[str, Any]] = []
    deps, _queried_rooms, sent = _deps(todo_root, sent_metadata=sent_metadata)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 1

    expected_prose = (
        "Check \\`code\\` \\*em\\* \\_sub\\_ \\[link\\](https://example.test) "
        "\\~\\~del\\~\\~ \\<tag\\> \\> quote \\&amp; \\$BUILD\\_DIR/\\$FILE\\_NAME \\\\ @\u200breviewer"
    )
    body = sent[0][1]
    assert body.splitlines() == [
        f"@code **1 todo ready** — continue with this actionable item {_POKE_HINT}",
        f"- {expected_prose} — High · `t1`",
    ]
    rendered_html = markdown_to_html(body)
    assert "<code>code</code>" not in rendered_html
    assert "<em>" not in rendered_html
    assert '<a href="https://example.test"' not in rendered_html
    assert "<del>" not in rendered_html
    assert "<tag>" not in rendered_html
    assert "<blockquote>" not in rendered_html
    assert "&amp;amp;" in rendered_html
    assert "$BUILD_DIR/$FILE_NAME" in rendered_html
    assert sent_metadata == [
        {
            "version": 1,
            "assigned_agent": "code",
            "items": [
                {
                    "id": "t1",
                    "title": (
                        "Check `code` *em* _sub_ [link](https://example.test) ~~del~~ <tag> > quote "
                        "&amp; $BUILD_DIR/$FILE_NAME \\ @reviewer"
                    ),
                    "priority": "high",
                },
            ],
            "total_count": 1,
        },
    ]


@pytest.mark.asyncio
async def test_poke_escapes_leading_markdown_block_markers_without_mangling_prose(tmp_path: Path) -> None:
    """Leading block markers stay inside one list item in HTML while normal punctuation stays unescaped."""
    todo_root = tmp_path / "todo"
    _write_thread(
        todo_root,
        "scope",
        items=[
            _item("b1", title="# Documentation", priority="critical"),
            _item("b2", title="- nested", priority="high"),
            _item("b3", title="+ nested", priority="high"),
            _item("b4", title="1. Run tests", priority="medium"),
            _item("b5", title="2) Run tests", priority="low"),
        ],
    )
    sent_metadata: list[dict[str, Any]] = []
    deps, _queried_rooms, sent = _deps(todo_root, sent_metadata=sent_metadata)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 1

    body = sent[0][1]
    assert body.splitlines() == [
        f"@code **5 todos ready** — continue with these actionable items {_POKE_HINT}",
        "- \\# Documentation — Critical · `b1`",
        "- \\- nested — High · `b2`",
        "- \\+ nested — High · `b3`",
        "- 1\\. Run tests — Medium · `b4`",
        "- 2\\) Run tests — Low · `b5`",
    ]
    rendered_html = markdown_to_html(body)
    assert "<h1>" not in rendered_html
    assert "<ol>" not in rendered_html
    assert rendered_html.count("<ul>") == 1
    assert rendered_html.count("<li>") == 5
    assert [item["title"] for item in sent_metadata[0]["items"]] == [
        "# Documentation",
        "- nested",
        "+ nested",
        "1. Run tests",
        "2) Run tests",
    ]
    # Multi-# headings also stay plain list items, while mid-sentence punctuation and #issue stay clean.
    assert todo_poke_module._escape_markdown_prose("## Subheading") == "\\## Subheading"
    assert "<h2>" not in markdown_to_html(f"- {todo_poke_module._escape_markdown_prose('## Subheading')} — Low · `b6`")
    assert todo_poke_module._escape_markdown_prose("Ship v2.4 (job 91c4e82a) for #123") == (
        "Ship v2.4 (job 91c4e82a) for #123"
    )


@pytest.mark.asyncio
async def test_scan_applies_quiet_and_idle_gates(tmp_path: Path) -> None:
    """Cheap gates avoid I/O; the agent can also become busy during the room-state read."""
    todo_root = tmp_path / "todo"
    _write_thread(todo_root, "recent", items=[_item("recent", updated_at=_NOW - timedelta(seconds=10))])
    quiet_deps, quiet_queries, quiet_sends = _deps(todo_root)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=300), quiet_deps) == 0
    assert quiet_queries == []
    assert quiet_sends == []

    busy_deps, busy_queries, busy_sends = _deps(todo_root, idle_check=lambda _agent_name: False)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), busy_deps) == 0
    assert busy_queries == []
    assert busy_sends == []

    late_busy = replace(quiet_deps, idle_check=Mock(side_effect=[True, False]))
    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), late_busy) == 0
    assert quiet_queries == ["!room:localhost"]
    assert quiet_sends == []


@pytest.mark.asyncio
async def test_unavailable_activity_skips_all_requesters_and_preserves_cancellation(tmp_path: Path) -> None:
    """Requesters of one assignee share a local query, and missing activity never proceeds to room state."""
    _write_thread(tmp_path, "scope", items=[_item("one"), _item("two", requester_id="@alice:localhost")])
    deps, rooms, sent = _deps(tmp_path)
    activity_query = AsyncMock(side_effect=[None, RuntimeError("journal unavailable"), asyncio.CancelledError()])
    deps = replace(deps, thread_activity_query=activity_query)

    assert await scan_todo_pokes(TodoPokePolicy(), deps) == 0
    assert await scan_todo_pokes(TodoPokePolicy(), deps) == 0
    assert activity_query.await_count == 2
    assert not (tmp_path / "poke_state.json").exists()
    with pytest.raises(asyncio.CancelledError):
        await scan_todo_pokes(TodoPokePolicy(), deps)
    assert not rooms
    assert not sent


@pytest.mark.asyncio
async def test_future_updated_at_cannot_indefinitely_suppress_scope(tmp_path: Path) -> None:
    """A clock-skewed future item update must fail open at the quiet gate."""
    todo_root = tmp_path / "todo"
    _write_thread(
        todo_root,
        "future",
        items=[_item("future", updated_at=_NOW + timedelta(days=365))],
    )
    deps, queried_rooms, sent = _deps(todo_root)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=300), deps) == 1
    assert queried_rooms == ["!room:localhost"]
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_quiet_gate_allows_immediate_handoff_for_freshly_unblocked_old_item(tmp_path: Path) -> None:
    """Completing a dependency does not delay an already-quiet item that becomes actionable."""
    todo_root = tmp_path / "todo"
    _write_thread(
        todo_root,
        "scope",
        items=[
            _item("dependency", status="done", updated_at=_NOW),
            _item("ready", depends_on=["dependency"], updated_at=_NOW - timedelta(minutes=10)),
        ],
    )
    deps, queried_rooms, sent = _deps(todo_root)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=300), deps) == 1
    assert queried_rooms == ["!room:localhost"]
    assert "`ready`" in sent[0][1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("suppressed_threads", "room_state_error"),
    [
        (frozenset({"$thread"}), None),
        (None, None),
        (frozenset(), RuntimeError("state unavailable")),
    ],
    ids=["pending-schedule", "runtime-unavailable", "query-failure-fail-closed"],
)
async def test_scan_room_state_suppression_and_failure(
    tmp_path: Path,
    suppressed_threads: frozenset[str | None] | None,
    room_state_error: Exception | None,
) -> None:
    """Missing or unreadable room state is not permission to send."""
    todo_root = tmp_path / "todo"
    _write_thread(todo_root, "scope")
    deps, queried_rooms, sent = _deps(
        todo_root,
        suppressed_threads=suppressed_threads,
        room_state_error=room_state_error,
    )

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 0
    assert queried_rooms == ["!room:localhost"]
    assert sent == []


@pytest.mark.asyncio
async def test_scan_normalizes_main_and_queries_each_room_once(tmp_path: Path) -> None:
    """The persisted main sentinel maps to None and multiple scopes share one room query."""
    todo_root = tmp_path / "todo"
    _write_thread(todo_root, "a-main", thread_id="main")
    _write_thread(todo_root, "b-thread", thread_id="$other")
    deps, queried_rooms, sent = _deps(todo_root, suppressed_threads=frozenset({None}))

    delivered = await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps)

    assert delivered == 1
    assert queried_rooms == ["!room:localhost"]
    assert [entry[2] for entry in sent] == ["$other"]


@pytest.mark.asyncio
async def test_scan_delivers_at_most_one_scope_per_agent(tmp_path: Path) -> None:
    """One scan must not enqueue multiple turns for the same otherwise-idle agent."""
    todo_root = tmp_path / "todo"
    _write_thread(todo_root, "a", room_id="!a:localhost")
    _write_thread(todo_root, "b", room_id="!b:localhost")
    deps, queried_rooms, sent = _deps(todo_root)
    policy = TodoPokePolicy(quiet_seconds=0)

    assert await scan_todo_pokes(policy, deps) == 1
    assert [room_id for room_id, _body, _thread_id in sent] == ["!a:localhost"]

    assert await scan_todo_pokes(policy, deps) == 1
    assert [room_id for room_id, _body, _thread_id in sent] == [
        "!a:localhost",
        "!b:localhost",
    ]
    assert queried_rooms == ["!a:localhost", "!b:localhost", "!b:localhost"]


@pytest.mark.asyncio
async def test_fingerprint_includes_hidden_items_and_cooldown_precedes_repoke(tmp_path: Path) -> None:
    """An unchanged scope stays suppressed normally, while hidden changes observe cooldown."""
    todo_root = tmp_path / "todo"
    path = _write_thread(todo_root, "scope", items=[_item(f"task-{index}") for index in range(6)])
    current_time = [_NOW]
    deps, queried_rooms, sent = _deps(todo_root, clock=lambda: current_time[0])
    policy = TodoPokePolicy(quiet_seconds=0, cooldown_seconds=300)

    assert await scan_todo_pokes(policy, deps) == 1
    assert "Task task-5" not in sent[0][1]
    assert "…and 1 more" in sent[0][1]
    assert await scan_todo_pokes(policy, deps) == 0
    assert queried_rooms == ["!room:localhost"]

    state = json.loads(path.read_text(encoding="utf-8"))
    state["items"][5]["title"] = "Changed hidden task"
    state["items"][5]["updated_at"] = (_NOW + timedelta(seconds=1)).isoformat()
    path.write_text(json.dumps(state), encoding="utf-8")
    current_time[0] = _NOW + timedelta(seconds=299)

    assert await scan_todo_pokes(policy, deps) == 0
    assert queried_rooms == ["!room:localhost"]

    current_time[0] = _NOW + timedelta(seconds=300)
    assert await scan_todo_pokes(policy, deps) == 1
    assert queried_rooms == ["!room:localhost", "!room:localhost"]
    assert len(sent) == 2


@pytest.mark.asyncio
async def test_existing_poke_fingerprint_still_matches_until_actionable_denials_change(tmp_path: Path) -> None:
    """Policy-only changes to actionable items repoke, preserving pre-policy dedup for unrestricted work."""
    waiting = _item("waiting", status="waiting", updated_at=_NOW - timedelta(hours=2))
    items = [
        _item("first"),
        _item("second"),
        {**waiting, "turn_restrictions": {"denied": ["unrelated:write"]}},
    ]
    _write_thread(tmp_path, "scope", items=items)
    old_hash = "2317b80a9b36dc60ce25fa5495142560998745ec98686420847438ababb6be03"
    state = {
        "scopes": {
            '["code","!room:localhost","$thread"]': {
                "last_poked_at": (_NOW - timedelta(hours=1)).timestamp(),
                "last_delivered_at": (_NOW - timedelta(hours=1)).timestamp(),
                "last_fingerprint": old_hash,
            },
        },
    }
    state_path = tmp_path / "poke_state.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    deps, _, _ = _deps(tmp_path)
    sender = AsyncMock(return_value="$poke")
    deps = replace(deps, sender=sender)
    policy = TodoPokePolicy(quiet_seconds=0, cooldown_seconds=0)

    assert await scan_todo_pokes(policy, deps) == 0
    sender.assert_not_awaited()
    assert json.loads(state_path.read_bytes()) == state
    items[0]["turn_restrictions"] = TurnRestrictions(
        frozenset({AUTOMATION_WRITE_CAPABILITY}),
        GitHubPRScope("watch", _AGENT_REQUESTER, "code", "!room:localhost", "$thread", "0" * 64),
    ).to_dict()
    items[1]["turn_restrictions"] = {"denied": [SLACK_WRITE_CAPABILITY]}
    _write_thread(tmp_path, "scope", items=items)
    assert await scan_todo_pokes(policy, deps) == 1
    sender.assert_awaited_once()
    assert sender.await_args.args[-1] == TurnRestrictions(
        frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}),
    )

    # Changing one item's denials counts as new work even when the scope's aggregate policy stays the same.
    items[1]["turn_restrictions"] = {"denied": [AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY]}
    _write_thread(tmp_path, "scope", items=items)
    assert await scan_todo_pokes(policy, deps) == 1
    assert sender.await_count == 2


@pytest.mark.asyncio
async def test_finishing_one_todo_repokes_remaining_unrestricted_work(tmp_path: Path) -> None:
    """Removing A changes the actionable fingerprint; old unrelated denials do not apply to B."""
    a = _item("a")
    finished = _item("finished", status="done")
    finished["turn_restrictions"] = {"denied": [AUTOMATION_WRITE_CAPABILITY]}
    items = [a, _item("b"), finished]
    _write_thread(tmp_path, "scope", items=items)
    now = _NOW
    deps, _, _ = _deps(tmp_path, clock=lambda: now)
    sender = AsyncMock(side_effect=["$first", "$second"])
    deps = replace(deps, sender=sender)
    policy = TodoPokePolicy(quiet_seconds=0)

    assert await scan_todo_pokes(policy, deps) == 1
    assert {item["id"] for item in sender.await_args.args[-2]["items"]} == {"a", "b"}
    assert sender.await_args.args[-1] == UNRESTRICTED

    now += timedelta(seconds=policy.cooldown_seconds)
    a.update(status="done", updated_at=now.isoformat())
    _write_thread(tmp_path, "scope", items=items)
    assert await scan_todo_pokes(policy, deps) == 1
    assert [item["id"] for item in sender.await_args.args[-2]["items"]] == ["b"]
    assert sender.await_args.args[-1] == UNRESTRICTED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("other_agent", "other_requester"),
    [
        ("reviewer", "@bob:localhost"),
        ("planner", "@bob:localhost"),
        ("reviewer", "@alice:localhost"),
    ],
)
async def test_a_recent_change_to_another_scope_does_not_restrict_our_poke(
    tmp_path: Path,
    other_agent: str,
    other_requester: str,
) -> None:
    """Another requester's or assignee's unrelated change does not taint Alice's planner."""
    a1 = _item("a1", assigned_agent="planner", requester_id="@alice:localhost")
    a2 = _item("a2", assigned_agent="planner", requester_id="@alice:localhost")
    b = _item("b", status="waiting", assigned_agent=other_agent, requester_id=other_requester)
    _write_thread(tmp_path, "scope", items=[a1, a2, b])
    now = _NOW
    deps, _, _ = _deps(tmp_path, clock=lambda: now)
    sender = AsyncMock(side_effect=["$first", "$second"])
    deps = replace(deps, sender=sender)
    policy = TodoPokePolicy(quiet_seconds=0)

    assert await scan_todo_pokes(policy, deps) == 1
    now += timedelta(seconds=policy.cooldown_seconds)
    a1.update(status="done", updated_at=now.isoformat())
    b.update(title="Review B", turn_restrictions={"denied": [SLACK_WRITE_CAPABILITY]}, updated_at=now.isoformat())
    _write_thread(tmp_path, "scope", items=[a1, a2, b])

    assert await scan_todo_pokes(policy, deps) == 1
    assert [item["id"] for item in sender.await_args.args[-2]["items"]] == ["a2"]
    assert sender.await_args.args[-1] == UNRESTRICTED


@pytest.mark.asyncio
@pytest.mark.parametrize("requester_id", ["@alice:localhost", _AGENT_REQUESTER], ids=["human", "internal"])
@pytest.mark.parametrize(
    "transition",
    [
        pytest.param({"status": "done"}, id="done"),
        pytest.param({"status": "waiting"}, id="waiting"),
        pytest.param({"status": "cancelled"}, id="cancelled"),
        pytest.param({"assigned_agent": "reviewer"}, id="reassigned"),
        pytest.param({"requester_id": "@bob:localhost"}, id="requester-changed"),
    ],
)
async def test_todo_leaving_scope_repokes_with_derived_denials_without_new_human_message(
    tmp_path: Path,
    transition: dict[str, str],
    requester_id: str,
) -> None:
    """Recent changes in the current or former scope add denials to follow-up pokes."""
    a_restrictions = TurnRestrictions(frozenset({SLACK_WRITE_CAPABILITY}))
    b_restrictions = TurnRestrictions(
        frozenset({AUTOMATION_WRITE_CAPABILITY}),
        GitHubPRScope("watch", _AGENT_REQUESTER, "code", "!room:localhost", "$thread", "0" * 64),
    )
    a = {**_item("a", requester_id=requester_id), "turn_restrictions": a_restrictions.to_dict()}
    b = {**_item("b", requester_id=requester_id), "turn_restrictions": b_restrictions.to_dict()}
    _write_thread(tmp_path, "scope", items=[a, b])
    now = _NOW
    deps, _, _ = _deps(tmp_path, clock=lambda: now, idle_check=lambda agent: agent == "code")
    sender = AsyncMock(side_effect=["$first", "$second", "$third"])
    activity = AsyncMock(return_value=ThreadHumanActivity(None))
    deps = replace(deps, sender=sender, thread_activity_query=activity)
    policy = TodoPokePolicy(quiet_seconds=0, max_pokes_per_scan=1)
    expected = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}))

    assert await scan_todo_pokes(policy, deps) == 1
    assert {item["id"] for item in sender.await_args.args[-2]["items"]} == {"a", "b"}
    assert sender.await_args.args[-1] == expected

    # A change at the same instant as the successful poke is inside the historical window.
    b.update(transition, updated_at=now.isoformat())
    if "status" not in transition:
        b["former_scopes"] = [["code", requester_id]]
    _write_thread(tmp_path, "scope", items=[a, b])
    now += timedelta(seconds=policy.cooldown_seconds)
    assert await scan_todo_pokes(policy, deps) == 1
    assert [item["id"] for item in sender.await_args.args[-2]["items"]] == ["a"]
    assert sender.await_args.args[-1] == expected

    # Keep B inside the new delivery window so only the human reply clears B's added denials.
    b["updated_at"] = (now + timedelta(seconds=1)).isoformat()
    _write_thread(tmp_path, "scope", items=[a, b])
    human_cursor = (int((now + timedelta(seconds=2)).timestamp() * 1000), "$human")
    activity.return_value = ThreadHumanActivity(human_cursor)
    now += timedelta(seconds=policy.cooldown_seconds)
    assert await scan_todo_pokes(policy, deps) == 1
    assert [item["id"] for item in sender.await_args.args[-2]["items"]] == ["a"]
    assert sender.await_args.args[-1] == a_restrictions


@pytest.mark.asyncio
async def test_reblocking_then_unblocking_repokes_each_actionable_set(tmp_path: Path) -> None:
    """A dependency can change the actionable set twice without editing either assigned todo."""
    prerequisite = _item("prerequisite", assigned_agent="")
    items = [_item("a"), _item("b", depends_on=["prerequisite"]), prerequisite]
    now = _NOW
    metadata: list[dict[str, Any]] = []
    deps, _, _ = _deps(tmp_path, clock=lambda: now, sent_metadata=metadata)
    policy = TodoPokePolicy(quiet_seconds=0)

    for status, actionable in [("done", {"a", "b"}), ("open", {"a"}), ("done", {"a", "b"})]:
        prerequisite.update(status=status, updated_at=now.isoformat())
        _write_thread(tmp_path, "scope", items=items)
        assert await scan_todo_pokes(policy, deps) == 1
        assert {item["id"] for item in metadata[-1]["items"]} == actionable
        now += timedelta(seconds=policy.cooldown_seconds)

    assert await scan_todo_pokes(policy, deps) == 0


def test_present_null_todo_restrictions_fail_closed() -> None:
    """A populated but null restrictions field is not legacy unrestricted work."""
    item = parse_todo_item({**_item("bad-policy"), "turn_restrictions": None})
    assert item.turn_restrictions == TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}))


@pytest.mark.asyncio
async def test_delivery_outcome_time_owns_cooldown(tmp_path: Path) -> None:
    """Slow room state and send I/O must not make the cooldown expire early."""
    todo_root = tmp_path / "todo"
    source_path = _write_thread(todo_root, "scope")
    current_time = [_NOW]
    base_deps, queried_rooms, sent = _deps(todo_root, clock=lambda: current_time[0])

    async def delayed_suppressed_threads_query(
        room_id: str,
        agent_names: tuple[str, ...],
    ) -> frozenset[str | None] | None:
        current_time[0] += timedelta(minutes=10)
        return await base_deps.suppressed_threads_query(room_id, agent_names)

    async def delayed_sender(
        agent_name: str,
        room_id: str,
        body: str,
        thread_id: str | None,
        requester_id: str | None,
        metadata: Mapping[str, Any],
        turn_restrictions: TurnRestrictions,
    ) -> str | None:
        current_time[0] += timedelta(minutes=20)
        return await base_deps.sender(agent_name, room_id, body, thread_id, requester_id, metadata, turn_restrictions)

    deps = replace(
        base_deps,
        suppressed_threads_query=delayed_suppressed_threads_query,
        sender=delayed_sender,
    )
    policy = TodoPokePolicy(quiet_seconds=0, cooldown_seconds=300)

    assert await scan_todo_pokes(policy, deps) == 1
    first_delivery_time = current_time[0]
    poke_state_path = todo_root / "poke_state.json"
    poke_state = json.loads(poke_state_path.read_text(encoding="utf-8"))
    record = next(iter(poke_state["scopes"].values()))
    assert record["last_poked_at"] == first_delivery_time.timestamp()

    thread_state = json.loads(source_path.read_text(encoding="utf-8"))
    thread_state["items"][0]["title"] = "Changed work"
    source_path.write_text(json.dumps(thread_state), encoding="utf-8")

    current_time[0] = first_delivery_time + timedelta(seconds=299)
    assert await scan_todo_pokes(policy, deps) == 0
    assert len(sent) == 1

    current_time[0] = first_delivery_time + timedelta(seconds=300)
    assert await scan_todo_pokes(policy, deps) == 1
    second_delivery_time = current_time[0]
    poke_state = json.loads(poke_state_path.read_text(encoding="utf-8"))
    record = next(iter(poke_state["scopes"].values()))
    assert record["last_poked_at"] == second_delivery_time.timestamp()

    assert record["last_delivered_at"] == second_delivery_time.timestamp()
    assert record["last_poke_event_id"] == "$event-2"
    assert queried_rooms == ["!room:localhost"] * 2


@pytest.mark.asyncio
async def test_future_dedup_timestamp_cannot_indefinitely_suppress_changed_work(tmp_path: Path) -> None:
    """A clock-skewed future dedup timestamp must fail open after the cooldown window."""
    todo_root = tmp_path / "todo"
    source_path = _write_thread(todo_root, "scope")
    deps, queried_rooms, sent = _deps(todo_root)
    policy = TodoPokePolicy(quiet_seconds=0, cooldown_seconds=300)

    assert await scan_todo_pokes(policy, deps) == 1
    poke_state_path = todo_root / "poke_state.json"
    poke_state = json.loads(poke_state_path.read_text(encoding="utf-8"))
    record = next(iter(poke_state["scopes"].values()))
    record["last_poked_at"] = (_NOW + timedelta(days=365)).timestamp()
    poke_state_path.write_text(json.dumps(poke_state), encoding="utf-8")

    thread_state = json.loads(source_path.read_text(encoding="utf-8"))
    thread_state["items"][0]["title"] = "Changed work"
    source_path.write_text(json.dumps(thread_state), encoding="utf-8")

    assert await scan_todo_pokes(policy, deps) == 1
    assert queried_rooms == ["!room:localhost", "!room:localhost"]
    assert len(sent) == 2


@pytest.mark.asyncio
async def test_unchanged_work_resumes_only_after_a_new_human_message(tmp_path: Path) -> None:
    """Unrelated churn, elapsed time and un-snoozing must not repeatedly wake human-blocked work."""
    todo_root = tmp_path / "todo"
    path = _write_thread(todo_root, "scope")
    now = _NOW
    deps, queried_rooms, sent = _deps(todo_root, clock=lambda: now)
    activity_query = AsyncMock(return_value=ThreadHumanActivity(None))
    deps = replace(deps, thread_activity_query=activity_query)
    policy = TodoPokePolicy()
    assert await scan_todo_pokes(policy, deps) == 1
    state_path = todo_root / "poke_state.json"
    first_record = state_path.read_bytes()

    source = json.loads(path.read_text(encoding="utf-8"))
    unrelated = _item("unrelated", assigned_agent="reviewer", depends_on=["scope"])
    source["items"].append(unrelated)
    for status in ("open", "cancelled", "done"):
        now += timedelta(hours=2)
        unrelated["status"] = status
        path.write_text(json.dumps(source), encoding="utf-8")
        assert await scan_todo_pokes(policy, deps) == 0
    snoozed = replace(deps, suppressed_threads_query=AsyncMock(return_value=frozenset({"$thread"})))
    assert await scan_todo_pokes(policy, snoozed) == 0
    assert await scan_todo_pokes(policy, deps) == 0
    assert state_path.read_bytes() == first_record
    assert queried_rooms == ["!room:localhost"]

    human = (int(now.timestamp() * 1000), "$human")
    activity_query.return_value = ThreadHumanActivity(human)
    assert await scan_todo_pokes(policy, deps) == 0
    now += timedelta(seconds=policy.quiet_seconds)
    assert await scan_todo_pokes(policy, deps) == 1
    record = next(iter(json.loads(state_path.read_bytes())["scopes"].values()))
    assert record["last_human_cursor"] == list(human)
    assert record["last_fingerprint"] == next(iter(json.loads(first_record)["scopes"].values()))["last_fingerprint"]
    now += timedelta(hours=6)
    assert await scan_todo_pokes(policy, deps) == 0
    assert len(sent) == 2


@pytest.mark.asyncio
async def test_suppressed_threads_keep_their_poke_records(tmp_path: Path) -> None:
    """Snoozing or resolving a thread does not clear the record for its actionable work."""
    now = _NOW
    deps, _, sent = _deps(tmp_path, clock=lambda: now)
    _write_thread(tmp_path, "snoozed", thread_id="$snoozed")
    _write_thread(tmp_path, "resolved", thread_id="$resolved", items=[_item("review", assigned_agent="reviewer")])
    policy = TodoPokePolicy()
    assert await scan_todo_pokes(policy, deps) == 2
    state_path = tmp_path / "poke_state.json"
    first_record = state_path.read_bytes()
    now += timedelta(hours=1)
    activity = ThreadHumanActivity((int(now.timestamp() * 1000), "$human"))
    now += timedelta(seconds=policy.quiet_seconds)
    suppressed = replace(
        deps,
        thread_activity_query=AsyncMock(return_value=activity),
        suppressed_threads_query=AsyncMock(return_value=frozenset({"$snoozed", "$resolved"})),
    )
    assert await scan_todo_pokes(policy, suppressed) == 0
    assert state_path.read_bytes() == first_record
    assert await scan_todo_pokes(policy, deps) == 0
    assert len(sent) == 2


@pytest.mark.asyncio
async def test_cursor_ignores_hydrated_history_and_redacted_messages(tmp_path: Path) -> None:
    """Hydration can reveal older humans; redaction can move the most recent cursor backward."""
    _write_thread(tmp_path, "scope")
    now = _NOW
    deps, rooms, _ = _deps(tmp_path, clock=lambda: now)
    query = AsyncMock(return_value=ThreadHumanActivity(None))
    deps = replace(deps, thread_activity_query=query)
    policy = TodoPokePolicy(quiet_seconds=0)
    assert await scan_todo_pokes(policy, deps) == 1

    now += timedelta(hours=1)
    # Matrix timestamps are ahead of the local delivery clock, but the older message still precedes the poke.
    ts = int(_NOW.timestamp() * 1000) + 1000
    poke_cursor = (ts, "$event-1")
    hydrated = (ts - 1, "$older")
    query.return_value = ThreadHumanActivity(hydrated, poke_cursor)
    assert await scan_todo_pokes(policy, deps) == 0
    query.assert_awaited_with("code", "!room:localhost", "$thread", "$event-1", int(_NOW.timestamp() * 1000))
    # In the same millisecond, compare logical event IDs for a strict ordering.
    query.return_value = ThreadHumanActivity((ts, "$newer"), poke_cursor)
    assert await scan_todo_pokes(policy, deps) == 1
    now += timedelta(hours=1)
    query.return_value = ThreadHumanActivity(hydrated)  # The new human message was redacted; the poke is out of view.
    assert await scan_todo_pokes(policy, deps) == 0
    query.assert_awaited_with("code", "!room:localhost", "$thread", "$event-2", ts)
    assert rooms == ["!room:localhost"] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        pytest.param("last_poked_at", float("nan"), id="timestamp-nan"),
        pytest.param("last_poked_at", float("inf"), id="timestamp-infinity"),
        pytest.param("last_poked_at", True, id="timestamp-bool"),
        pytest.param("last_fingerprint", True, id="fingerprint-bool"),
        pytest.param("last_delivered_at", False, id="delivery-time-bool"),
        pytest.param("last_poke_event_id", 123, id="poke-id-integer"),
        pytest.param("last_human_cursor", "bad", id="cursor-shape"),
        pytest.param("last_human_cursor", [False, "$human"], id="cursor-time-bool"),
        pytest.param("last_human_cursor", [0, ""], id="cursor-empty-id"),
    ],
)
async def test_invalid_persisted_record_field_is_treated_as_absent(
    tmp_path: Path,
    field: str,
    bad_value: object,
) -> None:
    """An invalid persisted field must invalidate the record and be replaced by a valid one."""
    todo_root = tmp_path / "todo"
    _write_thread(todo_root, "scope")
    deps, _queried_rooms, sent = _deps(todo_root)
    policy = TodoPokePolicy(quiet_seconds=0)

    assert await scan_todo_pokes(policy, deps) == 1
    poke_state_path = todo_root / "poke_state.json"
    poke_state = json.loads(poke_state_path.read_text(encoding="utf-8"))
    record = next(iter(poke_state["scopes"].values()))
    record[field] = bad_value
    poke_state_path.write_text(json.dumps(poke_state), encoding="utf-8")

    assert await scan_todo_pokes(policy, deps) == 1
    repaired_record = next(iter(json.loads(poke_state_path.read_text(encoding="utf-8"))["scopes"].values()))
    assert repaired_record["last_poke_event_id"] == "$event-2"
    assert repaired_record["last_poked_at"] == _NOW.timestamp()
    assert len(sent) == 2


@pytest.mark.asyncio
async def test_persist_failure_keeps_session_dedup_and_later_scopes_continue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delivered poke stays session-deduped even when its persistence fails."""
    todo_root = tmp_path / "todo"
    _write_thread(
        todo_root,
        "a",
        room_id="!a:localhost",
        items=[_item("a", assigned_agent="agent_a")],
    )
    _write_thread(
        todo_root,
        "b",
        room_id="!b:localhost",
        items=[_item("b", assigned_agent="agent_b")],
    )
    deps, _queried_rooms, sent = _deps(todo_root)
    real_persist = cast("Callable[..., None]", todo_poke_module._persist_poke)
    persist_attempts = 0

    def fail_first_persist(*args: object) -> None:
        nonlocal persist_attempts
        persist_attempts += 1
        if persist_attempts == 1:
            msg = "disk full"
            raise OSError(msg)
        real_persist(*args)

    monkeypatch.setattr(todo_poke_module, "_persist_poke", fail_first_persist)
    remembered_pokes = {}
    policy = TodoPokePolicy(quiet_seconds=0)

    assert await scan_todo_pokes(policy, deps, session_poke_records=remembered_pokes) == 2
    assert len(sent) == 2
    assert len(remembered_pokes) == 2

    assert await scan_todo_pokes(policy, deps, session_poke_records=remembered_pokes) == 0
    assert len(sent) == 2
    poke_state = json.loads((todo_root / "poke_state.json").read_text(encoding="utf-8"))
    assert list(poke_state["scopes"]) == ['["agent_b","!b:localhost","$thread"]']


@pytest.mark.asyncio
async def test_delivery_cap_counts_attempts_and_failed_send_waits_cooldown(tmp_path: Path) -> None:
    """Failed sends consume the attempt cap and retry only after the cooldown."""
    todo_root = tmp_path / "todo"
    for index in range(5):
        _write_thread(
            todo_root,
            f"scope-{index}",
            room_id=f"!room-{index}:localhost",
            items=[_item(f"task-{index}", assigned_agent=f"agent_{index}")],
        )
    current_time = [_NOW]
    deps, _queried_rooms, sent = _deps(
        todo_root,
        clock=lambda: current_time[0],
        send_results=[None],
    )
    policy = TodoPokePolicy(quiet_seconds=0, cooldown_seconds=300, max_pokes_per_scan=3)

    assert await scan_todo_pokes(policy, deps) == 2
    assert len(sent) == 3
    poke_state = json.loads((todo_root / "poke_state.json").read_text(encoding="utf-8"))
    assert len(poke_state["scopes"]) == 3
    failed_record = next(record for key, record in poke_state["scopes"].items() if "!room-0:localhost" in key)
    assert failed_record["last_fingerprint"] == ""

    assert await scan_todo_pokes(policy, deps) == 2
    assert [room_id for room_id, _body, _thread_id in sent[3:]] == [
        "!room-3:localhost",
        "!room-4:localhost",
    ]

    current_time[0] = _NOW + timedelta(seconds=300)
    assert await scan_todo_pokes(policy, deps) == 1
    assert sent[-1][0] == "!room-0:localhost"


@pytest.mark.asyncio
async def test_first_failed_send_retries_after_cooldown(tmp_path: Path) -> None:
    """A failed first attempt waits out the cooldown before retrying the still-undelivered work."""
    todo_root = tmp_path / "todo"
    _write_thread(todo_root, "scope")
    current_time = [_NOW]
    deps, _queried_rooms, sent = _deps(
        todo_root,
        clock=lambda: current_time[0],
        send_results=[None, "$event-recovered"],
    )
    policy = TodoPokePolicy(quiet_seconds=0, cooldown_seconds=300)
    poke_state_path = todo_root / "poke_state.json"

    assert await scan_todo_pokes(policy, deps) == 0
    assert len(sent) == 1
    record = next(iter(json.loads(poke_state_path.read_text(encoding="utf-8"))["scopes"].values()))
    assert record["last_fingerprint"] == ""

    assert await scan_todo_pokes(policy, deps) == 0
    assert len(sent) == 1

    current_time[0] = _NOW + timedelta(seconds=300)
    assert await scan_todo_pokes(policy, deps) == 1
    record = next(iter(json.loads(poke_state_path.read_text(encoding="utf-8"))["scopes"].values()))
    assert record["last_poke_event_id"] == "$event-recovered"
    assert record["last_fingerprint"] != ""
    assert len(sent) == 2


@pytest.mark.asyncio
async def test_failed_attempt_preserves_delivered_fingerprint_lineage(tmp_path: Path) -> None:
    """A failed re-poke preserves every delivery field and retries the same human wake after cooldown."""
    _write_thread(tmp_path, "scope")
    now = _NOW
    deps, _, sent = _deps(tmp_path, clock=lambda: now, send_results=["$event-1", None])
    first_human = (int(now.timestamp() * 1000) - 1000, "$human-1")
    activity_query = AsyncMock(return_value=ThreadHumanActivity(first_human))
    deps = replace(deps, thread_activity_query=activity_query)
    policy = TodoPokePolicy(quiet_seconds=0)
    state_path = tmp_path / "poke_state.json"

    assert await scan_todo_pokes(policy, deps) == 1
    delivered = next(iter(json.loads(state_path.read_bytes())["scopes"].values()))
    assert delivered["last_human_cursor"] == list(first_human)
    now += timedelta(hours=1)
    new_human = (int(now.timestamp() * 1000), "$human-2")
    activity_query.return_value = ThreadHumanActivity(new_human)
    _write_thread(tmp_path, "scope", items=[_item("scope"), _item("new")])
    assert await scan_todo_pokes(policy, deps) == 0
    failed = next(iter(json.loads(state_path.read_bytes())["scopes"].values()))
    assert failed == {**delivered, "last_poked_at": now.timestamp()}

    # Back to the delivered items: the later retry must still be attributable to the human message.
    _write_thread(tmp_path, "scope")
    assert await scan_todo_pokes(policy, deps) == 0
    assert len(sent) == 2

    now += timedelta(seconds=policy.cooldown_seconds)
    later_human = (int(now.timestamp() * 1000), "$human-3")

    def deliver_with_concurrent_message(*_args: object) -> str:
        activity_query.return_value = ThreadHumanActivity(later_human)
        return "$event-2"

    in_flight = replace(deps, sender=AsyncMock(side_effect=deliver_with_concurrent_message))
    assert await scan_todo_pokes(policy, in_flight) == 1
    retried = next(iter(json.loads(state_path.read_bytes())["scopes"].values()))
    assert retried["last_human_cursor"] == list(new_human)
    now += timedelta(seconds=policy.cooldown_seconds)
    assert await scan_todo_pokes(policy, deps) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_state", [[], {"scopes": []}], ids=["root-list", "scopes-list"])
async def test_corrupt_poke_state_is_treated_as_empty(tmp_path: Path, bad_state: object) -> None:
    """Invalid poke-state container types must not disable scans or repeated persistence."""
    todo_root = tmp_path / "todo"
    _write_thread(todo_root, "scope")
    todo_root.mkdir(parents=True, exist_ok=True)
    (todo_root / "poke_state.json").write_text(json.dumps(bad_state), encoding="utf-8")
    deps, queried_rooms, sent = _deps(todo_root)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 1
    assert queried_rooms == ["!room:localhost"]
    assert len(sent) == 1
    repaired = json.loads((todo_root / "poke_state.json").read_text(encoding="utf-8"))
    assert isinstance(repaired["scopes"], dict)
    assert len(repaired["scopes"]) == 1


@pytest.mark.asyncio
async def test_non_utf8_poke_state_is_treated_as_empty(tmp_path: Path) -> None:
    """Byte-corrupt poke state must be recovered by both the read and update boundaries."""
    todo_root = tmp_path / "todo"
    _write_thread(todo_root, "scope")
    todo_root.mkdir(parents=True, exist_ok=True)
    (todo_root / "poke_state.json").write_bytes(b"\xff\xfe")
    deps, queried_rooms, sent = _deps(todo_root)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 1
    assert queried_rooms == ["!room:localhost"]
    assert len(sent) == 1
    repaired = json.loads((todo_root / "poke_state.json").read_text(encoding="utf-8"))
    assert len(repaired["scopes"]) == 1


@pytest.mark.asyncio
async def test_scan_prunes_poke_records_without_current_actionable_scope(tmp_path: Path) -> None:
    """Completed or removed todo scopes must not accumulate durable dedup records."""
    todo_root = tmp_path / "todo"
    completed_path = _write_thread(
        todo_root,
        "a",
        room_id="!a:localhost",
        items=[_item("a", assigned_agent="agent_a")],
    )
    _write_thread(
        todo_root,
        "b",
        room_id="!b:localhost",
        items=[_item("b", assigned_agent="agent_b")],
    )
    deps, queried_rooms, _sent = _deps(todo_root)
    policy = TodoPokePolicy(quiet_seconds=0)

    assert await scan_todo_pokes(policy, deps) == 2
    completed = json.loads(completed_path.read_text(encoding="utf-8"))
    completed["items"][0]["status"] = "done"
    completed_path.write_text(json.dumps(completed), encoding="utf-8")

    assert await scan_todo_pokes(policy, deps) == 0
    assert queried_rooms == ["!a:localhost", "!b:localhost"]
    poke_state = json.loads((todo_root / "poke_state.json").read_text(encoding="utf-8"))
    assert list(poke_state["scopes"]) == ['["agent_b","!b:localhost","$thread"]']


@pytest.mark.asyncio
async def test_unreadable_threads_directory_preserves_poke_records(tmp_path: Path) -> None:
    """A transient directory-enumeration failure must not wipe dedup state and re-arm pokes."""
    todo_root = tmp_path / "todo"
    _write_thread(todo_root, "scope")
    deps, _queried_rooms, sent = _deps(todo_root)
    policy = TodoPokePolicy(quiet_seconds=0)

    assert await scan_todo_pokes(policy, deps) == 1
    threads_root = todo_root / "threads"
    threads_root.chmod(0o000)
    try:
        assert await scan_todo_pokes(policy, deps) == 0
    finally:
        threads_root.chmod(0o755)
    poke_state = json.loads((todo_root / "poke_state.json").read_text(encoding="utf-8"))
    assert len(poke_state["scopes"]) == 1

    assert await scan_todo_pokes(policy, deps) == 0
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_transient_source_read_failure_preserves_poke_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A temporary source I/O failure must not prune dedup state and cause a duplicate poke."""
    todo_root = tmp_path / "todo"
    source_path = _write_thread(todo_root, "scope")
    deps, _queried_rooms, sent = _deps(todo_root)
    policy = TodoPokePolicy(quiet_seconds=0)

    assert await scan_todo_pokes(policy, deps) == 1
    real_read_json = todo_poke_module.read_json
    fail_source_read = True

    def read_with_transient_failure(path: Path) -> dict[str, Any]:
        if fail_source_read and path == source_path:
            msg = "temporary read failure"
            raise OSError(msg)
        return real_read_json(path)

    monkeypatch.setattr(todo_poke_module, "read_json", read_with_transient_failure)

    assert await scan_todo_pokes(policy, deps) == 0
    poke_state = json.loads((todo_root / "poke_state.json").read_text(encoding="utf-8"))
    assert len(poke_state["scopes"]) == 1

    fail_source_read = False
    assert await scan_todo_pokes(policy, deps) == 0
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_transient_poke_state_read_failure_skips_tick(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A temporary dedup-state read failure must skip sends until state is readable."""
    todo_root = tmp_path / "todo"
    _write_thread(todo_root, "scope")
    deps, queried_rooms, sent = _deps(todo_root)
    policy = TodoPokePolicy(quiet_seconds=0)

    assert await scan_todo_pokes(policy, deps) == 1
    real_read_json = todo_poke_module.read_json
    poke_state_path = todo_root / "poke_state.json"
    fail_poke_state_read = True

    def read_with_transient_failure(path: Path) -> dict[str, Any]:
        if fail_poke_state_read and path == poke_state_path:
            msg = "temporary dedup read failure"
            raise OSError(msg)
        return real_read_json(path)

    monkeypatch.setattr(todo_poke_module, "read_json", read_with_transient_failure)

    assert await scan_todo_pokes(policy, deps) == 0
    assert len(sent) == 1
    assert queried_rooms == ["!room:localhost"]

    fail_poke_state_read = False
    assert await scan_todo_pokes(policy, deps) == 0
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_parse_invalid_source_still_prunes_poke_record(tmp_path: Path) -> None:
    """A parse-invalid source is observable state loss, so its obsolete record may be pruned."""
    todo_root = tmp_path / "todo"
    source_path = _write_thread(todo_root, "scope")
    deps, _queried_rooms, _sent = _deps(todo_root)
    policy = TodoPokePolicy(quiet_seconds=0)

    assert await scan_todo_pokes(policy, deps) == 1
    source_path.write_text("{bad json", encoding="utf-8")

    assert await scan_todo_pokes(policy, deps) == 0
    poke_state = json.loads((todo_root / "poke_state.json").read_text(encoding="utf-8"))
    assert poke_state["scopes"] == {}


@pytest.mark.asyncio
async def test_worker_warning_memory_suppresses_repeated_persistent_state_warnings(tmp_path: Path) -> None:
    """One worker warns once per persistent path and error across rereads and scan ticks."""
    todo_root = tmp_path / "todo"
    malformed_path = todo_root / "threads" / "a-malformed" / "todos.json"
    malformed_path.parent.mkdir(parents=True)
    malformed_path.write_text("{bad json", encoding="utf-8")
    invalid_item = _item("invalid")
    invalid_item["title"] = " "
    _write_thread(
        todo_root,
        "b-partial",
        items=[
            invalid_item,
            _item("unsafe", assigned_agent="code agent"),
            _item("ready"),
        ],
    )
    deps, _queried_rooms, _sent = _deps(todo_root)
    seen_warning_keys: set[tuple[str, str]] = set()

    with capture_logs() as logs:
        assert (
            await scan_todo_pokes(
                TodoPokePolicy(quiet_seconds=0),
                deps,
                seen_warning_keys=seen_warning_keys,
            )
            == 1
        )
        assert (
            await scan_todo_pokes(
                TodoPokePolicy(quiet_seconds=0),
                deps,
                seen_warning_keys=seen_warning_keys,
            )
            == 0
        )

    warnings = [log["event"] for log in logs if log["log_level"] == "warning"]
    assert warnings.count("todo_poke_item_skipped") == 1
    assert warnings.count("todo_poke_state_file_skipped") == 1
    assert warnings.count("todo_poke_assignee_skipped") == 1
    assert len(seen_warning_keys) == 3


@pytest.mark.asyncio
async def test_scan_offloads_all_blocking_storage_phases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Snapshot, dedup, pruning, and persistence I/O run off the event loop."""
    todo_root = tmp_path / "todo"
    _write_thread(todo_root, "scope")
    deps, _queried_rooms, _sent = _deps(todo_root)
    real_to_thread = asyncio.to_thread
    offloaded: list[str] = []

    async def track_to_thread(function: Callable[..., object], *args: object, **kwargs: object) -> object:
        offloaded.append(function.__name__)
        return await real_to_thread(function, *args, **kwargs)

    monkeypatch.setattr("mindroom.custom_tools.todo_poke.asyncio.to_thread", track_to_thread)

    assert await scan_todo_pokes(TodoPokePolicy(quiet_seconds=0), deps) == 1
    assert offloaded == [
        "_read_thread_snapshots",
        "_prune_poke_state",
        "_read_poke_state",
        "_persist_poke",
    ]


def test_policy_reads_interval_and_quiet_runtime_env(tmp_path: Path) -> None:
    """Runtime-scoped env values override timing, including zero disabling interval."""
    runtime_paths = replace(
        test_runtime_paths(tmp_path),
        process_env={
            "MINDROOM_TODO_POKE_INTERVAL_SECONDS": "0",
            "MINDROOM_TODO_POKE_QUIET_SECONDS": "12.5",
        },
    )

    policy = todo_poke_policy(runtime_paths)

    assert policy.interval_seconds == 0
    assert policy.quiet_seconds == 12.5
    assert policy.cooldown_seconds == 300
    assert policy.max_pokes_per_scan == 3


def test_policy_rejects_subsecond_enabled_interval(tmp_path: Path) -> None:
    """An enabled interval below one second falls back while subsecond quiet remains valid."""
    runtime_paths = replace(
        test_runtime_paths(tmp_path),
        process_env={
            "MINDROOM_TODO_POKE_INTERVAL_SECONDS": "0.5",
            "MINDROOM_TODO_POKE_QUIET_SECONDS": "0.5",
        },
    )

    policy = todo_poke_policy(runtime_paths)

    assert policy.interval_seconds == 120
    assert policy.quiet_seconds == 0.5


@pytest.mark.parametrize(
    "env_name",
    ["MINDROOM_TODO_POKE_INTERVAL_SECONDS", "MINDROOM_TODO_POKE_QUIET_SECONDS"],
)
@pytest.mark.parametrize("bad_value", ["not-a-number", "-1", "nan", "inf", "-inf"])
def test_policy_rejects_invalid_second_overrides(tmp_path: Path, env_name: str, bad_value: str) -> None:
    """Invalid finite nonnegative-second overrides fall back to policy defaults."""
    runtime_paths = replace(test_runtime_paths(tmp_path), process_env={env_name: bad_value})

    policy = todo_poke_policy(runtime_paths)

    assert policy.interval_seconds == 120
    assert policy.quiet_seconds == 300


@pytest.mark.asyncio
async def test_worker_sleeps_first_continues_after_failure_and_stops(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The loop sleeps first, survives a failed scan, and stops without waiting out the interval."""
    scan_continued = asyncio.Event()
    attempts = 0

    worker: TodoPokeWorker | None = None

    async def scan_side_effect(*_args: object, **_kwargs: object) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            msg = "scan failed"
            raise RuntimeError(msg)
        assert worker is not None
        worker.stop()
        scan_continued.set()

    scan = AsyncMock(side_effect=scan_side_effect)
    monkeypatch.setattr("mindroom.custom_tools.todo_poke.scan_todo_pokes", scan)
    deps, _queries, _sent = _deps(tmp_path / "todo")
    worker = TodoPokeWorker(policy=TodoPokePolicy(interval_seconds=0.01), deps=deps)

    task = asyncio.create_task(worker.run())
    await asyncio.sleep(0)
    scan.assert_not_awaited()
    await asyncio.wait_for(scan_continued.wait(), timeout=1)
    await asyncio.wait_for(task, timeout=1)

    assert scan.await_count == 2
    assert scan.await_args_list[0].kwargs["session_poke_records"] is worker._session_poke_records
    assert scan.await_args_list[1].kwargs["session_poke_records"] is worker._session_poke_records
    assert scan.await_args_list[0].kwargs["seen_warning_keys"] is worker._seen_warning_keys
    assert scan.await_args_list[1].kwargs["seen_warning_keys"] is worker._seen_warning_keys


@pytest.mark.asyncio
@pytest.mark.parametrize("first_scan_busy", [False, True], ids=["idle", "busy-and-in-cooldown"])
async def test_legacy_poke_adopts_current_work_and_keeps_delivery_boundary(
    tmp_path: Path,
    first_scan_busy: bool,
) -> None:
    """Migrate exact matches before eligibility, ignoring later todo churn and pre-delivery backfill."""
    items = [
        _item("ready", priority="high"),
        _item("later", depends_on=["ready"]),
        _item("finished", status="done"),
    ]
    _write_thread(tmp_path, "scope", items=items)
    key = '["code","!room:localhost","$thread"]'
    old_hash = "c02adae40d4e81ecd90cb4ada2cdd4ec398728657a84c5c12a9c82dded4d84e8"
    old_record = {
        "last_poked_at": _NOW.timestamp(),
        "last_fingerprint": old_hash,
        "unchanged_repoke_count": 3,
    }
    state_path = tmp_path / "poke_state.json"
    state_path.write_text(json.dumps({"scopes": {key: old_record}}), encoding="utf-8")

    now = _NOW + (timedelta(seconds=1) if first_scan_busy else timedelta(hours=3))
    idle_check = Mock(return_value=not first_scan_busy)
    deps, rooms, sent = _deps(tmp_path, clock=lambda: now, idle_check=idle_check)
    ts = int(_NOW.timestamp() * 1000)
    activity_query = AsyncMock(return_value=ThreadHumanActivity((ts - 2000, "$old")))
    deps = replace(deps, thread_activity_query=activity_query)
    policy = TodoPokePolicy()

    assert await scan_todo_pokes(policy, deps) == 0
    assert rooms == []
    if first_scan_busy:
        activity_query.assert_not_awaited()
    upgraded = json.loads(state_path.read_bytes())["scopes"][key]
    assert upgraded["last_fingerprint"] != old_hash
    assert upgraded == {
        "last_poked_at": old_record["last_poked_at"],
        "last_delivered_at": old_record["last_poked_at"],
        "last_fingerprint": upgraded["last_fingerprint"],
        "last_poke_event_id": None,
        "last_human_cursor": None,
    }

    now = _NOW + timedelta(hours=3)
    idle_check.return_value = True
    unrelated = _item("unrelated", assigned_agent="reviewer", depends_on=["ready"])
    items.append(unrelated)
    for status in ("open", "cancelled"):
        unrelated["status"] = status
        _write_thread(tmp_path, "scope", items=items)
        assert await scan_todo_pokes(policy, deps) == 0

    activity_query.return_value = ThreadHumanActivity((ts - 1000, "$repaired"))
    assert await scan_todo_pokes(policy, deps) == 0
    assert rooms == []
    assert json.loads(state_path.read_bytes()) == {"scopes": {key: upgraded}}

    activity_query.return_value = ThreadHumanActivity((ts + 1, "$new"))
    assert await scan_todo_pokes(policy, deps) == 1
    scopes = json.loads(state_path.read_bytes())["scopes"]
    assert list(scopes) == [key]
    assert scopes[key] == {
        "last_poked_at": deps.clock().timestamp(),
        "last_delivered_at": deps.clock().timestamp(),
        "last_fingerprint": upgraded["last_fingerprint"],
        "last_poke_event_id": "$event-1",
        "last_human_cursor": [ts + 1, "$new"],
    }
    now += timedelta(hours=3)
    assert await scan_todo_pokes(policy, deps) == 0
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_legacy_failed_send_keeps_undelivered_work_eligible(tmp_path: Path) -> None:
    """A failed pre-upgrade attempt can be newer than an actionable item it never delivered."""
    a = _item("a")
    _write_thread(tmp_path, "scope", items=[a])
    key = '["code","!room:localhost","$thread"]'
    state_path = tmp_path / "poke_state.json"
    record = {
        # v2026.12.85's fingerprint for A alone, before B was added to the same scope.
        "last_fingerprint": "9779a81cec38477e3cbf40ef3cf9ea38852c8baba96586085ab914b5f3835a31",
        "last_poked_at": _NOW.timestamp(),
        "unchanged_repoke_count": 0,
    }
    state = {"scopes": {key: record}}
    state_path.write_text(json.dumps(state), encoding="utf-8")

    policy = TodoPokePolicy()
    added_at = _NOW + timedelta(minutes=1)
    _write_thread(tmp_path, "scope", items=[a, _item("b", updated_at=added_at)])
    failed_at = added_at + timedelta(seconds=policy.quiet_seconds)
    record["last_poked_at"] = failed_at.timestamp()
    state_path.write_text(json.dumps(state), encoding="utf-8")

    now = failed_at + timedelta(seconds=policy.cooldown_seconds - 1)
    deps, _, sent = _deps(tmp_path, clock=lambda: now)
    assert await scan_todo_pokes(policy, deps) == 0
    assert json.loads(state_path.read_bytes()) == state

    now += timedelta(seconds=1)
    assert await scan_todo_pokes(policy, deps) == 1
    body = sent[0][1]
    assert "`a`" in body
    assert "`b`" in body
    delivered = json.loads(state_path.read_bytes())["scopes"][key]
    assert delivered["last_fingerprint"] != record["last_fingerprint"]
    assert delivered["last_delivered_at"] == now.timestamp()


@pytest.mark.asyncio
async def test_legacy_poke_leaves_newer_actionable_work_eligible(tmp_path: Path) -> None:
    """A failed send for newer work does not let legacy migration swallow the same worker's retry."""
    updated_at = _NOW + timedelta(minutes=1)
    _write_thread(tmp_path, "scope", items=[_item("revised", updated_at=updated_at)])
    key = '["code","!room:localhost","$thread"]'
    state_path = tmp_path / "poke_state.json"
    legacy = {"last_poked_at": _NOW.timestamp(), "last_fingerprint": "old-hash", "unchanged_repoke_count": 3}
    state_path.write_text(json.dumps({"scopes": {key: legacy}}), encoding="utf-8")
    policy = TodoPokePolicy(quiet_seconds=300, cooldown_seconds=300)
    now = _NOW + timedelta(seconds=policy.cooldown_seconds)
    deps, rooms, sent = _deps(tmp_path, clock=lambda: now, send_results=[None, "$event-recovered"])
    remembered_pokes: dict[str, todo_poke_module._PokeRecord] = {}

    assert await scan_todo_pokes(policy, deps, session_poke_records=remembered_pokes) == 0
    assert rooms == []
    assert json.loads(state_path.read_bytes()) == {"scopes": {key: legacy}}

    now = updated_at + timedelta(seconds=policy.quiet_seconds)
    assert await scan_todo_pokes(policy, deps, session_poke_records=remembered_pokes) == 0
    assert len(sent) == 1
    failed = json.loads(state_path.read_bytes())["scopes"][key]
    assert failed["last_poked_at"] == now.timestamp()
    assert failed["last_delivered_at"] == legacy["last_poked_at"]
    assert failed["last_fingerprint"] == legacy["last_fingerprint"]
    assert not remembered_pokes[key].is_legacy

    assert await scan_todo_pokes(policy, deps, session_poke_records=remembered_pokes) == 0
    assert len(sent) == 1
    now += timedelta(seconds=policy.cooldown_seconds)
    assert await scan_todo_pokes(policy, deps, session_poke_records=remembered_pokes) == 1
    assert len(sent) == 2
    assert "`revised`" in sent[-1][1]
    delivered = json.loads(state_path.read_bytes())["scopes"][key]
    assert delivered["last_fingerprint"] != legacy["last_fingerprint"]
    assert delivered["last_delivered_at"] == now.timestamp()
    assert delivered["last_poke_event_id"] == "$event-recovered"


@pytest.mark.asyncio
async def test_legacy_poke_leaves_newly_unblocked_work_eligible(tmp_path: Path) -> None:
    """Finishing an old poke's prerequisite exposes its dependent and carries the prerequisite's denials."""
    prerequisite = _item("prerequisite")
    dependent = _item("dependent", depends_on=["prerequisite"])
    _write_thread(tmp_path, "scope", items=[prerequisite, dependent])
    key = '["code","!room:localhost","$thread"]'
    old_hash = "70f8567696ff5c81bf28b1cecde294c7b7ae6cdfef7d9489f228f89fe02087ef"
    (tmp_path / "poke_state.json").write_text(
        json.dumps({"scopes": {key: {"last_poked_at": _NOW.timestamp(), "last_fingerprint": old_hash}}}),
        encoding="utf-8",
    )
    now = _NOW + timedelta(minutes=5)
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY}))
    prerequisite.update(status="done", updated_at=now.isoformat(), turn_restrictions=restrictions.to_dict())
    _write_thread(tmp_path, "scope", items=[prerequisite, dependent])
    deps, _, sent = _deps(tmp_path, clock=lambda: now)
    sender = AsyncMock(wraps=deps.sender)

    assert await scan_todo_pokes(TodoPokePolicy(), replace(deps, sender=sender)) == 1
    assert "`dependent`" in sent[0][1]
    assert "`prerequisite`" not in sent[0][1]
    assert sender.await_args.args[-1] == restrictions
