"""Tests for the thread workflow groups that matrix_room shares with MindRoom Chat."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import nio
import pytest
from structlog.testing import capture_logs

from mindroom.config.main import Config
from mindroom.constants import TURN_RESTRICTIONS_KEY
from mindroom.event_sources import EventSourceRegistry
from mindroom.external_triggers.store import ExternalTriggerStore
from mindroom.matrix.event_types import BACKGROUND_JOBS_EVENT_TYPE
from mindroom.matrix.state import MatrixState
from mindroom.reactive_triggers.store import ReactiveTriggerStore, reactive_trigger_db_path
from mindroom.scheduling.tasks import CronSchedule, ScheduledWorkflow
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE
from mindroom.thread_workflow import (
    _classify_thread_workflow,
    active_room_thread_trigger_counts,
    latest_reply_question_ts,
    room_thread_facts,
    thread_workflow,
)
from tests.event_source_fakes import FakeEventSource, owner_only_room_check
from tests.matrix_state_helpers import save_matrix_state
from tests.scheduling_helpers import (
    SCHEDULE_WRITER_ID,
    mixed_schedule_observation_events,
    schedule_runtime_paths,
    scheduled_task_state_event,
)
from tests.trigger_store_helpers import (
    external_room_trigger,
    reactive_room_trigger,
    registered_room_trigger,
    save_external_triggers,
)

_CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "thread-workflow-cases.json").read_text(encoding="utf-8"),
)["cases"]


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case["name"])
def test_shared_workflow_case(case: dict[str, Any]) -> None:
    """Each shared case classifies as MindRoom Chat classifies it."""
    assert _classify_thread_workflow(case["status"], case["now"]) == case["expected"]


def _ms(year: int, month: int = 1, day: int = 1) -> int:
    return int(datetime(year, month, day, tzinfo=UTC).timestamp() * 1000)


_NOW = _ms(2026, 6, 1)


def _tag_record(data: dict[str, object] | None = None) -> dict[str, object]:
    return {"set_by": "@user:server", "set_at": "2026-01-01T00:00:00+00:00", "data": data or {}}


def _tag(thread_id: str, tag: str, content: object = None) -> dict[str, Any]:
    return {
        "type": THREAD_TAGS_EVENT_TYPE,
        "state_key": json.dumps([thread_id, tag], separators=(",", ":")),
        "sender": "@user:server",
        "content": _tag_record() if content is None else content,
    }


def _legacy_tags(thread_id: str, tags: dict[str, object]) -> dict[str, Any]:
    return {
        "type": THREAD_TAGS_EVENT_TYPE,
        "state_key": thread_id,
        "sender": "@user:server",
        "content": {"tags": tags},
    }


def _task(task_id: str, *, thread_id: str, status: str = "pending", **workflow: Any) -> dict[str, Any]:  # noqa: ANN401
    workflow.setdefault("schedule_type", "once")
    workflow.setdefault("room_id", "!test:server")
    scheduled = ScheduledWorkflow(
        message="m",
        description="d",
        created_by="@user:server",
        thread_id=thread_id,
        **workflow,
    )
    return scheduled_task_state_event(task_id, {"workflow": scheduled.model_dump_json(), "status": status})


def _job(job_id: str, thread_id: str | None, status: str = "running") -> dict[str, object]:
    return {
        "job_id": job_id,
        "thread_id": thread_id,
        "kind": "tool",
        "tool": "shell",
        "status": status,
        "started_at": "2026-06-01T00:00:00Z",
    }


def _jobs(jobs: object, *, sender: str = SCHEDULE_WRITER_ID, state_key: str | None = None) -> dict[str, Any]:
    return {
        "type": BACKGROUND_JOBS_EVENT_TYPE,
        "state_key": state_key or sender,
        "sender": sender,
        "content": {"jobs": jobs, "total": 1},
    }


def _member(user_id: str, membership: str = "join") -> dict[str, Any]:
    return {"type": "m.room.member", "state_key": user_id, "sender": user_id, "content": {"membership": membership}}


def _facts(tmp_path: Path, events: list[Any]) -> dict[str, dict[str, Any]]:
    state = nio.RoomGetStateResponse(events=events, room_id="!test:server")
    return room_thread_facts("!test:server", state, schedule_runtime_paths(tmp_path), {SCHEDULE_WRITER_ID}, _NOW)


def test_room_thread_facts_reads_tags_tasks_and_jobs(tmp_path: Path) -> None:
    """Resolved and snoozed tags, pending tasks and jobs a joined bot published become classifier inputs."""
    events = [
        _member(SCHEDULE_WRITER_ID),
        _tag("$resolved", "resolved"),
        _tag("$snoozed", "snoozed", _tag_record({"until": "2999-01-01T00:00:00+00:00"})),
        _task("s1_t100000000000000_628b49d96dcde97a", thread_id="$later", execute_at=datetime(2999, 1, 1, tzinfo=UTC)),
        _task(
            "s1_t200000000000000_c44474038d459e40",
            thread_id="$later",
            schedule_type="cron",
            cron_schedule=CronSchedule(minute="0"),
        ),
        _task("s1_t300000000000000_cece8a9cecfb6c7e", thread_id="$soon", execute_at=datetime(2999, 1, 1, tzinfo=UTC)),
        _task("s1_t400000000000000_a2f1a68a3cf7bab1", thread_id="$soon", execute_at=datetime(2998, 1, 1, tzinfo=UTC)),
        _jobs([_job("j1", "$job"), _job("j2", "$approval", "awaiting_approval"), _job("j3", None)]),
    ]
    assert _facts(tmp_path, events) == {
        "$resolved": {"is_resolved": True},
        "$snoozed": {"snoozed_until_ts": _ms(2999)},
        "$later": {"scheduled_task_count": 2},
        "$soon": {"scheduled_task_count": 2, "next_scheduled_ts": _ms(2998)},
        "$job": {"has_background_job": True},
        "$approval": {"has_background_approval": True},
    }


@pytest.mark.parametrize(
    ("statuses", "replying", "expected"),
    [
        ([("running", True)], False, {"workflow": "needs_you", "why": "your_turn"}),
        ([("running", True), ("running", False)], False, {"workflow": "working"}),
        ([("awaiting_approval", True)], False, {"workflow": "needs_you", "why": "approval"}),
        ([("running", True)], True, {"workflow": "working"}),
        ([("running", False)], False, {"workflow": "working"}),
    ],
)
def test_service_jobs_in_raw_room_state(
    tmp_path: Path,
    statuses: list[tuple[str, bool]],
    *,
    replying: bool,
    expected: dict[str, str],
) -> None:
    """Only approvals and ordinary work affect thread facts; streaming is independent of services."""
    rows = [
        _job(f"job{i}", "$thread", status) | ({"service": True} if service else {})
        for i, (status, service) in enumerate(statuses)
    ]
    facts = _facts(tmp_path, [_member(SCHEDULE_WRITER_ID), _jobs(rows)]).get("$thread", {})
    assert thread_workflow(facts, now=_NOW, replying=replying) == expected


@pytest.mark.parametrize(("pinned", "expected"), [(["$t"], {}), ([], {"$t": {"is_resolved": True}})])
def test_room_thread_facts_treats_a_pinned_root_as_open(
    tmp_path: Path,
    pinned: list[str],
    expected: dict[str, dict[str, Any]],
) -> None:
    """Pinning a resolved root reopens it, as in the client; unpinning resolves it again."""
    pins = {"type": "m.room.pinned_events", "state_key": "", "sender": "@user:server", "content": {"pinned": pinned}}
    assert _facts(tmp_path, [_tag("$t", "resolved"), pins]) == expected


def test_room_thread_facts_reads_legacy_tags_under_per_tag_events(tmp_path: Path) -> None:
    """A thread's legacy tags event counts unless a per-tag event overrides it or removes the tag."""
    snooze = _tag_record({"until": "2999-01-01T00:00:00+00:00"})
    events = [
        _legacy_tags("$old", {"resolved": _tag_record(), "snoozed": snooze}),
        _legacy_tags("$both", {"resolved": _tag_record(), "snoozed": snooze}),
        _tag("$both", "resolved"),
        _tag("$both", "snoozed", {}),
        _legacy_tags("$draft", {"resolved": _tag_record()}),
        _tag("$draft", "resolved", {TURN_RESTRICTIONS_KEY: {"denied": [], "no_tools": True}}),
        _tag("$broken", "resolved", {"set_by": 5}),
        _legacy_tags("$broken", {"resolved": _tag_record()}),
        _legacy_tags("$bad_marker", {"resolved": _tag_record()}),
        _tag("$bad_marker", "resolved", {TURN_RESTRICTIONS_KEY: {"denied": [], "no_tools": 1}}),
    ]
    assert _facts(tmp_path, events) == {
        "$old": {"is_resolved": True, "snoozed_until_ts": _ms(2999)},
        "$both": {"is_resolved": True},
        "$broken": {"is_resolved": True},
        "$bad_marker": {"is_resolved": True},
    }


def test_room_thread_facts_ignores_state_it_cannot_trust(tmp_path: Path) -> None:
    """Malformed, finished, past and foreign records contribute nothing, and the healthy ones still count."""
    events = [
        "not an event",
        _member(SCHEDULE_WRITER_ID),
        _member("@mindroom_gone:server", "leave"),
        _member("@mindroom_other:server"),
        _tag("$empty", "resolved", {}),
        _tag("$soon", "snoozed", _tag_record({"until": "soon"})),
        {**_tag("$listkey", "resolved"), "state_key": ["$listkey", "resolved"]},
        _task("s1_t100000000000000_628b49d96dcde97a", thread_id="$past", execute_at=datetime(2000, 1, 1, tzinfo=UTC)),
        _task("s1_t200000000000000_c44474038d459e40", thread_id="$new", new_thread=True),
        _task("s1_t300000000000000_cece8a9cecfb6c7e", thread_id="$cancelled", status="cancelled"),
        {**_task("s1_t400000000000000_a2f1a68a3cf7bab1", thread_id="$foreign"), "sender": "@mallory:server"},
        scheduled_task_state_event("s1_t500000000000000_f413e43d74f81787", {"workflow": "[1, 2]", "status": "pending"}),
        _task(
            "s1_t600000000000000_8a37b83c96f1aa17",
            thread_id="$healthy",
            schedule_type="cron",
            cron_schedule=CronSchedule(minute="0"),
        ),
        _jobs([_job("j1", "$mallory")], sender="@mallory:server"),
        _jobs([_job("j2", "$other")], state_key="@user:server"),
        _jobs([_job("j3", "$gone")], sender="@mindroom_gone:server"),
        _jobs("none", sender="@mindroom_other:server"),
        _jobs([{"job_id": "j4", "thread_id": "$incomplete"}, _job("j5", "$job")]),
    ]
    state = nio.RoomGetStateResponse(events=events, room_id="!test:server")
    bot_ids = {SCHEDULE_WRITER_ID, "@mindroom_gone:server", "@mindroom_other:server"}
    facts = room_thread_facts("!test:server", state, schedule_runtime_paths(tmp_path), bot_ids, _NOW)
    assert facts == {"$healthy": {"scheduled_task_count": 1}, "$job": {"has_background_job": True}}


def test_schedule_facts_keep_unresolved_sources_but_not_residuals(tmp_path: Path) -> None:
    """An unresolved legacy schedule still places its thread in Later."""
    room_id = "!test:server"
    state = nio.RoomGetStateResponse(mixed_schedule_observation_events(room_id), room_id)
    facts = room_thread_facts(room_id, state, schedule_runtime_paths(tmp_path), {SCHEDULE_WRITER_ID}, _NOW)
    assert {thread: values["scheduled_task_count"] for thread, values in facts.items()} == {
        "$old-open": 1,
        "$edited": 1,
    }


@pytest.mark.asyncio
async def test_active_trigger_counts_include_only_live_thread_destinations(tmp_path: Path) -> None:
    """Only live fixed thread destinations count, including persisted room keys and aliases."""
    room_id = "!test:server"
    paths = schedule_runtime_paths(tmp_path)
    matrix_state = MatrixState.load(paths)
    matrix_state.add_room("study", room_id, "#study:server", "Study")
    save_matrix_state(matrix_state, paths)
    store = ReactiveTriggerStore(paths)
    seconds = _NOW / 1000
    for record in (
        reactive_room_trigger("direct", room_id, "$both"),
        reactive_room_trigger("by_key", "study", "$both", expires_at=seconds + 0.001),
        reactive_room_trigger("expired", room_id, "$expired", expires_at=seconds - 1),
        reactive_room_trigger("boundary", room_id, "$at_boundary", expires_at=seconds),
        reactive_room_trigger("disabled", room_id, "$disabled", enabled=False),
        reactive_room_trigger("disabled_reason", room_id, "$disabled_reason", disabled_reason="pr_closed"),
        reactive_room_trigger("watch_only", room_id, None, watch_thread="$watched"),
        reactive_room_trigger("new_thread", room_id, None, new_thread=True),
        reactive_room_trigger("origin", room_id, "origin"),
        reactive_room_trigger("other", "!other:server", "$elsewhere"),
    ):
        store.create_trigger(record)
    save_external_triggers(
        paths,
        external_room_trigger("by_alias", "#study:server", "$both"),
        external_room_trigger("soon", room_id, "$callback", expires_at=_NOW // 1000 + 1),
        external_room_trigger("boundary", room_id, "$at_boundary", expires_at=_NOW // 1000),
        external_room_trigger("disabled", room_id, "$disabled", enabled=False),
        external_room_trigger("room_mode", room_id, None),
        external_room_trigger("other", "!other:server", "$elsewhere"),
    )
    state = nio.RoomGetStateResponse(events=[], room_id=room_id)
    config = Config()
    counts = await active_room_thread_trigger_counts(room_id, state, config, paths, _NOW)
    assert counts == {"$both": 3, "$callback": 1}
    supplied_counts = {**counts, "$zero": 0, "$negative": -1}
    assert room_thread_facts(room_id, state, paths, set(), _NOW, active_trigger_counts=supplied_counts) == {
        "$both": {"active_trigger_count": 3},
        "$callback": {"active_trigger_count": 1},
    }
    assert room_thread_facts(room_id, state, paths, set(), _NOW, active_trigger_counts=None) == {}
    # A fractional reactive expiry must not be kept alive by flooring the clock as for external triggers.
    later_counts = await active_room_thread_trigger_counts(room_id, state, config, paths, _NOW + 1)
    assert later_counts == {"$both": 2, "$callback": 1}


@pytest.mark.asyncio
async def test_active_trigger_counts_do_not_create_missing_stores(tmp_path: Path) -> None:
    """Neither a primary read nor one without control state initializes any trigger files or locks."""
    paths = schedule_runtime_paths(tmp_path)
    root = paths.control_state_root
    assert root is not None
    room_id = "!test:server"
    state = nio.RoomGetStateResponse(events=[], room_id=room_id)
    config = Config()

    assert await active_room_thread_trigger_counts(room_id, state, config, paths, _NOW) == {}
    worker_paths = replace(paths, control_state_root=None)
    assert await active_room_thread_trigger_counts(room_id, state, config, worker_paths, _NOW) == {}
    assert not reactive_trigger_db_path(root).exists()
    assert not (root / "external_triggers").exists()

    # Even an existing directory must not acquire a lock file if records are absent.
    (root / "external_triggers").mkdir(parents=True)
    assert await active_room_thread_trigger_counts(room_id, state, config, paths, _NOW) == {}
    assert list((root / "external_triggers").iterdir()) == []


@pytest.mark.asyncio
async def test_active_trigger_counts_hide_private_registered_triggers_from_other_members(tmp_path: Path) -> None:
    """Persisted and current source privacy both protect the trigger's workflow effect."""
    room_id, owner, other = "!test:server", "@user:server", "@other:server"
    state = nio.RoomGetStateResponse(events=[_member(owner), _member(other)], room_id=room_id)
    paths = schedule_runtime_paths(tmp_path)
    config = Config()
    registry = EventSourceRegistry(lambda: config, AsyncMock())
    registry.register(FakeEventSource("public"))
    registry.register(FakeEventSource("private", private_room_only=True))
    store = ReactiveTriggerStore(paths)
    for trigger_id, source_id, private in (
        ("public", "public", False),
        ("stored_private", "public", True),
        ("registry_private", "private", False),
    ):
        store.create_trigger(
            registered_room_trigger(
                trigger_id,
                source_id,
                room_id,
                f"${trigger_id}",
                owner_user_id=owner,
                private_room_only=private,
            ),
        )

    assert await active_room_thread_trigger_counts(room_id, state, config, paths, _NOW) == {}
    for viewer, visible, expected_label in (
        (owner, ("$public", "$stored_private", "$registry_private"), {"workflow": "later"}),
        (other, ("$public",), {"workflow": "needs_you", "why": "your_turn"}),
    ):
        counts = await active_room_thread_trigger_counts(
            room_id,
            state,
            config,
            paths,
            _NOW,
            requester_ids={viewer},
            event_sources=registry,
        )
        assert counts == dict.fromkeys(visible, 1)
        facts = room_thread_facts(room_id, state, paths, set(), _NOW, active_trigger_counts=counts)
        assert thread_workflow(facts.get("$stored_private", {}), now=_NOW, replying=False) == expected_label


@pytest.mark.asyncio
async def test_paused_registered_trigger_is_not_counted_for_owner(tmp_path: Path) -> None:
    """An owner-only access check uses the fetched room state and excludes the trigger from workflow facts."""
    room_id, owner, other = "!test:server", "@user:server", "@other:server"
    state = nio.RoomGetStateResponse(events=[_member(owner), _member(other)], room_id=room_id)
    paths = schedule_runtime_paths(tmp_path)
    config = Config()
    registry = EventSourceRegistry(lambda: config, AsyncMock())
    source = FakeEventSource("paused", delivery_check=owner_only_room_check)
    registry.register(source)
    rule = registered_room_trigger("paused", "paused", room_id, "$t", owner_user_id=owner)
    ReactiveTriggerStore(paths).create_trigger(rule)

    counts = await active_room_thread_trigger_counts(
        room_id,
        state,
        config,
        paths,
        _NOW,
        requester_ids={owner},
        event_sources=registry,
    )
    assert counts == {}
    (ctx,) = source.delivery_contexts
    assert ctx.target_room_id == room_id
    assert ctx.target_agent == "general"
    assert ctx.target_room_state is not None
    assert ctx.target_room_state.present_user_ids() == {owner, other}
    assert ctx.credentials_manager is not None
    assert room_thread_facts(room_id, state, paths, set(), _NOW, active_trigger_counts=counts) == {}


@pytest.mark.parametrize("corrupt_store", ["reactive", "external"])
@pytest.mark.asyncio
async def test_active_trigger_counts_skip_a_corrupt_store(tmp_path: Path, corrupt_store: str) -> None:
    """A broken store logs once without losing state facts or the healthy store's triggers."""
    paths = schedule_runtime_paths(tmp_path)
    root = paths.control_state_root
    assert root is not None
    room_id = "!test:server"
    if corrupt_store == "reactive":
        save_external_triggers(paths, external_room_trigger("healthy", room_id, "$healthy"))
        file = reactive_trigger_db_path(root)
    else:
        ReactiveTriggerStore(paths).create_trigger(reactive_room_trigger("healthy", room_id, "$healthy"))
        file = ExternalTriggerStore(paths).store_path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("not a trigger store", encoding="utf-8")
    state = nio.RoomGetStateResponse(events=[_tag("$done", "resolved")], room_id=room_id)

    with capture_logs() as logs:
        counts = await active_room_thread_trigger_counts(room_id, state, Config(), paths, _NOW)
    assert counts == {"$healthy": 1}
    assert room_thread_facts(room_id, state, paths, set(), _NOW, active_trigger_counts=counts) == {
        "$done": {"is_resolved": True},
        "$healthy": {"active_trigger_count": 1},
    }
    assert [(log["event"], log["log_level"]) for log in logs] == [
        (f"thread_workflow_{corrupt_store}_triggers_unreadable", "warning"),
    ]


_QUESTION_WAITS_MS = 7 * 24 * 3600 * 1000
_NEEDS_APPROVAL = {"workflow": "needs_you", "why": "approval"}
_NEEDS_ANSWER = {"workflow": "needs_you", "why": "question"}


@pytest.mark.parametrize(
    ("facts", "kwargs", "expected"),
    [
        ({"is_resolved": True}, {"pending_approval": True}, {"workflow": "done"}),
        ({"is_resolved": True}, {"question_ts": 6000}, {"workflow": "done"}),
        ({}, {"pending_approval": True}, _NEEDS_APPROVAL),
        ({}, {"question_ts": 10_000 - _QUESTION_WAITS_MS}, {"workflow": "needs_you", "why": "your_turn"}),
        ({}, {"question_ts": 10_001 - _QUESTION_WAITS_MS}, _NEEDS_ANSWER),
        ({"scheduled_task_count": 2, "next_scheduled_ts": 20_000}, {}, {"workflow": "later", "back_at": 20_000}),
        ({"scheduled_task_count": 2}, {}, {"workflow": "later"}),
        ({"has_background_job": True}, {}, {"workflow": "working"}),
        ({}, {"replying": True}, {"workflow": "working"}),
        ({"snoozed_until_ts": 20_000}, {"replying": True}, {"workflow": "working"}),
        ({"snoozed_until_ts": 20_000, "has_background_job": True}, {}, {"workflow": "working"}),
        ({"snoozed_until_ts": 20_000, "has_background_approval": True}, {}, _NEEDS_APPROVAL),
        ({"has_background_approval": True}, {"replying": True}, _NEEDS_APPROVAL),
    ],
)
def test_thread_workflow_uses_status_and_question_age(
    facts: dict[str, Any],
    kwargs: dict[str, Any],
    expected: dict[str, object],
) -> None:
    """Thread facts, foreground approvals and question age determine the workflow."""
    assert thread_workflow(facts, now=10_000, **{"replying": False, **kwargs}) == expected


_BOT = "@mindroom_general:localhost"
# As the writer keys options: by the reaction that answers, and by its number as a typed alias.
_PROMPT = {
    "io.mindroom.interactive": {
        "question_text": "Pick one",
        "options": {"👍": "a", "1": "a"},
        "option_labels": {"👍": "A", "1": "A"},
    },
}
_NUMBERS_ONLY = {"io.mindroom.interactive": {"question_text": "Pick one", "options": {"1": "a"}}}


def _reply(
    content: dict[str, object],
    *,
    sender: object = _BOT,
    edit: dict[str, object] | None = None,
) -> dict[str, object]:
    reply: dict[str, object] = {"sender": sender, "origin_server_ts": 100, "content": {"body": "x", **content}}
    if edit is not None:
        reply["unsigned"] = {"m.relations": {"m.replace": edit}}
    return {"io.mindroom.latest_reply": reply}


def _edit(new_content: dict[str, object], *, sender: str = _BOT) -> dict[str, object]:
    return {"sender": sender, "origin_server_ts": 200, "content": {"m.new_content": {"body": "x", **new_content}}}


@pytest.mark.parametrize(
    ("thread_metadata", "expected"),
    [
        pytest.param(_reply(_PROMPT), 100, id="question in the reply"),
        pytest.param(_reply({}, edit=_edit(_PROMPT)), 200, id="question added by the newest edit"),
        pytest.param(_reply(_PROMPT, edit=_edit({})), 200, id="edit keeps the original's question"),
        pytest.param(_reply(_PROMPT, edit={"sender": _BOT, "content": "x"}), 100, id="malformed edit"),
        pytest.param(
            _reply(_PROMPT, edit={"sender": _BOT, "origin_server_ts": 200, "content": {"m.new_content": "x"}}),
            100,
            id="edit whose new content is not an object",
        ),
        pytest.param(_reply({}, edit=_edit(_PROMPT, sender="@mallory:localhost")), None, id="someone else's edit"),
        pytest.param(_reply(_PROMPT, sender="@user:localhost"), None, id="reply from a person"),
        pytest.param(_reply(_PROMPT, sender=["@x:localhost"]), None, id="sender is not a string"),
        pytest.param(_reply(_NUMBERS_ONLY), None, id="no option to react with"),
        pytest.param(_reply({"io.mindroom.interactive": {"options": {"👍": "a"}}}), None, id="no question text"),
        pytest.param({"count": 3}, None, id="no bundle"),
    ],
)
def test_latest_reply_question_ts(thread_metadata: dict[str, Any], expected: int | None) -> None:
    """A question counts when the bundled newest reply, as its newest own edit shows it, asks one the client shows."""
    assert latest_reply_question_ts(thread_metadata, {_BOT}) == expected


@pytest.mark.parametrize(
    ("asker", "expected"),
    [
        pytest.param("@alice:localhost", 100, id="asks the requester"),
        pytest.param("@bob:localhost", None, id="asks another person"),
        pytest.param(_BOT, 100, id="acting requester is an agent"),
    ],
)
def test_latest_reply_question_ts_skips_a_question_to_someone_else(asker: str, expected: int | None) -> None:
    """A question whose reply acts for another person waits on that person, not on the thread's starter."""
    metadata = _reply({**_PROMPT, "com.mindroom.acting_requester": asker})
    assert latest_reply_question_ts(metadata, {_BOT}, {"@alice:localhost"}) == expected
    # A streamed reply: the placeholder has neither, its edit carries the question and the acting requester.
    streamed = _reply({}, edit=_edit({**_PROMPT, "com.mindroom.acting_requester": asker}))
    assert latest_reply_question_ts(streamed, {_BOT}, {"@alice:localhost"}) == (None if expected is None else 200)
