"""Durability and validation of source turns retained by background jobs."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

import pytest

from mindroom.dispatch_source import MESSAGE_SOURCE_KIND, SCHEDULED_SOURCE_KIND, SILENT_SCHEDULE_SOURCE_KIND
from mindroom.event_journal.tool_jobs import SOURCE_TURN_KEY
from mindroom.orchestration.tool_job_runtime import _continues
from mindroom.tool_jobs.conversation import current_source_turn, restored_job_context
from mindroom.tool_jobs.runtime import (
    JOB_TURN_RESTRICTIONS_KEY,
    BackgroundJob,
    BackgroundOutcome,
    JobSpec,
    job_turn_restrictions,
)
from mindroom.tool_jobs.runtime import saved_jobs as readable_saved_jobs
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_origin import TurnIntent
from mindroom.turn_restrictions import (
    _MALFORMED_TURN_RESTRICTIONS,
    AUTOMATION_WRITE_CAPABILITY,
    SCRIPT_CHECK_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.delegation_helpers import _delegate_runtime_context, _runtime_paths
from tests.tool_job_helpers import (
    delegating_config,
    intercept_job_saves,
    job_owner,
    saved_jobs,
    start_job,
    tool_job_runtime,
    write_saved_job,
)

if TYPE_CHECKING:
    from pathlib import Path

_SOURCE = {
    "automation_origin": "job_follow_up",
    "hook_source": "filter",
    "correlation_id": "workflow:abc",
    "turn_id": "original-turn",
    "message_received_depth": 3,
}
_DEFAULT_SOURCE = dict.fromkeys(_SOURCE) | {"message_received_depth": 0}
_PARTIAL_SOURCE = {name: value for name, value in _SOURCE.items() if name != "automation_origin"}
_LEGACY_WATCH_SOURCE = _SOURCE | {"hook_source": "event_source:slack", "automation_origin": None}
_LEGACY_GITHUB_WATCH_SOURCE = _LEGACY_WATCH_SOURCE | {"hook_source": "event_source:github:gh"}
_AUTOMATION = TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY}))
_SLACK = TurnRestrictions(denied=frozenset({SLACK_WRITE_CAPABILITY}))
_BOTH = TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY}))
_SCOPED = replace(
    _AUTOMATION,
    github_pr_scope=GitHubPRScope(
        source_id="gh",
        requester_id="@user:localhost",
        agent_name="general",
        room_id="!room:localhost",
        thread_id="$thread",
        allowed_repos_digest="a" * 64,
    ),
)


def test_current_source_turn(tmp_path: Path) -> None:
    """Capture only the source-turn fields, never the rest of the bound context."""
    context = replace(_delegate_runtime_context(delegating_config(), _runtime_paths(tmp_path)), **_SOURCE)
    assert current_source_turn() is None
    with tool_runtime_context(context):
        assert current_source_turn() == _SOURCE


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        _SOURCE | {"automation_origin": True},
        _SOURCE | {"hook_source": 1},
        _SOURCE | {"correlation_id": []},
        _SOURCE | {"turn_id": {}},
        *(_SOURCE | {"message_received_depth": value} for value in (True, -1, "2", 2.0, None)),
    ],
)
def test_invalid_source_turn_payload(tmp_path: Path, payload: object) -> None:
    """An explicitly corrupt value never becomes the default for a missing field."""
    context = _delegate_runtime_context(delegating_config(), _runtime_paths(tmp_path))
    job = BackgroundJob("stopped", job_owner(), "code", 0, "delegation", adapter={SOURCE_TURN_KEY: payload})
    with pytest.raises(ValueError, match="Saved source turn"):
        restored_job_context(context, job)


@pytest.mark.parametrize(
    ("payload", "missing"),
    [({}, ", ".join(_SOURCE)), (_PARTIAL_SOURCE, "automation_origin")],
    ids=["empty", "partial"],
)
def test_incomplete_source_turn_rejects_follow_up(tmp_path: Path, payload: dict[str, object], missing: str) -> None:
    """A visible follow-up never loses its origin because a saved current-format turn is incomplete."""
    context = _delegate_runtime_context(delegating_config(), _runtime_paths(tmp_path))
    job = BackgroundJob(
        "stopped",
        job_owner(),
        "code",
        0,
        "delegation",
        source_event_id="job-follow-up:visible",
        source_kind="message",
        adapter={SOURCE_TURN_KEY: payload},
    )
    with pytest.raises(ValueError, match=f"^Saved source turn is missing {missing}$"):
        restored_job_context(context, job)


@pytest.mark.parametrize(
    ("source_id", "kind", "adapter", "provenance"),
    [
        ("$event", "message", {SOURCE_TURN_KEY: MappingProxyType({**_SOURCE, "extra": []})}, _SOURCE),
        ("job-follow-up:explicit", "message", {SOURCE_TURN_KEY: _DEFAULT_SOURCE}, {}),
        ("job-follow-up:visible", "message", {}, {"automation_origin": "job_follow_up"}),
        ("job-follow-up:silent", SILENT_SCHEDULE_SOURCE_KIND, {}, {"automation_origin": SILENT_SCHEDULE_SOURCE_KIND}),
        ("$event", "message", {"child": {"workflow_run_id": "old"}}, {"correlation_id": "workflow:old"}),
        ("$event", "message", {}, {}),
    ],
)
def test_restore_source_turn(
    tmp_path: Path,
    source_id: str,
    kind: str,
    adapter: dict[str, object],
    provenance: dict[str, object],
) -> None:
    """Saved provenance takes precedence, and old rows restore only what they can establish."""
    context = replace(_delegate_runtime_context(delegating_config(), _runtime_paths(tmp_path)), **_SOURCE)
    job = BackgroundJob(
        "stopped",
        context.execution_identity,
        "code",
        0,
        "delegation",
        source_event_id=source_id,
        source_kind=kind,
        adapter=adapter,
    )
    restored = restored_job_context(context, job)
    assert (restored.membership_turn_id, restored.source_kind) == (source_id, kind)
    with tool_runtime_context(restored):
        assert current_source_turn() == _DEFAULT_SOURCE | provenance


@pytest.mark.parametrize(
    ("adapter", "expected"),
    [
        pytest.param({SOURCE_TURN_KEY: _LEGACY_GITHUB_WATCH_SOURCE}, _AUTOMATION, id="nested-legacy"),
        pytest.param({"watch_hook_source": "event_source:slack"}, _BOTH, id="outer-legacy"),
        pytest.param(
            {SOURCE_TURN_KEY: _LEGACY_WATCH_SOURCE, "watch_hook_source": "event_source:github:gh"},
            _BOTH,
            id="nested-and-outer-legacy",
        ),
        pytest.param(
            {"watch_hook_source": "event_source:github:gh", "turn_restrictions": _SLACK.to_dict()},
            _AUTOMATION,
            id="ignores-unreleased-outer-field",
        ),
        pytest.param(
            {SOURCE_TURN_KEY: _LEGACY_WATCH_SOURCE | {"turn_restrictions": None}},
            _BOTH,
            id="ignores-unreleased-nested-field",
        ),
        pytest.param({JOB_TURN_RESTRICTIONS_KEY: _SCOPED.to_dict()}, _AUTOMATION, id="canonical-derived"),
        pytest.param({JOB_TURN_RESTRICTIONS_KEY: []}, _MALFORMED_TURN_RESTRICTIONS, id="canonical-malformed"),
        pytest.param(
            {
                SOURCE_TURN_KEY: _LEGACY_WATCH_SOURCE,
                "watch_hook_source": "event_source:github:gh",
                JOB_TURN_RESTRICTIONS_KEY: None,
            },
            TurnRestrictions(),
            id="canonical-null-overrides-legacy-labels",
        ),
    ],
)
def test_job_restrictions_restore_from_each_adapter_format(
    tmp_path: Path,
    adapter: dict[str, object],
    expected: TurnRestrictions,
) -> None:
    """Canonical policies win; only released watch labels supply fallback denials."""
    context = _delegate_runtime_context(delegating_config(), _runtime_paths(tmp_path))
    job = BackgroundJob("stopped", job_owner(), "code", 0, "delegation", adapter=adapter)
    assert job_turn_restrictions(job) == expected
    assert restored_job_context(context, job).turn_restrictions == expected


@pytest.mark.parametrize(
    ("source_kind", "automation_origin"),
    [
        (SCHEDULED_SOURCE_KIND, None),
        (MESSAGE_SOURCE_KIND, SCHEDULED_SOURCE_KIND),
        (MESSAGE_SOURCE_KIND, TurnIntent.JOB_FOLLOW_UP.value),
    ],
)
def test_pre_upgrade_unattended_job_restores_script_check_denial(
    tmp_path: Path,
    source_kind: str,
    automation_origin: str | None,
) -> None:
    """An unattended job's previously unrestricted adapter does not waive the current floor."""
    context = _delegate_runtime_context(delegating_config(), _runtime_paths(tmp_path))
    job = BackgroundJob(
        "stopped",
        job_owner(),
        "code",
        0,
        "delegation",
        source_kind=source_kind,
        adapter={SOURCE_TURN_KEY: _SOURCE | {"automation_origin": automation_origin}, JOB_TURN_RESTRICTIONS_KEY: None},
    )
    assert not job_turn_restrictions(job).is_restricted
    restored = restored_job_context(context, job)
    assert restored.turn_restrictions == TurnRestrictions(frozenset({SCRIPT_CHECK_WRITE_CAPABILITY}))


def test_restored_job_context_keeps_ambient_denials_without_the_scope(tmp_path: Path) -> None:
    """Restoring a saved job tightens the rebuilt turn without inheriting its same-turn exception."""
    context = replace(
        _delegate_runtime_context(delegating_config(), _runtime_paths(tmp_path)),
        turn_restrictions=_SCOPED,
    )
    job = BackgroundJob(
        "stopped",
        job_owner(),
        "code",
        0,
        "delegation",
        adapter={JOB_TURN_RESTRICTIONS_KEY: _SLACK.to_dict()},
    )
    assert restored_job_context(context, job).turn_restrictions == _BOTH


async def _hold() -> BackgroundOutcome:
    await asyncio.Event().wait()
    raise AssertionError


@pytest.mark.asyncio
async def test_captures_only_continuable_admissions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only successful continuable starts retain provenance, in the exact dict admitted for execution."""
    context = replace(_delegate_runtime_context(delegating_config(), _runtime_paths(tmp_path)), **_LEGACY_WATCH_SOURCE)
    runtime = await tool_job_runtime(tmp_path, continues=_continues, source_turn=current_source_turn)

    def fail(_row: dict[str, object], _payload: object) -> None:
        msg = "accept failed"
        raise OSError(msg)

    try:
        with tool_runtime_context(context):
            adapter: dict[str, object] = {}
            options = {"owner": job_owner(), "tool_name": "test", "depth": 0, "operation": _hold}
            with monkeypatch.context() as patches:
                intercept_job_saves(patches, before=fail)
                with pytest.raises(OSError, match="accept failed"):
                    await start_job(runtime, "rejected", kind="delegation", adapter=adapter, **options)
            assert adapter == {}
            for job_id, kind, fields in (
                ("delegation", "delegation", {}),
                ("workflow", "workflow", {}),
                ("node", "delegation", {"child": {"workflow_run_id": "abc"}}),
                ("tool", "tool", {}),
            ):
                adapter = fields.copy()
                await start_job(runtime, job_id, kind=kind, adapter=adapter, **options)
                assert runtime.owns_execution(job_id, adapter)
                expected = (
                    fields | {SOURCE_TURN_KEY: _LEGACY_WATCH_SOURCE, JOB_TURN_RESTRICTIONS_KEY: None}
                    if kind != "tool"
                    else fields
                )
                job = (await saved_jobs(tmp_path))[job_id]
                assert adapter == job.adapter == expected
                assert not job_turn_restrictions(job).is_restricted
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_restricted_turn_is_saved_for_an_ordinary_tool_job(tmp_path: Path) -> None:
    """Even a tool with no continuation saves denials, never a same-turn GitHub allowance."""
    context = replace(
        _delegate_runtime_context(delegating_config(), _runtime_paths(tmp_path)),
        turn_restrictions=_SCOPED,
        **_SOURCE,
    )
    runtime = await tool_job_runtime(tmp_path, continues=_continues, source_turn=current_source_turn)
    try:
        with tool_runtime_context(context):
            await start_job(
                runtime,
                "watch-tool",
                owner=job_owner(),
                tool_name="test",
                depth=0,
                adapter={},
                operation=_hold,
            )
        job = (await saved_jobs(tmp_path))["watch-tool"]
        assert job.kind == "tool"
        assert job.adapter == {JOB_TURN_RESTRICTIONS_KEY: _AUTOMATION.to_dict()}
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("starts_bound", [False, True], ids=["keyless", "with-provenance"])
async def test_reattach_ignores_provenance(tmp_path: Path, starts_bound: bool) -> None:
    """A repeated call matches old or new rows and does not rewrite admitted or incoming provenance."""
    context = _delegate_runtime_context(delegating_config(), _runtime_paths(tmp_path))
    runtime = await tool_job_runtime(tmp_path, continues=_continues, source_turn=current_source_turn)
    adapter: dict[str, object] = {"input": "same", "watch_hook_source": "event_source:github:gh"}
    options = {"owner": job_owner(), "tool_name": "test", "depth": 0, "kind": "workflow", "operation": _hold}
    try:
        with tool_runtime_context(replace(context, **_SOURCE) if starts_bound else None):
            await start_job(runtime, "same", adapter=adapter, **options)
        expected = adapter.copy()
        other = {
            "input": "same",
            SOURCE_TURN_KEY: {"turn_id": "different"},
            JOB_TURN_RESTRICTIONS_KEY: _BOTH.to_dict(),
        }
        with tool_runtime_context(replace(context, turn_id="reattaching")):
            job, _ = await runtime.start("same", adapter=other, reattach=True, **options)
        assert other[SOURCE_TURN_KEY] == {"turn_id": "different"}
        assert job.adapter == adapter == expected
        assert (SOURCE_TURN_KEY in adapter) is starts_bound
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_source_turn_survives_two_restarts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each successful continuation retains the original provenance in the new operation's exact mapping."""
    job = BackgroundJob(
        "stopped",
        job_owner(),
        "code",
        0,
        "delegation",
        adapter={
            SOURCE_TURN_KEY: _LEGACY_GITHUB_WATCH_SOURCE,
            "watch_hook_source": "event_source:github:gh",
        },
    )
    await write_saved_job(tmp_path, job.job_id, json.dumps(asdict(job)))

    def fail(_row: dict[str, object], _payload: object) -> None:
        msg = "relaunch failed"
        raise OSError(msg)

    for step in (1, 2):
        runtime = await tool_job_runtime(tmp_path, continues=_continues)
        try:
            await runtime.recover()
            # The continuation supplies Slack denials on the first relaunch only. They must stick after the next one.
            fields = {"step": step} | ({JOB_TURN_RESTRICTIONS_KEY: _SLACK.to_dict()} if step == 1 else {})
            adapter = fields.copy()
            spec = JobSpec(tool_name="code", kind="delegation", adapter=adapter, operation=_hold)

            with monkeypatch.context() as patches:
                intercept_job_saves(patches, before=fail)
                with pytest.raises(OSError, match="relaunch failed"):
                    await runtime.continue_stopped(job.job_id, spec)
            assert adapter == fields
            assert not runtime.owns_execution(job.job_id, adapter)

            await runtime.continue_stopped(job.job_id, spec)
            assert runtime.owns_execution(job.job_id, adapter)
            assert (
                adapter
                == (await saved_jobs(tmp_path))[job.job_id].adapter
                == {
                    "step": step,
                    SOURCE_TURN_KEY: _LEGACY_GITHUB_WATCH_SOURCE,
                    JOB_TURN_RESTRICTIONS_KEY: _BOTH.to_dict(),
                }
            )
        finally:
            await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["delegation", "workflow"])
@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="missing-adapter"),
        pytest.param({"adapter": None}, id="null-adapter"),
        pytest.param({"adapter": []}, id="list-adapter"),
        pytest.param({"adapter": {SOURCE_TURN_KEY: None}}, id="null-source-turn"),
        pytest.param({"adapter": {SOURCE_TURN_KEY: {}}}, id="empty-source-turn"),
        pytest.param({"adapter": {SOURCE_TURN_KEY: _PARTIAL_SOURCE}}, id="missing-required-field"),
        pytest.param({"adapter": {SOURCE_TURN_KEY: _SOURCE | {"turn_id": 1}}}, id="invalid-field-type"),
        pytest.param({"adapter": {SOURCE_TURN_KEY: _SOURCE | {"message_received_depth": -1}}}, id="negative-depth"),
    ],
)
async def test_recovery_rejects_corrupt_saved_source_turn(
    tmp_path: Path,
    kind: str,
    overrides: dict[str, object],
) -> None:
    """Recovery fails without adopting or rewriting a corrupt row, and read-only scans skip it."""
    job = BackgroundJob(
        "stopped",
        job_owner(),
        "test",
        0,
        kind,
        source_event_id="job-follow-up:visible",
        source_kind="message",
    )
    snapshot = asdict(job)
    del snapshot["adapter"]
    raw = json.dumps(snapshot | overrides)
    await write_saved_job(tmp_path, job.job_id, raw)

    runtime = await tool_job_runtime(tmp_path, continues=_continues)
    try:
        with pytest.raises(ValueError, match="Invalid tool job snapshot"):
            await runtime.recover()
        assert not runtime._entries
        assert await readable_saved_jobs(runtime.journal) == []
        assert [row.job_json for row in await runtime.journal.tool_jobs("reader").load_all()] == [raw]
    finally:
        await runtime.shutdown()


def test_restore_source_turn_rejects_non_mapping_adapter(tmp_path: Path) -> None:
    """Restoration also rejects an invalid in-memory adapter, independently of saved snapshot validation."""
    context = _delegate_runtime_context(delegating_config(), _runtime_paths(tmp_path))
    job = BackgroundJob("stopped", job_owner(), "workflow_write", 0, "workflow", adapter=None)
    with pytest.raises(ValueError, match="Saved source turn adapter must be an object"):
        restored_job_context(context, job)
