"""Silent scheduled-run receipt routing and schema tests."""

from __future__ import annotations

import asyncio
import json
from threading import Event
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.scheduling import scheduled_run_records
from mindroom.scheduling.scheduled_run_records import (
    record_silent_schedule_result_if_needed,
    record_silent_schedule_started_if_needed,
)
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.follow_ups import follow_up_envelope
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.plugins import plant_workspace_entry
from tests.support.turn_inputs import request_envelope

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.asyncio


def _config(*, agents: dict[str, AgentConfig], teams: dict[str, TeamConfig] | None = None) -> Config:
    return Config(
        agents=agents,
        teams=teams or {},
        models={"default": ModelConfig(provider="openai", id="test-model")},
    )


async def test_team_silent_run_writes_one_receipt_per_member_workspace(tmp_path: Path) -> None:
    """A configured team leaves independently discoverable evidence for every member agent."""
    config = _config(
        agents={
            "alpha": AgentConfig(display_name="Alpha"),
            "beta": AgentConfig(display_name="Beta"),
        },
        teams={
            "watchers": TeamConfig(
                display_name="Watchers",
                role="Check for changes",
                agents=["alpha", "beta"],
            ),
        },
    )
    runtime_paths = test_runtime_paths(tmp_path)
    envelope = request_envelope(
        room_id="!room:localhost",
        reply_to_event_id="$team-run",
        prompt="Check both systems",
        agent_name="watchers",
        source_kind=SILENT_SCHEDULE_SOURCE_KIND,
    )

    await record_silent_schedule_started_if_needed(
        entity_name="watchers",
        agent_names=("alpha", "beta"),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
    )

    for agent_name in ("alpha", "beta"):
        receipts = list(
            (runtime_paths.storage_root / "agents" / agent_name / "workspace" / ".mindroom" / "scheduled_runs").glob(
                "*.json",
            ),
        )
        assert len(receipts) == 1
        receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
        assert receipt["entity_name"] == "watchers"
        assert receipt["agent_name"] == agent_name
        assert receipt["status"] == "started"


async def test_private_agent_silent_run_uses_requester_scoped_workspace(tmp_path: Path) -> None:
    """Private receipts stay with the requester materialization instead of shared agent state."""
    config = _config(
        agents={
            "private": AgentConfig(
                display_name="Private",
                private=AgentPrivateConfig(per="user", root="private_data"),
            ),
        },
    )
    runtime_paths = test_runtime_paths(tmp_path)
    envelope = request_envelope(
        room_id="!room:localhost",
        reply_to_event_id="$private-run",
        prompt="Check my private inbox",
        user_id="@alice:localhost",
        agent_name="private",
        source_kind=SILENT_SCHEDULE_SOURCE_KIND,
    )

    await record_silent_schedule_started_if_needed(
        entity_name="private",
        agent_names=("private",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
    )
    await record_silent_schedule_result_if_needed(
        entity_name="private",
        agent_names=("private",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
        suppression_reason="silent_no_report",
        response_text="NO_REPLY",
    )

    receipts = list(
        runtime_paths.storage_root.glob(
            "private_instances/*/private/private_data/.mindroom/scheduled_runs/*.json",
        ),
    )
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
    assert receipt["agent_name"] == "private"
    assert receipt["result"] == "no_report"
    assert receipt["status"] == "completed"
    assert not (runtime_paths.storage_root / "agents" / "private" / "workspace" / ".mindroom").exists()


async def test_repeated_start_leaves_started_receipt_untouched(tmp_path: Path) -> None:
    """A repeated start must not rewrite the receipt of the run that is already recorded as started."""
    config = _config(agents={"watcher": AgentConfig(display_name="Watcher")})
    runtime_paths = test_runtime_paths(tmp_path)
    envelope = request_envelope(
        room_id="!room:localhost",
        reply_to_event_id="$repeated-start",
        prompt="Check for changes",
        agent_name="watcher",
        source_kind=SILENT_SCHEDULE_SOURCE_KIND,
    )
    runs_dir = runtime_paths.storage_root / "agents" / "watcher" / "workspace" / ".mindroom" / "scheduled_runs"

    observed: list[tuple[int, bytes]] = []
    for _ in range(2):
        await record_silent_schedule_started_if_needed(
            entity_name="watcher",
            agent_names=("watcher",),
            envelope=envelope,
            config=config,
            runtime_paths=runtime_paths,
        )
        [receipt_path] = list(runs_dir.glob("*.json"))
        observed.append((receipt_path.stat().st_ino, receipt_path.read_bytes()))

    assert observed[0] == observed[1]


async def test_completion_without_recorded_start_uses_its_own_time(tmp_path: Path) -> None:
    """A completion whose start was never recorded still leaves a complete, valid receipt."""
    config = _config(agents={"watcher": AgentConfig(display_name="Watcher")})
    runtime_paths = test_runtime_paths(tmp_path)
    envelope = request_envelope(
        room_id="!room:localhost",
        reply_to_event_id="$missing-start",
        prompt="Check for changes",
        agent_name="watcher",
        source_kind=SILENT_SCHEDULE_SOURCE_KIND,
    )

    await record_silent_schedule_result_if_needed(
        entity_name="watcher",
        agent_names=("watcher",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
        suppression_reason=None,
        response_text="A change was found",
    )

    [receipt_path] = list(
        (runtime_paths.storage_root / "agents" / "watcher" / "workspace" / ".mindroom" / "scheduled_runs").glob(
            "*.json",
        ),
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["status"] == "completed"
    assert receipt["result"] == "reported"
    assert receipt["response_text"] == "A change was found"
    assert receipt["completed_at"] is not None
    assert receipt["started_at"] == receipt["completed_at"]


async def test_replayed_completed_silent_run_reenters_started_state(tmp_path: Path) -> None:
    """A replay must not leave the previous completion visible while its new attempt is running."""
    config = _config(agents={"watcher": AgentConfig(display_name="Watcher")})
    runtime_paths = test_runtime_paths(tmp_path)
    envelope = request_envelope(
        room_id="!room:localhost",
        reply_to_event_id="$replayed-run",
        prompt="Check for changes",
        agent_name="watcher",
        source_kind=SILENT_SCHEDULE_SOURCE_KIND,
    )

    await record_silent_schedule_started_if_needed(
        entity_name="watcher",
        agent_names=("watcher",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
    )
    await record_silent_schedule_result_if_needed(
        entity_name="watcher",
        agent_names=("watcher",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
        suppression_reason=None,
        response_text="A change was found",
    )
    [receipt_path] = list(
        (runtime_paths.storage_root / "agents" / "watcher" / "workspace" / ".mindroom" / "scheduled_runs").glob(
            "*.json",
        ),
    )
    completed_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert completed_receipt["status"] == "completed"

    await record_silent_schedule_started_if_needed(
        entity_name="watcher",
        agent_names=("watcher",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
    )

    replayed_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert replayed_receipt["status"] == "started"
    assert replayed_receipt["result"] is None
    assert replayed_receipt["response_text"] is None
    assert replayed_receipt["completed_at"] is None
    assert replayed_receipt["started_at"] == completed_receipt["started_at"]


async def test_replay_repairs_receipt_with_completion_before_start(tmp_path: Path) -> None:
    """A semantically invalid lifecycle must not poison timestamps on replay."""
    config = _config(agents={"watcher": AgentConfig(display_name="Watcher")})
    runtime_paths = test_runtime_paths(tmp_path)
    envelope = request_envelope(
        room_id="!room:localhost",
        reply_to_event_id="$invalid-lifecycle",
        prompt="Check for changes",
        agent_name="watcher",
        source_kind=SILENT_SCHEDULE_SOURCE_KIND,
    )
    await record_silent_schedule_started_if_needed(
        entity_name="watcher",
        agent_names=("watcher",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
    )
    await record_silent_schedule_result_if_needed(
        entity_name="watcher",
        agent_names=("watcher",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
        suppression_reason=None,
        response_text="A change was found",
    )
    [receipt_path] = list(
        (runtime_paths.storage_root / "agents" / "watcher" / "workspace" / ".mindroom" / "scheduled_runs").glob(
            "*.json",
        ),
    )
    malformed_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    malformed_receipt["started_at"] = "9999-12-31T23:59:59Z"
    malformed_receipt["completed_at"] = "2000-01-01T00:00:00Z"
    receipt_path.write_text(json.dumps(malformed_receipt), encoding="utf-8")

    await record_silent_schedule_started_if_needed(
        entity_name="watcher",
        agent_names=("watcher",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
    )
    await record_silent_schedule_result_if_needed(
        entity_name="watcher",
        agent_names=("watcher",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
        suppression_reason=None,
        response_text="A newer change was found",
    )

    repaired_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert repaired_receipt["started_at"] <= repaired_receipt["completed_at"]


async def test_completion_repairs_started_receipt_from_future(tmp_path: Path) -> None:
    """Completion must not preserve a start timestamp later than itself."""
    config = _config(agents={"watcher": AgentConfig(display_name="Watcher")})
    runtime_paths = test_runtime_paths(tmp_path)
    envelope = request_envelope(
        room_id="!room:localhost",
        reply_to_event_id="$future-start",
        prompt="Check for changes",
        agent_name="watcher",
        source_kind=SILENT_SCHEDULE_SOURCE_KIND,
    )
    await record_silent_schedule_started_if_needed(
        entity_name="watcher",
        agent_names=("watcher",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
    )
    [receipt_path] = list(
        (runtime_paths.storage_root / "agents" / "watcher" / "workspace" / ".mindroom" / "scheduled_runs").glob(
            "*.json",
        ),
    )
    future_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    future_receipt["started_at"] = "9999-12-31T23:59:59Z"
    receipt_path.write_text(json.dumps(future_receipt), encoding="utf-8")

    await record_silent_schedule_result_if_needed(
        entity_name="watcher",
        agent_names=("watcher",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
        suppression_reason=None,
        response_text="A change was found",
    )

    repaired_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert repaired_receipt["started_at"] <= repaired_receipt["completed_at"]


async def test_started_receipt_write_finishes_before_cancellation_propagates(tmp_path: Path) -> None:
    """Cancellation cannot revoke a durable write after the run is admitted."""
    config = _config(agents={"watcher": AgentConfig(display_name="Watcher")})
    runtime_paths = test_runtime_paths(tmp_path)
    envelope = request_envelope(
        room_id="!room:localhost",
        reply_to_event_id="$cancelled-start",
        prompt="Check for changes",
        agent_name="watcher",
        source_kind=SILENT_SCHEDULE_SOURCE_KIND,
    )
    write_started = Event()
    allow_write = Event()
    write_finished = Event()
    atomic_write = scheduled_run_records._atomic_write_receipt

    def blocking_write(*args: object, **kwargs: object) -> None:
        write_started.set()
        allow_write.wait()
        try:
            atomic_write(*args, **kwargs)  # type: ignore[arg-type]
        finally:
            write_finished.set()

    with patch.object(scheduled_run_records, "_atomic_write_receipt", side_effect=blocking_write):
        task = asyncio.create_task(
            record_silent_schedule_started_if_needed(
                entity_name="watcher",
                agent_names=("watcher",),
                envelope=envelope,
                config=config,
                runtime_paths=runtime_paths,
            ),
        )
        assert await asyncio.to_thread(write_started.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        cancellation_propagated_before_write = task.done()
        allow_write.set()
        assert await asyncio.to_thread(write_finished.wait, 5)
        with pytest.raises(asyncio.CancelledError):
            await task

    assert not cancellation_propagated_before_write
    receipts = list(
        (runtime_paths.storage_root / "agents" / "watcher" / "workspace" / ".mindroom" / "scheduled_runs").glob(
            "*.json",
        ),
    )
    assert len(receipts) == 1


@pytest.mark.parametrize("planted", ["linked_runs_dir", "linked_receipt", "fifo_receipt"])
async def test_silent_run_receipts_never_follow_planted_workspace_entries(tmp_path: Path, planted: str) -> None:
    """Receipt reads and writes refuse links or FIFOs agent code plants instead of following or blocking on them."""
    config = _config(agents={"watcher": AgentConfig(display_name="Watcher")})
    runtime_paths = test_runtime_paths(tmp_path)
    envelope = request_envelope(
        room_id="!room:localhost",
        reply_to_event_id="$planted-run",
        prompt="Check for changes",
        agent_name="watcher",
        source_kind=SILENT_SCHEDULE_SOURCE_KIND,
    )
    runs_dir = runtime_paths.storage_root / "agents" / "watcher" / "workspace" / ".mindroom" / "scheduled_runs"
    victim = tmp_path / "victim"
    victim.mkdir()
    victim_file = victim / "notes.json"
    victim_file.write_text('{"victim": "victim-only note"}', encoding="utf-8")
    receipt_name = scheduled_run_records._receipt_relative_path(envelope.source_event_id).name
    if planted == "linked_runs_dir":
        plant_workspace_entry(runs_dir, "link", victim)
    else:
        plant_workspace_entry(runs_dir / receipt_name, "fifo" if planted == "fifo_receipt" else "link", victim_file)

    started = record_silent_schedule_started_if_needed(
        entity_name="watcher",
        agent_names=("watcher",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
    )
    if planted == "linked_runs_dir":
        with pytest.raises(OSError, match=r"Too many levels|Not a directory"):
            await asyncio.wait_for(started, timeout=5)
    else:
        await asyncio.wait_for(started, timeout=5)
        receipt = runs_dir / receipt_name
        assert not receipt.is_symlink()
        assert json.loads(receipt.read_text(encoding="utf-8"))["status"] == "started"

    assert victim_file.read_text(encoding="utf-8") == '{"victim": "victim-only note"}'
    assert sorted(path.name for path in victim.iterdir()) == ["notes.json"]


async def test_silent_job_follow_up_writes_no_scheduled_run_receipts(tmp_path: Path) -> None:
    """Silent job follow-ups reuse silent delivery without writing fictitious schedule-run receipts."""
    config = _config(agents={"watcher": AgentConfig(display_name="Watcher")})
    runtime_paths = test_runtime_paths(tmp_path)
    key = ConversationKey("watcher", "!room:localhost", "$thread", "@alice:localhost", silent=True)
    envelope = follow_up_envelope(
        key,
        follow_up_id="job-follow-up:silent:1",
        sender_id="@mindroom_watcher:localhost",
        prompt="Follow up silently.",
    )
    assert envelope.origin.silent
    await record_silent_schedule_started_if_needed(
        entity_name="watcher",
        agent_names=("watcher",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
    )
    await record_silent_schedule_result_if_needed(
        entity_name="watcher",
        agent_names=("watcher",),
        envelope=envelope,
        config=config,
        runtime_paths=runtime_paths,
        suppression_reason="silent_no_report",
        response_text="NO_REPLY",
    )
    runs_dir = runtime_paths.storage_root / "agents" / "watcher" / "workspace" / ".mindroom" / "scheduled_runs"
    assert not runs_dir.exists()
