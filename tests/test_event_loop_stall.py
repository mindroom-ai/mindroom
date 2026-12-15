"""Event-loop stall detector behavior."""

from __future__ import annotations

import _thread
import asyncio
import sys
import threading
import time
import time as time_module
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from structlog.testing import capture_logs

from mindroom import event_loop_stall
from mindroom.constants import RuntimePaths
from mindroom.event_loop_stall import (
    _DEFAULT_EVENT_LOOP_STALL_THRESHOLD_SECONDS,
    _EVENT_LOOP_STALL_STACK_ENV,
    _EVENT_LOOP_STALL_THRESHOLD_ENV,
    EventLoopStallDetector,
    _event_loop_stall_threshold_seconds,
    event_loop_stall_stack_threshold_seconds,
    shorten_gil_switch_interval,
    start_event_loop_stall_detector,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_STALL_EVENTS = {"event_loop_stall_detected", "event_loop_stall_ongoing", "event_loop_stall_ended"}


class _LoopClock:
    """Tiny loop clock for deterministic scheduled-callback lag tests."""

    def __init__(self) -> None:
        self.now = 0.0
        self.scheduled: list[tuple[float, Callable[..., None], tuple[float, ...]]] = []

    def time(self) -> float:
        return self.now

    def call_at(self, when: float, callback: Callable[..., None], *args: float) -> object:
        self.scheduled.append((when, callback, args))
        return object()

    def next_scheduled_time(self) -> float:
        return self.scheduled[0][0]

    def run_next(self) -> None:
        _, callback, args = self.scheduled.pop(0)
        callback(*args)


class _FakeFrame:
    """Minimal frame chain for deterministic stack-depth tests."""

    def __init__(self, f_back: _FakeFrame | None = None) -> None:
        self.f_back = f_back


def _fake_frame_chain(depth: int) -> _FakeFrame:
    """Return an active fake frame with ``depth`` linked frames."""
    frame: _FakeFrame | None = None
    for _ in range(depth):
        frame = _FakeFrame(frame)
    assert frame is not None
    return frame


def _fake_runtime_paths(**env_overrides: str) -> RuntimePaths:
    fake = Path("/var/empty/mindroom-test")
    return RuntimePaths(
        config_path=fake / "config.yaml",
        config_dir=fake,
        env_path=fake / ".env",
        storage_root=fake / "data",
        process_env={**env_overrides},
    )


def _detector(
    *,
    threshold_seconds: float = 0.15,
    repeat_log_interval_seconds: float = 10.0,
) -> EventLoopStallDetector:
    return EventLoopStallDetector(
        threshold_seconds=threshold_seconds,
        heartbeat_interval_seconds=0.02,
        poll_interval_seconds=0.02,
        repeat_log_interval_seconds=repeat_log_interval_seconds,
    )


def _stall_logs(logs: list[dict[str, object]]) -> list[dict[str, object]]:
    return [entry for entry in logs if entry["event"] in _STALL_EVENTS]


@pytest.mark.parametrize("heartbeat_interval_seconds", [0.0, -0.05, float("inf"), float("-inf"), float("nan")])
def test_detector_rejects_non_positive_or_nonfinite_heartbeat_intervals(
    heartbeat_interval_seconds: float,
) -> None:
    """Heartbeat scheduling requires a finite interval greater than zero."""
    with pytest.raises(ValueError, match="finite and > 0"):
        EventLoopStallDetector(heartbeat_interval_seconds=heartbeat_interval_seconds)


def test_scheduler_lag_summary_aggregates_delayed_heartbeats() -> None:
    """Delayed callbacks emit one nearest-rank aggregate, never sample logs."""
    detector = _detector()
    loop = _LoopClock()
    detector._loop = loop
    detector._scheduler_lag_window_started_at = 0.0
    detector._schedule_heartbeat(1.0)

    with capture_logs() as logs:
        for lag_seconds in (0.001, 0.002, 0.003, 0.004, 0.005):
            loop.now = loop.next_scheduled_time() + lag_seconds
            loop.run_next()
        detector._report_scheduler_lag(60.0)

    summaries = [entry for entry in logs if entry["event"] == "event_loop_scheduler_lag_summary"]
    assert len(summaries) == 1
    assert {field: summaries[0][field] for field in ("sample_count", "p50_ms", "p95_ms", "p99_ms", "max_ms")} == {
        "sample_count": 5,
        "p50_ms": 3.0,
        "p95_ms": 5.0,
        "p99_ms": 5.0,
        "max_ms": 5.0,
    }
    assert [entry["event"] for entry in logs] == ["event_loop_scheduler_lag_summary"]


def test_scheduler_lag_summary_resets_completed_window_samples() -> None:
    """One completed window reports once; next window contains only new samples."""
    detector = _detector()
    loop = _LoopClock()
    detector._loop = loop
    detector._scheduler_lag_window_started_at = 0.0
    detector._schedule_heartbeat(1.0)

    with capture_logs() as logs:
        loop.now = loop.next_scheduled_time() + 0.001
        loop.run_next()
        detector._report_scheduler_lag(60.0)
        detector._report_scheduler_lag(60.1)
        loop.now = loop.next_scheduled_time() + 0.004
        loop.run_next()
        detector._report_scheduler_lag(120.0)

    summaries = [entry for entry in logs if entry["event"] == "event_loop_scheduler_lag_summary"]
    assert [
        (entry["sample_count"], entry["p50_ms"], entry["p95_ms"], entry["p99_ms"], entry["max_ms"])
        for entry in summaries
    ] == [(1, 1.0, 1.0, 1.0, 1.0), (1, 4.0, 4.0, 4.0, 4.0)]


def test_scheduler_lag_heartbeat_rearms_from_actual_time_after_stall() -> None:
    """A recovered heartbeat must schedule future 50 ms samples, not replay missed ones."""
    detector = EventLoopStallDetector(heartbeat_interval_seconds=0.05)
    loop = _LoopClock()
    detector._loop = loop
    detector._schedule_heartbeat(1.0)

    loop.now = 1.31
    loop.run_next()
    assert loop.next_scheduled_time() == pytest.approx(1.36)

    loop.now = 1.36
    loop.run_next()
    assert loop.next_scheduled_time() == pytest.approx(1.41)


def test_scheduler_lag_summary_timestamps_the_worst_sample_and_resets(monkeypatch: pytest.MonkeyPatch) -> None:
    """The worst delay keeps its own overdue interval, even after smaller samples."""
    detector = _detector()
    loop = _LoopClock()
    detector._loop = loop
    detector._scheduler_lag_window_started_at = 0.0
    monkeypatch.setattr(time_module, "time", lambda: 1_700_000_000.0 + loop.now)
    detector._schedule_heartbeat(1.0)

    with capture_logs() as logs:
        for lag_seconds in (0.25, 0.6, 0.01):
            loop.now = loop.next_scheduled_time() + lag_seconds
            loop.run_next()
        detector._report_scheduler_lag(60.0)
        loop.now = loop.next_scheduled_time() + 0.01
        loop.run_next()
        detector._report_scheduler_lag(120.0)

    assert logs[0]["max_ms"] == 600.0
    assert logs[0]["max_lag_scheduled_at"] == "2023-11-14T22:13:21.270+00:00"
    assert logs[0]["max_lag_observed_at"] == "2023-11-14T22:13:21.870+00:00"
    assert logs[1]["max_ms"] == 10.0
    assert logs[1]["max_lag_scheduled_at"] == "2023-11-14T22:13:21.920+00:00"
    assert logs[1]["max_lag_observed_at"] == "2023-11-14T22:13:21.930+00:00"


def test_scheduler_lag_preserves_scheduled_time_across_clock_adjustment(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wall-clock jump while overdue must not rewrite the original scheduled time."""
    detector = _detector()
    loop = _LoopClock()
    detector._loop = loop
    wall_clock = SimpleNamespace(now=1_700_000_000.0)
    monkeypatch.setattr(time_module, "time", lambda: wall_clock.now)
    detector._schedule_heartbeat(1.0)
    loop.now = 1.4
    wall_clock.now = 1_700_003_601.4

    with capture_logs() as logs:
        loop.run_next()
        detector._report_scheduler_lag(60.0)

    assert logs[0]["max_ms"] == 400.0
    assert logs[0]["max_lag_scheduled_at"] == "2023-11-14T22:13:21.000+00:00"
    assert logs[0]["max_lag_observed_at"] == "2023-11-14T23:13:21.400+00:00"


def test_separate_stalls_share_a_stack_capture_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated short stalls retain lifecycle logs without repeatedly sampling stacks."""
    detector = _detector(repeat_log_interval_seconds=1.0)
    captures: list[None] = []

    def capture_frames() -> dict:
        captures.append(None)
        return {}

    monkeypatch.setattr(sys, "_current_frames", capture_frames)
    with capture_logs() as logs:
        for last_beat, detected_at, recovered_at in ((1.0, 1.2, 1.3), (1.3, 1.5, 1.6), (2.0, 2.2, 2.3)):
            heartbeat = event_loop_stall._Heartbeat(monotonic_seconds=last_beat, process_cpu_seconds=0.0)
            detector._note_stalled(detected_at, heartbeat)
            detector._note_stall_ended(recovered_at)

    detected = [entry for entry in logs if entry["event"] == "event_loop_stall_detected"]
    assert [entry["stack_capture_suppressed"] for entry in detected] == [False, True, False]
    assert "stack" not in detected[1]
    assert len(captures) == 2
    ended = [entry for entry in logs if entry["event"] == "event_loop_stall_ended"]
    assert [entry["stall_duration_seconds"] for entry in ended] == [0.3, 0.3, 0.3]


def test_suppressed_stall_captures_a_stack_when_budget_recovers() -> None:
    """A new long stall can get a stack after its initial capture was suppressed."""
    detector = _detector(repeat_log_interval_seconds=1.0)
    first = event_loop_stall._Heartbeat(monotonic_seconds=1.0, process_cpu_seconds=0.0)
    second = event_loop_stall._Heartbeat(monotonic_seconds=1.3, process_cpu_seconds=0.0)
    with capture_logs() as logs:
        detector._note_stalled(1.2, first)
        detector._note_stall_ended(1.3)
        detector._note_stalled(1.5, second)
        detector._note_stalled(2.0, second)
        detector._note_stalled(2.2, second)

    ongoing = [entry for entry in logs if entry["event"] == "event_loop_stall_ongoing"]
    assert len(ongoing) == 1
    assert ongoing[0]["stack_capture_suppressed"] is False
    assert "stack" in ongoing[0]
    assert ongoing[0]["stalled_for_seconds"] == 0.9


@pytest.mark.asyncio
async def test_detector_logs_blocking_stack_and_stall_duration() -> None:
    """Blocking the loop must produce one stall log naming the blocking frame."""
    detector = _detector()
    with capture_logs() as logs:
        detector.start()
        await asyncio.sleep(0.1)  # Let the heartbeat establish a fresh beat.
        time.sleep(0.6)  # noqa: ASYNC251 - deliberately block the event loop.
        await asyncio.sleep(0.2)  # Let the heartbeat recover and the watcher observe it.
        detector.stop()

    detected = [entry for entry in logs if entry["event"] == "event_loop_stall_detected"]
    assert len(detected) == 1
    assert detected[0]["stalled_for_seconds"] >= 0.15
    stack = detected[0]["stack"]
    assert isinstance(stack, str)
    assert "time.sleep(0.6)" in stack
    assert "test_event_loop_stall.py" in stack

    ended = [entry for entry in logs if entry["event"] == "event_loop_stall_ended"]
    assert len(ended) == 1
    assert ended[0]["stall_duration_seconds"] >= 0.5


@pytest.mark.asyncio
async def test_detector_logs_process_cpu_and_other_python_thread_stacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stall report must distinguish process activity and expose competing Python work."""
    # Other test modules may have already started provider or journal threads.
    monkeypatch.setattr(event_loop_stall, "_MAX_OTHER_THREAD_STACKS", len(sys._current_frames()) + 4)
    worker_started = threading.Event()
    release_worker = threading.Event()
    detector = _detector()

    def parked_worker() -> None:
        worker_started.set()
        release_worker.wait()

    worker = threading.Thread(target=parked_worker, name="stall-context-worker")
    try:
        worker.start()
        assert worker_started.wait(timeout=1.0)
        with capture_logs() as logs:
            detector.start()
            await asyncio.sleep(0.1)
            time.sleep(0.6)  # noqa: ASYNC251 - deliberately block the event loop.
            await asyncio.sleep(0.2)
    finally:
        detector.stop()
        release_worker.set()
        worker.join(timeout=1.0)
    assert not worker.is_alive()

    detected = [entry for entry in logs if entry["event"] == "event_loop_stall_detected"]
    assert len(detected) == 1
    assert isinstance(detected[0]["process_cpu_seconds_since_heartbeat"], float)
    assert detected[0]["process_cpu_seconds_since_heartbeat"] >= 0
    other_thread_stacks = detected[0]["other_thread_stacks"]
    assert isinstance(other_thread_stacks, list)
    worker_stacks = [entry for entry in other_thread_stacks if entry["thread_name"] == "stall-context-worker"]
    assert len(worker_stacks) == 1
    assert "parked_worker" in worker_stacks[0]["stack"]
    assert worker_stacks[0]["truncated"] is False
    assert detected[0]["omitted_thread_stack_count"] >= 0
    assert "truncated_thread_stack_count" not in detected[0]


def test_other_thread_stacks_uses_frame_snapshot_for_low_level_thread() -> None:
    """A live native thread is reported even when threading does not know about it."""
    worker_started = threading.Event()
    release_worker = threading.Event()
    worker_stopped = threading.Event()
    worker_ident: list[int] = []

    def low_level_worker() -> None:
        try:
            worker_ident.append(threading.get_ident())
            worker_started.set()
            release_worker.wait()
        finally:
            worker_stopped.set()

    _thread.start_new_thread(low_level_worker, ())
    try:
        assert worker_started.wait(timeout=1.0)
        detector = _detector()
        frames = sys._current_frames()
        stacks, omitted = detector._other_thread_stacks({worker_ident[0]: frames[worker_ident[0]]})
    finally:
        release_worker.set()
    assert worker_stopped.wait(timeout=1.0)

    assert worker_ident[0] not in {thread.ident for thread in threading.enumerate()}
    assert omitted == 0
    stack = next(entry for entry in stacks if entry["thread_ident"] == worker_ident[0])
    assert stack["thread_name"] == f"thread-{worker_ident[0]}"
    assert stack["daemon"] is None
    assert "low_level_worker" in stack["stack"]


def test_other_thread_stacks_keeps_snapshot_frame_when_thread_metadata_has_gone_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frame present in the snapshot remains reportable through metadata lookup races."""
    detector = _detector()
    frame_ident = 123
    frame = _FakeFrame()
    monkeypatch.setattr(sys, "_current_frames", lambda: {frame_ident: frame})
    monkeypatch.setattr(threading, "enumerate", list)
    monkeypatch.setattr(traceback, "format_stack", lambda *_args, **_kwargs: ["snapshot-frame"])

    frames = sys._current_frames()
    stacks, omitted = detector._other_thread_stacks(frames)

    assert stacks == [
        {
            "thread_name": "thread-123",
            "thread_ident": 123,
            "daemon": None,
            "stack": "snapshot-frame",
            "truncated": False,
        },
    ]
    assert omitted == 0


def test_other_thread_stacks_keeps_complete_thread_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Thread metadata names are retained even when they exceed old limits."""
    detector = _detector()
    frame_ident = 123
    frame = _FakeFrame()
    complete_name = "thread-name-" + "x" * 200
    monkeypatch.setattr(traceback, "format_stack", lambda *_args, **_kwargs: ["snapshot-frame"])
    monkeypatch.setattr(
        threading,
        "enumerate",
        lambda: [SimpleNamespace(ident=frame_ident, name=complete_name, daemon=False)],
    )

    stacks, omitted = detector._other_thread_stacks({frame_ident: frame})

    assert stacks == [
        {
            "thread_name": complete_name,
            "thread_ident": frame_ident,
            "daemon": False,
            "stack": "snapshot-frame",
            "truncated": False,
        },
    ]
    assert omitted == 0


def test_other_thread_stacks_excludes_loop_and_watcher_and_bounds_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the first eight eligible frames are independently bounded."""
    detector = _detector()
    watcher_ident = threading.get_ident()
    loop_ident = 10
    candidate_idents = tuple(range(20, 120, 10))
    candidate_count = len(candidate_idents)
    frames = {ident: _FakeFrame() for ident in (loop_ident, watcher_ident, *candidate_idents)}
    names = {ident: SimpleNamespace(ident=ident, name=f"thread-{ident}", daemon=False) for ident in candidate_idents}
    detector._loop_thread_ident = loop_ident
    monkeypatch.setattr(threading, "enumerate", lambda: list(names.values()))
    monkeypatch.setattr(
        traceback,
        "format_stack",
        lambda *_args, **_kwargs: ["unimportant\n" + "x" * 2_000, "active-frame\n"],
    )

    stacks, omitted = detector._other_thread_stacks(frames)

    assert len(stacks) == 8
    assert omitted == candidate_count - len(stacks)
    assert all(entry["truncated"] is True for entry in stacks)
    assert all(len(cast("str", entry["stack"])) <= 1_000 for entry in stacks)
    assert all(cast("str", entry["stack"]).startswith("\n...\n") for entry in stacks)
    assert all(cast("str", entry["stack"]).endswith("active-frame\n") for entry in stacks)


def test_other_thread_stack_truncation_keeps_the_active_frame_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bounded stack retains its active frame at the formatted-stack tail."""
    detector = _detector()
    frame_ident = 123
    frame = _FakeFrame()
    monkeypatch.setattr(sys, "_current_frames", lambda: {frame_ident: frame})
    monkeypatch.setattr(threading, "enumerate", list)
    monkeypatch.setattr(
        traceback,
        "format_stack",
        lambda *_args, **_kwargs: ["unimportant\n", "active-frame\n"],
    )
    monkeypatch.setattr(event_loop_stall, "_MAX_OTHER_THREAD_STACK_CHARACTERS", 20)

    stacks, omitted = detector._other_thread_stacks({frame_ident: frame})

    assert stacks[0]["stack"] == "\n...\nt\nactive-frame\n"
    assert len(stacks[0]["stack"]) == 20
    assert stacks[0]["stack"].endswith("active-frame\n")
    assert stacks[0]["truncated"] is True
    assert omitted == 0


def test_other_thread_stacks_counts_frame_limit_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each stack marks truncation when older frames exceed the frame cap."""
    detector = _detector()
    frame_ident = 123
    frame = _fake_frame_chain(event_loop_stall._MAX_STACK_FRAMES + 1)
    observed_limits: list[int | None] = []
    monkeypatch.setattr(threading, "enumerate", list)
    monkeypatch.setattr(
        traceback,
        "format_stack",
        lambda *_args, limit=None: observed_limits.append(limit) or ["active-frame\n"],
    )

    stacks, omitted = detector._other_thread_stacks({frame_ident: frame})

    assert stacks[0]["stack"] == "active-frame\n"
    assert observed_limits == [event_loop_stall._MAX_STACK_FRAMES]
    assert omitted == 0
    assert stacks[0]["truncated"] is True


def test_stall_diagnostics_uses_supplied_snapshot_and_cpu_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Diagnostics use the coherent frame and process-CPU samples supplied by the watcher."""
    detector = _detector()
    heartbeat = event_loop_stall._Heartbeat(monotonic_seconds=1.0, process_cpu_seconds=10.0)
    detector._heartbeat = event_loop_stall._Heartbeat(monotonic_seconds=2.0, process_cpu_seconds=20.0)
    events: list[str] = []
    monkeypatch.setattr(
        detector,
        "_other_thread_stacks",
        lambda _frames: events.append("format") or ([], 0),
    )

    diagnostics = detector._stall_diagnostics(heartbeat, frames={}, current_process_cpu=12.345)

    assert diagnostics["process_cpu_seconds_since_heartbeat"] == 2.345
    assert events == ["format"]
    assert "truncated_thread_stack_count" not in diagnostics


def test_watch_passes_the_observed_heartbeat_snapshot_to_stall_reporting(monkeypatch: pytest.MonkeyPatch) -> None:
    """The watcher never pairs a stale monotonic time with a newer CPU baseline."""
    detector = _detector(threshold_seconds=0.1)
    heartbeat = event_loop_stall._Heartbeat(monotonic_seconds=1.0, process_cpu_seconds=10.0)
    detector._heartbeat = heartbeat
    observed: list[object] = []

    class _OnePollStopEvent:
        def __init__(self) -> None:
            self.polls = 0

        def wait(self, _timeout: float) -> bool:
            self.polls += 1
            return self.polls > 1

    detector._stop_event = _OnePollStopEvent()  # type: ignore[assignment]
    monkeypatch.setattr(detector, "_report_scheduler_lag", lambda _now: None)
    monkeypatch.setattr(time_module, "monotonic", lambda: 2.0)
    monkeypatch.setattr(detector, "_note_stalled", lambda _now, seen: observed.append(seen))

    detector._watch()

    assert observed == [heartbeat]


@pytest.mark.asyncio
async def test_detector_repeats_rate_limited_logs_during_long_stall() -> None:
    """A long stall logs once at detection plus rate-limited ongoing events."""
    detector = _detector(repeat_log_interval_seconds=0.15)
    with capture_logs() as logs:
        detector.start()
        await asyncio.sleep(0.1)
        time.sleep(0.7)  # noqa: ASYNC251 - deliberately block the event loop.
        await asyncio.sleep(0.2)
        detector.stop()

    detected = [entry for entry in logs if entry["event"] == "event_loop_stall_detected"]
    ongoing = [entry for entry in logs if entry["event"] == "event_loop_stall_ongoing"]
    assert len(detected) == 1
    assert ongoing, "expected at least one rate-limited ongoing stall log"
    assert all(isinstance(entry["stack"], str) for entry in ongoing)


@pytest.mark.asyncio
async def test_detector_is_quiet_during_normal_operation() -> None:
    """A healthy loop must not produce any stall logs."""
    detector = _detector()
    with capture_logs() as logs:
        detector.start()
        for _ in range(10):
            await asyncio.sleep(0.03)
        detector.stop()

    assert _stall_logs(logs) == []


def test_threshold_defaults_and_env_override() -> None:
    """The env knob tunes the threshold and zero disables the detector."""
    assert _event_loop_stall_threshold_seconds(_fake_runtime_paths()) == _DEFAULT_EVENT_LOOP_STALL_THRESHOLD_SECONDS
    assert _event_loop_stall_threshold_seconds(_fake_runtime_paths(**{_EVENT_LOOP_STALL_THRESHOLD_ENV: "2.5"})) == 2.5


@pytest.mark.asyncio
async def test_start_helper_honors_disable_knob() -> None:
    """A non-positive threshold disables the detector entirely."""
    assert start_event_loop_stall_detector(_fake_runtime_paths(**{_EVENT_LOOP_STALL_THRESHOLD_ENV: "0"})) is None

    detector = start_event_loop_stall_detector(_fake_runtime_paths())
    assert detector is not None
    assert detector.threshold_seconds == _DEFAULT_EVENT_LOOP_STALL_THRESHOLD_SECONDS
    detector.stop()


def _short_stall_detector(
    monkeypatch: pytest.MonkeyPatch,
    *,
    stack_threshold_seconds: float = 0.25,
) -> tuple[EventLoopStallDetector, list[None]]:
    """Return a detector whose loop-thread stack snapshots are deterministic and counted."""
    detector = EventLoopStallDetector(heartbeat_interval_seconds=0.05, stack_threshold_seconds=stack_threshold_seconds)
    detector._loop_thread_ident = 1
    captures: list[None] = []

    def capture_frames() -> dict[int, _FakeFrame]:
        captures.append(None)
        return {1: _FakeFrame()}

    monkeypatch.setattr(sys, "_current_frames", capture_frames)
    monkeypatch.setattr(traceback, "format_stack", lambda *_args, **_kwargs: ["blocking-frame"])
    return detector, captures


def test_short_stall_logs_mid_stall_stack_with_total_lag_after_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sub-second stall keeps the stack sampled while blocked and reports the full lag once."""
    detector, captures = _short_stall_detector(monkeypatch)

    with capture_logs() as logs:
        detector._observe_short_stall(1.2, 1.0)  # 150 ms late: below the threshold
        detector._observe_short_stall(1.35, 1.0)  # 300 ms late: sample now, report later
        assert logs == []
        detector._observe_short_stall(1.4, 1.0)  # still the same stall
        detector._observe_short_stall(1.6, 1.55)  # the late heartbeat finally ran

    assert len(captures) == 1
    [entry] = logs
    assert entry["event"] == "event_loop_stall_stack"
    assert entry["lag_ms"] == 500.0
    assert entry["stack_lag_ms"] == 300.0
    assert entry["threshold_ms"] == 250.0
    assert entry["stack"] == "blocking-frame"
    assert entry["suppressed_count"] == 0


def test_short_stall_stacks_share_a_cooldown_and_count_suppressed_stalls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Subsecond stalls share a cooldown, and a pending stall can outlast it."""
    detector, captures = _short_stall_detector(monkeypatch)

    with capture_logs() as logs:
        for last_beat in (1.0, 3.0, 5.0):
            detector._observe_short_stall(last_beat + 0.4, last_beat)
            detector._observe_short_stall(last_beat + 0.5, last_beat + 0.45)
        detector._observe_short_stall(11.2, 10.8)  # Still in cooldown.
        detector._observe_short_stall(11.45, 10.8)  # Cooldown ended while still subsecond.
        detector._observe_short_stall(11.55, 11.5)

    assert len(captures) == 2
    assert [(entry["event"], entry["stack_lag_ms"], entry["suppressed_count"]) for entry in logs] == [
        ("event_loop_stall_stack", 350.0, 0),
        ("event_loop_stall_stack", 600.0, 2),
    ]


def test_seconds_long_stalls_each_capture_once_during_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a recovered stall that never got sampled counts as suppressed."""
    detector, captures = _short_stall_detector(monkeypatch)

    with capture_logs() as logs:
        for last_beat, polls, recovery in (
            (1.0, (1.4,), 1.5),  # Starts cooldown.
            (2.0, (2.4, 2.45), 2.5),  # Recovers without a snapshot.
            (3.0, (4.55, 4.8), 4.95),  # Already seconds-long when first observed.
            (5.0, (5.4, 6.02, 6.05, 6.5), 7.15),  # Crosses one second of lag while suppressed.
        ):
            for now in polls:
                detector._observe_short_stall(now, last_beat)
            detector._observe_short_stall(recovery + 0.05, recovery)

    assert len(captures) == 3
    assert [(entry["lag_ms"], entry["stack_lag_ms"], entry["suppressed_count"]) for entry in logs] == [
        (450.0, 350.0, 0),
        (1900.0, 1500.0, 1),
        (2100.0, 1000.0, 0),
    ]


def test_seconds_long_stall_still_honors_configured_stack_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bypassing cooldown does not lower a stack threshold above one second."""
    detector, captures = _short_stall_detector(monkeypatch, stack_threshold_seconds=1.5)

    with capture_logs() as logs:
        detector._observe_short_stall(1.65, 0.0)
        detector._observe_short_stall(1.8, 1.75)
        detector._observe_short_stall(4.4, 3.0)  # Already over one second, but below the threshold.
        detector._observe_short_stall(4.65, 3.0)
        detector._observe_short_stall(5.0, 4.95)

    assert len(captures) == 2
    assert [(entry["threshold_ms"], entry["stack_lag_ms"]) for entry in logs] == [(1500.0, 1600.0), (1500.0, 1600.0)]


@pytest.mark.asyncio
async def test_detector_samples_the_stack_of_a_sub_second_stall() -> None:
    """A stall far below the long-stall threshold still names the blocking frame."""
    detector = EventLoopStallDetector(heartbeat_interval_seconds=0.02, stack_threshold_seconds=0.1)
    with capture_logs() as logs:
        detector.start()
        await asyncio.sleep(0.1)
        time.sleep(0.4)  # noqa: ASYNC251 - deliberately block the event loop.
        await asyncio.sleep(0.2)
        detector.stop()

    [entry] = [entry for entry in logs if entry["event"] == "event_loop_stall_stack"]
    assert "time.sleep(0.4)" in entry["stack"]
    assert entry["lag_ms"] >= 300
    assert entry["stack_lag_ms"] >= 100
    assert _stall_logs(logs) == []


def test_stack_threshold_defaults_and_env_override() -> None:
    """Stack sampling defaults to 250 ms; zero or negative disables only the sampling."""
    assert event_loop_stall_stack_threshold_seconds(_fake_runtime_paths()) == 0.25
    assert event_loop_stall_stack_threshold_seconds(_fake_runtime_paths(**{_EVENT_LOOP_STALL_STACK_ENV: "0.1"})) == 0.1
    assert event_loop_stall_stack_threshold_seconds(_fake_runtime_paths(**{_EVENT_LOOP_STALL_STACK_ENV: "0"})) is None


@pytest.mark.asyncio
async def test_start_helper_polls_fast_enough_to_sample_sub_second_stalls() -> None:
    """The watcher polls within a fifth of the stack threshold, or as before when sampling is off."""
    detector = start_event_loop_stall_detector(_fake_runtime_paths())
    assert detector is not None
    detector.stop()
    assert detector.stack_threshold_seconds == 0.25
    assert detector.poll_interval_seconds == pytest.approx(0.05)

    detector = start_event_loop_stall_detector(_fake_runtime_paths(**{_EVENT_LOOP_STALL_STACK_ENV: "-1"}))
    assert detector is not None
    detector.stop()
    assert detector.stack_threshold_seconds is None
    assert detector.poll_interval_seconds == 1.0


def test_gc_timing_is_deferred_and_keeps_collecting_thread_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Collection callbacks never log; their captured clocks survive deferred reporting."""
    detector = _detector()
    detector._gc_tracking = True
    monotonic = iter((10.0, 12.0))
    cpu = iter((3.0, 4.5))
    monkeypatch.setattr(time_module, "monotonic", lambda: next(monotonic))
    monkeypatch.setattr(time_module, "thread_time", lambda: next(cpu))
    with capture_logs() as logs:
        detector._gc_callback("start", {"generation": 2})
        detector._gc_callback("stop", {"generation": 2, "collected": 7, "uncollectable": 1})
        assert logs == []
        detector._report_gc()
        detector._report_gc()
    assert len(logs) == 1
    assert logs[0]["event"] == "event_loop_gc_collection"
    assert logs[0]["duration_seconds"] == 2.0
    assert logs[0]["thread_cpu_seconds"] == 1.5
    assert logs[0]["generation"] == 2
    assert logs[0]["collected"] == 7
    assert logs[0]["uncollectable"] == 1
    assert logs[0]["thread_ident"] == threading.get_ident()


def test_gc_records_are_bounded_and_report_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unavailable watcher cannot accumulate unbounded diagnostic records."""
    detector = _detector()
    detector._gc_tracking = True
    ticks = iter(float(i) for i in range(600))
    monkeypatch.setattr(time_module, "monotonic", lambda: next(ticks))
    for _ in range(300):
        detector._gc_callback("start", {"generation": 0})
        detector._gc_callback("stop", {"generation": 0, "collected": 0, "uncollectable": 0})
    with capture_logs() as logs:
        detector._report_gc()
    collections = [entry for entry in logs if entry["event"] == "event_loop_gc_collection"]
    overflow = [entry for entry in logs if entry["event"] == "event_loop_gc_records_dropped"]
    assert 0 < len(collections) < 300
    assert sum(entry["count"] for entry in overflow) + len(collections) == 300


@pytest.mark.asyncio
async def test_gc_callback_follows_detector_lifecycle() -> None:
    """Stopping diagnostics removes only its callback and drops incomplete collection state."""
    import gc  # noqa: PLC0415

    detector = _detector()
    existing = list(gc.callbacks)
    detector.start()
    try:
        assert detector._gc_callback in gc.callbacks
        detector._gc_callback("start", {"generation": 2})
    finally:
        detector.stop()
    assert gc.callbacks == existing
    with capture_logs() as logs:
        detector._gc_callback("stop", {"generation": 2, "collected": 1, "uncollectable": 0})
        detector._report_gc()
    assert logs == []


def test_gc_overflow_count_survives_watcher_draining_during_record_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A queue that was full before a concurrent drain has not lost its next record."""
    detector = _detector()
    detector._gc_tracking = True
    ticks = iter(float(i) for i in range(2 * (event_loop_stall._MAX_GC_RECORDS + 1)))
    monkeypatch.setattr(time_module, "monotonic", lambda: next(ticks))
    for _ in range(event_loop_stall._MAX_GC_RECORDS):
        detector._gc_callback("start", {"generation": 0})
        detector._gc_callback("stop", {"generation": 0, "collected": 0, "uncollectable": 0})
    record_type = event_loop_stall._GcCollection

    def create_after_drain(*args: object) -> object:
        detector._report_gc()
        return record_type(*args)

    monkeypatch.setattr(event_loop_stall, "_GcCollection", create_after_drain)
    with capture_logs() as logs:
        detector._gc_callback("start", {"generation": 0})
        detector._gc_callback("stop", {"generation": 0, "collected": 0, "uncollectable": 0})
        detector._report_gc()
    assert len([entry for entry in logs if entry["event"] == "event_loop_gc_collection"]) == 129
    assert not any(entry["event"] == "event_loop_gc_records_dropped" for entry in logs)


@pytest.mark.asyncio
@pytest.mark.parametrize("lifecycle", ["running", "stopped", "stopped_before_start"])
async def test_detector_rejects_repeated_or_stopped_start_without_leaking_callback(lifecycle: str) -> None:
    """Rejected starts must neither replace owned resources nor retain global GC callbacks."""
    import gc  # noqa: PLC0415

    detector = _detector()
    existing_callbacks = list(gc.callbacks)
    first_thread = None
    try:
        if lifecycle != "stopped_before_start":
            detector.start()
            first_thread = detector._thread
        if lifecycle != "running":
            detector.stop()
        thread = detector._thread
        heartbeat = detector._heartbeat_handle
        callbacks = list(gc.callbacks)
        with pytest.raises(RuntimeError, match="only be started once"):
            detector.start()
        assert detector._thread is thread
        assert detector._heartbeat_handle is heartbeat
        assert gc.callbacks == callbacks
        detector.stop()
        assert gc.callbacks == existing_callbacks
    finally:
        detector.stop()
        # Keep the red regression run from leaving a callback or watcher behind.
        while detector._gc_callback in gc.callbacks:
            gc.callbacks.remove(detector._gc_callback)
        if first_thread is not None:
            first_thread.join(timeout=2.0)


def test_primary_shortens_the_gil_switch_interval() -> None:
    """The primary asks CPython to switch threads every 1 ms instead of every 5 ms."""
    with capture_logs() as logs:
        shorten_gil_switch_interval()
    assert sys.getswitchinterval() == pytest.approx(0.001)
    assert [entry["interval_seconds"] for entry in logs if entry["event"] == "gil_switch_interval_set"] == [0.001]
