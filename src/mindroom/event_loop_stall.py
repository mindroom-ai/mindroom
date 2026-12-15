"""Native-thread event-loop stall detector.

The asyncio watchdogs in this codebase cannot observe a blocked event loop:
they are loop-resident tasks, so they only run after the blockage has already
ended. This detector runs in a daemon ``threading.Thread`` instead. The loop
refreshes a monotonic heartbeat through a trivial repeating callback; when the
heartbeat goes stale the thread captures the loop thread's current stack via
``sys._current_frames()`` and logs it. That identifies the blocking code
without ptrace capabilities, so it works in hardened non-root containers
where external profilers such as py-spy cannot attach.

Minute summaries retain the scheduled and observed UTC times of the worst
heartbeat delay. Long-stall reports share a separate stack capture cooldown;
suppressed captures still emit brief detection and recovery records.

When the watcher observes lag above ``MINDROOM_EVENT_LOOP_STALL_STACK_THRESHOLD_SECONDS``
(default 0.25 s), it can sample the blocked loop's stack once per heartbeat and
log it as ``event_loop_stall_stack`` with the total lag on recovery. A 10 s
cooldown limits subsecond noise; a full second of scheduler lag can bypass the
cooldown, but not the configured stack threshold.
"""

from __future__ import annotations

import asyncio
import gc
import math
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from mindroom.logging_config import get_logger
from mindroom.timing import elapsed_ms_between

if TYPE_CHECKING:
    from types import FrameType

    from mindroom.constants import RuntimePaths

__all__ = [
    "EventLoopStallDetector",
    "event_loop_stall_stack_threshold_seconds",
    "shorten_gil_switch_interval",
    "start_event_loop_stall_detector",
]

logger = get_logger(__name__)

_EVENT_LOOP_STALL_THRESHOLD_ENV = "MINDROOM_EVENT_LOOP_STALL_THRESHOLD_SECONDS"
_DEFAULT_EVENT_LOOP_STALL_THRESHOLD_SECONDS = 5.0
_EVENT_LOOP_STALL_STACK_ENV = "MINDROOM_EVENT_LOOP_STALL_STACK_THRESHOLD_SECONDS"
_DEFAULT_EVENT_LOOP_STALL_STACK_SECONDS = 0.25
_STALL_STACK_COOLDOWN_SECONDS = 10.0
_STALL_STACK_COOLDOWN_BYPASS_SECONDS = 1.0
_HEARTBEAT_INTERVAL_SECONDS = 0.05
_SCHEDULER_LAG_WINDOW_SECONDS = 60.0
_REPEAT_LOG_INTERVAL_SECONDS = 30.0
_THREAD_JOIN_TIMEOUT_SECONDS = 2.0
_MAX_OTHER_THREAD_STACKS = 8
_MAX_STACK_FRAMES = 32
# Eight one-thousand-character stacks bound stack text to eight thousand characters.
_MAX_OTHER_THREAD_STACK_CHARACTERS = 1_000
_STACK_TRUNCATION_MARKER = "\n...\n"
_GC_REPORT_THRESHOLD_SECONDS = 0.05
_MAX_GC_RECORDS = 128
_GIL_SWITCH_INTERVAL_SECONDS = 0.001


def _event_loop_stall_threshold_seconds(runtime_paths: RuntimePaths) -> float:
    """Return the stall threshold; zero or negative disables the detector."""
    raw = (runtime_paths.env_value(_EVENT_LOOP_STALL_THRESHOLD_ENV) or "").strip()
    if not raw:
        return _DEFAULT_EVENT_LOOP_STALL_THRESHOLD_SECONDS
    return float(raw)


def event_loop_stall_stack_threshold_seconds(runtime_paths: RuntimePaths) -> float | None:
    """Return the threshold from ``MINDROOM_EVENT_LOOP_STALL_STACK_THRESHOLD_SECONDS``.

    It also controls RelateDB slow-operation warnings even when the stall detector is disabled.
    Zero or negative disables both stack sampling and slow-operation warnings.
    """
    raw = (runtime_paths.env_value(_EVENT_LOOP_STALL_STACK_ENV) or "").strip()
    seconds = float(raw) if raw else _DEFAULT_EVENT_LOOP_STALL_STACK_SECONDS
    return seconds if seconds > 0 else None


def _truncate_stack(stack: str) -> str:
    """Return a bounded stack suffix while preserving its active tail."""
    if len(stack) <= _MAX_OTHER_THREAD_STACK_CHARACTERS:
        return stack
    tail_length = _MAX_OTHER_THREAD_STACK_CHARACTERS - len(_STACK_TRUNCATION_MARKER)
    return f"{_STACK_TRUNCATION_MARKER}{stack[-tail_length:]}"


def _frame_chain_exceeds_limit(frame: FrameType, frame_limit: int) -> bool:
    """Return whether walking at most ``frame_limit`` frames omits an ancestor."""
    older_frame: FrameType | None = frame
    for _ in range(frame_limit):
        older_frame = older_frame.f_back
        if older_frame is None:
            return False
    return True


def _format_bounded_stack(frame: FrameType) -> tuple[str, bool]:
    """Format one stack and report whether its frame or character limit applied."""
    frame_limit_truncated = _frame_chain_exceeds_limit(frame, _MAX_STACK_FRAMES)
    full_stack = "".join(traceback.format_stack(frame, limit=_MAX_STACK_FRAMES))
    stack = _truncate_stack(full_stack)
    return stack, frame_limit_truncated or len(stack) < len(full_stack)


@dataclass(frozen=True)
class _Heartbeat:
    """One atomically published heartbeat and its matching process CPU baseline."""

    monotonic_seconds: float
    process_cpu_seconds: float


@dataclass(frozen=True, slots=True)
class _ShortStall:
    """One stall above the stack threshold, held until its heartbeat recovers."""

    beat: float
    """Monotonic time of the last heartbeat before the stall."""
    diagnostics: dict[str, object] | None
    """Stack evidence sampled mid-stall, or None while waiting out the cooldown."""


@dataclass(frozen=True, slots=True)
class _GcCollection:
    """Scalar collection evidence retained until the watcher can report it."""

    sequence: int
    generation: int
    started_at: float
    duration_seconds: float
    thread_cpu_seconds: float
    thread_ident: int
    collected: int
    uncollectable: int


class EventLoopStallDetector:
    """Watch one event loop's heartbeat from a native daemon thread."""

    def __init__(
        self,
        *,
        threshold_seconds: float = _DEFAULT_EVENT_LOOP_STALL_THRESHOLD_SECONDS,
        heartbeat_interval_seconds: float = _HEARTBEAT_INTERVAL_SECONDS,
        repeat_log_interval_seconds: float = _REPEAT_LOG_INTERVAL_SECONDS,
        poll_interval_seconds: float | None = None,
        stack_threshold_seconds: float | None = _DEFAULT_EVENT_LOOP_STALL_STACK_SECONDS,
    ) -> None:
        """Configure thresholds; ``start()`` arms the heartbeat and thread."""
        if not math.isfinite(heartbeat_interval_seconds) or heartbeat_interval_seconds <= 0:
            msg = "heartbeat_interval_seconds must be finite and > 0"
            raise ValueError(msg)
        self.threshold_seconds = threshold_seconds
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.repeat_log_interval_seconds = repeat_log_interval_seconds
        self.stack_threshold_seconds = stack_threshold_seconds
        default_poll_interval_seconds = max(min(1.0, threshold_seconds / 2), 0.01)
        if stack_threshold_seconds is not None:
            # Poll several times per short stall so its stack is sampled while the loop is blocked.
            default_poll_interval_seconds = min(default_poll_interval_seconds, max(stack_threshold_seconds / 5, 0.01))
        self.poll_interval_seconds = poll_interval_seconds or default_poll_interval_seconds
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread_ident: int | None = None
        self._heartbeat_handle: asyncio.TimerHandle | None = None
        self._heartbeat = _Heartbeat(monotonic_seconds=0.0, process_cpu_seconds=0.0)
        self._stalled_beat: float | None = None
        self._next_repeat_log: float = 0.0
        self._short_stall: _ShortStall | None = None
        self._next_short_stall_stack: float = 0.0
        self._suppressed_short_stall_stacks = 0
        self._scheduler_lag_samples: deque[tuple[float, float, float]] = deque(
            maxlen=max(1, math.ceil(_SCHEDULER_LAG_WINDOW_SECONDS / heartbeat_interval_seconds)),
        )
        self._scheduler_lag_window_started_at: float = 0.0
        self._scheduler_lag_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._gc_tracking = False
        self._gc_started: tuple[float, float, float, int] | None = None
        self._gc_records: deque[_GcCollection] = deque(maxlen=_MAX_GC_RECORDS)
        self._gc_sequence = 0
        self._gc_reported = 0

    def start(self) -> None:
        """Arm this one-shot detector on the running loop and start its watcher."""
        if self._loop is not None or self._stop_event.is_set():
            msg = "Event-loop stall detector can only be started once"
            raise RuntimeError(msg)
        self._loop = asyncio.get_running_loop()
        self._loop_thread_ident = threading.get_ident()
        self._heartbeat = _Heartbeat(
            monotonic_seconds=time.monotonic(),
            process_cpu_seconds=time.process_time(),
        )
        self._scheduler_lag_window_started_at = time.monotonic()
        self._schedule_heartbeat(self._loop.time() + self.heartbeat_interval_seconds)
        self._thread = threading.Thread(
            target=self._watch,
            name="event-loop-stall-detector",
            daemon=True,
        )
        self._gc_tracking = True
        gc.callbacks.append(self._gc_callback)
        self._thread.start()
        logger.info(
            "event_loop_stall_detector_started",
            threshold_seconds=self.threshold_seconds,
            heartbeat_interval_seconds=self.heartbeat_interval_seconds,
            stack_threshold_seconds=self.stack_threshold_seconds,
        )

    def stop(self) -> None:
        """Stop the watcher thread and disarm the heartbeat."""
        self._gc_tracking = False
        if self._gc_callback in gc.callbacks:
            gc.callbacks.remove(self._gc_callback)
        self._gc_started = None
        self._gc_records.clear()
        self._stop_event.set()
        if self._heartbeat_handle is not None:
            self._heartbeat_handle.cancel()
            self._heartbeat_handle = None
        if self._thread is not None:
            self._thread.join(timeout=_THREAD_JOIN_TIMEOUT_SECONDS)
            self._thread = None

    def _gc_callback(self, phase: str, info: dict[str, int]) -> None:
        """Record slow collections without logging, locks, or heap inspection.

        GC invokes this on the collecting thread. Blocking on a lock here can
        deadlock a thread suspended by collection, so only publish bounded scalar
        records; the watcher owns formatting and logging.
        """
        if not self._gc_tracking:
            return
        if phase == "start":
            self._gc_started = (time.monotonic(), time.time(), time.thread_time(), threading.get_ident())
            return
        started = self._gc_started
        self._gc_started = None
        if started is None or phase != "stop":
            return
        monotonic, wall_time, cpu, thread_ident = started
        duration = time.monotonic() - monotonic
        thread_cpu = time.thread_time() - cpu
        if duration < _GC_REPORT_THRESHOLD_SECONDS:
            return
        self._gc_sequence += 1
        self._gc_records.append(
            _GcCollection(
                self._gc_sequence,
                info["generation"],
                wall_time,
                duration,
                thread_cpu,
                thread_ident,
                info["collected"],
                info["uncollectable"],
            ),
        )

    def _report_gc(self) -> None:
        """Drain at most one bounded batch outside the collecting callback."""
        dropped = 0
        for _ in range(len(self._gc_records)):
            try:
                record = self._gc_records.popleft()
            except IndexError:  # stop() may discard pending evidence concurrently.
                break
            # Sequence gaps remain accurate if the watcher drains while a new
            # record is being built; checking queue fullness in the producer does not.
            dropped += record.sequence - self._gc_reported - 1
            self._gc_reported = record.sequence
            logger.info(
                "event_loop_gc_collection",
                generation=record.generation,
                started_at=datetime.fromtimestamp(record.started_at, UTC).isoformat(timespec="milliseconds"),
                duration_seconds=round(record.duration_seconds, 6),
                thread_cpu_seconds=round(record.thread_cpu_seconds, 6),
                thread_ident=record.thread_ident,
                collected=record.collected,
                uncollectable=record.uncollectable,
            )
        if dropped:
            logger.info("event_loop_gc_records_dropped", count=dropped)

    def _schedule_heartbeat(self, scheduled_loop_time: float) -> None:
        """Schedule one heartbeat while retaining its requested loop time."""
        assert self._loop is not None
        scheduled_at = time.time() + (scheduled_loop_time - self._loop.time())
        self._heartbeat_handle = self._loop.call_at(scheduled_loop_time, self._beat, scheduled_loop_time, scheduled_at)

    def _beat(self, scheduled_loop_time: float, scheduled_at: float) -> None:
        """Refresh heartbeat, sample callback lag, and re-arm from actual loop time."""
        assert self._loop is not None
        actual_loop_time = self._loop.time()
        observed_at = time.time()
        self._heartbeat = _Heartbeat(
            monotonic_seconds=time.monotonic(),
            process_cpu_seconds=time.process_time(),
        )
        with self._scheduler_lag_lock:
            self._scheduler_lag_samples.append(
                (max(0.0, actual_loop_time - scheduled_loop_time), scheduled_at, observed_at),
            )
        if not self._stop_event.is_set():
            self._schedule_heartbeat(actual_loop_time + self.heartbeat_interval_seconds)

    def _report_scheduler_lag(self, now: float) -> None:
        """Emit one completed scheduler-lag window from the native watcher."""
        with self._scheduler_lag_lock:
            if now - self._scheduler_lag_window_started_at < _SCHEDULER_LAG_WINDOW_SECONDS:
                return
            samples = list(self._scheduler_lag_samples)
            self._scheduler_lag_samples.clear()
            self._scheduler_lag_window_started_at = now
        if not samples:
            return
        milliseconds = sorted(elapsed_ms_between(0.0, lag, ndigits=3) for lag, _, _ in samples)
        _, max_scheduled_at, max_observed_at = max(samples, key=lambda sample: sample[0])
        logger.info(
            "event_loop_scheduler_lag_summary",
            sample_count=len(milliseconds),
            p50_ms=_nearest_rank_percentile(milliseconds, 50),
            p95_ms=_nearest_rank_percentile(milliseconds, 95),
            p99_ms=_nearest_rank_percentile(milliseconds, 99),
            max_ms=milliseconds[-1],
            gc_collections_total=[generation["collections"] for generation in gc.get_stats()],
            # Wall-clock boundaries aid correlation; elapsed lag uses the monotonic clock.
            max_lag_scheduled_at=datetime.fromtimestamp(max_scheduled_at, UTC).isoformat(timespec="milliseconds"),
            max_lag_observed_at=datetime.fromtimestamp(max_observed_at, UTC).isoformat(timespec="milliseconds"),
        )

    def _loop_thread_stack(self, frames: dict[int, FrameType]) -> str | None:
        """Return the loop thread's current stack, formatted for logging."""
        if self._loop_thread_ident is None:
            return None
        frame = frames.get(self._loop_thread_ident)
        if frame is None:
            return None
        return "".join(traceback.format_stack(frame))

    def _other_thread_stacks(
        self,
        frames: dict[int, FrameType],
    ) -> tuple[list[dict[str, object]], int]:
        """Return bounded stacks from a frame snapshot, excluding loop and watcher."""
        current_ident = threading.get_ident()
        known_threads = {thread.ident: thread for thread in threading.enumerate() if thread.ident is not None}
        candidates = sorted(
            (thread_ident for thread_ident in frames if thread_ident not in {self._loop_thread_ident, current_ident}),
            key=lambda thread_ident: (
                known_threads[thread_ident].daemon if thread_ident in known_threads else True,
                known_threads[thread_ident].name if thread_ident in known_threads else f"thread-{thread_ident}",
                thread_ident,
            ),
        )
        stacks: list[dict[str, object]] = []
        for thread_ident in candidates[:_MAX_OTHER_THREAD_STACKS]:
            thread = known_threads.get(thread_ident)
            thread_name = thread.name if thread is not None else f"thread-{thread_ident}"
            stack, truncated = _format_bounded_stack(frames[thread_ident])
            stacks.append(
                {
                    "thread_name": thread_name,
                    "thread_ident": thread_ident,
                    "daemon": thread.daemon if thread is not None else None,
                    "stack": stack,
                    "truncated": truncated,
                },
            )
        return stacks, len(candidates) - len(stacks)

    def _stall_diagnostics(
        self,
        heartbeat: _Heartbeat,
        *,
        frames: dict[int, FrameType],
        current_process_cpu: float,
    ) -> dict[str, object]:
        """Capture process activity and competing Python work for one stall log."""
        other_thread_stacks, omitted_thread_stack_count = self._other_thread_stacks(frames)
        return {
            "process_cpu_seconds_since_heartbeat": round(
                max(0.0, current_process_cpu - heartbeat.process_cpu_seconds),
                3,
            ),
            "other_thread_stacks": other_thread_stacks,
            "omitted_thread_stack_count": omitted_thread_stack_count,
        }

    def _note_stall_ended(self, fresh_beat: float) -> None:
        """Log the end of one stall using the heartbeat gap as its duration."""
        assert self._stalled_beat is not None
        logger.warning(
            "event_loop_stall_ended",
            stall_duration_seconds=round(fresh_beat - self._stalled_beat, 3),
        )
        self._stalled_beat = None

    def _note_stalled(self, now: float, heartbeat: _Heartbeat) -> None:
        """Log each stall while sharing one stack-capture budget across incidents."""
        last_beat = heartbeat.monotonic_seconds
        stalled_for_seconds = round(now - last_beat, 3)
        new_stall = self._stalled_beat is None
        if new_stall:
            self._stalled_beat = last_beat
        elif now < self._next_repeat_log:
            return
        stack_capture_suppressed = now < self._next_repeat_log
        diagnostics: dict[str, object] = {}
        if not stack_capture_suppressed:
            self._next_repeat_log = now + self.repeat_log_interval_seconds
            current_process_cpu = time.process_time()
            frames = sys._current_frames()
            diagnostics = {
                "stack": self._loop_thread_stack(frames),
                **self._stall_diagnostics(heartbeat, frames=frames, current_process_cpu=current_process_cpu),
            }
        logger.error(
            "event_loop_stall_detected" if new_stall else "event_loop_stall_ongoing",
            stalled_for_seconds=stalled_for_seconds,
            threshold_seconds=self.threshold_seconds,
            stack_capture_suppressed=stack_capture_suppressed,
            **diagnostics,
        )

    def _observe_short_stall(self, now: float, last_beat: float) -> None:
        """Sample the loop stack during a short stall and log it once the heartbeat recovers.

        The stack must be formatted mid-stall because a live frame's line number
        moves on as soon as the loop resumes. The total lag is known only after
        the late heartbeat runs, so one record carries both.
        """
        assert self.stack_threshold_seconds is not None
        stall = self._short_stall
        if stall is not None and last_beat != stall.beat:
            self._short_stall = None
            if stall.diagnostics is None:
                self._suppressed_short_stall_stacks += 1
            else:
                logger.warning(
                    "event_loop_stall_stack",
                    lag_ms=elapsed_ms_between(stall.beat + self.heartbeat_interval_seconds, last_beat),
                    threshold_ms=elapsed_ms_between(0.0, self.stack_threshold_seconds),
                    **stall.diagnostics,
                )
            stall = None
        lag_seconds = now - (last_beat + self.heartbeat_interval_seconds)
        if (stall is not None and stall.diagnostics is not None) or lag_seconds <= self.stack_threshold_seconds:
            return
        if now < self._next_short_stall_stack and lag_seconds < _STALL_STACK_COOLDOWN_BYPASS_SECONDS:
            if stall is None:
                self._short_stall = _ShortStall(beat=last_beat, diagnostics=None)
            return
        self._next_short_stall_stack = now + _STALL_STACK_COOLDOWN_SECONDS
        diagnostics: dict[str, object] = {
            "stack_lag_ms": elapsed_ms_between(0.0, lag_seconds),
            "stack": self._loop_thread_stack(sys._current_frames()),
            "suppressed_count": self._suppressed_short_stall_stacks,
        }
        self._suppressed_short_stall_stacks = 0
        self._short_stall = _ShortStall(beat=last_beat, diagnostics=diagnostics)

    def _watch(self) -> None:
        """Poll the heartbeat off-loop and log stalls with the blocking stack."""
        while not self._stop_event.wait(self.poll_interval_seconds):
            now = time.monotonic()
            self._report_gc()
            self._report_scheduler_lag(now)
            heartbeat = self._heartbeat
            last_beat = heartbeat.monotonic_seconds
            if self.stack_threshold_seconds is not None:
                self._observe_short_stall(now, last_beat)
            if self._stalled_beat is not None and last_beat != self._stalled_beat:
                self._note_stall_ended(last_beat)
            if now - last_beat > self.threshold_seconds:
                self._note_stalled(now, heartbeat)


def shorten_gil_switch_interval() -> None:
    """Set CPython's GIL switch interval to 1 ms instead of the default 5 ms.

    The loop releases the GIL around every SQLite statement, socket write and
    selector poll. While worker threads run Python, the loop usually waits about
    a switch interval to get it back, so a callback with tens of such calls
    stalled for hundreds of milliseconds. A shorter interval makes those waits
    shorter; it does not help while another thread is inside one long C call.
    The 2026-09-07 startup trial in ``docs/dev/2026-09-07-ledger-write-ownership.md``
    showed no startup improvement; this setting targets event-loop heartbeat
    latency under sustained CPU contention from worker threads, where it improves.
    """
    sys.setswitchinterval(_GIL_SWITCH_INTERVAL_SECONDS)
    logger.info("gil_switch_interval_set", interval_seconds=_GIL_SWITCH_INTERVAL_SECONDS)


def _nearest_rank_percentile(samples: list[float], percentile: int) -> float:
    """Return one nearest-rank percentile from sorted non-empty samples."""
    return samples[math.ceil(len(samples) * percentile / 100) - 1]


def start_event_loop_stall_detector(runtime_paths: RuntimePaths) -> EventLoopStallDetector | None:
    """Start a detector for the running loop unless disabled via the env knob."""
    threshold_seconds = _event_loop_stall_threshold_seconds(runtime_paths)
    if threshold_seconds <= 0:
        logger.info("event_loop_stall_detector_disabled", env_var=_EVENT_LOOP_STALL_THRESHOLD_ENV)
        return None
    detector = EventLoopStallDetector(
        threshold_seconds=threshold_seconds,
        stack_threshold_seconds=event_loop_stall_stack_threshold_seconds(runtime_paths),
    )
    detector.start()
    return detector
