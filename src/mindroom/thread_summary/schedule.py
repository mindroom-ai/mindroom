"""When a thread is due for its next automatic summary."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from mindroom.thread_summary.state import is_trusted_meta_notice, trusted_summary_metadata
from mindroom.thread_tag_vocabulary import claim_vocabulary_check

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage

__all__ = [
    "PASSIVE_THREAD_SUMMARY_MIN_MESSAGES",
    "THREAD_SUMMARY_BASELINES",
    "first_reply_reaches_first_threshold",
    "should_queue_thread_summary",
    "thread_summary_message_count_hint",
]

_PREQUEUE_CONCURRENCY_MARGIN = 2
# A new thread's first reply brings it to two messages: the prompt and the answer.
_NEW_THREAD_SIZE_AFTER_FIRST_REPLY = 2
PASSIVE_THREAD_SUMMARY_MIN_MESSAGES = _NEW_THREAD_SIZE_AFTER_FIRST_REPLY
_UNTITLED_FAILURE_COOLDOWN_SECONDS = 60.0


@dataclass
class _ThreadSummaryBaselines:
    """Each thread's summarized count, summary-write lock, and prompt-title state, shared by every bot in the process.

    A count only rises, and the trusted notices in a thread's history restore it after a restart.
    """

    _counts: dict[tuple[str, str], int] = field(default_factory=dict, init=False)
    _locks: defaultdict[tuple[str, str], asyncio.Lock] = field(
        default_factory=lambda: defaultdict(asyncio.Lock),
        init=False,
    )
    _provisional_titles: set[tuple[str, str, frozenset[str]]] = field(default_factory=set, init=False)
    _delivered_provisional_titles: set[tuple[str, str]] = field(default_factory=set, init=False)
    _superseded_provisional_titles: set[tuple[str, str]] = field(default_factory=set, init=False)
    _retry_after: dict[tuple[str, str], float] = field(default_factory=dict, init=False)
    _finalized: set[tuple[str, str]] = field(default_factory=set, init=False)

    def claim_provisional_title(self, room_id: str, thread_id: str, prompt_event_ids: Collection[str]) -> bool:
        """Claim one attempt per prompt set, leaving a larger split opening eligible if the earlier set was stale."""
        key = (room_id, thread_id, frozenset(prompt_event_ids))
        if key in self._provisional_titles:
            return False
        self._provisional_titles.add(key)
        return True

    def mark_provisional_title_delivered(self, room_id: str, thread_id: str) -> None:
        """Record a successful send before the provisional title reaches sync."""
        self._delivered_provisional_titles.add((room_id, thread_id))

    def provisional_title_delivered(self, room_id: str, thread_id: str) -> bool:
        """Return whether this process already sent a provisional title for the thread."""
        return (room_id, thread_id) in self._delivered_provisional_titles

    def supersede_provisional_title(self, room_id: str, thread_id: str) -> None:
        """Mark one thread's reply as delivered, so a prompt-only title not yet sent is stale and must not be."""
        self._superseded_provisional_titles.add((room_id, thread_id))

    def provisional_title_superseded(self, room_id: str, thread_id: str) -> bool:
        """Return whether a reply in one thread was delivered, which makes a prompt-only title stale."""
        return (room_id, thread_id) in self._superseded_provisional_titles

    def lock(self, room_id: str, thread_id: str) -> asyncio.Lock:
        """Return the lock every summary write to one thread holds."""
        return self._locks[room_id, thread_id]

    def count(self, room_id: str, thread_id: str) -> int:
        """Return the message count one thread was last summarized at, or 0."""
        return self._counts.get((room_id, thread_id), 0)

    def record(self, room_id: str, thread_id: str, message_count: int) -> None:
        """Raise one thread's summarized message count to ``message_count`` and clear any failure cooldown when positive."""
        if message_count > self.count(room_id, thread_id):
            self._counts[room_id, thread_id] = message_count
        if message_count > 0:
            self._retry_after.pop((room_id, thread_id), None)

    def record_failure_cooldown(
        self,
        room_id: str,
        thread_id: str,
        cooldown_seconds: float = _UNTITLED_FAILURE_COOLDOWN_SECONDS,
    ) -> None:
        """Delay retrying an untitled thread's failed summary pass until the cooldown elapses."""
        key = (room_id, thread_id)
        self._retry_after[key] = max(self._retry_after.get(key, 0.0), time.monotonic() + cooldown_seconds)

    def in_failure_cooldown(self, room_id: str, thread_id: str) -> bool:
        """Return whether an untitled thread's failed summary pass is still cooling down."""
        key = (room_id, thread_id)
        deadline = self._retry_after.get(key)
        if deadline is None:
            return False
        if time.monotonic() < deadline:
            return True
        self._retry_after.pop(key, None)
        return False

    def mark_finalized(self, room_id: str, thread_id: str) -> None:
        """Record that one thread's automatic summary and initial enrichment have completed."""
        self._finalized.add((room_id, thread_id))

    def is_finalized(self, room_id: str, thread_id: str) -> bool:
        """Return whether one thread's automatic summaries have completed."""
        return (room_id, thread_id) in self._finalized

    def next_threshold(self, room_id: str, thread_id: str, config: Config) -> int:
        """Return the message count at which one thread's next automatic summary is due."""
        last_summarized_count = self.count(room_id, thread_id)
        if last_summarized_count <= 0:
            return config.defaults.thread_summary_first_threshold
        return last_summarized_count + config.defaults.thread_summary_subsequent_interval


THREAD_SUMMARY_BASELINES = _ThreadSummaryBaselines()


def thread_summary_message_count_hint(
    thread_history: Sequence[ResolvedVisibleMessage],
    *,
    trusted_sender_ids: Collection[str],
) -> int:
    """Return the thread's size after the reply being sent, counted from the history the reply read.

    No room authorizer is at hand here, so only trusted notices are left out and a person's pin counts as a message.
    That can only over-count, which queues a pass a little early; the pass recounts under the full rules.
    """
    ordinary = sum(
        1
        for message in thread_history
        if trusted_summary_metadata(message, trusted_sender_ids=trusted_sender_ids) is None
        and not is_trusted_meta_notice(message, trusted_sender_ids=trusted_sender_ids)
    )
    return ordinary + 1


def first_reply_reaches_first_threshold(config: Config) -> bool:
    """Return whether the first automatic summary is due at a new thread's first reply.

    Only then may a prompt-only title come earlier; a higher first threshold keeps new threads untitled for longer.
    """
    return config.defaults.thread_summary_first_threshold <= _NEW_THREAD_SIZE_AFTER_FIRST_REPLY


def should_queue_thread_summary(
    room_id: str,
    thread_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    message_count_hint: int | None,
) -> bool:
    """Return whether summary generation or room-vocabulary upkeep is due."""
    summary_due = (
        not THREAD_SUMMARY_BASELINES.is_finalized(room_id, thread_id)
        and not THREAD_SUMMARY_BASELINES.in_failure_cooldown(room_id, thread_id)
        and (
            message_count_hint is None
            or message_count_hint
            >= THREAD_SUMMARY_BASELINES.next_threshold(room_id, thread_id, config) - _PREQUEUE_CONCURRENCY_MARGIN
        )
    )
    return summary_due or claim_vocabulary_check(
        room_id,
        config,
        runtime_paths,
        now=datetime.now(UTC),
    )
