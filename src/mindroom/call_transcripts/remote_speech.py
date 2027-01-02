"""Bounded, disposable media for the service's post-meeting remote speaker pass."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from threading import Event
from typing import TYPE_CHECKING

from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.call_transcripts.diarization import RemoteClip, attribute_remote
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.call_transcripts.diarization import DiarizationProvider
    from mindroom.call_transcripts.segments import SpeechSegment
    from mindroom.call_transcripts.store import StoredLine
    from mindroom.config.main import Config

__all__ = ["RemoteSpeech"]

logger = get_logger(__name__)
_CALL_BYTES = 128 * 1024**2
_TOTAL_BYTES = 256 * 1024**2
_MAX_CALLS = 64
_LIVE_RETENTION = 7200.0
_ENDED_RETENTION = 240.0  # The upload grace, the speaker pass, and some slack.

type _Splits = dict[str, tuple[SpeechSegment, ...]]


@dataclass(slots=True)
class _Capture:
    expires: float
    clips: dict[str, RemoteClip] = field(default_factory=dict)
    cost: int = 0
    seconds: float = 0.0


class RemoteSpeech:
    """Own ephemeral media from a newly started call through its one optional worker pass."""

    def __init__(self, *, max_clips: int, max_media_seconds: int) -> None:
        self._max_clips = max_clips
        self._max_media_seconds = max_media_seconds
        self._config: Config | None = None
        self._provider: DiarizationProvider | None = None
        self._pending: dict[str, _Capture] = {}
        self._active: tuple[str, float, asyncio.Task[_Splits]] | None = None
        self._used = 0
        # One lease per enabled binding, shared with admission and SQLite. Retiring it is irreversible.
        self.lease: Event | None = None

    def configure(self, config: Config | None, provider: DiarizationProvider | None) -> bool:
        """Invalidate retained audio and running work on config change or unbind, returning whether it changed."""
        config = config if provider is not None else None
        if config is self._config and provider == self._provider:
            return False
        if self.lease is not None:
            self.lease.set()
        self.lease = Event() if provider is not None else None
        for call_id in list(self._pending):
            self.discard(call_id)
        if self._active is not None:
            self.discard(self._active[0])
        self._config, self._provider = config, provider
        return True

    def begin(self, call_id: str, now: float, lease: Event | None) -> None:
        """Admit a new external call only; an abandoned capture is never recreated by later speech."""
        self.expire(now)
        if lease is not None and not lease.is_set() and len(self._pending) < _MAX_CALLS:
            self._pending[call_id] = _Capture(now + _LIVE_RETENTION)

    def end(self, call_id: str, ended_at: float) -> None:
        """Allow admitted late uploads, but never retain audio for the ordinary publication retry lifetime."""
        if capture := self._pending.get(call_id):
            capture.expires = min(capture.expires, ended_at + _ENDED_RETENTION)

    def collects(self, call_id: str, now: float) -> bool:
        """Request word estimates only for a recording with a still eligible RAM buffer."""
        self.expire(now)
        return call_id in self._pending

    def prepare_settlement(self, call_id: str, now: float) -> bool:
        """Free expired or untimed captures so they can use ordinary publication authorization."""
        self.expire(now)
        if capture := self._pending.get(call_id):
            if any(clip.words for clip in capture.clips.values()):
                return True
            self.discard(call_id)
        return False

    def retain(self, clip: RemoteClip, now: float) -> None:
        """Keep only committed original speech; any overflow drops the whole capture without a tombstone."""
        self.expire(now)
        call_id = clip.line.call_id
        if (capture := self._pending.get(call_id)) is None:
            return
        # Charge media plus its auxiliary Python metadata, including the original text held with the line.
        cost = len(clip.audio) + 256 * len(clip.words) + 4 * len(clip.line.text or "") + 512
        if (
            len(capture.clips) >= self._max_clips
            or capture.seconds + clip.line.seconds > self._max_media_seconds
            or capture.cost + cost > _CALL_BYTES
            or self._used + cost > _TOTAL_BYTES
        ):
            self.discard(call_id)
            return
        capture.clips[clip.line.id] = clip
        capture.cost += cost
        capture.seconds += clip.line.seconds
        self._used += cost

    def expire(self, now: float) -> None:
        """Enforce age limits whether or not a poster is available."""
        for call_id in [key for key, capture in self._pending.items() if now >= capture.expires]:
            self.discard(call_id)
        if self._active is not None and now >= self._active[1]:
            self.discard(self._active[0])

    def discard(self, call_id: str) -> None:
        """Drop RAM immediately, or cancel active work and hold its charge through child reaping."""
        if capture := self._pending.pop(call_id, None):
            self._used -= capture.cost
        if self._active is not None and self._active[0] == call_id:
            task = self._active[2]
            if not task.done() and not task.cancelling():
                task.cancel()

    async def infer(self, call_id: str, lines: Sequence[StoredLine], clock: Callable[[], float]) -> _Splits | None:
        """Consume the buffer once, only with complete coverage and an immediately free global slot."""
        self.expire(clock())
        if (capture := self._pending.pop(call_id, None)) is None:
            return None
        self._used -= capture.cost
        if self._provider is None or self._active is not None:
            return None
        originals = {line.id: line for line in lines if line.kind == "speech" and line.speaker_role == "remote"}
        if originals != {key: clip.line for key, clip in capture.clips.items()}:
            return None
        task = asyncio.create_task(attribute_remote(self._provider, [capture.clips[key] for key in originals]))
        self._active = (call_id, capture.expires, task)
        self._used += capture.cost
        try:
            async with asyncio.timeout(capture.expires - clock()):
                splits = await wait_for_future_until_complete(task, on_cancel=lambda: self.discard(call_id))
            return splits if clock() < capture.expires else {}
        except TimeoutError:
            pass
        except asyncio.CancelledError:
            owner = asyncio.current_task()
            if owner is not None and owner.cancelling():
                raise
        except Exception:
            # Never log worker errors, which may include data from the audio or its processing.
            logger.warning("call_remote_speaker_pass_failed")
        finally:
            self._active = None
            self._used -= capture.cost
        return {}
