"""Sub-agent runs as ``io.mindroom.subagents`` frames, sent by one publisher per sending account and room.

A run's frames have the live reply frame's structure, so one delta format serves both: the run's transcript is
projected into a reply's live documents, and ``meta`` says whose run it is and where it stands.
"""

from __future__ import annotations

import asyncio
import math
from bisect import bisect_left
from contextlib import suppress
from contextvars import Context
from dataclasses import dataclass
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING, Any, Protocol

from mindroom.background_tasks import create_background_task
from mindroom.delegation.state import TERMINAL_CHILD_STATUSES, caller_tool_call_id
from mindroom.live_frames.frames import FRAME_VERSION, LiveDocs, live_delta, new_publisher_id
from mindroom.live_frames.transport import (
    RETRY_BACKOFF_SECONDS,
    LiveSendOutcome,
    frame_fits,
    homeserver_relays_live_frames,
    send_live_frame,
)
from mindroom.llm.events import ReportedCall
from mindroom.logging_config import get_logger
from mindroom.tool_system.events import (
    append_stream_text,
    complete_pending_tool_block,
    format_tool_started_event,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import nio

    from mindroom.delegation.activity import SubagentSnapshot

__all__ = ["RunFrameStream", "publish", "publish_stream", "stop_stream"]

logger = get_logger(__name__)

_SUBAGENT_EVENT_TYPE = "io.mindroom.subagents"

# At most 8 frames a second per account and room. Together with the account's reply frames, 10 a second for each of 50
# replies, that stays under the homeserver's 600 events a second per sender and room.
_SEND_INTERVAL_SECONDS = 0.125
# Less often than a reply's snapshots, because a run's snapshots are bigger and share the room's frame buffer with
# reply frames. A snapshot this often lets a client that missed frames catch up and tells clients a working run is
# still live; a paused run, which can wait for hours, goes quiet instead.
_SNAPSHOT_INTERVAL_SECONDS = 10.0
_WORKING_STATUSES = frozenset({"running", "awaiting_approval"})
# How long a homeserver whose relay check failed or said no gets no frames, so its runs' updates neither start a
# publisher nor ask it again.
_RELAY_OFF_SECONDS = 60.0
# Each value of a run's model object, which config does not bound, so the frame without any text still fits.
_MAX_MODEL_CHARACTERS = 200

type _Frame = dict[str, object]


class _FrameStream(Protocol):
    """One run's frames as the publisher of its account and room sends them, whatever they show."""

    # Whether the stream's latest state has not gone out yet.
    dirty: bool

    @property
    def status(self) -> str:
        """The latest status of the run."""

    @property
    def ended(self) -> bool:
        """Whether the run has ended, so the next frame is the stream's last."""

    def keepalive_at(self) -> float:
        """Return when the run owes clients its next snapshot though nothing changed; `math.inf` for never."""

    async def send_next(self, client: nio.AsyncClient, room_id: str, now: float) -> LiveSendOutcome | None:
        """Send the latest state as the next frame; return the outcome, None when there was nothing to send."""


def _run_docs(snapshot: SubagentSnapshot, *, previews: bool, progress: bool = True, text_cut: int = 0) -> LiveDocs:
    """Return a run's transcript as a reply's live documents, without its oldest ``text_cut`` characters of text.

    Text items are the Markdown; each tool item adds the marker line a reply shows for it, numbered by its entry in
    ``tools``, which carries previews only when ``previews``, running progress only when ``previews`` and ``progress``,
    always the call's ``started_at``, and ``ended_at`` once completed or settled. The documents stream while the run works.
    """
    md = ""
    tools: list[dict[str, object]] = []
    for item in snapshot.items:
        if item.kind == "text":
            # Text items meet only where a cut or the tool row cap removed what was between them.
            md = append_stream_text(md, item.text[text_cut:], separate=True)
            text_cut = max(0, text_cut - len(item.text))
            continue
        assert item.tool is not None
        tool_index = len(tools) + 1
        call = ReportedCall(tool_call_id=item.tool_call_id or "", tool_name=item.tool.tool_name, tool_args=None)
        marker, _ = format_tool_started_event(call, tool_index)
        if item.state != "running":
            marker = complete_pending_tool_block(marker, item.tool.tool_name, tool_index)
        md = append_stream_text(md, marker, marker=True)
        # Activity already projected and capped these public fields before dropping the full call.
        entry: dict[str, object] = {"type": item.tool.type, "tool_name": item.tool.tool_name}
        if previews:
            fields = {
                "args_preview": item.tool.args_preview,
                "result_preview": item.tool.result_preview,
                "truncated": item.tool.truncated or None,
            }
            entry.update({key: value for key, value in fields.items() if value is not None})
        if item.tool.is_error and item.tool.type == "tool_call_completed":
            entry["is_error"] = True
        entry["started_at"] = item.started_at
        if item.ended_at is not None:
            entry["ended_at"] = item.ended_at
        if previews and progress and item.state == "running" and item.progress:
            entry["progress"] = item.progress
        tools.append(entry)
    status = "streaming" if snapshot.status in _WORKING_STATUSES else "pending"
    return LiveDocs(md=md, reasoning="", tools=tuple(tools), status=status, activity="")


def _run_meta(snapshot: SubagentSnapshot, *, full: bool) -> dict[str, object]:
    """Return what every frame says about its run; ``full``, for a snapshot, adds the task and an ended run's result."""
    model = snapshot.model or {"config": snapshot.model_name}
    meta: dict[str, object] = {
        "agent": snapshot.agent_name,
        "model": {key: value[:_MAX_MODEL_CHARACTERS] for key, value in model.items()},
        "subagent": snapshot.subagent_id,
        "caller": snapshot.caller_agent_name,
        "root": snapshot.root_caller_agent_name,
        "parent": snapshot.parent_delegation_id,
        "thread_id": snapshot.thread_id,
        "source": snapshot.source,
        "status": snapshot.status,
        "started_at": snapshot.started_at,
        "ended_at": snapshot.ended_at,
    }
    if caller_id := caller_tool_call_id(snapshot.caller_tool_call_id):
        meta["caller_tool_call_id"] = caller_id
    if snapshot.interrupted_by_restart:
        meta["interrupted_by_restart"] = True
    if full:
        meta["task"] = snapshot.task
        if snapshot.title:
            meta["title"] = snapshot.title
        if snapshot.status in TERMINAL_CHILD_STATUSES:
            meta["result"] = snapshot.result_preview
    return meta


def _fit_snapshot_task(frame: _Frame, task: str, fits: Callable[[_Frame], bool]) -> None:
    """Try the old 1,000-character preview plus an ellipsis, or less if that still does not fit."""
    if fits(frame):
        return
    meta = frame["meta"]
    assert isinstance(meta, dict)
    lengths = range(min(1_000, len(task)), -1, -1)

    def fits_task(length: int) -> bool:
        meta["task"] = task[:length] + "…"
        return fits(frame)

    if not fits_task(lengths[0]):
        index = bisect_left(lengths, True, lo=1, key=fits_task)
        meta["task"] = task[: lengths[index]] + "…" if index < len(lengths) else task


def _trimmed(before: SubagentSnapshot, after: SubagentSnapshot) -> bool:
    """Return whether the transcript caps removed items, or the start of the oldest text, between two snapshots."""
    oldest = next((item.text for item in before.items if item.kind == "text"), None)
    now_oldest = next((item.text for item in after.items if item.kind == "text"), "")
    return after.items_dropped != before.items_dropped or (oldest is not None and not now_oldest.startswith(oldest))


@dataclass(kw_only=True)
class RunFrameStream[Landed]:
    """Shared envelope, watermark, and send/ack transition for one live run stream."""

    sid: str
    seq: int = -1
    dirty: bool = True
    # The view of the last frame that landed; None makes the next frame a snapshot.
    landed: Landed | None = None
    snapshot_at: float = 0.0

    def envelope(self, run: str, meta: object, **part: object) -> _Frame:
        """Return the next frame envelope carrying *meta* and either `snapshot` or `delta`."""
        return {"v": FRAME_VERSION, "run": run, "sid": self.sid, "seq": self.seq + 1, "meta": meta, **part}

    async def send_frame(
        self,
        client: nio.AsyncClient,
        room_id: str,
        frame: _Frame,
        now: float,
        *,
        txn_prefix: str,
        event_type: str,
        view: Landed,
    ) -> LiveSendOutcome:
        """Send *frame* with the next sequence number and update watermark state from the outcome."""
        self.seq += 1
        outcome = await send_live_frame(
            client,
            room_id,
            frame,
            transaction_id=f"{txn_prefix}.{self.sid}.{self.seq}",
            event_type=event_type,
        )
        if outcome is LiveSendOutcome.SENT:
            self.landed = view
            if "snapshot" in frame:
                self.snapshot_at = now
        elif outcome is LiveSendOutcome.RETRY:
            self.landed = None
            self.dirty = True
        return outcome


@dataclass(kw_only=True)
class _Stream(RunFrameStream["tuple[SubagentSnapshot, LiveDocs]"]):
    """One subagent run's frames: its latest snapshot, preview toggle, and last snapshot fit."""

    snapshot: SubagentSnapshot
    previews: bool
    # How the last snapshot fitted the size limit: whether it kept previews, running progress, and how much of the
    # oldest text it cut. Deltas keep that fit, so they stay appends.
    fit: tuple[bool, bool, int] = (True, True, 0)

    @property
    def status(self) -> str:
        """The latest status of the run."""
        return self.snapshot.status

    @property
    def ended(self) -> bool:
        """Whether the run has ended."""
        return self.snapshot.status in TERMINAL_CHILD_STATUSES

    def keepalive_at(self) -> float:
        """Return when a working run owes clients its next snapshot; never for a paused or ended one."""
        return self.snapshot_at + _SNAPSHOT_INTERVAL_SECONDS if self.snapshot.status in _WORKING_STATUSES else math.inf

    async def send_next(self, client: nio.AsyncClient, room_id: str, now: float) -> LiveSendOutcome | None:
        """Send the latest snapshot as the next frame; return the outcome, None when nothing changed.

        The frame is a snapshot first, after a failed send, after the caps cut the transcript, when only meta changed,
        every 10 s, at the run's end, and when a delta would not fit; otherwise a delta from what landed last. Each
        frame's meta carries the run's usage, which alone sends no frame: it goes out with the next one.
        """
        snapshot, landed = self.snapshot, self.landed
        self.dirty = False
        fits = partial(frame_fits, client, room_id, event_type=_SUBAGENT_EVENT_TYPE)
        if (
            landed is None
            or snapshot.status in TERMINAL_CHILD_STATUSES
            or now - self.snapshot_at >= _SNAPSHOT_INTERVAL_SECONDS
            or _trimmed(landed[0], snapshot)
            or _run_meta(landed[0], full=False) != _run_meta(snapshot, full=False)
        ):
            frame, docs = self._fitted_snapshot(snapshot, fits)
        else:
            previews, progress, text_cut = self.fit
            docs = _run_docs(snapshot, previews=self.previews and previews, progress=progress, text_cut=text_cut)
            delta = live_delta(landed[1], docs)
            if not delta:
                return None
            frame = self._frame(snapshot, delta=delta)
            if not fits(frame):
                frame, docs = self._fitted_snapshot(snapshot, fits)
        return await self.send_frame(
            client,
            room_id,
            frame,
            now,
            txn_prefix="subagents",
            event_type=_SUBAGENT_EVENT_TYPE,
            view=(snapshot, docs),
        )

    def _frame(
        self,
        snapshot: SubagentSnapshot,
        *,
        docs: LiveDocs | None = None,
        delta: _Frame | None = None,
    ) -> _Frame:
        """Return the next frame of the run's stream, carrying either a whole snapshot, ``docs``, or a ``delta``."""
        meta = _run_meta(snapshot, full=docs is not None)
        if snapshot.usage is not None:
            # Not in ``_run_meta``, whose change alone sends a snapshot: each tool call changes the usage, and its
            # frame stays the delta that adds its row.
            meta["usage"] = dict(snapshot.usage)
        if docs is not None:
            return self.envelope(snapshot.delegation_id, meta, snapshot=docs.to_json())
        assert delta, "a delta frame carries at least one change"
        return self.envelope(snapshot.delegation_id, meta, delta=delta)

    def _fitted_snapshot(self, snapshot: SubagentSnapshot, fits: Callable[[_Frame], bool]) -> tuple[_Frame, LiveDocs]:
        """Fit a snapshot by dropping progress, previews, the oldest text, and finally shortening the task.

        Running progress is dropped before any text is cut. After that, the run's usage never costs the previews: a
        frame that would fit with previews if it left the usage out keeps both, without that much of the oldest text
        when the text is long enough.
        """

        def built(previews: bool, progress: bool, text_cut: int) -> tuple[_Frame, LiveDocs]:
            self.fit = (previews, progress, text_cut)
            docs = _run_docs(snapshot, previews=previews, progress=progress, text_cut=text_cut)
            return self._frame(snapshot, docs=docs), docs

        frame, docs = built(self.previews, self.previews, 0)
        if fits(frame):
            return frame, docs

        text_length = sum(len(item.text) for item in snapshot.items)

        def cut(previews: bool, progress: bool) -> tuple[_Frame, LiveDocs]:
            """Return the frame with the least cut of the oldest text that fits, else with a cut that does not."""

            def fits_cut(text_cut: int) -> bool:
                return fits(built(previews, progress, text_cut)[0])

            return built(previews, progress, bisect_left(range(text_length + 1), True, lo=1, key=fits_cut))

        if self.previews:
            has_progress = any("progress" in tool for tool in docs.tools)
            if has_progress:
                frame, docs = built(True, False, 0)
            if not fits(frame) and fits({**frame, "meta": _run_meta(snapshot, full=True)}):
                frame, docs = cut(True, not has_progress)
            if not fits(frame):
                frame, docs = built(False, False, 0)
            if fits(frame):
                return frame, docs

        # Uncapped tool names can still make the frame too large after cutting all the text.
        frame, docs = cut(False, False)
        _fit_snapshot_task(frame, snapshot.task, fits)
        return frame, docs


class _Publisher:
    """Send the frames of every run one account shows in one room, a sub-agent's or a workflow's, within one budget.

    One send is in flight at a time and sends are at least 125 ms apart, serving the runs with something to send in
    turn. A run's stream ends after the frame of its end, or when the room refuses one of its frames; such a run sends
    nothing more until it resumes from a pause or ends. The publisher stops when no stream remains.
    """

    def __init__(
        self,
        key: tuple[str, str],
        *,
        client: Callable[[], nio.AsyncClient | None],
        homeserver_url: str,
    ) -> None:
        self._key = key
        self._room_id = key[1]
        self._client = client
        self._homeserver_url = homeserver_url
        self._streams: dict[str, _FrameStream] = {}
        # The latest status of each unfinished run whose frame the room refused.
        self._refused: dict[str, str] = {}
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def stop(self, run: str) -> None:
        """Close *run*'s stream without disturbing the publisher's other runs."""
        self._streams.pop(run, None)
        self._refused.pop(run, None)
        self._wake.set()

    def update(self, run: str, status: str, *, ended: bool, put: Callable[[Any], _FrameStream]) -> None:
        """Queue a run's latest state for its next frame, starting the publisher when it is idle.

        *put* returns the run's stream with that state: a new one for None, else the one it is handed.
        """
        refused = self._refused.get(run)
        if refused is not None:
            resumed = refused == "paused" and status != "paused"
            if not ended and not resumed:
                self._refused[run] = status
                return
            del self._refused[run]
        self._streams[run] = put(self._streams.get(run))
        self._wake.set()
        if self._task is None or self._task.done():
            # Outside any turn's context: the frames of every run in the room go out from here.
            self._task = create_background_task(self._run(), name=f"subagent_frames_{self._room_id}", context=Context())

    async def _run(self) -> None:
        try:
            if await homeserver_relays_live_frames(self._homeserver_url):
                await self._send_frames()
            else:
                _RELAY_OFF_UNTIL[self._homeserver_url] = monotonic() + _RELAY_OFF_SECONDS
                self._refused.clear()
        except Exception:
            # Frames are best effort: a bug building or sending one ends the room's frames, never a run.
            logger.warning("subagent_frames_stopped_after_error", room_id=self._room_id, exc_info=True)
            self._refused.clear()
        finally:
            self._streams.clear()
            # A publisher that still holds refused runs stays, so their next updates are still ignored.
            if not self._refused and _PUBLISHERS.get(self._key) is self:
                del _PUBLISHERS[self._key]

    async def _send_frames(self) -> None:
        client_missing = False
        while self._streams:
            self._wake.clear()
            client = self._client()
            if client is None:
                if client_missing:
                    # The account had no client for a whole retry, as when its bot stopped: its frames end here.
                    self._refused.clear()
                    return
                client_missing = True
                await asyncio.sleep(RETRY_BACKOFF_SECONDS)
                continue
            client_missing = False
            outcome = await self._send_next(client)
            if outcome is None:
                if self._streams:
                    await self._wait()
            else:
                # A failed send waits longer, so a homeserver failing every send at once, as through a proxy while it
                # restarts, is not asked again every 125 ms.
                retried = outcome is LiveSendOutcome.RETRY
                await asyncio.sleep(RETRY_BACKOFF_SECONDS if retried else _SEND_INTERVAL_SECONDS)

    async def _send_next(self, client: nio.AsyncClient) -> LiveSendOutcome | None:
        """Send one frame of the first due stream with something new, which then waits behind the others."""
        now = monotonic()
        for run, stream in list(self._streams.items()):
            due = stream.dirty or now >= stream.keepalive_at()
            outcome = await stream.send_next(client, self._room_id, now) if due else None
            if outcome is None:
                continue
            if self._streams.get(run) is not stream:
                return outcome
            del self._streams[run]
            ended = stream.ended
            if outcome is LiveSendOutcome.STOP and not ended:
                self._refused[run] = stream.status
            elif stream.dirty or not ended:
                # A run that ended while its refused frame was in flight still gets its end's one attempt.
                self._streams[run] = stream
            return outcome
        return None

    async def _wait(self) -> None:
        """Wait for an update, or until a working run owes clients its next snapshot."""
        keepalive_at = min(stream.keepalive_at() for stream in self._streams.values())
        with suppress(TimeoutError):
            async with asyncio.timeout(None if keepalive_at == math.inf else max(0.0, keepalive_at - monotonic())):
                await self._wake.wait()


# The publisher of each sending account and room with runs to send.
_PUBLISHERS: dict[tuple[str, str], _Publisher] = {}
# Until when each homeserver that does not relay frames gets none.
_RELAY_OFF_UNTIL: dict[str, float] = {}


def publish(
    account: str,
    room_id: str,
    snapshot: SubagentSnapshot,
    *,
    previews: bool,
    client: Callable[[], nio.AsyncClient | None],
    homeserver_url: str,
) -> None:
    """Queue a run's latest snapshot as frames from ``account`` in ``room_id``, with tool previews only when ``previews``.

    ``client`` returns the account's live client at each send. For a minute after the homeserver's relay check failed or
    said no, a snapshot that would start a publisher is dropped; publishers already sending keep going.
    """

    def put(stream: _Stream | None) -> _Stream:
        if stream is None:
            return _Stream(sid=new_publisher_id(), snapshot=snapshot, previews=previews)
        stream.snapshot, stream.previews, stream.dirty = snapshot, previews, True
        return stream

    ended = snapshot.status in TERMINAL_CHILD_STATUSES
    publish_stream(
        account,
        room_id,
        snapshot.delegation_id,
        snapshot.status,
        ended=ended,
        put=put,
        client=client,
        homeserver_url=homeserver_url,
    )


def publish_stream(
    account: str,
    room_id: str,
    run: str,
    status: str,
    *,
    ended: bool,
    put: Callable[[Any], _FrameStream],
    client: Callable[[], nio.AsyncClient | None],
    homeserver_url: str,
) -> None:
    """Queue the latest state of ``run`` as frames from ``account`` in ``room_id``, paced with the account's others there.

    ``put`` returns the run's stream with that state (`_Publisher.update`).
    """
    publisher = _PUBLISHERS.get((account, room_id))
    if publisher is None:
        if monotonic() < _RELAY_OFF_UNTIL.get(homeserver_url, -math.inf):
            return
        publisher = _Publisher((account, room_id), client=client, homeserver_url=homeserver_url)
        _PUBLISHERS[(account, room_id)] = publisher
    publisher.update(run, status, ended=ended, put=put)


def stop_stream(account: str, room_id: str, run: str) -> None:
    """Close ``run``'s stream on ``(account, room_id)``'s publisher, if one is open."""
    if (publisher := _PUBLISHERS.get((account, room_id))) is not None:
        publisher.stop(run)
