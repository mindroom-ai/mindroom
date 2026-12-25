"""A redacted, capped snapshot of what one sub-agent run has done so far, and its coalesced hand-off to a sink."""

from __future__ import annotations

import asyncio
import json
import time
from bisect import bisect_right
from contextlib import suppress
from contextvars import Context
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from mindroom.background_tasks import create_background_task
from mindroom.constants import REDACTION_MAX_TEXT_INPUT_CHARS
from mindroom.delegation.state import (
    TERMINAL_CHILD_STATUSES,
    caller_tool_call_id,
    child_execution_identity,
    display_title,
)
from mindroom.logging_config import get_logger
from mindroom.redaction import REDACTION_FAILED, redact_sensitive_text
from mindroom.tool_system.events import (
    ToolTraceEntry,
    escape_tool_marker_name,
    format_tool_completed_event,
    format_tool_started_event,
)
from mindroom.tool_system.progress import append_bounded_text, shown_progress

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mindroom.delegation.state import DelegationChild
    from mindroom.llm.events import ToolCompleted, ToolStarted

__all__ = ["ActivityFeed", "SubagentSink", "SubagentSnapshot"]

logger = get_logger(__name__)

_FLUSH_INTERVAL_SECONDS = 0.25
_MAX_TEXT_CHARACTERS = 6_000
# Text past the cap is cut to this, so the text after a cut grows at its end until the next cut, and the frames that
# carry it are appends.
_CUT_TEXT_CHARACTERS = 5_000
_MAX_TOOL_ITEMS = 20
# An encrypted snapshot has 44,687 plaintext bytes; reserve ~34 kB for the result, model, title, caller link,
# tool rows with their markers, and the rest of the envelope after previews and transcript text are dropped.
_MAX_TASK_JSON_BYTES = 10_000
_MAX_RESULT_CHARACTERS = 1_000
# The JSON string contents of a displayed tool name, including its Markdown marker escapes.
_MAX_TOOL_NAME_JSON_BYTES = 64
_MAX_PREVIEW_CHARACTERS = 300
# Extra context in the bounded head scanned by _clip before it cuts the redacted text.
_REDACTION_MARGIN = 4_000

type _SubagentStatus = Literal["running", "awaiting_approval", "paused", "completed", "failed", "cancelled", "denied"]


@dataclass(frozen=True, slots=True)
class _SubagentItem:
    """One step of a sub-agent's transcript: a stretch of its text or one of its tool calls."""

    kind: Literal["text", "tool"]
    # kind "text": the child's words so far, redacted Markdown.
    text: str = ""
    # kind "tool": the public trace fields a shown tool row carries.
    tool: ToolTraceEntry | None = None
    tool_call_id: str | None = None
    state: Literal["running", "done", "error"] | None = None
    # kind "tool": Unix seconds when the call was first announced, kept when it resumes and completes, and reset when
    # a new start reuses a finished call's ID; None for a row that only a completion made.
    started_at: float | None = None
    # kind "tool": Unix seconds when the call finished or settled; None while running.
    ended_at: float | None = None
    # kind "tool": latest redacted live progress text while running; cleared on completion or settlement.
    progress: str | None = None


@dataclass(frozen=True, slots=True)
class SubagentSnapshot:
    """What one sub-agent run has done so far, redacted and capped."""

    delegation_id: str
    # The sub-agent this run is a turn of: the delegation ID of its first turn, which its later turns share.
    subagent_id: str
    # Set for a sub-agent's own sub-agent.
    parent_delegation_id: str | None
    caller_agent_name: str
    # The agent in the room whose turn started the delegation chain; the caller itself for a direct child.
    root_caller_agent_name: str
    agent_name: str
    # The configured model key the child runs on, which a mid-run switch updates.
    model_name: str
    source: Literal["delegate", "workflow"]
    # Redacted once at the start, capped at 10,000 bytes as an ASCII-escaped JSON string, with an ellipsis if cut.
    task: str
    thread_id: str | None
    status: _SubagentStatus
    started_at: float
    ended_at: float | None
    # Oldest first.
    items: tuple[_SubagentItem, ...]
    # How many older items the transcript caps removed.
    items_dropped: int
    # Redacted, at most 1,000 characters; set only once the run ended.
    result_preview: str | None
    # The ``model`` object of ``model_name`` that clients show, with its display name; the sink resolves it.
    model: Mapping[str, str] | None = None
    # What the run has used so far: the ``input_tokens``, cached ones included, and ``output_tokens`` of its requests
    # that ended, zero until the first did, the ``tool_calls`` it started, rows the caps removed included, and those tokens' ``cost_usd``,
    # left out when no model they used is priced. A feed's snapshot always has it.
    usage: Mapping[str, int | float] | None = None
    # Set on the failed end a turn gets when a shutdown stops its attempt, which its job may continue with a later turn.
    interrupted_by_restart: bool = False
    # What the call that started the sub-agent named it, on one line of at most 80 characters, redacted; empty for none.
    title: str = ""
    # The parent's tool_call_id that launched this child turn, at most 256 characters, if any.
    caller_tool_call_id: str | None = None


type SubagentSink = Callable[[SubagentSnapshot], None]


def _clip(text: str, limit: int) -> str:
    """Return the redacted head of ``text``, at most ``limit`` characters, redacting only a head with a margin past it."""
    return redact_sensitive_text(text[: limit + _REDACTION_MARGIN])[:limit]


def _clip_json(text: str, limit: int, *, suffix: str = "", encode: Callable[[str], str] = json.dumps) -> str:
    """Fit a string to its serialized size limit without cutting partway through an escape."""
    if len(encode(text)) <= limit:
        return text
    end = bisect_right(range(len(text)), limit, key=lambda n: len(encode(text[:n] + suffix)))
    return text[: end - 1] + suffix


def _clip_task(text: str) -> str:
    """Redact a bounded head of the prompt, then fit its nio JSON string, including quotes and any ellipsis."""
    end = min(len(text), REDACTION_MAX_TEXT_INPUT_CHARS)
    sliced = end < len(text)
    if sliced and not text[end].isspace():
        # Redaction can shrink the head enough to expose a token split by the scan limit.
        while end and not text[end - 1].isspace():
            end -= 1
    redacted = redact_sensitive_text(text[:end])
    shown = redacted + "…" if sliced else redacted
    return _clip_json(shown, _MAX_TASK_JSON_BYTES, suffix="…")


def _cut_preview(preview: str | None) -> tuple[str | None, bool]:
    """Return the redacted ``preview`` cut to the entry cap, and whether the cut removed anything."""
    if preview is None:
        return None, False
    redacted = redact_sensitive_text(preview)
    return redacted[:_MAX_PREVIEW_CHARACTERS], len(redacted) > _MAX_PREVIEW_CHARACTERS


def _text_length(items: list[_SubagentItem]) -> int:
    return sum(len(item.text) for item in items if item.kind == "text")


def _cut_oldest_text(items: list[_SubagentItem], excess: int) -> int:
    """Remove ``excess`` characters from the oldest text in place; return how many items it removed."""
    removed = 0
    index = 0
    while excess > 0 and index < len(items):
        item = items[index]
        if item.kind != "text":
            index += 1
            continue
        if len(item.text) > excess:
            items[index] = replace(item, text=item.text[excess:])
            break
        excess -= len(item.text)
        del items[index]
        removed += 1
    return removed


def _public_entry(entry: ToolTraceEntry) -> ToolTraceEntry:
    """Project a sub-agent tool row with bounded public name and previews."""
    args, result = entry.public_previews()
    args_preview, args_cut = _cut_preview(args)
    result_preview, result_cut = _cut_preview(result)
    return ToolTraceEntry(
        type=entry.type,
        # Count the wider marker form, which neutralizes mentions and escapes backticks.
        tool_name=_clip_json(
            entry.tool_name[:_MAX_TOOL_NAME_JSON_BYTES],
            _MAX_TOOL_NAME_JSON_BYTES + 2,  # JSON quotes
            encode=lambda name: json.dumps(escape_tool_marker_name(name)),
        ),
        args_preview=args_preview,
        result_preview=result_preview,
        truncated=entry.truncated or args_cut or result_cut,
        is_error=entry.is_error,
    )


@dataclass(slots=True)
class _SubagentActivity:
    """The transcript and status of one child run, turned into snapshots a sink can take."""

    delegation_id: str
    subagent_id: str
    parent_delegation_id: str | None
    caller_agent_name: str
    root_caller_agent_name: str
    agent_name: str
    model_name: str
    source: Literal["delegate", "workflow"]
    # Redacted and capped once, at the start.
    task: str
    thread_id: str | None
    started_at: float
    title: str = ""
    caller_tool_call_id: str | None = None
    status: _SubagentStatus = "running"
    ended_at: float | None = None
    result: str | None = None
    interrupted_by_restart: bool = False
    items_dropped: int = 0
    # What the run has used so far, as its snapshots report it (``SubagentSnapshot.usage``).
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    # Text runs stay raw and whole until the sender renders a snapshot.
    _items: list[_SubagentItem] = field(default_factory=list)
    _withheld_open_text: bool = False
    # Evicting or withholding a text run invalidates captured cut cursors.
    _rebase: int = 0
    # The IDs of the calls that started and have not completed, whether or not the cap kept their rows.
    _running_calls: set[str] = field(default_factory=set)
    # How many characters of redacted text the cap hides, kept from one cut to the next; None when the retained
    # text was cut or withheld, so the next snapshot cuts afresh.
    _hidden: int | None = 0

    @classmethod
    def start(
        cls,
        child: DelegationChild,
        *,
        parent_delegation_id: str | None,
        root_caller_agent_name: str,
        now: float,
    ) -> _SubagentActivity:
        """Begin a running activity for one child of the chain ``root_caller_agent_name``'s turn started."""
        identity = child_execution_identity(child)
        is_workflow = child.workflow_run_id is not None or (
            child.persona is not None and child.persona.source_kind == "workflow"
        )
        return cls(
            delegation_id=child.delegation_id,
            subagent_id=child.subagent_id,
            parent_delegation_id=parent_delegation_id,
            caller_agent_name=child.caller_agent_name,
            root_caller_agent_name=root_caller_agent_name,
            agent_name=child.child_agent_name,
            model_name=child.model_name,
            source="workflow" if is_workflow else "delegate",
            task=_clip_task(child.task),
            # The child may come from stored metadata a worker could write, so its title is sanitized here.
            title=display_title(child.title),
            caller_tool_call_id=caller_tool_call_id(child.parent_tool_call_id),
            thread_id=identity.resolved_thread_id or identity.thread_id,
            started_at=now,
        )

    def add_text(self, text: str) -> None:
        """Keep each raw text run whole for redaction within the shared scan budget."""
        if not text or self._withheld_open_text:
            return
        previous = self._items.pop().text if self._items and self._items[-1].kind == "text" else ""
        appended = append_bounded_text(previous, text)
        self._withheld_open_text = appended is None
        self._items.append(_SubagentItem(kind="text", text=REDACTION_FAILED if appended is None else appended))

        total = _text_length(self._items)
        index = dropped = 0
        while total > _MAX_TEXT_CHARACTERS + _REDACTION_MARGIN and index < len(self._items) - 1:
            if self._items[index].kind == "tool":
                index += 1
                continue
            remaining = total - len(self._items[index].text)
            if total <= REDACTION_MAX_TEXT_INPUT_CHARS and remaining < _MAX_TEXT_CHARACTERS:
                break
            del self._items[index]
            total = remaining
            dropped += 1
        if dropped or self._withheld_open_text:
            self.items_dropped += dropped
            self._hidden = None
            self._rebase += dropped + self._withheld_open_text

    def tool_started(self, event: ToolStarted, *, now: float) -> None:
        """Add a running tool row started at ``now``; a call announced again as it resumes keeps its row and start.

        Every other start counts as a call the run made, one under an ID a completed call had too.
        """
        _, entry = format_tool_started_event(event.call)
        call_id = event.call.tool_call_id
        if call_id not in self._running_calls:
            self._running_calls.add(call_id)
            self.tool_calls += 1
        self._set_tool(call_id, _public_entry(entry), "running", started_at=now)

    def _tool_index(self, tool_call_id: str) -> int | None:
        """Return the index of the newest tool row for ``tool_call_id``, or None."""
        for index in range(len(self._items) - 1, -1, -1):
            item = self._items[index]
            if item.kind == "tool" and item.tool_call_id == tool_call_id:
                return index
        return None

    def tool_completed(self, event: ToolCompleted, *, now: float) -> None:
        """Finish the row with the same call id at ``now``, or append a finished row when none matches."""
        entry = _public_entry(format_tool_completed_event(event.call))
        self._running_calls.discard(event.call.tool_call_id)
        self._set_tool(
            event.call.tool_call_id,
            entry,
            "error" if event.call.is_error else "done",
            started_at=None,
            ended_at=now,
        )

    def tool_progress(self, tool_call_id: str, text: str) -> bool:
        """Store the latest redacted progress on the matching running tool row; return whether it changed."""
        index = self._tool_index(tool_call_id)
        if index is None or (item := self._items[index]).state != "running":
            return False
        shown = shown_progress(text) or None
        if item.progress == shown:
            return False
        self._items[index] = replace(item, progress=shown)
        return True

    def _set_tool(
        self,
        tool_call_id: str,
        entry: ToolTraceEntry,
        state: Literal["running", "done", "error"],
        *,
        started_at: float | None,
        ended_at: float | None = None,
    ) -> None:
        """Update the call's newest row, else append one; past the cap, drop the oldest tool row.

        Updating a running row (on resume or completion) keeps its original ``started_at``; a new start after a
        completed or errored row under a reused ID starts anew with ``started_at``.
        """
        if (index := self._tool_index(tool_call_id)) is not None:
            item = self._items[index]
            row_started_at = started_at if state == "running" and item.state != "running" else item.started_at
            self._items[index] = replace(
                item,
                tool=entry,
                state=state,
                started_at=row_started_at,
                ended_at=ended_at,
                progress=item.progress if state == "running" and item.state == "running" else None,
            )
            return
        self._withheld_open_text = False
        self._items.append(
            _SubagentItem(
                kind="tool",
                tool=entry,
                tool_call_id=tool_call_id,
                state=state,
                started_at=started_at,
                ended_at=ended_at,
            ),
        )
        tools = [index for index, item in enumerate(self._items) if item.kind == "tool"]
        if len(tools) > _MAX_TOOL_ITEMS:
            del self._items[tools[0]]
            self.items_dropped += 1

    def set_status(
        self,
        status: _SubagentStatus,
        now: float,
        *,
        result: str | None = None,
        interrupted_by_restart: bool = False,
    ) -> None:
        """Move to a status; terminal ones set `ended_at` and settle running tools, non-terminal ones clear `ended_at`."""
        self.status, self.interrupted_by_restart = status, interrupted_by_restart
        if status in TERMINAL_CHILD_STATUSES:
            self.ended_at = now
            self._settle_running_tools(failed=status != "completed", now=now)
        else:
            self.ended_at = None
        if result is not None:
            self.result = result

    def _settle_running_tools(self, *, failed: bool, now: float) -> None:
        """Close every still-running tool row so ended runs never leave pending spinners behind."""
        self._running_calls.clear()
        state: Literal["done", "error"] = "error" if failed else "done"
        self._items = [
            replace(
                item,
                state=state,
                tool=replace(item.tool, type="tool_call_completed", is_error=failed),
                ended_at=now,
                progress=None,
            )
            if item.kind == "tool" and item.state == "running" and item.tool is not None
            else item
            for item in self._items
        ]

    def snapshot(self) -> SubagentSnapshot:
        """Render the activity synchronously for non-live reducers."""
        return self._snapshot(self._items.copy())

    def _snapshot(self, items: list[_SubagentItem]) -> SubagentSnapshot:
        """Render the captured text runs before applying the display cut."""
        for index, item in enumerate(items):
            if item.kind == "text" and item.text != REDACTION_FAILED:
                items[index] = replace(item, text=redact_sensitive_text(item.text))
        total = _text_length(items)
        if self._hidden is None or self._hidden > total or total - self._hidden > _MAX_TEXT_CHARACTERS:
            self._hidden = max(0, total - _CUT_TEXT_CHARACTERS)
        dropped = _cut_oldest_text(items, self._hidden)
        return SubagentSnapshot(
            delegation_id=self.delegation_id,
            subagent_id=self.subagent_id,
            parent_delegation_id=self.parent_delegation_id,
            caller_agent_name=self.caller_agent_name,
            root_caller_agent_name=self.root_caller_agent_name,
            agent_name=self.agent_name,
            model_name=self.model_name,
            source=self.source,
            task=self.task,
            title=self.title,
            caller_tool_call_id=self.caller_tool_call_id,
            thread_id=self.thread_id,
            status=self.status,
            started_at=self.started_at,
            ended_at=self.ended_at,
            items=tuple(items),
            items_dropped=self.items_dropped + dropped,
            result_preview=None if self.result is None else _clip(self.result, _MAX_RESULT_CHARACTERS),
            interrupted_by_restart=self.interrupted_by_restart,
            usage={
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "tool_calls": self.tool_calls,
                **({} if self.cost_usd is None else {"cost_usd": self.cost_usd}),
            },
        )


# The feed of each child that runs or may still resume, such as one paused for an approval, which the child's updates
# look up; a terminal status drops it.
_OPEN: dict[str, ActivityFeed] = {}


class ActivityFeed:
    """Deliver one child's snapshots off its event path and contain feed failures.

    Changes update the activity and mark it dirty. One sender task renders and publishes the latest snapshot at most
    once per 250 ms window, or at once after a status change. A child that pauses keeps its feed, so every attempt
    of one delegation publishes through one sender, in order.
    """

    def __init__(self, activity: _SubagentActivity, *, sink: SubagentSink) -> None:
        self._activity = activity
        self._sink = sink
        self._dirty = False
        self._wake = asyncio.Event()
        self._sender: asyncio.Task[None] | None = None

    @classmethod
    def open(
        cls,
        child: DelegationChild,
        *,
        parent_delegation_id: str | None,
        root_caller_agent_name: str,
        sink: SubagentSink,
    ) -> ActivityFeed:
        """Publish a running child to ``sink``, resuming the feed a paused attempt left."""
        feed = _OPEN.pop(child.delegation_id, None)
        if feed is None:
            activity = _SubagentActivity.start(
                child,
                parent_delegation_id=parent_delegation_id,
                root_caller_agent_name=root_caller_agent_name,
                now=time.time(),
            )
            feed = cls(activity, sink=sink)
        else:
            # The resumed attempt's sink publishes from now on, with the model it runs on.
            feed._sink = sink
            feed._activity.model_name = child.model_name
            feed._activity.caller_tool_call_id = (
                caller_tool_call_id(child.parent_tool_call_id) or feed._activity.caller_tool_call_id
            )
        _OPEN[child.delegation_id] = feed
        feed.status("running")
        return feed

    @staticmethod
    def find(delegation_id: str) -> ActivityFeed | None:
        """Return the feed of a child that has not ended, such as one waiting for its approvals."""
        return _OPEN.get(delegation_id)

    def text(self, text: str) -> None:
        """Add the child's words; they go out with the next window's snapshot."""
        if text:
            self._activity.add_text(text)
            self._mark()

    def tool_started(self, event: ToolStarted, *, now: float) -> None:
        """Add a running tool row started at ``now``; it goes out with the next window's snapshot."""
        self._activity.tool_started(event, now=now)
        self._mark()

    def tool_completed(self, event: ToolCompleted) -> None:
        """Finish a tool row; it goes out with the next window's snapshot."""
        self._activity.tool_completed(event, now=time.time())
        self._mark()

    def tool_progress(self, tool_call_id: str, text: str) -> None:
        """Update a running tool row's latest progress; it goes out with the next window's snapshot."""
        if self._activity.tool_progress(tool_call_id, text):
            self._mark()

    def model(self, model_name: str) -> None:
        """Switch to the model the child runs on now; it goes out with the next window's snapshot."""
        self._activity.model_name = model_name
        self._mark()

    def usage(self, tokens: tuple[int, int] | None, cost_usd: float | None) -> None:
        """Set the input and output ``tokens`` the run's requests have used so far, unless None, and what they cost.

        It goes out with the next window's snapshot.
        """
        activity = self._activity
        if tokens is not None:
            activity.input_tokens, activity.output_tokens = tokens
        activity.cost_usd = cost_usd
        self._mark()

    def status(
        self,
        status: _SubagentStatus,
        *,
        result: str | None = None,
        interrupted_by_restart: bool = False,
    ) -> None:
        """Move to a status and publish it at once; a terminal status also forgets the feed."""
        self._activity.set_status(status, time.time(), result=result, interrupted_by_restart=interrupted_by_restart)
        self._mark(urgent=True)
        if status in TERMINAL_CHILD_STATUSES:
            _OPEN.pop(self._activity.delegation_id, None)

    def _mark(self, *, urgent: bool = False) -> None:
        self._dirty = True
        if urgent:
            self._wake.set()
        if self._sender is None or self._sender.done():
            self._sender = create_background_task(
                self._send(),
                name=f"subagent_activity_{self._activity.delegation_id}",
                # Outside the child's span and context: publishing is no part of the child's turn.
                context=Context(),
            )

    async def _send(self) -> None:
        while self._dirty:
            if not self._wake.is_set():
                with suppress(TimeoutError):
                    async with asyncio.timeout(_FLUSH_INTERVAL_SECONDS):
                        await self._wake.wait()
            self._wake.clear()
            self._dirty = False
            try:
                activity = self._activity
                captured, items, sink = replace(activity), activity._items.copy(), self._sink
                snapshot = await asyncio.to_thread(captured._snapshot, items)
                if activity._rebase == captured._rebase:
                    activity._hidden = captured._hidden
                sink(snapshot)
            except Exception:
                logger.exception("Sub-agent activity sink failed", delegation_id=self._activity.delegation_id)
