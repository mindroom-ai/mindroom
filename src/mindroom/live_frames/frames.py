"""The ``io.mindroom.live`` frame format: snapshots and deltas of one reply's live presentation."""

from __future__ import annotations

import json
import secrets
import time
from dataclasses import dataclass
from functools import lru_cache

from mindroom.matrix.utf16 import utf16_length
from mindroom.redaction import REDACTION_FAILED, redact_sensitive_data
from mindroom.tool_jobs.wait_note import strip_work_job_wait_note

__all__ = [
    "FRAME_VERSION",
    "LIVE_CHECKPOINT_KEY",
    "LIVE_EVENT_TYPE",
    "LiveDocs",
    "ToolFitCache",
    "fitted_tools",
    "live_delta",
    "live_frame",
    "new_publisher_id",
    "recover_job_handle",
]

LIVE_EVENT_TYPE = "io.mindroom.live"
LIVE_CHECKPOINT_KEY = "io.mindroom.live_checkpoint"
FRAME_VERSION = 1
# Each tool preview a frame shows at most, so a long tool-heavy turn's trace fits; durable edits keep whole previews.
_FRAME_PREVIEW_CHARACTERS = 200
# Job summaries are small; do not decode or cache arbitrary multi-megabyte tool results on the streaming path.
_MAX_JOB_RESULT_CHARACTERS = 64 * 1024
_PREVIEW_KEYS = ("args_preview", "result_preview")
_JOB_HANDLE_TEXT_KEYS = ("job_id", "tool", "status")


@dataclass(frozen=True, slots=True)
class LiveDocs:
    """What one reply shows live: Markdown, reasoning, public tool-trace events, stream status, and worker activity.

    ``segments`` says where each reasoning segment begins in ``reasoning`` and how many tool calls preceded it.
    ``compactions`` holds the reply's automatic compaction entries, in start order.
    ``pending_mid_turn`` holds queued and steering messages in admission order.
    """

    md: str
    reasoning: str
    tools: tuple[dict[str, object], ...]
    status: str
    activity: str
    segments: tuple[dict[str, int], ...] = ()
    compactions: tuple[dict[str, object], ...] = ()
    pending_mid_turn: tuple[dict[str, str], ...] = ()

    def to_json(self) -> dict[str, object]:
        """Return the snapshot form of these documents."""
        snapshot: dict[str, object] = {
            "md": self.md,
            "reasoning": self.reasoning,
            "tools": list(self.tools),
            "status": self.status,
            "activity": self.activity,
            "segments": [dict(segment) for segment in self.segments],
            "compactions": [dict(entry) for entry in self.compactions],
        }
        if self.pending_mid_turn:
            snapshot["pending_mid_turn"] = [dict(entry) for entry in self.pending_mid_turn]
        return snapshot


def new_publisher_id() -> str:
    """Return a publisher id whose string order is its start order: zero-padded start milliseconds, then random hex."""
    return f"{time.time_ns() // 1_000_000:013d}-{secrets.token_hex(4)}"


@dataclass(slots=True)
class _FittedSlot:
    source: dict[str, object]
    cut: dict[str, object]
    bare: dict[str, object] | None = None
    bare_savings: int = 0


def _bare_form(slot: _FittedSlot) -> tuple[dict[str, object], int]:
    if slot.bare is None:
        stripped = _fitted_entry(slot.source, bare=True)
        savings = len(json.dumps(slot.cut, separators=(",", ":"))) - len(json.dumps(stripped, separators=(",", ":")))
        slot.bare, slot.bare_savings = (stripped, savings) if savings > 0 else (slot.cut, 0)
    return slot.bare, slot.bare_savings


class ToolFitCache:
    """Per-publisher cache of cut and bare tool entries synced by entry identity."""

    def __init__(self) -> None:
        self._slots: list[_FittedSlot] = []
        self._fitted: list[dict[str, object]] = []
        self._last_raw: tuple[dict[str, object], ...] | None = None
        self._last_bare = 0
        self._last_result: tuple[dict[str, object], ...] = ()

    def fit(self, tools: tuple[dict[str, object], ...], *, bare: int) -> tuple[dict[str, object], ...]:
        """Return fitted tool entries for ``tools`` with the oldest ``bare`` entries stripped."""
        if tools is self._last_raw and bare == self._last_bare:
            return self._last_result
        old_bare, slots, fitted = self._last_bare, self._slots, self._fitted
        surviving = min(len(slots), len(tools))
        if tools is not self._last_raw:
            del slots[len(tools) :], fitted[len(tools) :]
            for index, entry in enumerate(tools):
                if index < surviving and slots[index].source is entry:
                    continue
                slot = _FittedSlot(source=entry, cut=_fitted_entry(entry, bare=False))
                shown = _bare_form(slot)[0] if index < bare else slot.cut
                if index < len(slots):
                    slots[index], fitted[index] = slot, shown
                else:
                    slots.append(slot)
                    fitted.append(shown)
        for index in range(min(old_bare, bare), min(max(old_bare, bare), surviving)):
            fitted[index] = _bare_form(slots[index])[0] if index < bare else slots[index].cut
        self._last_raw, self._last_bare, self._last_result = tools, bare, tuple(fitted)
        return self._last_result

    def bare_savings(self, index: int) -> int:
        """Return compact-JSON bytes saved by switching synced entry ``index`` from cut to bare."""
        return _bare_form(self._slots[index])[1]


def fitted_tools(
    tools: tuple[dict[str, object], ...],
    *,
    bare: int,
    cache: ToolFitCache | None = None,
) -> tuple[dict[str, object], ...]:
    """Return the tool entries a frame shows: previews cut to the frame cap, and none on the oldest ``bare`` entries.

    An entry that lost any of its previews says ``clipped``. A result that is a background job handle keeps the
    handle, which clients read for the call's status. A bare entry is never bigger than its cut form, so a frame only
    shrinks as ``bare`` grows.
    """
    return (cache or ToolFitCache()).fit(tools, bare=bare)


def _fitted_entry(entry: dict[str, object], *, bare: bool) -> dict[str, object]:
    previews = {key: text for key in _PREVIEW_KEYS if isinstance(text := entry.get(key), str)}
    kept = {} if bare else {key: _clipped(text) for key, text in previews.items()}
    handle = _job_handle(previews.get("result_preview"), whole=not bare)
    if handle is not None:
        kept["result_preview"] = handle
    if kept == previews:
        return entry
    others = {key: value for key, value in entry.items() if key not in previews}
    return {**others, **kept, "clipped": True}


def _decode_job_handle(text: str) -> tuple[dict[str, object], dict[str, str | bool]] | None:
    """Decode a job handle and extract the minimal fields clients use for status."""
    if not text.lstrip().startswith("{"):
        return None
    # A JSON key can also be spelled with Unicode escapes.
    if '"job_id"' not in text and "\\u" not in text:
        return None
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or not all(isinstance(value.get(key), str) for key in _JOB_HANDLE_TEXT_KEYS):
        return None
    handle: dict[str, str | bool] = {key: value[key] for key in _JOB_HANDLE_TEXT_KEYS}
    if value.get("service") is True:
        handle["service"] = True
    return value, handle


def _extract_job_handle(text: str) -> dict[str, str | bool] | None:
    decoded = _decode_job_handle(text)
    return decoded[1] if decoded is not None else None


@lru_cache(maxsize=2048)
def _parse_job_handle(text: str) -> tuple[str, str] | None:
    """Cache the cut and bare handles only for the frame fitter's already-redacted previews."""
    if (decoded := _decode_job_handle(text)) is None:
        return None
    handle, fields = decoded
    minimal = json.dumps(fields)
    if len(text) <= _FRAME_PREVIEW_CHARACTERS:
        return text, minimal
    without_note = strip_work_job_wait_note(handle)
    cut = without_note if without_note is not None and len(without_note) <= _FRAME_PREVIEW_CHARACTERS else minimal
    return cut, minimal


def recover_job_handle(saved: str | None, result: str | None) -> str | None:
    """Recover a redacted live handle without caching recovery inputs."""
    if result is None or len(result) > _MAX_JOB_RESULT_CHARACTERS:
        return None
    if saved is not None and (len(saved) > _MAX_JOB_RESULT_CHARACTERS or _extract_job_handle(saved) is not None):
        return None
    handle = _extract_job_handle(result)
    if handle is None:
        return None
    safe = redact_sensitive_data(handle)
    if (
        not isinstance(safe, dict)
        or safe.keys() != handle.keys()
        or safe.get("service") is not handle.get("service")
        or any(not isinstance(safe[key], str) or safe[key] == REDACTION_FAILED for key in _JOB_HANDLE_TEXT_KEYS)
    ):
        return None
    minimal = json.dumps(safe, ensure_ascii=False)
    return minimal if len(minimal) <= _FRAME_PREVIEW_CHARACTERS else None


def _job_handle(text: str | None, *, whole: bool) -> str | None:
    """Return the fullest handle that fits when ``whole`` is requested, or only the minimal handle otherwise."""
    if text is None or len(text) > _MAX_JOB_RESULT_CHARACTERS or (parsed := _parse_job_handle(text)) is None:
        return None
    cut, minimal = parsed
    return cut if whole else minimal


def _clipped(text: str) -> str:
    if len(text) <= _FRAME_PREVIEW_CHARACTERS:
        return text
    return f"{text[: _FRAME_PREVIEW_CHARACTERS - 1]}…"


def _utf16_splice(before: str, after: str) -> dict[str, object] | None:
    """Return the one splice turning ``before`` into ``after``, in UTF-16 code units, or None when they are equal.

    The common prefix is taken first and the common suffix only from what remains, both over code points, so a splice
    never splits a surrogate pair.
    """
    if before == after:
        return None
    limit = min(len(before), len(after))
    prefix = 0
    while prefix < limit and before[prefix] == after[prefix]:
        prefix += 1
    suffix = 0
    while suffix < limit - prefix and before[-1 - suffix] == after[-1 - suffix]:
        suffix += 1
    return {
        "at": utf16_length(before[:prefix]),
        "del": utf16_length(before[prefix : len(before) - suffix]),
        "ins": after[prefix : len(after) - suffix],
        "len": utf16_length(after),
    }


def live_delta(before: LiveDocs, after: LiveDocs) -> dict[str, object]:
    """Return the delta fields that turn ``before`` into ``after``; empty when nothing changed."""
    delta: dict[str, object] = {}
    for name, old, new in (("md", before.md, after.md), ("reasoning", before.reasoning, after.reasoning)):
        splice = _utf16_splice(old, new)
        if splice is not None:
            delta[name] = splice
    changed = [
        [index, entry]
        for index, entry in enumerate(after.tools)
        if index >= len(before.tools) or before.tools[index] != entry
    ]
    if changed or len(before.tools) != len(after.tools):
        delta["tools"] = {"len": len(after.tools), "set": changed}
    if before.status != after.status:
        delta["status"] = after.status
    if before.activity != after.activity:
        delta["activity"] = after.activity
    if before.segments != after.segments:
        delta["segments"] = [dict(segment) for segment in after.segments]
    if before.compactions != after.compactions:
        delta["compactions"] = [dict(entry) for entry in after.compactions]
    if before.pending_mid_turn != after.pending_mid_turn:
        delta["pending_mid_turn"] = [dict(entry) for entry in after.pending_mid_turn]
    return delta


def live_frame(
    *,
    reply_event_id: str,
    publisher_id: str,
    seq: int,
    snapshot: LiveDocs | None = None,
    delta: dict[str, object] | None = None,
) -> dict[str, object]:
    """Return one frame carrying either a whole snapshot or a delta."""
    frame: dict[str, object] = {"v": FRAME_VERSION, "reply": reply_event_id, "sid": publisher_id, "seq": seq}
    if snapshot is not None:
        frame["snapshot"] = snapshot.to_json()
    else:
        assert delta, "a delta frame carries at least one change"
        frame["delta"] = delta
    return frame
