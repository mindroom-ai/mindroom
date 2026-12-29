"""Dependency-free in-memory store for passively observed provider rate-limit windows."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

__all__ = [
    "CODEX_DISPLAY_WINDOW_IDS",
    "CODEX_PASSIVE_FRESHNESS",
    "CodexObservation",
    "PassiveLimitReading",
    "PassiveWindow",
    "WindowKind",
    "build_window",
    "claude_window_metadata",
    "finite_float",
    "format_codex_plan",
    "format_utc_iso",
    "get_codex_observations",
    "get_passive_windows",
    "mark_codex_passive_stale",
    "normalize_codex_scope_key",
    "parse_codex_usage_windows",
    "parse_reset_timestamp",
    "record_claude_rate_limit",
    "record_codex_headers",
    "record_codex_windows",
    "sort_windows",
]

WindowKind = Literal["session", "weekly", "monthly"]
CODEX_DISPLAY_WINDOW_IDS = frozenset({"five_hour", "seven_day", "primary", "secondary"})
CODEX_PASSIVE_FRESHNESS = timedelta(minutes=15)
_MAX_SCOPES = 64
_CLAUDE_MODEL_LABELS = {"oauth_apps": "OAuth apps"}
_CLAUDE_BUCKETS: dict[str, tuple[str, WindowKind, str, int | None]] = {
    "five_hour": ("five_hour", "session", "5-hour window", 300),
    "seven_day": ("seven_day", "weekly", "7-day window", 10080),
    "overage": ("overage", "monthly", "Extra usage", None),
    "extra_usage": ("extra_usage", "monthly", "Extra usage", None),
}
_WINDOW_ORDER = {"five_hour": 0, "seven_day": 1, "credit_limit": 3, "extra_usage": 3, "overage": 3}


@dataclass(frozen=True, slots=True)
class PassiveWindow:
    """One normalized provider rate-limit or credit window."""

    id: str
    kind: WindowKind
    label: str
    used_percent: float
    remaining_percent: float
    window_duration_mins: int | None = None
    resets_at: str | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize to the wire contract window shape."""
        return {f.name: val for f in fields(self) if (val := getattr(self, f.name)) is not None}


@dataclass(frozen=True, slots=True)
class CodexObservation:
    """One normalized measurement, independent of current login freshness."""

    id: str
    observed_at: str
    resets_at: str | None
    used_percent: float


@dataclass(frozen=True, slots=True)
class PassiveLimitReading:
    """Latest passively observed windows for one provider account scope."""

    windows: tuple[PassiveWindow, ...]
    observed_at: datetime
    plan: str | None = None
    fresh_eligible: bool = True


_LOCK = threading.Lock()
type _WindowReading = tuple[PassiveWindow, datetime]
_STORE: OrderedDict[tuple[str, str], tuple[dict[str, _WindowReading], str | None, bool]] = OrderedDict()
_CODEX_HISTORY: OrderedDict[str, dict[tuple[str, str], tuple[CodexObservation, CodexObservation]]] = OrderedDict()


def _utc(now: datetime | None) -> datetime:
    current = datetime.now(UTC) if now is None else now
    return current.astimezone(UTC) if current.tzinfo is not None else current.replace(tzinfo=UTC)


def format_utc_iso(dt: datetime) -> str:
    """Format a datetime as canonical UTC ISO-8601 with trailing Z."""
    return _utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def finite_float(value: object) -> float | None:
    """Parse a finite float from int/float/str, rejecting booleans, NaN, and Inf."""
    if isinstance(value, (int, float, str)) and not isinstance(value, bool):
        with suppress(OverflowError, ValueError):
            return parsed if math.isfinite(parsed := float(value)) else None
    return None


def parse_reset_timestamp(value: object) -> str | None:
    """Convert unix seconds or an ISO-8601 string to canonical UTC ISO-8601."""
    if (numeric := finite_float(value)) is not None:
        if numeric > 0:
            with suppress(OverflowError, OSError, ValueError):
                return format_utc_iso(datetime.fromtimestamp(numeric, tz=UTC))
    elif isinstance(value, str) and (text := value.strip()):
        with suppress(ValueError):
            return format_utc_iso(datetime.fromisoformat(f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text))
    return None


def build_window(
    window_id: str,
    kind: WindowKind,
    label: str,
    used_percent: float,
    window_duration_mins: int | None = None,
    resets_at: str | None = None,
    detail: str | None = None,
) -> PassiveWindow:
    """Create a clamped, consistently rounded window."""
    used = round(max(0.0, min(100.0, used_percent)), 1)
    return PassiveWindow(window_id, kind, label, used, round(100.0 - used, 1), window_duration_mins, resets_at, detail)


def normalize_codex_scope_key(codex_home: str | Path | None, owner: str | None = None) -> str:
    """Key private limit readings by Codex home and, for managed credentials, login generation."""
    raw = str(codex_home).strip() if codex_home is not None else ""
    path = Path(raw or "~/.codex").expanduser().resolve(strict=False)
    return str(path) if owner is None else f"{path}\0{owner}"


def format_codex_plan(raw_plan: object) -> str | None:
    """Format a Codex plan for display, independently of allowance policy."""
    if not isinstance(raw_plan, str) or not (plan := raw_plan.strip()):
        return None
    normalized = plan.lower()
    return (
        f"ChatGPT {normalized.title()}" if normalized in {"pro", "plus", "team", "enterprise", "free", "edu"} else plan
    )


def _codex_window_metadata(slot: str, duration_mins: int | None) -> tuple[str, WindowKind, str]:
    if duration_mins == 300 or (duration_mins is None and slot == "primary"):
        return ("five_hour", "session", "5-hour window")
    if duration_mins == 10080 or (duration_mins is None and slot == "secondary"):
        return ("seven_day", "weekly", "7-day window")
    assert duration_mins is not None
    if duration_mins <= 1440:
        label = f"{duration_mins // 60}-hour window" if duration_mins % 60 == 0 else f"{duration_mins}-minute window"
        return (slot, "session", label)
    kind: WindowKind = "weekly" if duration_mins <= 14400 else "monthly"
    label = f"{duration_mins // 1440}-day window" if duration_mins % 1440 == 0 else f"{duration_mins // 60}-hour window"
    return (slot, kind, label)


def _build_codex_window(slot: str, duration: int | None, used: float, resets_at: str | None) -> PassiveWindow:
    wid, kind, label = _codex_window_metadata(slot, duration)
    return build_window(wid, kind, label, used, duration, resets_at)


def _codex_display_reset(raw: object, after: object, now: datetime) -> str | None:
    reset = parse_reset_timestamp(raw)
    if reset is None and (seconds := finite_float(after)) is not None and seconds > 0:
        with suppress(OverflowError):
            return format_utc_iso(now + timedelta(seconds=seconds))
    return reset


def parse_codex_usage_windows(data: Mapping[str, object], *, now: datetime) -> dict[str, PassiveWindow]:
    """Parse display windows keyed by provider slot; these readings do not authorize a send."""
    windows: dict[str, PassiveWindow] = {}
    if not isinstance(rate_limit := data.get("rate_limit"), Mapping):
        return windows
    for slot, default_mins in (("primary", 300), ("secondary", 10080)):
        window = rate_limit.get(f"{slot}_window")
        if not isinstance(window, Mapping) or (used := finite_float(window.get("used_percent"))) is None:
            continue
        secs, mins = finite_float(window.get("limit_window_seconds")), finite_float(window.get("window_minutes"))
        duration = round(secs / 60) if secs and secs > 0 else (round(mins) if mins and mins > 0 else default_mins)
        reset = _codex_display_reset(
            window.get("reset_at") or window.get("resets_at"),
            window.get("reset_after_seconds"),
            now,
        )
        windows[slot] = _build_codex_window(slot, duration, used, reset)
    return windows


def claude_window_metadata(bucket: str) -> tuple[str, WindowKind, str, int | None]:
    """Return ``(id, kind, label, window_duration_mins)`` for one Claude Code rate-limit bucket."""
    normalized = bucket.strip().lower().replace("-", "_")
    if known := _CLAUDE_BUCKETS.get(normalized):
        return known
    if normalized.startswith("seven_day_"):
        suffix = normalized.removeprefix("seven_day_")
        label = _CLAUDE_MODEL_LABELS.get(suffix, suffix.replace("_", " ").title())
        return (normalized, "weekly", f"7-day {label}", 10080)
    kind: WindowKind = (
        "weekly"
        if "seven" in normalized or "week" in normalized
        else ("monthly" if "month" in normalized else "session")
    )
    return (normalized, kind, normalized.replace("_", " ").capitalize(), None)


def sort_windows(windows: tuple[PassiveWindow, ...] | list[PassiveWindow]) -> tuple[PassiveWindow, ...]:
    """Return windows in canonical display order (5h, 7d, model-scoped, credit/extra, other)."""
    return tuple(
        sorted(
            windows,
            key=lambda w: (
                _WINDOW_ORDER.get(w.id, 2 if w.id.startswith("seven_day_") else 4),
                w.window_duration_mins or 0,
                w.id,
            ),
        ),
    )


def _store(key: tuple[str, str], readings: dict[str, _WindowReading], plan: str | None) -> None:
    _STORE[key] = (readings, plan, True)
    _STORE.move_to_end(key)
    if len(_STORE) > _MAX_SCOPES:
        _STORE.popitem(last=False)


def _private_codex_window_id(slot: str, display_id: str) -> str:
    # Keep the usual IDs, but never assign a slot the other slot's usual ID.
    # This keeps current windows and history aligned when either window changes or expires.
    usual = "five_hour" if slot == "primary" else "seven_day"
    return display_id if display_id == usual else slot


def _remember_codex(scope: str, slot: str, window: PassiveWindow, observed_at: datetime) -> None:
    if "\0" not in scope or window.id not in CODEX_DISPLAY_WINDOW_IDS:  # Only managed logins have a generation.
        return
    seen = format_utc_iso(observed_at)
    window_id = _private_codex_window_id(slot, window.id)
    key = (window_id, seen[:13])
    point = CodexObservation(window_id, seen, window.resets_at, window.used_percent)
    history = _CODEX_HISTORY.setdefault(scope, {})
    if key not in history:
        newest = max(seen, max((last.observed_at for _, last in history.values()), default=seen))
        cutoff = format_utc_iso(datetime.fromisoformat(newest) - timedelta(days=7))[:13]
        if key[1] < cutoff:
            return
        for old in tuple(history):
            if old[1] < cutoff:
                history.pop(old)
    first, last = history.get(key, (point, point))
    history[key] = (point if seen < first.observed_at else first, point if seen >= last.observed_at else last)
    _CODEX_HISTORY.move_to_end(scope)
    if len(_CODEX_HISTORY) > _MAX_SCOPES:
        _CODEX_HISTORY.popitem(last=False)


def get_codex_observations(scope_key: str) -> tuple[CodexObservation, ...]:
    """Copy the bounded display history under the passive-store lock, without doing I/O."""
    with _LOCK:
        history = _CODEX_HISTORY.get(scope_key, {})
        return tuple(point for pair in history.values() for point in pair)


def _record_codex(
    scope_key: str,
    updates: Mapping[str, PassiveWindow | None],
    *,
    observed_at: datetime,
    plan: str | None,
    replace_all: bool,
    preserve_newer: bool = False,
) -> None:
    key = ("codex", scope_key)
    with _LOCK:
        previous, previous_plan, _ = _STORE.get(key, ({}, None, True))
        # A probe can finish after response headers supplied a newer reading for either window.
        if preserve_newer and any(at > observed_at for _, at in previous.values()):
            return
        readings = {} if replace_all else previous
        for slot, window in updates.items():
            if window is None:
                readings.pop(slot, None)
            else:
                readings[slot] = (window, observed_at)
                _remember_codex(scope_key, slot, window, observed_at)
        if readings:
            _store(key, readings, plan if plan is not None else previous_plan)
        else:
            _STORE.pop(key, None)


def record_codex_windows(
    scope_key: str,
    windows: Mapping[str, PassiveWindow],
    *,
    plan: str | None = None,
    now: datetime | None = None,
    preserve_newer: bool = False,
) -> None:
    """Replace the displayed snapshot of windows keyed by provider slot, without granting permission to send."""
    if scope_key:
        _record_codex(
            scope_key,
            windows,
            observed_at=_utc(now),
            plan=plan,
            replace_all=True,
            preserve_newer=preserve_newer,
        )


def record_codex_headers(scope_key: str, headers: Mapping[str, object], *, now: datetime | None = None) -> None:
    """Parse ``x-codex-primary-*`` and ``x-codex-secondary-*`` headers into the passive store."""
    if not scope_key:
        return
    lowered = {k.lower(): v for k, v in headers.items() if isinstance(k, str)}
    observed_at = _utc(now)
    updates: dict[str, PassiveWindow | None] = {}
    for slot in ("primary", "secondary"):
        prefix = f"x-codex-{slot}-"
        duration = None
        if (key := prefix + "window-minutes") in lowered:
            if (mins := finite_float(lowered[key])) is None or mins <= 0:
                updates[slot] = None
                continue
            duration = round(mins)
        if (used := finite_float(lowered.get(prefix + "used-percent"))) is None:
            continue
        resets_at = _codex_display_reset(
            lowered.get(prefix + "reset-at"),
            lowered.get(prefix + "reset-after-seconds"),
            observed_at,
        )
        updates[slot] = _build_codex_window(slot, duration, used, resets_at)
    if updates:
        plan = format_codex_plan(lowered.get("x-codex-plan-type"))
        _record_codex(scope_key, updates, observed_at=observed_at, plan=plan, replace_all=False)


def mark_codex_passive_stale(scope_key: str) -> None:
    """Require an active probe before showing this reading as fresh, while preserving the stale fallback."""
    key = ("codex", scope_key)
    with _LOCK:
        if (state := _STORE.get(key)) is not None:
            _STORE[key] = (state[0], state[1], False)


def record_claude_rate_limit(
    scope_key: str,
    *,
    rate_limit_type: str | None,
    utilization: float | None,
    resets_at: float | str | None,
    now: datetime | None = None,
) -> None:
    """Record one Claude Code ``RateLimitEvent`` bucket (0..1 utilization -> 0..100 percent)."""
    if not scope_key or not isinstance(rate_limit_type, str) or not rate_limit_type.strip():
        return
    if (fraction := finite_float(utilization)) is None:
        return
    wid, kind, label, duration = claude_window_metadata(rate_limit_type)
    window = build_window(wid, kind, label, fraction * 100.0, duration, parse_reset_timestamp(resets_at))
    key = ("claude_code", scope_key)
    with _LOCK:
        readings, _, _ = _STORE.get(key, ({}, None, True))
        readings[window.id] = (window, _utc(now))
        _store(key, readings, None)


def get_passive_windows(
    provider: str,
    scope_key: str,
    *,
    active_at: datetime | None = None,
    private_codex_ids: bool = False,
) -> PassiveLimitReading | None:
    """Read passive windows; the private Codex report uses the same slot-specific IDs as history."""
    key = (provider, scope_key)
    with _LOCK:
        state = _STORE.get(key)
        if state is None or not state[0]:
            return None
        _STORE.move_to_end(key)
        readings, plan, fresh_eligible = state
        active = format_utc_iso(active_at) if active_at is not None else None
        valid = [
            (replace(window, id=_private_codex_window_id(slot, window.id)), observed)
            if private_codex_ids and provider == "codex"
            else (window, observed)
            for slot, (window, observed) in readings.items()
            if active is None or (window.resets_at or "") > active
        ]
        if not valid:
            return None
        windows, times = zip(*valid, strict=True)
        observed_at = min(times) if provider == "codex" else max(times)
        return PassiveLimitReading(sort_windows(windows), observed_at, plan, fresh_eligible)


def _clear() -> None:
    """Remove all passively observed rate-limit readings (intended for tests)."""
    with _LOCK:
        _STORE.clear()
        _CODEX_HISTORY.clear()
