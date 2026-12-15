"""Dependency-free in-memory store for passively observed provider rate-limit windows."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from collections.abc import Set as AbstractSet

__all__ = [
    "PassiveLimitReading",
    "PassiveWindow",
    "WindowKind",
    "build_codex_window",
    "build_window",
    "claude_window_metadata",
    "finite_float",
    "format_codex_plan",
    "format_utc_iso",
    "get_passive_windows",
    "normalize_codex_scope_key",
    "parse_reset_timestamp",
    "record_claude_rate_limit",
    "record_codex_headers",
    "record_codex_windows",
    "sort_windows",
]

WindowKind = Literal["session", "weekly", "monthly"]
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
    _codex_slot: str | None = field(default=None, compare=False, repr=False)

    def to_dict(self) -> dict[str, object]:
        """Serialize to the wire contract window shape."""
        public = (f.name for f in fields(self) if not f.name.startswith("_"))
        return {name: val for name in public if (val := getattr(self, name)) is not None}


@dataclass(frozen=True, slots=True)
class PassiveLimitReading:
    """Latest passively observed windows for one provider account scope."""

    windows: tuple[PassiveWindow, ...]
    observed_at: datetime
    plan: str | None = None


_LOCK = threading.Lock()
_STORE: OrderedDict[tuple[str, str], tuple[dict[str, tuple[PassiveWindow, datetime]], str | None]] = OrderedDict()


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


def build_codex_window(slot: str, duration: int | None, used: float, resets_at: str | None) -> PassiveWindow:
    """Normalize a Codex window while retaining its provider slot for merging partial headers."""
    wid, kind, label = _codex_window_metadata(slot, duration)
    return replace(build_window(wid, kind, label, used, duration, resets_at), _codex_slot=slot)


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


def _store(key: tuple[str, str], readings: dict[str, tuple[PassiveWindow, datetime]], plan: str | None) -> None:
    _STORE[key] = (readings, plan)
    _STORE.move_to_end(key)
    if len(_STORE) > _MAX_SCOPES:
        _STORE.popitem(last=False)


def _record_codex(
    scope_key: str,
    windows: Sequence[PassiveWindow],
    *,
    observed_at: datetime,
    plan: str | None = None,
    replace_slots: AbstractSet[str] | None = None,
) -> None:
    key = ("codex", scope_key)
    with _LOCK:
        previous, previous_plan = _STORE.get(key, ({}, None))
        readings = (
            {wid: row for wid, row in previous.items() if row[0]._codex_slot not in replace_slots}
            if replace_slots is not None
            else {}
        )
        readings.update({w.id: (w, observed_at) for w in windows})
        if readings:
            _store(key, readings, plan if plan is not None else previous_plan)
        else:
            _STORE.pop(key, None)


def _merge(provider: str, scope_key: str, window: PassiveWindow, *, observed_at: datetime) -> None:
    key = (provider, scope_key)
    with _LOCK:
        readings, plan = _STORE.get(key, ({}, None))
        readings[window.id] = (window, observed_at)
        _store(key, readings, plan)


def record_codex_windows(
    scope_key: str,
    windows: Sequence[PassiveWindow],
    *,
    plan: str | None = None,
    now: datetime | None = None,
) -> None:
    """Replace the displayed Codex snapshot without granting permission to send."""
    if scope_key:
        _record_codex(scope_key, windows, observed_at=_utc(now), plan=plan)


def record_codex_headers(scope_key: str, headers: Mapping[str, object], *, now: datetime | None = None) -> None:
    """Parse ``x-codex-primary-*`` and ``x-codex-secondary-*`` headers into the passive store."""
    if not scope_key:
        return
    lowered = {k.lower(): v for k, v in headers.items() if isinstance(k, str)}
    observed_at = _utc(now)
    parsed: list[PassiveWindow] = []
    replace_slots: set[str] = set()
    for slot in ("primary", "secondary"):
        prefix = f"x-codex-{slot}-"
        duration = None
        if (key := prefix + "window-minutes") in lowered:
            if (mins := finite_float(lowered[key])) is None or mins <= 0:
                replace_slots.add(slot)
                continue
            duration = round(mins)
        if (used := finite_float(lowered.get(prefix + "used-percent"))) is None:
            continue
        resets_at = parse_reset_timestamp(lowered.get(prefix + "reset-at"))
        if resets_at is None and (after := finite_float(lowered.get(prefix + "reset-after-seconds"))) and after > 0:
            with suppress(OverflowError):
                resets_at = format_utc_iso(observed_at + timedelta(seconds=after))
        replace_slots.add(slot)
        parsed.append(build_codex_window(slot, duration, used, resets_at))
    if replace_slots:
        plan = format_codex_plan(lowered.get("x-codex-plan-type"))
        _record_codex(scope_key, parsed, observed_at=observed_at, plan=plan, replace_slots=replace_slots)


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
    _merge("claude_code", scope_key, window, observed_at=_utc(now))


def get_passive_windows(provider: str, scope_key: str) -> PassiveLimitReading | None:
    """Return the latest passively observed windows for ``(provider, scope_key)``, or None."""
    key = (provider, scope_key)
    with _LOCK:
        state = _STORE.get(key)
        if state is None or not state[0]:
            return None
        _STORE.move_to_end(key)
        windows, times = zip(*state[0].values(), strict=True)
        return PassiveLimitReading(windows=sort_windows(windows), observed_at=min(times), plan=state[1])


def _clear() -> None:
    """Remove all passively observed rate-limit readings (intended for tests)."""
    with _LOCK:
        _STORE.clear()
