"""Validation, option resolution, and stale-ref snapshot helpers for browser ``act``."""

from __future__ import annotations

import math
import re
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Literal

from mindroom.browser.browser_settle import normalize_settle_ms
from mindroom.browser.page_snapshot import (
    BrowserTabState,
    capture_snapshot,
    clean_str,
    dialog_interrupt_payload,
    is_playwright_error,
    resolve_ref,
    within_seconds,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.browser.cdp_targeting import ResolvedRef

ACT_REQUEST_KINDS = (
    "click",
    "type",
    "press",
    "hover",
    "drag",
    "select",
    "fill",
    "scroll",
    "resize",
    "wait",
    "evaluate",
    "batch",
    "close",
)
BATCH_STEP_KINDS = ("click", "fill", "type", "press", "select", "scroll", "wait", "hover")
CLICK_BUTTONS = frozenset({"left", "right", "middle"})
SCROLL_DIRECTIONS = frozenset({"up", "down", "left", "right"})
MAX_SCROLL_PAGES = 10.0
MAX_BATCH_STEPS = 10
_WAIT_CONDITIONS = frozenset({"timeMs", "text", "textGone"})
_WAIT_ALLOWED_KEYS = _WAIT_CONDITIONS | {"kind", "targetId", "observation", "settle_ms", "settleMs"}
# Playwright's Node timer reduces larger delays to 1 ms. The caller still enforces its own deadline.
_MAX_PLAYWRIGHT_TIMER_MS = 2**31 - 1
_NO_AUTO_OBSERVATION_ACT_KINDS = frozenset({"close", "evaluate"})
_OBSERVATION_SNAPSHOT_TIMEOUT_SECONDS = 5.0
_SNAPSHOT_REF_RE = re.compile(r"^e[1-9]\d*$")
_STALE_REF_SNAPSHOT_TIMEOUT_SECONDS = 3.0
_DETACHED_REF_ERROR_MARKERS = (
    "not attached",
    "detached",
    "resolved to 0 elements",
    "no element matches selector",
    "no node found for selector",
    "failed to find element matching selector",
    "element is not attached",
    "no node with given id",
    "could not find node with given id",
    "no target with given id found",
    "does not have a separate cdp session",
)
_CDP_DETACHED_RUNTIME_MARKERS = (
    "element is not attached to the dom",
    "is no longer attached",
    "could not resolve dom node",
)
_WAITING_FOR_TARGET_MARKERS = ("waiting for locator", "waiting for selector")
_RESOLVED_ELEMENT_MARKERS = (
    "locator resolved to",
    "element is not enabled",
    "element is not editable",
    "element is not visible",
    "element is outside of the viewport",
    "intercepts pointer events",
)


class BrowserRefError(ValueError):
    """Ref-based browser action failed on a stale/missing element; carries a fresh snapshot when available."""

    def __init__(self, reason: str, *, snapshot_obs: dict[str, Any] | None = None) -> None:
        self.reason = reason
        self.snapshot_obs = snapshot_obs
        self.snapshot: str | None = (
            str(snapshot_obs["snapshot"]) if snapshot_obs and "snapshot" in snapshot_obs else None
        )
        self.ref_count: int | None = (
            int(snapshot_obs["refCount"]) if snapshot_obs and "refCount" in snapshot_obs else None
        )
        message = reason
        if self.snapshot is not None:
            message += f"\n\nFresh page snapshot ({self.ref_count} refs):\n"
            if snapshot_obs and (warning := snapshot_obs.get("snapshotWarning")):
                message += f"Warning: {warning}\n"
            message += self.snapshot
        super().__init__(message)


def normalize_observation(
    value: object,
    *,
    default: Literal["none", "snapshot"] = "snapshot",
) -> Literal["none", "snapshot"]:
    """Validate an optional post-action observation mode (``'none'`` or ``'snapshot'``)."""
    if value is None:
        return default
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned == "none":
            return "none"
        if cleaned == "snapshot":
            return "snapshot"
    msg = "observation must be 'none' or 'snapshot'."
    raise ValueError(msg)


def _extract_request_settle_ms(request: Mapping[str, Any]) -> int | None:
    vals = [
        normalize_settle_ms(request[key])
        for key in ("settle_ms", "settleMs")
        if key in request and request[key] is not None
    ]
    if len(vals) == 2 and vals[0] != vals[1]:
        msg = "Conflicting settle_ms and settleMs values in act request."
        raise ValueError(msg)
    return vals[0] if vals else None


def resolve_act_options(
    request: Mapping[str, Any],
    *,
    observation: str | None,
    settle_ms: int | None,
) -> tuple[Literal["none", "snapshot"], int]:
    """Resolve ``observation`` and ``settle_ms`` from outer params and ``request``, rejecting conflicts."""
    kind = clean_str(request.get("kind"))
    default_obs: Literal["none", "snapshot"] = "none" if kind in _NO_AUTO_OBSERVATION_ACT_KINDS else "snapshot"
    req_obs = request.get("observation")
    if (
        observation is not None
        and req_obs is not None
        and normalize_observation(observation) != normalize_observation(req_obs)
    ):
        msg = "Conflicting observation values in act parameters and request."
        raise ValueError(msg)
    resolved_obs = normalize_observation(observation if observation is not None else req_obs, default=default_obs)
    req_settle = _extract_request_settle_ms(request)
    if settle_ms is not None and req_settle is not None and normalize_settle_ms(settle_ms) != req_settle:
        msg = "Conflicting settle_ms values in act parameters and request."
        raise ValueError(msg)
    return resolved_obs, normalize_settle_ms(settle_ms if settle_ms is not None else req_settle)


def is_stale_ref_error(exc: BaseException) -> bool:
    """Return whether ``exc`` is a Playwright/CDP detached or unresolved missing-element error."""
    lower = str(exc).lower()
    if isinstance(exc, RuntimeError):
        return any(marker in lower for marker in _CDP_DETACHED_RUNTIME_MARKERS)
    if not is_playwright_error(exc):
        return False
    if any(marker in lower for marker in _DETACHED_REF_ERROR_MARKERS):
        return True
    return any(marker in lower for marker in _WAITING_FOR_TARGET_MARKERS) and not any(
        marker in lower for marker in _RESOLVED_ELEMENT_MARKERS
    )


async def capture_observation_snapshot(
    tab: BrowserTabState,
    *,
    max_chars: int | None = None,
    timeout_seconds: float | None = _OBSERVATION_SNAPSHOT_TIMEOUT_SECONDS,
    diff: bool = True,
) -> dict[str, Any] | None:
    """Capture a compact post-action snapshot, carrying any dialog metadata or fallback warning."""
    is_closed = getattr(tab.page, "is_closed", None)
    if callable(is_closed) and is_closed():
        return None
    call = capture_snapshot(tab, max_chars=max_chars, diff=diff)
    try:
        payload = await (within_seconds(timeout_seconds, call) if timeout_seconds is not None else call)
    except Exception:
        if tab.active_dialog is None:
            raise
        payload = await capture_snapshot(tab, max_chars=max_chars, diff=diff)
    obs: dict[str, Any] = {
        "snapshot": str(payload.get("snapshot", "")),
        "refCount": int(payload.get("count", 0)),
        "url": str(payload.get("url", "")),
        "title": str(payload.get("title", "")),
        "diff": bool(payload.get("diff", False)),
        "revision": int(payload.get("revision", 1)),
    }
    if "dialog" in payload:
        obs["dialog"] = payload["dialog"]
    if "warning" in payload:
        obs["snapshotWarning"] = payload["warning"]
    return obs


async def capture_post_action_observation(
    tab: BrowserTabState,
    *,
    observation: str | None = "snapshot",
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Capture optional post-action snapshot and dialog interrupt metadata without raising on snapshot errors."""
    want_snapshot = normalize_observation(observation) == "snapshot"
    interrupt = dialog_interrupt_payload(tab)
    if not want_snapshot and not interrupt:
        return {}
    try:
        obs = await capture_observation_snapshot(tab, max_chars=max_chars)
    except Exception as exc:
        obs = {"snapshotError": str(exc) or type(exc).__name__}
    return {**(obs or {}), **(dialog_interrupt_payload(tab) or interrupt)}


async def best_effort_snapshot(tab: BrowserTabState, *, max_chars: int | None = None) -> dict[str, Any] | None:
    """Capture a fresh full snapshot with a short timeout, returning ``None`` if the page cannot respond."""
    with suppress(Exception):
        return await capture_observation_snapshot(
            tab,
            max_chars=max_chars,
            timeout_seconds=_STALE_REF_SNAPSHOT_TIMEOUT_SECONDS,
            diff=False,
        )
    return None


def step_raw_refs(request: Mapping[str, Any]) -> list[str]:
    """Return raw ref strings referenced by one non-batch ``act`` request."""
    kind = clean_str(request.get("kind"))
    if kind in {"click", "type", "hover", "select", "evaluate", "scroll"}:
        ref = clean_str(request.get("ref"))
        return [ref] if ref is not None else []
    if kind == "drag":
        return [ref for key in ("startRef", "endRef") if (ref := clean_str(request.get(key))) is not None]
    if kind == "fill" and isinstance(fields := request.get("fields"), list):
        return [ref for item in fields if isinstance(item, dict) and (ref := clean_str(item.get("ref"))) is not None]
    return []


def first_missing_snapshot_ref(tab: BrowserTabState, request: Mapping[str, Any]) -> str | None:
    """Return the first ``e<N>`` snapshot ref in ``request`` (or any batch step) absent from ``tab``."""
    if clean_str(request.get("kind")) == "batch" and isinstance(steps := request.get("steps"), list):
        for step in steps:
            if isinstance(step, dict) and (missing := first_missing_snapshot_ref(tab, step)) is not None:
                return missing
        return None
    for ref in step_raw_refs(request):
        if _SNAPSHOT_REF_RE.fullmatch(ref) and ref not in tab.refs and ref not in tab.ref_targets:
            return ref
    return None


def _require_targetable_ref(
    tab: BrowserTabState,
    raw_ref: str | None,
    *,
    missing_message: str,
) -> ResolvedRef:
    target = resolve_ref(tab, raw_ref)
    if target is None:
        raise ValueError(missing_message)
    if not target.is_targetable:
        msg = f"ref {target.ref or raw_ref!r} is not targetable (missing DOM node and CSS selector)"
        raise ValueError(msg)
    return target


def _validate_batch_steps(tab: BrowserTabState, request: Mapping[str, Any]) -> None:
    steps = request.get("steps")
    if not isinstance(steps, list) or not steps:
        msg = "batch requires a non-empty request.steps list"
        raise ValueError(msg)
    if len(steps) > MAX_BATCH_STEPS:
        msg = f"batch supports at most {MAX_BATCH_STEPS} steps"
        raise ValueError(msg)
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            msg = f"batch step {index} must be an object"
            raise ValueError(msg)  # noqa: TRY004
        step_kind = clean_str(step.get("kind"))
        if step_kind not in BATCH_STEP_KINDS:
            msg = f"batch step {index}: unsupported step kind {step_kind!r}; supported: {', '.join(BATCH_STEP_KINDS)}"
            raise ValueError(msg)
        if step.get("observation") is not None or step.get("targetId") is not None:
            msg = f"batch step {index}: observation and targetId belong on the outer batch request"
            raise ValueError(msg)
        try:
            validate_act_request(tab, step, allow_batch=False)
        except ValueError as exc:
            msg = f"batch step {index} ({step_kind}): {exc}"
            raise ValueError(msg) from exc


def _validate_click_button(raw_button: object) -> None:
    if raw_button is None:
        return
    if not isinstance(raw_button, str) or raw_button.strip() not in CLICK_BUTTONS:
        msg = f"Unsupported click button {raw_button!r}; supported: {', '.join(sorted(CLICK_BUTTONS))}"
        raise ValueError(msg)


def _validate_fill_fields(tab: BrowserTabState, fields: object) -> None:
    if not isinstance(fields, list) or not fields:
        msg = "fill requires request.fields"
        raise ValueError(msg)
    for index, item in enumerate(fields):
        if not isinstance(item, dict):
            msg = f"fill field {index} must be an object with a valid ref or selector"
            raise ValueError(msg)  # noqa: TRY004
        raw_ref = item.get("ref")
        raw_selector = item.get("selector")
        if raw_ref is not None and clean_str(raw_ref) is None:
            msg = f"fill field {index} has an invalid ref; expected a valid ref or selector"
            raise ValueError(msg)
        if raw_selector is not None and clean_str(raw_selector) is None:
            msg = f"fill field {index} has an invalid selector; expected a valid ref or selector"
            raise ValueError(msg)
        raw_target = clean_str(raw_ref) or clean_str(raw_selector)
        _require_targetable_ref(
            tab,
            raw_target,
            missing_message=f"fill field {index} requires a valid ref or selector",
        )


def _validate_resize(width: object, height: object) -> None:
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
    ):
        msg = "resize requires positive integer request.width and request.height"
        raise ValueError(msg)


def _validate_scroll(tab: BrowserTabState, request: Mapping[str, Any]) -> None:
    direction = clean_str(request.get("direction"))
    if direction not in SCROLL_DIRECTIONS:
        msg = "scroll requires request.direction ('up', 'down', 'left', or 'right')"
        raise ValueError(msg)
    pages = request.get("pages")
    if pages is not None and (
        isinstance(pages, bool)
        or not isinstance(pages, int | float)
        or not math.isfinite(pages)
        or pages <= 0
        or pages > MAX_SCROLL_PAGES
    ):
        msg = f"scroll request.pages must be a number with 0 < pages <= {int(MAX_SCROLL_PAGES)}"
        raise ValueError(msg)
    if request.get("ref") is not None:
        _require_targetable_ref(
            tab,
            clean_str(request.get("ref")),
            missing_message="scroll requires a valid request.ref",
        )


def _validate_wait(request: Mapping[str, Any]) -> None:
    if unknown := request.keys() - _WAIT_ALLOWED_KEYS:
        msg = f"wait has unsupported request keys: {', '.join(sorted(unknown))}; use timeMs, text, or textGone"
        raise ValueError(msg)
    conditions = {key for key in _WAIT_CONDITIONS if request.get(key) is not None}
    if not conditions:
        msg = "wait requires one of request.timeMs, request.text, and request.textGone"
        raise ValueError(msg)
    if len(conditions) > 1:
        msg = "wait accepts only one of request.timeMs, request.text, and request.textGone"
        raise ValueError(msg)
    if "timeMs" in conditions:
        delay = request["timeMs"]
        if isinstance(delay, bool) or not isinstance(delay, int) or not 0 <= delay <= _MAX_PLAYWRIGHT_TIMER_MS:
            msg = f"wait request.timeMs must be a non-negative integer no greater than {_MAX_PLAYWRIGHT_TIMER_MS}"
            raise ValueError(msg)
    else:
        key = next(iter(conditions))
        if clean_str(request[key]) is None:
            msg = f"wait request.{key} must be a non-empty string"
            raise ValueError(msg)


def validate_act_request(  # noqa: C901, PLR0912
    tab: BrowserTabState,
    request: Mapping[str, Any],
    *,
    allow_batch: bool = True,
) -> str:
    """Validate an ``act`` request (including every ``batch`` step) before dispatching any mutation."""
    if request.get("observation") is not None:
        normalize_observation(request.get("observation"))
    _extract_request_settle_ms(request)
    kind = clean_str(request.get("kind"))
    if kind is None:
        msg = "request.kind required"
        raise ValueError(msg)
    if kind == "batch":
        if not allow_batch:
            msg = "Nested batch steps are not allowed."
            raise ValueError(msg)
        _validate_batch_steps(tab, request)
    elif kind in {"click", "type", "hover"}:
        _require_targetable_ref(tab, clean_str(request.get("ref")), missing_message=f"{kind} requires request.ref")
        if kind == "click":
            _validate_click_button(request.get("button"))
    elif kind == "press":
        if clean_str(request.get("key")) is None:
            msg = "press requires request.key"
            raise ValueError(msg)
    elif kind == "drag":
        _require_targetable_ref(
            tab,
            clean_str(request.get("startRef")),
            missing_message="drag requires request.startRef and request.endRef",
        )
        _require_targetable_ref(
            tab,
            clean_str(request.get("endRef")),
            missing_message="drag requires request.startRef and request.endRef",
        )
    elif kind == "select":
        values = request.get("values")
        if not isinstance(values, list) or not values:
            msg = "select requires request.ref and request.values"
            raise ValueError(msg)
        _require_targetable_ref(
            tab,
            clean_str(request.get("ref")),
            missing_message="select requires request.ref and request.values",
        )
    elif kind == "fill":
        _validate_fill_fields(tab, request.get("fields"))
    elif kind == "scroll":
        _validate_scroll(tab, request)
    elif kind == "resize":
        _validate_resize(request.get("width"), request.get("height"))
    elif kind == "evaluate":
        if clean_str(request.get("fn")) is None:
            msg = "evaluate requires request.fn"
            raise ValueError(msg)
        if (raw_ref := clean_str(request.get("ref"))) is not None:
            _require_targetable_ref(tab, raw_ref, missing_message="evaluate requires a valid request.ref")
    elif kind == "wait":
        _validate_wait(request)
    elif kind != "close":
        msg = f"Unsupported act kind: {kind}"
        raise ValueError(msg)
    return kind


__all__ = [
    "ACT_REQUEST_KINDS",
    "BATCH_STEP_KINDS",
    "CLICK_BUTTONS",
    "MAX_BATCH_STEPS",
    "MAX_SCROLL_PAGES",
    "SCROLL_DIRECTIONS",
    "BrowserRefError",
    "best_effort_snapshot",
    "capture_observation_snapshot",
    "capture_post_action_observation",
    "first_missing_snapshot_ref",
    "is_stale_ref_error",
    "normalize_observation",
    "resolve_act_options",
    "step_raw_refs",
    "validate_act_request",
]
