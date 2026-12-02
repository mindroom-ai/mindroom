"""Shared desktop browser provider protocol, action sets, validators, and result bounds."""

from __future__ import annotations

import json
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

from mindroom.desktop.command_parameters import (
    reject_unexpected_parameters,
    required_object_parameter,
    required_str_parameter,
)
from mindroom.desktop.protocol import DesktopProtocolError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mindroom.desktop.protocol import DesktopCommand

MAX_RESULT_CHARS = 32_000
MAX_RESULT_JSON_BYTES = 24_000
MAX_IMAGE_BYTES = 10 * 1024 * 1024
_TRUNCATION_SUFFIX = "\n…"
_OBSERVE_ACTIONS = frozenset({"status", "profiles", "tabs", "snapshot", "screenshot", "console"})
STABLE_BROWSER_CONTROL_ACTIONS = (
    "start",
    "stop",
    "open",
    "focus",
    "close",
    "navigate",
    "pdf",
    "upload",
    "dialog",
    "act",
)
_CONTROL_ACTIONS = frozenset(STABLE_BROWSER_CONTROL_ACTIONS)
_LEGACY_UNBOUND_CONTROL_ACTIONS = ("start", "stop", "open")
ALL_BROWSER_ACTIONS = _OBSERVE_ACTIONS | _CONTROL_ACTIONS
# Legacy capability fallback set for older bridges that do not advertise stable_targeting=True.
SUPPORTED_BROWSER_ACTIONS = _OBSERVE_ACTIONS | frozenset(_LEGACY_UNBOUND_CONTROL_ACTIONS)

_PARALLEL_BROWSER_ACTIONS = {
    "browser_observe": frozenset({"snapshot", "screenshot", "console"}),
    "browser_control": frozenset({"navigate", "act", "pdf", "dialog", "upload"}),
}
# Do not automatically admit new kinds. resize may change a shared Chromium window;
# close changes lifecycle, and evaluate can run arbitrary page scripts including window operations.
_PARALLEL_BATCH_STEPS = frozenset({"click", "fill", "type", "press", "select", "scroll", "wait", "hover"})
_PARALLEL_ACT_KINDS = _PARALLEL_BATCH_STEPS | {"drag", "batch"}
PARALLEL_EXPLICIT_TARGETS = "parallel_explicit_targets"


@dataclass(frozen=True, slots=True)
class BrowserInputGuard:
    """The bridge's input fence and shutdown intent for a browser command."""

    check: Callable[[], None]
    stopping: Callable[[], bool]
    may_answer_dialog: Callable[[], bool] | None = None


BROWSER_INPUT_GUARD: ContextVar[BrowserInputGuard | None] = ContextVar("desktop_browser_input_guard", default=None)


def check_browser_input() -> None:
    """Refuse the next browser input while allowing the lifecycle owner to clean up."""
    if (guard := BROWSER_INPUT_GUARD.get()) is not None:
        guard.check()


def browser_command_parameters(parameters: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Parse the wire envelope shared by browser observe and control commands."""
    reject_unexpected_parameters(parameters, allowed=frozenset({"browser_action", "browser_parameters"}))
    return (
        required_str_parameter(parameters, "browser_action"),
        required_object_parameter(parameters, "browser_parameters"),
    )


def browser_act_target(parameters: Mapping[str, object], request: Mapping[str, object]) -> str | None:
    """Resolve the two act target locations, rejecting ambiguous tab identity."""
    outer = optional_browser_str(parameters, "targetId")
    inner = optional_browser_str(request, "targetId")
    if outer is not None and inner is not None and outer != inner:
        msg = "Conflicting targetId values in act parameters and request."
        raise PlaywrightBrowserError(msg)
    return inner or outer


def parallel_browser_target(command: DesktopCommand) -> str | None:
    """Return an explicit tab scheduling key, or None for an exclusive command."""
    allowed = _PARALLEL_BROWSER_ACTIONS.get(command.action)
    if allowed is None:
        return None
    try:
        action, parameters = browser_command_parameters(command.parameters)
        if action not in allowed or ("targetId" in parameters and parameters["targetId"] is None):
            return None
        if action == "act":
            raw_request = parameters.get("request")
            if not isinstance(raw_request, dict):
                return None
            request = cast("dict[str, object]", raw_request)
            kind = optional_browser_str(request, "kind")
            if (
                kind not in _PARALLEL_ACT_KINDS
                or ("targetId" in request and request["targetId"] is None)
                or (kind == "batch" and not _has_parallel_batch_steps(request.get("steps")))
            ):
                return None
            target = browser_act_target(parameters, request)
        else:
            target = optional_browser_str(parameters, "targetId")
    except (DesktopProtocolError, PlaywrightBrowserError):
        return None
    return target if target is not None and not any(c.isspace() for c in target) else None


def _has_parallel_batch_steps(steps: object) -> bool:
    return (
        isinstance(steps, list)
        and bool(steps)
        and all(
            isinstance(step, dict)
            and optional_browser_str(step, "kind") in _PARALLEL_BATCH_STEPS
            and step.get("targetId") is None
            for step in steps
        )
    )


class PlaywrightBrowserError(RuntimeError):
    """The local desktop browser provider could not complete a request."""


class PlaywrightActionOutcomeUnknownError(PlaywrightBrowserError):
    """A browser control call failed after dispatch and may have changed page state."""


@dataclass(frozen=True, slots=True)
class BrowserImage:
    """One image returned by a desktop browser action."""

    content: bytes
    mime_type: str


@dataclass(frozen=True, slots=True)
class BrowserProviderResult:
    """Bounded browser result ready for a Matrix response."""

    payload: dict[str, object]
    image: BrowserImage | None = None


class BrowserProvider(Protocol):
    """Async browser capability hosted beside the local desktop bridge."""

    async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:
        """Execute one validated browser action."""
        ...

    async def close(self) -> None:
        """Close local browser-provider resources."""
        ...


def browser_action_requires_control(action: str) -> bool:
    """Return whether one browser action mutates browser or page state."""
    if action not in ALL_BROWSER_ACTIONS:
        msg = f"Unsupported Playwright browser action: {action}."
        raise PlaywrightBrowserError(msg)
    return action in _CONTROL_ACTIONS


def browser_provider_capabilities(provider: BrowserProvider) -> dict[str, object]:
    """Return advertised capabilities for any desktop browser provider."""
    capabilities_getter = getattr(provider, "capabilities", None)
    if callable(capabilities_getter):
        return dict(capabilities_getter())
    stable = bool(getattr(provider, "stable_targeting", False))
    return {
        "mode": getattr(provider, "mode", "extension"),
        "stable_targeting": stable,
        "supported_control_actions": list(
            STABLE_BROWSER_CONTROL_ACTIONS if stable else _LEGACY_UNBOUND_CONTROL_ACTIONS,
        ),
        "running": bool(getattr(provider, "running", False)),
    }


def validated_browser_image(content: bytes, mime_type: str) -> BrowserImage:
    """Validate browser image MIME type and byte bounds."""
    if mime_type not in {"image/jpeg", "image/png"}:
        msg = f"Desktop browser returned unsupported image type: {mime_type}."
        raise PlaywrightBrowserError(msg)
    if not content or len(content) > MAX_IMAGE_BYTES:
        msg = f"Desktop browser image must contain between 1 and {MAX_IMAGE_BYTES} bytes."
        raise PlaywrightBrowserError(msg)
    return BrowserImage(content=content, mime_type=mime_type)


def reject_unexpected_browser_params(parameters: Mapping[str, object], allowed: frozenset[str]) -> None:
    """Reject any keys outside the allowed browser parameter set."""
    unexpected = sorted(set(parameters) - allowed)
    if unexpected:
        msg = f"Unexpected browser parameters: {', '.join(unexpected)}."
        raise PlaywrightBrowserError(msg)


def required_browser_str(parameters: Mapping[str, object], key: str) -> str:
    """Read one required bounded non-empty string parameter."""
    value = optional_browser_str(parameters, key)
    if value is None:
        msg = f"Browser parameter {key} must be a non-empty string."
        raise PlaywrightBrowserError(msg)
    return value


def optional_browser_str(parameters: Mapping[str, object], key: str) -> str | None:
    """Read one optional bounded non-empty string parameter."""
    value = parameters.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 8_000:
        msg = f"Browser parameter {key} must be a non-empty string of at most 8000 characters."
        raise PlaywrightBrowserError(msg)
    return value.strip()


def optional_browser_positive_int(parameters: Mapping[str, object], key: str) -> int | None:
    """Read one optional strictly positive integer parameter."""
    value = parameters.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        msg = f"Browser parameter {key} must be a positive integer."
        raise PlaywrightBrowserError(msg)
    return value


def optional_browser_nonnegative_int(parameters: Mapping[str, object], key: str) -> int | None:
    """Read one optional non-negative integer parameter."""
    value = parameters.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f"Browser parameter {key} must be a non-negative integer."
        raise PlaywrightBrowserError(msg)
    return value


def optional_browser_bool(parameters: Mapping[str, object], key: str) -> bool | None:
    """Read one optional boolean parameter."""
    value = parameters.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        msg = f"Browser parameter {key} must be a boolean."
        raise PlaywrightBrowserError(msg)
    return value


def truncate_result_text(text: str, *, max_chars: int) -> str:
    """Bound model-visible text by characters and its eventual nio JSON encoding."""
    candidate = text[:max_chars]
    truncated = len(candidate) < len(text)
    rendered = candidate.rstrip() + (_TRUNCATION_SUFFIX if truncated else "")
    if json_string_size(rendered) <= MAX_RESULT_JSON_BYTES:
        return rendered

    low = 0
    high = len(candidate)
    while low < high:
        midpoint = (low + high + 1) // 2
        rendered = candidate[:midpoint].rstrip() + _TRUNCATION_SUFFIX
        if json_string_size(rendered) <= MAX_RESULT_JSON_BYTES:
            low = midpoint
        else:
            high = midpoint - 1
    return candidate[:low].rstrip() + _TRUNCATION_SUFFIX


def json_string_size(value: str) -> int:
    """Return the bytes nio's default JSON encoder uses for one string value."""
    return len(json.dumps(value, separators=(",", ":")).encode())


__all__ = [
    "ALL_BROWSER_ACTIONS",
    "BROWSER_INPUT_GUARD",
    "MAX_IMAGE_BYTES",
    "MAX_RESULT_CHARS",
    "MAX_RESULT_JSON_BYTES",
    "PARALLEL_EXPLICIT_TARGETS",
    "STABLE_BROWSER_CONTROL_ACTIONS",
    "SUPPORTED_BROWSER_ACTIONS",
    "BrowserImage",
    "BrowserInputGuard",
    "BrowserProvider",
    "BrowserProviderResult",
    "PlaywrightActionOutcomeUnknownError",
    "PlaywrightBrowserError",
    "browser_act_target",
    "browser_action_requires_control",
    "browser_command_parameters",
    "browser_provider_capabilities",
    "check_browser_input",
    "json_string_size",
    "optional_browser_bool",
    "optional_browser_nonnegative_int",
    "optional_browser_positive_int",
    "optional_browser_str",
    "parallel_browser_target",
    "reject_unexpected_browser_params",
    "required_browser_str",
    "truncate_result_text",
    "validated_browser_image",
]
