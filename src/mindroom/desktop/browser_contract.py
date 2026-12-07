"""Shared desktop browser provider protocol, action sets, validators, and result bounds."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

from mindroom.desktop.command_parameters import (
    reject_unexpected_parameters,
    required_object_parameter,
    required_str_parameter,
)
from mindroom.desktop.protocol import DesktopProtocolError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.desktop.protocol import DesktopCommand

MAX_RESULT_CHARS = 32_000
MAX_RESULT_JSON_BYTES = 24_000
_MAX_IMAGE_BYTES = 10 * 1024 * 1024
_TRUNCATION_SUFFIX = "\n…"
_OBSERVE_ACTIONS = frozenset({"status", "profiles", "tabs", "snapshot", "screenshot", "console"})
BROWSER_STOP_ACTION = "stop"  # Exclusive teardown still requires control, but Esc does not interrupt it.
STABLE_BROWSER_CONTROL_ACTIONS = (
    "start",
    BROWSER_STOP_ACTION,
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
_LEGACY_UNBOUND_CONTROL_ACTIONS = ("start", BROWSER_STOP_ACTION, "open")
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
BROWSER_OUTCOME_UNKNOWN_WARNING = (
    "The desktop action outcome is unknown and it may have completed; do not repeat the action automatically. "
    "Request browser_read(action='tabs' or 'snapshot', target='desktop') before deciding the next step."
)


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
    # Esc recovery must distinguish a confirmed empty browser from a filtered or offline listing.
    authoritative_empty_tabs: bool = False


class BrowserProvider(Protocol):
    """Async browser capability hosted beside the local desktop bridge."""

    async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:
        """Execute one validated browser action."""
        ...

    async def close(self) -> None:
        """Close local browser-provider resources."""
        ...


class NativeBrowserProvider(BrowserProvider, Protocol):
    """Browser lifecycle controls reserved to the native helper."""

    async def connect_locally(self) -> None:
        """Connect at the local user's request."""
        ...

    async def disconnect_locally(self) -> None:
        """Disconnect at the local user's request, not as an agent session stop."""
        ...


def browser_action_requires_control(action: str) -> bool:
    """Return whether a browser action requires a local control grant."""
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
    if not content or len(content) > _MAX_IMAGE_BYTES:
        msg = f"Desktop browser image must contain between 1 and {_MAX_IMAGE_BYTES} bytes."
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
    return fit_result_text(text, max_chars=max_chars)[0]


def fit_result_text(text: str, *, max_chars: int) -> tuple[str, bool]:
    """Bound model-visible text and report whether it was clipped."""
    if max_chars <= 0:
        return "", bool(text)
    if len(text) <= max_chars and _json_string_size(rendered := text.rstrip()) <= MAX_RESULT_JSON_BYTES:
        return rendered, False
    suffix = _TRUNCATION_SUFFIX[-max_chars:]
    candidate = text[: max_chars - len(suffix)]
    rendered = candidate.rstrip() + suffix
    if _json_string_size(rendered) <= MAX_RESULT_JSON_BYTES:
        return rendered, True

    low = 0
    high = len(candidate)
    while low < high:
        midpoint = (low + high + 1) // 2
        rendered = candidate[:midpoint].rstrip() + suffix
        if _json_string_size(rendered) <= MAX_RESULT_JSON_BYTES:
            low = midpoint
        else:
            high = midpoint - 1
    return candidate[:low].rstrip() + suffix, True


def _json_string_size(value: str) -> int:
    """Return the bytes nio's default JSON encoder uses for one string value."""
    return len(json.dumps(value, separators=(",", ":")).encode())


__all__ = [
    "ALL_BROWSER_ACTIONS",
    "BROWSER_OUTCOME_UNKNOWN_WARNING",
    "BROWSER_STOP_ACTION",
    "MAX_RESULT_CHARS",
    "MAX_RESULT_JSON_BYTES",
    "PARALLEL_EXPLICIT_TARGETS",
    "STABLE_BROWSER_CONTROL_ACTIONS",
    "SUPPORTED_BROWSER_ACTIONS",
    "BrowserImage",
    "BrowserProvider",
    "BrowserProviderResult",
    "NativeBrowserProvider",
    "PlaywrightActionOutcomeUnknownError",
    "PlaywrightBrowserError",
    "browser_act_target",
    "browser_action_requires_control",
    "browser_command_parameters",
    "browser_provider_capabilities",
    "fit_result_text",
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
