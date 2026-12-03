"""Shared desktop browser provider protocol, action sets, validators, and result bounds."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping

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
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars and json_string_size(rendered := text.rstrip()) <= MAX_RESULT_JSON_BYTES:
        return rendered
    suffix = _TRUNCATION_SUFFIX[-max_chars:]
    candidate = text[: max_chars - len(suffix)]
    rendered = candidate.rstrip() + suffix
    if json_string_size(rendered) <= MAX_RESULT_JSON_BYTES:
        return rendered

    low = 0
    high = len(candidate)
    while low < high:
        midpoint = (low + high + 1) // 2
        rendered = candidate[:midpoint].rstrip() + suffix
        if json_string_size(rendered) <= MAX_RESULT_JSON_BYTES:
            low = midpoint
        else:
            high = midpoint - 1
    return candidate[:low].rstrip() + suffix


def json_string_size(value: str) -> int:
    """Return the bytes nio's default JSON encoder uses for one string value."""
    return len(json.dumps(value, separators=(",", ":")).encode())


__all__ = [
    "ALL_BROWSER_ACTIONS",
    "MAX_IMAGE_BYTES",
    "MAX_RESULT_CHARS",
    "MAX_RESULT_JSON_BYTES",
    "STABLE_BROWSER_CONTROL_ACTIONS",
    "SUPPORTED_BROWSER_ACTIONS",
    "BrowserImage",
    "BrowserProvider",
    "BrowserProviderResult",
    "PlaywrightActionOutcomeUnknownError",
    "PlaywrightBrowserError",
    "browser_action_requires_control",
    "browser_provider_capabilities",
    "json_string_size",
    "optional_browser_bool",
    "optional_browser_nonnegative_int",
    "optional_browser_positive_int",
    "optional_browser_str",
    "reject_unexpected_browser_params",
    "required_browser_str",
    "truncate_result_text",
    "validated_browser_image",
]
