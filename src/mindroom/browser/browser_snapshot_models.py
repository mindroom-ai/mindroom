"""Data models, privacy redaction, and line formatters for browser AX snapshots."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import weakref
    from collections.abc import Mapping

    from playwright.async_api import Frame

REDACTED_VALUE = "[REDACTED]"
MAX_SNAPSHOT_NAME_CHARS = 140
MAX_SNAPSHOT_VALUE_CHARS = 200

INTERACTIVE_AX_ROLES = frozenset(
    {
        "button",
        "checkbox",
        "columnheader",
        "combobox",
        "disclosuretriangle",
        "gridcell",
        "input",
        "link",
        "listbox",
        "menu",
        "menubar",
        "menuitem",
        "menuitemcheckbox",
        "menuitemradio",
        "option",
        "radio",
        "radiogroup",
        "rowheader",
        "scrollbar",
        "searchbox",
        "select",
        "slider",
        "spinbutton",
        "switch",
        "tab",
        "tablist",
        "textarea",
        "textbox",
        "treeitem",
    },
)
SKIPPED_CONTENT_ROLES = frozenset(
    {"generic", "iframe", "inlinetextbox", "none", "presentation", "rootwebarea", "webarea"},
)
IGNORED_DEPTH_ROLES = frozenset({"generic", "none", "presentation", "rootwebarea", "webarea"})

_SENSITIVE_AUTOCOMPLETE_TOKENS = frozenset(
    {"current-password", "new-password", "one-time-code", "cc-number", "cc-csc"},
)

_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_SK_KEY_RE = re.compile(r"\bsk[-_][A-Za-z0-9_-]{12,}\b")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")


@dataclass(frozen=True, slots=True)
class ActiveDialog:
    """An active JavaScript dialog currently open on a browser tab."""

    dialog_type: str
    message: str
    default_value: str | None = None

    @classmethod
    def from_playwright(cls, dialog: object) -> ActiveDialog:
        """Build an ``ActiveDialog`` snapshot from a Playwright ``Dialog`` object."""
        raw_type = getattr(dialog, "type", None)
        dialog_type = raw_type.strip() if isinstance(raw_type, str) and raw_type.strip() else "alert"
        raw_message = getattr(dialog, "message", None)
        message = raw_message if isinstance(raw_message, str) else ""
        raw_default = getattr(dialog, "default_value", None)
        default_value = raw_default if isinstance(raw_default, str) and raw_default else None
        return cls(dialog_type=dialog_type, message=message, default_value=default_value)


@dataclass(frozen=True, slots=True)
class SnapshotElement:
    """Compact accessibility + layout element captured from a browser page."""

    ref: str
    role: str
    name: str
    value: str | None = None
    focused: bool = False
    selected: bool = False
    checked: bool | str | None = None
    disabled: bool = False
    expanded: bool | None = None
    frame_id: str | None = None
    backend_dom_node_id: int | None = None
    bounds: tuple[float, float, float, float] | None = None
    selector: str | None = None
    tag: str = ""
    input_type: str = ""
    in_shadow_dom: bool = False
    is_main_frame: bool = True
    is_oopif: bool = False
    frame_url: str | None = None

    def to_aria_dict(self) -> dict[str, Any]:
        """Serialize into the backward-compatible ``aria`` snapshot element shape."""
        payload: dict[str, Any] = {
            "name": self.name,
            "ref": self.ref,
            "role": self.role,
            "selector": self.selector or "",
            "tag": self.tag,
            "type": self.input_type,
        }
        optional_values = (
            ("value", self.value),
            ("checked", self.checked),
            ("expanded", self.expanded),
            ("frameId", self.frame_id),
            ("backendDOMNodeId", self.backend_dom_node_id),
        )
        payload.update({key: val for key, val in optional_values if val is not None})
        payload.update(
            {
                key: True
                for key, flag in (
                    ("focused", self.focused),
                    ("selected", self.selected),
                    ("disabled", self.disabled),
                    ("shadowDom", self.in_shadow_dom),
                )
                if flag
            },
        )
        if self.bounds is not None:
            x, y, width, height = self.bounds
            payload["bounds"] = {
                "x": round(x, 1),
                "y": round(y, 1),
                "width": round(width, 1),
                "height": round(height, 1),
            }
        return payload


@dataclass(frozen=True, slots=True)
class CapturedAXSnapshot:
    """Raw snapshot output returned by the CDP AX + DOMSnapshot collector."""

    url: str
    title: str
    elements: tuple[SnapshotElement, ...]
    frame_refs: dict[str, weakref.ref[Frame]]
    active_dialog: ActiveDialog | None = None


def is_luhn_valid(digits: str) -> bool:
    """Return whether a 13-19 digit string passes the Luhn checksum and is not all zeroes."""
    if not digits.isdigit() or not 13 <= len(digits) <= 19 or set(digits) == {"0"}:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = ord(ch) - ord("0")
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _redact_card_match(match: re.Match[str]) -> str:
    candidate = match.group(0)
    digits = "".join(ch for ch in candidate if ch.isdigit())
    return REDACTED_VALUE if is_luhn_valid(digits) else candidate


def redact_secrets(text: str) -> str:
    """Redact bearer tokens, AWS keys, ``sk-`` API keys, and Luhn-valid card numbers."""
    if not text:
        return text
    cleaned = _BEARER_RE.sub(f"Bearer {REDACTED_VALUE}", text)
    cleaned = _AWS_KEY_RE.sub(REDACTED_VALUE, cleaned)
    cleaned = _SK_KEY_RE.sub(REDACTED_VALUE, cleaned)
    return _CARD_CANDIDATE_RE.sub(_redact_card_match, cleaned)


def is_sensitive_field(
    *,
    input_type: str = "",
    autocomplete: str = "",
    ax_properties: Mapping[str, Any] | None = None,
    role: str = "",
) -> bool:
    """Return whether an input should always mask its value as ``[REDACTED]``."""
    if input_type.strip().lower() == "password" or role.strip().lower() == "password":
        return True
    if autocomplete:
        lowered = autocomplete.lower()
        tokens = set(lowered.split())
        if tokens & _SENSITIVE_AUTOCOMPLETE_TOKENS or any(tok in lowered for tok in _SENSITIVE_AUTOCOMPLETE_TOKENS):
            return True
    if ax_properties:
        return ax_properties.get("password") is True or ax_properties.get("protected") is True
    return False


def format_virtual_dialog(dialog: ActiveDialog) -> str:
    """Format an active blocking JS dialog as a concise virtual ``[dialog]`` snapshot line."""
    message = redact_secrets(" ".join(dialog.message.split()))[:MAX_SNAPSHOT_VALUE_CHARS]
    default_part = ""
    if dialog.default_value:
        default_text = redact_secrets(" ".join(dialog.default_value.split()))[:80]
        default_part = f' [default: "{default_text}"]'
    msg_part = f": {message}" if message else ""
    return f"[dialog] {dialog.dialog_type}{msg_part}{default_part} (actions: dialog(accept=True/False))"


def _element_state_flags(element: SnapshotElement) -> list[str]:
    return [
        label
        for label, enabled in (
            ("focused", element.focused),
            ("selected", element.selected),
            ("checked", element.checked is True),
            ("checked=mixed", element.checked == "mixed"),
            ("disabled", element.disabled),
            ("expanded", element.expanded is True),
            ("collapsed", element.expanded is False),
            ("iframe", not element.is_main_frame),
            ("shadow", element.in_shadow_dom),
        )
        if enabled
    ]


def format_snapshot_element_line(element: SnapshotElement) -> str:
    """Render one ``SnapshotElement`` as a compact AI-snapshot text line."""
    role_or_tag = element.role or element.tag or "element"
    base = f"[{element.ref}] {role_or_tag}"
    if element.name:
        base = f"{base}: {element.name}"
    if element.value:
        base = f'{base} = "{element.value}"'
    flags = _element_state_flags(element)
    return f"{base} [{', '.join(flags)}]" if flags else base


__all__ = [
    "IGNORED_DEPTH_ROLES",
    "INTERACTIVE_AX_ROLES",
    "MAX_SNAPSHOT_NAME_CHARS",
    "MAX_SNAPSHOT_VALUE_CHARS",
    "REDACTED_VALUE",
    "SKIPPED_CONTENT_ROLES",
    "ActiveDialog",
    "CapturedAXSnapshot",
    "SnapshotElement",
    "format_snapshot_element_line",
    "format_virtual_dialog",
    "is_luhn_valid",
    "is_sensitive_field",
    "redact_secrets",
]
