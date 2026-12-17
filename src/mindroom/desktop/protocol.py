"""Typed wire protocol for the Matrix desktop worker."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Literal, Self, cast
from urllib.parse import urlsplit

from mindroom.desktop.input import (
    ALLOWED_SYMBOLIC_HOTKEYS,
    CLICK_MODIFIERS,
    DESKTOP_SAFE_KEYS,
    DESKTOP_SCROLL_DIRECTIONS,
    MAX_DRAG_WAYPOINTS,
    MAX_SCROLL_PIXELS,
    PASTE_FORMATS,
    normalize_click_modifiers,
    normalize_key_chord,
)
from mindroom.matrix.encrypted_file import (
    ENCRYPTED_FILE_KEY_ALGORITHM,
    ENCRYPTED_FILE_KEY_TYPE,
    ENCRYPTED_FILE_VERSION,
    encrypted_file_content_from_values,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

DESKTOP_COMMAND_EVENT_TYPE = "io.mindroom.desktop.command.v2"
DESKTOP_LIVE_SESSION_EVENT_TYPE = "io.mindroom.desktop.live_session.v1"
DESKTOP_RESPONSE_EVENT_TYPE = "io.mindroom.desktop.response.v2"
DESKTOP_PAIRING_CLAIM_EVENT_TYPE = "io.mindroom.desktop.pairing_claim.v1"
DESKTOP_PAIRING_ACCEPTED_EVENT_TYPE = "io.mindroom.desktop.pairing_accepted.v1"
DESKTOP_SETUP_REQUEST_EVENT_TYPE = "io.mindroom.desktop.setup_request.v1"
DESKTOP_SETUP_OFFER_EVENT_TYPE = "io.mindroom.desktop.setup_offer.v1"
DESKTOP_PAIRING_CONFIRM_EVENT_TYPE = "io.mindroom.desktop.pairing_confirm.v1"
DESKTOP_PAIRING_CONFIRMED_EVENT_TYPE = "io.mindroom.desktop.pairing_confirmed.v1"
DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE = "io.mindroom.desktop.disconnect_request.v1"
DESKTOP_DISCONNECT_CONFIRMED_EVENT_TYPE = "io.mindroom.desktop.disconnect_confirmed.v1"
DESKTOP_COMPUTERS_REQUEST_EVENT_TYPE = "io.mindroom.desktop.computers_request.v1"
DESKTOP_COMPUTERS_RESULT_EVENT_TYPE = "io.mindroom.desktop.computers_result.v1"
DESKTOP_DISCONNECT_REQUEST_V2_EVENT_TYPE = "io.mindroom.desktop.disconnect_request.v2"
DESKTOP_DISCONNECT_CONFIRMED_V2_EVENT_TYPE = "io.mindroom.desktop.disconnect_confirmed.v2"
DESKTOP_DEVICE_UPDATE_REQUEST_EVENT_TYPE = "io.mindroom.desktop.device_update_request.v1"
DESKTOP_DEVICE_UPDATE_CONFIRMED_EVENT_TYPE = "io.mindroom.desktop.device_update_confirmed.v1"
_DESKTOP_PROTOCOL_VERSION = 2
DESKTOP_SHELL_PROTOCOL_VERSION = 2
_PAIRING_V1_VERSION = 1
_MIN_PAIRING_NONCE_CHARS = 16
MAX_COMMAND_TTL_MS = 120_000
MAX_SETTLE_MS = 2_000
DEFAULT_WAIT_FOR_TIMEOUT_MS = 3_000
MAX_WAIT_FOR_TIMEOUT_MS = 10_000
_MAX_WINDOW_ID = 0xFFFFFFFF
MAX_BATCH_STEPS = 10
MAX_BATCH_STEP_WAIT_MS = 2_000
_MAX_BATCH_TOTAL_WAIT_MS = 3_000
_GUI_ACTION_SPECS: dict[str, tuple[Literal["semantic", "pointer", "input"], frozenset[str]]] = {
    "click_element": ("semantic", frozenset({"element_ref", "element_index", "click_count", "modifiers"})),
    "set_value": ("semantic", frozenset({"element_ref", "element_index", "value"})),
    "scroll_element": ("semantic", frozenset({"element_ref", "element_index", "direction", "pages"})),
    "perform_action": ("semantic", frozenset({"element_ref", "element_index", "action_name"})),
    "select_text": ("semantic", frozenset({"element_ref", "element_index", "text", "start", "end"})),
    "click": ("pointer", frozenset({"x", "y", "button", "click_count", "modifiers"})),
    "double_click": ("pointer", frozenset({"x", "y", "button"})),
    "hover": ("pointer", frozenset({"x", "y"})),
    "drag": ("pointer", frozenset({"start_x", "start_y", "end_x", "end_y", "duration_ms", "waypoints"})),
    "type_text": ("input", frozenset({"text", "element_ref", "element_index"})),
    "paste": ("input", frozenset({"text", "format", "element_ref", "element_index"})),
    "scroll": ("input", frozenset({"direction", "pages", "pixels", "x", "y", "element_ref", "element_index"})),
    "keypress": ("input", frozenset({"keys", "symbolic_hotkey", "element_ref", "element_index"})),
}
_BATCH_GUI_EXTRA_KEYS = frozenset({"action", "state_id"})
_BATCH_NON_GUI_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "wait": frozenset({"action", "ms"}),
    "wait_for": frozenset({"action", "text", "role", "state", "timeout_ms", "window_id"}),
}
_BATCH_STEP_ACTIONS: tuple[str, ...] = (*_GUI_ACTION_SPECS, *_BATCH_NON_GUI_ALLOWED_KEYS)
_BATCH_STEP_ACTION_SET = frozenset(_BATCH_STEP_ACTIONS)
DESKTOP_SEMANTIC_CONTROL_ACTIONS = frozenset(
    action for action, (kind, _) in _GUI_ACTION_SPECS.items() if kind == "semantic"
)
DESKTOP_GUI_CONTROL_ACTIONS = frozenset(_GUI_ACTION_SPECS)
DESKTOP_OVERLAY_ACTIONS = frozenset({"annotate", "clear_annotations"})
_OVERLAY_COORDINATES = {
    "rect": ("x", "y", "width", "height"),
    "circle": ("cx", "cy", "r"),
    "arrow": ("x1", "y1", "x2", "y2"),
    "label": ("x", "y"),
}
_OVERLAY_COORDINATE_SCHEMAS: dict[str, dict[str, object]] = {
    key: {"type": "integer", "minimum": 1 if key in {"width", "height", "r"} else 0, "maximum": 1000}
    for coordinates in _OVERLAY_COORDINATES.values()
    for key in coordinates
}
_OVERLAY_COLORS = ("blue", "amber", "red", "green", "violet", "neutral")
_OVERLAY_STYLES = {"strokeWidth": (1, 8, 3), "fillAlpha": (0, 0.35, 0)}
_ANNOTATION_ID_PATTERN = r"[A-Za-z0-9_-]{1,64}"
_GUI_BUTTONS = ("left", "middle", "right")
_GUI_KEY_ENUM = sorted(
    DESKTOP_SAFE_KEYS | {"command", "cmd", "ctrl", "shift", "a", "c", "x", "v", "z", "f", "s", "l", "k"},
)
_GUI_PARAMETER_SCHEMAS: dict[str, dict[str, object]] = {
    "element_ref": {"type": "string"},
    "element_index": {"type": "integer", "minimum": 0},
    "action_name": {"type": "string"},
    "value": {"type": "string", "maxLength": 2000},
    **_OVERLAY_COORDINATE_SCHEMAS,
    "ttl_ms": {"type": "integer", "minimum": 1000, "maximum": 60000},
    "button": {"type": "string", "enum": list(_GUI_BUTTONS)},
    "click_count": {"type": "integer", "minimum": 1, "maximum": 3},
    "modifiers": {
        "type": "array",
        "items": {"type": "string", "enum": sorted(CLICK_MODIFIERS)},
        "maxItems": 4,
    },
    "start_x": {"type": "integer", "minimum": 0, "maximum": 1000},
    "start_y": {"type": "integer", "minimum": 0, "maximum": 1000},
    "end_x": {"type": "integer", "minimum": 0, "maximum": 1000},
    "end_y": {"type": "integer", "minimum": 0, "maximum": 1000},
    "duration_ms": {"type": "integer", "minimum": 100, "maximum": 2000},
    "waypoints": {
        "type": "array",
        "maxItems": MAX_DRAG_WAYPOINTS,
        "items": {
            "type": "object",
            "additionalProperties": False,
            "properties": {axis: {"type": "integer", "minimum": 0, "maximum": 1000} for axis in ("x", "y")},
            "required": ["x", "y"],
        },
        "description": "macOS drag: intermediate points in the same normalized image as both endpoints.",
    },
    "text": {"type": "string", "minLength": 1, "maxLength": 2000},
    "format": {"type": "string", "enum": sorted(PASTE_FORMATS)},
    "start": {"type": "integer", "minimum": 0},
    "end": {"type": "integer", "minimum": 0},
    "direction": {"type": "string", "enum": sorted(DESKTOP_SCROLL_DIRECTIONS)},
    "pages": {"type": "integer", "minimum": 1, "maximum": 10},
    "pixels": {
        "type": "integer",
        "minimum": 1,
        "maximum": MAX_SCROLL_PIXELS,
        "description": "macOS scroll: pixel delta instead of pages. Omit pages.",
    },
    "symbolic_hotkey": {
        "type": "string",
        "enum": sorted(ALLOWED_SYMBOLIC_HOTKEYS),
        "description": "macOS keypress instead of keys: primary-screen under computer control only; no element.",
    },
    "keys": {
        "type": "array",
        "items": {"type": "string", "enum": _GUI_KEY_ENUM},
        "minItems": 1,
        "maxItems": 3,
    },
    "ms": {
        "type": "integer",
        "minimum": 1,
        "maximum": MAX_BATCH_STEP_WAIT_MS,
        "description": "Milliseconds to wait (wait step only).",
    },
    "role": {"type": "string", "minLength": 1, "maxLength": 256},
    "state": {"type": "string", "enum": ["present", "absent"]},
    "timeout_ms": {"type": "integer", "minimum": 1, "maximum": MAX_BATCH_STEP_WAIT_MS},
    "window_id": {"type": "integer", "minimum": 1},
}
_GUI_CONTROL_PARAMETER_OVERRIDES: dict[str, dict[str, object]] = {
    "element_ref": {"description": "Element ref from state_id (preferred over element_index)."},
    "element_index": {"description": "Element index from state_id."},
    "action_name": {"description": "Semantic action advertised by element."},
    "x": {"description": "Fallback x in window."},
    "y": {"description": "Fallback y in window."},
    "button": {"default": "left"},
    "click_count": {"default": 1, "description": "Optional click count (1-3) for click or click_element."},
    "modifiers": {"description": "Optional modifier keys (cmd, shift, alt, ctrl) held during click or click_element."},
    "duration_ms": {"default": 500},
    "text": {
        "description": (
            "Text for type_text (without element_ref/element_index, no newlines/tabs/control chars; "
            "use keypress for Enter/Tab), paste (supports multiline text/md/html), or select_text substring match."
        ),
    },
    "format": {"default": "text", "description": "Paste format: text (default), md (Markdown->HTML), or html."},
    "start": {"description": "0-based inclusive start character index for select_text."},
    "end": {"description": "0-based exclusive end character index for select_text."},
    "pages": {"default": 1},
    "keys": {
        "description": (
            "Navigation (including space), shift+nav/return, command/ctrl+a/c/x/v/z/f/s/l/k/enter, "
            "or command/ctrl+shift+z/f (no OS shortcuts; optional element_ref/element_index targets one element)."
        ),
    },
}
_GUI_ACTION_KEYS = frozenset().union(*(keys for _, keys in _GUI_ACTION_SPECS.values()))
_BATCH_ACTION_KEYS = _GUI_ACTION_KEYS.union(*_BATCH_NON_GUI_ALLOWED_KEYS.values())
_MAX_SCREENSHOT_BYTES = 10 * 1024 * 1024
MAX_SHELL_OUTPUT_BYTES = 10 * 1024 * 1024
SHELL_OUTPUT_MIME_TYPE = "text/plain"
# Measured as ASCII-escaped JSON, the form nio encrypts, including the bridge's metrics. Olm framing and
# base64 then add a third, and maximum-length Matrix IDs add about 1.5 KiB of envelope. The rest covers the
# request_status receipt that wraps a stored response.
MAX_INLINE_RESPONSE_BYTES = 40_960
_MAX_COMMAND_PARAMETERS_BYTES = 16 * 1024
_PAIRING_VERIFICATION_HEX_CHARS = 16

type DesktopAction = Literal[
    "status",
    "request_status",
    "list_apps",
    "launch_app",
    "get_app_state",
    "wait_for",
    "screenshot",
    "click_element",
    "set_value",
    "scroll_element",
    "perform_action",
    "select_text",
    "click",
    "double_click",
    "hover",
    "drag",
    "type_text",
    "paste",
    "scroll",
    "keypress",
    "batch",
    "annotate",
    "clear_annotations",
    "browser_observe",
    "browser_control",
    "list_folders",
    "list_directory",
    "read_file",
    "run_shell",
    "check_shell",
    "kill_shell",
]

DESKTOP_NATIVE_CONTROL_ACTIONS = ("launch_app", *_GUI_ACTION_SPECS, "batch", *sorted(DESKTOP_OVERLAY_ACTIONS))
DESKTOP_CONTROL_ACTIONS = frozenset((*DESKTOP_NATIVE_CONTROL_ACTIONS, "browser_control"))
DESKTOP_BROWSER_ACTIONS = frozenset({"browser_observe", "browser_control"})
DESKTOP_APP_CONTROL_ACTIONS = DESKTOP_CONTROL_ACTIONS - DESKTOP_BROWSER_ACTIONS - {"clear_annotations"}
DESKTOP_FILE_ACTIONS = frozenset({"list_folders", "list_directory", "read_file"})
DESKTOP_SHELL_ACTIONS = frozenset({"run_shell", "check_shell", "kill_shell"})
DESKTOP_APP_ACTIONS = frozenset({"get_app_state", "wait_for", "screenshot", *DESKTOP_APP_CONTROL_ACTIONS})
_DESKTOP_ACTIONS = frozenset(
    {
        "status",
        "request_status",
        "list_apps",
        *DESKTOP_APP_ACTIONS,
        *DESKTOP_OVERLAY_ACTIONS,
        *DESKTOP_BROWSER_ACTIONS,
        *DESKTOP_FILE_ACTIONS,
        *DESKTOP_SHELL_ACTIONS,
    },
)


type DesktopObservationMode = Literal["none", "tree", "screenshot", "both"]
type DesktopWaitState = Literal["present", "absent"]
type DesktopMediaKind = Literal["screenshot", "output_attachment"]

_MEDIA_MIME_TYPES: dict[DesktopMediaKind, frozenset[str]] = {
    "screenshot": frozenset({"image/jpeg", "image/png"}),
    "output_attachment": frozenset({SHELL_OUTPUT_MIME_TYPE}),
}
MEDIA_MAX_BYTES: dict[DesktopMediaKind, int] = {
    "screenshot": _MAX_SCREENSHOT_BYTES,
    "output_attachment": MAX_SHELL_OUTPUT_BYTES,
}


def desktop_observation_mode(action: str, value: object = "both") -> DesktopObservationMode:
    """Validate explicit native observation choices before any local operation."""
    match value if isinstance(value, str) else None:
        case ("none" | "tree" | "screenshot" | "both") as mode:
            pass
        case _:
            msg = "Desktop observation must be none, tree, screenshot, or both."
            raise DesktopProtocolError(msg)
    if mode != "both" and action in DESKTOP_OVERLAY_ACTIONS:
        msg = "Desktop overlays do not take a follow-up observation. Omit observation."
        raise DesktopProtocolError(msg)
    if mode != "both" and action not in DESKTOP_APP_ACTIONS:
        msg = "Desktop observation selection requires an application action."
        raise DesktopProtocolError(msg)
    if action == "screenshot" and mode in {"none", "tree"}:
        msg = "The screenshot action requires a screenshot observation."
        raise DesktopProtocolError(msg)
    if mode == "none" and action not in DESKTOP_APP_CONTROL_ACTIONS:
        msg = f"The {action} action requires an observation."
        raise DesktopProtocolError(msg)
    return mode


def desktop_settle_ms(
    action: str,
    value: object = None,
    *,
    supplied: bool = False,
    mode: DesktopObservationMode = "both",
) -> int:
    """Validate optional post-action settle delay before follow-up observation."""
    if value is None:
        if supplied:
            msg = f"Desktop settle_ms must be an integer from 0 to {MAX_SETTLE_MS}."
            raise DesktopProtocolError(msg)
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_SETTLE_MS:
        msg = f"Desktop settle_ms must be an integer from 0 to {MAX_SETTLE_MS}."
        raise DesktopProtocolError(msg)
    if action in DESKTOP_OVERLAY_ACTIONS:
        msg = "Desktop overlays do not support settle_ms."
        raise DesktopProtocolError(msg)
    if supplied or value > 0:
        if action not in DESKTOP_APP_CONTROL_ACTIONS:
            msg = "Desktop settle_ms requires an application control action."
            raise DesktopProtocolError(msg)
        if value > 0 and mode == "none":
            msg = "Desktop settle_ms cannot be positive when observation is none."
            raise DesktopProtocolError(msg)
    return value


def desktop_wait_state(value: object = "present") -> DesktopWaitState:
    """Validate the condition polarity for wait_for."""
    if value == "present":
        return "present"
    if value == "absent":
        return "absent"
    msg = "Desktop wait_for state must be present or absent."
    raise DesktopProtocolError(msg)


def desktop_wait_for_timeout_ms(value: object = None, *, supplied: bool = False) -> int:
    """Validate the bounded wait_for timeout in milliseconds."""
    if value is None:
        if supplied:
            msg = f"Desktop timeout_ms must be an integer from 1 to {MAX_WAIT_FOR_TIMEOUT_MS}."
            raise DesktopProtocolError(msg)
        return DEFAULT_WAIT_FOR_TIMEOUT_MS
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_WAIT_FOR_TIMEOUT_MS:
        msg = f"Desktop timeout_ms must be an integer from 1 to {MAX_WAIT_FOR_TIMEOUT_MS}."
        raise DesktopProtocolError(msg)
    return value


def desktop_display_id(action: str, parameters: Mapping[str, object]) -> str | None:
    """Only a new whole-screen read can choose a display; controls use the observed binding."""
    if "display_id" not in parameters:
        return None
    if (
        action not in {"get_app_state", "screenshot"}
        or parameters.get("app") != "primary-screen"
        or "window_id" in parameters
    ):
        msg = "Desktop display_id requires get_app_state or screenshot of primary-screen without window_id."
        raise DesktopProtocolError(msg)
    value = parameters["display_id"]
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_:-]{1,64}", value):
        msg = "Desktop display_id must contain 1 to 64 ASCII letters, digits, underscores, hyphens or colons."
        raise DesktopProtocolError(msg)
    return value


def desktop_window_id(
    action: str,
    value: object = None,
    *,
    supplied: bool = False,
) -> int | None:
    """Validate optional macOS window_id targeting for get_app_state, wait_for, and screenshot."""
    if value is None:
        if supplied:
            msg = "Desktop window_id must be a positive integer."
            raise DesktopProtocolError(msg)
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= _MAX_WINDOW_ID:
        msg = "Desktop window_id must be a positive integer."
        raise DesktopProtocolError(msg)
    if action not in {"get_app_state", "wait_for", "screenshot"}:
        msg = "Desktop window_id is only supported for get_app_state, wait_for, and screenshot."
        raise DesktopProtocolError(msg)
    return value


DESKTOP_APP_STATE_FILTER_PARAMETERS = frozenset({"interactive_only", "query", "root_ref", "include_bounds"})
_MAX_FILTER_STRING_LENGTH = 256


@dataclass(frozen=True, slots=True)
class DesktopAppStateOptions:
    """Validated optional filtering and serialization options for ``get_app_state``."""

    interactive_only: bool = False
    query: str | None = None
    root_ref: str | None = None
    include_bounds: bool = False

    @property
    def _is_filtered(self) -> bool:
        """Return whether the public element list is a filtered subset of the window tree."""
        return self.interactive_only or self.query is not None or self.root_ref is not None


def desktop_app_state_options(
    action: str,
    parameters: dict[str, object],
    *,
    mode: DesktopObservationMode = "both",
) -> DesktopAppStateOptions:
    """Validate optional ``get_app_state`` filtering and bounds parameters."""
    present = sorted(DESKTOP_APP_STATE_FILTER_PARAMETERS & parameters.keys())
    if action != "get_app_state":
        if present:
            msg = f"Unexpected desktop parameters: {', '.join(present)}."
            raise DesktopProtocolError(msg)
        return DesktopAppStateOptions()
    interactive_only = parameters.get("interactive_only", False)
    if not isinstance(interactive_only, bool):
        msg = "Desktop parameter interactive_only must be a boolean."
        raise DesktopProtocolError(msg)
    include_bounds = parameters.get("include_bounds", False)
    if not isinstance(include_bounds, bool):
        msg = "Desktop parameter include_bounds must be a boolean."
        raise DesktopProtocolError(msg)
    query = _optional_filter_str(parameters, "query")
    root_ref = _optional_filter_str(parameters, "root_ref")
    options = DesktopAppStateOptions(
        interactive_only=interactive_only,
        query=query,
        root_ref=root_ref,
        include_bounds=include_bounds,
    )
    if mode == "screenshot" and (options._is_filtered or options.include_bounds):
        msg = "Accessibility tree filters require a tree observation."
        raise DesktopProtocolError(msg)
    return options


def _optional_filter_str(parameters: dict[str, object], key: str) -> str | None:
    if key not in parameters:
        return None
    value = parameters[key]
    if not isinstance(value, str) or not value.strip():
        msg = f"Desktop parameter {key} must be a non-empty string."
        raise DesktopProtocolError(msg)
    if len(value) > _MAX_FILTER_STRING_LENGTH:
        msg = f"Desktop parameter {key} must not exceed {_MAX_FILTER_STRING_LENGTH} characters."
        raise DesktopProtocolError(msg)
    return value


def desktop_full_state(action: str, value: object = False, *, supplied: bool = False) -> bool:
    """Validate the optional full-tree override for ``get_app_state``."""
    if not isinstance(value, bool):
        msg = "Desktop parameter full_state must be a boolean."
        raise DesktopProtocolError(msg)
    if (supplied or value) and action != "get_app_state":
        msg = "Desktop full_state requires the get_app_state action."
        raise DesktopProtocolError(msg)
    return value


def _overlay_properties() -> dict[str, object]:
    return {
        "annotation_id": {
            "type": "string",
            "pattern": f"^{_ANNOTATION_ID_PATTERN}$",
            "description": "Group ID (generated by annotate if omitted; omit on clear_annotations to clear all yours).",
        },
        "ttl_ms": {**_GUI_PARAMETER_SCHEMAS["ttl_ms"], "description": "Annotation lifetime (default 10000)."},
        "primitives": {
            "type": "array",
            "minItems": 1,
            "maxItems": 10,
            "description": (
                "annotate: rect(x,y,width,height), circle(cx,cy,r), arrow(x1,y1,x2,y2), label(x,y,text). "
                "Keep shapes inside the observed image (0-1000); no secrets. strokeWidth except labels; "
                "fillAlpha only on rectangles and circles."
            ),
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["kind"],
                "properties": {
                    "kind": {"type": "string", "enum": list(_OVERLAY_COORDINATES)},
                    "color": {"type": "string", "enum": list(_OVERLAY_COLORS)},
                    "text": {"type": "string", "minLength": 1, "maxLength": 160},
                    **_OVERLAY_COORDINATE_SCHEMAS,
                    **{
                        key: {"type": "number", "minimum": low, "maximum": high}
                        for key, (low, high, _) in _OVERLAY_STYLES.items()
                    },
                },
            },
        },
    }


def gui_control_parameter_properties() -> dict[str, object]:
    """Expose the protocol's GUI parameters and batch step schema for desktop_control."""
    step_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "action": {"type": "string", "enum": list(_BATCH_STEP_ACTIONS)},
            "state_id": {"type": "string", "description": "Optional state_id override for this step."},
            **{key: schema for key, schema in _GUI_PARAMETER_SCHEMAS.items() if key in _BATCH_ACTION_KEYS},
        },
        "required": ["action"],
    }
    properties: dict[str, object] = {
        "state_id": {
            "type": "string",
            "description": "App state ID (required except launch_app and clear_annotations; batch default; expires in 120s).",
        },
        **_overlay_properties(),
        "confirm": {
            "type": "boolean",
            "enum": [True],
            "description": "Require local approval for a standalone click, double_click or drag without waypoints.",
        },
        **{
            key: {**schema, **_GUI_CONTROL_PARAMETER_OVERRIDES.get(key, {})}
            for key, schema in _GUI_PARAMETER_SCHEMAS.items()
            if key in _GUI_ACTION_KEYS
        },
        "steps": {
            "type": "array",
            "items": step_schema,
            "minItems": 1,
            "maxItems": MAX_BATCH_STEPS,
            "description": (
                f"Ordered list of 1-{MAX_BATCH_STEPS} steps for action='batch' "
                f"(sum of wait/drag ms + settle_ms <= {_MAX_BATCH_TOTAL_WAIT_MS})."
            ),
        },
    }
    # The tool schema may be adapted independently of the constraints used to parse the wire payload.
    return deepcopy(properties)


def batch_duration_ms(steps: list[dict[str, object]], *, settle_ms: int = 0) -> int:
    """Return total explicit wait, wait_for, and drag duration in milliseconds plus settle_ms."""
    step_ms = 0
    for step in steps:
        action = step["action"]
        if action == "wait":
            step_ms += cast("int", step["ms"])
        elif action == "wait_for":
            step_ms += cast("int", step.get("timeout_ms", MAX_BATCH_STEP_WAIT_MS))
        elif action == "drag":
            step_ms += cast("int", step.get("duration_ms", 500))
    return step_ms + settle_ms


@dataclass(frozen=True, slots=True)
class _GuiParseContext:
    allow_element_ref: bool
    param_prefix: str
    action_prefix: str
    batch_step_index: int | None


def _gui_parse_context(*, allow_element_ref: bool = True, batch_step_index: int | None = None) -> _GuiParseContext:
    if batch_step_index is None:
        return _GuiParseContext(allow_element_ref, "Desktop parameter ", "Desktop action ", None)
    prefix = f"Batch step {batch_step_index} "
    return _GuiParseContext(allow_element_ref, prefix, prefix, batch_step_index)


def _overlay_text(parameters: Mapping[str, object], key: str, *, limit: int = 256) -> str:
    # Keep the native safety module's logging stack out of slim protocol imports.
    from mindroom.desktop.os_safety import redact_sensitive_text  # noqa: PLC0415

    text = _gui_str(parameters, key, _gui_parse_context(), max_length=limit)
    if not text.isprintable() or not text.strip() or redact_sensitive_text(text) != text:
        msg = f"Desktop overlay {key} must be printable, single-line, non-sensitive text."
        raise DesktopProtocolError(msg)
    return text


def _overlay_coordinates(kind: str, shape: dict[str, object]) -> dict[str, int]:
    ctx = _gui_parse_context()
    coords = {key: _gui_int(shape, key, ctx) for key in _OVERLAY_COORDINATES[kind]}
    if kind == "rect" and (coords["x"] + coords["width"] > 1000 or coords["y"] + coords["height"] > 1000):
        msg = "Desktop rectangle must fit inside the observed image."
        raise DesktopProtocolError(msg)
    if kind == "circle" and any(not coords["r"] <= coords[key] <= 1000 - coords["r"] for key in ("cx", "cy")):
        msg = "Desktop circle must fit inside the observed image."
        raise DesktopProtocolError(msg)
    if kind == "arrow" and (coords["x1"], coords["y1"]) == (coords["x2"], coords["y2"]):
        msg = "Desktop arrow requires distinct endpoints."
        raise DesktopProtocolError(msg)
    return coords


def _overlay_primitive(raw: object) -> dict[str, object]:
    shape = _object_mapping(raw, "Desktop overlay primitive")
    kind = shape.get("kind")
    if not isinstance(kind, str) or kind not in _OVERLAY_COORDINATES:
        msg = "Desktop primitive kind must be rect, circle, arrow or label."
        raise DesktopProtocolError(msg)
    color = shape.get("color", "blue")
    if color not in _OVERLAY_COLORS:
        msg = "Unsupported desktop overlay color."
        raise DesktopProtocolError(msg)
    normalized: dict[str, object] = {"kind": kind, "color": color, **_overlay_coordinates(kind, shape)}
    if kind == "label":
        normalized["text"] = _overlay_text(shape, "text", limit=160)
    else:
        for key, (low, high, default) in _OVERLAY_STYLES.items():
            if kind == "arrow" and key == "fillAlpha":
                continue
            value = shape.get(key, default)
            if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
                msg = f"Desktop primitive {key} must be between {low} and {high}."
                raise DesktopProtocolError(msg)
            normalized[key] = value
    if shape.keys() - normalized.keys():
        msg = f"Unexpected fields for desktop {kind} primitive."
        raise DesktopProtocolError(msg)
    return normalized


def normalize_overlay_action(action: str, parameters: Mapping[str, object]) -> dict[str, object]:
    """Validate an entire standalone overlay request before mapping any geometry or clearing groups."""
    normalized: dict[str, object] = {}
    if action not in DESKTOP_OVERLAY_ACTIONS:
        msg = "Unsupported desktop overlay action."
        raise DesktopProtocolError(msg)
    if "annotation_id" in parameters:
        annotation_id = _overlay_text(parameters, "annotation_id", limit=64)
        if not re.fullmatch(_ANNOTATION_ID_PATTERN, annotation_id):
            msg = "Desktop annotation_id must use ASCII letters, digits, underscores or hyphens."
            raise DesktopProtocolError(msg)
        normalized["annotation_id"] = annotation_id
    if action == "annotate":
        normalized["app"] = _overlay_text(parameters, "app")
        normalized["state_id"] = _overlay_text(parameters, "state_id")
        normalized["ttl_ms"] = _gui_int(parameters, "ttl_ms", _gui_parse_context(), default=10000)
        primitives = parameters.get("primitives")
        if not isinstance(primitives, list) or not 1 <= len(primitives) <= 10:
            msg = "Desktop annotate requires a list of 1 to 10 primitives."
            raise DesktopProtocolError(msg)
        normalized["primitives"] = [_overlay_primitive(shape) for shape in primitives]
    if parameters.keys() - normalized.keys():
        msg = f"Unexpected desktop parameters for {action}."
        raise DesktopProtocolError(msg)
    return normalized


def normalize_gui_control_action(
    action: str,
    parameters: Mapping[str, object],
    *,
    allow_element_ref: bool = True,
    allowed_extra_keys: frozenset[str] = frozenset(),
    batch_step_index: int | None = None,
) -> dict[str, object]:
    """Validate and normalize one desktop GUI control action for standalone, batch, or helper execution."""
    spec = _GUI_ACTION_SPECS.get(action)
    if spec is None:
        msg = f"Unsupported desktop GUI action: {action}."
        raise DesktopProtocolError(msg)
    kind, allowed_base = spec
    allowed = (allowed_base if allow_element_ref else allowed_base - {"element_ref"}) | allowed_extra_keys
    if "confirm" in parameters:
        if (
            batch_step_index is not None
            or action not in {"click", "double_click", "drag"}
            or parameters["confirm"] is not True
        ):
            msg = "Desktop confirm must be true on a standalone click, double_click or drag."
            raise DesktopProtocolError(msg)
        allowed |= {"confirm"}
    unexpected = sorted(set(parameters) - allowed)
    if unexpected:
        label = (
            f"Unexpected parameters in batch step {batch_step_index} ({action})"
            if batch_step_index is not None
            else "Unexpected desktop parameters"
        )
        msg = f"{label}: {', '.join(unexpected)}."
        raise DesktopProtocolError(msg)
    ctx = _gui_parse_context(allow_element_ref=allow_element_ref, batch_step_index=batch_step_index)
    if kind == "semantic":
        return _normalize_semantic_gui_action(action, parameters, ctx)
    if kind == "pointer":
        normalized = _normalize_pointer_gui_action(action, parameters, ctx)
        if "confirm" in parameters:
            if normalized.get("waypoints"):
                msg = "Desktop confirm does not support drag waypoints; use a straight drag."
                raise DesktopProtocolError(msg)
            normalized["confirm"] = True
        return normalized
    return _normalize_input_gui_action(action, parameters, ctx)


def validate_batch_steps(steps: object, *, settle_ms: int = 0) -> list[dict[str, object]]:
    """Validate declarative batch steps, their per-action parameters, and total timing budget."""
    if isinstance(settle_ms, bool) or not isinstance(settle_ms, int) or not 0 <= settle_ms <= MAX_SETTLE_MS:
        msg = f"Desktop settle_ms must be an integer from 0 to {MAX_SETTLE_MS}."
        raise DesktopProtocolError(msg)
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_BATCH_STEPS:
        msg = f"Desktop batch steps must be a list of 1 to {MAX_BATCH_STEPS} step objects."
        raise DesktopProtocolError(msg)
    normalized_steps = [_validate_batch_step(raw_step, index) for index, raw_step in enumerate(steps)]
    total_duration_ms = batch_duration_ms(normalized_steps, settle_ms=settle_ms)
    if total_duration_ms > _MAX_BATCH_TOTAL_WAIT_MS:
        msg = (
            f"Desktop batch total wait/drag duration plus settle_ms ({total_duration_ms}ms) "
            f"must not exceed {_MAX_BATCH_TOTAL_WAIT_MS}ms."
        )
        raise DesktopProtocolError(msg)
    return normalized_steps


def _validate_batch_step(raw_step: object, index: int) -> dict[str, object]:
    step = _object_mapping(raw_step, f"batch step {index}")
    action = step.get("action")
    if not isinstance(action, str) or action not in _BATCH_STEP_ACTION_SET:
        msg = f"Unsupported batch step {index} action: {action}."
        raise DesktopProtocolError(msg)
    ctx = _gui_parse_context(batch_step_index=index)
    if action in _BATCH_NON_GUI_ALLOWED_KEYS:
        unexpected = sorted(set(step) - _BATCH_NON_GUI_ALLOWED_KEYS[action])
        if unexpected:
            msg = f"Unexpected parameters in batch step {index} ({action}): {', '.join(unexpected)}."
            raise DesktopProtocolError(msg)
        if action == "wait":
            return {"action": "wait", "ms": _gui_int(step, "ms", ctx)}
        return _validate_batch_wait_for_step(step, ctx)
    normalized_action = normalize_gui_control_action(
        action,
        step,
        allowed_extra_keys=_BATCH_GUI_EXTRA_KEYS,
        batch_step_index=index,
    )
    normalized: dict[str, object] = {"action": action}
    if "state_id" in step:
        normalized["state_id"] = _gui_str(step, "state_id", ctx, max_length=256)
    normalized.update(normalized_action)
    return normalized


def _validate_batch_wait_for_step(step: dict[str, object], ctx: _GuiParseContext) -> dict[str, object]:
    normalized: dict[str, object] = {"action": "wait_for"}
    if "text" in step:
        normalized["text"] = _gui_str(step, "text", ctx)
    if "role" in step:
        normalized["role"] = _gui_str(step, "role", ctx)
    if "text" not in normalized and "role" not in normalized:
        msg = f"{ctx.action_prefix}wait_for requires at least one of text or role."
        raise DesktopProtocolError(msg)
    normalized["state"] = desktop_wait_state(step.get("state", "present"))
    normalized["timeout_ms"] = _gui_int(
        step,
        "timeout_ms",
        ctx,
        default=MAX_BATCH_STEP_WAIT_MS,
    )
    if "window_id" in step:
        normalized["window_id"] = _gui_int(step, "window_id", ctx, maximum=_MAX_WINDOW_ID)
    return normalized


def _normalize_click_options(parameters: Mapping[str, object], ctx: _GuiParseContext) -> dict[str, object]:
    options: dict[str, object] = {}
    if "click_count" in parameters:
        options["click_count"] = _gui_int(parameters, "click_count", ctx)
    if "modifiers" in parameters:
        raw_modifiers = parameters["modifiers"]
        if not isinstance(raw_modifiers, list) or any(not isinstance(item, str) for item in raw_modifiers):
            msg = f"{ctx.param_prefix}modifiers must be a list of cmd, shift, alt, or ctrl."
            raise DesktopProtocolError(msg)
        try:
            options["modifiers"] = list(normalize_click_modifiers(cast("list[str]", raw_modifiers)))
        except ValueError as exc:
            msg = f"Batch step {ctx.batch_step_index}: {exc}" if ctx.batch_step_index is not None else str(exc)
            raise DesktopProtocolError(msg) from exc
    return options


def _normalize_semantic_gui_action(
    action: str,
    parameters: Mapping[str, object],
    ctx: _GuiParseContext,
) -> dict[str, object]:
    normalized = _gui_element_target(parameters, ctx, required=True)
    if action == "click_element":
        normalized.update(_normalize_click_options(parameters, ctx))
    elif action == "set_value":
        normalized["value"] = _gui_str(parameters, "value", ctx, allow_empty=True)
    elif action == "scroll_element":
        normalized["direction"] = _gui_direction(parameters, ctx)
        normalized["pages"] = _gui_int(parameters, "pages", ctx, default=1)
    elif action == "perform_action":
        normalized["action_name"] = _gui_str(parameters, "action_name", ctx, max_length=256)
    elif action == "select_text":
        normalized.update(_normalize_select_text_args(parameters, ctx))
    return normalized


def _normalize_select_text_args(parameters: Mapping[str, object], ctx: _GuiParseContext) -> dict[str, object]:
    has_text = "text" in parameters
    has_range = "start" in parameters or "end" in parameters
    if has_text == has_range:
        msg = f"{ctx.action_prefix}select_text requires either text or both start and end."
        raise DesktopProtocolError(msg)
    if has_text:
        return {"text": _gui_str(parameters, "text", ctx)}
    start = _gui_int(parameters, "start", ctx)
    end = _gui_int(parameters, "end", ctx, minimum=start)
    return {"start": start, "end": end}


def _drag_waypoints(raw: object, ctx: _GuiParseContext) -> list[dict[str, int]]:
    if not isinstance(raw, list) or len(raw) > MAX_DRAG_WAYPOINTS:
        msg = f"{ctx.param_prefix}waypoints must be a list of at most {MAX_DRAG_WAYPOINTS} points."
        raise DesktopProtocolError(msg)
    points = []
    for item in raw:
        point = _object_mapping(item, "drag waypoint")
        if point.keys() != {"x", "y"}:
            msg = f"{ctx.param_prefix}waypoints must contain only x and y."
            raise DesktopProtocolError(msg)
        points.append({axis: _gui_int(point, axis, ctx) for axis in ("x", "y")})
    return points


def _normalize_pointer_gui_action(
    action: str,
    parameters: Mapping[str, object],
    ctx: _GuiParseContext,
) -> dict[str, object]:
    if action == "drag":
        return {
            **{key: _gui_int(parameters, key, ctx) for key in ("start_x", "start_y", "end_x", "end_y")},
            "duration_ms": _gui_int(parameters, "duration_ms", ctx, default=500),
            **({"waypoints": _drag_waypoints(parameters["waypoints"], ctx)} if "waypoints" in parameters else {}),
        }
    normalized: dict[str, object] = {
        "x": _gui_int(parameters, "x", ctx),
        "y": _gui_int(parameters, "y", ctx),
    }
    if action != "hover":
        button = parameters.get("button", "left")
        if not isinstance(button, str) or button not in _GUI_BUTTONS:
            msg = f"{ctx.param_prefix}button must be left, middle, or right."
            raise DesktopProtocolError(msg)
        normalized["button"] = button
    if action == "click":
        normalized.update(_normalize_click_options(parameters, ctx))
    return normalized


def _normalize_paste_action(parameters: Mapping[str, object], ctx: _GuiParseContext) -> dict[str, object]:
    target = _gui_element_target(parameters, ctx, required=False)
    text = _gui_str(parameters, "text", ctx)
    if any(unicodedata.category(ch) == "Cc" and ch not in {"\n", "\r", "\t"} for ch in text):
        msg = f"{ctx.action_prefix}paste text must not contain non-whitespace control characters."
        raise DesktopProtocolError(msg)
    fmt = parameters.get("format", "text")
    if not isinstance(fmt, str) or fmt not in PASTE_FORMATS:
        msg = f"{ctx.param_prefix}format must be text, md, or html."
        raise DesktopProtocolError(msg)
    return {**target, "text": text, "format": fmt}


def _normalize_scroll_action(parameters: Mapping[str, object], ctx: _GuiParseContext) -> dict[str, object]:
    normalized = _gui_element_target(parameters, ctx, required=False)
    if normalized and ("x" in parameters or "y" in parameters):
        msg = f"{ctx.action_prefix}scroll cannot combine element target with x or y coordinates."
        raise DesktopProtocolError(msg)
    if "pages" in parameters and "pixels" in parameters:
        msg = f"{ctx.action_prefix}scroll cannot combine pages and pixels."
        raise DesktopProtocolError(msg)
    unit = "pixels" if "pixels" in parameters else "pages"
    if normalized and "direction" not in parameters:
        if unit in parameters:
            msg = f"{ctx.action_prefix}scroll {unit} requires direction."
            raise DesktopProtocolError(msg)
        return normalized
    normalized["direction"] = _gui_direction(parameters, ctx)
    normalized[unit] = _gui_int(parameters, unit, ctx, default=1)
    if ("x" in parameters) != ("y" in parameters):
        msg = f"{ctx.action_prefix}scroll x and y must be supplied together."
        raise DesktopProtocolError(msg)
    if "x" in parameters:
        normalized["x"] = _gui_int(parameters, "x", ctx)
        normalized["y"] = _gui_int(parameters, "y", ctx)
    return normalized


def _normalize_keypress_action(parameters: Mapping[str, object], ctx: _GuiParseContext) -> dict[str, object]:
    target = _gui_element_target(parameters, ctx, required=False)
    if "symbolic_hotkey" in parameters:
        name = parameters["symbolic_hotkey"]
        if target or "keys" in parameters or not isinstance(name, str) or name not in ALLOWED_SYMBOLIC_HOTKEYS:
            msg = f"{ctx.param_prefix}symbolic_hotkey requires one allowed name without keys or an element target."
            raise DesktopProtocolError(msg)
        return {"symbolic_hotkey": name}
    raw_keys = parameters.get("keys")
    if not isinstance(raw_keys, list) or any(not isinstance(item, str) for item in raw_keys):
        msg = f"{ctx.param_prefix}keys must contain a safe app-local key chord."
        raise DesktopProtocolError(msg)
    try:
        normalized_keys = list(normalize_key_chord(cast("list[str]", raw_keys)))
    except ValueError as exc:
        msg = f"Batch step {ctx.batch_step_index}: {exc}" if ctx.batch_step_index is not None else str(exc)
        raise DesktopProtocolError(msg) from exc
    return {**target, "keys": normalized_keys}


def _normalize_input_gui_action(
    action: str,
    parameters: Mapping[str, object],
    ctx: _GuiParseContext,
) -> dict[str, object]:
    if action == "type_text":
        target = _gui_element_target(parameters, ctx, required=False)
        text = _gui_str(parameters, "text", ctx)
        if not target and any(unicodedata.category(ch) == "Cc" for ch in text):
            msg = (
                f"{ctx.param_prefix}text without element_ref or element_index must not contain line breaks, "
                "tabs, or other control characters; send Enter or Tab with keypress."
            )
            raise DesktopProtocolError(msg)
        return {**target, "text": text}
    if action == "paste":
        return _normalize_paste_action(parameters, ctx)
    if action == "scroll":
        return _normalize_scroll_action(parameters, ctx)
    return _normalize_keypress_action(parameters, ctx)


def _gui_element_target(
    parameters: Mapping[str, object],
    ctx: _GuiParseContext,
    *,
    required: bool,
) -> dict[str, object]:
    if not ctx.allow_element_ref:
        if required or "element_index" in parameters:
            return {"element_index": _gui_int(parameters, "element_index", ctx)}
        return {}
    target: dict[str, object] = {}
    if "element_ref" in parameters:
        target["element_ref"] = _gui_str(parameters, "element_ref", ctx, max_length=256)
    if "element_index" in parameters:
        target["element_index"] = _gui_int(parameters, "element_index", ctx)
    if required and not target:
        msg = f"{ctx.action_prefix}requires element_ref or element_index."
        raise DesktopProtocolError(msg)
    return target


def _gui_int(
    parameters: Mapping[str, object],
    key: str,
    ctx: _GuiParseContext,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    default: int | None = None,
) -> int:
    schema = _GUI_PARAMETER_SCHEMAS[key]
    minimum = cast("int", schema["minimum"]) if minimum is None else minimum
    maximum = cast("int | None", schema.get("maximum")) if maximum is None else maximum
    if key not in parameters:
        if default is not None:
            return default
        value: object = None
    else:
        value = parameters[key]
    if isinstance(value, bool) or not isinstance(value, int):
        suffix = f" between {minimum} and {maximum}" if maximum is not None else ""
        msg = f"{ctx.param_prefix}{key} must be an integer{suffix}."
        raise DesktopProtocolError(msg)
    if value < minimum or (maximum is not None and value > maximum):
        bounds = f"between {minimum} and {maximum}" if maximum is not None else f">= {minimum}"
        msg = f"{ctx.param_prefix}{key} must be an integer {bounds}."
        raise DesktopProtocolError(msg)
    return value


def _gui_str(
    parameters: Mapping[str, object],
    key: str,
    ctx: _GuiParseContext,
    *,
    max_length: int | None = None,
    allow_empty: bool = False,
) -> str:
    max_length = cast("int", _GUI_PARAMETER_SCHEMAS[key]["maxLength"]) if max_length is None else max_length
    value = parameters.get(key)
    if not isinstance(value, str) or (not value and not allow_empty):
        qualifier = "a string" if allow_empty else "a non-empty string"
        msg = f"{ctx.param_prefix}{key} must be {qualifier}."
        raise DesktopProtocolError(msg)
    if len(value) > max_length:
        msg = f"{ctx.param_prefix}{key} must not exceed {max_length} characters."
        raise DesktopProtocolError(msg)
    return value


def _gui_direction(parameters: Mapping[str, object], ctx: _GuiParseContext) -> str:
    value = parameters.get("direction")
    if not isinstance(value, str) or value not in DESKTOP_SCROLL_DIRECTIONS:
        msg = f"{ctx.param_prefix}direction must be up, down, left, or right."
        raise DesktopProtocolError(msg)
    return value


class DesktopProtocolError(ValueError):
    """One desktop wire payload is malformed or unsupported."""


@dataclass(frozen=True, slots=True)
class DesktopSetupDescriptor:
    """Copyable setup data requiring local identity confirmation before pairing."""

    homeserver: str
    user_id: str
    code: str
    controller_user_id: str
    controller_device_id: str
    controller_ed25519: str
    requester_id: str
    agent_name: str
    cloudflare_access: bool

    def to_content(self) -> dict[str, object]:
        """Serialize transient setup data, including the short-lived pairing code."""
        return {"v": 1, "kind": "mindroom_desktop_setup", **asdict(self)}

    @classmethod
    def from_content(cls, raw: object) -> DesktopSetupDescriptor:
        """Validate the exact descriptor shape before showing its identity locally."""
        content = _object_mapping(raw, "setup")
        fields = {
            "homeserver",
            "user_id",
            "code",
            "controller_user_id",
            "controller_device_id",
            "controller_ed25519",
            "requester_id",
            "agent_name",
            "cloudflare_access",
        }
        if (
            set(content) != fields | {"v", "kind"}
            or _required_int(content, "v", "setup") != 1
            or content.get("kind") != "mindroom_desktop_setup"
            or not isinstance(content["cloudflare_access"], bool)
        ):
            msg = "Desktop setup descriptor has unsupported fields, version, or type."
            raise DesktopProtocolError(msg)
        return cls(
            homeserver=_setup_homeserver(content),
            user_id=_bounded_str(content, "user_id", "setup", max_length=512),
            code=_bounded_str(content, "code", "setup", max_length=256),
            controller_user_id=_bounded_str(content, "controller_user_id", "setup", max_length=512),
            controller_device_id=_bounded_str(content, "controller_device_id", "setup", max_length=256),
            controller_ed25519=_bounded_str(content, "controller_ed25519", "setup", max_length=256),
            requester_id=_bounded_str(content, "requester_id", "setup", max_length=512),
            agent_name=_bounded_str(content, "agent_name", "setup", max_length=256),
            cloudflare_access=content["cloudflare_access"],
        )


def desktop_metadata_text(raw: object, field_name: str) -> str | None:
    """Validate optional human-readable pairing metadata, without echoing untrusted values."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.isprintable() or not raw.strip() or len(raw) > 255:
        msg = f"Desktop {field_name} must be non-blank, printable text up to 255 characters."
        raise DesktopProtocolError(msg)
    text = raw.strip()
    if field_name == "label" and text.casefold().startswith("pair:"):
        msg = "Desktop label cannot start with 'pair:'."
        raise DesktopProtocolError(msg)
    return text


def _desktop_pairing_ref(raw: object) -> str:
    """Validate the opaque, case-sensitive part of a canonical computer selector."""
    if not isinstance(raw, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", raw) is None:
        msg = "Desktop pairing_ref must be a short URL-safe identifier."
        raise DesktopProtocolError(msg)
    return raw


@dataclass(frozen=True, slots=True)
class DesktopPairingMetadata:
    """Optional display metadata common to pairing claims and confirms."""

    label: str | None = None
    hostname: str | None = None
    platform: str | None = None

    def to_content(self) -> dict[str, object]:
        """Serialize only supplied metadata, keeping older payloads unchanged."""
        return {name: value for name, value in asdict(self).items() if value is not None}

    @classmethod
    def from_content(cls, content: Mapping[str, object]) -> DesktopPairingMetadata:
        """Parse and sanitize optional metadata fields."""
        return cls(
            label=desktop_metadata_text(content.get("label"), "label"),
            hostname=desktop_metadata_text(content.get("hostname"), "hostname"),
            platform=desktop_metadata_text(content.get("platform"), "platform"),
        )


@dataclass(frozen=True, slots=True)
class DesktopPairingClaim:
    """One short-lived pairing token presented by an authenticated local device."""

    token: str
    metadata: DesktopPairingMetadata = DesktopPairingMetadata()

    def to_content(self) -> dict[str, object]:
        """Serialize one pairing claim without duplicating device identity fields."""
        return {"v": _DESKTOP_PROTOCOL_VERSION, "token": self.token, **self.metadata.to_content()}

    @classmethod
    def from_content(cls, raw: object) -> DesktopPairingClaim:
        """Parse one strict pairing claim."""
        content = _object_mapping(raw, "pairing claim")
        _require_protocol_version(content)
        return cls(
            token=_bounded_str(content, "token", "pairing claim", max_length=256),
            metadata=DesktopPairingMetadata.from_content(content),
        )


@dataclass(frozen=True, slots=True)
class DesktopPairingAccepted:
    """Authenticated controller acknowledgement for one claimed pairing token."""

    verification: str

    def to_content(self) -> dict[str, object]:
        """Serialize one acknowledgement without returning the bearer token."""
        return {"v": _DESKTOP_PROTOCOL_VERSION, "verification": self.verification}

    @classmethod
    def from_content(cls, raw: object) -> DesktopPairingAccepted:
        """Parse one strict pairing acknowledgement."""
        content = _object_mapping(raw, "pairing acknowledgement")
        _require_protocol_version(content)
        return cls(
            verification=_bounded_str(
                content,
                "verification",
                "pairing acknowledgement",
                max_length=64,
            ),
        )


def desktop_pairing_verification(token: str, device_ed25519: str) -> str:
    """Derive a terminal-visible confirmation bound to one claimed device key."""
    digest = hashlib.sha256(f"{token}\0{device_ed25519}".encode()).hexdigest()
    return digest[:_PAIRING_VERIFICATION_HEX_CHARS].upper()


@dataclass(frozen=True, slots=True)
class DesktopSetupRequest:
    """One authenticated Chat device request to initiate Olm Desktop pairing."""

    nonce: str
    agent_name: str

    def to_content(self) -> dict[str, object]:
        """Serialize one setup request for Olm delivery."""
        return {"v": _PAIRING_V1_VERSION, "nonce": self.nonce, "agent_name": self.agent_name}

    @classmethod
    def from_content(cls, raw: object) -> Self:
        """Parse one strict setup request."""
        nonce, agent_name = _pairing_agent_request_fields(raw, "setup request")
        return cls(nonce=nonce, agent_name=agent_name)


@dataclass(frozen=True, slots=True)
class DesktopSetupOffer:
    """Controller Olm reply carrying either a short-lived setup code or an ineligibility error."""

    nonce: str
    agent_name: str
    eligible: bool
    homeserver: str | None = None
    user_id: str | None = None
    code: str | None = None
    cloudflare_access: bool = False
    error: str | None = None
    multi_computer: bool = False

    def to_content(self) -> dict[str, object]:
        """Serialize one setup offer for Olm delivery."""
        content: dict[str, object] = {
            "v": _PAIRING_V1_VERSION,
            "nonce": self.nonce,
            "agent_name": self.agent_name,
            "eligible": self.eligible,
            "cloudflare_access": self.cloudflare_access,
        }
        if self.multi_computer:
            content["multi_computer"] = True
        if self.homeserver is not None:
            content["homeserver"] = self.homeserver
        if self.user_id is not None:
            content["user_id"] = self.user_id
        if self.code is not None:
            content["code"] = self.code
        if self.error is not None:
            content["error"] = self.error
        return content

    @classmethod
    def from_content(cls, raw: object) -> DesktopSetupOffer:
        """Parse one strict setup offer enforcing eligibility invariants."""
        content = _object_mapping(raw, "setup offer")
        _require_pairing_version(content, "setup offer")
        nonce = _pairing_nonce(content, "setup offer")
        agent_name = _bounded_identifier(content, "agent_name", "setup offer")
        eligible = _required_bool(content, "eligible", "setup offer")
        cloudflare_access_raw = content.get("cloudflare_access", False)
        if not isinstance(cloudflare_access_raw, bool):
            msg = "setup offer.cloudflare_access must be a boolean."
            raise DesktopProtocolError(msg)
        error = _optional_error(content, "setup offer")
        if eligible:
            if error is not None:
                msg = "Eligible desktop setup offers must not include an error."
                raise DesktopProtocolError(msg)
            homeserver: str | None = _setup_homeserver(content)
            user_id: str | None = _bounded_str(content, "user_id", "setup offer", max_length=512)
            code: str | None = _bounded_str(content, "code", "setup offer", max_length=256)
        else:
            if error is None:
                msg = "Ineligible desktop setup offers must include an error."
                raise DesktopProtocolError(msg)
            if content.get("code") is not None:
                msg = "Ineligible desktop setup offers must not include a pairing code."
                raise DesktopProtocolError(msg)
            homeserver = _setup_homeserver(content) if content.get("homeserver") is not None else None
            user_id = (
                _bounded_str(content, "user_id", "setup offer", max_length=512)
                if content.get("user_id") is not None
                else None
            )
            code = None
        return cls(
            nonce=nonce,
            agent_name=agent_name,
            eligible=eligible,
            homeserver=homeserver,
            user_id=user_id,
            code=code,
            cloudflare_access=cloudflare_access_raw,
            error=error,
            multi_computer=_required_bool({"multi_computer": False, **content}, "multi_computer", "setup offer"),
        )


@dataclass(frozen=True, slots=True)
class DesktopPairingConfirm:
    """Initiating Chat device confirmation binding one claimed helper device to the pairing token."""

    nonce: str
    token: str
    verification: str
    device_id: str
    device_ed25519: str
    metadata: DesktopPairingMetadata = DesktopPairingMetadata()
    multi_computer: bool = False

    def to_content(self) -> dict[str, object]:
        """Serialize one pairing confirmation request for Olm delivery."""
        content: dict[str, object] = {
            "v": _PAIRING_V1_VERSION,
            "nonce": self.nonce,
            "token": self.token,
            "verification": self.verification,
            "device_id": self.device_id,
            "device_ed25519": self.device_ed25519,
            **self.metadata.to_content(),
        }
        if self.multi_computer:
            content["multi_computer"] = True
        return content

    @classmethod
    def from_content(cls, raw: object) -> DesktopPairingConfirm:
        """Parse one strict pairing confirmation request."""
        content = _object_mapping(raw, "pairing confirm")
        _require_pairing_version(content, "pairing confirm")
        return cls(
            nonce=_pairing_nonce(content, "pairing confirm"),
            token=_bounded_str(content, "token", "pairing confirm", max_length=256),
            verification=_bounded_str(content, "verification", "pairing confirm", max_length=64),
            device_id=_bounded_str(content, "device_id", "pairing confirm", max_length=256),
            device_ed25519=_bounded_str(content, "device_ed25519", "pairing confirm", max_length=256),
            metadata=DesktopPairingMetadata.from_content(content),
            multi_computer=_required_bool({"multi_computer": False, **content}, "multi_computer", "pairing confirm"),
        )


@dataclass(frozen=True, slots=True)
class DesktopPairingConfirmed:
    """Controller Olm reply reporting whether pairing confirmation succeeded."""

    nonce: str
    agent_name: str
    ok: bool
    error: str | None = None

    def to_content(self) -> dict[str, object]:
        """Serialize one pairing confirmation reply."""
        return _pairing_status_content(self.nonce, self.agent_name, ok=self.ok, error=self.error)

    @classmethod
    def from_content(cls, raw: object) -> DesktopPairingConfirmed:
        """Parse one strict pairing confirmation reply."""
        nonce, agent_name, ok, error = _pairing_status_fields(raw, "pairing confirmation")
        return cls(nonce=nonce, agent_name=agent_name, ok=ok, error=error)


@dataclass(frozen=True, slots=True)
class DesktopDisconnectRequest:
    """One authenticated Chat device request to disconnect an agent's Desktop pairing."""

    nonce: str
    agent_name: str

    def to_content(self) -> dict[str, object]:
        """Serialize one disconnect request for Olm delivery."""
        return {"v": _PAIRING_V1_VERSION, "nonce": self.nonce, "agent_name": self.agent_name}

    @classmethod
    def from_content(cls, raw: object) -> DesktopDisconnectRequest:
        """Parse one strict disconnect request."""
        nonce, agent_name = _pairing_agent_request_fields(raw, "disconnect request")
        return cls(nonce=nonce, agent_name=agent_name)


@dataclass(frozen=True, slots=True)
class DesktopDisconnectConfirmed:
    """Controller Olm reply reporting whether disconnect succeeded."""

    nonce: str
    agent_name: str
    ok: bool
    error: str | None = None

    def to_content(self) -> dict[str, object]:
        """Serialize one disconnect confirmation reply."""
        return _pairing_status_content(self.nonce, self.agent_name, ok=self.ok, error=self.error)

    @classmethod
    def from_content(cls, raw: object) -> DesktopDisconnectConfirmed:
        """Parse one strict disconnect confirmation reply."""
        nonce, agent_name, ok, error = _pairing_status_fields(raw, "disconnect confirmation")
        return cls(nonce=nonce, agent_name=agent_name, ok=ok, error=error)


@dataclass(frozen=True, slots=True)
class DesktopComputersRequest(DesktopSetupRequest):
    """Requester-scoped computer list request (same envelope as setup, distinct event type)."""


@dataclass(frozen=True, slots=True)
class DesktopTargetedDeviceRequest:
    """Exact target for disconnect.v2 or device_update.v1; a null label clears on update."""

    nonce: str
    agent_name: str
    device_id: str
    pairing_ref: str
    label: str | None = None

    def to_content(self, *, update_label: bool = False) -> dict[str, object]:
        """Serialize the dedicated version for the requested operation."""
        content: dict[str, object] = {
            "v": 1 if update_label else 2,
            "nonce": self.nonce,
            "agent_name": self.agent_name,
            "device_id": self.device_id,
            "pairing_ref": self.pairing_ref,
        }
        if update_label:
            content["label"] = self.label
        return content

    @classmethod
    def from_content(cls, raw: object, *, update_label: bool = False) -> DesktopTargetedDeviceRequest:
        """Require both exact target fields, and an explicit label (possibly null) on update."""
        kind = "device update request" if update_label else "targeted disconnect request"
        content = _object_mapping(raw, kind)
        nonce, agent_name = _pairing_agent_request_fields(content, kind, version=1 if update_label else 2)
        device_id = _bounded_str(content, "device_id", kind, max_length=256)
        if not device_id.isprintable() or (update_label and "label" not in content):
            msg = f"Invalid device ID or missing label in {kind}."
            raise DesktopProtocolError(msg)
        label = desktop_metadata_text(content.get("label"), "label") if update_label else None
        return cls(nonce, agent_name, device_id, _desktop_pairing_ref(content.get("pairing_ref")), label)


@dataclass(frozen=True, slots=True)
class DesktopComputerSummary:
    """Public roster row: intentionally cannot carry keys or credentials."""

    pairing_ref: str
    device_user_id: str
    device_id: str
    paired_at_ms: int
    updated_at_ms: int
    label: str | None = None
    hostname: str | None = None
    platform: str | None = None

    @property
    def selector(self) -> str:
        """Return the canonical, exact selector for this pairing generation."""
        return f"pair:{self.pairing_ref}"

    def to_content(self) -> dict[str, object]:
        """Serialize public fields only."""
        return asdict(self)

    @classmethod
    def from_content(cls, raw: object) -> DesktopComputerSummary:
        """Parse the public fields shared by roster rows and computer list replies."""
        kind = "Desktop computer"
        content = _object_mapping(raw, kind)
        paired = _required_int(content, "paired_at_ms", kind)
        updated = _required_int(content, "updated_at_ms", kind)
        if not 0 <= paired <= updated:
            msg = "Desktop computer timestamps must be non-negative and ordered."
            raise DesktopProtocolError(msg)
        return cls(
            _desktop_pairing_ref(content.get("pairing_ref")),
            _required_str(content, "device_user_id", kind),
            _required_str(content, "device_id", kind),
            paired,
            updated,
            **asdict(DesktopPairingMetadata.from_content(content)),
        )


@dataclass(frozen=True, slots=True)
class DesktopRosterResult:
    """Computer list, targeted disconnect, or label update reply."""

    nonce: str
    agent_name: str
    ok: bool
    error: str | None = None
    code: str | None = None
    computers: tuple[DesktopComputerSummary, ...] | None = None

    def to_content(self, *, version: int = 1) -> dict[str, object]:
        """Serialize the reply without exposing private credential fields."""
        content = _pairing_status_content(self.nonce, self.agent_name, ok=self.ok, error=self.error)
        content["v"] = version
        if self.code is not None:
            content["code"] = self.code
        if self.computers is not None:
            content["computers"] = [computer.to_content() for computer in self.computers]
            content["multi_computer"] = True
        return content

    @classmethod
    def from_content(cls, raw: object, *, version: int = 1, listing: bool = False) -> DesktopRosterResult:
        """Parse a reply at the version and shape expected by its event type."""
        kind = "Desktop roster result"
        content = _object_mapping(raw, kind)
        nonce, agent, ok, error = _pairing_status_fields(content, kind, version=version)
        code = _bounded_identifier(content, "code", kind) if "code" in content else None
        computers = None
        if listing and ok:
            rows = content.get("computers")
            if not isinstance(rows, list) or content.get("multi_computer") is not True:
                msg = "Desktop computers result must include a computer list and multi_computer capability."
                raise DesktopProtocolError(msg)
            computers = tuple(DesktopComputerSummary.from_content(row) for row in rows)
        return cls(nonce, agent, ok, error, code, computers)


@dataclass(frozen=True, slots=True)
class EncryptedDesktopMedia:
    """One encrypted Matrix media object carried inside an Olm response."""

    url: str
    key: str
    iv: str
    sha256: str
    mime_type: str
    size: int

    def to_content(self) -> dict[str, object]:
        """Serialize using the Matrix encrypted-file shape."""
        return encrypted_file_content_from_values(
            url=self.url,
            key=self.key,
            iv=self.iv,
            sha256=self.sha256,
            mime_type=self.mime_type,
            size=self.size,
        )

    @classmethod
    def from_content(cls, raw: object, *, kind: DesktopMediaKind = "screenshot") -> EncryptedDesktopMedia:
        """Parse one strict encrypted-file payload of the media kind expected in its response field."""
        content = _object_mapping(raw, kind)
        key = _object_mapping(content.get("key"), f"{kind}.key")
        hashes = _object_mapping(content.get("hashes"), f"{kind}.hashes")
        if (
            key.get("alg") != ENCRYPTED_FILE_KEY_ALGORITHM
            or key.get("kty") != ENCRYPTED_FILE_KEY_TYPE
            or key.get("ext") is not True
        ):
            msg = f"{kind}.key must describe an extractable {ENCRYPTED_FILE_KEY_ALGORITHM} octet key."
            raise DesktopProtocolError(msg)
        url = _required_str(content, "url", kind)
        if not url.startswith("mxc://"):
            msg = f"{kind}.url must be an mxc:// URI."
            raise DesktopProtocolError(msg)
        version = _required_str(content, "v", kind)
        if version != ENCRYPTED_FILE_VERSION:
            msg = f"{kind}.v must be {ENCRYPTED_FILE_VERSION}."
            raise DesktopProtocolError(msg)
        size = _required_int(content, "size", kind)
        if size <= 0 or size > MEDIA_MAX_BYTES[kind]:
            msg = f"{kind}.size must be between 1 and {MEDIA_MAX_BYTES[kind]}."
            raise DesktopProtocolError(msg)
        mime_type = _required_str(content, "mimetype", kind)
        if mime_type not in _MEDIA_MIME_TYPES[kind]:
            msg = f"{kind}.mimetype must be {' or '.join(sorted(_MEDIA_MIME_TYPES[kind]))}."
            raise DesktopProtocolError(msg)
        return cls(
            url=url,
            key=_required_str(key, "k", f"{kind}.key"),
            iv=_required_str(content, "iv", kind),
            sha256=_required_str(hashes, "sha256", f"{kind}.hashes"),
            mime_type=mime_type,
            size=size,
        )


@dataclass(frozen=True, slots=True)
class DesktopCommand:
    """One short-lived desktop action request."""

    request_id: str
    session_id: str
    sequence: int
    issued_at_ms: int
    expires_at_ms: int
    action: DesktopAction
    requester_id: str
    agent_name: str
    parameters: dict[str, object] = field(default_factory=dict)

    def to_content(self) -> dict[str, object]:
        """Serialize this command for Olm delivery."""
        return {
            "v": _DESKTOP_PROTOCOL_VERSION,
            "request_id": self.request_id,
            "session_id": self.session_id,
            "sequence": self.sequence,
            "issued_at_ms": self.issued_at_ms,
            "expires_at_ms": self.expires_at_ms,
            "action": self.action,
            "requester_id": self.requester_id,
            "agent_name": self.agent_name,
            "parameters": dict(self.parameters),
        }

    @classmethod
    def from_content(cls, raw: object) -> DesktopCommand:
        """Parse one strict command payload."""
        content = _object_mapping(raw, "command")
        _require_protocol_version(content)
        action = _required_str(content, "action", "command")
        if action not in _DESKTOP_ACTIONS:
            msg = f"Unsupported desktop action: {action}."
            raise DesktopProtocolError(msg)
        issued_at_ms = _required_int(content, "issued_at_ms", "command")
        expires_at_ms = _required_int(content, "expires_at_ms", "command")
        sequence = _required_int(content, "sequence", "command")
        if sequence < 0:
            msg = "command.sequence must be non-negative."
            raise DesktopProtocolError(msg)
        if expires_at_ms <= issued_at_ms or expires_at_ms - issued_at_ms > MAX_COMMAND_TTL_MS:
            msg = f"Desktop command TTL must be between 1 and {MAX_COMMAND_TTL_MS} milliseconds."
            raise DesktopProtocolError(msg)
        parameters = _object_mapping(content.get("parameters", {}), "command.parameters")
        try:
            encoded_parameters = json.dumps(
                parameters,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode()
        except (TypeError, ValueError) as exc:
            msg = "command.parameters must contain finite JSON values."
            raise DesktopProtocolError(msg) from exc
        if len(encoded_parameters) > _MAX_COMMAND_PARAMETERS_BYTES:
            msg = f"command.parameters must not exceed {_MAX_COMMAND_PARAMETERS_BYTES} encoded bytes."
            raise DesktopProtocolError(msg)
        return cls(
            request_id=_bounded_identifier(content, "request_id", "command"),
            session_id=_bounded_identifier(content, "session_id", "command"),
            sequence=sequence,
            issued_at_ms=issued_at_ms,
            expires_at_ms=expires_at_ms,
            action=cast("DesktopAction", action),
            requester_id=_bounded_str(content, "requester_id", "command", max_length=255),
            agent_name=_bounded_str(content, "agent_name", "command", max_length=128),
            parameters=parameters,
        )


@dataclass(frozen=True, slots=True)
class DesktopResponse:
    """One correlated desktop command result."""

    request_id: str
    session_id: str
    ok: bool
    result: dict[str, object] = field(default_factory=dict)
    error: str | None = None
    screenshot: EncryptedDesktopMedia | None = None

    def to_content(self) -> dict[str, object]:
        """Serialize this response for Olm delivery."""
        content: dict[str, object] = {
            "v": _DESKTOP_PROTOCOL_VERSION,
            "request_id": self.request_id,
            "session_id": self.session_id,
            "ok": self.ok,
            "result": dict(self.result),
        }
        if self.error is not None:
            content["error"] = self.error
        if self.screenshot is not None:
            content["screenshot"] = self.screenshot.to_content()
        return content

    def content_bytes(self) -> int:
        """Return this response's size inside the Olm plaintext, serialized as nio's ``Api.to_json`` does."""
        return len(json.dumps(self.to_content(), separators=(",", ":")).encode())

    @classmethod
    def from_content(cls, raw: object) -> DesktopResponse:
        """Parse one strict response payload."""
        content = _object_mapping(raw, "response")
        _require_protocol_version(content)
        ok = content.get("ok")
        if not isinstance(ok, bool):
            msg = "response.ok must be a boolean."
            raise DesktopProtocolError(msg)
        error = content.get("error")
        if error is not None and (not isinstance(error, str) or not error.strip()):
            msg = "response.error must be a non-empty string when present."
            raise DesktopProtocolError(msg)
        screenshot_raw = content.get("screenshot")
        if ok and error is not None:
            msg = "Successful desktop responses must not include an error."
            raise DesktopProtocolError(msg)
        if not ok and error is None:
            msg = "Failed desktop responses must include an error."
            raise DesktopProtocolError(msg)
        if not ok and screenshot_raw is not None:
            msg = "Failed desktop responses must not include a screenshot."
            raise DesktopProtocolError(msg)
        return cls(
            request_id=_bounded_identifier(content, "request_id", "response"),
            session_id=_bounded_identifier(content, "session_id", "response"),
            ok=ok,
            result=_object_mapping(content.get("result", {}), "response.result"),
            error=error,
            screenshot=(EncryptedDesktopMedia.from_content(screenshot_raw) if screenshot_raw is not None else None),
        )


def event_content(source: object) -> dict[str, object]:
    """Extract the custom-event content mapping from a decrypted nio source."""
    event = _object_mapping(source, "event")
    return _object_mapping(event.get("content"), "event.content")


def _object_mapping(raw: object, label: str) -> dict[str, object]:
    if not isinstance(raw, dict) or any(not isinstance(key, str) for key in raw):
        msg = f"{label} must be an object with string keys."
        raise DesktopProtocolError(msg)
    return cast("dict[str, object]", raw).copy()


def _required_str(content: dict[str, object], key: str, label: str) -> str:
    value = content.get(key)
    if not isinstance(value, str) or not value.strip():
        msg = f"{label}.{key} must be a non-empty string."
        raise DesktopProtocolError(msg)
    return value


def _required_int(content: dict[str, object], key: str, label: str) -> int:
    value = content.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{label}.{key} must be an integer."
        raise DesktopProtocolError(msg)
    return value


def _bounded_identifier(content: dict[str, object], key: str, label: str) -> str:
    return _bounded_str(content, key, label, max_length=128)


def _bounded_str(content: dict[str, object], key: str, label: str, *, max_length: int) -> str:
    value = _required_str(content, key, label)
    if len(value) > max_length:
        msg = f"{label}.{key} must not exceed {max_length} characters."
        raise DesktopProtocolError(msg)
    return value


def _setup_homeserver(content: dict[str, object]) -> str:
    # The app shows this URL as the sign-in server, so nothing may disguise its real host.
    # Plain http would send the sign-in over the network unencrypted, so it is only for a homeserver on this computer.
    value = _bounded_str(content, "homeserver", "setup", max_length=2048)
    parts = urlsplit(value)
    local_http = parts.scheme == "http" and parts.hostname in {"localhost", "127.0.0.1", "::1"}
    if not value.isascii() or not (parts.scheme == "https" or local_http) or not parts.hostname or "@" in parts.netloc:
        msg = "Desktop setup homeserver must be a plain https URL, or http on localhost."
        raise DesktopProtocolError(msg)
    return value


def _require_protocol_version(content: dict[str, object]) -> None:
    version = _required_int(content, "v", "payload")
    if version != _DESKTOP_PROTOCOL_VERSION:
        msg = f"Unsupported desktop protocol version: {version}."
        raise DesktopProtocolError(msg)


def _require_pairing_version(content: dict[str, object], label: str, *, version: int = _PAIRING_V1_VERSION) -> None:
    received = _required_int(content, "v", label)
    if received != version:
        msg = f"Unsupported {label} version: {received}."
        raise DesktopProtocolError(msg)


def _required_bool(content: dict[str, object], key: str, label: str) -> bool:
    value = content.get(key)
    if not isinstance(value, bool):
        msg = f"{label}.{key} must be a boolean."
        raise DesktopProtocolError(msg)
    return value


def _pairing_nonce(content: dict[str, object], label: str) -> str:
    value = _bounded_str(content, "nonce", label, max_length=128)
    if len(value) < _MIN_PAIRING_NONCE_CHARS or any(ch.isspace() for ch in value):
        msg = f"{label}.nonce must be between {_MIN_PAIRING_NONCE_CHARS} and 128 non-blank characters."
        raise DesktopProtocolError(msg)
    return value


def _optional_error(content: dict[str, object], label: str) -> str | None:
    error = content.get("error")
    if error is None:
        return None
    if not isinstance(error, str) or not error.strip() or len(error) > 1024:
        msg = f"{label}.error must be a non-empty string up to 1024 characters when present."
        raise DesktopProtocolError(msg)
    return error


def _pairing_agent_request_fields(raw: object, label: str, *, version: int = 1) -> tuple[str, str]:
    content = _object_mapping(raw, label)
    _require_pairing_version(content, label, version=version)
    return _pairing_nonce(content, label), _bounded_identifier(content, "agent_name", label)


def _pairing_status_content(nonce: str, agent_name: str, *, ok: bool, error: str | None) -> dict[str, object]:
    content: dict[str, object] = {
        "v": _PAIRING_V1_VERSION,
        "nonce": nonce,
        "agent_name": agent_name,
        "ok": ok,
    }
    if error is not None:
        content["error"] = error
    return content


def _pairing_status_fields(raw: object, label: str, *, version: int = 1) -> tuple[str, str, bool, str | None]:
    content = _object_mapping(raw, label)
    _require_pairing_version(content, label, version=version)
    nonce = _pairing_nonce(content, label)
    agent_name = _bounded_identifier(content, "agent_name", label)
    ok = _required_bool(content, "ok", label)
    error = _optional_error(content, label)
    if ok and error is not None:
        msg = f"Successful {label} must not include an error."
        raise DesktopProtocolError(msg)
    if not ok and error is None:
        msg = f"Failed {label} must include an error."
        raise DesktopProtocolError(msg)
    return nonce, agent_name, ok, error


__all__ = [
    "DEFAULT_WAIT_FOR_TIMEOUT_MS",
    "DESKTOP_APP_ACTIONS",
    "DESKTOP_APP_CONTROL_ACTIONS",
    "DESKTOP_APP_STATE_FILTER_PARAMETERS",
    "DESKTOP_BROWSER_ACTIONS",
    "DESKTOP_COMMAND_EVENT_TYPE",
    "DESKTOP_COMPUTERS_REQUEST_EVENT_TYPE",
    "DESKTOP_COMPUTERS_RESULT_EVENT_TYPE",
    "DESKTOP_CONTROL_ACTIONS",
    "DESKTOP_DEVICE_UPDATE_CONFIRMED_EVENT_TYPE",
    "DESKTOP_DEVICE_UPDATE_REQUEST_EVENT_TYPE",
    "DESKTOP_DISCONNECT_CONFIRMED_EVENT_TYPE",
    "DESKTOP_DISCONNECT_CONFIRMED_V2_EVENT_TYPE",
    "DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE",
    "DESKTOP_DISCONNECT_REQUEST_V2_EVENT_TYPE",
    "DESKTOP_FILE_ACTIONS",
    "DESKTOP_GUI_CONTROL_ACTIONS",
    "DESKTOP_LIVE_SESSION_EVENT_TYPE",
    "DESKTOP_NATIVE_CONTROL_ACTIONS",
    "DESKTOP_OVERLAY_ACTIONS",
    "DESKTOP_PAIRING_ACCEPTED_EVENT_TYPE",
    "DESKTOP_PAIRING_CLAIM_EVENT_TYPE",
    "DESKTOP_PAIRING_CONFIRMED_EVENT_TYPE",
    "DESKTOP_PAIRING_CONFIRM_EVENT_TYPE",
    "DESKTOP_RESPONSE_EVENT_TYPE",
    "DESKTOP_SEMANTIC_CONTROL_ACTIONS",
    "DESKTOP_SETUP_OFFER_EVENT_TYPE",
    "DESKTOP_SETUP_REQUEST_EVENT_TYPE",
    "DESKTOP_SHELL_ACTIONS",
    "DESKTOP_SHELL_PROTOCOL_VERSION",
    "MAX_BATCH_STEPS",
    "MAX_BATCH_STEP_WAIT_MS",
    "MAX_COMMAND_TTL_MS",
    "MAX_INLINE_RESPONSE_BYTES",
    "MAX_SETTLE_MS",
    "MAX_SHELL_OUTPUT_BYTES",
    "MAX_WAIT_FOR_TIMEOUT_MS",
    "MEDIA_MAX_BYTES",
    "SHELL_OUTPUT_MIME_TYPE",
    "DesktopAction",
    "DesktopAppStateOptions",
    "DesktopCommand",
    "DesktopComputerSummary",
    "DesktopComputersRequest",
    "DesktopDisconnectConfirmed",
    "DesktopDisconnectRequest",
    "DesktopMediaKind",
    "DesktopObservationMode",
    "DesktopPairingAccepted",
    "DesktopPairingClaim",
    "DesktopPairingConfirm",
    "DesktopPairingConfirmed",
    "DesktopPairingMetadata",
    "DesktopProtocolError",
    "DesktopResponse",
    "DesktopRosterResult",
    "DesktopSetupDescriptor",
    "DesktopSetupOffer",
    "DesktopSetupRequest",
    "DesktopTargetedDeviceRequest",
    "DesktopWaitState",
    "EncryptedDesktopMedia",
    "batch_duration_ms",
    "desktop_app_state_options",
    "desktop_display_id",
    "desktop_full_state",
    "desktop_metadata_text",
    "desktop_observation_mode",
    "desktop_pairing_verification",
    "desktop_settle_ms",
    "desktop_wait_for_timeout_ms",
    "desktop_wait_state",
    "desktop_window_id",
    "event_content",
    "gui_control_parameter_properties",
    "normalize_gui_control_action",
    "normalize_overlay_action",
    "validate_batch_steps",
]
