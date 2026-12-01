"""Typed wire protocol for the Matrix desktop worker."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Literal, cast
from urllib.parse import urlsplit

from mindroom.desktop.input import (
    DESKTOP_SAFE_KEYS,
    DESKTOP_SCROLL_DIRECTIONS,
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

DESKTOP_COMMAND_EVENT_TYPE = "io.mindroom.desktop.command.v2"
DESKTOP_RESPONSE_EVENT_TYPE = "io.mindroom.desktop.response.v2"
DESKTOP_PAIRING_CLAIM_EVENT_TYPE = "io.mindroom.desktop.pairing_claim.v1"
DESKTOP_PAIRING_ACCEPTED_EVENT_TYPE = "io.mindroom.desktop.pairing_accepted.v1"
DESKTOP_SETUP_REQUEST_EVENT_TYPE = "io.mindroom.desktop.setup_request.v1"
DESKTOP_SETUP_OFFER_EVENT_TYPE = "io.mindroom.desktop.setup_offer.v1"
DESKTOP_PAIRING_CONFIRM_EVENT_TYPE = "io.mindroom.desktop.pairing_confirm.v1"
DESKTOP_PAIRING_CONFIRMED_EVENT_TYPE = "io.mindroom.desktop.pairing_confirmed.v1"
DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE = "io.mindroom.desktop.disconnect_request.v1"
DESKTOP_DISCONNECT_CONFIRMED_EVENT_TYPE = "io.mindroom.desktop.disconnect_confirmed.v1"
DESKTOP_PROTOCOL_VERSION = 2
DESKTOP_SHELL_PROTOCOL_VERSION = 2
_PAIRING_V1_VERSION = 1
_MIN_PAIRING_NONCE_CHARS = 16
MAX_COMMAND_TTL_MS = 120_000
MAX_SETTLE_MS = 2_000
DEFAULT_WAIT_FOR_TIMEOUT_MS = 3_000
MAX_WAIT_FOR_TIMEOUT_MS = 10_000
MAX_WINDOW_ID = 0xFFFFFFFF
MAX_BATCH_STEPS = 10
MAX_BATCH_STEP_WAIT_MS = 2_000
MAX_BATCH_TOTAL_WAIT_MS = 3_000
BATCH_STEP_ACTIONS = (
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
    "wait",
    "wait_for",
)
_BATCH_STEP_ACTION_SET = frozenset(BATCH_STEP_ACTIONS)
_BATCH_STEP_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "click_element": frozenset({"action", "state_id", "element_ref", "element_index", "click_count", "modifiers"}),
    "set_value": frozenset({"action", "state_id", "element_ref", "element_index", "value"}),
    "scroll_element": frozenset({"action", "state_id", "element_ref", "element_index", "direction", "pages"}),
    "perform_action": frozenset({"action", "state_id", "element_ref", "element_index", "action_name"}),
    "select_text": frozenset({"action", "state_id", "element_ref", "element_index", "text", "start", "end"}),
    "click": frozenset({"action", "state_id", "x", "y", "button", "click_count", "modifiers"}),
    "double_click": frozenset({"action", "state_id", "x", "y", "button"}),
    "hover": frozenset({"action", "state_id", "x", "y"}),
    "drag": frozenset({"action", "state_id", "start_x", "start_y", "end_x", "end_y", "duration_ms"}),
    "type_text": frozenset({"action", "state_id", "text", "element_ref", "element_index"}),
    "paste": frozenset({"action", "state_id", "text", "format", "element_ref", "element_index"}),
    "scroll": frozenset({"action", "state_id", "direction", "pages", "x", "y", "element_ref", "element_index"}),
    "keypress": frozenset({"action", "state_id", "keys", "element_ref", "element_index"}),
    "wait": frozenset({"action", "ms"}),
    "wait_for": frozenset({"action", "text", "role", "state", "timeout_ms", "window_id"}),
}
_BATCH_BUTTONS = frozenset({"left", "middle", "right"})
MAX_SCREENSHOT_BYTES = 10 * 1024 * 1024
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
    "browser_observe",
    "browser_control",
    "list_folders",
    "list_directory",
    "read_file",
    "run_shell",
    "check_shell",
    "kill_shell",
]

DESKTOP_CONTROL_ACTIONS = frozenset(
    {
        "launch_app",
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
        "browser_control",
    },
)
DESKTOP_BROWSER_ACTIONS = frozenset({"browser_observe", "browser_control"})
DESKTOP_APP_CONTROL_ACTIONS = DESKTOP_CONTROL_ACTIONS - DESKTOP_BROWSER_ACTIONS
DESKTOP_FILE_ACTIONS = frozenset({"list_folders", "list_directory", "read_file"})
DESKTOP_SHELL_ACTIONS = frozenset({"run_shell", "check_shell", "kill_shell"})
DESKTOP_APP_ACTIONS = frozenset({"get_app_state", "wait_for", "screenshot", *DESKTOP_APP_CONTROL_ACTIONS})
_DESKTOP_ACTIONS = frozenset(
    {
        "status",
        "request_status",
        "list_apps",
        *DESKTOP_APP_ACTIONS,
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
    "screenshot": MAX_SCREENSHOT_BYTES,
    "output_attachment": MAX_SHELL_OUTPUT_BYTES,
}


def desktop_observation_mode(action: str, value: object = "both") -> DesktopObservationMode:
    """Validate explicit native observation choices before any local operation."""
    if not isinstance(value, str) or value not in {"none", "tree", "screenshot", "both"}:
        msg = "Desktop observation must be none, tree, screenshot, or both."
        raise DesktopProtocolError(msg)
    if value != "both" and action not in DESKTOP_APP_ACTIONS:
        msg = "Desktop observation selection requires an application action."
        raise DesktopProtocolError(msg)
    if action == "screenshot" and value in {"none", "tree"}:
        msg = "The screenshot action requires a screenshot observation."
        raise DesktopProtocolError(msg)
    if value == "none" and action not in DESKTOP_APP_CONTROL_ACTIONS:
        msg = f"The {action} action requires an observation."
        raise DesktopProtocolError(msg)
    return value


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
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_WINDOW_ID:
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
    def is_filtered(self) -> bool:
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
    if mode == "screenshot" and (options.is_filtered or options.include_bounds):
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


def validate_batch_steps(steps: object, *, settle_ms: int = 0) -> list[dict[str, object]]:
    """Validate declarative batch steps, their per-action parameters, and total timing budget."""
    if isinstance(settle_ms, bool) or not isinstance(settle_ms, int) or not 0 <= settle_ms <= MAX_SETTLE_MS:
        msg = f"Desktop settle_ms must be an integer from 0 to {MAX_SETTLE_MS}."
        raise DesktopProtocolError(msg)
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_BATCH_STEPS:
        msg = f"Desktop batch steps must be a list of 1 to {MAX_BATCH_STEPS} step objects."
        raise DesktopProtocolError(msg)
    normalized_steps: list[dict[str, object]] = []
    for index, raw_step in enumerate(steps):
        step = _object_mapping(raw_step, f"batch step {index}")
        action = step.get("action")
        if not isinstance(action, str) or action not in _BATCH_STEP_ACTION_SET:
            msg = f"Unsupported batch step {index} action: {action}."
            raise DesktopProtocolError(msg)
        unexpected = sorted(set(step) - _BATCH_STEP_ALLOWED_KEYS[action])
        if unexpected:
            msg = f"Unexpected parameters in batch step {index} ({action}): {', '.join(unexpected)}."
            raise DesktopProtocolError(msg)
        if action == "wait":
            ms = _batch_int(step, "ms", index, minimum=1, maximum=MAX_BATCH_STEP_WAIT_MS)
            normalized_steps.append({"action": "wait", "ms": ms})
            continue
        if action == "wait_for":
            normalized_steps.append(_validate_batch_wait_for_step(step, index))
            continue
        normalized_steps.append(_validate_batch_action_step(action, step, index))
    total_duration_ms = batch_duration_ms(normalized_steps, settle_ms=settle_ms)
    if total_duration_ms > MAX_BATCH_TOTAL_WAIT_MS:
        msg = (
            f"Desktop batch total wait/drag duration plus settle_ms ({total_duration_ms}ms) "
            f"must not exceed {MAX_BATCH_TOTAL_WAIT_MS}ms."
        )
        raise DesktopProtocolError(msg)
    return normalized_steps


def _validate_batch_wait_for_step(step: dict[str, object], index: int) -> dict[str, object]:
    normalized: dict[str, object] = {"action": "wait_for"}
    if "text" in step:
        normalized["text"] = _batch_str(step, "text", index, max_length=2_000)
    if "role" in step:
        normalized["role"] = _batch_str(step, "role", index, max_length=256)
    if "text" not in normalized and "role" not in normalized:
        msg = f"Batch step {index} wait_for requires at least one of text or role."
        raise DesktopProtocolError(msg)
    normalized["state"] = desktop_wait_state(step.get("state", "present"))
    normalized["timeout_ms"] = _batch_int(
        step,
        "timeout_ms",
        index,
        minimum=1,
        maximum=MAX_BATCH_STEP_WAIT_MS,
        default=MAX_BATCH_STEP_WAIT_MS,
    )
    if "window_id" in step:
        normalized["window_id"] = _batch_int(step, "window_id", index, minimum=1, maximum=MAX_WINDOW_ID)
    return normalized


def _validate_batch_click_options(step: dict[str, object], index: int) -> dict[str, object]:
    options: dict[str, object] = {}
    if "click_count" in step:
        options["click_count"] = _batch_int(step, "click_count", index, minimum=1, maximum=3)
    if "modifiers" in step:
        raw_modifiers = step["modifiers"]
        if not isinstance(raw_modifiers, list) or any(not isinstance(item, str) for item in raw_modifiers):
            msg = f"Batch step {index} modifiers must be a list of cmd, shift, alt, or ctrl."
            raise DesktopProtocolError(msg)
        try:
            options["modifiers"] = list(normalize_click_modifiers(cast("list[str]", raw_modifiers)))
        except ValueError as exc:
            msg = f"Batch step {index}: {exc}"
            raise DesktopProtocolError(msg) from exc
    return options


def _validate_batch_action_step(action: str, step: dict[str, object], index: int) -> dict[str, object]:
    base: dict[str, object] = {"action": action}
    if "state_id" in step:
        base["state_id"] = _batch_str(step, "state_id", index, max_length=256)
    if action in {"click_element", "set_value", "scroll_element", "perform_action", "select_text"}:
        return {**base, **_validate_batch_semantic_step(action, step, index)}
    if action in {"click", "double_click", "hover", "drag"}:
        return {**base, **_validate_batch_pointer_step(action, step, index)}
    return {**base, **_validate_batch_input_step(action, step, index)}


def _validate_batch_semantic_step(action: str, step: dict[str, object], index: int) -> dict[str, object]:
    normalized = _batch_element_target(step, index, required=True)
    if action == "click_element":
        normalized.update(_validate_batch_click_options(step, index))
    elif action == "set_value":
        normalized["value"] = _batch_str(step, "value", index, max_length=2_000, allow_empty=True)
    elif action == "scroll_element":
        normalized["direction"] = _batch_direction(step, index)
        normalized["pages"] = _batch_int(step, "pages", index, minimum=1, maximum=10, default=1)
    elif action == "perform_action":
        normalized["action_name"] = _batch_str(step, "action_name", index, max_length=256)
    elif action == "select_text":
        has_text = "text" in step
        has_range = "start" in step or "end" in step
        if has_text == has_range:
            msg = f"Batch step {index} select_text requires either text or both start and end."
            raise DesktopProtocolError(msg)
        if has_text:
            normalized["text"] = _batch_str(step, "text", index, max_length=2_000)
        else:
            start = _batch_int(step, "start", index, minimum=0)
            end = _batch_int(step, "end", index, minimum=start)
            normalized["start"] = start
            normalized["end"] = end
    return normalized


def _validate_batch_pointer_step(action: str, step: dict[str, object], index: int) -> dict[str, object]:
    if action == "drag":
        normalized: dict[str, object] = {
            key: _batch_int(step, key, index, minimum=0, maximum=1_000)
            for key in ("start_x", "start_y", "end_x", "end_y")
        }
        normalized["duration_ms"] = _batch_int(step, "duration_ms", index, minimum=100, maximum=2_000, default=500)
        return normalized
    normalized = {
        "x": _batch_int(step, "x", index, minimum=0, maximum=1_000),
        "y": _batch_int(step, "y", index, minimum=0, maximum=1_000),
    }
    if action != "hover":
        button = step.get("button", "left")
        if not isinstance(button, str) or button not in _BATCH_BUTTONS:
            msg = f"Batch step {index} button must be left, middle, or right."
            raise DesktopProtocolError(msg)
        normalized["button"] = button
    if action == "click":
        normalized.update(_validate_batch_click_options(step, index))
    return normalized


def _validate_batch_paste_step(step: dict[str, object], index: int) -> dict[str, object]:
    target = _batch_element_target(step, index, required=False)
    text = _batch_str(step, "text", index, max_length=2_000)
    if any(unicodedata.category(ch) == "Cc" and ch not in {"\n", "\r", "\t"} for ch in text):
        msg = f"Batch step {index} paste text must not contain non-whitespace control characters."
        raise DesktopProtocolError(msg)
    fmt = step.get("format", "text")
    if not isinstance(fmt, str) or fmt not in PASTE_FORMATS:
        msg = f"Batch step {index} format must be text, md, or html."
        raise DesktopProtocolError(msg)
    return {**target, "text": text, "format": fmt}


def _validate_batch_scroll_step(step: dict[str, object], index: int) -> dict[str, object]:
    target = _batch_element_target(step, index, required=False)
    if target:
        if "x" in step or "y" in step:
            msg = f"Batch step {index} scroll cannot combine element target with x or y coordinates."
            raise DesktopProtocolError(msg)
        normalized_target: dict[str, object] = {**target}
        if "direction" in step:
            normalized_target["direction"] = _batch_direction(step, index)
            normalized_target["pages"] = _batch_int(step, "pages", index, minimum=1, maximum=10, default=1)
        elif "pages" in step:
            msg = f"Batch step {index} scroll pages requires direction."
            raise DesktopProtocolError(msg)
        return normalized_target
    normalized: dict[str, object] = {
        "direction": _batch_direction(step, index),
        "pages": _batch_int(step, "pages", index, minimum=1, maximum=10, default=1),
    }
    if ("x" in step) != ("y" in step):
        msg = f"Batch step {index} scroll x and y must be supplied together."
        raise DesktopProtocolError(msg)
    if "x" in step:
        normalized["x"] = _batch_int(step, "x", index, minimum=0, maximum=1_000)
        normalized["y"] = _batch_int(step, "y", index, minimum=0, maximum=1_000)
    return normalized


def _validate_batch_input_step(action: str, step: dict[str, object], index: int) -> dict[str, object]:
    if action == "type_text":
        target = _batch_element_target(step, index, required=False)
        text = _batch_str(step, "text", index, max_length=2_000)
        if not target and any(unicodedata.category(character) == "Cc" for character in text):
            msg = (
                f"Batch step {index} text without element_ref or element_index must not contain line breaks, "
                "tabs, or other control characters; send Enter or Tab with keypress."
            )
            raise DesktopProtocolError(msg)
        return {**target, "text": text}
    if action == "paste":
        return _validate_batch_paste_step(step, index)
    if action == "scroll":
        return _validate_batch_scroll_step(step, index)
    target = _batch_element_target(step, index, required=False)
    raw_keys = step.get("keys")
    if not isinstance(raw_keys, list) or any(not isinstance(item, str) for item in raw_keys):
        msg = f"Batch step {index} keys must contain a safe app-local key chord."
        raise DesktopProtocolError(msg)
    try:
        normalized_keys = list(normalize_key_chord(cast("list[str]", raw_keys)))
    except ValueError as exc:
        msg = f"Batch step {index}: {exc}"
        raise DesktopProtocolError(msg) from exc
    return {**target, "keys": normalized_keys}


def _batch_element_target(step: dict[str, object], index: int, *, required: bool) -> dict[str, object]:
    target: dict[str, object] = {}
    if "element_ref" in step:
        target["element_ref"] = _batch_str(step, "element_ref", index, max_length=256)
    if "element_index" in step:
        target["element_index"] = _batch_int(step, "element_index", index, minimum=0)
    if required and not target:
        msg = f"Batch step {index} requires element_ref or element_index."
        raise DesktopProtocolError(msg)
    return target


def _batch_int(
    step: dict[str, object],
    key: str,
    index: int,
    *,
    minimum: int,
    maximum: int | None = None,
    default: int | None = None,
) -> int:
    if key not in step:
        if default is not None:
            return default
        value: object = None
    else:
        value = step[key]
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        bounds = f"between {minimum} and {maximum}" if maximum is not None else f">= {minimum}"
        msg = f"Batch step {index} {key} must be an integer {bounds}."
        raise DesktopProtocolError(msg)
    return value


def _batch_str(
    step: dict[str, object],
    key: str,
    index: int,
    *,
    max_length: int,
    allow_empty: bool = False,
) -> str:
    value = step.get(key)
    if not isinstance(value, str) or (not value and not allow_empty):
        qualifier = "a string" if allow_empty else "a non-empty string"
        msg = f"Batch step {index} {key} must be {qualifier}."
        raise DesktopProtocolError(msg)
    if len(value) > max_length:
        msg = f"Batch step {index} {key} must not exceed {max_length} characters."
        raise DesktopProtocolError(msg)
    return value


def _batch_direction(step: dict[str, object], index: int) -> str:
    value = step.get("direction")
    if not isinstance(value, str) or value not in DESKTOP_SCROLL_DIRECTIONS:
        msg = f"Batch step {index} direction must be up, down, left, or right."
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


@dataclass(frozen=True, slots=True)
class DesktopPairingClaim:
    """One short-lived pairing token presented by an authenticated local device."""

    token: str

    def to_content(self) -> dict[str, object]:
        """Serialize one pairing claim without duplicating device identity fields."""
        return {"v": DESKTOP_PROTOCOL_VERSION, "token": self.token}

    @classmethod
    def from_content(cls, raw: object) -> DesktopPairingClaim:
        """Parse one strict pairing claim."""
        content = _object_mapping(raw, "pairing claim")
        _require_protocol_version(content)
        return cls(token=_bounded_str(content, "token", "pairing claim", max_length=256))


@dataclass(frozen=True, slots=True)
class DesktopPairingAccepted:
    """Authenticated controller acknowledgement for one claimed pairing token."""

    verification: str

    def to_content(self) -> dict[str, object]:
        """Serialize one acknowledgement without returning the bearer token."""
        return {"v": DESKTOP_PROTOCOL_VERSION, "verification": self.verification}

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
    def from_content(cls, raw: object) -> DesktopSetupRequest:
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

    def to_content(self) -> dict[str, object]:
        """Serialize one setup offer for Olm delivery."""
        content: dict[str, object] = {
            "v": _PAIRING_V1_VERSION,
            "nonce": self.nonce,
            "agent_name": self.agent_name,
            "eligible": self.eligible,
            "cloudflare_access": self.cloudflare_access,
        }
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
        _require_pairing_v1_version(content, "setup offer")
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
        )


@dataclass(frozen=True, slots=True)
class DesktopPairingConfirm:
    """Initiating Chat device confirmation binding one claimed helper device to the pairing token."""

    nonce: str
    token: str
    verification: str
    device_id: str
    device_ed25519: str

    def to_content(self) -> dict[str, object]:
        """Serialize one pairing confirmation request for Olm delivery."""
        return {
            "v": _PAIRING_V1_VERSION,
            "nonce": self.nonce,
            "token": self.token,
            "verification": self.verification,
            "device_id": self.device_id,
            "device_ed25519": self.device_ed25519,
        }

    @classmethod
    def from_content(cls, raw: object) -> DesktopPairingConfirm:
        """Parse one strict pairing confirmation request."""
        content = _object_mapping(raw, "pairing confirm")
        _require_pairing_v1_version(content, "pairing confirm")
        return cls(
            nonce=_pairing_nonce(content, "pairing confirm"),
            token=_bounded_str(content, "token", "pairing confirm", max_length=256),
            verification=_bounded_str(content, "verification", "pairing confirm", max_length=64),
            device_id=_bounded_str(content, "device_id", "pairing confirm", max_length=256),
            device_ed25519=_bounded_str(content, "device_ed25519", "pairing confirm", max_length=256),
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
            "v": DESKTOP_PROTOCOL_VERSION,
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
            "v": DESKTOP_PROTOCOL_VERSION,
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
    if version != DESKTOP_PROTOCOL_VERSION:
        msg = f"Unsupported desktop protocol version: {version}."
        raise DesktopProtocolError(msg)


def _require_pairing_v1_version(content: dict[str, object], label: str) -> None:
    version = _required_int(content, "v", label)
    if version != _PAIRING_V1_VERSION:
        msg = f"Unsupported {label} version: {version}."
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


def _pairing_agent_request_fields(raw: object, label: str) -> tuple[str, str]:
    content = _object_mapping(raw, label)
    _require_pairing_v1_version(content, label)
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


def _pairing_status_fields(raw: object, label: str) -> tuple[str, str, bool, str | None]:
    content = _object_mapping(raw, label)
    _require_pairing_v1_version(content, label)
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
    "BATCH_STEP_ACTIONS",
    "DEFAULT_WAIT_FOR_TIMEOUT_MS",
    "DESKTOP_APP_ACTIONS",
    "DESKTOP_APP_CONTROL_ACTIONS",
    "DESKTOP_APP_STATE_FILTER_PARAMETERS",
    "DESKTOP_BROWSER_ACTIONS",
    "DESKTOP_COMMAND_EVENT_TYPE",
    "DESKTOP_CONTROL_ACTIONS",
    "DESKTOP_DISCONNECT_CONFIRMED_EVENT_TYPE",
    "DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE",
    "DESKTOP_FILE_ACTIONS",
    "DESKTOP_PAIRING_ACCEPTED_EVENT_TYPE",
    "DESKTOP_PAIRING_CLAIM_EVENT_TYPE",
    "DESKTOP_PAIRING_CONFIRMED_EVENT_TYPE",
    "DESKTOP_PAIRING_CONFIRM_EVENT_TYPE",
    "DESKTOP_PROTOCOL_VERSION",
    "DESKTOP_RESPONSE_EVENT_TYPE",
    "DESKTOP_SAFE_KEYS",
    "DESKTOP_SETUP_OFFER_EVENT_TYPE",
    "DESKTOP_SETUP_REQUEST_EVENT_TYPE",
    "DESKTOP_SHELL_ACTIONS",
    "DESKTOP_SHELL_PROTOCOL_VERSION",
    "MAX_BATCH_STEPS",
    "MAX_BATCH_STEP_WAIT_MS",
    "MAX_BATCH_TOTAL_WAIT_MS",
    "MAX_COMMAND_TTL_MS",
    "MAX_INLINE_RESPONSE_BYTES",
    "MAX_SCREENSHOT_BYTES",
    "MAX_SETTLE_MS",
    "MAX_SHELL_OUTPUT_BYTES",
    "MAX_WAIT_FOR_TIMEOUT_MS",
    "MAX_WINDOW_ID",
    "MEDIA_MAX_BYTES",
    "SHELL_OUTPUT_MIME_TYPE",
    "DesktopAction",
    "DesktopAppStateOptions",
    "DesktopCommand",
    "DesktopDisconnectConfirmed",
    "DesktopDisconnectRequest",
    "DesktopMediaKind",
    "DesktopObservationMode",
    "DesktopPairingAccepted",
    "DesktopPairingClaim",
    "DesktopPairingConfirm",
    "DesktopPairingConfirmed",
    "DesktopProtocolError",
    "DesktopResponse",
    "DesktopSetupDescriptor",
    "DesktopSetupOffer",
    "DesktopSetupRequest",
    "DesktopWaitState",
    "EncryptedDesktopMedia",
    "batch_duration_ms",
    "desktop_app_state_options",
    "desktop_full_state",
    "desktop_observation_mode",
    "desktop_pairing_verification",
    "desktop_settle_ms",
    "desktop_wait_for_timeout_ms",
    "desktop_wait_state",
    "desktop_window_id",
    "event_content",
    "validate_batch_steps",
]
