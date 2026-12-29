"""Bounded local NDJSON protocol used by the native macOS host."""

# Protocol errors intentionally carry stable inline user-facing wire messages.
# ruff: noqa: EM101

from __future__ import annotations

import json
import re
import socket
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeGuard, cast
from uuid import UUID

if TYPE_CHECKING:
    from collections.abc import Mapping

NATIVE_PROTOCOL_VERSION = 2
# LEGACY_COMPAT: Transitional app clients still send v1 requests using the same envelope.
_REQUEST_VERSIONS = frozenset({1, NATIVE_PROTOCOL_VERSION})
MAX_NATIVE_INPUT_BYTES = 65_536
_MAX_NATIVE_OUTPUT_BYTES = 262_144
_NATIVE_ACTIONS = frozenset(
    {
        "status",
        "set_excluded_windows",
        "overlay_event",
        "dashboard_configuration",
        "live_desktop_open",
        "live_desktop_packet",
        "live_desktop_close",
        "upsert_controller",
        "remove_controller",
        "set_allowed_apps",
        "set_browser_config",
        "set_local_access",
        "finish_setup",
        "login",
        "pair",
        "start",
        "stop",
        "grant_control",
        "revoke_control",
        "decide_shell",
        "grant_shell",
        "revoke_shell",
        "kill_shell_handle",
        "request_permission",
        "inspect_browser_extension",
        "check_direct_capture",
        "install_browser_extension",
        "browser_connect",
        "browser_disconnect",
    },
)
_REQUEST_KEYS = frozenset({"v", "request_id", "action", "parameters"})


def native_computer_metadata() -> dict[str, str]:
    """Return machine display metadata shared by native status and the pairing claim sender."""
    try:
        hostname = socket.gethostname()
    except OSError:
        hostname = ""
    if not hostname.isprintable() or not hostname.strip():
        hostname = "localhost"
    hostname = hostname.strip()[:255]
    return {"hostname": hostname, "computer_name": hostname.partition(".")[0] or hostname, "platform": sys.platform}


class NativeProtocolError(ValueError):
    """One local native-host message is invalid or cannot be handled."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        recovery: str | None = None,
        retryable: bool = False,
        request_id: str | None = None,
        response_version: int = NATIVE_PROTOCOL_VERSION,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.recovery = recovery
        self.retryable = retryable
        self.request_id = request_id
        self.response_version = response_version

    def to_payload(self) -> dict[str, object]:
        """Return the stable error object used on the wire."""
        return {
            "code": self.code,
            "message": str(self),
            "recovery": self.recovery,
            "retryable": self.retryable,
        }


@dataclass(frozen=True, slots=True)
class NativeRequest:
    """One validated native-host request."""

    request_id: str
    action: str
    parameters: dict[str, object]
    version: int = NATIVE_PROTOCOL_VERSION


def parse_native_request(line: bytes) -> NativeRequest:
    """Parse one bounded, strict request record without retaining input bytes."""
    if len(line) > MAX_NATIVE_INPUT_BYTES:
        raise NativeProtocolError(
            "request_too_large",
            "Native desktop requests must be at most 65,536 bytes.",
        )
    try:
        raw = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise NativeProtocolError("invalid_json", "Native desktop request is not valid UTF-8 JSON.") from exc
    if not isinstance(raw, dict):
        raise NativeProtocolError("invalid_request", "Native desktop request must be a JSON object.")
    payload = cast("dict[str, object]", raw)
    request_id = _parse_request_id(payload)
    version = payload.get("v")
    if type(version) is not int or version not in _REQUEST_VERSIONS:
        raise NativeProtocolError(
            "invalid_request",
            "Native desktop protocol version is unsupported.",
            request_id=request_id,
        )

    action = payload.get("action")
    parameters = payload.get("parameters")
    if payload.keys() - _REQUEST_KEYS:
        message = "Native desktop request has unsupported fields."
    elif not isinstance(action, str) or action not in _NATIVE_ACTIONS:
        message = "Native desktop action is unsupported."
    elif not isinstance(parameters, dict):
        message = "Native desktop parameters must be a JSON object."
    elif action in {"set_excluded_windows", "overlay_event"} and (
        version != NATIVE_PROTOCOL_VERSION or not _valid_overlay_rpc(action, parameters)
    ):
        message = "Invalid native desktop overlay request."
    else:
        return NativeRequest(request_id, action, cast("dict[str, object]", parameters), version)
    raise NativeProtocolError("invalid_request", message, request_id=request_id, response_version=version)


def _parse_request_id(payload: dict[str, object]) -> str:
    request_id = payload.get("request_id")
    if not isinstance(request_id, str):
        raise NativeProtocolError("invalid_request", "Native desktop request_id must be a UUID.")
    try:
        UUID(request_id)
    except ValueError as exc:
        raise NativeProtocolError("invalid_request", "Native desktop request_id must be a UUID.") from exc
    return request_id


def _valid_window_ids(ids: object) -> TypeGuard[list[int]]:
    return (
        isinstance(ids, list)
        and len(ids) <= 32
        and all(type(w) is int and 0 < w <= 0xFFFFFFFF for w in ids)
        and len(ids) == len(set(ids))
    )


def _valid_overlay_rpc(action: str, parameters: dict[str, object]) -> bool:
    if action == "set_excluded_windows":
        windows = parameters.get("window_ids")
        interactive = parameters.get("interactive_window_ids", windows)
        return (
            parameters.keys() <= {"window_ids", "overlay_available", "interactive_window_ids"}
            and isinstance(parameters.get("overlay_available"), bool)
            and _valid_window_ids(windows)
            and _valid_window_ids(interactive)
            and set(interactive) <= set(windows)
        )
    account = parameters.get("account_key")
    event = parameters.get("event")
    if (
        parameters.keys() != {"account_key", "event"}
        or not isinstance(account, str)
        or not re.fullmatch("[0-9a-f]{64}", account)
        or not isinstance(event, dict)
    ):
        return False
    match event:
        case {"type": "annotation_shown", "id": str(group)} if len(event) == 2:
            return re.fullmatch("[0-9a-f]{32}", group) is not None
        case {"type": "annotation_dismissed", "id": str(group), "reason": "user" | "expired" | "failed"}:
            return len(event) == 3 and re.fullmatch("[0-9a-f]{32}", group) is not None
        case {"type": "confirm_result", "requestId": str(token), "decision": "approve" | "cancel" | "timeout"}:
            return (
                len(event) == 3
                and re.fullmatch("[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}", token)
                is not None
            )
        case _:
            return False


def encode_native_message(payload: Mapping[str, object]) -> bytes:
    """Encode one bounded compact NDJSON message."""
    try:
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8") + b"\n"
    except (TypeError, ValueError) as exc:
        raise NativeProtocolError("internal_error", "Native desktop response could not be encoded.") from exc
    if len(encoded) > _MAX_NATIVE_OUTPUT_BYTES:
        raise NativeProtocolError("internal_error", "Native desktop response exceeded its output limit.")
    return encoded


__all__ = [
    "MAX_NATIVE_INPUT_BYTES",
    "NATIVE_PROTOCOL_VERSION",
    "NativeProtocolError",
    "NativeRequest",
    "encode_native_message",
    "native_computer_metadata",
    "parse_native_request",
]
