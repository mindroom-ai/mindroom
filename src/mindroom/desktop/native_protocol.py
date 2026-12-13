"""Bounded local NDJSON protocol used by the native macOS host."""

# Protocol errors intentionally carry stable inline user-facing wire messages.
# ruff: noqa: EM101

from __future__ import annotations

import json
import socket
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast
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
        "dashboard_configuration",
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
    request_id = payload.get("request_id")
    if not isinstance(request_id, str):
        raise NativeProtocolError("invalid_request", "Native desktop request_id must be a UUID.")
    try:
        UUID(request_id)
    except ValueError as exc:
        raise NativeProtocolError("invalid_request", "Native desktop request_id must be a UUID.") from exc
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
    elif not isinstance(parameters, dict) or (action == "check_direct_capture" and parameters):
        message = (
            "The direct capture check takes no parameters."
            if isinstance(parameters, dict)
            else "Native desktop parameters must be a JSON object."
        )
    else:
        return NativeRequest(request_id, action, cast("dict[str, object]", parameters), version)
    raise NativeProtocolError("invalid_request", message, request_id=request_id, response_version=version)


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
