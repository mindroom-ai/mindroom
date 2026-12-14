"""Stdlib-only client available inside background Python script processes."""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from typing import cast

from mindroom.script_runs.launch_contract import digest_arguments
from mindroom.script_runs.transport import (
    GatewayDecodeError,
    GatewayHTTPError,
    GatewayRetryBudget,
    GatewayTransportError,
    ScriptGatewayTransport,
    warn_gateway_retry,
)

__all__ = ["MindRoomToolCallError", "MindRoomTools", "json_wire_arguments"]

_DEFAULT_HTTP_TIMEOUT_SECONDS = 15.0
_DEFAULT_POLL_INTERVAL_SECONDS = 0.5
_INVALID_RECEIPT_ERROR = "The background tool gateway returned an invalid receipt."
_CONFLICTING_RECEIPT_ERROR = "The stable call ID belongs to a different tool request."
_INVALID_ARGUMENTS_ERROR = "Background tool arguments must have an unambiguous JSON representation."


class MindRoomToolCallError(RuntimeError):
    """Stable framework or transport failure returned by the script gateway.

    `state` is the terminal receipt's state, `failed` or `indeterminate`; `rejected` when the arguments or every
    submission were refused, so the call never ran; or None when the call may have been accepted but no receipt
    settled it.
    """

    def __init__(
        self,
        message: str,
        *,
        kind: str,
        retryable: bool,
        call_id: str,
        state: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.call_id = call_id
        self.state = state

    @classmethod
    def from_receipt(cls, receipt: _Receipt) -> MindRoomToolCallError:
        """Build one typed exception from a terminal non-success receipt."""
        error = cast("dict[str, object]", receipt.error) if isinstance(receipt.error, dict) else {}
        message = error.get("message")
        kind = error.get("kind")
        retryable = error.get("retryable")
        return cls(
            str(message or f"Background tool call ended in state {receipt.state}."),
            kind=str(kind or receipt.state),
            retryable=retryable is True,
            call_id=receipt.call_id,
            state=receipt.state,
        )


@dataclass(frozen=True, slots=True)
class _Receipt:
    call_id: str
    toolkit_name: str
    state: str
    result: object | None
    error: object | None


class MindRoomTools:
    """Blocking governed-tool client for one launcher-injected script run.

    With structured_shell, completed shell commands return their output and exit code instead of just text.
    """

    def __init__(
        self,
        *,
        http_timeout_seconds: float = _DEFAULT_HTTP_TIMEOUT_SECONDS,
        poll_interval_seconds: float = _DEFAULT_POLL_INTERVAL_SECONDS,
        structured_shell: bool = False,
    ) -> None:
        if not math.isfinite(poll_interval_seconds) or poll_interval_seconds <= 0:
            msg = "poll_interval_seconds must be positive."
            raise ValueError(msg)
        self._transport = ScriptGatewayTransport(timeout_seconds=http_timeout_seconds)
        self._http_timeout_seconds = http_timeout_seconds
        self._poll_interval_seconds = poll_interval_seconds
        self._structured_shell = structured_shell
        self._next_warning_at = -math.inf

    def call(self, toolkit_name: str | None, function_name: str, /, **arguments: object) -> object:
        """Execute one logical governed call and poll only its stable call ID."""
        call_id = uuid.uuid4().hex
        wire_arguments = json_wire_arguments(arguments, call_id=call_id)
        structured_shell = (
            self._structured_shell and toolkit_name in (None, "shell") and function_name == "run_shell_command"
        )
        arguments_digest = digest_arguments(wire_arguments, structured_shell=structured_shell)
        payload: dict[str, object] = {
            "run_id": self._transport.run_id,
            "call_id": call_id,
            "function_name": function_name,
            "arguments": wire_arguments,
        }
        if toolkit_name is not None:
            payload["toolkit_name"] = toolkit_name
        if structured_shell:
            payload["structured_shell"] = True
        run_id = urllib.parse.quote(self._transport.run_id, safe="")
        receipt_path = f"runs/{run_id}/calls/{urllib.parse.quote(call_id, safe='')}"
        method, path = "POST", "calls"
        while True:
            receipt = self._request(
                method,
                path,
                payload if method == "POST" else None,
                call_id=call_id,
                toolkit_name=toolkit_name,
                function_name=function_name,
                arguments_digest=arguments_digest,
            )
            if receipt.state == "completed":
                return receipt.result
            if receipt.state != "pending":
                raise MindRoomToolCallError.from_receipt(receipt)
            toolkit_name = receipt.toolkit_name  # Pin the authenticated POST binding before any receipt lookup.
            method, path = "GET", receipt_path
            time.sleep(self._poll_interval_seconds)

    def _request(
        self,
        method: str,
        path: str,
        body: object = None,
        *,
        call_id: str,
        toolkit_name: str | None,
        function_name: str,
        arguments_digest: str,
    ) -> _Receipt:
        retry = GatewayRetryBudget(initial_delay_seconds=self._poll_interval_seconds)
        remaining = retry.remaining
        maybe_accepted = method == "GET"
        while True:
            try:
                payload = self._transport.request_json(
                    method,
                    path,
                    body,
                    timeout_seconds=min(self._http_timeout_seconds, remaining),
                )
            except GatewayHTTPError as exc:
                error = _http_error(exc, call_id=call_id)
                if not error.retryable:
                    if not maybe_accepted and error.kind == "request_rejected":
                        error.state = "rejected"
                    raise error from exc
            except GatewayTransportError as exc:
                error = MindRoomToolCallError(str(exc), kind="transport", retryable=True, call_id=call_id)
            except GatewayDecodeError as exc:
                raise _invalid_receipt(call_id) from exc
            else:
                return _parse_receipt(
                    payload,
                    expected_run_id=self._transport.run_id,
                    expected_call_id=call_id,
                    expected_toolkit_name=toolkit_name,
                    expected_function_name=function_name,
                    expected_arguments_digest=arguments_digest,
                )
            # A 429 refused the POST, but a transport error or 5xx may have lost its receipt after acceptance.
            maybe_accepted |= error.kind != "rate_limited"
            if retry.remaining > 0:
                self._next_warning_at = warn_gateway_retry(str(error), self._next_warning_at)
                retry.pause(time.sleep)
            if (remaining := retry.remaining) <= 0:
                msg = f"Script gateway reconnect deadline exhausted: {error}"
                raise MindRoomToolCallError(
                    msg,
                    kind=error.kind,
                    retryable=False,
                    call_id=call_id,
                    state="indeterminate" if maybe_accepted else "rejected",
                )


def json_wire_arguments(arguments: dict[str, object], *, call_id: str) -> dict[str, object]:
    """Normalize tool arguments to the finite JSON representation received by the broker."""
    try:
        _reject_mixed_mapping_key_types(arguments)
        encoded = json.dumps(
            arguments,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        wire_arguments = json.loads(encoded)
    except (RecursionError, TypeError, ValueError):
        raise MindRoomToolCallError(
            _INVALID_ARGUMENTS_ERROR,
            kind="invalid_arguments",
            retryable=False,
            call_id=call_id,
            # Raised before any submission, so the call never ran.
            state="rejected",
        ) from None
    return cast("dict[str, object]", wire_arguments)


def _reject_mixed_mapping_key_types(value: object) -> None:
    if isinstance(value, dict):
        if len({type(key) for key in value}) > 1:
            raise TypeError(_INVALID_ARGUMENTS_ERROR)
        for item in value.values():
            _reject_mixed_mapping_key_types(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_mixed_mapping_key_types(item)


def _parse_receipt(
    value: object,
    *,
    expected_run_id: str,
    expected_call_id: str,
    expected_toolkit_name: str | None,
    expected_function_name: str,
    expected_arguments_digest: str,
) -> _Receipt:
    if not isinstance(value, dict):
        raise _invalid_receipt(expected_call_id)
    payload = cast("dict[str, object]", value)
    run_id = payload.get("run_id")
    call_id = payload.get("call_id")
    toolkit_name = payload.get("toolkit_name")
    function_name = payload.get("function_name")
    arguments_digest = payload.get("arguments_digest")
    state = payload.get("state")
    if (
        run_id != expected_run_id
        or call_id != expected_call_id
        or not isinstance(toolkit_name, str)
        or not 1 <= len(toolkit_name) <= 128
        or not isinstance(state, str)
        or state
        not in {
            "pending",
            "completed",
            "failed",
            "indeterminate",
        }
    ):
        raise _invalid_receipt(expected_call_id)
    if (
        (expected_toolkit_name is not None and toolkit_name != expected_toolkit_name)
        or function_name != expected_function_name
        or arguments_digest != expected_arguments_digest
    ):
        raise MindRoomToolCallError(
            _CONFLICTING_RECEIPT_ERROR,
            kind="stable_call_conflict",
            retryable=False,
            call_id=expected_call_id,
        )
    return _Receipt(
        call_id=expected_call_id,
        toolkit_name=toolkit_name,
        state=state,
        result=payload.get("result"),
        error=payload.get("error"),
    )


def _invalid_receipt(call_id: str) -> MindRoomToolCallError:
    return MindRoomToolCallError(
        _INVALID_RECEIPT_ERROR,
        kind="invalid_response",
        retryable=False,
        call_id=call_id,
    )


def _http_error(exc: GatewayHTTPError, *, call_id: str) -> MindRoomToolCallError:
    if exc.status == 429:
        kind, retryable = "rate_limited", True
    elif exc.status >= 500:
        kind, retryable = "gateway_unavailable", True
    elif 400 <= exc.status < 500:
        kind, retryable = "request_rejected", False
    else:
        # Blocked 3xx redirect; leave state indeterminate rather than rejected.
        kind, retryable = "unexpected_redirect", False
    return MindRoomToolCallError(
        (exc.detail if not retryable else None) or f"Background tool gateway request failed with status {exc.status}.",
        kind=kind,
        retryable=retryable,
        call_id=call_id,
    )
