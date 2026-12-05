"""Stdlib-only inline workflow SDK transport, loaded only when a CLI grant is in use."""

from __future__ import annotations

import json
from collections import Counter
from contextlib import contextmanager
from threading import Lock
from typing import TYPE_CHECKING, cast
from uuid import uuid4

from mindroom.agent_cli.client import AgentCliClient, AgentCliRefusedError, AgentCliUnavailableError
from mindroom.agent_cli.json_io import MAX_LONG_POLL_SECONDS

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.workflow import ToolError

__all__ = ["CallRecorder", "CliBackend", "record_calls"]

_OUTCOMES = ("completed", "failed", "cancelled", "indeterminate")


class CallRecorder:
    """One foreground run's calls, shared by the script and its threads."""

    def __init__(self) -> None:
        self._calls: dict[str, tuple[str, str]] = {}
        self._lock = Lock()

    def start(self, call_id: str, name: str) -> None:
        """Record the call's ID before submission."""
        with self._lock:
            self._calls[call_id] = (name, "indeterminate")

    def finish(self, call_id: str, status: str) -> None:
        """Record the known outcome (or uncertainty), independent of result delivery."""
        with self._lock:
            name, _ = self._calls[call_id]
            self._calls[call_id] = (name, status)

    def failure_summary(self) -> str:
        """Format a snapshot without touching running calls."""
        with self._lock:
            calls = tuple(self._calls.items())
        if not calls:
            return ""
        counts: Counter[str] = Counter()
        lines = []
        for call_id, (name, status) in calls:
            counts[status] += 1
            if status != "completed":
                lines.append(f"  {status}: {call_id} {name}")
        totals = " ".join(f"{status}={counts[status]}" for status in _OUTCOMES)
        return "\n".join([f"mindroom-agent python: tool calls: {totals}", *lines, ""])


_active_recorder: CallRecorder | None = None


@contextmanager
def record_calls() -> Iterator[CallRecorder]:
    """Install a process-wide recorder for this foreground script only."""
    global _active_recorder
    recorder = CallRecorder()
    previous, _active_recorder = _active_recorder, recorder
    try:
        yield recorder
    finally:
        _active_recorder = previous


class CliBackend:
    """Use one lightweight client per SDK call; concurrent calls share no mutable HTTP connections."""

    def __init__(self, error_type: type[ToolError]) -> None:
        self._error_type = error_type
        try:
            self.client = AgentCliClient()
        except AgentCliUnavailableError as exc:
            raise self._error_type(str(exc), kind="unavailable") from exc

    def _operation(self, payload: dict[str, object]) -> dict[str, object]:
        try:
            return self.client.operation(payload)
        except (ValueError, AgentCliRefusedError) as exc:
            raise self._error_type(str(exc), kind="failed") from exc
        except AgentCliUnavailableError as exc:
            raise self._error_type(str(exc), kind="unavailable") from exc

    def tool(self, toolkit: str, function: str | None, arguments: dict[str, object]) -> object:
        """Resolve, submit once, and read the terminal receipt by ID."""
        if function is None:
            toolkit, function = self._resolve_tool(toolkit)
        call_id = str(uuid4())
        recorder = _active_recorder or CallRecorder()
        recorder.start(call_id, f"{toolkit}.{function}")
        try:
            receipt = self.client.operation(
                {
                    "operation": "tools.call",
                    "call_id": call_id,
                    "toolkit": toolkit,
                    "function": function,
                    "arguments": arguments,
                    "raw_result": True,
                    "wait": MAX_LONG_POLL_SECONDS,
                },
            )
        except (ValueError, AgentCliRefusedError) as exc:
            recorder.finish(call_id, "failed")
            raise self._error_type(str(exc), kind="failed", call_id=call_id, status="failed") from exc
        except AgentCliUnavailableError:
            # Acceptance is uncertain; only look up this ID, never submit another operation.
            receipt = {}

        status = "indeterminate"
        try:
            while (seen := str(receipt.get("status"))) not in _OUTCOMES:
                receipt = self.client.receipt(call_id, wait=MAX_LONG_POLL_SECONDS)
            status = seen
            recorder.finish(call_id, status)
            if status == "completed":
                if receipt.get("error_kind") == "result_unavailable":
                    msg = (
                        f"Tool call {call_id} completed but its result is unavailable: {receipt.get('outcome')}. "
                        "Do not retry this call; check its effects instead."
                    )
                    raise self._error_type(msg, kind="indeterminate", call_id=call_id, status=status)
                return self.client.call_result(call_id) if receipt.get("result_ref") else receipt.get("outcome")
        except (AgentCliUnavailableError, ValueError) as exc:
            msg = f"Tool call {call_id}: {exc}"
            raise self._error_type(msg, kind="indeterminate", call_id=call_id, status=status) from exc
        msg = str(receipt.get("outcome") or f"The call ended {status}.")
        if status == "cancelled":
            note = (
                "never ran"
                if receipt.get("cancel_outcome") == "never_ran"
                else "effects may have occurred; check before retrying"
            )
            msg = f"{msg} ({note})"
        raise self._error_type(msg, kind=status, call_id=call_id, status=status)

    def _split_selector(self, selector: str, helper: str) -> tuple[str, str]:
        toolkit, _, function = selector.rpartition(".")
        if not toolkit or not function:
            msg = f"{helper}() requires TOOLKIT, TOOLKIT and FUNCTION, or TOOLKIT.FUNCTION"
            raise self._error_type(msg, kind="failed")
        return toolkit, function

    def _resolve_tool(self, selector: str) -> tuple[str, str]:
        if "." in selector:
            return self._split_selector(selector, "tool")
        # Even a paged descriptor names the tool in its first envelope.
        descriptor = self._operation({"operation": "tools.describe", "toolkit": selector, "require_single": True})
        match descriptor:
            case {"toolkit": str(toolkit), "function": str(function)} if toolkit and function:
                return toolkit, function
        msg = "Agent CLI returned an invalid tool descriptor"
        raise self._error_type(msg, kind="unavailable")

    def list_tools(self, toolkit: str | None = None, *, limit: int = 100) -> list[dict[str, object]]:
        """List up to limit tools in the inline/CLI catalog, optionally from just one toolkit."""
        self._check_limit(limit)
        items: list[dict[str, object]] = []
        cursor: object = None
        while True:
            page = self._operation(
                {
                    "operation": "tools.list",
                    "toolkit": toolkit,
                    "limit": min(1000, limit - len(items)),
                    "cursor": cursor,
                },
            )
            items.extend(cast("list[dict[str, object]]", page["items"]))
            cursor = page.get("next_cursor")
            if cursor is None or len(items) >= limit:
                return items

    def search_tools(self, query: str, *, toolkit: str | None = None, limit: int = 20) -> list[dict[str, object]]:
        """Search the inline/CLI catalog by name or description (limit clamped to 100)."""
        self._check_limit(limit)
        page = self._operation(
            {"operation": "tools.search", "query": query, "toolkit": toolkit, "limit": min(limit, 100)},
        )
        return cast("list[dict[str, object]]", page["items"])

    def describe_tool(self, toolkit: str, function: str | None = None) -> dict[str, object] | list[dict[str, object]]:
        """Read one tool's descriptor, or all descriptors for a multi-function toolkit."""
        if function is None and "." in toolkit:
            toolkit, function = self._split_selector(toolkit, "describe_tool")
        payload: dict[str, object] = {"operation": "tools.describe", "toolkit": toolkit}
        if function is not None:
            payload["function"] = function
        descriptor = self._operation(payload)
        if isinstance(context := descriptor.get("context"), dict):
            descriptor = self._read_descriptor(context["name"])
        if isinstance(functions := descriptor.get("functions"), list):
            return cast("list[dict[str, object]]", functions)
        return descriptor

    def _read_descriptor(self, name: str) -> dict[str, object]:
        # Large authorized schemas use the CLI's paged context resources.
        parts: list[str] = []
        offset: object = 0
        while offset is not None:
            page = self._operation({"operation": "context.read", "name": name, "offset": offset})
            parts.append(str(page["text"]))
            offset = page.get("next_offset")
        return cast("dict[str, object]", json.loads("".join(parts)))

    def _check_limit(self, limit: int) -> None:
        if type(limit) is not int or limit <= 0:
            msg = "limit must be a positive integer"
            raise self._error_type(msg, kind="failed")
