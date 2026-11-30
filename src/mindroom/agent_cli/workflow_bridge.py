"""Stdlib-only inline workflow SDK transport, loaded only when a CLI grant is in use."""

from __future__ import annotations

import json
import sys
from collections import Counter
from contextlib import contextmanager
from threading import Lock
from typing import TYPE_CHECKING, cast
from uuid import uuid4

from mindroom.agent_cli.client import AgentCliClient, AgentCliRefusedError, AgentCliUnavailableError

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.workflow import ToolError


_OUTCOMES = ("completed", "failed", "cancelled", "indeterminate")


class CallRecorder:
    """One foreground run's calls, shared by the script and its threads."""

    def __init__(self) -> None:
        self._calls: dict[str, tuple[str, str]] = {}
        self._lock = Lock()

    def start(self, call_id: str, name: str) -> None:
        """Record the call's ID before submission."""
        with self._lock:
            self._calls[call_id] = (name, "in_flight")

    def finish(self, call_id: str, status: str) -> None:
        """Record the known outcome (or uncertainty), independent of result delivery."""
        with self._lock:
            name, _ = self._calls[call_id]
            self._calls[call_id] = (name, status)

    def report_failure(self) -> None:
        """Report the snapshot without touching running calls."""
        with self._lock:
            calls = tuple(self._calls.items())
        if not calls:
            return
        counts: Counter[str] = Counter()
        lines = []
        for call_id, (name, recorded) in calls:
            status = "indeterminate" if recorded == "in_flight" else recorded
            counts[status] += 1
            if status != "completed":
                lines.append(f"  {status}: {call_id} {name}")
        totals = " ".join(f"{status}={counts[status]}" for status in _OUTCOMES)
        print(f"mindroom-agent python: tool calls: {totals}", *lines, sep="\n", file=sys.stderr, flush=True)


def _effects_note(never_ran: bool) -> str:
    return "never ran" if never_ran else "effects may have occurred; check before retrying"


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

    def tool(self, toolkit: str, function: str, arguments: dict[str, object]) -> object:
        """Submit an inline tool call once and read its terminal receipt by ID."""
        call_id = str(uuid4())
        recorder = _active_recorder
        if recorder is not None:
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
                },
            )
        except (ValueError, AgentCliRefusedError) as exc:
            if recorder is not None:
                recorder.finish(call_id, "failed")
            raise self._error_type(str(exc), kind="failed", call_id=call_id, status="failed") from exc
        except AgentCliUnavailableError:
            # Acceptance is uncertain; only look up this ID, never submit another operation.
            receipt = {}
        return self._result(call_id, receipt, recorder)

    def _result(self, call_id: str, receipt: dict[str, object], recorder: CallRecorder | None) -> object:
        status = "indeterminate"
        try:
            while (seen := str(receipt.get("status"))) not in _OUTCOMES:
                receipt = self.client.receipt(call_id, wait=25)
            status = seen
            if recorder is not None:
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
            if recorder is not None:
                recorder.finish(call_id, status)
            msg = f"Tool call {call_id}: {exc}"
            raise self._error_type(msg, kind="indeterminate", call_id=call_id, status=status) from exc
        msg = str(receipt.get("outcome") or f"The call ended {status}.")
        if status == "cancelled":
            note = _effects_note(receipt.get("cancel_outcome") == "never_ran")
            msg = f"{msg} ({note})"
        raise self._error_type(msg, kind=status, call_id=call_id, status=status)

    def resolve_tool(self, selector: str) -> tuple[str, str]:
        """Split a dotted selector or resolve a single-function toolkit against the live registry."""
        if "." in selector:
            toolkit, _, function = selector.rpartition(".")
            if toolkit and function:
                return toolkit, function
            msg = "tool() requires TOOLKIT, TOOLKIT and FUNCTION, or TOOLKIT.FUNCTION"
            raise self._error_type(msg, kind="failed")
        # Even a paged descriptor names the tool in its first envelope.
        descriptor = self._operation({"operation": "tools.describe", "toolkit": selector})
        match descriptor:
            case {"toolkit": str(toolkit), "function": str(function)} if toolkit and function:
                return toolkit, function
        msg = "Agent CLI returned an invalid tool descriptor"
        raise self._error_type(msg, kind="unavailable")

    def list_tools(self, *, limit: int = 100) -> list[dict[str, object]]:
        """List up to limit tools in the inline/CLI catalog."""
        self._check_limit(limit)
        items: list[dict[str, object]] = []
        cursor: object = None
        while True:
            page = self._operation(
                {"operation": "tools.list", "limit": min(1000, limit - len(items)), "cursor": cursor},
            )
            items.extend(cast("list[dict[str, object]]", page["items"]))
            cursor = page.get("next_cursor")
            if cursor is None or len(items) >= limit:
                return items

    def search_tools(self, query: str, *, toolkit: str | None = None, limit: int = 20) -> list[dict[str, object]]:
        """Search the inline/CLI catalog by name or description."""
        self._check_limit(limit)
        page = self._operation({"operation": "tools.search", "query": query, "toolkit": toolkit, "limit": limit})
        return cast("list[dict[str, object]]", page["items"])

    def describe_tool(self, toolkit: str, function: str | None = None) -> dict[str, object]:
        """Read a tool's description and schema with a toolkit-only, dotted, or two-argument selector."""
        if function is None and "." in toolkit:
            resolved_toolkit, _, resolved_function = toolkit.rpartition(".")
            if not resolved_toolkit or not resolved_function:
                msg = "describe_tool() requires TOOLKIT, TOOLKIT and FUNCTION, or TOOLKIT.FUNCTION"
                raise self._error_type(msg, kind="failed")
            toolkit, function = resolved_toolkit, resolved_function
        payload: dict[str, object] = {"operation": "tools.describe", "toolkit": toolkit}
        if function is not None:
            payload["function"] = function
        descriptor = self._operation(payload)
        context = descriptor.get("context")
        if not isinstance(context, dict):
            return descriptor
        # Large authorized schemas use the CLI's paged context resources.
        parts: list[str] = []
        offset: object = 0
        while offset is not None:
            page = self._operation({"operation": "context.read", "name": context["name"], "offset": offset})
            parts.append(str(page["text"]))
            offset = page.get("next_offset")
        return cast("dict[str, object]", json.loads("".join(parts)))

    def _check_limit(self, limit: int) -> None:
        if type(limit) is not int or limit <= 0:
            msg = "limit must be a positive integer"
            raise self._error_type(msg, kind="failed")
