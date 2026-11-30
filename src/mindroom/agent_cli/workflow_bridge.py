"""Stdlib-only inline workflow SDK transport, loaded only when a CLI grant is in use."""

from __future__ import annotations

import json
import sys
from collections import Counter
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from threading import RLock, Thread
from time import monotonic
from typing import TYPE_CHECKING, cast
from uuid import uuid4

from mindroom.agent_cli.client import AgentCliClient, AgentCliRefusedError, AgentCliUnavailableError

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.workflow import ToolError


_TERMINAL = {"completed", "failed", "cancelled"}
_OUTCOMES = ("completed", "failed", "cancelled", "indeterminate")
# The outer shell can send SIGKILL after 0.5s. Leave time to flush output and the summary.
_CANCEL_REPORT_SECONDS = 0.2


@dataclass(frozen=True, slots=True)
class _Call:
    name: str
    client: AgentCliClient | None
    status: str = "in_flight"
    never_ran: bool = False


class CallRecorder:
    """One foreground run's calls, shared by the script and all of its threads."""

    def __init__(self) -> None:
        self._calls: dict[str, _Call] = {}
        self._lock = RLock()  # A signal can interrupt bookkeeping on the main thread.
        self._cancellations: list[Thread] = []
        self._deadline = 0.0

    @property
    def stopping(self) -> bool:
        """Whether shutdown has fenced new submissions."""
        return bool(self._deadline)

    def admit(self, call_id: str, name: str, client: AgentCliClient) -> bool:
        """Record a call immediately before submit; don't admit new calls after shutdown starts."""
        with self._lock:
            if self.stopping:
                return False
            self._calls[call_id] = _Call(name, client)
            return True

    def finish(self, call_id: str, status: str, *, never_ran: bool = False) -> None:
        """Keep established terminal facts even if another request for this call later fails."""
        with self._lock:
            call = self._calls[call_id]
            never_ran = status == "cancelled" and never_ran
            if call.status not in _TERMINAL or (call.status == status and never_ran):
                self._calls[call_id] = _Call(call.name, None, status, never_ran)

    def _cancel(self, call_id: str) -> None:
        with self._lock:
            client = self._calls[call_id].client
        if client is None:
            return
        # Cancel may overtake an unacknowledged submission. A refusal doesn't establish an outcome.
        with suppress(AgentCliUnavailableError, ValueError):
            receipt = client.cancel(call_id)
            status = str(receipt.get("status"))
            if status in _TERMINAL:
                self.finish(call_id, status, never_ran=receipt.get("cancel_outcome") == "never_ran")

    def stop(self) -> None:
        """Fence new calls and start cancellation before unwinding can join fan-out workers."""
        with self._lock:
            if self.stopping:
                return
            self._deadline = monotonic() + _CANCEL_REPORT_SECONDS
            pending = [call_id for call_id, call in self._calls.items() if call.client is not None]
        for call_id in pending:
            thread = Thread(target=self._cancel, args=(call_id,), daemon=True)
            self._cancellations.append(thread)
            thread.start()

    def report_failure(self) -> None:
        """Print call counts and all IDs whose calls aren't known to have completed."""
        self.stop()
        for thread in self._cancellations:
            remaining = self._deadline - monotonic()
            if remaining <= 0:
                break
            thread.join(remaining)
        with self._lock:
            calls = tuple(self._calls.items())
        if not calls:
            return
        counts: Counter[str] = Counter()
        lines = []
        for call_id, call in calls:
            status = "indeterminate" if call.status == "in_flight" else call.status
            counts[status] += 1
            if status != "completed":
                warning = f" ({_effects_note(call.never_ran)})" if status != "failed" else ""
                lines.append(f"  {status}: {call_id} {call.name}{warning}")
        totals = " ".join(f"{status}={counts[status]}" for status in _OUTCOMES)
        print(f"mindroom-agent python: tool calls: {totals}", *lines, sep="\n", file=sys.stderr, flush=True)


def _effects_note(never_ran: bool) -> str:
    return "never ran" if never_ran else "effects may have occurred; check before retrying"


_active_recorder: CallRecorder | None = None
_lane_recorder: ContextVar[CallRecorder | None] = ContextVar("inline_call_recorder", default=None)


@contextmanager
def record_calls() -> Iterator[CallRecorder]:
    """Install a process-wide recorder for this foreground script only."""
    global _active_recorder
    recorder = CallRecorder()
    previous, _active_recorder = _active_recorder, recorder
    token = _lane_recorder.set(recorder)
    try:
        yield recorder
    finally:
        _lane_recorder.reset(token)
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
        # A detached fan-out lane retains its shutdown fence after the runner restores the global fallback.
        recorder = _lane_recorder.get() or _active_recorder
        if recorder is not None and not recorder.admit(call_id, f"{toolkit}.{function}", self.client):
            msg = "Python is shutting down; the tool call was not submitted."
            raise self._error_type(msg, kind="cancelled")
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
                if recorder is not None and recorder.stopping:
                    # The cancel request may still be resolving the outcome. Don't start another long poll.
                    msg = f"Tool call {call_id} was interrupted; check its effects before retrying."
                    raise self._error_type(msg, kind="indeterminate", call_id=call_id, status=status)
                receipt = self.client.receipt(call_id, wait=25)
            status = seen
            if recorder is not None:
                recorder.finish(call_id, status, never_ran=receipt.get("cancel_outcome") == "never_ran")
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
