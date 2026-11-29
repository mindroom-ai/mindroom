"""Stdlib-only inline workflow SDK transport, loaded only when a CLI grant is in use."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast
from uuid import uuid4

from mindroom.agent_cli.client import AgentCliClient, AgentCliRefusedError, AgentCliUnavailableError

if TYPE_CHECKING:
    from mindroom.workflow import ToolError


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
            raise self._error_type(str(exc), kind="failed") from exc
        except AgentCliUnavailableError:
            # Acceptance is uncertain; only look up this ID, never submit another operation.
            receipt = {}
        try:
            while (status := receipt.get("status")) not in {"completed", "failed", "cancelled"}:
                receipt = self.client.receipt(call_id, wait=25)
            if status == "completed":
                if receipt.get("error_kind") == "result_unavailable":
                    msg = (
                        f"Tool call {call_id} completed but its result is unavailable: {receipt.get('outcome')}. "
                        "Do not retry this call; check its effects instead."
                    )
                    raise self._error_type(msg, kind="indeterminate")
                return self.client.call_result(call_id) if receipt.get("result_ref") else receipt.get("outcome")
        except (AgentCliUnavailableError, ValueError) as exc:
            # Refusing a receipt or result read says nothing about the submitted call's effects.
            msg = f"Tool call {call_id}: {exc}"
            raise self._error_type(msg, kind="indeterminate") from exc
        raise self._error_type(str(receipt.get("outcome") or f"The call ended {status}."), kind=str(status))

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
