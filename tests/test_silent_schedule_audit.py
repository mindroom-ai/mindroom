"""Size limits for the standalone Matrix audit event."""

from __future__ import annotations

import json
from typing import Any

import pytest

from mindroom.matrix.large_messages import fit_silent_run_content
from mindroom.matrix_content_keys import SILENT_SCHEDULE_RUN_CONTENT_KEY, TOOL_TRACE_CONTENT_KEY
from mindroom.tool_system.events import message_tool_trace


@pytest.mark.parametrize("args_length", [10, 3_000])
def test_silent_run_fit_trims_results_before_args_without_omitting_calls(args_length: int) -> None:
    """Non-ASCII previews count in bytes; the first reduction must not drop the arguments or any tool entry."""
    events = [
        {
            "type": "tool_call_completed",
            "tool_name": f"tool_{index}",
            "is_error": index % 2 == 0,
            "args_preview": "🧰" * args_length,
            "result_preview": "🔍" * 1_000,
        }
        for index in range(40)
    ]
    content: dict[str, Any] = {
        SILENT_SCHEDULE_RUN_CONTENT_KEY: {"task_id": "poll"},
        TOOL_TRACE_CONTENT_KEY: {"version": 2, "events": events},
    }
    fitted = fit_silent_run_content(content)
    assert len(json.dumps(fitted, ensure_ascii=False, separators=(",", ":")).encode()) <= 49_152
    assert fitted[SILENT_SCHEDULE_RUN_CONTENT_KEY]["content_truncated"] is True
    entries = fitted[TOOL_TRACE_CONTENT_KEY]["events"]
    assert [(e["tool_name"], e["is_error"]) for e in entries] == [(e["tool_name"], e["is_error"]) for e in events]
    assert all(entry["truncated"] is True and "result_preview" not in entry for entry in entries)
    assert all(("args_preview" in entry) == (args_length == 10) for entry in entries)
    assert all("result_preview" in entry for entry in events)  # The original trace was not mutated.


@pytest.mark.parametrize("max_calls", [1, 2])
def test_silent_run_fit_preserves_required_handoff_identity(max_calls: int) -> None:
    """Even when fitting the audit strips optional IDs or trailing entries, the prefix round-trips."""
    handoff = {
        "type": "tool_call_completed",
        "tool_name": "demo",
        "tool_call_id": "child",
        "background_job_id": "a" * 16,
    }
    ordinary = {"type": "tool_call_completed", "tool_name": "other", "tool_call_id": "optional"}
    content = {
        SILENT_SCHEDULE_RUN_CONTENT_KEY: {"version": 1, "task_id": "poll"},
        TOOL_TRACE_CONTENT_KEY: {"version": 2, "events": [handoff, ordinary]},
    }

    def fits_wire(candidate: dict[str, Any]) -> bool:
        events = candidate.get(TOOL_TRACE_CONTENT_KEY, {}).get("events", [])
        return len(events) <= max_calls and all(e.get("tool_call_id") != "optional" for e in events)

    fitted = fit_silent_run_content(content, fits_wire=fits_wire)
    entries = message_tool_trace(fitted)
    assert entries is not None
    identities = [("child", "a" * 16), (None, None)]
    assert [(entry.tool_call_id, entry.background_job_id) for entry in entries] == identities[:max_calls]


def test_silent_run_fit_can_send_an_audit_without_any_tool_entries() -> None:
    """When no entry fits, the minimal audit still identifies the completed run and reports truncation."""
    content: dict[str, Any] = {
        SILENT_SCHEDULE_RUN_CONTENT_KEY: {"version": 1, "task_id": "poll", "trigger_event_id": "$fire"},
        TOOL_TRACE_CONTENT_KEY: {"version": 2, "events": [{"type": "tool_call_completed", "tool_name": "poll"}]},
    }
    fitted = fit_silent_run_content(content, fits_wire=lambda candidate: TOOL_TRACE_CONTENT_KEY not in candidate)
    assert fitted == {
        SILENT_SCHEDULE_RUN_CONTENT_KEY: {
            **content[SILENT_SCHEDULE_RUN_CONTENT_KEY],
            "truncated": True,
            "content_truncated": True,
        },
    }
