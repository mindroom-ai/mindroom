"""Wait guidance that can be omitted from size-limited work-job previews."""

from __future__ import annotations

import json

__all__ = ["strip_work_job_wait_note", "work_job_wait_note"]


def work_job_wait_note(job_id: str, *, turn_bounded: bool = False) -> str:
    """Tell the caller how to wait for a running work job without polling."""
    ending = (
        "If you finish your answer now, this job will be stopped."
        if turn_bounded
        else "If you finish your reply now, MindRoom will follow up here when it ends."
    )
    return (
        "Running in the background. If you need the result before answering, "
        f'call job(action="wait", job_id="{job_id}") (omit wait_timeout to wait until completion) '
        f"instead of polling. {ending}"
    )


def strip_work_job_wait_note(handle: dict[str, object]) -> str | None:
    """Return a JSON copy without the exact generated note, or None for any other handle."""
    if (
        handle.get("status") == "running"
        and isinstance(job_id := handle.get("job_id"), str)
        and isinstance(handle.get("tool"), str)
        and handle.get("note") in (work_job_wait_note(job_id), work_job_wait_note(job_id, turn_bounded=True))
        and {"access", "lifetime", "service", "wake_reason"}.isdisjoint(handle)
    ):
        return json.dumps({key: value for key, value in handle.items() if key != "note"})
    return None
