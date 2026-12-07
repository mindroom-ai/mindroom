"""Progress reporters that tool calls report to."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mindroom.constants import REDACTION_MAX_TEXT_INPUT_CHARS
from mindroom.redaction import REDACTED, REDACTION_FAILED
from mindroom.tool_system.progress import (
    cap_progress,
    report_tool_progress,
    shown_progress,
    tool_progress_reporter,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def test_a_nested_progress_reporter_keeps_its_reports_from_the_one_it_shadows() -> None:
    """A call's progress stays with the call; the reporter it shadows gets its own reports back afterwards."""
    outer: list[str] = []
    inner: list[str] = []

    with tool_progress_reporter(outer.append):
        with tool_progress_reporter(inner.append):
            report_tool_progress("inner only")
        report_tool_progress("outer only")

    assert inner == ["inner only"]
    assert outer == ["outer only"]


def test_output_hides_what_follows_a_secret_name_that_ends_its_line() -> None:
    """A secret-named key whose value may be on a later line hides the rest of the output; what came before still shows."""
    manifest = "env:\n  - name: DB_PASSWORD\n    valueFrom:\n      secretKeyRef:\n        name: db-credentials\n"
    rollout = "\n".join(f"rollout: {index}/100 pods ready" for index in range(1, 101))

    assert (
        shown_progress(manifest + rollout)
        == f"env:\n  - name: DB_PASSWORD\n    valueFrom:\n      secretKeyRef:\n        {REDACTED}"
    )


def test_shown_output_is_what_a_live_reply_shows() -> None:
    """A call's shown output is the latest thousand characters, which a live reply's frame carries whole."""
    assert shown_progress("w" * 3000 + "x" * 1000) == "x" * 1000


def test_job_progress_masks_a_long_private_key_before_capping() -> None:
    """A PEM key that crosses the job's 2,000-character cut fits inside the report and is masked."""
    key = "-----BEGIN PRIVATE KEY-----\n" + ("A" * 64 + "\n") * 50 + "-----END PRIVATE KEY-----"
    tail = "\n" + "x" * (2000 - len(REDACTED) - 1)
    progress: list[str] = []

    with tool_progress_reporter(lambda text: progress.append(cap_progress(text))):
        report_tool_progress("setup\n" * 800 + key + tail)

    assert progress == [REDACTED + tail]


def test_reporter_preserves_the_whole_report_up_to_the_scan_limit() -> None:
    """Listeners get the context to redact a report, or a placeholder if it is too large to scan."""
    label = "password="
    report = label + "x" * (REDACTION_MAX_TEXT_INPUT_CHARS - len(label))
    seen: list[str] = []
    with tool_progress_reporter(seen.append):
        report_tool_progress(report)
        report_tool_progress(report + "x")
    assert seen == [report, REDACTION_FAILED]


@pytest.mark.parametrize("display", [cap_progress, shown_progress])
def test_display_helpers_withhold_uninspectable_reports(display: Callable[[str], str]) -> None:
    """Direct callers of the display helpers cannot expose a tail from an oversized report either."""
    assert display("x" * (REDACTION_MAX_TEXT_INPUT_CHARS + 1)) == REDACTION_FAILED
