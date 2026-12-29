"""Progress reporters that tool calls report to."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from mindroom.constants import REDACTION_MAX_TEXT_INPUT_CHARS
from mindroom.redaction import REDACTED, REDACTION_FAILED
from mindroom.tool_system.progress import (
    LatestProgress,
    append_bounded_text,
    display_progress,
    report_tool_progress,
    shown_progress,
    tool_progress_reporter,
)
from tests.agent_tool_helpers import pause_final_progress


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


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param("API key: \rAPI_KEY: example-only-value", REDACTED, id="redrawn-api-key-label"),
        pytest.param("Bearer \rBearer AbCdEfGhIjKlMnOp", REDACTED, id="redrawn-bearer-token"),
        pytest.param("Password: \rexample-only-value", REDACTED, id="password-after-redraw"),
        pytest.param('password="old\\\rpassword="example-only-value"', REDACTED, id="redraw-inside-escaped-quote"),
        pytest.param("Password: \rexample-only-value\r\n", REDACTED, id="password-with-crlf"),
        pytest.param("-----BEGIN PRIVATE KEY-----\rMIIEexample", REDACTED, id="pem-opener-before-redraw"),
        pytest.param("fetching\n10%\r50%\r100%", "fetching\n100%", id="meter"),
        pytest.param("ok\r\n", "ok\n", id="crlf"),
        pytest.param(
            "-----BEGIN PRIVATE KEY-----\r\nMIIEexample\r\n-----END PRIVATE KEY-----\r\nfetching\n10%\r50%\r100%",
            f"{REDACTED}\nfetching\n100%",
            id="multiline-pem-and-meter",
        ),
    ],
)
def test_shown_progress_masks_credentials_across_redraws(raw: str, expected: str) -> None:
    """Neither rendering a redraw nor keeping its original context can expose a credential."""
    assert shown_progress(raw) == expected


def test_job_progress_masks_a_long_private_key_before_capping() -> None:
    """A PEM key that crosses the job's 2,000-character cut fits inside the report and is masked."""
    key = "-----BEGIN PRIVATE KEY-----\n" + ("A" * 64 + "\n") * 50 + "-----END PRIVATE KEY-----"
    tail = "\n" + "x" * (2000 - len(REDACTED) - 1)
    progress: list[str] = []

    with tool_progress_reporter(lambda text: progress.append(shown_progress(text, limit=2_000))):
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


def test_display_withholds_uninspectable_reports() -> None:
    """Direct callers of the display helper cannot expose a tail from an oversized report either."""
    assert shown_progress("x" * (REDACTION_MAX_TEXT_INPUT_CHARS + 1)) == REDACTION_FAILED


@pytest.mark.parametrize(
    ("previous", "delta", "expected"),
    [("", "x" * (REDACTION_MAX_TEXT_INPUT_CHARS + 1), None), (None, "later", None), ("x", "", "x")],
)
def test_bounded_append(previous: str | None, delta: str, expected: str | None) -> None:
    """An oversized initial delta is withheld without dropping context or reopening the run."""
    assert append_bounded_text(previous, delta) == expected


@pytest.mark.asyncio
async def test_latest_slot_coalesces_a_blocked_reader_and_keeps_empty_reports() -> None:
    """Burst writes need one queued wake, and a wake that races with an opportunistic read is harmless."""
    loop = asyncio.get_running_loop()
    slot = LatestProgress(loop)
    changed = slot.changed
    assert changed is not None
    with patch.object(loop, "call_soon_threadsafe", wraps=loop.call_soon_threadsafe) as schedule:
        for index in range(1_000):
            slot.report(f"step {index}")
        assert schedule.call_count == 1
        assert len(schedule.call_args.args) == 1  # No queued reference to a report body.
    assert not changed.is_set()
    assert slot.read() == slot.take() == "step 999"
    await asyncio.sleep(0)
    assert not changed.is_set()

    slot.report("")
    await asyncio.wait_for(changed.wait(), timeout=5)
    slot.seal()
    slot.report("too late")
    assert slot.take() == ""
    assert not changed.is_set()
    assert slot.take() is None


def test_latest_slot_drops_pending_and_ignores_reports_after_loop_close() -> None:
    """A real closed loop cannot wake a reader or retain the last write of a late-running thread."""
    loop = asyncio.new_event_loop()
    slot = LatestProgress(loop)
    slot.report("pending")
    loop.close()
    with patch.object(loop, "call_soon_threadsafe", wraps=loop.call_soon_threadsafe) as schedule:
        slot.report("late")
    schedule.assert_not_called()
    assert slot.read() is None
    assert slot.changed is not None
    assert not slot.changed.is_set()


@pytest.mark.asyncio
async def test_cancelling_final_drain_joins_reader_without_delivering(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reader is gone when its cancelled owner exits, even while the scanner's thread is still blocked."""
    delivered: list[str] = []

    async def run() -> None:
        async with display_progress(delivered.append) as report:
            report("last update")

    with pause_final_progress(monkeypatch) as wait_for_drain:
        owner = asyncio.create_task(run())
        try:
            await wait_for_drain()
            reader = next(task for task in asyncio.all_tasks() if task.get_name() == "tool-progress-display")
            owner.cancel()
            with pytest.raises(asyncio.CancelledError):
                await owner
            assert reader.done()
        finally:
            if not owner.done():
                owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)

    assert delivered == []
