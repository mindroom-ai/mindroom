"""Regression tests for Linux procfs liveness checks."""

from pathlib import Path
from unittest.mock import patch

import pytest

from tests.process_helpers import assert_linux_pid_not_running, linux_pid_is_running


@pytest.mark.parametrize("error", [FileNotFoundError, ProcessLookupError])
def test_linux_pid_is_running_handles_a_reaped_process(error: type[OSError]) -> None:
    """A process can disappear before open or during read."""
    with patch.object(Path, "read_text", side_effect=error):
        assert not linux_pid_is_running(123)


@pytest.mark.parametrize(("state", "running"), [("Z", False), ("X", False), ("R", True), ("S", True)])
def test_linux_pid_is_running_reads_state_after_comm(state: str, running: bool) -> None:
    """The state follows the last closing parenthesis, not a fixed word index."""
    with patch.object(Path, "read_text", return_value=f"123 (foo (bar) baz) {state} 1 2"):
        assert linux_pid_is_running(123) is running


@pytest.mark.parametrize("stat_text", ["123 foo S 1 2", "123 (foo)"])
def test_linux_pid_is_running_requires_a_state_field(stat_text: str) -> None:
    """A truncated or malformed stat record does not report a running process."""
    with patch.object(Path, "read_text", return_value=stat_text):
        assert not linux_pid_is_running(123)


@pytest.mark.asyncio
async def test_assert_linux_pid_not_running_accepts_zombie_with_complex_comm() -> None:
    """Spaces and parentheses in comm do not hide the zombie state."""
    with patch.object(Path, "read_text", return_value="123 (foo (bar) baz) Z 1 2"):
        await assert_linux_pid_not_running(123)


@pytest.mark.asyncio
async def test_assert_linux_pid_not_running_handles_process_disappearing_mid_poll() -> None:
    """A running process may be reaped before the next stat read completes."""
    with patch.object(Path, "read_text", side_effect=["123 (foo) S 1 2", ProcessLookupError]) as read_stat:
        await assert_linux_pid_not_running(123)
    assert read_stat.call_count == 2
