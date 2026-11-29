"""Kill a supervised command group when this process's parent exits."""

from __future__ import annotations

import contextlib
import ctypes
import os
import signal
import subprocess
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import FrameType

_PR_SET_PDEATHSIG = 1
_PARENT_DEATH_SIGNAL = signal.SIGUSR1
_PARENT_POLL_INTERVAL_SECONDS = 0.2


def _kill_process_group(_signum: int, _frame: FrameType | None) -> None:
    os.killpg(os.getpgrp(), signal.SIGKILL)


def _keep_watchdog_alive(_signum: int, _frame: FrameType | None) -> None:
    pass


def _arm_linux_parent_death_signal() -> None:
    signal.signal(_PARENT_DEATH_SIGNAL, _kill_process_group)
    signal.signal(signal.SIGTERM, _keep_watchdog_alive)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_PDEATHSIG, _PARENT_DEATH_SIGNAL, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _wait_on_darwin(process: subprocess.Popen[bytes], expected_parent_pid: int) -> int:
    # Check the parent again even if the child exited during wait(): its descendants may still be alive.
    while os.getppid() == expected_parent_pid:
        if process.returncode is not None:
            return process.returncode
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=_PARENT_POLL_INTERVAL_SECONDS)
    _kill_process_group(_PARENT_DEATH_SIGNAL, None)
    return process.wait()


def _main(argv: list[str]) -> int:
    expected_parent_pid = int(argv[1])
    if sys.platform.startswith("linux"):
        _arm_linux_parent_death_signal()
    elif sys.platform == "darwin":
        # The supervisor starts the watchdog as group leader. Keep the script and watchdog in
        # that dedicated group so the supervisor's SIGTERM and SIGKILL also reach the script.
        if os.getpgrp() != os.getpid():
            os.setpgrp()
        signal.signal(signal.SIGTERM, _keep_watchdog_alive)
    else:
        message = "Parent-death supervision requires Linux or macOS."
        raise SystemExit(message)
    if os.getppid() != expected_parent_pid:
        _kill_process_group(_PARENT_DEATH_SIGNAL, None)

    process = subprocess.Popen(argv[2:])
    return_code = _wait_on_darwin(process, expected_parent_pid) if sys.platform == "darwin" else process.wait()
    if return_code >= 0:
        return return_code

    child_signal = -return_code
    if child_signal not in {signal.SIGKILL, signal.SIGSTOP}:
        signal.signal(child_signal, signal.SIG_DFL)
    os.kill(os.getpid(), child_signal)
    return 128 + child_signal


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
