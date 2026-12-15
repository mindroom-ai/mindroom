"""Launch and reap disposable Postgres for Docker daemons outside the owner's kernel."""

from __future__ import annotations

import json
import os
import selectors
import shutil
import subprocess
import sys
from contextlib import suppress
from pathlib import Path


def _owner_at_eof(owner_fd: int) -> bool:
    try:
        return os.read(owner_fd, 1) == b""
    except BlockingIOError:
        return False


def _wait_for_owner_eof(owner_fd: int) -> None:
    with selectors.DefaultSelector() as selector:
        selector.register(owner_fd, selectors.EVENT_READ)
        # Darwin can miss the last writer closing, even though read sees EOF.
        timeout = 0.25 if sys.platform == "darwin" else None
        while not _owner_at_eof(owner_fd):
            selector.select(timeout)


def _report_result(result_fd: int, result: subprocess.CompletedProcess[str]) -> None:
    # The caller may have been killed while Docker was starting the server.
    with suppress(OSError), os.fdopen(result_fd, "w", encoding="utf-8") as stream:
        json.dump({"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}, stream)


def _launch(pipe: Path, result_fd: int, timeout: float, command: list[str]) -> int:
    try:
        owner_fd = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        os.close(result_fd)
        return 1
    with os.fdopen(owner_fd, "rb"):
        if _owner_at_eof(owner_fd):
            _report_result(result_fd, subprocess.CompletedProcess(command, 1, "", "Postgres test owner already exited"))
            shutil.rmtree(pipe.parent, ignore_errors=True)
            return 0
        # Only the detached watcher starts Docker. It can wait for the actual
        # result after SIGKILL and never tries to remove a container mid-start.
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        _report_result(result_fd, result)
        if result.returncode != 0:
            return 0  # A conflict loser owns neither the container nor the FIFO.
        try:
            _wait_for_owner_eof(owner_fd)
            removed = subprocess.run(
                [command[0], "rm", "-f", "-v", result.stdout.strip()],
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if "No such container" not in removed.stderr:
                removed.check_returncode()
        finally:
            shutil.rmtree(pipe.parent, ignore_errors=True)
    return 0


def _main() -> int:
    # Popen started a fresh session. Fork from this single-threaded process
    # so pytest can reap its child immediately, even inside pytest.main().
    if os.fork() > 0:
        os._exit(0)
    pipe, result_fd, timeout, *command = sys.argv[1:]
    return _launch(Path(pipe), int(result_fd), float(timeout), command)


if __name__ == "__main__":
    sys.exit(_main())
