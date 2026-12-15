"""Detached FIFO reader for Docker daemons that cannot share the owner's kernel."""

from __future__ import annotations

import os
import selectors
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from io import FileIO


def _owner_at_eof(owner_fd: int) -> bool:
    try:
        return os.read(owner_fd, 1) == b""
    except BlockingIOError:
        return False


def _wait_for_owner(owner_fd: int, creator: FileIO, ready_fd: int, startup_timeout: float) -> bytes:
    """Return the creator status once the owner dies, or exit early for a loser."""
    with selectors.DefaultSelector() as selector:
        selector.register(owner_fd, selectors.EVENT_READ)
        selector.register(creator, selectors.EVENT_READ)
        os.write(ready_fd, b"1")
        os.close(ready_fd)
        status = b""
        deadline = None
        # On macOS 27, neither kqueue nor poll wakes when the last FIFO
        # writer closes, even though a nonblocking read then returns EOF.
        timeout = 0.25 if sys.platform == "darwin" else None
        while True:
            # Check before waiting too: the owner may have died before open.
            if deadline is None and _owner_at_eof(owner_fd):
                selector.unregister(owner_fd)
                deadline = time.monotonic() + startup_timeout
            if deadline is not None:
                timeout = deadline - time.monotonic()
                if creator.closed or timeout <= 0:
                    return status
            for key, _ in selector.select(timeout):
                if key.fileobj is creator:
                    status = creator.read(1)
                    selector.unregister(creator)
                    creator.close()
                    if status == b"0":
                        return status


def _remove_if_owned(docker: str, container: str, run_id: str) -> bool:
    inspect = subprocess.run(
        [
            docker,
            "container",
            "inspect",
            "--format",
            '{{.Id}}\t{{index .Config.Labels "mindroom.pytest.run"}}',
            container,
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=5,
    )
    if inspect.returncode and "No such container" in inspect.stderr:
        return False
    inspect.check_returncode()
    container_id, _, label = inspect.stdout.rstrip("\n").partition("\t")
    if container_id and label == run_id:
        # Remove the verified ID, not a name that might have been reused.
        removed = subprocess.run(
            [docker, "rm", "-f", "-v", container_id],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if "No such container" not in removed.stderr:
            removed.check_returncode()
    return True


def _main() -> int:
    pipe_path, docker, container, run_id, ready, creator, startup_timeout = sys.argv[1:]
    pipe = Path(pipe_path)
    ready_fd = int(ready)
    try:
        owner_fd = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        os.write(ready_fd, b"0")
        os.close(ready_fd)
        return 1
    with os.fdopen(owner_fd, "rb", buffering=0), os.fdopen(int(creator), "rb", buffering=0) as creator_pipe:
        status = _wait_for_owner(owner_fd, creator_pipe, ready_fd, float(startup_timeout))
    if status == b"0":
        return 0
    try:
        # Losing the creator before it reported success does not mean the
        # daemon abandoned an in-flight create. Give it time to register.
        deadline = time.monotonic() + 5
        while not _remove_if_owned(docker, container, run_id) and status != b"1" and time.monotonic() < deadline:
            time.sleep(0.2)
    finally:
        shutil.rmtree(pipe.parent, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(_main())
