"""Read sshd's banner through the worker Service from a pod with the gateway's chart labels."""

from __future__ import annotations

import os
import socket
import time
from urllib.parse import urlsplit

_PRIMARY_TIMEOUT_SECONDS = 900.0
_PRIMARY_ATTEMPT_TIMEOUT_SECONDS = 5.0
_PRIMARY_RETRY_INTERVAL_SECONDS = 1.0
# Leave time for the banner before the probe's 30-second socket timeout.
_WORKER_TIMEOUT_SECONDS = 20.0
_WORKER_ATTEMPT_TIMEOUT_SECONDS = 5.0
_WORKER_RETRY_INTERVAL_SECONDS = 0.5


def _dial(
    host: str,
    port: int,
    timeout_seconds: float,
    *,
    attempt_timeout: float,
    retry_interval: float,
) -> socket.socket:
    deadline = time.monotonic() + timeout_seconds
    remaining = max(timeout_seconds, 0.1)  # Always try once, even with no retry budget.
    while True:
        try:
            return socket.create_connection((host, port), timeout=min(attempt_timeout, remaining))
        except OSError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(retry_interval, remaining))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise


def main() -> None:
    """Wait for the primary to hand off an already-ready SSH endpoint."""
    primary = urlsplit(os.environ["TAILNET_SSH_PRIMARY_URL"])
    assert primary.hostname
    assert primary.port
    probe = _dial(
        primary.hostname,
        primary.port,
        _PRIMARY_TIMEOUT_SECONDS,
        attempt_timeout=_PRIMARY_ATTEMPT_TIMEOUT_SECONDS,
        retry_interval=_PRIMARY_RETRY_INTERVAL_SECONDS,
    )
    with probe, probe.makefile("rb") as request:
        host, port = request.readline().decode().split()
        sshd = _dial(
            host,
            int(port),
            _WORKER_TIMEOUT_SECONDS,
            attempt_timeout=_WORKER_ATTEMPT_TIMEOUT_SECONDS,
            retry_interval=_WORKER_RETRY_INTERVAL_SECONDS,
        )
        sshd.settimeout(_WORKER_ATTEMPT_TIMEOUT_SECONDS)
        with sshd, sshd.makefile("rb") as stream:
            probe.sendall(stream.read(8))


if __name__ == "__main__":
    main()
