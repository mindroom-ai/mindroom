"""Sandbox worker fixtures."""

from dataclasses import asdict

import httpx
import pytest


@pytest.fixture
def current_static_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer the static sandbox runner's health probe as a runner of this release, for tests that fake no runner."""
    from mindroom.workers.backends import static_runner  # noqa: PLC0415
    from mindroom.workers.compatibility import worker_health_payload  # noqa: PLC0415

    def current(runner_root: str) -> httpx.Response:
        return httpx.Response(
            200,
            json=asdict(worker_health_payload(mindroom_version="test")),
            request=httpx.Request("GET", f"{runner_root}/healthz"),
        )

    monkeypatch.setattr(static_runner, "_read_runner_health", current)
