"""Keep each integration test's real SDK process pool and credentials isolated."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest_asyncio

from mindroom.providers.github_copilot.session import SESSIONS

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@pytest_asyncio.fixture(autouse=True)
async def _close_processes() -> AsyncIterator[None]:
    yield
    await SESSIONS.close_all()
    assert not SESSIONS.live
    assert not SESSIONS.resting
