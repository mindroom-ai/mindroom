"""Thread summary, command targeting, and team turn fixtures."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.thread_summary.schedule import _ThreadSummaryBaselines
    from tests.team_turn_helpers import ProbeToolkit


@pytest.fixture
def isolated_prompt_cache_refreshes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the test an empty refresh ledger and its matching lookup indexes."""
    from mindroom.llm import prompt_cache  # noqa: PLC0415 - avoid loading the cache ledger until needed

    monkeypatch.setattr(prompt_cache, "_REFRESHES", OrderedDict())
    monkeypatch.setattr(prompt_cache, "_BY_REQUEST", {})
    monkeypatch.setattr(prompt_cache, "_BY_SESSION", {})


@pytest.fixture
def thread_summary_baselines(monkeypatch: pytest.MonkeyPatch) -> _ThreadSummaryBaselines:
    """Give the test its own process-wide thread-summary baselines and locks."""
    from tests.support import turn_inputs  # noqa: PLC0415

    return turn_inputs.fresh_thread_summary_baselines(monkeypatch)


@pytest.fixture
def commands_aimed_at_bot_under_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """Aim every command at the bot under test, whatever its entity.

    Whom a command is aimed at is `TurnPolicy.aims_command_at_me`'s own test; these tests are about what running one does.
    """
    from mindroom.turn_policy import TurnPolicy  # noqa: PLC0415

    monkeypatch.setattr(TurnPolicy, "aims_command_at_me", AsyncMock(return_value=True))


@pytest.fixture
def squad_probe() -> Iterator[type[ProbeToolkit]]:
    """Register the probe toolkit the team suites' ``squad`` members offer, with cleared records, for the test."""
    from tests.team_turn_helpers import registered_probe  # noqa: PLC0415 - team test helpers are only needed here

    with registered_probe() as toolkit:
        yield toolkit
