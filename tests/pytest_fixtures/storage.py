"""Agent and team conversation store fixtures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.session_storage.store import ConversationStore


@pytest.fixture
def store(tmp_path: Path) -> ConversationStore:
    """Open the conversation database ``code`` under ``tmp_path`` as production opens one, with every table."""
    from mindroom.history.types import HistoryScope  # noqa: PLC0415
    from mindroom.session_storage.agent_storage import create_state_storage  # noqa: PLC0415

    return create_state_storage("code", tmp_path, HistoryScope(kind="agent", scope_id="code"))


@pytest.fixture
def team_store(tmp_path: Path) -> ConversationStore:
    """Open team ``crew``'s conversation database, named ``code`` as ``store``'s is, so tests query the same tables."""
    from mindroom.history.types import HistoryScope  # noqa: PLC0415
    from mindroom.session_storage.agent_storage import create_state_storage  # noqa: PLC0415

    return create_state_storage("code", tmp_path / "team", HistoryScope(kind="team", scope_id="crew"))
