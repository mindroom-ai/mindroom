"""A Python session pauses at a gated call and finishes the reply after its requester decides, in any process."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.session_storage.agent_storage import create_state_storage, state_store_key
from mindroom.session_storage.store import ConversationStore
from mindroom.session_storage.types import ConversationSession

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase


def test_a_paused_run_is_claimed_once(tmp_path: Path, conversation_database: ResolvedStoreDatabase) -> None:
    """Only one claim of a paused run wins, and the run can still store how its resume ended."""
    scope = HistoryScope(kind="agent", scope_id="coder")
    if conversation_database.backend == "sqlite":
        store = create_state_storage("coder", tmp_path, scope)
    else:
        path, key = tmp_path / "sessions/coder.db", state_store_key("coder", scope)
        store = ConversationStore.from_database(path, conversation_database, key)
    session = ConversationSession(session_id="s", kind="agent", owner_id="coder")
    paused = RunRecord(run_id="paused", session_id="s", agent_id="coder", status=RunStatus.paused, messages=[])
    done = RunRecord(run_id="done", session_id="s", agent_id="coder", status=RunStatus.completed, messages=[])
    for run in (paused, done):
        assert store.save_run(session, run, record_usage=False) == "written"

    assert not store.claim_paused_run("s", "done")
    assert not store.claim_paused_run("s", "missing")
    assert not store.claim_paused_run("another", "paused")
    assert store.claim_paused_run("s", "paused")
    assert not store.claim_paused_run("s", "paused")
    claimed = store.get_run("paused")
    assert claimed is not None
    assert claimed.status is RunStatus.cancelled
    paused.status = RunStatus.completed
    assert store.save_run(session, paused, record_usage=False) == "written"
