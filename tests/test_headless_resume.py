"""A Python session pauses at a gated call and finishes the reply after its requester decides, in any process."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mindroom import logging_config
from mindroom.headless import HeadlessApprovalRequest, HeadlessSession
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.session_storage.agent_storage import create_state_storage, state_store_key
from mindroom.session_storage.store import ConversationStore
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.authoring import Toolkit
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.support.turn_mocks import install_model_providers
from tests.test_headless import _config, _sent

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from mindroom.config.database import ResolvedStoreDatabase

ALICE, BOB = "@alice:localhost", "@bob:localhost"


@pytest.fixture(autouse=True)
def _restore_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_config, "_library_logging", False)


class Library:
    """An agent whose ``library_read`` needs approval for private shelves, and what its tools really did."""

    def __init__(self, storage: Path, monkeypatch: pytest.MonkeyPatch, *turns: Any) -> None:  # noqa: ANN401
        self.storage = storage
        self.model = ScriptedModel(list(turns))
        self.effects: list[str] = []
        install_model_providers(monkeypatch, {"default": self.model})
        rule = {"match": "library_read", "arguments": {"shelf": "private*"}, "action": "require_approval"}
        self.config = _config(tools=[]) | {"administrators": [ALICE, BOB], "tool_approval": {"rules": [rule]}}

    async def library_read(self, shelf: str) -> str:
        """Read one shelf."""
        self.effects.append(shelf)
        return f"books on {shelf}"

    async def library_ping(self) -> str:
        """Check that the library is open."""
        self.effects.append("ping")
        return "open"

    def session(self, session_id: str | None = None, **options: Any) -> HeadlessSession:  # noqa: ANN401
        """Open the conversation as another process would: from storage and its ID alone."""
        toolkits = [Toolkit(name="library", tools=[self.library_read, self.library_ping])]
        options = {"toolkits": toolkits, "pause_for_approval": True, "requester_id": ALICE, **options}
        return HeadlessSession(self.config, agent="coder", storage=self.storage, session_id=session_id, **options)

    async def pause(self, **options: Any) -> str:  # noqa: ANN401
        """Send a prompt that stops at a gated call, close the session, and return its ID."""
        async with self.session(**options) as session:
            assert (await session.send("Read the private shelf")).stop_reason == "pending_approval"
            return session.session_id


def _read(shelf: str = "private", call_id: str = "read") -> dict[str, Any]:
    return tool_call("library_read", call_id, shelf=shelf)


@pytest.mark.parametrize(
    "options",
    [{"storage": None}, {"on_approval": lambda _: True}, {"minimal": True}],
    ids=["temporary-storage", "callback", "minimal"],
)
def test_pausing_refuses_options_it_cannot_serve(tmp_path: Path, options: dict[str, Any]) -> None:
    """A session that could not be reopened, or that decides otherwise, fails at construction."""
    options = {"storage": tmp_path, **options}
    with pytest.raises(ValueError, match="pause_for_approval"):
        HeadlessSession(_config(), agent="coder", pause_for_approval=True, **options)


@pytest.mark.asyncio
async def test_a_paused_reply_waits_in_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The call has not run, any later process can list it, and nobody can talk past it."""
    library = Library(tmp_path, monkeypatch, calls(_read(), content="Let me look."), answer("Never sent"))
    async with library.session() as session:
        assert session.pending_approvals() == ()
        paused = await session.send("Read the private shelf")
        assert session.pending_approvals() == paused.pending_approvals
    assert (paused.stop_reason, paused.completed, paused.failed) == ("pending_approval", False, False)
    assert (paused.text, paused.model_calls) == ("Let me look.", 1)
    (request,) = paused.pending_approvals
    assert request == HeadlessApprovalRequest(
        tool_call_id="read",
        tool_name="library_read",
        toolkit_name="library",
        arguments={"shelf": "private"},
        agent="coder",
        session_id=session.session_id,
        run_id=paused.run_metadata["io.mindroom.ai_run"]["run_id"],
        requester=ALICE,
        approval_type="mindroom_policy",
        reason="Tool approval policy requires confirmation.",
    )

    for options in ({}, {"requester_id": BOB}, {"pause_for_approval": False}):
        async with library.session(session.session_id, **options) as reopened:
            if "pause_for_approval" not in options:
                assert reopened.pending_approvals() == (request,)
            with pytest.raises(RuntimeError, match=r"library_read.*@alice:localhost"):
                await reopened.send("Never mind")
    assert (len(library.model.requests), library.effects) == (1, [])


@pytest.mark.asyncio
async def test_only_calls_that_need_a_person_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """As in a room, an ungated call runs before the pause and one policy allows waits with the batch, unasked."""
    batch = calls(_read("public", "a"), _read("private", "b"), tool_call("library_ping", "c"))
    library = Library(tmp_path, monkeypatch, calls(_read("public")), batch)
    async with library.session() as session:
        paused = await session.send("Look around")
    assert library.effects == ["public", "ping"]
    assert [request.tool_call_id for request in paused.pending_approvals] == ["b"]
    assert "books on public" in _sent(library.model.requests[-1], "tool")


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
