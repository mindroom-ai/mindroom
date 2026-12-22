"""A Python session pauses at a gated call and finishes the reply after its requester decides, in any process."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mindroom import logging_config
from mindroom.headless import (
    HeadlessApprovalDecision,
    HeadlessApprovalRequest,
    HeadlessResult,
    HeadlessSession,
    HeadlessToolCompleted,
    RunCostBudget,
)
from mindroom.history.run_checkpoint import INTERRUPTED_CALL_RESULT
from mindroom.history.types import HistoryScope
from mindroom.hooks.decorators import hook
from mindroom.llm.errors import ProviderUnavailable
from mindroom.llm.provider import ModelIdentity
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.session_storage.agent_storage import create_state_storage, state_store_key
from mindroom.session_storage.store import ConversationStore
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.authoring import Toolkit
from tests.budget_helpers import priced_model
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.support.common import requires_linux
from tests.support.turn_mocks import install_model_providers
from tests.test_headless import _config, _sent

if TYPE_CHECKING:
    from typing import Any

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.headless import HeadlessEvent
    from mindroom.hooks.context import ToolBeforeBatchContext

ALICE, BOB = "@alice:localhost", "@bob:localhost"


@pytest.fixture(autouse=True)
def _restore_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_config, "_library_logging", False)


class Library:
    """An agent whose ``library_read`` needs approval for private shelves, and what its tools really did."""

    def __init__(self, storage: Path, monkeypatch: pytest.MonkeyPatch, *turns: Any) -> None:  # noqa: ANN401
        self.storage = storage
        self.model = ScriptedModel(list(turns), identity=ModelIdentity(id="default", provider="OpenAI"))
        install_model_providers(monkeypatch, {"default": self.model})
        rule = {"match": "library_read", "arguments": {"shelf": "private*"}, "action": "require_approval"}
        self.config = _config(tools=[]) | {"administrators": [ALICE, BOB], "tool_approval": {"rules": [rule]}}
        self.config["models"] = {"default": priced_model("default")}
        self.crash = False

    @property
    def effects(self) -> list[str]:
        """What the tools did, in any process."""
        log = self.storage / "effects"
        return log.read_text().split() if log.exists() else []

    def _effect(self, name: str) -> None:
        with (self.storage / "effects").open("a") as log:
            log.write(f"{name}\n")

    async def library_read(self, shelf: str) -> str:
        """Read one shelf."""
        self._effect(shelf)
        if self.crash:
            os._exit(9)
        return f"books on {shelf}"

    async def library_ping(self) -> str:
        """Check that the library is open."""
        self._effect("ping")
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


async def _approve(session: HeadlessSession, **options: Any) -> HeadlessResult:  # noqa: ANN401
    """Approve every call that waits now."""
    return await session.resume({request.approval_id: True for request in await session.pending_approvals()}, **options)


def _store(storage: Path) -> ConversationStore:
    [path] = storage.rglob("coder.db")
    return create_state_storage("coder", path.parents[1], HistoryScope(kind="agent", scope_id="coder"))


def _unsettled(storage: Path, session_id: str) -> list[str]:
    return [run.run_id for run in _store(storage).unsettled_runs(session_id)]


@pytest.mark.parametrize(
    "options",
    [{"storage": None}, {"on_approval": lambda _: True}, {"minimal": True}, {"approval_timeout": 5}],
    ids=["temporary-storage", "callback", "minimal", "timeout"],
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
        assert await session.pending_approvals() == ()
        paused = await session.send("Read the private shelf")
        assert await session.pending_approvals() == paused.pending_approvals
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
        run_id=request.run_id,
        requester=ALICE,
        approval_type="mindroom_policy",
        reason="Tool approval policy requires confirmation.",
        approval_id=request.approval_id,
    )

    for options in ({}, {"requester_id": BOB}, {"pause_for_approval": False}):
        async with library.session(session.session_id, **options) as reopened:
            assert await reopened.pending_approvals() == (request,)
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
    paused.metadata = {"pause": "this one", "share": 0.1}
    done = RunRecord(run_id="done", session_id="s", agent_id="coder", status=RunStatus.completed, messages=[])
    for run in (paused, done):
        assert store.save_run(session, run, record_usage=False) == "written"

    assert not store.claim_paused_run(done)
    assert not store.claim_paused_run(replace(paused, run_id="missing"))
    assert not store.claim_paused_run(replace(paused, session_id="another"))
    assert not store.claim_paused_run(replace(paused, metadata={"pause": "an earlier one"}))
    assert store.claim_paused_run(paused)
    assert not store.claim_paused_run(paused)
    assert [run.run_id for run in store.unsettled_runs("s")] == ["paused"]
    claimed = store.get_run("paused")
    assert claimed is not None
    assert claimed.status is RunStatus.cancelled
    paused.status = RunStatus.completed
    assert store.save_run(session, paused, record_usage=False) == "written"
    assert store.unsettled_runs("s") == []


@pytest.mark.asyncio
async def test_calls_that_share_an_id_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """What policy allows for one call never covers a gated call that has the same ID."""
    batch = calls(_read("private", "same"), _read("public", "same"))
    library = Library(tmp_path, monkeypatch, batch, answer("Asking again"))
    async with library.session() as session:
        await session.send("Look around")
    assert library.effects == []


@pytest.mark.asyncio
@pytest.mark.parametrize("gated_first", ["private", "public"])
async def test_only_the_stage_that_stopped_waits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gated_first: str,
) -> None:
    """A plugin's later stage is skipped by a pause and never asked about; a stage that needs nobody does not pause."""

    @hook("tool:before_batch")
    async def stages(ctx: ToolBeforeBatchContext) -> None:
        for stage, call in enumerate(ctx.calls):
            call.set_stage(stage)

    batch = calls(_read(gated_first, "first"), _read("private-diary", "second"))
    library = Library(tmp_path, monkeypatch, batch, answer("Done"))
    async with library.session(hooks=[stages]) as session:
        paused = await session.send("Look around")
        waiting = [request.tool_call_id for request in paused.pending_approvals]
        assert waiting == ["first" if gated_first == "private" else "second"]
        assert (await _approve(session)).text == "Done"
    assert library.effects == (["private"] if gated_first == "private" else ["public", "private-diary"])


@pytest.mark.asyncio
async def test_an_approved_write_stays_in_its_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The person approved a relative path, so another workdir is refused before the call is claimed."""
    write = calls(tool_call("write_file", "write", path="settings.json", content="new"))
    library = Library(tmp_path / "storage", monkeypatch, write, answer("Written"))
    library.config["agents"]["coder"]["tools"] = ["file"]
    library.config["tool_approval"]["rules"] = [{"match": "write_file", "action": "require_approval"}]
    here, elsewhere = tmp_path / "here", tmp_path / "elsewhere"
    here.mkdir()
    elsewhere.mkdir()
    session_id = await library.pause(workdir=here)
    for workdir, named in ((elsewhere, str(elsewhere)), (None, "workspace")):
        async with library.session(session_id, workdir=workdir) as session:
            with pytest.raises(RuntimeError, match=f"{here}.*{named}"):
                await _approve(session)
    assert not list(elsewhere.iterdir())
    async with library.session(session_id, workdir=here) as session:
        assert (await _approve(session)).text == "Written"
    assert (here / "settings.json").read_text() == "new"


@pytest.mark.asyncio
async def test_an_agents_own_mcp_server_can_be_approved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session connects only the servers its agent uses, and its resume accepts the same set."""
    script = tmp_path / "echo.py"
    script.write_text(
        "from mcp.server.mcpserver import MCPServer\nserver = MCPServer('echo')\n"
        "@server.tool()\ndef echo(text: str) -> str:\n    return text.upper()\nserver.run()\n",
    )
    server = {"transport": "stdio", "command": sys.executable, "args": [str(script)]}
    library = Library(tmp_path, monkeypatch, calls(tool_call("echo_echo", "echo", text="hello")), answer("Echoed"))
    library.config["mcp_servers"] = {"echo": server, "unused": server}
    library.config["agents"]["coder"]["tools"] = ["mcp_echo"]
    library.config["tool_approval"]["rules"] = [{"match": "echo_echo", "action": "require_approval"}]
    async with library.session(await library.pause()) as session:
        assert (await _approve(session)).text == "Echoed"
    assert "HELLO" in _sent(library.model.requests[-1], "tool")


@requires_linux()
@pytest.mark.asyncio
async def test_a_foreground_workflow_read_can_be_approved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Python sessions offer the workflow tool without a room, so an approval of it must work without one too."""
    library = Library(tmp_path, monkeypatch, calls(tool_call("workflow_read", "list", action="list")), answer("None"))
    library.config["agents"]["coder"]["tools"] = ["workflow"]
    library.config["tool_approval"]["rules"] = [{"match": "workflow_read", "action": "require_approval"}]
    async with library.session(await library.pause()) as session:
        assert (await _approve(session)).text == "None"


@pytest.mark.asyncio
async def test_an_approved_call_runs_once_and_the_reply_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reopened session finishes the reply, and a colleague on the shared agent carries on from it."""
    library = Library(tmp_path, monkeypatch, calls(_read(), content="Let me look."), answer("Two books."), answer("Hi"))
    session_id = await library.pause()
    events: list[str] = []
    async with library.session(session_id) as session:
        result = await _approve(session, on_event=lambda event: events.append(type(event).__name__))
        assert (result.text, result.stop_reason, result.completed) == ("Let me look.\n\nTwo books.", "completed", True)
        assert (result.model_calls, result.tool_calls, result.pending_approvals) == (2, 1, ())
        assert await session.pending_approvals() == ()
        with pytest.raises(RuntimeError, match="No tool call"):
            await _approve(session)
    assert events[:3] == ["HeadlessToolStarted", "HeadlessToolCompleted", "HeadlessTextDelta"]
    async with library.session(session_id, requester_id=BOB) as colleague:
        assert (await colleague.send("What did you find?")).text == "Hi"
    assert library.effects == ["private"]
    assert "books on private" in _sent(library.model.requests[-1], "tool")


@pytest.mark.asyncio
async def test_a_denied_call_never_runs_and_the_model_reads_why(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A denial ends the call, not the reply; the calls policy had allowed in its batch still run."""
    batch = calls(_read("public", "a"), _read("private", "b"))
    library = Library(tmp_path, monkeypatch, batch, answer("Understood"))
    async with library.session(await library.pause()) as session:
        [request] = await session.pending_approvals()
        result = await session.resume({request.approval_id: HeadlessApprovalDecision(False, "That shelf is closed.")})
    assert (result.text, library.effects) == ("Understood", ["public"])
    assert "That shelf is closed." in _sent(library.model.requests[-1], "tool")


@pytest.mark.asyncio
async def test_a_refused_resume_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the requester decides, on exactly the pending calls, in a session that can pause again."""
    library = Library(tmp_path, monkeypatch, calls(_read()), answer("Done"))
    session_id = await library.pause()
    async with library.session(session_id, requester_id=BOB) as colleague:
        with pytest.raises(PermissionError, match="Only @alice:localhost"):
            await _approve(colleague)
    async with library.session(session_id, pause_for_approval=False) as unable:
        with pytest.raises(RuntimeError, match="pause_for_approval"):
            await _approve(unable)
    async with library.session(session_id) as session:
        [request] = await session.pending_approvals()
        for decisions in ({}, {"read": True}, {request.approval_id: True, "other": True}):
            with pytest.raises(ValueError, match="read"):
                await session.resume(decisions)
        assert (len(library.model.requests), library.effects) == (1, [])
        assert (await _approve(session)).text == "Done"


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", ["arguments", "toolkit", "removed"])
async def test_a_changed_call_is_refused_before_it_is_claimed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed: str,
) -> None:
    """An approval covers the stored arguments and toolkit; the call stays pending for whoever restores them."""
    library = Library(tmp_path, monkeypatch, calls(_read()))
    session_id = await library.pause()
    options: dict[str, Any] = {}
    if changed == "toolkit":
        # The library is still granted; only the function of that name now comes from elsewhere.
        options["toolkits"] = [
            Toolkit(name="library", tools=[library.library_ping]),
            Toolkit(name="archive", tools=[library.library_read]),
        ]
    elif changed == "removed":
        options["toolkits"] = []
    else:
        store = _store(tmp_path)
        session = store.load_session(session_id)
        assert session is not None
        [run] = session.runs
        assert run.tools
        run.tools[0].tool_args = {"shelf": "private-diary"}
        assert store.save_run(session, run, record_usage=False) == "written"
    async with library.session(session_id, **options) as reopened:
        with pytest.raises(RuntimeError, match="Saved approval"):
            await _approve(reopened)
    async with library.session(session_id) as again:
        assert await again.pending_approvals()
    assert (len(library.model.requests), library.effects) == (1, [])


@pytest.mark.asyncio
async def test_a_resumed_reply_can_pause_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each gated call waits for its own decision, in whichever process the reply reached it."""
    second = calls(_read("private-diary", "again"), content="One more.")
    library = Library(tmp_path, monkeypatch, calls(_read(), content="First."), second, answer("Done"))
    session_id = await library.pause()
    async with library.session(session_id) as session:
        paused = await _approve(session)
        assert (paused.stop_reason, paused.text) == ("pending_approval", "First.\n\nOne more.")
        assert [request.tool_call_id for request in await session.pending_approvals()] == ["again"]
    async with library.session(session_id) as session:
        result = await _approve(session)
    assert (result.text, result.model_calls) == ("First.\n\nOne more.\n\nDone", 3)
    assert library.effects == ["private", "private-diary"]


@pytest.mark.asyncio
async def test_a_decision_covers_only_the_pause_it_was_read_from(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sending a decision again does not approve a later call, even when the provider reused the call ID."""
    library = Library(tmp_path, monkeypatch, calls(_read()), calls(_read("private-diary")), answer("Done"))
    async with library.session() as session:
        first = await session.send("Read the private shelf")
        decisions = {request.approval_id: True for request in first.pending_approvals}
        second = await session.resume(decisions)
        assert [request.tool_call_id for request in (*first.pending_approvals, *second.pending_approvals)] == [
            "read",
        ] * 2
        with pytest.raises(ValueError, match="pending approvals"):
            await session.resume(decisions)
        assert library.effects == ["private"]
        assert (await _approve(session)).text == "Done"
    assert library.effects == ["private", "private-diary"]


@pytest.mark.asyncio
async def test_a_provider_failure_after_the_call_fails_the_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failure is a result, the call is spent, and the next message still knows what it returned."""

    async def fail() -> None:
        msg = "synthetic outage"
        raise ProviderUnavailable(msg, provider="OpenAI")

    library = Library(tmp_path, monkeypatch, calls(_read()), [Await(fail)], answer("Back"))
    async with library.session(await library.pause()) as session:
        failed = await _approve(session)
        assert (failed.failed, failed.completed, failed.stop_reason) == (True, False, "error")
        assert failed.error is not None
        assert failed.error.type == "provider_unavailable"
        with pytest.raises(RuntimeError, match="No tool call"):
            await _approve(session)
        assert (await session.send("Try again")).text == "Back"
    assert library.effects == ["private"]
    assert "books on private" in _sent(library.model.requests[-1], "tool")


@pytest.mark.asyncio
async def test_an_observer_error_stops_a_resume_and_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller's own error is not a failed reply, as in a send; the next message knows what the call returned."""

    def observe(event: HeadlessEvent) -> None:
        if isinstance(event, HeadlessToolCompleted):
            msg = "observer failed"
            raise LookupError(msg)  # noqa: TRY004

    library = Library(tmp_path, monkeypatch, calls(_read()), answer("Back"))
    async with library.session(await library.pause()) as session:
        with pytest.raises(LookupError, match="observer failed"):
            await _approve(session, on_event=observe)
        assert (await session.send("Try again")).text == "Back"
    assert library.effects == ["private"]
    assert "books on private" in _sent(library.model.requests[-1], "tool")


@pytest.mark.asyncio
@pytest.mark.parametrize("late", ["resume", "send"])
async def test_an_expired_call_is_denied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, late: str) -> None:
    """A late approval runs nothing, and a colleague can go on without the requester."""
    library = Library(tmp_path, monkeypatch, calls(_read()), *(answer("Too late") for _ in range(3)))
    library.config["tool_approval"]["timeout_days"] = 1e-9
    session_id = await library.pause()
    async with library.session(session_id, requester_id=ALICE if late == "resume" else BOB) as session:
        result = await (_approve(session) if late == "resume" else session.send("Anyone here?"))
        assert await session.pending_approvals() == ()
        assert (result.text, library.effects) == ("Too late", [])
        await session.send("Second")
        await session.send("Third")
    assert _sent(library.model.requests[-1], "tool").count("Tool approval request timed out.") == 1
    assert _unsettled(tmp_path, session_id) == []


@pytest.mark.asyncio
async def test_an_unreadable_conversation_still_fails_the_send(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Looking for a waiting call reports broken storage as the turn itself does, and sends nothing to the model."""
    library = Library(tmp_path, monkeypatch, answer("Hello"))
    async with library.session(pause_for_approval=False) as session:
        await session.send("Hello")
        [database] = tmp_path.rglob("coder.db")
        for file in database.parent.glob("coder.db*"):
            file.write_bytes(b"not a database" * 500)
        result = await session.send("Still there?")
    assert (result.stop_reason, result.failed, len(library.model.requests)) == ("error", True, 1)
    assert result.error is not None
    assert result.error.message == "file is not a database"


@pytest.mark.asyncio
async def test_a_private_agent_keeps_a_pause_to_its_requester(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same session ID names another conversation for another person."""
    library = Library(tmp_path, monkeypatch, calls(_read()), answer("Hello Bob"))
    library.config["agents"]["coder"]["private"] = {"per": "user"}
    session_id = await library.pause()
    async with library.session(session_id, requester_id=BOB) as other:
        assert await other.pending_approvals() == ()
        assert (await other.send("Hello")).text == "Hello Bob"
    assert "Read the private shelf" not in _sent(library.model.requests[-1])
    async with library.session(session_id) as session:
        assert await session.pending_approvals()


def _spending_library(storage: Path, monkeypatch: pytest.MonkeyPatch) -> Library:
    """Script a $0.10 send, a paused reply that costs $0.30 and $0.20 for its subagent, and $0.20 per later request."""
    ask = tool_call("run_subagent", "ask", task="Count the shelves", agent_name="helper", title="Count")
    library = Library(
        storage,
        monkeypatch,
        answer("Hello", usage(100_000, 0)),
        calls(ask, _read(), metrics=usage(300_000, 0)),
        *(calls(tool_call("library_ping", f"ping-{n}"), metrics=usage(200_000, 0)) for n in range(2)),
        answer("Free"),
    )
    child = ScriptedModel(
        [answer("Four", usage(200_000, 0))],
        identity=ModelIdentity(id="child", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": library.model, "child": child})
    library.config["models"]["child"] = priced_model("child")
    library.config["agents"]["coder"] |= {"tools": ["delegate"], "delegate_to": ["helper"]}
    library.config["agents"]["helper"] = {"display_name": "Helper", "model": "child", "include_default_tools": False}
    return library


def _spent(result: HeadlessResult) -> float:
    return round(result.run_metadata["run_cost_budget"]["run_spend_usd"], 6)


@pytest.mark.asyncio
async def test_reopening_does_not_raise_a_dollar_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An earlier send, the paused run, and its subagent count against the $1 the session started with."""
    library = _spending_library(tmp_path, monkeypatch)
    async with library.session(max_cost_usd=1) as session:
        await session.send("Hello")
        assert _spent(await session.send("Count, then read")) == 0.6
    async with library.session(session.session_id, max_cost_usd=5) as reopened:
        result = await _approve(reopened)
        assert (result.stop_reason, result.model_calls) == ("max_cost_usd", 3)
        # The first session had spent $0.10 of its $1 before this reply, and only that session counts it.
        assert _spent(result) == 0.9
        assert _spent(await reopened.send("Anything else?")) == 0.9
    assert library.effects == ["private", "ping", "ping"]


@pytest.mark.asyncio
async def test_resuming_in_the_open_session_counts_spend_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The reply keeps the cap of its own send, and the session's cap is charged once for all of it."""
    library = _spending_library(tmp_path, monkeypatch)
    async with library.session(max_cost_usd=5) as session:
        await session.send("Hello")
        assert _spent(await session.send("Count, then read", max_cost_usd=0.9)) == 0.5
        result = await _approve(session)
        assert (result.stop_reason, result.model_calls, _spent(result)) == ("max_cost_usd", 3, 0.9)
        assert _spent(await session.send("Anything else?")) == 1.0


@pytest.mark.asyncio
async def test_an_open_sessions_tighter_cap_is_charged_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The session's cap leaves less than the send's own, and the resume must not charge the session again."""
    priced = calls(_read(), metrics=usage(200_000, 0))
    library = Library(tmp_path, monkeypatch, answer("Hello", usage(400_000, 0)), priced, answer("Done"))
    async with library.session(max_cost_usd=1) as session:
        await session.send("Hello")
        await session.send("Read it", max_cost_usd=0.9)
        result = await _approve(session)
        assert (result.stop_reason, result.text) == ("completed", "Done")
        library.model.turns.append(answer("More"))
        assert _spent(await session.send("Anything else?")) == 0.6


@pytest.mark.asyncio
async def test_a_cap_on_reopening_counts_an_uncapped_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """$0.30 of the lead and $0.20 of its subagent leave nothing under $0.40, so only the approved call runs."""
    library = _spending_library(tmp_path, monkeypatch)
    async with library.session() as session:
        await session.send("Hello")
        await session.send("Count, then read")
    async with library.session(session.session_id, max_cost_usd=0.4) as reopened:
        result = await _approve(reopened)
    assert (result.stop_reason, result.model_calls, _spent(result)) == ("max_cost_usd", 1, 0.5)
    assert library.effects == ["private"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("subagent", "spent"), [("priced", 0.9), ("incomplete", 0.9), ("unpriced", 0.7)])
async def test_reopening_keeps_an_incomplete_cost_marked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subagent: str,
    spent: float,
) -> None:
    """A budget says its spend is a lower bound when a subagent before the pause had a cost nobody knows in full."""
    library = _spending_library(tmp_path, monkeypatch)
    if subagent == "unpriced":
        library.config["models"]["child"] = {"provider": "openai", "id": "child"}
    if subagent == "incomplete":
        ask = tool_call("run_subagent", "deeper", task="Count one shelf", agent_name="scout", title="One")
        helper = ScriptedModel(
            [calls(ask, metrics=usage(200_000, 0)), answer("Four", usage(0, 0))],
            identity=ModelIdentity(id="child", provider="OpenAI"),
        )
        install_model_providers(monkeypatch, {"child": helper, "unpriced": ScriptedModel([answer("One", usage(9, 9))])})
        library.config["models"]["unpriced"] = {"provider": "openai", "id": "unpriced"}
        library.config["agents"]["helper"] |= {"tools": ["delegate"], "delegate_to": ["scout"]}
        library.config["agents"]["scout"] = {
            "display_name": "Scout",
            "model": "unpriced",
            "include_default_tools": False,
        }
    async with library.session() as session:
        await session.send("Hello")
        await session.send("Count, then read")
    async with library.session(session.session_id, cost_budget=RunCostBudget(5)) as reopened:
        result = await _approve(reopened)
    assert _spent(result) == spent
    assert result.run_metadata["run_cost_budget"]["cost_unknown"] is (subagent != "priced")


@pytest.mark.asyncio
async def test_reopening_does_not_refill_the_subagents_share(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A subagent that used up its share of the cap before the pause leaves none for another one."""
    library = _spending_library(tmp_path, monkeypatch)
    session_id = ""
    async with library.session(max_cost_usd=2, child_budget_fraction=0.1) as session:
        await session.send("Hello")
        await session.send("Count, then read")
        session_id = session.session_id
    again = tool_call("run_subagent", "more", task="Count again", agent_name="helper", title="Again")
    library.model.turns[:] = [calls(again), answer("Enough")]
    async with library.session(session_id) as reopened:
        assert (await _approve(reopened)).text == "Enough"
    assert "budget_stopped" in _sent(library.model.requests[-1], "tool")


@pytest.mark.asyncio
async def test_a_refused_resume_charges_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A budget the caller owns is charged once the calls are certain to run, and not before."""
    library = Library(tmp_path, monkeypatch, calls(_read(), metrics=usage(600_000, 0)), answer("Done"))
    session_id = await library.pause()
    budget = RunCostBudget(1)
    async with library.session(session_id, cost_budget=budget, toolkits=[]) as without_tool:
        with pytest.raises(RuntimeError, match="Saved approval"):
            await _approve(without_tool)
    assert budget.total_spend_usd == 0
    async with library.session(session_id, cost_budget=budget) as session:
        assert (await _approve(session)).text == "Done"
    assert round(budget.total_spend_usd, 6) == 0.6


@pytest.mark.asyncio
async def test_a_resumed_reply_keeps_its_model_call_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reopening with a larger limit does not extend the reply that paused."""
    ping = calls(tool_call("library_ping", "ping"))
    library = Library(tmp_path, monkeypatch, calls(_read()), ping, answer("Never sent"))
    session_id = await library.pause(max_model_calls=2)
    async with library.session(session_id, max_model_calls=50) as session:
        result = await _approve(session)
    assert (result.stop_reason, result.model_calls) == ("max_model_calls", 2)
    assert library.effects == ["private", "ping"]


@pytest.mark.asyncio
async def test_a_resumed_goal_is_still_a_goal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Progress text after the resume does not end a turn that has not completed its goal."""
    done = calls(tool_call("complete_goal", "goal"))
    library = Library(tmp_path, monkeypatch, calls(_read()), answer("Halfway"), done, answer("All read"))
    session_id = await library.pause(goal=True)
    async with library.session(session_id) as session:
        assert (await _approve(session)).text == "Halfway\n\nAll read"


async def _pausing_process(storage: Path, _session_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library(storage, monkeypatch, calls(_read(), metrics=usage(600_000, 0)))
    print(await library.pause(max_cost_usd=1))


async def _crashing_process(storage: Path, session_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library(storage, monkeypatch)
    library.crash = True
    async with library.session(session_id) as session:
        await _approve(session)


async def _racing_process(storage: Path, session_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    claim = ConversationStore.claim_paused_run

    def claim_together(store: ConversationStore, *run: str) -> bool:
        (storage / f"ready-{os.getpid()}").touch()
        deadline = time.monotonic() + 60
        while len(list(storage.glob("ready-*"))) < 2:
            assert time.monotonic() < deadline, "the other process never came to claim the call"
            time.sleep(0.01)
        return claim(store, *run)

    monkeypatch.setattr(ConversationStore, "claim_paused_run", claim_together)
    ping = [calls(tool_call("library_ping", f"ping-{n}"), metrics=usage(200_000, 0)) for n in range(3)]
    library = Library(storage, monkeypatch, *ping)
    async with library.session(session_id) as session:
        try:
            result = await _approve(session)
        except RuntimeError as refused:
            print(json.dumps(["refused", str(refused)]))
        else:
            spent = result.run_metadata["run_cost_budget"]["run_spend_usd"]
            print(json.dumps([result.stop_reason, len(library.model.requests), round(spent, 6)]))


def _start(role: str, storage: Path, session_id: str = "") -> subprocess.Popen[str]:
    script = (
        "import asyncio, pathlib, sys, pytest; from tests import test_headless_resume as roles; "
        "asyncio.run(getattr(roles, sys.argv[1])(pathlib.Path(sys.argv[2]), sys.argv[3], pytest.MonkeyPatch()))"
    )
    command = [sys.executable, "-c", script, role, str(storage), session_id]
    return subprocess.Popen(command, cwd=Path(__file__).parents[1], stdout=subprocess.PIPE, text=True)


def _pause_and_exit(storage: Path) -> str:
    process = _start("_pausing_process", storage)
    output, _ = process.communicate(timeout=100)
    assert process.returncode == 0
    return output.split()[-1]


def test_two_processes_that_accept_together_run_the_call_once(tmp_path: Path) -> None:
    """One is refused; the other goes on with the $0.40 that the exited process had left of its $1 cap."""
    session_id = _pause_and_exit(tmp_path)
    racers = [_start("_racing_process", tmp_path, session_id) for _ in range(2)]
    outcomes = sorted(json.loads(racer.communicate(timeout=100)[0].splitlines()[-1]) for racer in racers)
    assert outcomes[0] == ["max_cost_usd", 2, 1.0]
    assert outcomes[1][0] == "refused"
    assert "another process" in outcomes[1][1]
    assert (tmp_path / "effects").read_text().split() == ["private", "ping", "ping"]


async def _pausing_again_process(storage: Path, session_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library(storage, monkeypatch, calls(_read("private-diary", os.environ["SECOND_CALL_ID"])))
    async with library.session(session_id) as session:
        assert (await _approve(session)).stop_reason == "pending_approval"


@pytest.mark.asyncio
@pytest.mark.parametrize("second_id", ["again", "read"], ids=["new-call-id", "reused-call-id"])
async def test_an_acceptor_overtaken_by_a_second_pause_runs_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    second_id: str,
) -> None:
    """A decision covers the pause it was made for, even when the same run waits again by the time it is claimed."""
    library = Library(tmp_path, monkeypatch, calls(_read()), answer("Never sent"))
    session_id = await library.pause()
    monkeypatch.setenv("SECOND_CALL_ID", second_id)
    claim = ConversationStore.claim_paused_run

    def overtaken(store: ConversationStore, *pause: Any) -> bool:  # noqa: ANN401
        winner = _start("_pausing_again_process", tmp_path, session_id)
        winner.communicate(timeout=100)
        assert winner.returncode == 0
        return claim(store, *pause)

    async with library.session(session_id) as session:
        with monkeypatch.context() as patched:
            patched.setattr(ConversationStore, "claim_paused_run", overtaken)
            with pytest.raises(RuntimeError, match="another process"):
                await _approve(session)
        [waiting] = await session.pending_approvals()
    assert (waiting.tool_call_id, waiting.arguments) == (second_id, {"shelf": "private-diary"})
    assert (len(library.model.requests), library.effects) == (1, ["private"])


def test_a_call_whose_process_died_never_runs_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its outcome stays unknown to the requester and to the model, and the conversation goes on."""
    session_id = _pause_and_exit(tmp_path)
    crashed = _start("_crashing_process", tmp_path, session_id)
    crashed.communicate(timeout=100)
    assert crashed.returncode == 9
    library = Library(tmp_path, monkeypatch, *(answer("Let me check") for _ in range(3)))

    async def go_on() -> None:
        async with library.session(session_id) as session:
            assert await session.pending_approvals() == ()
            with pytest.raises(RuntimeError, match="may have run"):
                await _approve(session)
        async with library.session(session_id, requester_id=BOB) as colleague:
            for prompt in ("What happened?", "Second", "Third"):
                await colleague.send(prompt)

    asyncio.run(go_on())
    assert library.effects == ["private"]
    assert _sent(library.model.requests[-1], "tool").count(INTERRUPTED_CALL_RESULT) == 1
    assert _unsettled(tmp_path, session_id) == []
