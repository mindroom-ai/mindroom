"""Minimal Bash's provider batch is saved before its shell can run."""

# ruff: noqa: D103
from __future__ import annotations

import asyncio
import sqlite3
import sys
import threading
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest

from mindroom.agent_cli.bash import minimal_bash_toolkit
from mindroom.agent_cli.checkpoint import BatchCheckpoint
from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.agent_cli.session import CliTurnOwner
from mindroom.agent_cli.shell_contract import AgentCliShellEnv
from mindroom.agent_loop.tools import _NO_OUTPUT_TEXT, PlannedCall
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost
from mindroom.history.run_checkpoint import INTERRUPTED_CALL_RESULT, recover_interrupted_run
from mindroom.history.run_visibility import is_model_history_visible_run
from mindroom.llm.media import Audio, Image
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.run_metadata_keys import SUBAGENT_COST_RUN_METADATA_KEY
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.session_storage.store import ConversationStore, persist_to, write_with_session_state
from mindroom.session_storage.types import ConversationSession, session_state_snapshot
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.tool_function import ToolOutcome
from tests.minimal_agent_fixtures import checkpoint_loop_state, cli_window
from tests.support.sessions import seed_session_state, stored_session_state
from tests.support.turn_inputs import live_turn_tools_for_test
from tests.test_agent_tool_calls import _catalog, _function, _toolkit

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.runs import AnyRunRecord, RunRequirement
    from mindroom.response_turn import PausedAttempt
    from mindroom.session_storage.store import SaveOutcome
    from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog


def _assistant(*call_ids: str, content: str | None = None) -> Message:
    return Message(
        role="assistant",
        content=content,
        tool_calls=[
            {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": '{"command":"work"}'}}
            for call_id in call_ids
        ],
        provider_data={"signature": "real-provider-data"},
    )


async def _capture(
    checkpoint: BatchCheckpoint,
    record: RunRecord,
    messages: list[Message],
    *,
    staged: Message | None = None,
) -> None:
    """Capture the batch the last assistant message requests, as the loop does before it runs any call."""
    bash = minimal_bash_toolkit().functions[0]
    planned = [
        PlannedCall(
            function=bash,
            execution=ToolExecution(tool_call_id=call["id"], tool_name="bash", tool_args={"command": "work"}),
        )
        for call in messages[-1].tool_calls or ()
    ]
    state = checkpoint_loop_state(messages, checkpoint.catalog.run, record)
    if staged is not None:
        state.staged_message_ids.add(staged.id)
    await checkpoint.capture(state, planned)


async def _stored_catalog(tmp_path: Path) -> PreparedAgentToolCatalog:
    catalog = await _catalog(tmp_path, [])
    catalog.store = create_agent_state_storage("helper", tmp_path)
    return catalog


def _record() -> RunRecord:
    return RunRecord(run_id="run", session_id="session", agent_id="helper", status=RunStatus.running)


@pytest.mark.asyncio
async def test_checkpoint_captures_exact_batch_and_propagates_storage_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = await _stored_catalog(tmp_path)
    checkpoint = BatchCheckpoint(catalog)
    record = _record()
    assistant = _assistant("bash-1", "bash-2", content="working")
    assert assistant.tool_calls is not None
    provider_tags = ["original"]
    image_metadata = {"tags": ["original"]}
    text_block = {"type": "text", "text": "attached input"}
    assistant.provider_data = {"opaque": provider_tags}
    assistant.metrics.duration = 1.0
    media = Message(
        role="user",
        content=[text_block],
        images=[Image(content=b"input image", mime_type="image/png", metadata=image_metadata)],
    )
    prompt = Message(role="user", content="do work with enrichment", history_content="do work")
    unsent = Message(role="user", content="staged input")
    messages = [
        Message(role="user", content="already stored", from_history=True),
        Message(role="user", content="standing instructions", ephemeral=True),
        prompt,
        media,
        unsent,
        assistant,
    ]
    with pytest.raises(ValueError, match="captured"):
        await checkpoint.persist("bash-1")
    await _capture(checkpoint, record, messages, staged=unsent)
    original = deepcopy([prompt.for_history(), media, assistant])
    provider_tags.append("mutated")
    image_metadata["tags"].append("mutated")
    text_block["text"] = "mutated"
    assistant.metrics.duration = 2.0
    assistant.tool_calls[0]["function"]["arguments"] = "{}"
    assistant.content = "mutated after capture"
    await checkpoint.persist("bash-1")
    assert catalog.store is not None
    saved = catalog.store.get_run("run")
    assert isinstance(saved, RunRecord)
    assert [item.to_dict() for item in saved.messages] == [item.to_dict() for item in original]
    assert [(tool.tool_call_id, tool.tool_args) for tool in saved.tools or ()] == [
        ("bash-1", {"command": "work"}),
        ("bash-2", {"command": "work"}),
    ]
    # A crash before the run's own terminal save must not replay the unanswered Bash call.
    assert not is_model_history_visible_run(saved)
    assert record.status is RunStatus.running
    assert record.messages == []
    await checkpoint.persist("bash-2")

    def fail(*_args: object, **_kwargs: object) -> None:
        msg = "injected database failure"
        raise OSError(msg)

    monkeypatch.setattr(ConversationStore, "save_run", fail)
    await _capture(checkpoint, record, messages)
    with pytest.raises(OSError, match="injected"):
        await checkpoint.persist("bash-1")


@pytest.mark.asyncio
async def test_a_checkpoint_keeps_the_batch_s_calls_in_call_order(tmp_path: Path) -> None:
    """A refused call between two Bash calls keeps its place in the saved record, as the loop recorded the batch."""
    catalog = await _stored_catalog(tmp_path)
    checkpoint = BatchCheckpoint(catalog)
    record = _record()
    record.tools = [
        ToolExecution(tool_call_id="bash-1", tool_name="bash", tool_args={"command": "work"}),
        ToolExecution(tool_call_id="bad-1", tool_name="missing", is_error=True, result="not offered"),
        ToolExecution(tool_call_id="bash-2", tool_name="bash", tool_args={"command": "work"}),
    ]
    await _capture(checkpoint, record, [Message(role="user", content="do work"), _assistant("bash-1", "bash-2")])

    await checkpoint.persist("bash-1")

    assert catalog.store is not None
    saved = catalog.store.get_run("run")
    assert isinstance(saved, RunRecord)
    assert [(tool.tool_call_id, tool.is_error) for tool in saved.tools or ()] == [
        ("bash-1", None),
        ("bad-1", True),
        ("bash-2", None),
    ]


@pytest.mark.asyncio
async def test_the_turns_session_holds_the_checkpoint_as_stored(tmp_path: Path) -> None:
    """A checkpoint saves through the turn's own session, which then holds the saved run as a load would."""
    catalog = await _stored_catalog(tmp_path)
    checkpoint = BatchCheckpoint(catalog)
    await _capture(checkpoint, _record(), [_assistant("bash-1")])

    await checkpoint.persist("bash-1")

    assert catalog.store is not None
    stored = catalog.store.load_session("session")
    assert stored is not None
    assert [(run.run_id, run.status) for run in catalog.session.runs] == [("run", RunStatus.cancelled)]
    assert [run.to_dict() for run in catalog.session.runs] == [run.to_dict() for run in stored.runs]


@pytest.mark.asyncio
async def test_an_approval_checkpoint_keeps_what_the_turn_s_subagents_cost(tmp_path: Path) -> None:
    """A recovered approval resumes the checkpoint, so it holds what the turn's subagents cost, and a later save keeps it."""
    catalog = await _stored_catalog(tmp_path)
    checkpoint = BatchCheckpoint(catalog)
    await _capture(checkpoint, _record(), [_assistant("bash-1")])
    with receiving_subagent_cost(SubagentCost({"child": 0.0022})):
        await checkpoint.persist_approval("bash-1")
    assert catalog.store is not None
    saved = catalog.store.get_run("run")
    assert saved is not None
    assert (saved.metadata or {}).get(SUBAGENT_COST_RUN_METADATA_KEY) == 0.0022

    # A save in a context that received nothing, as recovery's, leaves the stored cost.
    await checkpoint.persist("bash-1", refresh=True)
    saved = catalog.store.get_run("run")
    assert saved is not None
    assert (saved.metadata or {}).get(SUBAGENT_COST_RUN_METADATA_KEY) == 0.0022


@pytest.mark.asyncio
async def test_approval_checkpoint_refreshes_mutable_session_state(tmp_path: Path) -> None:
    catalog = await _stored_catalog(tmp_path)
    checkpoint = BatchCheckpoint(catalog)
    await _capture(checkpoint, _record(), [_assistant("bash-1")])
    await checkpoint.persist("bash-1")
    catalog.run.session_state["before_approval"] = "kept"
    await checkpoint.persist_approval("bash-1")
    assert catalog.store is not None
    assert stored_session_state(catalog.store, "session")["before_approval"] == "kept"
    saved = catalog.store.get_run("run")
    assert saved is not None
    assert saved.messages[0].tool_calls[0]["id"] == "bash-1"


@pytest.mark.asyncio
async def test_a_checkpoint_and_the_state_its_calls_ran_with_are_stored_together_or_neither(tmp_path: Path) -> None:
    """A checkpoint the database refuses leaves the session state as it was, so a restart finds no state without it."""
    catalog = await _stored_catalog(tmp_path)
    checkpoint = BatchCheckpoint(catalog)
    await _capture(checkpoint, _record(), [_assistant("bash-1")])
    await checkpoint.persist("bash-1")
    store = catalog.store
    assert store is not None
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            f"CREATE TRIGGER refuse_run BEFORE UPDATE ON {store.names.log_runs} BEGIN SELECT RAISE(ABORT, 'run refused'); END",
        )
    catalog.run.session_state["before_approval"] = "kept"

    with pytest.raises(sqlite3.IntegrityError, match="run refused"):
        await checkpoint.persist_approval("bash-1")

    assert stored_session_state(store, "session") == {}
    assert catalog.session.stored_session_state == {}


@pytest.mark.asyncio
async def test_the_terminal_save_restores_a_session_state_a_checkpoint_stored_changed(tmp_path: Path) -> None:
    """A state one Bash call changes and the next restores is stored restored, though a checkpoint stored the change."""
    catalog = await _stored_catalog(tmp_path)
    store = catalog.store
    assert store is not None
    session = catalog.session
    session.session_state["cwd"] = "/repo"
    seed_session_state(store, session, session_state_snapshot(session.session_state))
    persist = persist_to(store, session)
    checkpoint = BatchCheckpoint(catalog)
    record = _record()
    messages = [Message(role="user", content="do work"), _assistant("bash-1")]

    await _capture(checkpoint, record, messages)
    await checkpoint.persist("bash-1")
    session.session_state["cwd"] = "/repo/sub"
    checkpoint.complete("bash-1", ToolOutcome(content="moved"))
    messages = [*messages, _assistant("bash-2")]
    await _capture(checkpoint, record, messages)
    await checkpoint.persist("bash-2")
    assert stored_session_state(store, "session") == {"cwd": "/repo/sub"}
    session.session_state["cwd"] = "/repo"
    record.status = RunStatus.completed
    await persist(record)

    assert stored_session_state(store, "session") == {"cwd": "/repo"}


@pytest.mark.asyncio
async def test_checkpoint_retains_only_the_current_provider_batch(tmp_path: Path) -> None:
    """Long minimal turns keep one history snapshot, not one per Bash batch."""
    catalog = await _catalog(tmp_path, [])
    checkpoint = BatchCheckpoint(catalog)
    messages = [Message(role="user", content="do work")]
    for index in range(3):
        messages.append(_assistant(f"bash-{index}"))
        await _capture(checkpoint, _record(), messages)
        checkpoint.complete(f"bash-{index}", ToolOutcome(content="done"))
        for earlier in range(index):
            with pytest.raises(ValueError, match="captured"):
                checkpoint.complete(f"bash-{earlier}", ToolOutcome(content="late"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("media", "failed", "text"),
    [
        (False, False, "real sibling result"),
        (True, False, "real sibling result"),
        (False, True, "real sibling result"),
        (True, True, "real sibling result"),
        (False, False, ""),
    ],
    ids=["text", "media", "failed-text", "failed-media", "empty"],
)
async def test_approval_checkpoint_keeps_completed_sibling_result(
    tmp_path: Path,
    media: bool,
    failed: bool,
    text: str,
) -> None:
    """A finished sibling's result is saved as the loop answers it: failed outcomes stay marked failed and keep checked media.

    An empty success's message says it had no text output, while its call keeps the raw empty result.
    """
    catalog = await _stored_catalog(tmp_path)
    checkpoint = BatchCheckpoint(catalog)
    await _capture(checkpoint, _record(), [_assistant("done", "waiting")])
    await checkpoint.persist("done")
    outcome = ToolOutcome(
        content=text,
        images=(Image(content=b"sibling-image", mime_type="image/png"),) if media else (),
        audios=(Audio(url="https://example.test/sibling.wav"),) if media else (),
        is_error=failed,
    )
    checkpoint.complete("done", outcome)
    await checkpoint.persist_approval("waiting")
    assert catalog.store is not None
    saved = catalog.store.get_run("run")
    assert saved is not None
    assert saved.messages[-1].tool_call_id == "done"
    assert (saved.messages[-1].content, saved.messages[-1].tool_call_error) == (text or _NO_OUTPUT_TEXT, failed)
    assert [(tool.tool_call_id, tool.result, tool.is_error) for tool in saved.tools or ()] == [
        ("done", text, failed),
        ("waiting", None, None),
    ]
    if media:
        assert saved.messages[-1].images[0].content == b"sibling-image"
        assert saved.messages[-1].audio[0].url == "https://example.test/sibling.wav"
    else:
        assert (saved.messages[-1].images, saved.messages[-1].audio) == (None, None)


@pytest.mark.asyncio
async def test_a_call_id_an_earlier_batch_answered_is_pending_until_this_batch_finishes_it(tmp_path: Path) -> None:
    """A provider may reuse a call id: the new call is saved unanswered, and the earlier one keeps its result."""
    catalog = await _stored_catalog(tmp_path)
    checkpoint = BatchCheckpoint(catalog)
    first = [Message(role="user", content="do work"), _assistant("c1")]
    await _capture(checkpoint, _record(), first)
    checkpoint.complete("c1", ToolOutcome(content=""))
    answered = Message(role="tool", tool_call_id="c1", tool_name="bash", content=_NO_OUTPUT_TEXT)
    # The loop records each batch's calls before it runs them, so the record holds both calls under the id.
    record = replace(
        _record(),
        tools=[
            ToolExecution(tool_call_id="c1", tool_name="bash", result="", is_error=False),
            ToolExecution(tool_call_id="c1", tool_name="bash"),
        ],
    )
    await _capture(checkpoint, record, [*first, answered, _assistant("c1")])

    await checkpoint.persist("c1")

    assert catalog.store is not None
    saved = catalog.store.get_run("run")
    assert saved is not None
    assert [(tool.tool_call_id, tool.result, tool.is_error) for tool in saved.tools or ()] == [
        ("c1", "", False),
        ("c1", None, None),
    ]


def _hold_first_approval_save(
    monkeypatch: pytest.MonkeyPatch,
    sibling_finished: threading.Event,
) -> asyncio.Event:
    """Hold the offloaded approval write until the sibling has completed but cannot yet refresh it."""
    approval_writing = asyncio.Event()
    loop = asyncio.get_running_loop()
    save_run = ConversationStore.save_run
    writes = 0

    def block_approval(
        store: ConversationStore,
        session: ConversationSession,
        run: AnyRunRecord,
        *,
        record_usage: bool,
        state: dict[str, Any] | None = None,
    ) -> SaveOutcome:
        nonlocal writes
        writes += 1
        # The first save is the pre-effect fence. Hold the next save, which starts the approval wait.
        first_approval = writes == 2
        if first_approval:
            loop.call_soon_threadsafe(approval_writing.set)
            assert sibling_finished.wait(timeout=5)
        outcome = save_run(store, session, run, record_usage=record_usage, state=state)
        if first_approval:
            first = store.get_run("run")
            assert first is not None
            assert [message.role for message in first.messages] == ["user", "assistant"]
            assert stored_session_state(store, "session") == {}
        return outcome

    monkeypatch.setattr(ConversationStore, "save_run", block_approval)
    return approval_writing


@pytest.mark.asyncio
async def test_a_sibling_finished_during_an_approval_save_refreshes_the_stored_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = await _stored_catalog(tmp_path)
    store = catalog.store
    assert store is not None
    checkpoint = BatchCheckpoint(catalog)
    await _capture(checkpoint, _record(), [Message(role="user", content="do work"), _assistant("done", "waiting")])
    sibling_finished = threading.Event()
    approval_writing = _hold_first_approval_save(monkeypatch, sibling_finished)
    image = Image(content=b"sibling image", mime_type="image/png")

    await checkpoint.persist("done")
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        tasks.create_task(checkpoint.persist_approval("waiting"))
        await approval_writing.wait()
        catalog.session.session_state["sibling"] = "finished"
        checkpoint.complete("done", ToolOutcome(content="failed sibling result", images=(image,), is_error=True))
        sibling_finished.set()
        assert checkpoint.needs_approval_refresh("done")
        await checkpoint.persist("done", refresh=True)

    saved = store.get_run("run")
    assert saved is not None
    sibling = saved.messages[-1]
    assert (sibling.tool_call_id, sibling.content, sibling.tool_call_error) == ("done", "failed sibling result", True)
    assert list(sibling.images or ()) == [image]
    assert stored_session_state(store, "session") == {"sibling": "finished"}

    assert recover_interrupted_run(store, catalog.session, saved)
    recovered = store.get_run("run")
    assert recovered is not None
    assert is_model_history_visible_run(recovered)
    assert [(m.tool_call_id, m.content) for m in recovered.messages if m.role == "tool"] == [
        ("done", "failed sibling result"),
        ("waiting", INTERRUPTED_CALL_RESULT),
    ]
    assert list(recovered.messages[-1].images or ()) == [image]


@pytest.mark.asyncio
async def test_a_minimal_checkpoint_recovers_as_a_turn_with_every_bash_call_answered(tmp_path: Path) -> None:
    """Recovery keeps a sibling result that arrived after the waiting Bash saved its approval snapshot."""
    approval_saved = asyncio.Event()

    async def run_shell_command(args: str) -> str:
        if args == "running":
            await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(operation="tools.call", toolkit="actions", function="act", call_id=uuid4()),
            )
            return "approval requested"
        await approval_saved.wait()
        return "real sibling result"

    async def authorize(_key: ToolKey | str, _arguments: dict[str, object]) -> None:
        pass

    async def pause(_paused: PausedAttempt) -> tuple[RunRequirement, ...]:
        approval_saved.set()
        await asyncio.Future()  # Stay pending until the test simulates an interruption.
        pytest.fail("approval should still be pending")

    def act() -> str:
        pytest.fail("approval was never granted")

    toolkits = [_toolkit("shell", run_shell_command), _function(act, requires_confirmation=True)]
    catalog = await _catalog(tmp_path, toolkits)
    catalog.store = create_agent_state_storage("helper", tmp_path)
    catalog.authority = replace(catalog.runtime_context, cli_approval_handler=pause)
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=None,
    )
    owner.shell_env = AgentCliShellEnv("http://127.0.0.1:9", "test-grant")
    goal = Message(role="user", content="<objective>old goal</objective>", is_turn_context=True, ephemeral=True)
    history = [goal, Message(role="user", content="do work"), _assistant("done", "running")]
    await _capture(owner.checkpoint, _record(), history)
    key = ToolKey("shell", "run_shell_command")
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        waiting = tasks.create_task(owner.execute_bash(key, {"args": "running"}, "running"))
        assert (await owner.execute_bash(key, {"args": "done"}, "done")).content == "real sibling result"
        assert not waiting.done()
        saved = catalog.store.get_run("run")
        assert saved is not None
        assert saved.messages[-1].tool_call_id == "done"
        waiting.cancel()
    await owner.close()

    assert recover_interrupted_run(catalog.store, catalog.session, saved)

    recovered = catalog.store.get_run("run")
    assert recovered is not None
    assert is_model_history_visible_run(recovered)
    assert recovered.messages[:3] == saved.messages
    assert recovered.messages[0].content == "do work"
    assert all(message.content != goal.content for message in recovered.messages)
    assert [(message.role, message.tool_call_id, message.content) for message in recovered.messages[2:]] == [
        ("tool", "done", "real sibling result"),
        ("tool", "running", INTERRUPTED_CALL_RESULT),
    ]


@pytest.mark.asyncio
async def test_a_checkpoint_without_session_storage_refuses_the_bash_call(tmp_path: Path) -> None:
    """Bash never runs when its batch cannot be saved first."""
    checkpoint = BatchCheckpoint(await _catalog(tmp_path, []))
    await _capture(checkpoint, _record(), [_assistant("bash-1")])
    with pytest.raises(RuntimeError, match="persisted session storage"):
        await checkpoint.persist("bash-1")


@pytest.mark.asyncio
async def test_a_checkpoint_saves_a_session_state_another_thread_keeps_changing(tmp_path: Path) -> None:
    """The checkpoint copies the live state in one step while a sync tool's thread changes a nested dict in it.

    A copy that walks the state in Python, even after a shallow copy of its top level, fails with "dictionary changed
    size during iteration" once the interpreter hands over mid-walk; the tiny switch interval makes it do so.
    """
    store = create_agent_state_storage("helper", tmp_path)
    nested: dict[str, Any] = {f"key-{index}": [index] for index in range(2_000)}
    live: dict[str, Any] = {"nested": nested}
    session = ConversationSession(session_id="session", kind="agent", owner_id="helper", session_state=live)
    record = _record()
    stop = threading.Event()

    def churn() -> None:
        # One change per pass, so the thread can hand the interpreter over with the extra key present.
        while not stop.is_set():
            if nested.pop("churn", None) is None:
                nested["churn"] = True

    switch_interval = sys.getswitchinterval()
    changer = threading.Thread(target=churn)
    sys.setswitchinterval(1e-6)
    changer.start()
    try:
        for _ in range(3):
            await write_with_session_state(
                store,
                session,
                lambda opened, state: opened.save_run(session, record, record_usage=False, state=state),
            )
            assert session.stored_session_state == stored_session_state(store, "session")
    finally:
        stop.set()
        changer.join()
        sys.setswitchinterval(switch_interval)

    assert session.stored_session_state is not live
    assert session.stored_session_state["nested"] is not nested
