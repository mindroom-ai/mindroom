"""Actual Bash results retain hidden tool media and bounded, truthful receipts."""

# ruff: noqa: ANN001, ANN002, ANN003, ANN202, ARG001, D103
from __future__ import annotations

import asyncio
import json
from contextvars import Context, ContextVar
from dataclasses import replace
from uuid import uuid4

import pytest

from mindroom.agent_cli import turn
from mindroom.agent_cli.bash import minimal_bash_toolkit
from mindroom.agent_cli.events import stream_cli_events
from mindroom.agent_cli.json_io import MAX_ENVELOPE_BYTES, canonical_json, read_json
from mindroom.agent_cli.lifetime import response_cli_lifetime
from mindroom.agent_cli.protocol import ContextReadOperation, ToolCallOperation, ToolDescribeOperation
from mindroom.agent_cli.session import CliTurnOwner
from mindroom.agent_cli.shell_contract import AgentCliShellEnv
from mindroom.agent_loop.model_loop import EMPTY_REQUEST, LoopHooks
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import AgentSpec
from mindroom.ai import _process_stream_events, _StreamingAttemptState
from mindroom.attachments.media import resolve_scoped_attachments
from mindroom.attachments.storage import register_bytes_attachment
from mindroom.custom_tools.attachments import AttachmentTools
from mindroom.history.types import HistoryScope
from mindroom.llm.events import ToolCompleted, ToolStarted
from mindroom.llm.media import Audio, File, Image
from mindroom.llm.messages import Message
from mindroom.response_turn import collect_streamed_response_content
from mindroom.room_model_policy import RoomModelPolicy, room_model_policy_scope
from mindroom.session_storage.agent_storage import create_state_storage
from mindroom.tool_system.authoring import Toolkit, passthrough_tool
from mindroom.tool_system.events import CollectedStreamPresentation, deserialize_tool_trace, serialize_tool_trace
from mindroom.tool_system.output_files import (
    LOCKED_ROOM_OUTPUT_PATH_ERROR,
    ToolOutputFilePolicy,
    write_bytes_to_output_path,
)
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.tool_function import ToolValue
from mindroom.tool_system.toolkits import adapt_toolkit
from tests.conftest import live_turn_tools_for_test
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.minimal_agent_fixtures import cli_window
from tests.test_agent_tool_calls import _catalog, _toolkit


async def _run(tmp_path, result, *, policy=None, attachment_ids=()):  # noqa: C901

    hooks = []

    async def produce() -> ToolValue:
        return await result() if callable(result) else result

    async def hook(call, call_next):
        hooks.append((call.function.name, "before"))
        value = await call_next(call.arguments)
        hooks.append((call.function.name, "after"))
        return value

    async def run_shell_command(args: str, timeout: int = 30, tail: int = 100) -> str:  # noqa: ASYNC109
        # HTTP arrives in a separate task without the provider stream's context.
        receipts.append(
            await asyncio.create_task(
                owner.operation(
                    window=cli_window(),
                    operation=ToolCallOperation(
                        operation="tools.call",
                        call_id=uuid4(),
                        toolkit="media",
                        function="produce",
                    ),
                ),
                context=Context(),
            ),
        )
        return "shell done"

    catalog = await _catalog(
        tmp_path,
        [_toolkit("shell", run_shell_command), _toolkit("media", produce)],
        middleware=(hook,),
    )
    catalog.authority = replace(
        catalog.runtime_context,
        storage_path=tmp_path / "storage",
        attachment_ids=attachment_ids,
    )
    catalog.store = create_state_storage("helper", tmp_path, HistoryScope(kind="agent", scope_id="helper"))
    receipts = []

    async def authorize(key, arguments):
        pass

    (tmp_path / "workspace").mkdir(exist_ok=True)
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=policy or ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    owner.shell_env = AgentCliShellEnv("http://127.0.0.1:9", "test-grant")
    spec = AgentSpec(
        id="helper",
        name="Helper",
        model=ScriptedModel([calls(tool_call("bash", "outer", command="generate")), answer("done")]),
        system_messages=(),
        toolkits=(minimal_bash_toolkit(execute=owner.execute_bash),),
    )
    finished = False

    async def source():
        nonlocal finished
        async with response_cli_lifetime():
            run = run_agent(
                spec,
                [Message(role="user", content="generate")],
                ctx=catalog.run,
                hooks=LoopHooks(before_dispatch=owner.checkpoint.capture),
                persist=None,
                request_template=EMPTY_REQUEST,
            )
            async for event in run:
                if isinstance(event, ToolCompleted):
                    finished = True
                yield event

    async def watched():
        async for event in stream_cli_events(source()):
            if isinstance(event, ToolStarted) and event.call.tool_name == "produce":
                assert not finished
            yield event

    state = _StreamingAttemptState()
    async with asyncio.timeout(5):
        text, trace = await collect_streamed_response_content(
            _process_stream_events(
                watched(),
                state=state,
                show_tool_calls=True,
                show_reasoning=False,
                agent_name="helper",
            ),
            presentation=CollectedStreamPresentation(show_tool_calls=True),
        )
    receipt = await owner.get_call(receipts[0]["call_id"])
    assert hooks == [
        ("run_shell_command", "before"),
        ("produce", "before"),
        ("produce", "after"),
        ("run_shell_command", "after"),
    ]
    assert [entry.tool_name for entry in trace] == ["bash", "produce"]
    assert all(entry.type == "tool_call_completed" for entry in trace)
    assert "⏳" not in text
    assert trace[1].parent_bash_call_id == "outer"
    assert trace[1].toolkit_name == "media"
    # The run's own calls, which its completed attempt reports, are those of its record: the hidden call is not one.
    assert state.terminal.record is not None
    assert [tool.tool_name for tool in state.terminal.record.tools or ()] == ["bash"]

    stored = serialize_tool_trace(trace, include_internal=True)
    assert deserialize_tool_trace(stored)[1].parent_bash_call_id == "outer"
    assert "parent_bash_call_id" not in serialize_tool_trace(trace)[1]
    record = state.terminal.record
    assert record is not None
    return owner, record.messages, receipt


@pytest.mark.asyncio
async def test_real_bash_carries_media_and_scoped_attachment_references(tmp_path) -> None:
    generated = ToolValue(
        content="generated",
        images=(Image(content=b"image", mime_type="image/png"),),
        audios=(Audio(content=b"audio", mime_type="audio/wav", format="wav"),),
        files=(File(content=b"document", mime_type="application/pdf", filename="result.pdf"),),
    )
    owner, messages, receipt = await _run(tmp_path, generated)
    try:
        assert receipt["status"] == "completed"
        refs = receipt["attachments"]
        records = resolve_scoped_attachments(
            tmp_path / "storage",
            [item["attachment_id"] for item in refs],
            room_id="!room:test",
            thread_id="$thread",
        )
        assert {record.mime_type for record in records} == {"image/png", "audio/wav", "application/pdf"}
        assert all(record.sender == "@alice:test" for record in records)
        assert all(record.source_event_id == receipt["call_id"] for record in records)
        assert (
            len(
                resolve_scoped_attachments(
                    tmp_path / "storage",
                    [item["attachment_id"] for item in refs],
                    room_id="!other:test",
                    thread_id="$thread",
                ),
            )
            == 0
        )
        # The media reach the model once, on the message after the Bash result.
        assert [bool(message.images and message.audio and message.files) for message in messages[-3:]] == [
            False,
            True,
            False,
        ]
        assert [message.tool_call_id for message in messages if message.role == "tool"] == ["outer"]
        assert all(tool["function"]["name"] == "bash" for message in messages for tool in message.tool_calls or [])
    finally:
        await owner.close()


def test_locked_byte_output_cannot_write_to_the_workspace(tmp_path) -> None:
    with room_model_policy_scope(RoomModelPolicy("!room:test", ("local",))):
        written = write_bytes_to_output_path(ToolOutputFilePolicy(tmp_path), "output.bin", b"private")
    assert written == LOCKED_ROOM_OUTPUT_PATH_ERROR
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_locked_cli_can_view_an_attachment_without_workspace_files(tmp_path) -> None:
    attachment_id = "att_0123456789abcdef"
    payload = b"audio"
    record = register_bytes_attachment(
        tmp_path / "storage",
        payload,
        kind="audio",
        attachment_id=attachment_id,
        filename="voice.wav",
        mime_type="audio/wav",
        room_id="!room:test",
        thread_id="$thread",
        sender="@alice:test",
    )
    assert record is not None

    async def view():
        return await AttachmentTools().attachment(action="get", attachment_id=attachment_id, view=True)

    with room_model_policy_scope(RoomModelPolicy("!room:test", ("local",))):
        owner, messages, receipt = await _run(tmp_path, view, attachment_ids=(attachment_id,))
    try:
        assert receipt["status"] == "completed"
        assert any(message.audio and message.audio[0].content == payload for message in messages)
        [reference] = receipt["attachments"]
        [retained] = resolve_scoped_attachments(
            tmp_path / "storage",
            [reference["attachment_id"]],
            room_id="!room:test",
            thread_id="$thread",
        )
        assert retained.local_path.read_bytes() == payload
        assert not list((tmp_path / "workspace").iterdir())
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_locked_cli_large_text_fits_the_wire_envelope(tmp_path) -> None:
    with room_model_policy_scope(RoomModelPolicy("!room:test", ("local",))):
        owner, _messages, receipt = await _run(tmp_path, ToolValue(content="a" * 70_000))
    try:
        assert receipt["status"] == "completed"
        assert read_json(canonical_json(receipt)) == receipt
        outcome = receipt["outcome"]
        assert isinstance(outcome, str)
        assert outcome.startswith("aaaa")
        assert outcome.endswith("... (truncated)")
        assert not list((tmp_path / "workspace").iterdir())
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_bash_receipt_references_url_media_by_url_without_an_attachment(tmp_path) -> None:
    """A medium the tool gave by URL is referenced by that URL; nothing is saved or registered for it."""
    linked = ToolValue(content="linked", images=(Image(url="https://example.test/linked.png", mime_type="image/png"),))
    owner, _messages, receipt = await _run(tmp_path, linked)
    try:
        assert receipt["status"] == "completed"
        assert receipt["attachments"] == [
            {"kind": "image", "mime_type": "image/png", "url": "https://example.test/linked.png"},
        ]
    finally:
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("content", ["complete output\n" * 10000, "\x01" * 12000], ids=["large-text", "json-escapes"])
async def test_completed_large_media_result_uses_workspace_artifact(tmp_path, failure, content) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    policy = ToolOutputFilePolicy(root, max_bytes=8 if failure else 1000000, auto_save_threshold_bytes=1000000)
    owner, messages, receipt = await _run(
        tmp_path,
        ToolValue(
            content=content,
            images=(Image(url="https://example.test/generated.png", mime_type="image/png"),),
        ),
        policy=policy,
    )
    try:
        assert receipt["status"] == "completed"
        assert len(canonical_json(receipt).encode()) <= MAX_ENVELOPE_BYTES
        if failure:
            assert "error" in str(receipt["outcome"]).lower()
        else:
            outcome = receipt["outcome"]["mindroom_tool_output"]
            # Saved-file previews must also fit the CLI's serialized output budget.
            assert len(canonical_json(receipt["outcome"]).encode()) <= 16 * 1024
            assert not outcome["path"].startswith("/")
            assert (root / outcome["path"]).read_text() == content
            consumer = await asyncio.create_subprocess_exec(
                "cat",
                outcome["path"],
                cwd=root,
                stdout=asyncio.subprocess.PIPE,
            )
            stdout, _ = await consumer.communicate()
            assert consumer.returncode == 0
            assert stdout == content.encode()
        assert any(
            message.images and message.images[0].url == "https://example.test/generated.png" for message in messages
        )
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_cli_event_stream_close_cancels_producer() -> None:

    stopped = asyncio.Event()

    async def source():
        try:
            yield "started"
            await asyncio.Event().wait()
        finally:
            stopped.set()

    stream = stream_cli_events(source())
    assert await anext(stream) == "started"
    await stream.aclose()
    assert stopped.is_set()


@pytest.mark.asyncio
async def test_single_oversized_schema_is_retrievable_through_scoped_context(tmp_path) -> None:

    async def huge(**kwargs) -> str:
        return "unused"

    properties = {f"property_{index}": {"type": "string", "description": "value " * 60} for index in range(400)}
    function = passthrough_tool(name="huge", parameters={"type": "object", "properties": properties})(huge)
    catalog = await _catalog(tmp_path, [adapt_toolkit(Toolkit(name="big", tools=[function]))])

    async def authorize(key, arguments):
        pass

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    try:
        async with owner._window("outer"):
            response = await owner.operation(
                window="outer",
                operation=ToolDescribeOperation(operation="tools.describe", toolkit="big", function="huge"),
            )
        assert len(json.dumps(response).encode()) < 32768
        name = response["context"]["name"]
        parts = []
        offset = 0
        while offset is not None:
            page = await owner.operation(
                window=None,
                operation=ContextReadOperation(operation="context.read", name=name, offset=offset),
            )
            parts.append(page["text"])
            offset = page["next_offset"]
        descriptor = json.loads("".join(parts))
        assert descriptor["input_schema"]["properties"]["property_399"] == properties["property_399"]
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_projection_exception_keeps_completed_status_and_media(tmp_path, monkeypatch) -> None:

    def fail_projection(*args):
        msg = "artifact unavailable"
        raise OSError(msg)

    monkeypatch.setattr(turn, "project_cli_result", fail_projection)
    owner, messages, receipt = await _run(
        tmp_path,
        ToolValue(
            content="completed effect",
            images=(Image(url="https://example.test/output.png"),),
        ),
    )
    try:
        assert receipt["status"] == "completed"
        assert "projection" in str(receipt["outcome"])
        assert any(message.images for message in messages)
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_admission_uses_current_window_context_after_rebuild(tmp_path) -> None:

    tag = ContextVar("window-tag", default="unbound")

    async def inspect_scope() -> str:
        return tag.get()

    async def authorize(key, arguments):
        assert key == ToolKey("state", "inspect_scope")

    async def catalog_for_window():
        return await _catalog(tmp_path, [_toolkit("state", inspect_scope)])

    catalog = await catalog_for_window()
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )

    async def submit(window: str):
        return await asyncio.create_task(
            owner.operation(
                window=window,
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="state",
                    function="inspect_scope",
                ),
            ),
            context=Context(),
        )

    try:
        for index, label in enumerate(("first", "rebuilt")):
            if index:
                await owner.retire_binding()
                owner.bind_catalog(await catalog_for_window())
            token = tag.set(label)
            try:
                async with owner._window(label):
                    admitted = await submit(label)
            finally:
                tag.reset(token)
            assert (await owner.get_call(admitted["call_id"]))["outcome"] == label
        assert tag.get() == "unbound"
    finally:
        await owner.close()
