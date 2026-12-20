"""Queue admission and canonical nested shell progress in one real live turn."""

# ruff: noqa: D103, ANN001, ANN202, ARG001, PLR0915, ASYNC110
from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import time
import weakref
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, Never
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from mindroom.agent_cli import turn
from mindroom.agent_cli.client import AgentCliClient, AgentCliRefusedError, AgentCliUnavailableError
from mindroom.agent_cli.json_io import MAX_RAW_RESULT_BYTES, canonical_json
from mindroom.agent_cli.lifetime import current_cli_lifetime, response_cli_lifetime
from mindroom.agent_cli.main import main as cli_main
from mindroom.agent_cli.protocol import (
    ContextReadOperation,
    ToolCallOperation,
    ToolCallReceipt,
    ToolDescribeOperation,
    ToolListOperation,
    ToolSearchOperation,
    parse_operation,
)
from mindroom.agent_cli.session import (
    CliAuthenticationError,
    CliBashWindowRequiredError,
    CliCallConflictError,
    CliCatalogReloadedError,
    CliOperationError,
    CliTurnOwner,
    TurnToolRegistry,
)
from mindroom.agent_cli.shell_contract import (
    AGENT_CLI_WINDOW_HEADER,
    AgentCliShellEnv,
    current_agent_cli_shell_env,
)
from mindroom.api.agent_cli import bind_agent_cli_registry, router
from mindroom.cancellation import current_task_is_process_shutdown, request_task_cancel
from mindroom.config.main import Config
from mindroom.custom_tools.calculator import CalculatorTools
from mindroom.custom_tools.sleep import SleepTools
from mindroom.history.storage import remove_history_of_redacted_events
from mindroom.history.tool_output_lookup import bind_tool_output_reader
from mindroom.history.types import HistoryScope
from mindroom.hooks.context import HookBindings, ToolBeforeCallContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_BEFORE_CALL
from mindroom.llm.media import Image
from mindroom.llm.messages import Message
from mindroom.memory.contracts import MemoryExposure
from mindroom.redaction import REDACTED
from mindroom.run_metadata_keys import MATRIX_EVENT_ID_METADATA_KEY
from mindroom.run_storage import RunStorage
from mindroom.runtime_state import get_api_server_address
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.session_storage.store import ConversationStore
from mindroom.tool_jobs.control import JobControl, job_control_context, job_owns_execution
from mindroom.tool_jobs.execution import with_job_admission
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_system.agent_tool_calls import DeferredAgentToolkit
from mindroom.tool_system.authoring import Toolkit, passthrough_tool
from mindroom.tool_system.context_scope import current_call
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.owner_tools import tool_output_offer
from mindroom.tool_system.progress import report_tool_progress
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.tool_function import ToolGate, ToolOutcome, ToolReceiptText, ToolValue
from mindroom.tool_system.toolkits import adapt_toolkit, configure_toolkit_functions
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.agent_tool_helpers import detached_policy, pause_final_progress
from tests.history_helpers import seed_folded_tool_output
from tests.minimal_agent_fixtures import capture_bash_batch, cli_window, run_bash_batch, settled_receipt
from tests.support.common import SETTLE_TIMEOUT_SECONDS, gc_paused
from tests.support.sessions import stored_session_state
from tests.support.turn_inputs import live_turn_tools_for_test
from tests.test_agent_cli_shell_access import running_api  # noqa: F401 - pytest fixture
from tests.test_agent_tool_calls import _catalog, _function, _toolkit
from tests.test_tool_hooks import _plugin
from tests.tool_job_helpers import job_actor, tool_job_runtime, toolkit_job_tools

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mindroom.agent_cli.turn import LiveTurnTools

# Scripted shells call the owner directly; only the real `mindroom-agent` test dials this URL.
_SHELL_ENV = AgentCliShellEnv("http://127.0.0.1:9", "test-grant")


@pytest.mark.asyncio
async def test_outer_shell_cli_nested_shell_cli_mutation_and_late_rejection(
    tmp_path: Path,
) -> None:

    hooks = []
    windows: list[str] = []

    async def run_shell_command(args: str) -> str:
        window = cli_window()
        assert window is not None
        windows.append(window)
        # The nested command runs inside the outer command's window.
        assert current_agent_cli_shell_env() == replace(_SHELL_ENV, window=windows[0])
        assert windows[0].startswith("mrwin_")
        if args == "outer":
            queued = await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="shell",
                    function="run_shell_command",
                    arguments={"args": "nested"},
                ),
            )
        else:
            queued = await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="state",
                    function="mutate",
                ),
            )
        assert queued["status"] == "queued"
        settled = await wait(queued["call_id"])
        assert settled["parent_bash_call_id"] == "outer-1"
        return "shell done"

    async def mutate() -> str:
        call = current_call()
        assert call is not None
        call.session_state["count"] = call.session_state.get("count", 0) + 1
        return "mutated"

    async def hook(call, call_next):
        if call.function.name != "run_shell_command":
            return await call_next(call.arguments)
        hooks.append(("before", call.arguments["args"]))
        result = await call_next(call.arguments)
        hooks.append(("after", call.arguments["args"]))
        return result

    catalog = await _catalog(
        tmp_path,
        [_toolkit("shell", run_shell_command), _toolkit("state", mutate)],
        middleware=(hook,),
    )
    catalog.store = create_agent_state_storage("helper", tmp_path)

    async def authorize(key, arguments) -> None:
        return None

    async def wait(call_id):
        receipt = await settled_receipt(owner, call_id)
        assert receipt["status"] == "completed", receipt
        return receipt

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    owner.shell_env = _SHELL_ENV

    async with response_cli_lifetime():
        await capture_bash_batch(owner, ("outer-1", {"command": "outer"}))
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            outcome = await owner.execute_bash(ToolKey("shell", "run_shell_command"), {"args": "outer"}, "outer-1")
    assert outcome.content == "shell done"
    assert hooks == [("before", "outer"), ("before", "nested"), ("after", "nested"), ("after", "outer")]
    assert catalog.run.session_state["count"] == 1
    late = ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="state", function="mutate")
    with pytest.raises(CliBashWindowRequiredError, match="Bash call has ended"):
        await owner.operation(window=windows[0], operation=late)
    with pytest.raises(CliBashWindowRequiredError, match="Bash call has ended"):
        await owner.operation(
            window="outer-1",
            operation=ToolDescribeOperation(operation="tools.describe", toolkit="state", function="mutate"),
        )
    with pytest.raises(CliAuthenticationError):
        await owner.get_call(str(late.call_id))
    await owner.close()
    assert catalog.run.session_state["count"] == 1


def test_cli_operations_select_filesystem_by_its_other_names() -> None:
    """Toolkit-only fields normalize aliases; describe retains the possible exact function spelling."""
    call = ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="coding", function="read_file")
    describe = ToolDescribeOperation(operation="tools.describe", toolkit="file", function="read_file")
    search = ToolSearchOperation(operation="tools.search", query="read", toolkit="coding")

    assert (call.toolkit, describe.toolkit, search.toolkit) == ("filesystem", "file", "filesystem")
    assert ToolSearchOperation(operation="tools.search", query="read").toolkit is None


@pytest.mark.asyncio
async def test_native_shell_call_admits_cli_calls_only_while_it_runs(tmp_path: Path) -> None:
    """A standard-mode shell call opens the response's CLI window and environment around its own work."""

    async def mutate() -> str:
        call = current_call()
        assert call is not None
        call.session_state["count"] = call.session_state.get("count", 0) + 1
        return "mutated"

    catalog = await _catalog(tmp_path, [_toolkit("state", mutate)])
    catalog.store = create_agent_state_storage("helper", tmp_path)

    async def authorize(key, arguments) -> None:
        return None

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    owner.shell_env = _SHELL_ENV

    windows = []

    async def command() -> str:
        windows.append(cli_window())
        assert cli_window() is not None
        assert current_agent_cli_shell_env() == replace(_SHELL_ENV, window=cli_window())
        queued = await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="state", function="mutate"),
        )
        receipt = await settled_receipt(owner, queued["call_id"])
        assert receipt["status"] == "completed", receipt
        return "shell done"

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        assert await owner.run_native_shell(command) == "shell done"
    assert catalog.run.session_state["count"] == 1
    assert current_agent_cli_shell_env() is None
    with pytest.raises(CliBashWindowRequiredError, match="Bash call has ended"):
        await owner.operation(
            window=windows[0],
            operation=ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="state", function="mutate"),
        )
    await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True], ids=["success", "failed_outcome"])
async def test_native_shell_result_carries_media_from_its_cli_calls(tmp_path: Path, failed: bool) -> None:
    """An image a CLI call returns reaches the model with both plain and failed ToolOutcome native shell results."""

    async def produce() -> ToolValue:
        return ToolValue(content="image", images=(Image(content=b"png", mime_type="image/png"),))

    owner = await _native_owner(tmp_path, [produce], _allow)
    saved: dict[str, object] = {"mindroom_tool_output": {"status": "saved_to_file", "path": "out.txt"}}

    async def command() -> str | ToolOutcome:
        receipt = await _call_receipt(owner, "produce")
        assert receipt["status"] == "completed", receipt
        if failed:
            return ToolOutcome(
                content="Exit code 2\nStderr:\nboom",
                is_error=True,
                counts_as_tool_failure=False,
                stop_after_call=True,
                saved_output=saved,
            )
        return "shell done"

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        result = await owner.run_native_shell(command)

    assert isinstance(result, ToolValue)
    assert [image.content for image in result.images or []] == [b"png"]
    if failed:
        assert isinstance(result, ToolOutcome)
        assert (
            result.content,
            result.is_error,
            result.counts_as_tool_failure,
            result.stop_after_call,
            result.saved_output,
        ) == (
            "Exit code 2\nStderr:\nboom",
            True,
            False,
            True,
            saved,
        )
    else:
        assert result.content == "shell done"
    await owner.close()


async def _native_owner(
    tmp_path: Path,
    tools: list,
    authorize,
    middleware: tuple = (),
    hooks: HookBindings | None = None,
    extra_toolkits: tuple = (),
) -> LiveTurnTools:
    catalog = await _catalog(tmp_path, [_toolkit("calls", *tools), *extra_toolkits], middleware=middleware)
    catalog.authority = replace(
        catalog.runtime_context,
        storage_path=tmp_path / "storage",
        hooks=hooks or catalog.runtime_context.hooks,
    )
    catalog.store = create_agent_state_storage("helper", tmp_path)
    (tmp_path / "workspace").mkdir(exist_ok=True)
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    owner.shell_env = _SHELL_ENV
    return owner


async def _call_receipt(owner: LiveTurnTools, function: str) -> dict:
    """Call ``calls.<function>`` from this command's CLI window and return the call's settled receipt."""
    queued = await owner.operation(
        window=cli_window(),
        operation=ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="calls", function=function),
    )
    return await settled_receipt(owner, queued["call_id"])


async def _start_call(
    owner: LiveTurnTools,
    toolkit: str,
    function: str,
    *,
    raw_result: bool = False,
    **arguments: object,
) -> dict[str, object]:
    return await owner.operation(
        window=cli_window(),
        operation=ToolCallOperation(
            operation="tools.call",
            call_id=uuid4(),
            toolkit=toolkit,
            function=function,
            arguments=arguments,
            raw_result=raw_result,
        ),
    )


async def _allow(key, arguments) -> None:
    return None


@pytest.mark.asyncio
async def test_nested_shell_receipt_masks_progress_before_keeping_its_latest_tail(tmp_path: Path) -> None:
    secret = "top-secret-token-" + "a" * 10_000
    lead = "old output\n" + "x" * 300 + "\nAuthorization: Bearer "
    latest = "\nlatest output"
    release = asyncio.Event()

    async def run_shell_command() -> str:
        report_tool_progress(lead + secret + latest)
        await release.wait()
        return "done"

    owner = await _native_owner(tmp_path, [], _allow, extra_toolkits=(_toolkit("shell", run_shell_command),))

    async def outer_shell() -> dict[str, object]:
        queued = await _start_call(owner, "shell", "run_shell_command")
        try:
            return await owner.get_call(str(queued["call_id"]), wait=SETTLE_TIMEOUT_SECONDS, after_progress=0)
        finally:
            release.set()

    try:
        receipt = await owner.run_native_shell(outer_shell)
    finally:
        await owner.close()

    assert receipt["status"] == "running"
    assert receipt["progress"] == (lead + REDACTED + latest)[-256:]


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True], ids=["completed", "failed"])
async def test_cancelling_cli_final_progress_keeps_the_observed_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    failed: bool,
) -> None:
    """Cancelling a draining receipt does not change its observed terminal status or deliver stale progress."""

    async def finish() -> ToolOutcome:
        report_tool_progress("last update")
        return ToolOutcome(content="finished", is_error=failed)

    owner = await _native_owner(tmp_path, [finish], _allow)
    with pause_final_progress(monkeypatch) as wait_for_drain:

        async def outer_shell() -> dict[str, object]:
            queued = await _start_call(owner, "calls", "finish")
            await wait_for_drain()
            return await owner.cancel_call(str(queued["call_id"]), window=cli_window())

        try:
            receipt = await owner.run_native_shell(outer_shell)
        finally:
            await owner.close()

    assert receipt["status"] == ("failed" if failed else "completed")
    assert receipt["outcome"] == "finished"
    assert receipt["progress_revision"] == 0


@pytest.mark.asyncio
async def test_cli_keyword_hint_preserves_job_and_output_arguments(tmp_path: Path) -> None:
    """The CLI hints on actual keyword errors and leaves reserved arguments to their middleware."""

    def room_info(room_id: str = "") -> str:
        pytest.fail(f"room_info ran with {room_id=}")

    sleep = SleepTools()
    workspace = tmp_path / "workspace"
    calculator = configure_toolkit_functions(CalculatorTools(), output_files=ToolOutputFilePolicy(workspace))
    actor = job_actor(*toolkit_job_tools(sleep, authored_name="sleep").values(), name="helper")
    owner = await _native_owner(
        tmp_path,
        [room_info],
        _allow,
        with_job_admission(actor, ()),
        extra_toolkits=(adapt_toolkit(sleep, key="sleep"), adapt_toolkit(calculator, key="calculator")),
    )
    runtime = await tool_job_runtime(tmp_path)

    async def command() -> None:
        for raw_result in (False, True):
            typo = await _start_call(owner, "calls", "room_info", roomd="room", raw_result=raw_result)
            failed = await owner.get_call(str(typo["call_id"]), wait=SETTLE_TIMEOUT_SECONDS, window=cli_window())
            assert failed["status"] == "failed"
            assert failed["error_kind"] is None
            assert (
                failed["outcome"] == 'Invalid tool arguments: Unexpected property "roomd" at $; did you mean "room_id"?'
            )

        queued = await _start_call(owner, "sleep", "sleep", seconds=0, background_after=None)
        result = await settled_receipt(owner, queued["call_id"])
        assert (result["status"], result["outcome"]) == ("completed", "Slept for 0 seconds")

        queued = await _start_call(
            owner,
            "calculator",
            "calculate",
            action="add",
            a=1,
            b=2,
            mindroom_output_path="sum.json",
        )
        assert (await settled_receipt(owner, queued["call_id"]))["status"] == "completed"
        assert json.loads((workspace / "sum.json").read_text())["result"] == 3

    try:
        with background_runtime_scope(owner.catalog.runtime_paths, runtime):
            async with execution_resources():
                await owner.run_native_shell(command)
    finally:
        await owner.close()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_command_waits_for_the_cli_calls_it_left_running(tmp_path: Path) -> None:
    """A command's timeout stops its processes, not the agent's tool calls it started, which its shell call awaits."""
    finished = asyncio.Event()

    async def slow() -> str:
        await asyncio.sleep(0.3)
        finished.set()
        return "slow done"

    owner = await _native_owner(tmp_path, [slow], _allow)

    async def command() -> str:
        await _start_call(owner, "calls", "slow")
        return "returned"

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        assert await owner.run_native_shell(command) == "returned"
    assert finished.is_set()
    await owner.close()


@pytest.mark.asyncio
async def test_a_cli_call_approved_after_its_commands_timeout_still_runs(tmp_path: Path) -> None:
    """A person's approval is never cut short by the timeout of the command that asked for the call.

    The call's receipt reads as waiting while the person decides.
    """
    effects: list[str] = []
    call_ids: list[str] = []

    async def run_shell_command(args: str, kill_after: float | None = None) -> str:
        receipt = await _start_call(owner, "actions", "action", value="sent")
        call_ids.append(str(receipt["call_id"]))
        # The CLI client reports the call as waiting and exits, well before the command's timeout.
        return "waiting"

    def action(value: str) -> str:
        effects.append(value)
        return value

    catalog = await _catalog(
        tmp_path,
        [_toolkit("shell", run_shell_command), _function(action, requires_confirmation=True)],
    )
    catalog.store = create_agent_state_storage("helper", tmp_path)

    async def decide_later(paused):
        assert (await owner.get_call(call_ids[0]))["status"] == "waiting"
        # The person decides after the command's timeout has passed.
        await asyncio.sleep(0.6)
        requirement = paused.requirements[0]
        requirement.confirm()
        return (requirement,)

    catalog.authority = replace(catalog.runtime_context, cli_approval_handler=decide_later)
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    owner.shell_env = _SHELL_ENV

    async with response_cli_lifetime():
        await capture_bash_batch(owner, ("outer", {"command": "work"}))
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            result = await owner.execute_bash(
                ToolKey("shell", "run_shell_command"),
                {"args": "work", "kill_after": 0.2},
                "outer",
            )
    assert result.content == "waiting"
    assert effects == ["sent"]
    assert (await owner.get_call(call_ids[0]))["status"] == "completed"
    await owner.close()


@pytest.mark.asyncio
async def test_a_cli_approval_pause_records_its_run_and_that_run_s_model(tmp_path: Path) -> None:
    """The approval a CLI call waits on names its run and that run's model, which the approved call's recovery resumes."""
    pauses: list[tuple[str | None, str | None, str | None]] = []

    async def run_shell_command(args: str, kill_after: float | None = None) -> str:
        await _start_call(owner, "actions", "action", value="sent")
        return "waiting"

    def action(value: str) -> str:
        return value

    catalog = await _catalog(
        tmp_path,
        [_toolkit("shell", run_shell_command), _function(action, requires_confirmation=True)],
    )
    catalog.store = create_agent_state_storage("helper", tmp_path)
    catalog.run = replace(catalog.run, model_name="run-model")

    recall = MemoryExposure("plugin:notes", "recall")
    exposures = [recall, recall]

    async def approve(paused):
        exposures.clear()
        assert paused.memory_exposures == (recall, recall)
        pauses.append((paused.session_id, paused.run_id, paused.runtime_model_name))
        requirement = paused.requirements[0]
        requirement.confirm()
        return (requirement,)

    # The ambient model of the tool runtime is not the run's.
    catalog.authority = replace(
        catalog.runtime_context,
        cli_approval_handler=approve,
        active_model_name="ambient-model",
        _memory_exposures=exposures,
    )
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    owner.shell_env = _SHELL_ENV

    async with response_cli_lifetime():
        await capture_bash_batch(owner, ("outer", {"command": "work"}))
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await owner.execute_bash(ToolKey("shell", "run_shell_command"), {"args": "work"}, "outer")
    assert pauses == [("session", "run", "run-model")]
    await owner.close()


@pytest.mark.asyncio
async def test_a_call_a_plugin_hook_declines_settles_failed_and_the_cli_exits_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A call a before-call hook declines never runs; its receipt fails with the decline, so ``tools call`` exits 1."""
    ran: list[str] = []

    async def write_note() -> str:
        ran.append("note")
        return "noted"

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def decline(ctx: ToolBeforeCallContext) -> None:
        ctx.decline("notes are paused")

    registry = HookRegistry.from_plugins([_plugin("policy", [decline])])
    policy = detached_policy(registry)
    owner = await _native_owner(
        tmp_path,
        [write_note],
        _allow,
        middleware=(policy,),
        hooks=HookBindings(registry=registry),
    )
    receipts: list[dict] = []

    async def command() -> str:
        receipts.append(await _call_receipt(owner, "write_note"))
        return "done"

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        assert await owner.run_native_shell(command) == "done"
    await owner.close()
    [receipt] = receipts

    assert ran == []
    assert receipt["status"] == "failed"
    assert "[TOOL CALL DECLINED]" in json.dumps(receipt["outcome"])
    assert "Reason: notes are paused" in json.dumps(receipt["outcome"])

    class Client:
        """The agent CLI's transport, answering with the receipt the turn settled."""

        def operation(self, _payload: dict[str, object]) -> dict[str, object]:
            return receipt

        def receipt(self, _call_id: str, **_kwargs: object) -> dict[str, object]:
            return receipt

    monkeypatch.setattr("mindroom.agent_cli.main.AgentCliClient", Client)
    assert cli_main(["tools", "call", "calls.write_note"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


@pytest.mark.asyncio
async def test_failed_native_shell_keeps_its_media_from_the_next_result(tmp_path: Path) -> None:
    """Media a failed command's CLI calls returned is dropped with it, not attached to the next command."""

    async def produce() -> ToolValue:
        return ToolValue(content="image", images=(Image(content=b"png", mime_type="image/png"),))

    async def authorize(key, arguments) -> None:
        return None

    owner = await _native_owner(tmp_path, [produce], authorize)

    async def failing() -> str:
        assert (await _call_receipt(owner, "produce"))["status"] == "completed"
        msg = "worker failed"
        raise RuntimeError(msg)

    async def plain() -> str:
        return "plain"

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        with pytest.raises(RuntimeError, match="worker failed"):
            await owner.run_native_shell(failing)
        assert await owner.run_native_shell(plain) == "plain"
    await owner.close()


@pytest.mark.asyncio
async def test_overlapping_native_shell_reports_only_its_own_failed_calls(tmp_path: Path) -> None:
    """An earlier command that finishes first keeps its output when a later command's CLI call fails internally."""

    async def explode() -> str:
        return "never runs"

    async def authorize(key, arguments) -> None:
        if key.function == "explode":
            msg = "internal"
            raise RuntimeError(msg)

    owner = await _native_owner(tmp_path, [explode], authorize)
    first_open = asyncio.Event()
    second_failed = asyncio.Event()

    async def first() -> str:
        first_open.set()
        await second_failed.wait()
        return "first output"

    async def second() -> str:
        assert (await _call_receipt(owner, "explode"))["status"] == "failed"
        second_failed.set()
        # The first command drains before this one, while the failed call is still in flight to its owner.
        while not first_task.done():
            await asyncio.sleep(0.001)
        return "second output"

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        first_task = asyncio.create_task(owner.run_native_shell(first))
        await first_open.wait()
        second_result, first_result = await asyncio.gather(
            owner.run_native_shell(second),
            first_task,
            return_exceptions=True,
        )

    assert first_result == "first output"
    assert isinstance(second_result, ExceptionGroup)
    await owner.close()


_COMMAND_TAG: ContextVar[str] = ContextVar("command_tag", default="none")


@pytest.mark.asyncio
async def test_overlapping_commands_run_their_cli_calls_in_their_own_context(tmp_path: Path) -> None:
    """A call from the earlier of two running commands sees that command's context, not the newer one's."""

    async def tag() -> str:
        return _COMMAND_TAG.get()

    async def authorize(key, arguments) -> None:
        return None

    owner = await _native_owner(tmp_path, [tag], authorize)
    first_open = asyncio.Event()
    second_open = asyncio.Event()
    first_called = asyncio.Event()
    seen = {}

    async def first() -> str:
        first_open.set()
        await second_open.wait()
        seen["first"] = (await _call_receipt(owner, "tag"))["outcome"]
        first_called.set()
        return "first"

    async def second() -> str:
        second_open.set()
        await first_called.wait()
        return "second"

    async def run(label: str, command: Callable[[], Awaitable[str]]) -> object:
        _COMMAND_TAG.set(label)
        return await owner.run_native_shell(command)

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        first_task = asyncio.create_task(run("first", first))
        await first_open.wait()
        await asyncio.create_task(run("second", second))
        await first_task

    assert seen["first"] == "first"
    await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("in_job", [False, True])
async def test_a_cli_call_from_a_job_command_runs_as_part_of_that_job(tmp_path: Path, *, in_job: bool) -> None:
    """A CLI call inherits whether its command runs as a job, so its own shell gets no default time limit there."""

    async def owned() -> str:
        return str(job_owns_execution())

    async def authorize(key, arguments) -> None:
        return None

    owner = await _native_owner(tmp_path, [owned], authorize)

    async def command() -> str:
        return (await _call_receipt(owner, "owned"))["outcome"]

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        if in_job:
            with job_control_context(JobControl()):
                seen = await owner.run_native_shell(command)
        else:
            seen = await owner.run_native_shell(command)

    assert seen == str(in_job)
    await owner.close()


@pytest.mark.asyncio
async def test_nested_cli_shell_keeps_its_parent_window_while_a_newer_window_is_open(tmp_path: Path) -> None:
    """A shell command started through the CLI calls the CLI in its parent command's window, not the newest one."""
    seen = {}
    first_open = asyncio.Event()
    second_open = asyncio.Event()
    nested_done = asyncio.Event()

    async def run_shell_command(args: str) -> str:
        seen["nested"] = cli_window()
        return args

    async def authorize(key, arguments) -> None:
        return None

    catalog = await _catalog(tmp_path, [_toolkit("shell", run_shell_command)])
    catalog.store = create_agent_state_storage("helper", tmp_path)
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    owner.shell_env = _SHELL_ENV

    async def first() -> str:
        seen["first"] = cli_window()
        first_open.set()
        await second_open.wait()
        queued = await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit="shell",
                function="run_shell_command",
                arguments={"args": "nested"},
            ),
        )
        await settled_receipt(owner, queued["call_id"])
        nested_done.set()
        return "first"

    async def second() -> str:
        seen["second"] = cli_window()
        second_open.set()
        await nested_done.wait()
        return "second"

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        first_task = asyncio.create_task(owner.run_native_shell(first))
        await first_open.wait()
        await owner.run_native_shell(second)
        await first_task

    assert seen["nested"] == seen["first"] != seen["second"]
    await owner.close()


@pytest.mark.asyncio
async def test_calls_naming_no_closed_or_unknown_window_are_rejected_while_another_is_open(tmp_path: Path) -> None:
    """Another command's open window never takes in a call that names no window, a drained one, or an unknown one."""

    async def change() -> str:
        return "changed"

    async def authorize(key, arguments) -> None:
        return None

    owner = await _native_owner(tmp_path, [change], authorize)
    leave = asyncio.Event()

    opened = asyncio.Event()

    async def hold_open_window() -> None:
        async with owner._window("open"):
            opened.set()
            await leave.wait()

    async with owner._window("closed") as closed:
        pass
    holder = asyncio.create_task(hold_open_window())
    await opened.wait()
    try:
        for window, message in (
            (None, "sent no window"),
            (closed, "Bash call has ended"),
            ("unknown", "Bash call has ended"),
        ):
            with pytest.raises(CliBashWindowRequiredError, match=message):
                await owner.operation(
                    window=window,
                    operation=ToolCallOperation(
                        operation="tools.call",
                        call_id=uuid4(),
                        toolkit="calls",
                        function="change",
                    ),
                )
            with pytest.raises(CliBashWindowRequiredError, match=message):
                await owner.operation(
                    window=window,
                    operation=ToolDescribeOperation(operation="tools.describe", toolkit="calls", function="change"),
                )
    finally:
        leave.set()
        await holder
    await owner.close()


@pytest.mark.asyncio
async def test_overlapping_native_shells_each_keep_their_own_cli_calls(tmp_path: Path) -> None:
    """A call from the earlier of two running commands belongs to that command, media included."""

    async def produce() -> ToolValue:
        return ToolValue(content="image", images=(Image(content=b"png", mime_type="image/png"),))

    async def authorize(key, arguments) -> None:
        return None

    owner = await _native_owner(tmp_path, [produce], authorize)
    first_open = asyncio.Event()
    second_open = asyncio.Event()
    first_called = asyncio.Event()
    windows = {}

    async def first() -> str:
        windows["first"] = cli_window()
        first_open.set()
        # The second command starts later, so it is the newest window when this one calls.
        await second_open.wait()
        receipt = await _call_receipt(owner, "produce")
        windows["first call"] = receipt["parent_bash_call_id"]
        first_called.set()
        return "first output"

    async def second() -> str:
        windows["second"] = cli_window()
        second_open.set()
        await first_called.wait()
        return "second output"

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        first_task = asyncio.create_task(owner.run_native_shell(first))
        await first_open.wait()
        second_result = await owner.run_native_shell(second)
        first_result = await first_task

    assert str(windows["first call"]).startswith("native-")
    assert len(set(windows.values())) == 3
    assert isinstance(first_result, ToolValue)
    assert [image.content for image in first_result.images or []] == [b"png"]
    assert second_result == "second output"
    await owner.close()


@pytest.mark.asyncio
async def test_response_lifetime_keeps_owner_across_attempts_and_revokes_at_end() -> None:

    events = []

    class Owner:
        def bind_response_task(self, task):
            pass

        def revoke(self) -> None:
            events.append("revoke")

        async def retire_binding(self) -> None:
            events.append("retire")

        async def close(self) -> None:
            events.append("close")

    registry = TurnToolRegistry()
    owner = Owner()
    async with response_cli_lifetime() as lifetime:
        assert current_cli_lifetime() is lifetime
        lifetime.register(owner, registry)
        await lifetime.retire_attempt()
        assert lifetime.owner is owner
        assert events == ["retire"]
    assert current_cli_lifetime() is None
    assert events == ["retire", "close"]
    # Contexts copied during the response can still reach the ended lifetime, which keeps no owner and takes none.
    assert lifetime.owner is None
    with pytest.raises(RuntimeError, match="CLI lifetime has ended"):
        lifetime.register(Owner(), registry)
    assert not registry._owners


@pytest.mark.asyncio
@pytest.mark.parametrize("job_running", [False, True], ids=["no-job", "job-running"])
async def test_response_lifetime_keeps_its_owner_until_its_background_jobs_settle(*, job_running: bool) -> None:
    """A shell job that outlives its reply keeps the reply's CLI; the owner closes once the last job settles.

    Only then does the ended lifetime forget its owner, which a context copied during the reply can outlive.
    """
    events = []

    class Owner:
        def bind_response_task(self, task):
            pass

        async def close(self) -> None:
            events.append("close")

    registry = TurnToolRegistry()
    owner = Owner()
    async with execution_resources() as resources:
        job = resources.acquire() if job_running else None
        async with response_cli_lifetime() as lifetime:
            lifetime.register(owner, registry)
        assert events == ([] if job_running else ["close"])
        assert (lifetime.owner is owner) is job_running
    assert events == ([] if job_running else ["close"])
    if job is not None:
        await job.release()
    assert events == ["close"]
    assert lifetime.owner is None


@pytest.mark.asyncio
async def test_a_shell_job_calls_its_tools_after_its_reply_finished(tmp_path: Path) -> None:
    """A surviving shell job keeps its CLI, but no longer has the ended run's private fold buffer."""

    async def ping() -> str:
        return "pong"

    async def authorize(key, arguments) -> None:
        return None

    owner = await _native_owner(tmp_path, [ping], authorize, extra_toolkits=(tool_output_offer().project(),))
    store = owner.catalog.store
    assert store is not None
    scope = HistoryScope(kind="agent", scope_id="helper")
    result = Message(role="tool", tool_name="read_file", tool_call_id="old", content="retired copper marker")
    session = seed_folded_tool_output(
        store,
        owner.catalog.run.session_id,
        scope,
        result,
        metadata={MATRIX_EVENT_ID_METADATA_KEY: "$redacted"},
    )
    reader = bind_tool_output_reader(RunStorage(store, session, scope), include_folded=True)
    reader.remember_folded([result])
    owner.catalog.run = replace(owner.catalog.run, tool_output_reader=reader)

    async def recall() -> str:
        queued = await _start_call(owner, "read_tool_output", "read_tool_output", query="copper marker")
        receipt = await settled_receipt(owner, queued["call_id"])
        assert receipt["status"] == "completed"
        return str(receipt["outcome"])

    async def redactions(_ids: tuple[str, ...]) -> dict[str, str | None]:
        return {"$redacted": None}

    reply_finished = asyncio.Event()
    running = asyncio.Event()
    statuses = []

    async def command() -> str:
        assert "retired copper marker" in await recall()
        running.set()
        await reply_finished.wait()
        assert await recall() == "No matches in retained tool output."
        statuses.append((await _call_receipt(owner, "ping"))["status"])
        return "job done"

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        async with execution_resources() as resources:
            job = resources.acquire()
            async with response_cli_lifetime() as lifetime:
                lifetime.register(owner, TurnToolRegistry())
                shell_job = asyncio.create_task(owner.run_native_shell(command))
                await running.wait()
                # Every reply attempt ends by retiring its catalog, as the response driver does.
                await lifetime.retire_attempt()
        assert await remove_history_of_redacted_events(store, session, redactions) == ["$redacted"]
        reply_finished.set()
        try:
            assert await shell_job == "job done"
        finally:
            await job.release()
        assert statuses == ["completed"]

    with pytest.raises(CliAuthenticationError):
        await owner.operation(
            window=None,
            operation=ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="calls", function="ping"),
        )


@pytest.mark.asyncio
async def test_a_shell_job_approved_after_its_reply_finished_still_calls_its_tools(tmp_path: Path) -> None:
    """A job waiting for approval opens its shell window only after the reply ended, and its CLI still works."""

    async def ping() -> str:
        return "pong"

    async def authorize(key, arguments) -> None:
        return None

    owner = await _native_owner(tmp_path, [ping], authorize)

    async def command() -> str:
        return str((await _call_receipt(owner, "ping"))["status"])

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        async with execution_resources() as resources:
            job = resources.acquire()
            async with response_cli_lifetime() as lifetime:
                lifetime.register(owner, TurnToolRegistry())
                # The reply ends while the job still waits for its approval, so no shell window is open yet.
                await lifetime.retire_attempt()
        assert await owner.run_native_shell(command) == "completed"
        await job.release()


@pytest.mark.asyncio
async def test_a_second_shell_job_approved_after_the_first_ended_still_calls_its_tools(tmp_path: Path) -> None:
    """One job's shell ending must not close the catalog a later-approved job of the same reply still needs."""

    async def ping() -> str:
        return "pong"

    async def authorize(key, arguments) -> None:
        return None

    owner = await _native_owner(tmp_path, [ping], authorize)
    first_running = asyncio.Event()
    first_may_end = asyncio.Event()

    async def first() -> str:
        first_running.set()
        await first_may_end.wait()
        return "first done"

    async def second() -> str:
        return str((await _call_receipt(owner, "ping"))["status"])

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        async with execution_resources() as resources:
            first_job, second_job = resources.acquire(), resources.acquire()
            async with response_cli_lifetime() as lifetime:
                lifetime.register(owner, TurnToolRegistry())
                first_task = asyncio.create_task(owner.run_native_shell(first))
                await first_running.wait()
                await lifetime.retire_attempt()
        first_may_end.set()
        assert await first_task == "first done"
        await first_job.release()
        # The second job was waiting for its approval and opens its shell only now.
        assert await owner.run_native_shell(second) == "completed"
        await second_job.release()


@pytest.mark.asyncio
async def test_a_shell_window_keeps_its_cli_while_its_reply_rebuilds_the_catalog(tmp_path: Path) -> None:
    """A retired attempt's catalog stays open for a running shell command and closes with the response's owner."""

    async def ping() -> str:
        return "pong"

    async def authorize(key, arguments) -> None:
        return None

    owner = await _native_owner(tmp_path, [ping], authorize)
    old = owner.catalog
    running = asyncio.Event()
    rebuilt = asyncio.Event()

    async def command() -> str:
        running.set()
        await rebuilt.wait()
        return str((await _call_receipt(owner, "ping"))["status"])

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        window = asyncio.create_task(owner.run_native_shell(command))
        await running.wait()
        await owner.retire_binding()
        assert (
            await owner.operation(
                window=next(iter(owner._windows)),
                operation=ToolListOperation(operation="tools.list"),
            )
        )["items"]
        new = await _catalog(tmp_path, [_toolkit("calls", ping)])
        new.store = create_agent_state_storage("helper", tmp_path)
        owner.bind_catalog(new)
        rebuilt.set()
        assert await window == "completed"

    await owner.close()
    with pytest.raises(RuntimeError, match="closed"):
        await old.bind(ToolKey("calls", "ping"))


@pytest.mark.asyncio
async def test_cancelling_one_native_shell_leaves_the_others_their_cli(tmp_path: Path) -> None:
    """Cancelling one shell job stops its CLI calls only; a command still running keeps calling tools."""

    async def ping() -> str:
        return "pong"

    async def hang() -> str:
        await asyncio.Event().wait()
        return "unreachable"

    async def authorize(key, arguments) -> None:
        return None

    owner = await _native_owner(tmp_path, [ping, hang], authorize)
    hanging = asyncio.Event()
    first_cancelled = asyncio.Event()

    async def first() -> str:
        await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="calls", function="hang"),
        )
        hanging.set()
        await asyncio.Event().wait()
        return "unreachable"

    async def second() -> str:
        await first_cancelled.wait()
        receipt = await _call_receipt(owner, "ping")
        return str(receipt["status"])

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        first_task = asyncio.create_task(owner.run_native_shell(first))
        second_task = asyncio.create_task(owner.run_native_shell(second))
        await hanging.wait()
        first_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_task
        first_cancelled.set()
        assert await second_task == "completed"
    await owner.close()


@pytest.mark.asyncio
async def test_write_failure_prevents_shell_and_inner_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    effects = []

    async def run_shell_command(args: str) -> str:
        effects.append("shell")
        return args

    catalog = await _catalog(tmp_path, [_toolkit("shell", run_shell_command)])
    catalog.store = create_agent_state_storage("helper", tmp_path)

    async def authorize(key, arguments) -> None:
        effects.append("authorize")

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    owner.shell_env = _SHELL_ENV

    def fail(*_args: object, **_kwargs: object) -> Never:
        msg = "database unavailable"
        raise OSError(msg)

    monkeypatch.setattr(ConversationStore, "save_run", fail)
    async with response_cli_lifetime():
        await capture_bash_batch(owner, ("bash-1", {"command": "touch"}))
        with pytest.raises(OSError, match="database unavailable"):
            await owner.execute_bash(ToolKey("shell", "run_shell_command"), {"args": "touch"}, "bash-1")
    assert effects == []
    await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "limit", "text", "failed"),
    [
        (None, None, "work", False),
        (None, None, ToolReceiptText("[Checked]\nStill running"), False),
        (None, None, ToolReceiptText(""), False),
        (RuntimeError("worker unavailable"), None, "worker unavailable", True),
        (TimeoutError(), None, "TimeoutError", True),
        (None, 0, "Tool call limit reached", True),
    ],
    ids=["succeeded", "rewritten_handoff", "empty_handoff", "raised", "raised_without_text", "over_the_call_limit"],
)
async def test_a_failed_shell_call_answers_its_bash_call_as_failed(
    tmp_path: Path,
    failure: Exception | None,
    limit: int | None,
    text: str,
    failed: bool,
) -> None:
    """The shell call's failure reaches the model as a failed Bash result, so Claude and Gemini read it as one.

    The batch checkpoint a sibling's approval wait saves answers the call the same way.
    """

    async def run_shell_command(args: str, tail: int = 100) -> str:
        if failure is not None:
            raise failure
        return text

    catalog = await _catalog(tmp_path, [_toolkit("shell", run_shell_command)], max_tool_calls_per_turn=limit)
    catalog.store = create_agent_state_storage("helper", tmp_path)
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    owner.shell_env = _SHELL_ENV
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            record = await run_bash_batch(owner, "work")
        [bash] = record.tools or []
        assert (bash.tool_name, bash.result, bash.is_error) == ("bash", text, failed)
        assert type(bash.result) is type(text)
        [result] = [message for message in record.messages if message.role == "tool"]
        shown = text or "The tool call succeeded with no text output."
        assert (result.content, result.tool_call_error) == (shown, failed)
        assert type(result.content) is type(shown)
        await owner.checkpoint.persist("bash-0", refresh=True)
        assert catalog.store is not None
        saved = catalog.store.get_run("run")
        assert saved is not None
        assert [(tool.result, tool.is_error) for tool in saved.tools or ()] == [(text, failed)]
        assert (saved.messages[-1].content, saved.messages[-1].tool_call_error) == (shown, failed)
    finally:
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["retire", "close", "close-during-bash"])
async def test_owner_bound_bash_batch_is_freed_without_a_garbage_collection(tmp_path: Path, end: str) -> None:
    """The last provider Bash batch cannot keep its owner and catalog alive after retirement or terminal close."""
    running, release = asyncio.Event(), asyncio.Event()

    async def run_shell_command(args: str) -> str:
        running.set()
        await release.wait()
        return args

    with gc_paused():
        owner = await _native_owner(tmp_path, [], _allow, extra_toolkits=(_toolkit("shell", run_shell_command),))
        released = [weakref.ref(owner), weakref.ref(owner.catalog)]
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            if end == "close-during-bash":
                async with asyncio.TaskGroup() as tasks:
                    batch = tasks.create_task(run_bash_batch(owner, "work"))
                    await running.wait()
                    tasks.create_task(owner.close())
                    await asyncio.sleep(0)  # Close revokes the owner before the shell returns.
                    release.set()
                record = batch.result()
            else:
                release.set()
                record = await run_bash_batch(owner, "work")
                if end == "retire":
                    await owner.retire_binding()
                else:
                    await owner.close()
        assert [(tool.tool_name, tool.result) for tool in record.tools or ()] == [("bash", "work")]
        del owner
        assert [reference() for reference in released] == [None, None]


def _run_cli(env: dict[str, str], *argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["mindroom-agent", *argv],
        env=env,
        capture_output=True,
        text=True,
        timeout=SETTLE_TIMEOUT_SECONDS,
        check=False,
    )


def _cli_call_until_settled(env: dict[str, str], *, separate_wait: bool) -> dict[str, object]:
    """Call through the real CLI, waiting inside the call or with a separate `calls wait`."""
    if not separate_wait:
        call = _run_cli(env, "tools", "call", "state.mutate")
        assert call.returncode == 0, call.stderr
        return json.loads(call.stdout)
    call = _run_cli(env, "tools", "call", "state", "mutate", "--timeout", "0")
    assert call.returncode == 3, call.stderr
    wait = _run_cli(env, "calls", "wait", json.loads(call.stdout)["call_id"])
    assert wait.returncode == 0, wait.stderr
    return json.loads(wait.stdout)


@pytest.mark.asyncio
@pytest.mark.parametrize("approval", [False, True])
@pytest.mark.parametrize("separate_wait", [False, True])
async def test_real_cli_call_wait_completes_inside_outer_bash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approval: bool,
    separate_wait: bool,
) -> None:

    import uvicorn  # noqa: PLC0415 - keep optional provider/server imports deferred
    from fastapi import FastAPI  # noqa: PLC0415 - keep optional provider/server imports deferred

    async def run_shell_command(args: str) -> str:
        shell_env = current_agent_cli_shell_env()
        assert shell_env is not None
        assert shell_env.window is not None
        assert shell_env.window.startswith("mrwin_")
        env = os.environ | shell_env.env()
        receipt = await asyncio.to_thread(_cli_call_until_settled, env, separate_wait=separate_wait)
        assert receipt["outcome"] == "completed-via-http"
        return "same-window"

    async def mutate() -> str:
        call = current_call()
        assert call is not None
        call.session_state["http"] = "inside-bash"
        return "completed-via-http"

    adapted_state = adapt_toolkit(Toolkit(name="state", tools=[mutate]))
    if approval:
        adapted_state = replace(
            adapted_state,
            functions=tuple(replace(fn, gate=ToolGate.CONFIRM) for fn in adapted_state.functions),
        )
    catalog = await _catalog(tmp_path, [_toolkit("shell", run_shell_command), adapted_state])
    waiting = asyncio.Event()
    decision = asyncio.Event()

    async def pause(paused):
        waiting.set()
        await decision.wait()
        paused.requirements[0].confirm()
        return paused.requirements

    if approval:
        catalog.authority = replace(catalog.runtime_context, cli_approval_handler=pause)
    catalog.store = create_agent_state_storage("helper", tmp_path)

    async def authorize(key, arguments) -> None:
        return None

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    registry = TurnToolRegistry()
    registry.register(owner)
    grant = owner.issue(now_ns=time.time_ns(), expires_at_ns=time.time_ns() + 10**12)
    app = FastAPI()
    app.include_router(router)
    bind_agent_cli_registry(app, registry)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    owner.shell_env = AgentCliShellEnv(f"http://127.0.0.1:{port}", grant.raw_token)
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off", ws="none"))
    server_task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            while not server.started:
                await asyncio.sleep(0.01)

        async with response_cli_lifetime():
            await capture_bash_batch(owner, ("bash-http", {"command": "http"}))
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                bash_task = asyncio.create_task(
                    owner.execute_bash(
                        ToolKey("shell", "run_shell_command"),
                        {"args": "http"},
                        "bash-http",
                    ),
                )
                if approval:
                    await waiting.wait()
                    assert not bash_task.done()
                    assert catalog.run.session_state == {}
                    decision.set()
                assert (await bash_task).content == "same-window"
        assert catalog.run.session_state == {"http": "inside-bash"}
        assert catalog.record.messages == []
    finally:
        server.should_exit = True
        await server_task
        sock.close()
        await owner.close()


@pytest.mark.asyncio
async def test_provider_batches_run_parallel_bash_and_keep_receipts_and_media_separate(tmp_path: Path) -> None:
    """Four Bash calls per turn overlap, including their bridged lookup and subagent-like calls."""
    both_batches_running = asyncio.Event()
    active: set[str] = set()
    commands = {f"{name}-{i}": "run_subagent" if i < 2 else "lookup" for name in ("one", "two") for i in range(4)}

    async def run_subagent(label: str) -> ToolValue:
        active.add(label)
        if active == commands.keys():
            both_batches_running.set()
        await both_batches_running.wait()
        return ToolValue(content=label, images=(Image(content=label.encode(), mime_type="image/png"),))

    async def lookup(label: str) -> ToolValue:
        return await run_subagent(label)

    async def drive(name: str) -> None:
        receipts = {}

        async def run_shell_command(args: str) -> str:
            function = commands[args]
            toolkit = "delegate" if function == "run_subagent" else "tools"
            receipts[args] = await _start_call(owner, toolkit, function, label=args)
            return args  # Leaves the call running; Bash must drain its own window and collect its media.

        catalog = await _catalog(
            tmp_path / name,
            [_toolkit("shell", run_shell_command), _toolkit("delegate", run_subagent), _toolkit("tools", lookup)],
        )
        catalog.store = create_agent_state_storage("helper", tmp_path / name)
        owner = live_turn_tools_for_test(
            CliTurnOwner(catalog.runtime_context.execution_identity, name, "run"),
            catalog=catalog,
            authorize=_allow,
            output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
        )
        owner.shell_env = _SHELL_ENV
        ids = [f"{name}-{i}" for i in range(4)]
        try:
            await capture_bash_batch(owner, *((label, {"command": label}) for label in ids))
            outcomes = await asyncio.gather(
                *(owner.execute_bash(ToolKey("shell", "run_shell_command"), {"args": label}, label) for label in ids),
            )
            for label, outcome in zip(ids, outcomes, strict=True):
                assert outcome.content == label
                assert [image.content for image in outcome.images] == [label.encode()]
                receipt = await owner.get_call(receipts[label]["call_id"])
                assert (receipt["status"], receipt["parent_bash_call_id"], receipt["outcome"]) == (
                    "completed",
                    label,
                    label,
                )
        finally:
            await owner.close()

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as tasks:
        for name in ("one", "two"):
            tasks.create_task(drive(name))


@pytest.mark.asyncio
async def test_retirement_joins_active_bash_fences_new_calls_and_keeps_shell_env_on_rebind(
    tmp_path: Path,
) -> None:

    calls = []
    receipts = []
    running, retiring, release = (asyncio.Event() for _ in range(3))
    key = ToolKey("shell", "run_shell_command")

    async def run_shell_command(args: str) -> str:
        assert cli_window() is not None
        assert current_agent_cli_shell_env() == replace(_SHELL_ENV, window=cli_window())
        if args == "old":
            running.set()
            await release.wait()
            return args
        receipt = await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="state", function="change"),
        )
        receipts.append(receipt)
        await settled_receipt(owner, receipt["call_id"])
        return "drained"

    async def change() -> str:
        calls.append("new binding")
        return "new binding"

    async def authorize(key, arguments):
        return None

    old = await _catalog(tmp_path, [_toolkit("shell", run_shell_command)])
    old.store = create_agent_state_storage("helper", tmp_path)
    owner = live_turn_tools_for_test(
        CliTurnOwner(old.runtime_context.execution_identity, "turn", "run"),
        catalog=old,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    owner.shell_env = _SHELL_ENV

    async def retire() -> None:
        retiring.set()
        await owner.retire_binding()

    await capture_bash_batch(owner, ("old-bash", {"command": "old"}), ("too-late", {"command": "late"}))
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as tasks:
        active = tasks.create_task(owner.execute_bash(key, {"args": "old"}, "old-bash"))
        await running.wait()
        retirement = tasks.create_task(retire())
        await retiring.wait()
        try:
            assert not retirement.done()
            assert old.owns(await old.bind(key))
            with pytest.raises(ValueError, match="Bash binding is unavailable"):
                await owner.execute_bash(key, {"args": "late"}, "too-late")
        finally:
            release.set()
        assert (await active).content == "old"
    with pytest.raises(RuntimeError, match="closed"):
        await old.bind(key)
    with pytest.raises(CliBashWindowRequiredError, match="sent no window"):
        await owner.operation(window=None, operation=ToolListOperation(operation="tools.list"))
    with pytest.raises(CliBashWindowRequiredError, match="Bash call has ended"):
        await owner.operation(
            window="bash",
            operation=ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="state", function="change"),
        )
    new = await _catalog(
        tmp_path,
        [_toolkit("shell", run_shell_command), _toolkit("state", change)],
    )
    new.store = create_agent_state_storage("helper", tmp_path)
    owner.bind_catalog(new)

    async with response_cli_lifetime():
        await capture_bash_batch(owner, ("new-bash", {"command": "new"}))
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            outcome = await owner.execute_bash(ToolKey("shell", "run_shell_command"), {"args": "new"}, "new-bash")
    assert outcome.content == "drained"
    assert calls == ["new binding"]
    assert (await owner.get_call(receipts[0]["call_id"]))["parent_bash_call_id"] == "new-bash"
    await owner.close()


@pytest.mark.asyncio
async def test_cancelling_outer_io_cancels_and_joins_admitted_work(
    tmp_path: Path,
) -> None:

    started = asyncio.Event()
    cleaned = asyncio.Event()
    shutdown_seen = []

    async def run_shell_command(args: str) -> str:
        await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="state", function="wait"),
        )
        await asyncio.Event().wait()
        return "unreachable"

    async def wait() -> str:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            shutdown_seen.append(owner.close_for_shutdown)
            cleaned.set()
        return "unreachable"

    async def authorize(key, arguments):
        return None

    catalog = await _catalog(
        tmp_path,
        [_toolkit("shell", run_shell_command), _toolkit("state", wait)],
    )
    catalog.store = create_agent_state_storage("helper", tmp_path)
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    owner.shell_env = _SHELL_ENV

    async with response_cli_lifetime():
        await capture_bash_batch(owner, ("cancel-bash", {"command": "wait"}))
        task = asyncio.create_task(
            owner.execute_bash(ToolKey("shell", "run_shell_command"), {"args": "wait"}, "cancel-bash"),
        )
        await asyncio.wait_for(started.wait(), SETTLE_TIMEOUT_SECONDS)
        request_task_cancel(task, process_shutdown=True)
        # The deadline sits inside the raises check, or its own cancellation would pass for the task's.
        with pytest.raises(asyncio.CancelledError):
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                await task
    assert cleaned.is_set()
    assert shutdown_seen == [True]
    await owner.close()


@pytest.mark.asyncio
async def test_admission_closes_at_quiescence_and_rejects_later_submission(
    tmp_path: Path,
) -> None:

    running = asyncio.Event()
    release = asyncio.Event()
    called = []

    async def change(value: str) -> str:
        called.append(value)
        if value == "old":
            running.set()
            await release.wait()
        return value

    async def authorize(key, arguments):
        return None

    catalog = await _catalog(tmp_path, [_toolkit("state", change)])
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    leave = asyncio.Event()

    async def first_window():
        async with owner._window("old-bash"):
            await leave.wait()

    window = asyncio.create_task(first_window())
    await asyncio.sleep(0)
    old_window = next(iter(owner._windows))
    old = await owner.operation(
        window=old_window,
        operation=ToolCallOperation(
            operation="tools.call",
            call_id=uuid4(),
            toolkit="state",
            function="change",
            arguments={"value": "old"},
        ),
    )
    await running.wait()
    leave.set()
    await asyncio.sleep(0)
    late = await owner.operation(
        window=old_window,
        operation=ToolCallOperation(
            operation="tools.call",
            call_id=uuid4(),
            toolkit="state",
            function="change",
            arguments={"value": "later"},
        ),
    )
    assert not window.done()
    assert (await owner.get_call(late["call_id"]))["parent_bash_call_id"] == "old-bash"
    release.set()
    await window
    assert called == ["old", "later"]
    assert (await owner.get_call(old["call_id"]))["parent_bash_call_id"] == "old-bash"
    with pytest.raises(CliBashWindowRequiredError, match="Bash call has ended"):
        await owner.operation(
            window=old_window,
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit="state",
                function="change",
                arguments={"value": "after"},
            ),
        )
    async with owner._window("next-bash"):
        pass
    assert called == ["old", "later"]
    await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "toolkit"),
    [("Metadata", "tool12"), ("TOOL12 unrelated", None)],
    ids=["toolkit-filter", "ranked"],
)
async def test_cursor_discovery_and_deferred_describe_require_window(
    tmp_path: Path,
    query: str,
    toolkit: str | None,
) -> None:

    loaded = []
    authorized = []

    async def authorize(key, arguments):
        authorized.append(key)
        # Like the production minimal-mode callback, authorization binds the requested key first.
        await catalog.bind(key)

    catalog = await _catalog(tmp_path, [])
    for index in range(15):

        async def factory(index=index):
            loaded.append(index)

            async def selected() -> str:
                """Return the selected item."""
                return "selected"

            return _toolkit(f"tool{index}", selected, instructions=f"Select with tool {index}.")

        catalog.add_deferred(DeferredAgentToolkit(f"tool{index}", f"Metadata {index}", factory))
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    operation = ToolDescribeOperation(operation="tools.describe", toolkit="tool12", function="selected")
    with pytest.raises(CliBashWindowRequiredError, match="Bash call has ended"):
        await owner.operation(window="describe-bash", operation=operation)
    assert loaded == []
    async with owner._window("describe-bash") as window:
        names = []
        cursor = None
        while True:
            page = await owner.operation(
                window=window,
                operation=ToolListOperation(operation="tools.list", cursor=cursor, limit=4),
            )
            names.extend(item["toolkit"] for item in page["items"])
            assert all("input_schema" not in item for item in page["items"])
            cursor = page["next_cursor"]
            if cursor is None:
                break
        assert names == [f"tool{index}" for index in range(15)]
        assert loaded == []
        search = await owner.operation(
            window=window,
            operation=ToolSearchOperation(operation="tools.search", query=query, toolkit=toolkit, limit=1),
        )
        assert [item["toolkit"] for item in search["items"]] == ["tool12"]
        descriptor = await owner.operation(window=window, operation=operation)
        assert descriptor == {
            "toolkit": "tool12",
            "function": "selected",
            "description": "Return the selected item.",
            "input_schema": {"type": "object", "properties": {}, "required": []},
            "instructions": ["Select with tool 12."],
        }
        with pytest.raises(CliOperationError, match=r"^No toolkit 'unassigned'$"):
            await owner.operation(
                window=window,
                operation=ToolDescribeOperation(operation="tools.describe", toolkit="unassigned", function="selected"),
            )
        unknown = "Toolkit 'tool3' has no function 'send'; its functions: selected"
        with pytest.raises(CliOperationError, match=f"^{unknown}$"):
            await owner.operation(
                window=window,
                operation=ToolDescribeOperation(operation="tools.describe", toolkit="tool3", function="send"),
            )
        receipt = await owner.operation(
            window=window,
            operation=ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="tool3", function="send"),
        )
        receipt = await settled_receipt(owner, receipt["call_id"])
        assert (receipt["status"], receipt["outcome"]) == ("failed", unknown)
    assert loaded == [12, 3]
    assert ToolKey("tool12", "selected") in authorized
    await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("scratch_configured", [False, True], ids=["refused", "filtered"])
async def test_missing_worker_command_reports_only_a_real_auxiliary_scratch_refusal(
    tmp_path: Path,
    scratch_configured: bool,
) -> None:
    """A catalog miss cannot authorize a filtered worker command or invent a refusal from the wrong backend."""

    async def run_shell_command(args: str) -> str:
        pytest.fail(f"The ordinary shell must not receive this worker call: {args}")

    async def run_worker_command(worker: str, args: str) -> str:
        pytest.fail(f"The filtered worker command must not run: {worker}, {args}")

    catalog = await _catalog(
        tmp_path,
        [_toolkit("shell", run_shell_command, run_worker_command)],
        include=lambda function: function.name != "run_worker_command",
    )
    context = catalog.runtime_context
    assert context is not None
    config = Config.model_validate(
        {
            "defaults": {"allow_shell_without_worker": True},
            "agents": {
                "helper": {"display_name": "Helper", "tools": ["shell"], "worker_tools": [], "named_workers": 1},
            },
        },
    )
    worker_env = {
        "MINDROOM_WORKER_BACKEND": "docker",
        "MINDROOM_SCRATCH_WORKER_BACKEND": "kubernetes",
        "MINDROOM_SANDBOX_PROXY_TOKEN": "test-docker-token",
        "MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": "test-scratch-token",
    }
    if scratch_configured:
        worker_env["MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE"] = "https://workers.example.org/{worker}"
    catalog.authority = replace(
        context,
        config=config,
        runtime_paths=replace(context.runtime_paths, process_env=worker_env),
        turn_id="turn",
        _matrix_reply_available=True,
        _interactive_reply_author=(context.requester_id, context.requester_id),
    )

    async def authorize(key, arguments):
        await catalog.bind(key)

    owner = live_turn_tools_for_test(
        CliTurnOwner(context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=None,
    )
    try:
        with idle_worker_cleanup_owner(auxiliary_scratch=True):
            async with owner._window("worker-bash") as window:
                queued = await owner.operation(
                    window=window,
                    operation=ToolCallOperation(
                        operation="tools.call",
                        call_id=uuid4(),
                        toolkit="shell",
                        function="run_worker_command",
                        arguments={"worker": "build", "args": "true"},
                    ),
                )
                receipt = await settled_receipt(owner, queued["call_id"])
        assert receipt["status"] == "failed"
        if scratch_configured:
            assert receipt.get("error_kind") is None
            assert receipt["outcome"] == (
                "Toolkit 'shell' has no function 'run_worker_command'; its functions: run_shell_command"
            )
        else:
            assert receipt["error_kind"] == "named_worker_refusal"
            assert receipt["outcome"] == "Auxiliary scratch requires MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE."
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_refused_tool_requests_are_caller_safe_rejections(tmp_path: Path) -> None:
    """Revoked authority cannot expose the denial reason or disclose argument validation details."""

    def selected(value: int) -> str:
        pytest.fail(f"Unauthorized tool must not run: {value}")

    async def authorize(key, arguments):
        msg = "Current configuration no longer permits this CLI catalog"
        raise PermissionError(msg)

    catalog = await _catalog(tmp_path, [_toolkit("state", selected)])
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    async with owner._window("bash") as window:
        with pytest.raises(CliOperationError, match="Tool is unavailable"):
            await owner.operation(
                window=window,
                operation=ToolDescribeOperation(operation="tools.describe", toolkit="state", function="selected"),
            )
        receipt = await owner.operation(
            window=window,
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit="state",
                function="selected",
            ),
        )
        receipt = await settled_receipt(owner, receipt["call_id"])
        assert (receipt["status"], receipt["outcome"]) == ("failed", "Tool is unavailable or arguments are invalid")
    await owner.close()


@pytest.mark.asyncio
async def test_live_turn_bounds_receipts_and_concurrent_operations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A runaway Bash loop cannot grow one response's orchestrator-side CLI state without limit."""
    release = asyncio.Event()

    async def slow() -> str:
        await release.wait()
        return "done"

    async def authorize(key, arguments):
        return None

    catalog = await _catalog(tmp_path, [_toolkit("state", slow)])
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    monkeypatch.setattr(turn, "_MAX_ACTIVE_OPERATIONS", 1)
    monkeypatch.setattr(turn, "_MAX_CALL_RECEIPTS", 2)

    def call() -> ToolCallOperation:
        return ToolCallOperation(operation="tools.call", call_id=uuid4(), toolkit="state", function="slow")

    async with owner._window("bash") as window:
        first = await owner.operation(window=window, operation=call())
        with pytest.raises(CliOperationError, match="at once"):
            await owner.operation(window=window, operation=call())
        release.set()
        assert (await settled_receipt(owner, first["call_id"]))["status"] == "completed"
        await owner.operation(window=window, operation=call())
        with pytest.raises(CliOperationError, match="already holds 2"):
            await owner.operation(window=window, operation=call())
    await owner.close()


@pytest.mark.asyncio
async def test_owner_rejects_catalog_bound_to_another_execution_identity(
    tmp_path: Path,
) -> None:

    catalog = await _catalog(tmp_path, [])

    async def authorize(key, arguments):
        return None

    with pytest.raises(ValueError, match="identity"):
        live_turn_tools_for_test(
            CliTurnOwner(
                replace(
                    catalog.runtime_context.execution_identity,
                    requester_id="@other:test",
                ),
                "turn",
                "run",
            ),
            catalog=catalog,
            authorize=authorize,
            output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
        )


@pytest.mark.asyncio
async def test_context_page_caps_complete_unicode_envelope(tmp_path: Path) -> None:

    catalog = await _catalog(tmp_path, [])

    async def authorize(key, arguments):
        return None

    context = "😀" * 20000
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
        context={"instructions": context},
    )
    async with owner._window("context") as window:
        first = await owner.operation(
            window=window,
            operation=ContextReadOperation(operation="context.read", name="instructions", limit=65536),
        )
        assert len(canonical_json(first).encode()) <= 65536
        assert first["next_offset"] is not None
        second = await owner.operation(
            window=window,
            operation=ContextReadOperation(
                operation="context.read",
                name="instructions",
                offset=first["next_offset"],
                limit=65536,
            ),
        )
        assert first["text"] + second["text"] == context
        assert second["next_offset"] is None
    await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("large_result", "allow_output_files"),
    [(False, True), (True, True), (True, False)],
    ids=["small", "auto-saved", "inline-only"],
)
async def test_live_call_retains_frozen_arguments_and_bounds_terminal_output(
    tmp_path: Path,
    *,
    large_result: bool,
    allow_output_files: bool,
) -> None:

    called = []

    async def change(value: str) -> str:
        called.append(value)
        return "x" * 65536 if large_result else value

    async def authorize(key, arguments):
        return None

    toolkit = _toolkit("state", change)
    (function,) = toolkit.functions
    toolkit = replace(toolkit, functions=(replace(function, allow_output_files=allow_output_files),))
    catalog = await _catalog(tmp_path, [toolkit])
    (tmp_path / "workspace").mkdir()
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    operation = ToolCallOperation(
        operation="tools.call",
        call_id=uuid4(),
        toolkit="state",
        function="change",
        arguments={"value": "original"},
    )
    original = operation.model_copy(deep=True)
    async with owner._window("bash") as window:
        await owner.operation(window=window, operation=operation)
        operation.arguments["value"] = "mutated"
    receipt = await owner.operation(window=None, operation=original)
    assert called == ["original"]
    assert receipt["status"] == "completed"
    outcome = ToolCallReceipt.model_validate(receipt).outcome
    if large_result and not allow_output_files:
        assert isinstance(outcome, str)
        assert outcome.startswith("xxxx")
        assert outcome.endswith("... (truncated)")
        assert len(canonical_json(outcome).encode()) <= 16 * 1024
        assert not list((tmp_path / "workspace").iterdir())
    elif large_result:
        # The full output is saved to the agent's workspace, and the receipt that fits its budget references it.
        assert isinstance(outcome, dict)
        saved = outcome["mindroom_tool_output"]
        assert saved["status"] == "saved_to_file"
        assert (tmp_path / "workspace" / saved["path"]).read_text() == "x" * 65536
        assert len(canonical_json(outcome).encode()) <= 16 * 1024
    else:
        assert outcome == "original"
    await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_result", [False, True], ids=["ordinary", "raw"])
async def test_live_call_without_output_files_retains_parent_media(tmp_path: Path, raw_result: bool) -> None:
    """Opted-out CLI calls return media to the shell without writing text or media to its workspace."""
    text = "x" * (64 * 1024)
    payload = {"report": text}
    image = Image(content=b"png", mime_type="image/png")

    async def produce() -> ToolValue:
        return ToolValue(content=text, structured_content=payload, images=(image,))

    toolkit = _toolkit("state", produce)
    (function,) = toolkit.functions
    toolkit = replace(toolkit, functions=(replace(function, allow_output_files=False),))
    owner = await _native_owner(tmp_path, [], _allow, extra_toolkits=(toolkit,))

    async def command() -> str:
        window = cli_window()
        operation = ToolCallOperation(
            operation="tools.call",
            call_id=uuid4(),
            toolkit="state",
            function="produce",
            raw_result=raw_result,
        )
        await owner.operation(window=window, operation=operation)
        call_id = str(operation.call_id)
        receipt = await owner.get_call(call_id, wait=SETTLE_TIMEOUT_SECONDS, window=window)
        assert (receipt["status"], receipt["error_kind"]) == ("completed", None)
        if raw_result:
            assert receipt["result_ref"] is True
            assert json.loads(owner.get_call_result(call_id, window=window)) == {
                "content": payload,
                "attachments": [{"kind": "image", "mime_type": "image/png"}],
            }
        else:
            outcome = receipt["outcome"]
            assert isinstance(outcome, str)
            assert outcome.endswith("... (truncated)")
            assert len(canonical_json(outcome).encode()) <= 16 * 1024
        return "shell done"

    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            result = await owner.run_native_shell(command)
    finally:
        await owner.close()
    assert isinstance(result, ToolValue)
    assert result.images == (image,)
    assert not list((tmp_path / "workspace").iterdir())


@pytest.mark.asyncio
async def test_cli_preserves_plugin_result_fields_beside_a_saved_output(tmp_path: Path) -> None:
    from mindroom.tool_system.output_files import saved_tool_output_receipt  # noqa: PLC0415

    result = {
        "finding": "needs-review",
        "mindroom_tool_output": saved_tool_output_receipt(path="findings.txt", byte_count=10, output_format="text"),
    }

    async def inspect_findings():
        return result

    async def authorize(key, arguments):
        return None

    catalog = await _catalog(tmp_path, [_toolkit("analysis", inspect_findings)])
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    try:
        async with owner._window("bash") as window:
            queued = await owner.operation(
                window=window,
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="analysis",
                    function="inspect_findings",
                ),
            )
            receipt = await settled_receipt(owner, queued["call_id"])
        assert receipt["status"] == "completed"
        assert receipt["outcome"] == str(result)
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_nested_shell_submits_child_after_outer_shell_returns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    nested_entered = asyncio.Event()
    outer_returning = asyncio.Event()
    draining = asyncio.Event()
    hooks = []

    async def run_shell_command(args: str) -> str:
        if args == "outer":
            await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="shell",
                    function="run_shell_command",
                    arguments={"args": "nested"},
                ),
            )
            await nested_entered.wait()
            outer_returning.set()
            return "outer complete"
        nested_entered.set()
        await outer_returning.wait()
        # Submit while the outer window drains, after its command returned.
        await draining.wait()
        child = await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit="state",
                function="change",
            ),
        )
        receipt = await settled_receipt(owner, child["call_id"])
        assert receipt["status"] == "completed"
        assert receipt["parent_bash_call_id"] == "bash-drain"
        return "nested complete"

    async def change() -> str:
        catalog.run.session_state["changed"] = True
        return "child complete"

    async def hook(call, call_next):
        if call.function.name != "run_shell_command":
            return await call_next(call.arguments)
        hooks.append(("before", call.arguments["args"]))
        result = await call_next(call.arguments)
        hooks.append(("after", call.arguments["args"]))
        return result

    catalog = await _catalog(
        tmp_path,
        [_toolkit("shell", run_shell_command), _toolkit("state", change)],
        middleware=(hook,),
    )
    catalog.store = create_agent_state_storage("helper", tmp_path)

    async def authorize(key, arguments):
        return None

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    owner.shell_env = _SHELL_ENV
    drain_window = owner._drain_window

    async def observed_drain(window: str) -> None:
        draining.set()
        await drain_window(window)

    monkeypatch.setattr(owner, "_drain_window", observed_drain)

    try:
        async with response_cli_lifetime():
            await capture_bash_batch(owner, ("bash-drain", {"command": "outer"}))
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                outcome = await owner.execute_bash(
                    ToolKey("shell", "run_shell_command"),
                    {"args": "outer"},
                    "bash-drain",
                )
            assert outcome.content == "outer complete"
        assert catalog.run.session_state["changed"] is True
        assert hooks == [("before", "outer"), ("before", "nested"), ("after", "nested"), ("after", "outer")]
    finally:
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("before_start", [False, True])
@pytest.mark.parametrize("inferred", [False, True], ids=["qualified", "inferred"])
async def test_admitted_describe_waiter_settles_when_its_task_is_cancelled(
    tmp_path: Path,
    *,
    before_start: bool,
    inferred: bool,
) -> None:

    entered = asyncio.Event()
    catalog = await _catalog(tmp_path, [_toolkit("prepared", _named_tool("selected"))] if inferred else [])

    async def block():
        entered.set()
        await asyncio.Event().wait()
        pytest.fail("cancelled description must not finish")

    if not inferred:
        catalog.add_deferred(DeferredAgentToolkit("deferred", "Deferred tools", block))

    async def authorize(_key, _arguments):
        if inferred:
            await block()

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    try:
        async with owner._window("bash") as window:
            describe = asyncio.create_task(
                owner.operation(
                    window=window,
                    operation=ToolDescribeOperation(
                        operation="tools.describe",
                        toolkit="selected" if inferred else "deferred",
                        function=None if inferred else "selected",
                    ),
                ),
            )
            await asyncio.sleep(0)
            if before_start:
                # Exactly the same cancellation used by owner teardown, before
                # the admitted coroutine can execute its first instruction.
                for task in owner._active:
                    task.cancel()
            else:
                await entered.wait()
            await owner.close()
        assert entered.is_set() is not before_start
        assert describe.done(), "owner teardown abandoned its admitted describe HTTP waiter"
        with pytest.raises(CliAuthenticationError):
            await describe
    finally:
        describe.cancel()
        await asyncio.gather(describe, return_exceptions=True)
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_bash_waits_for_exact_native_approval_without_holding_catalog(tmp_path: Path, approved: bool) -> None:

    effects = []
    waiting = asyncio.Event()
    decide = asyncio.Event()

    async def run_shell_command(args: str) -> str:
        catalog.run.session_state["before_pause"] = True
        receipt = await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                call_id=uuid4(),
                toolkit="actions",
                function="action",
                arguments={"value": "exact\nvalue"},
            ),
        )
        receipt = await settled_receipt(owner, receipt["call_id"])
        assert receipt["status"] == ("completed" if approved else "failed")
        return "Bash finished after decision"

    def action(value: str) -> str:
        effects.append(value)
        return value

    catalog = await _catalog(
        tmp_path,
        [_toolkit("shell", run_shell_command), _function(action, requires_confirmation=True)],
    )
    catalog.store = create_agent_state_storage("helper", tmp_path)

    async def pause(paused):
        assert not catalog._lock.locked()
        assert paused.cli_call["arguments"] == {"value": "exact\nvalue"}
        assert paused.cli_call["parent_bash_call_id"] == "outer"
        assert paused.tool_trace[0].parent_bash_call_id == "outer"
        assert paused.tool_trace[0].toolkit_name == "actions"
        assert stored_session_state(catalog.store, "session")["before_pause"] is True
        waiting.set()
        await decide.wait()
        requirement = paused.requirements[0]
        if approved:
            requirement.confirm()
        else:
            requirement.reject("Denied by requester")
        return (requirement,)

    catalog.authority = replace(catalog.runtime_context, cli_approval_handler=pause)

    async def authorize(key, arguments):
        pass

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    owner.shell_env = _SHELL_ENV

    async with response_cli_lifetime():
        await capture_bash_batch(owner, ("outer", {"command": "work"}))
        task = asyncio.create_task(
            owner.execute_bash(ToolKey("shell", "run_shell_command"), {"args": "work"}, "outer"),
        )
        try:
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                await waiting.wait()
                assert not task.done()
                assert effects == []
                decide.set()
                assert (await task).content == "Bash finished after decision"
        finally:
            await owner.close()
            await asyncio.gather(task, return_exceptions=True)
    assert effects == (["exact\nvalue"] if approved else [])


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_shell_refusal")
async def test_minimal_bash_propagates_shell_outcome_and_breaker_flags(tmp_path: Path) -> None:
    """Minimal-mode execute_bash propagates is_error and counts_as_tool_failure across exits, timeouts, and bad args."""
    from mindroom.config.agent import AgentConfig  # noqa: PLC0415
    from mindroom.config.main import Config  # noqa: PLC0415
    from mindroom.config.models import DefaultsConfig  # noqa: PLC0415
    from mindroom.constants import resolve_runtime_paths  # noqa: PLC0415
    from mindroom.tool_system.metadata import get_tool_by_name  # noqa: PLC0415
    from mindroom.tool_system.registry import builtin_tool_registry  # noqa: PLC0415

    paths = resolve_runtime_paths(config_path=tmp_path / "c.yaml", storage_path=tmp_path / "s", process_env={})
    cfg = Config(
        defaults=DefaultsConfig(allow_shell_without_worker=True),
        agents={"c": AgentConfig(display_name="C", tools=["shell"])},
    )
    kit = get_tool_by_name(
        "shell",
        paths,
        runs_in_worker=False,
        worker_target=None,
        runtime_config=cfg,
        tool_init_overrides={"base_dir": str(tmp_path)},
        tools=builtin_tool_registry(),
    )
    owner = await _native_owner(
        tmp_path,
        [],
        _allow,
        extra_toolkits=(replace(adapt_toolkit(kit, key="shell"), name="shell"),),
    )
    try:
        async with response_cli_lifetime():
            for cid, args, expected, prefix in (
                ("fail", {"args": "echo bad >&2; exit 4"}, (True, False), "Exit code 4\nStderr:\nbad"),
                (
                    "to",
                    {"args": "echo slow; sleep 30", "kill_after": 1},
                    (True, False),
                    "Stopped after 1s.\nOutput:\nslow",
                ),
                ("bad-to", {"args": "echo hi", "kill_after": 0}, (True, True), "Error: kill_after"),
                ("ok", {"args": "echo hi; echo note >&2"}, (False, True), "hi\nStderr:\nnote"),
            ):
                await capture_bash_batch(owner, (cid, {"command": str(args["args"])}))
                out = await owner.execute_bash(ToolKey("shell", "run_shell_command"), args, cid)
                assert (out.is_error, out.counts_as_tool_failure) == expected
                assert out.content.startswith(prefix)
    finally:
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("withhold", [False, True], ids=["kept", "withheld"])
async def test_minimal_bash_delivers_cli_media_on_nonzero_exit_and_drops_when_withheld(
    tmp_path: Path,
    withhold: bool,
) -> None:
    """Minimal bash delivers inner CLI media to the model on non-zero exit and drops it when withheld."""
    from mindroom.agent_loop.tools import tool_result_message  # noqa: PLC0415
    from mindroom.hooks.context import ToolResultTransformContext  # noqa: PLC0415
    from mindroom.hooks.types import EVENT_TOOL_RESULT_TRANSFORM  # noqa: PLC0415
    from mindroom.llm.runs import ToolExecution  # noqa: PLC0415

    async def produce() -> ToolValue:
        return ToolValue(content="shot", images=(Image(content=b"png-bash", mime_type="image/png"),))

    async def run_shell_command(args: str) -> ToolOutcome:
        assert (await _call_receipt(owner, "produce"))["status"] == "completed"
        return ToolOutcome(content=f"Exit code 2\n{args}", is_error=True, counts_as_tool_failure=False)

    @hook(EVENT_TOOL_RESULT_TRANSFORM)
    async def block(ctx: ToolResultTransformContext) -> None:
        if ctx.tool_name == "run_shell_command":
            raise RuntimeError("withheld")  # noqa: EM101

    reg = HookRegistry.from_plugins([_plugin("guard", [block])]) if withhold else HookRegistry.empty()
    shell = (_toolkit("shell", run_shell_command),)
    owner = await _native_owner(tmp_path, [produce], _allow, (detached_policy(reg),), HookBindings(reg), shell)
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await capture_bash_batch(owner, ("bash-media", {"args": "fail"}))
            out = await owner.execute_bash(ToolKey("shell", "run_shell_command"), {"args": "fail"}, "bash-media")
    finally:
        await owner.close()

    assert (out.is_error, out.counts_as_tool_failure) == (True, withhold)
    ex = ToolExecution(tool_call_id="bash-media", tool_name="bash", is_error=out.is_error, result=out.content)
    msg = tool_result_message(ex, media=out)
    assert [img.content for img in msg.images or ()] == ([] if withhold else [b"png-bash"])


def _named_tool(name: str) -> Callable[[], str]:
    def fn() -> str:
        return name

    fn.__name__ = name
    return fn


def _deferred_toolkit(
    name: str,
    tools: list[object],
    loaded: list[str] | None = None,
    *,
    functions: frozenset[str] | None = None,
) -> DeferredAgentToolkit:
    async def factory():
        if loaded is not None:
            loaded.append(name)
        return adapt_toolkit(Toolkit(name=name, tools=tools))

    return DeferredAgentToolkit(name, name, factory, functions)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "status", "detail"),
    [
        pytest.param(OSError("private settings"), 422, "No toolkit 'read_digest'", id="io"),
        pytest.param(PermissionError("private policy"), 422, "No toolkit 'read_digest'", id="denied"),
        pytest.param(CliAuthenticationError("private authority"), 401, "Agent CLI authority is unavailable", id="auth"),
        pytest.param(CliCatalogReloadedError("Configuration reloaded"), 422, "Configuration reloaded", id="reload"),
        pytest.param(None, 422, "Invalid Agent CLI operation", id="stale"),
    ],
)
async def test_inferred_describe_does_not_expose_setup_errors_or_mask_control_flow(
    tmp_path: Path,
    failure: Exception | None,
    status: int,
    detail: str,
) -> None:
    catalog = await _catalog(tmp_path, [_toolkit("gazette", _named_tool("read_digest"))])

    async def authorize(key, _arguments):
        if key == ToolKey("gazette", "read_digest"):
            if failure is not None:
                raise failure
            owner.end_run_for_reload()

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    registry = TurnToolRegistry()
    registry.register(owner)
    grant = owner.issue(now_ns=time.time_ns(), expires_at_ns=time.time_ns() + 10**12)
    app = FastAPI()
    app.include_router(router)
    bind_agent_cli_registry(app, registry)
    try:
        metadata = catalog.metadata()
        async with (
            owner._window("bash") as window,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                base_url="http://test",
                headers={"Authorization": f"Bearer {grant.raw_token}", AGENT_CLI_WINDOW_HEADER: window},
            ) as client,
        ):
            request = {"operation": "tools.describe", "toolkit": "read_digest", "require_single": True}
            response = await client.post("/api/agent-cli/operations", json=request)
            assert response.status_code == status
            assert response.json() == {"detail": detail}
            assert catalog.metadata() == metadata
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_describe_without_function_resolves_singletons_and_dedups_overflow(tmp_path: Path) -> None:
    loaded: list[str] = []
    props = {f"p_{i}": {"type": "string", "description": "value " * 60} for i in range(400)}
    big_fn = passthrough_tool(name="huge", parameters={"type": "object", "properties": props})(lambda **_: "ok")
    catalog = await _catalog(
        tmp_path,
        [_toolkit("eager", _named_tool("solo")), adapt_toolkit(Toolkit(name="big", tools=[big_fn]))],
    )
    catalog.add_deferred(_deferred_toolkit("attachments", [_named_tool("attachment")], loaded))
    catalog.add_deferred(_deferred_toolkit("workflow", [_named_tool("workflow_write")], loaded))
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    try:
        async with owner._window("bash") as window:
            for toolkit, expected in (
                ("eager", ("eager", "solo")),
                ("attachments", ("attachments", "attachment")),
                ("workflow", ("workflow", "workflow_write")),
            ):
                op = ToolDescribeOperation(operation="tools.describe", toolkit=toolkit, require_single=True)
                described = await owner.operation(window=window, operation=op)
                assert (described["toolkit"], described["function"]) == expected
                assert "output_schema" not in described
                assert "returns" not in described

            with pytest.raises(CliOperationError, match=r"^No toolkit 'dynamic_workflow'$"):
                await owner.operation(
                    window=window,
                    operation=ToolDescribeOperation(operation="tools.describe", toolkit="dynamic_workflow"),
                )

            short = await owner.operation(
                window=window,
                operation=ToolDescribeOperation(operation="tools.describe", toolkit="big"),
            )
            explicit = await owner.operation(
                window=window,
                operation=ToolDescribeOperation(operation="tools.describe", toolkit="big", function="huge"),
            )
            assert (short["toolkit"], short["function"]) == ("big", "huge")
            assert short["context"]["name"] == explicit["context"]["name"]
            assert len(owner._schema_documents) == 1
    finally:
        await owner.close()
    assert loaded == ["attachments", "workflow"]


@pytest.mark.asyncio
@pytest.mark.parametrize("prepared", [False, True], ids=["deferred", "already-prepared"])
@pytest.mark.parametrize("singleton", [False, True], ids=["multi", "singleton"])
async def test_exact_function_collision_uses_bound_toolkit_cardinality(
    tmp_path: Path,
    *,
    prepared: bool,
    singleton: bool,
) -> None:
    """A bare collision never builds a toolkit; checked cardinality can allow an exact call later."""
    loaded: list[str] = []
    name = "mcp_almanac"
    catalog = await _catalog(tmp_path, [_toolkit("mcp_library", _named_tool(name))])
    names = ["read_index"] if singleton else ["read_index", "read_entry"]
    catalog.add_deferred(
        _deferred_toolkit(
            name,
            [_named_tool(function) for function in names],
            loaded,
            functions=frozenset({"read_index", "read_entry"}),
        ),
    )
    catalog.add_deferred(
        _deferred_toolkit("unrelated", [_named_tool("read_other")], loaded, functions=frozenset({"read_other"})),
    )
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    try:
        async with owner._window("bash") as window:
            selector = ToolDescribeOperation(operation="tools.describe", toolkit=name, require_single=True)
            explicit = selector.model_copy(update={"function": "read_index"})
            discovery = selector.model_copy(update={"require_single": False})
            if prepared:
                await owner.operation(window=window, operation=explicit)
            else:
                with pytest.raises(CliOperationError, match=r"^Tool is unavailable$"):
                    await owner.operation(window=window, operation=selector)
                assert loaded == []
                await owner.operation(window=window, operation=discovery)
            qualified = selector.model_copy(update={"toolkit": "mcp_library", "function": name})
            exact = await owner.operation(window=window, operation=qualified)
            assert (exact["toolkit"], exact["function"]) == ("mcp_library", name)
            if singleton:
                with pytest.raises(CliOperationError, match=r"^Tool is unavailable$"):
                    await owner.operation(window=window, operation=selector)
            else:
                assert await owner.operation(window=window, operation=selector) == exact
            assert loaded == [name]

            local = await owner.operation(window=window, operation=explicit)
            assert (local["toolkit"], local["function"]) == (name, "read_index")
            group = await owner.operation(window=window, operation=discovery)
            if singleton:
                assert group == local
            else:
                assert isinstance(functions := group["functions"], list)
                assert {function["function"] for function in functions} == set(names)
            assert loaded == [name]
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_cold_multi_function_shorthand_cannot_select_its_own_exact_name(tmp_path: Path) -> None:
    """An exact match discovered by the cold lookup is eligible only on a later lookup."""
    catalog = await _catalog(tmp_path, [])
    catalog.add_deferred(_deferred_toolkit("scheduler", [_named_tool("scheduler"), _named_tool("list_schedules")]))
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    try:
        async with owner._window("bash") as window:
            selector = ToolDescribeOperation(operation="tools.describe", toolkit="scheduler", require_single=True)
            assert not catalog.prepared_keys("scheduler")
            with pytest.raises(
                CliOperationError,
                match=r"^Toolkit 'scheduler' has multiple functions: list_schedules, scheduler; specify TOOLKIT\.FUNCTION$",
            ):
                await owner.operation(window=window, operation=selector)
            descriptor = await owner.operation(window=window, operation=selector)
            assert (descriptor["toolkit"], descriptor["function"]) == ("scheduler", "scheduler")
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_unbuilt_singleton_shorthand_does_not_open_a_competing_namespace(tmp_path: Path) -> None:
    """A named singleton can load beside an opaque toolkit, but not when a prepared function owns its name."""
    loaded: list[str] = []
    catalog = await _catalog(tmp_path, [_toolkit("other", _named_tool("press"), _named_tool("inspect"))])
    for name, actual in (("capture", "screenshot"), ("sleep", "sleep"), ("press", "press_copy")):
        catalog.add_deferred(
            _deferred_toolkit(name, [_named_tool(actual)], loaded, functions=frozenset({name, actual})),
        )
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    try:
        async with owner._window("bash") as window:
            for name, actual in (("capture", "screenshot"), ("sleep", "sleep")):
                if name == "sleep":
                    catalog.add_deferred(_deferred_toolkit("opaque", [_named_tool("read_other")], loaded))
                selector = ToolDescribeOperation(operation="tools.describe", toolkit=name, require_single=True)
                described = await owner.operation(window=window, operation=selector)
                qualified = selector.model_copy(update={"function": actual})
                assert described == await owner.operation(window=window, operation=qualified)
            for name, message in (
                ("press", "Tool is unavailable"),
                ("inspect", "No toolkit 'inspect'"),
                ("absent", "No toolkit 'absent'"),
            ):
                selector = ToolDescribeOperation(operation="tools.describe", toolkit=name, require_single=True)
                with pytest.raises(CliOperationError, match=f"^{message}$"):
                    await owner.operation(window=window, operation=selector)
    finally:
        await owner.close()
    assert loaded == ["capture", "sleep"]


@pytest.mark.asyncio
@pytest.mark.parametrize("declared_names", [frozenset({"sleep"}), None], ids=["explicit-competitor", "opaque"])
async def test_prepared_singleton_shorthand_checks_only_explicit_deferred_collisions(
    tmp_path: Path,
    declared_names: frozenset[str] | None,
) -> None:
    """Opaque toolkits do not block singleton shorthand; explicit colliders do without being built."""
    loaded: list[str] = []
    catalog = await _catalog(tmp_path, [_toolkit("sleep", _named_tool("sleep"))])
    catalog.add_deferred(_deferred_toolkit("other", [_named_tool("read_other")], loaded, functions=declared_names))
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    try:
        async with owner._window("bash") as window:
            selector = ToolDescribeOperation(operation="tools.describe", toolkit="sleep", require_single=True)
            explicit = selector.model_copy(update={"function": "sleep"})
            descriptor = await owner.operation(window=window, operation=explicit)
            discovery = selector.model_copy(update={"require_single": False})
            assert await owner.operation(window=window, operation=discovery) == descriptor
            if declared_names is None:
                assert await owner.operation(window=window, operation=selector) == descriptor
            else:
                with pytest.raises(CliOperationError, match=r"^Tool is unavailable$"):
                    await owner.operation(window=window, operation=selector)
            assert loaded == []
    finally:
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("paged", [False, True], ids=["inline", "paged"])
async def test_describe_includes_output_metadata(tmp_path: Path, *, paged: bool) -> None:
    # Only the output schema pushes this descriptor past the inline limit.
    output_schema = {"type": "object", "description": "Item data. " * (3000 if paged else 1)}
    returns = "The selected item."
    toolkit = _toolkit("data", _named_tool("read_item"))
    (function,) = toolkit.functions
    toolkit = replace(toolkit, functions=(replace(function, output_schema=output_schema, returns=returns),))
    owner = await _native_owner(tmp_path, [], _allow, extra_toolkits=(toolkit,))

    try:
        async with owner._window("bash") as window:
            descriptor = await owner.operation(
                window=window,
                operation=ToolDescribeOperation(operation="tools.describe", toolkit="data"),
            )
            assert ("context" in descriptor) is paged
            if paged:
                page = await owner.operation(
                    window=window,
                    operation=ContextReadOperation(
                        operation="context.read",
                        name=descriptor["context"]["name"],
                        limit=65536,
                    ),
                )
                assert page["next_offset"] is None
                descriptor = json.loads(page["text"])
            assert descriptor["output_schema"] == output_schema
            assert descriptor["returns"] == returns
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_single_function_resolution_rejects_ambiguous_missing_and_empty_toolkits(tmp_path: Path) -> None:
    loaded: list[str] = []
    catalog = await _catalog(
        tmp_path,
        [
            _toolkit("multi", _named_tool("beta"), _named_tool("alpha")),
            _toolkit("collision", _named_tool("solo")),
            _toolkit("other", _named_tool("collision"), _named_tool("file"), _named_tool("press_copy")),
            _toolkit("filesystem", _named_tool("read_file")),
        ],
    )
    catalog.add_deferred(_deferred_toolkit("empty", [], loaded, functions=frozenset()))
    catalog.add_deferred(
        _deferred_toolkit("press", [_named_tool("press_copy")], loaded, functions=frozenset({"press_copy"})),
    )
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    try:
        async with owner._window("bash") as window:
            for toolkit, pattern in (
                ("multi", r"^Toolkit 'multi' has multiple functions: alpha, beta; specify TOOLKIT\.FUNCTION$"),
                ("collision", r"^Tool is unavailable$"),
                ("file", r"^Tool is unavailable$"),
                ("press_copy", r"^No toolkit 'press_copy'$"),
                ("missing", r"^No toolkit 'missing'$"),
                ("empty", r"^Tool is unavailable$"),
                ("empty", r"^Tool is unavailable$"),
            ):
                with pytest.raises(CliOperationError, match=pattern):
                    await owner.operation(
                        window=window,
                        operation=ToolDescribeOperation(
                            operation="tools.describe",
                            toolkit=toolkit,
                            require_single=toolkit in {"multi", "collision", "file"},
                        ),
                    )
            described = await owner.operation(
                window=window,
                operation=ToolDescribeOperation(operation="tools.describe", toolkit="file", function="read_file"),
            )
            assert (described["toolkit"], described["function"]) == ("filesystem", "read_file")
    finally:
        await owner.close()
    assert loaded == ["empty"]


@pytest.mark.asyncio
@pytest.mark.parametrize("paged", [False, True], ids=["inline", "paged"])
async def test_cli_and_python_discover_multi_function_toolkits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    *,
    paged: bool,
) -> None:
    def hidden() -> None:
        pytest.fail("describing a tool must not invoke it")

    async def authorize(key: ToolKey | str, arguments: dict[str, object]) -> None:
        if key == ToolKey("desktop", "hidden"):
            raise PermissionError

    loaded: list[str] = []
    large_text = "📄" * (19000 if paged else 1)
    parameters = {"type": "object", "description": large_text, "properties": {"function": {"type": "string"}}}
    read = passthrough_tool(name="polish", parameters=parameters)(lambda **kwargs: kwargs["function"])
    other = _toolkit("other", _named_tool("solo"))
    owner = await _native_owner(tmp_path, [], authorize, extra_toolkits=(other,))
    owner.catalog.add_deferred(
        _deferred_toolkit(
            "desktop",
            [read, _named_tool("desktop"), hidden],
            loaded,
            functions=frozenset({"polish", "desktop", "hidden"}),
        ),
    )
    owner.catalog.add_deferred(
        _deferred_toolkit("unrelated", [_named_tool("rest")], loaded, functions=frozenset({"rest"})),
    )
    running_api.register(owner)
    grant = owner.issue(now_ns=time.time_ns(), expires_at_ns=time.time_ns() + 10**12)
    address = get_api_server_address()
    assert address is not None
    try:
        async with owner._window("bash") as window:
            for key, value in AgentCliShellEnv(address.base_url, grant.raw_token, window=window).env().items():
                monkeypatch.setenv(key, value)
            cli_list = ["tools", "list", "desktop", "--limit", "1"]
            assert await asyncio.to_thread(cli_main, cli_list) == 0
            listing = json.loads(capsys.readouterr().out)
            assert listing["items"][0]["deferred"] is True
            assert listing["next_cursor"] is None
            assert loaded == []

            assert await asyncio.to_thread(cli_main, ["tools", "call", "polish", '{"function":"first"}']) != 0
            assert "No toolkit 'polish'" in capsys.readouterr().err
            assert loaded == []
            assert await asyncio.to_thread(cli_main, ["tools", "call", "desktop.polish", '{"function":"first"}']) == 0
            receipt = json.loads(capsys.readouterr().out)
            assert (receipt["toolkit"], receipt["function"], receipt["outcome"]) == ("desktop", "polish", "first")
            code = "[tool('polish', function='second'), tool('desktop.polish', function='second'), tool('desktop')]"
            assert await asyncio.to_thread(cli_main, ["python", "-c", code]) == 0
            assert json.loads(capsys.readouterr().out) == ["second", "second", "desktop"]
            assert loaded == ["desktop"]

            assert await asyncio.to_thread(cli_main, ["tools", "describe", "desktop"]) == 0
            described = json.loads(capsys.readouterr().out)
            assert described["toolkit"] == "desktop"
            if paged:
                assert described["context"]["operation"] == "context.read"
            else:
                assert [entry["function"] for entry in described["functions"]] == ["desktop", "polish"]
            assert loaded == ["desktop"]

            assert await asyncio.to_thread(cli_main, cli_list) == 0
            first = json.loads(capsys.readouterr().out)
            assert first["items"][0]["function"] == "polish"
            assert await asyncio.to_thread(cli_main, [*cli_list, "--cursor", first["next_cursor"]]) == 0
            assert json.loads(capsys.readouterr().out)["items"][0]["function"] == "desktop"

            code = """assert any(row["toolkit"] == "other" for row in list_tools())
assert any(row["toolkit"] == "other" for row in list_tools(limit=50))
assert [row["function"] for row in list_tools("desktop", limit=1)] == ["polish"]
assert all(row["toolkit"] == "desktop" for row in list_tools(toolkit="desktop", limit=50))
assert describe_tool("other")["function"] == "solo"
entries = describe_tool("desktop")
assert [row["function"] for row in entries] == ["desktop", "polish"]
assert describe_tool("polish") == describe_tool("desktop.polish") == describe_tool("desktop", "polish") == entries[1]
len(entries[1]["input_schema"]["description"])
"""
            assert await asyncio.to_thread(cli_main, ["python", "-c", code]) == 0
            assert json.loads(capsys.readouterr().out) == len(large_text)
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_shorthand_call_and_explicit_retry_with_same_call_id_execute_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[str] = []

    def attachment(action: str) -> str:
        calls.append(action)
        return f"ran:{action}"

    catalog = await _catalog(tmp_path, [])
    catalog.add_deferred(_deferred_toolkit("attachments", [attachment]))
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    loop = asyncio.get_running_loop()

    class LocalClient:
        def operation(self, payload: dict[str, object]) -> dict[str, object]:
            coro = owner.operation(window=window, operation=parse_operation(payload))
            return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=SETTLE_TIMEOUT_SECONDS)

        def receipt(self, call_id: str, **_kwargs: object) -> dict[str, object]:
            return asyncio.run_coroutine_threadsafe(settled_receipt(owner, call_id), loop).result(
                timeout=SETTLE_TIMEOUT_SECONDS,
            )

    monkeypatch.setattr("mindroom.agent_cli.main.AgentCliClient", LocalClient)
    call_id = str(uuid4())
    try:
        async with owner._window("bash") as window:
            assert (
                await asyncio.to_thread(
                    cli_main,
                    ["tools", "call", "attachments", '{"action":"list"}', "--call-id", call_id],
                )
                == 0
            )
            first = json.loads(capsys.readouterr().out)
            assert (
                await asyncio.to_thread(
                    cli_main,
                    ["tools", "call", "attachments.attachment", '{"action":"list"}', "--call-id", call_id],
                )
                == 0
            )
            second = json.loads(capsys.readouterr().out)
    finally:
        await owner.close()

    assert first == second
    assert (first["toolkit"], first["function"], first["status"], first["outcome"]) == (
        "attachments",
        "attachment",
        "completed",
        "ran:list",
    )
    assert calls == ["list"]


@pytest.mark.asyncio
async def test_shorthand_describe_and_nonblocking_call_do_not_wait_on_running_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def block() -> str:
        started.set()
        await release.wait()
        return "unblocked"

    def ping() -> str:
        return "pong"

    catalog = await _catalog(tmp_path, [_toolkit("slow", block), _toolkit("fast", ping)])
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    loop = asyncio.get_running_loop()

    class LocalClient:
        def operation(self, payload: dict[str, object]) -> dict[str, object]:
            coro = owner.operation(window=window, operation=parse_operation(payload))
            return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=SETTLE_TIMEOUT_SECONDS)

        def receipt(self, call_id: str, **_kwargs: object) -> dict[str, object]:
            pytest.fail(f"--timeout 0 must not poll receipt {call_id}")

    monkeypatch.setattr("mindroom.agent_cli.main.AgentCliClient", LocalClient)
    try:
        async with owner._window("bash") as window:
            try:
                slow_receipt = await owner.operation(
                    window=window,
                    operation=ToolCallOperation(
                        operation="tools.call",
                        call_id=uuid4(),
                        toolkit="slow",
                        function="block",
                    ),
                )
                async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                    await started.wait()
                    described = await owner.operation(
                        window=window,
                        operation=ToolDescribeOperation(operation="tools.describe", toolkit="fast"),
                    )
                    assert (described["toolkit"], described["function"]) == ("fast", "ping")
                    assert await asyncio.to_thread(cli_main, ["tools", "call", "fast", "--timeout", "0"]) == 3
                    queued = json.loads(capsys.readouterr().out)
                    assert (queued["toolkit"], queued["function"], queued["status"]) == ("fast", "ping", "queued")
                    assert not release.is_set()

                    release.set()
                    slow_done = await settled_receipt(owner, slow_receipt["call_id"])
                    fast_done = await settled_receipt(owner, queued["call_id"])
            finally:
                release.set()
    finally:
        await owner.close()

    assert (slow_done["status"], slow_done["outcome"]) == ("completed", "unblocked")
    assert (fast_done["status"], fast_done["outcome"]) == ("completed", "pong")


@pytest.mark.asyncio
async def test_tool_submission_waits_for_terminal_receipt_without_resubmitting(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(turn, "_MAX_LONG_POLL_WAITERS", 1)
    release = asyncio.Event()
    executions = []

    async def query(block: bool) -> str:
        executions.append(block)
        if block:
            await release.wait()
        return "done"

    owner = await _native_owner(tmp_path, [query], _allow)
    registry = TurnToolRegistry()
    registry.register(owner)
    grant = owner.issue(now_ns=time.time_ns(), expires_at_ns=time.time_ns() + 10**12)
    app = FastAPI()
    app.include_router(router)
    bind_agent_cli_registry(app, registry)
    request = {"operation": "tools.call", "toolkit": "calls", "function": "query", "wait": 1}
    try:
        async with (
            owner._window("batch") as window,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                headers={"Authorization": f"Bearer {grant.raw_token}", AGENT_CLI_WINDOW_HEADER: window},
            ) as client,
        ):
            try:
                fast = {**request, "call_id": str(uuid4()), "arguments": {"block": False}}
                response = await client.post("/api/agent-cli/operations", json=fast)
                response.raise_for_status()
                assert (response.json()["status"], response.json()["outcome"]) == ("completed", "done")

                slow = {**request, "call_id": str(uuid4()), "arguments": {"block": True}, "wait": 0.01}
                response = await client.post("/api/agent-cli/operations", json=slow)
                response.raise_for_status()
                assert response.json()["status"] == "running"
                with pytest.raises(CliCallConflictError):
                    await owner.operation(parse_operation({**slow, "arguments": {"block": False}}), window=window)
                async with asyncio.TaskGroup() as group:
                    retry = group.create_task(owner.operation(parse_operation({**slow, "wait": 1}), window=window))
                    await asyncio.sleep(0)  # Let the second submit enter its wait before the tool settles.
                    assert not retry.done()
                    # The in-flight POST uses the one waiter, so GET returns immediately without waiting.
                    async with asyncio.timeout(0.1):
                        assert (await owner.get_call(slow["call_id"], wait=1, window=window))["status"] == "running"
                    release.set()
                assert retry.result()["status"] == "completed"
            finally:
                release.set()
    finally:
        await owner.close()
    assert executions == [False, True]


@pytest.mark.asyncio
async def test_shutdown_wakes_receipt_polls_without_interrupting_cancel_confirmation(tmp_path: Path) -> None:
    """Return a retryable response for a live poll without revoking the grant or skipping first-cancel settlement."""
    started, cancelling, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    process_shutdown: bool | None = None

    async def query() -> None:
        nonlocal process_shutdown
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            process_shutdown = current_task_is_process_shutdown()
            cancelling.set()
            await release.wait()

    owner = await _native_owner(tmp_path, [query], _allow)
    registry = TurnToolRegistry()
    registry.register(owner)
    grant = owner.issue(now_ns=time.time_ns(), expires_at_ns=time.time_ns() + 10**12)
    app = FastAPI()
    app.include_router(router)
    bind_agent_cli_registry(app, registry, gateway=True)
    call_id = str(uuid4())
    request = {"operation": "tools.call", "toolkit": "calls", "function": "query", "call_id": call_id}
    path = f"/api/agent-cli/calls/{call_id}"
    try:
        async with (
            owner._window("batch") as window,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                headers={"Authorization": f"Bearer {grant.raw_token}", AGENT_CLI_WINDOW_HEADER: window},
            ) as client,
            asyncio.timeout(4),
        ):
            try:
                (await client.post("/api/agent-cli/operations", json=request)).raise_for_status()
                await started.wait()
                async with asyncio.TaskGroup() as requests:
                    poll = requests.create_task(client.get(path, params={"wait": 25}))
                    await asyncio.sleep(0)  # The in-process request runs up to its receipt wait.
                    assert owner._long_poll_waiters == 1
                    registry.begin_shutdown()
                    assert (await poll).status_code == 503
                    assert (await client.get(path)).json()["status"] == "running"

                    cancel = requests.create_task(client.post(f"{path}/cancel"))
                    try:
                        await cancelling.wait()
                        assert not cancel.done()
                    finally:
                        release.set()
                    assert (await cancel).json()["status"] == "cancelled"
                assert (await client.get(path, params={"wait": 25})).json()["status"] == "cancelled"
                assert process_shutdown is False
            finally:
                release.set()
                owner._cancel_window(window)
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_raw_result_ack_releases_cap_without_forgetting_call_id(tmp_path: Path) -> None:
    executions = 0

    async def export() -> str:
        nonlocal executions
        executions += 1
        return "x" * (MAX_RAW_RESULT_BYTES - 2)  # Including the surrounding quotes, exactly 8 MiB.

    owner = await _native_owner(tmp_path, [export], _allow)

    def operation() -> ToolCallOperation:
        return ToolCallOperation(
            operation="tools.call",
            call_id=uuid4(),
            toolkit="calls",
            function="export",
            raw_result=True,
        )

    async def submit(call: ToolCallOperation, window: str) -> dict[str, object]:
        await owner.operation(call, window=window)
        return await owner.get_call(str(call.call_id), wait=SETTLE_TIMEOUT_SECONDS, window=window)

    try:
        async with owner._window("first") as first_window, owner._window("second") as second_window:
            first = operation()
            receipt = await submit(first, first_window)
            for _ in range(3):
                assert (await submit(operation(), first_window))["result_ref"] is True
            assert "live turn limit" in str((await submit(operation(), second_window))["outcome"])

            call_id = str(first.call_id)
            payload = owner.get_call_result(call_id, window=first_window)
            assert len(payload) == MAX_RAW_RESULT_BYTES
            assert owner.get_call_result(call_id, window=first_window) == payload
            ack = parse_operation({"operation": "calls.result.ack", "call_id": call_id})
            with pytest.raises(CliAuthenticationError):
                await owner.operation(ack, window=second_window)
            assert await owner.operation(ack, window=first_window) == await owner.operation(ack, window=first_window)
            with pytest.raises(CliAuthenticationError):
                owner.get_call_result(call_id, window=first_window)
            assert await owner.operation(first, window=first_window) == receipt
            assert (await submit(operation(), second_window))["result_ref"] is True
            assert "live turn limit" in str((await submit(operation(), second_window))["outcome"])
            assert executions == 7
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_search_keeps_the_largest_ranked_prefix_within_16_kib(tmp_path: Path, monkeypatch) -> None:
    owner = await _native_owner(tmp_path, [], _allow)
    items = [{"toolkit": "data", "function": str(index), "description": "match ✓\t" * 140} for index in range(100)]
    monkeypatch.setattr(owner.catalog, "metadata", lambda _toolkit=None: items)
    operation = ToolSearchOperation(operation="tools.search", query="match", limit=100)
    try:
        async with owner._window("search") as window:
            result = await owner.operation(operation, window=window)
            assert result["truncated"] is True
            selected = result["items"]
            assert 0 < len(selected) < len(items)
            assert selected == items[: len(selected)]
            assert len(canonical_json(result).encode()) <= 16 * 1024
            assert len(canonical_json({**result, "items": items[: len(selected) + 1]}).encode()) > 16 * 1024
            assert await owner.operation(operation.model_copy(update={"limit": 1}), window=window) == {
                "items": items[:1],
            }
    finally:
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke_owner", [True, False], ids=["owner-revoked", "owner-unregistered"])
async def test_waited_tool_submit_loses_authority_without_claiming_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    *,
    revoke_owner: bool,
) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def write() -> str:
        started.set()
        await release.wait()
        return "private result"

    owner = await _native_owner(tmp_path, [write], _allow)
    running_api.register(owner)
    grant = owner.issue(now_ns=time.time_ns(), expires_at_ns=time.time_ns() + 10**12)
    address = get_api_server_address()
    assert address is not None
    call_id = str(uuid4())
    payload = {"operation": "tools.call", "call_id": call_id, "toolkit": "calls", "function": "write", "wait": 5}
    try:
        async with asyncio.timeout(6), owner._window("waited") as window:
            shell_env = AgentCliShellEnv(address.base_url, grant.raw_token, window=window)
            for key, value in shell_env.env().items():
                monkeypatch.setenv(key, value)
            client = AgentCliClient()
            submit = asyncio.create_task(asyncio.to_thread(client.operation, payload))
            try:
                await started.wait()
                if revoke_owner:
                    owner.revoke()
                else:
                    running_api.unregister(owner)
            finally:
                release.set()
            with pytest.raises(AgentCliUnavailableError) as exc:
                await submit
            assert not isinstance(exc.value, AgentCliRefusedError)
            assert "private result" not in str(exc.value)
            # Before admission, the same lost grant can still be reported as a definite rejection.
            with pytest.raises(AgentCliRefusedError):
                await asyncio.to_thread(client.operation, {**payload, "call_id": str(uuid4())})
    finally:
        release.set()
        await owner.close()
