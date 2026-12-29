"""Tests for the workflow SDK that runs inside the script process.

Level: pure (the SDK against `FakeWorkflowGateway`).
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import sys
import threading
from concurrent.futures import Future
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast, get_type_hints
from urllib.error import HTTPError, URLError

import pytest

import mindroom.workflow as workflow_sdk
from mindroom.script_runs import transport as gateway_transport
from mindroom.script_runs.launch_contract import (
    ENTRY_ENV,
    RUN_ID_ENV,
    WORKFLOW_FINISH_ACK_LOST_EXIT_CODE,
    WORKFLOW_GATEWAY_UNREACHABLE_EXIT_CODE,
    WORKFLOW_SUPERSEDED_EXIT_CODE,
)
from mindroom.script_runs.transport import GatewayHTTPError, ScriptGatewayTransport
from mindroom.workflow_runs.replay import node_digest
from tests.workflow_helpers import TOKEN, FakeWorkflowGateway, completed, failed, sdk_env

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path
    from types import ModuleType
    from urllib.request import Request

_MODULE_LEVEL = "Call agent() inside main(args). MindRoom calls main; remove your own call."


@pytest.fixture
def gateway(tmp_path: Path) -> Iterator[FakeWorkflowGateway]:
    """Serve a fake workflow gateway for one test."""
    with FakeWorkflowGateway(tmp_path / "capability") as fake:
        yield fake


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch, gateway: FakeWorkflowGateway) -> ModuleType:
    """Return the SDK module, pointed at the fake gateway."""
    sdk_env(monkeypatch, gateway)
    return workflow_sdk


@pytest.fixture
def in_main(sdk: ModuleType) -> Iterator[None]:
    """Run the test as if inside `main(args)`: the root lane exists."""
    sdk._local.lane = sdk._Lane("")
    yield
    sdk._local.lane = None


@pytest.fixture
def run_source(sdk: ModuleType, tmp_path: Path) -> Callable[[str], None]:
    """Run a script source the way the validated shim does."""

    def run(source: str) -> None:
        path = tmp_path / "wf.py"
        path.write_text(source, encoding="utf-8")
        sdk.run_workflow(str(path))

    return run


@pytest.fixture
def retry_clock(sdk: ModuleType, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Advance virtual time for gateway retries without sleeping."""
    clock = SimpleNamespace(now=0.0, waits=[])

    def wait(seconds: float) -> None:
        clock.waits.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(gateway_transport, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(sdk._gateway()._stopped, "wait", wait)
    return clock


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("agent", ("hi",)),
        ("spawn", ("peer",)),
        ("phase", ("work",)),
        ("log", ("ready",)),
        ("status", ("ready",)),
        ("now", ()),
        ("random", ()),
        ("ask_user", ("Ready?",)),
        ("sleep", (0,)),
        ("sleep_until", ("2026-01-01T00:00:00Z",)),
        ("send", ("peer", "hi")),
        ("inbox", ()),
        ("state.get", ("key",)),
        ("state.set", ("key", 1)),
        ("run", ("saved",)),
    ],
)
def test_plain_script_refuses_durable_helpers(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    arguments: tuple[object, ...],
) -> None:
    """Plain scripts get durable workflow guidance rather than a missing main(args) error."""
    monkeypatch.setenv(ENTRY_ENV, "script")
    monkeypatch.setenv(RUN_ID_ENV, "plain")
    namespace, _, method = name.partition(".")
    helper = getattr(workflow_sdk, namespace)
    if method:
        helper = getattr(helper, method)
    with pytest.raises(
        workflow_sdk.WorkflowError,
        match=r"only available inside durable workflows \(use the workflow tool\)",
    ):
        helper(*arguments)


@pytest.mark.parametrize(("name", "value"), [("sleep", 0), ("sleep_until", "2026-01-01T00:00:00Z")])
def test_inline_cli_refuses_timers(monkeypatch: pytest.MonkeyPatch, name: str, value: object) -> None:
    """Both timers are SDK exports, but an inline token does not make a workflow durable."""
    monkeypatch.delenv(RUN_ID_ENV, raising=False)
    monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "unused")
    assert name in workflow_sdk.__all__
    with pytest.raises(workflow_sdk.WorkflowError, match=rf"{name}\(\) is only available inside durable workflows"):
        getattr(workflow_sdk, name)(value)


@pytest.mark.parametrize(
    ("name", "arguments"),
    [("list_tools", ()), ("search_tools", ("shell",)), ("describe_tool", ("shell",))],
)
def test_plain_script_refuses_inline_discovery_even_with_cli_token(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    arguments: tuple[object, ...],
) -> None:
    """An inherited inline token does not turn a background script into an inline session."""
    monkeypatch.setenv(ENTRY_ENV, "script")
    monkeypatch.setenv(RUN_ID_ENV, "plain")
    monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "unused")
    with pytest.raises(workflow_sdk.WorkflowError, match="only available in inline Python or CLI execution"):
        getattr(workflow_sdk, name)(*arguments)


@pytest.mark.usefixtures("in_main")
def test_keys_count_calls_in_the_root_lane(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """Each call takes the next index of its lane, and a phase labels the calls after it."""
    sdk.tool("files", "read", path="a.txt", label="payload")
    sdk.phase("Check")
    sdk.tool("files", "read", path="b.txt")
    assert [(node["key"], node["kind"], node["meta"].get("phase")) for node in gateway.nodes] == [
        ("@0", "tool", None),
        ("@1", "tool", "Check"),
    ]
    assert gateway.nodes[0]["args"] == {
        "toolkit": "files",
        "function": "read",
        "arguments": {"path": "a.txt", "label": "payload"},
    }
    assert gateway.nodes[0]["meta"] == {"cached": True}


@pytest.mark.usefixtures("in_main")
def test_phase_as_a_context_manager_ends_with_its_block(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """`with phase(title):` groups only the calls inside the block."""
    with sdk.phase("Build"):
        sdk.tool("files", "read", path="a.txt", cached=False)
    sdk.tool("files", "read", path="b.txt")
    assert [node["meta"] for node in gateway.nodes] == [{"cached": False, "phase": "Build"}, {"cached": True}]


@pytest.mark.usefixtures("in_main")
def test_shell_reads_the_exit_status_from_the_receipt_and_sends_the_command_unchanged(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """The exit status comes from the receipt, so nothing in the command can fake it."""
    gateway.respond = lambda _request: completed({"output": "2 failed\n", "exit_code": 1})
    result = sdk.shell("pytest -x  # a trailing comment", cached=False, worker=None)
    assert (result.ok, result.exit_code, result.output) == (False, 1, "2 failed\n")
    assert gateway.nodes[0]["args"] == {
        "toolkit": "shell",
        "function": "run_shell_command",
        "arguments": {"args": "pytest -x  # a trailing comment", "kill_after": 3600, "tail": 2000},
    }

    assert gateway.nodes[0]["meta"] == {"cached": False}


@pytest.mark.usefixtures("in_main")
def test_tool_payload_mapping_can_include_cached_without_changing_replay(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """The escape hatch reserves no extra keyword names and cannot silently shadow another tool argument."""
    sdk.tool("files", "read", {"cached": "payload"}, cached=False, tool_arguments="literal keyword")
    assert gateway.nodes[0]["args"]["arguments"] == {"cached": "payload", "tool_arguments": "literal keyword"}
    assert gateway.nodes[0]["meta"] == {"cached": False}
    with pytest.raises(TypeError, match="duplicate tool arguments: path"):
        sdk.tool("files", "read", {"path": "a"}, path="b")
    assert len(gateway.nodes) == 1


@pytest.mark.usefixtures("in_main")
@pytest.mark.parametrize("background", [False, True], ids=["durable", "background"])
def test_dotted_tool_calls_match_split_calls(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    background: bool,
) -> None:
    """The dotted spelling routes to the same toolkit and function in both script modes."""
    calls: list[dict[str, object]] = []
    if background:
        sdk._local.lane = None
        monkeypatch.setenv(ENTRY_ENV, "script")

        def receive(toolkit: str, function: str, **arguments: object) -> None:
            calls.append({"toolkit": toolkit, "function": function, "arguments": arguments})

        monkeypatch.setattr(sdk, "MindRoomTools", lambda **_: SimpleNamespace(call=receive))
    sdk.tool("files.read", path="a.txt")
    sdk.tool("files", "read", path="a.txt")
    sdk.tool("acme.tools.read", path="a.txt")
    for malformed in ("", "files.", ".read"):
        with pytest.raises(TypeError, match="outside inline Python"):
            sdk.tool(malformed)
    for invalid in (None, 42):
        with pytest.raises(TypeError, match="toolkit must be a string"):
            sdk.tool(invalid, "read", path="a.txt")
    if not background:
        calls = [node["args"] for node in gateway.nodes]
        for call in calls:
            assert tuple(call) == ("toolkit", "function", "arguments")
    assert calls[:2] == [{"toolkit": "files", "function": "read", "arguments": {"path": "a.txt"}}] * 2
    assert calls[2:] == [{"toolkit": "acme.tools", "function": "read", "arguments": {"path": "a.txt"}}]


@pytest.mark.usefixtures("in_main")
def test_exact_function_name_submits_the_original_tool_arguments(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """The durable SDK submits a bare name unmodified, not a guessed toolkit or wrapped keywords."""
    sdk.tool("annotate", function="label", toolkit="material")
    assert gateway.nodes[0]["args"] == {
        "function": "annotate",
        "arguments": {"function": "label", "toolkit": "material"},
    }


def test_inline_shell_ignores_display_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """A name is workflow metadata, not an argument the inline shell tool receives."""
    monkeypatch.delenv(RUN_ID_ENV, raising=False)

    def receive(toolkit: str, function: str, arguments: dict[str, object]) -> dict[str, object]:
        assert (toolkit, function) == ("shell", "run_shell_command")
        assert arguments == {"args": "echo ok", "kill_after": 3600, "tail": 2000}
        return {"exit_code": 0, "output": "ok"}

    monkeypatch.setattr(workflow_sdk, "_inline_backend", lambda: SimpleNamespace(tool=receive))
    assert workflow_sdk.shell("echo ok", name="Check").ok


def test_inline_shell_routes_named_placement_to_the_worker_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """The attached Python SDK keeps the exit code and uses the explicit worker grant for a named command."""
    monkeypatch.delenv(RUN_ID_ENV, raising=False)

    def receive(toolkit: str, function: str, arguments: dict[str, object]) -> dict[str, object]:
        assert (toolkit, function) == ("shell", "run_worker_command")
        assert arguments == {
            "args": "exit 3",
            "worker": "build",
            "resource_profile": "large",
            "sandbox": True,
            "kill_after": 3600,
            "tail": 2000,
        }
        return {"exit_code": 3, "output": "Exit code 3"}

    monkeypatch.setattr(workflow_sdk, "_inline_backend", lambda: SimpleNamespace(tool=receive))
    result = workflow_sdk.shell("exit 3", worker="build", resource_profile="large", sandbox=True)
    assert (result.ok, result.exit_code, result.output) == (False, 3, "Exit code 3")
    with pytest.raises(workflow_sdk.ToolError, match="require a named worker"):
        workflow_sdk.shell("exit 3", resource_profile="large")


@pytest.mark.usefixtures("in_main")
def test_failed_tool_raises_tool_error_with_kind(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """A call whose end is unknown raises with the stable kind the script can branch on."""
    gateway.respond = lambda _request: failed("indeterminate", "The call may have run.", state="indeterminate")
    with pytest.raises(sdk.ToolError, match=r"The call may have run\.") as raised:
        sdk.tool("files", "write", path="a.txt")
    assert raised.value.kind == "indeterminate"
    assert raised.value.cause is None
    assert raised.value.call_id is raised.value.status is None
    assert isinstance(raised.value, sdk.WorkflowError)


@pytest.mark.usefixtures("in_main")
@pytest.mark.parametrize(
    ("extra", "expected"),
    [({}, None), ({"cause": ""}, None), ({"cause": False}, None), ({"cause": "timeout"}, "timeout")],
)
def test_indeterminate_agent_error_keeps_only_a_nonempty_string_cause(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
    extra: dict[str, object],
    expected: str | None,
) -> None:
    """A diagnostic cause doesn't replace the kind a script must use for replay safety."""
    error = {"kind": "indeterminate", "message": "The call may have run.", **extra}
    gateway.respond = lambda _request: {"state": "failed", "error": error}
    with pytest.raises(sdk.AgentError, match=r"The call may have run\.") as raised:
        sdk.agent("Say hi")
    assert (raised.value.kind, raised.value.cause) == ("indeterminate", expected)


@pytest.mark.parametrize("error_type", [workflow_sdk.WorkflowError, workflow_sdk.AgentError, workflow_sdk.ToolError])
def test_workflow_error_cause_is_optional(error_type: type[workflow_sdk.WorkflowError]) -> None:
    """Every SDK call error can still be constructed without a diagnostic cause."""
    assert error_type("The call failed.").cause is None


@pytest.mark.usefixtures("in_main")
def test_agent_sends_its_turn_and_returns_the_answer(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """The call's arguments are the turn itself: the prompt and the options that were given, and no timeout."""
    gateway.respond = lambda _request: completed("hi")

    assert sdk.agent("Say hi", name="greeter", model="haiku", tools=["shell"], minimal=True, timeout=30) == "hi"
    assert sdk.agent("Say hi") == "hi"

    first, plain = gateway.nodes
    assert (first["key"], first["kind"], plain["args"]) == ("@0", "agent", {"prompt": "Say hi"})
    assert first["args"] == {
        "prompt": "Say hi",
        "name": "greeter",
        "model": "haiku",
        "tools": ["shell"],
        "minimal": True,
    }
    assert (first["meta"], plain["meta"]) == ({"cached": True, "name": "greeter", "timeout": 30}, {"cached": True})


@pytest.mark.usefixtures("in_main")
@pytest.mark.parametrize(("dedicated", "sandbox"), [(False, True), (True, False)])
def test_agent_and_spawn_forward_explicit_placement_options(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
    dedicated: bool,
    sandbox: bool,
) -> None:
    """Send both selectors so the engine can reject contradictory placement."""
    placement = {"dedicated_worker": dedicated, "sandbox": sandbox}
    sdk.agent("Check the draft.", **placement)
    sdk.spawn("reviewer", **placement)

    assert [(node["kind"], node["args"]) for node in gateway.nodes] == [
        ("agent", {"prompt": "Check the draft.", **placement}),
        ("session", {"name": "reviewer", **placement}),
    ]


@pytest.mark.usefixtures("in_main")
def test_agent_sends_an_empty_list_as_none_of_them(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """`tools=[]` asks for a copy without tools: only an option that was not given is left out of the call."""
    sdk.agent("Summarize", system_prompt="Only summarize.", tools=[], skills=[], knowledge=[], minimal=False)

    assert gateway.nodes[0]["args"] == {
        "prompt": "Summarize",
        "system": "Only summarize.",
        "tools": [],
        "skills": [],
        "knowledge": [],
    }


@pytest.mark.usefixtures("in_main")
@pytest.mark.parametrize("include_stop_reason", [False, True])
@pytest.mark.parametrize("session", [False, True], ids=["agent", "session"])
def test_sdk_agent_raises_agent_error_with_kind(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
    *,
    include_stop_reason: bool,
    session: bool,
) -> None:
    """A turn that did not end with an answer raises with the stable kind the script can branch on."""
    call = sdk.spawn("reviewer").ask if session else sdk.agent
    gateway.respond = lambda _request: failed("refused", "Cannot delegate: Unknown model 'opus5'.")

    with pytest.raises(sdk.AgentError, match="Unknown model 'opus5'") as raised:
        call("Say hi", include_stop_reason=include_stop_reason)

    assert (raised.value.kind, isinstance(raised.value, sdk.WorkflowError)) == ("refused", True)


@pytest.mark.usefixtures("in_main")
def test_canonical_agent_and_spawn_options_preserve_the_wire_contract(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """Canonical names preserve the wire keys; a title and explicit defaults do not change replay digests."""
    canonical = {"agent_name": "coder", "system_prompt": "Be brief.", "output_path": "answer.md"}
    sdk.agent("Say hi", name="be", **canonical)
    sdk.agent(
        task="Say hi",
        name="be",
        title=" Backend API ",
        dedicated_worker=False,
        minimal=False,
        max_cost_usd=None,
        **canonical,
    )
    sdk.agent("Say hi", title="Review")
    sdk.spawn("editor", **canonical)
    sdk.spawn(name="editor", sandbox=False, max_cost_usd=None, **canonical)
    agent_node, titled_agent, title_only, session, session_with_defaults = gateway.nodes
    wire = {"agent": "coder", "system": "Be brief.", "output_path": "answer.md"}
    assert agent_node["args"] == titled_agent["args"] == {"prompt": "Say hi", "name": "be", **wire}
    assert session["args"] == session_with_defaults["args"] == {"name": "editor", **wire}
    assert session["meta"] == session_with_defaults["meta"] == {"cached": True, "name": "editor"}
    assert titled_agent["meta"] == {**agent_node["meta"], "name": "be", "label": "Backend API"}
    assert title_only["args"] == {"prompt": "Say hi"}
    assert title_only["meta"] == {"cached": True, "label": "Review"}
    for default, explicit in ((agent_node, titled_agent), (session, session_with_defaults)):
        assert node_digest(default["kind"], default["args"]) == node_digest(explicit["kind"], explicit["args"])
    sdk.agent("Say hi", max_cost_usd=0.10)
    sdk.spawn("priced", max_cost_usd=0.25)
    assert gateway.nodes[-2]["args"] == {"prompt": "Say hi", "max_cost_usd": 0.10}
    assert gateway.nodes[-1]["args"] == {"name": "priced", "max_cost_usd": 0.25}


def test_agent_overload_options_match_runtime_signature() -> None:
    """The overloads accept the same optional keywords and types as the implementation."""
    hints = get_type_hints(workflow_sdk.agent)
    assert get_type_hints(workflow_sdk._AgentCallOptions) == {
        name: hints[name]
        for name, param in inspect.signature(workflow_sdk.agent).parameters.items()
        if param.kind is inspect.Parameter.KEYWORD_ONLY and name != "include_stop_reason"
    }


@pytest.mark.usefixtures("in_main")
@pytest.mark.parametrize(
    ("function", "option", "hint"),
    [
        ("agent", "prompt", "task"),
        ("agent", "agent", "agent_name"),
        ("agent", "system", "system_prompt"),
        ("agent", "mindroom_output_path", "output_path"),
        ("spawn", "agent", "agent_name"),
        ("spawn", "system", "system_prompt"),
        ("spawn", "mindroom_output_path", "output_path"),
        ("spawn", "prompt", None),
        ("spawn", "title", None),
        ("spawn", "include_stop_reason", None),
    ],
)
def test_agent_and_spawn_reject_legacy_options_before_any_node(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
    function: str,
    option: str,
    hint: str | None,
) -> None:
    """Only suggest aliases whose canonical option exists on this function."""
    with pytest.raises(sdk.WorkflowError) as error:
        getattr(sdk, function)("example", **{option: "wrong"})
    message = str(error.value)
    assert message.startswith(f"{function}() has no option '{option}'.")
    if hint is not None:
        assert message.endswith(f"Did you mean {hint}?")
    else:
        assert "Did you mean task?" not in message
    assert gateway.nodes == []


@pytest.mark.parametrize(("function", "required", "legacy"), [("agent", "task", "prompt"), ("spawn", "name", "title")])
def test_legacy_options_cannot_supply_a_required_argument(
    sdk: ModuleType,
    function: str,
    required: str,
    legacy: str,
) -> None:
    """Providing only an old option does not satisfy the required Python argument."""
    with pytest.raises(TypeError, match=rf"required positional argument: '{required}'"):
        getattr(sdk, function)(**{legacy: "wrong"})


@pytest.mark.usefixtures("in_main")
def test_agent_with_a_schema_sends_it_and_returns_the_parsed_value(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """With `schema` the call names the schema and returns the value as it is, also null; without it, text."""
    answers = iter([completed({"ok": True}), completed(None), completed(False), completed(None)])
    gateway.respond = lambda _request: next(answers)
    schema = {"type": ["object", "null", "boolean"]}

    assert sdk.agent("Does it hold?", schema=schema) == {"ok": True}
    assert sdk.agent("Does it still?", schema=schema) is None
    assert sdk.agent("Does it fail?", schema=schema) is False
    assert sdk.agent("Say hi") == "None"
    assert gateway.nodes[0]["args"] == {"prompt": "Does it hold?", "schema": schema}
    assert "schema" not in gateway.nodes[3]["args"]


@pytest.mark.usefixtures("in_main")
@pytest.mark.parametrize("session", [False, True], ids=["agent", "session"])
@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({}, None),
        ({"stop_reason": ""}, None),
        ({"stop_reason": False}, None),
        ({"result_ref": "spill", "stop_reason": "cost_limit"}, "cost_limit"),
    ],
    ids=["older-gateway", "empty", "non-string", "spilled"],
)
def test_stop_reason_opt_in_does_not_change_the_wire_request(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
    fields: dict[str, object],
    reason: str | None,
    *,
    session: bool,
) -> None:
    """Both helpers wrap the parsed answer from the settled receipt without changing what is sent."""
    gateway.respond = lambda request: completed(None) if request["kind"] == "session" else completed(None, **fields)
    answer = False if "result_ref" in fields else None
    requests = []
    for include in (False, True):
        sdk._local.lane = sdk._Lane("")  # Replay from the same root call keys and first session turn.
        call = sdk.spawn("reviewer").ask if session else sdk.agent
        if "result_ref" in fields:
            gateway.results[f"n{len(gateway.nodes)}"] = answer
        gateway.polls_before_settled = 1
        result = call("Review", schema={"type": ["boolean", "null"]}, include_stop_reason=include)
        assert gateway.polls_before_settled == 0
        if include:
            assert result == sdk.AgentResult(answer=answer, stop_reason=reason)
            with pytest.raises(TypeError, match="not JSON serializable"):
                json.dumps(result)
        else:
            assert result is answer
        requests.append(gateway.nodes[-1])
    assert requests[0] == requests[1]


@pytest.mark.usefixtures("in_main")
def test_agent_and_ask_reject_non_bool_stop_reason_option(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """A non-bool flag neither starts an agent nor consumes a session turn number."""
    session = sdk.spawn("reviewer")
    for call in (sdk.agent, session.ask):
        with pytest.raises(sdk.WorkflowError, match="include_stop_reason must be a bool"):
            call("Review", include_stop_reason=1)
    assert [node["kind"] for node in gateway.nodes] == ["session"]
    session.ask("Review")
    assert gateway.nodes[-1]["args"]["turn"] == 1


@pytest.mark.usefixtures("in_main")
def test_log_shows_a_progress_line_and_sends_the_capability(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """A log line reaches the run, authenticated by the attempt's token."""
    sdk.log("Checked 3 of 9")
    assert gateway.logs == ["Checked 3 of 9"]
    gateway.token_path.write_text("another-token", encoding="utf-8")
    sdk._gateway.cache_clear()
    assert TOKEN != "another-token"  # noqa: S105
    with pytest.raises(sdk.WorkflowError, match="Workflow run not found"):
        sdk.log("unauthorized")


@pytest.mark.usefixtures("in_main")
def test_status_sends_progress_and_clears_it_without_creating_nodes(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """Status is a run-level update, not a replayed call or a log entry."""
    assert "status" in sdk.__all__
    sdk.status("  Checking samples. \n")
    sdk.status(None)
    sdk.status("")
    assert gateway.status_updates == ["Checking samples.", None, None]
    assert gateway.nodes == gateway.logs == []


@pytest.mark.usefixtures("in_main")
def test_ask_user_sends_the_question_and_returns_the_answer(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """`ask_user` is one call of kind `ask`; a question that was closed raises a WorkflowError the script can catch."""
    answers = iter([completed("Yes"), failed("cancelled", "The run ended before the question was answered.")])
    gateway.respond = lambda _request: next(answers)

    assert sdk.ask_user("Deploy?", ["Yes", "No"]) == "Yes"
    with pytest.raises(sdk.WorkflowError) as closed:
        sdk.ask_user("When?")

    assert (type(closed.value), closed.value.kind) == (sdk.WorkflowError, "cancelled")
    first, second = gateway.nodes
    assert (first["kind"], first["args"]) == ("ask", {"question": "Deploy?", "options": ["Yes", "No"]})
    assert second["args"] == {"question": "When?", "options": None}


@pytest.mark.parametrize("options", ["Yes", [], ["Yes", ""], ["Yes", 2], ("Yes", "No")])
@pytest.mark.usefixtures("in_main")
def test_sdk_refuses_options_that_are_not_strings(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
    options: object,
) -> None:
    """Options are a list of non-empty strings: anything else fails in the script, before any call is made."""
    with pytest.raises(sdk.WorkflowError) as refused:
        sdk.ask_user("Deploy?", options)

    assert str(refused.value) == "options must be a list of strings, such as ['Yes', 'No']."
    assert gateway.nodes == []


def test_name_main_guard_is_harmless(gateway: FakeWorkflowGateway, run_source: Callable[[str], None]) -> None:
    """The script loads as `__workflow__`, so its `__main__` guard is false."""
    run_source('def main(args):\n    return "ok"\n\nif __name__ == "__main__":\n    main()\n')
    assert gateway.finished == {"result": "ok"}
    assert "__workflow__" not in sys.modules


def test_main_receives_the_runs_args(gateway: FakeWorkflowGateway, run_source: Callable[[str], None]) -> None:
    """`main` is called with the args the run was started with."""
    gateway.args = {"topic": "tides"}
    run_source('def main(args):\n    return args["topic"].upper()\n')
    assert gateway.finished == {"result": "TIDES"}


def test_module_level_call_fails_before_any_node(
    gateway: FakeWorkflowGateway,
    run_source: Callable[[str], None],
) -> None:
    """An SDK call outside `main` has no lane, so it fails at that call."""
    with pytest.raises(SystemExit) as raised:
        run_source('from mindroom.workflow import tool\ntool("t", "f")\ndef main(args): return 1\n')
    assert raised.value.code == 1
    assert _MODULE_LEVEL in gateway.finished["error"]
    assert gateway.nodes == []


def test_self_call_of_main_fails_before_any_node(
    gateway: FakeWorkflowGateway,
    run_source: Callable[[str], None],
) -> None:
    """The script's own `main({})` runs before the root lane exists."""
    with pytest.raises(SystemExit):
        run_source('from mindroom.workflow import tool\ndef main(args):\n    return tool("t", "f")\nmain({})\n')
    assert _MODULE_LEVEL in gateway.finished["error"]
    assert gateway.nodes == []


def test_missing_main_reports_what_to_do(gateway: FakeWorkflowGateway, run_source: Callable[[str], None]) -> None:
    """A script without `main` is told to define it."""
    with pytest.raises(SystemExit):
        run_source("report = 1\n")
    assert "Define def main(args): and return the report. MindRoom calls it." in gateway.finished["error"]
    assert "__workflow__" not in sys.modules


def test_missing_workflow_source_reports_the_error(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
    tmp_path: Path,
) -> None:
    """A missing attempt source should appear in the run's report, not only in stderr."""
    with pytest.raises(SystemExit) as raised:
        sdk.run_workflow(str(tmp_path / "missing.py"))
    assert raised.value.code == 1
    assert "FileNotFoundError" in gateway.finished["error"]


def test_traceback_keeps_the_users_line_numbers(
    gateway: FakeWorkflowGateway,
    run_source: Callable[[str], None],
) -> None:
    """The reported traceback names the script's own file and line."""
    with pytest.raises(SystemExit):
        run_source('def main(args):\n    values = {}\n    return values["missing"]\n')
    assert 'wf.py", line 3' in gateway.finished["error"]
    assert "KeyError: 'missing'" in gateway.finished["error"]
    assert len(gateway.finished["error"].encode()) <= 4096


@pytest.mark.usefixtures("in_main")
def test_call_from_a_raw_thread_says_to_use_foreach(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """A thread the SDK did not start has no lane, so its calls cannot be matched on resume."""
    errors: list[BaseException] = []

    def call() -> None:
        try:
            sdk.tool("files", "read", path="a.txt")
        except sdk.WorkflowError as exc:
            errors.append(exc)

    thread = threading.Thread(target=call)
    thread.start()
    thread.join()
    assert [str(error) for error in errors] == [
        "Call agent() from main or inside foreach()/parallel(). "
        "Raw threads are not tracked, so resume could not match their calls.",
    ]
    assert gateway.nodes == []


@pytest.mark.usefixtures("in_main")
def test_agent_suggests_a_close_option_for_a_typo(sdk: ModuleType) -> None:
    """An option that is not an alias can still get a correction."""
    with pytest.raises(sdk.WorkflowError, match=r"agent\(\) has no option 'timout'\. Did you mean timeout\?"):
        sdk.agent("Say hi", timout=5)


@pytest.mark.usefixtures("in_main")
def test_oversized_request_says_to_use_a_file(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """A refused request reports its real size and what to do instead."""
    gateway.refuse = (413, {"bytes": 1403112, "limit": 1048576})
    with pytest.raises(sdk.WorkflowError) as raised:
        sdk.tool("files", "write", text="x")
    assert str(raised.value) == (
        "Request is 1,403,112 bytes, limit 1 MiB. Write the inputs to a workspace file and pass the path."
    )


@pytest.mark.usefixtures("in_main")
def test_oversized_finish_report_names_report_and_actual_limit(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """An over-limit finish report reports the actual report limit rather than a 1 MiB prompt."""
    gateway.refuse = (413, {"bytes": 9_000_000, "limit": 8 * 1024 * 1024})
    with pytest.raises(sdk.WorkflowError) as raised:
        sdk._gateway().finish(result="x")
    assert "Report is 9,000,000 bytes, limit 8 MiB." in str(raised.value)
    assert "Prompt" not in str(raised.value)


@pytest.mark.usefixtures("in_main")
@pytest.mark.parametrize("status", [500, 503])
def test_server_fault_that_repeats_ends_the_call_and_a_try_again_never_does(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
    retry_clock: SimpleNamespace,
    status: int,
) -> None:
    """A 500 that repeats hits the fault cap; a 503 can keep retrying until the grace deadline."""
    gateway.refuse = (status, {"detail": "boom"})
    if status == 500:
        with pytest.raises(sdk.WorkflowError, match=r"\(500\): boom"):
            sdk.tool("files", "read", path="a.txt")
        assert retry_clock.waits == [1, 2, 4, 8, 10]
        assert len(gateway.requests) == 6
    else:
        with pytest.raises(SystemExit) as caught:
            sdk.tool("files", "read", path="a.txt")
        assert caught.value.code == WORKFLOW_GATEWAY_UNREACHABLE_EXIT_CODE
        assert retry_clock.now == 300
        assert retry_clock.waits == [1, 2, 4, 8] + [10] * 28 + [5]
        assert len(gateway.requests) == len(retry_clock.waits)


@pytest.mark.parametrize(
    ("fresh_attempt", "grace", "probe_timeout", "diagnostic"),
    [
        (True, 40, 10, "Initial workflow gateway handshake timed out"),
        (False, 300, 40, "Script gateway reconnect deadline exhausted"),
    ],
    ids=["fresh", "unmarked"],
)
def test_run_info_exhausts_its_own_retry_budget(
    sdk: ModuleType,
    retry_clock: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fresh_attempt: bool,
    grace: float,
    probe_timeout: float,
    diagnostic: str,
) -> None:
    """A startup blackhole counts socket time, retries within its budget, and reports no private details."""
    retry_clock.now = 1000.0  # Time before run_info, even after creating the gateway, doesn't count.
    probes: list[float] = []

    def open_request(_self: ScriptGatewayTransport, request: Request, *, timeout_seconds: float) -> io.BytesIO:
        assert request.full_url.endswith("/run")
        probes.append(timeout_seconds)
        retry_clock.now += timeout_seconds
        raise URLError(TimeoutError("private error text"))

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)
    with pytest.raises(SystemExit) as stopped:
        sdk._gateway().run_info(fresh_attempt=fresh_attempt)

    assert stopped.value.code == WORKFLOW_GATEWAY_UNREACHABLE_EXIT_CODE
    assert retry_clock.now == 1000 + grace
    assert len(probes) > 2
    assert probes[0] == probe_timeout
    assert all(0 < timeout <= probe_timeout for timeout in probes)
    assert probes[-1] < probe_timeout
    output = capsys.readouterr()
    terminal = f"{diagnostic}: Script gateway transport failed: URLError / TimeoutError (timed out)"
    assert output.err.splitlines()[-1] == output.out.strip() == terminal
    assert "private error text" not in output.err


def test_fresh_handshake_recovers_without_shortening_later_calls(
    sdk: ModuleType,
    retry_clock: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the handshake uses short probes; a lost first POST receipt and later outages can take longer than 40s."""
    probes: dict[str, list[float]] = {}
    first_node: bytes | None = None

    def open_request(_self: ScriptGatewayTransport, request: Request, *, timeout_seconds: float) -> io.BytesIO:
        nonlocal first_node
        route = request.full_url.split("/workflow/", 1)[1].split("/", 1)[1].partition("?")[0]
        track = probes.setdefault(route, [])
        track.append(timeout_seconds)
        if route == "nodes":
            assert request.data is not None
            # The gateway accepted the first POST, but the client didn't receive its receipt.
            if first_node is None:
                first_node = request.data
            assert request.data == first_node
        if len(track) <= 2:
            retry_clock.now += timeout_seconds
            raise URLError(TimeoutError())
        return io.BytesIO(b'{"args": {}}' if route == "run" else b'{"id": "n0"}')

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)
    client = sdk._gateway()
    assert client.run_info(fresh_attempt=True) == {"args": {}}
    assert retry_clock.now == 23
    assert client.submit("@0", "tool", {}, {}) == {"id": "n0"}
    assert client.poll("n0") == {"id": "n0"}
    client.finish(result="done")
    assert probes == {"run": [10] * 3, "nodes": [40] * 3, "nodes/n0": [40] * 3, "finish": [40] * 3}


@pytest.mark.usefixtures("in_main")
def test_transient_outages_do_not_break_healthy_long_polling(
    sdk: ModuleType,
    retry_clock: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Several two-minute outages with valid pending receipts between them get independent budgets."""
    healthy_at, replies = 120.0, 0

    def open_request(_self: ScriptGatewayTransport, request: Request, *, timeout_seconds: float) -> io.BytesIO:
        nonlocal healthy_at, replies
        if retry_clock.now < healthy_at:
            raise URLError(TimeoutError("private error text"))
        assert timeout_seconds == 40.0
        replies += 1
        if request.method == "GET":
            retry_clock.now += 25
        healthy_at = retry_clock.now + 120
        reply = completed("recovered") if replies == 3 else {"id": "n0", "state": "pending"}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)
    assert sdk.tool("files", "read") == "recovered"
    assert retry_clock.now > 360
    assert retry_clock.waits[:6] == [1, 2, 4, 8, 10, 10]


@pytest.mark.parametrize(
    ("route", "mixed", "exit_code"),
    [
        ("nodes", False, WORKFLOW_GATEWAY_UNREACHABLE_EXIT_CODE),
        ("nodes", True, WORKFLOW_GATEWAY_UNREACHABLE_EXIT_CODE),
        ("finish", False, WORKFLOW_FINISH_ACK_LOST_EXIT_CODE),
    ],
)
def test_workflow_gateway_exhaustion_exits_once_and_keeps_the_diagnostic(
    sdk: ModuleType,
    tmp_path: Path,
    retry_clock: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    route: str,
    mixed: bool,
    exit_code: int,
) -> None:
    """Socket time counts from the first failure; SystemExit does not try to report another finish."""
    timeouts: list[float] = []

    def open_request(_self: ScriptGatewayTransport, request: Request, *, timeout_seconds: float) -> io.BytesIO:
        if request.full_url.endswith("/run"):
            return io.BytesIO(b'{"args":{}}')
        assert request.full_url.endswith(f"/{route}")
        timeouts.append(timeout_seconds)
        if mixed and len(timeouts) % 2 == 1 and timeout_seconds == 40:
            raise HTTPError(request.full_url, 503, "private error text", {}, io.BytesIO())
        retry_clock.now += timeout_seconds
        raise URLError(TimeoutError("private error text"))

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)
    action = 'tool("files", "read")' if route == "nodes" else "None"
    source = tmp_path / "wf.py"
    source.write_text(
        f'from mindroom.workflow import tool\ndef main(args):\n    print("x" * 5000, end="")\n    return {action}\n',
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as caught:
        sdk.run_workflow(str(source), fresh_attempt=True)
    assert caught.value.code == exit_code
    assert retry_clock.now == 300
    assert timeouts[0] == 40
    assert 0 < timeouts[-1] < 40
    output = capsys.readouterr()
    *warnings, terminal = output.err.splitlines()
    assert 1 < len(warnings) <= 5
    assert all(line.startswith("Retrying script gateway:") for line in warnings)
    assert ("HTTP 503" if mixed else "TimeoutError") in warnings[0]
    assert "reconnect deadline exhausted:" in terminal
    assert "TimeoutError" in terminal
    assert "private error text" not in output.err
    assert output.out.splitlines() == ["x" * 5000, terminal]


@pytest.mark.usefixtures("in_main")
def test_gateway_exhaustion_fences_other_fan_out_lanes(
    sdk: ModuleType,
    retry_clock: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A later lane wakes when the first exhausts and neither lane submits an error node."""
    fenced = sdk._gateway()._stopped
    lead_waiting, late_waiting = threading.Event(), threading.Event()
    lane = threading.local()
    requests: list[tuple[str, str]] = []

    def open_request(_self: ScriptGatewayTransport, request: Request, *, timeout_seconds: float) -> io.BytesIO:
        del timeout_seconds
        body = json.loads(request.data or b"{}")
        if body["kind"] == "group":
            return io.BytesIO(json.dumps(completed(None)).encode())
        requests.append((lane.name, body["kind"]))
        raise URLError(TimeoutError())

    def wait(seconds: float) -> None:
        if lane.name == "late":
            late_waiting.set()
            assert threading.Event.wait(fenced, 5)
        else:
            lead_waiting.set()
            assert late_waiting.wait(5)
            retry_clock.now += seconds

    def call(name: str) -> object:
        lane.name = name
        if name == "late":
            assert lead_waiting.wait(5)
            retry_clock.now += 20
        return sdk.tool("files", "read")

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)
    monkeypatch.setattr(fenced, "wait", wait)
    with pytest.raises(SystemExit) as caught:
        sdk.foreach(["lead", "late"], call, max_concurrent=2)
    assert caught.value.code == WORKFLOW_GATEWAY_UNREACHABLE_EXIT_CODE
    assert retry_clock.now == 300
    assert requests.count(("late", "tool")) == 1
    assert {kind for _, kind in requests} == {"tool"}
    stderr = capsys.readouterr().err
    assert stderr.count("Retrying script gateway:") == 5
    assert stderr.count("reconnect deadline exhausted") == 1


@pytest.mark.usefixtures("in_main", "retry_clock")
def test_poll_survives_a_gateway_restart(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """A gateway that drops connections looks like a transport error, and the SDK keeps polling."""

    def accept_then_restart(_request: dict[str, object]) -> dict[str, object]:
        gateway.drop_connections = 2
        return completed("after restart")

    gateway.respond = accept_then_restart
    gateway.polls_before_settled = 2
    assert sdk.tool("files", "read", path="a.txt") == "after restart"
    waits = [int(path.rsplit("=", 1)[1]) for method, path in gateway.requests if method == "GET"]
    assert waits == [25, 0, 0, 25]


@pytest.mark.usefixtures("in_main")
def test_late_gateway_recovery_gets_receipt_before_reconnect_deadline(
    sdk: ModuleType,
    retry_clock: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recovered gateway has 15 seconds to reply; the next healthy poll gets its normal 25-second hold."""
    pending = b'{"id":"n0","state":"running"}'
    polls: list[tuple[int, float]] = []

    def open_request(_self: ScriptGatewayTransport, request: Request, *, timeout_seconds: float) -> io.BytesIO:
        if request.method == "POST":
            return io.BytesIO(pending)
        wait = int(request.full_url.rsplit("?wait=", 1)[1])
        polls.append((wait, timeout_seconds))
        if retry_clock.now < 285:
            raise HTTPError(request.full_url, 503, "Restarting", {}, io.BytesIO())
        retry_clock.now += min(wait, timeout_seconds)
        if wait >= timeout_seconds:
            raise TimeoutError
        return io.BytesIO(json.dumps(completed("recovered")).encode() if wait else pending)

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)
    assert sdk.tool("files", "read") == "recovered"
    assert polls[0] == (25, 40)
    assert polls[-2:] == [(0, 15), (25, 40)]
    assert retry_clock.now == 310


@pytest.mark.usefixtures("in_main")
def test_superseded_attempt_exits_with_code_3(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """An attempt the run no longer names stops instead of acting."""
    gateway.refuse = (409, {"detail": "superseded"})
    with pytest.raises(SystemExit) as raised:
        sdk.tool("files", "read", path="a.txt")
    assert raised.value.code == 3


@pytest.mark.usefixtures("in_main")
def test_result_over_the_inline_limit_is_fetched_in_full_and_keeps_its_type(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """A receipt that only references its result makes the SDK read all of it, never the preview."""
    full = ["x" * 1023] * (9 * 1024)
    gateway.results["n0"] = full
    gateway.respond = lambda _request: completed("x" * 64, result_ref="n0")
    assert sdk.tool("files", "read_all") == full


@pytest.mark.usefixtures("in_main")
def test_now_and_random_are_value_nodes_whose_saved_results_they_return(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """The gateway makes the value, so a resume replays it; the SDK only gives it its type."""
    values = {"now": "2026-11-20T08:15:00+00:00", "random": 0.25}
    gateway.respond = lambda request: completed(values[request["args"]["op"]])

    moment, number = sdk.now(), sdk.random()

    assert (moment.isoformat(), moment.utcoffset().total_seconds(), number) == ("2026-11-20T08:15:00+00:00", 0, 0.25)
    assert [(node["key"], node["kind"], node["args"]) for node in gateway.nodes] == [
        ("@0", "value", {"op": "now"}),
        ("@1", "value", {"op": "random"}),
    ]


def _by_prompt(answers: dict[str, dict[str, object]]) -> Callable[[dict[str, object]], dict[str, object]]:
    """Answer each agent call with the receipt its prompt names, and every other node as completed."""

    def respond(request: dict[str, object]) -> dict[str, object]:
        args = request["args"]
        assert isinstance(args, dict)
        return answers[str(args["prompt"])] if request["kind"] == "agent" else completed(None)

    return respond


def _item(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


@pytest.mark.usefixtures("in_main")
def test_foreach_lanes_are_keyed_by_item_value(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """Each item runs in a lane named by its value, an equal item by its occurrence; the group names them in order."""
    gateway.respond = lambda request: completed(str(request["args"].get("prompt", "")).upper())  # type: ignore[union-attr]
    sdk.phase("Research")

    assert sdk.foreach(["b", "a", "b"], lambda item: sdk.agent(item)) == ["B", "A", "B"]

    a, b = _item("a"), _item("b")
    [group] = gateway.nodes_of_kind("group")
    assert (group["key"], group["args"]) == ("@0", {"op": "foreach"})
    assert group["meta"]["members"] == [f"/0:{b}", f"/0:{a}", f"/0:{b}#2"]
    assert group["meta"]["phase"] == "Research"
    assert group["meta"]["cached"] is True
    agents = {node["key"]: node["meta"] for node in gateway.nodes_of_kind("agent")}
    assert sorted(agents) == sorted([f"/0:{b}@0", f"/0:{a}@0", f"/0:{b}#2@0"])
    # A lane starts in the phase of the call that opened it, and the next call of the root lane follows the group.
    assert {meta["phase"] for meta in agents.values()} == {"Research"}
    sdk.agent("after")
    assert gateway.nodes[-1]["key"] == "@1"


@pytest.mark.usefixtures("in_main")
@pytest.mark.parametrize("fan_out", ["foreach", "parallel"])
def test_a_fan_out_whose_group_was_refused_opens_no_lane(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
    fan_out: str,
) -> None:
    """The key of the group holds a call that may have run: the refusal is raised, and no item's call is submitted."""
    refused = failed("indeterminate", "This call may already have run (attempt 1).")
    gateway.respond = lambda request: refused if request["kind"] == "group" else completed("ran")

    calls = {
        "foreach": lambda: sdk.foreach(["a", "b"], lambda item: sdk.tool("files", "write", path=item)),
        "parallel": lambda: sdk.parallel([lambda: sdk.tool("files", "write", path="a")]),
    }

    with pytest.raises(sdk.ToolError, match=r"This call may already have run \(attempt 1\)\.") as raised:
        calls[fan_out]()

    assert (raised.value.kind, [node["kind"] for node in gateway.nodes]) == ("indeterminate", ["group"])


@pytest.mark.usefixtures("in_main")
def test_fan_out_inside_a_lane_opens_lanes_below_it(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """A lane counts its own calls, and a fan-out inside it names its lanes under the lane's path."""
    gateway.respond = lambda _request: completed("ok")

    def both(item: str) -> list[object]:
        sdk.agent(f"first {item}")
        return sdk.parallel([lambda: sdk.agent(f"left {item}"), lambda: sdk.agent(f"right {item}")])

    assert sdk.foreach(["a"], both) == [["ok", "ok"]]

    keys = {str(node["args"].get("prompt", node["args"].get("op"))): node["key"] for node in gateway.nodes}  # type: ignore[union-attr]
    lane = f"/0:{_item('a')}"
    assert (keys["first a"], keys["parallel"]) == (f"{lane}@0", f"{lane}@1")
    assert (keys["left a"], keys["right a"]) == (f"{lane}/1:p0@0", f"{lane}/1:p1@0")


@pytest.mark.usefixtures("in_main")
def test_labels_follow_immediate_lanes_in_nested_fan_outs(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """Groups and shell get their immediate branch labels, never a label from an outer lane."""
    gateway.respond = lambda _request: completed({"exit_code": 0, "output": "ok"})
    batch = {"id": 42}
    labels_by_part = {"a": " Part ", "b": None, "c": 7.5, "d": " \t "}
    parts = list(labels_by_part)
    labeled = []

    def part_label(part: str) -> str | float | None:
        labeled.append(part)
        return labels_by_part[part]

    def _collect_parts() -> list[object]:
        return sdk.foreach(parts, lambda _: sdk.shell("echo ok"), item_label=part_label)

    def both(_batch: object) -> list[object]:
        sdk.tool("files", "read", path="a.txt")
        return sdk.parallel([_collect_parts, lambda: sdk.foreach([False], lambda _: sdk.shell("echo other"))])

    sdk.foreach([batch], both, item_label=lambda _: " Batch ")

    assert labeled == parts
    outer = f"/0:{_item(batch)}"
    named, unnamed = f"{outer}/1:p0", f"{outer}/1:p1"
    leaves = [f"{named}/0:{_item(part)}" for part in parts]
    other = f"{unnamed}/0:{_item(False)}"
    assert {node["key"]: node["meta"] for node in gateway.nodes_of_kind("group")} == {
        "@0": {"cached": True, "members": [outer], "inputs": sdk._stable_inputs([batch])["inputs"]},
        f"{outer}@1": {"cached": True, "members": [named, unnamed], "label": "Batch"},
        f"{named}@0": {
            "cached": True,
            "members": leaves,
            "label": "collect parts",
            "inputs": sdk._stable_inputs(parts)["inputs"],
        },
        f"{unnamed}@0": {"cached": True, "members": [other], "inputs": sdk._stable_inputs([False])["inputs"]},
    }
    tools = gateway.nodes_of_kind("tool")
    labels = {node["key"]: cast("dict[str, object]", node["meta"]).get("label") for node in tools}
    assert labels == {f"{outer}@0": None, f"{other}@0": None} | dict(
        zip((f"{lane}@0" for lane in leaves), ["Part · shell", None, "7.5 · shell", None], strict=True),
    )


@pytest.mark.usefixtures("in_main")
def test_foreach_does_not_promote_inputs_to_labels_by_default(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """Both ordinary and private-looking inputs stay out of group and shell display metadata."""
    gateway.respond = lambda _request: completed({"exit_code": 0, "output": "ok"})
    items = ["Planning", "(202) 555-0147", "604231", "4111 1111 1111 1111", {"title": "Private draft"}]

    def inspect_item(item: object) -> object:
        sdk.parallel([])
        sdk.shell("echo ok")
        return item

    assert sdk.foreach(items, inspect_item) == items
    assert all("label" not in cast("dict[str, object]", node["meta"]) for node in gateway.nodes)


def test_foreach_labels_unnamed_agents_without_changing_their_requests(
    gateway: FakeWorkflowGateway,
    run_source: Callable[[str], None],
) -> None:
    """Text and structured agents inherit only display labels; explicit names keep their original wire format."""
    baseline: dict[str, str] = {}
    for mode in ("default", "labels", "blank"):
        gateway.args = mode
        start = len(gateway.nodes)
        run_source("""\
from mindroom.workflow import agent, foreach

def main(mode):
    def review(item):
        agent("Plain reply")
        agent("Structured reply", schema={"type": "object"})
        agent("Final reply", name=f"review-{item}")
    options = {} if mode == "default" else {"item_label": lambda item: item.title() if mode == "labels" else " "}
    foreach(["west", "east"], review, **options)
""")
        agents = {node["key"]: node for node in gateway.nodes[start:] if node["kind"] == "agent"}
        for item in ("west", "east"):
            name = f"review-{item}"
            requests = (
                {"prompt": "Plain reply"},
                {"prompt": "Structured reply", "schema": {"type": "object"}},
                {"prompt": "Final reply", "name": name},
            )
            for index, expected in enumerate(requests):
                key = f"/0:{_item(item)}@{index}"
                args = cast("dict[str, object]", agents[key]["args"])
                assert args == expected
                meta: dict[str, object] = {"cached": True}
                if index == 2:
                    meta["name"] = name
                elif mode == "labels":
                    meta["label"] = item.title()
                assert agents[key]["meta"] == meta
                digest = node_digest("agent", args)
                if mode == "default":
                    baseline[key] = digest
                assert digest == baseline[key]


@pytest.mark.usefixtures("in_main")
def test_durable_foreach_rejects_noncallable_item_label(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """Bad label callbacks fail before a durable group is registered."""
    with pytest.raises(sdk.WorkflowError, match=r"item_label.*callable"):
        sdk.foreach(["left"], str.upper, item_label="not callable")
    assert gateway.nodes == []


def test_inline_foreach_does_not_call_item_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inline fan-out has no display labels and does not evaluate their callbacks."""
    monkeypatch.delenv(RUN_ID_ENV, raising=False)

    def unused(_item: str) -> str:
        pytest.fail("Inline foreach must not call item_label.")

    assert workflow_sdk.foreach(["left", "right"], str.upper, item_label=unused) == ["LEFT", "RIGHT"]


def test_inline_foreach_rejects_noncallable_item_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inline fan-out validates the callback even though it does not invoke it."""
    monkeypatch.delenv(RUN_ID_ENV, raising=False)
    with pytest.raises(workflow_sdk.WorkflowError, match=r"item_label.*callable"):
        workflow_sdk.foreach(["left"], str.upper, item_label="not callable")


@pytest.mark.usefixtures("in_main")
def test_parallel_discards_all_inferred_labels_on_a_collision(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """Even a uniquely named sibling stays unnamed when two inferred labels collide."""

    def collect_parts() -> list[object]:
        return sdk.foreach([], str)

    def _collect_parts() -> list[object]:
        return sdk.foreach([], str)

    def other() -> list[object]:
        return sdk.foreach([], str)

    sdk.parallel([collect_parts, _collect_parts, other])
    assert all("label" not in cast("dict[str, object]", node["meta"]) for node in gateway.nodes)


def test_renaming_labels_keeps_the_same_arguments_and_digests(
    gateway: FakeWorkflowGateway,
    run_source: Callable[[str], None],
) -> None:
    """Changing explicit or item labels on replay cannot change call identities."""
    gateway.respond = lambda _request: completed({"exit_code": 0, "output": "ok"})
    for name in ("Initial", "alias@example.test"):
        gateway.args = name
        run_source("""\
from mindroom.workflow import foreach, parallel, shell

def main(name):
    def calls(_):
        shell("echo ok", name=name)
        shell("echo sample")
    foreach(["Part"], calls, name=name, item_label=lambda _: name)
    parallel([], name=name)
""")

    original_nodes, renamed_nodes = gateway.nodes[:4], gateway.nodes[4:]
    for name, nodes in (("Initial", original_nodes), ("alias@example.test", renamed_nodes)):
        metadata = [cast("dict[str, object]", node["meta"]) for node in nodes]
        assert [meta["label"] for meta in metadata] == [name, name, f"{name} · shell", name]
        assert metadata[1]["name"] == name
        assert "name" not in metadata[2]
    for original, renamed in zip(original_nodes, renamed_nodes, strict=True):
        assert (original["key"], original["kind"]) == (renamed["key"], renamed["kind"])
        args = cast("dict[str, object]", original["args"])
        renamed_args = cast("dict[str, object]", renamed["args"])
        assert args == renamed_args
        kind = str(original["kind"])
        assert node_digest(kind, args) == node_digest(kind, renamed_args)


@pytest.mark.usefixtures("in_main")
def test_one_failure_lets_siblings_finish_then_raises_with_partial_results(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """Every call settles before the fan-out raises, with what succeeded and what failed by position."""
    gateway.respond = _by_prompt({"a": completed("A"), "b": failed("failed", "boom"), "c": completed(None)})

    with pytest.raises(sdk.PartialFailure) as caught:
        sdk.foreach(["a", "b", "c"], lambda item: sdk.agent(item))

    error = caught.value
    assert (error.ok, error.results, list(error.errors), error.items) == (
        ["A", "None"],
        ["A", None, "None"],
        [1],
        ["a", "b", "c"],
    )
    assert (error.kind, str(error)) == ("partial", "1 of 3 calls failed: [1] AgentError(failed): boom")
    assert isinstance(error.errors[1], sdk.AgentError)
    assert len(gateway.nodes_of_kind("agent")) == 3


@pytest.mark.usefixtures("in_main", "gateway")
def test_a_legitimate_none_result_is_not_a_failure(sdk: ModuleType) -> None:
    """Without an error the plain list returns, and a None in it is what the function returned."""
    assert sdk.foreach(["a", "b"], lambda item: sdk.tool("files", "touch", path=item)) == [None, None]


@pytest.mark.usefixtures("in_main")
def test_all_failed_raises_and_ok_is_empty(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """A fan-out in which nothing succeeded raises like any other, with nothing in `ok`."""
    gateway.respond = lambda request: failed("failed", "no") if request["kind"] == "tool" else completed(None)

    with pytest.raises(sdk.PartialFailure) as caught:
        sdk.parallel([lambda: sdk.tool("files", "read", path="a"), lambda: sdk.tool("files", "read", path="b")])

    error = caught.value
    assert (error.ok, error.results, sorted(error.errors), error.items) == ([], [None, None], [0, 1], None)
    assert str(error) == "2 of 2 calls failed: [0] ToolError(failed): no; [1] ToolError(failed): no"


@pytest.mark.usefixtures("in_main")
def test_a_script_bug_in_the_callback_is_an_error_at_its_position_with_a_node(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """An exception of the script's own code fails its item only, and the lane gets a node that shows it."""
    table = {"a": 1}

    with pytest.raises(sdk.PartialFailure) as caught:
        sdk.foreach(["a", "x"], lambda item: sdk.tool("files", "read", path=str(table[item])))

    assert isinstance(caught.value.errors[1], KeyError)
    assert str(caught.value) == "1 of 2 calls failed: [1] KeyError: 'x'"
    [node] = gateway.nodes_of_kind("error")
    assert (node["key"], node["args"]) == (f"/0:{_item('x')}@0", {"type": "KeyError", "message": "'x'"})


@pytest.mark.usefixtures("in_main", "retry_clock")
@pytest.mark.parametrize(
    ("status", "exit_code"),
    [(503, WORKFLOW_GATEWAY_UNREACHABLE_EXIT_CODE), (409, WORKFLOW_SUPERSEDED_EXIT_CODE)],
)
def test_stop_while_reporting_lane_error_propagates_to_fan_out(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
    status: int,
    exit_code: int,
) -> None:
    """Losing the gateway during error-node submission stops queued lanes and raises SystemExit, not PartialFailure."""
    started: list[int] = []

    def broken(item: int) -> None:
        started.append(item)
        gateway.refuse = (status, {"detail": "Unavailable"})
        msg = "callback failed"
        raise ValueError(msg)

    with pytest.raises(SystemExit) as stopped:
        sdk.foreach([0, 1], broken, max_concurrent=1)
    assert stopped.value.code == exit_code
    assert started == [0]


@pytest.mark.usefixtures("in_main")
def test_run_cancel_is_not_collected(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """An attempt that the run left behind exits from the fan-out itself: no item of it is a failure to catch."""

    def respond(request: dict[str, object]) -> dict[str, object]:
        if request["kind"] == "agent":
            gateway.refuse = (409, {"detail": "superseded"})
        return completed("ok")

    gateway.respond = respond

    with pytest.raises(SystemExit) as stopped:
        sdk.foreach(["a", "b", "c"], lambda item: sdk.agent(item), max_concurrent=1)

    assert stopped.value.code == 3
    assert len(gateway.nodes_of_kind("agent")) == 1


@pytest.mark.usefixtures("in_main")
def test_parallel_of_lambdas_over_a_loop_variable_is_refused(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """Functions that share one loop variable would all see its last value: the call says what to write instead."""
    prompts = ["a", "b"]

    with pytest.raises(sdk.WorkflowError, match="capture the same loop variable") as refused:
        sdk.parallel([lambda: sdk.agent(p) for p in prompts])  # noqa: B023 - the mistake under test.

    assert str(refused.value).endswith("Use foreach(prompts, lambda p: agent(p)).")
    assert gateway.nodes == []


@pytest.mark.usefixtures("in_main")
def test_parallel_of_distinct_functions_and_of_default_bound_lambdas_is_fine(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """A lambda that binds its value, different functions, and one function given twice each see what they should."""
    gateway.respond = lambda request: completed(str(request["args"].get("prompt", "")).upper())  # type: ignore[union-attr]
    prompts, tone = ["a", "b"], "x"

    def ask() -> str:
        return sdk.agent(tone)

    assert sdk.parallel([lambda p=p: sdk.agent(p) for p in prompts]) == ["A", "B"]
    assert sdk.parallel([lambda: sdk.agent(tone), lambda: sdk.agent(tone + "y")]) == ["X", "XY"]
    assert sdk.parallel([ask, ask]) == ["X", "X"]
    assert gateway.nodes_of_kind("group")[0]["meta"]["members"] == ["/0:p0", "/0:p1"]  # type: ignore[index]


@pytest.mark.usefixtures("in_main")
@pytest.mark.parametrize("durable", [False, True], ids=["inline", "durable"])
def test_parallel_accepts_one_callable_or_several(
    sdk: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    durable: bool,
) -> None:
    """List, single-callable, and varargs forms work in both modes without accepting eager values."""
    if not durable:
        sdk._local.lane = None
        monkeypatch.delenv(RUN_ID_ENV)

    def one() -> int:
        return 1

    def two() -> int:
        return 2

    class CallableIterable:
        __call__ = staticmethod(one)
        __iter__ = staticmethod(lambda: iter((two,)))

    assert sdk.parallel(one, two) == sdk.parallel([one, two]) == [1, 2]
    assert sdk.parallel(one) == [1]
    assert sdk.parallel(CallableIterable()) == [1]
    for invalid in ("ab", b"ab", [one, 2]):
        with pytest.raises(sdk.WorkflowError, match=r"parallel\(\) takes"):
            sdk.parallel(invalid)
    with pytest.raises(sdk.WorkflowError, match=r"parallel\(\) takes"):
        sdk.parallel(one, "ab")


@pytest.mark.usefixtures("in_main")
def test_parallel_accepts_callables_returned_by_calls(sdk: ModuleType) -> None:
    """A call can construct branches rather than execute them."""

    def make_branch(value: int) -> Callable[[], int]:
        return lambda: value

    factory = SimpleNamespace(ask=make_branch)
    assert sdk.parallel(sdk.foreach([1, 2], make_branch)) == [1, 2]
    assert sdk.parallel([factory.ask(1), factory.ask(2)]) == [1, 2]


@pytest.mark.usefixtures("in_main")
def test_parallel_given_results_says_to_pass_functions(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """`parallel([agent(a), agent(b)])` ran its calls one after the other already: the message shows the right form."""
    with pytest.raises(sdk.WorkflowError) as refused:
        sdk.parallel(["answer a", "answer b"])

    assert str(refused.value) == (
        "parallel() takes functions. Write parallel([lambda: agent(a), lambda: agent(b)]) or use foreach(items, fn)."
    )
    assert gateway.nodes == []


@pytest.mark.usefixtures("in_main")
@pytest.mark.parametrize("asked", [None, 5000])
def test_foreach_of_1000_items_opens_at_most_256_requests(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
    asked: int | None,
) -> None:
    """Items are fed to at most 256 lanes at a time, however many there are, and every result comes back in order.

    A `max_concurrent` above that asks for no more threads than the 256.
    """
    barrier = threading.Barrier(256, timeout=20)

    def respond(request: dict[str, object]) -> dict[str, object]:
        if request["kind"] != "tool":
            return completed(None)
        arguments = request["args"]["arguments"]  # type: ignore[index]
        if arguments["n"] < 256:
            # The first 256 calls are open together: the fan-out is parallel up to its limit.
            barrier.wait()
        return completed(arguments["n"])

    gateway.respond = respond

    options = {} if asked is None else {"max_concurrent": asked}
    assert sdk.foreach(range(1000), lambda n: sdk.tool("files", "stat", n=n), **options) == list(range(1000))

    assert gateway.peak_open == 256
    assert len(gateway.nodes_of_kind("group")[0]["meta"]["members"]) == 1000  # type: ignore[arg-type]


@pytest.mark.usefixtures("in_main")
def test_max_concurrent_of_a_fan_out_holds_its_lanes_to_that_many(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """`max_concurrent` of the call itself starts the next lane only when one has ended."""
    pair = threading.Barrier(2, timeout=20)

    def respond(request: dict[str, object]) -> dict[str, object]:
        if request["kind"] == "tool":
            # Two calls are open together, and never a third: twenty lanes without the limit would be.
            pair.wait()
        return completed(None)

    gateway.respond = respond

    assert sdk.foreach(range(20), lambda n: sdk.tool("files", "stat", n=n), max_concurrent=2) == [None] * 20
    assert gateway.peak_open == 2
    with pytest.raises(sdk.WorkflowError, match="max_concurrent must be a whole number of at least 1"):
        sdk.foreach([1], str, max_concurrent=0)


@pytest.mark.usefixtures("in_main")
def test_a_waiting_lane_lets_the_next_lane_start_at_max_concurrent_one(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """A lane whose call waits for a person gives its place to the next lane, and takes one again to go on."""
    submitted = threading.Event()

    def respond(request: dict[str, object]) -> dict[str, object]:
        if request["kind"] == "agent" and request["args"]["prompt"] == "b":  # type: ignore[index]
            submitted.set()
        return completed("ok")

    def hold(request: dict[str, object]) -> str | None:
        # The first item waits for a person until the second one has started.
        waits = request["kind"] == "agent" and request["args"]["prompt"] == "a"  # type: ignore[index]
        return "waiting" if waits and not submitted.is_set() else None

    gateway.respond, gateway.hold = respond, hold

    assert sdk.foreach(["a", "b"], lambda item: sdk.agent(item), max_concurrent=1) == ["ok", "ok"]


@pytest.mark.usefixtures("in_main")
def test_non_json_items_are_positional_and_marked(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """An item that is no JSON value is remembered by its position, and the group says that it is."""
    items = [object(), {"a": 1}, {1, 2}]

    assert sdk.foreach(items, lambda _item: None) == [None, None, None]

    [group] = gateway.nodes_of_kind("group")
    assert group["args"] == {"op": "foreach", "positional": True}
    assert group["meta"]["members"] == ["/0:p0", f"/0:{_item({'a': 1})}", "/0:p2"]  # type: ignore[index]


@pytest.mark.usefixtures("in_main")
def test_fan_out_of_nothing_returns_nothing_and_still_has_its_group(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """An empty list is a fan-out too: its group is saved, so a resume sees items that were added since."""
    assert (sdk.foreach([], str), sdk.parallel([])) == ([], [])
    assert [node["meta"]["members"] for node in gateway.nodes_of_kind("group")] == [[], []]  # type: ignore[index]


@pytest.mark.usefixtures("in_main", "retry_clock")
def test_amendment_control_resets_consecutive_server_faults(sdk: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """There can be a full run of retryable faults on either side of a validated handoff."""
    client = sdk._gateway()
    decision: Future[bool] = Future()
    script = sdk._Continuation("revision", "candidate.py", None, decision)
    monkeypatch.setattr(sdk._local, "continuation", script)
    cap = sdk._MAX_SERVER_FAULTS
    statuses = iter([*([500] * cap), 412, *([500] * cap), 200])

    def request(*_args: object, **_kwargs: object) -> object:
        status = next(statuses)
        if status == 200:
            return completed("result", id="n1")
        detail = {"amendment": "applied"} if status == 412 else "fault"
        raise GatewayHTTPError(status=status, reason="test", payload={"detail": detail}, sent_bytes=0)

    monkeypatch.setattr(client._transport, "request_json", request)
    assert sdk.tool("test", "read") == "result"
    assert decision.result(timeout=0) is True
