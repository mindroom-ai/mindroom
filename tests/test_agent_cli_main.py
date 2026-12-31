"""The agent CLI parses strict input without loading the runtime."""

# ruff: noqa: D103, ANN001
from __future__ import annotations

import json
import linecache
import signal
import subprocess
import sys
import threading
from email.message import Message
from io import BytesIO, StringIO, TextIOWrapper
from unittest.mock import create_autospec
from urllib.error import HTTPError

import pytest

from mindroom.agent_cli.client import AgentCliClient, AgentCliUnavailableError
from mindroom.agent_cli.main import (
    _OUTPUT_UNREACHABLE_SECONDS,
    _STDIN_CHUNK_BYTES,
    _forward_stdin,
    _parse_arguments,
    _read_call_arguments,
    _WorkerSignals,
    main,
)
from mindroom.script_runs.launch_contract import RUN_ID_ENV, digest_arguments
from mindroom.script_runs.transport import ScriptGatewayTransport
from mindroom.shell.output import format_shell_completion
from mindroom.tool_system.tool_access import ToolKey
from tests.workers_run_frames import FakeHTTPResponse, command_frames


def test_call_accepts_json_object() -> None:

    args = _parse_arguments(["tools", "call", "calculator", "add", "--json", '{"a":1,"b":2}'])
    assert _read_call_arguments(args) == {"a": 1, "b": 2}


@pytest.mark.parametrize("selector", [[], ["serper"], ["--toolkit", "serper"], ["serper", "--toolkit", "serper"]])
def test_list_omits_toolkit_unless_requested(selector, capsys, monkeypatch) -> None:
    class Client:
        def operation(self, payload: dict[str, object]) -> dict[str, object]:
            expected = {"operation": "tools.list", "cursor": "1", "limit": 2}
            if selector:
                expected["toolkit"] = "serper"
            assert payload == expected
            return {"items": [], "next_cursor": None}

    monkeypatch.setattr("mindroom.agent_cli.main.AgentCliClient", Client)
    assert main(["tools", "list", *selector, "--limit", "2", "--cursor", "1"]) == 0
    assert json.loads(capsys.readouterr().out) == {"items": [], "next_cursor": None}


def test_list_refuses_conflicting_toolkit_filters(capsys) -> None:
    assert main(["tools", "list", "desktop", "--toolkit", "serper"]) == 2
    assert "positional TOOLKIT and --toolkit must match" in capsys.readouterr().err


def test_describe_sends_no_singleton_requirement(monkeypatch) -> None:
    class Client:
        def operation(self, payload: dict[str, object]) -> dict[str, object]:
            assert payload == {"operation": "tools.describe", "toolkit": "serper"}
            return {"toolkit": "serper", "functions": []}

    monkeypatch.setattr("mindroom.agent_cli.main.AgentCliClient", Client)
    assert main(["tools", "describe", "serper"]) == 0


def test_dotted_name_selects_toolkit_and_function() -> None:

    describe = _parse_arguments(["tools", "describe", "matrix_message.matrix_message"])
    assert (describe.toolkit, describe.function) == ("matrix_message", "matrix_message")
    call = _parse_arguments(["tools", "call", "todo.todo", "--json", "{}"])
    assert (call.toolkit, call.function, call.timeout) == ("todo", "todo", None)


@pytest.mark.parametrize(
    "argv",
    [
        ["tools", "call", "matrix_room", "matrix_room", '{"action":"threads"}'],
        ["tools", "call", "matrix_room.matrix_room", '{"action":"threads"}'],
        *(
            ["tools", "call", "matrix_room.matrix_room", f'{space}{{"action":"threads"}}']
            for space in (" ", "\t", "\n")
        ),
    ],
)
def test_trailing_json_object_supplies_call_arguments(argv: list[str]) -> None:

    args = _parse_arguments(argv)
    assert (args.toolkit, args.function) == ("matrix_room", "matrix_room")
    assert _read_call_arguments(args) == {"action": "threads"}


def test_call_arguments_are_given_once(capsys: pytest.CaptureFixture[str]) -> None:

    with pytest.raises(SystemExit):
        _parse_arguments(["tools", "call", "a.b", '{"x":1}', "--json", '{"x":2}'])
    assert "give tool arguments once" in capsys.readouterr().err


def test_omitted_function(capsys: pytest.CaptureFixture[str]) -> None:
    for argv, expected_fn, expected_args in [
        (["tools", "call", "pull_requests", '{"a":1}'], None, {"a": 1}),
        (["tools", "call", "pull_requests", "--json", '{"a":1}'], None, {"a": 1}),
        (["tools", "call", "pull_requests"], None, {}),
        (["tools", "call", "pull_requests", "fn", '{"a":1}'], "fn", {"a": 1}),
    ]:
        parsed = _parse_arguments(argv)
        assert (parsed.toolkit, parsed.function) == ("pull_requests", expected_fn)
        assert _read_call_arguments(parsed) == expected_args

    for argv in (
        ["tools", "call", "pull_requests", '{"a":1}', '{"b":2}'],
        ["tools", "call", "pull_requests", '{"a":1}', "--json", '{"b":2}'],
    ):
        with pytest.raises(SystemExit):
            _parse_arguments(argv)
        assert "give tool arguments once" in capsys.readouterr().err


@pytest.mark.parametrize("action", ["describe", "call"])
@pytest.mark.parametrize("selector", ["", ".", "a.", ".b"])
def test_malformed_tool_selector_suggests_exact_names(action, selector, capsys) -> None:
    assert main(["tools", action, selector]) == 2
    assert "needs TOOLKIT, FUNCTION, TOOLKIT FUNCTION, or TOOLKIT.FUNCTION" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("selector", "descriptor"),
    [
        ("pull_requests", {"toolkit": "pull_requests", "function": "pull_requests", "description": "PRs"}),
        ("attachments", {"toolkit": "attachments", "function": "attachment", "description": "Attachments"}),
        (
            "big",
            {
                "toolkit": "big",
                "function": "huge",
                "context": {"name": "tool-schema-0", "length": 40000, "operation": "context.read"},
            },
        ),
    ],
)
def test_shorthand_call_resolves_via_describe_and_matches_explicit(
    selector: str,
    descriptor: dict[str, object],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, object]] = []

    class Client:
        def operation(self, payload: dict[str, object]) -> dict[str, object]:
            seen.append(payload)
            if payload["operation"] == "tools.describe":
                return descriptor
            return {
                "call_id": payload["call_id"],
                "toolkit": payload["toolkit"],
                "function": payload["function"],
                "status": "completed",
                "outcome": "ok",
            }

    monkeypatch.setattr("mindroom.agent_cli.main.AgentCliClient", Client)
    call_id = "12345678-1234-4234-8234-123456789abc"
    assert main(["tools", "call", selector, '{"action":"list"}', "--call-id", call_id]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    assert (
        main(
            [
                "tools",
                "call",
                f"{descriptor['toolkit']}.{descriptor['function']}",
                '{"action":"list"}',
                "--call-id",
                call_id,
            ],
        )
        == 0
    )
    capsys.readouterr()

    assert seen[0] == {"operation": "tools.describe", "toolkit": selector, "require_single": True}
    assert (
        seen[1]
        == seen[2]
        == {
            "operation": "tools.call",
            "toolkit": descriptor["toolkit"],
            "function": descriptor["function"],
            "call_id": call_id,
            "arguments": {"action": "list"},
        }
    )


def test_shorthand_call_bad_json_fails_locally(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "12345678-1234-4234-8234-123456789abc"

    def fail_client() -> object:
        pytest.fail("bad JSON must fail locally without creating AgentCliClient")

    monkeypatch.setattr("mindroom.agent_cli.main.AgentCliClient", fail_client)
    assert main(["tools", "call", "pull_requests", "{bad", "--call-id", call_id]) == 2
    assert "call_id" not in json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    ("outcome", "expected_code"),
    [
        (ValueError("Agent CLI request was rejected: Toolkit 'multi' has multiple functions: a, b"), 2),
        (AgentCliUnavailableError("Agent CLI transport outcome is unknown"), 4),
        ({"toolkit": "pull_requests", "function": ""}, 4),
    ],
)
def test_shorthand_call_describe_failure_submits_nothing_and_omits_call_id(
    outcome: BaseException | dict[str, object],
    expected_code: int,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "12345678-1234-4234-8234-123456789abc"
    seen: list[dict[str, object]] = []

    class Client:
        def operation(self, payload: dict[str, object]) -> dict[str, object]:
            seen.append(payload)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    monkeypatch.setattr("mindroom.agent_cli.main.AgentCliClient", Client)
    assert main(["tools", "call", "pull_requests", '{"action":"list"}', "--call-id", call_id]) == expected_code
    envelope = json.loads(capsys.readouterr().out)
    assert seen == [{"operation": "tools.describe", "toolkit": "pull_requests", "require_single": True}]
    assert "call_id" not in envelope


@pytest.mark.parametrize(
    "payload",
    ["[]", '{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}', "{", '"x"', '{"a":"' + "x" * 65536 + '"}'],
)
def test_call_rejects_non_strict_or_oversized_input(payload: str) -> None:

    args = _parse_arguments(["tools", "call", "calculator", "add", "--json", payload])
    with pytest.raises(ValueError, match="JSON"):
        _read_call_arguments(args)


def test_help_and_imports_need_no_runtime() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from mindroom.agent_cli.main import main; assert not any(x.startswith(('agno', 'pydantic', 'pydantic_settings', 'mindroom.api', 'mindroom.config', 'mindroom.constants', 'mindroom.credentials.manager', 'importlib.metadata')) for x in sys.modules); main(['--help']); "
            "main(['python', '--help']); assert 'mindroom.workflow' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    output = " ".join(result.stdout.split())
    assert "describe or call: TOOLKIT, FUNCTION, TOOLKIT FUNCTION, or TOOLKIT.FUNCTION" in output
    assert "run Python with pre-imported tool(), foreach(), parallel(), and large raw results" in output


@pytest.mark.parametrize("helper", ["tool", "describe_tool"])
def test_python_malformed_tool_selector_suggests_exact_names(helper, capsys, monkeypatch) -> None:
    monkeypatch.delenv(RUN_ID_ENV, raising=False)
    monkeypatch.setenv("MINDROOM_AGENT_CLI_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "test-grant")
    assert main(["python", "-c", f"{helper}('calculator.')"]) == 1
    advice = f"{helper}() requires TOOLKIT, FUNCTION, TOOLKIT and FUNCTION, or TOOLKIT.FUNCTION"
    assert advice in capsys.readouterr().err


def test_help_says_what_workers_run_needs(capsys: pytest.CaptureFixture[str]) -> None:
    """The CLI knows no config, so its help says the command works only for an agent that may name workers."""
    with pytest.raises(SystemExit):
        _parse_arguments(["--help"])
    assert "needs the agent's named_workers setting" in " ".join(capsys.readouterr().out.split())


def test_main_reports_missing_authority(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.delenv("MINDROOM_AGENT_CLI_URL", raising=False)
    monkeypatch.delenv("MINDROOM_AGENT_CLI_TOKEN", raising=False)
    assert main(["tools", "list"]) == 4
    assert json.loads(capsys.readouterr().out)["error"] == "Agent CLI authority is unavailable"


def test_file_stdin_and_exclusive_inputs(tmp_path, monkeypatch) -> None:

    path = tmp_path / "arguments.json"
    path.write_text('{"value":3}')
    assert _read_call_arguments(_parse_arguments(["tools", "call", "a", "b", "--json-file", str(path)])) == {"value": 3}
    monkeypatch.setattr(sys, "stdin", TextIOWrapper(BytesIO(b'{"value":4}')))
    assert _read_call_arguments(_parse_arguments(["tools", "call", "a", "b", "--json-stdin"])) == {"value": 4}
    with pytest.raises(SystemExit):
        _parse_arguments(["tools", "call", "a", "b", "--json", "{}", "--json-stdin"])
    with pytest.raises(SystemExit):
        _parse_arguments(["tools", "unknown"])


def test_failed_poll_keeps_the_admitted_receipt(capsys, monkeypatch) -> None:

    class Client:
        def operation(self, payload) -> dict[str, object]:
            return {"call_id": payload["call_id"], "toolkit": "a", "function": "b", "status": "queued"}

        def receipt(self, _call_id, **_kwargs: object) -> dict[str, object]:
            msg = "Agent CLI transport outcome is unknown"
            raise AgentCliUnavailableError(msg)

    monkeypatch.setattr("mindroom.agent_cli.main.AgentCliClient", Client)
    assert main(["tools", "call", "a.b", "--timeout", "1"]) == 3
    assert json.loads(capsys.readouterr().out)["status"] == "queued"


def _install_polling_client(
    monkeypatch,
    responses: list[dict[str, object]],
    *,
    initial: dict[str, object] | None = None,
    step: float = 0.0,
) -> tuple[list[tuple[str, dict[str, object]]], list[float]]:
    now, polls, sleeps = 0.0, [], []

    def advance(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    class Client:
        def operation(self, payload) -> dict[str, object]:
            assert initial is not None
            return {"call_id": payload["call_id"], **initial}

        def receipt(self, call_id, **kwargs: object) -> dict[str, object]:
            nonlocal now
            polls.append((call_id, kwargs))
            now += step
            return {"call_id": call_id, **responses[min(len(polls) - 1, len(responses) - 1)]}

    monkeypatch.setattr("mindroom.agent_cli.main.AgentCliClient", Client)
    monkeypatch.setattr("mindroom.agent_cli.main.time.monotonic", lambda: now)
    monkeypatch.setattr("mindroom.agent_cli.main.time.sleep", advance)
    return polls, sleeps


@pytest.mark.parametrize("submit_call", [True, False], ids=["tools-call", "calls-wait"])
def test_wait_by_default_continues_past_thirty_seconds(
    submit_call: bool,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_id = "12345678-1234-4234-8234-123456789abc"
    argv = ["tools", "call", "a.b", "--call-id", call_id] if submit_call else ["calls", "wait", call_id]
    initial: dict[str, object] | None = {"status": "queued", "progress_revision": 0} if submit_call else None
    completed: dict[str, object] = {"status": "completed", "outcome": "ok", "progress_revision": 2}
    polls, sleeps = _install_polling_client(
        monkeypatch,
        [
            {"status": "running", "progress_revision": 1},
            {"status": "running", "progress_revision": 2},
            completed,
        ],
        initial=initial,
        step=25.0,
    )
    assert main(argv) == 0
    assert json.loads(capsys.readouterr().out) == {"call_id": call_id, **completed}
    assert polls == [(call_id, {"wait": 25.0, "after_progress": rev}) for rev in (0 if submit_call else None, 1, 2)]
    assert sleeps == []


def test_tools_call_long_polls_immediately_without_sleeping(capsys, monkeypatch) -> None:
    polls, sleeps = _install_polling_client(
        monkeypatch,
        [{"status": "completed", "outcome": "ok", "progress_revision": 0}],
        initial={"status": "queued", "progress_revision": 0},
    )
    assert main(["tools", "call", "a.b", "--timeout", "10"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "ok"
    assert sleeps == []
    assert [kwargs for _, kwargs in polls] == [{"timeout": 15.0, "wait": 10.0, "after_progress": 0}]


def test_tools_call_repolls_without_sleeping_on_progress_update(capsys, monkeypatch) -> None:
    polls, sleeps = _install_polling_client(
        monkeypatch,
        [
            {"status": "running", "progress_revision": 1},
            {"status": "completed", "outcome": "done", "progress_revision": 1},
        ],
        initial={"status": "queued", "progress_revision": 0},
        step=0.01,
    )
    assert main(["tools", "call", "a.b", "--timeout", "10"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "done"
    assert sleeps == []
    assert [(k["after_progress"], k["wait"]) for _, k in polls] == [
        (0, pytest.approx(10.0)),
        (1, pytest.approx(9.99)),
    ]


def test_tools_call_sleeps_when_poll_returns_immediately_without_progress(capsys, monkeypatch) -> None:
    _polls, sleeps = _install_polling_client(
        monkeypatch,
        [{"status": "queued", "progress_revision": 2}],
        initial={"status": "queued", "progress_revision": 2},
        step=0.01,
    )
    assert main(["tools", "call", "a.b", "--timeout", "1"]) == 3
    assert json.loads(capsys.readouterr().out)["status"] == "queued"
    assert sleeps == [pytest.approx(0.2)] * 4 + [pytest.approx(0.15)]


def test_tools_call_timeout_zero_skips_receipt_polling(capsys, monkeypatch) -> None:
    polls, sleeps = _install_polling_client(
        monkeypatch,
        [{"status": "completed"}],
        initial={"status": "queued", "progress_revision": 0},
    )
    assert main(["tools", "call", "a.b", "--timeout", "0"]) == 3
    assert json.loads(capsys.readouterr().out)["status"] == "queued"
    assert polls == []
    assert sleeps == []


def test_calls_wait_long_polls_on_first_request(capsys, monkeypatch) -> None:
    call_id = "12345678-1234-4234-8234-123456789abc"
    polls, sleeps = _install_polling_client(monkeypatch, [{"status": "completed", "outcome": "ok"}])
    assert main(["calls", "wait", call_id, "--timeout", "10"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "ok"
    assert sleeps == []
    assert polls == [(call_id, {"timeout": 15.0, "wait": 10.0, "after_progress": None})]


def test_calls_wait_repolls_once_on_initial_progress_then_backs_off(capsys, monkeypatch) -> None:
    call_id = "12345678-1234-4234-8234-123456789abc"
    polls, sleeps = _install_polling_client(
        monkeypatch,
        [
            {"status": "running", "progress_revision": 1},
            {"status": "running", "progress_revision": 1},
            {"status": "completed", "outcome": "ok", "progress_revision": 1},
        ],
        step=0.01,
    )
    assert main(["calls", "wait", call_id]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "ok"
    assert [kwargs["after_progress"] for _, kwargs in polls] == [None, 1, 1]
    assert sleeps == [pytest.approx(0.2)]


def test_unknown_transport_preserves_exact_call_id(capsys, monkeypatch) -> None:

    monkeypatch.delenv("MINDROOM_AGENT_CLI_URL", raising=False)
    call_id = "12345678-1234-4234-8234-123456789abc"
    assert main(["tools", "call", "a", "b", "--call-id", call_id]) == 4
    assert json.loads(capsys.readouterr().out)["call_id"] == call_id


def _in_background_script(monkeypatch, tmp_path) -> None:
    token_path = tmp_path / "capability"
    token_path.write_text("script-token", encoding="utf-8")
    monkeypatch.delenv("MINDROOM_AGENT_CLI_URL", raising=False)
    monkeypatch.delenv("MINDROOM_AGENT_CLI_TOKEN", raising=False)
    monkeypatch.setenv("MINDROOM_SCRIPT_GATEWAY_URL", "http://primary:8765/api/script-gateway")
    monkeypatch.setenv("MINDROOM_SCRIPT_RUN_ID", "run-1")
    monkeypatch.setenv("MINDROOM_SCRIPT_TOKEN_PATH", str(token_path))
    monkeypatch.setattr("mindroom.script_sdk.uuid.uuid4", lambda: type("ID", (), {"hex": "call-1"})())


def _script_gateway(
    monkeypatch,
    state: str,
    *,
    result=None,
    error=None,
    on_poll=None,
) -> list[dict[str, object]]:
    """Answer every submission with one receipt in *state*, and return the submissions."""
    submitted: list[dict[str, object]] = []

    def open_request(_self, request, **_options: float) -> BytesIO:
        assert request.headers["Authorization"] == "Bearer script-token"
        if request.method != "POST" and on_poll is not None:
            return on_poll(request)
        payload = json.loads(request.data)
        submitted.append(payload)
        receipt = {
            "run_id": "run-1",
            "call_id": "call-1",
            "toolkit_name": payload.get("toolkit_name", ""),
            "function_name": payload["function_name"],
            "arguments_digest": digest_arguments(payload["arguments"]),
            "state": state,
            "created_at": "2026-11-04T00:00:00Z",
            "updated_at": "2026-11-04T00:00:01Z",
            "result": result,
            "error": error,
        }
        return BytesIO(json.dumps(receipt).encode())

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)
    return submitted


@pytest.mark.parametrize("toolkit", ["math_notebook", None], ids=["dotted", "bare"])
def test_background_cli_calls_with_script_capability(toolkit, capsys, monkeypatch, tmp_path) -> None:
    _in_background_script(monkeypatch, tmp_path)
    outcome = '{"operation": "addition", "result": 3}'
    submitted = _script_gateway(monkeypatch, "completed", result=outcome)
    arguments = {"function_name": "add", "a": 1, "b": 2}
    selector = f"{toolkit}.evaluate_function" if toolkit else "evaluate_function"

    assert main(["tools", "call", selector, json.dumps(arguments)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "toolkit": toolkit,
        "function": "evaluate_function",
        "status": "completed",
        "outcome": outcome,
    }
    expected = {"run_id": "run-1", "call_id": "call-1", "function_name": "evaluate_function", "arguments": arguments}
    if toolkit is not None:
        expected["toolkit_name"] = toolkit
    assert submitted == [expected]


@pytest.mark.parametrize(
    ("state", "kind", "exit_code"),
    [("failed", "tool_failure", 1), ("indeterminate", "indeterminate", 4)],
)
def test_an_unfinished_background_script_call_prints_its_error(
    state,
    kind,
    exit_code,
    capsys,
    monkeypatch,
    tmp_path,
) -> None:

    _in_background_script(monkeypatch, tmp_path)
    _script_gateway(monkeypatch, state, error={"kind": kind, "message": "boom", "retryable": False})

    assert main(["tools", "call", "slack", "slack_read", "{}"]) == exit_code
    assert json.loads(capsys.readouterr().out) == {
        "call_id": "call-1",
        "toolkit": "slack",
        "function": "slack_read",
        "status": state,
        "outcome": {"error": "boom", "kind": kind},
    }


@pytest.mark.parametrize(
    "argv",
    [
        ["tools", "list"],
        ["calls", "get", "12345678-1234-4234-8234-123456789abc"],
        ["context", "list"],
        ["tools", "call", "a.b", "--call-id", "12345678-1234-4234-8234-123456789abc"],
        ["tools", "call", "a.b", "--timeout", "0"],
    ],
)
def test_a_background_script_is_offered_only_tool_calls(argv, capsys, monkeypatch, tmp_path) -> None:

    _in_background_script(monkeypatch, tmp_path)
    assert main(argv) == 2
    assert "background script" in json.loads(capsys.readouterr().out)["error"]


def test_a_background_script_prints_a_result_at_the_gateway_limit(capsys, monkeypatch, tmp_path) -> None:

    _in_background_script(monkeypatch, tmp_path)
    _script_gateway(monkeypatch, "completed", result="x" * 65_500)

    assert main(["tools", "call", "file.read_file", "{}"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "x" * 65_500


def test_a_refused_receipt_lookup_leaves_the_accepted_call_indeterminate(capsys, monkeypatch, tmp_path) -> None:

    _in_background_script(monkeypatch, tmp_path)

    def refuse_poll(request) -> BytesIO:
        # The requester lost access after the call was accepted, so the gateway refuses to show its receipt.
        raise HTTPError(request.full_url, 404, "Not Found", Message(), BytesIO(b'{"detail":"unavailable"}'))

    pending = _script_gateway(monkeypatch, "pending", on_poll=refuse_poll)
    monkeypatch.setattr("mindroom.script_sdk.time.sleep", lambda _seconds: None)

    assert main(["tools", "call", "matrix_message.matrix_message", "{}"]) == 4
    output = json.loads(capsys.readouterr().out)
    assert (output["call_id"], output["status"]) == ("call-1", "indeterminate")
    assert len(pending) == 1


def test_a_background_script_without_its_capability_exits_4(capsys, monkeypatch, tmp_path) -> None:

    _in_background_script(monkeypatch, tmp_path)
    (tmp_path / "capability").unlink()

    assert main(["tools", "call", "a.b", "{}"]) == 4
    assert json.loads(capsys.readouterr().out)["error"] == "The MindRoom script capability token is unavailable."


def test_a_background_script_call_the_gateway_refused_failed(capsys, monkeypatch, tmp_path) -> None:

    _in_background_script(monkeypatch, tmp_path)

    def open_request(_self, request, **_options: float) -> BytesIO:
        # A tool outside the run's grants is refused before the gateway records the call.
        raise HTTPError(request.full_url, 404, "Not Found", Message(), BytesIO(b'{"detail":"unavailable"}'))

    monkeypatch.setattr(ScriptGatewayTransport, "_open", open_request)

    assert main(["tools", "call", "memory.memory", "{}"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


def _worker_client(monkeypatch, *frames: dict[str, object]) -> list[dict[str, object]]:
    """Answer one submitted call with the stream *frames*, and return what was sent."""
    sent: list[dict[str, object]] = []

    class Client:
        def operation(self, payload) -> dict[str, object]:
            sent.append(payload)
            return {"status": "queued"}

        def stream(self, call_id) -> object:
            assert call_id == sent[0]["call_id"]
            return iter(frames)

        def stdin(self, call_id, seq, data, *, eof) -> dict[str, object]:
            # Under pytest the CLI's stdin cannot be read, which it forwards as an empty one.
            assert (call_id, seq, data, eof) == (sent[0]["call_id"], 0, b"", True)
            return {"open": False}

    monkeypatch.setattr("mindroom.agent_cli.main.AgentCliClient", Client)
    monkeypatch.setattr("mindroom.agent_cli.main.time.sleep", lambda _seconds: None)
    return sent


def _completed(outcome: object) -> dict[str, object]:
    return {"status": "completed", "outcome": outcome}


def test_workers_run_sends_one_explicit_worker_call(capsys, monkeypatch) -> None:
    """Everything after ``--`` is the command, and the call is read however long it takes."""
    sent = _worker_client(
        monkeypatch,
        {"t": "progress", "text": "starting worker e2e-3..."},
        {"t": "keepalive"},
        *command_frames(b"shard 3 ok\n", header="[worker: e2e-3, started]"),
    )

    monkeypatch.setenv("WORKER_VAR", "invented-cli-value")
    argv = ["workers", "run", "e2e-3", "--resource-profile", "large", "--timeout", "900", "--tail", "20"]
    assert main([*argv, "--env", "WORKER_VAR", "--", "bash", "e2e/shard.sh", "--timeout", "3"]) == 0

    [call] = sent
    assert (call["operation"], call["toolkit"], call["function"]) == ("tools.call", "shell", "run_worker_command")
    assert call["worker_env"] == {"WORKER_VAR": "invented-cli-value"}
    # `--tail` stays an argument of the call, so approval, hooks and audit see the call they saw before streaming.
    assert call["arguments"] == {
        "args": ["bash", "e2e/shard.sh", "--timeout", "3"],
        "worker": "e2e-3",
        "resource_profile": "large",
        "pass_env": ["WORKER_VAR"],
        "kill_after": 900,
        "tail": 20,
    }
    assert call["stream"] is True
    output = capsys.readouterr()
    assert output.out == "shard 3 ok\n"
    assert output.err == "mindroom-agent: starting worker e2e-3...\nmindroom-agent: started worker e2e-3\n"


def test_workers_run_defaults_to_an_hour_and_the_normal_worker_size(monkeypatch) -> None:
    sent = _worker_client(monkeypatch, *command_frames(header="[worker: build]"))

    assert main(["workers", "run", "build", "--", "make test && make lint"]) == 0
    assert sent[0]["arguments"] == {
        "args": ["make test && make lint"],
        "worker": "build",
        "kill_after": 3600,
        "tail": 100,
    }


@pytest.mark.parametrize(
    "stdout",
    [
        "Exit code 0",
        "Exit code 3 was expected",
        "Exit code 3\nand more",
        "Stopped after 5s.",
        "Stopped after 60s. Nothing failed.",
        "Stopped after 60s.\nThen finished.",
        "[cwd: genuine]\nkept",
        "[worker: w]\nOutput:\nno final newline",
    ],
)
def test_workers_run_keeps_successful_command_output_verbatim(stdout, capsys, monkeypatch) -> None:
    """Output that resembles CLI or shell metadata is printed as it is, with nothing added, not even a newline."""
    _worker_client(monkeypatch, *command_frames(stdout.encode()))

    assert main(["workers", "run", "w", "--timeout", "60", "--", "pytest"]) == 0
    output = capsys.readouterr()
    assert (output.out, output.err) == (stdout, "")


@pytest.mark.parametrize(
    ("return_code", "exit_code"),
    [(1, 1), (3, 3), (137, 137), (255, 255), (-9, 137), (-15, 143)],
)
@pytest.mark.parametrize(
    ("stdout", "stderr"),
    [("", ""), ("ran 4 tests", ""), ("", "Killed"), ("ran 4 tests", "1 failed")],
)
def test_workers_run_exits_with_its_command_s_exit_code(
    return_code,
    exit_code,
    stdout,
    stderr,
    capsys,
    monkeypatch,
) -> None:
    """A failed command's exit code is the CLI's, after its output; a command a signal killed exits 128 + signal."""
    _worker_client(monkeypatch, *command_frames(stdout.encode(), stderr.encode(), code=return_code))

    assert main(["workers", "run", "w", "--", "pytest"]) == exit_code
    output = capsys.readouterr()
    assert (output.out, output.err) == (stdout, stderr)


@pytest.mark.parametrize("timeout", [1, 90, 3600])
@pytest.mark.parametrize(("stdout", "stderr"), [("", ""), ("still going\n", ""), ("still going\n", "warning\n")])
def test_workers_run_exits_124_for_a_command_stopped_at_its_time_limit(
    timeout,
    stdout,
    stderr,
    capsys,
    monkeypatch,
) -> None:
    """A command stopped at its time limit makes the CLI exit 124 and say so on stderr, after the output so far."""
    _worker_client(monkeypatch, *command_frames(stdout.encode(), stderr.encode(), code=-9, timed_out=True))

    assert main(["workers", "run", "w", "--timeout", str(timeout), "--", "sleep", "9999"]) == 124
    output = capsys.readouterr()
    assert output.out == stdout
    assert output.err == f"{stderr}mindroom-agent: stopped after {timeout}s\n"


class _Clock:
    """The CLI's clock, which only its own waiting moves."""

    def __init__(self) -> None:
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def monotonic(self) -> float:
        return self.now


@pytest.mark.parametrize(
    ("mode", "body", "expected_code"),
    [
        ("lost-owner", b'"shutdown-drain"\n', 255),
        ("signals-parked", b'"shutdown-drain"\n', 255),
        ("signals-unwinding", b'"shutdown-drain"\n', 255),
        ("signal-before-marker", b'"shutdown-drain"\n', 143),
        ("worker-object", b'{"t":"shutdown-drain"}\n{"t":"exit","code":7}\n', 7),
        ("reported-exit", b'{"t":"exit","code":7}\n"shutdown-drain"\n', 7),
    ],
)
def test_workers_run_waits_only_for_listener_drain(mode, body, expected_code, capsys, monkeypatch) -> None:
    """Close the stream before parking, with no new requests or early exit on graceful signals."""

    class DrainResponse(FakeHTTPResponse):
        def readline(self, size: int | None = -1, /) -> bytes:
            if mode == "signal-before-marker":
                signal.raise_signal(signal.SIGTERM)
            return super().readline(size)

        def close(self) -> None:
            if self.closed:
                return
            super().close()
            if mode == "signals-unwinding":
                signal.raise_signal(signal.SIGTERM)
                signal.raise_signal(signal.SIGTERM)

    response = DrainResponse(body)
    requests: list[str] = []
    waits: list[float] = []

    def exchange(_client, _connection, route: str, data: bytes | None, *, timeout: float) -> FakeHTTPResponse:
        del timeout
        requests.append(route)
        return FakeHTTPResponse(b'{"status":"running"}') if data is not None else response

    def wait(seconds: float) -> None:
        assert response.closed
        waits.append(seconds)
        if mode == "signals-parked":
            signal.raise_signal(signal.SIGTERM)
            signal.raise_signal(signal.SIGTERM)

    monkeypatch.setenv("MINDROOM_AGENT_CLI_URL", "http://primary:8765")
    monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "test-grant")
    monkeypatch.setattr(AgentCliClient, "_exchange", exchange)
    monkeypatch.setattr("mindroom.agent_cli.main.time.sleep", wait)
    monkeypatch.setattr("mindroom.agent_cli.main._discard_stdout", lambda: None)

    assert main(["workers", "run", "w", "--timeout", "1", "--", "true"]) == expected_code
    expected_routes = ["operations", "stream?shutdown_drain=1"]
    if mode == "signal-before-marker":
        expected_routes.append("cancel")
    assert [route.rsplit("/", 1)[-1] for route in requests] == expected_routes
    assert waits == ([_OUTPUT_UNREACHABLE_SECONDS] if expected_code == 255 else [])
    assert ("released the command's output stream during shutdown" in capsys.readouterr().err) == bool(waits)


@pytest.mark.parametrize("refused", [False, True], ids=["late-open", "late-refusal"])
def test_worker_stdin_stops_at_drain_during_a_post(refused, tmp_path, monkeypatch) -> None:
    """A POST still in flight at handoff must not cause another local read or cancel."""
    signals = _WorkerSignals()
    client = create_autospec(AgentCliClient, instance=True)
    refusals: list[str] = []

    def finish_post(*_args: object, **_kwargs: object) -> dict[str, object]:
        signals.drain()
        if refused:
            msg = "stdin refused"
            raise ValueError(msg)
        return {"open": True}

    client.stdin.side_effect = finish_post
    first, remaining = b"a" * _STDIN_CHUNK_BYTES, b"leave this unread"
    source = tmp_path / "stdin"
    source.write_bytes(first + remaining)
    with source.open("rb", buffering=0) as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        _forward_stdin(client, "call", threading.Event(), refusals, signals)
        assert stdin.read() == remaining
    client.stdin.assert_called_once_with("call", 0, first, eof=False)
    client.cancel.assert_not_called()
    assert not refusals


def _unreachable_worker_client(
    monkeypatch,
    *,
    failed_reads: int | None,
    fail_submission: bool = False,
    failed_read_seconds: float = 0,
    frames_before_failure: int = 0,
) -> tuple:
    """Simulate consecutive HTTP failures at the transport seam, using the actual client's timeouts.

    Each failed read of the stream first yields ``frames_before_failure`` of the command's frames.
    """
    clock = _Clock()
    reads: list[float] = []
    submissions: list[dict[str, object]] = []
    url = "http://primary:8765"
    lines = [json.dumps(frame).encode() + b"\n" for frame in command_frames(b"shard ok\n")]

    class Broken(FakeHTTPResponse):
        def readline(self, size: int | None = -1) -> bytes:
            line = super().readline(size)
            if not line:
                raise TimeoutError
            return line

    def exchange(_client, _connection, route: str, data: bytes | None, *, timeout: float) -> FakeHTTPResponse:
        if data is not None:
            submissions.append(json.loads(data))
            if fail_submission:
                raise TimeoutError
            return FakeHTTPResponse(b'{"status":"running"}')
        assert route == f"/api/agent-cli/calls/{submissions[0]['call_id']}/stream?shutdown_drain=1"
        reads.append(clock.now)
        if failed_reads is None or len(reads) <= failed_reads:
            clock.sleep(min(failed_read_seconds, timeout))
            if frames_before_failure:
                return Broken(b"".join(lines[:frames_before_failure]))
            raise TimeoutError
        return FakeHTTPResponse(b"".join(lines))

    monkeypatch.setenv("MINDROOM_AGENT_CLI_URL", url)
    monkeypatch.setenv("MINDROOM_AGENT_CLI_TOKEN", "private-capability")
    monkeypatch.setattr(AgentCliClient, "_exchange", exchange)
    monkeypatch.setattr("mindroom.agent_cli.main.time", clock)
    return clock, reads, submissions


def test_workers_run_keeps_trying_when_its_stream_cannot_be_reached_for_a_while(capsys, monkeypatch) -> None:
    """The command runs on in its worker, so a stream that cannot be reached is tried again."""
    _clock, reads, _submissions = _unreachable_worker_client(monkeypatch, failed_reads=5)

    assert main(["workers", "run", "w", "--", "bash", "shard.sh"]) == 0
    assert len(reads) == 6
    output = capsys.readouterr()
    assert (output.out, output.err) == ("shard ok\n", "")


@pytest.mark.parametrize("failed_read_seconds", [0, 30])
def test_workers_run_exits_255_when_the_stream_stays_unreachable(failed_read_seconds, capsys, monkeypatch) -> None:
    """After a minute of failed reads (including time spent in HTTP), report that the command may still run."""
    clock, reads, submissions = _unreachable_worker_client(
        monkeypatch,
        failed_reads=None,
        failed_read_seconds=failed_read_seconds,
    )

    assert main(["workers", "run", "w", "--", "bash", "shard.sh"]) == 255
    assert len(submissions) == 1
    assert len(reads) > 1
    assert clock.now - reads[0] == pytest.approx(60, abs=1)
    output = capsys.readouterr()
    assert output.out == ""
    assert "Agent CLI transport outcome is unknown" in output.err
    assert "may still be running in worker w" in output.err


@pytest.mark.parametrize("frames_before_failure", [1, 2])
def test_workers_run_does_not_read_a_stream_again_that_broke_after_it_began(
    frames_before_failure,
    capsys,
    monkeypatch,
) -> None:
    """MindRoom keeps no output for a second reader, so a stream lost midway never ends as a success."""
    _clock, reads, submissions = _unreachable_worker_client(
        monkeypatch,
        failed_reads=1,
        frames_before_failure=frames_before_failure,
    )

    assert main(["workers", "run", "w", "--", "bash", "shard.sh"]) == 255
    assert len(reads) == 1
    output = capsys.readouterr()
    assert output.out == ("shard ok\n" if frames_before_failure == 2 else "")
    assert f"may still be running in worker w (call {submissions[0]['call_id']})" in output.err


@pytest.mark.parametrize(("failed_reads", "expected_code"), [(None, 255), (2, 0)])
def test_workers_run_recovers_after_a_lost_submission_response(
    capsys,
    monkeypatch,
    failed_reads,
    expected_code,
) -> None:
    """Only read the stream: another submission could run the command twice."""
    clock, reads, submissions = _unreachable_worker_client(monkeypatch, failed_reads=failed_reads, fail_submission=True)

    assert main(["workers", "run", "w", "--", "true"]) == expected_code
    [submission] = submissions
    output = capsys.readouterr()
    if failed_reads is None:
        assert len(reads) > 1
        assert clock.now == pytest.approx(60)
        assert f"may still be running in worker w (call {submission['call_id']})" in output.err
    else:
        assert len(reads) == failed_reads + 1
        assert (output.out, output.err) == ("shard ok\n", "")


@pytest.mark.parametrize(
    ("receipt", "expected_code"),
    [
        (
            {
                "status": "failed",
                "error_kind": "named_worker_refusal",
                "outcome": "Cannot start worker 'w': 2 of the 2 named workers ...",
            },
            125,
        ),
        ({"status": "cancelled", "outcome": "Call cancelled before dispatch"}, 255),
        # Non-refusal receipts after submission exit 255 rather than claiming the command never ran.
        (_completed("Error: `worker` and `resource_profile` need a shell that runs in a worker"), 255),
        # A call that ended without its command's exit is no success, whatever its receipt's text says.
        (_completed("[worker: w]\n" + format_shell_completion("ran unstreamed", None, return_code=0)), 255),
    ],
)
def test_workers_run_exits_125_for_typed_refusals_and_255_otherwise(
    receipt,
    expected_code,
    capsys,
    monkeypatch,
) -> None:
    """A typed refusal exits 125; other non-command receipts after submit exit 255 and print their reason on stderr."""
    _worker_client(monkeypatch, receipt)

    assert main(["workers", "run", "w", "--", "true"]) == expected_code
    output = capsys.readouterr()
    assert output.out == ""
    assert str(receipt["outcome"]) in output.err


def test_workers_run_exits_125_when_mindroom_cannot_be_reached(capsys, monkeypatch) -> None:
    monkeypatch.delenv("MINDROOM_AGENT_CLI_URL", raising=False)
    monkeypatch.delenv("MINDROOM_AGENT_CLI_TOKEN", raising=False)

    assert main(["workers", "run", "w", "--", "true"]) == 125
    output = capsys.readouterr()
    assert output.out == ""
    assert "Agent CLI authority is unavailable" in output.err


@pytest.mark.parametrize(
    "argv",
    [
        ["workers", "run", "w"],
        ["workers", "run", "w", "--"],
        ["workers", "run", "w", "true"],
        ["workers", "run", "--", "true"],
        ["workers", "run", "w", "--timeout", "0", "--", "true"],
        ["workers", "run", "w", "--tail", "-1", "--", "true"],
        ["workers", "run", "w", "--resource-profile", "huge", "--", "true"],
    ],
)
def test_workers_run_needs_a_name_a_command_and_usable_limits(argv) -> None:
    with pytest.raises(SystemExit):
        _parse_arguments(argv)


@pytest.mark.parametrize("tail", [0, -1])
def test_workers_run_rejects_nonpositive_tail_without_submitting(tail, capsys, monkeypatch) -> None:
    """`--tail` no longer limits anything, and a value that never made sense is still refused."""
    sent = _worker_client(monkeypatch, *command_frames(b"finished\n"))

    assert main(["workers", "run", "w", "--tail", str(tail), "--", "true"]) == 2
    assert sent == []
    output = capsys.readouterr()
    assert output.out == ""
    assert "--tail" in output.err


def test_workers_run_prints_the_error_when_output_auto_save_fails(capsys, monkeypatch, tmp_path) -> None:
    """A refused output write returns a failure receipt, not a preview."""
    from mindroom.agent_cli.projection import project_cli_result  # noqa: PLC0415
    from mindroom.tool_system.output_files import ToolOutputFilePolicy  # noqa: PLC0415

    result = format_shell_completion("finished", None, return_code=0)
    policy = ToolOutputFilePolicy(tmp_path, max_bytes=1, auto_save_threshold_bytes=1)
    outcome = project_cli_result(f"[worker: w]\n{result}", policy, ToolKey("shell", "run_worker_command"))
    _worker_client(monkeypatch, _completed(outcome))

    assert main(["workers", "run", "w", "--", "true"]) == 255
    output = capsys.readouterr()
    assert output.out == ""
    assert "exceeds the 1 byte auto-save limit" in output.err


def test_a_background_script_cannot_run_commands_in_named_workers(capsys, monkeypatch, tmp_path) -> None:
    """Background scripts cannot submit a command to a named worker through the CLI."""
    _in_background_script(monkeypatch, tmp_path)
    monkeypatch.delenv("WORKER_VAR", raising=False)
    submitted = _script_gateway(monkeypatch, "completed", result={"output": "unexpected", "exit_code": 0})

    assert main(["workers", "run", "w", "--env", "WORKER_VAR", "--", "true"]) == 125
    assert not submitted
    output = capsys.readouterr()
    assert output.out == ""
    assert "A named worker needs a live reply or job" in output.err
    assert "background script" in output.err


def test_workers_run_passes_sandbox_flags_and_omits_unset_flags(monkeypatch) -> None:
    """Sandbox flags map directly to tool arguments; omitted flags stay absent so follow-ups inherit locked settings."""
    sent = _worker_client(monkeypatch, *command_frames(b"ok\n"))
    assert main(["workers", "run", "sbx", "--sandbox", "--", "echo", "hi"]) == 0
    assert sent[0]["arguments"] == {
        "args": ["echo", "hi"],
        "worker": "sbx",
        "kill_after": 3600,
        "tail": 100,
        "sandbox": True,
    }

    sent = _worker_client(monkeypatch, *command_frames(b"ok\n"))
    assert main(["workers", "run", "sbx", "--mount-dir", "scratch/job1", "--mount-read-only", "--", "ls"]) == 0
    assert sent[0]["arguments"] == {
        "args": ["ls"],
        "worker": "sbx",
        "kill_after": 3600,
        "tail": 100,
        "mount_dir": "scratch/job1",
        "mount_read_only": True,
    }

    sent = _worker_client(monkeypatch, *command_frames(b"ok\n"))
    assert main(["workers", "run", "sbx", "--", "pwd"]) == 0
    assert sent[0]["arguments"] == {
        "args": ["pwd"],
        "worker": "sbx",
        "kill_after": 3600,
        "tail": 100,
    }


def test_python_command_preserves_arguments(capsys, monkeypatch) -> None:
    code = 'import sys\n[sys.argv, sys._getframe().f_code.co_filename, "__file__" in globals()]'
    rest = ["--help", "--", "--max-output", "two words", ""]
    monkeypatch.setattr(sys, "argv", ["mindroom-agent", "python", "--max-output=1024", "-c", code, *rest])
    assert main() == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == [["-c", *rest], "<string>", False]
    assert output.err == ""
    assert main(["python", "-c", "-7"]) == 0
    assert capsys.readouterr().out == "-7\n"


@pytest.mark.parametrize(
    ("args", "expected"),
    [([], ["-"]), (["-", "--max-output", "--"], ["-", "--max-output", "--"])],
)
def test_python_reads_stdin(args, expected, capsys, monkeypatch) -> None:
    code = "import sys\n[sys.argv, __file__, sys._getframe().f_code.co_filename]"
    monkeypatch.setattr(sys, "stdin", StringIO(code))
    assert main(["python", "--max-output", "1024", *args]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == [expected, "<stdin>", "<stdin>"]
    assert output.err == ""


def test_python_runs_a_file_and_imports_from_its_resolved_parent(capsys, monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "mindroom.py").write_text("raise AssertionError('shadowed the installed MindRoom package')\n")
    (scripts / "ptc_file_helper.py").write_text("value = 6\n")
    (tmp_path / "run.py").symlink_to(scripts / "entry.py")
    code = """\
# coding: latin-1
import json
import sys
from mindroom.workflow import tool as sdk_tool
from ptc_file_helper import value
assert sdk_tool is tool
print(json.dumps([sys.argv, __file__, sys._getframe().f_code.co_filename, sys.path[-1], value, "é"]))
42
"""
    (scripts / "entry.py").write_bytes(code.encode("latin-1"))
    assert main(["python", "./run.py", "-h", "--max-output"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == [["./run.py", "-h", "--max-output"], "run.py", "run.py", str(scripts), 6, "é"]
    assert output.err == ""


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ('import sys\nsys.stdout.writelines(["pre", "fix"])\n{"✓": 6}', 'prefix\n{\n  "✓": 6\n}\n'),
        ('print("prefix")\n{"not JSON"}', "prefix\n{'not JSON'}\n"),
        ('float("nan")', "nan\n"),
        ('print("only once", end="")', "only once"),
    ],
)
def test_python_displays_the_last_expression(code, expected, capsys) -> None:
    assert main(["python", "-c", code]) == 0
    assert capsys.readouterr().out == expected


@pytest.mark.parametrize("mode", ["-c", "-", "file"])
def test_python_caps_stdout_and_spills_to_the_initial_workspace(mode, capsys, monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MINDROOM_AGENT_WORKSPACE", raising=False)
    workspace = tmp_path
    if mode != "-":
        workspace = tmp_path / "workspacé"
        workspace.mkdir()
        monkeypatch.setenv("MINDROOM_AGENT_WORKSPACE", workspace.name)
    (tmp_path / "other").mkdir()
    prefix = 'import os\nos.chdir("other")\nprint("HEAD:" + "é" * 10000, end="")\n'
    expected = "HEAD:" + "é" * 10000
    if mode == "file":
        (tmp_path / "script.py").write_text(prefix + 'print(":TAIL")\n"not displayed"\n')
        args = ["script.py"]
        expected += ":TAIL\n"
    else:
        code = prefix + '{"tail": ":TAIL"}'
        monkeypatch.setattr(sys, "stdin", StringIO(code))
        args = ["-c", code] if mode == "-c" else ["-"]
        expected += '\n{"tail":":TAIL"}\n'
    assert main(["python", "--max-output", "332", *args]) == 0
    output = capsys.readouterr()
    [spill] = (workspace / ".mindroom" / "ptc").iterdir()
    assert output.out == expected.encode()[:332].decode(errors="ignore")
    assert output.err.isascii()
    assert f"full output: {str(spill)!a}" in output.err
    assert spill.read_bytes() == expected.encode()
    assert not (tmp_path / "other" / ".mindroom").exists()


def _run_python_child(
    code: str,
    *options: str,
    merge_output: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "from mindroom.agent_cli.main import main; raise SystemExit(main())",
            "python",
            *options,
            "-c",
            code,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if merge_output else subprocess.PIPE,
        text=True,
        check=check,
        timeout=10,
    )


def test_python_streams_an_initial_prefix_in_order_with_subprocess_output() -> None:
    code = """\
import subprocess
import sys
print("first:", end="", flush=True)
_ = subprocess.run([sys.executable, "-c", 'print("child", end="")'], check=True)
print(":last")
"""
    result = _run_python_child(code, "--max-output", "60")
    assert result.stdout == "first:child:last\n"


def test_python_flushes_capped_prefix_before_stderr_and_allows_stream_alias(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MINDROOM_AGENT_WORKSPACE", str(tmp_path))
    code = 'import sys\nprint("abcdef")\nprint("ERROR", file=sys.stderr)\nsys.stderr = sys.stdout'
    result = _run_python_child(code, "--max-output", "3", merge_output=True)
    assert result.stdout.startswith("abcERROR\nmindroom-agent python: stdout truncated at 3 bytes; full output:")


def test_python_spill_failure_keeps_prefix_and_exit_code(capsys, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MINDROOM_AGENT_WORKSPACE", str(tmp_path))
    (tmp_path / ".mindroom").touch()  # A deterministic mkdir failure, independent of UID/permissions.
    code = 'print("HEAD:" + "x" * 9000 + ":TAIL"); raise SystemExit(7)'
    assert main(["python", "--max-output", "300", "-c", code]) == 7
    output = capsys.readouterr()
    assert output.out == "HEAD:" + "x" * 295
    assert "output could not be saved" in output.err


def test_python_saves_overflow_while_the_script_is_running(capsys, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MINDROOM_AGENT_WORKSPACE", str(tmp_path))
    code = """\
from pathlib import Path
print("x" * 9000, end="")
[spill] = Path('.mindroom/ptc').iterdir()
assert spill.read_bytes() == b"x" * 9000
"""
    monkeypatch.chdir(tmp_path)
    assert main(["python", "--max-output", "320", "-c", code]) == 0
    output = capsys.readouterr()
    assert "stdout truncated" in output.out + output.err


@pytest.mark.parametrize("options", [(), ("--max-output", "0")])
def test_python_stdout_is_unlimited_on_a_pipe_by_default_or_with_zero(options) -> None:
    result = _run_python_child('{"data": "x" * 20000}', *options)
    assert json.loads(result.stdout) == {"data": "x" * 20000}
    assert result.stderr == ""


@pytest.mark.parametrize("limit", [5, 8 * 1024 * 1024 + 32 * 1024])
def test_python_partial_spill_ends_on_a_utf8_boundary(limit, capsys, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MINDROOM_AGENT_WORKSPACE", str(tmp_path))
    assert main(["python", "--max-output", str(limit), "-c", 'print("界" * 3_000_000)']) == 0
    output = capsys.readouterr()
    [spill] = (tmp_path / ".mindroom" / "ptc").iterdir()
    assert output.out == "界" * (limit // 3)
    assert f"partial output (8 MiB limit): {str(spill)!a}" in output.err
    assert spill.read_text(encoding="utf-8") == "界" * ((8 * 1024 * 1024) // 3)


@pytest.mark.parametrize("limit", ["0", "32"])
def test_python_stdout_rejects_a_binary_probe(limit, capsys) -> None:
    code = """\
import sys
try:
    sys.stdout.write(b"")
except TypeError:
    print("text")
else:
    raise AssertionError("stdout accepted a binary probe")
"""
    assert main(["python", "--max-output", limit, "-c", code]) == 0
    assert capsys.readouterr() == ("text\n", "")


def test_python_uncapped_stdout_preserves_short_writes(monkeypatch) -> None:
    class ShortWriter(StringIO):
        def write(self, text: str) -> int:
            return super().write(text[:1] if text == "x\n" else text)

    stream = ShortWriter()
    monkeypatch.setattr(sys, "stdout", stream)
    assert main(["python", "-c", 'import sys; assert sys.stdout.write("x\\n") == 1; 42']) == 0
    assert stream.getvalue() == "x\n42\n"


@pytest.mark.parametrize("absent", [False, True])
def test_python_unavailable_stderr_does_not_leak_notices_or_mask_exit(absent, capsys, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MINDROOM_AGENT_WORKSPACE", str(tmp_path))
    stderr = None if absent else StringIO()
    if stderr is not None:
        stderr.close()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stderr", stderr)
        assert main(["python", "--max-output", "3", "-c", 'print("abcdef"); raise SystemExit(7)']) == 7
    assert capsys.readouterr() == ("abc", "")


def test_python_runs_with_a_cap_and_no_stdout(monkeypatch) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    code = 'import sys\nassert sys.stdout is None\nprint("discarded")\n42'
    assert main(["python", "--max-output", "3", "-c", code]) == 0
    assert sys.stdout is None


def test_python_leaves_a_scripts_stdout_redirect_in_place(capsys, monkeypatch) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", sys.stdout)
        code = 'import sys\nprint("before")\nsys.stdout = sys.stderr\nprint("after")'
        assert main(["python", "--max-output", "10", "-c", code]) == 0
        assert sys.stdout is sys.stderr
    assert capsys.readouterr() == ("before\n", "after\n")


def test_python_script_can_catch_native_sigint() -> None:
    result = _run_python_child(
        "import signal\ntry:\n    signal.raise_signal(signal.SIGINT)\nexcept KeyboardInterrupt:\n    print('caught')",
    )
    assert result.stdout == "caught\n"
    assert result.stderr == ""


def test_python_uncaught_sigint_preserves_native_process_exit() -> None:
    result = _run_python_child("import signal; signal.raise_signal(signal.SIGINT)", check=False)
    assert result.returncode == -signal.SIGINT
    assert "KeyboardInterrupt" in result.stderr


@pytest.mark.parametrize(
    "code",
    [
        'import sys\nprint("12345678")\nsys.stdout.close()',
        'import sys\nwith sys.stdout as out:\n    print("12345678", file=out)',
    ],
)
def test_python_close_preserves_streamed_stdout(code) -> None:
    result = _run_python_child(code, "--max-output", "10")
    assert result.stdout == "12345678\n"
    assert result.stderr == ""


def test_python_disarms_cached_stdout_writer_at_exit() -> None:
    code = 'import atexit, sys\natexit.register(sys.stdout.write, "after\\n")\nprint("before")'
    result = _run_python_child(code, "--max-output", "8")
    assert result.stdout == "before\nafter\n"


def test_python_formats_compact_json_when_pretty_output_would_exceed_budget(capsys) -> None:
    expected = 'é\n{"a":[1,2]}\n'
    assert main(["python", "--max-output", str(len(expected.encode())), "-c", 'print("é",end=""); {"a":[1,2]}']) == 0
    assert capsys.readouterr().out == expected


def test_python_shape_previews_json_keys_and_list_lengths_without_scalar_data(capsys) -> None:
    code = """\
import json
value = json.dumps({"rows": [{"id": 5, "blob": "secret" * 10000}, {"ignored": True}]})
[shape(value), shape(value, max_depth=1), shape("[invalid JSON"), shape({str(i): i for i in range(10)})]
"""
    assert main(["python", "-c", code]) == 0
    assert json.loads(capsys.readouterr().out) == [
        {"rows": {"length": 2, "sample": {"id": "int", "blob": "str"}}},
        {"rows": {"length": 2}},
        "str",
        {**dict.fromkeys(map(str, range(8)), "int"), "(omitted keys)": 2},
    ]


def test_python_defines_picklable_dataclasses_and_prebinds_workflow_helpers(capsys) -> None:
    code = """\
from __future__ import annotations
from dataclasses import dataclass
from pickle import dumps, loads
from typing import get_type_hints
from mindroom import workflow

helpers = (tool, shell, foreach, parallel, ShellResult, ToolError, PartialFailure, WorkflowError,
           list_tools, search_tools, describe_tool)
assert all(getattr(workflow, helper.__name__) is helper for helper in helpers)

@dataclass
class Item:
    name: str
    parent: Item | None = None

item = Item("child", Item("parent"))
assert get_type_hints(Item)["parent"] == (Item | None)
assert loads(dumps(item)) == item
parallel([lambda: item.name, lambda: item.parent.name])
"""
    assert main(["python", "-c", code]) == 0
    assert json.loads(capsys.readouterr().out) == ["child", "parent"]


def test_python_traceback_keeps_helper_frames_and_restores_interpreter_state(capsys, monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ptc_failure.py").write_text('def fail():\n    raise ValueError("helper failed")\n')
    original_argv, original_path, original_main = sys.argv, sys.path, sys.modules["__main__"]
    path_before = original_path.copy()
    stdout = sys.stdout
    assert isinstance(stdout, TextIOWrapper)
    stdout.reconfigure(line_buffering=False)
    code = """\
import sys
from ptc_failure import fail
sys.argv.append("added by snippet")
sys.path.append("added by snippet")
assert sys.stdout.line_buffering
fail()
"""
    assert main(["python", "-c", code]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert 'File "<string>", line 6' in output.err
    assert "fail()" in output.err
    assert 'ptc_failure.py", line 2, in fail' in output.err
    assert 'raise ValueError("helper failed")' in output.err
    assert "ptc_runner.py" not in output.err
    assert sys.argv is original_argv
    assert sys.path is original_path
    assert sys.path == path_before
    assert sys.stdout is stdout
    assert not stdout.line_buffering
    assert sys.modules["__main__"] is original_main
    assert "<string>" not in linecache.cache


def test_python_reports_syntax_errors(capsys) -> None:
    assert main(["python", "-c", "if:"]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert 'File "<string>", line 1' in output.err
    assert "if:" in output.err
    assert "SyntaxError" in output.err
    assert "ptc_runner.py" not in output.err


@pytest.mark.parametrize(("value", "status", "stderr"), [(None, 0, ""), (7, 7, ""), ("stop", 1, "stop\n")])
def test_python_system_exit(value, status, stderr, capsys) -> None:
    assert main(["python", "-c", f"raise SystemExit({value!r})"]) == status
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == stderr


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["-c"], "-c requires"),
        (["-x"], "unknown option"),
        (["missing.py"], "missing.py"),
        (["."], "cannot read file"),
        (["--max-output"], "requires BYTES"),
        (["--max-output", "-1", "-c", "42"], "non-negative integer"),
        (["--max-output=1.5", "-c", "42"], "non-negative integer"),
    ],
)
def test_python_input_errors_write_only_to_stderr(args, message, capsys, monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["python", *args]) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert message in output.err


def test_python_refuses_background_scripts(capsys, monkeypatch) -> None:
    monkeypatch.setenv(RUN_ID_ENV, "")
    assert main(["python", "-c", 'print("must not run")']) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "cannot run inside a background script" in output.err


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_python_help_is_available_inside_a_background_script(flag, capsys, monkeypatch) -> None:
    monkeypatch.setenv(RUN_ID_ENV, "example-run")
    assert main(["python", flag]) == 0
    output = capsys.readouterr()
    assert (
        output.out.splitlines()[0] == "usage: mindroom-agent python [--max-output BYTES] [-c CODE | - | FILE] [ARG ...]"
    )
    assert "foreach([" in output.out
    assert "tool(" in output.out
    assert "default 0, unlimited" in output.out
    assert "saves at most 8 MiB" in output.out
    assert "Pre-imported helpers:" in output.out
    assert "foreach(items, fn, *, max_concurrent=None)" in output.out
    assert "parallel([fn1, fn2], *, max_concurrent=None)" in output.out
    assert "zero-arg callables" in output.out
    assert "shape(value, max_depth=3)" in output.out
    assert 'tool("kit", "fn", {"cached": False})' in output.out
    assert output.err == ""
