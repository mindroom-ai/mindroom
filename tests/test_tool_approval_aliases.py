"""A tool's approval aliases let another function's approval rules judge its calls too."""

from __future__ import annotations

import asyncio
import json
import threading
from array import array
from collections import UserList
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.approval.response import plan_approval_calls
from mindroom.approval.tool_approval import (
    ToolApprovalScriptError,
    approval_policy_names,
    evaluate_tool_approval,
    tool_may_require_approval,
    toolkit_approval_alias,
)
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.llm.runs import ToolExecution
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.declarations import ApprovalAlias, ToolCategory, ToolFileAccess, ToolMetadata
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugins import candidate_tool_registry
from mindroom.tool_system.registry import ToolMetadataValidationError, builtin_tool_registry
from mindroom.tool_system.settings import export_tools_metadata
from mindroom.tool_system.tool_function import POLICY_CONFIRMATION_APPROVAL_TYPE
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.support.common import loop_runs_while_blocked
from tests.support.plugins import publish_test_plugins, register_test_tool
from tests.tool_approval_helpers import timed_out_judge

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from mindroom.constants import RuntimePaths

_SHELL = "run_shell_command"
# A review script that asks before a shell command that runs rm.
_RM_REVIEW = "def check(tool_name, arguments, agent_name):\n    return 'rm' in arguments['args'].split()\n"


def _judge_lines(arguments: Mapping[str, object]) -> Sequence[Mapping[str, object]] | None:
    """Judge ``run_line`` as the shell command it runs; a command that is not text cannot tell."""
    command = arguments.get("command")
    return [{"args": command}] if isinstance(command, str) else None


_LINES = ApprovalAlias(judged_as=_SHELL, judge=_judge_lines)


def _config(
    tmp_path: Path,
    *rules: dict[str, object],
    plugins: list[str] | None = None,
    desktop_pairing: str = "explicit_only",
) -> tuple[Config, RuntimePaths]:
    """Return a config with approval ``rules`` and ``plugins``, where ``rm_review.py`` is the rm review script."""
    runtime_paths = test_runtime_paths(tmp_path)
    (tmp_path / "rm_review.py").write_text(_RM_REVIEW, encoding="utf-8")
    config = Config(
        defaults={"desktop_pairing": desktop_pairing},
        agents={"code": AgentConfig(display_name="Code", role="Write code")},
        tool_approval={"rules": list(rules)},
        plugins=plugins or [],
    )
    return bind_runtime_paths(config, runtime_paths), runtime_paths


def _shell_review(**rule: object) -> dict[str, object]:
    return {"match": _SHELL, "script": "rm_review.py", **rule}


def _lines_tool(name: str = "lines", aliases: Mapping[str, ApprovalAlias] | None = None) -> ToolMetadata:
    return ToolMetadata(
        name=name,
        display_name="Lines",
        description="Runs command lines",
        category=ToolCategory.DEVELOPMENT,
        file_access=ToolFileAccess.UNCONFINED,
        approval_aliases={"run_line": _LINES} if aliases is None else aliases,
    )


async def _asks(
    config: Config,
    runtime_paths: RuntimePaths,
    arguments: dict[str, object],
    alias: ApprovalAlias = _LINES,
) -> tuple[bool, float]:
    return await evaluate_tool_approval(config, runtime_paths, "run_line", arguments, "code", alias)


@pytest.mark.asyncio
@pytest.mark.parametrize(("command", "asks"), [("rm -rf build", True), ("ls -la", False)])
async def test_the_judged_functions_rules_judge_the_calls_an_alias_names(
    tmp_path: Path,
    command: str,
    asks: bool,
) -> None:
    """A shell review asks before the alias's rm line, with the review rule's card timeout, and lets ls through."""
    config, runtime_paths = _config(tmp_path, _shell_review(timeout_days=1))

    requires_approval, timeout_seconds = await _asks(config, runtime_paths, {"command": command})

    assert requires_approval is asks
    if asks:
        assert timeout_seconds == 24 * 60 * 60


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("shell_rule", "asks"),
    [
        pytest.param(_shell_review(timeout_days=1), True, id="script"),
        pytest.param({"match": _SHELL, "action": "require_approval", "timeout_days": 1}, True, id="require"),
        pytest.param({"match": _SHELL, "action": "auto_approve", "timeout_days": 3}, False, id="never-asks"),
    ],
)
async def test_arguments_that_cannot_tell_ask_whenever_the_judged_rules_may(
    tmp_path: Path,
    shell_rule: dict[str, object],
    asks: bool,
) -> None:
    """A call whose arguments name no command fails closed: it asks unless no shell command ever would.

    A card it asks for stays open as long as the shell's rule says; otherwise its own rules say.
    """
    config, runtime_paths = _config(tmp_path, shell_rule)

    requires_approval, timeout_seconds = await _asks(config, runtime_paths, {"command": ["rm", "-rf", "/"]})

    assert requires_approval is asks
    assert timeout_seconds == (1 if asks else config.tool_approval.timeout_days) * 24 * 60 * 60


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "asks"),
    [("ls; rm -rf build", True), ("rm -rf build; ls", True), ("ls; pwd", False)],
)
async def test_a_call_that_amounts_to_several_judged_calls_asks_when_any_of_them_would(
    tmp_path: Path,
    command: str,
    asks: bool,
) -> None:
    """A line of several shell commands asks when the shell's rules would ask about any one of them."""
    config, runtime_paths = _config(tmp_path, _shell_review())
    alias = ApprovalAlias(
        judged_as=_SHELL,
        judge=lambda arguments: [{"args": part.strip()} for part in str(arguments["command"]).split(";")],
    )

    assert (await _asks(config, runtime_paths, {"command": command}, alias))[0] is asks


@pytest.mark.asyncio
@pytest.mark.parametrize("sequence", [list, tuple, UserList], ids=["list", "tuple", "user-list"])
async def test_a_judge_may_return_its_calls_as_any_sequence(
    tmp_path: Path,
    sequence: Callable[[list[dict[str, object]]], Sequence[Mapping[str, object]]],
) -> None:
    """The shell's rules judge the calls a judge returns in any sequence, not only in a list."""
    config, runtime_paths = _config(tmp_path, _shell_review())
    alias = ApprovalAlias(judged_as=_SHELL, judge=lambda arguments: sequence([{"args": arguments["command"]}]))

    assert (await _asks(config, runtime_paths, {"command": "rm -rf build"}, alias))[0] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rules",
    [
        pytest.param(({"match": _SHELL, "action": "auto_approve"},), id="auto-approved"),
        pytest.param((), id="default-auto-approves"),
    ],
)
async def test_a_judge_that_fails_cannot_refuse_a_call_no_judged_rule_can_ask_about(
    tmp_path: Path,
    rules: tuple[dict[str, object], ...],
) -> None:
    """When no shell call could ever ask, the judge is not consulted, so its failure leaves the call approved."""
    config, runtime_paths = _config(tmp_path, *rules)
    consulted: list[Mapping[str, object]] = []

    def failing_judge(arguments: Mapping[str, object]) -> Sequence[Mapping[str, object]] | None:
        consulted.append(arguments)
        return timed_out_judge(arguments)

    alias = ApprovalAlias(judged_as=_SHELL, judge=failing_judge)

    assert await _asks(config, runtime_paths, {"command": "rm -rf build"}, alias) == (
        False,
        config.tool_approval.timeout_days * 24 * 60 * 60,
    )
    assert consulted == []


@pytest.mark.asyncio
async def test_a_judge_that_waits_leaves_other_conversations_running(tmp_path: Path) -> None:
    """A judge waiting on a service holds up only the call it judges, so other conversations keep running meanwhile."""
    config, runtime_paths = _config(tmp_path, _shell_review())
    loop = asyncio.get_running_loop()
    judge_saw_loop_running: list[bool] = []

    def judge_waiting_on_a_service(arguments: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        judge_saw_loop_running.append(loop_runs_while_blocked(loop))
        return [{"args": arguments["command"]}]

    alias = ApprovalAlias(judged_as=_SHELL, judge=judge_waiting_on_a_service)

    assert (await _asks(config, runtime_paths, {"command": "rm -rf build"}, alias))[0] is True
    assert judge_saw_loop_running == [True]


@pytest.mark.asyncio
async def test_a_call_that_amounts_to_no_judged_call_follows_its_own_rules(tmp_path: Path) -> None:
    """Unlike arguments that cannot tell, a call the judge maps to no shell command asks nothing of the shell's rules."""
    config, runtime_paths = _config(tmp_path, {"match": _SHELL, "action": "require_approval"})
    alias = ApprovalAlias(judged_as=_SHELL, judge=lambda _arguments: [])

    assert (await _asks(config, runtime_paths, {"command": "rm -rf build"}, alias))[0] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("own_rule", "command"),
    [
        pytest.param({"match": "run_line", "action": "require_approval"}, "ls -la", id="own-rule-asks"),
        pytest.param({"match": "run_line", "action": "auto_approve"}, "rm -rf build", id="own-rule-cannot-lift"),
    ],
)
async def test_a_tools_own_rules_add_to_the_judged_rules(
    tmp_path: Path,
    own_rule: dict[str, object],
    command: str,
) -> None:
    """The function's own rule still asks, and auto-approving it does not let it run what the shell rule asks about."""
    config, runtime_paths = _config(tmp_path, own_rule, _shell_review())

    assert (await _asks(config, runtime_paths, {"command": command}))[0] is True


@pytest.mark.parametrize(
    ("shell_rule", "gated"),
    [
        pytest.param(_shell_review(), True, id="script"),
        pytest.param({"match": _SHELL, "action": "auto_approve"}, False, id="never-asks"),
    ],
)
def test_an_aliased_function_may_need_approval_whenever_the_judged_function_may(
    tmp_path: Path,
    shell_rule: dict[str, object],
    gated: bool,
) -> None:
    """The gate a run puts on the function follows the shell's rules, which its own auto-approval does not lift."""
    config, _ = _config(tmp_path, {"match": "run_line", "action": "auto_approve"}, shell_rule)

    assert tool_may_require_approval(config, "run_line", _LINES) is gated
    assert tool_may_require_approval(config, "run_line") is False


def _paused_call(name: str, arguments: dict[str, object], *, call_id: str = "call-1") -> ToolExecution:
    return ToolExecution(
        tool_call_id=call_id,
        tool_name=name,
        tool_args=arguments,
        requires_confirmation=True,
        approval_type=POLICY_CONFIRMATION_APPROVAL_TYPE,
    )


def _paused_line(command: str, *, call_id: str = "call-1", tool_name: str = "run_line") -> ToolExecution:
    return _paused_call(tool_name, {"command": command}, call_id=call_id)


async def _planned_asks(
    config: Config,
    runtime_paths: RuntimePaths,
    toolkit: str,
    *paused: ToolExecution,
) -> list[bool]:
    """Return whether the policy asks a person about each paused call of the agent, offered from ``toolkit``."""
    plan = await plan_approval_calls(
        tuple((tool, "code") for tool in paused),
        config=config,
        runtime_paths=runtime_paths,
        requester_id="@user:localhost",
        toolkit_owners={("code", tool.tool_name): toolkit for tool in paused},
        room_id="!room:localhost",
        thread_id="$thread",
    )
    return [call.human_approval_required for call in plan.calls]


@pytest.mark.asyncio
async def test_a_paused_call_is_judged_by_the_alias_its_toolkit_declares(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the function the toolkit declares the alias for has its calls judged by the shell's rules."""
    register_test_tool(monkeypatch, _lines_tool())
    register_test_tool(monkeypatch, _lines_tool("other_lines", aliases={}))
    config, runtime_paths = _config(tmp_path, _shell_review())

    rm, ls = _paused_line("rm -rf build"), _paused_line("ls", call_id="call-2")
    show_rm = _paused_line("rm -rf build", call_id="call-3", tool_name="show_line")
    assert await _planned_asks(config, runtime_paths, "lines", rm, ls, show_rm) == [True, False, False]
    assert await _planned_asks(config, runtime_paths, "other_lines", rm) == [False]


@pytest.mark.asyncio
async def test_a_preset_naming_the_toolkit_brings_its_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A call names the preset its agent authored; the alias of the tool the preset brings in still judges it."""
    assert "filesystem" in Config.expand_tool_names(["openclaw_compat"])
    register_test_tool(monkeypatch, _lines_tool("filesystem"))
    config, runtime_paths = _config(tmp_path, _shell_review())

    assert await _planned_asks(config, runtime_paths, "openclaw_compat", _paused_line("rm -rf build")) == [True]


@pytest.mark.asyncio
async def test_the_judged_function_is_judged_by_its_own_rules_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An alias never expands again: ``run_step``'s own alias to the shell does not judge the calls judged as it."""
    register_test_tool(
        monkeypatch,
        _lines_tool(aliases={"run_line": ApprovalAlias(judged_as="run_step", judge=_judge_lines)}),
    )
    register_test_tool(monkeypatch, _lines_tool("steps", aliases={"run_step": _LINES}))
    config, runtime_paths = _config(tmp_path, {"match": _SHELL, "action": "require_approval"})

    assert await _planned_asks(config, runtime_paths, "lines", _paused_line("rm -rf build")) == [False]
    assert await _planned_asks(config, runtime_paths, "steps", _paused_line("ls", tool_name="run_step")) == [True]


_PLUGIN_TOOLS = """\
from mindroom.plugin_api import ApprovalAlias, Toolkit, ToolCategory, ToolFileAccess, register_tool_with_metadata, tool


class LineTools(Toolkit):
    name = "lines"

    @tool
    def run_line(self, command: str) -> str:
        return command


def judge(arguments):
    return [{{"args": arguments["command"]}}]


@register_tool_with_metadata(
    name="lines",
    display_name="Lines",
    description="Runs command lines",
    category=ToolCategory.DEVELOPMENT,
    file_access=ToolFileAccess.UNCONFINED,
    approval_aliases={aliases},
)
def lines_tools():
    return LineTools
"""


@pytest.mark.asyncio
async def test_validating_a_plugin_edit_leaves_the_live_alias_judging(tmp_path: Path) -> None:
    """Validation runs the edited plugin's module again, yet the published alias keeps judging live calls."""
    plugin_root = tmp_path / "plugins" / "lines"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "lines", "tools_module": "tools.py", "skills": []}),
        encoding="utf-8",
    )
    tools_module = plugin_root / "tools.py"
    tools_module.write_text(
        _PLUGIN_TOOLS.format(aliases='{"run_line": ApprovalAlias("run_shell_command", judge)}'),
        encoding="utf-8",
    )
    config, runtime_paths = _config(tmp_path, _shell_review(), plugins=["./plugins/lines"])
    publish_test_plugins(config, runtime_paths)
    tools_module.write_text(_PLUGIN_TOOLS.format(aliases="{}"), encoding="utf-8")

    candidate, skipped = candidate_tool_registry(config, runtime_paths)

    assert skipped == ()
    edited = candidate.get("lines")
    assert edited is not None
    assert dict(edited.approval_aliases) == {}
    assert await _planned_asks(config, runtime_paths, "lines", _paused_line("rm -rf build")) == [True]


class _LineTools(Toolkit):
    name = "lines"

    @tool
    def run_line(self, command: str) -> str:
        """Run one command line."""
        return command


@pytest.mark.parametrize(
    ("alias_key", "declared"),
    [
        pytest.param("run_line", (), id="offered"),
        # An option of the toolkit, such as one that turns a function off, may leave a declared function out.
        pytest.param("run_lines", ("run_line", "run_lines"), id="declared"),
    ],
)
def test_a_toolkit_builds_when_each_alias_names_one_of_its_functions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alias_key: str,
    declared: tuple[str, ...],
) -> None:
    """An alias for a function the toolkit offers, or declares, builds the toolkit."""
    metadata = replace(_lines_tool(aliases={alias_key: _LINES}), function_names=declared, factory=lambda: _LineTools)
    register_test_tool(monkeypatch, metadata)

    toolkit = get_tool_by_name("lines", test_runtime_paths(tmp_path), tools=builtin_tool_registry(), worker_target=None)

    assert isinstance(toolkit, _LineTools)


def test_a_toolkit_whose_alias_names_none_of_its_functions_does_not_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A misspelled alias refuses the toolkit, naming it and the alias, instead of leaving its function unjudged."""
    register_test_tool(
        monkeypatch,
        replace(_lines_tool(aliases={"run_lien": _LINES}), factory=lambda: _LineTools),
    )

    with pytest.raises(ToolMetadataValidationError, match=r"Tool 'lines' .*approval alias.*run_lien"):
        get_tool_by_name("lines", test_runtime_paths(tmp_path), tools=builtin_tool_registry(), worker_target=None)


class _SessionTools:
    """A judge and a factory bound to state no copy can take, such as a lock guarding a client session."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def judge(self, arguments: Mapping[str, object]) -> Sequence[Mapping[str, object]] | None:
        with self._lock:
            return _judge_lines(arguments)

    def toolkit(self) -> type:
        return object


def test_the_tools_catalog_lists_a_tool_whose_alias_and_factory_hold_uncopyable_state() -> None:
    """The dashboard's tool catalog lists a toolkit with an alias as JSON, though its judge and factory hold a lock."""
    session = _SessionTools()
    metadata = replace(
        _lines_tool(aliases={"run_line": ApprovalAlias(judged_as=_SHELL, judge=session.judge)}),
        factory=session.toolkit,
    )

    (tool,) = export_tools_metadata({"lines": metadata})

    assert tool["name"] == "lines"
    json.dumps(tool)
    assert "approval_aliases" not in tool
    assert "factory" not in tool


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("judge", "error"),
    [
        pytest.param(timed_out_judge, "failed with TimeoutError", id="raises"),
        pytest.param(lambda arguments: arguments["command"], "neither a sequence", id="text"),
        pytest.param(lambda arguments: {"args": arguments["command"]}, "neither a sequence", id="one-mapping"),
        pytest.param(lambda arguments: [arguments["command"]], "neither a sequence", id="list-of-text"),
        pytest.param(lambda _arguments: "", "neither a sequence", id="empty-text"),
        pytest.param(lambda _arguments: b"", "neither a sequence", id="empty-bytes"),
        pytest.param(lambda _arguments: bytearray(), "neither a sequence", id="empty-bytearray"),
        pytest.param(lambda _arguments: memoryview(b""), "neither a sequence", id="empty-memoryview"),
        pytest.param(lambda _arguments: array("b"), "neither a sequence", id="empty-array"),
        pytest.param(lambda _arguments: {}, "neither a sequence", id="empty-mapping"),
    ],
)
async def test_a_judge_that_fails_is_an_approval_policy_error_like_a_failing_script(
    tmp_path: Path,
    judge: Callable[[Mapping[str, object]], Any],
    error: str,
) -> None:
    """A judge that raises or returns no sequence of calls fails the decision the way a failing approval script does.

    Its error names the function, never the judge's own message, and a malformed result never approves the call.
    """
    config, runtime_paths = _config(tmp_path, _shell_review())
    alias = ApprovalAlias(judged_as=_SHELL, judge=judge)

    with pytest.raises(ToolApprovalScriptError, match=error) as raised:
        await _asks(config, runtime_paths, {"command": "rm -rf build"}, alias)

    assert "run_line" in str(raised.value)
    assert "judging service" not in str(raised.value)


@pytest.mark.asyncio
async def test_desktop_approval_rules_gate_run_desktop_shell_and_fail_closed_on_invalid_args(
    tmp_path: Path,
) -> None:
    """Existing match: desktop rules (plain and script) gate run_desktop_shell, and unparseable args fail closed."""
    desktop_script = (
        "def check(tool_name, arguments, agent_name):\n"
        "    return arguments.get('action') == 'run_shell' and 'rm' in str(arguments.get('command', '')).split()\n"
    )
    (tmp_path / "desktop_review.py").write_text(desktop_script, encoding="utf-8")

    # 1. Plain match: desktop rule gates run_desktop_shell.
    plain_config, plain_paths = _config(tmp_path, {"match": "desktop", "action": "require_approval", "timeout_days": 2})
    alias = toolkit_approval_alias(plain_config, builtin_tool_registry(), "desktop", "run_desktop_shell")
    assert isinstance(alias, ApprovalAlias)
    assert alias.judged_as == "desktop"
    assert tool_may_require_approval(plain_config, "run_desktop_shell", alias) is True

    asks, timeout = await evaluate_tool_approval(
        plain_config,
        plain_paths,
        "run_desktop_shell",
        {"args": "ls -la"},
        "code",
        alias,
    )
    assert (asks, timeout) == (True, 2 * 24 * 60 * 60)
    asks_argv, _ = await evaluate_tool_approval(
        plain_config,
        plain_paths,
        "run_desktop_shell",
        {"args": ["git", "status"], "cwd": "/Users/me/repo"},
        "code",
        alias,
    )
    assert asks_argv is True

    # 2. Script rule inspecting action == "run_shell" and command gates matching calls (string & argv) and allows benign ones.
    script_config, script_paths = _config(
        tmp_path,
        {"match": "desktop", "script": "desktop_review.py", "timeout_days": 1},
    )
    assert tool_may_require_approval(script_config, "run_desktop_shell", alias) is True

    asks_rm_str, rm_timeout = await evaluate_tool_approval(
        script_config,
        script_paths,
        "run_desktop_shell",
        {"args": "rm -rf build", "cwd": "/Users/me"},
        "code",
        alias,
    )
    assert (asks_rm_str, rm_timeout) == (True, 24 * 60 * 60)

    asks_rm_argv, _ = await evaluate_tool_approval(
        script_config,
        script_paths,
        "run_desktop_shell",
        {"args": ["rm", "-rf", "build"]},
        "code",
        alias,
    )
    assert asks_rm_argv is True

    asks_ls, _ = await evaluate_tool_approval(
        script_config,
        script_paths,
        "run_desktop_shell",
        {"args": ["ls", "-la"]},
        "code",
        alias,
    )
    assert asks_ls is False

    assert alias.judge({"args": "pwd", "computer": " pair:office "}) == [
        {"action": "run_shell", "command": "pwd", "computer": "pair:office"},
    ]
    # 3. Missing/unparseable args or non-string cwd returns None from the judge and fails closed.
    for invalid_arguments in (
        {},
        {"args": None},
        {"args": ""},
        {"args": []},
        {"args": [""]},
        {"args": 123},
        {"args": ["echo", 1]},
        {"args": "ls", "computer": 123},
        {"args": "ls", "computer": " "},
        {"args": "ls", "cwd": 123},
        {"args": "ls", "mindroom_output_path": 123},
    ):
        assert alias.judge(invalid_arguments) is None
        failed_closed, _ = await evaluate_tool_approval(
            script_config,
            script_paths,
            "run_desktop_shell",
            invalid_arguments,
            "code",
            alias,
        )
        assert failed_closed is True


@pytest.mark.asyncio
async def test_desktop_shell_approval_alias_preserves_mindroom_output_path(tmp_path: Path) -> None:
    """Desktop approval scripts inspecting mindroom_output_path see it for run_desktop_shell and fail closed on invalid types."""
    output_script = (
        "def check(tool_name, arguments, agent_name):\n"
        "    return arguments.get('action') == 'run_shell' and 'mindroom_output_path' in arguments\n"
    )
    (tmp_path / "desktop_output_path.py").write_text(output_script, encoding="utf-8")
    config, paths = _config(
        tmp_path,
        {"match": "desktop", "script": "desktop_output_path.py", "timeout_days": 1},
    )
    alias = toolkit_approval_alias(config, builtin_tool_registry(), "desktop", "run_desktop_shell")
    assert isinstance(alias, ApprovalAlias)

    asks_with_path, _ = await evaluate_tool_approval(
        config,
        paths,
        "run_desktop_shell",
        {"args": "ls", "mindroom_output_path": "out/result.txt"},
        "code",
        alias,
    )
    assert asks_with_path is True
    assert alias.judge({"args": "ls", "mindroom_output_path": "out/result.txt"}) == [
        {"action": "run_shell", "command": "ls", "mindroom_output_path": "out/result.txt"},
    ]

    asks_without_path, _ = await evaluate_tool_approval(
        config,
        paths,
        "run_desktop_shell",
        {"args": "ls", "mindroom_output_path": None},
        "code",
        alias,
    )
    assert asks_without_path is False

    assert alias.judge({"args": "ls", "mindroom_output_path": 42}) is None
    asks_invalid, _ = await evaluate_tool_approval(
        config,
        paths,
        "run_desktop_shell",
        {"args": "ls", "mindroom_output_path": 42},
        "code",
        alias,
    )
    assert asks_invalid is True


@pytest.mark.asyncio
async def test_alias_judged_as_rules_respect_agent_name(tmp_path: Path) -> None:
    """Agent-scoped rules on an alias target gate only matching agents and avoid failing closed for others."""
    config, paths = _config(
        tmp_path,
        {"match": "desktop", "agents": "guarded", "action": "require_approval", "timeout_days": 2},
    )
    alias = toolkit_approval_alias(config, builtin_tool_registry(), "desktop", "run_desktop_shell")
    assert isinstance(alias, ApprovalAlias)

    assert tool_may_require_approval(config, "run_desktop_shell", alias, agent_name="other") is False
    assert tool_may_require_approval(config, "run_desktop_shell", alias, agent_name="guarded") is True
    assert await evaluate_tool_approval(
        config,
        paths,
        "run_desktop_shell",
        {"args": "ls", "mindroom_output_path": 42},
        "other",
        alias,
    ) == (False, 7 * 86400)
    assert await evaluate_tool_approval(
        config,
        paths,
        "run_desktop_shell",
        {"args": "ls", "mindroom_output_path": 42},
        "guarded",
        alias,
    ) == (True, 2 * 86400)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "required"),
    [
        ({"destination": "settings/appearance", "params": {"setting": "messageSpacing"}}, True),
        ({"destination": "room/panel/computer"}, True),
        ({"destination": "room/panel/members"}, False),
        ({"destination": "connections/models"}, False),
        ({"destination": "settings"}, True),
        ({"destination": "room/panel/computer", "params": {"unknown": "invalid"}}, True),
        ({"params": {}}, True),
    ],
)
async def test_open_ui_uses_both_legacy_approval_policies(
    tmp_path: Path,
    arguments: dict[str, object],
    required: bool,
) -> None:
    """Canonical names and setting focus cannot skip argument-specific approvals on older actions."""
    config, paths = _config(
        tmp_path,
        {"match": "open_settings", "arguments": {"section": "general"}, "action": "require_approval"},
        {"match": "open_panel", "arguments": {"panel": "computer"}, "action": "require_approval"},
    )
    registry = builtin_tool_registry()
    alias = toolkit_approval_alias(config, registry, "chat_ui", "open_ui")
    assert tool_may_require_approval(config, "open_ui", alias)
    assert set(approval_policy_names(config, registry, "chat_ui", "open_ui")) == {
        "open_ui",
        "open_settings",
        "open_panel",
    }
    assert (await evaluate_tool_approval(config, paths, "open_ui", arguments, "code", alias))[0] is required


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("section", "arguments"),
    [
        ("general", {"section": "appearance"}),
        ("general", {}),
        ("appearance", {"section": "general"}),
        ("appearance", {}),
    ],
)
async def test_settings_canonical_and_legacy_rules_gate_either_spelling_and_the_default(
    tmp_path: Path,
    section: str,
    arguments: dict[str, object],
) -> None:
    """An allow on the supplied form must not lift a requirement on an equivalent Settings section."""
    config, paths = _config(
        tmp_path,
        {"match": "open_settings", "arguments": {"section": section}, "action": "require_approval"},
        {"match": "open_settings", "action": "auto_approve"},
    )
    tool = _paused_call("open_settings", arguments)
    assert await _planned_asks(config, paths, "chat_ui", tool) == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", ["default", "catchall-rule", "catchall-script"])
@pytest.mark.parametrize("allowed_section", ["general", "appearance"])
async def test_settings_only_primary_allowlist_beats_a_fallback(
    tmp_path: Path,
    fallback: str,
    allowed_section: str,
) -> None:
    """A projected allow cannot override the primary's default, catchall, or script decision."""
    rules: list[dict[str, object]] = [
        {"match": "open_ui", "action": "auto_approve"},
        {"match": "open_settings", "arguments": {"section": allowed_section}, "action": "auto_approve"},
    ]
    if fallback == "catchall-rule":
        rules.append({"match": "open_settings", "action": "require_approval"})
    elif fallback == "catchall-script":
        (tmp_path / "settings_review.py").write_text(
            "def check(tool_name, arguments, agent_name):\n"
            "    assert arguments in ({}, {'section': 'general'}, {'section': 'notifications'})\n"
            "    return True\n",
            encoding="utf-8",
        )
        rules.append({"match": "open_settings", "script": "settings_review.py"})
    config, paths = _config(tmp_path, *rules)
    if fallback == "default":
        config.tool_approval.default = "require_approval"
    for tool_name, key, prefix in (("open_settings", "section", ""), ("open_ui", "destination", "settings/")):
        calls = (
            _paused_call(tool_name, {key: f"{prefix}{section}"}, call_id=f"call-{section}")
            for section in ("general", "appearance", "notifications")
        )
        default = _paused_call(tool_name, {key: "settings"} if prefix else {}, call_id="call-default")
        general_needs_approval = allowed_section != "general"
        assert await _planned_asks(config, paths, "chat_ui", *calls, default) == [
            general_needs_approval,
            general_needs_approval,
            True,
            general_needs_approval if prefix else True,
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("require_first", [False, True], ids=["later", "earlier"])
@pytest.mark.parametrize("tool_name", ["open_ui", "open_settings"])
async def test_settings_specific_requirements_win_over_an_equivalent_allowlist(
    tmp_path: Path,
    tool_name: str,
    *,
    require_first: bool,
) -> None:
    """An explicit requirement for the other spelling is not a fallback, whatever its order."""
    allow = {"match": "open_settings", "arguments": {"section": "general"}, "action": "auto_approve"}
    require = {"match": "open_settings", "arguments": {"section": "appearance"}, "action": "require_approval"}
    rules = (require, allow) if require_first else (allow, require)
    config, paths = _config(tmp_path, *rules)
    arguments: dict[str, object] = (
        {"destination": "settings/general"} if tool_name == "open_ui" else {"section": "general"}
    )
    assert await _planned_asks(config, paths, "chat_ui", _paused_call(tool_name, arguments)) == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("open_ui", {"destination": "settings/appearance"}),
        ("open_settings", {"section": "appearance"}),
    ],
)
async def test_settings_alternate_can_select_a_later_overlapping_requirement(
    tmp_path: Path,
    tool_name: str,
    arguments: dict[str, object],
) -> None:
    """General selects the allowlist, but Appearance selects the overlapping requirement."""
    config, paths = _config(
        tmp_path,
        {"match": "open_settings", "arguments": {"section": "general"}, "action": "auto_approve"},
        {"match": "open_settings", "arguments": {"section": ["general", "appearance"]}, "action": "require_approval"},
    )
    assert await _planned_asks(config, paths, "chat_ui", _paused_call(tool_name, arguments)) == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected"),
    [
        ("open_settings", {"section": "general"}, {"section": "general"}),
        (
            "open_settings",
            {"section": "general", "mindroom_output_path": "out/result.txt", "background_after": 5},
            {"section": "general", "mindroom_output_path": "out/result.txt", "background_after": 5},
        ),
        ("open_settings", {"section": "general", "setting": None}, {"section": "general"}),
        ("open_settings", {}, {}),
        ("open_settings", {"setting": None}, {}),
        (
            "open_settings",
            {"setting": None, "mindroom_output_path": "out/result.txt"},
            {"mindroom_output_path": "out/result.txt"},
        ),
        ("open_settings", {"section": "appearance"}, {"section": "general"}),
        ("open_settings", {"section": "appearance", "setting": None}, {"section": "general"}),
        ("open_settings", {"setting": "messageSpacing"}, {"setting": "messageSpacing"}),
        ("open_ui", {"destination": "settings/appearance"}, {"section": "general"}),
        ("open_ui", {"destination": "settings"}, {"section": "general"}),
        (
            "open_ui",
            {"destination": "settings/appearance", "params": {"setting": "messageSpacing"}},
            {"section": "general", "setting": "messageSpacing"},
        ),
        (
            "open_ui",
            {
                "destination": "settings/appearance",
                "params": {"setting": "messageSpacing"},
                "mindroom_output_path": "out/result.txt",
            },
            {"section": "general", "setting": "messageSpacing", "mindroom_output_path": "out/result.txt"},
        ),
    ],
)
@pytest.mark.parametrize("required", [False, True])
async def test_settings_generic_script_uses_only_the_legacy_input(
    tmp_path: Path,
    tool_name: str,
    arguments: dict[str, object],
    expected: dict[str, object],
    *,
    required: bool,
) -> None:
    """Real legacy inputs and their new equivalents invoke the script exactly once."""
    (tmp_path / "settings_review.py").write_text(
        "calls = 0\n"
        "def check(tool_name, arguments, agent_name):\n"
        "    global calls\n"
        "    calls += 1\n"
        "    assert calls == 1\n"
        "    assert tool_name == 'open_settings'\n"
        f"    assert arguments == {expected!r}\n"
        f"    return {required!r}\n",
        encoding="utf-8",
    )
    config, paths = _config(tmp_path, {"match": "open_settings", "script": "settings_review.py"})
    assert await _planned_asks(config, paths, "chat_ui", _paused_call(tool_name, arguments)) == [required]


@pytest.mark.asyncio
async def test_settings_script_selected_only_by_an_alternate_spelling_asks(tmp_path: Path) -> None:
    """A spelling-specific script still gates the action without receiving invented arguments."""
    (tmp_path / "legacy_review.py").write_text(
        "def check(tool_name, arguments, agent_name):\n    return {'general': False}[arguments['section']]\n",
        encoding="utf-8",
    )
    config, paths = _config(
        tmp_path,
        {"match": "open_settings", "arguments": {"section": "appearance"}, "script": "alternate_review.py"},
        {"match": "open_settings", "script": "legacy_review.py"},
    )
    call = _paused_call("open_settings", {"section": "general"})
    assert await _planned_asks(config, paths, "chat_ui", call) == [True]


@pytest.mark.asyncio
async def test_open_ui_own_rule_cannot_be_shadowed_by_a_legacy_allowlist(tmp_path: Path) -> None:
    """Only spellings judged under the same tool name can shadow a fallback."""
    config, paths = _config(
        tmp_path,
        {"match": "open_settings", "arguments": {"section": "general"}, "action": "auto_approve"},
        {"match": "open_*", "action": "require_approval"},
    )
    call = _paused_call("open_ui", {"destination": "settings/general"})
    assert await _planned_asks(config, paths, "chat_ui", call) == [True]


@pytest.mark.asyncio
async def test_open_panel_default_cannot_skip_a_members_approval_rule(tmp_path: Path) -> None:
    """Omitting the panel opens Members and must honor the corresponding argument rule."""
    config, paths = _config(
        tmp_path,
        {"match": "open_panel", "arguments": {"panel": "members"}, "action": "require_approval"},
    )
    tool = _paused_call("open_panel", {})
    assert await _planned_asks(config, paths, "chat_ui", tool) == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_name", "field", "value"),
    [("open_settings", "section", "general"), ("open_panel", "panel", "members")],
)
async def test_explicit_wrapper_allowlist_cannot_skip_the_script_for_omitted_arguments(
    tmp_path: Path,
    tool_name: str,
    field: str,
    value: str,
) -> None:
    """A wrapper still asks when its original omission matches a script before any projection."""
    (tmp_path / "review_omission.py").write_text(
        f"def check(tool_name, arguments, agent_name):\n    return {field!r} not in arguments\n",
        encoding="utf-8",
    )
    config, paths = _config(
        tmp_path,
        {"match": tool_name, "arguments": {field: value}, "action": "auto_approve"},
        {"match": tool_name, "script": "review_omission.py"},
    )
    omitted = _paused_call(tool_name, {}, call_id="omitted")
    explicit = _paused_call(tool_name, {field: value}, call_id="explicit")
    assert await _planned_asks(config, paths, "chat_ui", omitted, explicit) == [True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected"),
    [
        ("open_panel", {}, {}),
        ("open_panel", {"panel": "members"}, {"panel": "members"}),
        (
            "open_ui",
            {"destination": "room/panel/members", "mindroom_output_path": "out/result.txt"},
            {"panel": "members", "mindroom_output_path": "out/result.txt"},
        ),
    ],
)
async def test_panel_generic_script_uses_the_legacy_input_once(
    tmp_path: Path,
    tool_name: str,
    arguments: dict[str, object],
    expected: dict[str, object],
) -> None:
    """Keep the omitted legacy panel omitted and carry effective arguments into the new alias."""
    (tmp_path / "panel_review.py").write_text(
        "def check(tool_name, arguments, agent_name):\n"
        "    global calls\n"
        "    calls += 1\n"
        "    assert calls == 1\n"
        "    assert tool_name == 'open_panel'\n"
        f"    assert arguments == {expected!r}\n"
        "    return False\n"
        "calls = 0\n",
        encoding="utf-8",
    )
    config, paths = _config(tmp_path, {"match": "open_panel", "script": "panel_review.py"})
    assert await _planned_asks(config, paths, "chat_ui", _paused_call(tool_name, arguments)) == [False]
