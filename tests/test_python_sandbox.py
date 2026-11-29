"""Test the native Python Sandbox toolkit and its Monty isolation boundary."""

from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from mindroom.agents import _is_workspace_writer
from mindroom.api.connections_contacts import _reach
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools import python_sandbox as sandbox_module
from mindroom.custom_tools.python_sandbox import PythonSandboxTools
from mindroom.tool_approval_grants import grant_operation
from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolExecutionTarget, ToolFileAccess, ToolStatus
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.output_files import OUTPUT_PATH_ARGUMENT
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tool_system.toolkits import adapt_toolkit, toolkit_functions


def test_python_sandbox_registration() -> None:
    """Contacts and workspace guards treat the sandbox as a tool with no host file or code access."""
    tools = builtin_tool_registry()
    metadata = tools.entries["python_sandbox"]

    assert metadata.default_execution_target is ToolExecutionTarget.PRIMARY
    assert not metadata.requires_primary_runtime
    assert metadata.category is ToolCategory.DEVELOPMENT
    assert metadata.status is ToolStatus.AVAILABLE
    assert metadata.setup_type is SetupType.NONE
    assert metadata.file_access is ToolFileAccess.NONE
    assert not metadata.executes_code
    assert metadata.dependencies == ["pydantic-monty"]
    assert metadata.function_names == metadata.action_scoped_grants == ("python_sandbox",)
    assert grant_operation(Config(), metadata.name, {"code": "6 * 7"}, tools=tools, toolkit_name=metadata.name) is None
    assert _reach(metadata, "unrestricted") == "none"
    assert {field.name: (field.type, field.default, field.validation) for field in metadata.config_fields or ()} == {
        "max_memory_mb": ("number", 64, {"min": 8, "max": 512}),
        "timeout_seconds": ("number", 10, {"min": 0.5, "max": 60}),
        "max_output_bytes": ("number", 262_144, {"min": 1024, "max": 1_048_576}),
    }


@pytest.fixture
def monty() -> None:
    """Only tests that launch Monty need the optional extra."""
    pytest.importorskip("pydantic_monty")


def _error(result: str | ToolOutcome) -> str:
    assert isinstance(result, ToolOutcome)
    assert result.is_error
    assert isinstance(result.content, str)
    return result.content


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
async def test_registered_tool_keeps_large_results_inline_without_unrestricted_shell(tmp_path: Path) -> None:
    """A real registered call runs without shell and cannot use the surrounding workspace to save its output."""
    config = Config()
    tools = builtin_tool_registry()
    assert not config.defaults.allow_shell_without_worker
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    toolkit = get_tool_by_name(
        "python_sandbox",
        resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={}),
        tools=tools,
        runtime_config=config,
        worker_target=None,
        tool_output_workspace_root=workspace,
        tool_output_auto_save_threshold_bytes=1024,
    )
    (function,) = adapt_toolkit(toolkit, key="python_sandbox").functions
    assert function.name == "python_sandbox"
    assert not _is_workspace_writer(function, tools)
    assert not function.offer_background_after
    assert not function.allow_output_files
    assert OUTPUT_PATH_ARGUMENT not in function.parameters["properties"]
    assert function.strict is False
    assert await function.entrypoint(code="str(6 * 7) * 1024") == "42" * 1024
    with pytest.raises(ValidationError, match=OUTPUT_PATH_ARGUMENT):
        await function.entrypoint(code="1", mindroom_output_path="forbidden.txt")
    assert not list(workspace.iterdir())


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("import math\nfrom decimal import Decimal\nmath.sqrt(16) + float(Decimal('0.25'))", "4.25"),
        ("from decimal import Decimal\nDecimal('0.1') + Decimal('0.2')", "0.3"),
        ("import statistics\nimport json\nstatistics.mean(json.loads('[1, 2, 9]'))", "4"),
        ("import csv\nimport re\nre.sub('[0-9]+', '#', list(csv.reader(['abc,123']))[0][1])", "#"),
        (
            "from datetime import date\nfrom itertools import islice\nlist(islice([date(2024, 2, 29).isoformat()], 1))",
            "['2024-02-29']",
        ),
    ],
)
@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
async def test_stdlib(code: str, expected: str) -> None:
    """Math, parsing, dates, and iteration work without third-party dependencies."""
    assert await PythonSandboxTools().python_sandbox(code) == expected


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("print('hello')\nFalse", "hello\nResult: False"),
        ("print('hello')", "hello\n"),
        ("0", "0"),
        ("''", ""),
        ("x = 1", "(no output)"),
        ("frozenset([42])", "frozenset({42})"),
        ("frozenset()", "frozenset()"),
    ],
)
@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
async def test_output_layout(code: str, expected: str) -> None:
    """Stdout and the final expression remain distinct, even for a falsey result."""
    assert await PythonSandboxTools().python_sandbox(code) == expected


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("open('/etc/passwd')", "PermissionError"),
        ("import numpy", "ModuleNotFoundError"),
        ("import subprocess", "ModuleNotFoundError"),
        ("import socket", "ModuleNotFoundError"),
        ("x = [0] * 100_000_000", "MemoryError"),
        ("def recurse():\n    return recurse()\nrecurse()", "RecursionError"),
        ("x =", "SyntaxError"),
    ],
)
@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
async def test_sandbox_errors(code: str, error: str) -> None:
    """Unsupported actions and exhausted budgets are visible as sandbox errors."""
    assert error in _error(await PythonSandboxTools().python_sandbox(code))


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
async def test_environment_is_not_shared(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reading an environment variable is blocked or returns no host value."""
    monkeypatch.setenv("MINDROOM_SANDBOX_TEST_VALUE", "host-only test value")
    result = await PythonSandboxTools().python_sandbox("import os\nos.getenv('MINDROOM_SANDBOX_TEST_VALUE') is None")
    if isinstance(result, ToolOutcome):
        error = _error(result)
        assert "not supported" in error
        assert "host-only test value" not in error
    else:
        assert result == "True"


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
async def test_monty_binary_lookup_ignores_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A real call finds Monty beside Python, even if neither PATH nor MONTY_BIN can resolve it."""
    monkeypatch.setenv("MONTY_BIN", str(tmp_path / "not-monty"))
    monkeypatch.setenv("PATH", str(tmp_path / "not-on-path"))
    assert await PythonSandboxTools().python_sandbox("6 * 7") == "42"


@pytest.mark.skipif(sys.platform == "win32", reason="Unix virtualenv interpreter symlink layout")
def test_binary_lookup_prefers_active_installation_over_base(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A base Python symlink target cannot shadow the active interpreter or scripts' Monty."""
    active, scripts, base = (tmp_path / name for name in ("active", "scripts", "base"))
    executable_target = Path(sys.executable).resolve()
    for directory in (active, scripts, base):
        directory.mkdir()
        # Use a real executable's target even when the test tmpdir is mounted noexec.
        (directory / "monty").symlink_to(executable_target)
    (base / "python").touch()
    (active / "python").symlink_to(base / "python")
    monkeypatch.setattr(sys, "executable", str(active / "python"))
    monkeypatch.setattr(sandbox_module.sysconfig, "get_path", lambda _name: str(scripts))
    for directory in (active, scripts, base):
        assert sandbox_module._resolve_monty_binary() == directory / "monty"
        (directory / "monty").unlink()


@pytest.mark.parametrize("binary_missing", [False, True], ids=["spawn-failure", "not-installed"])
@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
async def test_worker_failure_does_not_expose_host_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    binary_missing: bool,
) -> None:
    """Distinguish missing executables from worker startup errors without disclosing host paths."""
    broken_binary = tmp_path / "secret-monty-path"

    def resolve_binary() -> Path:
        if binary_missing:
            raise FileNotFoundError(broken_binary)
        return broken_binary

    monkeypatch.setattr(sandbox_module, "_resolve_monty_binary", resolve_binary)
    result = _error(await PythonSandboxTools().python_sandbox("1"))
    assert ("reinstall" if binary_missing else "worker") in result
    assert broken_binary.name not in result


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
async def test_timeout_is_clamped_to_operator_limit() -> None:
    """A caller cannot extend the configured limit for a CPU-bound snippet."""
    sandbox = PythonSandboxTools(timeout_seconds=0.5)
    run = toolkit_functions(sandbox)["python_sandbox"]
    async with asyncio.timeout(8):
        result = await run("while True:\n    pass", timeout=60)
    assert "TimeoutError" in _error(result)


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
async def test_sleep_does_not_consume_wall_time() -> None:
    """Monty's sleep policy permits time.sleep without waiting for the requested duration."""
    async with asyncio.timeout(5):
        assert await PythonSandboxTools().python_sandbox("import time\ntime.sleep(30)\n42") == "42"


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
async def test_runtime_error_includes_partial_prints() -> None:
    """Prints emitted before a runtime error remain useful to the caller."""
    result = _error(await PythonSandboxTools().python_sandbox("print('before')\n1 / 0"))
    assert "before\n" in result
    assert "ZeroDivisionError" in result


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
async def test_excessive_prints_trip_collector_limit() -> None:
    """An over-cap print triggers a sandbox error instead of returning unbounded output."""
    result = _error(await PythonSandboxTools(max_output_bytes=1024).python_sandbox("print('x' * 2048)"))
    assert "MemoryError" in result
    assert len(result.encode("utf-8")) <= 1024


@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
async def test_huge_integer_has_bounded_placeholder() -> None:
    """An integer above the host's conversion limit is summarized rather than raising an error."""
    result = await PythonSandboxTools().python_sandbox("10 ** 10000")
    assert isinstance(result, str)
    assert "digits" in result
    assert len(result) < 100


@pytest.mark.parametrize("code", ["['é🙂' * 1000] * 100", "'é🙂' * 1000", "frozenset(['é🙂' * 1000])"])
@pytest.mark.asyncio
@pytest.mark.usefixtures("monty")
async def test_combined_output_is_capped_in_utf8_bytes(code: str) -> None:
    """The same cap covers printed text and the rendered result, including nested values and Unicode."""
    result = await PythonSandboxTools(max_output_bytes=1024).python_sandbox(f"print('prefix')\n{code}")
    assert isinstance(result, str)
    assert result.startswith("prefix\nResult: ")
    assert result.endswith("... (truncated)")
    assert 1019 <= len(result.encode("utf-8")) <= 1024


@pytest.mark.parametrize(
    ("code", "message"),
    [("", "empty"), (" \n\t", "empty"), ("1\x00", "NUL"), ("é" * 32_769, "65536")],
)
@pytest.mark.asyncio
async def test_invalid_source_needs_no_optional_dependency(code: str, message: str) -> None:
    """Invalid source fails before a subprocess or optional import is needed."""
    assert message in _error(await PythonSandboxTools().python_sandbox(code))


@pytest.mark.parametrize("invalid_timeout", [True, 0, -1, math.nan, math.inf])
@pytest.mark.asyncio
async def test_invalid_timeout_needs_no_optional_dependency(invalid_timeout: float) -> None:
    """Timeout overrides must be positive finite numbers and not booleans."""
    assert "timeout" in _error(await PythonSandboxTools().python_sandbox("1", timeout=invalid_timeout)).lower()


@pytest.mark.asyncio
async def test_registered_function_rejects_boolean_timeout() -> None:
    """The framework's argument validation does not coerce a boolean timeout to a number."""
    function = toolkit_functions(PythonSandboxTools())["python_sandbox"]
    with pytest.raises(ValidationError, match="timeout"):
        await function(code="1", timeout=True)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("max_memory_mb", 7),
        ("max_memory_mb", 513),
        ("max_memory_mb", math.nan),
        ("timeout_seconds", 0.49),
        ("timeout_seconds", 61),
        ("timeout_seconds", math.inf),
        ("max_output_bytes", 1023),
        ("max_output_bytes", 1_048_577),
        ("max_output_bytes", math.nan),
    ],
)
def test_invalid_operator_config(name: str, value: float) -> None:
    """The constructor rejects invalid limits before Monty is loaded."""
    with pytest.raises(ValueError, match=name):
        PythonSandboxTools(**{name: value})  # type: ignore[arg-type]
