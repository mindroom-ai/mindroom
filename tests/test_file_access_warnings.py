"""Tests for the warning about unconfined primary-process tools next to worker-isolated code tools."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from structlog.testing import capture_logs

from mindroom.config.main import Config
from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.orchestration import config_warnings
from mindroom.orchestration.config_warnings import warn_about_config_risks
from mindroom.tool_system.declarations import ToolFileAccess
from mindroom.tool_system.registry import ToolRegistry, builtin_tool_registry

if TYPE_CHECKING:
    from pathlib import Path

_WARNING = (
    "Agent isolates code tools in a worker, but primary-process tools that are not confined "
    "by file_access can read runtime secrets"
)


def _runtime_paths(tmp_path: Path, process_env: dict[str, str] | None = None) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env=process_env,
    )


def _warnings(config: Config, runtime_paths: RuntimePaths) -> list[dict[str, object]]:
    with capture_logs() as logs:
        warn_about_config_risks(config, runtime_paths)
    return [log for log in logs if log["event"] == _WARNING]


def _config(tools: list[str], agent: dict[str, object]) -> Config:
    return Config.model_validate({"agents": {"coder": {"display_name": "Coder", "tools": tools, **agent}}})


@pytest.mark.parametrize(
    ("tools", "agent", "unconfined"),
    [
        (["shell", "gmail"], {"file_access": "unrestricted", "worker_tools": ["shell"]}, ["gmail"]),
        (["shell", "duckdb"], {"worker_tools": ["shell"]}, ["duckdb"]),
    ],
)
def test_warns_when_worker_code_tools_sit_next_to_unconfined_primary_tools(
    tmp_path: Path,
    tools: list[str],
    agent: dict[str, object],
    unconfined: list[str],
) -> None:
    """Unrestricted path tools or unconfined primary tools next to a worker-isolated shell defeat the worker."""
    warnings = _warnings(_config(tools, agent), _runtime_paths(tmp_path))

    assert len(warnings) == 1
    assert warnings[0]["agent"] == "coder"
    assert warnings[0]["worker_code_tools"] == ["shell"]
    assert warnings[0]["unconfined_primary_tools"] == unconfined


@pytest.mark.parametrize(
    ("tools", "agent"),
    [
        (["shell", "gmail"], {"worker_tools": ["shell"]}),
        (["shell", "gmail"], {"file_access": "workspace", "worker_tools": ["shell"]}),
        (["shell", "duckdb"], {"file_access": "unrestricted", "worker_tools": []}),
        (["gmail", "duckdb"], {"file_access": "unrestricted", "worker_tools": ["gmail"]}),
    ],
)
def test_no_warning_when_primary_tools_cannot_bypass_a_worker(
    tmp_path: Path,
    tools: list[str],
    agent: dict[str, object],
) -> None:
    """Confined primary tools, full-trust agents, and agents without worker code tools are consistent setups."""
    assert _warnings(_config(tools, agent), _runtime_paths(tmp_path)) == []


@pytest.mark.parametrize("scratch", [False, True], ids=["ordinary", "scratch"])
def test_worker_isolation_warning_only_counts_available_worker_tools(tmp_path: Path, *, scratch: bool) -> None:
    """An excluded worker-only shell neither isolates code nor moves into the primary."""
    config = _config(["shell", "duckdb"], {"worker_tools": ["shell"]})
    env = {"MINDROOM_WORKER_BACKEND": "kubernetes"}
    if scratch:
        env["MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE"] = "https://workers.example.org/{worker}"
    warnings = _warnings(config, _runtime_paths(tmp_path, env))

    assert [warning["worker_code_tools"] for warning in warnings] == ([] if scratch else [["shell"]])


@pytest.mark.parametrize(
    ("execution_mode", "unconfined"),
    [(None, []), ("sandbox_all", []), ("off", ["script"])],
)
def test_script_counts_as_unconfined_only_when_scripts_run_in_the_primary(
    tmp_path: Path,
    execution_mode: str | None,
    unconfined: list[str],
) -> None:
    """Background scripts defeat a worker-isolated shell only when local execution runs them in the primary."""
    process_env = {"MINDROOM_WORKER_BACKEND": "docker"}
    if execution_mode is not None:
        process_env["MINDROOM_SANDBOX_EXECUTION_MODE"] = execution_mode
    config = _config(["shell", "script"], {"worker_tools": ["shell"]})

    warnings = _warnings(config, _runtime_paths(tmp_path, process_env))

    assert [warning["unconfined_primary_tools"] for warning in warnings] == ([unconfined] if unconfined else [])


def test_unrestricted_plugin_tool_that_executes_code_still_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only `script` gets the script-backend rule; other primary tools that execute code keep the file_access check."""
    builtins = builtin_tool_registry().entries
    runner = replace(builtins["gmail"], name="plugin_runner", file_access=ToolFileAccess.AGENT, executes_code=True)
    tools = ToolRegistry(entries={**builtins, "plugin_runner": runner})
    monkeypatch.setattr(config_warnings, "config_plugins", lambda *_args: SimpleNamespace(tools=tools))
    config = _config(["shell", "plugin_runner"], {"file_access": "unrestricted", "worker_tools": ["shell"]})

    warnings = _warnings(config, _runtime_paths(tmp_path))

    assert [warning["unconfined_primary_tools"] for warning in warnings] == [["plugin_runner"]]
