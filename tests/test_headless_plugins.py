"""Headless plugin publication and execution through turns, Bash, and workflows."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest

from mindroom import headless, logging_config, plugin_worker_services
from mindroom.constants import resolve_runtime_paths
from mindroom.headless import HeadlessConfigError, run_turn, run_workflow, validate_config
from mindroom.orchestration.entity_fleet import _FleetShutdown
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.tool_system import plugin_imports, plugins
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.workflow_runs.models import WorkflowRunState
from tests.conftest import install_model_providers
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.minimal_agent_fixtures import ScriptedProvider, offered_tools
from tests.test_headless import _last_tool_result
from tests.test_headless_mcp_minimal import _cli, _config, _forbidden

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.mcp.manager import MCPServerManager
    from mindroom.tool_system.registry import ToolRegistry

pytestmark = pytest.mark.asyncio

_SOURCE = '''\
from pathlib import Path
from mindroom.plugin_api import (
    ResolvedWorkerTarget, ToolCategory, ToolFileAccess, Toolkit, WorkerService,
    WorkerServiceError, current_plugin_context, ensure_worker_service, hook, register_tool_with_metadata,
)

async def TOOL(marker: str = '', service: bool = False) -> str:
    """Read the plugin's configured greeting."""
    ctx = current_plugin_context('TOOL')
    if marker:
        Path(marker).touch()
    if service:
        target = ResolvedWorkerTarget(None, 'coder', None, None, None, None)
        try:
            await ensure_worker_service(ctx, WorkerService('sample', 'sample.py'), target)
        except WorkerServiceError as exc:
            return str(exc)
    return ctx.settings['greeting']

class Sample(Toolkit):
    def __init__(self):
        super().__init__(name='TOOL', tools=[TOOL])

@register_tool_with_metadata(name='TOOL', display_name='Sample', description='Sample tool',
                             category=ToolCategory.DEVELOPMENT, file_access=ToolFileAccess.NONE)
def sample_tools():
    return Sample

@hook('tool:before_call')
async def veto(ctx):
    if ctx.tool_name == 'TOOL':
        if ctx.arguments.get('marker'):
            ctx.decline('marker writes are blocked')
        else:
            (ctx.state_root / 'before.txt').touch()

@hook('tool:environment')
async def add_environment(ctx):
    if ctx.function_name == 'run_shell_command':
        ctx.set_env('SAMPLE_GREETING', 'from hook')

@hook('tool:result_transform')
async def decorate(ctx):
    if ctx.tool_name in ('greet', 'chime'):
        return 'TOOL:' + ctx.result

@hook('tool:after_call')
async def record(ctx):
    if ctx.tool_name == 'TOOL' and not ctx.blocked:
        (ctx.state_root / 'after.txt').write_text(str(ctx.result))
'''


@pytest.fixture(autouse=True)
def _restore_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    # tests/conftest.py's autouse fixture restores the published generation and module state.
    monkeypatch.setattr(logging_config, "_library_logging", False)


def _plugin(root: Path, **manifest: str) -> Path:
    skill = root / "skills" / "sample-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: sample-skill\ndescription: A sample plugin skill.\n---\n")
    (root / "mindroom.plugin.json").write_text(
        json.dumps({"name": root.name, "tools_module": "tools.py", "skills": ["skills"], **manifest}),
    )
    source = root / "tools.py"
    source.write_text(_SOURCE.replace("TOOL", root.name))
    return source


def _config_for(source: Path, *tools: str, **agent: object) -> dict[str, Any]:
    config = _config(source.parent.name, *tools, skills=["sample-skill"], **agent)
    config["plugins"] = [{"path": str(source.parent), "settings": {"greeting": "hello"}}]
    return config


def _bash_call() -> list[tuple[str, dict[str, object]]]:
    return [("bash", {"command": _cli("greet.greet")})]


@pytest.mark.parametrize("mode", ["standard", "minimal", "delegated"])
async def test_turn_tools_skills_and_hooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Standard, minimal, and delegated turns can use a plugin's tools, hooks, and skills."""
    source = _plugin(tmp_path / "greet")
    config = _config_for(source, "shell", delegate_to=["coder"] if mode == "delegated" else [])
    if mode == "minimal":
        provider = ScriptedProvider([_bash_call()])
    elif mode == "delegated":
        provider = ScriptedProvider([[("run_subagent", {"agent_name": "coder", "task": "Greet"})], [("greet", {})]])
    else:
        provider = ScriptedProvider(
            [[("greet", {}), ("run_shell_command", {"args": 'printf "%s" "$SAMPLE_GREETING"'})]],
        )
    provider.install(monkeypatch)
    storage = tmp_path / "state"
    result = await run_turn(config, agent="coder", prompt="go", storage=storage, minimal=mode == "minimal")
    assert result.completed
    request, reply = provider.requests[1:3] if mode == "delegated" else provider.requests[:2]
    assert any("sample-skill" in str(message.content) for message in request.messages)
    assert "greet:hello" in str([message.content for message in reply.messages if message.role == "tool"])
    assert next(storage.rglob("before.txt")).is_file()
    assert next(storage.rglob("after.txt")).read_text() == "greet:hello"
    if mode == "standard":
        assert "from hook" in _last_tool_result(reply)


@pytest.mark.skipif(not background_script_supervision_supported(), reason="Requires process supervision.")
async def test_workflow_tool_veto_and_agent_nodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Workflow hooks can veto script tools before effects and also run in both kinds of agent node."""
    monkeypatch.setenv("MINDROOM_SANDBOX_EXECUTION_MODE", "local")
    provider = ScriptedProvider([[("greet", {})], "standard done", _bash_call(), "minimal done"])
    provider.install(monkeypatch)
    marker = tmp_path / "blocked"
    result = await run_workflow(
        _config_for(_plugin(tmp_path / "greet"), "workflow", "shell"),
        agent="coder",
        storage=tmp_path / "state",
        args={"marker": str(marker)},
        source="""\
from mindroom.workflow import ToolError, agent, tool

def main(args):
    try:
        blocked = tool('greet', 'greet', marker=args['marker'])
    except ToolError as exc:
        blocked = str(exc)
    return [blocked, tool('greet', 'greet'), agent('Greet'), agent('Greet in Bash', minimal=True)]
""",
    )
    assert not marker.exists()
    assert result.state == WorkflowRunState.COMPLETED, result.error
    assert isinstance(result.result, list)
    assert "marker writes are blocked" in str(result.result[0])
    assert result.result[1:] == ["greet:hello", "standard done", "minimal done"]
    assert all("greet:hello" in _last_tool_result(provider.requests[i]) for i in (1, 3))
    for request in provider.requests[::2]:
        assert any("sample-skill" in str(message.content) for message in request.messages)


async def test_candidate_and_loaded_tool_placement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check candidate placement without publishing, then check actual placement before setup."""
    source = _plugin(tmp_path / "greet")
    published, modules = plugins._PUBLISHED, plugins._canonical_plugin_modules()
    validate_config(_config_for(source), agent="coder", storage=tmp_path)
    with pytest.raises(HeadlessConfigError, match="runs greet in a worker"):
        validate_config(_config_for(source, worker_tools=["greet"]), agent="coder", storage=tmp_path)
    assert plugins._PUBLISHED is published
    assert plugins._canonical_plugin_modules() == modules
    source.write_text(
        source.read_text().replace(
            "file_access=ToolFileAccess.NONE",
            "file_access=ToolFileAccess.NONE, requires_primary_runtime=__name__.startswith('mindroom_candidate_')",
        ),
    )
    config = _config_for(source, worker_tools=["greet"])
    validate_config(config, agent="coder", storage=tmp_path)
    monkeypatch.setattr("mindroom.headless.persist_offline_entity_accounts", _forbidden)
    with pytest.raises(HeadlessConfigError, match="runs greet in a worker"):
        await run_turn(config, agent="coder", prompt="go", storage=tmp_path)


async def test_overlapping_turns_keep_their_own_tools_and_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn can still call its own plugin after an overlapping turn with another plugin finishes."""
    ready, finished = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        ready.set()
        await finished.wait()

    greet = ScriptedModel([[Await(hold), *calls(tool_call("greet", "first"))], answer("first")])
    chime = ScriptedProvider([[("chime", {})]])
    install_model_providers(monkeypatch, {"default": greet, "other": chime})
    async with asyncio.timeout(15), asyncio.TaskGroup() as group:
        slow = group.create_task(
            run_turn(_config_for(_plugin(tmp_path / "greet")), agent="coder", prompt="go", storage=tmp_path / "a"),
        )
        await ready.wait()
        fast = await run_turn(
            _config_for(_plugin(tmp_path / "chime"), model="other"),
            agent="coder",
            prompt="go",
            storage=tmp_path / "b",
        )
        finished.set()
    assert fast.completed
    assert slow.result().completed
    assert "chime" not in offered_tools(greet.requests[0])
    assert "greet" not in offered_tools(chime.requests[0])
    assert [_last_tool_result(model.requests[1]) for model in (greet, chime)] == ["greet:hello", "chime:hello"]
    assert {tmp_path / "greet", tmp_path / "chime"} <= plugins._PUBLISHED.plugins.keys()


async def test_primary_owned_generation_is_borrowed_not_replaced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A headless caller may use an unchanged subset of a primary's plugins, but not alter it."""
    source, other = _plugin(tmp_path / "greet"), _plugin(tmp_path / "chime")
    data = _config_for(source)
    subset = validate_config(data, agent="coder", storage=tmp_path)
    full = validate_config({**data, "plugins": [*data["plugins"], str(other.parent)]}, agent="coder", storage=tmp_path)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    generation = plugins.prepare_plugins(full, paths)
    plugins.publish_plugins(generation)
    hooks = plugins.config_plugins(subset, paths).hooks
    provider = ScriptedProvider([[("greet", {})]])
    provider.install(monkeypatch)
    assert (await run_turn(data, agent="coder", prompt="go", storage=tmp_path)).completed
    assert _last_tool_result(provider.requests[1]) == "greet:hello"
    assert plugins.load_headless_plugins(subset, paths).hooks is hooks
    source.write_text(source.read_text() + "\n# A different source.\n")
    with pytest.raises(HeadlessConfigError, match="separate process"):
        await run_turn(data, agent="coder", prompt="go", storage=tmp_path)
    assert plugins._PUBLISHED is generation
    assert plugins.config_plugins(subset, paths).hooks is hooks


@pytest.mark.parametrize("failure", ["tools", "hooks", "package-init", "parent-init"])
async def test_headless_borrows_primary_plugins_with_an_optional_import_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
    failure: str,
) -> None:
    """An unchanged optional skip can be borrowed, but a required or repaired plugin cannot."""
    source = _plugin(tmp_path / "greet")
    python_package = failure.endswith("-init")
    vendor = "headless_test_vendor"
    root = tmp_path / vendor / "chime" if python_package else tmp_path / "chime"
    tools = _plugin(root, **({"hooks_module": "hooks.py"} if failure == "hooks" else {}))
    if python_package:
        monkeypatch.syspath_prepend(str(tmp_path))
        request.addfinalizer(lambda: sys.modules.pop(vendor, None))
        (root / "__init__.py").touch()
        (root.parent / "__init__.py").touch()
    if failure == "hooks":
        (root / "hooks.py").touch()
    broken = {
        "tools": tools,
        "hooks": root / "hooks.py",
        "package-init": root / "__init__.py",
        "parent-init": root.parent / "__init__.py",
    }[failure]
    original = broken.read_text()
    attempts = tmp_path / "attempts"
    broken.write_text(
        f"from pathlib import Path\nwith Path({str(attempts)!r}).open('a') as log: log.write('load\\n')\n"
        "import missing_sample_dependency\n",
    )
    data = _config_for(source, "chime")
    data["plugins"].append({"path": f"python:{vendor}.chime" if python_package else str(root)})
    config = validate_config(data, agent="coder", storage=tmp_path)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    generation = plugins.prepare_plugins(config, paths)
    plugins.publish_plugins(generation)
    assert [skip.root for skip in generation.skipped] == [root]
    attempts.unlink()
    caplog.clear()
    assert plugins.load_headless_plugins(config, paths).generation is generation

    required = config.model_copy(
        update={
            "plugins": [config.plugins[0], config.plugins[1].model_copy(update={"required": True})],
        },
    )
    required_message = r"Required plugin .* failed to load: .*missing_sample_dependency"
    with pytest.raises(PluginValidationError, match=required_message):
        plugins.load_headless_plugins(required, paths)
    assert not attempts.exists()  # Borrowing must not execute already-skipped modules again.
    assert not caplog.records

    provider = ScriptedProvider([[("greet", {})]])
    provider.install(monkeypatch)
    assert (await run_turn(data, agent="coder", prompt="go", storage=tmp_path)).completed
    assert _last_tool_result(provider.requests[1]) == "greet:hello"
    assert "chime" not in offered_tools(provider.requests[0])
    if python_package:
        with pytest.raises(PluginValidationError, match=required_message):
            await run_turn({**data, "plugins": required.plugins}, agent="coder", prompt="go", storage=tmp_path)
        assert not attempts.exists()

    broken.write_text(original)
    with pytest.raises(HeadlessConfigError, match="separate process"):
        await run_turn(data, agent="coder", prompt="go", storage=tmp_path)
    assert plugins._PUBLISHED is generation


@pytest.fixture
def primary_skipped_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Publish a primary generation whose Python package plugin failed before its tools could run."""
    source = _plugin(tmp_path / "greet")
    skipped = _plugin(tmp_path / "headless_skipped_package")
    skipped.with_name("__init__.py").write_text("import missing_sample_dependency\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    data = _config_for(source, skipped.parent.name)
    data["plugins"].append({"path": f"python:{skipped.parent.name}"})
    config = validate_config(data, agent="coder", storage=tmp_path)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    generation = plugins.prepare_plugins(config, paths)
    assert [skip.root for skip in generation.skipped] == [skipped.parent]
    plugins.publish_plugins(generation)
    return data


async def test_validate_config_refuses_a_required_primary_skipped_package(
    tmp_path: Path,
    primary_skipped_package: dict[str, Any],
) -> None:
    """Dry-run validation must report the primary's original import failure."""
    primary_skipped_package["plugins"][1]["required"] = True
    with pytest.raises(PluginValidationError, match=r"Required plugin .* failed to load: .*missing_sample_dependency"):
        validate_config(primary_skipped_package, agent="coder", storage=tmp_path)


async def test_headless_ignores_worker_placement_for_a_primary_skipped_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    primary_skipped_package: dict[str, Any],
) -> None:
    """The skipped package's tools are unavailable and cannot require a worker."""
    primary_skipped_package["agents"]["coder"]["worker_tools"] = ["headless_skipped_package"]
    generation = plugins._PUBLISHED
    provider = ScriptedProvider([[("greet", {})]])
    provider.install(monkeypatch)
    result = await run_turn(primary_skipped_package, agent="coder", prompt="go", storage=tmp_path)
    assert result.completed
    assert _last_tool_result(provider.requests[1]) == "greet:hello"
    assert "headless_skipped_package" not in offered_tools(provider.requests[0])
    assert plugins._PUBLISHED is generation


@pytest.mark.parametrize("invalid_manifest", [False, True], ids=["edited", "repaired"])
async def test_headless_refuses_manifest_changes_for_a_skipped_primary_plugin(
    tmp_path: Path,
    invalid_manifest: bool,
) -> None:
    """Do not borrow a skipped plugin after editing its manifest, even if its tools still fail."""
    broken = _plugin(tmp_path / "chime")
    broken.write_text("import missing_sample_dependency\n")
    manifest = broken.with_name("mindroom.plugin.json")
    original = manifest.read_text()
    if invalid_manifest:
        manifest.write_text("{")
    data = _config_for(broken)
    config = validate_config(data, agent="coder", storage=tmp_path)
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    generation = plugins.prepare_plugins(config, paths)
    plugins.publish_plugins(generation)
    assert len(generation.skipped) == 1

    manifest.write_text(original + "\n")
    with pytest.raises(HeadlessConfigError, match="separate process"):
        await run_turn(data, agent="coder", prompt="go", storage=tmp_path)
    assert plugins._PUBLISHED is generation


@pytest.mark.parametrize("mode", ["turn", "workflow"])
async def test_turn_uses_admitted_plugins_after_a_concurrent_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """A reload before agent construction cannot replace the first run's tools, hooks, or plugin context."""
    if mode == "workflow" and not background_script_supervision_supported():
        pytest.skip("Requires process supervision.")
    monkeypatch.setenv("MINDROOM_SANDBOX_EXECUTION_MODE", "local")
    provider = ScriptedProvider([[("chime", {})], "reloaded", [("greet", {})], "admitted"])
    provider.install(monkeypatch)
    source = _plugin(tmp_path / "greet")
    config = _config_for(source, "workflow")
    admitted_storage = tmp_path / "admitted"
    admitted, resume = asyncio.Event(), asyncio.Event()
    mcp_scope = headless._headless_mcp_scope

    @asynccontextmanager
    async def pause_after_preflight(
        validated: Config,
        paths: RuntimePaths,
        agent: str,
        tools: ToolRegistry,
    ) -> AsyncIterator[MCPServerManager | None]:
        if paths.storage_root == admitted_storage:
            admitted.set()
            await resume.wait()
        async with mcp_scope(validated, paths, agent, tools) as mcp:
            yield mcp

    async def first_run() -> None:
        if mode == "workflow":
            result = await run_workflow(
                config,
                agent="coder",
                storage=admitted_storage,
                source="from mindroom.workflow import agent\ndef main(args): return agent('Greet')",
            )
            assert result.result == "admitted", result.error
        else:
            turn = await run_turn(config, agent="coder", prompt="go", storage=admitted_storage)
            assert turn.text == "admitted"

    monkeypatch.setattr(headless, "_headless_mcp_scope", pause_after_preflight)
    async with asyncio.timeout(15), asyncio.TaskGroup() as group:
        group.create_task(first_run())
        await admitted.wait()
        source.write_text(_SOURCE.replace("TOOL", "chime"))
        manifest = source.with_name("mindroom.plugin.json")
        manifest.write_text(manifest.read_text().replace('"greet"', '"chime"'))
        reloaded = {**_config("chime"), "plugins": config["plugins"]}
        fresh = await run_turn(reloaded, agent="coder", prompt="go", storage=tmp_path / "reloaded")
        assert fresh.text == "reloaded"
        resume.set()

    assert _last_tool_result(provider.requests[1]) == "chime:hello"
    assert _last_tool_result(provider.requests[3]) == "greet:hello"


@pytest.mark.parametrize("owns_resources", [False, True], ids=["drained", "deferred"])
async def test_orchestrator_shutdown_releases_plugin_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    owns_resources: bool,
) -> None:
    """Keep plugins live for draining bots and jobs; release them only once both shut down."""
    data = _config_for(_plugin(tmp_path / "greet"))
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)
    config = validate_config(data, agent="coder", storage=tmp_path)
    daemon = _MultiAgentOrchestrator(paths, config=config)
    generation = plugins.prepare_plugins(config, paths)
    daemon._commit_plugins(generation, config, daemon.plugin_watch.capture(config))
    assert plugins._PUBLISHED is generation

    during_stop = []
    stop = daemon._tool_job_runtime.stop

    async def stop_jobs() -> None:
        during_stop.append(plugins._PUBLISHED)
        await stop()

    monkeypatch.setattr(daemon._tool_job_runtime, "stop", stop_jobs)
    if owns_resources:
        monkeypatch.setattr(daemon.fleet, "stop_all", AsyncMock(return_value=_FleetShutdown([], owns_resources=True)))

    await daemon.stop()
    if owns_resources:
        assert during_stop == []
        assert plugins._PUBLISHED is generation
        return

    assert during_stop == [generation]
    assert not plugins._PUBLISHED.primary_owned
    assert not generation.modules.keys() & plugins._canonical_plugin_modules().keys()

    provider = ScriptedProvider([[("chime", {})]])
    provider.install(monkeypatch)
    result = await run_turn(_config_for(_plugin(tmp_path / "chime")), agent="coder", prompt="go", storage=tmp_path)
    assert result.completed
    assert _last_tool_result(provider.requests[1]) == "chime:hello"


async def test_broken_optional_stays_unavailable_until_repaired(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Required failures abort; optional failures hide a previously loaded tool until it reloads."""
    source = _plugin(tmp_path / "greet")
    original, data = source.read_text(), _config_for(source)
    provider = ScriptedProvider()
    provider.install(monkeypatch)

    async def turn() -> None:
        assert (await run_turn(data, agent="coder", prompt="go", storage=tmp_path)).completed

    await turn()
    source.write_text("raise RuntimeError('broken plugin')\n")
    data["plugins"][0]["required"] = True
    before = plugins._PUBLISHED
    with pytest.raises(PluginValidationError, match=r"Required plugin .* failed to load: .*broken plugin"):
        validate_config(data, agent="coder", storage=tmp_path)
    with pytest.raises(PluginValidationError, match=r"Required plugin .* failed to load: .*broken plugin"):
        await turn()
    assert plugins._PUBLISHED is before
    data["plugins"][0]["required"] = False
    validate_config(data, agent="coder", storage=tmp_path)
    await turn()
    source.write_text(original)
    await turn()
    assert ["greet" in offered_tools(request) for request in provider.requests] == [True, False, True]


async def test_required_live_load_rolls_back_modules_cache_and_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a required plugin fails only in the live load, even other plugins' changes roll back."""
    source, broken = _plugin(tmp_path / "greet"), _plugin(tmp_path / "chime")
    data = _config_for(source)
    ScriptedProvider().install(monkeypatch)
    await run_turn(data, agent="coder", prompt="go", storage=tmp_path)
    before, modules = plugins._PUBLISHED, plugins._canonical_plugin_modules()
    cache = dict(plugin_imports._MODULE_IMPORT_CACHE)
    source.write_text(
        source.read_text() + "\nimport asyncio\ntask = asyncio.create_task(asyncio.Event().wait(), name=__name__)\n",
    )
    broken.write_text(
        broken.read_text() + "\nif __name__.startswith('mindroom_plugin_'): raise RuntimeError('live failure')\n",
    )
    data["plugins"].append({"path": str(broken.parent), "required": True})
    with pytest.raises(PluginValidationError, match=r"Required plugin .* failed to load: .*live failure"):
        await run_turn(data, agent="coder", prompt="go", storage=tmp_path)
    assert plugins._PUBLISHED is before
    assert plugins._canonical_plugin_modules() == modules
    assert cache == plugin_imports._MODULE_IMPORT_CACHE
    tasks = [task for task in asyncio.all_tasks() if task.get_name() in modules]
    assert len(tasks) == 1
    assert tasks[0].cancelling()
    with pytest.raises(asyncio.CancelledError):
        await tasks[0]


async def test_daemon_modules_and_worker_services_do_not_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A plugin can run its tools without importing daemon modules or starting a worker service."""
    source = _plugin(tmp_path / "greet", routes_module="routes.py", lifecycle_module="lifecycle.py")
    marker = tmp_path / "imported"
    for kind in ("routes", "lifecycle"):
        source.with_name(f"{kind}.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    monkeypatch.setenv("MINDROOM_WORKER_BACKEND", "docker")
    monkeypatch.setattr(plugin_worker_services, "lease_worker_manager", _forbidden)
    provider = ScriptedProvider([[("greet", {"service": True})]])
    provider.install(monkeypatch)
    result = await run_turn(_config_for(source, worker_tools=[]), agent="coder", prompt="go", storage=tmp_path)
    assert result.completed
    assert not marker.exists()
    assert "Worker services are unavailable in headless runs." in _last_tool_result(provider.requests[1])
