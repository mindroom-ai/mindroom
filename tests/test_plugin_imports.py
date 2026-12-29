"""Tests for low-level plugin import transaction helpers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from importlib import util
from types import ModuleType
from typing import TYPE_CHECKING

import pytest

from mindroom.tool_system import plugin_imports
from mindroom.tool_system.registry import PLUGIN_MODULE_PREFIX

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("module", "reason"),
    [(123, "memory_module must be a string"), ("absent.py", "memory module not found")],
)
def test_memory_module_uses_manifest_path_validation(tmp_path: Path, module: object, reason: str) -> None:
    """Reject malformed memory declarations before any imports."""
    manifest = {"name": "notes", "memory_module": module}
    (tmp_path / "mindroom.plugin.json").write_text(json.dumps(manifest))
    with pytest.raises(plugin_imports.PluginValidationError, match=reason):
        plugin_imports.load_plugin_base(tmp_path)


_PLUGIN_PROCESS_SCRIPT = textwrap.dedent(
    """
    import asyncio
    import json
    import sys
    from dataclasses import replace
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import resolve_runtime_paths
    from mindroom.tool_jobs.authorization import authority_snapshot, locally_allowed, toolkit_authority
    from mindroom.tool_jobs.execution_authority import JobTool
    from mindroom.tool_jobs.provenance import function_provenance
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.event_journal.opening import _event_journal_sqlite_path
    from mindroom.tool_jobs.runtime import BackgroundOutcome, ToolJobRuntime
    from mindroom.tool_system.toolkits import toolkit_function
    from mindroom.tool_system.metadata import get_tool_by_name
    from mindroom.tool_system.plugins import config_plugins, prepare_plugins, publish_plugins
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


    async def main():
        action, plugin_root_value, storage_root_value = sys.argv[1:]
        plugin_root = Path(plugin_root_value)
        storage_root = Path(storage_root_value)
        config_path = plugin_root.parent / "config.yaml"
        config = Config(
            agents={
                "lead": {
                    "display_name": "Lead",
                    "tools": [{"name": "stable_plugin", "defer": True}],
                },
            },
            plugins=[str(plugin_root)],
        )
        paths = resolve_runtime_paths(
            config_path=config_path,
            storage_path=storage_root,
            process_env={
                "MATRIX_HOMESERVER": "http://localhost:8008",
                "MINDROOM_NAMESPACE": "",
            },
        )
        generation = prepare_plugins(config, paths)
        assert not generation.skipped, generation.skipped
        publish_plugins(generation)
        tools = config_plugins(config, paths).tools
        toolkit = get_tool_by_name(
            "stable_plugin",
            paths,
            tools=tools,
            runtime_config=config,
            worker_target=None,
        )
        tool = JobTool(
            function=replace(toolkit_function(toolkit, "stable_echo"), toolkit="stable_plugin"),
            toolkit=toolkit,
            authority=toolkit_authority(authority_snapshot(config, "lead"), toolkit),
        )
        construction = toolkit.tool_construction
        identity = {
            "factory": tools.origin("stable_plugin"),
            "construction": list(construction.factory_origin),
        }
        owner = ToolExecutionIdentity(
            "matrix",
            "lead",
            "@human:localhost",
            "!room:localhost",
            "$thread:localhost",
            "$thread:localhost",
            "session",
        )
        adapter = {
            "origin": function_provenance(tool),
            "authority": dict(tool.authority),
        }

        def grant(job):
            allowed = locally_allowed(
                config,
                job.owner,
                tools=tools,
                tool_name=job.tool_name,
                toolkit_name=job.toolkit_name,
                origin=job.adapter["origin"],
                depth=job.depth,
                authority=job.adapter["authority"],
            )
            return "allowed" if allowed else "denied"

        async def no_cleanup(job):
            return None

        statuses = {}
        journal = EventJournalStore.open_sqlite(_event_journal_sqlite_path(storage_root))
        store = journal.tool_jobs(action)
        await store.take_ownership()
        if action == "create":
            runtime = ToolJobRuntime(
                store,
                grant=lambda job: "allowed",
                authorize_execution=lambda *args: None,
                cancel=no_cleanup,
            )
            await runtime.recover()

            async def completed():
                return BackgroundOutcome("completed", "saved")

            async def running():
                await asyncio.Event().wait()

            _, claim = await runtime.start(
                "completed-job",
                tool_name="stable_echo",
                depth=0,
                toolkit_name="stable_plugin",
                adapter=adapter,
                owner=owner,
                operation=completed,
            )
            waited = await runtime.wait("completed-job", owner=owner, depth=0, claim=claim)
            await runtime.release_wait("completed-job", waited.claim)
            await runtime.start(
                "interrupted-job",
                tool_name="stable_echo",
                depth=0,
                toolkit_name="stable_plugin",
                adapter=adapter,
                owner=owner,
                operation=running,
            )
            await asyncio.sleep(0)
            await runtime.shutdown()
        elif action == "recover":
            runtime = ToolJobRuntime(
                store,
                grant=grant,
                authorize_execution=lambda *args: None,
                cancel=no_cleanup,
            )
            await runtime.recover()
            statuses = {
                job.job_id: job.status
                for job in await runtime.list_jobs(owner=owner, depth=0)
            }
            await runtime.shutdown()
        await journal.close()

        print("PLUGIN_RESULT=" + json.dumps({"identity": identity, "statuses": statuses}, sort_keys=True))


    asyncio.run(main())
    """,
)


def _write_registered_plugin(plugin_root: Path) -> None:
    plugin_root.mkdir(parents=True)
    (plugin_root.parent / "config.yaml").write_text("agents: {}\n", encoding="utf-8")
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "stable-plugin", "tools_module": "tools.py", "skills": []}),
        encoding="utf-8",
    )
    (plugin_root / "tools.py").write_text(
        "from mindroom.plugin_api import Toolkit\n"
        "from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess\n"
        "from mindroom.tool_system.registration import register_tool_with_metadata\n"
        "\n"
        "class StableTools(Toolkit):\n"
        "    def __init__(self):\n"
        "        super().__init__(name='stable_plugin', tools=[self.stable_echo])\n"
        "\n"
        "    def stable_echo(self, value: str = 'saved') -> str:\n"
        "        return value\n"
        "\n"
        "@register_tool_with_metadata(\n"
        "    name='stable_plugin',\n"
        "    display_name='Stable Plugin',\n"
        "    description='Plugin identity regression fixture',\n"
        "    category=ToolCategory.DEVELOPMENT,\n"
        "    file_access=ToolFileAccess.NONE,\n"
        ")\n"
        "def stable_plugin_tools():\n"
        "    return StableTools\n",
        encoding="utf-8",
    )


def _run_plugin_process(action: str, plugin_root: Path, storage_root: Path, *, hash_seed: int) -> dict[str, object]:
    completed = subprocess.run(
        [sys.executable, "-c", _PLUGIN_PROCESS_SCRIPT, action, str(plugin_root), str(storage_root)],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONHASHSEED": str(hash_seed)},
        timeout=30,
    )
    payload = next(
        line.removeprefix("PLUGIN_RESULT=")
        for line in completed.stdout.splitlines()
        if line.startswith("PLUGIN_RESULT=")
    )
    return json.loads(payload)


def test_plugin_job_identity_survives_hash_seed_restart_and_distinguishes_roots(tmp_path: Path) -> None:
    """Real plugin job authority must survive process hash randomization without merging roots."""
    first_root = tmp_path / "first" / "plugin"
    second_root = tmp_path / "second" / "plugin"
    storage_root = tmp_path / "storage"
    _write_registered_plugin(first_root)
    _write_registered_plugin(second_root)

    created = _run_plugin_process("create", first_root, storage_root, hash_seed=1001)
    recovered = _run_plugin_process("recover", first_root, storage_root, hash_seed=1002)
    other_root = _run_plugin_process("identity", second_root, storage_root, hash_seed=1002)

    assert created["identity"] == recovered["identity"]
    assert recovered["statuses"] == {
        "completed-job": "completed",
        "interrupted-job": "interrupted",
    }
    assert created["identity"] != other_root["identity"]
    identity = created["identity"]
    assert identity["factory"] == identity["construction"]
    assert identity["factory"][1] == "stable_plugin_tools"


def test_prepare_module_installs_package_chain(tmp_path: Path) -> None:
    """Prepared plugin module execution should install packages and expose the module."""
    plugin_root = tmp_path / "plugins" / "demo"
    package_dir = plugin_root / "nested"
    package_dir.mkdir(parents=True)
    module_path = package_dir / "tools.py"
    module_path.write_text("VALUE = 42\n", encoding="utf-8")

    module_name = plugin_imports.module_name("demo", plugin_root, module_path)
    package_names = [
        package_name
        for package_name, _ in plugin_imports._package_chain_names(
            "demo",
            plugin_root,
            module_path,
            PLUGIN_MODULE_PREFIX,
        )
    ]

    try:
        module, _ = plugin_imports.prepare_module(
            "demo",
            plugin_root,
            module_path,
            module_name,
            PLUGIN_MODULE_PREFIX,
        )
        assert module.__spec__ is not None
        assert module.__spec__.loader is not None
        module.__spec__.loader.exec_module(module)

        assert module.VALUE == 42
        assert sys.modules[module_name] is module
        for package_name in package_names:
            assert package_name in sys.modules
    finally:
        sys.modules.pop(module_name, None)
        for package_name in package_names:
            sys.modules.pop(package_name, None)


def test_prepare_module_restores_package_chain_on_spec_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec failures should restore pre-existing packages and remove synthetic ones."""
    plugin_root = tmp_path / "plugins" / "demo"
    package_dir = plugin_root / "nested"
    package_dir.mkdir(parents=True)
    module_path = package_dir / "tools.py"
    module_path.write_text("VALUE = 42\n", encoding="utf-8")

    package_names = [
        package_name
        for package_name, _ in plugin_imports._package_chain_names(
            "demo",
            plugin_root,
            module_path,
            PLUGIN_MODULE_PREFIX,
        )
    ]
    existing_package = ModuleType(package_names[0])
    sys.modules[package_names[0]] = existing_package
    monkeypatch.setattr(util, "spec_from_file_location", lambda *_args, **_kwargs: None)

    try:
        module_execution = plugin_imports.prepare_module(
            "demo",
            plugin_root,
            module_path,
            plugin_imports.module_name("demo", plugin_root, module_path),
            PLUGIN_MODULE_PREFIX,
        )

        assert module_execution is None
        assert sys.modules[package_names[0]] is existing_package
        for package_name in package_names[1:]:
            assert package_name not in sys.modules
    finally:
        for package_name in package_names:
            sys.modules.pop(package_name, None)
