"""Tests for standalone external-plugin compatibility checks."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mindroom.cli.main import app
from mindroom.cli.plugin_check import check_plugin
from mindroom.tool_system import plugin_imports
from mindroom.tool_system import plugins as plugins_module
from mindroom.tool_system.registry import builtin_tool_registry

REPO_ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _write_plugin(
    root: Path,
    *,
    manifest: dict[str, object],
    modules: dict[str, str] | None = None,
) -> Path:
    root.mkdir(parents=True)
    (root / "mindroom.plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    for relative_path, content in (modules or {}).items():
        module_path = root / relative_path
        module_path.parent.mkdir(parents=True, exist_ok=True)
        module_path.write_text(content, encoding="utf-8")
    return root


def _valid_plugin(root: Path) -> Path:
    return _write_plugin(
        root,
        manifest={
            "name": "compat-demo",
            "tools_module": "tools.py",
            "hooks_module": "hooks.py",
            "oauth_module": "oauth.py",
            "skills": ["skills"],
        },
        modules={
            "tools.py": (
                "from mindroom.plugin_api import Toolkit\n"
                "from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess\n"
                "from mindroom.tool_system.registration import register_tool_with_metadata\n"
                "class DemoTool(Toolkit):\n"
                "    def __init__(self):\n"
                "        super().__init__(name='demo', tools=[])\n"
                "@register_tool_with_metadata(\n"
                "    name='compat_demo_tool',\n"
                "    file_access=ToolFileAccess.NONE,\n"
                "    display_name='Compatibility demo',\n"
                "    description='Compatibility test tool',\n"
                "    category=ToolCategory.DEVELOPMENT,\n"
                "    auth_provider='compat_demo_oauth',\n"
                ")\n"
                "def compat_demo_tools():\n"
                "    return DemoTool\n"
            ),
            "hooks.py": (
                "from mindroom.hooks import hook\n"
                "@hook(event='message:received', name='compat-demo-hook')\n"
                "async def compat_demo_hook(ctx):\n"
                "    del ctx\n"
            ),
            "oauth.py": (
                "from mindroom.oauth.providers import OAuthProvider\n"
                "def register_oauth_providers(settings, runtime_paths):\n"
                "    assert settings == {}\n"
                "    assert runtime_paths.process_env == {}\n"
                "    return [OAuthProvider(\n"
                "        id='compat_demo_oauth',\n"
                "        display_name='Compatibility demo',\n"
                "        authorization_url='https://example.com/authorize',\n"
                "        token_url='https://example.com/token',\n"
                "        scopes=('read',),\n"
                "        credential_service='compat_demo_oauth',\n"
                "        tool_config_service='compat_demo_tool',\n"
                "        client_config_services=('compat_demo_oauth_client',),\n"
                "    )]\n"
            ),
            "skills/demo/SKILL.md": "# Demo\n",
        },
    )


def test_check_plugin_discovers_live_test_plugin_hooks() -> None:
    """The repository's live-test plugin loads and exposes both tool interception hooks."""
    result = check_plugin(REPO_ROOT / "test_plugin")

    assert result.hook_names == ("decline_secret_read_file", "record_tool_outcome")


def test_check_plugin_validates_all_registration_surfaces_and_restores_state(tmp_path: Path) -> None:
    """One check should exercise tools, hooks, OAuth, and skills without leaking state."""
    plugin_root = _valid_plugin(tmp_path / "plugin")
    original_tool_metadata = dict(builtin_tool_registry().entries)
    published = plugins_module._PUBLISHED
    original_module_import_cache = plugin_imports.MODULE_IMPORT_CACHE.copy()
    original_synthetic_modules = {name for name in sys.modules if name.startswith("mindroom_plugin_")}

    result = check_plugin(plugin_root)

    assert result.name == "compat-demo"
    assert result.tool_names == ("compat_demo_tool",)
    assert result.hook_names == ("compat-demo-hook",)
    assert result.skill_directories == ("skills",)
    assert original_tool_metadata == dict(builtin_tool_registry().entries)
    assert plugins_module._PUBLISHED is published
    assert original_module_import_cache == plugin_imports.MODULE_IMPORT_CACHE
    assert {name for name in sys.modules if name.startswith("mindroom_plugin_")} == original_synthetic_modules


def test_check_plugin_rejects_invalid_oauth_registration_and_restores_state(tmp_path: Path) -> None:
    """Strict checks should include OAuth callbacks and remain transactional on failure."""
    plugin_root = _write_plugin(
        tmp_path / "plugin",
        manifest={"name": "broken-oauth", "oauth_module": "oauth.py"},
        modules={"oauth.py": "def register_oauth_providers(settings, runtime_paths):\n    return ['invalid']\n"},
    )
    original_tool_metadata = dict(builtin_tool_registry().entries)
    published = plugins_module._PUBLISHED
    original_synthetic_modules = {name for name in sys.modules if name.startswith("mindroom_plugin_")}

    with pytest.raises(ValueError, match="non-OAuthProvider"):
        check_plugin(plugin_root)

    assert original_tool_metadata == dict(builtin_tool_registry().entries)
    assert plugins_module._PUBLISHED is published
    assert {name for name in sys.modules if name.startswith("mindroom_plugin_")} == original_synthetic_modules


def test_check_plugin_rejects_oauth_module_without_registration_callback(tmp_path: Path) -> None:
    """An OAuth manifest entry should require the documented registration callback."""
    plugin_root = _write_plugin(
        tmp_path / "plugin",
        manifest={"name": "missing-oauth-callback", "oauth_module": "oauth.py"},
        modules={"oauth.py": "PROVIDER_NAME = 'missing'\n"},
    )

    with pytest.raises(ValueError, match="must define callable register_oauth_providers"):
        check_plugin(plugin_root)


def test_check_plugin_rejects_oauth_tool_provider_mismatch(tmp_path: Path) -> None:
    """A provider must own the tool service that names it as auth provider."""
    plugin_root = _valid_plugin(tmp_path / "plugin")
    oauth_path = plugin_root / "oauth.py"
    oauth_path.write_text(
        oauth_path.read_text(encoding="utf-8").replace("id='compat_demo_oauth'", "id='different_provider'"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="overlap existing tool service"):
        check_plugin(plugin_root)


def test_check_plugin_rejects_broken_module_import(tmp_path: Path) -> None:
    """Import failures should fail instead of degrading to skipped plugins."""
    plugin_root = _write_plugin(
        tmp_path / "plugin",
        manifest={"name": "broken-import", "hooks_module": "hooks.py"},
        modules={"hooks.py": "from package_that_does_not_exist import missing\n"},
    )

    with pytest.raises(ValueError, match="package_that_does_not_exist"):
        check_plugin(plugin_root)


@pytest.mark.parametrize(
    ("source", "error"),
    [
        (None, "Plugin model module execution failed.*No such file"),
        ("raise RuntimeError('broken module')\n", "broken module"),
        ("def create_model_stage(settings): pass\n", "must define synchronous create_model_stage"),
        ("def create_model_stage(settings, state_root): return settings['required']\n", None),
    ],
    ids=["missing", "broken", "invalid-factory", "valid-factory"],
)
def test_check_plugin_validates_model_stage_factory_without_calling_it(
    tmp_path: Path,
    source: str | None,
    error: str | None,
) -> None:
    """Check the declared model module even when no stage is selected or configured."""
    root = _write_plugin(
        tmp_path / "plugin",
        manifest={"name": "example-stage", "model_module": "stage.py"},
        modules={"stage.py": source} if source is not None else None,
    )
    if error is not None:
        with pytest.raises(ValueError, match=error):
            check_plugin(root)
    else:
        assert check_plugin(root).name == "example-stage"


def test_check_plugin_accepts_skill_only_plugin_and_keeps_builtin_tools(tmp_path: Path) -> None:
    """Plugins need no tool or hook minimum, and checks must retain built-in tools."""
    plugin_root = _write_plugin(
        tmp_path / "plugin",
        manifest={"name": "skill-only", "skills": ["skills"]},
        modules={"skills/demo/SKILL.md": "# Demo\n"},
    )

    result = check_plugin(plugin_root)

    assert result.tool_names == ()
    assert result.hook_names == ()
    assert result.skill_directories == ("skills",)
    assert "calculator" in builtin_tool_registry()


def _tool_plugin(root: Path, factory: str) -> Path:
    """Write a plugin whose tools module registers ``factory`` as the tool ``wrapper``."""
    return _write_plugin(
        root,
        manifest={"name": "wrapper", "tools_module": "tools.py"},
        modules={
            "tools.py": (
                "from mindroom.plugin_api import ToolCategory, ToolFileAccess, register_tool_with_metadata\n"
                "@register_tool_with_metadata(\n"
                "    name='wrapper',\n"
                "    file_access=ToolFileAccess.UNCONFINED,\n"
                "    display_name='Wrapper',\n"
                "    description='Wrapper test tool',\n"
                "    category=ToolCategory.DEVELOPMENT,\n"
                ")\n"
                f"{factory}"
            ),
        },
    )


def test_check_plugin_checks_a_toolkit_its_factory_imports_from_the_plugin_lazily(tmp_path: Path) -> None:
    """A factory's lazy relative import finds the plugin's own module during the check, as after publication."""
    plugin_root = _tool_plugin(
        tmp_path / "plugin",
        "def wrapper_tools():\n    from .impl import Tools\n    return Tools\n",
    )
    (plugin_root / "impl.py").write_text(
        "from mindroom.plugin_api import Toolkit, tool\n"
        "class Tools(Toolkit):\n"
        "    name = 'wrapper'\n"
        "    @tool\n"
        "    def run(self, agent: object) -> str:\n"
        "        del agent\n"
        "        return ''\n",
        encoding="utf-8",
    )
    original_tool_metadata = dict(builtin_tool_registry().entries)
    published = plugins_module._PUBLISHED

    with pytest.raises(ValueError, match=r"^Tool 'wrapper' cannot offer its function 'run': .* takes agent"):
        check_plugin(plugin_root)

    assert original_tool_metadata == dict(builtin_tool_registry().entries)
    assert plugins_module._PUBLISHED is published


def test_check_plugin_runs_an_oauth_callback_that_imports_from_the_plugin_lazily(tmp_path: Path) -> None:
    """An OAuth registration callback's lazy relative import finds the plugin's own module during the check."""
    plugin_root = _valid_plugin(tmp_path / "plugin")
    oauth_path = plugin_root / "oauth.py"
    (plugin_root / "providers.py").write_text(oauth_path.read_text(encoding="utf-8"), encoding="utf-8")
    oauth_path.write_text(
        "def register_oauth_providers(settings, runtime_paths):\n"
        "    from .providers import register_oauth_providers as providers\n"
        "    return providers(settings, runtime_paths)\n",
        encoding="utf-8",
    )
    published = plugins_module._PUBLISHED

    assert check_plugin(plugin_root).name == "compat-demo"
    assert plugins_module._PUBLISHED is published
    assert not {name for name in sys.modules if name.startswith("mindroom_plugin_compat")}


def test_check_plugin_accepts_a_tool_whose_factory_imports_a_package_installed_later(tmp_path: Path) -> None:
    """A factory may import a dependency the user installs after the plugin, so the check cannot inspect its class."""
    plugin_root = _tool_plugin(
        tmp_path / "plugin",
        "def wrapper_tools():\n    import package_that_does_not_exist\n    return package_that_does_not_exist.Tools\n",
    )

    assert check_plugin(plugin_root).tool_names == ("wrapper",)


def _owned_toolkit_plugin(root: Path, imports: str, parameters: str = "day: date") -> Path:
    """Write a plugin whose owned toolkit's ``schedule`` takes ``parameters``, with ``imports`` at its module's top.

    ``schedule`` takes ``self`` only by position, which only its bound method, as an agent build derives it, accepts.
    """
    return _write_plugin(
        root,
        manifest={"name": "calendar", "tools_module": "tools.py"},
        modules={
            "tools.py": (
                "from __future__ import annotations\n"
                "from typing import TYPE_CHECKING\n"
                "from mindroom.plugin_api import (\n"
                "    ToolCategory, ToolFileAccess, Toolkit, register_tool_with_metadata, tool,\n"
                ")\n"
                f"{imports}\n"
                "class CalendarTools(Toolkit):\n"
                "    name = 'calendar'\n"
                "    def __init__(self, api_key: str) -> None:\n"
                "        raise AssertionError('The check must not construct the toolkit')\n"
                "    @tool\n"
                f"    def schedule(self, /, {parameters}) -> str:\n"
                "        '''Schedule a meeting on a day.'''\n"
                "        return 'scheduled'\n"
                "    @tool\n"
                "    @staticmethod\n"
                "    def timezone() -> str:\n"
                "        '''Return the calendar's timezone.'''\n"
                "        return 'UTC'\n"
                "@register_tool_with_metadata(\n"
                "    name='calendar',\n"
                "    file_access=ToolFileAccess.NONE,\n"
                "    display_name='Calendar',\n"
                "    description='Calendar test tool',\n"
                "    category=ToolCategory.DEVELOPMENT,\n"
                ")\n"
                "def calendar_tools():\n"
                "    return CalendarTools\n"
            ),
        },
    )


def test_check_plugin_derives_owned_tool_functions_without_constructing_the_toolkit(tmp_path: Path) -> None:
    """The check derives each ``@tool`` function as an agent build does, from the class, without its constructor."""
    plugin_root = _owned_toolkit_plugin(tmp_path / "plugin", "from datetime import date")

    assert check_plugin(plugin_root).tool_names == ("calendar",)


def test_check_plugin_rejects_a_tool_function_annotated_with_a_type_imported_only_for_type_checking(
    tmp_path: Path,
) -> None:
    """An annotation that does not resolve drops the toolkit from every agent, so the check names it and fails."""
    plugin_root = _owned_toolkit_plugin(tmp_path / "plugin", "if TYPE_CHECKING:\n    from datetime import date")

    with pytest.raises(ValueError, match=r"^Tool 'calendar' cannot offer its function 'schedule': name 'date' is not"):
        check_plugin(plugin_root)


@pytest.mark.parametrize("parameter", ["agent", "team", "run_context"])
def test_check_plugin_rejects_a_tool_function_taking_reserved_framework_parameters(
    tmp_path: Path,
    parameter: str,
) -> None:
    """A parameter reserving a retired framework object drops the toolkit, so the check names it and fails."""
    plugin_root = _owned_toolkit_plugin(
        tmp_path / "plugin",
        "from datetime import date",
        f"day: date, {parameter}",
    )

    with pytest.raises(
        ValueError,
        match=rf"^Tool 'calendar' cannot offer its function 'schedule': .* takes {parameter}, which MindRoom does not inject",
    ):
        check_plugin(plugin_root)


def test_plugin_fleet_registry_is_sorted_and_unique() -> None:
    """The checked-in fleet registry should remain deterministic and collision-free."""
    registry_path = Path(__file__).resolve().parents[1] / ".github" / "plugin-fleet.json"
    repositories = json.loads(registry_path.read_text(encoding="utf-8"))

    assert repositories == sorted(repositories)
    assert len(repositories) == len(set(repositories))
    assert all(repository.count("/") == 1 for repository in repositories)


def test_plugins_check_cli_reports_compatibility(tmp_path: Path) -> None:
    """CLI should expose a stable compatibility-check entrypoint for CI."""
    plugin_root = _valid_plugin(tmp_path / "plugin")

    result = runner.invoke(app, ["plugins", "check", str(plugin_root)])

    assert result.exit_code == 0
    assert "Plugin is compatible: compat-demo" in result.stdout
    assert "compat_demo_tool" in result.stdout
    assert "compat-demo-hook" in result.stdout
    assert "Skills:      skills" in result.stdout
    assert "Automations: none" in result.stdout


def test_plugins_check_cli_prints_markup_in_names_literally(tmp_path: Path) -> None:
    """Markup and emoji codes in tool, hook, and skill names should print as is in the summary."""
    plugin_root = _write_plugin(
        tmp_path / "plugin",
        manifest={
            "name": "compat-demo",
            "tools_module": "tools.py",
            "hooks_module": "hooks.py",
            "skills": ["skills:100: [/x]"],
        },
        modules={
            "tools.py": (
                "from mindroom.plugin_api import ToolCategory, ToolFileAccess, Toolkit, register_tool_with_metadata\n"
                "@register_tool_with_metadata(\n"
                "    name='demo:100: [/x]',\n"
                "    file_access=ToolFileAccess.NONE,\n"
                "    display_name='Demo',\n"
                "    description='Demo tool',\n"
                "    category=ToolCategory.DEVELOPMENT,\n"
                ")\n"
                "def demo_tools():\n"
                "    return Toolkit\n"
            ),
            "hooks.py": (
                "from mindroom.plugin_api import hook\n"
                "@hook(event='message:received', name='audit:100: [/x]')\n"
                "async def audit_hook(ctx):\n"
                "    del ctx\n"
            ),
        },
    )
    (plugin_root / "skills:100: [/x]").mkdir(parents=True)

    result = runner.invoke(app, ["plugins", "check", str(plugin_root)])

    assert result.exit_code == 0
    assert "Tools:       demo:100: [/x]" in result.stdout
    assert "Hooks:       audit:100: [/x]" in result.stdout
    assert "Skills:      skills:100: [/x]" in result.stdout


def test_plugins_check_cli_reports_failure_without_traceback(tmp_path: Path) -> None:
    """CI output keeps the plugin error on one line, even with a path longer than the terminal, and has no traceback."""
    plugin_root = _write_plugin(
        tmp_path / ("long-directory-name-" * 5) / "plugin",
        manifest={"name": "broken-import", "hooks_module": "hooks.py"},
        modules={"hooks.py": "raise RuntimeError('plugin exploded: list[str]')\n"},
    )

    result = runner.invoke(app, ["plugins", "check", str(plugin_root)], env={"COLUMNS": "80"})

    assert result.exit_code == 1
    assert (
        f"Plugin check failed: Plugin hooks module execution failed for {plugin_root / 'hooks.py'}: "
        "plugin exploded: list[str]\n"
    ) in result.stdout
    assert "Traceback (most recent call last)" not in result.output
    assert result.exception is not None


def test_plugins_check_cli_rejects_nonexistent_directory(tmp_path: Path) -> None:
    """A missing plugin path fails the check, naming the path, without a traceback."""
    missing_plugin = tmp_path / "missing-plugin"

    result = runner.invoke(app, ["plugins", "check", str(missing_plugin)])

    assert result.exit_code == 1
    assert f"Configured plugin path does not exist: {missing_plugin.resolve()}" in result.stdout
    assert "Traceback (most recent call last)" not in result.output


def test_plugins_check_cli_prints_compatibility_as_json(tmp_path: Path) -> None:
    """`--json` prints what the text output lists as one JSON document for CI to parse."""
    plugin_root = _valid_plugin(tmp_path / "plugin")

    result = runner.invoke(app, ["plugins", "check", "--json", str(plugin_root)])

    assert result.exit_code == 0
    assert json.loads(result.stdout) == {
        "status": "compatible",
        "name": "compat-demo",
        "tools": ["compat_demo_tool"],
        "hooks": ["compat-demo-hook"],
        "automations": [],
        "skills": ["skills"],
        "internal_imports": [
            {"path": "hooks.py", "line": 1, "name": "mindroom.hooks.hook"},
            {"path": "oauth.py", "line": 1, "name": "mindroom.oauth.providers.OAuthProvider"},
            {"path": "tools.py", "line": 2, "name": "mindroom.tool_system.declarations.ToolCategory"},
            {"path": "tools.py", "line": 2, "name": "mindroom.tool_system.declarations.ToolFileAccess"},
            {"path": "tools.py", "line": 3, "name": "mindroom.tool_system.registration.register_tool_with_metadata"},
        ],
    }


def test_plugins_check_strict_accepts_a_public_oauth_verifier(tmp_path: Path) -> None:
    """Plugins can register a typed access verifier using just the documented API."""
    plugin_root = _write_plugin(
        tmp_path / "plugin",
        manifest={"name": "destination-demo", "oauth_module": "oauth.py", "mindroom_plugin_api": "1.61"},
        modules={
            "oauth.py": (
                "from mindroom.plugin_api import OAuthAccessVerificationContext, OAuthAccessVerificationResult, OAuthProvider\n"
                "\n"
                "async def verify(context: OAuthAccessVerificationContext) -> OAuthAccessVerificationResult:\n"
                "    return OAuthAccessVerificationResult('ok' if context.access_token else 'reauth_required')\n"
                "\n"
                "def register_oauth_providers(settings, runtime_paths):\n"
                "    return [OAuthProvider(\n"
                "        id='destination_demo', display_name='Destination demo',\n"
                "        authorization_url='https://example.com/authorize', token_url='https://example.com/token',\n"
                "        scopes=('read',), credential_service='destination_demo_oauth', access_verifier=verify,\n"
                "        client_config_services=('destination_demo_oauth_client',),\n"
                "    )]\n"
            ),
        },
    )

    result = runner.invoke(app, ["plugins", "check", "--strict", "--json", str(plugin_root)])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["internal_imports"] == []


def test_plugins_check_cli_prints_failure_as_json(tmp_path: Path) -> None:
    """A failed `--json` check prints the error verbatim as JSON and exits 1, as the text mode does."""
    plugin_root = _write_plugin(
        tmp_path / "plugin",
        manifest={"name": "broken-import", "hooks_module": "hooks.py"},
        modules={"hooks.py": "raise RuntimeError('plugin exploded: list[str]')\n"},
    )

    result = runner.invoke(app, ["plugins", "check", "--json", str(plugin_root)])

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert set(payload) == {"status", "detail", "internal_imports"}
    assert payload["status"] == "failed"
    assert payload["detail"].endswith("plugin exploded: list[str]")


def test_plugins_check_cli_json_stdout_holds_only_the_document(tmp_path: Path) -> None:
    """Logs and what a plugin prints go to stderr, so a process piping stdout to a JSON parser reads only the result."""
    plugin_root = _write_plugin(
        tmp_path / "plugin",
        manifest={"name": "chatty", "hooks_module": "hooks.py"},
        modules={"hooks.py": "print('chatty plugin imported')\n"},
    )

    completed = subprocess.run(
        [sys.executable, "-c", "from mindroom.cli.main import app; app()", "plugins", "check", "--json", plugin_root],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "status": "compatible",
        "name": "chatty",
        "tools": [],
        "hooks": [],
        "automations": [],
        "skills": [],
        "internal_imports": [],
    }
    assert "chatty plugin imported" in completed.stderr


def test_check_plugin_lists_automations(tmp_path: Path) -> None:
    """A plugin's automations are listed by name, like its hooks."""
    plugin_root = _write_plugin(
        tmp_path / "plugin",
        manifest={"name": "digest", "hooks_module": "hooks.py"},
        modules={
            "hooks.py": (
                "from mindroom.plugin_api import automation\n"
                "@automation('weekly_digest')\n"
                "def check(ctx):\n"
                "    return None\n"
            ),
        },
    )

    assert check_plugin(plugin_root).automation_names == ("weekly_digest",)


def test_check_plugin_rejects_an_automation_named_like_a_built_in(tmp_path: Path) -> None:
    """Built-in names are reserved, so a plugin cannot shadow `dreaming`."""
    plugin_root = _write_plugin(
        tmp_path / "plugin",
        manifest={"name": "shadow", "hooks_module": "hooks.py"},
        modules={
            "hooks.py": (
                "from mindroom.plugin_api import automation\n"
                "@automation('dreaming')\n"
                "def check(ctx):\n"
                "    return None\n"
            ),
        },
    )

    with pytest.raises(ValueError, match="dreaming"):
        check_plugin(plugin_root)


def test_check_plugin_emits_migration_error_for_lazy_agno_import_in_factory(tmp_path: Path) -> None:
    """A factory lazily importing removed Agno fails with a clear migration error instead of being skipped."""
    plugin_root = _tool_plugin(
        tmp_path / "plugin",
        "def wrapper_tools():\n    from agno.tools import Toolkit\n    return Toolkit\n",
    )

    with pytest.raises(
        ValueError,
        match=r"Tool 'wrapper' imports removed dependency 'agno(?:\.tools)?'; .*mindroom\.plugin_api\.Toolkit",
    ):
        check_plugin(plugin_root)


def test_check_plugin_emits_migration_error_for_top_level_agno_import(tmp_path: Path) -> None:
    """A plugin module importing removed Agno at import time fails with a clear migration error."""
    plugin_root = _write_plugin(
        tmp_path / "plugin",
        manifest={"name": "legacy-agno", "tools_module": "tools.py"},
        modules={"tools.py": "from agno.tools import Toolkit\n"},
    )

    with pytest.raises(
        ValueError,
        match=r"Plugin imports removed dependency 'agno(?:\.tools)?'; .*mindroom\.plugin_api\.Toolkit",
    ):
        check_plugin(plugin_root)

    cli_result = runner.invoke(app, ["plugins", "check", str(plugin_root)])
    assert cli_result.exit_code == 1
    assert "mindroom.plugin_api.Toolkit" in cli_result.stdout
    assert "Traceback (most recent call last)" not in cli_result.output


@pytest.mark.parametrize(
    ("factory", "expected_got"),
    [
        ("class LegacyTools:\n    pass\ndef wrapper_tools():\n    return LegacyTools\n", "LegacyTools"),
        ("def wrapper_tools():\n    return object()\n", "object"),
    ],
)
def test_check_plugin_rejects_factory_returning_non_toolkit_class_or_object(
    tmp_path: Path,
    factory: str,
    expected_got: str,
) -> None:
    """A factory returning a non-Toolkit class or object fails with a migration error pointing to plugin_api.Toolkit."""
    plugin_root = _tool_plugin(tmp_path / "plugin", factory)

    with pytest.raises(
        TypeError,
        match=rf"Tool 'wrapper' factory returned {expected_got!r}, which does not subclass mindroom\.plugin_api\.Toolkit",
    ):
        check_plugin(plugin_root)
