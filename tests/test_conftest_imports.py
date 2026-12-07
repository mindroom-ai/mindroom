"""Pin the root test fixtures' import and isolation guarantees."""

import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from urllib.parse import urlsplit

from tests import conftest

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_python(source: str, *args: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", dedent(source), *args],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_conftest_has_no_runtime_imports() -> None:
    """Even transitive imports must not load the runtime, support helpers, or HTTP SDKs."""
    _run_python("""
        import sys
        import tests.conftest

        banned = (
            "mindroom", "tests.support", "tests.runtime_fixture_helpers", "tests.test_helpers",
            "openai", "aiohttp", "aioresponses",
        )
        loaded = sorted(
            name for name in sys.modules
            if any(name == root or name.startswith(root + ".") for root in banned)
        )
        assert not loaded, loaded
    """)


def test_network_guard_uses_the_default_ollama_port() -> None:
    """The network guard stays independent of the runtime without drifting from its default."""
    from mindroom.model_defaults import OLLAMA_HOST_DEFAULT  # noqa: PLC0415

    assert urlsplit(OLLAMA_HOST_DEFAULT).port == conftest._OLLAMA_DEFAULT_PORT


_CHILD_PYTEST = """
    import sys
    import pytest

    result = pytest.main([
        "-n", "0", "-o", "addopts=", "-p", "no:tach", "--noconftest", "-p", "tests.conftest", sys.argv[1],
    ])
    assert result == pytest.ExitCode.OK, result
"""


def test_lazy_consumers_do_not_keep_fake_bindings(tmp_path: Path) -> None:
    """Consumers that bind the stubs on import see the real checks in the following test."""
    test_file = tmp_path / "test_lazy_bindings.py"
    test_file.write_text(
        dedent("""
            import sys

            import pytest

            from mindroom import authorization
            from mindroom.tools import shell

            real_sender = authorization.is_sender_allowed_for_responder
            real_reply = authorization._responder_reply_authorization
            real_shell = shell.shell_refuses_commands

            def test_import_consumers(monkeypatch):
                assert "mindroom.approval.inbound" not in sys.modules
                assert "mindroom.agent_cli.shell_access" not in sys.modules
                from mindroom.approval import inbound
                from mindroom.agent_cli import shell_access

                assert inbound.is_sender_allowed_for_responder is authorization.is_sender_allowed_for_responder
                assert inbound.is_sender_allowed_for_responder is not real_sender
                assert shell_access.shell_refuses_commands is shell.shell_refuses_commands
                assert shell_access.shell_refuses_commands is not real_shell
                monkeypatch.setattr(authorization, "_responder_reply_authorization", lambda: None)

            @pytest.mark.usefixtures("enforce_turn_authorization", "real_shell_refusal")
            def test_real_checks_are_back():
                from mindroom.approval import inbound
                from mindroom.agent_cli import shell_access

                assert authorization.is_sender_allowed_for_responder is real_sender
                assert authorization._responder_reply_authorization is real_reply
                assert inbound.is_sender_allowed_for_responder is real_sender
                assert shell.shell_refuses_commands is real_shell
                assert shell_access.shell_refuses_commands is real_shell
        """),
        encoding="utf-8",
    )
    _run_python(_CHILD_PYTEST, str(test_file))


def test_teardown_resets_state_from_lazy_imports(tmp_path: Path) -> None:
    """A test that first imports a state owner still gets its teardown, without a second setup masking leaks."""
    test_file = tmp_path / "test_lazy_state.py"
    test_file.write_text(
        dedent("""
            import sys

            def test_import_state_owners():
                assert not any(name == "mindroom" or name.startswith("mindroom.") for name in sys.modules)
                from mindroom import turn_store
                from mindroom.approval import manager
                from mindroom.tool_system import plugin_imports, plugins, registry

                manager._MANAGER = object()
                turn_store._CLAIM_REGISTRIES["test"] = object()
                plugins._PUBLISHED = object()
                plugins._PROCESS_STATE["test"] = {"state": object()}
                plugin_imports.MODULE_IMPORT_CACHE["test"] = object()
                plugin_name = registry.PLUGIN_MODULE_PREFIX + "test"
                sys.modules[plugin_name] = type(sys)(plugin_name)
        """),
        encoding="utf-8",
    )
    _run_python(
        dedent(_CHILD_PYTEST)
        + dedent("""
            from mindroom import turn_store
            from mindroom.approval import manager
            from mindroom.tool_system import plugin_imports, plugins, registry

            assert manager._MANAGER is None
            assert not turn_store._CLAIM_REGISTRIES
            assert isinstance(plugins._PUBLISHED, plugins.PluginGeneration)
            assert not plugins._PUBLISHED.plugins
            assert not plugins._PROCESS_STATE
            assert not plugin_imports.MODULE_IMPORT_CACHE
            assert registry.PLUGIN_MODULE_PREFIX + "test" not in sys.modules
        """),
        str(test_file),
    )
