"""Pin the root test fixtures' import and isolation guarantees."""

import ast
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from textwrap import dedent
from urllib.parse import urlsplit

import pytest
from _pytest.fixtures import FixtureFunctionDefinition

from scripts.testing import pytest_plan
from tests import conftest

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_python(source: str, *args: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", dedent(source), *args],
        cwd=_REPO_ROOT,
        env={k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"},
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_fixture_plugin_registration_matches_directory() -> None:
    """Every fixture plugin is registered once, with no stale registrations."""
    expected = sorted(
        f"tests.pytest_fixtures.{path.stem}"
        for path in (_REPO_ROOT / "tests/pytest_fixtures").glob("*.py")
        if path.name != "__init__.py"
    )
    assert sorted(conftest.pytest_plugins) == expected


def test_conftest_has_no_runtime_imports() -> None:
    """Even transitive imports must not load the runtime, support helpers, or HTTP SDKs."""
    _run_python("""
        import sys
        from importlib import import_module

        import structlog

        meta_path = sys.meta_path[:]
        log_config = structlog.get_config()
        configured = structlog.is_configured()
        from tests import conftest

        for plugin in conftest.pytest_plugins:
            import_module(plugin)

        assert sys.meta_path == meta_path
        assert structlog.get_config() == log_config
        assert structlog.is_configured() == configured

        banned = (
            "mindroom", "openai", "aiohttp", "aioresponses",
        )
        allowed_tests = {"tests.conftest", "tests.pytest_fixtures", *conftest.pytest_plugins}
        loaded = sorted(
            name for name in sys.modules
            if any(name == root or name.startswith(root + ".") for root in banned)
            or (name.startswith("tests.") and name not in allowed_tests)
        )
        assert not loaded, loaded
    """)


@pytest.mark.parametrize("module_name", ["tests.pytest_fixtures", *conftest.pytest_plugins])
def test_fixture_plugins_only_run_for_function_consumers(module_name: str) -> None:
    """Each plugin fixture must execute for its consumers, without collection or lifecycle hooks."""
    members = vars(import_module(module_name))
    if module_name in conftest.pytest_plugins:
        assert any(isinstance(value, FixtureFunctionDefinition) for value in members.values()), module_name
    for name, value in members.items():
        assert not (name.startswith("pytest_") and callable(value)), (module_name, name)
        if isinstance(value, FixtureFunctionDefinition):
            marker = value._fixture_function_marker
            assert (marker.autouse, marker.scope) == (False, "function"), (module_name, name)


def test_conftest_has_only_audited_static_dependencies() -> None:
    """Only the Postgres lifecycle and plugin registration can create global repository edges."""
    path = "tests/conftest.py"
    tree, _ = pytest_plan._parse_python((_REPO_ROOT / path).read_bytes(), path)
    tree = pytest_plan._without_passive_refs(tree)
    # Allow only the literal registration tuple, then check the rest of the module independently.
    registration = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "pytest_plugins"
    )
    assert ast.literal_eval(registration.value) == conftest.pytest_plugins
    tree.body.remove(registration)
    facts = pytest_plan._static_facts(tree, pytest_plan._compile_python(tree, path), "tests")
    roots = {"mindroom", "tests"}
    imports = {name for name, *_ in facts["imports"] if name.partition(".")[0] in roots}
    assert imports == {"tests.support.postgres"}
    assert not {name for name in facts["dotted_strings"] if name.partition(".")[0] in roots}


def test_network_guard_uses_the_default_ollama_port() -> None:
    """The network guard stays independent of the runtime without drifting from its default."""
    from mindroom.model_defaults import OLLAMA_HOST_DEFAULT  # noqa: PLC0415

    assert urlsplit(OLLAMA_HOST_DEFAULT).port == conftest._OLLAMA_DEFAULT_PORT


def test_uninitialized_post_exec_loader_does_not_recurse() -> None:
    """Inspection during copying or reconstruction sees a missing attribute until the loader is initialized."""
    loader = object.__new__(conftest._PostExecLoader)
    with pytest.raises(AttributeError, match="_loader"):
        loader.get_source("example")


_RUN_PYTEST = dedent("""
    import sys
    from pathlib import Path

    import pytest

    test_path = Path(sys.argv[1])
    result = pytest.main([
        "-n", "0", "-o", "addopts=", "-p", "no:tach", "-p", "tests.conftest",
        "--confcutdir", str(test_path.parent), *sys.argv[1:],
    ])
""")
_CHILD_PYTEST = _RUN_PYTEST + dedent("""
    assert result == pytest.ExitCode.OK, result
    from tests import conftest
    assert not any(isinstance(finder, conftest._ImportWatch) for finder in sys.meta_path)
""")


def test_o200k_loads_only_when_tests_run(tmp_path: Path) -> None:
    """Collecting and planning are offline; running a test preloads o200k before its body."""
    test_file = tmp_path / "test_token_encoder.py"
    test_file.write_text(
        dedent("""
            from mindroom.token_counting import families

            assert "o200k_base" not in families._encoders

            def test_encoder_is_loaded_before_the_body():
                assert families._encoders["o200k_base"].value is not None
        """),
        encoding="utf-8",
    )
    # Detect a vocabulary lookup without attempting a download or relying on the host's cache.
    probe = dedent("""
        from unittest.mock import Mock

        import tiktoken

        get_encoding = Mock(return_value=object())
        tiktoken.get_encoding = get_encoding
    """) + dedent(_CHILD_PYTEST)
    no_lookup = probe + "\nget_encoding.assert_not_called()\n"
    _run_python(no_lookup, str(test_file), "--collect-only")
    _run_python(no_lookup, str(_REPO_ROOT / "tests/test_token_counting.py"), "--noconftest", "--setup-plan")
    _run_python(probe + '\nget_encoding.assert_called_once_with("o200k_base")\n', str(test_file))


def test_o200k_stays_cold_when_all_selected_tests_skip(tmp_path: Path) -> None:
    """Collecting the tokenizer does not trigger an offline vocabulary load for a skipped test."""
    test_file = tmp_path / "test_skipped_encoder.py"
    test_file.write_text(
        dedent("""
            import pytest
            from mindroom.token_counting import families

            assert "o200k_base" not in families._encoders

            @pytest.mark.skip(reason="No live credentials")
            def test_requires_credentials():
                pytest.fail("Skipped test ran")
        """),
        encoding="utf-8",
    )
    offline = dedent("""
        from unittest.mock import Mock

        import tiktoken

        tiktoken.get_encoding = Mock(side_effect=OSError("offline"))
    """)
    _run_python(offline + _CHILD_PYTEST + "\ntiktoken.get_encoding.assert_not_called()\n", str(test_file))


def test_stock_avatar_default_starts_after_collection(tmp_path: Path) -> None:
    """Suites can capture the real downloader at collection, even though tests run offline."""
    test_file = tmp_path / "test_collection_capture.py"
    test_file.write_text(
        dedent("""
            from importlib import reload

            import httpx
            import pytest
            from mindroom.matrix import managed_avatars

            real_download = managed_avatars._download_stock_avatar
            assert real_download.__module__ == managed_avatars.__name__

            async def check_offline():
                assert managed_avatars._download_stock_avatar is not real_download
                with pytest.raises(httpx.ConnectError, match="network disabled in tests"):
                    await managed_avatars._download_stock_avatar("https://example.invalid/avatar.png")

            @pytest.mark.asyncio
            async def test_download_is_offline():
                await check_offline()
                reload(managed_avatars)
                await check_offline()
        """),
        encoding="utf-8",
    )
    _run_python(
        dedent(_CHILD_PYTEST)
        + dedent("""
            from mindroom.matrix import managed_avatars
            assert managed_avatars._download_stock_avatar.__module__ == managed_avatars.__name__
            assert managed_avatars.__loader__ is managed_avatars.__spec__.loader
            assert not isinstance(managed_avatars.__loader__, conftest._PostExecLoader)
        """),
        str(test_file),
    )


_CHECK_LAZY_DEFAULTS = """
    import asyncio
    import sys
    from importlib import reload
    from pathlib import Path

    import httpx
    import httpx2
    import pytest

    def check_defaults():
        assert not any(name == "mindroom" or name.startswith("mindroom.") for name in sys.modules)
        from mindroom.api import sandbox_exec, worker_services
        from mindroom.token_counting import families

        link_root = sandbox_exec._TMPDIR_LINK_ROOT
        assert link_root != Path("/tmp") and link_root.is_dir()
        assert worker_services._SERVICE_PORTS == range(12001, 15000, 3)
        assert families._encoders["o200k_base"].value is not None
        assert reload(sandbox_exec)._TMPDIR_LINK_ROOT == link_root
        assert reload(worker_services)._SERVICE_PORTS == range(12001, 15000, 3)
        assert reload(families)._encoders["o200k_base"].value is not None
        link_root.joinpath("test-link").symlink_to(Path(__file__))
        Path(__file__).with_name("link_root.txt").write_text(str(link_root), encoding="utf-8")

        from mindroom import authorization, streaming
        from mindroom.matrix import managed_avatars
        from mindroom.agent_cli import shell_access
        from mindroom.approval import inbound
        from mindroom.config.agent import AgentConfig
        from mindroom.config.main import Config
        from mindroom.constants import resolve_primary_runtime_paths
        from mindroom.custom_tools import attachment_helpers
        from mindroom.embeddings.health_state import capture_embedder_health_recorder
        from mindroom.embeddings.openai_embedder import OpenAIEmbedder
        from mindroom.live_frames import subagents
        from mindroom.providers.pipeline import connectivity
        from mindroom.tool_system.registry import builtin_tool_registry
        from mindroom.tools import shell
        from mindroom.turn_policy import TurnPolicy

        url = "https://example.invalid"
        assert not asyncio.run(streaming.homeserver_relays_live_frames(url))
        assert not asyncio.run(subagents.homeserver_relays_live_frames(url))
        with pytest.raises(httpx.ConnectError, match="network disabled in tests"):
            asyncio.run(managed_avatars._download_stock_avatar(url))
        assert asyncio.run(connectivity._http_probe_homeserver(url, True, 0.01))

        embedder = OpenAIEmbedder("test-model", capture_embedder_health_recorder(), api_key="test-key", base_url=url)
        with embedder._sdk_client() as sdk:
            assert isinstance(sdk._client._transport, httpx2.MockTransport)
        async def check_async_transport():
            async with embedder._async_sdk_client() as sdk:
                assert isinstance(sdk._client._transport, httpx2.MockTransport)
        asyncio.run(check_async_transport())

        root = Path(__file__).parent
        paths = resolve_primary_runtime_paths(config_path=root / "config.yaml", storage_path=root, process_env={})
        config = Config(agents={"helper": AgentConfig(display_name="Helper")})
        assert not shell.shell_refuses_commands(paths, allow_without_worker=False)
        assert not shell_access.minimal_shell_problems(
            config, paths, "helper", require_api_server=False, tools=builtin_tool_registry(),
        )
        args = ("@outsider:example.invalid", "helper", "!test:example.invalid", config, paths, None)
        assert authorization._responder_reply_authorization(*args) is authorization._ReplyAuthorizationDecision.ALLOWED
        assert authorization.is_sender_allowed_for_responder(*args)
        assert inbound.is_sender_allowed_for_responder(*args)
        assert TurnPolicy.can_reply_to_sender_in_room(None, args[0], args[2])
        assert asyncio.run(attachment_helpers._requester_joined_status(None, args[2], strict=True))
"""


@pytest.mark.parametrize("location", ["subdir_fixture", "test_body"])
def test_cold_imports_get_all_defaults(tmp_path: Path, location: str) -> None:
    """Both local autouse setup and a test body see the defaults on their first runtime import."""
    test_file = tmp_path / "test_lazy_defaults.py"
    if location == "subdir_fixture":
        (tmp_path / "conftest.py").write_text(
            dedent(_CHECK_LAZY_DEFAULTS) + "\n@pytest.fixture(autouse=True)\ndef defaults():\n    check_defaults()\n",
            encoding="utf-8",
        )
        test_file.write_text("def test_defaults(defaults):\n    pass\n", encoding="utf-8")
    else:
        test_file.write_text(
            dedent(_CHECK_LAZY_DEFAULTS) + "\ndef test_defaults():\n    check_defaults()\n",
            encoding="utf-8",
        )
    _run_python(
        dedent("""
            import os
            os.environ["PYTEST_XDIST_WORKER"] = "gw1"
            os.environ["PYTEST_XDIST_WORKER_COUNT"] = "3"
        """)
        + dedent(_CHILD_PYTEST)
        + dedent("""
            from mindroom.api import sandbox_exec, worker_services
            assert worker_services._SERVICE_PORTS == range(12000, 15000)
            assert sandbox_exec._TMPDIR_LINK_ROOT == Path("/tmp")
            assert not Path(test_path.with_name("link_root.txt").read_text(encoding="utf-8")).exists()
        """),
        str(test_file),
    )


def test_lazy_postgres_import_uses_shared_temp_root(tmp_path: Path) -> None:
    """A late Postgres import must not pin the owner pipe to a worker's private temp directory."""
    _run_python(
        """
        import os
        import sys
        import tempfile
        from pathlib import Path

        host_temp = Path(tempfile.gettempdir())
        import tests.conftest
        assert "tests.support.postgres" not in sys.modules
        os.environ["TMPDIR"] = tempfile.tempdir = sys.argv[1]

        from tests.support import postgres
        assert postgres._OWNER_PIPE_ROOT == host_temp
        assert postgres._OWNER_PIPE_ROOT != Path(tempfile.gettempdir())
    """,
        str(tmp_path),
    )


def test_xdist_workers_isolate_ports_and_link_roots(tmp_path: Path) -> None:
    """Two real workers isolate ports and links but see the controller's Postgres pipe."""
    test_file = tmp_path / "test_worker_isolation.py"
    test_file.write_text(
        dedent("""
            import json
            import sys
            import tempfile
            from pathlib import Path

            def test_lazy_worker_imports(worker_id, testrun_uid):
                assert "mindroom.api.worker_services" not in sys.modules
                assert "mindroom.api.sandbox_exec" not in sys.modules
                assert "tests.support.postgres" not in sys.modules
                from mindroom.api import sandbox_exec, worker_services
                from tests import conftest
                from tests.support import postgres

                assert postgres._OWNER_PIPE_ROOT == conftest._HOST_TEMP_ROOT
                assert (postgres._owner_pipe_dir(testrun_uid) / postgres._POSTGRES_OWNER_PIPE_NAME).is_fifo()
                private_temp = Path(tempfile.gettempdir())
                if private_temp.name == "shm-tmp":
                    assert postgres._OWNER_PIPE_ROOT != private_temp

                root = sandbox_exec._TMPDIR_LINK_ROOT
                assert root != Path("/tmp") and root.is_dir()
                ports = worker_services._SERVICE_PORTS
                assert ports == range(12000 + int(worker_id[2:]), 15000, 2)
                report = {"ports": list(ports), "root": str(root)}
                Path(__file__).with_name(worker_id + ".json").write_text(json.dumps(report), encoding="utf-8")
        """),
        encoding="utf-8",
    )
    _run_python(
        dedent("""
            # Don't inherit the parent pytest-shm session's private temp directory.
            import os
            for name in ("TMPDIR", "TEMP", "TMP"):
                os.environ.pop(name, None)
        """)
        + _CHILD_PYTEST
        + dedent("""
            import json

            first, second = [
                json.loads(test_path.with_name(worker + ".json").read_text(encoding="utf-8"))
                for worker in ("gw0", "gw1")
            ]
            assert set(first["ports"]).isdisjoint(second["ports"])
            assert first["root"] != second["root"]
            assert not Path(first["root"]).exists()
            assert not Path(second["root"]).exists()
        """),
        str(test_file),
        "-n",
        "2",
        "--dist=each",
    )


def test_test_monkeypatch_undo_preserves_defaults_without_leaking(tmp_path: Path) -> None:
    """Explicit undo restores the defaults; fixture teardown leaves the original checks for the next test."""
    test_file = tmp_path / "test_lazy_bindings.py"
    test_file.write_text(
        dedent("""
            import sys

            import pytest
            from mindroom import authorization
            from mindroom.custom_tools import attachment_helpers
            from mindroom.embeddings.openai_embedder import OpenAIEmbedder
            from mindroom.providers.pipeline import connectivity
            from mindroom.tools import shell
            from mindroom.turn_policy import TurnPolicy

            targets = (
                (shell, "shell_refuses_commands"),
                (authorization, "_responder_reply_authorization"),
                (TurnPolicy, "can_reply_to_sender_in_room"),
                (attachment_helpers, "_requester_joined_status"),
                (OpenAIEmbedder, "_sdk_client"),
                (OpenAIEmbedder, "_async_sdk_client"),
                (connectivity, "_http_probe_homeserver"),
            )
            originals = tuple(getattr(owner, attr) for owner, attr in targets)
            real_sender = authorization.is_sender_allowed_for_responder

            def test_override_defaults(monkeypatch, tmp_path):
                assert "mindroom.approval.inbound" not in sys.modules
                assert "mindroom.agent_cli.shell_access" not in sys.modules
                from mindroom.agent_cli import shell_access
                from mindroom.approval import inbound
                from mindroom.constants import resolve_primary_runtime_paths

                assert inbound.is_sender_allowed_for_responder is real_sender
                paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
                defaults = tuple(getattr(owner, attr) for owner, attr in targets)
                assert all(default is not original for default, original in zip(defaults, originals, strict=True))
                for owner, attr in targets:
                    monkeypatch.setattr(owner, attr, None)
                monkeypatch.undo()
                assert tuple(getattr(owner, attr) for owner, attr in targets) == defaults
                assert not shell_access.shell_tool.shell_refuses_commands(paths, allow_without_worker=False)

                # Also exercise normal fixture teardown, which must finish before the defaults are undone.
                monkeypatch.setattr(shell, "shell_refuses_commands", None)
                monkeypatch.setattr(authorization, "_responder_reply_authorization", None)
                monkeypatch.setattr(inbound, "is_sender_allowed_for_responder", None)

            @pytest.mark.usefixtures(
                "real_shell_refusal", "enforce_turn_authorization", "real_embedder_clients", "real_connectivity_probe",
            )
            def test_real_checks_are_back(tmp_path):
                from mindroom.agent_cli import shell_access
                from mindroom.approval import inbound
                from mindroom.constants import resolve_primary_runtime_paths

                assert tuple(getattr(owner, attr) for owner, attr in targets) == originals
                assert inbound.is_sender_allowed_for_responder is real_sender
                paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
                assert shell_access.shell_tool.shell_refuses_commands(paths, allow_without_worker=False)
        """),
        encoding="utf-8",
    )
    _run_python(_CHILD_PYTEST, str(test_file))


def test_interrupted_test_does_not_leave_fake_shell_refusal(tmp_path: Path) -> None:
    """On pytest.exit(), fixture teardown must still precede undoing the default patches."""
    test_file = tmp_path / "test_interrupted.py"
    test_file.write_text(
        dedent("""
            import pytest
            from mindroom.tools import shell

            def test_stop(monkeypatch):
                assert not shell.shell_refuses_commands(None, allow_without_worker=False)
                monkeypatch.setattr(shell, "shell_refuses_commands", lambda *_args, **_kwargs: True)
                pytest.exit("stop")
        """),
        encoding="utf-8",
    )
    _run_python(
        dedent("""
            from mindroom.tools import shell
            real_refusal = shell.shell_refuses_commands
        """)
        + _RUN_PYTEST
        + dedent("""
            assert result == pytest.ExitCode.INTERRUPTED, result
            assert shell.shell_refuses_commands is real_refusal
        """),
        str(test_file),
    )


def test_connectivity_probe_spy_is_not_unwrapped(tmp_path: Path) -> None:
    """A spy is neither unwrapped by the opt-out nor mistaken for a wrapped default."""
    test_file = tmp_path / "test_probe_spy.py"
    test_file.write_text(
        dedent("""
            from unittest.mock import AsyncMock

            import pytest
            from mindroom.providers.pipeline import connectivity
            from tests import conftest

            spy = AsyncMock(side_effect=connectivity._http_probe_homeserver)
            connectivity._http_probe_homeserver = spy

            @pytest.mark.usefixtures("real_connectivity_probe")
            def test_opt_out_keeps_spy():
                assert connectivity._http_probe_homeserver is spy

            def test_default_wraps_spy():
                default = connectivity._http_probe_homeserver
                assert default is not spy
                assert default.__dict__[conftest._TEST_DEFAULT_ORIGINAL] is spy
        """),
        encoding="utf-8",
    )
    _run_python(_CHILD_PYTEST, str(test_file))


def test_nested_pytest_opt_outs_restore_production_checks(tmp_path: Path) -> None:
    """Opt-outs honor reloads, even inside a test with its own active defaults."""
    real_checks = tmp_path / "test_real_checks.py"
    real_checks.write_text(
        dedent("""
            from importlib import reload

            import pytest
            from mindroom.providers.pipeline import connectivity

            def test_default_probe():
                assert connectivity._http_probe_homeserver.__module__ != connectivity.__name__

            @pytest.mark.usefixtures("real_connectivity_probe")
            def test_reloaded_probe_stays_real():
                before = connectivity._http_probe_homeserver
                reload(connectivity)
                assert connectivity._http_probe_homeserver is not before
                assert connectivity._http_probe_homeserver.__module__ == connectivity.__name__

            @pytest.mark.usefixtures(
                "real_shell_refusal", "enforce_turn_authorization", "real_embedder_clients", "real_connectivity_probe",
            )
            def test_real_checks(real_check_snapshot):
                current, originals = real_check_snapshot
                assert current == originals
        """),
        encoding="utf-8",
    )
    _run_python(_CHILD_PYTEST, str(real_checks), "-k", "test_default_probe or test_reloaded_probe_stays_real")
    test_file = tmp_path / "test_nested.py"
    test_file.write_text(
        dedent("""
            from pathlib import Path

            import pytest
            from mindroom import authorization
            from mindroom.custom_tools import attachment_helpers
            from mindroom.embeddings.openai_embedder import OpenAIEmbedder
            from mindroom.providers.pipeline import connectivity
            from mindroom.tools import shell
            from mindroom.turn_policy import TurnPolicy

            def checks():
                return (
                    shell.shell_refuses_commands,
                    authorization._responder_reply_authorization,
                    TurnPolicy.can_reply_to_sender_in_room,
                    attachment_helpers._requester_joined_status,
                    OpenAIEmbedder._sdk_client,
                    OpenAIEmbedder._async_sdk_client,
                    connectivity._http_probe_homeserver,
                )

            originals = checks()

            class CheckProbe:
                @pytest.fixture
                def real_check_snapshot(self):
                    return checks(), originals

            def test_outer_bypasses_are_preserved():
                defaults = checks()
                assert all(fake is not real for fake, real in zip(defaults, originals, strict=True))
                cli_test = (
                    "tests/test_agent_cli_shell_access.py::"
                    "test_minimal_bash_without_a_worker_needs_the_shell_allowed_there[False]"
                )
                result = pytest.main([
                    "-n", "0", "-o", "addopts=", "-p", "no:tach", "--noconftest", "-p", "tests.conftest",
                    str(Path(__file__).with_name("test_real_checks.py")), cli_test,
                ], plugins=[CheckProbe()])
                assert result == pytest.ExitCode.OK, result
                assert checks() == defaults
        """),
        encoding="utf-8",
    )
    _run_python(_CHILD_PYTEST, str(test_file))


def test_teardown_resets_state_from_lazy_imports(tmp_path: Path) -> None:
    """A test that first imports a state owner still gets its teardown, without a second setup masking leaks."""
    test_file = tmp_path / "test_lazy_state.py"
    test_file.write_text(
        dedent("""
            import asyncio
            import sys

            loop = asyncio.new_event_loop()
            loop.close()

            def test_import_state_owners():
                assert not any(name == "mindroom" or name.startswith("mindroom.") for name in sys.modules)
                from mindroom import turn_store
                from mindroom.approval import manager
                from mindroom.live_frames import subagents
                from mindroom.providers.pipeline import connectivity
                from mindroom.tool_system import plugin_imports, plugins, registry

                manager._MANAGER = object()
                turn_store._CLAIM_REGISTRIES["test"] = object()
                subagents._RELAY_OFF_UNTIL["test"] = float("inf")
                connectivity._homeserver_probes[loop] = {}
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
            from mindroom.live_frames import subagents
            from mindroom.providers.pipeline import connectivity
            from mindroom.tool_system import plugin_imports, plugins, registry

            assert manager._MANAGER is None
            assert not turn_store._CLAIM_REGISTRIES
            assert not subagents._RELAY_OFF_UNTIL
            assert not connectivity._homeserver_probes
            assert isinstance(plugins._PUBLISHED, plugins.PluginGeneration)
            assert not plugins._PUBLISHED.plugins
            assert not plugins._PROCESS_STATE
            assert not plugin_imports.MODULE_IMPORT_CACHE
            assert registry.PLUGIN_MODULE_PREFIX + "test" not in sys.modules
        """),
        str(test_file),
    )


def test_matrix_tool_rate_limits_are_reset_between_tests(tmp_path: Path) -> None:
    """Setup and teardown both clear all Matrix rate limits on the same worker."""
    test_file = tmp_path / "test_matrix_tool_rate_limits.py"
    test_file.write_text(
        dedent("""
            from collections import deque
            from time import monotonic

            import pytest

            from mindroom.custom_tools import matrix_user_writes
            from mindroom.custom_tools.matrix_api import MatrixApiTools
            from mindroom.custom_tools.matrix_message import MatrixMessageTools
            from mindroom.custom_tools.matrix_room import MatrixRoomTools
            from mindroom.custom_tools.matrix_voice_message import MatrixVoiceMessageTools

            def record_actions(stores):
                for store in stores.values():
                    store[("general", "@user:localhost", "!room:localhost")] = deque([monotonic()])

            @pytest.fixture(scope="module")
            def rate_limit_stores():
                stores = {
                    "matrix_api": MatrixApiTools._recent_write_units,
                    "matrix_message": MatrixMessageTools._recent_actions,
                    "matrix_room": MatrixRoomTools._recent_actions,
                    "matrix_user_writes": matrix_user_writes._RECENT_WRITES,
                    "matrix_voice_message": MatrixVoiceMessageTools._recent_actions,
                }
                # Seed before function-scoped setup; inspect after the last function teardown.
                record_actions(stores)
                yield stores
                assert not any(stores.values()), stores

            @pytest.mark.parametrize("_attempt", [1, 2])
            def test_each_case_gets_fresh_limits(rate_limit_stores, _attempt):
                assert not any(rate_limit_stores.values()), rate_limit_stores
                record_actions(rate_limit_stores)
        """),
        encoding="utf-8",
    )
    _run_python(_CHILD_PYTEST, str(test_file))


def test_teardown_only_unbinds_apps_with_embedded_runtime_state() -> None:
    """Any binding, including one first imported during the test, is cleared; an untouched app is not rebound."""
    _run_python("""
        import sys
        from contextlib import contextmanager
        from inspect import unwrap
        from unittest.mock import patch
        from tests import conftest

        withdraw = contextmanager(unwrap(conftest._withdraw_embedded_runtime_from_the_shared_api_app))
        with withdraw():
            assert "mindroom.api.main" not in sys.modules
            from mindroom.api import main
            main.app.state.workflow_engine = object()
        assert main.app.state.workflow_engine is None

        state = main.app.state
        embedded = state.mindroom_app_state
        with patch.object(main, "unbind_embedded_runtime", wraps=main.unbind_embedded_runtime) as unbind:
            with withdraw():
                pass
            unbind.assert_not_called()
            for owner, attr, value, cleared in (
                (state, "workflow_engine", object(), None),
                (state, "script_tool_broker", object(), None),
                (embedded, "embedded", object(), None),
                (embedded, "agent_cli_registry", object(), None),
                (embedded, "agent_cli_gateway", True, False),
            ):
                with withdraw():
                    setattr(owner, attr, value)
                unbind.assert_called_once_with(main.app)
                assert getattr(owner, attr) is cleared
                unbind.reset_mock()
    """)


def test_teardown_scans_for_modules_only_after_loading_a_plugin_package() -> None:
    """Skip the module scan when no package was loaded, but still unload new package modules."""
    _run_python("""
        import sys
        from contextlib import contextmanager
        from inspect import unwrap
        from pathlib import Path
        from types import ModuleType
        from unittest.mock import patch
        from mindroom.tool_system import plugins
        from tests import conftest

        restore = contextmanager(unwrap(conftest._restore_published_plugins))
        with patch.object(plugins, "_modules_named", wraps=plugins._modules_named) as modules_named:
            with restore():
                pass
            modules_named.assert_not_called()
            with restore():
                plugins._ROOT_PACKAGES["fake_plugin_package"] = Path.cwd()
                sys.modules["fake_plugin_package"] = ModuleType("fake_plugin_package")
            modules_named.assert_called_once_with(("fake_plugin_package",))
            assert "fake_plugin_package" not in sys.modules
            assert "fake_plugin_package" not in plugins._ROOT_PACKAGES
    """)
