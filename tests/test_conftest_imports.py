"""Pin the root test fixtures' import and isolation guarantees."""

import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from urllib.parse import urlsplit

import pytest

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
        import structlog

        meta_path = sys.meta_path[:]
        log_config = structlog.get_config()
        configured = structlog.is_configured()
        import tests.conftest

        assert sys.meta_path == meta_path
        assert structlog.get_config() == log_config
        assert structlog.is_configured() == configured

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
    from pathlib import Path

    import pytest

    test_path = Path(sys.argv[1])
    result = pytest.main([
        "-n", "0", "-o", "addopts=", "-p", "no:tach", "-p", "tests.conftest",
        "--confcutdir", str(test_path.parent), *sys.argv[1:],
    ])
    assert result == pytest.ExitCode.OK, result
    from tests import conftest
    assert not any(isinstance(finder, conftest._ImportWatch) for finder in sys.meta_path)
"""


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


def test_stock_avatar_default_starts_after_collection(tmp_path: Path) -> None:
    """Suites can capture the real downloader at collection, even though tests run offline."""
    test_file = tmp_path / "test_collection_capture.py"
    test_file.write_text(
        dedent("""
            from importlib import reload

            import httpx
            import pytest
            from mindroom import managed_avatars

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
            from mindroom import managed_avatars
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

        from mindroom import authorization, managed_avatars, streaming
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


def test_xdist_workers_isolate_ports_and_link_roots(tmp_path: Path) -> None:
    """Two real workers share neither service ports nor the temporary link directory."""
    test_file = tmp_path / "test_worker_isolation.py"
    test_file.write_text(
        dedent("""
            import json
            import sys
            from pathlib import Path

            def test_lazy_worker_imports(worker_id):
                assert "mindroom.api.worker_services" not in sys.modules
                assert "mindroom.api.sandbox_exec" not in sys.modules
                from mindroom.api import sandbox_exec, worker_services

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
        dedent(_CHILD_PYTEST)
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
