"""Memory provider ownership, reload, startup and shutdown."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from mindroom.config.main import Config
from mindroom.memory.contracts import (
    MemoryBackendUnavailableError,
    MemoryDeliveryAuthorizationContext,
    MemoryPolicyError,
)
from mindroom.memory.runtime import authorize_memory_delivery, bind_memory, retire_memory
from mindroom.startup_errors import PermanentStartupError
from mindroom.tool_system import plugins as plugins_module
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.plugins import config_plugins, publish_plugins
from tests.memory_plugin_support import (
    LIFECYCLE_SOURCE,
    bound_memory_plugins,
    loaded_plugins,
    memory_events,
    memory_provider,
    memory_turn,
    write_memory_plugin,
)
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.config_reload import initialize_from_config_file
from tests.support.turn_inputs import message_origin
from tests.test_plugin_lifecycle import _apply_config_change

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

    from mindroom.tool_system.plugins import PluginGeneration


def _loaded_module(generation: PluginGeneration, root: Path) -> ModuleType:
    return next(module for module in generation.modules.values() if vars(module).get("root") == root)


def _two_providers(tmp_path: Path, **settings: bool) -> Config:
    for name in ("a", "b"):
        write_memory_plugin(tmp_path / name, LIFECYCLE_SOURCE)
    return Config.model_validate(
        {
            "plugins": [{"path": "./a"}, {"path": "./b", "required": True, "settings": settings}],
            "memory": {"backend": "plugin:b"},
            "agents": {"writer": {"display_name": "Writer", "memory_backend": "plugin:a"}},
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "error"),
    [("fail", MemoryBackendUnavailableError), ("missing_return", PluginValidationError)],
)
async def test_failed_binding_unwinds_ready_siblings(tmp_path: Path, failure: str, error: type[Exception]) -> None:
    """Only the candidate releases its references, whether its first instance was fresh or retained."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path, **{failure: True})
    raw = loaded_plugins(config, paths)
    with patch("mindroom.memory.runtime.logger.warning") as warning, pytest.raises(error, match="plugin:b") as exc:
        await bind_memory(config, raw)
    warning.assert_called_once_with(
        "Memory provider activation failed",
        plugin="b",
        error_type="RuntimeError" if failure == "fail" else "TypeError",
    )
    assert "private-value" not in str(warning.mock_calls)
    assert "private-value" not in str(exc.value)
    assert memory_events(tmp_path)[-3:] == ["open:a", "open:b", "close:a"]
    config.memory.backend = "plugin:a"
    first = await bind_memory(config, raw)
    owner = first.generation.memory
    assert owner is not None
    config.memory.backend = "plugin:b"
    with pytest.raises(error, match="plugin:b"):
        await bind_memory(config, first, retain=owner)
    assert owner.backend("a", first)
    assert memory_events(tmp_path)[-2:] == ["open:a", "open:b"]
    await retire_memory(first.generation)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["update", "delete"])
async def test_required_provider_cannot_inherit_a_mutation_stub(tmp_path: Path, method: str) -> None:
    """An omitted mutation must fail activation, not silently succeed without changing the record."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path)
    (tmp_path / "b" / "memory.py").write_text(LIFECYCLE_SOURCE.replace(f"{method} = ", ""))
    raw = loaded_plugins(config, paths)
    # The abstract class fails construction inside the factory, before it can return a provider.
    with pytest.raises(MemoryBackendUnavailableError, match="plugin:b"):
        await bind_memory(config, raw)
    assert memory_events(tmp_path)[-3:] == ["open:a", "open:b", "close:a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["update", "aclose"])
async def test_synchronous_provider_method_rejected_before_publication(tmp_path: Path, method: str) -> None:
    """Reject sync methods without invoking them; only an async closer grants cleanup ownership."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path)
    (tmp_path / "b" / "memory.py").write_text(
        LIFECYCLE_SOURCE + f"\nBackend.{method} = lambda self, *args: record('sync', self.name)\n",
    )
    with pytest.raises(PluginValidationError, match="plugin:b"):
        await bind_memory(config, loaded_plugins(config, paths))
    closes = ["close:b", "close:a"] if method == "update" else ["close:a"]
    assert memory_events(tmp_path)[2:] == ["open:a", "open:b", *closes]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["", "Backend.authorize_delivery = lambda *args: None"])
async def test_protected_provider_needs_an_async_authorizer(tmp_path: Path, method: str) -> None:
    """Opt-in requires an async method and invalid instances are still closed."""
    config = _two_providers(tmp_path)
    paths = test_runtime_paths(tmp_path)
    (tmp_path / "b" / "memory.py").write_text(
        LIFECYCLE_SOURCE
        + "\nBackend.capabilities = MemoryCapabilities(requires_delivery_authorization=True)\n"
        + method,
    )
    with pytest.raises(PluginValidationError, match="plugin:b"):
        await bind_memory(config, loaded_plugins(config, paths))
    assert memory_events(tmp_path)[-2:] == ["close:b", "close:a"]


@pytest.mark.asyncio
async def test_protected_provider_cannot_inherit_the_protocol_stub(tmp_path: Path) -> None:
    """A factory cannot activate a provider that declares but does not implement authorization."""
    config = _two_providers(tmp_path)
    paths = test_runtime_paths(tmp_path)
    (tmp_path / "b" / "memory.py").write_text(
        "from mindroom.plugin_api import MemoryDeliveryAuthorizer\n"
        + LIFECYCLE_SOURCE.replace(
            "class Backend(MemoryProvider):",
            "class Backend(MemoryProvider, MemoryDeliveryAuthorizer):",
        )
        + "\nBackend.capabilities = MemoryCapabilities(requires_delivery_authorization=True)\n",
    )
    with pytest.raises(MemoryBackendUnavailableError, match="plugin:b"):
        await bind_memory(config, loaded_plugins(config, paths))
    assert memory_events(tmp_path)[-2:] == ["open:b", "close:a"]


@pytest.mark.asyncio
async def test_invalid_provider_is_closed_before_ready_siblings(tmp_path: Path) -> None:
    """A closable but incomplete provider is never published or leaked."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path, invalid=True)
    with pytest.raises(PluginValidationError, match="plugin:b"):
        await bind_memory(config, loaded_plugins(config, paths))
    assert memory_events(tmp_path)[-4:] == ["open:a", "open:b", "close:b", "close:a"]


@pytest.mark.asyncio
async def test_retirement_drains_the_instance_across_selector_copies(tmp_path: Path) -> None:
    """A borrow outlives two generations without pinning unrelated providers."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path)
    config.memory.backend = "plugin:a"
    raw = loaded_plugins(config, paths)
    first = await bind_memory(config, raw)
    original = first.generation.memory
    assert original is not None
    backend = original.backend("a", first)
    changed = config.model_copy(deep=True)
    changed.plugins[0].settings["key"] = "other"
    for view in (
        raw,
        first.for_config(changed, paths),
        first.for_config(config, test_runtime_paths(tmp_path / "other")),
    ):
        with pytest.raises(MemoryBackendUnavailableError):
            original.backend("a", view)
    async with original.borrow("a"):
        config.memory.backend = "plugin:b"
        middle = await bind_memory(config, first, retain=original)
        await retire_memory(first.generation)
        with pytest.raises(MemoryBackendUnavailableError):
            original.backend("a", first)
        with pytest.raises(MemoryBackendUnavailableError):
            async with original.borrow("a"):
                pytest.fail("retired owner accepted a borrow")
        both = middle.generation.memory
        assert both is not None
        assert both.backend("a", middle) is backend
        config.agents["writer"].memory_backend = None
        last = await bind_memory(config, middle, retain=both)
        await retire_memory(middle.generation)
        config.memory.backend = "none"
        empty = await bind_memory(config, last, retain=last.generation.memory)
        assert empty.generation.memory is None
        assert await bind_memory(config, empty) is empty
        await retire_memory(last.generation)
        assert memory_events(tmp_path)[2:] == ["open:a", "open:b", "close:b"]
    assert memory_events(tmp_path)[2:] == ["open:a", "open:b", "close:b", "close:a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancellation", ["cancel_child", "cancel_self"])
async def test_retirement_survives_provider_cancellation(tmp_path: Path, cancellation: str) -> None:
    """Cancellation from inside a closer is a close failure, not cancellation of the host."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path, **{cancellation: True})
    bound = await bind_memory(config, loaded_plugins(config, paths))
    with patch("mindroom.memory.runtime.logger.warning") as warning:
        await retire_memory(bound.generation)
    warning.assert_called_once_with("Memory provider close failed", plugin="b", error_type="CancelledError")
    assert memory_events(tmp_path)[-2:] == ["close:b", "close:a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["fail_close", "cancel_self"])
async def test_retire_drains_failed_close_on_cancellation(tmp_path: Path, failure: str) -> None:
    """Cancellation waits for even a failing closer and the rest of the stack."""
    paths = test_runtime_paths(tmp_path)
    config = _two_providers(tmp_path, block_close=True, **{failure: True})
    bound = await bind_memory(config, loaded_plugins(config, paths))
    module = _loaded_module(bound.generation, tmp_path / "b")
    task = asyncio.create_task(retire_memory(bound.generation))
    await module.closing.wait()
    assert bound.generation.memory is not None
    assert bound.generation.memory.retired
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    module.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await retire_memory(bound.generation)
    assert memory_events(tmp_path)[2:] == ["open:a", "open:b", "close:b", "close:a"]


@pytest.mark.asyncio
async def test_selector_only_reload_publishes_one_copy_without_code_churn(tmp_path: Path) -> None:
    """Selections use installed code until an actual source reload, even with a pending watcher edit."""
    paths = test_runtime_paths(tmp_path)
    for name in ("a", "b"):
        write_memory_plugin(tmp_path / name, LIFECYCLE_SOURCE)
    paths.config_path.write_text(
        "plugins: [./a, ./b]\nmemory: {backend: 'plugin:a'}\n"
        "models: {default: {provider: ollama, id: local}}\n"
        "personal_agents: {pet: {agent: {display_name: Pet, memory_backend: 'plugin:a'}}}\n",
    )
    orchestrator = await initialize_from_config_file(paths)
    try:
        initial = orchestrator.config
        old = config_plugins(initial, paths).generation
        assert old is plugins_module._PUBLISHED is orchestrator._plugin_generation
        assert old.memory is not None
        revision = orchestrator.plugin_watch.revision
        module = _loaded_module(old, tmp_path / "a")
        module.held = asyncio.create_task(asyncio.Event().wait())
        (tmp_path / "a" / "memory.py").write_text(LIFECYCLE_SOURCE + "\nversion = 2\n")
        both = initial.model_copy(deep=True)
        both.memory.backend = "plugin:b"
        await _apply_config_change(orchestrator, initial, both)
        generation = config_plugins(both, paths).generation
        assert generation is plugins_module._PUBLISHED is orchestrator._plugin_generation
        assert generation is not old
        assert generation.plugins is old.plugins
        assert generation.modules is old.modules
        assert generation._hooks is old._hooks
        assert generation._hooks_lock is old._hooks_lock
        assert old.memory.retired
        assert orchestrator.plugin_watch.revision == revision
        assert not module.held.done()
        assert memory_events(tmp_path) == ["import:a", "import:b", "open:a", "open:b"]
        same = both.model_copy(deep=True)
        same.memory.backend = "plugin:a"
        same.personal_agents["pet"].agent.memory_backend = "plugin:b"
        await _apply_config_change(orchestrator, both, same)
        assert config_plugins(same, paths).generation is generation
        one = same.model_copy(deep=True)
        one.memory.backend = "none"
        await _apply_config_change(orchestrator, same, one)
        assert memory_events(tmp_path)[-1] == "close:a"
        none = one.model_copy(deep=True)
        none.personal_agents["pet"].agent.memory_backend = None
        await _apply_config_change(orchestrator, one, none)
        empty = config_plugins(none, paths).generation
        assert empty is plugins_module._PUBLISHED is orchestrator._plugin_generation
        assert empty.memory is None
        assert memory_events(tmp_path)[-1] == "close:b"
    finally:
        await orchestrator.stop()


@pytest.mark.asyncio
async def test_code_reload_and_shutdown_replace_the_exact_serving_owner(tmp_path: Path) -> None:
    """Only a fresh load cancels replaced code's tasks, and shutdown releases the serving copy."""
    paths = test_runtime_paths(tmp_path)
    write_memory_plugin(tmp_path / "a", LIFECYCLE_SOURCE)
    paths.config_path.write_text("plugins: [./a]\nmemory: {backend: 'plugin:a'}\n")
    orchestrator = await initialize_from_config_file(paths)
    try:
        initial = orchestrator.config
        old = config_plugins(initial, paths).generation
        module = _loaded_module(old, tmp_path / "a")
        module.held = asyncio.create_task(asyncio.Event().wait())
        (tmp_path / "a" / "memory.py").write_text(LIFECYCLE_SOURCE + "\nversion = 2\n")
        orchestrator.running = True
        result = await orchestrator.reload_plugins_now(source="test")
        assert result.cancelled_task_count == 1
        assert module.held.cancelled()
        fresh = config_plugins(initial, paths).generation
        assert fresh is plugins_module._PUBLISHED is orchestrator._plugin_generation
        assert fresh.plugins is not old.plugins
        assert memory_events(tmp_path)[-3:] == ["import:a", "open:a", "close:a"]
    finally:
        await orchestrator.stop()
    assert fresh.memory is not None
    assert fresh.memory.stopping
    assert fresh.memory.retired
    assert plugins_module._PUBLISHED is not fresh
    assert memory_events(tmp_path)[-2:] == ["close:a", "close:a"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "error"),
    [("fail", MemoryBackendUnavailableError), ("missing_return", PluginValidationError)],
)
async def test_failed_reload_keeps_published_owner(tmp_path: Path, failure: str, error: type[Exception]) -> None:
    """A failed addition leaves the old view and every bot in place."""
    paths = test_runtime_paths(tmp_path)
    for name in ("a", "b"):
        write_memory_plugin(tmp_path / name, LIFECYCLE_SOURCE)
    paths.config_path.write_text(
        f"plugins:\n  - ./a\n  - path: ./b\n    settings:\n      {failure}: true\nmemory:\n  backend: plugin:a\n",
    )
    orchestrator = await initialize_from_config_file(paths)
    try:
        initial = orchestrator.config
        old = config_plugins(initial, paths).generation
        new = initial.model_copy(deep=True)
        new.memory.backend = "plugin:b"
        with patch.object(orchestrator.fleet, "stop") as stop, pytest.raises(error, match="plugin:b"):
            await _apply_config_change(orchestrator, initial, new)
        stop.assert_not_called()
        assert config_plugins(initial, paths).generation is old is orchestrator._plugin_generation
        assert "close:a" not in memory_events(tmp_path)
    finally:
        await orchestrator.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("factory_body", "error"),
    [
        ("return None", PermanentStartupError),
        ("raise PluginValidationError('private-value')", PermanentStartupError),
        ("raise OSError('private-value')", MemoryBackendUnavailableError),
        ("raise MemoryBackendUnavailableError()", MemoryBackendUnavailableError),
    ],
)
async def test_startup_retries_only_operational_memory_failures(
    tmp_path: Path,
    factory_body: str,
    error: type[Exception],
) -> None:
    """Only invalid contracts or explicit validation failures stop boot retries."""
    paths = test_runtime_paths(tmp_path)
    write_memory_plugin(
        tmp_path / "notes",
        "from mindroom.plugin_api import MemoryBackendUnavailableError\n"
        "from mindroom.tool_system.plugin_imports import PluginValidationError\n"
        f"async def create_memory_backend(settings, runtime_paths):\n    {factory_body}\n",
    )
    paths.config_path.write_text("plugins: [./notes]\nmemory: {backend: 'plugin:notes'}\n")
    with pytest.raises(error, match=r"^Could not activate memory backend plugin:notes$") as exc:
        await initialize_from_config_file(paths)
    if error is PermanentStartupError:
        assert isinstance(exc.value.__cause__, PluginValidationError)


@pytest.mark.asyncio
async def test_cancelled_startup_before_publication_retires_candidate(tmp_path: Path) -> None:
    """Cancelling a later startup step unwinds open providers and leaves publication alone."""
    paths = test_runtime_paths(tmp_path)
    write_memory_plugin(tmp_path / "a", LIFECYCLE_SOURCE)
    paths.config_path.write_text("plugins: [./a]\nmemory: {backend: 'plugin:a'}\n")
    previous = plugins_module._PUBLISHED
    with (
        patch("mindroom.orchestrator.prepare_managed_accounts", side_effect=asyncio.CancelledError),
        pytest.raises(asyncio.CancelledError),
    ):
        await initialize_from_config_file(paths)
    assert plugins_module._PUBLISHED is previous
    assert memory_events(tmp_path) == ["import:a", "open:a", "close:a"]


@pytest.mark.asyncio
async def test_cancelled_provider_shutdown_still_closes_journal(tmp_path: Path) -> None:
    """Cancellation during retirement must drain storage and release the journal before propagating."""
    paths = test_runtime_paths(tmp_path)
    root = write_memory_plugin(tmp_path / "notes", LIFECYCLE_SOURCE)
    paths.config_path.write_text(
        "plugins: [{path: ./notes, settings: {block_close: true}}]\nmemory: {backend: 'plugin:notes'}\n",
    )
    orchestrator = await initialize_from_config_file(paths)
    module = _loaded_module(config_plugins(orchestrator.config, paths).generation, root)
    journal = orchestrator._open_journal
    assert journal is not None
    stopping = asyncio.create_task(orchestrator.stop())
    await asyncio.wait_for(module.closing.wait(), timeout=10)
    stopping.cancel()
    await asyncio.sleep(0)
    assert not stopping.done()
    module.release.set()
    with pytest.raises(asyncio.CancelledError):
        await stopping
    assert memory_events(tmp_path)[-1] == "close:notes"
    assert journal._in_use_lock.closed
    assert orchestrator._open_journal is None
    assert not orchestrator._journal_held


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_denial", [False, True], ids=["stale-allow", "stale-denial"])
@pytest.mark.parametrize("replace_during", ["authorization", "delivery-check"])
async def test_authorization_rejects_a_decision_from_a_replaced_provider(
    tmp_path: Path,
    replace_during: str,
    *,
    stale_denial: bool,
) -> None:
    """Borrow the current provider and invalidate its decision if it is replaced mid-check."""
    async with memory_turn(tmp_path, requires_delivery_authorization=True) as turn:
        config, paths = turn.config, turn.runtime_paths
        ctx = MemoryDeliveryAuthorizationContext(
            selector="plugin:notes",
            caller="general",
            members=(),
            sender_id="@agent:test",
            room_id=turn.room_id,
            thread_id=turn.resolved_thread_id,
            turn_id="reply",
            origin=message_origin(sender_id=turn.requester_id),
            exposures=(),
        )
        old = memory_provider(turn.plugins)
        publish_plugins(turn.plugins.generation)
        async with bound_memory_plugins(config, paths) as replacement:

            async def replace_provider() -> None:
                publish_plugins(replacement.generation)
                await retire_memory(turn.plugins.generation)

            async def reload_authorizer(context: MemoryDeliveryAuthorizationContext) -> None:
                assert context is ctx
                if replace_during == "authorization":
                    await replace_provider()
                    assert not old.closed
                if stale_denial:
                    raise MemoryPolicyError

            old.authorize_delivery = reload_authorizer
            with pytest.raises(MemoryBackendUnavailableError):
                await authorize_memory_delivery(
                    config,
                    paths,
                    ctx,
                    revalidate_delivery=replace_provider if replace_during == "delivery-check" else None,
                )
            assert old.closed
            await authorize_memory_delivery(config, paths, ctx)
            assert memory_provider(replacement).authorizations == [ctx]
