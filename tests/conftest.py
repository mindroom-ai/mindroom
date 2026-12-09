"""Test configuration and fixtures for MindRoom tests.

Keep runtime imports out of this module's initialization. Preventative defaults follow imports during the test;
state-reset fixtures check again at teardown for owners that were first loaded after setup.
"""

import asyncio
import fcntl
import gc
import ipaddress
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Generator,
    Iterable,
    Iterator,
    MutableMapping,
)
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from types import FunctionType, SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn
from unittest.mock import AsyncMock, MagicMock

import httpcore
import httpcore2
import httpx
import httpx2
import pytest
import pytest_asyncio
import structlog
from structlog.testing import ReturnLoggerFactory
from structlog.typing import BindableLogger, Context, Processor, WrappedLogger

if TYPE_CHECKING:
    from importlib.abc import Loader
    from importlib.machinery import ModuleSpec
    from types import ModuleType

    from _pytest.capture import CaptureResult
    from aioresponses import aioresponses
    from openai import AsyncOpenAI, OpenAI
    from pluggy import Result
    from rich.console import Console
    from xdist.workermanage import WorkerController

    from mindroom.authorization import _ReplyAuthorizationDecision
    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.embeddings.openai_embedder import OpenAIEmbedder
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.session_storage.store import ConversationStore
    from mindroom.thread_summary.schedule import _ThreadSummaryBaselines
    from tests.team_turn_helpers import ProbeToolkit


# Shared by the xdist controller and workers before pytest-shm switches to per-process directories.
_HOST_TEMP_ROOT = Path(tempfile.gettempdir())
_HOST_TEMP_ROOT_WORKER_KEY = "mindroom_host_temp_root"
_STRUCTLOG_CONFIGURE = structlog.configure


def _configure_quiet_structlog() -> None:
    """Keep incidental test logging cheap and silent."""
    _STRUCTLOG_CONFIGURE(
        processors=[],
        context_class=dict,
        logger_factory=ReturnLoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )


def _configure_uncached_structlog(
    processors: Iterable[Processor] | None = None,
    wrapper_class: type[BindableLogger] | None = None,
    context_class: type[Context] | None = None,
    logger_factory: Callable[..., WrappedLogger] | None = None,
    cache_logger_on_first_use: bool | None = None,
) -> None:
    """Prevent logging tests from leaving cached production renderers behind."""
    # Cached proxies outlive one test, so the suite intentionally overrides this request.
    _ = cache_logger_on_first_use
    _STRUCTLOG_CONFIGURE(
        processors=processors,
        wrapper_class=wrapper_class,
        context_class=context_class,
        logger_factory=logger_factory,
        cache_logger_on_first_use=False,
    )


class _PostExecLoader:
    def __init__(self, spec: "ModuleSpec", loader: "Loader") -> None:
        self._spec = spec
        self._loader = loader
        self.callbacks: list[Callable[[ModuleType], None]] = []

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - preserve the wrapped loader's optional API.
        return getattr(object.__getattribute__(self, "_loader"), name)

    def create_module(self, spec: "ModuleSpec") -> "ModuleType | None":
        return self._loader.create_module(spec)

    def exec_module(self, module: "ModuleType") -> None:
        try:
            self._loader.exec_module(module)
        finally:
            self._spec.loader = module.__loader__ = self._loader
        for callback in self.callbacks:
            callback(module)


class _ImportWatch:
    """Run exact-name callbacks after the original finder and loader finish a load or reload."""

    def __init__(self) -> None:
        self._callbacks: dict[str, list[Callable[[ModuleType], None]]] = {}
        self._local = threading.local()

    def when_loaded(self, subscriptions: ExitStack, fullname: str, callback: Callable[["ModuleType"], None]) -> None:
        callbacks = self._callbacks.setdefault(fullname, [])
        callbacks.append(callback)

        @subscriptions.callback
        def unsubscribe() -> None:
            callbacks.remove(callback)
            if not callbacks:
                del self._callbacks[fullname]

        if (module := sys.modules.get(fullname)) is not None:
            callback(module)

    def _notify(self, fullname: str, module: "ModuleType") -> None:
        for callback in tuple(self._callbacks.get(fullname, ())):
            callback(module)

    def _in_progress_for_thread(self) -> set[str]:
        if not hasattr(self._local, "names"):
            self._local.names = set()
        return self._local.names

    def find_spec(
        self,
        fullname: str,
        path: Iterable[str] | None = None,
        target: "ModuleType | None" = None,
    ) -> "ModuleSpec | None":
        if fullname not in self._callbacks or fullname in (in_progress := self._in_progress_for_thread()):
            return None
        in_progress.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self or (find_spec := getattr(finder, "find_spec", None)) is None:
                    continue
                if (spec := find_spec(fullname, path, target)) is not None:
                    if (loader := spec.loader) is not None and hasattr(loader, "exec_module"):
                        # Nested sessions share one wrapper, so the real loader is restored once before callbacks.
                        if not isinstance(loader, _PostExecLoader):
                            spec.loader = loader = _PostExecLoader(spec, loader)
                        loader.callbacks.append(partial(self._notify, fullname))
                    return spec
        finally:
            in_progress.remove(fullname)
        return None


_IMPORT_WATCH = pytest.StashKey[_ImportWatch]()


@pytest.fixture(autouse=True, scope="session")
def _loaded_o200k(pytestconfig: pytest.Config) -> Iterator[None]:
    """Warm the tokenizer only in real test runs, including on lazy import and reload."""
    # A cold vocabulary load may download data; never do this during collection or a setup plan.
    with ExitStack() as subscriptions:
        watch = pytestconfig.stash[_IMPORT_WATCH]
        watch.when_loaded(subscriptions, "mindroom.token_counting.families", lambda module: module.load_o200k())
        yield


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node: "WorkerController") -> None:
    """Give xdist workers a Postgres server owned by the controller."""
    from tests.support import postgres  # noqa: PLC0415

    # Workers can inherit a redirected TMPDIR, especially when xdist replaces a crashed worker.
    node.workerinput[_HOST_TEMP_ROOT_WORKER_KEY] = str(postgres._OWNER_PIPE_ROOT)
    postgres.configure_postgres_worker(node)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Release the shared Postgres server once every xdist worker has finished."""
    if (postgres := sys.modules.get("tests.support.postgres")) is not None:
        postgres.finish_postgres_session(session)


@pytest.fixture(scope="session")
def postgres_journal_url(worker_id: str, testrun_uid: str) -> Iterator[str]:
    """Start or reuse one glibc Postgres server for event-journal parity tests."""
    from tests.support import postgres  # noqa: PLC0415

    yield from postgres.postgres_journal_server(worker_id, testrun_uid)


def _parity_database(request: pytest.FixtureRequest, *, prefix: str) -> "ResolvedStoreDatabase":
    from mindroom.config.database import ResolvedStoreDatabase  # noqa: PLC0415

    if request.param == "sqlite":
        return ResolvedStoreDatabase(backend="sqlite")

    from tests.support.postgres import postgres_schema_target  # noqa: PLC0415

    return postgres_schema_target(request.getfixturevalue("postgres_journal_url"), prefix=prefix).store_database()


@pytest.fixture(params=("sqlite", "postgres"))
def conversation_database(request: pytest.FixtureRequest) -> "ResolvedStoreDatabase":
    """Use SQLite or a separate PostgreSQL schema per conversation parity case."""
    return _parity_database(request, prefix="session")


@pytest.fixture(params=("sqlite", "postgres"))
def workflow_database(request: pytest.FixtureRequest) -> "ResolvedStoreDatabase":
    """Use SQLite or a separate PostgreSQL schema per workflow parity case."""
    return _parity_database(request, prefix="workflow")


@pytest_asyncio.fixture(params=("sqlite", "postgres"), ids=("sqlite", "postgres"))
async def journal_database(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> AsyncGenerator[Callable[[], "EventJournalStore"]]:
    """Return an opener onto one empty database, per supported backend.

    Parametrized rather than duplicated so a rule can only be proven for one
    backend by also proving it for the other.

    An opener rather than a store, because a store is one process's connections
    and not the database itself. Whether two bots sharing a database can step on
    each other is a question only a second store over the same database can ask,
    and every store this hands out is closed when the test ends.
    """
    from mindroom.event_journal.store import EventJournalStore  # noqa: PLC0415

    backend = str(request.param)
    if backend == "sqlite":
        database_path = tmp_path / "event_journal.db"

        def connect() -> EventJournalStore:
            return EventJournalStore.open_sqlite(database_path)
    else:
        from tests.support import postgres  # noqa: PLC0415

        scoped_url = postgres.postgres_journal_schema_url(request.getfixturevalue("postgres_journal_url"))

        def connect() -> EventJournalStore:
            return EventJournalStore.open_postgres(scoped_url)

    opened: list[EventJournalStore] = []

    def opener() -> EventJournalStore:
        store = connect()
        opened.append(store)
        return store

    try:
        yield opener
    finally:
        for store in opened:
            await store.close()


@pytest.fixture
def journal_store(journal_database: Callable[[], "EventJournalStore"]) -> "EventJournalStore":
    """Return one open event-journal store per supported backend.

    Opening is synchronous and closing belongs to ``journal_database``, so this
    is a plain fixture. The store is still parametrized over both backends,
    because that comes from the fixture it asks for.
    """
    return journal_database()


@pytest.fixture
def thread_summary_baselines(monkeypatch: pytest.MonkeyPatch) -> "_ThreadSummaryBaselines":
    """Give the test its own process-wide thread-summary baselines and locks."""
    from tests.support import turn_inputs  # noqa: PLC0415

    return turn_inputs.fresh_thread_summary_baselines(monkeypatch)


def _cli_consoles() -> tuple["Console", ...]:
    from mindroom.cli import config, desktop, service  # noqa: PLC0415

    return (
        config.console,
        config._err_console,
        desktop._console,
        desktop._error_console,
        service._console,
        service._err_console,
    )


@pytest.fixture
def wide_cli_consoles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render the CLI's consoles at a width no output line with a temporary path reaches.

    `normalize_console_output` rejoins a line wrapped at a space without that space, so a temporary path in the middle
    of a line breaks the assertion at some path lengths. The CLI builds its consoles at import, which fixes a `COLUMNS`
    exported when pytest starts, and with `FORCE_COLOR` set the root conftest's dumb terminal makes Rich use 80 columns.
    Rich takes a pinned width and height before either.
    """
    for console in _cli_consoles():
        monkeypatch.setattr(console, "_width", 1000)
        monkeypatch.setattr(console, "_height", 25)


@pytest.fixture
def narrow_markup_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return a folder whose path Rich would read as markup and that passes 80 columns, with the CLI at 80 columns.

    On a console that reads the path as markup, `[work]` disappears and `[/x]` raises `MarkupError`.
    """
    directory = tmp_path / "[work]" / "[" / "x]" / ("a-folder-name-that-pushes-the-path-past-eighty-columns-" * 2)
    directory.mkdir(parents=True)
    for console in _cli_consoles():
        monkeypatch.setattr(console, "_width", 80)
    return directory


@pytest.fixture
def restored_builtin_tools() -> Iterator[None]:
    """Restore the built-in tools the test registers or replaces when it ends."""
    from tests.support import plugins as plugin_support  # noqa: PLC0415

    with plugin_support.preserved_builtin_tools():
        yield


@pytest.fixture(autouse=True)
def _restore_published_plugins() -> Iterator[None]:
    """Restore the published plugin generation and the installed plugin modules a test loads or publishes.

    The probe modules a test's plugins read go too.
    """
    plugins = sys.modules.get("mindroom.tool_system.plugins")
    plugin_imports = sys.modules.get("mindroom.tool_system.plugin_imports")
    registry = sys.modules.get("mindroom.tool_system.registry")
    published = plugins._PUBLISHED if plugins is not None else None
    root_packages = dict(plugins._ROOT_PACKAGES) if plugins is not None else {}
    module_cache = dict(plugin_imports.MODULE_IMPORT_CACHE) if plugin_imports is not None else {}
    manifest_cache = dict(plugin_imports.PLUGIN_CACHE) if plugin_imports is not None else {}
    modules = (
        {name: module for name, module in sys.modules.copy().items() if name.startswith(registry.PLUGIN_MODULE_PREFIX)}
        if registry is not None
        else {}
    )
    imported = set(sys.modules)
    yield
    if (plugins := sys.modules.get("mindroom.tool_system.plugins")) is not None:
        # The modules the test's package plugins loaded under their package names go too.
        test_packages = tuple(set(plugins._ROOT_PACKAGES) - root_packages.keys())
        if test_packages:
            for name in set(plugins._modules_named(test_packages)) - imported:
                del sys.modules[name]
        plugins._PUBLISHED = published if published is not None else plugins.PluginGeneration()
        plugins._PROCESS_STATE.clear()
        plugins._ROOT_PACKAGES.clear()
        plugins._ROOT_PACKAGES.update(root_packages)
    if (plugin_imports := sys.modules.get("mindroom.tool_system.plugin_imports")) is not None:
        plugin_imports.MODULE_IMPORT_CACHE.clear()
        plugin_imports.MODULE_IMPORT_CACHE.update(module_cache)
        plugin_imports.PLUGIN_CACHE.clear()
        plugin_imports.PLUGIN_CACHE.update(manifest_cache)
    prefixes: tuple[str, ...] = ()
    if (registry := sys.modules.get("mindroom.tool_system.registry")) is not None:
        prefixes = (registry.PLUGIN_MODULE_PREFIX, registry.CANDIDATE_PLUGIN_MODULE_PREFIX)
    if (plugin_support := sys.modules.get("tests.support.plugins")) is not None:
        prefixes += (plugin_support._TEST_PROBE_PREFIX,)
    if prefixes:
        for name in tuple(sys.modules):
            if name.startswith(prefixes) and name not in modules:
                del sys.modules[name]
    sys.modules.update(modules)


@pytest.fixture
def build_private_template_dir(tmp_path: Path) -> Callable[..., Path]:
    """Return a helper that creates a local private-instance template directory."""

    def _build(
        name: str = "private_template",
        *,
        files: dict[str, str] | None = None,
    ) -> Path:
        template_dir = tmp_path / name
        template_dir.mkdir(parents=True, exist_ok=True)
        template_files = files or {
            "SOUL.md": "Template soul.\n",
            "USER.md": "Template user.\n",
            "MEMORY.md": "# Memory\n",
            "memory/notes.md": "Private note.\n",
        }
        for relative_path, content in template_files.items():
            destination = template_dir / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")
        return template_dir

    return _build


@pytest.fixture
def test_ca_pem() -> str:
    """Return a valid test CA certificate in PEM format."""
    from tests import test_helpers  # noqa: PLC0415

    return test_helpers.make_test_ca_pem()


_AIORESPONSES_PATCHED = False


@pytest.fixture
def aioresponse_factory() -> type["aioresponses"]:
    """Create an aiohttp mock with a narrower lifetime than the whole test, when needed."""
    import aiohttp  # noqa: PLC0415
    import aioresponses.core as aioresponses_core  # noqa: PLC0415
    from aioresponses import aioresponses  # noqa: PLC0415

    global _AIORESPONSES_PATCHED
    if not _AIORESPONSES_PATCHED:
        # aioresponses 0.7.9 predates aiohttp 3.14: its fake responses lack the required stream_writer, and
        # their body stream has no parser for the flow control a body over 128 KiB starts. Remove this once
        # a release includes https://github.com/pnuckowski/aioresponses/pull/292.
        class _AioresponsesClientResponse(aiohttp.ClientResponse):
            def __init__(self, *args: object, **kwargs: object) -> None:
                kwargs.setdefault("stream_writer", SimpleNamespace(output_size=0))
                super().__init__(*args, **kwargs)

        original_stream_reader = aioresponses_core.stream_reader_factory

        def _aioresponses_stream_reader(loop: asyncio.AbstractEventLoop | None = None) -> aiohttp.StreamReader:
            reader = original_stream_reader(loop)
            reader._protocol._parser = MagicMock()
            reader._protocol._parser.feed_data.return_value = ([], False, b"")
            return reader

        aioresponses_core.ClientResponse = _AioresponsesClientResponse
        aioresponses_core.stream_reader_factory = _aioresponses_stream_reader
        _AIORESPONSES_PATCHED = True
    return aioresponses


@pytest_asyncio.fixture
async def aioresponse(aioresponse_factory: type["aioresponses"]) -> AsyncGenerator["aioresponses"]:
    """Mock aiohttp responses for the whole test."""
    with aioresponse_factory() as mock:
        yield mock


def _flush_queued_stderr_records() -> None:
    """Write the records `setup_logging` still holds for stderr, whose writer thread would add them later."""
    if sys.modules.get("mindroom.logging_config") is None:
        return
    for handler in logging.getLogger().handlers:
        # The log file's handler is left alone, so a test can stall it while reading stderr.
        if handler.name == "console":
            handler.flush()


def _flush_stderr_before_reads(
    capture: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[pytest.CaptureFixture[str]]:
    read = capture.readouterr

    def readouterr() -> "CaptureResult[str]":
        _flush_queued_stderr_records()
        return read()

    monkeypatch.setattr(capture, "readouterr", readouterr)
    yield capture
    # Before the capture closes, so the writer thread never writes into its closed buffer.
    _flush_queued_stderr_records()


@pytest.fixture
def capsys(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[pytest.CaptureFixture[str]]:
    """Capture stderr with every record logged before a read in that read."""
    yield from _flush_stderr_before_reads(capsys, monkeypatch)


@pytest.fixture
def capfd(
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[pytest.CaptureFixture[str]]:
    """Capture file descriptors with every record logged before a read in that read."""
    yield from _flush_stderr_before_reads(capfd, monkeypatch)


@pytest.fixture(autouse=True)
def _isolate_structlog_configuration(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> Generator[None]:
    """Silence incidental logs and prevent global logging configuration leaks."""
    structlog_config = structlog.get_config()
    _configure_quiet_structlog()
    # A headless run turns on library logging for the whole process, which would hide every later test's logs.
    if (logging_config := sys.modules.get("mindroom.logging_config")) is not None:
        logging_config._library_logging = False
    if request.node.path.name != "test_logging_config.py":
        monkeypatch.setattr(structlog, "configure", _configure_uncached_structlog)
    # `setup_logging` also sets the root level and handlers; a DEBUG root makes every later test on this worker
    # render and capture each debug record, which took team turns past the timeout.
    root_logger = logging.getLogger()
    root_handlers, root_level = root_logger.handlers[:], root_logger.level
    yield
    for handler in set(root_logger.handlers).difference(root_handlers):
        # Stops the writer threads of the handlers `setup_logging` added.
        if handler.name in {"console", "file"}:
            handler.close()
    root_logger.handlers[:] = root_handlers
    root_logger.setLevel(root_level)
    _STRUCTLOG_CONFIGURE(**structlog_config)
    if (logging_config := sys.modules.get("mindroom.logging_config")) is not None:
        logging_config._library_logging = False


@pytest.fixture(autouse=True)
def _isolate_desktop_home(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """Keep desktop helpers and their subprocesses away from the developer's extension install.

    Only ``test_desktop_*`` files get an isolated HOME; name new tests that start a hub accordingly.
    """
    name = request.node.path.name
    if not name.startswith("test_desktop_"):
        return
    if name == "test_desktop_extension_cdp_relay.py":
        if not os.environ.get("PLAYWRIGHT_BROWSERS_PATH"):
            # Resolve Playwright's default cache before HOME is isolated.
            if sys.platform == "darwin":
                cache = Path.home() / "Library" / "Caches"
            elif os.name == "nt":
                cache = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
            else:
                cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str((cache / "ms-playwright").absolute()))
        if "MINDROOM_TEST_BROWSER_EXECUTABLE" not in os.environ:
            from tests.desktop_extension_sim import find_chromium_binary  # noqa: PLC0415 - optional Playwright

            if browser := find_chromium_binary():
                monkeypatch.setenv("MINDROOM_TEST_BROWSER_EXECUTABLE", browser)
    monkeypatch.setenv("HOME", str(request.getfixturevalue("tmp_path")))


@pytest.fixture(autouse=True)
def _pin_matrix_homeserver(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep test runtime defaults isolated from shell-level runtime overrides.

    Tests use ':localhost' Matrix IDs and non-namespaced localparts unless they
    explicitly opt into a different runtime context.
    """
    monkeypatch.setenv("MATRIX_HOMESERVER", "http://localhost:8008")
    monkeypatch.delenv("MATRIX_SERVER_NAME", raising=False)
    monkeypatch.delenv("MINDROOM_NAMESPACE", raising=False)
    monkeypatch.delenv("MINDROOM_CONFIG_PATH", raising=False)
    monkeypatch.delenv("MINDROOM_STORAGE_PATH", raising=False)


@pytest.fixture
def real_shell_refusal() -> None:
    """Keep the real shell refusal check, including for modules first imported during the test."""


@contextmanager
def _isolate_loaded_module_state(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    attribute: str,
    initial: Callable[[], object],
) -> Iterator[None]:
    """Restore an existing module's state or reset a module that was first imported during the test."""
    module = sys.modules.get(module_name)
    if module is not None:
        monkeypatch.setattr(module, attribute, initial())
    yield
    if (current := sys.modules.get(module_name)) is not None and current is not module:
        setattr(current, attribute, initial())


@pytest.fixture(autouse=True)
def _reset_livekit_service_discovery(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Keep a LiveKit service URL one test discovered from answering a later test's discovery."""
    with _isolate_loaded_module_state(monkeypatch, "mindroom.matrix_rtc.focus", "_discovered_service_urls", dict):
        yield


@pytest.fixture(autouse=True)
def _withdraw_embedded_runtime_from_the_shared_api_app() -> Generator[None]:
    """Withdraw a runtime a test lent the shared dashboard app, so each test binds the runtime it needs."""
    yield
    api_main = sys.modules.get("mindroom.api.main")
    if api_main is None:
        return
    state = api_main.app.state
    embedded_state = getattr(state, "mindroom_app_state", None)
    if (
        getattr(state, "workflow_engine", None) is not None
        or getattr(state, "script_tool_broker", None) is not None
        or (
            embedded_state is not None
            and (
                embedded_state.embedded is not None
                or embedded_state.agent_cli_registry is not None
                or embedded_state.agent_cli_gateway
            )
        )
    ):
        api_main.unbind_embedded_runtime(api_main.app)


@pytest.fixture(autouse=True)
def _clear_shared_tls_context() -> Generator[None]:
    """Build the shared TLS context anew in each test, so a test that patches CA loading sees its patch."""
    if (tls_trust := sys.modules.get("mindroom.tls_trust")) is not None:
        tls_trust._shared_context.cache_clear()
        tls_trust._cached_httpx_context.cache_clear()
    yield
    if (tls_trust := sys.modules.get("mindroom.tls_trust")) is not None:
        tls_trust._shared_context.cache_clear()
        tls_trust._cached_httpx_context.cache_clear()


@pytest.fixture
def default_httpx_ca(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the default HTTPX pool even on hosts that export a custom CA store."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)


@pytest.fixture(autouse=True)
def _reset_active_mcp_server_manager(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Keep an orchestrator's process-wide MCP manager from leaking into later tests."""
    with _isolate_loaded_module_state(monkeypatch, "mindroom.mcp.toolkit", "_ACTIVE_MCP_SERVER_MANAGER", lambda: None):
        yield


@pytest.fixture(autouse=True)
def _reset_runtime_refresh_scheduler(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Keep a test's process-wide knowledge refresh scheduler, bound to its event loop, from leaking into later tests."""
    with _isolate_loaded_module_state(
        monkeypatch,
        "mindroom.knowledge.refresh_scheduler",
        "_runtime_scheduler",
        lambda: None,
    ):
        yield


@pytest.fixture(autouse=True)
def _restore_gil_switch_interval() -> Generator[None]:
    """Keep a primary started by one test from shortening the GIL switch interval for later tests."""
    interval = sys.getswitchinterval()
    yield
    sys.setswitchinterval(interval)


@pytest.fixture(autouse=True)
def _restore_gc_thresholds() -> Generator[None]:
    """Keep a runtime refreeze in one test from raising the full-collection threshold for later tests."""
    thresholds = gc.get_threshold()
    yield
    gc.set_threshold(*thresholds)


@pytest.fixture(autouse=True)
def _reopen_primary_worker_manager() -> Generator[None]:
    """Reopen the process-wide primary worker manager after a test runs a real shutdown."""
    yield
    if (runtime := sys.modules.get("mindroom.workers.runtime")) is not None and not (
        runtime._PRIMARY_WORKER_MANAGER_ACCEPTING_BUILDS
    ):
        runtime.reset_primary_worker_manager()


@pytest.fixture(autouse=True)
def _never_build_the_dashboard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep `mindroom run` from shelling out to a real frontend build.

    `ensure_frontend_dist_dir` builds `frontend/dist` with `bun install`, `tsc`
    and `vite build` whenever a source checkout has no dashboard assets, and
    every CLI test that invokes `run` reaches it because only
    `orchestrator.main` is mocked. In a checkout without `frontend/dist` the
    first such test in each xdist worker therefore starts a real multi-minute
    build and blows the suite's 60 s per-test timeout, while the rest of the
    workers race it into the same directory.

    The flag is production's own opt-out, and `RuntimePaths.env_value` reads
    only a captured `process_env`, so tests that pass their own snapshot --
    including the ones that cover the auto-build itself -- are unaffected.
    """
    monkeypatch.setenv("MINDROOM_AUTO_BUILD_FRONTEND", "0")


def _refuse_connection(request: httpx.Request) -> NoReturn:
    message = "network disabled in tests"
    raise httpx.ConnectError(message, request=request)


def _refuse_model_connection(request: httpx2.Request) -> NoReturn:
    """Refuse a model SDK's request as its httpx2 transport refuses an unreachable host."""
    message = "network disabled in tests"
    raise httpx2.ConnectError(message, request=request)


async def _offline_stock_avatar(url: str) -> bytes:
    _refuse_connection(httpx.Request("GET", url))


@pytest.fixture
def current_static_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer the static sandbox runner's health probe as a runner of this release, for tests that fake no runner."""
    from mindroom.workers.backends import static_runner  # noqa: PLC0415
    from mindroom.workers.compatibility import worker_health_payload  # noqa: PLC0415

    def current(runner_root: str) -> httpx.Response:
        return httpx.Response(
            200,
            json=asdict(worker_health_payload(mindroom_version="test")),
            request=httpx.Request("GET", f"{runner_root}/healthz"),
        )

    monkeypatch.setattr(static_runner, "_read_runner_health", current)


def _offline_sync_client(original: Callable[["OpenAIEmbedder"], "OpenAI"]) -> Callable[["OpenAIEmbedder"], "OpenAI"]:
    def offline(embedder: "OpenAIEmbedder") -> "OpenAI":
        if embedder.client is None:
            # Without retries, because the SDK would back off for seconds before reporting the refusal.
            embedder.client = original(embedder).with_options(
                http_client=httpx2.Client(transport=httpx2.MockTransport(_refuse_model_connection)),
                max_retries=0,
            )
        return embedder.client

    return offline


def _offline_async_client(
    original: Callable[["OpenAIEmbedder"], "AsyncOpenAI"],
) -> Callable[["OpenAIEmbedder"], "AsyncOpenAI"]:
    def offline(embedder: "OpenAIEmbedder") -> "AsyncOpenAI":
        if embedder.async_client is None:
            embedder.async_client = original(embedder).with_options(
                http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_refuse_model_connection)),
                max_retries=0,
            )
        return embedder.async_client

    return offline


@pytest.fixture
def real_embedder_clients() -> None:
    """Keep the OpenAI embedder SDK clients on their real transport, for tests that serve embeddings locally."""


_TEST_DEFAULT_ORIGINAL = "_mindroom_test_default_original"
_NO_TEST_DEFAULT = object()


def _patch_test_default[T: Callable[..., object]](
    patcher: pytest.MonkeyPatch,
    owner: object,
    attribute: str,
    build_default: Callable[[T], T],
    *,
    use_real: bool,
) -> None:
    """Unwrap only our own defaults so opt-outs keep reloaded functions and other patches."""
    current = getattr(owner, attribute)
    original = (
        current.__dict__.get(_TEST_DEFAULT_ORIGINAL, _NO_TEST_DEFAULT)
        if isinstance(current, FunctionType)
        else _NO_TEST_DEFAULT
    )
    if use_real:
        if original is not _NO_TEST_DEFAULT:
            patcher.setattr(owner, attribute, original)
        return
    if original is _NO_TEST_DEFAULT:
        original = current
    stub = build_default(original)
    setattr(stub, _TEST_DEFAULT_ORIGINAL, original)
    patcher.setattr(owner, attribute, stub)


def _patch_offline_openai_embedders(module: "ModuleType", patcher: pytest.MonkeyPatch, *, use_real: bool) -> None:
    """Build the real SDK clients on a transport that refuses requests without making a dial."""
    embedder_class = module.OpenAIEmbedder
    _patch_test_default(patcher, embedder_class, "_sdk_client", _offline_sync_client, use_real=use_real)
    _patch_test_default(patcher, embedder_class, "_async_sdk_client", _offline_async_client, use_real=use_real)


_OLLAMA_DEFAULT_PORT = 11434  # Kept in sync with OLLAMA_HOST_DEFAULT by test_conftest_imports.py.


def _dial_leaves_the_test(host: str, port: int) -> bool:
    """Return whether to refuse dialing ``host:port``.

    Refused: any host except localhost, ``*.localhost``, or a loopback or unspecified IP literal, plus port 11434,
    where a locally running Ollama listens, on every host. Hostnames are never resolved, so every other name is
    refused, and so are this machine's non-loopback addresses.
    """
    if host == "localhost" or host.endswith(".localhost"):
        local = True
    else:
        try:
            address = ipaddress.ip_address(host.strip("[]"))
        except ValueError:
            local = False
        else:
            local = address.is_loopback or address.is_unspecified
    # Test servers on other local ports stay reachable.
    return not local or port == _OLLAMA_DEFAULT_PORT


@dataclass
class _RefusedDial:
    """One refused dial, the thread that made it, and whether a test failure has named it."""

    address: str
    thread: str
    reported: bool = False


def _refuse_dial_off_the_test(
    host: str,
    port: int,
    connect_error: type[Exception],
    dials: list[_RefusedDial],
) -> None:
    if _dial_leaves_the_test(host, port):
        # httpcore passes IPv6 hosts unbracketed.
        address = f"[{host.strip('[]')}]:{port}" if ":" in host else f"{host}:{port}"
        dials.append(_RefusedDial(address, threading.current_thread().name))
        message = f"network disabled in tests: {address}"
        raise connect_error(message)


def _describe_dials(dials: Iterable[_RefusedDial]) -> str:
    return ", ".join(sorted({f"{dial.address} (thread {dial.thread})" for dial in dials}))


def _report_test_dials(dials: list[_RefusedDial], start: int, test_thread: str) -> str | None:
    """Mark the dials recorded from index ``start`` on as reported, and return the failure for their test."""
    made_during_test = dials[start:]
    if not made_during_test:
        return None
    for dial in made_during_test:
        dial.reported = True
    message = f"test tried to reach the network: {_describe_dials(made_during_test)}"
    if any(dial.thread != test_thread for dial in made_during_test):
        message += (
            f"; a dial from a thread other than the test's own ({test_thread})"
            " may come from an earlier test's background work"
        )
    return message


def _unreported_dials_failure(dials: list[_RefusedDial]) -> str | None:
    """Return the failure for dials no test reported, which were made between tests or after the last one."""
    unreported = [dial for dial in dials if not dial.reported]
    if not unreported:
        return None
    return (
        "background work tried to reach the network between tests or after the last test: "
        f"{_describe_dials(unreported)}"
    )


def _refusing_sync_connect[R](
    connect_tcp: Callable[..., R],
    connect_error: type[Exception],
    dials: list[_RefusedDial],
) -> Callable[..., R]:
    def refusing_connect_tcp(backend: object, host: str, port: int, *args: object, **kwargs: object) -> R:
        _refuse_dial_off_the_test(host, port, connect_error, dials)
        return connect_tcp(backend, host, port, *args, **kwargs)

    return refusing_connect_tcp


def _refusing_async_connect[R](
    connect_tcp: Callable[..., Awaitable[R]],
    connect_error: type[Exception],
    dials: list[_RefusedDial],
) -> Callable[..., Awaitable[R]]:
    async def refusing_connect_tcp(backend: object, host: str, port: int, *args: object, **kwargs: object) -> R:
        _refuse_dial_off_the_test(host, port, connect_error, dials)
        return await connect_tcp(backend, host, port, *args, **kwargs)

    return refusing_connect_tcp


@pytest.fixture(autouse=True, scope="session")
def _refused_dials() -> Generator[list[_RefusedDial]]:
    """Refuse every HTTP client dial that ``_dial_leaves_the_test`` rejects, for the whole session.

    The patch outlives each test so that a background thread or task finishing after its test is still refused.
    A dial no test reported, made between tests or after the last one, fails the session at teardown.
    """
    dials: list[_RefusedDial] = []
    with pytest.MonkeyPatch.context() as patcher:
        for core in (httpcore, httpcore2):
            patcher.setattr(
                core.SyncBackend,
                "connect_tcp",
                _refusing_sync_connect(core.SyncBackend.connect_tcp, core.ConnectError, dials),
            )
            patcher.setattr(
                core.AnyIOBackend,
                "connect_tcp",
                _refusing_async_connect(core.AnyIOBackend.connect_tcp, core.ConnectError, dials),
            )
        yield dials
    failure = _unreported_dials_failure(dials)
    if failure is not None:
        pytest.fail(failure, pytrace=False)


@pytest.fixture(autouse=True)
def _fail_tests_that_reach_the_network(_refused_dials: list[_RefusedDial]) -> Generator[None]:
    """Fail a test whose HTTP client made a dial that ``_dial_leaves_the_test`` rejects.

    The refusal surfaces as a connect error, which the code under test may swallow, so the attempt
    is recorded and checked here. This covers clients built on httpx and httpx2, which include the
    OpenAI, Anthropic, and Ollama SDKs. Raw sockets, aiohttp, and requests are not covered: google-genai's
    async path uses aiohttp, and tiktoken downloads its encodings through requests when its cache is cold.
    """
    start = len(_refused_dials)
    yield
    failure = _report_test_dials(_refused_dials, start, threading.current_thread().name)
    if failure is not None:
        pytest.fail(failure, pytrace=False)


def _configure_import_watch(config: pytest.Config) -> None:
    watch = _ImportWatch()
    config.stash[_IMPORT_WATCH] = watch
    sys.meta_path.insert(0, watch)
    patcher = pytest.MonkeyPatch()
    subscriptions = ExitStack()
    when_loaded = partial(watch.when_loaded, subscriptions)
    link_root: Path | None = None

    def cleanup() -> None:
        sys.meta_path.remove(watch)
        del config.stash[_IMPORT_WATCH]
        subscriptions.close()
        patcher.undo()
        if link_root is not None:
            shutil.rmtree(link_root, ignore_errors=True)

    def isolate_links(module: "ModuleType") -> None:
        nonlocal link_root
        if link_root is None:
            link_root = Path(tempfile.mkdtemp(prefix="mr-links-", dir="/tmp"))
        patcher.setattr(module, "_TMPDIR_LINK_ROOT", link_root)

    config.add_cleanup(cleanup)
    worker = re.fullmatch(r"gw(\d+)", os.environ.get("PYTEST_XDIST_WORKER", ""))
    worker_count = os.environ.get("PYTEST_XDIST_WORKER_COUNT")
    if worker is not None and worker_count is not None:
        when_loaded("mindroom.api.worker_services", _stride_worker_ports(patcher, int(worker[1]), int(worker_count)))
    when_loaded("mindroom.api.sandbox_exec", isolate_links)


def _stride_worker_ports(
    patcher: pytest.MonkeyPatch,
    offset: int,
    stride: int,
) -> Callable[["ModuleType"], None]:
    full: range | None = None

    def isolate(module: "ModuleType") -> None:
        nonlocal full
        if full is None:
            full = module._SERVICE_PORTS
        # An outer session may already have isolated these ports. Otherwise stride rather than partitioning
        # into blocks, so every worker gets ports below 13000 for the narrowed-range test.
        if full.step == 1:
            patcher.setattr(module, "_SERVICE_PORTS", range(full.start + offset, full.stop, stride))

    return isolate


def pytest_configure(config: pytest.Config) -> None:
    """Set session defaults before collection imports application code.

    With no credentials named, google-auth reads gcloud's application default credentials file and asks the GCE
    metadata server, and it refreshes tokens through ``requests``, which the network guard does not cover. An
    empty gcloud config directory, ``NO_GCE_CHECK``, and no inherited ``GOOGLE_APPLICATION_CREDENTIALS`` make a
    test that builds a Google client without credentials fail instead. The helper below also drops the inherited
    Google keys that MindRoom and google-genai read.
    This is a configure hook, not a fixture, because google-auth reads ``NO_GCE_CHECK`` once, when collection first
    imports ``google.auth.compute_engine``.
    Git also ignores the developer's global and system config, so commits in test repositories never sign or run
    template hooks.
    """
    host_temp_root = getattr(config, "workerinput", {}).get(_HOST_TEMP_ROOT_WORKER_KEY)
    if host_temp_root is not None:
        global _HOST_TEMP_ROOT
        _HOST_TEMP_ROOT = Path(host_temp_root)
        if (postgres := sys.modules.get("tests.support.postgres")) is not None:
            postgres._OWNER_PIPE_ROOT = _HOST_TEMP_ROOT
    gcloud_config = tempfile.mkdtemp(prefix="mindroom-test-gcloud-")
    config.add_cleanup(lambda: shutil.rmtree(gcloud_config, ignore_errors=True))
    hide_developer_google_credentials(os.environ, gcloud_config)
    os.environ["GIT_CONFIG_GLOBAL"] = os.devnull
    os.environ["GIT_CONFIG_NOSYSTEM"] = "1"
    log_config = structlog.get_config()
    config.add_cleanup(
        partial(_STRUCTLOG_CONFIGURE, **log_config) if structlog.is_configured() else structlog.reset_defaults,
    )
    _configure_quiet_structlog()
    _configure_import_watch(config)


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None, "Result[bool]"]:
    """Apply preventative defaults before fixture setup and undo them after the test's own patches."""
    if getattr(item.config.option, "setupplan", False):
        yield
        return
    watch = item.config.stash[_IMPORT_WATCH]
    fixturenames = set(getattr(item, "fixturenames", ()))
    parent_name = item.parent.name if item.parent is not None else ""
    patcher = pytest.MonkeyPatch()
    interrupted = False
    try:
        with ExitStack() as subscriptions:
            _watch_test_defaults(watch, subscriptions, patcher, fixturenames, parent_name)
            outcome = yield
            interrupted = outcome.exception is not None
    finally:
        try:
            if (subagents := sys.modules.get("mindroom.live_frames.subagents")) is not None:
                subagents._RELAY_OFF_UNTIL.clear()
            if (connectivity := sys.modules.get("mindroom.providers.pipeline.connectivity")) is not None:
                connectivity._homeserver_probes.clear()
        finally:
            if interrupted:
                # pytest can defer fixture teardown to sessionfinish. Undo only after its monkeypatch fixture.
                item.config.add_cleanup(patcher.undo)
            else:
                patcher.undo()


def _watch_test_defaults(
    watch: _ImportWatch,
    subscriptions: ExitStack,
    patcher: pytest.MonkeyPatch,
    fixturenames: set[str],
    parent_name: str,
) -> None:
    patch_when_loaded = partial(watch.when_loaded, subscriptions)

    async def no_live_frames(_homeserver_url: str) -> bool:
        return False

    def patch_subagent_frames(module: "ModuleType") -> None:
        module._RELAY_OFF_UNTIL.clear()
        patcher.setattr(module, "homeserver_relays_live_frames", no_live_frames)

    def build_allow_shell(_original: object) -> Callable[..., bool]:
        def allow_shell(*_args: object, **_kwargs: object) -> bool:
            return False

        return allow_shell

    def patch_shell(module: "ModuleType") -> None:
        _patch_test_default(
            patcher,
            module,
            "shell_refuses_commands",
            build_allow_shell,
            use_real="real_shell_refusal" in fixturenames,
        )

    def build_always_online(_original: object) -> Callable[..., Awaitable[bool]]:
        async def always_online(_url: str, _verify: object, _timeout_seconds: float) -> bool:
            return True

        return always_online

    def patch_connectivity(module: "ModuleType") -> None:
        module._homeserver_probes.clear()
        _patch_test_default(
            patcher,
            module,
            "_http_probe_homeserver",
            build_always_online,
            use_real="real_connectivity_probe" in fixturenames,
        )

    patch_when_loaded(
        "mindroom.streaming",
        lambda module: patcher.setattr(module, "homeserver_relays_live_frames", no_live_frames),
    )
    patch_when_loaded("mindroom.live_frames.subagents", patch_subagent_frames)
    patch_when_loaded(
        "mindroom.managed_avatars",
        lambda module: patcher.setattr(module, "_download_stock_avatar", _offline_stock_avatar),
    )
    patch_when_loaded("mindroom.providers.pipeline.connectivity", patch_connectivity)
    patch_when_loaded("mindroom.tools.shell", patch_shell)
    patch_when_loaded(
        "mindroom.embeddings.openai_embedder",
        partial(_patch_offline_openai_embedders, patcher=patcher, use_real="real_embedder_clients" in fixturenames),
    )
    _watch_authorization_defaults(
        patch_when_loaded,
        patcher,
        use_real="test_authorization" in parent_name or "enforce_turn_authorization" in fixturenames,
    )


def _watch_authorization_defaults(
    patch_when_loaded: Callable[[str, Callable[["ModuleType"], None]], None],
    patcher: pytest.MonkeyPatch,
    *,
    use_real: bool,
) -> None:
    def patch_reply_authorization(module: "ModuleType") -> None:
        def build_allow_reply(_original: object) -> Callable[..., "_ReplyAuthorizationDecision"]:
            def allow_reply(*_args: object, **_kwargs: object) -> "_ReplyAuthorizationDecision":
                return module._ReplyAuthorizationDecision.ALLOWED

            return allow_reply

        # Patch the decision, not the public check that other modules may bind on import.
        _patch_test_default(patcher, module, "_responder_reply_authorization", build_allow_reply, use_real=use_real)

    def build_allow_sender(_original: object) -> Callable[..., bool]:
        def allow_sender(*_args: object, **_kwargs: object) -> bool:
            return True

        return allow_sender

    def build_allow_target_room(_original: object) -> Callable[..., Awaitable[bool]]:
        async def allow_target_room(*_args: object, **_kwargs: object) -> bool:
            return True

        return allow_target_room

    def patch_turn_policy(module: "ModuleType") -> None:
        _patch_test_default(
            patcher,
            module.TurnPolicy,
            "can_reply_to_sender_in_room",
            build_allow_sender,
            use_real=use_real,
        )

    def patch_attachment_access(module: "ModuleType") -> None:
        _patch_test_default(patcher, module, "_requester_joined_status", build_allow_target_room, use_real=use_real)

    patch_when_loaded("mindroom.authorization", patch_reply_authorization)
    patch_when_loaded("mindroom.turn_policy", patch_turn_policy)
    patch_when_loaded("mindroom.custom_tools.attachment_helpers", patch_attachment_access)


def hide_developer_google_credentials(environ: MutableMapping[str, str], gcloud_config: str) -> None:
    """Point google-auth at an empty gcloud config, skip the GCE metadata server, and drop inherited Google keys.

    google-genai reads ``GOOGLE_API_KEY`` and ``GEMINI_API_KEY`` itself, and its async client uses aiohttp, which the
    network guard does not see either; MindRoom also reads ``GOOGLE_API_KEY_FILE``, and its Google Workspace tools sign
    in with ``GOOGLE_SERVICE_ACCOUNT_FILE`` and ``GOOGLE_DELEGATED_USER``.
    """
    environ["CLOUDSDK_CONFIG"] = gcloud_config
    environ["NO_GCE_CHECK"] = "true"
    for name in (
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_API_KEY",
        "GOOGLE_API_KEY_FILE",
        "GEMINI_API_KEY",
        "GOOGLE_SERVICE_ACCOUNT_FILE",
        "GOOGLE_DELEGATED_USER",
    ):
        environ.pop(name, None)


@pytest.fixture(autouse=True)
def _never_freeze_the_test_heap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep orchestrator initialization from freezing the pytest worker's heap.

    Cycles among frozen objects are never collected, so every test that
    initializes an orchestrator would pin its own fixtures, mocks, and
    orchestrator for the rest of the worker's life.
    `tests/test_heap_probe.py` covers the real freeze against a fake `gc`.
    """
    monkeypatch.setattr(gc, "freeze", lambda: None)


@pytest.fixture(autouse=True)
def _reset_runtime_paths() -> Generator[None]:
    """Restore process env and bound test runtime mappings after each test."""
    original_env = os.environ.copy()
    helpers = sys.modules.get("tests.runtime_fixture_helpers")
    original_bound_configs = dict(helpers._TEST_RUNTIME_PATHS_BY_CONFIG_ID) if helpers is not None else {}
    yield
    os.environ.clear()
    os.environ.update(original_env)
    if (helpers := sys.modules.get("tests.runtime_fixture_helpers")) is not None:
        helpers._TEST_RUNTIME_PATHS_BY_CONFIG_ID.clear()
        helpers._TEST_RUNTIME_PATHS_BY_CONFIG_ID.update(original_bound_configs)


@pytest.fixture(autouse=True)
def _isolate_tool_job_registrations(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Separate each test's pinned instances; tests still own shutdown of live resources."""
    with _isolate_loaded_module_state(monkeypatch, "mindroom.tool_jobs.instances", "_instances", dict):
        yield


@pytest.fixture
def real_connectivity_probe() -> None:
    """Keep provider connectivity probes on their real httpx client for tests that stub httpx directly."""


@pytest.fixture(autouse=True)
def _reset_model_media_capabilities(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Keep process-local learned media support isolated per test."""
    with (
        _isolate_loaded_module_state(monkeypatch, "mindroom.providers.pipeline.media", "_LEARNED_UNSUPPORTED", dict),
        _isolate_loaded_module_state(monkeypatch, "mindroom.providers.pipeline.webp", "LEARNED_WEBP_UNSUPPORTED", set),
    ):
        yield


@pytest.fixture(autouse=True)
def _reset_oversized_nonterminal_streaming_edit_rate_limit() -> Generator[None]:
    """Keep the process-global oversized streaming-edit cadence isolated per test, even when one fails."""
    if (module := sys.modules.get("mindroom.matrix.large_messages")) is not None:
        module._oversized_nonterminal_streaming_edit_next_allowed_at.clear()
    yield
    if (module := sys.modules.get("mindroom.matrix.large_messages")) is not None:
        module._oversized_nonterminal_streaming_edit_next_allowed_at.clear()


def _clear_matrix_tool_rate_limits() -> None:
    """Clear the sliding windows of already-imported Matrix tools."""
    if (module := sys.modules.get("mindroom.custom_tools.matrix_api")) is not None:
        with module.MatrixApiTools._rate_limit_lock:
            module.MatrixApiTools._recent_write_units.clear()
    if (module := sys.modules.get("mindroom.custom_tools.matrix_message")) is not None:
        with module.MatrixMessageTools._rate_limit_lock:
            module.MatrixMessageTools._recent_actions.clear()
    if (module := sys.modules.get("mindroom.custom_tools.matrix_room")) is not None:
        with module.MatrixRoomTools._rate_limit_lock:
            module.MatrixRoomTools._recent_actions.clear()
    if (module := sys.modules.get("mindroom.custom_tools.matrix_user_writes")) is not None:
        with module._RATE_LIMIT_LOCK:
            module._RECENT_WRITES.clear()
    if (module := sys.modules.get("mindroom.custom_tools.matrix_voice_message")) is not None:
        with module.MatrixVoiceMessageTools._rate_limit_lock:
            module.MatrixVoiceMessageTools._recent_actions.clear()


@pytest.fixture(autouse=True)
def _reset_matrix_tool_rate_limits() -> Generator[None]:
    """Keep the worker's Matrix tool rate limits isolated per test."""
    _clear_matrix_tool_rate_limits()
    yield
    _clear_matrix_tool_rate_limits()


@pytest.fixture(autouse=True)
def _reset_turn_claims() -> Generator[None]:
    """Give every test an empty claim registry: it is process-global, shared by every turn store of an agent."""
    if (module := sys.modules.get("mindroom.turn_store")) is not None:
        module._CLAIM_REGISTRIES.clear()
    yield
    if (module := sys.modules.get("mindroom.turn_store")) is not None:
        module._CLAIM_REGISTRIES.clear()


@pytest.fixture(autouse=True)
def _reset_approval_manager_runtime() -> Generator[None]:
    """Give every test a cold approval manager.

    The manager is module-global and outlives the test that initialized it. It
    holds Matrix transport hooks, including the approval-card store every
    inbound message consults to recover a click on a card this process has
    forgotten. A test that builds a bot without starting its runtime never sets
    those hooks, so it inherits whichever ones the previous test on this
    worker left behind -- and awaiting a previous test's mock raises inside a
    message callback nothing is watching, which surfaces as an unrelated test
    hanging until its timeout rather than as a failure here.
    """
    if (module := sys.modules.get("mindroom.approval.manager")) is not None:
        module._MANAGER = None
    yield
    if (module := sys.modules.get("mindroom.approval.manager")) is not None:
        module._MANAGER = None


@pytest.fixture(autouse=True)
def _reset_voice_transcript_locks() -> Generator[None]:
    """Keep the per-voice-message transcript locks, and their loop bindings, per test."""
    if (module := sys.modules.get("mindroom.voice.visible_voice_echo")) is not None:
        module._posting.clear()
    yield
    if (module := sys.modules.get("mindroom.voice.visible_voice_echo")) is not None:
        module._posting.clear()


@pytest.fixture
def enforce_turn_authorization() -> None:
    """Keep final TurnPolicy authorization active for tests that exercise it."""


@pytest.fixture
def commands_aimed_at_bot_under_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """Aim every command at the bot under test, whatever its entity.

    Whom a command is aimed at is `TurnPolicy.aims_command_at_me`'s own test; these tests are about what running one does.
    """
    from mindroom.turn_policy import TurnPolicy  # noqa: PLC0415

    monkeypatch.setattr(TurnPolicy, "aims_command_at_me", AsyncMock(return_value=True))


@pytest.fixture
def squad_probe() -> Iterator[type["ProbeToolkit"]]:
    """Register the probe toolkit the team suites' ``squad`` members offer, with cleared records, for the test."""
    from tests.team_turn_helpers import registered_probe  # noqa: PLC0415 - team test helpers are only needed here

    with registered_probe() as toolkit:
        yield toolkit


@pytest.fixture
def store(tmp_path: Path) -> "ConversationStore":
    """Open the conversation database ``code`` under ``tmp_path`` as production opens one, with every table."""
    from mindroom.history.types import HistoryScope  # noqa: PLC0415
    from mindroom.session_storage.agent_storage import create_state_storage  # noqa: PLC0415

    return create_state_storage("code", tmp_path, HistoryScope(kind="agent", scope_id="code"))


@pytest.fixture
def team_store(tmp_path: Path) -> "ConversationStore":
    """Open team ``crew``'s conversation database, named ``code`` as ``store``'s is, so tests query the same tables."""
    from mindroom.history.types import HistoryScope  # noqa: PLC0415
    from mindroom.session_storage.agent_storage import create_state_storage  # noqa: PLC0415

    return create_state_storage("code", tmp_path / "team", HistoryScope(kind="team", scope_id="crew"))


@pytest.fixture
def flock_access_modes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the access mode of every descriptor locked with flock, while still taking the real lock.

    NFS emulates flock with POSIX locks: a shared lock needs a readable descriptor and an exclusive
    lock a writable one, so lock descriptors must be opened read-write to work on NFS.
    """
    modes: list[int] = []
    real_flock = fcntl.flock

    def recording_flock(fd: int, operation: int) -> None:
        if operation != fcntl.LOCK_UN:
            modes.append(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE)
        real_flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", recording_flock)
    return modes
