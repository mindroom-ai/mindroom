"""Test configuration and fixtures for MindRoom tests."""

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
import zlib
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Generator,
    Iterable,
    Iterator,
    MutableMapping,
)
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NoReturn
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import urlsplit

import aiohttp
import aioresponses.core as aioresponses_core
import httpcore
import httpcore2
import httpx
import httpx2
import pytest
import pytest_asyncio
import structlog
from aioresponses import aioresponses
from openai import AsyncOpenAI, OpenAI
from structlog.testing import ReturnLoggerFactory
from structlog.typing import BindableLogger, Context, Processor, WrappedLogger

import mindroom.agent_cli.shell_access as agent_cli_shell_access_module
import mindroom.api.sandbox_exec as sandbox_exec_module
import mindroom.api.worker_services as worker_services_module
import mindroom.approval.manager as approval_manager_module
import mindroom.bot  # noqa: F401
import mindroom.cli.config as cli_config_module
import mindroom.cli.desktop as cli_desktop_module
import mindroom.cli.service as cli_service_module
import mindroom.custom_tools.todo as todo_tool_module
import mindroom.knowledge.refresh_scheduler as knowledge_refresh_scheduler_module
import mindroom.live_frames.subagents as subagent_frames_module
import mindroom.managed_avatars as managed_avatars_module
import mindroom.streaming as streaming_module
import mindroom.tls_trust as tls_trust_module
import mindroom.tool_jobs.instances as tool_jobs_instances
import mindroom.tools.shell as shell_tool_module
from mindroom import logging_config
from mindroom.authorization import _ReplyAuthorizationDecision
from mindroom.embeddings.openai_embedder import OpenAIEmbedder
from mindroom.history.types import (
    HistoryScope,
)
from mindroom.matrix.large_messages import _oversized_nonterminal_streaming_edit_next_allowed_at
from mindroom.mcp import toolkit as mcp_toolkit_module
from mindroom.model_defaults import OLLAMA_HOST_DEFAULT
from mindroom.providers.pipeline import connectivity as connectivity_pipeline
from mindroom.providers.pipeline import media as media_pipeline
from mindroom.providers.pipeline import webp as webp_pipeline
from mindroom.session_storage.agent_storage import create_state_storage
from mindroom.thread_summary.schedule import _ThreadSummaryBaselines
from mindroom.token_counting.families import load_o200k
from mindroom.tool_system import plugin_imports
from mindroom.tool_system import plugins as plugins_module
from mindroom.tool_system import registry as tool_registry_module
from mindroom.tools.shell import shell_refuses_commands as _real_shell_refuses_commands
from mindroom.turn_policy import TurnPolicy
from mindroom.turn_store import _CLAIM_REGISTRIES
from mindroom.voice import visible_voice_echo
from mindroom.workers import runtime as workers_runtime_module
from mindroom.workers.backends import static_runner as static_runner_module
from mindroom.workers.compatibility import worker_health_payload
from tests import test_helpers
from tests.runtime_fixture_helpers import (
    _TEST_RUNTIME_PATHS_BY_CONFIG_ID,
)
from tests.support import plugins as plugin_support
from tests.support import postgres, turn_inputs

if TYPE_CHECKING:
    from _pytest.capture import CaptureResult
    from xdist.workermanage import WorkerController

    from mindroom.event_journal.store import EventJournalStore
    from mindroom.session_storage.store import (
        ConversationStore,
    )
    from tests.team_turn_helpers import ProbeToolkit


# aioresponses 0.7.9 predates aiohttp 3.14: its fake responses lack the `stream_writer` aiohttp 3.14.4 requires, and
# their body stream has no parser for the flow control a body over 128 KiB starts. This mirrors the fix proposed
# upstream; remove it once a release includes https://github.com/pnuckowski/aioresponses/pull/292.
class _AioresponsesClientResponse(aiohttp.ClientResponse):
    def __init__(self, *args: object, **kwargs: object) -> None:
        kwargs.setdefault("stream_writer", SimpleNamespace(output_size=0))
        super().__init__(*args, **kwargs)


def _aioresponses_stream_reader(loop: asyncio.AbstractEventLoop | None = None) -> aiohttp.StreamReader:
    reader = _AIORESPONSES_STREAM_READER(loop)
    reader._protocol._parser = MagicMock()
    reader._protocol._parser.feed_data.return_value = ([], False, b"")
    return reader


_AIORESPONSES_STREAM_READER = aioresponses_core.stream_reader_factory
aioresponses_core.ClientResponse = _AioresponsesClientResponse
aioresponses_core.stream_reader_factory = _aioresponses_stream_reader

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


_configure_quiet_structlog()


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node: "WorkerController") -> None:
    """Give xdist workers a Postgres server owned by the controller."""
    postgres.configure_postgres_worker(node)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Release the shared Postgres server once every xdist worker has finished."""
    postgres.finish_postgres_session(session)


@pytest.fixture(scope="session")
def postgres_journal_url(worker_id: str, testrun_uid: str) -> Iterator[str]:
    """Start or reuse one glibc Postgres server for event-journal parity tests."""
    yield from postgres.postgres_journal_server(worker_id, testrun_uid)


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
def thread_summary_baselines(monkeypatch: pytest.MonkeyPatch) -> _ThreadSummaryBaselines:
    """Give the test its own process-wide thread-summary baselines and locks."""
    return turn_inputs.fresh_thread_summary_baselines(monkeypatch)


_CLI_CONSOLES = (
    cli_config_module.console,
    cli_config_module._err_console,
    cli_desktop_module._console,
    cli_desktop_module._error_console,
    cli_service_module._console,
    cli_service_module._err_console,
)


@pytest.fixture
def wide_cli_consoles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render the CLI's consoles at a width no output line with a temporary path reaches.

    `normalize_console_output` rejoins a line wrapped at a space without that space, so a temporary path in the middle
    of a line breaks the assertion at some path lengths. The CLI builds its consoles at import, which fixes a `COLUMNS`
    exported when pytest starts, and with `FORCE_COLOR` set the root conftest's dumb terminal makes Rich use 80 columns.
    Rich takes a pinned width and height before either.
    """
    for console in _CLI_CONSOLES:
        monkeypatch.setattr(console, "_width", 1000)
        monkeypatch.setattr(console, "_height", 25)


@pytest.fixture
def narrow_markup_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return a folder whose path Rich would read as markup and that passes 80 columns, with the CLI at 80 columns.

    On a console that reads the path as markup, `[work]` disappears and `[/x]` raises `MarkupError`.
    """
    directory = tmp_path / "[work]" / "[" / "x]" / ("a-folder-name-that-pushes-the-path-past-eighty-columns-" * 2)
    directory.mkdir(parents=True)
    for console in _CLI_CONSOLES:
        monkeypatch.setattr(console, "_width", 80)
    return directory


@pytest.fixture
def restored_builtin_tools() -> Iterator[None]:
    """Restore the built-in tools the test registers or replaces when it ends."""
    with plugin_support.preserved_builtin_tools():
        yield


@pytest.fixture(autouse=True)
def _restore_published_plugins() -> Iterator[None]:
    """Restore the published plugin generation and the installed plugin modules a test loads or publishes.

    The probe modules a test's plugins read go too.
    """
    published = plugins_module._PUBLISHED
    module_cache = dict(plugin_imports.MODULE_IMPORT_CACHE)
    manifest_cache = dict(plugin_imports.PLUGIN_CACHE)
    root_packages = dict(plugins_module._ROOT_PACKAGES)
    modules = {
        name: module
        for name, module in sys.modules.items()
        if name.startswith(tool_registry_module.PLUGIN_MODULE_PREFIX)
    }
    imported = set(sys.modules)
    yield
    # The modules the test's package plugins loaded under their package names go too.
    test_packages = tuple(set(plugins_module._ROOT_PACKAGES) - set(root_packages))
    for name in set(plugins_module._modules_named(test_packages)) - imported:
        del sys.modules[name]
    plugins_module._PUBLISHED = published
    plugins_module._PROCESS_STATE.clear()
    plugin_imports.MODULE_IMPORT_CACHE.clear()
    plugin_imports.MODULE_IMPORT_CACHE.update(module_cache)
    plugin_imports.PLUGIN_CACHE.clear()
    plugin_imports.PLUGIN_CACHE.update(manifest_cache)
    plugins_module._ROOT_PACKAGES.clear()
    plugins_module._ROOT_PACKAGES.update(root_packages)
    for name in [
        name
        for name in sys.modules
        if name.startswith(
            (
                tool_registry_module.PLUGIN_MODULE_PREFIX,
                tool_registry_module.CANDIDATE_PLUGIN_MODULE_PREFIX,
                plugin_support._TEST_PROBE_PREFIX,
            ),
        )
    ]:
        if name not in modules:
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
    return test_helpers.make_test_ca_pem()


@pytest_asyncio.fixture
async def aioresponse() -> AsyncGenerator[aioresponses]:
    """Async fixture for mocking HTTP responses in tests."""
    # Based on https://github.com/matrix-nio/matrix-nio/blob/main/tests/conftest_async.py
    with aioresponses() as m:
        yield m


def _flush_queued_stderr_records() -> None:
    """Write the records `setup_logging` still holds for stderr, whose writer thread would add them later."""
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
    _configure_quiet_structlog()
    # A headless run turns on library logging for the whole process, which would hide every later test's logs.
    monkeypatch.setattr(logging_config, "_library_logging", False)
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
    _configure_quiet_structlog()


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


@pytest.fixture(autouse=True)
def _homeserver_without_live_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep streams and sub-agent frames from asking a homeserver whether it relays live frames.

    A test that needs frames opts in.
    """

    async def no_live_frames(_homeserver_url: str) -> bool:
        return False

    monkeypatch.setattr(streaming_module, "homeserver_relays_live_frames", no_live_frames)
    monkeypatch.setattr(subagent_frames_module, "homeserver_relays_live_frames", no_live_frames)
    # The refused check above turns sub-agent frames off for a minute; each test starts with them on.
    monkeypatch.setattr(subagent_frames_module, "_RELAY_OFF_UNTIL", {})


@pytest.fixture(autouse=True)
def _shell_runs_without_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let shells in the test process run commands, and minimal mode use them, as `allow_shell_without_worker` does.

    A test of the refusal requests `real_shell_refusal`.
    """
    for module in (shell_tool_module, agent_cli_shell_access_module):
        monkeypatch.setattr(module, "shell_refuses_commands", lambda *_args, **_kwargs: False)


@pytest.fixture
def real_shell_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put the real `shell_refuses_commands` back where `_shell_runs_without_worker` replaced it."""
    for module in (shell_tool_module, agent_cli_shell_access_module):
        monkeypatch.setattr(module, "shell_refuses_commands", _real_shell_refuses_commands)


@pytest.fixture(autouse=True)
def _reset_livekit_service_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a LiveKit service URL one test discovered from answering a later test's discovery."""
    monkeypatch.setattr("mindroom.matrix_rtc.focus._discovered_service_urls", {})


@pytest.fixture(autouse=True, scope="session")
def _isolate_worker_service_ports() -> Generator[None]:
    """Give xdist workers disjoint service ports in their shared network namespace."""
    worker = re.fullmatch(r"gw(\d+)", os.environ.get("PYTEST_XDIST_WORKER", ""))
    worker_count = os.environ.get("PYTEST_XDIST_WORKER_COUNT")
    with pytest.MonkeyPatch.context() as patcher:
        if worker is not None and worker_count is not None:
            full = worker_services_module._SERVICE_PORTS
            # Stride so each worker also gets ports below 13000 for the narrowed-range test.
            ports = range(full.start + int(worker[1]), full.stop, int(worker_count))
            patcher.setattr(worker_services_module, "_SERVICE_PORTS", ports)
        yield


@pytest.fixture(autouse=True, scope="session")
def _loaded_o200k() -> None:
    """Load the token encoder once, so no test's estimates depend on how far its background load has come."""
    load_o200k()


@pytest.fixture(autouse=True)
def _withdraw_embedded_runtime_from_the_shared_api_app() -> Generator[None]:
    """Withdraw a runtime a test lent the shared dashboard app, so each test binds the runtime it needs."""
    yield
    api_main = sys.modules.get("mindroom.api.main")
    if api_main is not None:
        api_main.unbind_embedded_runtime(api_main.app)


@pytest.fixture(autouse=True)
def _clear_shared_tls_context() -> None:
    """Build the shared TLS context anew in each test, so a test that patches CA loading sees its patch."""
    tls_trust_module._shared_context.cache_clear()
    tls_trust_module._cached_httpx_context.cache_clear()


@pytest.fixture
def default_httpx_ca(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the default HTTPX pool even on hosts that export a custom CA store."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)


@pytest.fixture(autouse=True)
def _reset_active_mcp_server_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep an orchestrator's process-wide MCP manager from leaking into later tests."""
    monkeypatch.setattr(mcp_toolkit_module, "_ACTIVE_MCP_SERVER_MANAGER", None)


@pytest.fixture(autouse=True)
def _reset_runtime_refresh_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a test's process-wide knowledge refresh scheduler, bound to its event loop, from leaking into later tests."""
    monkeypatch.setattr(knowledge_refresh_scheduler_module, "_runtime_scheduler", None)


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
    if not workers_runtime_module._PRIMARY_WORKER_MANAGER_ACCEPTING_BUILDS:
        workers_runtime_module.reset_primary_worker_manager()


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


@pytest.fixture(autouse=True)
def _never_download_stock_avatars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep bot startup and room creation from fetching stock avatars over the network.

    Tests behave like an offline machine, which leaves entities without a stock avatar.
    `tests/test_managed_avatars.py` installs its own downloader to cover the real behavior.
    """

    async def offline(url: str) -> bytes:
        _refuse_connection(httpx.Request("GET", url))

    monkeypatch.setattr(managed_avatars_module, "_download_stock_avatar", offline)


@pytest.fixture
def current_static_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer the static sandbox runner's health probe as a runner of this release, for tests that fake no runner."""

    def current(runner_root: str) -> httpx.Response:
        return httpx.Response(
            200,
            json=asdict(worker_health_payload(mindroom_version="test")),
            request=httpx.Request("GET", f"{runner_root}/healthz"),
        )

    monkeypatch.setattr(static_runner_module, "_read_runner_health", current)


# Captured before any test patches them, so the offline clients below still start from the production ones.
_PRODUCTION_EMBEDDER_CLIENT = OpenAIEmbedder._sdk_client
_PRODUCTION_EMBEDDER_ACLIENT = OpenAIEmbedder._async_sdk_client


def _offline_sync_client(embedder: OpenAIEmbedder) -> OpenAI:
    if embedder.client is None:
        # Without retries, because the SDK would back off for seconds before reporting the refusal.
        embedder.client = _PRODUCTION_EMBEDDER_CLIENT(embedder).with_options(
            http_client=httpx2.Client(transport=httpx2.MockTransport(_refuse_model_connection)),
            max_retries=0,
        )
    return embedder.client


def _offline_async_client(embedder: OpenAIEmbedder) -> AsyncOpenAI:
    if embedder.async_client is None:
        embedder.async_client = _PRODUCTION_EMBEDDER_ACLIENT(embedder).with_options(
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_refuse_model_connection)),
            max_retries=0,
        )
    return embedder.async_client


@pytest.fixture
def real_embedder_clients() -> None:
    """Keep the OpenAI embedder SDK clients on their real transport, for tests that serve embeddings locally."""


@pytest.fixture(autouse=True)
def _offline_openai_embedders(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep OpenAI-compatible embedders from sending real embedding requests.

    The default config pairs mem0 memory with the OpenAI embedder, so any test that searches memory
    or probes embedder health builds one. Its requests would go to `OPENAI_BASE_URL` or
    api.openai.com with the keyless placeholder key. Here an embedder without an injected SDK client
    builds its clients the production way, then moves them onto a transport that fails every request
    the way an unreachable endpoint does. Those failures never reach httpcore, so the network guard
    does not report them: a test that uses such an embedder sees a down endpoint, as it would in
    production. Tests that need vectors inject a client or their own embedder.
    """
    if "real_embedder_clients" in request.fixturenames:
        return
    monkeypatch.setattr(OpenAIEmbedder, "_sdk_client", _offline_sync_client)
    monkeypatch.setattr(OpenAIEmbedder, "_async_sdk_client", _offline_async_client)


_OLLAMA_DEFAULT_PORT = urlsplit(OLLAMA_HOST_DEFAULT).port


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


def ci_shard_from_env() -> tuple[int, int] | None:
    """Read ``MINDROOM_TEST_SHARD="<index>/<total>"`` (1-based index, e.g. ``2/3``); unset runs every test file."""
    value = os.environ.get("MINDROOM_TEST_SHARD", "").strip()
    if not value:
        return None
    match = re.fullmatch(r"(\d+)/(\d+)", value)
    if match is None or not 1 <= int(match[1]) <= int(match[2]):
        msg = f"MINDROOM_TEST_SHARD must be '<index>/<total>' with 1 <= index <= total, got {value!r}"
        raise pytest.UsageError(msg)
    return int(match[1]), int(match[2])


def ci_shard_of_test_file(relative_path: str, total: int) -> int:
    """Return the 1-based CI shard of a test file, keyed by its repo-relative POSIX path so it never moves."""
    return zlib.crc32(relative_path.encode()) % total + 1


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Skip test files that belong to another CI shard before pytest imports them."""
    shard = ci_shard_from_env()
    if shard is None or not collection_path.name.startswith("test_") or collection_path.suffix != ".py":
        return None
    if not collection_path.is_relative_to(config.rootpath):
        return None
    relative_path = collection_path.relative_to(config.rootpath).as_posix()
    return True if ci_shard_of_test_file(relative_path, shard[1]) != shard[0] else None


def pytest_configure(config: pytest.Config) -> None:
    """Keep Google client libraries and Git from acting as the developer.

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
    ci_shard_from_env()  # Reject a malformed MINDROOM_TEST_SHARD before collection starts.
    gcloud_config = tempfile.mkdtemp(prefix="mindroom-test-gcloud-")
    config.add_cleanup(lambda: shutil.rmtree(gcloud_config, ignore_errors=True))
    hide_developer_google_credentials(os.environ, gcloud_config)
    os.environ["GIT_CONFIG_GLOBAL"] = os.devnull
    os.environ["GIT_CONFIG_NOSYSTEM"] = "1"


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


@pytest.fixture(scope="session")
def _worker_tmpdir_link_root() -> Generator[Path]:
    """Hold this session's worker TMPDIR links in one short directory removed at the end."""
    path = Path(tempfile.mkdtemp(prefix="mr-links-", dir="/tmp"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def _isolate_worker_tmpdir_links(monkeypatch: pytest.MonkeyPatch, _worker_tmpdir_link_root: Path) -> None:
    """Keep the worker TMPDIR links that tool subprocess envs create out of the machine's shared /tmp."""
    monkeypatch.setattr(sandbox_exec_module, "_TMPDIR_LINK_ROOT", _worker_tmpdir_link_root)


@pytest.fixture(autouse=True)
def _reset_runtime_paths() -> Generator[None]:
    """Restore process env and bound test runtime mappings after each test."""
    original_env = os.environ.copy()
    original_bound_configs = dict(_TEST_RUNTIME_PATHS_BY_CONFIG_ID)
    yield
    os.environ.clear()
    os.environ.update(original_env)
    _TEST_RUNTIME_PATHS_BY_CONFIG_ID.clear()
    _TEST_RUNTIME_PATHS_BY_CONFIG_ID.update(original_bound_configs)


@pytest.fixture(autouse=True)
def _isolate_tool_job_registrations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Separate each test's pinned instances; tests still own shutdown of live resources."""
    monkeypatch.setattr(tool_jobs_instances, "_instances", {})


@pytest.fixture
def real_connectivity_probe() -> None:
    """Keep provider connectivity probes on their real httpx client for tests that stub httpx directly."""


@pytest.fixture(autouse=True)
def _isolate_connectivity_probes(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[None]:
    """Keep provider connectivity probes online and isolated per test unless a test opts into the real probe."""
    connectivity_pipeline._homeserver_probes.clear()
    if "real_connectivity_probe" not in request.fixturenames:

        async def _always_online(_url: str, _verify: object, _timeout_seconds: float) -> bool:
            return True

        monkeypatch.setattr(connectivity_pipeline, "_http_probe_homeserver", _always_online)
    yield
    connectivity_pipeline._homeserver_probes.clear()


@pytest.fixture(autouse=True)
def _reset_model_media_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep process-local learned media support isolated per test."""
    monkeypatch.setattr(media_pipeline, "_LEARNED_UNSUPPORTED", {})
    monkeypatch.setattr(webp_pipeline, "LEARNED_WEBP_UNSUPPORTED", set())


@pytest.fixture(autouse=True)
def _reset_oversized_nonterminal_streaming_edit_rate_limit() -> Generator[None]:
    """Keep the process-global oversized streaming-edit cadence isolated per test, even when one fails."""
    _oversized_nonterminal_streaming_edit_next_allowed_at.clear()
    yield
    _oversized_nonterminal_streaming_edit_next_allowed_at.clear()


@pytest.fixture(autouse=True)
def _reset_turn_claims() -> Generator[None]:
    """Give every test an empty claim registry: it is process-global, shared by every turn store of an agent."""
    _CLAIM_REGISTRIES.clear()
    yield
    _CLAIM_REGISTRIES.clear()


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
    approval_manager_module._MANAGER = None
    yield
    approval_manager_module._MANAGER = None


@pytest.fixture(autouse=True)
def _reset_voice_transcript_locks() -> Generator[None]:
    """Keep the per-voice-message transcript locks, and their loop bindings, per test."""
    visible_voice_echo._posting.clear()
    yield
    visible_voice_echo._posting.clear()


@pytest.fixture(autouse=True)
def bypass_authorization(request: pytest.FixtureRequest) -> Generator[None]:
    """Bypass authorization checks in tests by default.

    This allows test users like @user:example.com to interact with agents
    without needing to be in the authorized_users list.

    Tests in test_authorization.py are excluded since they test authorization itself.
    """

    # These defaults never need call tracking. Plain stubs avoid creating six
    # MagicMocks (and their reference cycles) for every test in the suite.
    def allow_reply(*_args: object, **_kwargs: object) -> _ReplyAuthorizationDecision:
        return _ReplyAuthorizationDecision.ALLOWED

    def allow_sender(*_args: object, **_kwargs: object) -> bool:
        return True

    async def allow_target_room(*_args: object, **_kwargs: object) -> bool:
        return True

    # Don't bypass authorization for tests that are specifically testing it
    if "test_authorization" in request.node.parent.name:
        yield
    else:
        with ExitStack() as stack:
            if "enforce_turn_authorization" not in request.fixturenames:
                stack.enter_context(
                    patch(
                        "mindroom.authorization._responder_reply_authorization",
                        new=allow_reply,
                    ),
                )
                stack.enter_context(patch("mindroom.authorization.is_sender_allowed_for_responder", new=allow_sender))
                stack.enter_context(
                    patch(
                        "mindroom.turn_policy.TurnPolicy.can_reply_to_sender_in_room",
                        new=allow_sender,
                    ),
                )
                stack.enter_context(
                    patch("mindroom.approval.inbound.is_sender_allowed_for_responder", new=allow_sender),
                )
                stack.enter_context(
                    patch(
                        "mindroom.custom_tools.attachment_helpers.is_sender_allowed_for_responder",
                        new=allow_sender,
                    ),
                )
                stack.enter_context(
                    patch(
                        "mindroom.custom_tools.attachment_helpers._requester_joined_status",
                        new=allow_target_room,
                    ),
                )
                stack.enter_context(
                    patch("mindroom.delegation.lifecycle.is_sender_allowed_for_responder", new=allow_sender),
                )
                # The module is imported at collection, so it binds the real check before this bypass starts.
                stack.enter_context(
                    patch.object(todo_tool_module, "is_sender_allowed_for_responder", new=allow_sender),
                )
            yield


@pytest.fixture
def enforce_turn_authorization() -> None:
    """Keep final TurnPolicy authorization active for tests that exercise it."""


@pytest.fixture
def commands_aimed_at_bot_under_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """Aim every command at the bot under test, whatever its entity.

    Whom a command is aimed at is `TurnPolicy.aims_command_at_me`'s own test; these tests are about what running one does.
    """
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
    return create_state_storage("code", tmp_path, HistoryScope(kind="agent", scope_id="code"))


@pytest.fixture
def team_store(tmp_path: Path) -> "ConversationStore":
    """Open team ``crew``'s conversation database, named ``code`` as ``store``'s is, so tests query the same tables."""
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
