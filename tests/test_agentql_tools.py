"""AgentQL scoped credentials and extraction results at the real SDK/HTTP boundary."""

from __future__ import annotations

import importlib
import json
import os
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Barrier
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol, Self, cast
from unittest.mock import AsyncMock, Mock
from urllib.parse import urlsplit

import pytest
import requests
import requests.adapters
from playwright.sync_api._context_manager import PlaywrightContextManager

from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.manager import CredentialsManager, save_scoped_credentials
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, resolve_worker_target
from mindroom.tools.agentql import _ensure_agentql_playwright_stealth_compat, agentql_tools

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from mindroom.tool_system.authoring import Toolkit


_CUSTOM_QUERY = "{ title links[] { href label } metadata { count enabled missing } }"
_URL = "https://example.org/source"
_TF_STEALTH_INIT = "from playwright_stealth.stealth import StealthConfig, stealth_async, stealth_sync\n"
_V2_STEALTH_INIT = "from playwright_stealth.stealth import Stealth, ALL_EVASIONS_DISABLED_KWARGS\n"
_V2_STEALTH = "class Stealth: pass\nALL_EVASIONS_DISABLED_KWARGS = {'example': False}\n"


@pytest.fixture
def stealth_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Isolate real imports of the fixture package from the installed wheels."""

    def loaded_modules() -> list[str]:
        return [name for name in sys.modules if name == "playwright_stealth" or name.startswith("playwright_stealth.")]

    for name in loaded_modules():
        monkeypatch.delitem(sys.modules, name)
    package = tmp_path / "playwright_stealth"
    package.mkdir()
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        yield package
    finally:
        for name in loaded_modules():
            sys.modules.pop(name)


def _write_stealth_package(package: Path, init_source: str, stealth_source: str) -> None:
    (package / "__init__.py").write_text(init_source)
    (package / "stealth.py").write_text(stealth_source)
    importlib.invalidate_caches()


@pytest.mark.asyncio
async def test_agentql_recovers_tf_init_with_v2_stealth(stealth_package: Path) -> None:
    """Keep Crawl4AI's v2 exports and build working legacy helpers from the tf wheel's remaining files."""
    _write_stealth_package(stealth_package, _TF_STEALTH_INIT, _V2_STEALTH)
    (stealth_package / "core.py").write_text(
        "class BrowserType:\n"
        "    CHROME = 'chrome'\n"
        "class StealthConfig:\n"
        "    browser_type = BrowserType.CHROME\n"
        "    def enabled_scripts(self, properties):\n"
        "        return ['script one', 'script two']\n",
    )
    (stealth_package / "properties.py").write_text(
        "class Properties:\n"
        "    def __init__(self, browser_type):\n"
        "        self.browser_type = browser_type\n"
        "    def as_dict(self):\n"
        "        return {'header': {'User-Agent': self.browser_type}}\n",
    )

    _ensure_agentql_playwright_stealth_compat()
    package = importlib.import_module("playwright_stealth")

    assert package.stealth is importlib.import_module("playwright_stealth.stealth")
    assert package.Stealth is package.stealth.Stealth
    assert package.ALL_EVASIONS_DISABLED_KWARGS is package.stealth.ALL_EVASIONS_DISABLED_KWARGS
    assert package.StealthConfig is importlib.import_module("playwright_stealth.core").StealthConfig

    sync_page = Mock(spec=["set_extra_http_headers", "add_init_script"])
    async_page = SimpleNamespace(set_extra_http_headers=AsyncMock(), add_init_script=AsyncMock())
    package.stealth_sync(sync_page)
    await package.stealth_async(async_page, package.StealthConfig())

    sync_page.set_extra_http_headers.assert_called_once_with({"User-Agent": "chrome"})
    sync_page.add_init_script.assert_called_once_with("script one\nscript two")
    async_page.set_extra_http_headers.assert_awaited_once_with({"User-Agent": "chrome"})
    async_page.add_init_script.assert_awaited_once_with("script one\nscript two")


def test_agentql_recovers_v2_init_with_tf_stealth(stealth_package: Path) -> None:
    """Re-export the legacy API directly without importing core or properties."""
    _write_stealth_package(
        stealth_package,
        _V2_STEALTH_INIT,
        "class StealthConfig: pass\nasync def stealth_async(page): pass\ndef stealth_sync(page): pass\n",
    )

    _ensure_agentql_playwright_stealth_compat()
    package = importlib.import_module("playwright_stealth")

    assert package.StealthConfig is package.stealth.StealthConfig
    assert package.stealth_async is package.stealth.stealth_async
    assert package.stealth_sync is package.stealth.stealth_sync


def test_agentql_removes_recovered_package_when_tf_core_is_missing(stealth_package: Path) -> None:
    """Do not leave a half-initialized package behind when installing the legacy API fails."""
    _write_stealth_package(stealth_package, _TF_STEALTH_INIT, _V2_STEALTH)

    with pytest.raises(ImportError) as error:
        _ensure_agentql_playwright_stealth_compat()

    assert error.value.name == "playwright_stealth.core"
    assert "playwright_stealth" not in sys.modules


def test_agentql_does_not_recover_missing_stealth_dependency(stealth_package: Path) -> None:
    """Propagate a genuine missing dependency instead of treating it as a torn install."""
    _write_stealth_package(stealth_package, _TF_STEALTH_INIT, "import agentql_fixture_missing_dependency\n")

    with pytest.raises(ModuleNotFoundError) as error:
        _ensure_agentql_playwright_stealth_compat()

    assert error.value.name == "agentql_fixture_missing_dependency"
    assert "playwright_stealth" not in sys.modules
    assert "playwright_stealth.stealth" not in sys.modules


def test_agentql_does_not_recover_unrelated_stealth_import_error(stealth_package: Path) -> None:
    """Do not skip the initializer for a missing export unrelated to the wheel collision."""
    _write_stealth_package(stealth_package, "from playwright_stealth.stealth import unrelated_export\n", _V2_STEALTH)

    with pytest.raises(ImportError, match="cannot import name 'unrelated_export'"):
        _ensure_agentql_playwright_stealth_compat()

    assert "playwright_stealth" not in sys.modules


class _SDKConfig(Protocol):
    api_key: str | None


@dataclass
class _AgentQLBoundary:
    sdk_config: _SDKConfig
    config_path: Path
    requests: list[requests.PreparedRequest] = field(default_factory=list)
    observed_auth: list[tuple[str | None, str | None]] = field(default_factory=list)
    browsers: list[_Browser] = field(default_factory=list)
    launches: list[dict[str, object]] = field(default_factory=list)
    on_goto: Callable[[], None] | None = None
    barrier: Barrier | None = None
    custom_data: object = field(
        default_factory=lambda: {"title": "An extracted title", "links": [{"href": "https://example.org/value"}]},
    )
    status_code: int = 200
    timeout_error: bool = False
    api_host: str = "https://api.agentql.test"

    def respond(self, request: requests.PreparedRequest, **kwargs: object) -> requests.Response:
        """Retain requests' header/body building and the SDK's response/error handling."""
        self.requests.append(request)
        self.observed_auth.append((os.environ.get("AGENTQL_API_KEY"), self.sdk_config.api_key))
        assert request.method == "POST"
        assert request.url == f"{self.api_host}/api/v2/query-data"
        assert kwargs["timeout"] == 900
        assert isinstance(request.body, (str, bytes))
        body = json.loads(request.body)
        assert body["params"] == {"mode": "fast"}
        assert body["accessibility_tree"]["role"] == "document"
        assert body["request_origin"] == "sdk-playwright-python"
        if self.timeout_error:
            raise requests.exceptions.ReadTimeout
        data = (
            {"text_content": ["Alpha", "Alpha", " ", None, "Beta"]}
            if "text_content" in body["query"]
            else self.custom_data
        )
        response = requests.Response()
        response.status_code = self.status_code
        response.request = request
        response.headers["Content-Type"] = "application/json"
        response.headers["X-Request-ID"] = "test-request"
        response.encoding = "utf-8"
        payload = (
            {"response": data, "request_id": "test-request"}
            if self.status_code == 200
            else {"detail": "Synthetic service failure"}
        )
        response._content = json.dumps(payload).encode()
        return response


class _BrowserPage:
    """Minimal browser operations while the real SDK parses queries and builds its tree."""

    def __init__(self, boundary: _AgentQLBoundary) -> None:
        self.boundary = boundary
        self.url = ""
        self._impl_obj = SimpleNamespace()
        self.main_frame = SimpleNamespace(child_frames=[])

    def on(self, _event: str, _callback: object) -> None:
        pass

    def goto(self, url: str, **_kwargs: object) -> None:
        self.url = url
        if self.boundary.on_goto is not None:
            self.boundary.on_goto()
        if self.boundary.barrier is not None:
            self.boundary.barrier.wait(timeout=5)

    def evaluate(self, _script: str, arg: object = None) -> str | None:
        if arg is not None:
            return json.dumps({"tree": {"role": "document", "name": "Fixture page", "children": []}, "lastUsedId": 1})
        return None


class _Browser:
    def __init__(self, boundary: _AgentQLBoundary) -> None:
        self.boundary = boundary
        self.closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.closed = True

    def new_page(self) -> _BrowserPage:
        return _BrowserPage(self.boundary)


@pytest.fixture
def agentql_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _AgentQLBoundary:
    """Isolate SDK/file credentials, browser activity, and HTTP without replacing query dispatch."""
    agentql_tools()  # Use the real optional-import/Playwright-stealth compatibility boundary.
    sdk_config = importlib.import_module("agentql._core._config").config
    sdk_utils = importlib.import_module("agentql._core._utils")
    sdk_page = importlib.import_module("agentql.ext.playwright.sync_api.playwright_smart_locator").Page
    monkeypatch.setattr(sdk_config, "api_key", None)
    monkeypatch.delenv("AGENTQL_API_KEY", raising=False)
    # The SDK's own pages read the host from the process environment, MindRoom's from the `.env` beside `config.yaml`.
    monkeypatch.setenv("AGENTQL_API_HOST", "https://api.agentql.test")
    (tmp_path / ".env").write_text("AGENTQL_API_HOST=https://api.agentql.test\n")
    config_path = tmp_path / "sdk-config.ini"
    monkeypatch.setattr(sdk_utils, "CONFIG_FILE_PATH", config_path)
    monkeypatch.setattr(sdk_utils, "API_KEY_FILE_PATH_BEFORE_0_5_0", tmp_path / "absent-legacy.ini")
    boundary = _AgentQLBoundary(cast("_SDKConfig", sdk_config), config_path)

    def launch(*, headless: bool, **kwargs: object) -> _Browser:
        assert headless is False
        boundary.launches.append(kwargs)
        browser = _Browser(boundary)
        boundary.browsers.append(browser)
        return browser

    def enter(_context: object) -> SimpleNamespace:
        return SimpleNamespace(chromium=SimpleNamespace(launch=launch))

    def exit_context(_context: object, *_args: object) -> None:
        pass

    def page_ready(_page: object, **_kwargs: object) -> None:
        pass

    def send(_adapter: object, request: requests.PreparedRequest, **kwargs: object) -> requests.Response:
        return boundary.respond(request, **kwargs)

    monkeypatch.setattr(PlaywrightContextManager, "__enter__", enter)
    monkeypatch.setattr(PlaywrightContextManager, "__exit__", exit_context)
    monkeypatch.setattr(sdk_page, "wait_for_page_ready_state", page_ready)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    return boundary


def _tool(
    tmp_path: Path,
    stored_key: str | None = None,
    *,
    requester: str = "@alice:example.org",
    query: str = _CUSTOM_QUERY,
    process_env: dict[str, str] | None = None,
) -> Toolkit:
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_NO_AUTO_INSTALL_TOOLS": "1", **(process_env or {})},
    )
    credentials = CredentialsManager(tmp_path / "credentials")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="extractor",
        requester_id=requester,
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    worker_target = resolve_worker_target("user", "extractor", identity)
    if stored_key is not None:
        save_scoped_credentials(
            "agentql",
            {"api_key": stored_key},
            credentials_manager=credentials,
            worker_target=worker_target,
            primary_built_tool=True,
        )
    return get_tool_by_name(
        "agentql",
        runtime_paths,
        credentials_manager=credentials,
        tool_config_overrides={"agentql_query": query},
        worker_target=worker_target,
        runs_in_worker=False,
        tools=builtin_tool_registry(),
    )


@pytest.mark.parametrize("method", ["agentql_scrape_website", "agentql_custom_scrape_website"])
@pytest.mark.parametrize(
    ("stored_key", "env_key", "sdk_key", "file_key", "expected_key"),
    [
        pytest.param("scoped-key", None, None, None, "scoped-key", id="stored-only"),
        pytest.param(None, "env-key", None, None, "env-key", id="environment-control"),
        pytest.param("scoped-key", "env-key", "sdk-key", "file-key", "scoped-key", id="stored-wins-ambient"),
        pytest.param(None, "env-key", "sdk-key", "file-key", "env-key", id="environment-wins-sdk-config"),
        pytest.param("scoped-key", None, None, "file-key", "scoped-key", id="stored-wins-cli-file"),
    ],
)
def test_agentql_resolved_key_reaches_request_without_shared_auth_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agentql_boundary: _AgentQLBoundary,
    method: str,
    stored_key: str | None,
    env_key: str | None,
    sdk_key: str | None,
    file_key: str | None,
    expected_key: str,
) -> None:
    """Both tools send the resolved scoped key, even when unrelated SDK credentials exist."""
    if env_key is not None:
        monkeypatch.setenv("AGENTQL_API_KEY", env_key)
    monkeypatch.setattr(agentql_boundary.sdk_config, "api_key", sdk_key)
    file_text = f"[DEFAULT]\nagentql_api_key = {file_key}\n" if file_key is not None else None
    if file_text is not None:
        agentql_boundary.config_path.write_text(file_text)
    # The runtime's process environment is the one the SDK sees, which the boundary checks stays untouched.
    tool = _tool(tmp_path, stored_key, process_env={"AGENTQL_API_KEY": env_key} if env_key is not None else None)

    result = getattr(tool, method)(_URL)

    assert not result.startswith("Error")
    assert len(agentql_boundary.requests) == 1
    assert agentql_boundary.requests[0].headers["X-API-Key"] == expected_key
    assert agentql_boundary.observed_auth == [(env_key, sdk_key)]
    assert os.environ.get("AGENTQL_API_KEY") == env_key
    assert agentql_boundary.sdk_config.api_key == sdk_key
    if file_text is not None:
        assert agentql_boundary.config_path.read_text() == file_text
    else:
        assert not agentql_boundary.config_path.exists()
    assert all(browser.closed for browser in agentql_boundary.browsers)


@pytest.mark.parametrize("method", ["agentql_scrape_website", "agentql_custom_scrape_website"])
def test_agentql_reads_its_key_from_the_env_file_beside_config(
    tmp_path: Path,
    agentql_boundary: _AgentQLBoundary,
    method: str,
) -> None:
    """An `AGENTQL_API_KEY` only in the `.env` beside `config.yaml` is the key both tools send."""
    (tmp_path / ".env").write_text("AGENTQL_API_HOST=https://api.agentql.test\nAGENTQL_API_KEY=env-file-key\n")

    result = getattr(_tool(tmp_path), method)(_URL)

    assert [request.headers["X-API-Key"] for request in agentql_boundary.requests] == ["env-file-key"]
    assert not result.startswith("Error")
    assert agentql_boundary.observed_auth == [(None, None)]


def test_agentql_reads_no_key_from_outside_its_runtime_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agentql_boundary: _AgentQLBoundary,
) -> None:
    """A key only in the live process environment, outside the runtime's own, is not the toolkit's key."""
    monkeypatch.setenv("AGENTQL_API_KEY", "live-only-key")

    with pytest.raises(ValueError, match="AGENTQL_API_KEY not set"):
        _tool(tmp_path)

    assert agentql_boundary.requests == []


@pytest.mark.parametrize(
    ("env_file", "expected_host"),
    [
        pytest.param("AGENTQL_API_HOST=https://host.agentql.test\n", "https://host.agentql.test", id="api-host"),
        pytest.param(
            "AGENTQL_SERVER_URL=https://server.agentql.test\n",
            "https://server.agentql.test",
            id="server-url",
        ),
        pytest.param(
            "AGENTQL_API_HOST=https://host.agentql.test\nAGENTQL_SERVER_URL=https://server.agentql.test\n",
            "https://host.agentql.test",
            id="api-host-wins",
        ),
        pytest.param("", "https://api.agentql.com", id="sdk-default"),
    ],
)
def test_agentql_reads_its_host_from_the_env_file_beside_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agentql_boundary: _AgentQLBoundary,
    env_file: str,
    expected_host: str,
) -> None:
    """The AgentQL host settings in the `.env` beside `config.yaml` reach the query request, as the SDK orders them."""
    monkeypatch.delenv("AGENTQL_API_HOST")
    monkeypatch.delenv("AGENTQL_SERVER_URL", raising=False)
    (tmp_path / ".env").write_text(env_file)
    agentql_boundary.api_host = expected_host

    result = _tool(tmp_path, "scoped-key").agentql_scrape_website(_URL)

    assert [request.url for request in agentql_boundary.requests] == [f"{expected_host}/api/v2/query-data"]
    assert not result.startswith("Error")


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(
            {
                "title": "Unique extracted café title",
                "links": [{"href": "https://example.org/value", "label": "Visit here"}],
                "metadata": {"count": 0, "enabled": False, "missing": None},
            },
            id="nested-values",
        ),
        pytest.param(
            {"title": "", "links": [["first", "first"], [], {"nested": {"values": [1, 2, 1]}}]},
            id="nested-collections-preserve-order-and-duplicates",
        ),
        pytest.param({}, id="empty-object"),
    ],
)
def test_agentql_custom_scrape_preserves_extracted_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agentql_boundary: _AgentQLBoundary,
    data: dict[str, object],
) -> None:
    """Custom extraction returns structured values, including nested and empty data."""
    monkeypatch.setenv("AGENTQL_API_KEY", "matching-key")
    agentql_boundary.custom_data = data

    result = _tool(tmp_path, "matching-key").agentql_custom_scrape_website(_URL)

    assert json.loads(result) == data
    assert len(agentql_boundary.requests) == 1
    assert all(browser.closed for browser in agentql_boundary.browsers)


def test_agentql_independent_scoped_toolkits_keep_their_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agentql_boundary: _AgentQLBoundary,
) -> None:
    """Repeated calls across two requester stores cannot reuse the other store's key."""
    monkeypatch.setenv("AGENTQL_API_KEY", "ambient-env")
    monkeypatch.setattr(agentql_boundary.sdk_config, "api_key", "ambient-sdk")
    first = _tool(tmp_path, "alice-key", requester="@alice:example.org")
    second = _tool(tmp_path, "bob-key", requester="@bob:example.org")

    for tool in (first, second, first):
        assert not tool.agentql_scrape_website(_URL).startswith("Error")

    assert [request.headers["X-API-Key"] for request in agentql_boundary.requests] == [
        "alice-key",
        "bob-key",
        "alice-key",
    ]
    assert agentql_boundary.observed_auth == [("ambient-env", "ambient-sdk")] * 3


@pytest.mark.parametrize("method", ["agentql_scrape_website", "agentql_custom_scrape_website"])
def test_agentql_concurrent_scoped_calls_leave_unrelated_sdk_auth_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agentql_boundary: _AgentQLBoundary,
    method: str,
) -> None:
    """Overlapping tool and unrelated SDK queries retain three distinct auth owners."""
    monkeypatch.setenv("AGENTQL_API_KEY", "ambient-env")
    monkeypatch.setattr(agentql_boundary.sdk_config, "api_key", "ambient-sdk")
    first = _tool(tmp_path, "alice-key", requester="@alice:example.org")
    second = _tool(tmp_path, "bob-key", requester="@bob:example.org")
    agentql_boundary.barrier = Barrier(3)
    sdk = importlib.import_module("agentql")

    def unrelated_sdk_query() -> object:
        page = sdk.wrap(_BrowserPage(agentql_boundary))
        page.goto("https://example.org/unrelated")
        return page.query_data("{ text_content[] }")

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(getattr(first, method), "https://example.org/alice"),
            pool.submit(getattr(second, method), "https://example.org/bob"),
            pool.submit(unrelated_sdk_query),
        ]
        results = [future.result(timeout=10) for future in futures]

    assert all(not str(result).startswith("Error") for result in results)
    observed = {
        json.loads(cast("str | bytes", request.body))["metadata"]["url"]: request.headers["X-API-Key"]
        for request in agentql_boundary.requests
    }
    assert observed == {
        "https://example.org/alice": "alice-key",
        "https://example.org/bob": "bob-key",
        "https://example.org/unrelated": "ambient-sdk",
    }
    assert agentql_boundary.observed_auth == [("ambient-env", "ambient-sdk")] * 3
    assert os.environ["AGENTQL_API_KEY"] == "ambient-env"
    assert agentql_boundary.sdk_config.api_key == "ambient-sdk"
    assert all(browser.closed for browser in agentql_boundary.browsers)


@pytest.mark.parametrize("method", ["agentql_scrape_website", "agentql_custom_scrape_website"])
@pytest.mark.parametrize(
    ("status_code", "timeout_error", "error_name"),
    [(401, False, "APIKeyError"), (500, False, "AgentQLServerError"), (200, True, "AgentQLServerTimeoutError")],
)
def test_agentql_retains_sdk_query_errors_and_browser_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agentql_boundary: _AgentQLBoundary,
    method: str,
    status_code: int,
    timeout_error: bool,
    error_name: str,
) -> None:
    """Provider rejection and timeout remain SDK-classified extraction errors."""
    monkeypatch.setenv("AGENTQL_API_KEY", "matching-key")
    agentql_boundary.status_code = status_code
    agentql_boundary.timeout_error = timeout_error

    result = getattr(_tool(tmp_path, "matching-key"), method)(_URL)

    assert result.startswith("Error extracting text:")
    assert error_name in result
    assert len(agentql_boundary.requests) == 1
    assert all(browser.closed for browser in agentql_boundary.browsers)


def test_agentql_normal_scrape_retains_text_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agentql_boundary: _AgentQLBoundary,
) -> None:
    """The standard text query keeps its existing filtering and deduplication behavior."""
    monkeypatch.setenv("AGENTQL_API_KEY", "matching-key")

    result = _tool(tmp_path, "matching-key").agentql_scrape_website(_URL)

    assert set(result.split()) == {"Alpha", "Beta"}
    assert len(result.split()) == 2
    assert len(agentql_boundary.requests) == 1


@pytest.mark.parametrize("method", ["agentql_scrape_website", "agentql_custom_scrape_website"])
def test_agentql_empty_url_does_not_start_browser(
    tmp_path: Path,
    agentql_boundary: _AgentQLBoundary,
    method: str,
) -> None:
    """The existing URL guard avoids browser and provider work."""
    result = getattr(_tool(tmp_path, "scoped-key"), method)("")

    assert result == "No URL provided"
    assert agentql_boundary.browsers == []
    assert agentql_boundary.requests == []


@pytest.mark.parametrize("method", ["agentql_scrape_website", "agentql_custom_scrape_website"])
@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/hostname",
        "http://127.0.0.1:8765/api/config/raw",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/admin",
    ],
)
def test_agentql_rejects_unsafe_targets_before_starting_browser(
    tmp_path: Path,
    agentql_boundary: _AgentQLBoundary,
    method: str,
    url: str,
) -> None:
    """Local files and internal addresses are refused before any browser or provider work."""
    result = getattr(_tool(tmp_path, "scoped-key"), method)(url)

    assert result == "Error: URL is not allowed for server-side fetching"
    assert agentql_boundary.browsers == []
    assert agentql_boundary.requests == []


def _socks5_connect_status(proxy_url: str, port: int) -> int:
    """Ask a SOCKS5 proxy to connect to one loopback port and return its reply status."""
    proxy = urlsplit(proxy_url)
    assert proxy.hostname is not None
    assert proxy.port is not None
    with socket.create_connection((proxy.hostname, proxy.port), timeout=5) as connection:
        connection.sendall(b"\x05\x01\x00")
        assert connection.recv(2) == b"\x05\x00"
        connection.sendall(b"\x05\x01\x00\x01" + socket.inet_aton("127.0.0.1") + port.to_bytes(2, "big"))
        return connection.recv(10)[1]


def test_agentql_browser_connects_only_through_destination_relay(
    tmp_path: Path,
    agentql_boundary: _AgentQLBoundary,
) -> None:
    """Every browser connection, including redirects that page routes miss, is validated at dial time."""
    statuses: list[int] = []
    with socket.create_server(("127.0.0.1", 0)) as loopback_service:
        loopback_service.settimeout(0)

        def probe_loopback_through_browser_proxy() -> None:
            proxy = cast("dict[str, str]", agentql_boundary.launches[0]["proxy"])
            assert proxy["bypass"] == "<-loopback>"
            statuses.append(_socks5_connect_status(proxy["server"], loopback_service.getsockname()[1]))

        agentql_boundary.on_goto = probe_loopback_through_browser_proxy

        result = _tool(tmp_path, "scoped-key").agentql_scrape_website(_URL)

        with pytest.raises(BlockingIOError):
            loopback_service.accept()
    assert not result.startswith("Error")
    assert statuses == [2]


def test_agentql_missing_custom_query_does_not_start_browser(
    tmp_path: Path,
    agentql_boundary: _AgentQLBoundary,
) -> None:
    """The custom-query guard still runs before browser startup."""
    result = _tool(tmp_path, "scoped-key", query="").agentql_custom_scrape_website(_URL)

    assert result.startswith("Custom AgentQL query not provided.")
    assert agentql_boundary.browsers == []
    assert agentql_boundary.requests == []


def test_agentql_sdk_credentials_do_not_replace_missing_toolkit_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agentql_boundary: _AgentQLBoundary,
) -> None:
    """SDK-global or CLI keys alone must not bypass the toolkit constructor's key guard."""
    monkeypatch.setattr(agentql_boundary.sdk_config, "api_key", "sdk-key")
    agentql_boundary.config_path.write_text("[DEFAULT]\nagentql_api_key = file-key\n")

    with pytest.raises(ValueError, match="AGENTQL_API_KEY not set"):
        _tool(tmp_path)

    assert agentql_boundary.browsers == []
    assert agentql_boundary.requests == []


@pytest.mark.parametrize("method", ["agentql_scrape_website", "agentql_custom_scrape_website"])
@pytest.mark.parametrize("status_code", [301, 302, 303, 307, 308])
@pytest.mark.parametrize(
    "destination",
    [
        pytest.param("https://api.agentql.test/redirected", id="same-origin"),
        pytest.param("https://other.agentql.test/redirected", id="cross-origin"),
        pytest.param("http://api.agentql.test/redirected", id="https-downgrade"),
    ],
)
def test_agentql_redirect_does_not_forward_scoped_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agentql_boundary: _AgentQLBoundary,
    method: str,
    status_code: int,
    destination: str,
) -> None:
    """Reject redirect responses before Requests can send the scoped key elsewhere."""
    source = "https://api.agentql.test/api/v2/query-data"
    outbound: list[requests.PreparedRequest] = []

    def send(_adapter: object, request: requests.PreparedRequest, **kwargs: object) -> requests.Response:
        outbound.append(request)
        if request.url == source:
            response = agentql_boundary.respond(request, **kwargs)
            response.status_code = status_code
            response.headers["Location"] = destination
        else:
            assert request.url == destination
            response = requests.Response()
            response.status_code = 200
            response.request = request
            response.encoding = "utf-8"
            response.headers["Content-Type"] = "application/json"
            response._content = (
                b'{"request_id":"redirect-destination","response":{"text_content":["forwarded"],"title":"forwarded"}}'
            )
        response.url = request.url
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)

    result = getattr(_tool(tmp_path, "scoped-key"), method)(_URL)

    assert [request for request in outbound if request.url == destination] == []
    assert len(outbound) == 1
    assert outbound[0].url == source
    assert outbound[0].headers["X-API-Key"] == "scoped-key"
    assert result.startswith("Error extracting text:")
    assert "AgentQLServerError" in result
    assert "redirect" in result.lower()
    assert str(status_code) in result
    assert all(browser.closed for browser in agentql_boundary.browsers)


def test_agentql_malformed_success_retains_parse_error(
    monkeypatch: pytest.MonkeyPatch,
    agentql_boundary: _AgentQLBoundary,
) -> None:
    """Keep the SDK baseline while exposing the scoped response parsing failure."""
    monkeypatch.setattr(agentql_boundary.sdk_config, "api_key", "ambient-sdk")

    def send(_adapter: object, request: requests.PreparedRequest, **kwargs: object) -> requests.Response:
        response = agentql_boundary.respond(request, **kwargs)
        response._content = b"<html>provider returned HTML</html>"
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    sdk = importlib.import_module("agentql")
    agentql_module = importlib.import_module("mindroom.tools.agentql")
    legacy_page = sdk.wrap(_BrowserPage(agentql_boundary))
    legacy_page.goto(_URL)
    scoped_page = agentql_module._credentialed_page_for_service(
        _BrowserPage(agentql_boundary),
        api_host="https://api.agentql.test",
        api_key="scoped-key",
    )
    scoped_page.goto(_URL)

    with pytest.raises(sdk.AgentQLServerError) as legacy_error:
        legacy_page.query_data(_CUSTOM_QUERY)
    with pytest.raises(requests.exceptions.JSONDecodeError, match="Expecting value") as scoped_error:
        scoped_page.query_data(_CUSTOM_QUERY)

    assert isinstance(legacy_error.value.__cause__, requests.exceptions.JSONDecodeError)
    assert scoped_error.value.doc == "<html>provider returned HTML</html>"
    assert scoped_error.value.pos == 0
    assert [request.headers["X-API-Key"] for request in agentql_boundary.requests] == ["ambient-sdk", "scoped-key"]


@pytest.mark.parametrize("method", ["agentql_scrape_website", "agentql_custom_scrape_website"])
def test_agentql_malformed_success_exposes_parse_detail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agentql_boundary: _AgentQLBoundary,
    method: str,
) -> None:
    """A malformed successful provider response remains diagnosable to the tool caller."""

    def send(_adapter: object, request: requests.PreparedRequest, **kwargs: object) -> requests.Response:
        response = agentql_boundary.respond(request, **kwargs)
        response._content = b"<html>provider returned HTML</html>"
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)

    result = getattr(_tool(tmp_path, "scoped-key"), method)(_URL)

    assert result.startswith("Error extracting text:")
    assert "Expecting value" in result
    assert "line 1 column 1" in result
    assert "AgentQLServerError" not in result
    assert len(agentql_boundary.requests) == 1
    assert agentql_boundary.requests[0].headers["X-API-Key"] == "scoped-key"
    assert all(browser.closed for browser in agentql_boundary.browsers)
