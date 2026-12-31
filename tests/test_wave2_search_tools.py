"""Offline tests for native Wave 2 search toolkits (DDGS, BaiduSearch, Serper, and SerpApi)."""

from __future__ import annotations

import inspect
import json
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock
from urllib.parse import quote, quote_plus

import httpx
import pytest
import serpapi
from ddgs.exceptions import DDGSException, TimeoutException
from structlog.testing import capture_logs

from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_primary_runtime_paths, resolve_runtime_paths
from mindroom.credentials.manager import CredentialsManager
from mindroom.custom_tools import baidusearch as baidusearch_module
from mindroom.custom_tools import ddgs_search as ddgs_search_module
from mindroom.llm.request_context import bind_logging_config
from mindroom.tool_approval_grants import grant_operation
from mindroom.tool_system.authoring import Toolkit, tool_mark
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_schema import tool_description, tool_parameters
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tools.baidusearch import baidusearch_tools
from mindroom.tools.duckduckgo import duckduckgo_tools
from mindroom.tools.googlesearch import googlesearch_tools
from mindroom.tools.serpapi import serpapi_tools
from mindroom.tools.serper import serper_tools

if TYPE_CHECKING:
    from pathlib import Path


def _build_env_configured_tool(
    tmp_path: Path,
    tool_name: str,
    *,
    process_env: dict[str, str],
    overrides: dict[str, object] | None = None,
) -> Any:  # noqa: ANN401
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        process_env={"MINDROOM_NO_AUTO_INSTALL_TOOLS": "1", **process_env},
    )
    return get_tool_by_name(
        tool_name,
        runtime_paths,
        tools=builtin_tool_registry(),
        credentials_manager=CredentialsManager(tmp_path / "credentials"),
        tool_config_overrides=overrides,
        runs_in_worker=False,
        worker_target=None,
    )


@pytest.mark.parametrize(
    ("factory", "expected_name", "expected_functions"),
    [
        (duckduckgo_tools, "websearch", ["duckduckgo_search"]),
        (googlesearch_tools, "websearch", ["google_search"]),
        (baidusearch_tools, "baidusearch", ["baidu_search"]),
        (serper_tools, "serper_tools", ["serper"]),
        (serpapi_tools, "serpapi_tools", ["serpapi_search_google"]),
    ],
)
def test_wave2_search_toolkits_are_native_with_preserved_names_and_order(
    factory: Any,  # noqa: ANN401
    expected_name: str,
    expected_functions: list[str],
) -> None:
    """Each scoped factory returns a native Toolkit subclass with its preserved name and default function order."""
    tool_class = factory()
    toolkit = tool_class()

    assert issubclass(tool_class, Toolkit)
    assert toolkit.name == expected_name
    assert list(toolkit.functions) == expected_functions


def test_duckduckgo_and_googlesearch_share_one_ddgs_implementation() -> None:
    """DuckDuckGo and Google Search expose distinct function names over one shared DDGS implementation."""
    ddg_cls = duckduckgo_tools()
    google_cls = googlesearch_tools()

    assert ddg_cls._dispatch_search is google_cls._dispatch_search
    assert ddg_cls._run_search is google_cls._run_search
    assert list(ddg_cls().functions) == ["duckduckgo_search"]
    assert list(google_cls().functions) == ["google_search"]


def test_wave2_search_tools_preserve_derived_descriptions_and_schemas() -> None:
    """Native search tool methods preserve their descriptions and non-null optional schemas."""
    baidu_fn = baidusearch_tools()().functions["baidu_search"]
    baidu_mark = tool_mark(baidu_fn)
    assert ((baidu_mark.description if baidu_mark is not None else None) or tool_description(baidu_fn)) == (
        "Execute Baidu search and return results"
    )
    baidu_schema = tool_parameters(baidu_fn)
    assert baidu_schema["required"] == ["query"]
    assert set(baidu_schema["properties"]) == {"query", "max_results", "language"}

    serper = serper_tools()()
    schema = tool_parameters(serper.functions["serper"])
    assert schema["required"] == ["action"]
    assert schema["properties"]["action"]["enum"] == ["web", "news", "scholar", "scrape"]
    assert schema["properties"]["num_results"]["type"] == "integer"
    assert schema["properties"]["markdown"]["type"] == "boolean"

    serpapi_toolkit = serpapi_tools()(all=True)
    assert tool_parameters(serpapi_toolkit.functions["serpapi_search_google"])["required"] == ["query"]
    assert tool_parameters(serpapi_toolkit.functions["serpapi_search_youtube"])["required"] == ["query"]


def test_ddgs_search_tools_backends_options_and_modifier(monkeypatch: pytest.MonkeyPatch) -> None:
    """DDGS search forwards client config, backend choice, and one modifier for each query."""
    client_inits: list[dict[str, Any]] = []
    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeDDGS:
        def __init__(
            self,
            proxy: str | None = None,
            timeout: int | None = 5,
            *,
            verify: bool = True,
        ) -> None:
            client_inits.append({"proxy": proxy, "timeout": timeout, "verify": verify})

        def __enter__(self) -> FakeDDGS:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def text(self, **kwargs: Any) -> list[dict[str, str]]:  # noqa: ANN401
            calls.append(("text", kwargs))
            return [{"title": "Café", "href": "https://example.com"}]

        def news(self, **kwargs: Any) -> list[dict[str, str]]:  # noqa: ANN401
            calls.append(("news", kwargs))
            return [{"title": "Breaking", "url": "https://news.example.com"}]

    monkeypatch.setattr(ddgs_search_module, "DDGS", FakeDDGS)

    ddg = duckduckgo_tools()(
        modifier="site:example.com",
        fixed_max_results=3,
        proxy="http://proxy.internal:8080",
        timeout=25,
        verify_ssl=False,
        timelimit="w",
        region="us-en",
    )
    web_raw = ddg.duckduckgo_search("coffee", "web", max_results=9)
    news_raw = ddg.duckduckgo_search("coffee", "news", max_results=9)

    assert "Café" in web_raw
    assert json.loads(web_raw) == [{"title": "Café", "href": "https://example.com"}]
    assert json.loads(news_raw) == [{"title": "Breaking", "url": "https://news.example.com"}]

    ddg_custom = duckduckgo_tools()(backend="brave")
    ddg_custom.duckduckgo_search("rust", "web")

    google = googlesearch_tools()()
    google.google_search("python", "web", max_results=4)
    google.google_search("python", "news", max_results=2)

    assert client_inits[0] == {"proxy": "http://proxy.internal:8080", "timeout": 25, "verify": False}
    assert client_inits[-1] == {"proxy": None, "timeout": 10, "verify": True}
    assert calls == [
        (
            "text",
            {
                "query": "site:example.com coffee",
                "max_results": 3,
                "backend": "duckduckgo",
                "timelimit": "w",
                "region": "us-en",
            },
        ),
        (
            "news",
            {
                "query": "site:example.com coffee",
                "max_results": 3,
                "backend": "duckduckgo",
                "timelimit": "w",
                "region": "us-en",
            },
        ),
        ("text", {"query": "rust", "max_results": 5, "backend": "brave"}),
        ("text", {"query": "python", "max_results": 4, "backend": "google"}),
        ("news", {"query": "python", "max_results": 2, "backend": "google"}),
    ]

    google_cls: Any = googlesearch_tools()
    assert "backend" not in inspect.signature(google_cls).parameters
    with pytest.raises(TypeError, match="backend"):
        google_cls(backend="bing")


@pytest.mark.parametrize(("fixed_limit", "requested_limit"), [(0, 5), (None, 0), (None, -1)])
def test_search_tools_skip_the_sdk_for_nonpositive_limits(
    monkeypatch: pytest.MonkeyPatch,
    fixed_limit: int | None,
    requested_limit: int,
) -> None:
    """A nonpositive effective limit returns no results without touching either search SDK."""

    def unexpected_search(**_kwargs: object) -> None:
        pytest.fail("search SDK called with a nonpositive limit")

    monkeypatch.setattr(ddgs_search_module, "DDGS", unexpected_search)
    monkeypatch.setattr(baidusearch_module, "search", unexpected_search)
    ddg = duckduckgo_tools()(fixed_max_results=fixed_limit)
    baidu = baidusearch_tools()(fixed_max_results=fixed_limit)

    assert ddg.duckduckgo_search("coffee", "web", max_results=requested_limit) == "[]"
    assert ddg.duckduckgo_search("coffee", "news", max_results=requested_limit) == "[]"
    assert baidu.baidu_search("coffee", max_results=requested_limit) == "[]"


@pytest.mark.parametrize(
    "error",
    [DDGSException("Backend echoed invented-ddgs-query"), TimeoutException("Backend timed out")],
)
def test_ddgs_search_returns_structured_backend_errors(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    """Backend errors keep the same JSON shape and effective query for both tools."""
    sdk = MagicMock()
    sdk.__enter__.return_value.text.side_effect = error
    sdk.__enter__.return_value.news.side_effect = error
    monkeypatch.setattr(ddgs_search_module, "DDGS", lambda **_kwargs: sdk)
    ddg = duckduckgo_tools()(modifier="site:example.com")
    query = "invented-ddgs-query"
    effective = f"site:example.com {query}"
    expected = {"error": type(error).__name__, "message": str(error), "query": effective, "results": []}

    config = Config(agents={"fixture": AgentConfig(display_name="Fixture")})
    config.debug.log_llm_requests = True
    with agent_ai_policy_scope(config, "fixture"), bind_logging_config(lambda: config), capture_logs() as logs:
        assert json.loads(ddg.duckduckgo_search(query, "web")) == expected
        assert json.loads(ddg.duckduckgo_search(query, "news")) == expected

    assert query not in repr(logs)
    assert [log for log in logs if log["log_level"] == "error"] == [
        {
            "event": "DDGS search failed",
            "log_level": "error",
            "category": category,
            "backend": "duckduckgo",
            "error_type": type(error).__name__,
        }
        for category in ("text", "news")
    ]


def test_ddgs_search_tools_validation_and_toggles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both DDGS toolkits validate timelimit, require action, narrow schemas on toggles, and reject disabled actions."""
    calls: list[tuple[str, str]] = []

    class FakeDDGS:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> FakeDDGS:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def news(self, *, query: str, **_kwargs: object) -> list[dict[str, str]]:
            calls.append(("news", query))
            return [{"title": "Headline"}]

    monkeypatch.setattr(ddgs_search_module, "DDGS", FakeDDGS)

    for factory, fn_name in ((duckduckgo_tools, "duckduckgo_search"), (googlesearch_tools, "google_search")):
        tool_class = factory()
        with pytest.raises(ValueError, match="Invalid timelimit"):
            tool_class(timelimit="hour")

        news_only = tool_class(enable_search=False)
        assert list(news_only.functions) == [fn_name]
        offered_news = adapt_toolkit(news_only).functions[0]
        assert offered_news.parameters["properties"]["action"]["enum"] == ["news"]
        assert "action" in offered_news.parameters.get("required", [])
        assert "`web`" not in (offered_news.description or "")
        assert "`news`" in (offered_news.description or "")
        assert json.loads(getattr(news_only, fn_name)("ai", "news")) == [{"title": "Headline"}]
        disabled_payload = json.loads(getattr(news_only, fn_name)("ai", "web"))
        assert disabled_payload["error"] == "DisabledAction"

        web_only = tool_class(enable_news=False)
        offered_web = adapt_toolkit(web_only).functions[0]
        assert offered_web.parameters["properties"]["action"]["enum"] == ["web"]
        assert "action" in offered_web.parameters.get("required", [])
        assert "`news`" not in (offered_web.description or "")

        assert list(tool_class(enable_search=False, enable_news=False).functions) == []
    assert calls == [("news", "ai"), ("news", "ai")]


def test_baidusearch_formatting_language_normalization_and_empty_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """BaiduSearch formats results, normalizes languages safely, and handles None results."""
    seen: list[tuple[str, int]] = []

    def fake_search(*, keyword: str, num_results: int) -> list[dict[str, str]] | None:
        seen.append((keyword, num_results))
        if not keyword:
            return None
        return [
            {"title": "百度搜索结果", "url": "https://example.cn/1", "abstract": "Summary 1"},
            {"title": "Result 2"},
        ]

    monkeypatch.setattr(baidusearch_module, "search", fake_search)

    assert baidusearch_module._normalize_language("zh") == "zh"
    assert baidusearch_module._normalize_language("English") == "en"
    assert baidusearch_module._normalize_language("cmn") == "zh"
    assert baidusearch_module._normalize_language("not-a-language") == "zh"

    toolkit = baidusearch_tools()(fixed_max_results=3, fixed_language="English")
    raw = toolkit.baidu_search("python", max_results=10, language="fr")
    assert "百度搜索结果" in raw
    payload = json.loads(raw)

    assert payload == [
        {"title": "百度搜索结果", "url": "https://example.cn/1", "abstract": "Summary 1", "rank": "1"},
        {"title": "Result 2", "url": "", "abstract": "", "rank": "2"},
    ]
    assert json.loads(toolkit.baidu_search("")) == []
    assert seen == [("python", 3), ("", 3)]


def test_baidusearch_enable_flags_and_all() -> None:
    """BaiduSearchTools honors enable_baidu_search and the all override."""
    tool_class = baidusearch_tools()

    assert list(tool_class(enable_baidu_search=False).functions) == []
    assert list(tool_class(enable_baidu_search=False, all=True).functions) == ["baidu_search"]


def test_serper_all_endpoints_headers_payload_and_env_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Serper posts to all four endpoints over httpx with expected headers, payload, and metadata env fallback."""
    captured: list[tuple[str, dict[str, str], dict[str, Any], dict[str, Any]]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), dict(request.headers), body, dict(request.extensions["timeout"])))
        return httpx.Response(200, text=json.dumps({"endpoint": request.url.path, "received": body}))

    monkeypatch.setenv("SERPER_API_KEY", "host-env-must-not-leak")
    assert serper_tools()().api_key is None
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(httpx, "post", client.post)
        toolkit = _build_env_configured_tool(
            tmp_path,
            "serper",
            process_env={"SERPER_API_KEY": "serper-env-key"},
            overrides={"location": "nl", "language": "nl", "num_results": 7, "date_range": "qdr:w", "timeout": 15},
        )

        web = json.loads(toolkit.serper("web", query="python"))
        news = json.loads(toolkit.serper("news", query="ai", num_results=3))
        scholar = json.loads(toolkit.serper("scholar", query="transformers"))
        scraped = json.loads(toolkit.serper("scrape", url="https://example.com", markdown=True))

    assert web["endpoint"] == "/search"
    assert news["endpoint"] == "/news"
    assert scholar["endpoint"] == "/scholar"
    assert scraped["endpoint"] == "/"

    assert [url for url, _, _, _ in captured] == [
        "https://google.serper.dev/search",
        "https://google.serper.dev/news",
        "https://google.serper.dev/scholar",
        "https://scrape.serper.dev",
    ]
    for _, headers, _, timeout_ext in captured:
        assert headers["x-api-key"] == "serper-env-key"
        assert headers["content-type"] == "application/json"
        assert timeout_ext["read"] == 15

    assert [body for _, _, body, _ in captured] == [
        {"q": "python", "num": 7, "tbs": "qdr:w", "gl": "nl", "hl": "nl"},
        {"q": "ai", "num": 3, "tbs": "qdr:w", "gl": "nl", "hl": "nl"},
        {"q": "transformers", "num": 7, "tbs": "qdr:w", "gl": "nl", "hl": "nl"},
        {"url": "https://example.com", "includeMarkdown": True, "tbs": "qdr:w", "gl": "nl", "hl": "nl"},
    ]


def test_serper_error_paths_and_toggles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serper validates inputs, handles missing API keys and HTTP/JSON failures, and honors enable flags."""
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    no_key_toolkit = serper_tools()()

    assert json.loads(no_key_toolkit.serper("web", query="")) == {"error": "Please provide a query to search for"}
    assert json.loads(no_key_toolkit.serper("news", query="")) == {
        "error": "Please provide a query to search for news",
    }
    assert json.loads(no_key_toolkit.serper("scholar", query="")) == {
        "error": "Please provide a query to search for academic papers",
    }
    assert json.loads(no_key_toolkit.serper("scrape", url="")) == {"error": "Please provide a URL to scrape"}
    assert json.loads(no_key_toolkit.serper("web", query="python")) == {"error": "Please provide a Serper API key"}
    assert "cannot be used" in json.loads(no_key_toolkit.serper("web", query="q", markdown=True))["error"]
    assert "cannot be used" in json.loads(no_key_toolkit.serper("web", query="q", url="https://example.com"))["error"]
    assert (
        "cannot be used" in json.loads(no_key_toolkit.serper("scrape", url="https://example.com", query="q"))["error"]
    )
    assert (
        "cannot be used"
        in json.loads(no_key_toolkit.serper("scrape", url="https://example.com", num_results=5))["error"]
    )

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/news":
            return httpx.Response(500, text="server error")
        return httpx.Response(200, text="<html>not json</html>")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(httpx, "post", client.post)
        toolkit = serper_tools()(api_key="serper-key")

        assert "error" in json.loads(toolkit.serper("news", query="outage"))
        assert "error" in json.loads(toolkit.serper("web", query="bad-json"))

    tool_class = serper_tools()
    only_scrape = tool_class(enable_search=False, enable_search_news=False, enable_search_scholar=False)
    assert list(only_scrape.functions) == ["serper"]
    offered_scrape = adapt_toolkit(only_scrape).functions[0]
    assert offered_scrape.parameters["properties"]["action"]["enum"] == ["scrape"]
    assert set(offered_scrape.parameters["properties"]) == {"action", "url", "markdown"}
    assert "`web`" not in (offered_scrape.description or "")

    only_scholar = tool_class(enable_search=False, enable_search_news=False, enable_scrape_webpage=False)
    offered_scholar = adapt_toolkit(only_scholar).functions[0]
    assert offered_scholar.name == "serper"
    assert offered_scholar.parameters["properties"]["action"]["enum"] == ["scholar"]
    assert set(offered_scholar.parameters["properties"]) == {"action", "query", "num_results"}
    assert "action" in offered_scholar.parameters.get("required", [])
    assert "`web`" not in (offered_scholar.description or "")
    assert "`scrape`" not in (offered_scholar.description or "")
    assert "disabled" in json.loads(only_scholar.serper("web", query="q"))["error"].lower()
    assert json.loads(only_scholar.serper("scholar", query="")) == {
        "error": "Please provide a query to search for academic papers",
    }

    none_enabled = tool_class(
        enable_search=False,
        enable_search_news=False,
        enable_search_scholar=False,
        enable_scrape_webpage=False,
    )
    assert list(none_enabled.functions) == []

    all_enabled = tool_class(
        enable_search=False,
        enable_search_news=False,
        enable_search_scholar=False,
        enable_scrape_webpage=False,
        all=True,
    )
    assert list(all_enabled.functions) == ["serper"]


@pytest.mark.parametrize(
    ("outcome", "expected_error", "level", "log_fields"),
    [
        pytest.param(
            httpx.Response(400, json={"message": "Missing query parameter", "statusCode": 400}),
            "Serper API error (400): Missing query parameter",
            "warning",
            {"status_code": 400},
            id="bad-request",
        ),
        pytest.param(
            httpx.Response(401, json={"message": "Unauthorized. Key: serper-test-key", "statusCode": 401}),
            "Serper API error (401): Unauthorized. Key: [REDACTED]",
            "error",
            {"status_code": 401},
            id="unauthorized-with-key",
        ),
        pytest.param(
            httpx.Response(403, json={"message": "Unauthorized.", "statusCode": 403}),
            "Serper API error (403): Unauthorized.",
            "error",
            {"status_code": 403},
            id="forbidden",
        ),
        pytest.param(
            httpx.Response(500, text="server error"),
            "Serper API error (500)",
            "warning",
            {"status_code": 500},
            id="non-json-outage",
        ),
        pytest.param(
            httpx.ConnectError("Connection failed; key: serper-test-key"),
            "Serper request failed: ConnectError",
            "warning",
            {"event": "Serper API request failed", "error": "ConnectError"},
            id="transport-error",
        ),
        pytest.param(
            httpx.Response(200, text="<html>not json</html>"),
            "Serper request failed: JSONDecodeError",
            "error",
            {"error_type": "JSONDecodeError"},
            id="invalid-success-body",
        ),
    ],
)
def test_serper_http_error_logging(
    monkeypatch: pytest.MonkeyPatch,
    outcome: httpx.Response | httpx.ConnectError,
    expected_error: str,
    level: str,
    log_fields: dict[str, object],
) -> None:
    """Serper logs the request shape and safe error details, not the payload or traceback."""
    query = "invented-serper-query"

    def respond(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["q"] == query
        if isinstance(outcome, httpx.ConnectError):
            raise outcome
        return outcome

    toolkit = serper_tools()(api_key="serper-test-key")
    with httpx.Client(transport=httpx.MockTransport(respond)) as client, capture_logs() as logs:
        monkeypatch.setattr(httpx, "post", client.post)
        result = json.loads(toolkit.serper("web", query=query))

    assert result == {"error": expected_error}
    assert logs == [
        {
            "event": "Searching via Serper",
            "log_level": "debug",
            "endpoint": "search",
            "query_shape": {"chars": len(query), "lines": 1, "triple_backticks": 0, "ascii": True},
        },
        {"event": "Serper API error", "log_level": level, "endpoint": "search", **log_fields},
    ]


def test_serpapi_google_youtube_env_fallback_and_key_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SerpApi filters Google and YouTube results, handles metadata env fallback, and redacts API keys on error."""
    google_params: list[dict[str, Any]] = []
    youtube_params: list[dict[str, Any]] = []

    class FakeGoogleSearch:
        def __init__(self, params: dict[str, Any]) -> None:
            google_params.append(params)
            self._params = params

        def get_dict(self) -> dict[str, Any]:
            if self._params["q"] == "boom":
                key = self._params["api_key"]
                msg = (
                    f"Request failed: https://serpapi.com/search?api_key={key}"
                    f"&enc1={quote(key, safe='')}&enc2={quote_plus(key)}"
                )
                raise RuntimeError(msg)
            return {
                "organic_results": [{"title": "MindRoom"}],
                "knowledge_graph": {"title": "MindRoom"},
                "ignored_field": "drop me",
            }

    class FakeYoutubeSearch:
        def __init__(self, params: dict[str, Any]) -> None:
            youtube_params.append(params)

        def get_dict(self) -> dict[str, Any]:
            return {"video_results": [{"title": "Demo"}], "channel_results": [{"title": "Official"}]}

    monkeypatch.setattr(serpapi, "GoogleSearch", FakeGoogleSearch)
    monkeypatch.setattr(serpapi, "YoutubeSearch", FakeYoutubeSearch)
    monkeypatch.setenv("SERP_API_KEY", "host-env-must-not-leak")

    no_key = serpapi_tools()()
    assert no_key.api_key is None
    assert no_key.serpapi_search_google("mindroom") == "Please provide an API key"
    assert no_key.serpapi_search_youtube("mindroom") == "Please provide an API key"

    test_key = "serp key+1/2"
    toolkit = _build_env_configured_tool(
        tmp_path,
        "serpapi",
        process_env={"SERP_API_KEY": test_key},
        overrides={"enable_search_youtube": True},
    )

    assert toolkit.serpapi_search_google("") == "Please provide a query to search for"
    assert toolkit.serpapi_search_youtube("") == "Please provide a query to search for"

    google_result = json.loads(toolkit.serpapi_search_google("mindroom", num_results=5))
    assert google_result == {
        "search_results": [{"title": "MindRoom"}],
        "recipes_results": "",
        "shopping_results": "",
        "knowledge_graph": {"title": "MindRoom"},
        "related_questions": "",
    }
    youtube_result = json.loads(toolkit.serpapi_search_youtube("matrix"))
    assert youtube_result == {
        "video_results": [{"title": "Demo"}],
        "movie_results": "",
        "channel_results": [{"title": "Official"}],
    }

    error_text = toolkit.serpapi_search_google("boom")
    assert error_text.startswith("Error searching for the query boom:")
    assert test_key not in error_text
    assert quote(test_key, safe="") not in error_text
    assert quote_plus(test_key) not in error_text
    assert "[REDACTED]" in error_text

    assert google_params[0] == {"q": "mindroom", "num": 5, "api_key": test_key}
    assert youtube_params[0] == {"search_query": "matrix", "api_key": test_key}


def test_serpapi_enable_flags_and_all() -> None:
    """SerpApiTools defaults to Google only and honors YouTube and all switches."""
    tool_class = serpapi_tools()

    assert list(tool_class().functions) == ["serpapi_search_google"]
    assert list(tool_class(enable_search_youtube=True).functions) == ["serpapi_search_google", "serpapi_search_youtube"]
    assert list(tool_class(enable_search_google=False).functions) == []
    assert list(tool_class(enable_search_google=False, enable_search_youtube=False, all=True).functions) == [
        "serpapi_search_google",
        "serpapi_search_youtube",
    ]


def test_wave2_action_scoped_grants_and_fail_closed_migration(tmp_path: Path) -> None:
    """Wave 2 consolidated functions bind action-scoped grants and fail closed on retired approval/filter names."""
    registry = builtin_tool_registry()
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "researcher": {
                    "display_name": "Researcher",
                    "tools": ["calculator", "duckduckgo", "googlesearch", "serper", "youtube"],
                },
            },
        },
    )

    for toolkit_name, fn_name, first_action, second_action in (
        ("calculator", "calculate", "add", "factorial"),
        ("duckduckgo", "duckduckgo_search", "web", "news"),
        ("googlesearch", "google_search", "web", "news"),
        ("serper", "serper", "web", "scrape"),
        ("youtube", "youtube_video", "captions", "data"),
    ):
        op_a = grant_operation(config, fn_name, {"action": first_action}, tools=registry, toolkit_name=toolkit_name)
        op_b = grant_operation(config, fn_name, {"action": second_action}, tools=registry, toolkit_name=toolkit_name)
        assert op_a is not None
        assert op_b is not None
        assert op_a != op_b
        assert grant_operation(config, fn_name, {"query": "x"}, tools=registry, toolkit_name=toolkit_name) is None

    # Explicit required action binds timed approval grants for serper (both search and scrape).
    serper_news_op = grant_operation(
        config,
        "serper",
        {"query": "weather", "action": "news"},
        tools=registry,
        toolkit_name="serper",
    )
    assert serper_news_op is not None
    assert serper_news_op.mcp_tool_name == "news"

    scrape_op = grant_operation(
        config,
        "serper",
        {"action": "scrape", "url": "https://example.com"},
        tools=registry,
        toolkit_name="serper",
    )
    assert scrape_op is not None
    assert scrape_op.mcp_tool_name == "scrape"

    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    for toolkit, retired, replacement in (
        ("calculator", "multiply", "calculate"),
        ("duckduckgo", "web_search", "duckduckgo_search"),
        ("googlesearch", "search_news", "google_search"),
        ("serper", "search_scholar", "serper"),
        ("serper", "serper_search", "serper"),
        ("serper", "scrape_webpage", "serper"),
        ("youtube", "get_youtube_video_captions", "youtube_video"),
    ):
        with pytest.raises(ConfigRuntimeValidationError, match=replacement):
            validate_config_with_runtime(
                {
                    "models": {"default": {"provider": "openai", "id": "test-model"}},
                    "agents": {"researcher": {"display_name": "Researcher", "tools": [toolkit]}},
                    "tool_approval": {
                        "default": "auto_approve",
                        "rules": [{"match": retired, "action": "require_approval"}],
                    },
                },
                runtime_paths,
            )
        with pytest.raises(ConfigRuntimeValidationError, match=replacement) as exc_info:
            validate_config_with_runtime(
                {
                    "models": {"default": {"provider": "openai", "id": "test-model"}},
                    "agents": {
                        "researcher": {
                            "display_name": "Researcher",
                            "tools": [{toolkit: {"include_tools": [retired]}}],
                        },
                    },
                },
                runtime_paths,
            )
        override_error = str(exc_info.value)
        assert "tool_approval.rules" in override_error
        assert f"include_tools: [{replacement}]" not in override_error
        if toolkit == "calculator":
            assert "enable_*" not in override_error
            assert "no per-action allowlist filter" in override_error
        else:
            assert "enable_*" in override_error
