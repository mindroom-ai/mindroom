"""Offline tests for the native SearchApi toolkit (Google web and Google News results)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from mindroom.constants import resolve_primary_runtime_paths
from mindroom.credentials.manager import CredentialsManager
from mindroom.tool_system.declarations import is_ai_service_tool
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tools.searchapi import searchapi_tools

if TYPE_CHECKING:
    from pathlib import Path

_SEARCH_URL = "https://www.searchapi.io/api/v1/search"
_FAVICON = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAA"
_THUMBNAIL = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJ"


def _toolkit(**kwargs: Any) -> Any:  # noqa: ANN401
    return searchapi_tools()(api_key="sa-key", **kwargs)


def _response(status: int, body: object) -> httpx.Response:
    return httpx.Response(status, json=body, request=httpx.Request("GET", _SEARCH_URL))


def _success(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"search_metadata": {"status": "Success"}, "organic_results": rows}


def _row(position: int, **fields: Any) -> dict[str, Any]:  # noqa: ANN401
    return {
        "position": position,
        "title": f"Result {position}",
        "link": f"https://site{position}.example/page",
        "snippet": f"Snippet {position}",
        "domain": f"site{position}.example",
        "favicon": _FAVICON,
        "thumbnail": _THUMBNAIL,
        "displayed_link": f"https://site{position}.example › page",
        **fields,
    }


def test_registered_with_env_key_and_outside_the_ai_policy() -> None:
    """The toolkit registers one dispatcher, reads SEARCHAPI_API_KEY, and is not an AI service."""
    metadata = builtin_tool_registry().get("searchapi")
    assert metadata is not None
    assert metadata.function_names == ("searchapi",)
    assert metadata.function_action_toggles == {"searchapi": ("enable_search", "enable_search_news")}
    api_key = next(field for field in metadata.config_fields if field.name == "api_key")
    assert api_key.env == ("SEARCHAPI_API_KEY",)
    assert not is_ai_service_tool("searchapi", metadata)


def test_web_search_sends_bearer_key_and_keeps_only_text_fields() -> None:
    """Web search sends `engine=google` with a Bearer key and drops favicons, thumbnails, and extra fields."""
    body = _success([_row(1, date="Nov 5, 2026"), _row(2), "not-a-dict"])
    with patch("httpx.get", return_value=_response(200, body)) as get:
        text = _toolkit().searchapi("web", query=" python asyncio ")

    assert json.loads(text) == {
        "results": [
            {
                "position": 1,
                "title": "Result 1",
                "link": "https://site1.example/page",
                "snippet": "Snippet 1",
                "date": "Nov 5, 2026",
                "site": "site1.example",
            },
            {
                "position": 2,
                "title": "Result 2",
                "link": "https://site2.example/page",
                "snippet": "Snippet 2",
                "site": "site2.example",
            },
        ],
        "note": "Google returned 2 results, fewer than the 10 requested",
    }
    assert "data:image" not in text
    assert get.call_args.args == (_SEARCH_URL,)
    kwargs = get.call_args.kwargs
    assert kwargs["headers"]["Authorization"] == "Bearer sa-key"
    assert kwargs["params"] == {"engine": "google", "q": "python asyncio"}
    assert "num" not in kwargs["params"]
    assert kwargs["timeout"] == 30


def test_news_search_uses_the_news_engine_and_the_source_as_site() -> None:
    """News rows have no `domain`; the publisher `source` names the site, and redirect links stay as given."""
    row = {
        "position": 1,
        "title": "Headline",
        "link": "https://www.google.com/goto?url=opaque",
        "snippet": "Summary",
        "source": "The Example Times",
        "date": "17 hours ago",
        "favicon": _FAVICON,
        "thumbnail": _THUMBNAIL,
    }
    with patch("httpx.get", return_value=_response(200, _success([row]))) as get:
        text = _toolkit(num_results=1).searchapi("news", query="python")

    assert get.call_args.kwargs["params"]["engine"] == "google_news"
    assert json.loads(text) == {
        "results": [
            {
                "position": 1,
                "title": "Headline",
                "link": "https://www.google.com/goto?url=opaque",
                "snippet": "Summary",
                "date": "17 hours ago",
                "site": "The Example Times",
            },
        ],
    }
    assert "data:image" not in text


def test_rows_without_a_title_keep_the_link_and_rows_without_a_link_are_dropped() -> None:
    """A row with a link and no title uses the link as its title; a row without a link is skipped."""
    rows = [
        {"position": 1, "link": "https://a.example/", "domain": "a.example"},
        {"position": 2, "title": "No link", "snippet": "x"},
        {"position": 3, "title": "", "link": "https://c.example/", "date": 20261105},
    ]
    with patch("httpx.get", return_value=_response(200, _success(rows))):
        out = json.loads(_toolkit(num_results=3).searchapi("web", query="q"))

    assert out == {
        "results": [
            {"position": 1, "title": "https://a.example/", "link": "https://a.example/", "site": "a.example"},
            {"position": 3, "title": "https://c.example/", "link": "https://c.example/"},
        ],
        "note": "Google returned 2 results, fewer than the 3 requested",
    }


def test_num_results_trims_on_our_side_and_is_clamped() -> None:
    """The count is applied to the returned page, a call overrides the configured default, and 1 to 10 is enforced."""
    body = _success([_row(index) for index in range(1, 11)])
    with patch("httpx.get", return_value=_response(200, body)) as get:
        default = json.loads(_toolkit(num_results=3).searchapi("web", query="q"))
        overridden = json.loads(_toolkit(num_results=3).searchapi("web", query="q", num_results=5))
        clamped = json.loads(_toolkit(num_results=50).searchapi("web", query="q", num_results=0))

    assert [row["position"] for row in default["results"]] == [1, 2, 3]
    assert "note" not in default
    assert [row["position"] for row in overridden["results"]] == [1, 2, 3, 4, 5]
    assert [row["position"] for row in clamped["results"]] == [1]
    assert _toolkit(num_results=50).num_results == 10
    for call in get.call_args_list:
        assert "num" not in call.kwargs["params"]


def test_location_language_and_time_period_are_sent_from_the_configuration() -> None:
    """Configured `gl`, `hl`, and `time_period` reach the request, and a call's `time_period` wins."""
    with patch("httpx.get", return_value=_response(200, _success([]))) as get:
        toolkit = _toolkit(location="BR", language="pt-BR", time_period="last_month")
        toolkit.searchapi("web", query="q")
        assert get.call_args.kwargs["params"] == {
            "engine": "google",
            "q": "q",
            "gl": "br",
            "hl": "pt-br",
            "time_period": "last_month",
        }

        toolkit.searchapi("news", query="q", time_period="last_day")
        assert get.call_args.kwargs["params"]["time_period"] == "last_day"

        _toolkit().searchapi("web", query="q")
        assert get.call_args.kwargs["params"] == {"engine": "google", "q": "q"}


@pytest.mark.parametrize(
    ("language", "code"),
    [("en", "en"), ("en-GB", "en"), ("en_US", "en"), ("he", "iw"), ("pt_BR", "pt-br"), ("ZH", "zh-cn"), ("es-MX", "es")],
)
def test_language_is_mapped_to_a_code_searchapi_accepts(language: str, code: str) -> None:
    """Locale tags and a few ISO codes Google spells differently are mapped to the supported `hl` list."""
    with patch("httpx.get", return_value=_response(200, _success([]))) as get:
        _toolkit(language=language).searchapi("web", query="q")

    assert get.call_args.kwargs["params"]["hl"] == code


def test_unsupported_language_and_time_period_are_refused_before_any_request() -> None:
    """A language or time period SearchApi would reject fails with the setting to fix, not a silent search."""
    with patch("httpx.get") as get:
        language = _toolkit(language="xx-YY").searchapi("web", query="q")
        period = _toolkit().searchapi("web", query="q", time_period="qdr:w")
        configured = _toolkit(time_period="yesterday").searchapi("web", query="q")

    get.assert_not_called()
    assert language.startswith("Error: SearchApi does not support the configured language 'xx-YY'")
    assert period == "Error: time_period must be one of last_hour, last_day, last_week, last_month, last_year"
    assert configured == period


def test_search_needs_a_query() -> None:
    """An empty query fails before any request."""
    with patch("httpx.get") as get:
        assert _toolkit().searchapi("web", query="  ").startswith("Error:")
        assert _toolkit().searchapi("news").startswith("Error:")
    get.assert_not_called()


@pytest.mark.parametrize(
    "body",
    [
        {"search_metadata": {"status": "Success"}, "error": "Google didn't return any results."},
        {"search_metadata": {"status": "Success"}},
    ],
)
def test_a_search_that_found_nothing_is_an_empty_result_not_an_error(body: dict[str, Any]) -> None:
    """Google's no-results answer, with or without its message, comes back as an empty list."""
    with patch("httpx.get", return_value=_response(200, body)):
        assert json.loads(_toolkit().searchapi("web", query="q")) == {"results": []}


def test_other_errors_on_a_200_are_failures_with_the_key_redacted() -> None:
    """Any other `error` in a 200 body is reported as an error and never repeats the key."""
    body = {"search_metadata": {"status": "Error"}, "error": "Engine is temporarily unavailable"}
    with patch("httpx.get", return_value=_response(200, body)):
        out = _toolkit().searchapi("web", query="q")

    assert out == "Error: SearchApi returned an error: Engine is temporarily unavailable"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"search_metadata": {"status": "Queued"}},
        {"search_metadata": {"status": "Success"}, "organic_results": "x"},
        {"search_metadata": {"status": "Success"}, "organic_results": None, "error": ""},
        [],
    ],
)
def test_malformed_results_are_an_error_not_an_empty_answer(body: object) -> None:
    """A 200 body without a results list and without Google's no-results status is reported."""
    with patch("httpx.get", return_value=_response(200, body)):
        assert _toolkit().searchapi("web", query="q") == "Error: SearchApi returned an unexpected response"


def test_non_json_body_is_reported() -> None:
    """A 200 response that is not JSON becomes a plain error."""
    response = MagicMock(status_code=200)
    response.json.side_effect = ValueError("bad")
    with patch("httpx.get", return_value=response):
        assert _toolkit().searchapi("web", query="q") == "Error: SearchApi returned a response that is not JSON"


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (401, "Error: SearchApi rejected the API key (HTTP 401)"),
        (402, "Error: the SearchApi account has no credits left (HTTP 402)"),
        (429, "Error: SearchApi rate limit reached, try again later (HTTP 429)"),
        (400, "Error: SearchApi API error (400): Unsupported value `xx` in hl parameter. [REDACTED]"),
        (503, "Error: SearchApi API error (503)"),
    ],
)
def test_http_errors_become_plain_messages(status: int, message: str) -> None:
    """HTTP failures become fixed messages, a 400 keeps SearchApi's reason, and the key is never echoed."""
    body = {"error": "Unsupported value `xx` in hl parameter. sa-key"} if status in {400, 401} else "down"
    with patch("httpx.get", return_value=_response(status, body)):
        out = _toolkit().searchapi("web", query="q")

    assert out == message
    assert "sa-key" not in out


@pytest.mark.parametrize("key", ["sa-se\ncret", "sa-se\r\nX: cret", "sa-se\x07cret", "sa-se€cret"])
def test_bad_key_is_refused_without_sending_or_echoing_it(key: str) -> None:
    """A key httpx would reject is refused before sending, without quoting it."""
    with patch("httpx.get") as get:
        out = searchapi_tools()(api_key=key).searchapi("web", query="q")

    get.assert_not_called()
    assert out == "Error: the SearchApi API key contains characters that are not allowed"


def test_missing_key_is_explained() -> None:
    """A missing key names the environment variable instead of calling the API."""
    with patch("httpx.get") as get:
        out = searchapi_tools()().searchapi("web", query="q")

    get.assert_not_called()
    assert out == "Error: set a SearchApi API key (SEARCHAPI_API_KEY) for this tool"


def test_transport_errors_do_not_quote_the_exception() -> None:
    """Transport errors report only their type, and timeouts their limit."""
    with patch("httpx.get", side_effect=httpx.ConnectError("Authorization: Bearer sa-key")):
        out = _toolkit().searchapi("web", query="q")
    assert out == "Error: SearchApi request failed: ConnectError"

    with patch("httpx.get", side_effect=httpx.ReadTimeout("slow")):
        out = _toolkit(timeout=5).searchapi("web", query="q")
    assert out == "Error: SearchApi did not answer within 5 seconds"
    assert _toolkit(timeout=1).timeout == 5


def test_action_toggles_narrow_the_offered_schema() -> None:
    """enable_search_news=False offers only the web action; disabling both offers nothing; `all` restores both."""
    tool_class = searchapi_tools()
    only_web = tool_class(api_key="k", enable_search_news=False)
    offered = adapt_toolkit(only_web).functions[0]
    assert offered.name == "searchapi"
    assert offered.parameters["properties"]["action"]["enum"] == ["web"]
    assert set(offered.parameters["properties"]) == {"action", "query", "num_results", "time_period"}
    assert "disabled" in only_web.searchapi("news", query="q").lower()

    assert not tool_class(api_key="k", enable_search=False, enable_search_news=False).functions
    assert list(tool_class(api_key="k", enable_search=False, enable_search_news=False, all=True).functions) == [
        "searchapi",
    ]


def test_concurrent_searches_each_get_their_own_answer() -> None:
    """Two searches running at the same time return the rows of their own query."""

    def respond(url: str, **kwargs: Any) -> httpx.Response:  # noqa: ANN401
        query = kwargs["params"]["q"]
        return _response(200, _success([_row(1, title=f"About {query}")]))

    with patch("httpx.get", side_effect=respond), ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(lambda query: _toolkit(num_results=1).searchapi("web", query=query), ["cats", "dogs"])

    assert json.loads(first)["results"][0]["title"] == "About cats"
    assert json.loads(second)["results"][0]["title"] == "About dogs"


def test_key_and_settings_reach_the_tool_through_the_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Built through the tool registry, the key comes from the process environment and config overrides are honoured."""
    captured: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=_success([_row(1)]))

    monkeypatch.setenv("SEARCHAPI_API_KEY", "host-env-must-not-leak")
    assert searchapi_tools()().api_key is None
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        process_env={"MINDROOM_NO_AUTO_INSTALL_TOOLS": "1", "SEARCHAPI_API_KEY": "searchapi-env-key"},
    )
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(httpx, "get", client.get)
        toolkit = get_tool_by_name(
            "searchapi",
            runtime_paths,
            tools=builtin_tool_registry(),
            credentials_manager=CredentialsManager(tmp_path / "credentials"),
            tool_config_overrides={"location": "nl", "language": "nl", "num_results": 1, "timeout": 15},
            runs_in_worker=False,
            worker_target=None,
        )
        out = json.loads(toolkit.searchapi("web", query="python"))

    assert out["results"][0]["title"] == "Result 1"
    assert len(captured) == 1
    request = captured[0]
    assert request.headers["authorization"] == "Bearer searchapi-env-key"
    assert dict(request.url.params) == {"engine": "google", "q": "python", "gl": "nl", "hl": "nl"}
    assert dict(request.extensions["timeout"])["read"] == 15
