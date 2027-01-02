"""Offline tests for the native Automatio toolkit."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from mindroom.tool_system.declarations import is_ai_service_tool
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tools.automatio import automatio_tools

_SEARCH_URL = "https://automatio.ai/api/v1/tools/web_search"
_READ_URL = "https://automatio.ai/api/v1/tools/web_read_url"


def _toolkit(**kwargs: Any) -> Any:  # noqa: ANN401
    return automatio_tools()(api_key="aut-key", **kwargs)


def _response(status: int, body: object) -> httpx.Response:
    return httpx.Response(status, json=body, request=httpx.Request("POST", _SEARCH_URL))


def _ok(data: object) -> httpx.Response:
    return _response(200, {"success": True, "data": data})


def test_registered_with_env_key_and_ai_policy() -> None:
    """The toolkit registers one dispatcher, reads AUTOMATIO_API_KEY, and is governed by ai_tool."""
    metadata = builtin_tool_registry().get("automatio")
    assert metadata is not None
    assert metadata.function_names == ("automatio",)
    assert metadata.function_action_toggles == {"automatio": ("enable_search", "enable_read")}
    api_key = next(field for field in metadata.config_fields if field.name == "api_key")
    assert api_key.env == ("AUTOMATIO_API_KEY",)
    assert is_ai_service_tool("automatio", metadata)


def test_search_sends_the_key_and_trims_results() -> None:
    """Search posts the query with the API key and keeps only known, filled result fields."""
    data = {
        "results": [
            {"title": "A", "url": "https://a.com", "description": "s", "date": "2026-12-30", "content": "", "extra": 1},
            {"title": "B", "url": "https://b.com", "description": "t", "date": None},
            "not-a-dict",
        ],
    }
    with patch("httpx.request", return_value=_ok(data)) as request:
        out = json.loads(_toolkit().automatio("search", query="q", country="DE", language="de"))

    assert out == {
        "results": [
            {"title": "A", "url": "https://a.com", "description": "s", "date": "2026-12-30"},
            {"title": "B", "url": "https://b.com", "description": "t"},
        ],
    }
    assert request.call_args.args == ("POST", _SEARCH_URL)
    assert request.call_args.kwargs["headers"]["Authorization"] == "Bearer aut-key"
    assert request.call_args.kwargs["json"] == {"query": "q", "country": "de", "language": "de"}


def test_search_country_and_language_defaults() -> None:
    """Configured defaults apply only when a call passes neither value; none means the API's default."""
    with patch("httpx.request", return_value=_ok({"results": []})) as request:
        _toolkit().automatio("search", query="q")
        assert request.call_args.kwargs["json"] == {"query": "q"}

        configured = _toolkit(country="GB", language="EN")
        configured.automatio("search", query="q")
        assert request.call_args.kwargs["json"] == {"query": "q", "country": "gb", "language": "en"}

        configured.automatio("search", query="q", language="fr")
        assert request.call_args.kwargs["json"] == {"query": "q", "language": "fr"}


def test_search_needs_a_query() -> None:
    """An empty query fails before any request."""
    with patch("httpx.request") as request:
        assert _toolkit().automatio("search", query="  ").startswith("Error:")
    request.assert_not_called()


def test_read_posts_the_url_and_truncates_the_page() -> None:
    """Read posts one trimmed URL and returns the page with its text cut at the limit."""
    data = {"url": "https://a.com/", "title": "A", "content": "x" * 50, "length": 50}
    with patch("httpx.request", return_value=_ok(data)) as request:
        out = json.loads(_toolkit(max_content_length=10, timeout=30).automatio("read", url=" https://a.com "))

    assert out == {"url": "https://a.com/", "title": "A", "content": "x" * 10 + "... (content truncated)"}
    assert request.call_args.args == ("POST", _READ_URL)
    assert request.call_args.kwargs["json"] == {"url": "https://a.com"}
    assert request.call_args.kwargs["timeout"] == 30


@pytest.mark.parametrize(
    "url",
    [
        "",
        "ftp://a.com",
        "https://",
        "https://user:secret@a.com/",
        "https://token@a.com/",
        "https://user:pa/ss@a.com",
        "http://[::1",
    ],
)
def test_read_rejects_a_bad_url_without_a_request(url: str) -> None:
    """An empty, non-http, hostless, or credentialed URL fails before any request."""
    with patch("httpx.request") as request:
        assert _toolkit().automatio("read", url=url).startswith("Error:")
    request.assert_not_called()


@pytest.mark.parametrize("url", ["HTTPS://Example.com/a", "http://[::1]:8080/", "https://a.com/@u?e=a@b"])
def test_read_accepts_valid_urls_that_look_unusual(url: str) -> None:
    """Scheme case, an IPv6 host with a port, and "@" outside the host are all valid."""
    with patch("httpx.request", return_value=_ok({"url": url, "title": "A", "content": "a"})) as request:
        _toolkit().automatio("read", url=url)

    assert request.call_args.kwargs["json"] == {"url": url}


def test_arguments_from_the_other_action_are_rejected() -> None:
    """Search arguments on read, and the read argument on search, are refused."""
    with patch("httpx.request") as request:
        assert "cannot be used" in _toolkit().automatio("read", url="https://a.com", query="q")
        assert "cannot be used" in _toolkit().automatio("search", query="q", url="https://a.com")
    request.assert_not_called()


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (401, "rejected the API key"),
        (402, "no credits left"),
        (429, "rate limit reached"),
    ],
)
def test_http_errors_become_plain_messages(status: int, message: str) -> None:
    """Key, balance, and rate failures become fixed messages that never repeat the key."""
    with patch("httpx.request", return_value=_response(status, {"error": "aut-key echoed"})):
        out = _toolkit().automatio("search", query="q")

    assert out.startswith("Error: ")
    assert message in out
    assert "aut-key" not in out


def test_other_error_reasons_are_passed_on_with_the_key_redacted() -> None:
    """Any other failure keeps the API's reason so the model can correct its call."""
    body = {"success": False, "error": "Failed to read URL: no site for aut-key", "code": "site_not_found"}
    with patch("httpx.request", return_value=_response(400, body)):
        out = _toolkit().automatio("read", url="https://a.com")

    assert out == "Error: Automatio API error (400): Failed to read URL: no site for [REDACTED]"


@pytest.mark.parametrize("key", ["aut-se\ncret", "aut-se\r\nX: cret", "aut-se\x07cret", "aut-se€cret"])
def test_bad_key_is_refused_without_sending_or_echoing_it(key: str) -> None:
    """A key httpx would reject is refused before sending, without quoting it."""
    with patch("httpx.request") as request:
        out = automatio_tools()(api_key=key).automatio("search", query="q")

    request.assert_not_called()
    assert out == "Error: the Automatio API key contains characters that are not allowed"


def test_missing_key_is_explained() -> None:
    """A missing key names the environment variable instead of calling the API."""
    with patch("httpx.request") as request:
        out = automatio_tools()().automatio("search", query="q")

    request.assert_not_called()
    assert "AUTOMATIO_API_KEY" in out


def test_transport_errors_do_not_quote_the_exception() -> None:
    """Transport errors report only their type, and timeouts their limit."""
    with patch("httpx.request", side_effect=httpx.ConnectError("Bearer aut-key")):
        out = _toolkit().automatio("search", query="q")
    assert out == "Error: Automatio request failed: ConnectError"

    with patch("httpx.request", side_effect=httpx.ReadTimeout("slow")):
        out = _toolkit(timeout=1).automatio("search", query="q")
    assert out == "Error: Automatio did not answer within 5 seconds"


@pytest.mark.parametrize("body", [[], {}, {"data": None}, {"data": {}}, {"data": {"results": "x", "content": 1}}])
@pytest.mark.parametrize("action", ["search", "read"])
def test_malformed_body_is_an_error_not_an_empty_answer(action: str, body: object) -> None:
    """A 200 body without the expected data is reported, not shown as no results."""
    args = {"query": "q"} if action == "search" else {"url": "https://a.com"}
    with patch("httpx.request", return_value=_response(200, body)):
        assert _toolkit().automatio(action, **args) == "Error: Automatio returned an unexpected response"


def test_non_json_body_is_reported() -> None:
    """A 200 response that is not JSON becomes a plain error."""
    response = MagicMock(status_code=200)
    response.json.side_effect = ValueError("bad")
    with patch("httpx.request", return_value=response):
        assert _toolkit().automatio("search", query="q") == "Error: Automatio returned a response that is not JSON"


def test_action_toggles_narrow_the_offered_schema() -> None:
    """enable_read=False offers only the search action and its fields; disabling both offers nothing."""
    tool_class = automatio_tools()
    only_search = tool_class(api_key="k", enable_read=False)
    offered = adapt_toolkit(only_search).functions[0]
    assert offered.name == "automatio"
    assert offered.parameters["properties"]["action"]["enum"] == ["search"]
    assert set(offered.parameters["properties"]) >= {"action", "query", "country", "language"}
    assert "url" not in offered.parameters["properties"]
    assert "disabled" in only_search.automatio("read", url="https://a.com").lower()

    assert not tool_class(api_key="k", enable_search=False, enable_read=False).functions


def test_max_content_length_has_a_floor_of_one() -> None:
    """A zero or negative max_content_length keeps the first character, not the end."""
    with patch("httpx.request", return_value=_ok({"url": "https://a.com", "title": "A", "content": "abcdef"})):
        out = json.loads(_toolkit(max_content_length=-5).automatio("read", url="https://a.com"))

    assert out["content"] == "a... (content truncated)"
