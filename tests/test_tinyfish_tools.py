"""Offline tests for the native TinyFish toolkit (TinySearch and TinyFetch)."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from mindroom.tool_system.declarations import is_ai_service_tool
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tools.tinyfish import tinyfish_tools


def _toolkit(**kwargs: Any) -> Any:  # noqa: ANN401
    return tinyfish_tools()(api_key="tf-key", **kwargs)


def _response(status: int, body: object) -> httpx.Response:
    return httpx.Response(status, json=body, request=httpx.Request("GET", "https://api.search.tinyfish.ai"))


def test_registered_with_env_key_and_ai_policy() -> None:
    """The toolkit registers one dispatcher, reads TINYFISH_API_KEY, and is governed by ai_tool."""
    metadata = builtin_tool_registry().get("tinyfish")
    assert metadata is not None
    assert metadata.function_names == ("tinyfish",)
    assert metadata.function_action_toggles == {"tinyfish": ("enable_search", "enable_fetch")}
    api_key = next(field for field in metadata.config_fields if field.name == "api_key")
    assert api_key.env == ("TINYFISH_API_KEY",)
    assert is_ai_service_tool("tinyfish", metadata)


def test_search_sends_headers_and_trims_results() -> None:
    """Search sends the API key without a client header and keeps only known result fields."""
    body = {
        "results": [
            {"position": 1, "title": "A", "url": "https://a.com", "snippet": "s", "site_name": "A", "extra": 1},
            "not-a-dict",
        ],
    }
    with patch("httpx.request", return_value=_response(200, body)) as request:
        out = json.loads(_toolkit().tinyfish("search", query="q", location="de", language="DE"))

    assert out == {"results": [{"position": 1, "title": "A", "url": "https://a.com", "snippet": "s", "site_name": "A"}]}
    method, url = request.call_args.args
    kwargs = request.call_args.kwargs
    assert (method, url) == ("GET", "https://api.search.tinyfish.ai")
    assert kwargs["headers"]["X-API-Key"] == "tf-key"
    assert "X-TF-Client-Name" not in kwargs["headers"]
    assert kwargs["params"] == {"query": "q", "location": "DE", "language": "de"}


def test_search_location_and_language_defaults() -> None:
    """Configured defaults apply only when a call passes neither value; none means the API's default."""
    with patch("httpx.request", return_value=_response(200, {"results": []})) as request:
        _toolkit().tinyfish("search", query="q")
        assert request.call_args.kwargs["params"] == {"query": "q"}

        configured = _toolkit(location="gb", language="EN")
        configured.tinyfish("search", query="q")
        assert request.call_args.kwargs["params"] == {"query": "q", "location": "GB", "language": "en"}

        configured.tinyfish("search", query="q", language="fr")
        assert request.call_args.kwargs["params"] == {"query": "q", "language": "fr"}


def test_search_needs_a_query() -> None:
    """An empty query fails before any request."""
    with patch("httpx.request") as request:
        assert _toolkit().tinyfish("search", query="  ").startswith("Error:")
    request.assert_not_called()


def test_fetch_posts_urls_and_reports_errors() -> None:
    """Fetch posts all URLs, truncates long pages, and keeps per-URL errors with the request id."""
    body = {
        "results": [{"url": "https://a.com", "final_url": "https://a.com/", "title": "A", "text": "x" * 50}],
        "errors": [{"url": "https://b.com", "error": "bot_blocked"}],
        "request_id": "req-1",
    }
    with patch("httpx.request", return_value=_response(200, body)) as request:
        out = json.loads(
            _toolkit(max_content_length=10, timeout=30).tinyfish("fetch", urls=["https://a.com", " https://b.com "]),
        )

    assert out["pages"] == [
        {
            "url": "https://a.com",
            "final_url": "https://a.com/",
            "title": "A",
            "text": "x" * 10 + "... (content truncated)",
        },
    ]
    assert out["errors"] == [{"url": "https://b.com", "error": "bot_blocked"}]
    assert out["request_id"] == "req-1"
    assert request.call_args.args == ("POST", "https://api.fetch.tinyfish.ai")
    assert request.call_args.kwargs["json"] == {
        "urls": ["https://a.com", "https://b.com"],
        "format": "markdown",
        "per_url_timeout_ms": 28_000,
    }


@pytest.mark.parametrize(("timeout", "per_url_ms"), [(1, 3_000), (200, 110_000)])
def test_fetch_per_url_timeout_is_clamped(timeout: int, per_url_ms: int) -> None:
    """The toolkit timeout has a 5 s floor, and page reads cap at TinyFetch's 110 s."""
    with patch("httpx.request", return_value=_response(200, {"results": []})) as request:
        _toolkit(timeout=timeout).tinyfish("fetch", urls=["https://a.com"])

    assert request.call_args.kwargs["json"]["per_url_timeout_ms"] == per_url_ms


@pytest.mark.parametrize(
    "urls",
    [
        [],
        ["ftp://a.com"],
        ["https://"],
        ["https://user:secret@a.com/"],
        ["https://token@a.com/"],
        ["https://user:pa/ss@a.com"],
        ["http://[::1"],
        [f"https://a.com/{i}" for i in range(11)],
    ],
)
def test_fetch_rejects_bad_url_lists_without_a_request(urls: list[str]) -> None:
    """An empty, non-http, hostless, credentialed, or oversized URL list fails before any request."""
    with patch("httpx.request") as request:
        out = _toolkit().tinyfish("fetch", urls=urls)

    assert out.startswith("Error:")
    request.assert_not_called()


def test_arguments_from_the_other_action_are_rejected() -> None:
    """Search arguments on fetch, and fetch arguments on search, are refused."""
    with patch("httpx.request") as request:
        assert "cannot be used" in _toolkit().tinyfish("fetch", urls=["https://a.com"], query="q")
        assert "cannot be used" in _toolkit().tinyfish("search", query="q", urls=["https://a.com"])
    request.assert_not_called()


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (401, "rejected the API key"),
        (402, "no credits left"),
        (403, "refused the request"),
        (429, "rate limit reached"),
        (503, "TinyFish API error (503)"),
    ],
)
def test_http_errors_become_plain_messages(status: int, message: str) -> None:
    """HTTP failures become fixed messages that never repeat the key."""
    with patch("httpx.request", return_value=_response(status, {"error": "tf-key echoed"})):
        out = _toolkit().tinyfish("search", query="q")

    assert out.startswith("Error: ")
    assert message in out
    assert "tf-key" not in out


def test_bad_request_reason_is_passed_on_with_the_key_redacted() -> None:
    """A 400 keeps TinyFish's reason so the model can correct its call."""
    body = {"error": {"code": "INVALID_INPUT", "message": "bad url for tf-key"}}
    with patch("httpx.request", return_value=_response(400, body)):
        out = _toolkit().tinyfish("fetch", urls=["https://a.com"])

    assert out == "Error: TinyFish API error (400): bad url for [REDACTED]"


@pytest.mark.parametrize("key", ["tf-se\ncret", "tf-se\r\nX: cret", "tf-se\x07cret", "tf-se€cret"])
def test_bad_key_is_refused_without_sending_or_echoing_it(key: str) -> None:
    """A key httpx would reject is refused before sending, without quoting it."""
    with patch("httpx.request") as request:
        out = tinyfish_tools()(api_key=key).tinyfish("search", query="q")

    request.assert_not_called()
    assert out == "Error: the TinyFish API key contains characters that are not allowed"


def test_missing_key_is_explained() -> None:
    """A missing key names the environment variable instead of calling the API."""
    with patch("httpx.request") as request:
        out = tinyfish_tools()().tinyfish("search", query="q")

    request.assert_not_called()
    assert "TINYFISH_API_KEY" in out


def test_transport_errors_do_not_quote_the_exception() -> None:
    """Transport errors report only their type, and timeouts their limit."""
    with patch("httpx.request", side_effect=httpx.ConnectError("x-api-key: tf-key")):
        out = _toolkit().tinyfish("search", query="q")
    assert out == "Error: TinyFish request failed: ConnectError"

    with patch("httpx.request", side_effect=httpx.ReadTimeout("slow")):
        out = _toolkit(timeout=5).tinyfish("search", query="q")
    assert out == "Error: TinyFish did not answer within 5 seconds"


def test_fetch_accepts_valid_urls_that_look_unusual() -> None:
    """Scheme case, an IPv6 host with a port, and "@" outside the host are all valid."""
    urls = ["HTTPS://Example.com/a", "http://[::1]:8080/", "https://a.com/@u?e=a@b"]
    with patch("httpx.request", return_value=_response(200, {"results": [], "errors": []})) as request:
        _toolkit().tinyfish("fetch", urls=urls)

    assert request.call_args.kwargs["json"]["urls"] == urls


@pytest.mark.parametrize(
    ("action", "body"),
    [
        *[(action, body) for action in ("search", "fetch") for body in ({}, {"results": None}, {"results": "x"})],
        *[("fetch", {"results": [], "errors": bad}) for bad in ("x", {}, False, 0, "")],
    ],
)
def test_malformed_results_are_an_error_not_an_empty_answer(action: str, body: dict) -> None:
    """A 200 body without a results list is reported, not shown as no results."""
    args = {"query": "q"} if action == "search" else {"urls": ["https://a.com"]}
    with patch("httpx.request", return_value=_response(200, body)):
        assert _toolkit().tinyfish(action, **args) == "Error: TinyFish returned an unexpected response"


def test_non_json_body_is_reported() -> None:
    """A 200 response that is not JSON becomes a plain error."""
    response = MagicMock(status_code=200)
    response.json.side_effect = ValueError("bad")
    with patch("httpx.request", return_value=response):
        assert _toolkit().tinyfish("search", query="q") == "Error: TinyFish returned a response that is not JSON"


def test_action_toggles_narrow_the_offered_schema() -> None:
    """enable_fetch=False offers only the search action and its fields; disabling both offers nothing."""
    tool_class = tinyfish_tools()
    only_search = tool_class(api_key="k", enable_fetch=False)
    offered = adapt_toolkit(only_search).functions[0]
    assert offered.name == "tinyfish"
    assert offered.parameters["properties"]["action"]["enum"] == ["search"]
    assert set(offered.parameters["properties"]) >= {"action", "query", "location", "language"}
    assert "urls" not in offered.parameters["properties"]
    assert "disabled" in only_search.tinyfish("fetch", urls=["https://a.com"]).lower()

    assert not tool_class(api_key="k", enable_search=False, enable_fetch=False).functions


def test_max_content_length_has_a_floor_of_one() -> None:
    """A zero or negative max_content_length keeps the first character, not the end."""
    body = {"results": [{"url": "https://a.com", "text": "abcdef"}]}
    with patch("httpx.request", return_value=_response(200, body)):
        out = json.loads(_toolkit(max_content_length=-5).tinyfish("fetch", urls=["https://a.com"]))

    assert out["pages"][0]["text"] == "a... (content truncated)"
