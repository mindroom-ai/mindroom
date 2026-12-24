"""Offline tests for the native TinyFish toolkit (TinySearch and TinyFetch)."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from mindroom.tool_system.declarations import is_ai_service_tool
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tools.tinyfish import tinyfish_tools


def _toolkit(**kwargs: Any) -> Any:  # noqa: ANN401
    return tinyfish_tools()(api_key="tf-key", **kwargs)


def _response(status: int, body: object) -> httpx.Response:
    return httpx.Response(status, json=body, request=httpx.Request("GET", "https://api.search.tinyfish.ai"))


def test_registered_with_env_key_and_ai_policy() -> None:
    """The toolkit registers both functions, reads TINYFISH_API_KEY, and is governed by ai_tool."""
    metadata = builtin_tool_registry().get("tinyfish")
    assert metadata is not None
    assert metadata.function_names == ("tinyfish_search", "tinyfish_fetch")
    api_key = next(field for field in metadata.config_fields if field.name == "api_key")
    assert api_key.env == ("TINYFISH_API_KEY",)
    assert is_ai_service_tool("tinyfish", metadata)


def test_search_sends_headers_and_trims_results() -> None:
    """Search sends the key and client headers, caps the query, and keeps only known fields."""
    body = {
        "results": [
            {"position": 1, "title": "A", "url": "https://a.com", "snippet": "s", "site_name": "A", "extra": 1},
            "not-a-dict",
        ],
    }
    with patch("httpx.request", return_value=_response(200, body)) as request:
        out = json.loads(_toolkit(location="de").tinyfish_search("q" * 2500, language="DE"))

    assert out == {"results": [{"position": 1, "title": "A", "url": "https://a.com", "snippet": "s", "site_name": "A"}]}
    method, url = request.call_args.args
    kwargs = request.call_args.kwargs
    assert (method, url) == ("GET", "https://api.search.tinyfish.ai")
    assert kwargs["headers"]["X-API-Key"] == "tf-key"
    assert kwargs["headers"]["X-TF-Client-Name"] == "mindroom"
    assert kwargs["params"] == {"query": "q" * 2000, "location": "DE", "language": "de"}


def test_search_omits_location_and_language_by_default() -> None:
    """Without location or language, TinySearch's US/English default applies."""
    with patch("httpx.request", return_value=_response(200, {"results": []})) as request:
        _toolkit().tinyfish_search("q")

    assert request.call_args.kwargs["params"] == {"query": "q"}


def test_fetch_posts_urls_and_reports_errors() -> None:
    """Fetch posts all URLs, truncates long pages, and keeps per-URL errors with the request id."""
    body = {
        "results": [{"url": "https://a.com", "final_url": "https://a.com/", "title": "A", "text": "x" * 50}],
        "errors": [{"url": "https://b.com", "error": "bot_blocked"}],
        "request_id": "req-1",
    }
    with patch("httpx.request", return_value=_response(200, body)) as request:
        out = json.loads(_toolkit(max_content_length=10, timeout=30).tinyfish_fetch(["https://a.com", "https://b.com"]))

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


@pytest.mark.parametrize("urls", [[], ["ftp://a.com"], [f"https://a.com/{i}" for i in range(11)]])
def test_fetch_rejects_bad_url_lists_without_a_request(urls: list[str]) -> None:
    """An empty, non-http, or oversized URL list fails before any request."""
    with patch("httpx.request") as request:
        out = _toolkit().tinyfish_fetch(urls)

    assert out.startswith("Error:")
    request.assert_not_called()


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (401, "rejected the API key"),
        (402, "no credits left"),
        (403, "refused the request"),
        (429, "rate limit reached"),
        (503, "returned HTTP 503"),
    ],
)
def test_http_errors_become_plain_messages(status: int, message: str) -> None:
    """HTTP failures become fixed messages that never repeat the response body."""
    with patch("httpx.request", return_value=_response(status, {"error": "tf-key echoed"})):
        out = _toolkit().tinyfish_search("q")

    assert message in out
    assert "tf-key" not in out


@pytest.mark.parametrize("key", ["tf-se\ncret", "tf-se\r\nX: cret", "tf-se\x07cret", "tf-se€cret"])
def test_bad_key_is_refused_without_sending_or_echoing_it(key: str) -> None:
    """A key httpx would reject is refused before sending, without quoting it."""
    with patch("httpx.request") as request:
        out = tinyfish_tools()(api_key=key).tinyfish_search("q")

    request.assert_not_called()
    assert "cret" not in out


def test_missing_key_is_explained() -> None:
    """A missing key names the environment variable instead of calling the API."""
    with patch("httpx.request") as request:
        out = tinyfish_tools()().tinyfish_search("q")

    request.assert_not_called()
    assert "TINYFISH_API_KEY" in out


def test_transport_errors_do_not_quote_the_exception() -> None:
    """Transport errors report only their type, and timeouts their limit."""
    with patch("httpx.request", side_effect=httpx.ConnectError("x-api-key: tf-key")):
        out = _toolkit().tinyfish_search("q")
    assert out == "Error: TinyFish request failed (ConnectError)"

    with patch("httpx.request", side_effect=httpx.ReadTimeout("slow")):
        out = _toolkit(timeout=5).tinyfish_search("q")
    assert out == "Error: TinyFish did not answer within 5 seconds"


def test_non_json_body_is_reported() -> None:
    """A 200 response that is not JSON becomes a plain error."""
    response = MagicMock(status_code=200)
    response.json.side_effect = ValueError("bad")
    with patch("httpx.request", return_value=response):
        assert _toolkit().tinyfish_search("q") == "Error: TinyFish returned a response that is not JSON"


def test_function_toggles() -> None:
    """enable_fetch=False leaves only tinyfish_search."""
    toolkit = tinyfish_tools()(api_key="k", enable_fetch=False)
    assert list(toolkit.functions) == ["tinyfish_search"]
    assert list(tinyfish_tools()(api_key="k").functions) == ["tinyfish_search", "tinyfish_fetch"]
