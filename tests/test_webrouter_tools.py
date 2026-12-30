"""Offline tests for the native WebRouter search toolkit."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from mindroom.tool_system.declarations import is_ai_service_tool
from mindroom.tool_system.dependencies import check_deps_installed
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tools.webrouter import webrouter_tools

if TYPE_CHECKING:
    from collections.abc import Callable

_DUMMY_KEY = "not-a-real-key"
_HIT = {"url": "https://a.example/", "title": "A", "content": "snippet"}


def _toolkit(**kwargs: Any) -> Any:  # noqa: ANN401
    return webrouter_tools()(**kwargs)


@pytest.fixture
def answer(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[Callable[[httpx.Request], httpx.Response]], list[httpx.Request]]:
    """Answer every outgoing request with a handler, and return the list of requests it saw."""

    def install(handler: Callable[[httpx.Request], httpx.Response]) -> list[httpx.Request]:
        requests: list[httpx.Request] = []

        async def handle(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
            await request.aread()
            requests.append(request)
            response = handler(request)
            response.request = request
            return response

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
        return requests

    return install


def _only(host: str, body: object) -> Callable[[httpx.Request], httpx.Response]:
    """Answer one provider's host, and rate-limit every other one."""
    return lambda request: (
        httpx.Response(200, json=body) if request.url.host == host else httpx.Response(429, json={"error": "limited"})
    )


def _mcp(payload: object) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}}


def _raise_timeout(request: httpx.Request) -> httpx.Response:
    msg = "slow"
    raise httpx.ReadTimeout(msg, request=request)


def _sent_key(requests: list[httpx.Request]) -> bool:
    # httpx masks this header in the text of a Headers object.
    return any(_DUMMY_KEY in request.headers.get("authorization", "") for request in requests)


def test_registered_without_setup_and_governed_by_ai_policy() -> None:
    """The toolkit needs no key, is governed by ai_tool, and its package's import name is known."""
    metadata = builtin_tool_registry().get("webrouter")
    assert metadata is not None
    assert metadata.function_names == ("webrouter_search",)
    assert is_ai_service_tool("webrouter", metadata)
    assert check_deps_installed(["webrouter"])
    keys = next(field for field in metadata.config_fields if field.name == "use_environment_keys")
    assert keys.default is False


@pytest.mark.asyncio
async def test_search_moves_past_rate_limited_providers(answer: Any) -> None:  # noqa: ANN401
    """A search returns the first provider's answer that has results, with known fields only."""
    requests = answer(_only("api.tavily.com", {"results": [{**_HIT, "extra": 1}]}))

    out = json.loads(await _toolkit().webrouter_search("q"))

    assert out == {
        "provider": "tavily",
        "results": [{"title": "A", "url": "https://a.example/", "snippet": "snippet"}],
    }
    assert len(requests) > 1
    assert requests[-1].url.host == "api.tavily.com"


@pytest.mark.asyncio
@pytest.mark.parametrize("opted_in", [False, True])
async def test_environment_keys_are_used_only_when_enabled(
    answer: Any,  # noqa: ANN401
    monkeypatch: pytest.MonkeyPatch,
    opted_in: bool,
) -> None:
    """A search key in the environment is sent only after the user turns it on."""
    monkeypatch.setenv("TAVILY_API_KEY", _DUMMY_KEY)
    requests = answer(_only("api.tavily.com", {"results": [_HIT]}))

    await _toolkit(use_environment_keys=opted_in).webrouter_search("q")

    assert _sent_key(requests) is opted_in


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "argument", "sent"),
    [({}, None, 5), ({}, 3, 3), ({}, 0, 1), ({}, 500, 20), ({"fixed_max_results": 8}, 3, 8)],
)
async def test_max_results(answer: Any, options: dict[str, int], argument: int | None, sent: int) -> None:  # noqa: ANN401
    """The per-call count is clamped, and the configured one replaces it."""
    requests = answer(_only("api.tavily.com", {"results": [_HIT]}))
    await _toolkit(**options).webrouter_search("q", argument)
    assert json.loads(requests[-1].content)["max_results"] == sent


@pytest.mark.asyncio
async def test_empty_query_sends_nothing(answer: Any) -> None:  # noqa: ANN401
    """A blank query fails before any request."""
    requests = answer(lambda _request: httpx.Response(200, json={}))
    assert (await _toolkit().webrouter_search("  ")).startswith("Error: ")
    assert requests == []


@pytest.mark.asyncio
async def test_no_results_anywhere_is_not_an_error(answer: Any) -> None:  # noqa: ANN401
    """When every provider answers without results, the result list is empty."""
    answer(lambda _request: httpx.Response(200, json={"results": []}))
    assert json.loads(await _toolkit().webrouter_search("q"))["results"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [b"<html>", b"[]", b'{"results": "x"}', b'{"results": {"a": 1}}', b'{"results": [{"title": "no url"}]}'],
)
async def test_malformed_responses_are_errors(answer: Any, body: bytes) -> None:  # noqa: ANN401
    """A response of the wrong shape never looks like an empty result list."""
    answer(lambda _request: httpx.Response(200, content=body))
    assert (await _toolkit().webrouter_search("q")).startswith("Error: WebRouter ")


@pytest.mark.asyncio
async def test_total_failure_names_providers_but_never_their_text(
    answer: Any,  # noqa: ANN401
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A provider that repeats the API key in its error does not get it into the output or the logs."""
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("TAVILY_API_KEY", _DUMMY_KEY)
    requests = answer(lambda request: httpx.Response(401, json={"error": f"bad key: {dict(request.headers)}"}))

    out = await _toolkit(use_environment_keys=True).webrouter_search("q")

    assert _sent_key(requests)
    assert out.startswith("Error: WebRouter search failed: ")
    assert "tavily: auth (HTTP 401)" in out
    captured = capfd.readouterr()
    assert _DUMMY_KEY not in out + caplog.text + captured.out + captured.err


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        [],
        "x",
        {"results": "x"},
        {"results": {}},
        {"results": 0},
        {"results": False},
        {"results": ""},
        {"results": ["x"]},
        {"results": [{"title": "no url"}]},
    ],
)
async def test_one_malformed_answer_is_not_an_empty_result(answer: Any, body: object) -> None:  # noqa: ANN401
    """A malformed answer is an error even when every other provider is rate-limited."""
    answer(_only("api.tavily.com", body))
    assert await _toolkit().webrouter_search("q") == "Error: WebRouter returned an unexpected response"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("host", "provider", "body"),
    [
        ("api.tavily.com", "tavily", {}),
        ("api.tavily.com", "tavily", {"results": []}),
        ("api.you.com", "you-mcp", _mcp({"results": {"web": [], "news": []}})),
        ("api.you.com", "you-mcp", _mcp({"results": {}})),
    ],
)
async def test_one_empty_answer_is_not_an_error(answer: Any, host: str, provider: str, body: object) -> None:  # noqa: ANN401
    """An answer without hits is an empty result, also from a provider that groups its results by section."""
    answer(_only(host, body))
    assert json.loads(await _toolkit().webrouter_search("q")) == {"provider": provider, "results": []}


@pytest.mark.asyncio
async def test_timeout_is_an_error(answer: Any) -> None:  # noqa: ANN401
    """Providers that do not answer are reported by kind."""
    answer(_raise_timeout)
    out = await _toolkit().webrouter_search("q")
    assert out.startswith("Error: WebRouter search failed: ")
    assert "nimble: timeout" in out


@pytest.mark.asyncio
async def test_cancelled_search_contacts_no_further_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancelling the call stops WebRouter from sending the query to the remaining providers."""
    hosts: list[str] = []
    started = asyncio.Event()

    async def hang(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", hang)
    search = asyncio.create_task(_toolkit().webrouter_search("q"))
    await started.wait()
    search.cancel()
    with pytest.raises(asyncio.CancelledError):
        await search
    assert len(hosts) == 1
