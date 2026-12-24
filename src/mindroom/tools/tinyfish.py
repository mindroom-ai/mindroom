"""TinyFish web search (TinySearch) and page fetch (TinyFetch) toolkit."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

import httpx

from mindroom.logging_config import get_logger
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.declarations import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["tinyfish_tools"]

logger = get_logger(__name__)

_SEARCH_URL = "https://api.search.tinyfish.ai"
_FETCH_URL = "https://api.fetch.tinyfish.ai"
# A fixed name for this integration; it carries no user data.
_CLIENT_NAME = "mindroom"
_MAX_QUERY_CHARS = 2000
_MAX_FETCH_URLS = 10
_MAX_PER_URL_TIMEOUT_MS = 110_000
_STATUS_ERRORS = {
    401: "TinyFish rejected the API key",
    402: "the TinyFish account has no credits left",
    403: "TinyFish refused the request",
    429: "TinyFish rate limit reached, try again later",
}
_PRINTABLE_ASCII = re.compile(r"[!-~]+")


class _TinyFishTools(Toolkit):
    """Search the web with TinySearch and read pages with TinyFetch."""

    def __init__(
        self,
        api_key: str | None = None,
        location: str | None = None,
        language: str | None = None,
        max_content_length: int = 20000,
        timeout: int = 60,
        enable_search: bool = True,
        enable_fetch: bool = True,
        all: bool = False,  # noqa: A002
    ) -> None:
        self.api_key = (api_key or "").strip() or None
        if not self.api_key:
            logger.error("tinyfish_api_key_missing")
        self.location = (location or "").strip().upper() or None
        self.language = (language or "").strip().lower() or None
        self.max_content_length = max_content_length
        self.timeout = timeout

        tools: list[Callable[..., Any]] = []
        if all or enable_search:
            tools.append(self.tinyfish_search)
        if all or enable_fetch:
            tools.append(self.tinyfish_fetch)

        super().__init__(name="tinyfish_tools", tools=tools)

    def tinyfish_search(self, query: str, location: str | None = None, language: str | None = None) -> str:
        """Search the web with TinySearch and return ranked results as JSON.

        Args:
            query: What to search for, up to 2000 characters.
            location: Optional two-letter country code, such as US or DE.
            language: Optional two-letter language code, such as en or de.

        Returns:
            JSON with results, each with position, title, url, snippet, site_name and date when known.

        """
        params = {"query": query[:_MAX_QUERY_CHARS]}
        country = (location or "").strip().upper() or self.location
        lang = (language or "").strip().lower() or self.language
        if country:
            params["location"] = country
        if lang:
            params["language"] = lang
        data = self._request("GET", _SEARCH_URL, params=params, timeout=self.timeout)
        if isinstance(data, str):
            return data
        results = [
            {key: item[key] for key in ("position", "title", "url", "snippet", "site_name", "date") if key in item}
            for item in data.get("results") or []
            if isinstance(item, dict)
        ]
        return json.dumps({"results": results}, ensure_ascii=False)

    def tinyfish_fetch(self, urls: list[str]) -> str:
        """Read up to 10 web pages with TinyFetch and return their text as Markdown.

        Args:
            urls: One to ten http or https URLs.

        Returns:
            JSON with pages (url, final_url, title, text) and errors (url, error, status) for pages that failed.

        """
        if isinstance(urls, str):
            urls = [urls]
        urls = [url.strip() for url in urls if isinstance(url, str) and url.strip()]
        if not urls or len(urls) > _MAX_FETCH_URLS:
            return f"Error: pass between 1 and {_MAX_FETCH_URLS} URLs"
        if any(not url.startswith(("http://", "https://")) for url in urls):
            return "Error: every URL must start with http:// or https://"
        # End page reads 2 s before the request times out, so their errors come back.
        per_url_ms = max(1_000, min(_MAX_PER_URL_TIMEOUT_MS, self.timeout * 1000 - 2_000))
        data = self._request(
            "POST",
            _FETCH_URL,
            json_body={"urls": urls, "format": "markdown", "per_url_timeout_ms": per_url_ms},
            timeout=self.timeout,
        )
        if isinstance(data, str):
            return data
        pages = [
            {
                "url": item.get("url"),
                "final_url": item.get("final_url"),
                "title": item.get("title"),
                "text": self._truncate(item.get("text")),
            }
            for item in data.get("results") or []
            if isinstance(item, dict)
        ]
        errors = [
            {key: item[key] for key in ("url", "error", "status") if key in item}
            for item in data.get("errors") or []
            if isinstance(item, dict)
        ]
        result: dict[str, Any] = {"pages": pages, "errors": errors}
        if errors and isinstance(data.get("request_id"), str):
            result["request_id"] = data["request_id"]
        return json.dumps(result, ensure_ascii=False)

    def _request(
        self,
        method: str,
        url: str,
        *,
        timeout: int,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any] | str:
        """Return the parsed JSON body, or an error string that never contains the key."""
        key_error = self._key_error()
        if key_error:
            return key_error
        headers = {"Accept": "application/json", "X-API-Key": str(self.api_key), "X-TF-Client-Name": _CLIENT_NAME}
        try:
            response = httpx.request(method, url, headers=headers, params=params, json=json_body, timeout=timeout)
        except httpx.TimeoutException:
            return f"Error: TinyFish did not answer within {timeout} seconds"
        except httpx.HTTPError as exc:
            logger.warning("tinyfish_request_failed", error_type=type(exc).__name__)
            return f"Error: TinyFish request failed ({type(exc).__name__})"
        return _parse_response(response)

    def _key_error(self) -> str | None:
        if not self.api_key:
            return "Error: set a TinyFish API key (TINYFISH_API_KEY) for this tool"
        # httpx quotes a bad header value in its error, which would leak the key.
        if not _PRINTABLE_ASCII.fullmatch(self.api_key):
            return "Error: the TinyFish API key contains characters that are not allowed"
        return None

    def _truncate(self, text: object) -> str:
        content = text if isinstance(text, str) else ""
        if len(content) > self.max_content_length:
            return content[: self.max_content_length] + "... (content truncated)"
        return content


def _parse_response(response: httpx.Response) -> dict[str, Any] | str:
    """Map an HTTP response to its JSON body or a plain error message."""
    status = response.status_code
    if status in _STATUS_ERRORS:
        return f"Error: {_STATUS_ERRORS[status]} (HTTP {status})"
    if status >= 400:
        return f"Error: TinyFish returned HTTP {status}"
    try:
        data = response.json()
    except ValueError:
        return "Error: TinyFish returned a response that is not JSON"
    if not isinstance(data, dict):
        return "Error: TinyFish returned an unexpected response"
    return data


@register_tool_with_metadata(
    name="tinyfish",
    file_access=ToolFileAccess.NONE,
    display_name="TinyFish",
    description="Web search with TinySearch and page reading with TinyFetch",
    category=ToolCategory.RESEARCH,
    status=ToolStatus.REQUIRES_CONFIG,
    setup_type=SetupType.API_KEY,
    icon="FaSearch",
    icon_color="text-blue-600",
    config_fields=[
        ConfigField(
            name="api_key",
            env=("TINYFISH_API_KEY",),
            label="API Key",
            type="password",
            required=False,
            default=None,
        ),
        ConfigField(
            name="location",
            label="Location",
            type="text",
            required=False,
            default=None,
        ),
        ConfigField(
            name="language",
            label="Language",
            type="text",
            required=False,
            default=None,
        ),
        ConfigField(
            name="max_content_length",
            label="Max Content Length",
            type="number",
            required=False,
            default=20000,
        ),
        ConfigField(
            name="timeout",
            label="Timeout",
            type="number",
            required=False,
            default=60,
        ),
        bool_config_field("enable_search", "Enable Search"),
        bool_config_field("enable_fetch", "Enable Fetch"),
        bool_config_field("all", "All", default=False),
    ],
    dependencies=["httpx"],
    docs_url="https://docs.mindroom.chat/tools/web-search/#tinyfish",
    function_names=("tinyfish_search", "tinyfish_fetch"),
)
def tinyfish_tools() -> type[Toolkit]:
    """Return TinyFish tools for web search and page reading."""
    return _TinyFishTools
