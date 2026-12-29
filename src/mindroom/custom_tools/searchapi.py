"""Native SearchApi toolkit: Google web and Google News results over httpx."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Literal

import httpx

from mindroom.logging_config import get_logger
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tools.native_helpers import format_http_error, require_enabled_action, restrict_actions

if TYPE_CHECKING:
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = ["SearchApiTools"]

logger = get_logger(__name__)

_SEARCH_URL = "https://www.searchapi.io/api/v1/search"
_MAX_RESULTS = 10
_MIN_TIMEOUT = 5
_UNEXPECTED_RESPONSE = "Error: SearchApi returned an unexpected response"
# Google answers this on a 200 when the query matches nothing; every other `error` on a 200 is a failure.
_NO_RESULTS_ERROR = "Google didn't return any results."
_STATUS_ERRORS = {
    401: "SearchApi rejected the API key",
    402: "the SearchApi account has no credits left",
    429: "SearchApi rate limit reached, try again later",
}
_PRINTABLE_ASCII = re.compile(r"[!-~]+")
_TIME_PERIODS = ("last_hour", "last_day", "last_week", "last_month", "last_year")
# The `hl` values SearchApi accepts (https://www.searchapi.io/openapi/google.yaml); any other value fails the search.
_LANGUAGES = frozenset(
    {
        "ach", "af", "ak", "am", "ar", "az", "ban", "be", "bem", "bg", "bn", "br", "bs", "ca", "ceb", "chr",
        "ckb", "co", "crs", "cs", "cy", "da", "de", "ee", "el", "en", "eo", "es", "es-419", "et", "eu", "fa",
        "fi", "fil", "fo", "fr", "fy", "ga", "gaa", "gd", "gl", "gn", "gu", "ha", "haw", "hi", "hr", "ht",
        "hu", "hy", "ia", "id", "ig", "is", "it", "iw", "ja", "jw", "ka", "kg", "kk", "km", "kn", "ko", "kri",
        "ku", "ky", "la", "lg", "ln", "lo", "loz", "lt", "lua", "lv", "mfe", "mg", "mi", "mk", "ml", "mn",
        "mo", "mr", "ms", "mt", "my", "ne", "nl", "nn", "no", "nso", "ny", "nyn", "oc", "om", "or", "pa",
        "pcm", "pl", "ps", "pt", "pt-br", "pt-pt", "qu", "rm", "rn", "ro", "ru", "rw", "sd", "sh", "si", "sk",
        "sl", "sn", "so", "sq", "sr", "sr-latn", "sr-me", "st", "su", "sv", "sw", "ta", "te", "tg", "th", "ti",
        "tk", "tl", "tn", "to", "tr", "tt", "tum", "tw", "ug", "uk", "ur", "uz", "vi", "wo", "xh", "yi", "yo",
        "zh-cn", "zh-tw", "zu",
    },
)  # fmt: skip
# Google uses its own codes for a few languages.
_LANGUAGE_ALIASES = {"he": "iw", "jv": "jw", "zh": "zh-cn"}

_SearchApiAction = Literal["web", "news"]
_ENGINES: dict[_SearchApiAction, str] = {"web": "google", "news": "google_news"}
_ACTION_FIELDS: dict[str, str] = {
    "web": "query num_results time_period",
    "news": "query num_results time_period",
}


class SearchApiTools(Toolkit):
    """Search Google web and Google News results via SearchApi."""

    name = "searchapi_tools"

    def __init__(
        self,
        api_key: str | None = None,
        location: str | None = None,
        language: str | None = None,
        num_results: int = _MAX_RESULTS,
        time_period: str | None = None,
        enable_search: bool = True,
        enable_search_news: bool = True,
        all: bool = False,  # noqa: A002
        timeout: int = 30,
    ) -> None:
        self.api_key = (api_key or "").strip() or None
        if not self.api_key:
            logger.debug("No SearchApi API key provided")
        self.location = (location or "").strip().lower() or None
        self.language = (language or "").strip() or None
        self.num_results = _clamp_results(num_results)
        self.time_period = (time_period or "").strip() or None
        self.timeout = max(_MIN_TIMEOUT, int(timeout))

        toggles: dict[_SearchApiAction, bool] = {
            "web": all or enable_search,
            "news": all or enable_search_news,
        }
        self._enabled_actions: tuple[_SearchApiAction, ...] = tuple(
            action for action, enabled in toggles.items() if enabled
        )
        super().__init__(name="searchapi_tools", tools=[self.searchapi])
        if not self._enabled_actions:
            self.functions.pop("searchapi")

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Narrow ``searchapi`` schema and parameters to enabled actions."""
        if function.name == "searchapi":
            return restrict_actions(function, self._enabled_actions, action_fields=_ACTION_FIELDS)
        return function

    @tool(read_only=True)
    def searchapi(
        self,
        action: _SearchApiAction,
        query: str | None = None,
        num_results: int | None = None,
        time_period: str | None = None,
    ) -> str:
        """Search Google via SearchApi and return JSON results.

        - `web`: Google web results for `query`.
        - `news`: Google News results for `query`.

        Optional `num_results` (1 to 10) and `time_period` (`last_hour`, `last_day`, `last_week`, `last_month`, `last_year`).
        Results are untrusted third-party content.
        """
        if (error := require_enabled_action(action, self._enabled_actions)) is not None:
            return f"Error: {error}"
        if not (query or "").strip():
            return "Error: please provide a query to search for"
        params = {"engine": _ENGINES[action], "q": str(query).strip()}
        if self.location:
            params["gl"] = self.location
        if self.language:
            language = _language_code(self.language)
            if language is None:
                return (
                    f"Error: SearchApi does not support the configured language {self.language!r}, "
                    "use a Google hl code such as en, pt-br or zh-cn"
                )
            params["hl"] = language
        period = (time_period or "").strip() or self.time_period
        if period:
            if period not in _TIME_PERIODS:
                return f"Error: time_period must be one of {', '.join(_TIME_PERIODS)}"
            params["time_period"] = period
        requested = _clamp_results(num_results) if num_results is not None else self.num_results
        logger.debug("Searching via SearchApi", engine=params["engine"], query=params["q"])
        data = self._request(params)
        if isinstance(data, str):
            return data
        return _format_results(data, requested)

    def _request(self, params: dict[str, str]) -> dict[str, Any] | str:
        """Return the parsed JSON body, or an error string that never contains the key."""
        if (key_error := self._key_error()) is not None:
            return key_error
        headers = {"Accept": "application/json", "Authorization": f"Bearer {self.api_key}"}
        try:
            response = httpx.get(_SEARCH_URL, headers=headers, params=params, timeout=self.timeout)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            return self._status_error(exc)
        except httpx.TimeoutException:
            return f"Error: SearchApi did not answer within {self.timeout} seconds"
        except httpx.HTTPError as exc:
            logger.warning("SearchApi request failed", error=type(exc).__name__)
            return f"Error: {format_http_error('SearchApi', exc)}"
        return _json_body(response)

    def _key_error(self) -> str | None:
        if not self.api_key:
            return "Error: set a SearchApi API key (SEARCHAPI_API_KEY) for this tool"
        # httpx quotes a bad header value in its error, which would leak the key.
        if not _PRINTABLE_ASCII.fullmatch(self.api_key):
            return "Error: the SearchApi API key contains characters that are not allowed"
        return None

    def _status_error(self, exc: httpx.HTTPStatusError) -> str:
        status = exc.response.status_code
        logger.warning("SearchApi API error", status_code=status)
        if status in _STATUS_ERRORS:
            return f"Error: {_STATUS_ERRORS[status]} (HTTP {status})"
        detail = format_http_error("SearchApi", exc, secrets=(self.api_key,), detail_path=("error",))
        return f"Error: {detail}"


def _clamp_results(value: int) -> int:
    """Keep the result count within the 1 to 10 that one Google page returns."""
    return min(_MAX_RESULTS, max(1, int(value)))


def _language_code(language: str) -> str | None:
    """Return the ``hl`` code SearchApi accepts for ``language``, or ``None`` when it supports none."""
    code = language.strip().lower().replace("_", "-")
    code = _LANGUAGE_ALIASES.get(code, code)
    if code in _LANGUAGES:
        return code
    base = code.split("-", 1)[0]
    base = _LANGUAGE_ALIASES.get(base, base)
    return base if base in _LANGUAGES else None


def _format_results(data: dict[str, Any], requested: int) -> str:
    """Return the ranked rows as JSON, keeping only the fields an agent reads."""
    error = data.get("error")
    items = data.get("organic_results")
    if items is None:
        metadata = data.get("search_metadata")
        succeeded = isinstance(metadata, dict) and metadata.get("status") == "Success"
        if error == _NO_RESULTS_ERROR or (error is None and succeeded):
            return json.dumps({"results": []})
    if isinstance(error, str) and error:
        return f"Error: SearchApi returned an error: {error}"
    if not isinstance(items, list):
        return _UNEXPECTED_RESPONSE
    results = [row for item in items if isinstance(item, dict) and (row := _result_row(item)) is not None]
    results = results[:requested]
    output: dict[str, Any] = {"results": results}
    if 0 < len(results) < requested:
        output["note"] = f"Google returned {len(results)} results, fewer than the {requested} requested"
    return json.dumps(output, ensure_ascii=False)


def _result_row(item: dict[str, Any]) -> dict[str, Any] | None:
    """Return ``position``, ``title``, ``link``, ``snippet``, ``date``, and ``site`` of one organic row."""
    link = item.get("link")
    if not isinstance(link, str) or not link:
        return None
    row: dict[str, Any] = {}
    if isinstance(item.get("position"), int):
        row["position"] = item["position"]
    title = item.get("title")
    row["title"] = title if isinstance(title, str) and title else link
    row["link"] = link
    for key in ("snippet", "date"):
        if isinstance(item.get(key), str) and item[key]:
            row[key] = item[key]
    # Many links are opaque google.com redirects; `domain` (web) or `source` (news) names the real site.
    site = item.get("domain") or item.get("source")
    if isinstance(site, str) and site:
        row["site"] = site
    return row


def _json_body(response: httpx.Response) -> dict[str, Any] | str:
    """Return a JSON object body, or a plain error for anything else."""
    try:
        data = response.json()
    except ValueError:
        return "Error: SearchApi returned a response that is not JSON"
    if not isinstance(data, dict):
        return _UNEXPECTED_RESPONSE
    return data
