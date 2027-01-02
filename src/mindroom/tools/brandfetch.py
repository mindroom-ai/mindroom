"""Brandfetch brand assets and search toolkit."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

import httpx

from mindroom.logging_config import omit_httpx_request_path
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.declarations import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.native_helpers import (
    UNSET,
    UnsetType,
    error_json,
    json_dumps,
    require_non_empty,
    resolve_toggle,
    restrict_actions,
    safe_path_segment,
)
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = ["brandfetch_tools"]

_LookupAction = Literal["by_identifier", "by_brand"]


def _validate_base_url(value: str) -> str:
    cleaned = require_non_empty(value, "base_url").rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        msg = "Invalid Brandfetch base_url."
        raise ValueError(msg)
    return cleaned


class _BrandfetchTools(Toolkit):
    """Retrieve brand assets by identifier or search brands by name via Brandfetch API v2."""

    def __init__(
        self,
        api_key: str | None = None,
        client_id: str | None = None,
        base_url: str = "https://api.brandfetch.io/v2",
        timeout: float | None = 20.0,
        enable_search_by_identifier: bool | None | UnsetType = UNSET,
        enable_search_by_brand: bool | None | UnsetType = UNSET,
        all: bool | None | UnsetType = UNSET,  # noqa: A002
    ) -> None:
        self.api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self.client_id = client_id.strip() if isinstance(client_id, str) and client_id.strip() else None
        self.base_url = _validate_base_url(base_url)
        self.timeout = httpx.Timeout(timeout)
        self.brand_url = f"{self.base_url}/brands"
        self.search_url = f"{self.base_url}/search"

        enable_all = resolve_toggle(all, default=False)
        self._enabled_actions: tuple[_LookupAction, ...] = tuple(
            action
            for action, value, default in (
                ("by_identifier", enable_search_by_identifier, True),
                ("by_brand", enable_search_by_brand, False),
            )
            if resolve_toggle(value, default=default, enable_all=enable_all)
        )
        tools: list[Any] = [self.brandfetch_lookup] if self._enabled_actions else []
        super().__init__(name="brandfetch", tools=tools)

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Restrict ``brandfetch_lookup`` schema and description to enabled actions."""
        if function.name == "brandfetch_lookup":
            return restrict_actions(function, self._enabled_actions)
        return function

    def _status_error(self, status_code: int, *, action: _LookupAction, query: str) -> str:
        if status_code == 404:
            if action == "by_identifier":
                return error_json(f"Brand not found for identifier: {query}")
            return error_json(f"No brands found for name: {query}")
        if status_code == 401:
            return error_json("Invalid API key" if action == "by_identifier" else "Invalid client ID")
        if status_code == 429:
            return error_json("Rate limit exceeded")
        return error_json(f"API error: {status_code}")

    def brandfetch_lookup(
        self,
        query: str,
        action: _LookupAction,
    ) -> str:
        """Retrieve Brandfetch brand assets or search brands by name.

        Actions:
        - `by_identifier`: Fetch brand assets for domain, brand ID, ISIN, or ticker `query` (requires `api_key`).
        - `by_brand`: Search brands by name `query` (requires `client_id` and `enable_search_by_brand`).
        """
        try:
            url, headers, params = self._request_spec(action, query)
            with httpx.Client(timeout=self.timeout) as client:
                request = client.build_request("GET", url, headers=headers, params=params)
                with omit_httpx_request_path(request.url):
                    response = client.send(request)
                response.raise_for_status()
                return json_dumps(response.json())
        except httpx.HTTPStatusError as exc:
            return self._status_error(exc.response.status_code, action=action, query=query)
        except (httpx.RequestError, ValueError) as exc:
            return error_json(str(exc))

    def _request_spec(
        self,
        action: _LookupAction,
        query: str,
    ) -> tuple[str, dict[str, str] | None, dict[str, str] | None]:
        safe_query = safe_path_segment(require_non_empty(query, "query"), "query")
        if action == "by_identifier":
            if "by_identifier" not in self._enabled_actions:
                msg = "Brandfetch search by identifier is disabled."
                raise ValueError(msg)
            if not self.api_key:
                msg = "API key is required for brand search by identifier."
                raise ValueError(msg)
            return f"{self.brand_url}/{safe_query}", {"Authorization": f"Bearer {self.api_key}"}, None
        if "by_brand" not in self._enabled_actions:
            msg = "Brandfetch search by brand name is disabled."
            raise ValueError(msg)
        if not self.client_id:
            msg = "Client ID is required for brand search by name."
            raise ValueError(msg)
        return f"{self.search_url}/{safe_query}", None, {"c": self.client_id}


@register_tool_with_metadata(
    name="brandfetch",
    file_access=ToolFileAccess.NONE,
    display_name="Brandfetch",
    description="Retrieve brand data including logos, colors, and fonts by domain or name",
    category=ToolCategory.RESEARCH,
    status=ToolStatus.REQUIRES_CONFIG,
    setup_type=SetupType.API_KEY,
    icon="FaPalette",
    icon_color="text-blue-500",
    config_fields=[
        ConfigField(
            name="api_key",
            env=("BRANDFETCH_API_KEY",),
            label="API Key",
            type="password",
            required=False,
            description="Brandfetch API key for Brand API",
        ),
        ConfigField(
            name="client_id",
            env=("BRANDFETCH_CLIENT_ID",),
            label="Client ID",
            type="text",
            required=False,
            description="Brandfetch Client ID for Brand Search API",
        ),
        bool_config_field("enable_search_by_identifier", "Enable Search by Identifier"),
        bool_config_field("enable_search_by_brand", "Enable Search by Brand", default=False),
        ConfigField(
            name="base_url",
            label="Base URL",
            type="url",
            required=False,
            default="https://api.brandfetch.io/v2",
        ),
        ConfigField(
            name="timeout",
            label="Timeout",
            type="number",
            required=False,
            default=20.0,
        ),
        bool_config_field("all", "All", default=False),
    ],
    dependencies=[],
    docs_url="https://docs.mindroom.chat/tools/media-and-content/#brandfetch",
    helper_text="Get API keys from [Brandfetch Developers](https://developers.brandfetch.com/)",
    function_names=("brandfetch_lookup",),
    action_scoped_grants=("brandfetch_lookup",),
)
def brandfetch_tools() -> type[Toolkit]:
    """Return Brandfetch tools for brand data retrieval."""
    return _BrandfetchTools
