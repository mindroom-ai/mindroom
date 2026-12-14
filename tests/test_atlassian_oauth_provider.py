"""Tests for the built-in Atlassian Cloud OAuth 2.0 (3LO) provider."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from mindroom.config.main import Config
from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.oauth.atlassian import _ATLASSIAN_FUNCTIONS, AtlassianProduct, atlassian_oauth_provider
from mindroom.tool_system.plugins import config_plugins
from tests.oauth_test_utils import oauth_authorization_url


def _runtime_paths(tmp_path: Path) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={"MINDROOM_PUBLIC_URL": "https://chat.example.com"},
    )


def test_default_provider_declares_per_user_atlassian_contract() -> None:
    """The built-in provider uses Atlassian 3LO endpoints and requester-only token storage."""
    provider = atlassian_oauth_provider()

    assert provider.id == "atlassian"
    assert provider.display_name == "Atlassian"
    assert provider.authorization_url == "https://auth.atlassian.com/authorize"
    assert provider.token_url == "https://auth.atlassian.com/oauth/token"  # noqa: S105
    assert provider.credential_service == "atlassian_oauth"
    assert provider.tool_config_service == "atlassian"
    assert provider.client_config_services == ()
    assert provider.shared_client_config_services == ("atlassian_oauth_client",)
    assert provider.requester_scoped_credentials is True
    assert dict(provider.extra_auth_params) == {"audience": "api.atlassian.com", "prompt": "consent"}
    assert provider.redirect_path == "/api/oauth/atlassian/callback"


def test_default_provider_requests_minimal_scopes_for_every_function() -> None:
    """Classic scopes cover everything except Confluence page and comment writes."""
    provider = atlassian_oauth_provider()
    assert provider.required_scopes == (
        "offline_access",
        "read:jira-work",
        "write:jira-work",
        "search:confluence",
        "read:confluence-content.all",
        "readonly:content.attachment:confluence",
        "read:space:confluence",
        "write:page:confluence",
        "write:comment:confluence",
    )
    assert provider.scopes == (*provider.required_scopes, "write:confluence-file")
    assert provider.optional_scopes == {"write:confluence-file": "Confluence attachment uploads"}


@pytest.mark.parametrize(
    ("products", "write", "expected"),
    [
        (("jira",), False, ("offline_access", "read:jira-work")),
        (("jira",), True, ("offline_access", "read:jira-work", "write:jira-work")),
        (
            ("confluence",),
            False,
            (
                "offline_access",
                "search:confluence",
                "read:confluence-content.all",
                "readonly:content.attachment:confluence",
            ),
        ),
    ],
)
def test_scopes_follow_enabled_products_and_write_access(
    products: tuple[AtlassianProduct, ...],
    write: bool,
    expected: tuple[str, ...],
) -> None:
    """Connections request only the scopes their enabled functions call."""
    provider = atlassian_oauth_provider(products=products, write=write)
    assert provider.scopes == provider.required_scopes == expected
    assert not provider.optional_scopes


def test_builtin_registry_exposes_atlassian_provider(tmp_path: Path) -> None:
    """The built-in provider is available without a plugin."""
    paths = _runtime_paths(tmp_path)
    providers = config_plugins(Config.model_validate({}, context={"runtime_paths": paths}), paths).oauth_providers

    assert providers["atlassian"].credential_service == "atlassian_oauth"


@pytest.mark.parametrize("include_optional_scopes", [False, True])
def test_authorization_url_carries_audience_consent_and_callback(tmp_path: Path, include_optional_scopes: bool) -> None:
    """Atlassian requires the API audience and consent prompt on every authorization request."""
    paths = _runtime_paths(tmp_path)
    get_runtime_credentials_manager(paths).save_credentials(
        "atlassian_oauth_client",
        {"client_id": "atlassian-client", "client_secret": "atlassian-secret"},
    )
    provider = atlassian_oauth_provider()

    url = asyncio.run(
        oauth_authorization_url(provider, paths, state="opaque-state", include_optional_scopes=include_optional_scopes),
    )

    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == "https://auth.atlassian.com/authorize"
    assert query["audience"] == ["api.atlassian.com"]
    assert query["prompt"] == ["consent"]
    assert query["response_type"] == ["code"]
    assert query["client_id"] == ["atlassian-client"]
    assert query["state"] == ["opaque-state"]
    assert query["redirect_uri"] == ["https://chat.example.com/api/oauth/atlassian/callback"]
    assert query["scope"] == [" ".join(provider.scopes if include_optional_scopes else provider.required_scopes)]
    assert ("write:confluence-file" in query["scope"][0].split()) is include_optional_scopes


def test_docs_scope_table_lists_each_scope_s_functions() -> None:
    """The Scopes table on the tool's docs page names exactly the functions that request each scope."""
    page = (Path(__file__).parent.parent / "docs/tools/atlassian.md").read_text(encoding="utf-8")
    rows = {
        match.group(1): set(re.findall(r"`([a-z_]+)`", match.group(2)))
        for match in re.finditer(r"^\| `([^`]+)` \| (?:classic|granular) \| (.*) \|$", page, re.MULTILINE)
        if match.group(1) != "offline_access"
    }

    assert rows == {
        scope: {function.name for function in _ATLASSIAN_FUNCTIONS if scope in function.scopes}
        for scope in {scope for function in _ATLASSIAN_FUNCTIONS for scope in function.scopes}
    }
