"""Separately connected Atlassian sites registered through an ordinary plugin."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

import pytest
from pydantic import ValidationError

from mindroom.config.main import Config
from mindroom.custom_tools.atlassian import AtlassianToolkit
from mindroom.oauth.atlassian import atlassian_function_names, atlassian_oauth_provider
from mindroom.oauth.credential_binding import oauth_credential_binding
from mindroom.oauth.credential_lifecycle import oauth_credentials_worker_target
from mindroom.oauth.registry import oauth_provider_registry
from mindroom.tool_system.atlassian_connections import (
    AtlassianConnectionConfig,
    atlassian_connection_oauth_provider,
)
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.settings import (
    ToolConfigOverrideError,
    offered_functions,
    validate_authored_tool_entry_overrides,
)
from mindroom.tool_system.toolkits import toolkit_function_names
from mindroom.tool_system.worker_routing import resolve_worker_target
from tests.atlassian_test_support import (
    ALICE,
    BOB,
    CLOUD_ID,
    OTHER_CLOUD_ID,
    OTHER_SITE_URL,
    SITE_URL,
    FakeGateway,
    bearer,
    execution_identity,
    gateway_url,
    grant,
    publish_grant,
    runtime_paths,
    save_client_config,
    site,
    worker_target,
)
from tests.oauth_test_utils import oauth_authorization_url, publish_oauth_credentials
from tests.support.plugins import publish_test_plugins

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.plugins import ConfigPlugins
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, WorkerScope

DEFAULT_TOKEN = "default-connection-token"  # noqa: S105
PARTNER_TOKEN = "partner-connection-token"  # noqa: S105
CONNECTIONS = """
from mindroom.tool_system.atlassian_connections import (
    AtlassianConnectionConfig,
    atlassian_connection_oauth_provider,
    register_atlassian_connection_tools,
)

CONNECTIONS = (
    AtlassianConnectionConfig(
        name="partner",
        display_name="Partner Confluence",
        site_url="https://acme.atlassian.net/wiki",
        cloud_id="00000000-0000-4000-8000-000000000002",
        products=("confluence",),
        client_config_service="atlassian_oauth_client",
    ),
    AtlassianConnectionConfig(
        name="archive",
        display_name="Archive",
        site_url="https://archive.atlassian.net",
        write=False,
    ),
)

for connection in CONNECTIONS:
    register_atlassian_connection_tools(connection)


def register_oauth_providers(settings, runtime_paths):
    return [atlassian_connection_oauth_provider(connection) for connection in CONNECTIONS]
"""


def _plugin(tmp_path: Path, source: str = CONNECTIONS) -> tuple[Config, RuntimePaths]:
    plugin = tmp_path / "atlassian_sites"
    plugin.mkdir()
    (plugin / "mindroom.plugin.json").write_text(
        json.dumps({"name": "atlassian-sites", "tools_module": "sites.py", "oauth_module": "sites.py"}),
    )
    (plugin / "sites.py").write_text(source)
    (tmp_path / "config.yaml").write_text("agents: {}\n")
    return Config(plugins=[str(plugin)]), runtime_paths(tmp_path)


def _connection(**overrides: Any) -> AtlassianConnectionConfig:  # noqa: ANN401
    fields: dict[str, Any] = {"name": "partner", "display_name": "Partner", "site_url": OTHER_SITE_URL, **overrides}
    return AtlassianConnectionConfig(**fields)


def test_connection_config_normalizes_the_site_pin() -> None:
    """Site URLs reduce to their origin and cloud IDs to canonical lowercase UUIDs."""
    connection = _connection(site_url=" https://ACME.atlassian.net/wiki/ ", cloud_id=OTHER_CLOUD_ID.upper())

    assert connection.site_url == OTHER_SITE_URL
    assert connection.cloud_id == OTHER_CLOUD_ID
    assert connection.provider_id == "partner_atlassian"
    assert connection.products == ("jira", "confluence")
    assert connection.write is True
    assert connection.client_config_service is None
    assert connection.oauth_client_service == "partner_atlassian_oauth_client"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"name": "Partner"}, "name"),
        ({"name": "partner-site"}, "name"),
        ({"name": "a_name_that_is_far_too_long"}, "name"),
        ({"display_name": " "}, "display_name"),
        ({"site_url": None}, "site_url or cloud_id"),
        ({"site_url": "http://acme.atlassian.net"}, "https"),
        ({"site_url": "https://user:secret@acme.atlassian.net"}, "credentials"),
        ({"site_url": "https://acme.atlassian.net/?next=https://example.com"}, "query"),
        ({"cloud_id": "../../oauth/token"}, "UUID"),
        ({"products": ()}, "products"),
        ({"products": ("jira", "jira")}, "products"),
        ({"products": ("bitbucket",)}, "products"),
        ({"client_config_service": "partner_client"}, "client_config_service"),
        ({"scopes": ["read:jira-work"]}, "scopes"),
    ],
)
def test_connection_config_rejects_unsafe_or_ambiguous_values(overrides: dict[str, Any], message: str) -> None:
    """Invalid connections fail before any provider or tool is registered."""
    with pytest.raises(ValidationError, match=message):
        _connection(**overrides)


def test_connection_provider_is_independent_of_the_default_connection() -> None:
    """Each connection has its own provider ID, token store, callback, scopes, and by default its own app."""
    default = atlassian_oauth_provider()
    partner = atlassian_connection_oauth_provider(_connection(products=("confluence",), write=False))

    assert partner.id == "partner_atlassian"
    assert partner.display_name == "Partner"
    assert partner.credential_service == "partner_atlassian_oauth"
    assert partner.tool_config_service == "partner_atlassian"
    assert partner.redirect_path == "/api/oauth/partner_atlassian/callback"
    assert default.shared_client_config_services == ("atlassian_oauth_client",)
    assert partner.shared_client_config_services == ("partner_atlassian_oauth_client",)
    assert partner.requester_scoped_credentials is True
    assert partner.scopes == (
        "offline_access",
        "search:confluence",
        "read:confluence-content.all",
        "readonly:content.attachment:confluence",
    )
    assert {default.credential_service, default.redirect_path}.isdisjoint(
        {partner.credential_service, partner.redirect_path},
    )


def test_plugin_registers_prefixed_tools_and_providers_beside_the_builtin(tmp_path: Path) -> None:
    """Connections register plugin-owned tools and providers, leaving the built-in tool unchanged."""
    config, paths = _plugin(tmp_path)
    builtin_functions = builtin_tool_registry().entries["atlassian"].function_names

    plugins = publish_test_plugins(config, paths)
    partner = plugins.tools.entries["partner_atlassian"]
    archive = plugins.tools.entries["archive_atlassian"]
    providers = oauth_provider_registry(plugins, skip_broken_plugins=False)

    assert "partner_atlassian" not in builtin_tool_registry()
    assert partner.auth_provider == "partner_atlassian"
    assert partner.requires_primary_runtime is True
    assert partner.function_names == atlassian_function_names(("confluence",), prefix="partner_")
    assert archive.function_names == atlassian_function_names(write=False, prefix="archive_")
    assert not any(name.endswith("_write") for name in archive.function_names)
    assert partner.action_scoped_grants == partner.function_names
    assert archive.action_scoped_grants == archive.function_names
    assert set(partner.retired_functions.values()) == set(partner.function_names)
    assert set(archive.retired_functions.values()) == set(archive.function_names)
    assert plugins.tools.entries["atlassian"].function_names == builtin_functions
    assert {"atlassian", "partner_atlassian", "archive_atlassian"} <= set(providers)
    assert providers["archive_atlassian"].shared_client_config_services == ("archive_atlassian_oauth_client",)
    assert partner.helper_text is not None
    assert partner.helper_text.startswith("Each user connects their own")
    assert "write:jira-work" not in providers["archive_atlassian"].scopes

    assert "partner_atlassian" not in config_plugins(Config(), paths).tools


def test_connection_toolkit_exposes_only_its_prefixed_functions(tmp_path: Path) -> None:
    """The built toolkit matches its catalog entry, and function filters use the visible names."""
    config, paths = _plugin(tmp_path)
    save_client_config(paths)

    plugins = publish_test_plugins(config, paths)
    tool = _build("partner_atlassian", plugins)
    filtered = get_tool_by_name(
        "partner_atlassian",
        paths,
        worker_target=worker_target(),
        runs_in_worker=False,
        tool_config_overrides={"include_tools": ["partner_confluence_read"]},
        tools=plugins.tools,
    )

    assert tuple(tool.functions) == plugins.tools.entries["partner_atlassian"].function_names
    assert tool.name == "partner_atlassian"
    assert set(toolkit_function_names(filtered)) == {"partner_confluence_read"}


@pytest.mark.parametrize(
    ("name", "settings", "expected"),
    [
        ("atlassian", {"write": False, "jira_spaces": [], "confluence_spaces": ["DOCS"]}, {"confluence_read"}),
        ("atlassian", {"jira_spaces": None, "confluence_spaces": []}, {"jira_read", "jira_write"}),
        ("partner_atlassian", {"write": False}, {"partner_confluence_read"}),
        ("partner_atlassian", {"confluence_spaces": []}, set()),
        ("archive_atlassian", {"jira_spaces": []}, {"archive_confluence_read"}),
    ],
)
def test_catalog_predicts_functions_for_built_in_and_named_atlassian_connections(
    tmp_path: Path,
    name: str,
    settings: dict[str, object],
    expected: set[str],
) -> None:
    """Read-only mode and empty space limits apply to each connection's own functions."""
    config, paths = _plugin(tmp_path)
    plugins = publish_test_plugins(config, paths)
    tool = get_tool_by_name(
        name,
        paths,
        worker_target=worker_target(),
        runs_in_worker=False,
        tool_config_overrides=settings,
        tools=plugins.tools,
    )

    assert offered_functions(plugins.tools.entries[name], settings)[0] == set(toolkit_function_names(tool)) == expected


@pytest.mark.asyncio
async def test_connections_share_one_app_but_use_their_own_callbacks(tmp_path: Path) -> None:
    """The shared app client authorizes each connection with its own callback and requested scopes."""
    config, paths = _plugin(tmp_path)
    save_client_config(paths)

    plugins = publish_test_plugins(config, paths)
    providers = plugins.oauth_providers
    default_url = await oauth_authorization_url(providers["atlassian"], paths, state="a")
    partner_url = await oauth_authorization_url(providers["partner_atlassian"], paths, state="b")

    default_query = parse_qs(urlparse(default_url).query)
    partner_query = parse_qs(urlparse(partner_url).query)
    assert default_query["client_id"] == partner_query["client_id"] == ["atlassian-client"]
    assert default_query["redirect_uri"] == ["https://chat.example.com/api/oauth/atlassian/callback"]
    assert partner_query["redirect_uri"] == ["https://chat.example.com/api/oauth/partner_atlassian/callback"]
    assert "read:jira-work" in default_query["scope"][0]
    assert "read:jira-work" not in partner_query["scope"][0]


def test_connection_app_never_falls_back_to_the_default_app(tmp_path: Path) -> None:
    """A connection with its own app stays unconfigured until that app's credentials are stored."""
    config, paths = _plugin(tmp_path)
    manager = save_client_config(paths)

    plugins = publish_test_plugins(config, paths)
    archive = plugins.oauth_providers["archive_atlassian"]
    assert archive.client_config(paths) is None
    manager.save_credentials(
        "archive_atlassian_oauth_client",
        {"client_id": "archive-client", "client_secret": "archive-secret"},
    )
    archive_config = archive.client_config(paths)

    assert archive_config is not None
    assert archive_config.client_id == "archive-client"
    assert archive_config.redirect_uri == "https://chat.example.com/api/oauth/archive_atlassian/callback"


def test_duplicate_connection_names_are_rejected(tmp_path: Path) -> None:
    """Two connections with one name would share credentials, so registration fails."""
    source = CONNECTIONS.replace('name="archive"', 'name="partner"')
    config, paths = _plugin(tmp_path, source)

    with pytest.raises(Exception, match="'partner_atlassian' is registered multiple times"):
        publish_test_plugins(config, paths)


def _build(name: str, plugins: ConfigPlugins, requester_id: str | None = None) -> AtlassianToolkit:
    tool = get_tool_by_name(
        name,
        plugins.runtime_paths,
        worker_target=worker_target(requester_id) if requester_id else worker_target(),
        runs_in_worker=False,
        tools=plugins.tools,
    )
    assert isinstance(tool, AtlassianToolkit)
    return tool


async def _call(tool: AtlassianToolkit, function_name: str, **kwargs: object) -> dict[str, Any]:
    entrypoint = tool.functions[function_name]
    return json.loads(await entrypoint(**kwargs))


@pytest.mark.asyncio
async def test_default_grant_never_authorizes_another_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A connection without its own grant asks for its own login, even when the default one is connected."""
    config, paths = _plugin(tmp_path)
    manager = save_client_config(paths)
    publish_grant(atlassian_oauth_provider(), manager, DEFAULT_TOKEN)
    gateway = FakeGateway(sites_by_token={DEFAULT_TOKEN: [site(), site(OTHER_CLOUD_ID, OTHER_SITE_URL)]}).install(
        monkeypatch,
    )

    plugins = publish_test_plugins(config, paths)
    result = await _call(
        _build("partner_atlassian", plugins),
        "partner_confluence_read",
        action="search",
        cql="type = page",
    )

    assert result["oauth_connection_required"] is True
    assert result["provider"] == "partner_atlassian"
    assert "/api/oauth/partner_atlassian/authorize?connect_token=" in result["connect_url"]
    assert gateway.requests == []


@pytest.mark.asyncio
async def test_each_connection_uses_only_its_own_token_and_pinned_site(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tokens and sites never cross connections, even when one account can reach both sites."""
    config, paths = _plugin(tmp_path)
    manager = save_client_config(paths)
    both_sites = [site(), site(OTHER_CLOUD_ID, OTHER_SITE_URL, name="acme")]
    gateway = FakeGateway(sites_by_token={DEFAULT_TOKEN: both_sites, PARTNER_TOKEN: both_sites}).install(monkeypatch)
    for cloud_id in (CLOUD_ID, OTHER_CLOUD_ID):
        gateway.route("GET", gateway_url("confluence", "/wiki/rest/api/search", cloud_id), {"results": []})

    plugins = publish_test_plugins(config, paths)
    providers = plugins.oauth_providers
    publish_grant(providers["atlassian"], manager, DEFAULT_TOKEN)
    publish_grant(providers["partner_atlassian"], manager, PARTNER_TOKEN)
    default = AtlassianToolkit(
        provider=providers["atlassian"],
        function_prefix="",
        products=("confluence",),
        write=True,
        site_url=SITE_URL,
        cloud_id=None,
        runtime_paths=paths,
        credentials_manager=manager,
        worker_target=worker_target(),
        runtime_config=None,
    )
    partner_result = await _call(
        _build("partner_atlassian", plugins),
        "partner_confluence_read",
        action="search",
        cql="type = page",
    )
    default_result = await _call(default, "confluence_read", action="search", cql="type = page")

    assert partner_result["site"]["cloud_id"] == OTHER_CLOUD_ID
    assert default_result["site"]["cloud_id"] == CLOUD_ID
    calls = [(request.url.path.split("/")[3], bearer(request)) for request in gateway.product_requests()]
    assert calls == [(OTHER_CLOUD_ID, PARTNER_TOKEN), (CLOUD_ID, DEFAULT_TOKEN)]


@pytest.mark.asyncio
async def test_connection_never_falls_back_to_another_reachable_site(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grant that cannot reach the pinned site gets site_not_found, not the other site's data."""
    config, paths = _plugin(tmp_path)
    manager = save_client_config(paths)
    gateway = FakeGateway(sites_by_token={PARTNER_TOKEN: [site()]}).install(monkeypatch)
    gateway.route("GET", gateway_url("confluence", "/wiki/rest/api/search"), {"results": []})

    plugins = publish_test_plugins(config, paths)
    publish_grant(plugins.oauth_providers["partner_atlassian"], manager, PARTNER_TOKEN)
    result = await _call(
        _build("partner_atlassian", plugins),
        "partner_confluence_read",
        action="search",
        cql="type = page",
    )

    assert result["code"] == "site_not_found"
    assert result["configured_cloud_id"] == OTHER_CLOUD_ID
    assert gateway.product_requests() == []


@pytest.mark.asyncio
async def test_requesters_never_share_a_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One requester's grant for a connection never authorizes another requester's calls."""
    config, paths = _plugin(tmp_path)
    manager = save_client_config(paths)
    gateway = FakeGateway(sites_by_token={PARTNER_TOKEN: [site(OTHER_CLOUD_ID, OTHER_SITE_URL)]}).install(monkeypatch)

    plugins = publish_test_plugins(config, paths)
    publish_grant(plugins.oauth_providers["partner_atlassian"], manager, PARTNER_TOKEN)
    result = await _call(
        _build("partner_atlassian", plugins, requester_id="@bob:example.org"),
        "partner_confluence_read",
        action="get",
        page_id="1",
    )

    assert result["oauth_connection_required"] is True
    assert gateway.requests == []


@pytest.mark.asyncio
async def test_connection_tools_take_space_limits_for_their_own_products(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An agent entry can narrow a connection to read access and its products' spaces, but never widen it."""
    config, paths = _plugin(tmp_path)
    manager = save_client_config(paths)
    plugins = publish_test_plugins(config, paths)
    publish_grant(plugins.oauth_providers["partner_atlassian"], manager, PARTNER_TOKEN)
    gateway = FakeGateway(sites_by_token={PARTNER_TOKEN: [site(OTHER_CLOUD_ID, OTHER_SITE_URL)]}).install(monkeypatch)
    gateway.route("GET", gateway_url("confluence", "/wiki/rest/api/search", OTHER_CLOUD_ID), {"results": []})
    tool = get_tool_by_name(
        "partner_atlassian",
        paths,
        worker_target=worker_target(),
        runs_in_worker=False,
        tool_config_overrides={"write": False, "confluence_spaces": ["DOCS"]},
        tools=plugins.tools,
    )
    assert isinstance(tool, AtlassianToolkit)

    await _call(tool, "partner_confluence_read", action="search", cql="type = page")

    assert gateway.product_requests()[0].url.params["cql"] == 'space in ("DOCS") AND (type = page)'
    assert tuple(tool.functions) == atlassian_function_names(("confluence",), write=False, prefix="partner_")
    # The prompt shows toolkit instructions unnamed, so they name the connection's own functions.
    assert tool.instructions == "The `partner_confluence_*` functions may use only these Confluence spaces: DOCS."
    archive = _build("archive_atlassian", plugins)
    assert tuple(archive.functions) == atlassian_function_names(write=False, prefix="archive_")
    entries = plugins.tools.entries
    assert [field.name for field in entries["partner_atlassian"].agent_override_fields or ()] == ["confluence_spaces"]
    for name, overrides in (("partner_atlassian", {"jira_spaces": ["ENG"]}), ("archive_atlassian", {"write": True})):
        with pytest.raises(ToolConfigOverrideError, match="unknown authored override"):
            validate_authored_tool_entry_overrides(name, overrides, tool_metadata=entries)


SHARED_CONNECTION = """
from mindroom.tool_system.atlassian_connections import (
    AtlassianConnectionConfig,
    atlassian_connection_oauth_provider,
    register_atlassian_connection_tools,
)

TEAM = AtlassianConnectionConfig(
    name="team",
    display_name="Team Confluence",
    site_url="https://acme.atlassian.net",
    products=("confluence",),
    write=False,
    requester_scoped=False,
    client_config_service="atlassian_oauth_client",
)
register_atlassian_connection_tools(TEAM)


def register_oauth_providers(settings, runtime_paths):
    return [atlassian_connection_oauth_provider(TEAM)]
"""


def test_only_an_opted_out_connection_follows_the_agent_worker_scope() -> None:
    """requester_scoped=False stores a connection's tokens under the agent's worker scope; nothing else changes."""
    assert atlassian_oauth_provider().requester_scoped_credentials is True
    assert atlassian_connection_oauth_provider(_connection()).requester_scoped_credentials is True
    assert (
        atlassian_connection_oauth_provider(_connection(requester_scoped=False)).requester_scoped_credentials is False
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "bob_served", "other_agent_served"),
    [("shared", True, False), ("user", False, False), ("user_agent", False, False), (None, True, True)],
)
async def test_shared_connection_follows_the_agent_worker_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scope: WorkerScope | None,
    bob_served: bool,
    other_agent_served: bool,
) -> None:
    """Alice's grant serves Bob only on a shared or unscoped agent, and another agent only when both are unscoped.

    Connecting or resetting a binding that is not requester-owned needs an administrator or credential manager.
    """
    config, paths = _plugin(tmp_path, SHARED_CONNECTION)
    manager = save_client_config(paths)
    gateway = FakeGateway(sites_by_token={PARTNER_TOKEN: [site(OTHER_CLOUD_ID, OTHER_SITE_URL)]}).install(monkeypatch)
    gateway.route("GET", gateway_url("confluence", "/wiki/rest/api/search", OTHER_CLOUD_ID), {"results": []})
    plugins = publish_test_plugins(config, paths)
    provider = plugins.oauth_providers["team_atlassian"]
    tool_metadata = plugins.tools.entries["team_atlassian"]
    assert tool_metadata.helper_text is not None
    assert tool_metadata.helper_text.startswith("The Team Confluence account follows the agent's worker scope")

    def target(requester_id: str, agent_name: str = "assistant") -> ResolvedWorkerTarget:
        identity = replace(execution_identity(requester_id), agent_name=agent_name)
        return resolve_worker_target(scope, agent_name, execution_identity=identity)

    async def served(requester_id: str, agent_name: str = "assistant") -> bool:
        tool = get_tool_by_name(
            "team_atlassian",
            paths,
            worker_target=target(requester_id, agent_name),
            runs_in_worker=False,
            tools=plugins.tools,
        )
        assert isinstance(tool, AtlassianToolkit)
        assert ("currentUser() in JQL or CQL is that account" in (tool.instructions or "")) is bob_served
        result = await _call(tool, "team_confluence_read", action="search", cql="type = page")
        if result.get("oauth_connection_required"):
            return False
        assert result["site"]["cloud_id"] == OTHER_CLOUD_ID
        return True

    publish_oauth_credentials(
        provider,
        grant(PARTNER_TOKEN, provider),
        credentials_manager=manager,
        worker_target=target(ALICE),
    )

    credential_target = oauth_credentials_worker_target(provider, paths, target(ALICE))
    assert oauth_credential_binding(provider, credential_target).requester_owned is (not bob_served)
    assert await served(ALICE) is True
    assert await served(BOB) is bob_served
    assert await served(BOB, agent_name="other") is other_agent_served


def test_requester_scoped_toolkit_does_not_claim_a_shared_account(tmp_path: Path) -> None:
    """Only a connection that is not requester-scoped says currentUser() is not the requester, even on a shared agent."""
    paths = runtime_paths(tmp_path)
    toolkit = AtlassianToolkit(
        provider=atlassian_oauth_provider(),
        function_prefix="",
        products=("confluence",),
        write=True,
        site_url=SITE_URL,
        cloud_id=None,
        runtime_paths=paths,
        credentials_manager=save_client_config(paths),
        worker_target=resolve_worker_target("shared", "assistant", execution_identity=execution_identity()),
        runtime_config=None,
    )

    assert "currentUser()" not in (toolkit.instructions or "")
