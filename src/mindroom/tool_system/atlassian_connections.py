"""Register additional, separately connected Atlassian Cloud sites through an ordinary plugin.

Each connection gets its own OAuth provider, stored credentials, site pin, and
prefixed function names. The built-in ``atlassian`` tool and its stored
connections are never changed.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mindroom.config.retired_tool_renames import RETIRED_CONSOLIDATED_FUNCTIONS
from mindroom.custom_tools.atlassian_spaces import atlassian_disabled_function_rules
from mindroom.oauth.atlassian import (
    ATLASSIAN_PRODUCTS,
    AtlassianProduct,
    atlassian_function_names,
    atlassian_oauth_provider,
    normalize_cloud_id,
    normalize_site_url,
)
from mindroom.oauth.atlassian_sites import AtlassianSitePin, make_atlassian_access_verifier
from mindroom.tool_system.registration import register_tool_with_metadata
from mindroom.tool_system.registry import builtin_tool_registry, plugin_load_active

__all__ = ["AtlassianConnectionConfig", "atlassian_connection_oauth_provider", "register_atlassian_connection_tools"]

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.custom_tools.atlassian import AtlassianToolkit
    from mindroom.oauth.providers import OAuthProvider
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget


class AtlassianConnectionConfig(BaseModel):
    """Non-secret configuration for one separately connected Atlassian Cloud site."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,15}$")
    display_name: str = Field(min_length=1)
    site_url: str | None = None
    cloud_id: str | None = None
    products: tuple[AtlassianProduct, ...] = ATLASSIAN_PRODUCTS
    write: bool = True
    requester_scoped: bool = True
    client_config_service: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]*_oauth_client$")

    @field_validator("site_url")
    @classmethod
    def canonical_site_url(cls, site_url: str | None) -> str | None:
        """Keep only the HTTPS origin, which is what Atlassian reports for each accessible site."""
        return normalize_site_url(site_url) if site_url else None

    @field_validator("cloud_id")
    @classmethod
    def canonical_cloud_id(cls, cloud_id: str | None) -> str | None:
        """Require a UUID, since the cloud ID becomes part of every gateway path."""
        return normalize_cloud_id(cloud_id) if cloud_id else None

    @field_validator("products")
    @classmethod
    def unique_products(cls, products: tuple[AtlassianProduct, ...]) -> tuple[AtlassianProduct, ...]:
        """Reject empty or duplicate product declarations before registering anything."""
        if not products or len(set(products)) != len(products):
            msg = "products must contain at least one of jira and confluence, without duplicates"
            raise ValueError(msg)
        return products

    @model_validator(mode="after")
    def pinned_site(self) -> AtlassianConnectionConfig:
        """Require a site pin, so a connection never acts on whichever site an account happens to reach."""
        if self.site_url is None and self.cloud_id is None:
            msg = "an Atlassian connection requires site_url or cloud_id"
            raise ValueError(msg)
        return self

    @property
    def provider_id(self) -> str:
        """Return the provider ID, which is also this connection's tool name and settings service."""
        return f"{self.name}_atlassian"

    @property
    def oauth_client_service(self) -> str:
        """Return the service holding this connection's Atlassian app credentials.

        Each connection defaults to its own app, since an Atlassian app may accept only one callback URL.
        """
        return self.client_config_service or f"{self.provider_id}_oauth_client"


def atlassian_connection_oauth_provider(connection: AtlassianConnectionConfig) -> OAuthProvider:
    """Build this connection's provider for a plugin's OAuth registration callback."""
    return atlassian_oauth_provider(
        provider_id=connection.provider_id,
        display_name=connection.display_name,
        products=connection.products,
        write=connection.write,
        client_config_service=connection.oauth_client_service,
        requester_scoped=connection.requester_scoped,
        access_verifier=make_atlassian_access_verifier(
            products=connection.products,
            pin=AtlassianSitePin(site_url=connection.site_url, cloud_id=connection.cloud_id),
            function_prefix=f"{connection.name}_",
        ),
    )


def _connection_tool_factory(connection: AtlassianConnectionConfig) -> Callable[[], type[AtlassianToolkit]]:
    """Keep toolkit imports lazy, like the built-in tool registry."""

    def factory() -> type[AtlassianToolkit]:
        from mindroom.custom_tools.atlassian import AtlassianToolkit  # noqa: PLC0415

        prefix = f"{connection.name}_"

        class AtlassianConnectionTools(AtlassianToolkit):
            def __init__(
                self,
                *,
                runtime_paths: RuntimePaths,
                credentials_manager: CredentialsManager | None = None,
                worker_target: ResolvedWorkerTarget | None = None,
                runtime_config: Config | None = None,
                write: bool = True,
                jira_spaces: list[str] | None = None,
                confluence_spaces: list[str] | None = None,
            ) -> None:
                super().__init__(
                    provider=atlassian_connection_oauth_provider(connection),
                    function_prefix=prefix,
                    products=connection.products,
                    # An agent's tool entry can only narrow the connection's write access.
                    write=connection.write and write,
                    site_url=connection.site_url,
                    cloud_id=connection.cloud_id,
                    runtime_paths=runtime_paths,
                    credentials_manager=credentials_manager,
                    worker_target=worker_target,
                    runtime_config=runtime_config,
                    jira_spaces=jira_spaces,
                    confluence_spaces=confluence_spaces,
                )

            def offered_function(self, function: ToolFunction) -> ToolFunction:
                offered = super().offered_function(function)
                return replace(offered, builtin_origin=("atlassian", function.name.removeprefix(prefix)))

        AtlassianConnectionTools.__name__ = f"{connection.name}_AtlassianConnectionTools"
        return AtlassianConnectionTools

    return factory


def register_atlassian_connection_tools(connection: AtlassianConnectionConfig) -> None:
    """Register one connection's tool from a plugin tools module, using its normal ownership."""
    if not plugin_load_active("register_atlassian_connection_tools"):
        return
    base = builtin_tool_registry().entries["atlassian"]
    products = " and ".join(product.capitalize() for product in connection.products)
    # Only the space limits of the connection's own products.
    space_fields = {f"{product}_spaces" for product in connection.products}
    prefix = f"{connection.name}_"
    names = atlassian_function_names(connection.products, write=connection.write, prefix=prefix)
    name_set = set(names)
    retired_functions = {
        f"{prefix}{old}": f"{prefix}{new}"
        for old, new in RETIRED_CONSOLIDATED_FUNCTIONS["atlassian"].items()
        if f"{prefix}{new}" in name_set
    }
    register_tool_with_metadata(
        name=connection.provider_id,
        display_name=connection.display_name,
        description=f"{products} on {connection.site_url or connection.cloud_id} as the connected user",
        category=base.category,
        status=base.status,
        setup_type=base.setup_type,
        file_access=base.file_access,
        requires_primary_runtime=True,
        auth_provider=connection.provider_id,
        icon=base.icon,
        icon_color=base.icon_color,
        config_fields=[field for field in base.config_fields or () if field.name == "write"]
        if connection.write
        else [],
        agent_override_fields=[field for field in base.agent_override_fields or () if field.name in space_fields],
        managed_init_args=base.managed_init_args,
        docs_url=base.docs_url,
        helper_text=(
            (
                f"Each user connects their own {connection.display_name} account. "
                if connection.requester_scoped
                else f"The {connection.display_name} account follows the agent's worker scope; "
                "on a shared agent, its credential managers connect one account for every requester. "
            )
            + f"Store the Atlassian OAuth 2.0 (3LO) app client ID and secret in {connection.oauth_client_service}."
        ),
        function_names=names,
        action_scoped_grants=names,
        retired_functions=retired_functions,
        disabled_function_rules=atlassian_disabled_function_rules(prefix=prefix),
    )(_connection_tool_factory(connection))
