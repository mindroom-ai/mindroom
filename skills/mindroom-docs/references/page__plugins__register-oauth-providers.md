> Plugins — Register OAuth providers. Public page: https://docs.mindroom.chat/plugins/ · Task map: `page__plugins__index.md`


## OAuth providers

An OAuth module defines providers, and MindRoom core handles the connect, callback, credential storage, status, and disconnect flows described in the [OAuth framework](https://docs.mindroom.chat/oauth-framework/#oauth-framework).
Declare the module in the manifest:

```json
{
  "name": "drive-plugin",
  "tools_module": "tools.py",
  "oauth_module": "oauth.py"
}
```

Then define `register_oauth_providers(settings, runtime_paths)`, which receives the plugin entry's `settings`:

```python
from __future__ import annotations

from mindroom.plugin_api import OAuthProvider


def register_oauth_providers(settings, runtime_paths):
    del runtime_paths
    return [
        OAuthProvider(
            id="acme_drive",
            display_name="Acme Drive",
            authorization_url="https://accounts.acme.example/oauth/authorize",
            token_url="https://accounts.acme.example/oauth/token",
            scopes=("files.read",),
            credential_service="acme_drive_oauth",
            tool_config_service="acme_drive",
            client_config_services=(
                settings.get("client_config_service", "acme_drive_oauth_client"),
            ),
            allowed_email_domains=tuple(settings.get("allowed_email_domains", [])),
            allowed_hosted_domains=tuple(settings.get("allowed_hosted_domains", [])),
        ),
    ]
```

The [OAuth framework](https://docs.mindroom.chat/oauth-framework/#oauth-framework) owns the service naming rules and the PKCE option.

- `tool_config_service` is optional and holds the tool's editable dashboard settings, such as size limits or capability toggles, separately from the tokens.
- `allowed_email_domains` and `allowed_hosted_domains` restrict which accounts may connect; read them from plugin `settings` so each deployment sets its own.

Never write tokens or client secrets to `config.yaml`, prompt files, logs, or tool responses.

Providers that publish protected-resource metadata can discover their endpoints and optionally register a client automatically:

```python
from mindroom.plugin_api import OAuthDiscoveryConfig, OAuthProvider, oauth_runtime_bootstrapper

provider = OAuthProvider(
    id="acme_drive",
    display_name="Acme Drive",
    authorization_url="",
    token_url="",
    scopes=("files.read",),
    credential_service="acme_drive_oauth",
    client_config_services=("acme_drive_oauth_client",),
    token_endpoint_auth_method="none",
    pkce_code_challenge_method="S256",
    runtime_bootstrapper=oauth_runtime_bootstrapper(
        OAuthDiscoveryConfig(
            resource="https://api.acme.example",
            token_endpoint_auth_method="none",
            pkce_code_challenge_method="S256",
        ),
    ),
)
```

A provider whose authorization server offers no registration endpoint but accepts client ID metadata documents also gets a client under the conditions in [OAuth Client Registration](https://docs.mindroom.chat/mcp/#oauth-client-registration), which include a public client, dynamic registration left enabled, and an HTTPS `MINDROOM_PUBLIC_URL` on a public DNS hostname; a plugin that relies on this states `"mindroom_plugin_api": "1.29"` in its manifest.

To opt into a specific registration method, set `OAuthDiscoveryConfig.client_registration` to `"dcr"` for Dynamic Client Registration or `"cimd"` for a client ID metadata document; `"auto"` is the default and prefers DCR for new clients.
Plugins that set this field declare `"mindroom_plugin_api": "1.68"` in their manifest.

An `access_verifier` is an async function that takes an `OAuthAccessVerificationContext` and returns an `OAuthAccessVerificationResult`, both available from `mindroom.plugin_api`.
Use `context.access_token` to check the configured destination, and return `ok`, `reauth_required`, `destination_mismatch`, or `temporarily_unavailable`.
Set a timeout on the check and use fixed, user-facing text in `detail`; never include provider responses or account or destination identifiers.
MindRoom rejects a new grant on a deterministic failure, including for the affected member of Connect all, and stores it when verification is temporarily unavailable. A live status check reports the issue without undoing a token refresh.

OAuth-backed tools set `setup_type=SetupType.OAUTH` and `auth_provider="<provider_id>"`.
When credentials are missing, return an instruction with a browser-openable connect link so the user can connect and retry the request.
Build the link with `oauth_connect_url(provider, runtime_paths, worker_target=...)` and the message with `build_oauth_connect_instruction(provider, connect_url)`, both from `mindroom.plugin_api`.

### Additional Google workspaces

Use `GoogleWorkspaceConfig` to add another Google account alongside the built-in Google tools.
Each workspace gets its own OAuth providers, stored connections, Connections page cards, and prefixed tool and function names, while reusing the built-in Google tool implementations.

One module can register both the tools and the OAuth providers:

```json
{
  "name": "google-workspaces",
  "tools_module": "workspaces.py",
  "oauth_module": "workspaces.py"
}
```

```python
# workspaces.py
from mindroom.plugin_api import (
    GoogleWorkspaceConfig,
    google_workspace_oauth_providers,
    register_google_workspace_tools,
)

WORKSPACES = (
    GoogleWorkspaceConfig(
        name="secondary",
        display_name="Secondary",
        client_config_service="secondary_google_oauth_client",
        allowed_hosted_domains=("secondary.example",),
        services=("gmail",),
    ),
)

for workspace in WORKSPACES:
    register_google_workspace_tools(workspace)


def register_oauth_providers(settings, runtime_paths):
    return tuple(
        provider
        for workspace in WORKSPACES
        for provider in google_workspace_oauth_providers(workspace)
    )
```

| Field | Description |
| --- | --- |
| `name` | Prefix for tool, provider, and function names: a lowercase letter followed by up to 15 lowercase letters, digits, or `_`; keep it stable because it identifies stored connections |
| `display_name` | Label prefix in the dashboard, such as **Secondary Gmail** |
| `client_config_service` | Credential service holding the workspace's OAuth client; must end with `_oauth_client` |
| `allowed_hosted_domains` | At least one Google hosted domain; signing in with a personal account or another organization's account fails without saving credentials |
| `services` | Any of `gmail`, `google_calendar`, `google_drive`, `google_docs`, `google_sheets`, and `google_tasks`, without duplicates; defaults to all six |

To set up a workspace:

1. Provision its OAuth client through a [shared credential seed](https://docs.mindroom.chat/oauth-framework/#credential-seeds) with `client_id` and `client_secret` under the `client_config_service`.
2. For each service, enable the matching Google API and register its callback on that client, such as `https://your-host/api/oauth/secondary_google_gmail/callback`.
3. Enable the plugin and add the prefixed tools, such as `secondary_gmail` beside `gmail`, to the agent's tools.

When a workspace tool needs a login, it returns its own chat authorization link.
Workspace tools never fall back to the default Google client or a global service account, and like the built-in Google tools they always run in the primary runtime.
Functions are prefixed, such as `secondary_gmail_read` and `secondary_gmail_send`, so approval rules, script-tool allowlists, and function filters must use those names; a rule for `gmail_send` does not match `secondary_gmail_send`.

### Google Cloud tools

A plugin tool that calls Google Cloud client libraries, such as `google-cloud-storage`, can reuse the built-in read-only **Google Cloud** connection instead of defining its own OAuth provider.
See [Google Services OAuth](https://docs.mindroom.chat/deployment/google-services-oauth/#providers) for the connection's scope, client setup, service-account option, and account restrictions.

Subclass `GoogleCloudToolkit`, set `_oauth_provider` and `_oauth_tool_name`, and pass the managed constructor values through:

```python
import json

from mindroom.custom_tools.google_service import GoogleCloudToolkit
from mindroom.plugin_api import google_cloud_oauth_provider


class CloudStorageBrowserTools(GoogleCloudToolkit):
    _oauth_provider = google_cloud_oauth_provider()
    _oauth_tool_name = "cloud_storage_browser"

    def __init__(self, *, project, runtime_paths, credentials_manager, worker_target, runtime_config, **kwargs):
        self.project = project
        super().__init__(
            name="cloud_storage_browser",
            tools=[self.list_buckets],
            runtime_paths=runtime_paths,
            credentials_manager=credentials_manager,
            worker_target=worker_target,
            runtime_config=runtime_config,
            **kwargs,
        )

    def list_buckets(self) -> str:
        """List the Cloud Storage buckets in the configured project."""
        from google.api_core.exceptions import GoogleAPIError
        from google.cloud import storage

        try:
            client = self._google_cloud_client(
                "storage",
                lambda creds: storage.Client(project=self.project, credentials=creds),
            )
            return json.dumps({"buckets": [bucket.name for bucket in client.list_buckets()]})
        except GoogleAPIError as exc:
            return self._google_cloud_error_result("Cloud Storage", "list_buckets", exc)
```

Register the tool in the same module with an OAuth setup, the Google Cloud provider, the primary runtime, and the four managed init args that the constructor receives:

```python
from mindroom.plugin_api import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
    register_tool_with_metadata,
)


@register_tool_with_metadata(
    name="cloud_storage_browser",
    display_name="Cloud Storage Browser",
    description="List Google Cloud Storage buckets",
    category=ToolCategory.DEVELOPMENT,
    status=ToolStatus.REQUIRES_CONFIG,
    file_access=ToolFileAccess.NONE,
    setup_type=SetupType.OAUTH,
    auth_provider="google_cloud",
    requires_primary_runtime=True,
    config_fields=[ConfigField(name="project", label="Project", type="text", required=True)],
    managed_init_args=(
        ToolManagedInitArg.RUNTIME_PATHS,
        ToolManagedInitArg.CREDENTIALS_MANAGER,
        ToolManagedInitArg.WORKER_TARGET,
        ToolManagedInitArg.RUNTIME_CONFIG,
    ),
    dependencies=[
        "google-cloud-storage",
        "google-api-python-client",
        "google-auth-httplib2",
    ],
)
def cloud_storage_browser_tools() -> type[CloudStorageBrowserTools]:
    return CloudStorageBrowserTools
```

The base class provides three helpers:

| Method | What it does |
| --- | --- |
| `self._google_cloud_credentials()` | Returns credentials for the requester's connection or the configured service account; when the account is not connected, the tool call returns the standard connect prompt instead |
| `self._google_cloud_client(name, factory)` | Returns a client built by `factory(credentials)` and reuses it only for the same requester's current connection |
| `self._google_cloud_error_result(service_name, operation, exc)` | Returns a JSON error that exposes only the HTTP status, and turns an HTTP 401 into a reconnect prompt |

The plugin must list and install its own client library, such as `google-cloud-storage`, and also the Google packages the base class relies on: `google-api-python-client` and `google-auth-httplib2`.
MindRoom installs them only as extras of its built-in Google tools, so a clean install without them fails to load the tool; see [Dependencies](#dependencies).
Build clients only from the credentials the helpers return, without copies such as `with_quota_project`, and call them from the tool function itself rather than background threads or transfer managers; otherwise an expired or revoked connection returns a generic error instead of a connect prompt.

### Additional Atlassian connections

Use `AtlassianConnectionConfig` the same way to add another Atlassian Cloud site alongside the built-in `atlassian` tool.
See [Atlassian Cloud](https://docs.mindroom.chat/tools/atlassian/#add-more-connections) for the plugin example, fields, and callback setup.
