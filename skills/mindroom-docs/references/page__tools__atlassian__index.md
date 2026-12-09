# Atlassian Cloud

The `atlassian` tool searches, reads, and updates Jira and Confluence Cloud as the person who asked.
Each requester connects their own Atlassian account through OAuth 2.0 (3LO), so agents see and change only what that person can in Atlassian.
Additional Atlassian sites can be added as separate, independently connected tools through a small plugin.
OAuth connection mechanics shared with other providers are on [OAuth Integration Framework](https://docs.mindroom.chat/oauth-framework/).

<video controls playsinline preload="metadata" aria-label="The agent answers a travel policy question from Confluence and Drive, with sources" style="width: 100%" poster="https://github.com/user-attachments/assets/59921dee-7062-4327-80eb-b53c6e2cd392" data-poster-light="https://github.com/user-attachments/assets/59921dee-7062-4327-80eb-b53c6e2cd392" data-poster-dark="https://github.com/user-attachments/assets/b74ba2fc-af0b-471e-8779-cff61de0c698">
  <source src="https://github.com/user-attachments/assets/1e0337e0-30d6-400f-88df-8374cd728158" type="video/mp4" media="(prefers-color-scheme: dark)">
  <source src="https://github.com/user-attachments/assets/5a12e5b4-f8cd-4e88-9837-80e2f7678036" type="video/mp4">
</video>

Their function names do not collide with the `atlassian` functions, so an agent can have both.

## What It Does

| Function | Product | Changes data | Actions |
| --- | --- | --- | --- |
| `jira_read` | Jira | no | `search` (JQL with `next_page_token` paging) and `get` (read one issue's fields and available transitions). |
| `jira_write` | Jira | yes | `create`, `update`, `comment`, `transition` (by transition ID, transition name, or target status name), and `upload_attachment` (see [Attachments](#attachments)). |
| `confluence_read` | Confluence | no | `search` (CQL with `cursor` paging and author/owner/editor metadata), `get` (page storage-format body, space, version, and people), `list_attachments` (with `cursor` paging), and `download_attachment` (see [Attachments](#attachments)). |
| `confluence_write` | Confluence | yes | `create` (publish a page in a space, optionally under a parent), `update` (replace title and whole body as a new version), `comment` (add a footer comment), and `upload_attachment` (see [Attachments](#attachments)). |

Jira descriptions and comments are plain text, with blank lines separating paragraphs.
Confluence bodies use the Confluence storage format, which is XHTML such as `<p>Hello</p>`.
`confluence_write(action="update")` needs the page's current version number plus one, taken from `confluence_read(action="get")`.
`jira_write(action="transition")` matches an exact transition ID first, then a transition name, then a target status that only one transition leads to, ignoring case for names and statuses.
When several transitions share that name or target status, it returns `transition_ambiguous` with the candidates and changes nothing.
Every result is a JSON object with `status` set to `ok` or `error`, and successful results name the `product` and the `site` that answered.

## Set Up The Atlassian App

An administrator creates one Atlassian OAuth 2.0 (3LO) app for the MindRoom installation.

1. Open the [Atlassian developer console](https://developer.atlassian.com/console/myapps/) and create an **OAuth 2.0 integration**.
2. Under **Authorization**, configure OAuth 2.0 (3LO) with the callback URL `https://mindroom.example.com/api/oauth/atlassian/callback`, replacing the origin with your public MindRoom origin.
3. Under **Permissions**, add the Jira API and the Confluence API, and enable the scopes listed in [Scopes](#scopes).
4. Under **Distribution**, enable sharing so that people other than the app owner can connect.
5. Under **Settings**, copy the client ID and secret.

For a local installation, the callback URL is `http://localhost:8765/api/oauth/atlassian/callback`.
A hosted installation must set `MINDROOM_PUBLIC_URL`, from which MindRoom derives the callback URL, and the URL registered on the app must match exactly.
MindRoom always uses this callback and ignores any `redirect_uri` stored with the app credentials.

Store the client ID and secret in the `atlassian_oauth_client` credential service through the dashboard credentials page.
For non-interactive deployments, seed it at startup with a [credential seed](https://docs.mindroom.chat/oauth-framework/#credential-seeds):

```json
[
  {
    "service": "atlassian_oauth_client",
    "credentials": {
      "client_id": {"env": "ATLASSIAN_CLIENT_ID"},
      "client_secret": {"env": "ATLASSIAN_CLIENT_SECRET"}
    }
  }
]
```

## Scopes

MindRoom requests only the scopes that the enabled functions call, plus `offline_access` for token refresh.
Scopes are classic wherever the API accepts them; Confluence page and comment writes accept only granular scopes.

| Scope | Type | Used by |
| --- | --- | --- |
| `offline_access` | classic | Token refresh |
| `read:jira-work` | classic | `jira_read`, `jira_write` |
| `write:jira-work` | classic | `jira_write` |
| `search:confluence` | classic | `confluence_read`, `confluence_write` |
| `read:confluence-content.all` | classic | `confluence_read`, `confluence_write` |
| `readonly:content.attachment:confluence` | classic | `confluence_read` (download_attachment action) |
| `read:space:confluence` | granular | `confluence_write` (create action), to resolve a space key |
| `write:page:confluence` | granular | `confluence_write` (create and update actions) |
| `write:comment:confluence` | granular | `confluence_write` (comment action) |
| `write:confluence-file` | classic | `confluence_write` (upload_attachment action) |

A stored connection that lacks a required scope counts as disconnected, and the tool asks the requester to connect again.
`write:confluence-file` is optional and requested on demand: existing connections keep working, and only a Confluence upload asks a user who lacks it to connect again.
Enable that scope in the Atlassian app before using Confluence uploads.

## Configure The Default Connection

Add the tool to an agent:

```yaml
agents:
  assistant:
    tools:
      - atlassian:
          site_url: https://example.atlassian.net
```

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `site_url` | `url` | `null` | Atlassian Cloud site as its `https://<name>.atlassian.net` URL; any path such as `/wiki` is ignored. |
| `cloud_id` | `text` | `null` | Atlassian cloud ID (a UUID) of the site; when `site_url` is also set, the site must match both. |

Both options are optional and can also be set for every agent through `defaults.tools` or the tool's dashboard settings.
A site URL that is not HTTPS or a cloud ID that is not a UUID keeps the tool from loading and logs a warning.

Which site the tool uses:

- With neither option set, Jira and Confluence calls each use the only site of that product the connected account can reach, so one Jira site and a different Confluence site work without a pin.
- When the account can reach several sites for the product being called, it returns `site_selection_required` with the available sites; set `site_url` or `cloud_id` to choose one.
- When the configured site is not reachable with the connected account, or `site_url` and `cloud_id` name different sites, it returns `site_not_found` with the `available_sites` Atlassian reports and never falls back to another site.

Atlassian reports every site by its atlassian.net URL, so a custom-domain `site_url` never matches; use the site's atlassian.net URL or its `cloud_id` instead.

## Limit What An Agent Can Do

Set `write` and the space lists on an agent's tool entry to fix what that agent may do for every requester, such as a team agent that everyone connects their own account to:

```yaml
agents:
  docs_helper:
    tools:
      - atlassian:
          site_url: https://example.atlassian.net
          write: false
          confluence_spaces: [DOCS, ENG]
          jira_spaces: []
```

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `write` | `boolean` | `true` | `false` offers only the functions that do not change data. |
| `jira_spaces` | `string[]` | `null` | Keys of the only Jira spaces (formerly projects), such as `ENG`, the agent may use; `[]` removes the Jira functions. |
| `confluence_spaces` | `string[]` | `null` | Keys of the only Confluence spaces, such as `DOCS`, the agent may use; `[]` removes the Confluence functions. |

- An unset space list allows every space the requester (or the [shared account](#share-one-account)) can reach.
- With a list, searches return only results in those spaces, and reads, downloads, and writes of anything elsewhere return `space_not_allowed` and change nothing.
- The agent still acts as the requester (or the shared account), so it reaches only spaces that are both listed and open to that account in Atlassian.
- A space key is the part after `/spaces/` in a space's URL, such as `DOCS` in `https://example.atlassian.net/wiki/spaces/DOCS`, and every Jira issue key starts with its space key.
- Config validation rejects an entry that cannot be a space key, such as a name with spaces in it.
- An issue in an allowed space can still name issues elsewhere: its links, parent, and subtasks show their keys and summaries, searches can select allowed issues by such relations, and creating or updating an issue can set a parent in another space.
- A refusal tells the agent that an item exists outside the allowed spaces, but nothing of what it holds.
- `write` combines with `defaults.tools` and dashboard settings like any [tool setting](https://docs.mindroom.chat/tools/#how-settings-combine), while the space lists can be set only on an agent's tool entry.
- Changing these options needs no reconnect.
- These limits apply only to this tool, so do not also give a limited agent the [egress broker](https://docs.mindroom.chat/deployment/egress-broker/) `atlassian` service, code-execution tools that run outside a worker, or `delegate_to` agents whose Atlassian tool is not limited the same way, which reach every space the account can.

## Connect An Account

When a requester has not connected Atlassian yet, every function returns `oauth_connection_required: true` with a `connect_url` for that requester.
The requester opens the link, signs in to Atlassian, approves the requested scopes, and retries the request.
Users can also connect and disconnect from the dashboard Integrations page.

Tokens belong to the requester and are never shared with other users or stored globally.
A call without a concrete requester always asks for a connection instead of using another account.
Only a separately registered connection with `requester_scoped=False` shares one account, as described in [Share One Account](#share-one-account).
A connection that has not been used for 90 days expires, and the requester then reconnects.

## Add More Connections

Use `AtlassianConnectionConfig` to add another Atlassian site, such as a partner's Confluence, next to the default connection.
Each connection gets its own OAuth provider, stored credentials, site pin, requested scopes, and prefixed function names, and no credential ever crosses connections.

A plugin can use one module for both registrations:

```json
{
  "name": "atlassian-sites",
  "tools_module": "sites.py",
  "oauth_module": "sites.py"
}
```

```python
# sites.py
from mindroom.plugin_api import (
    AtlassianConnectionConfig,
    atlassian_connection_oauth_provider,
    register_atlassian_connection_tools,
)

CONNECTIONS = (
    AtlassianConnectionConfig(
        name="partner",
        display_name="Partner Confluence",
        site_url="https://acme.atlassian.net",
        cloud_id="00000000-0000-0000-0000-000000000000",
        products=("confluence",),
    ),
)

for connection in CONNECTIONS:
    register_atlassian_connection_tools(connection)


def register_oauth_providers(settings, runtime_paths):
    return [atlassian_connection_oauth_provider(connection) for connection in CONNECTIONS]
```

Enable the plugin and add the connection's tool to agents:

```yaml
plugins:
  - ./plugins/atlassian-sites

agents:
  assistant:
    tools:
      - atlassian
      - partner_atlassian:
          confluence_spaces: [PARTNER]
```

A connection's tool entry accepts the space lists of its products and, when the connection's `write` is `True`, `write: false`, as described in [Limit What An Agent Can Do](#limit-what-an-agent-can-do).
Access verification for a named connection checks whether the account can access at least one enabled product at the configured site.
When an agent is selected, verification considers only products with at least one function enabled after applying the agent's product settings and function filters.
The toolkit enforces individual space keys within enabled products on each call.

| Field | Default | Notes |
| --- | --- | --- |
| `name` | required | Lowercase letters, digits, and underscores, starting with a letter, at most 16 characters. |
| `display_name` | required | Name shown on connect links and the Integrations page. |
| `site_url` | `null` | The site's `https://<name>.atlassian.net` URL, not a custom domain; only its origin is kept. |
| `cloud_id` | `null` | Cloud ID (a UUID) of the site; when `site_url` is also set, both must name the same site. |
| `products` | `("jira", "confluence")` | Non-empty, duplicate-free products whose functions and scopes this connection enables. |
| `write` | `True` | Set to `False` to register only read functions and request only read scopes. |
| `requester_scoped` | `True` | Set to `False` to store the connection's tokens under the agent's worker scope, as in [Share One Account](#share-one-account). |
| `client_config_service` | `<name>_atlassian_oauth_client` | Credential service holding the connection's app client ID and secret; the name must end in `_oauth_client`. |

Every connection requires `site_url` or `cloud_id`, so a named connection always acts on one pinned site.
The `name` determines every identifier, so keep it stable once users have connected.

| Identifier | Value for `name="partner"` |
| --- | --- |
| Tool and provider ID | `partner_atlassian` |
| Callback URL | `https://mindroom.example.com/api/oauth/partner_atlassian/callback` |
| Token service | `partner_atlassian_oauth` |
| App client service | `partner_atlassian_oauth_client` |
| Function names | `partner_confluence_read`, `partner_confluence_write` (and `partner_jira_read`, `partner_jira_write` when Jira is enabled) |

By default, each connection uses its own Atlassian app, because Atlassian documents one callback URL per app.
Create an app for the connection as in [Set Up The Atlassian App](#set-up-the-atlassian-app), register the connection's callback URL on it, and store its client ID and secret in the connection's app client service.
A connection without its own client credentials stays unconfigured and never falls back to the default app.

To reuse the default app instead, set `client_config_service="atlassian_oauth_client"` and register the connection's callback URL on that app, if the developer console accepts an additional one.
Atlassian records consent per user and app, so with a shared app the default connection can also reach the other site, and an unpinned `atlassian` tool returns `site_selection_required` until it gets a `site_url` or `cloud_id`.
Revoking the shared app in Atlassian disconnects every connection that uses it.

Each connection has its own card on the Integrations page and its own connect link.

### Share One Account

By default every requester connects their own Atlassian account.
With `requester_scoped=False`, a connection's tokens follow the agent's effective worker scope instead (`private.per`, then the agent's `worker_scope`, then `defaults.worker_scope`), like Google's:

- On a `shared` agent, one account serves every requester of that agent. Only administrators and the agent's `credential_managers` can connect, replace, or disconnect it.
- On a `user` or `user_agent` agent, each requester still connects their own account, but, as for Google, the egress broker no longer withholds those tokens from [shared sandboxes](https://docs.mindroom.chat/deployment/egress-broker/#personal-accounts-and-shared-sandboxes), so use the built-in tool or a requester-scoped connection there.
- Without an effective worker scope, one installation-level connection serves every unscoped agent that lists the tool, and a credential manager of any of them can replace it, as described in [Where Connections Are Stored](https://docs.mindroom.chat/oauth-framework/#where-connections-are-stored). Give each agent `worker_scope: shared` so it gets its own; that also moves the agent's other agent-scoped credentials, such as Google connections and egress keys, to a per-agent store, where they are connected again.

Everyone who may use the agent then reads what that account can see, so connect a dedicated account, not a person's.
Set `write=False` on the connection before anyone connects it, so the account is authorized with read scopes only and Atlassian itself refuses writes.
An account connected while `write` was `True` keeps its write scopes until it is disconnected and connected again.
Limit the agent's tool entry to the spaces it needs:

```python
AtlassianConnectionConfig(
    name="team",
    display_name="Team Confluence",
    site_url="https://example.atlassian.net",
    products=("confluence",),
    write=False,
    requester_scoped=False,
)
```

```yaml
agents:
  docs_helper:
    worker_scope: shared
    credential_managers: ["@kim:example.org"]
    tools:
      - team_atlassian:
          confluence_spaces: [DOCS]
```

The credential manager connects the account from the Connections page, signed in to Atlassian as the dedicated account.
A connect link the agent replies with also works, but on a shared agent whoever opens it first connects their account, so a credential manager should ask for it in a direct message with the agent and open it right away.
On a `shared` or unscoped agent, the toolkit tells the model that `currentUser()` in JQL or CQL is the shared account, not the requester.
The built-in `atlassian` tool always stays requester-scoped.
Disconnect the shared account before setting `requester_scoped` back to `True`; afterwards no page reaches the token left in the agent's store.

## Approvals For Writes

Use [tool approval](https://docs.mindroom.chat/tool-approval/) rules to require a Matrix approval card for the functions that change data while reads run immediately:

```yaml
tool_approval:
  rules:
    - match: jira_write
      action: require_approval
    - match: confluence_write
      action: require_approval
```

For additional connections, exact prefixed function names (for example, `partner_jira_write` and `partner_confluence_write`) are recommended: broad patterns that decide the old and new names identically (such as `jira_*`) still work, whereas patterns like `*jira_write` that match only the new name fail closed during config validation.
Timed approval grants for these consolidated functions are scoped per `action` (for example, approving `jira_write(action="comment")` does not auto-approve `jira_write(action="transition")`).
Under a stricter `tool_approval.default: require_approval`, add `auto_approve` rules for exact read function names (`jira_read` and `confluence_read`, plus prefixed names such as `partner_jira_read` and `partner_confluence_read` for additional connections) instead.
To give an agent read access only, set [`write: false`](#limit-what-an-agent-can-do) on its tool entry, or register a connection with `write=False` so that it never requests write scopes.

## Attachments

`confluence_read(action="list_attachments")` returns attachment IDs such as `att123456`; when more results exist, it returns `has_more: true` with a `next_cursor` to pass back unchanged.

`confluence_read(action="download_attachment")` stores the file in MindRoom's [attachment storage](https://docs.mindroom.chat/attachments/) for the current room and thread and returns a context attachment ID such as `att_0123456789abcdef`.
The ID is usable in the same turn, for example with `attachment(action="get", attachment_id=...)` to inspect the file, `attachment(action="get", attachment_id=..., mindroom_output_path=...)` to save it to the workspace, or `matrix_message` to send it.
In a later turn, download the attachment again.

Upload a stored attachment available in the current conversation with `jira_write(action="upload_attachment", issue_key=..., attachment_id=...)` or `confluence_write(action="upload_attachment", page_id=..., attachment_id=...)`.
Use its MindRoom context ID (`att_...`), not an Atlassian attachment ID or a local path, and optionally set `filename` to rename it on upload.
For Confluence, optionally add an attachment `comment` or set `replace=True` to upload a new version when the filename already exists.
To embed an attached image, put `<ac:image><ri:attachment ri:filename="..." /></ac:image>` in `body_storage` when updating the page, using the uploaded filename returned as the attachment's `title`.

Uploads and downloads are limited to 64 MiB, the limit for [registered files](https://docs.mindroom.chat/attachments/), which cannot be raised.
Atlassian may enforce a smaller upload limit.
An operator can lower the download limit with [`MINDROOM_ATTACHMENT_INLINE_SAVE_MAX_BYTES`](https://docs.mindroom.chat/deployment/sandbox-proxy/#environment-variable-reference).

## Limits

- Search and listing functions return at most 50 results per call.
- Attachment uploads and downloads must finish within 120 seconds (`request_timeout` for uploads, `download_timeout` for downloads).
- Other API calls must finish within 60 seconds, and JSON responses, including upload responses, are limited to 32 MiB.
- Page reads and attachment listings go through Confluence search, so a page or attachment created moments ago can be missing briefly.
  With `confluence_spaces`, the same applies to updating, commenting on, downloading from, uploading to, or creating a child page under such a page.
- Archived and draft pages are not returned.
- Only Atlassian Cloud is supported.
- The tool does not delete content or manage spaces and projects.

## Troubleshooting

| Result | Cause and fix |
| --- | --- |
| `space_not_allowed` | The item is outside the agent's `jira_spaces` or `confluence_spaces`, which the result lists in `allowed_spaces`; check that each entry is the space key from the space's URL rather than its name, and add the space to the agent's tool entry if the agent should use it. |
| `scope_mismatch` | Atlassian rejected a request for a scope the app does not grant; reconnecting grants the same scopes again, so an administrator must add the scopes in [Scopes](#scopes) to the app. |
| `page_not_found` | The page does not exist, is not visible to the account, or is too new for search to have indexed it. |
| `not_a_page` | `confluence_read(action="get")` reads pages only, and the ID belongs to a blog post or other content named in `content_type`. |
| `response_too_large` | The API response exceeded the size limit; narrow the request, for example with fewer fields or a smaller limit. |
| `attachment_too_large` | The attachment exceeds a MindRoom limit in [Attachments](#attachments); for downloads, the message names the setting to raise a lowered limit. |
| `attachment_unavailable` | For downloads, the attachment is missing or not visible to the connected account; for uploads, use a stored attachment available in this conversation. |
| `request_too_large` | Atlassian rejected the request size; try a smaller attachment. |
| `attachment_context_unavailable` | The call ran outside a conversation with attachment storage. |

Connection and site results are described in [Configure The Default Connection](#configure-the-default-connection) and [Connect An Account](#connect-an-account).
When Atlassian rejects the connection's access token, the result includes a reconnect link.
`permission_denied` means the connected account lacks Atlassian access to that project, space, or item, which reconnecting does not fix.
Other Atlassian errors may include Atlassian's message with URLs removed.
Errors from the multipart upload endpoint never include provider error messages.

## Security Notes

- The tool runs in the primary MindRoom runtime, so worker containers never receive the app client configuration or user tokens.
- The tool takes no local file paths and writes no workspace files; downloads and uploads go only through MindRoom's attachment storage.
- Tokens are sent only to Atlassian's API for the pinned site, never to another host.
- Error results never contain tokens, signed download links, or raw response bodies.

## Related Docs

- [OAuth Integration Framework](https://docs.mindroom.chat/oauth-framework/)
- [Project Management](https://docs.mindroom.chat/tools/project-management/)
- [Plugins](https://docs.mindroom.chat/plugins/)
- [Matrix & Attachments](https://docs.mindroom.chat/tools/matrix-and-attachments/)
