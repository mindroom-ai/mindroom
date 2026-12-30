# Google Services OAuth

This page covers the Google OAuth providers behind the Google Drive, Docs, Calendar, Sheets, Tasks, Gmail, and Google Cloud tools: which scopes each requests and why, how to set up your own Google Cloud OAuth client, and how to restrict which Google accounts may connect.
Hosted MindRoom SaaS instances can use the [platform relay](#hosted-saas-platform-relay).
Paired local installations can use MindRoom's provisioned desktop client without Google Cloud setup; see [Google Services OAuth For Local Installs](https://docs.mindroom.chat/deployment/google-services-user-oauth/).
The desktop client only works on a loopback address such as `localhost` or `127.0.0.1`.
Use a custom client for other deployments, additional providers, organization-specific policies, or your own consent-screen branding.
How connections are made, stored per credential scope, disconnected, and reset is covered in the [OAuth Integration Framework](https://docs.mindroom.chat/oauth-framework/).

## Hosted SaaS Platform Relay

Hosted users connect on their own instance's public MindRoom URL.
The platform's shared Google Web app uses exactly one Google callback, `https://api.<platform-domain>/oauth/google/callback`.
The relay redirects the browser back to the requesting instance with a tenant-bound authorization code, then exchanges or refreshes grants on that instance's behalf.
The Web app's Google client secret stays in `platform-backend`; tenants cache only non-secret client metadata and derive a per-instance relay credential in memory.
The relay does not store codes or tokens or read Google Workspace data.
The tenant stores access tokens and sealed refresh handles in its credential store.
A saved custom OAuth client takes precedence; grants from custom and relayed clients are not interchangeable, so reconnect after changing the client or token endpoint.

For platform operators:

1. In the Google Cloud project, enable the selected Workspace APIs and create a **Web application** OAuth client with the single callback above (no wildcard or per-tenant Google redirect URIs).
2. Set `googleOAuth.clientId` in the platform Helm chart.
   Put `google_oauth_client_secret` in the backend's Secret named by `platformSecrets.name` (default: `platform-secrets`).
   If Helm creates the Secret, its value comes from `googleOAuth.clientSecret`.
3. The hosted instance chart sets `MINDROOM_PLATFORM_GOOGLE_OAUTH_URL` and reuses the instance's existing platform SSO key.
   Keep the platform's root secret stable: rotating it invalidates outstanding codes and sealed refresh handles.
4. Limit `googleOAuth.allowedProviders` to providers approved for the shared app.
   The defaults are Calendar, Docs, Sheets, and Tasks.
   These are the free-to-verify path (sensitive scopes may still need review, but this path omits restricted Gmail and Drive scopes).
   Google Cloud is also excluded by default.
5. Submit the branding and required scope justifications with an end-to-end demo.
   The hosted homepage's [privacy link](https://app.mindroom.chat/privacy) includes the Google Limited Use disclosure.
   Verify test-user consent and **Connect all** before enabling access for general users.

Changing the Helm-managed Web client secret rolls the backend automatically on `helm upgrade`.
For an externally managed Secret, update it and then run `kubectl -n mindroom-production rollout restart deployment/platform-backend`, substituting your environment's namespace.
Wait for the backend rollout to finish before disabling the old secret in Google.

Use a separate **Desktop app** OAuth client in the same Google Cloud project for paired local installs; never give the local provisioning service the SaaS Web client's secret.
Set `MINDROOM_GOOGLE_OAUTH_ALLOWED_PROVIDERS` in that service to a comma-separated list (or `googleOAuthAllowedProviders` in its NixOS module) to restrict the desktop client to the same providers.
When unset, the desktop client offers all Google providers.

## Providers

Each Google Workspace tool has its own provider, so users can approve each service separately or use **Connect all** for the services in a consent group from the [Connections portal](https://docs.mindroom.chat/connections-portal/#what-the-portal-shows).
The built-in `google_gmail` provider uses its own sign-in outside the built-in Google consent group because the provisioned client does not have restricted Gmail scopes verified.
Google Cloud also uses a separate sign-in: one read-only provider serves every Google Cloud tool, such as `google_bigquery`.

| Tool | Provider ID | Token service | Client config service | Settings service | Google scopes |
| --- | --- | --- | --- | --- | --- |
| Google Drive | `google_drive` | `google_drive_oauth` | `google_drive_oauth_client` | `google_drive` | `drive` |
| Google Docs | `google_docs` | `google_docs_oauth` | `google_docs_oauth_client` | `google_docs` | `documents` |
| Google Calendar | `google_calendar` | `google_calendar_oauth` | `google_calendar_oauth_client` | `google_calendar` | `calendar.events`, `calendar.calendarlist.readonly`, `calendar.freebusy`, `calendar.settings.readonly` |
| Google Sheets | `google_sheets` | `google_sheets_oauth` | `google_sheets_oauth_client` | `google_sheets` | `spreadsheets` |
| Google Tasks | `google_tasks` | `google_tasks_oauth` | `google_tasks_oauth_client` | `google_tasks` | `tasks` |
| Gmail | `google_gmail` | `google_gmail_oauth` | `google_gmail_oauth_client` | `gmail` | `gmail.modify`, `gmail.settings.basic` (on demand) |
| Google Cloud | `google_cloud` | `google_cloud_oauth` | `google_cloud_oauth_client` | Each tool's own name, such as `google_bigquery` | `cloud-platform.read-only` |

Scope names are relative to `https://www.googleapis.com/auth/`.
Every provider also requests the OpenID `openid`, email, and profile scopes.
Each provider's callback path is `/api/oauth/<provider-id>/callback`.

## Scope Rationale

MindRoom requests only the scopes needed for the operations it exposes to agents.

- `drive` lets an agent search, read, upload, create folders, move or rename files, and move files to trash across the connected account.
  It also authorizes permanent deletion at the Google API layer, but MindRoom exposes only trashing.
  The narrower `drive.file` scope would break account-wide search, because it covers only files created by or explicitly shared with the app.
- `documents` lets an agent create documents, read their full structure and content, and edit text without access to other Drive files.
  It also authorizes deleting documents, but the `google_docs` tool has no delete operation.
  `drive.file` is not enough here, because MindRoom opens documents by ID or URL rather than through Google Picker.
- `calendar.events` lets an agent read events and, when `allow_update` is enabled, create, update, delete, move, and respond to events, without access to calendar sharing or calendar deletion.
- `calendar.calendarlist.readonly` lets an agent list subscribed calendars without changing subscriptions.
- `calendar.freebusy` lets an agent check availability without seeing event details through that operation.
- `calendar.settings.readonly` lets an agent infer working hours from the Calendar locale without changing Calendar settings.
- `spreadsheets` lets an agent read and, when enabled, create or update spreadsheets the user names.
- `tasks` lets an agent list task lists and tasks and, when `manage_tasks` is enabled, create, update, complete, and delete tasks.
  It also authorizes creating and deleting task lists, but the `google_tasks` tool does not manage task lists.
- `cloud-platform.read-only` lets Google Cloud tools such as `google_bigquery` read data and run read-only queries as the connected account.
  The account's own IAM roles still decide what it can read.
- `gmail.modify` is the narrowest single Gmail scope that keeps mailbox search and reading, drafts and sending, replies, labels, archiving, and other organization.
  It also allows `gmail_read(action="list_filters")`.
  It does not allow permanent deletion that bypasses the trash, and MindRoom does not request the full `mail.google.com` scope.
- `gmail.settings.basic` lets an agent create and delete Gmail filters.
  It also authorizes other basic mail settings, such as the vacation responder, IMAP and POP access, and display language, but the `gmail` tool changes only filters.
  Direct Gmail API calls, including those made with Agent Keys, can use this scope to create filters that forward to an already-verified forwarding address; MindRoom's `gmail` tool never sets forwarding on filters.
  Adding forwarding addresses, setting account-wide automatic forwarding, and managing delegates require `gmail.settings.sharing`.
  Default Gmail sign-in and **Connect all** for a custom Workspace that includes Gmail request only `gmail.modify` for Gmail access.
  For filter changes, open the upgrade link returned by `gmail_filters` to request `gmail.settings.basic` (`include_optional_scopes=true`).
  If the grant lacks this scope, the connection stays usable for mail and listing filters and its status lists `Gmail filters` under `reconnect_to_enable`.
  To offer filter changes with a custom OAuth client, add `gmail.settings.basic` to its consent screen scopes and update verification if required.
- The OpenID email and profile scopes identify the connected account and enforce [account restrictions](#account-restrictions).

Google API data is used only for the agent operation the user requested.
Relevant results may be sent to the installation's configured AI model provider solely to generate that response, as disclosed before connection and in the [Privacy Policy](https://docs.mindroom.chat/privacy/).
MindRoom does not use Google user data to train or improve generalized, foundational, or frontier AI models.

## Custom Google Cloud Setup

1. In Google Cloud Console, create an OAuth client of type **Web application**.
2. Enable only the Google APIs for the tools you plan to use, such as the Google Docs API for `google_docs`, the Google Tasks API for `google_tasks`, and the BigQuery API for `google_bigquery`.
3. Add one authorized redirect URI per provider you enable.
   With the default local origin these are:

   ```text
   http://localhost:8765/api/oauth/google_drive/callback
   http://localhost:8765/api/oauth/google_docs/callback
   http://localhost:8765/api/oauth/google_calendar/callback
   http://localhost:8765/api/oauth/google_sheets/callback
   http://localhost:8765/api/oauth/google_tasks/callback
   http://localhost:8765/api/oauth/google_gmail/callback
   http://localhost:8765/api/oauth/google_cloud/callback
   ```

   For a public deployment, replace the origin with your `MINDROOM_PUBLIC_URL` (see [callback URL rules](https://docs.mindroom.chat/oauth-framework/#connect-an-account)).
4. Save the client ID and secret in the dashboard with **Use custom client** on the Google integration, in a client config service, or through a credential seed, as described below.

A stored custom client always takes precedence over the provisioned client.

### Client Config Services

Store the client in a provider-specific service, such as `google_drive_oauth_client`, to apply it to that provider only.
Store it in `google_oauth_client` to apply one client to every Google provider.
A provider-specific service wins over `google_oauth_client`.

```json
{
  "client_id": "your-client-id.apps.googleusercontent.com",
  "client_secret": "your-client-secret",
  "redirect_uri": "https://mindroom.example.com/api/oauth/google_drive/callback"
}
```

`redirect_uri` is optional and only needed when the callback differs from the derived one.
Only provider-specific services honor it; `google_oauth_client` ignores it and each provider uses its own derived callback.
Secret redaction and the rules for editing a saved client are in [Provider And Credential Service Rules](https://docs.mindroom.chat/oauth-framework/#provider-and-credential-service-rules).

For non-interactive deployments, seed the shared client at startup with a [credential seed](https://docs.mindroom.chat/oauth-framework/#credential-seeds) file named by `MINDROOM_CREDENTIAL_SEEDS_FILE`:

```json
[
  {
    "service": "google_oauth_client",
    "credentials": {
      "client_id": {"env": "GOOGLE_CLIENT_ID"},
      "client_secret": {"env": "GOOGLE_CLIENT_SECRET"}
    }
  }
]
```

## Service Account

To use a Google Workspace service account instead of per-user OAuth, set `GOOGLE_SERVICE_ACCOUNT_FILE` to the service-account key file path in the environment or the config-adjacent `.env`; a relative path resolves from the config directory.
Set `GOOGLE_DELEGATED_USER` to the account to impersonate through domain-wide delegation, and authorize the service account's client ID in the Google Workspace Admin console for the relevant scopes in the [Providers](#providers) table, except for Gmail as described below.
For Gmail, authorize `gmail.readonly`, `gmail.modify`, and `gmail.compose`; MindRoom's service-account setup requests only these mailbox scopes and does not offer `gmail_filters`.
The service account then serves every Google tool on this page instead of stored user connections, and the dashboard shows these services as connected.
Without `GOOGLE_DELEGATED_USER`, Google Cloud tools run as the service account itself, so grant it the IAM roles the tool needs, such as BigQuery Data Viewer and BigQuery Job User for `google_bigquery`.
With `GOOGLE_DELEGATED_USER` set, Google Cloud tools also run as the impersonated user, so IAM is evaluated for that user rather than for the service account, and domain-wide delegation must authorize `https://www.googleapis.com/auth/cloud-platform.read-only`.

## Production Verification Follow-up

Google classifies the `documents`, `tasks`, and `cloud-platform.read-only` scopes as sensitive and `drive`, `gmail.modify`, and `gmail.settings.basic` as restricted.
Until Google approves a new sensitive or restricted scope on your production project, users can see an unverified-app warning, be subject to test-user limits, or be blocked, so do not enable that provider for general users before approval.
Default Gmail sign-in and **Connect all** omit `gmail.settings.basic` from the requested scopes, so an unverified-scope warning or block for it affects only the filter upgrade flow unless Google carries forward an earlier grant on the same Google Cloud project via `include_granted_scopes=true`.
A project whose consent screen is **Internal** to your Google Workspace organization does not need verification.
To add a sensitive or restricted scope to a project whose consent screen is already in verification:

1. Do not add the new scope to the production consent configuration while another verification submission is under review, unless you intend to change that submission.
2. Validate the integration in a separate Google Cloud testing project with test users: enable the API, add the scope, and register the callback.
3. After the production review completes, add the API and scope to the production project's Data Access configuration.
4. Submit the verification follow-up with a scope justification and an end-to-end demo.

## Account Restrictions

Restrict which Google accounts may connect with comma-separated domain lists, set per provider in the environment or the config-adjacent `.env`:

| Variable | Accepts an account when |
| --- | --- |
| `<PROVIDER>_ALLOWED_EMAIL_DOMAINS` | Its verified email address is in one of the listed domains |
| `<PROVIDER>_ALLOWED_HOSTED_DOMAINS` | It belongs to one of the listed Google Workspace domains |

`<PROVIDER>` is the uppercased provider ID: `GOOGLE_DRIVE`, `GOOGLE_DOCS`, `GOOGLE_CALENDAR`, `GOOGLE_SHEETS`, `GOOGLE_TASKS`, `GOOGLE_GMAIL`, or `GOOGLE_CLOUD`.
Each variable also accepts a `MINDROOM_OAUTH_` prefix, such as `MINDROOM_OAUTH_GOOGLE_GMAIL_ALLOWED_HOSTED_DOMAINS`.

```bash
GOOGLE_DRIVE_ALLOWED_EMAIL_DOMAINS=example.com
GOOGLE_GMAIL_ALLOWED_HOSTED_DOMAINS=example.com,example.org
GOOGLE_CLOUD_ALLOWED_HOSTED_DOMAINS=example.com
```

A rejected account saves nothing, and the callback returns HTTP 400 with `OAuth account email domain is not allowed`, `OAuth account email ownership is not verified`, or `OAuth hosted domain claim is not allowed`.
