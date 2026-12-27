# Connections Portal

The Connections portal at `/connections` lets each person who uses a deployment's agents connect and disconnect their own OAuth accounts without administrator dashboard access.
The same workspace is also available in MindRoom Chat.

## Open It From MindRoom Chat

In MindRoom Chat on the web or in the iOS, Android, or desktop app, go to **Settings → Agents & servers** and select **Open Connections** on the **Connected accounts** tile under **Connections & computers**.
Chat uses only exact backend origins saved for this Matrix account on this device or trusted by the operator through `mindroom.computers.apiUrl` or `mindroom.computers.trustedApiUrls`.
A link or a server discovered in a room does not establish trust; verify the address with the operator, then select **Use** under **Server in use** or save the origin under **Advanced → Computer service URL**.
Use HTTPS for in-app Connections except on loopback addresses; saving an empty **Computer service URL** disables it for this account on this device.

In-app Connections requires a compatible MindRoom server and [OpenID token binding](#token-binding), and does not share a session with the browser portal or grant dashboard or report access.
Choose **Open in Browser** for a separate browser session, including on older servers that lack in-app support; Chat does not show this fallback when it receives a `401` or `403` sign-in refusal.
When Chat shows **Continue in browser** for provider consent, authorize it there and return to Chat.
Chat can finish sign-in automatically when it shares the same browser and origin with the return page.
Otherwise, copy your one-time **Return code** into the original Connections dialog and choose **Submit code**.
After opening the browser, you can choose **Hide for now** and **Resume sign-in** without losing your place; leaving the initiating service or switching account or server discards the pending sign-in.
Never paste it into a conversation; a **Model accounts** device code instead goes on the provider's sign-in page.

## Open The Standalone Portal

You can also open `/connections/` on a MindRoom server you trust directly in a browser without saving it in Chat.
**Open in Browser** in web Chat starts sign-in in a new window as the Chat account, replacing any other Connections session on success; on iOS, Android, and Electron it only opens the link, without signing the browser in.
When the portal is opened directly rather than from Chat, or reloaded after the Chat tab that opened it closed, it uses the existing session or a [trusted upstream](https://docs.mindroom.chat/deployment/trusted-upstream-auth/) identity.
Without either, the portal sends the browser to the first eligible web origin in `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS`, so list the web Chat people use first.
If the list is unset, the portal shows sign-in instructions instead of redirecting; choose **Open in Browser** in web Chat to sign in.
On a remote deployment, the portal and protected reports skip Android's `https://localhost` when choosing a default browser destination, and show sign-in directions if no other web origin is listed.
If you intentionally serve web Chat at `https://localhost` on the default HTTPS port and connect it to a remote backend, open the portal from Chat instead of relying on that redirect.
Current web Chat only follows a server hint automatically if it exactly matches a configured or saved origin; otherwise select the correct server where offered.
An older sign-in link without a server hint can still use one unambiguous room-discovered server when the homeserver binds tokens and there is no configured or saved server.
HTTPS Chat can open an HTTP localhost portal in a separate window rather than signing in in the same tab.
If you operate a shared-origin deployment, update web Chat before MindRoom.
Before updating MindRoom, verify that `/manage-connections/` opens in Chat on both navigation and reload and that `/connections` still reaches the standalone backend.
If the browser is still running an older copy of Chat, reload Chat to get the update, then reopen the original report or portal link.
Older split-origin Chat ignores the server hint and signs in automatically only when it finds one server.
If two Connections tabs, on any of its pages, are signed in as different accounts, the older tab refuses further requests and asks the user to reload.

For a recognized personal connect or reset link, web Chat tries to sign in through the portal before opening the link; the native apps open it directly.
Opened outside Chat, a link works in a browser that still holds that requester's session, and otherwise asks for the dashboard login.

## Published Reports

With `MINDROOM_PUBLISHED_REPORTS_ACCESS=signed_in`, a [published report](https://docs.mindroom.chat/tools/agent-orchestration/#report_publishing) opens only for people the portal admits: users of MindRoom's homeserver who may use at least one agent or manage its credentials, or a [trusted upstream](#trusted-upstream-sign-in) identity.
A signed-out browser uses the [standalone portal sign-in](#open-the-standalone-portal) and returns to the report, including its query; without a configured Chat sign-in page, sign in to the standalone portal in the same browser and reopen the report link.
Without a sign-in, a link answers the same whether its report exists, was revoked, or never existed.
A signed-in browser opens the report under a view address with a key for that one report, valid for four hours, so the report's scripts, styles, fonts, and images load.
Anyone given the view address can open that report until its key expires, the report is revoked, or MindRoom restarts, so share the report's link instead.
Changing the setting keeps every link's address, and a revoked link stops opening at once.
Over plain HTTP, sign-in comes back to the report only when Chat and MindRoom share a host name; otherwise it opens the portal, and the link opens when opened again.

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` | unset | JSON list of the exact MindRoom Chat origins that may sign users in, such as `'["https://chat.example.org"]'`; unset or blank allows `https://chat.mindroom.chat`, plus any Chat on a local address while MindRoom itself is on a local address, and only while the homeserver binds tokens; `[]` turns off sign-in from Chat, including the native apps |
| `MINDROOM_PUBLIC_URL` | unset | The origin users open the portal on, which must be HTTPS or plain HTTP on a local address; unset, the portal accepts the request's own origin, the token audience is `http://localhost:<MINDROOM_PORT>`, and OAuth callbacks use that same localhost origin |
| `MINDROOM_PUBLISHED_REPORTS_ACCESS` | `anyone_with_link` | Who may open [published reports](#published-reports): `anyone_with_link` (also when unset or blank), or `signed_in` for people signed in through the portal or trusted upstream auth; any other value stops MindRoom from starting |
| `MINDROOM_CONNECTIONS_AGENT` | unset | Optional private agent (`private.per: user` or `user_agent`) that the [MCP Gateway](https://docs.mindroom.chat/deployment/mcp-gateway/) selects for each user at first; under trusted upstream auth it also limits the dashboard to `administrators` (see [Security Boundary](https://docs.mindroom.chat/deployment/trusted-upstream-auth/#security-boundary)) |

A configured allowlist replaces both defaults.
Its entries are HTTPS origins, HTTP origins on a local address, or `capacitor://localhost`, without a path or wildcard, and one invalid entry disables the whole list.
A local address is `localhost`, a loopback address, or a private address in `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, or `fc00::/7`, such as `http://192.168.1.10:8080`; DNS names need HTTPS even when they resolve to a private address.
For the standalone portal, connect and disconnect requests must come from MindRoom's own origin, `MINDROOM_PUBLIC_URL` when set and otherwise the address the request was sent to.
Over plain HTTP, OAuth providers decide which redirect addresses they accept; Google, for example, accepts plain HTTP only for `localhost`.

## What The Portal Shows

In **Agents & tools**, group OAuth connections **By agent** or **By service**.
The workspace covers every agent the user may use, private or shared, and the shared agents whose credentials the user may manage.
Services come from each agent's tools, including deferred tools and plugin or MCP OAuth providers; tools that need no browser sign-in are listed too, and room-dependent tools are marked **MindRoom only**.
The agent list shows at once, and each agent's counts of connected accounts and set keys fill in as they load.
Each service's status loads independently, so one failing or unconnected service does not block the others.
When an agent has two or more unconnected Google Workspace services, services of an additional Google workspace, or Microsoft 365 services, choose **Check sign-in options** above its tools to see whether they can share a sign-in.
MindRoom may set up the OAuth client at that point, but it does not start sign-in or grant access.
Review the exact services and who can use the connection before continuing, or use their individual **Connect** buttons.
Google Cloud, Gmail, Microsoft Teams, Teams Meetings, and People keep their own **Connect** button, because Google can block a sign-in on MindRoom's provisioned client that asks for Google Cloud or Gmail access and Microsoft refuses one that needs administrator consent.
Services whose access the user does not grant on the consent screen stay unconnected, and the result page names them.
Using an agent requires a matching `access.users` grant, administrator authority, or membership in a configured grant room; `access.current_room_members` does not apply because browser requests have no current room.
Users listed in `agents.<name>.credential_managers` see that shared agent even without use access, but credential management alone grants no tool access.
Who may manage each connection follows [Who Can Connect An Account](https://docs.mindroom.chat/oauth-framework/#who-can-connect-an-account), and connections made here are the same ones tools use.
An agent's shell commands use such a connection only after the user allows it on the Agent Keys page (see [Using a connected account](https://docs.mindroom.chat/deployment/egress-broker/#using-a-connected-account)).
Allowing it covers that provider's account for that agent's scope until the user stops it, so an account connected here later for the tools is then used by Agent Keys at once.
Disconnecting a shared connection affects every agent using its [credential scope](https://docs.mindroom.chat/oauth-framework/#where-connections-are-stored).
While the [egress broker](https://docs.mindroom.chat/deployment/egress-broker/) is on, the portal and its Agent Keys page link to each other.
Owners of a personal agent with contacts also get a Contacts page, described under [Contacts Page](https://docs.mindroom.chat/agent-contacts/#contacts-page).
The portal never shows tokens, model configuration, generic credential editing, or OAuth client settings; operators still configure OAuth clients.
When a service uses a shared service account, such as `GOOGLE_SERVICE_ACCOUNT_FILE`, the portal does not show it as a personal connection and disables **Connect** for that service.
Users choose the agents and tools the optional [MCP Gateway](https://docs.mindroom.chat/deployment/mcp-gateway/#choose-exposed-agents-and-tools) exposes under **External apps**.
Users signed in from Chat have no email, so when MCP accounts are [SCIM-provisioned](https://docs.mindroom.chat/deployment/mcp-gateway/#managed-account-provisioning), that section uses the one active account whose `userName` maps to the signed-in Matrix user through `MINDROOM_TRUSTED_UPSTREAM_EMAIL_TO_MATRIX_USER_ID_TEMPLATE` and `MINDROOM_TRUSTED_UPSTREAM_EMAIL_DOMAIN`, the mapping a trusted upstream sign-in with that email uses.
Without that mapping, when trusted upstream auth is enabled with `MINDROOM_TRUSTED_UPSTREAM_JWT_MATRIX_USER_ID_CLAIM` (a signed Matrix claim takes precedence over the template), or when more than one active account maps to the same Matrix user, the section works only for users who sign in through the trusted upstream.

## Matrix Account

If your own personal agent or a shared agent you can use offers `matrix_user`, select **Connect** under **Agents & tools** and approve the device code as the same Matrix account you are using in Connections.
This lets the agent use your account in unencrypted rooms; it does not give it your encryption keys.
Use **Reconnect** if the saved login stops working, or **Disconnect** to remove it and revoke the device on the homeserver.
If Connections warns that it could not revoke the old login, remove the device in your Matrix client.
If you have no visible agent in Connections, end the login by removing the MindRoom device in your Matrix client.
Agents you can use only through `access.current_room_members` do not open Connections.
The operator must configure a valid `MINDROOM_CREDENTIALS_ENCRYPTION_KEY`, and the homeserver must support OAuth device login and allow MindRoom's native client registration.
Tuwunel supports this with `well_known.client` set and either `authentication.oidc.native_auth` or an identity provider; Synapse has no built-in device login.
If `MATRIX_HOMESERVER` is an internal address, set [`MATRIX_PUBLIC_HOMESERVER`](https://docs.mindroom.chat/configuration/#matrix) to the homeserver URL browsers can reach, for example `http://localhost:8008` for a local Compose stack.
When the OAuth issuer uses that public origin, the browser still opens the public verification link while MindRoom sends credentials to the internal homeserver.
The issuer and browser verification links must use HTTPS or loopback HTTP.
An issuer on a separate origin receives its own OAuth requests directly.
If the public origin changes, reconnect logins routed through the internal homeserver; logins that go directly to their issuer keep working as long as `MATRIX_HOMESERVER` is unchanged and still usable.
On an existing deployment, plan a migration before enabling the key: setting it makes existing plaintext credentials and the egress broker's plaintext CA key unreadable.
If the homeserver returns HTTP 403 for registration (as `mindroom.chat` currently does), ask its administrator to allow MindRoom's loopback redirect `http://127.0.0.1/mindroom-device-login`.

## Model Accounts

**Model accounts** appears when an operator sets `extra_kwargs.auth_scope: user` on a `provider: codex` model, so each person uses their own ChatGPT account and Codex plan limits for the listed models.
This section manages only personal sign-ins, not the [shared Codex connection managed by administrators](https://docs.mindroom.chat/configuration/models/#codex-models-with-chatgpt-login).
`auth_scope: user` never silently uses the dashboard-managed shared login or the server's Codex CLI login, and cannot be combined with `extra_kwargs.codex_home`.
When a user needs to sign in, an explicitly configured [model fallback](https://docs.mindroom.chat/configuration/models/#fallback-models) can route to another alias, including one configured to use a shared or CLI-backed Codex login.

In **Connections → Model accounts**, select **Connect Codex**, copy the one-time code, and enter it after opening **Open OpenAI sign-in**.
If OpenAI asks you to enable device-code authorization in your ChatGPT security settings, enable it and try again.
Leave Connections open until it shows **Connected**; future replies use your Codex login when they select a listed model.
**Reconnect** keeps your existing sign-in until a new one succeeds, and **Disconnect** removes it from MindRoom.
If your operator configured [named Codex connections](https://docs.mindroom.chat/configuration/models/#separate-work-and-personal-codex-sign-ins), sign in to each row with the intended ChatGPT account, then choose one of that row's listed models when you want to use it.
**Cancel**, **Reconnect**, and **Disconnect** affect only that row; if a model is removed, you can still disconnect its saved sign-in.
Connected cards show the remaining allowance and reset time for each active window, if available.
Opening **Model accounts** or finishing sign-in checks OpenAI for allowance on eligible connections, reusing readings up to a minute old.
Select **Refresh status** to check OpenAI again without waiting for that minute, unless a live check just succeeded.
A stale reading is last known, not live, and a window disappears at its reported reset time rather than guessing how much is left after reset.
Select **Show usage** for seven-day token details across configured rows.
Each configured row then shows reported tokens for that connection over the last seven days, from currently configured agents and other visible sessions.
Removing an agent can lower this total even if its sessions are still on disk.
If any usage snapshots could not be read, the row warns that the displayed total may be incomplete.
Unreadable snapshots do not necessarily mean tokens are missing from that total.
This is not an estimate of your subscription allowance; older untracked requests and API fallbacks are not included.
The last reported time refers to the allowance reading as a whole, not the reset of any individual window.
After refreshing status, completing or canceling sign-in, or disconnecting, select **Show usage** again for token details.

If your login is missing or no longer works, eligible replies use the configured fallback and MindRoom posts a one-time notice; without a fallback, sign in and retry the reply.
Background system tasks without a requester identity, such as routing and thread summaries, use the configured fallback model instead of a personal Codex sign-in.
Enabling or rotating `MINDROOM_CREDENTIALS_ENCRYPTION_KEY` requires users with previously saved personal Codex logins to reconnect.

## Sessions And Dashboard Access

The session lasts one hour.
A restart clears browser sessions; [sign in to the standalone portal](#open-the-standalone-portal) again.
The portal shell at `/connections` is served without authentication, and every API route stays protected; API requests without a valid sign-in return `401`.
`GET /api/connections/session` returns the signed-in Matrix ID, or `401` without a sign-in; the signed-in answer and the `Connections sign-in required` 401 carry `sign_in_url` when MindRoom can choose a [default browser destination](#open-the-standalone-portal).

Apart from the dashboard rule below, a session authenticates only these paths:

- `/connections` and its sub-paths.
- `/api/connections` and its sub-paths.
- The OAuth callback, `/api/oauth/{provider}/callback`, for flows started under the session.
- The OAuth success page, `/api/oauth/{provider}/success`.

For a user listed in `administrators`, the session also opens the dashboard and its APIs, with no API key, when the homeserver binds tokens: MindRoom's Tuwunel fork with `mindroom_openid_audience` on, which MindRoom detects from `/_matrix/client/versions` at sign-in.
Without binding, a token could have been replayed from another deployment on the same homeserver, and the dashboard is full control of this one.
So the session reaches the dashboard only when it was started while the homeserver bound tokens, only while the user is still in `administrators`, never in hosted platform mode, and never to finish an OAuth flow that the API key started.
The Connections header links the dashboard for administrators only, at `MINDROOM_DASHBOARD_URL` when it is set.
Everyone else, and every session on a homeserver that does not bind tokens, keeps needing `MINDROOM_API_KEY` for the dashboard, which the CLI, MCP clients, and scripts use as before.
Someone signed in to Connections who is neither in `administrators` nor `MINDROOM_OWNER_USER_ID` and opens a dashboard page goes back to the Chat origin they signed in from while `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` still lists it, else to the default browser destination if there is one; `/login` still answers.
Sign-in from Chat works alongside `MINDROOM_API_KEY` dashboard auth and alongside trusted upstream sign-in.

## Token Binding

MindRoom sends the normalized origin of `MINDROOM_PUBLIC_URL` (lowercase scheme and host, no path, no default port) to the homeserver as the token's audience, or `http://localhost:<MINDROOM_PORT>` when it is unset, the address Chat opens for a backend on the same machine; `MINDROOM_PORT` defaults to the port of `mindroom run --api-port`, `8765` unless changed.
A homeserver that binds tokens, MindRoom's Tuwunel fork with `mindroom_openid_audience` on, then accepts only tokens Chat requested for that origin, and other homeservers ignore the audience.
MindRoom never derives the audience from the request, because a replaying backend controls the `Host` header, so on a binding homeserver sign-in fails with 401 when Chat opens another origin than the audience; then set `MINDROOM_PUBLIC_URL` to the origin Chat opens.
Without binding support tokens are not bound, and a backend that a user points Chat at could replay the token to another deployment on the same homeserver until the token expires.
On such a homeserver, keep the OpenID token lifetime short (`openid_token_ttl` on Tuwunel); MindRoom then accepts sign-in from Chat only from origins listed in `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS`, which accepts that risk.
In-app Connections always requires binding, even for an allowed Chat origin; use the standalone browser portal if you cannot enable binding.
For Android to use in-app Connections with a remote backend, explicitly allow `https://localhost` in `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS`, for example `'["https://chat.example.org", "https://localhost"]'` with the web Chat first; the iOS and Electron apps do not need their origin listed.
Before enabling homeserver binding, upgrade any backend that still verifies Computer tokens without an audience and any Chat client, including iOS, that still requests unbound tokens.
Enable homeserver binding before deploying a runtime that requires it for new Computer sessions.
The request-by-request exchange is described in [Connections portal sign-in](https://docs.mindroom.chat/architecture/security-posture/#connections-portal-sign-in).

## Trusted Upstream Sign-In

Behind an identity gateway, users can also reach the portal through [trusted upstream auth](https://docs.mindroom.chat/deployment/trusted-upstream-auth/) with a [Matrix identity](https://docs.mindroom.chat/deployment/trusted-upstream-auth/#matrix-identity) from a signed Matrix claim or the email-to-Matrix template; API-key and `MINDROOM_OWNER_USER_ID` authentication are rejected.
When more than one user signs in through the gateway, also set `MINDROOM_CONNECTIONS_AGENT`, or every user it admits gets full dashboard access (see [Security Boundary](https://docs.mindroom.chat/deployment/trusted-upstream-auth/#security-boundary)).
To share a hostname with another frontend, forward `/connections`, `/connections/*`, `/api/connections`, `/api/connections/*`, and `/api/oauth/*` to the MindRoom API, behind the authenticated upstream when you use trusted upstream sign-in.
Leave `/api/oauth/<provider_id>/client-metadata.json` reachable without signing in, because the authorization server of a remote MCP server that [uses a client ID metadata document](https://docs.mindroom.chat/mcp/#oauth-client-registration) fetches it.
Exclude `/connections` from the other application's service-worker navigation fallback.
Portal assets are served under `/connections/assets/`, so root `/assets/` can keep serving the other application.

## Troubleshooting

If the browser blocks the in-app sign-in CORS preflight, Chat cannot read a `401` or `403` response; check that `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` allows the exact client origin.

| Status and message | Fix |
| --- | --- |
| `401 Connections sign-in required` | [Sign in to the standalone portal](#open-the-standalone-portal), or enable trusted upstream auth |
| `403 Connections require a verified Matrix identity` | Configure a trusted upstream Matrix claim or email-to-Matrix template |
| `401 Invalid sign-in request` | The sign-in body was malformed, such as an incomplete OpenID token from Chat; open Connections from MindRoom Chat again, and update MindRoom Chat and MindRoom if it keeps failing |
| `403 Connections sign-in from MindRoom Chat needs a homeserver that binds tokens, or MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` | Turn on token binding on the homeserver (`mindroom_openid_audience` on MindRoom's Tuwunel fork), and set `MINDROOM_PUBLIC_URL` to the origin Chat opens unless that is `http://localhost:<MINDROOM_PORT>`, or list the Chat origin in `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` to accept the replay risk described under [Token Binding](#token-binding) |
| `403 Sign-in from the MindRoom app needs a homeserver that binds tokens` | Turn on token binding on the homeserver; unlike sign-in from Chat, listing origins in `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` does not help |
| `403 Connections sign-in is not allowed from this client` | Add the exact Chat origin to `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS`, or remove an `[]` value; fix any invalid entry because one disables the whole list; the iOS app gets it only from an `[]` or invalid list |
| `401 Matrix OpenID verification failed.`, `Invalid Matrix OpenID response.`, `Invalid Matrix OpenID subject.`, or `OpenID server does not match the configured Matrix server.` | Sign in to MindRoom Chat on the same homeserver as MindRoom, then open Connections again; on a homeserver that binds tokens, also set `MINDROOM_PUBLIC_URL` to the origin Chat opens |
| An administrator's Dashboard link from Connections asks for the API key | Check that `/_matrix/client/versions` lists `io.mindroom.openid_audience` as `true` and `MINDROOM_PUBLIC_URL`, or `http://localhost:<MINDROOM_PORT>` when unset, is the origin Chat opens; the warning `Could not check whether the homeserver binds OpenID tokens` means MindRoom could not read `/versions`, and `Dashboard access check failed after the binding probe` means the second token check failed. [Sign in to the standalone portal again](#open-the-standalone-portal) afterwards, because the session records dashboard access at sign-in |
| Opening the dashboard sends me to Chat | Your Connections session is not an administrator's: sign in at `/login` with `MINDROOM_API_KEY`, or add yourself to `administrators` and [sign in to the standalone portal again](#open-the-standalone-portal) |
| `503 Matrix OpenID verifier is unavailable.` | MindRoom could not reach the configured homeserver; check that it is up and reachable from MindRoom |
| `403 MINDROOM_CONNECTIONS_AGENT must name a private agent` | Point `MINDROOM_CONNECTIONS_AGENT` at an agent with `private.per: user` or `user_agent`, or unset it |
| `403 No connections are available for this account` | Give the user agent access or list them in `credential_managers` |
| `403 Connections require an HTTPS public origin, or HTTP on a local address` or `Connection changes require a same-origin request` | Use HTTPS, or a local address for plain HTTP, and open the portal from the `MINDROOM_PUBLIC_URL` origin |
| `404 Agent Keys are not enabled` | Turn the [egress broker](https://docs.mindroom.chat/deployment/egress-broker/) on |
