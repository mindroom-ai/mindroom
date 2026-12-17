# Connections Portal

The Connections portal at `/connections` lets each person who uses a deployment's agents connect and disconnect their own OAuth accounts without administrator dashboard access.
It is on by default, and users open it from MindRoom Chat.

## Open It From MindRoom Chat

In MindRoom Chat in your browser, go to **Settings → Agents & servers** and select **Open Connections** on the **Connected accounts** tile under **Connections & computers**.
This opens the backend's `/connections/` portal in a separate window and signs you in with your Chat account.
The `/connections/` page on Chat's web address, such as `https://chat.example.org/connections/`, signs you in and opens the backend portal in the same tab when Chat has exactly one MindRoom server and can hand off sign-in to it.
It shows the **Connected accounts** tile instead if Chat has no server or several servers, cannot get a sign-in token, or uses HTTPS with an HTTP server such as `http://localhost:8765` (the browser omits the Chat origin from the cross-site post).
On a homeserver that binds tokens to one deployment (MindRoom's Tuwunel fork with `mindroom_openid_audience` on, see [Token Binding](#token-binding)), MindRoom needs no settings for this when Chat opens it at `http://localhost:<MINDROOM_PORT>`, such as MindRoom on the user's own machine beside MindRoom's hosted Chat at `https://chat.mindroom.chat`, or a Docker stack opened on the machine it runs on.
For any other address, such as a public one or a LAN address like `http://192.168.1.10:8765`, set `MINDROOM_PUBLIC_URL` to the origin Chat opens, so the homeserver accepts the tokens and OAuth callbacks come back to MindRoom.
On a homeserver that does not bind tokens, list the Chat origins in `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS`, which accepts the replay risk described under [Token Binding](#token-binding).
Chat opens the backend configured for Computers: the user's **Computer service URL** under **Settings → Agents & servers → Advanced → Computers**, or the deployment key `mindroom.computers.apiUrl` in Chat's `config.json`.
When neither is set, as in hosted MindRoom Chat, Chat on a homeserver that binds tokens opens the backend that the MindRoom agents in the user's rooms publish, the origin of `MINDROOM_PUBLIC_URL` or `http://localhost:<MINDROOM_PORT>`, with one button per backend when it finds several.
On other homeservers, set a **Computer service URL** if the deployment did not configure one.
Current MindRoom Chat native apps do not show the **Connected accounts** tile in Settings and open agents' connect and reset links directly, without signing in to the portal through Chat.

Sign-in works as follows:

1. The portal shows nothing until sign-in succeeds, then shows `Signed in as <display name>`, with the Matrix ID on hover.
   It ignores any session the browser still holds, so the account signed in to Chat replaces another account's session in the same browser.
2. MindRoom accepts only users of its configured homeserver, and only from the Chat origins it allows (see `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` below).

In MindRoom Chat on the web, an agent's personal connect and reset links, which it posts when a tool needs an account, open the same way: Chat opens `/connections/?next=<link>` for a link to its Computers backend, and after its sign-in attempt the portal opens the link, which accepts the session of the requester it was made for; if sign-in failed, the link behaves as if opened directly.
The portal opens only `/api/oauth/<provider>/authorize` and `/api/oauth/<provider>/reset` links on its own origin.
Opened outside Chat, a link works in a browser that still holds that requester's session, and otherwise asks for the dashboard login.

When the window that opened the portal does not answer within five seconds, such as a page that only linked to it, the portal does not trust the browser's existing session, which may belong to another account than Chat's: it goes to Chat's sign-in page described below, and without one shows its message, which a later answer from Chat still replaces with the signed-in portal.
When the portal is opened directly rather than from Chat, or reloaded after the Chat tab that opened it closed, it uses the existing session or a [trusted upstream](https://docs.mindroom.chat/deployment/trusted-upstream-auth/) identity.
Without a session or upstream identity, it sends the browser to `/connections` on the first web origin in `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS`, so list the Chat origin people use first: Chat keeps its login per origin.
When that Chat has this backend as its only server and supports same-tab sign-in, it signs the user in and opens the portal again; a browser that comes back still signed out gets a link to that page instead, and without such an origin the portal gives directions for opening Connections from Chat in a browser.
If two Connections tabs, on any of its pages, are signed in as different accounts, the older tab refuses further requests and asks the user to reload.

## From The iOS App

When an iOS client implements the native Connections handoff, opening an agent's connect or reset link signs the browser in as the Chat user through two system sign-in sheets, one after the other.
Each sheet shows the system's "wants to use ... to Sign In" prompt.
The first closes by itself, and the second opens the link and continues to the provider's pages; after the provider's success page the user closes it.
It needs a homeserver that binds tokens (`io.mindroom.openid_audience`, see [Token Binding](#token-binding)), and `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` needs no entry for the app, because no browser origin vouches for its calls.
The same variable still turns the app's sign-in off: `[]`, or a list made invalid by a bad entry, refuses the app and every Chat.
The app confirms the browser's session with its own token, so a link forwarded to someone else cannot sign them in as the sender.
It confirms only a nonce issued by the backend it started with, so another backend, such as one an agent published in a shared room, cannot obtain a nonce from this one through the app.
The steps are described in [Connections portal sign-in](https://docs.mindroom.chat/architecture/security-posture/#connections-portal-sign-in).

## Published Reports

With `MINDROOM_PUBLISHED_REPORTS_ACCESS=signed_in`, a [published report](https://docs.mindroom.chat/tools/agent-orchestration/#report_publishing) opens only for people the portal admits: users of MindRoom's homeserver who may use at least one agent or manage its credentials, or a [trusted upstream](#trusted-upstream-sign-in) identity.
A signed-out browser goes to Chat's sign-in page described above and comes back to the page of the report it opened, with its query; without such a page it gets a page that asks to sign in from Chat, after which the link opens.
Without a sign-in, a link answers the same whether its report exists, was revoked, or never existed.
A signed-in browser opens the report under a view address with a key for that one report, valid for four hours, so the report's scripts, styles, fonts, and images load.
Anyone given the view address can open that report until its key expires, the report is revoked, or MindRoom restarts, so share the report's link instead.
Changing the setting keeps every link's address, and a revoked link stops opening at once.
Over plain HTTP, sign-in comes back to the report only when Chat and MindRoom share a host name; otherwise it opens the portal, and the link opens when opened again.

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` | unset | JSON list of the exact MindRoom Chat origins that may sign users in, such as `'["https://chat.example.org"]'`; unset or blank allows `https://chat.mindroom.chat`, plus any Chat on a local address while MindRoom itself is on a local address, and only while the homeserver binds tokens; `[]` turns sign-in from Chat, including the iOS app's, off |
| `MINDROOM_PUBLIC_URL` | unset | The origin users open the portal on, which must be HTTPS or plain HTTP on a local address; unset, the portal accepts the request's own origin, the token audience is `http://localhost:<MINDROOM_PORT>`, and OAuth callbacks use that same localhost origin |
| `MINDROOM_PUBLISHED_REPORTS_ACCESS` | `anyone_with_link` | Who may open [published reports](#published-reports): `anyone_with_link` (also when unset or blank), or `signed_in` for people signed in through the portal or trusted upstream auth; any other value stops MindRoom from starting |
| `MINDROOM_CONNECTIONS_AGENT` | unset | Optional private agent (`private.per: user` or `user_agent`) that the [MCP Gateway](https://docs.mindroom.chat/deployment/mcp-gateway/) selects for each user at first; under trusted upstream auth it also limits the dashboard to `administrators` (see [Security Boundary](https://docs.mindroom.chat/deployment/trusted-upstream-auth/#security-boundary)) |

A configured allowlist replaces both defaults.
Its entries are HTTPS origins, HTTP origins on a local address, or `capacitor://localhost`, without a path or wildcard, and one invalid entry disables the whole list.
A local address is `localhost`, a loopback address, or a private address in `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, or `fc00::/7`, such as `http://192.168.1.10:8080`; DNS names need HTTPS even when they resolve to a private address.
Sign-in, connect, and disconnect requests must come from MindRoom's own origin, `MINDROOM_PUBLIC_URL` when set and otherwise the address the request was sent to, so Chat's **Computer service URL** must be that origin.
Over plain HTTP, OAuth providers decide which redirect addresses they accept; Google, for example, accepts plain HTTP only for `localhost`.

## What The Portal Shows

The portal groups OAuth services by agent, covering every agent the user may use, private or shared, and the shared agents whose credentials the user may manage.
Services come from each agent's tools, including deferred tools and plugin or MCP OAuth providers; tools that need no browser sign-in are listed too, and room-dependent tools are marked **MindRoom only**.
The agent list shows at once, and each agent's counts of connected accounts and set keys fill in as they load.
Each service's status loads independently, so one failing or unconnected service does not block the others.
When an agent has two or more unconnected Google Workspace services, services of an additional Google workspace, or Microsoft 365 services, a **Connect all** button above its tools, such as **Connect all Google services**, connects them with one sign-in.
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
Users choose the agents and tools the optional [MCP Gateway](https://docs.mindroom.chat/deployment/mcp-gateway/#choose-exposed-agents-and-tools) exposes on the same page.
Users signed in from Chat have no email, so when MCP accounts are [SCIM-provisioned](https://docs.mindroom.chat/deployment/mcp-gateway/#managed-account-provisioning), that section uses the one active account whose `userName` maps to the signed-in Matrix user through `MINDROOM_TRUSTED_UPSTREAM_EMAIL_TO_MATRIX_USER_ID_TEMPLATE` and `MINDROOM_TRUSTED_UPSTREAM_EMAIL_DOMAIN`, the mapping a trusted upstream sign-in with that email uses.
Without that mapping, when trusted upstream auth is enabled with `MINDROOM_TRUSTED_UPSTREAM_JWT_MATRIX_USER_ID_CLAIM` (a signed Matrix claim takes precedence over the template), or when more than one active account maps to the same Matrix user, the section works only for users who sign in through the trusted upstream.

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
Select **Show usage** to load usage for all configured rows. It does not load automatically on a visit or sign-in.
Each configured row then shows reported tokens for that connection over the last seven days, from currently configured agents and other visible sessions.
Removing an agent can lower this total even if its sessions are still on disk.
If any usage snapshots could not be read, the row warns that the displayed total may be incomplete.
Unreadable snapshots do not necessarily mean tokens are missing from that total.
This is not an estimate of your subscription allowance; older untracked requests and API fallbacks are not included.
The row also shows the last reported allowance usage for the current sign-in, but only for windows whose Codex-reported reset time is still in the future.
The last reported time refers to the allowance reading as a whole, not the reset of any individual window.
Connections never contacts Codex to refresh those limits. After completing or canceling sign-in or disconnecting, select **Show usage** again.

If your login is missing or no longer works, eligible replies use the configured fallback and MindRoom posts a one-time notice; without a fallback, sign in and retry the reply.
Background system tasks without a requester identity, such as routing and thread summaries, use the configured fallback model instead of a personal Codex sign-in.
Enabling or rotating `MINDROOM_CREDENTIALS_ENCRYPTION_KEY` requires users with previously saved personal Codex logins to reconnect.

## Sessions And Dashboard Access

The session lasts one hour.
A restart signs everyone out; opening Connections from Chat again signs the user in again.
The portal shell at `/connections` is served without authentication, and every API route stays protected; API requests without a valid sign-in return `401`.
`GET /api/connections/session` returns the signed-in Matrix ID, or `401` without a sign-in; the signed-in answer and the `Connections sign-in required` 401 carry `sign_in_url`, naming that Chat page, when `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` lists a web origin.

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
Someone signed in to Connections who is neither in `administrators` nor `MINDROOM_OWNER_USER_ID` and opens a dashboard page goes back to the Chat origin they signed in from instead of the login, while `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` still lists it, else to the first web Chat origin listed there; `/login` still answers.
Sign-in from Chat works alongside `MINDROOM_API_KEY` dashboard auth and alongside trusted upstream sign-in.

## Token Binding

MindRoom sends the normalized origin of `MINDROOM_PUBLIC_URL` (lowercase scheme and host, no path, no default port) to the homeserver as the token's audience, or `http://localhost:<MINDROOM_PORT>` when it is unset, the address Chat opens for a backend on the same machine; `MINDROOM_PORT` defaults to the port of `mindroom run --api-port`, `8765` unless changed.
A homeserver that binds tokens, MindRoom's Tuwunel fork with `mindroom_openid_audience` on, then accepts only tokens Chat requested for that origin, and other homeservers ignore the audience.
MindRoom never derives the audience from the request, because a replaying backend controls the `Host` header, so on a binding homeserver sign-in fails with 401 when Chat opens another origin than the audience; then set `MINDROOM_PUBLIC_URL` to the origin Chat opens.
Without binding support tokens are not bound, and a backend that a user points Chat at could replay the token to another deployment on the same homeserver until the token expires.
On such a homeserver, keep the OpenID token lifetime short (`openid_token_ttl` on Tuwunel); MindRoom then accepts sign-in from Chat only from origins listed in `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS`, which accepts that risk.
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

| Status and message | Fix |
| --- | --- |
| `401 Connections sign-in required` | [Open Connections from MindRoom Chat in your browser](#open-it-from-mindroom-chat), or enable trusted upstream auth |
| `403 Connections require a verified Matrix identity` | Configure a trusted upstream Matrix claim or email-to-Matrix template |
| `401 Invalid sign-in request` | The sign-in body was malformed, such as an incomplete OpenID token from Chat; open Connections from MindRoom Chat again, and update MindRoom Chat and MindRoom if it keeps failing |
| `403 Connections sign-in from MindRoom Chat needs a homeserver that binds tokens, or MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` | Turn on token binding on the homeserver (`mindroom_openid_audience` on MindRoom's Tuwunel fork), and set `MINDROOM_PUBLIC_URL` to the origin Chat opens unless that is `http://localhost:<MINDROOM_PORT>`, or list the Chat origin in `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` to accept the replay risk described under [Token Binding](#token-binding) |
| `403 Sign-in from the MindRoom app needs a homeserver that binds tokens` | Turn on token binding on the homeserver; unlike sign-in from Chat, listing origins in `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS` does not help |
| `403 Connections sign-in is not allowed from this client` | Add the exact Chat origin to `MINDROOM_CONNECTIONS_ALLOWED_ORIGINS`, or remove an `[]` value; fix any invalid entry because one disables the whole list; the iOS app gets it only from an `[]` or invalid list |
| `401 Matrix OpenID verification failed.`, `Invalid Matrix OpenID response.`, `Invalid Matrix OpenID subject.`, or `OpenID server does not match the configured Matrix server.` | Sign in to MindRoom Chat on the same homeserver as MindRoom, then open Connections again; on a homeserver that binds tokens, also set `MINDROOM_PUBLIC_URL` to the origin Chat opens |
| An administrator's Dashboard link from Connections asks for the API key | Check that `/_matrix/client/versions` lists `io.mindroom.openid_audience` as `true` and `MINDROOM_PUBLIC_URL`, or `http://localhost:<MINDROOM_PORT>` when unset, is the origin Chat opens; the warning `Could not check whether the homeserver binds OpenID tokens` means MindRoom could not read `/versions`, and `Dashboard access check failed after the binding probe` means the second token check failed. Open Connections from Chat again afterwards, because the session records dashboard access at sign-in |
| Opening the dashboard sends me to Chat | Your Connections session is not an administrator's: sign in at `/login` with `MINDROOM_API_KEY`, or add yourself to `administrators` and open Connections from Chat again |
| `503 Matrix OpenID verifier is unavailable.` | MindRoom could not reach the configured homeserver; check that it is up and reachable from MindRoom |
| `403 MINDROOM_CONNECTIONS_AGENT must name a private agent` | Point `MINDROOM_CONNECTIONS_AGENT` at an agent with `private.per: user` or `user_agent`, or unset it |
| `403 No connections are available for this account` | Give the user agent access or list them in `credential_managers` |
| `403 Connections require an HTTPS public origin, or HTTP on a local address` or `Connection changes require a same-origin request` | Use HTTPS, or a local address for plain HTTP, and open the portal from the `MINDROOM_PUBLIC_URL` origin |
| `404 Agent Keys are not enabled` | Turn the [egress broker](https://docs.mindroom.chat/deployment/egress-broker/) on |
