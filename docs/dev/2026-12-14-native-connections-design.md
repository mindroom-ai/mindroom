# Native Connections HTTP authority

## Goal

Chat can call the existing personal Connections data API directly, including consent starts, without bringing a portal cookie or sending credentials through Matrix.
The standalone portal and protected report handoff keep their browser sessions.

## Decisions

- Exchange `POST /api/connections/session/token` with `{"openid_token": ...}` for `{token, matrix_user_id, expires_in}` (seconds).
  `DELETE` at the same route revokes the bearer and returns 204.
  Reuse the bounded in-memory client session store implementation in a **separate** app-state slot; neither credential is valid in the other's API.
  Restarts expire these sessions.
- Require `verify_bound_matrix_openid` for every exchange, even for explicitly configured web origins.
  Use the existing Connections public-origin, sign-in switch and visible-agent checks.
  Bind each bearer to the requesting origin and deployment origin.
  Recheck the current origin policy, local Matrix subject, user header and visible-agent eligibility on every data request.
  An attempt using the dedicated `MindRoom-Connections` scheme never falls back to a portal cookie or upstream login; invalid or expired tokens are challenged with `WWW-Authenticate: MindRoom-Connections`.
  Generic Bearer, Basic, and raw trusted-upstream JWTs in `Authorization` do not select Connections token authentication.
  Chat sends `Authorization: MindRoom-Connections <token>` and `X-MindRoom-Connections-User` with credentials omitted, and refuses redirects.
- Web origins use the existing exact Connections allowlist or its hosted-Chat/local defaults.
  The bundled iOS and Electron `capacitor://localhost` origin uses the existing native sign-in rule: strict audience binding and the Connections off switch.
  Chat leaves Capacitor 9.2 Android’s `CapConfig` and `Bridge` defaults (`https://localhost`) unchanged; that origin follows the existing HTTP(S) origin policy, so a remote portal requires an explicit allowlist entry.
  Do not accept `null`, wildcard, or other custom-scheme origins.
  Cross-origin requests must send their actual Origin.
  A same-origin read without Origin only works with a bearer issued for that same deployment origin, with no contradictory fetch metadata.
  Mutations require explicit Origin.
- Only existing personal data handlers opt into the new identity.
  Their existing agent/provider, requester, egress, contact and MCP account/selection checks still own authorization.
  Cookie and upstream mutations retain the same-origin requirement.
  Connections data preflights use current Connections origin policy without credentials; standalone sign-in and unrelated APIs keep their existing policies.
- `connections_sign_in_page` keeps the same browser form and backend-owned report return cookie, using Chat’s separate sign-in route on a shared origin so the backend still owns `/connections`.
  See [Connections portal sign-in](../architecture/security-posture.md#connections-portal-sign-in) for the routes, exact server hint and legacy behavior.
- Account audience expectations are optional in both hosts and only compare against the authorized target; they cannot select targets or grant access.
  OAuth `account_scope` is `user` for requester-scoped providers and otherwise follows the effective worker scope, with no worker scope represented as `unscoped`.
  For tool connect and disconnect (reset), clients can send the advertised scope as `expected_account_scope`.
  For a group sign-in both hosts explicitly prepare the group, review its exact member IDs and scopes, and send both the exact ID set and the matching `expected_account_scopes` map on Connect.
  The standalone endpoint still accepts legacy `{}`.
  For personal Agent Keys OAuth connect, disconnect and reuse (`PUT`), clients can send `expected_account` with `provider`, `scope`, `separate_account` and `agent_scope` when the scope is advertised.
  After permission checks, a stale audience or target expectation returns 412 before a challenge, reset or reuse allowance; reopen Connections and review who can use the account before making a fresh decision instead of retrying the stale action.

## Browser return for Chat consent

1. Single-provider, consent-group and Agent Keys starts resolve the target with their existing permission checks.
   Both hosts call `POST /api/connections/agents/{agent_name}/consent-groups/{group}/prepare` only after the user chooses to check sign-in options.
   Prepare resolves the actual compatible services, provisioning an OAuth client if needed, and returns only provider IDs and account scopes without starting sign-in.
   On Continue both hosts send `expected_providers` (the provider IDs reviewed for the group) and `expected_account_scopes`.
   If that set differs from the server-selected members, the server returns 409 before issuing an OAuth challenge and directs the user to connect individually.
   In addition to `provider`, `auth_url`, `completion_origin` and `flow_id`, a bearer start returns a random `completion_secret` to the initiating dialog.
   Only its digest is retained in the opaque state.
   Neither the secret nor the bearer travels to the provider or the callback tab.
   Standalone starts do not return a secret.
2. The provider's existing callback recognizes the separate bearer OAuth state kind and consumes it without requiring a browser login.
   On success it shows a copyable, one-use receipt for up to three minutes, not the provider code.
   The code remains in server-side opaque state; no grant is exchanged or stored at this step.
   The hosted Google relay still enforces its own five-minute sealed-code expiry.
   Provider cancellation or error yields a browser notice with no receipt.
   For a bearer start whose client and deployment origins match, the callback can send `{flow_id, receipt}` on a channel named by that random flow ID, but only when its actual browser origin also matches.
   Chat listens only after **Continue in browser**, in the same origin and browser storage partition, and stops listening on submission, cancellation or a scope change.
   A receipt is not confirmation, and the fallback stays copyable when the browser cannot deliver it or the workspace is no longer listening.
   There is no opener message, receipt in a URL or local storage, native URL scheme or polling for Chat completion.
3. The original Chat dialog posts `{provider, flow_id, completion_secret, receipt}` to `POST /api/connections/oauth/complete`.
   Only a valid Connections bearer for the same Matrix user, client origin and deployment may redeem it, and both flow ID and secret must match.
   A matching receipt is consumed once.
   Completion rechecks the current agent/provider or Agent Keys service permissions and uses the existing token exchange, credential target binding and generation checks.
   It returns `{connected, skipped, missing_capabilities}`; `skipped` entries carry a provider ID and safe reason, including when a group connects only some members.
   Malformed requests do not echo submitted values.
   Hiding the dialog leaves the current flow and any pasted draft available to resume, while cancel or departure from the initiating account, server or action discards the local proof.
   A failed confirmation may leave the connection status uncertain, so Chat never resubmits a receipt automatically.

Standalone callback and popup behavior, dashboard and conversation links, MCP browser consent and report sign-in keep their existing authority.

## One workspace, two authentication hosts

Keep `/connections` available without the Chat client, including visits authenticated by a trusted upstream, but share the workspace layout and panels rather than maintaining a second presentation.
Embedding the standalone shell in Chat would couple the bearer workspace to browser history, cookies, and popup completion; sharing below the authentication boundary avoids that coupling and leaves the Chat package contract unchanged.
The portal still uses cookie-session sign-in and opens consent popups synchronously before an Agent Keys reuse write; Chat admits browser-return consent before that write.
Do not make Dashboard or report access depend on a Connections bearer.
The standalone entry must honor direct `/connections/contacts`, `/connections/egress#egress-agent-…`, and `/connections/#model-accounts` links and history changes without rerunning the opener handshake.
A failed identity read offers retry rather than guessing which sections or dashboard links are permitted.
Regression checks exercise standalone navigation and history, direct section routes, permission refusal without panel requests, the cookie popup and return-code flows, and the administrator-only dashboard panels.

## Rejected alternatives

No shared dashboard/client bearer, Matrix route registration, iframe/cross-site cookie, new persisted session database, or broadening the Android allowlist.
No general-purpose authentication bypass.

## Evidence

The API tests use an isolated binding homeserver and invented data.
They cover bearer exchange and scope, a persisted personal mutation, and an OAuth round trip against a separate loopback HTTP provider.
Checks include no exchange at browser return, rejection of mismatched authority and flow, receipt expiry/replay, provider denial, stale generation, partial consent and storage in an Agent Keys service's own account.
Regression coverage includes standalone sign-in, same-origin mutations, provider callbacks and the report round trip.
