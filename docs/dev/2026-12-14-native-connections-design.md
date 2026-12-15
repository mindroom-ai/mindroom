# Native Connections HTTP authority

## Goal

Chat can call the existing personal Connections data API directly, including consent starts, without bringing a portal cookie or sending credentials through Matrix. The standalone portal and protected report handoff keep their browser sessions. This proof does not complete provider callbacks from Chat's external browser.

## Decisions

- Exchange `POST /api/connections/session/token` with `{"openid_token": ...}` for `{token, matrix_user_id, expires_in}` (seconds). `DELETE` at the same route revokes the bearer and returns 204. Reuse the bounded in-memory client session store implementation in a **separate** app-state slot; neither credential is valid in the other's API. Restarts expire these sessions.
- Require `verify_bound_matrix_openid` for every exchange, even for explicitly configured web origins. Use the existing Connections public-origin, sign-in switch and visible-agent checks. Bind each bearer to the requesting origin and deployment origin. Recheck the current origin policy, local Matrix subject, user header and visible-agent eligibility on every data request. A supplied `Authorization` never falls back to a portal cookie or upstream login. Chat sends `Authorization: Bearer …` and `X-MindRoom-Connections-User` with credentials omitted, and refuses redirects.
- Web origins use the existing exact Connections allowlist or its hosted-Chat/local defaults. The bundled iOS and Electron `capacitor://localhost` origin uses the existing native sign-in rule: strict audience binding and the Connections off switch. Chat leaves Capacitor 9.2 Android’s `CapConfig` and `Bridge` defaults (`https://localhost`) unchanged; that origin follows the existing HTTP(S) origin policy, so a remote portal requires an explicit allowlist entry. Do not accept `null`, wildcard, or other custom-scheme origins. Cross-origin requests must send their actual Origin. A same-origin read without Origin only works with a bearer issued for that same deployment origin, with no contradictory fetch metadata. Mutations require explicit Origin.
- Only existing personal data handlers opt into the new identity. Their existing agent/provider, requester, egress, contact and MCP account/selection checks still own authorization. Cookie and upstream mutations retain the same-origin requirement. Connections data preflights use current Connections origin policy without credentials; standalone sign-in and unrelated APIs keep their existing policies.
- `connections_sign_in_page` emits `/connections?intent=signin`. Old Chat routes by path and still posts the same form; new web Chat also recognizes legacy bare URLs. The backend continues to own the report return cookie, without placing any report location in the Chat link.

## Provider continuation seam

Single-provider, consent-group and Agent Keys consent starts still resolve the target and produce the provider URL and correlation ID. Bearer-initiated starts record `AuthSource.CONNECTIONS_BEARER` in `CONNECTIONS_PENDING_OAUTH_STATE_KIND`; the standalone reader does not accept that kind. The next stage owns browser return delivery and authenticated completion: bind it to the initiating deployment, origin, user and exact flow, consume once, and reauthorize the target and stored generation before credential publication. Do not widen the standalone callback's cookie policy or reuse MCP browser consent as a continuation.

## Rejected alternatives

No shared dashboard/client bearer, Matrix route registration, iframe/cross-site cookie, new persisted session database, or broadening the Android allowlist. No general-purpose authentication bypass.

## Evidence

Use real HTTP requests with an isolated binding homeserver and invented data. Verify exchange, authorization across the personal API families, a persisted mutation, consent starts, expiry/revocation, wrong user/origin, policy changes, no cookie fallback, and denial on protected sibling surfaces. Keep the standalone sign-in/probe, same-origin mutations, OAuth callback and report round trip covered by regression tests.
