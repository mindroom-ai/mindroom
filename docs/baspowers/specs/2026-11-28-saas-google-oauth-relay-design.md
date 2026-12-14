# SaaS Google OAuth Relay & Free-Scope Verification Prep Design

**Date:** 2026-11-28
**Branch:** `feat/saas-google-oauth-relay`

## Goal

Let hosted MindRoom SaaS instances (`https://<customer>.mindroom.chat`) and paired local installs share one verified Google Cloud project (`mindroom-468605`) for Google's free-to-verify scopes (`google_calendar`, `google_docs`, `google_sheets`, `google_tasks`) without exposing Google's OAuth `client_secret` to tenant pods, without wildcard redirect URIs, and without unverified restricted scopes (`google_gmail`, `google_drive`) poisoning **Connect all**.

## Architecture

### 1. Platform Backend Google OAuth Relay (`saas-platform/platform-backend`)

`platform-backend` (`https://api.<PLATFORM_DOMAIN>`) holds the single Web application Google OAuth client (`GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET`) and an operator-configurable `GOOGLE_OAUTH_ALLOWED_PROVIDERS` allowlist (default: `google_calendar,google_docs,google_sheets,google_tasks`).

Per-instance authentication reuses the existing deterministic `instance_platform_sso_secret(instance_id)` via domain-separated HMAC:
- `relay_key(iid) = base64url(HMAC-SHA256(instance_platform_sso_secret(iid), b"mindroom.platform_google_oauth_relay.v1"))`
- Platform-only AEAD key (never shared with any tenant): `aead_key = base64url(HMAC-SHA256(root_secret, b"mindroom.platform_google_oauth_aead.v1"))` using `cryptography.fernet.Fernet` (AES-128-CBC + HMAC-SHA256).

Three stateless endpoints mounted under `/oauth/google` (no Supabase writes on refresh; `AuditLoggingMiddleware` skips `/oauth/google/token` refreshes):

1. **`GET /oauth/google/client`**
   - Authenticated by `Authorization: Bearer mr1.<iid>.<relay_key>` where `<iid>` matches `sso._INSTANCE_ID_LABEL` (`[1-9][0-9]*`).
   - Returns `503` if `GOOGLE_OAUTH_CLIENT_ID` or `GOOGLE_OAUTH_CLIENT_SECRET` is unset, or if `allowed_providers` is empty.
   - Returns `200` (`Cache-Control: no-store`) with `{"client_id", "redirect_uri", "token_url", "allowed_providers"}` — never `client_secret`.
   - `redirect_uri` is `https://api.<PLATFORM_DOMAIN>/oauth/google/callback`; `token_url` is `https://api.<PLATFORM_DOMAIN>/oauth/google/token`.

2. **`GET /oauth/google/callback`** (Google's single exact-match Web redirect URI)
   - Reads `state`, optional `code`, optional `error` from query string.
   - Extracts unverified JWT header `kid`, validates `_INSTANCE_ID_LABEL.fullmatch(kid)`, derives `relay_key(kid)`, and verifies the HS256 JWT (`typ == "platform_google_oauth_state"`, `aud == "platform_google_oauth_callback"`, `iid == kid`, `pid in allowed_providers`, bounded `iat`/`exp` <= 900s, non-empty `st`).
   - If `code` is present (and no `error`), seals `{"typ": "code", "iid": iid, "cid": GOOGLE_OAUTH_CLIENT_ID, "code": code, "exp": now + 300}` with platform-only Fernet into `mr1c.<token>`.
   - Redirects `302` (`Cache-Control: no-store`, `Referrer-Policy: no-referrer`) to `https://<iid>.<INSTANCE_BASE_DOMAIN>/api/oauth/<pid>/callback` with query params `state=<st>` plus either `code=<sealed_code>` or `error=<error>`.

3. **`POST /oauth/google/token`**
   - Accepts OAuth2 `application/x-www-form-urlencoded` with `client_secret_post` (`client_id == GOOGLE_OAUTH_CLIENT_ID`, `client_secret == mr1.<iid>.<relay_key>`) — matching both Authlib (`AsyncOAuth2Client`) and `google-auth` (`Credentials.refresh`).
     Rejects duplicate/conflicting auth fields.
   - Rate-limited per authenticated `iid` (and IP).
     Returns `400 invalid_grant` when the instance record is missing, including after a deprovisioned instance's record is removed.
     Returns `503 temporarily_unavailable` when an existing instance is inactive (including a retained `deprovisioned` record) or the status check is unavailable, preserving the grant.
   - `grant_type == "authorization_code"`: unseals `mr1c.<token>`, verifies `typ == "code"`, `iid` matches caller, `cid == GOOGLE_OAUTH_CLIENT_ID`, not expired; sends `{grant_type, code, code_verifier (if present), redirect_uri, client_id, client_secret}` to `https://oauth2.googleapis.com/token` (redirects disabled). On `200`, validates every scope in Google's returned `scope` string against the union of allowed provider scopes + Google OpenID identity scopes (`openid`, `email`, `profile`, `userinfo.email`, `userinfo.profile`); rejects with `403` if missing/empty or containing any disallowed scope. Seals any returned `refresh_token` into `mr1r.<fernet({"typ": "refresh", "iid": iid, "cid": client_id, "rt": refresh_token, "scopes": granted_scopes})>`.
   - `grant_type == "refresh_token"`: unseals `mr1r.<token>`, verifies `typ == "refresh"`, `iid` matches caller, `cid == GOOGLE_OAUTH_CLIENT_ID`, and every scope in its stored `scopes` is still permitted by current `GOOGLE_OAUTH_ALLOWED_PROVIDERS`; forwards `{grant_type, refresh_token, client_id, client_secret}` to `https://oauth2.googleapis.com/token`.
     Validates any returned `scope`, re-seals any rotated `refresh_token`, and passes through Google OAuth 4xx errors such as `400 invalid_grant`.
   - Normalizes upstream 5xx errors to `503 temporarily_unavailable` for Google 503s and `502 temporarily_unavailable` for other Google 5xx responses.
   - Never logs codes, tokens, or secrets; returns `Cache-Control: no-store`.

### 2. MindRoom Runtime (`src/mindroom/oauth/`, `src/mindroom/api/`)

- **Zero public `OAuthProvider` signature change** (`tests/test_plugin_api.py` stays untouched).
- `OAuthRuntimeEndpoints` gains optional defaulted fields:
  - `prepare_authorization_state: Callable[[str], str] | None = None`
  - `omitted_auth_params: tuple[str, ...] = ()` (the relay sets `omitted_auth_params=("include_granted_scopes",)` so Google does not fold prior restricted grants into shared-client consent)
- `OAuthClientConfigResolution` gains `platform_relayed: bool = False`.
- **Platform relay bootstrap (`src/mindroom/oauth/google.py`):**
  - Reads `MINDROOM_PLATFORM_GOOGLE_OAUTH_URL` (must be HTTPS, or HTTP loopback for dev/tests), `MINDROOM_PLATFORM_SSO_SECRET`, and `CUSTOMER_ID` (canonical numeric label).
  - Custom saved Google client (`google_<provider>_oauth_client` or non-bootstrapped `google_oauth_client`) ALWAYS takes precedence over the relay.
  - Bootstraps `GET {base}/client` with `Authorization: Bearer mr1.<customer_id>.<relay_key>` and caches `{client_id, allowed_providers, _oauth_client_runtime_bootstrap: true, _oauth_platform_relay: true, _oauth_platform_relay_url: base, _oauth_client_runtime_bootstrap_fetched_at}` — **zero secrets written to disk**.
  - Never falls back to the local desktop provisioning client when `MINDROOM_PLATFORM_GOOGLE_OAUTH_URL` is configured.
  - Derives `redirect_uri = f"{base}/callback"` and `token_url = f"{base}/token"` from configured `MINDROOM_PLATFORM_GOOGLE_OAUTH_URL` (never trusts URLs from cached JSON) and computes `client_secret = f"mr1.{customer_id}.{relay_key}"` in memory only.
  - Returns `None` from `client_config_resolution` when `_oauth_platform_relay` is True and `self.id not in allowed_providers` (or when `MINDROOM_PLATFORM_GOOGLE_OAUTH_URL` / `MINDROOM_PLATFORM_SSO_SECRET` / `CUSTOMER_ID` is missing or mismatched).
  - Returns `OAuthRuntimeEndpoints(authorization_url=..., token_url=f"{base}/token", token_endpoint_auth_method="client_secret_post", prepare_authorization_state=..., omitted_auth_params=("include_granted_scopes",))`.
- **Refresh pinning in BOTH refresh paths:**
  - `providers.py:refresh_token_data` already verifies `stored_token_url == endpoints.token_url`.
  - `oauth/client.py:_raw_credentials_from_token_data` MUST also verify `token_data.get("token_uri") == expected_token_url` (where `expected_token_url` is the resolved runtime token URL for relay vs direct Google) before constructing `GoogleOAuthCredentials` with `client_secret`.
- **Browser origin & Connect all & Policy hardening:**
  - `api/oauth.py:_client_returns_to_request`: for `resolution.platform_relayed`, require `MINDROOM_PUBLIC_URL` to be set and match `is_valid_hosted_oauth_callback_for_request(provider.default_redirect_uri(runtime_paths), hostname)` (or loopback in tests).
  - `oauth/service.py:oauth_public_base_url`: never fall back to `client_config.redirect_uri` when `resolution.platform_relayed` is True.
  - `api/connections.py:_consent_group_members`: compare `(client.client_id, endpoints.authorization_url, endpoints.token_url, resolution.platform_relayed)` using resolved endpoints rather than static `provider.token_url`.
  - `api/credentials_oauth_policy.py`: reject caller-supplied underscore keys (`_oauth_platform_relay`, `_oauth_client_runtime_bootstrap`, etc.) in OAuth client config writes.
  - `scripts/local_mindroom_provisioning_service.py` + `scripts/local_mindroom_provisioning_service.nix`: add optional `MINDROOM_GOOGLE_OAUTH_ALLOWED_PROVIDERS` (when set, returned as `allowed_providers` and respected by `google.py` on local installs too; when unset, omitted so all providers work as before).

### 3. Helm Charts, Privacy Policy & Docs

- `cluster/k8s/platform/templates/all.yaml` & `values-prod.example.yaml`: wire optional `googleOAuth.clientId`, `googleOAuth.clientSecret`, `googleOAuth.allowedProviders` → `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET_FILE`, `GOOGLE_OAUTH_ALLOWED_PROVIDERS`.
- `cluster/k8s/instance/templates/deployment-mindroom.yaml`: pass `MINDROOM_PLATFORM_GOOGLE_OAUTH_URL: "https://api.{{ $platformDomain }}/oauth/google"` on hosted instances.
- `saas-platform/platform-frontend/src/app/privacy/page.tsx`: add a concise **Google API Services** section with the Google API Services User Data Policy & Limited Use disclosure directly on `https://app.mindroom.chat/privacy` (linked from homepage) so Google OAuth reviewers see it on the homepage's privacy link without hopping domains.
- `docs/deployment/google-services-oauth.md`: document the SaaS platform relay and free-scope verification path.
