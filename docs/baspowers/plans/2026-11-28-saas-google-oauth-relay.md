# SaaS Google OAuth Relay & Free-Scope Verification Prep Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task with the skill named in **Execution**. Steps use checkbox (`- [ ]`) syntax.

**Execution:** `baspowers:subagent-driven-development` — delegated to a `sol@xhigh` minimal subagent per `AGENTS.md`, followed by parallel `opus` + `astra` code reviews on the full diff.

**Goal:** Hosted SaaS MindRoom instances (`<customer>.mindroom.chat`) and paired local installs share one verified Google Cloud project (`mindroom-468605`) for free-to-verify Google Workspace scopes (`google_calendar`, `google_docs`, `google_sheets`, `google_tasks`).
Hosted instances use the stateless tenant-bound relay in `platform-backend`, while paired local installs fetch a separate Desktop OAuth client from the local provisioning service.
Update the homepage privacy policy for Google OAuth verification.

**Architecture:** `platform-backend` owns the Web OAuth `client_id`/`client_secret` and exposes three stateless endpoints under `/oauth/google/{client,callback,token}` authenticated per-instance via HMAC derived from `instance_platform_sso_secret(iid)` and platform-only Fernet sealing for authorization codes (`mr1c.`) and refresh tokens (`mr1r.`). MindRoom's runtime bootstraps non-secret relay metadata (`client_id`, `allowed_providers`) into `google_oauth_client`, derives the per-instance `client_secret` in memory, pins `token_uri` in both refresh paths (`providers.py` and `oauth/client.py`), disables `include_granted_scopes` on the shared client, and keeps unverified providers out of `Connect all`.

**Tech Stack:** Python 3.12+ (FastAPI, PyJWT, cryptography Fernet, Authlib, httpx, google-auth), Helm templates, Next.js/TSX (`privacy/page.tsx`), pytest, tach.

**Spec:** `docs/baspowers/specs/2026-11-28-saas-google-oauth-relay-design.md`

## Global Constraints

- Never expose Google's Web `client_secret` to tenant pods or persist `MINDROOM_PLATFORM_SSO_SECRET` / relay secrets to disk.
- Keep `OAuthProvider`'s public constructor signature unchanged (`tests/test_plugin_api.py` must pass unmodified).
- Keep `tach.toml` dependency direction clean (`uv run --with tach tach check --dependencies --interfaces`).
- Default `GOOGLE_OAUTH_ALLOWED_PROVIDERS` on `platform-backend` is `google_calendar,google_docs,google_sheets,google_tasks`.
- Soft size targets: `routes/google_oauth.py` ≤260 LOC (sibling `matrix_oidc.py` is 356 LOC), net runtime changes ≤300 LOC, tests ~1:1 prod:test covering real user flows and security invariants.
- End every commit with `--trailer "Assisted-by: MindRoom DevAgent:openai/gpt-6.2-sol <https://github.com/mindroom-ai/mindroom>"`.

## Review Focus

- Cross-tenant grant replay: tenant B presenting a raw Google code/refresh token or tenant A's sealed `mr1c.`/`mr1r.` handle at `/oauth/google/token` must be rejected (400/401/403).
- Scope escalation via Google incremental auth: a Google token response containing `gmail.modify` or `drive` (or missing/empty `scope` on initial exchange) must be rejected (403) before any token is returned to the tenant pod.
- Endpoint mismatch on custom/relay switch: a token stored with `token_uri = https://oauth2.googleapis.com/token` (or vice versa) must be rejected in BOTH `providers.py:refresh_token_data` and `oauth/client.py:_raw_credentials_from_token_data` before sending credentials.
- Caller-spoofed bootstrap markers: saving `_oauth_platform_relay` or `_oauth_client_runtime_bootstrap` via `/api/credentials/google_oauth_client` must be rejected with HTTP 400.
- `Connect all` member mismatch & fallback origin: `connections.py` must compare effective runtime endpoints (not static `provider.token_url`), and `oauth_public_base_url` must never return `https://api.<domain>` when `MINDROOM_PUBLIC_URL` is unset.

---

### Task 1: Platform Backend Google OAuth Relay

**Files:**
- Modify: `saas-platform/platform-backend/src/backend/config.py`
- Modify: `saas-platform/platform-backend/src/backend/services/provisioner_service.py`
- Create: `saas-platform/platform-backend/src/backend/routes/google_oauth.py`
- Modify: `saas-platform/platform-backend/src/backend/routes/__init__.py`
- Modify: `saas-platform/platform-backend/src/main.py`
- Modify: `saas-platform/platform-backend/src/backend/middleware/audit_logging.py`
- Test: `saas-platform/platform-backend/tests/test_google_oauth_relay.py`

**Interfaces:**
- Produces:
  - `provisioner_service.instance_google_oauth_relay_secret(instance_id: str) -> str` (derived via `base64url(HMAC-SHA256(instance_platform_sso_secret(instance_id), b"mindroom.platform_google_oauth_relay.v1"))` stripped of `=`).
  - `GET /oauth/google/client` → `{"client_id", "redirect_uri", "token_url", "allowed_providers"}` (auth: `Authorization: Bearer mr1.<iid>.<relay_key>`; 503 if unconfigured).
  - `GET /oauth/google/callback` → 302 to `https://<iid>.<base_domain>/api/oauth/<pid>/callback?state=<st>&code=mr1c.<sealed>` (or `&error=<err>`), `Cache-Control: no-store`, `Referrer-Policy: no-referrer`.
  - `POST /oauth/google/token` → proxies `authorization_code` (unsealing `mr1c.`) and `refresh_token` (unsealing `mr1r.`) via `client_secret_post` (`client_id`, `client_secret=mr1.<iid>.<relay_key>`), enforces allowed scopes, seals returned `refresh_token` as `mr1r.`, skips `AuditLoggingMiddleware` DB row for `/oauth/google/token`.

- [ ] **Step 1: Write failing tests** in `saas-platform/platform-backend/tests/test_google_oauth_relay.py` covering:
  - `GET /oauth/google/client` returns 503 when unconfigured, 401 on bad/non-canonical/wrong-tenant bearer token, 200 with no `client_secret` and default 4 free providers when configured.
  - `GET /oauth/google/callback` verifies HS256 JWT (`kid == iid`, `typ`, `aud`, `pid in allowed_providers`, bounded `exp`), rejects tampered/expired/wrong-tenant/disallowed-provider states with 400, seals `code` as `mr1c.` and redirects 302 with `Cache-Control: no-store` and `Referrer-Policy: no-referrer`, and forwards `error` without sealing.
  - `POST /oauth/google/token` exchanges `mr1c.` code with `code_verifier`, rejects raw unsealed codes/refresh tokens, rejects tenant A's sealed handle used by tenant B, rejects disallowed/missing scopes (`gmail.modify`, `drive`) with 403, returns sealed `mr1r.` refresh token, refreshes `mr1r.` and re-seals rotated refresh token, rejects deprovisioned instances (403) when Supabase returns `status="deprovisioned"`, preserves upstream `invalid_grant` (400) vs 5xx, and does not insert `audit_logs` rows on token refresh.
- [ ] **Step 2: Run tests to verify failure** on remote host (`dev-lxc` or `m5`).
- [ ] **Step 3: Implement** config vars (`GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET`, `GOOGLE_OAUTH_ALLOWED_PROVIDERS`), `instance_google_oauth_relay_secret`, `routes/google_oauth.py`, router registration in `main.py`, and skip `/oauth/google/token` in `AuditLoggingMiddleware`.
- [ ] **Step 4: Run `saas-platform/platform-backend` tests** and verify all pass.
- [ ] **Step 5: Commit** with trailer.

---

### Task 2: MindRoom Runtime Platform Relay, Refresh Pinning, Policy Hardening & Local Provisioning Parity

**Files:**
- Modify: `src/mindroom/oauth/providers.py`
- Modify: `src/mindroom/oauth/google.py`
- Modify: `src/mindroom/oauth/client.py`
- Modify: `src/mindroom/oauth/service.py`
- Modify: `src/mindroom/api/oauth.py`
- Modify: `src/mindroom/api/connections.py`
- Modify: `src/mindroom/api/credentials_oauth_policy.py`
- Modify: `scripts/local_mindroom_provisioning_service.py`
- Modify: `scripts/local_mindroom_provisioning_service.nix`
- Test: `tests/test_google_oauth_providers.py`, `tests/api/test_oauth_api.py`, `tests/api/test_connections_api.py`, `tests/api/test_credentials_api.py`, `tests/test_local_mindroom_provisioning_service.py`

**Interfaces:**
- Consumes: Task 1 `/oauth/google/{client,callback,token}` contract and `mr1.<iid>.<relay_key>` derivation.
- Produces:
  - `OAuthRuntimeEndpoints.prepare_authorization_state` and `extra_auth_params_overrides` (defaulted `None`).
  - `OAuthClientConfigResolution.platform_relayed: bool = False`.
  - `_google_runtime_bootstrapper` supporting `MINDROOM_PLATFORM_GOOGLE_OAUTH_URL` + `MINDROOM_PLATFORM_SSO_SECRET` + `CUSTOMER_ID` (caching non-secret metadata only, never writing secrets to disk, never falling back to desktop provisioning when relay env is configured, respecting `allowed_providers` for both relay and local provisioning).
  - Exact `token_uri` pinning in `oauth/client.py:_raw_credentials_from_token_data`.
  - `_client_returns_to_request` admitting `platform_relayed` only when `MINDROOM_PUBLIC_URL` matches request host via `is_valid_hosted_oauth_callback_for_request` (or loopback).
  - `credentials_oauth_policy.py` rejecting caller-supplied underscore keys (`_oauth_*`).

- [ ] **Step 1: Write failing tests** covering:
  - Platform relay bootstrap fetches `/client`, caches only non-secret fields (no `client_secret` on disk), returns `None` for disallowed providers (`google_gmail`, `google_drive`, `google_cloud`), never falls back to local desktop provisioning, and allows custom saved client to override it.
  - Authorization URL uses `https://api.example/oauth/google/callback`, drops `include_granted_scopes`, and wraps `state` in an HS256 JWT verifiable with `relay_key` (`kid == iid`, `pid == provider.id`, `st == inner_state`, `aud == "platform_google_oauth_callback"`).
  - `exchange_code` and `refresh_token_data` send `client_secret_post` with `mr1.<iid>.<relay_key>` to `{base}/token`; `oauth/client.py` rejects stored tokens whose `token_uri` mismatches the current resolved endpoint.
  - `api/oauth.py` allows `platform_relayed` connect on the hosted `MINDROOM_PUBLIC_URL` host and rejects mismatched host; `oauth_public_base_url` never returns the relay API origin.
  - `api/connections.py` `Connect all` groups only allowed relayed providers and compares effective runtime endpoints.
  - `api/credentials_oauth_policy.py` returns 400 when caller submits `_oauth_platform_relay` or `_oauth_client_runtime_bootstrap`.
  - `local_mindroom_provisioning_service.py` supports optional `MINDROOM_GOOGLE_OAUTH_ALLOWED_PROVIDERS` and returns `allowed_providers` only when set.
- [ ] **Step 2: Run targeted tests to verify failure**.
- [ ] **Step 3: Implement** the runtime and local provisioning changes cleanly.
- [ ] **Step 4: Run targeted tests + `test_plugin_api.py` + `tach check`** on remote host (`dev-lxc` or `m5`) and verify green.
- [ ] **Step 5: Commit** with trailer.

---

### Task 3: Helm Charts, Homepage Privacy Notice & Docs

**Files:**
- Modify: `cluster/k8s/platform/templates/all.yaml`
- Modify: `cluster/k8s/platform/values-prod.example.yaml`
- Modify: `cluster/k8s/instance/templates/deployment-mindroom.yaml`
- Modify: `saas-platform/platform-frontend/src/app/privacy/page.tsx`
- Modify: `docs/deployment/google-services-oauth.md`
- Modify: `docs/privacy.md`
- Test: `tests/` or `cluster/k8s/` Helm render / frontend test check

- [ ] **Step 1: Update Helm charts** (`all.yaml`, `values-prod.example.yaml`, `deployment-mindroom.yaml`):
  - Platform chart: optional `googleOAuth.clientId`, `googleOAuth.clientSecret`, `googleOAuth.allowedProviders` (defaults to `google_calendar,google_docs,google_sheets,google_tasks`), `GOOGLE_OAUTH_CLIENT_SECRET_FILE: /etc/secrets/google_oauth_client_secret` (secret key `google_oauth_client_secret` in `platform-secrets` when `create: true`).
  - Instance chart: add `MINDROOM_PLATFORM_GOOGLE_OAUTH_URL: "https://api.{{ $platformDomain }}/oauth/google"` on the `mindroom` container.
- [ ] **Step 2: Update `saas-platform/platform-frontend/src/app/privacy/page.tsx`** to add a concise **Google API Services** section directly on `https://app.mindroom.chat/privacy` stating how MindRoom uses Google API data, that MindRoom does not use Google user data to train AI models or sell/share it for ads, and the exact Google API Services User Data Policy + Limited Use adherence sentence (matching `docs/privacy.md`).
- [ ] **Step 3: Update `docs/deployment/google-services-oauth.md`** and `docs/privacy.md` to document the hosted SaaS platform OAuth relay (no tenant pod receives Google's `client_secret`; platform relay is stateless and never stores tokens) and the free-to-verify scope path.
- [ ] **Step 4: Verify** `helm template` on both `cluster/k8s/platform` and `cluster/k8s/instance` (if `helm` available), `saas-platform/platform-frontend` tests/build, and `ruff`/`tach` clean.
- [ ] **Step 5: Commit** with trailer.
