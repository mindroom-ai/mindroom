# Multi-User Codex Connections & Instant Fallback Design

**Date:** 2026-12-04
**Scope:** Option A — Per-user Codex subscription sign-in in MindRoom Connections + instant fallback with one-time foreground notice.

## Goal & Constraints

Allow users in a multi-user deployment (including headless Kubernetes) to sign in to their own ChatGPT/Codex subscription via MindRoom's existing Connections portal without touching a shell or pasting secrets into Matrix. When a user has not connected Codex (or their refresh token expires), their foreground turn immediately answers with the configured fallback model and posts one notice linking to Connections; once connected, subsequent turns automatically use Codex.

**Explicit constraints & non-goals:**
- **Codex only in v1.** Anthropic's Agent SDK and Claude Code compliance terms prohibit third-party hosted products from offering `claude.ai` subscription login without prior approval, so hosted Claude stays on API/Bedrock/Vertex.
- **No new `SecretRequestCard` schema or MindRoom Chat changes required.** Reuses MindRoom's existing Connections portal (`frontend/src/connections` + `/api/connections/...`) and plain Matrix `m.notice` links.
- **No custom OAuth callback endpoint.** OpenAI only allows its own registered callback URLs, so headless login uses Codex's documented `codex app-server` device-code flow over stdio (`account/login/start(type="chatgptDeviceCode")`).
- **Single primary runtime process in v1.** Pending in-flight login challenges live in primary process memory; a restart expires an active challenge without affecting already-saved credentials.
- **Keep it small and maintainable.** Target ~450–650 production LOC across backend and portal UI, plus focused tests.

## Architecture

### 1. Explicit Credential Scope & Isolation (`auth_scope`)

- Add `auth_scope: Literal["shared", "user"] = "shared"` to `ResponsesSettings` (`src/mindroom/providers/openai/settings.py`), accepted only on the `codex` route (`_RESPONSES_ACCEPTED["codex"]` in `providers/openai/build.py`).
- Validation in `ResponsesSettings.__post_init__` (or `build.py` config validation):
  - Reject any value other than `"shared"` or `"user"`.
  - Reject setting both `auth_scope: "user"` and explicit `codex_home`.
- **Credential storage path (`user` scope):**
  - Primary-only runtime storage (never mounted into worker pods):
    `<storage_root>/primary_runtime_scoped_credentials/model_accounts/codex/<sha256(canonical_mxid)[:32]>/auth.json`
  - Directories created with `0700`, `auth.json` written atomically with `0600` under its advisory file lock.
  - Canonical user ID uses `resolve_human_requester_alias(requester_id, config, runtime_paths)` when config is available (same canonicalization used by Connections/Agent Keys).
- **Fail-closed resolution in `providers/openai/build.py`:**
  - In `auth_scope == "shared"`, preserve existing `codex_home` / `CODEX_HOME` / `~/.codex` behavior unchanged.
  - In `auth_scope == "user"`:
    - Require a valid human `requester_id` on `runtime.execution_identity` (non-empty, not None, not an internal MindRoom agent account if detectable, i.e., require a Matrix user ID `@...` that is not a managed agent user).
    - Never fall back to `CODEX_HOME` or `~/.codex`.
    - When no valid user identity exists or `<user_dir>/auth.json` is missing/unreadable/unrefreshable, raise `AuthenticationFailed(..., provider="codex", status_code=401, code=PROVIDER_LOGIN_REQUIRED)`.
    - When an upstream HTTP 401 arrives from `CODEX_BASE_URL` on a `user`-scoped Codex model, also tag the resulting `AuthenticationFailed` with `code=PROVIDER_LOGIN_REQUIRED` (so revoked sessions trigger the reconnect path and fallback notice cleanly).
- **Per-scope cooldown isolation (`providers/registry.py` + `providers/pipeline/fallback.py`):**
  - `_cooldown_key(config, model_name, *, runtime_paths, execution_identity)` appends the resolved credential scope for `user`-scoped Codex models (`:user:<user_hash>` or `:user:anonymous` when no requester). Shared models keep their existing shared cooldown key.
  - Add `clear_cooldowns_for_scope(scope_suffix: str)` in `providers/pipeline/fallback.py` so connecting/reconnecting Codex immediately clears any active cooldown for that user's Codex routes.
- **Usage & passive rate-limit isolation:**
  - `ResponsesAdapter` already keys passive rate-limit headers by `normalize_codex_scope_key(self.settings.codex_home)`. Since `settings.codex_home` resolves to the user's unique directory, passive headers are automatically isolated per user.
  - In `src/mindroom/usage/provider_accounts.py`, skip `auth_scope == "user"` Codex models from shared/admin host account discovery (so they never probe the pod's `~/.codex` as if it were shared).

### 2. Codex Device-Code Login Session Manager (`src/mindroom/providers/openai/codex_login.py`)

- Manages per-user headless device-code login sessions via `codex app-server`:
  - Spawns `[codex_cli, "app-server", "--listen", "stdio://", "-c", 'cli_auth_credentials_store="file"']` in an **isolated `0700` scratch directory** with `start_new_session=True` and a minimal scrubbed environment (`PATH`, `HOME=<scratch>`, `CODEX_HOME=<scratch>`, plus `SSL_CERT_FILE`/`SSL_CERT_DIR`/`REQUESTS_CA_BUNDLE` if set).
  - Running in a scratch directory ensures `codex app-server`'s background state (`.tmp/`, plugin clones, SQLite DBs) never pollutes the user's credential directory and an aborted/failed reconnect never corrupts an existing `auth.json`.
  - JSON-RPC handshake:
    1. `initialize` (`clientInfo: {"name": "mindroom", "version": __version__}`, `capabilities: {"experimentalApi": True}`)
    2. `initialized` notification
    3. `account/login/start` (`{"type": "chatgptDeviceCode"}`) → returns `{loginId, verificationUrl, userCode}`
  - Background task reads stdout JSON-RPC notifications until:
    - `account/login/completed` with `success: True`: reads `<scratch>/auth.json`, validates ChatGPT OAuth payload (`auth_mode == "chatgpt"` and non-empty `tokens.access_token`), atomically writes it (`0600`) under lock to the user's permanent `auth.json`, clears the user's fallback cooldown and disconnected-episode notice suppression, marks challenge `completed`, and reaps the process group + scratch dir.
    - `account/login/completed` with `success: False`: marks challenge `failed` with sanitized error message and reaps.
    - TTL expiry (15 minutes, matching OpenAI's device-code lifetime): sends `account/login/cancel` (best-effort), reaps process group + scratch dir, marks `expired`.
    - Explicit cancel or disconnect: cancels active challenge, reaps process group + scratch dir.
    - Process shutdown (`close_at_process_shutdown`): reaps every active helper process group and scratch dir cleanly.
- Concurrency & lifecycle guards:
  - One active pending challenge per `(storage_root, canonical_user_id)`; calling `start` again while pending returns the existing active challenge.
  - Global cap on concurrent active login helpers (`_MAX_ACTIVE_LOGINS = 16`) to prevent resource exhaustion.
  - `disconnect(storage_root, canonical_user_id)` cancels any active challenge, removes `auth.json` (and lock file) under lock, clears fallback cooldowns and notice suppression.
  - Never logs `userCode`, tokens, or `auth.json` contents.

### 3. Connections API (`src/mindroom/api/connections_model_accounts.py`)

Mounted in `src/mindroom/api/main.py` alongside `connections.router`. Uses `require_connections_user`, `require_connections_same_origin`, `CONNECTIONS_HEADERS` (`Cache-Control: no-store`, etc.), and `resolve_human_requester_alias`.

- `GET /api/connections/model-accounts`:
  - Returns `ModelAccountsResponse(accounts=[...])`.
  - Returns one `ModelAccountEntry` for `provider: "codex"` when the committed runtime config has a `provider: codex` model with `auth_scope == "user"`, or when the caller has saved credentials or a pending or recently settled challenge.
    Keeping the account visible after model removal lets the caller disconnect or cancel.
    - `provider: "codex"`
    - `display_name: "Codex (ChatGPT)"`
    - `models: list[str]` (display names or model keys of configured user-scoped Codex models)
    - `connected: bool` (read-only via `codex_login_status`, never triggers refresh)
    - `plan_type: str | None`
    - `cli_available: bool` (`shutil.which("codex") is not None`)
    - `challenge: ModelAccountChallenge | None` (`login_id`, `verification_url`, `user_code`, `expires_at`, `status`, `error`)
  - Otherwise returns `accounts: []`.
- `POST /api/connections/model-accounts/codex/connect`:
  - Same-origin check; requires at least one user-scoped Codex model in config (404 otherwise); returns 503 if `codex` CLI is unavailable or concurrency cap reached.
  - Starts or reuses the caller's active device-code challenge and returns `ModelAccountChallenge`.
- `POST /api/connections/model-accounts/codex/cancel` → `204`:
  - Same-origin check; cancels any active challenge for the caller.
- `POST /api/connections/model-accounts/codex/disconnect` → `204`:
  - Same-origin check; cancels any active challenge and deletes the caller's stored `auth.json`.

### 4. Foreground Fallback Notice & Terminal Error Copy

- **New error marker (`src/mindroom/llm/errors.py`):**
  - `PROVIDER_LOGIN_REQUIRED = "provider_login_required"`.
- **Pipeline signal (`src/mindroom/llm/provider.py`, `providers/pipeline/fallback.py`):**
  - Add optional fields to `ModelSelected`:
    - `fallback_from_model: str | None = None`
    - `fallback_reason: str | None = None`
    - `fallback_provider: str | None = None`
  - In `fallback_stream()`, when switching to a fallback member after an uncommitted `AuthenticationFailed` whose `code == PROVIDER_LOGIN_REQUIRED`, populate those fields on the yielded `ModelSelected` event.
- **Foreground turn propagation (`src/mindroom/ai.py`, `src/mindroom/response_runner.py`):**
  - `StreamTracker` / `_StreamingAttemptState` captures the primary login-required fallback metadata `(provider, primary_model_name, fallback_model_name)` onto `CompletedAttempt`.
  - When a visible foreground human turn completes in `response_runner.py` (skipping `quiet`, `participation`, `contact_turn`, delegated/subagent runs, and non-human requesters):
    - Check in-memory per-`(storage_root, canonical_requester_id, provider)` episode suppression tracker (cleared when the user connects or disconnects Codex).
    - If not yet notified in this disconnected episode, mark notified and send one best-effort `m.notice` in the conversation:
      - With `configured_public_url(runtime_paths)`:
        `Codex isn't connected for your account, so I used <fallback_label> for this reply. [Connect Codex](<public_url>/connections/#model-accounts) for future replies.`
      - Without public URL:
        `Codex isn't connected for your account, so I used <fallback_label> for this reply. Open your MindRoom Connections page to connect Codex for future replies.`
- **No-fallback error copy (`src/mindroom/error_handling.py`):**
  - When `AuthenticationFailed` with `code == PROVIDER_LOGIN_REQUIRED` is terminal (no eligible fallback), classify it cleanly:
    - Title: `"Codex sign-in required"` (or `f"{provider_text} sign-in required"`).
    - Summary: `"Connect your Codex account in MindRoom Connections, then retry."` (including `<public_url>/connections/#model-accounts` when `runtime_paths` has `MINDROOM_PUBLIC_URL`).

### 5. Connections Portal UI (`frontend/src/connections/ModelAccounts.tsx`)

- Mounted inside `Connections.tsx` right above `<ConnectedClients />` in a `<section id="model-accounts">`.
- Fetches `GET /api/connections/model-accounts` via `requestConnection`. If `accounts` is empty, renders nothing.
- For each account (`Codex (ChatGPT)`):
  - Shows status badge (`Connected` with plan type if present, or `Not connected`) and the list of models using it.
  - Not connected + `!cli_available`: shows informational note that the server does not have `codex` installed.
  - Not connected + `cli_available`: **Connect Codex** button → `POST .../connect`.
  - Active `pending` challenge: shows large monospace one-time code, **Copy code** button, external **Open OpenAI sign-in** link (`target="_blank" rel="noopener noreferrer"`), status text (*"Waiting for sign-in…"*), and **Cancel** button. Polls `GET /api/connections/model-accounts` every 2.5s until connected, expired, or failed (cleanly aborted on unmount).
  - Connected: **Reconnect** button (starts a new device-code challenge without deleting existing credentials until the new login succeeds) and **Disconnect** button behind existing `ConfirmDialog`.

### 6. Documentation

- Document `extra_kwargs.auth_scope: user` and the Connections Model Accounts flow in `docs/connections-portal.md` and add a concise commented example in `cluster/k8s/runtime/config-multi-user.example.yaml`.

## Security & Failure-Mode Invariants

1. **Zero cross-user leakage:** User A's missing auth, rate limit, login challenge, or `auth.json` never affects User B.
2. **Primary-only secret storage:** Per-user `auth.json` lives strictly under `primary_runtime_scoped_credentials/` (`0700`/`0600`), never mounted into worker pods or exposed in agent workspaces.
3. **Never silent host fallback:** `auth_scope: user` with missing/non-human `requester_id` fails closed with `PROVIDER_LOGIN_REQUIRED` rather than reading `~/.codex`.
4. **No secret/code leaks:** `user_code` and tokens never appear in logs, Matrix events, or LLM context.
5. **No orphan subprocesses or corrupted creds:** `codex app-server` runs in a `0700` scratch dir with its own process group (`start_new_session=True`), only copies validated `auth.json` atomically on success, and is reaped on completion, cancel, timeout, disconnect, and process shutdown.
6. **Clean `tach.toml` boundaries:** Provider pipeline stays independent of API/Matrix layers; `api/connections_model_accounts.py` consumes `providers.openai.codex_auth` and `providers.openai.codex_login` cleanly.
