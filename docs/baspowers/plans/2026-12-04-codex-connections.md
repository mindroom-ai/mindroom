# Multi-User Codex Connections & Instant Fallback Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task with the skill named in **Execution**. Steps use checkbox (`- [ ]`) syntax.

**Execution:** `baspowers:subagent-driven-development` — independent backend and frontend tasks with clean interfaces, implemented by `sol@xhigh` and verified via the staged review ladder.

**Goal:** Enable per-user Codex subscription sign-in via MindRoom's Connections portal (`codex app-server` device-code flow) with isolated primary-only credential storage, per-scope cooldowns, and instant fallback with a one-time foreground notice.

**Architecture:** Add `auth_scope: "shared" | "user"` to Codex's `ResponsesSettings`, resolve `user`-scoped `auth.json` paths under `storage_root/primary_runtime_scoped_credentials/model_accounts/codex/<hash>`, and tag missing/expired user-scoped Codex auth with `PROVIDER_LOGIN_REQUIRED`. Manage headless device-code login via a scratch-dir `codex app-server` session manager exposed through `/api/connections/model-accounts` and a new `ModelAccounts` section in `frontend/src/connections`, while `fallback_stream` annotates `ModelSelected` so `response_runner.py` emits one `m.notice` per disconnected episode on visible foreground turns.

**Tech Stack:** Python 3.14, FastAPI, Pydantic, `codex app-server` stdio JSON-RPC, React/TypeScript/Vitest (`frontend/src/connections`), `tach` module boundary checker.

**Spec:** `docs/baspowers/specs/2026-12-04-codex-connections-design.md`

## Global Constraints

- Codex only in v1 (no hosted Claude login, no new `SecretRequestCard` schema, no MindRoom Chat repo changes).
- Per-user Codex credentials live only under `storage_root/primary_runtime_scoped_credentials/model_accounts/codex/<hash>` with `0700` dirs and `0600` files, never falling back to `~/.codex` or `CODEX_HOME`.
- Never log `user_code`, tokens, or `auth.json` contents; never put device codes into Matrix events or LLM context.
- Every new internal module import must satisfy `tach check --dependencies --interfaces`.
- Target ~450–650 production LOC total across backend and frontend; keep tests focused on real invariants (~1:1 test:prod ratio).

## Review Focus

- **User A vs User B isolation on cooldowns and credentials:** User A lacking Codex auth must not cool down Codex for User B, and User B's turn must never read User A's or the pod's `~/.codex/auth.json`.
- **Non-human / missing requester fail-closed:** Background jobs, router, compaction, or requests with `execution_identity=None` / `requester_id=None` on an `auth_scope: user` model must raise `AuthenticationFailed(code=PROVIDER_LOGIN_REQUIRED)` (falling back silently without posting a notice), never read `~/.codex`.
- **Reconnect preserves existing credentials on cancel/failure:** Starting a reconnect challenge for an already-connected user and cancelling or failing it must leave their existing `auth.json` untouched and reap the `codex app-server` process group and scratch dir.
- **No notice spam or background notice leaks:** Quiet, participation, contact, or subagent turns must never emit the fallback notice; repeated foreground fallback turns during one disconnected episode emit the notice only once until the user connects or disconnects Codex.
- **Single-model route (no `fallbacks`) terminal error copy:** A `user`-scoped Codex model with no fallback must surface `"Codex sign-in required"` with a Connections link rather than `"Run `codex login` first"`.

---

### Task 1: Per-User Codex Auth Scope, `PROVIDER_LOGIN_REQUIRED`, Cooldown Isolation & Usage Exclusion

**Files:**
- Modify: `src/mindroom/llm/errors.py`
- Modify: `src/mindroom/providers/openai/settings.py`
- Modify: `src/mindroom/providers/openai/codex_auth.py`
- Modify: `src/mindroom/providers/openai/build.py`
- Modify: `src/mindroom/providers/openai/responses.py` (if upstream 401 on `user`-scoped Codex needs `PROVIDER_LOGIN_REQUIRED` tagging)
- Modify: `src/mindroom/providers/pipeline/fallback.py`
- Modify: `src/mindroom/providers/registry.py`
- Modify: `src/mindroom/usage/provider_accounts.py`
- Modify: `tach.toml` (only if new imports require updating `depends_on`)
- Test: `tests/test_codex_user_auth.py`

**Interfaces:**
- Produces in `src/mindroom/llm/errors.py`:
  - `PROVIDER_LOGIN_REQUIRED = "provider_login_required"` (exported in `__all__`)
- Produces in `src/mindroom/providers/openai/settings.py`:
  - `CodexAuthScope = Literal["shared", "user"]`
  - `ResponsesSettings.auth_scope: CodexAuthScope = "shared"` (accepted only in `CODEX_FIELDS`, validated in `__post_init__`: reject invalid values and reject `auth_scope == "user"` with non-None `codex_home`).
- Produces in `src/mindroom/providers/openai/codex_auth.py`:
  - `user_codex_scope_key(user_id: str) -> str` (returns `hashlib.sha256(user_id.strip().encode("utf-8")).hexdigest()[:32]`)
  - `user_codex_home(storage_root: Path, user_id: str) -> Path` (returns `storage_root / "primary_runtime_scoped_credentials" / "model_accounts" / "codex" / user_codex_scope_key(user_id)`)
  - `is_user_scoped_codex_model(model_config: ModelConfig) -> bool` (or helper checking `provider_route == "codex"` and `(extra_kwargs or {}).get("auth_scope") == "user"`)
  - `write_codex_auth(codex_home: Path, auth_payload: Mapping[str, Any]) -> None` (validates `auth_mode == "chatgpt"` and non-empty `tokens.access_token`, creates `codex_home` `0700`, writes `auth.json` atomically `0600` under advisory file lock)
  - `delete_codex_auth(codex_home: Path) -> bool` (removes `auth.json` under advisory file lock, returns whether a file was removed)
- Produces in `src/mindroom/providers/pipeline/fallback.py`:
  - `clear_cooldowns_for_scope(scope_suffix: str) -> None` (removes `_COOLDOWN_UNTIL` entries ending with `scope_suffix`)
- Produces in `src/mindroom/providers/registry.py`:
  - `_cooldown_key(config, model_name, *, execution_identity=None)` appends `:user:<user_codex_scope_key(requester_id)>` (or `:user:anonymous`) for `user`-scoped Codex models.

- [ ] **Step 1: Write failing tests in `tests/test_codex_user_auth.py`**
  - Test `ResponsesSettings` accepts `auth_scope="user"` on Codex, rejects `auth_scope="invalid"`, rejects `auth_scope="user"` combined with `codex_home`, and rejects `auth_scope` on non-Codex `openai` models.
  - Test `user_codex_home` resolves inside `primary_runtime_scoped_credentials/model_accounts/codex/<hash>` and `write_codex_auth` / `delete_codex_auth` enforce `0700`/`0600` permissions and validate ChatGPT payload.
  - Test `build_model_provider` with `auth_scope="user"`:
    - Missing `execution_identity` or `requester_id=None` fails closed with `AuthenticationFailed(code=PROVIDER_LOGIN_REQUIRED)` even when host `CODEX_HOME`/`~/.codex` has a valid `auth.json`.
    - User A with missing `auth.json` raises `AuthenticationFailed(code=PROVIDER_LOGIN_REQUIRED)` and falls back; User B with a valid `auth.json` succeeds immediately without hitting User A's cooldown.
    - `clear_cooldowns_for_scope` clears User A's cooldown without touching User B's.
    - Upstream HTTP 401 on a `user`-scoped Codex model produces `AuthenticationFailed(code=PROVIDER_LOGIN_REQUIRED)`.
  - Test `discover_accounts()` in `usage/provider_accounts.py` skips `auth_scope="user"` Codex models instead of probing `~/.codex`.

- [ ] **Step 2: Run tests to verify they fail**
  - Run `uv run pytest tests/test_codex_user_auth.py -x -n 0 --no-cov` on remote runner (or local if under load budget).

- [ ] **Step 3: Implement Task 1 changes across the files listed above**
  - Keep `canonical_user_id` consistent: pass canonicalized `requester_id` (via `resolve_human_requester_alias` where config is available, or `execution_identity.requester_id` — check whether `execution_identity.requester_id` is already canonicalized in `tool_runtime` and align with Connections!).
  - Update `tach.toml` if needed and verify `tach check`.

- [ ] **Step 4: Run tests and verify they pass, then commit**
  - Verify `tests/test_codex_user_auth.py` and existing `tests/test_codex_auth.py` / `tests/test_model_fallback.py` / `tests/test_provider_accounts.py` pass.
  - Commit with `Assisted-by` trailer.

---

### Task 2: Codex Device-Code Login Session Manager (`codex_login.py`)

**Files:**
- Create: `src/mindroom/providers/openai/codex_login.py`
- Modify: `tach.toml`
- Test: `tests/test_codex_login.py`

**Interfaces:**
- Consumes:
  - `user_codex_home`, `user_codex_scope_key`, `write_codex_auth`, `delete_codex_auth`, `codex_login_status` from `mindroom.providers.openai.codex_auth`
  - `clear_cooldowns_for_scope` from `mindroom.providers.pipeline.fallback`
  - `close_at_process_shutdown` from `mindroom.runtime_shutdown`
- Produces in `src/mindroom/providers/openai/codex_login.py`:
  - `CodexLoginChallenge` (frozen dataclass: `login_id: str`, `verification_url: str`, `user_code: str`, `expires_at: float`, `status: Literal["pending", "completed", "failed", "expired", "canceled"]`, `error: str | None = None`)
  - `CodexLoginUnavailableError(RuntimeError)` (CLI missing or concurrency cap reached)
  - `CodexLoginManager`:
    - `cli_available() -> bool`
    - `get_challenge(storage_root: Path, user_id: str) -> CodexLoginChallenge | None`
    - `async start_login(storage_root: Path, user_id: str, *, on_credential_change: Callable[[Path, str], None] | None = None) -> CodexLoginChallenge`
    - `async cancel_login(storage_root: Path, user_id: str) -> None`
    - `async disconnect(storage_root: Path, user_id: str, *, on_credential_change: Callable[[Path, str], None] | None = None) -> bool`
    - `async close_all() -> None`
  - `CODEX_LOGINS = CodexLoginManager()` registered with `close_at_process_shutdown(CODEX_LOGINS.close_all)`.

- [ ] **Step 1: Write failing tests in `tests/test_codex_login.py`**
  - Use a small fake executable script simulating `codex app-server --listen stdio:// -c cli_auth_credentials_store="file"` JSON-RPC protocol:
    - Happy path: `start_login` returns `{login_id, verification_url, user_code}`; fake server writes valid `auth.json` to scratch `CODEX_HOME` and emits `account/login/completed(success=True)` → permanent `auth.json` written atomically (`0600`), scratch dir removed, process exited, cooldown cleared, `on_credential_change` invoked.
    - Deduplication: calling `start_login` twice while pending returns the same `login_id` without spawning a second process.
    - Reconnect preservation: user already has valid `auth.json`; `start_login` + `cancel_login` (or failed completion) leaves original `auth.json` intact and cleans up scratch dir + process group.
    - Disconnect: cancels any active login, deletes `auth.json`, invokes `on_credential_change`.
    - Timeout/expiry and `close_all()`: reaps child process group and scratch dir cleanly.
    - Missing CLI and max concurrent logins cap raise `CodexLoginUnavailableError`.

- [ ] **Step 2: Run tests to verify failure**
- [ ] **Step 3: Implement `src/mindroom/providers/openai/codex_login.py` and update `tach.toml`**
- [ ] **Step 4: Run tests to verify pass, then commit**

---

### Task 3: Foreground Fallback Notice Suppression, Pipeline Signal & Terminal Error Copy

**Files:**
- Modify: `src/mindroom/llm/provider.py` (`ModelSelected` optional fallback-login fields + `StreamTracker`)
- Modify: `src/mindroom/providers/pipeline/fallback.py` (populate `ModelSelected` on `PROVIDER_LOGIN_REQUIRED` failover)
- Create: `src/mindroom/providers/login_notices.py` (tiny ~50-line episode-suppression store + notice formatter shared by `response_runner.py` and Connections API without circular imports!)
- Modify: `src/mindroom/ai.py` (capture fallback login notice info onto `CompletedAttempt`)
- Modify: `src/mindroom/response_runner.py` (emit single `m.notice` on visible foreground human turns when not suppressed)
- Modify: `src/mindroom/error_handling.py` (clean `"Codex sign-in required"` copy with Connections link for terminal `PROVIDER_LOGIN_REQUIRED`)
- Modify: `tach.toml`
- Test: `tests/test_codex_fallback_notice.py`

**Interfaces:**
- Produces in `src/mindroom/providers/login_notices.py`:
  - `FallbackLoginNotice(provider: str, primary_model: str, fallback_model: str)` (frozen dataclass)
  - `claim_disconnected_notice(storage_root: Path, user_id: str, provider: str) -> bool` (returns `True` once per disconnected episode, `False` on subsequent turns until reset)
  - `reset_disconnected_notice(storage_root: Path, user_id: str, provider: str) -> None`
  - `connections_model_accounts_url(runtime_paths: RuntimePaths) -> str | None`
  - `format_fallback_login_notice(notice: FallbackLoginNotice, *, fallback_label: str, connections_url: str | None) -> str`

- [ ] **Step 1: Write failing tests in `tests/test_codex_fallback_notice.py`**
  - `fallback_stream` emits `ModelSelected` with `fallback_reason=PROVIDER_LOGIN_REQUIRED`, `fallback_provider="codex"`, `fallback_from_model=...` when primary fails with `PROVIDER_LOGIN_REQUIRED`, and does NOT set it on rate-limit/500 failovers.
  - `claim_disconnected_notice` returns `True` once, then `False` until `reset_disconnected_notice` is called; isolated per user.
  - `describe_reply_error` formats terminal `AuthenticationFailed(code=PROVIDER_LOGIN_REQUIRED)` with `"Codex sign-in required"` and Connections URL when `MINDROOM_PUBLIC_URL` is set (and generic Connections text when unset).
  - Foreground visible turn emits one `m.notice` on fallback and suppresses repeat notices on second turn; quiet, participation, contact, and subagent turns emit zero notices.

- [ ] **Step 2: Run tests to verify failure**
- [ ] **Step 3: Implement Task 3 changes and update `tach.toml`**
- [ ] **Step 4: Run tests to verify pass, then commit**

---

### Task 4: Connections Model Accounts API (`api/connections_model_accounts.py`)

**Files:**
- Create: `src/mindroom/api/connections_model_accounts.py`
- Modify: `src/mindroom/api/main.py` (register router)
- Modify: `tach.toml`
- Test: `tests/api/test_connections_model_accounts.py`

**Interfaces:**
- Consumes:
  - `require_connections_user`, `require_connections_same_origin`, `CONNECTIONS_HEADERS`
  - `resolve_human_requester_alias`
  - `codex_login_status`, `user_codex_home`, `is_user_scoped_codex_model`
  - `CODEX_LOGINS`, `CodexLoginUnavailableError`
  - `reset_disconnected_notice`
- Produces HTTP API under `/api/connections/model-accounts`:
  - `GET /api/connections/model-accounts` → `{"accounts": [...]}`
  - `POST /api/connections/model-accounts/codex/connect` → challenge JSON
  - `POST /api/connections/model-accounts/codex/cancel` → `204`
  - `POST /api/connections/model-accounts/codex/disconnect` → `204`

- [ ] **Step 1: Write failing API tests in `tests/api/test_connections_model_accounts.py`**
  - Unauthenticated requests return 401.
  - Config without `auth_scope: user` Codex models returns `{"accounts": []}` on GET and 404 on POST connect.
  - Config with `auth_scope: user` Codex models returns account status (`connected`, `plan_type`, `models`, `cli_available`, `challenge`).
  - POST connect enforces same-origin (`Origin`/`Referer` check), starts challenge, returns code/URL; User B cannot see User A's challenge or disconnect User A.
  - POST cancel returns 204 and clears pending challenge.
  - POST disconnect returns 204, removes User A's `auth.json`, and resets User A's disconnected notice suppression.
  - Responses include `CONNECTIONS_HEADERS` (`Cache-Control: no-store`).

- [ ] **Step 2: Run tests to verify failure**
- [ ] **Step 3: Implement `src/mindroom/api/connections_model_accounts.py`, wire into `api/main.py`, update `tach.toml`**
- [ ] **Step 4: Run tests to verify pass, then commit**

---

### Task 5: Connections Portal UI (`ModelAccounts.tsx`) & Docs

**Files:**
- Create: `frontend/src/connections/ModelAccounts.tsx`
- Create: `frontend/src/connections/ModelAccounts.test.tsx`
- Modify: `frontend/src/connections/Connections.tsx` (mount `<ModelAccounts />`)
- Modify: `frontend/src/connections/types.ts` (add `ModelAccount`, `ModelAccountChallenge`, `ModelAccountsResponse`)
- Modify: `docs/connections-portal.md` (document Model accounts / user-scoped Codex)
- Modify: `cluster/k8s/runtime/config-multi-user.example.yaml` (add concise commented Codex `auth_scope: user` example)

**Interfaces:**
- Consumes `/api/connections/model-accounts` endpoints via `requestConnection` from `frontend/src/connections/request.ts`.
- Renders `<section id="model-accounts">` only when `accounts.length > 0`.

- [ ] **Step 1: Write failing Vitest tests in `frontend/src/connections/ModelAccounts.test.tsx`**
  - Renders nothing when `accounts` is empty.
  - Renders disconnected Codex row with model list, clicks Connect, displays copyable `user_code`, external `verification_url` link, and polls until `connected: true`.
  - Cancel button calls `/api/connections/model-accounts/codex/cancel` and returns to disconnected state.
  - Connected row shows plan badge, Reconnect, and Disconnect behind confirmation dialog.
  - Shows clear unavailable note when `cli_available` is `false`.

- [ ] **Step 2: Run Vitest to verify failure**
- [ ] **Step 3: Implement `ModelAccounts.tsx`, wire into `Connections.tsx` & `types.ts`, update docs**
- [ ] **Step 4: Run Vitest + frontend build (`npm run test:unit` + `npm run build`) to verify pass, then commit**
