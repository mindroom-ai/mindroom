# HTTP-over-Matrix Design Specification (Phase 0 + Phase 1)

**Date:** 2026-12-07
**Status:** Frozen for Implementation (Post-Audit Reconciled)
**Target Path in `mindroom`:** `docs/baspowers/specs/2026-12-07-http-over-matrix-design.md`
**Baseline Commits Verified:**
- Backend (`mindroom`): `8614b3dd6a06789b33e79f10b772616d42f020c5`
- Frontend (`mindroom-chat`): `4572a62c36a8c314e48358979b286645cf574ddf`

---

## 1. Goal & Architecture Summary

Allow MindRoom Chat (web, Capacitor iOS/Android, and Electron desktop) to invoke MindRoom's built-in client-session HTTP API over Matrix Olm to-device events + Matrix `v2` encrypted MXC media sidecars whenever a direct HTTP(S) route is unavailable (no `MINDROOM_PUBLIC_URL` / NAT, mixed-content `https:` page -> `http:` local backend, mobile Capacitor loopback, or a stock Matrix homeserver lacking Tuwunel's `io.mindroom.openid_audience` token binding).

The design is intentionally minimal, fail-closed, and structured into two phases shipped as ordered commits on one PR per repository:

- **Phase 0 (Structural Seam):**
  - **Backend (`mindroom`):** Extract an isolated `client_api_app` FastAPI application sharing `_MindroomAppState` with `main.app`, installing ONLY the **9 built-in client-session HTTP routers** (HTTP `APIRoute`s only — zero WebSocket routes, zero `Mount`s) plus the explicit authenticated `GET /api/plugins` list route (**26 exact HTTP operations**). Install those same 9 routers on `main.app` via `include_router` (NOT `app.mount("/")`) so `main.app` preserves OpenAPI, `app.routes`, WebSockets, `FramedWebsocketDenials`, `_RuntimeDashboardCorsMiddleware`, lifespan, and `frontend_router` ordering identically. Introduce a non-forgeable internal ASGI scope identity (`scope["mindroom.authenticated_user"]` holding an `AuthenticatedMatrixUser` dataclass) accepted by `authenticated_client_user_id(request)` while keeping `presented_session(request)` strictly bearer-only. Enforce the exact 26-operation surface via a CI route-invariant test.
  - **Frontend (`mindroom-chat`):** Introduce a lean `MindroomTransport` coordinator wrapping the existing `ClientSessions` (direct HTTP) and an optional `MatrixHttpCarrier`, preserving `ClientSessions` and `@mindroom/client-sdk/server`'s `MindroomServer.origin` (always a real HTTP(S) origin) while exposing additive transport capabilities (`CLIENT_PLUGIN_API_VERSION: 75 -> 76`). Fix `ClientSessions.fetch` to distinguish caller `AbortError` from network failure and flush `beforeRevoke` call-leave hooks before stopping crypto during logout (`sessionLifecycle.ts`).
- **Phase 1 (Olm HTTP-over-Matrix + Encrypted MXC Sidecar):**
  - **Discovery:** Publish an optional, untrusted `matrix_http: { "v": 1, "device_id": "..." }` hint in `io.mindroom.server` room state when `api_enabled=True` and E2EE/Olm is active. Authenticate peers exclusively via same-homeserver `isMindroomAgentUserIdForViewer` + `deviceSignedByOwner === true` and authoritative Olm `io.mindroom.http.hello.{request,response}` (also working when room state writes are refused with `StateFailure.REFUSED`).
  - **RPC & MXC Sidecar:** Tunnel HTTP requests/responses over pinned Olm `io.mindroom.http.{request,response}` using deployment-wide `ToDeviceAdmission` + 32 MiB byte budget on backend (published only after Uvicorn startup and drained before runtime teardown) and single-transmit pinned Olm sends (`sendEncryptedToDeviceChunk`, no 2s/3s blind retry) on frontend. Budget inline vs encrypted MXC by **actual post-encoding JSON size (`<= 40,960` B -> `< 60,000` B encrypted Olm event)**, offloading larger payloads up to `8 MiB` via Matrix `v2` (`AES-256-CTR + SHA-256`) encrypted MXC with streaming byte caps.
  - **Safe Carrier Selection (No Generic Replay Cache, No `/api/client/ping`, No Olm Bearer Minting):** Select the carrier *before* dispatching any mutation; never automatically retransmit an ambiguously dispatched mutation (including `PUT`/`DELETE`); enforce boot `epoch` and mandatory bounded `expires_at_ms` rechecked immediately before ASGI dispatch; surface explicit `outcomeUnknown` errors on ambiguous timeouts.

---

## 2. Explicit Security Exclusions & Phase 2 / YAGNI Boundaries

This section records the Phase 0 and Phase 1 decisions.
The secret-card exclusion below was later superseded by [inline Olm answers pinned to the asking device](../../architecture/security-posture.md), without changing the hello exchange or admitting GitHub token writes.

The following are **explicitly excluded** from Phase 0 and Phase 1:

1. **Secret Requests (`secret_requests_router`) and GitHub Requests (`github_requests_router`) STAY DIRECT-HTTPS-ONLY:**
   - **Original security blocker:** MindRoom runs durable sync (`src/mindroom/bot.py:1865-1882`) on pinned `mindroom-nio 1.4.7`, which freezes every decrypted `AuthenticatedToDeviceEvent` as `record.clear` JSON into SQLite **before** any to-device callback executes (`nio/durable/codec.py:68-102`, `model.py:68-85`, `store.py:453-474`; `src/mindroom/matrix/durable_ingestion.py:138-171`). Sending secret answers or GitHub PATs (or MXC decryption keys) over Olm to-device events writes them to disk in SQLite, violating the memory-only security contract (`src/mindroom/api/secret_requests.py:9-10`, `docs/architecture/security-posture.md:348-349`).
     (As documented in [security posture](../../architecture/security-posture.md), the implemented carrier uses `MindRoomAsyncClient._iter_to_device` to exclude clear inbound `io.mindroom.http.*` request envelopes from durable SQLite capture, but `secret_requests` and `github_requests` remain direct-HTTP-only pending explicit user/deployment peer approval and non-persisting secret handling.)
   - Do **NOT** mount `secret_requests_router` or `github_requests_router` on `client_api_app`. Do **NOT** relax `secret_request_cards.chat_refusal`. Do **NOT** change `SecretRequestCard.tsx` (which requires a chosen direct HTTPS origin).
   - **Prerequisite before any future Matrix secret delivery:** non-persisting (memory-only, never stored in `record.clear` SQLite) Olm event handling in `mindroom-nio` / `durable_ingestion.py` plus explicit user/deployment peer approval (not same-homeserver prefix alone).
2. **Dynamic Plugin Routes (`_PluginRoutesApp`, `/api/plugins/{plugin}/*`) Stay Direct-Only:**
   - `_PluginRoutesApp` forwards dynamically to reloaded plugin apps without adding authentication (`src/mindroom/api/plugin_routes.py:51-75`), and plugins legitimately register public, administrator, or sensitive routes (`docs/plugins.md:1155-1165,2287`).
   - Only the explicit authenticated `GET /api/plugins` list route is installed on `client_api_app`. Dynamic `/api/plugins/{plugin}/*` routes remain on `main.app` only until an explicit per-route opt-in contract (surviving reloads) is designed in Phase 2.
3. **No Olm-Minted Direct Bearer Tokens & No `GET /api/client/ping`:**
   - No bearer token minting over Olm `hello` (avoids unverified origin binding, avoids session-cap exhaustion on `hello` retries, avoids variable-TTL changes in `ClientSessionStore`, and would not help VNC's separate bound-OpenID exchange in `computers.py`).
   - No `/api/client/ping` reachability probe (pre-feature backends do not include `/api/client/ping` in `_CLIENT_ORIGIN_PATHS`, causing CORS failures instead of readable 404s on working legacy direct servers).
4. **No Generic `IdempotencyMiddleware` / LRU Replay Cache:**
   - Generic response caching risks returning stale responses before current room/agent/owner authorization runs, drops 5xx/oversize/evicted outcomes while writes may already have committed, and collides with `FormData` multipart boundary regeneration. Carrier selection happens *before* mutation dispatch; lost responses surface as explicit `outcomeUnknown` errors.
5. **No WebSockets Over Olm:**
   - VNC/RFB (`computers.py`), PTY terminals (`agent_terminals.py` WS), workspace file-watch (`workspace_files.py` WS), voice call audio (`voice_calls.py` WS), and plugin WebSockets stay direct-WS only.
6. **No `computers.py`, `client_sessions.py`, `desktop_ownership.py` (`/v1/desktop/owned-agents`), OAuth/Connections HTML/cookie routes, `local-mindroom` provisioning changes, `instance`-scope probing, `storage_root` hashing, or edits to existing Olm receivers** (`model_catalog_receiver`, `command_catalog_receiver`, `usage/limits_receiver`, `desktop/pairing_receiver`, `email_invites/receiver`).
7. **No Streaming Request or SSE Response Bodies Over Olm:**
   - Frontend rejects `ReadableStream` request bodies synchronously with `TypeError`. Responses are buffered up to `max_mxc_bytes` (`<= 8 MiB`); larger responses fail with `body_too_large`.

---

## 3. Structural Seam (`client_api_app`) & Verified Router Classification (`mindroom`)

### 3.1 Dual Router Installation Architecture (NOT `app.mount("/")`)

`src/mindroom/api/client_api.py` owns the canonical built-in client HTTP router seam:
- `CLIENT_API_ROUTERS` = the exact 9 built-in client-session routers (`call_transcripts_router`, `voice_calls_router`, `dictation_router`, `composer_router`, `workspace_files_router`, `agent_profiles_router`, `room_triggers_router`, `client_triggers_router`, `agent_terminals_router`).
- `install_client_api_routes(target_app: FastAPI, *, include_websockets: bool) -> None`:
  - Called on `main.app` with `include_websockets=True` (using standard `target_app.include_router(router)` so all routes appear directly in `main.app.routes` and OpenAPI, preserving WebSockets, `FramedWebsocketDenials`, `_RuntimeDashboardCorsMiddleware`, `RequestBodyLimitMiddleware`, `mount_plugin_routes`, and `frontend_router` ordering identically).
  - Called on `client_api_app` with `include_websockets=False` — copies ONLY HTTP `APIRoute` entries from each router (preserving custom `route_class` such as `_CallRoute` and `_DictationRoute`, omitting every `APIWebSocketRoute`), and installs ONLY `register_plugin_list_route(client_app)` (`GET /api/plugins`, NO `_PluginRoutesApp` `Mount`).
- `create_client_api_app(main_app: FastAPI) -> FastAPI`:
  - Instantiates `FastAPI(title="MindRoom Client API", docs_url=None, redoc_url=None, openapi_url=None, exception_handlers={RequestValidationError: validation_error_response})`.
  - Links shared state via `share_app_state(main_app, client_app)` in `src/mindroom/api/app_state.py`, setting `client_app.state.mindroom_app_state = ensure_app_state(main_app)`. `_MindroomAppState` gains `boot_epoch: str = field(default_factory=lambda: f"ep_{secrets.token_hex(16)}")`.
  - Attaches `_ClientNoStoreHeaderMiddleware` (forces `cache-control: no-store` on every `client_api_app` response, mirroring `main.py`'s `_NO_STORE`) and `RequestBodyLimitMiddleware(knowledge_uploads=False)` (ensuring body-size limiting precedes route buffering).
  - Lifespan, gateway startup/cleanup, direct WebSockets, CORS, and `frontend_router` run ONLY on `main.app`.

### 3.2 Non-Forgeable Internal ASGI Authenticated Identity (`src/mindroom/api/client_sessions.py`)

```python
AUTHENTICATED_USER_SCOPE_KEY = "mindroom.authenticated_user"

@dataclass(frozen=True, slots=True)
class AuthenticatedMatrixUser:
    """Non-forgeable internal ASGI-scope identity injected exclusively by Matrix Olm ingress."""

    user_id: str
    device_id: str
    curve25519_key: str
    transport: Literal["matrix_olm"] = "matrix_olm"
```

- `authenticated_client_user_id(request: Request) -> str`:
  1. Reads `internal = request.scope.get(AUTHENTICATED_USER_SCOPE_KEY)`.
  2. If `isinstance(internal, AuthenticatedMatrixUser)` (strict class check — Uvicorn/HTTP ingress can never construct/inject a Python dataclass into `scope`, and raw strings/dicts are rejected): returns `internal.user_id`.
  3. Otherwise returns `presented_session(request).user_id` (existing direct-HTTP `Authorization: Bearer <token>` path).
- **Updated auth call sites (ONLY 2):**
  1. `src/mindroom/plugin_http.py:require_client_user(request)` -> `ClientUser(authenticated_client_user_id(request))` (covers all 9 built-in routers).
  2. `src/mindroom/api/plugin_routes.py:_list_plugins(request)` -> `authenticated_client_user_id(request)`.
- `presented_session(request)` stays strictly bearer-token-only (`DELETE /api/client-sessions` and WebSocket `client_stream` never accept scope-only auth).
- **Ingress header & scope sanitization (`http_asgi.py`):** ASGI `scope` has `type="http"`, `scheme="https"`, `client=("matrix-olm", 0)` (never loopback), `server=("matrix-http.internal", 0)`, ONLY `REQUEST_HEADER_ALLOWLIST` headers + computed `content-length`, and `AUTHENTICATED_USER_SCOPE_KEY: authenticated_user`.

### 3.3 Exact Verified Router Table (`src/mindroom/api/main.py`)

#### Included in `client_api_app` (Exact 26 HTTP `APIRoute`s — 0 `Mount`s, 0 `APIWebSocketRoute`s)

| Router / Route | Source File | Exact HTTP Operations in `client_api_app` | Auth Dependency |
|---|---|---|---|
| `call_transcripts_router` | `src/mindroom/call_transcripts/routes.py` | `POST /api/call-transcripts/v1/rooms/{room_id}/call`, `POST /api/call-transcripts/v1/calls/{call_id}/leave`, `POST /api/call-transcripts/v1/calls/{call_id}/pause`, `POST /api/call-transcripts/v1/calls/{call_id}/speech`, `GET /api/call-transcripts/v1/rooms/{room_id}/call` | `require_client_user` + room membership |
| `voice_calls_router` (HTTP only) | `src/mindroom/voice_calls.py` | `GET /api/calls/v1/rooms/{room_id}/agents` *(WS excluded)* | `Depends(require_room_member)` |
| `dictation_router` | `src/mindroom/api/dictation.py` | `GET /api/dictation/v1/status`, `POST /api/dictation/v1/transcribe` | `require_client_user` + `authorize_composer_user` |
| `composer_router` | `src/mindroom/api/composer.py` | `GET /api/composer/v1/status`, `POST /api/composer/v1/rewrite` | `Depends(require_client_user)` + `authorize_composer_user` |
| `workspace_files_router` (HTTP only) | `src/mindroom/api/workspace_files.py` | `GET /api/rooms/{room_id}/workspaces`, `GET /api/rooms/{room_id}/agents/{agent_user_id}/workspace/folder`, `GET /api/rooms/{room_id}/agents/{agent_user_id}/workspace/file`, `PUT /api/rooms/{room_id}/agents/{agent_user_id}/workspace/file`, `POST /api/rooms/{room_id}/agents/{agent_user_id}/workspace/folder`, `POST /api/rooms/{room_id}/agents/{agent_user_id}/workspace/move`, `DELETE /api/rooms/{room_id}/agents/{agent_user_id}/workspace/entry` *(WS excluded)* | `Depends(require_room_reader)` |
| `agent_profiles_router` | `src/mindroom/api/agent_profiles.py` | `GET /api/rooms/{room_id}/agents/{agent_user_id}/profile` | `Depends(require_room_reader)` |
| `room_triggers_router` | `src/mindroom/api/room_triggers.py` (`router`) | `GET /api/rooms/{room_id}/triggers`, `PATCH /api/rooms/{room_id}/triggers/{trigger_id}`, `DELETE /api/rooms/{room_id}/triggers/{trigger_id}` | `Depends(require_room_member)` + `_require_owner` |
| `client_triggers_router` | `src/mindroom/api/room_triggers.py` (`client_router`) | `GET /api/client/triggers` | `Depends(require_client_user)` + `client_rooms` |
| `agent_terminals_router` (HTTP only) | `src/mindroom/api/agent_terminals.py` | `GET /api/rooms/{room_id}/terminals`, `POST /api/rooms/{room_id}/agents/{agent_user_id}/terminals`, `DELETE /api/rooms/{room_id}/agents/{agent_user_id}/terminals/{terminal_id}` *(WS excluded)* | `Depends(require_room_reader)` + typing check on mutations |
| `register_plugin_list_route` | `src/mindroom/api/plugin_routes.py` | `GET /api/plugins` *(`_PluginRoutesApp` `Mount` excluded!)* | `authenticated_client_user_id` |

#### Explicitly Excluded from `client_api_app` (Stay on `main.app` ONLY — Enforced by CI Route-Invariant Test)

- `secret_requests_router` (`/api/rooms/{room_id}/secret-requests/{request_id}`) — durable sync SQLite persistence blocker (Section 2.1).
- `github_requests_router` (`/api/github/*`) — PAT write & sensitive proxy payloads (Section 2.1).
- `_PluginRoutesApp` (`Mount /api/plugins/{plugin}/*`) — dynamic unauthenticated/admin plugin routes (Section 2.2).
- `client_sessions_router` (`/api/client-sessions`) — direct OpenID->bearer bootstrap & revocation only.
- `computers_router` (`/api/computers/*`) — bound OpenID + VNC/RFB WebSockets only.
- `desktop_ownership_router` (`OWNED_AGENTS_PATH = "/v1/desktop/owned-agents"`) — unbound OpenID for `mindroom-desktop` daemon.
- All `verify_user` dashboard routers (`credentials`, `egress_broker`, `provider_setup`, `homeassistant`, `matrix`, `thread_exports`, `config_schema`, `schedules`, `knowledge`, `skills`, `tools`, `workers`).
- All auth/Connections/OAuth routers (`auth`, `connections*`, `egress_credentials`, `oauth`).
- All operator/service/gateway/webhook/public routers (`matrix_room_policies`, `config_reload`, `usage`, `budgets`, `openai_compat`, `response_activity`, `mcp_gateway`, `script_gateway`, `workflow_gateway`, `agent_cli`, `report_publishing_public`, `external_triggers`, `event_sources`, `integration_routers()`).
- `/api/health`, `/api/ready`, `/api/config/*`, `/docs`, `/redoc`, `/openapi.json`, and `frontend_router`.

---

## 4. Trust, Caller Eligibility & Lifecycle Boundaries

### 4.1 Backend Caller Eligibility (Enforced on All Ingress Events)

Before any MXC download or ASGI execution, the receiver enforces the exact local-domain Matrix subject policy from `src/mindroom/matrix_openid.py:163-169` via shared helper `is_eligible_local_matrix_user(user_id: str, paths: RuntimePaths) -> bool`:
- `storable_matrix_id(user_id) == user_id`
- `is_concrete_matrix_user_id(user_id)` is `True`
- `user_id.partition(":")[2] == runtime_matrix_domain(paths)`

Ineligible senders (foreign-domain or non-concrete MXIDs) are **silently dropped** for `hello`, `http.request`, and `http.cancel` (no error reply oracle).
Sender device identity is pinned via `pinned_authenticated_sender(client, event)` and rechecked via `authenticated_sender_matches(client, event, pinned)` before and after async work.

**Discovery vs. Authorization separation:**
- `hello.request` (`scope: "room" | "agent"`, required `room_id`) is **discovery only** and confirms both sender and bot are joined to `room_id`.
- Every `http.request` independently passes `is_eligible_local_matrix_user` + `authenticated_sender_matches`, then passes `client_api_app`'s own route-level room membership, agent access, owner, budget, and rate-limiter checks.

### 4.2 Frontend Peer Trust (Fail Closed)

- Candidate peers for Matrix HTTP are restricted strictly to **same-homeserver MindRoom agents** (`isMindroomAgentUserIdForViewer(userId, viewer)`) joined to the room (`joinedModelCandidates(mx, room)` for room scope; `[agentUserId]` if joined and `isMindroomAgentUserIdForViewer(agentUserId, viewer)` for agent scope).
- **Never** trust arbitrary federated accounts or room-creator `io.mindroom.accounts` rosters for Matrix HTTP.
- Every target device MUST pass `signedModelDevices(mx, candidates)` (`deviceSignedByOwner(crypto, userId, deviceId) === true` and non-empty Curve25519 `identityKey`). Never fall back to unsigned or self-signed devices — if no signed device exists, fail closed (leaving direct HTTP / setup UI).
- Before dispatching an RPC to a cached peer (and after any device-list or membership change), revalidate that `runtime.userId` is still joined in the room (`joinedModelCandidates`) and the pinned Curve25519 key is still current (`isCurrentModelRuntime(mx, runtime)`).
- Key peer trust strictly by authenticated `(runtime.id, scope, roomId)` — **never** deduplicate or merge trust by a server-claimed ID or `storage_root` hash.
- Separately, each Chat device shares a send queue across rooms and bots on the same server process, keyed by `hello.epoch` rather than `runtime.id`.

### 4.3 Deployment-Wide Concurrency, Byte Budget & Graceful Drain (`src/mindroom/orchestrator.py`)

- One `MatrixHttpTarget` is created per orchestrator process and shared across all `AgentBot` instances so `ToDeviceAdmission` (`hello` and `http.request`), the 32 MiB in-flight byte budget, the 32-task refusal notice cap, and active-task tracking are strictly **deployment-wide** (not multiplied by bot count).
- **Startup publish order:** `orchestrator.matrix_http_target = target` is assigned ONLY inside `on_started(bound_host, bound_port)` in `_run_api_server` (after Uvicorn starts serving and `_lifespan` has completed startup!).
- **Shutdown drain order:** In `_run_api_server`'s `finally:` block, **before** `await script_runtime.unbind_api()`, `unbind_room_members(api_main.app)`, and `api_main.unbind_embedded_runtime(api_main.app)`:
  1. Clear `orchestrator.matrix_http_target = None` and set `target.closing = True` (new events receive `unavailable` or drop cleanly).
  2. Call `await target.drain(timeout_seconds=5.0)` to await in-flight Matrix HTTP handlers (cancelling stragglers after 5 s) before tearing down shared runtime state.

---

<!-- BEGIN FROZEN WIRE CONTRACT v1 -->
## Frozen Wire Contract (v1)

All Matrix HTTP-over-Olm traffic uses encrypted Matrix to-device events (`m.room.encrypted`, algorithm `m.olm.v1.curve25519-aes-sha2`). Unencrypted to-device events MUST be ignored on both ends.

### 1. Room State Hint Schema: `io.mindroom.server`

- **State event type:** `io.mindroom.server` (`MINDROOM_SERVER_EVENT_TYPE` / `MINDROOM_SERVER_EVENT`)
- **State key:** Publishing entity's own Matrix user ID (e.g. `@mindroom_code:example.org`)

```json
{
  "api_origin": "https://mindroom.example.org",
  "computer": true,
  "role": "Coding assistant",
  "matrix_http": {
    "v": 1,
    "device_id": "ABCDEFGHIJ"
  }
}
```

| Field | Type | Required | Rule |
|---|---|---|---|
| `api_origin` | `string` | Optional | Normalized `openid_audience(runtime_paths)`. Included iff `api_enabled=True` AND `origin is not None`. |
| `computer` | `boolean` | Optional | Included iff `api_origin` is included (`worker_computer_provider(...) is not None`). |
| `role` | `string` | Optional | Trimmed agent/team role if non-empty. |
| `matrix_http` | `object` | Optional | **Optional hint only.** Included iff `api_enabled=True` AND E2EE/Olm is active on that bot's Matrix client AND `client.device_id` is non-empty. Omitted when `--no-api` or when E2EE is unavailable (never equate `api_enabled` with working crypto). Negotiated limits are **not** duplicated here — authenticated `hello.response` is authoritative. |
| `matrix_http.v` | `integer` | Required in `matrix_http` | Exact integer `1`. |
| `matrix_http.device_id` | `string` | Optional in `matrix_http` | Non-empty string (`1..255` chars) naming the bot's active Matrix device ID. Untrusted hint used only to probe that device first *after* `deviceSignedByOwner(crypto, userId, deviceId) === true` verification. |

The untrusted `recall: { "v": 1 }` hint is present only when `recall.enabled` is true and `api_origin` is included, and admission remains with the direct `/api/recall/v1/status` and `/api/recall/v1/embed` endpoints.

Backward compatibility:
- Old `mindroom-chat` builds ignore unknown key `matrix_http`; direct `api_origin` and `role` work identically.
- New `mindroom-chat` builds accept an `io.mindroom.server` event when either a valid `api_origin` or a valid `matrix_http` (`v === 1`) is present, and still fall back to Olm `hello` probing when room state writes were refused (`StateFailure.REFUSED`).

### 2. Event Type Constants

| Constant | Event Type String | Direction |
|---|---|---|
| `HTTP_HELLO_REQUEST_TYPE` | `io.mindroom.http.hello.request` | Client -> Server |
| `HTTP_HELLO_RESPONSE_TYPE` | `io.mindroom.http.hello.response` | Server -> Client |
| `HTTP_REQUEST_TYPE` | `io.mindroom.http.request` | Client -> Server |
| `HTTP_RESPONSE_TYPE` | `io.mindroom.http.response` | Server -> Client |
| `HTTP_CANCEL_TYPE` | `io.mindroom.http.cancel` | Client -> Server |

### 3. Protocol Constants, Byte Ceilings & Timing Budgets

| Constant | Exact Value | Notes |
|---|---|---|
| `HTTP_PROTOCOL_VERSION` | `1` | Exact JSON integer `1` (booleans rejected). |
| `MAX_INLINE_BODY_BYTES` | `24576` (24 KiB) | Fast-path raw decoded body cap (`32768` B padded base64). |
| `MAX_ENVELOPE_JSON_BYTES` | `40960` (40 KiB) | **Mandatory post-encoding UTF-8 JSON ceiling** for `content` (compact JSON). Empirically verified with `mindroom-nio` PreKey (`type=0`) Olm encryption: `40960` B `content` -> `41268` B Olm plaintext -> `55433` B outer `m.room.encrypted` JSON (`10103` B headroom below Matrix's `65536` B event cap). If a candidate inline envelope exceeds `40960` B, the sender MUST switch to `body_mxc` (if `mxc` enabled and body non-empty) or fail with `body_too_large` / `invalid_request`. |
| `MAX_MXC_BODY_BYTES` | `8388608` (8 MiB) | Maximum raw decoded body via encrypted MXC sidecar; dynamically capped to `min(8388608, homeserver_max_upload_size)` when advertised. |
| `MAX_PATH_BYTES` | `2048` | UTF-8 byte length of `path`. |
| `MAX_QUERY_BYTES` | `4096` | UTF-8 byte length of `query`. |
| `MAX_HEADER_COUNT` | `32` | Maximum entries in `headers`. |
| `MAX_HEADER_VALUE_BYTES` | `4096` | UTF-8 byte length per header value. |
| `MAX_HEADERS_TOTAL_BYTES` | `8192` | Sum of UTF-8 byte lengths of all header names + values. |
| `DEFAULT_TIMEOUT_MS` | `30000` (30 s) | Default `http.request` `timeout_ms`. |
| `MIN_TIMEOUT_MS` | `1000` (1 s) | Lower clamp for `timeout_ms`. |
| `MAX_TIMEOUT_MS` | `75000` (75 s) | Upper clamp for `timeout_ms` (accommodates `composer.py`'s `60.0 s` LLM rewrite timeout + overhead). |
| `HELLO_TIMEOUT_MS` | `6000` (6 s) | Client wait timeout for `io.mindroom.http.hello.response`. |
| `EXPIRY_GRACE_MS` | `5000` (5 s) | Server RTT grace past `expires_at_ms` before returning `request_expired`. |
| `MAX_EXPIRES_AHEAD_MS` | `85000` (85 s) | Upper sanity bound (`MAX_TIMEOUT_MS + 10000`) rejecting impossibly far-future `expires_at_ms` with `invalid_request`. |
| `MXC_IO_MAX_TIMEOUT_MS` | `30000` (30 s) | Per-operation MXC upload/download cap, further bounded by remaining overall request deadline. |
| Backend `hello` admission (deployment-wide) | `window_seconds=10.0`, `max_in_flight=16`, `max_user_in_flight=4`, `max_user_requests=16`, `max_rate_users=1024` | Two independent budgets with these limits: one for steward and agent-scoped hellos, the other shared by all fallback bots. |
| Backend `http.request` admission (deployment-wide) | `window_seconds=80.0`, `max_in_flight=32`, `max_user_in_flight=12`, `max_user_requests=120`, `max_rate_users=1024` | Shared across all bots; `80.0 s` outer window leaves `5.0 s` headroom past `MAX_TIMEOUT_MS = 75000` to send a `timeout` reply cleanly. |
| Backend concurrent body byte budget (deployment-wide) | `33554432` (32 MiB) | Sum of in-flight request + response body buffers across all bots; overflow returns `overloaded`. |
| Backend refusal notice cap (deployment-wide) | Max `32` concurrent notice tasks globally, with no per-device pacing | Applied only to `rate_limited` / `overloaded`; excess notices, `duplicate_in_flight`, and ineligible senders are silently dropped. |
| Frontend per-process concurrency cap | `4` in-flight `http.request` calls per Chat device per `hello.epoch` | FIFO `AbortSignal`-aware semaphore shared across rooms and bots for the same server process. |

### 4. `io.mindroom.http.hello.request` & `io.mindroom.http.hello.response`

#### Request JSON (`extra="forbid"`)
```json
{
  "v": 1,
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "scope": "room",
  "room_id": "!abc123:example.org"
}
```

| Field | Type | Constraints |
|---|---|---|
| `v` | `int` | Exact integer `1`. |
| `request_id` | `str` | Matches `^[A-Za-z0-9._-]{1,128}$`. |
| `scope` | `"room" \| "agent"` | Required. For `"room"`, the HTTP steward and one eligible fallback can reply independently; Chat uses the first matching reply. For `"agent"`, the addressed bot answers. (`"instance"` scope does not exist.) |
| `room_id` | `str` | Required. Starts with `!`, length `1..1024`. Both `event.sender` and `client.user_id` MUST be joined (`read_joined_room`). |

#### Response JSON (`extra="forbid"`)
```json
{
  "v": 1,
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "epoch": "ep_e7b1c4d2f8a90123456789abcdef0123",
  "server_time_ms": 1765123500123,
  "capabilities": {
    "http": true,
    "mxc": true,
    "max_inline_bytes": 24576,
    "max_envelope_json_bytes": 40960,
    "max_mxc_bytes": 8388608,
    "max_timeout_ms": 75000
  }
}
```

| Field | Type | Constraints |
|---|---|---|
| `v` | `int` | Exact integer `1`. |
| `request_id` | `str` | Echoed verbatim from request. |
| `epoch` | `str` | Per-process boot epoch (`_MindroomAppState.boot_epoch`, `"ep_" + 32 lowercase hex chars`, length `1..64`). Rotates on every server restart. |
| `server_time_ms` | `int` | Server wall-clock Unix epoch milliseconds (`int(time.time() * 1000)`). Client computes `serverClockOffsetMs = server_time_ms - Date.now()` to compute skew-free `expires_at_ms`. |
| `capabilities.http` | `bool` | Must be `true`. |
| `capabilities.mxc` | `bool` | `true` when encrypted MXC sidecar upload/download is enabled. |
| `capabilities.max_inline_bytes` | `int` | `1..24576` (backend advertises `24576`). |
| `capabilities.max_envelope_json_bytes` | `int` | `4096..40960` (backend advertises `40960`). |
| `capabilities.max_mxc_bytes` | `int` | `0..8388608` (`min(8388608, homeserver_max_upload_size)` when `mxc=true`, else `0`). |
| `capabilities.max_timeout_ms` | `int` | `1000..75000` (backend advertises `75000`). |

### 5. `io.mindroom.http.request`, `io.mindroom.http.response` & `io.mindroom.http.cancel`

#### Request JSON (`extra="forbid"`)
```json
{
  "v": 1,
  "request_id": "550e8400-e29b-41d4-a716-446655440001",
  "method": "POST",
  "path": "/api/composer/v1/rewrite",
  "query": "",
  "headers": {
    "content-type": "application/json",
    "accept": "application/json"
  },
  "epoch": "ep_e7b1c4d2f8a90123456789abcdef0123",
  "expires_at_ms": 1765123570123,
  "timeout_ms": 70000,
  "body_b64": "eyJtb2RlIjoiZml4IiwidGFyZ2V0X3RleHQiOiJoZWxsbyJ9"
}
```

| Field | Type | Constraints |
|---|---|---|
| `v` | `int` | Exact integer `1`. |
| `request_id` | `str` | MUST match `^[A-Za-z0-9._-]{1,128}$` and be new for every request, including resends. |
| `method` | `str` | Exact member of `{"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"}`. |
| `path` | `str` | `1..2048` UTF-8 bytes; MUST start with `"/api/"`; MUST NOT contain `?`, `#`, `\`, or any ASCII control char (`< 0x20` or `0x7f`); every `%` MUST be followed by two hex digits `[0-9A-Fa-f]{2}` (reject malformed escapes); MUST NOT contain `.` or `..` segments before OR after percent-decoding; MUST NOT contain percent-encoded `/` (`%2f`/`%2F`), `\` (`%5c`/`%5C`), or control bytes (`%00`..`%1f`, `%7f`). Preserved verbatim as ASGI `raw_path` (`bytes`) and percent-decoded to ASGI `path` (`str`). |
| `query` | `str` | Optional, default `""`. `0..4096` UTF-8 bytes; MUST NOT start with `?` or contain `#` or ASCII control chars (`< 0x20` or `0x7f`). Encoded as ASGI `query_string`. |
| `headers` | `dict[str, str]` | Optional, default `{}`. Max `32` entries, lowercase ASCII keys in `REQUEST_HEADER_ALLOWLIST`, max `4096` B/value, max `8192` B total, no ASCII control chars (`< 0x20` or `0x7f`). |
| `epoch` | `str` | Optional on `GET`/`HEAD`; **REQUIRED** on `POST`/`PUT`/`PATCH`/`DELETE` (`1..64` chars). Checked on entry AND rechecked immediately before ASGI dispatch; mismatch -> `error.code = "epoch_mismatch"`. |
| `expires_at_ms` | `int` | Optional on `GET`/`HEAD`; **REQUIRED** on `POST`/`PUT`/`PATCH`/`DELETE`. Server-clock-referenced Unix ms (`Date.now() + serverClockOffsetMs + timeoutMs`). Must satisfy `expires_at_ms <= now_ms + 85000` (else `invalid_request`) and `now_ms <= expires_at_ms + 5000` (else `request_expired`). **Rechecked BOTH on entry AND immediately before ASGI dispatch (after queue/MXC waits)!** |
| `timeout_ms` | `int` | Optional, default `30000`, integer clamped to `1000..75000`. Bounds overall MXC download + ASGI execution + MXC upload. |
| `body_b64` | `str` | Optional; mutually exclusive with `body_mxc`; forbidden on `GET`/`HEAD`. Standard RFC 4648 base64 **with `=` padding**, strictly ASCII, no whitespace, decoded length `0..max_inline_bytes` (`24576`), and serialized `content` JSON `<= 40960` B. |
| `body_mxc` | `EncryptedHttpBody` | Optional; mutually exclusive with `body_b64`; forbidden on `GET`/`HEAD`. See Section 7 below. |

#### Response JSON — HTTP Status Variant (`extra="forbid"`)
```json
{
  "v": 1,
  "request_id": "550e8400-e29b-41d4-a716-446655440001",
  "epoch": "ep_e7b1c4d2f8a90123456789abcdef0123",
  "status": 200,
  "headers": {
    "content-type": "application/json",
    "cache-control": "no-store"
  },
  "body_b64": "eyJ0ZXh0IjoiaGVsbG8iLCJtb2RlbCI6ImdwdC01In0="
}
```
- `status`: integer **`200..599`** (Web `Response` cannot represent final `1xx` statuses; unexpected ASGI status `< 200` becomes `error.code = "internal_error"`). Matrix transport NEVER auto-follows `3xx` redirects.
- **Null-body responses:** For `status in {204, 205, 304}` OR when request `method == "HEAD"`, both `body_b64` and `body_mxc` MUST be omitted on the wire; frontend constructs `new Response(null, { status, headers })`.
- **Two-stage response body encoding:**
  - Empty body (`0` bytes): omit both `body_b64` and `body_mxc`.
  - Non-empty body: if `len(body) <= max_inline_bytes` (`24576`) AND compact UTF-8 JSON of the response envelope `<= MAX_ENVELOPE_JSON_BYTES` (`40960`), send `body_b64`; else if `mxc=true` and `len(body) <= max_mxc_bytes`, upload encrypted sidecar and send `body_mxc`; else send `error.code = "body_too_large"`.

#### Response JSON — Transport Error Envelope (`extra="forbid"`)
```json
{
  "v": 1,
  "request_id": "550e8400-e29b-41d4-a716-446655440001",
  "epoch": "ep_e7b1c4d2f8a90123456789abcdef0123",
  "error": {
    "code": "epoch_mismatch",
    "message": "Server restarted; refresh hello before retrying.",
    "retryable": true
  }
}
```
- `status` and `error` are strictly mutually exclusive (`("status" in msg) ^ ("error" in msg)`).
- `error.retry_after_ms` is an optional positive integer (`1..300000`).
- An `overloaded` or `rate_limited` error carrying `retry_after_ms` is an admission refusal and guarantees that the HTTP handler never ran.
- Chat may resend a refused request after that delay for any method except a pinned secret answer.
- The `retryable` flag alone does not authorize retransmission.
- **Closed set of 13 `error.code` values:**

| `error.code` | `retryable` | Semantics & Client Handling |
|---|---|---|
| `unsupported_version` | `false` | `v != 1`. Reject with `MindroomServerError(..., 0)`. |
| `invalid_request` | `false` | Malformed envelope, path, header, base64, or out-of-range `expires_at_ms`. Reject with `MindroomServerError(..., 400)`. |
| `epoch_mismatch` | `true` | Refresh `hello` and auto-retry only `GET`/`HEAD`; a write is never resent after `epoch_mismatch` and is rejected with `MindroomServerError(..., 409)`. |
| `request_expired` | `false` | `expires_at_ms` passed before ASGI dispatch (request was **not** executed). Reject with `MindroomServerError(..., 0)`. |
| `unavailable` | `true` | Backend target is draining/shutting down before ASGI dispatch. Reject with `MindroomServerError(..., 503)`. |
| `rate_limited` | `true` | Admission rate limit exceeded; `retry_after_ms` is populated and the error maps to `MindroomServerError(..., 429)` if not retried. |
| `overloaded` | `true` | Concurrency or body byte budget saturated; `retry_after_ms` is populated only before dispatch and the error maps to `MindroomServerError(..., 503)` if not retried. |
| `timeout` | `false` | Handler exceeded `timeout_ms`. For mutations, outcome is **unknown** — reject with `MindroomServerError(..., 0, { outcomeUnknown: true })`; never auto-retry! |
| `body_too_large` | `false` | Request or response body exceeded `max_mxc_bytes` (or inline cap without MXC). Reject with `MindroomServerError(..., 413)`. |
| `mxc_download_failed` | `true` | Homeserver failed to serve request `body_mxc` (before ASGI dispatch). Reject with `MindroomServerError(..., 502)`. |
| `mxc_decrypt_failed` | `false` | Ciphertext SHA-256 mismatch, AES-CTR decrypt error, or decrypted length != `size` (before ASGI dispatch). Reject with `MindroomServerError(..., 400)`. |
| `mxc_upload_failed` | `true` | Homeserver failed to accept response `body_mxc` upload (handler already ran; outcome unknown for mutations!). Reject with `MindroomServerError(..., 502, { outcomeUnknown: isMutation })`. |
| `internal_error` | `true` | Unexpected bridge error (e.g. invalid ASGI `<200` status). Reject with `MindroomServerError(..., 500, { outcomeUnknown: isMutation })`. |

#### Cancel JSON (`extra="forbid"`)

```json
{"v": 1, "request_id": "550e8400-e29b-41d4-a716-446655440001"}
```

When Chat abandons a read, it may send this best-effort event to the same bot device as the original request, without waiting for a reply.
The cancel uses the original `request_id` and the exact JSON integer `v: 1`, and is never written to durable sync storage.
The server matches the original authenticated user, device, and keys and cancels only an admitted `GET` or `HEAD`, based on the original request method.
Unknown, not-yet-seen, finished, and nonmatching requests are ignored silently, and cancellation itself does not consume an admission slot or start a task.
A cancelled read frees its slot and byte budget without sending a reply, but a reply already handed off for Matrix delivery cannot be recalled.
Cancellation frees the slot without stopping a sync `def` route or `asyncio.to_thread` work already running, whose thread finishes independently.

### 6. Strict Header Allowlists & Normalization

- **`REQUEST_HEADER_ALLOWLIST`** (lowercase ASCII; everything else stripped by both client and server):
  `accept`, `accept-language`, `content-type`, `if-match`, `if-none-match`, `if-modified-since`, `if-unmodified-since`, `range`, `x-request-id`.
  - Unconditionally stripped: `authorization`, `cookie`, `host`, `origin`, `referer`, `x-forwarded-*`, `forwarded`, `x-real-ip`, `connection`, `transfer-encoding`, `upgrade`, `proxy-*`, `content-length` (recomputed from decoded body bytes), `x-matrix-*`, `x-mindroom-*`.
- **`RESPONSE_HEADER_ALLOWLIST`** (lowercase ASCII; everything else stripped before emitting `io.mindroom.http.response`):
  `content-type`, `content-disposition`, `cache-control`, `etag`, `last-modified`, `retry-after`, `x-mindroom-config-generation`, `x-request-id`, `location`.
  - **`location` rule:** Forwarded ONLY when `300 <= status <= 399` AND value starts with `"/"` AND does **NOT** start with `"//"` or `"/\\"` (blocking network-path references) AND contains no ASCII control chars; otherwise stripped.
  - Default `cache-control: no-store` forced on every response.
  - Unconditionally stripped: `set-cookie`, `www-authenticate`, `access-control-*`, `connection`, `transfer-encoding`, `keep-alive`, `server`.

### 7. Encrypted MXC Sidecar Attachment (`EncryptedHttpBody`)

```json
{
  "v": "v2",
  "url": "mxc://example.org/AbCdEf123456",
  "key": {
    "kty": "oct",
    "key_ops": ["encrypt", "decrypt"],
    "alg": "A256CTR",
    "k": "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8",
    "ext": true
  },
  "iv": "ECEyQ1RldocAAAAAAAAAAA",
  "hashes": {
    "sha256": "DZ1Ayc/qhEUE1ZFm38bOl5wHAbTpFRdw3rYjjDb9vGw"
  },
  "mimetype": "application/octet-stream",
  "size": 48
}
```

Strict validation rules (both client & server, before any download):
- `v == "v2"` (`ENCRYPTED_FILE_VERSION`)
- `url`: `mxc://<server_name>/<media_id>`, `scheme == "mxc"`, non-empty `server_name`, exactly one non-empty path segment `media_id`, empty `query` and `fragment`, no whitespace/controls, length `<= 1024`.
- `key`: exact keys `kty == "oct"`, `alg == "A256CTR"`, `ext is True`, `key_ops` is a list containing both `"encrypt"` and `"decrypt"`, `k` non-empty string (`<= 128` chars, unpadded base64url encoding 32-byte key).
- `iv`: non-empty string (`<= 64` chars, unpadded base64 encoding 16-byte IV: 8 random bytes + 8 zero counter bytes).
- `hashes`: exact key `"sha256"`, non-empty string (`<= 128` chars, unpadded base64 SHA-256 of ciphertext).
- `mimetype == "application/octet-stream"` (inner HTTP `Content-Type` travels exclusively inside the Olm-encrypted `headers["content-type"]`).
- `size`: exact integer (`type(size) is int`), `1 <= size <= max_mxc_bytes`.
- After decryption, `len(plaintext) == size` MUST hold (else `mxc_decrypt_failed`).

### 8. Shared Cross-Repo Wire Test Fixtures (Positive & Negative)

Both `mindroom` (`tests/matrix/test_http_protocol.py`, `test_http_media.py`, `test_http_receiver.py`) and `mindroom-chat` (`src/app/matrix/matrixHttpProtocol.test.ts`, `matrixHttpMedia.test.ts`, `matrixHttpTransport.test.ts`) MUST implement test assertions against every single fixture below.

#### Positive Fixtures (`P1`–`P8`)

- **P1 — `io.mindroom.server` room state hint (with and without `api_origin`):**
  ```json
  {"api_origin": "https://mindroom.example.org", "computer": true, "role": "Helper", "matrix_http": {"v": 1, "device_id": "DEV1234567"}}
  ```
  ```json
  {"role": "Helper", "matrix_http": {"v": 1, "device_id": "DEV1234567"}}
  ```
- **P2 — Room-scoped `hello.request` & authoritative `hello.response`:**
  ```json
  {"v": 1, "request_id": "hello-room-1", "scope": "room", "room_id": "!room1:example.org"}
  ```
  ```json
  {
    "v": 1,
    "request_id": "hello-room-1",
    "epoch": "ep_0123456789abcdef0123456789abcdef",
    "server_time_ms": 1765123500000,
    "capabilities": {
      "http": true,
      "mxc": true,
      "max_inline_bytes": 24576,
      "max_envelope_json_bytes": 40960,
      "max_mxc_bytes": 8388608,
      "max_timeout_ms": 75000
    }
  }
  ```
- **P3 — Agent-scoped `hello.request`:**
  ```json
  {"v": 1, "request_id": "hello-agent-1", "scope": "agent", "room_id": "!room1:example.org"}
  ```
- **P4 — `GET` with percent-encoded Matrix room/agent IDs + `query`, and `200` inline JSON response:**
  ```json
  {
    "v": 1,
    "request_id": "req-get-1",
    "method": "GET",
    "path": "/api/rooms/%21room1%3Aexample.org/agents/%40mindroom_code%3Aexample.org/profile",
    "query": "include=tools",
    "headers": {"accept": "application/json"},
    "timeout_ms": 30000
  }
  ```
  ```json
  {
    "v": 1,
    "request_id": "req-get-1",
    "epoch": "ep_0123456789abcdef0123456789abcdef",
    "status": 200,
    "headers": {"content-type": "application/json", "cache-control": "no-store"},
    "body_b64": "eyJuYW1lIjoiY29kZSJ9"
  }
  ```
  *(Decoded response body: `{"name":"code"}`)*
- **P5 — `POST` composer rewrite mutation with mandatory `epoch`, `expires_at_ms`, and `timeout_ms: 70000`:**
  ```json
  {
    "v": 1,
    "request_id": "req-post-1",
    "method": "POST",
    "path": "/api/composer/v1/rewrite",
    "query": "",
    "headers": {"content-type": "application/json", "accept": "application/json"},
    "epoch": "ep_0123456789abcdef0123456789abcdef",
    "expires_at_ms": 1765123570000,
    "timeout_ms": 70000,
    "body_b64": "eyJtb2RlIjoiZml4IiwidGFyZ2V0X3RleHQiOiJoZWxsbyJ9"
  }
  ```
- **P6 — Verified AES-256-CTR + SHA-256 Matrix `v2` `EncryptedHttpBody` crypto interop vector (independently verified against BOTH `mindroom-nio` `decrypt_attachment` AND `browser-encrypt-attachment@0.3.0`):**
  - Plaintext (48 bytes, base64): `"eyJoZWxsbyI6Im1hdHJpeC1teGMtdjIiLCJieXRlcyI6NDh9CkFBQUFBQUFBQUFB"` (`{"hello":"matrix-mxc-v2","bytes":48}\nAAAAAAAAAAA`)
  - Ciphertext (48 bytes, base64): `"xqbl4tHBxfSMmkRyhjXaPtII591a+3fXUEfyVLYPMg3DKQuulk0yVl/dkDgRBmTa"`
  - Wire `body_mxc` object:
    ```json
    {
      "v": "v2",
      "url": "mxc://example.org/TestVectorMedia01",
      "key": {
        "kty": "oct",
        "key_ops": ["encrypt", "decrypt"],
        "alg": "A256CTR",
        "k": "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8",
        "ext": true
      },
      "iv": "ECEyQ1RldocAAAAAAAAAAA",
      "hashes": {
        "sha256": "DZ1Ayc/qhEUE1ZFm38bOl5wHAbTpFRdw3rYjjDb9vGw"
      },
      "mimetype": "application/octet-stream",
      "size": 48
    }
    ```
- **P7 — Null-body responses (`204`, `205`, `304`, `HEAD`) and safe relative `302` `Location`:**
  ```json
  {
    "v": 1,
    "request_id": "req-del-1",
    "epoch": "ep_0123456789abcdef0123456789abcdef",
    "status": 204,
    "headers": {"cache-control": "no-store"}
  }
  ```
  ```json
  {
    "v": 1,
    "request_id": "req-redir-1",
    "epoch": "ep_0123456789abcdef0123456789abcdef",
    "status": 302,
    "headers": {"cache-control": "no-store", "location": "/api/rooms/%21room1%3Aexample.org/triggers"}
  }
  ```
- **P8 — Post-encoding envelope boundary & Olm PreKey ceiling:**
  - Inline request/response whose compact UTF-8 JSON length is `<= 40960` bytes stays inline (`body_b64`), and when encrypted as a first-session PreKey Olm message stays `< 60000` bytes (`< 65536` B Matrix event ceiling).
  - Request/response whose raw body is `<= 24576` bytes (e.g. `24576` B body -> `32768` B base64) combined with `8192` B headers + `4096` B query + `2048` B path (candidate JSON `~47400 > 40960` B) MUST automatically switch to `body_mxc`.

#### Negative Fixtures (`N1`–`N14`)

- **N1 — Invalid version (`v: 2`, `v: true`, `v: "1"`):** backend returns `error.code = "unsupported_version"` (or rejects invalid non-int); frontend parser returns `undefined`.
- **N2 — Unknown extra field (`"extra": 1`) or `"scope": "instance"` in `hello.request`:** rejected (`invalid_request` / parser `undefined`).
- **N3 — Forbidden paths & traversal:** `"/etc/passwd"`, `"https://evil.example/api/plugins"`, `"/api/rooms/../config/raw"`, `"/api/rooms/%2e%2e/config/raw"`, `"/api/rooms/a%2fb/triggers"`, `"/api/rooms/a\\b/triggers"` -> rejected (`invalid_request`).
- **N4 — Malformed percent-encoding & control chars:** `"/api/rooms/%ZZ/triggers"`, `"/api/rooms/%2"`, `"/api/rooms/a\r\nb"`, header value `"foo\r\nbar"` -> rejected (`invalid_request`).
- **N5 — Disallowed request headers:** `authorization`, `cookie`, `host`, `origin`, `x-forwarded-for`, `idempotency-key` -> rejected or stripped (never reach ASGI scope).
- **N6 — Malformed body encoding:** unpadded base64 (`"YWJ"`), URL-safe base64 (`"ab-c"`), whitespace in base64 (`"YWJj\n"`), `body_b64` on `GET`/`HEAD`, or both `body_b64` and `body_mxc` present -> rejected (`invalid_request`).
- **N7 — Missing or out-of-range write freshness:** `POST`/`PUT`/`PATCH`/`DELETE` omitting `epoch` or `expires_at_ms` -> `invalid_request`; `expires_at_ms > now_ms + 85000` -> `invalid_request`; `now_ms > expires_at_ms + 5000` (including after queue/MXC delay!) -> `request_expired` without invoking ASGI.
- **N8 — Stale `epoch` mismatch:** `epoch: "ep_00000000000000000000000000000000"` -> `error.code = "epoch_mismatch"` before MXC/ASGI; frontend refreshes `hello` and retries ONLY `GET`/`HEAD`, rejecting mutations with `409`.
- **N9 — Invalid / tampered `EncryptedHttpBody`:** `v: "v1"`, `url: "https://example.org/file"`, `url: "mxc://example.org/id?foo=1"`, `mimetype: "audio/wav"`, `size: 0`, `size: 8388609`, 1-bit flipped ciphertext (SHA-256 mismatch -> `mxc_decrypt_failed`), declared `size: 47` for 48-byte plaintext (`mxc_decrypt_failed`).
- **N10 — Invalid response envelope:** both `status` and `error` present, neither present, `status: 100` (`1xx`), `status: 204` with `body_b64: "YQ=="` -> rejected by parser.
- **N11 — Unsafe `Location` response headers:** `location: "//evil.example/x"`, `location: "/\\evil.example"`, `location: "https://evil.example/"`, or `location` on `status: 200` -> stripped by both backend and frontend.
- **N12 — Excluded routes on `client_api_app`:** `POST /api/rooms/%21r%3Aex/secret-requests/id`, `PUT /api/github/token`, `POST /api/github/request`, `GET /api/plugins/example/hello`, `POST /api/client-sessions`, `GET /v1/desktop/owned-agents`, `POST /api/computers/sessions`, `POST /api/config/load`, `GET /api/health` -> HTTP `404` on `client_api_app`.
- **N13 — Ineligible caller on backend:** Olm message from foreign-domain `@alice:other.org` or non-concrete MXID when `runtime_matrix_domain(paths) == "example.org"` -> silently dropped BEFORE MXC download or ASGI dispatch on both `hello` and `http.request`.
- **N14 — Untrusted peer on frontend:** foreign-domain `@mindroom_code:other.org`, unsigned/self-signed device (`deviceSignedByOwner !== true`), or room-creator `io.mindroom.accounts` custom-username account not matching `isMindroomAgentUserIdForViewer` -> excluded fail-closed.
<!-- END FROZEN WIRE CONTRACT v1 -->

---

## 5. Frontend Carrier Selection, Failure Safety, Media, SDK & Unload Semantics

### 5.1 Direct-First Carrier Selection (No `/api/client/ping`, Legacy-Safe)

1. Keep `ClientSessions` intact for direct HTTP (`DirectHttpCarrier` wraps or adapts `ClientSessions`).
2. Synchronous direct eligibility check (`isDirectOriginEligible(directOrigin)`):
   - Returns `false` if `directOrigin === undefined`.
   - Returns `false` if `window.location.protocol === 'https:' && directOrigin.startsWith('http:')` (mixed content).
   - Returns `false` if `Capacitor.isNativePlatform() && isLoopbackOrigin(directOrigin)` (mobile loopback).
3. Direct failure backoff: `30s -> 60s -> 120s -> 300s`, cleared immediately on `window` `online` event.
4. **Selection & failover safety matrix:**

| Case | Before Target Dispatch | After Target Dispatch Fails |
|---|---|---|
| `directOrigin` ineligible / absent / in backoff | Route via `MatrixHttpCarrier` | N/A |
| Direct sign-in (`POST /api/client-sessions`) fails with status `0` or `403` (binding required) before target call | Mark direct backoff; route this request (read or write — target was never sent!) via `MatrixHttpCarrier` | N/A |
| Caller `AbortError` (`signal.aborted`) | Propagate abort immediately | **NEVER** enter backoff, **NEVER** fail over, propagate abort immediately |
| Direct `GET` / `HEAD` fails with network error / timeout (status `0`) | N/A | Enter direct backoff and fall back to `MatrixHttpCarrier` |
| Direct mutation (`POST`/`PUT`/`PATCH`/`DELETE`) fails with network error / timeout (status `0`) **after `fetch()` started** | N/A | **NEVER auto-failover or auto-retry!** Enter direct backoff (for subsequent attempts) and reject with `MindroomServerError(..., 0, { outcomeUnknown: true })` |
| Matrix `rate_limited` / `overloaded` with `retry_after_ms` | May resend after the delay for any method except pinned secret answers; the request never ran | N/A |
| Matrix `epoch_mismatch` | N/A | Refresh `hello`; auto-retry ONLY `GET`/`HEAD`; reject mutations with `MindroomServerError(..., 409)` |
| Matrix `timeout` / `mxc_upload_failed` / `internal_error` on mutation | N/A | Reject with `MindroomServerError(..., status, { outcomeUnknown: true })`; **never** auto-retry |

- **Legacy backend compatibility:** Because there is no `/api/client/ping` probe, working pre-feature direct backends keep using `POST /api/client-sessions` + direct CORS routes with zero regressions.

### 5.2 Olm Single-Transmit Rule & Media Safety

- **Discovery (`hello.request`):** uses `sendEncryptedToDeviceRequest` (2s/3s Olm bootstrap retries; read-only, no token minting).
- **RPC (`http.request`):** each attempt encrypts once with `crypto.encryptToDeviceMessages(HTTP_REQUEST_TYPE, [{ userId, deviceId }])` and transmits via `sendEncryptedToDeviceChunk`, which only retries pre-acceptance HTTP 429 rate limits via `toDeviceRateLimitDelay`.
- Chat never resends a request merely because a Matrix reply has not arrived.
- **Request body normalization:** check byte length before allocating (`Blob.size`, `ArrayBuffer.byteLength`, `Uint8Array.byteLength`); reject `ReadableStream` bodies synchronously with `TypeError`; serialize `FormData` once via `new Response(body)` and enforce `max_mxc_bytes` before encrypting.
- **Browser MXC upload/download (`matrixHttpMedia.ts`):**
  - Upload: check `bytes.byteLength <= maxMxcBytes`, encrypt via `encryptAttachment` (`browser-encrypt-attachment`), upload via `mx.uploadContent` passing an `AbortController` linked to `signal` (`type: 'application/octet-stream'`, `includeFilename: false`), handle missing media support cleanly.
  - Download: resolve `useAuth = supportsAuthenticatedMedia(await mx.getVersions())` (cached per `MatrixClient`); compute `httpUrl = mxcUrlToHttp(mx, media.url, useAuth)` — if `httpUrl === null`, reject deterministically with `MindroomServerError(..., 0)`; merge `authenticatedMediaRequestInit(mx, httpUrl)` with explicit `{ signal, redirect: 'error', credentials: 'omit', cache: 'no-store' }`; stream-read with hard cap `Math.min(media.size, maxMxcBytes)`; decrypt with `decryptAttachment` and verify `plaintext.byteLength === media.size`.
- **Backend MXC download (`http_media.py`):** validate `media.size <= max_bytes`, acquire deployment-wide byte quota, wrap the entire streaming `nio.durable.transport.Transport(client, min(media.size, max_bytes)).request(*nio.Api.download(server_name, media_id), request_timeout=remaining)` call in ONE overall `asyncio.timeout(remaining)`, map `ResponseTooLarge -> body_too_large` and `HttpError -> mxc_download_failed`, decrypt via `decrypt_media_bytes`, and assert `len(plaintext) == media.size`.

### 5.3 SDK, Configured Computers, Dictation Recovery & Unload/Logout

- **`@mindroom/client-sdk/server` (`CLIENT_PLUGIN_API_VERSION: 75 -> 76`):**
  - **Preserve `MindroomServer.origin` strictly as a real HTTP(S) origin** (`https://...`) so plugins doing XHR against `server.origin` never break (and dynamic plugin routes stay direct-only in Phase 1).
  - Add optional `capabilities?: MindroomServerCapabilities` to `MindroomServer` (and export `MindroomServerCapabilities` additively). Built-in app callers use internal `MindroomTransport` directly.
- **`useRoomComputer.ts`:** Preserve existing configured-computer behavior verbatim — when `configuredApiUrl` is set, every joined agent is offered unless its published state explicitly sets `computer === false`. Do not require `published.computer === true` when a direct server is configured.
- **Dictation offline recovery (`useRoomInputDictation.tsx` + `startLiveDictation.ts`):** Persist and match the **original trusted target** (exact normalized HTTP origin for direct targets, or explicit `matrix-peer:<encodedRoomId>:<encodedAgentUserId>` for Matrix targets — never a fake `matrix://` URL in `originApiUrl` and never `undefined` wildcard matching!) before replaying saved microphone audio. Audit note: `dictationSession.ts:480-505` already auto-retries transient STT upload failures once (safe because transcription is stateless; ensure `AbortError` is not retried).
- **Logout & `pagehide` call-leave flush (`sessionLifecycle.ts` + `CallTranscription.tsx`):**
  - In `sessionLifecycle.ts` (`logoutClient` and `removeCurrentClientSessionAndReload`): invoke a bounded `flushMindroomBeforeRevoke(mx, 2000)` **BEFORE** calling `stopClientRuntime(mx)` and `mx.logout(true)` so Matrix-transport call leaves run while Olm crypto & sync are still alive, then stop runtime and revoke HTTP sessions as today.
  - On `pagehide`: `transport.sendNow(...)` uses keepalive `fetch` when an already-held direct `ClientSession` exists; on Matrix-only links, attempts a best-effort non-blocking send and relies on the server's `60.0 s` `_PRESENCE_SECONDS` expiry (`src/mindroom/call_transcripts/service.py:60,669`).
