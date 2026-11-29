# Hosted MindRoom Multi-User Invites Design

**Date:** 2026-11-28
**Issue:** https://github.com/mindroom-ai/mindroom/issues/4506
**Status:** Approved for implementation (Option A: `byok=1`, `hobby=5`, `pro=20`, `enterprise=unlimited`)

## 1. Purpose & Constraints

Hosted MindRoom instances (`<id>.mindroom.chat` + `<id>.matrix.mindroom.chat`) are currently single-user only: tenant Tuwunel hardcodes `allow_registration = false`, `allow_federation = false`, and `grant_admin_to_first_user = false`, and Platform OIDC restricts sign-in strictly to the single Supabase `account_id` that owns the instance.

**Goal:** Let a hosted instance owner on a multi-seat plan (Hobby $20/mo = up to 5 seats; Pro $200/mo = up to 20 seats; BYOK $10/mo = 1 seat; Enterprise = unlimited) invite family or team members by email to join their instance's Matrix homeserver via Platform OIDC, without opening public registration or Matrix federation, without leaking the owner's private `#personal` room or MindRoom admin dashboard, and without creating new Stripe tiers.

**Key invariants:**
1. **Single owner for billing, lifecycle, and MindRoom dashboard.** `instances.account_id` remains the sole owner. `/instance-sso/authorize` (`sso.py`), provisioning, start/stop/restart, billing, and member management stay strictly owner-only.
2. **Members authenticate via Platform OIDC only.** `allow_registration = false`, `allow_federation = false`, and `grant_admin_to_first_user = false` stay unchanged on tenant Tuwunel pods.
3. **Immutable per-instance Matrix localparts.** Localparts are allocated and persisted once in `instance_members`, never recomputed from live email on later logins or re-provisions, and never collide with reserved or `@mindroom_*` agent usernames.
4. **Private `#personal` room never exposed to non-owners.** Hosted defaults switch from `room_defaults.join_policy: public` + `auto_join_rooms: ["#personal:<server>"]` to `room_defaults.join_policy: invite` + `auto_join_rooms: ["#lobby:<server>"]`. Existing tenant PVCs are migrated in place on startup, and non-owner invites + OIDC logins are gated on `instances.multi_user_ready_at IS NOT NULL`.
5. **Data-driven seat limits.** Seat limits live in `pricing-config.yaml` as `max_members` (total human seats including the owner; `null` = unlimited). Static tier `CHECK` constraints and hardcoded tier lists are relaxed so future plans (e.g., a Family tier) require only `pricing-config.yaml` + Stripe prices.
6. **Honest v1 revocation.** Revoking an active member in `instance_members` blocks future OIDC logins immediately (including outstanding authorization codes at `/matrix-oidc/token`), while existing Tuwunel Matrix sessions remain active until kicked/banned from rooms in MindRoom Chat (or a future `mindroom-tuwunel` lock/logout admin endpoint). The UI states this explicitly and never pretends active tokens were revoked.
7. **Trust boundary clarity.** All agents on a hosted instance share one `sandbox-runner` sidecar and one OpenRouter key/budget; hosted multi-user is a trusted family/small-team workspace boundary, and `@Mind` remains restricted to `#personal` unless the owner explicitly configures shared rooms/agents.

## 2. Data Model (`saas-platform/supabase/migrations/012_instance_members.sql`)

### `instance_members` table
```sql
CREATE TABLE IF NOT EXISTS instance_members (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    instance_id INTEGER NOT NULL REFERENCES instances(instance_id) ON DELETE CASCADE,
    account_id UUID NULL REFERENCES accounts(id) ON DELETE CASCADE,
    invited_email TEXT NOT NULL,
    matrix_localpart TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('owner', 'member')),
    status TEXT NOT NULL CHECK (status IN ('invited', 'active', 'revoked')),
    invited_by UUID NULL REFERENCES accounts(id) ON DELETE SET NULL,
    invited_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    joined_at TIMESTAMPTZ NULL,
    revoked_at TIMESTAMPTZ NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (instance_id, matrix_localpart)
);
```

Indexes & constraints:
- `CREATE UNIQUE INDEX IF NOT EXISTS idx_instance_members_active_email ON instance_members (instance_id, lower(invited_email)) WHERE status IN ('invited', 'active');`
- `CREATE UNIQUE INDEX IF NOT EXISTS idx_instance_members_active_account ON instance_members (instance_id, account_id) WHERE account_id IS NOT NULL AND status IN ('invited', 'active');`
- `CREATE UNIQUE INDEX IF NOT EXISTS idx_instance_members_single_owner ON instance_members (instance_id) WHERE role = 'owner' AND status = 'active';`
- `CREATE INDEX IF NOT EXISTS idx_instance_members_account_id ON instance_members (account_id);`
- `CREATE INDEX IF NOT EXISTS idx_instance_members_lower_email ON instance_members (lower(invited_email));`
- RLS enabled (`ALTER TABLE instance_members ENABLE ROW LEVEL SECURITY;`); `REVOKE ALL` from `PUBLIC`, `anon`, `authenticated`; `GRANT ALL` to `service_role`.
- `update_updated_at_column` trigger on `instance_members`.

### `instances` & tier constraint updates
- `ALTER TABLE instances ADD COLUMN IF NOT EXISTS multi_user_ready_at TIMESTAMPTZ NULL;`
- Drop static `IN ('free', 'byok', 'hobby', 'pro', 'enterprise')` checks on `accounts.tier` and `subscriptions.tier`, replacing them with `CHECK (tier <> '')` so `pricing-config.yaml` is the single source of truth.
- `000_consolidated_complete_schema.sql` is updated in lockstep and passes `scripts/check_schema_usage.py`.

## 3. Matrix Localpart Allocation & Binding

Handled in `saas-platform/platform-backend/src/backend/services/members_service.py`:

1. **Normalization:** Compute `base = matrix_localpart_from_email(email)[:48]`.
2. **Reserved & agent-namespace protection:** If `base.startswith("mindroom_")` or `base in {"mindroom", "mind", "router", "admin", "server", "tuwunel", "conduit", "system", "support"}`, prefix with `u.` (producing `f"u.{base}"[:48]`). Prefixing guarantees `has_agent_username()` (`@mindroom_*`) never misclassifies a human as an agent.
3. **Collision resolution:** Attempt `candidate = base`, then `f"{base[:44]}_{n}"` for `n = 2, 3, ...`, catching Postgres unique violation `23505` on `(instance_id, matrix_localpart)`.
4. **Owner row guarantee (`ensure_owner_member`):** For existing instances without an `owner` row in `instance_members`, lazily insert `role='owner', status='active', joined_at=now()` with `matrix_localpart_from_email(owner_email)` (matching their existing Tuwunel account — never prefixed for existing owners!). Both `matrix_oidc.py` and `provisioner_service.py` read the frozen `matrix_localpart` from `instance_members` once recorded, so later email changes never cause OIDC/provisioner drift.
5. **Removal & localpart preservation:**
   - Removing an `invited` member (`joined_at IS NULL`) hard-deletes the row, freeing both the seat and the localpart.
   - Removing an `active` member (`joined_at IS NOT NULL`) sets `status='revoked', revoked_at=now()`, freeing the seat while permanently reserving `(instance_id, matrix_localpart)` so no other user can inherit that Tuwunel MXID.
   - Re-inviting the **same** account/email (`status='revoked'`) reactivates their existing row (`status='active'` if `account_id` is set, else `'invited'`, clearing `revoked_at`) so they keep their original MXID.

## 4. Auth Split, OIDC Binding & Tier Enforcement

### Owner-only vs Matrix-member auth
- `routes/sso.py:assert_instance_login_allowed(instance_id, account_id)` stays **strictly owner-only** and continues to guard `/instance-sso/authorize` (MindRoom dashboard login mapped to `MINDROOM_OWNER_USER_ID`).
- `deps.py:_authenticate_user` adds `"email_confirmed": bool(getattr(user.user, "email_confirmed_at", None))` to `user_data`.
- `services/members_service.py:resolve_matrix_login_member(sb, instance_id, user, *, bind_if_invited=True)` is used **only** by `routes/matrix_oidc.py`:
  1. Loads the instance row and its owning `subscriptions` row; enforces `assert_instance_entitlement(subscription, "sign in to")` (and rejects if owner account is pending deletion or inactive).
  2. Ensures the owner's `instance_members` row exists. If `str(user["account_id"]) == str(instance["account_id"])`, returns the owner row (always permitted when subscription is entitled, even during downgrade over-limit).
  3. For non-owners:
     - Requires `instance.get("multi_user_ready_at")` to be non-null; otherwise `403`.
     - Looks up non-revoked member by `(instance_id, account_id)` first. If absent, matches `(instance_id, lower(invited_email))` with `account_id IS NULL` **only when `user.get("email_confirmed") is True`** (prevents an unverified account from claiming another person's email invite).
     - Loads `max_members` from the **current subscription tier** in `pricing-config.yaml`.
     - Counts `active` members (including owner). If member is `invited` and `active_count >= max_members`, or member is `active` and `active_count > max_members`, rejects with `403` explaining the plan's seat limit is exceeded.
     - When `bind_if_invited=True` and member is `invited`, updates `account_id`, `status='active'`, `joined_at=now()`.
- `routes/matrix_oidc.py`:
  - Calls `resolve_matrix_login_member(..., bind_if_invited=False)` at `/matrix-oidc/authorize`, embedding `member_id` and frozen `preferred_username = member["matrix_localpart"]` and real `email_verified = bool(user.get("email_confirmed"))` in the auth code claims.
  - Re-validates membership + entitlement + seat cap at `/matrix-oidc/token` (`bind_if_invited=True`) before minting tokens so revoking a member invalidates any in-flight authorization code and only a completed token exchange marks the member `active`.

### Pricing & Tier Gating (`pricing-config.yaml`)
- `free`: `max_members: 1`
- `byok`: `max_members: 1`
- `hobby`: `max_members: 5`
- `pro`: `max_members: 20`
- `enterprise`: `max_members: null` (unlimited)
- Seat count for inviting: `count(status IN ('active', 'invited'))` (includes owner and reserves pending invites).
- `PAID_TIERS` in `entitlements.py` derived dynamically from `PRICING_CONFIG_MODEL.plans.keys() - {"free"}`.
- `max_members` exposed on `PublicPlan` (`/pricing/config`) and `SubscriptionOut` (`/my/subscription`).

## 5. Private `#personal` Room, `#lobby` & Existing PVC Migration

1. **Hosted defaults (`scripts/sync_config.py` → `cluster/k8s/instance/default-config.yaml`):**
   - `room_defaults.join_policy: invite`, `listed: false`, `invite_users: [owner]`, `admins: [owner]`.
   - `rooms.personal`: inherits `invite`-only and owner-only `invite_users` + `admins`.
   - `rooms.lobby`: `{ description: "Shared room for everyone on this MindRoom instance", join_policy: "public", listed: false, invite_users: [] }`.
   - `agents.mind` stays on `rooms: [personal]` and `access: { current_room_members: false, members_of_rooms: [personal], users: [] }`.
2. **Provisioner (`services/provisioner_service.py`):**
   - Stop passing `roomDefaults.joinPolicy=public` when `INSTANCE_MATRIX_OIDC_ENABLED` is true (keep `roomDefaults.listed=false`).
   - Change `_HOSTED_MATRIX_AUTO_JOIN_ROOM_KEYS = ("lobby",)`.
   - Read owner's frozen MXID from `ensure_owner_member` for `administrators[0]`, `roomDefaults.inviteUsers[0]`, and `roomDefaults.admins[0]`.
   - Stamp `multi_user_ready_at = now()` on the `instances` row upon successful Helm deploy.
3. **Existing PVC migration (`cluster/k8s/instance/templates/deployment-mindroom.yaml`):**
   - Add one-time idempotent initContainer `migrate-hosted-personal-room` guarded by `${STORAGE}/.hosted-personal-room-private-v1`.
   - When `${STORAGE}/config/config.yaml` exists: parses YAML with Python (`yaml.safe_load`/`safe_dump`), changes `room_defaults.join_policy` from `"public"` to `"invite"`, removes `join_policy: "public"` from `rooms.personal` if present, adds `rooms.lobby` (`description`, `join_policy: "public"`, `listed: false`, `invite_users: []`) if `"lobby"` is absent from `rooms`, writes atomically, and touches the marker.
   - On startup, MindRoom's existing `reconcile_managed_rooms` flips live `#personal` `m.room.join_rules` from `public` to `invite` and creates `#lobby`.
4. **First-time owner entry into `#personal` (`src/mindroom/steward_duties.py` + `src/mindroom/orchestration/rooms.py`):**
   - When the owner account (`self._is_owner`) observes a human join (`event.membership == "join"` and `event.prev_membership != "join"`) in a managed room (such as `#lobby`), call `invite_user_to_configured_rooms(user_id)` which invites `user_id` to any managed room (e.g. `#personal`) and the root Space whose concrete `invite_users` includes `user_id` and where they are not yet joined, invited, or banned.
   - First-time owner signs in via OIDC → Tuwunel auto-joins them to `#lobby` → owner account immediately invites them to `#personal` and the Space. Invited members join `#lobby` only and receive `M_FORBIDDEN` if they try to join `#personal`.

## 6. Backend API & Frontend UX

### Backend endpoints (`routes/members.py`)
- `GET /my/instances/{instance_id}/members` (owner-only): returns `{ instance_id, max_members, seats_used, active_seats, multi_user_ready, chat_login_url, members: [...] }`.
- `POST /my/instances/{instance_id}/members` (owner-only, rate-limited `20/minute`): body `{ email: EmailStr }`. Checks ownership, active subscription entitlement, `multi_user_ready_at`, and `seats_used < max_members`. Allocates frozen localpart, inserts/reactivates row, returns member + `matrix_user_id` + `chat_login_url`.
- `DELETE /my/instances/{instance_id}/members/{member_id}` (owner-only, rate-limited `20/minute`): refuses removing `role='owner'` (`400`), deletes unjoined invite or soft-revokes active member, returns `{ success, message, active_session_warning }`.
- `GET /my/memberships` (authenticated user, `30/minute`): returns `{ memberships: [...] }` for non-owner instances where the user is `invited` or `active` (matched by `account_id` or confirmed `invited_email`), exposing only `{ instance_id, name, status, matrix_server_url, matrix_localpart, matrix_user_id, role, membership_status }`.
- `GET /my/gdpr/export-data`: adds `memberships` list for the requesting account.

### Frontend (`saas-platform/platform-frontend`)
1. **Auth continuation fix (`src/app/auth/login/page.tsx`, `src/app/auth/signup/page.tsx`):**
   - Preserve sanitized `redirect_to` on both pages and across the Login ↔ Sign Up switcher links so an invited family member without a Supabase account doesn't lose the Matrix OIDC callback URL.
2. **Owner Members UI (`src/components/dashboard/MembersCard.tsx` mounted on `src/app/dashboard/instance/page.tsx`):**
   - Shows seat usage (`X of Y seats used`), over-limit downgrade warning banner when `active_seats > max_members`, "Re-provision/upgrade required" banner if `!multi_user_ready`, upgrade prompt when `max_members === 1` (BYOK), invite-by-email form, copyable Chat login link, and member rows with `@handle:server`, status badge, and Remove action with honest active-session warning.
   - Tip note telling owners how to give members chat access (create/invite to a room in MindRoom Chat or ask `@Mind` to set up a family room/assistant).
3. **Invitee Dashboard (`src/app/dashboard/page.tsx`):**
   - Calls `listMyMemberships()` alongside owned instance loading.
   - Renders a **Shared Workspaces** card with a direct **Open Chat** button (`buildChatLoginUrl(matrix_server_url)`) and their assigned `@handle`.
   - When the user owns no paid instance (`!instance && planState(subscription) === 'none'`) and has memberships, makes Shared Workspaces the primary card (avoiding the misleading "Your MindRoom is currently offline" / paywall flow) with a muted secondary link to start their own workspace.
4. **Landing page & pricing (`src/lib/pricing-config.ts`, `src/app/page.tsx`):**
   - Update Hobby ($20) card to include `Up to 5 members`, Pro ($200) to `Up to 20 members`, BYOK ($10) to `Single user`.
   - Replace static `PlanId`/`PLAN_ORDER` assumptions with dynamic pricing order from `/pricing/config` where applicable while keeping existing helpers typed and backward-compatible.

## 7. Testing & Verification

- **Backend unit/integration tests (`saas-platform/platform-backend/tests/`):**
  - `test_members.py`: invite/list/remove CRUD, seat-limit enforcement (BYOK=1 blocked, Hobby=5 allows 4 invitees + owner, 6th blocked), localpart normalization & reserved-name `u.` prefixing (`mindroom_ops`, `mind`), collision suffixing (`alex` / `alex_2`), unjoined delete frees localpart while active revoke keeps it reserved, re-invite reactivates original MXID, `multi_user_ready_at` gate, owner cannot be removed, `/my/memberships` only returns non-owner shared workspaces.
  - `test_matrix_oidc.py`: member OIDC login succeeds & binds `account_id` only on confirmed email, unconfirmed email cannot claim email invite, frozen `preferred_username` emitted even if email changes, revoked member rejected at `/authorize` AND `/token` (in-flight code invalidated), downgrade over-limit blocks non-owner OIDC while keeping owner login working, `/instance-sso/authorize` still returns `403` for invited members.
  - `test_provisioner_real.py` & `tests/test_helm_instance_worker_isolation.py`: Helm args drop `joinPolicy=public`, set `matrixAutoJoinRoomKeys[0]=lobby`, stamp `multi_user_ready_at`, render `migrate-hosted-personal-room` initContainer, and verify the migration script flips `public` → `invite` + adds `rooms.lobby` idempotently.
  - `tests/test_steward_duties.py` (or closest sibling): owner account observing a human join in `#lobby` invites them to configured `invite_users` rooms (`#personal`) and Space without re-inviting joined/banned users.
  - `test_openapi_export.py`, `scripts/check_schema_usage.py`, `scripts/sync_config.py` check.
- **Frontend tests (`saas-platform/platform-frontend`):**
  - Jest tests for `MembersCard`, `DashboardPage` (invitee Shared Workspaces view), `LoginPage` / `SignupPage` (`redirect_to` preservation), plus `bun run check:api` and `bun run build`.
  - Visual screenshots of `MembersCard` (owner view) and `DashboardPage` (shared workspace invitee view) with placeholder data attached to the PR.
