# Hosted MindRoom Multi-User Invites Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task with the skill named in **Execution**. Steps use checkbox (`- [ ]`) syntax.

**Execution:** `baspowers:subagent-driven-development` — 4 clean, independently testable tasks across SQL/pricing, FastAPI backend/OIDC, K8s Helm/MindRoom runtime, and Next.js frontend, each delegated to a fresh `sol@xhigh` subagent with Opus + Astra final review.

**Goal:** Enable hosted MindRoom owners on multi-seat plans (`hobby=5`, `pro=20`, `byok=1`, `enterprise=unlimited`) to invite family/team members to their tenant Matrix homeserver via Platform OIDC while keeping `#personal` private and the MindRoom admin dashboard owner-only.

**Architecture:** Add an `instance_members` table in Supabase storing frozen per-instance Matrix localparts and invite/active/revoked status, split owner-only dashboard SSO (`sso.py`) from member-aware Matrix OIDC (`matrix_oidc.py`), switch hosted instances from `#personal` public auto-join to unlisted `#lobby` + invite-only `#personal` with an idempotent PVC migration + owner join-invite hook, and add owner Members management + invitee Shared Workspaces UI in `platform-frontend`.

**Tech Stack:** PostgreSQL/Supabase SQL, FastAPI/Pydantic/pytest (`saas-platform/platform-backend`), Helm/YAML + Python/nio (`cluster/k8s/instance`, `src/mindroom`), Next.js/React/TypeScript/Jest (`saas-platform/platform-frontend`).

**Spec:** `docs/baspowers/specs/2026-11-28-hosted-multi-user-invites-design.md`

## Global Constraints

- Seat limits: `free=1`, `byok=1`, `hobby=5`, `pro=20`, `enterprise=null` (unlimited), counting total human seats including owner; pending invites reserve seats.
- Keep `allow_registration = false`, `allow_federation = false`, `grant_admin_to_first_user = false`, and `unique_id_fallbacks = false` in `cluster/k8s/instance/templates/configmap-tuwunel.yaml`.
- Never broaden `sso.py:assert_instance_login_allowed` — `/instance-sso/authorize` MUST remain strictly owner-only.
- Never allow an unconfirmed email (`email_confirmed=False`) to claim a pending email invite.
- Gate non-owner invites and Matrix OIDC logins on `instances.multi_user_ready_at IS NOT NULL`.
- Never hand-edit `cluster/k8s/instance/default-config.yaml` (generate via `scripts/sync_config.py`) or `openapi.json`/`api.generated.ts` (generate via `export_openapi.py` + `openapi-typescript`).
- All new SQL columns in `000_consolidated_complete_schema.sql` must be referenced so `scripts/check_schema_usage.py` passes with zero unreferenced columns.
- Never commit secrets, private work-key variable names, or real user data.

## Review Focus

- **In-flight OIDC code after revocation:** Owner revokes a member between `/matrix-oidc/authorize` and `/matrix-oidc/token` → `/token` MUST re-check membership and return `403` without minting tokens (covered in Task 2 `test_matrix_oidc.py`).
- **Unverified account hijacking an email invite:** Someone registers `wife@example.com` without confirming email and hits `/matrix-oidc/authorize` → MUST be rejected `403` and NOT bind `account_id` (covered in Task 2 `test_matrix_oidc.py`).
- **Reserved agent-prefix localpart collision:** Owner invites `mindroom_ops@example.com` or `mind@example.com` → localpart MUST be prefixed `u.mindroom_ops` / `u.mind` so `has_agent_username()` cannot match it (covered in Task 2 `test_members.py`).
- **Existing single-user PVC upgrade safety:** Pre-existing PVC has `room_defaults.join_policy: public` and no `rooms.lobby` → initContainer migrates `join_policy` to `invite`, preserves custom rooms/overrides, adds `rooms.lobby`, and is idempotent on restart (covered in Task 3 `test_helm_instance_worker_isolation.py`).
- **Invitee without Supabase account losing Matrix redirect:** Clicking "Sign up" from `/auth/login?redirect_to=https://api.mindroom.chat/matrix-oidc/authorize?...` → `redirect_to` MUST survive Login → Sign Up → AuthWrapper callback (covered in Task 4 frontend Jest tests).

---

### Task 1: Supabase Migration & Data-Driven Pricing (`max_members`)

**Files:**
- Create: `saas-platform/supabase/migrations/012_instance_members.sql`
- Modify: `saas-platform/supabase/migrations/000_consolidated_complete_schema.sql`
- Modify: `saas-platform/pricing-config.yaml`
- Modify: `saas-platform/platform-backend/src/backend/pricing.py`
- Modify: `saas-platform/platform-backend/src/backend/entitlements.py`
- Modify: `saas-platform/platform-backend/src/backend/models.py`
- Modify: `saas-platform/platform-backend/src/backend/routes/pricing.py`
- Modify: `saas-platform/platform-backend/tests/test_pricing.py`
- Modify: `saas-platform/platform-backend/tests/test_entitlements.py`

**Interfaces:**
- Produces:
  - SQL table `instance_members` and column `instances.multi_user_ready_at`
  - `Plan.max_members: int | None = 1`, `PublicPlan.max_members: int | None = 1`, `SubscriptionOut.max_members: int | None = 1`
  - `SubscriptionOut.tier: str`
  - `entitlements.PAID_TIERS` derived from `PRICING_CONFIG_MODEL.plans`
  - `decorate_subscription_for_response(subscription)` sets `subscription["max_members"]`

- [ ] **Step 1: Write failing pricing & entitlement tests**
  In `tests/test_pricing.py` and `tests/test_entitlements.py`, assert:
  - `load_pricing_config_model().plans["byok"].max_members == 1`, `hobby == 5`, `pro == 20`, `enterprise is None`.
  - `GET /pricing/config` exposes `max_members` on every plan.
  - `decorate_subscription_for_response` populates `max_members` for `hobby` (`5`), `byok` (`1`), `pro` (`20`), `enterprise` (`None`), and `free` (`1`).
  - `PAID_TIERS` contains every non-`free` plan from `PRICING_CONFIG_MODEL.plans`.

- [ ] **Step 2: Run pricing/entitlement tests to verify failure**
  Run remotely: `cd saas-platform/platform-backend && uv run pytest tests/test_pricing.py tests/test_entitlements.py -x`

- [ ] **Step 3: Add migration `012_instance_members.sql` and update `000_consolidated_complete_schema.sql`**
  Create `instance_members` table, unique/partial indexes, RLS + `service_role` grants, `update_updated_at_column` trigger, `instances.multi_user_ready_at`, and relax `accounts.tier` / `subscriptions.tier` static enum checks to `CHECK (tier <> '')`.

- [ ] **Step 4: Implement `max_members` in `pricing-config.yaml`, `pricing.py`, `entitlements.py`, `models.py`, `routes/pricing.py`**
  Update plan features (`Single user` on BYOK, `Up to 5 members` on Hobby, `Up to 20 members` on Pro), add `max_members` to `Plan`, `PublicPlan`, `SubscriptionOut`, `/pricing/config`, and `decorate_subscription_for_response`; derive `PAID_TIERS` from `PRICING_CONFIG_MODEL.plans`; widen `SubscriptionOut.tier` to `str`.

- [ ] **Step 5: Verify tests pass and commit**
  Run `tests/test_pricing.py tests/test_entitlements.py` + `tests/test_multitenancy_security.py` + `tests/test_function_privileges.py`, then commit with trailer.

---

### Task 2: Backend Member Service, CRUD Routes, Split OIDC Auth, Provisioner & GDPR

**Files:**
- Create: `saas-platform/platform-backend/src/backend/services/members_service.py`
- Create: `saas-platform/platform-backend/src/backend/routes/members.py`
- Modify: `saas-platform/platform-backend/src/backend/deps.py`
- Modify: `saas-platform/platform-backend/src/backend/models.py`
- Modify: `saas-platform/platform-backend/src/backend/routes/matrix_oidc.py`
- Modify: `saas-platform/platform-backend/src/backend/routes/gdpr.py`
- Modify: `saas-platform/platform-backend/src/backend/services/provisioner_service.py`
- Modify: `saas-platform/platform-backend/src/main.py`
- Modify: `saas-platform/platform-backend/openapi.json` (regenerated via `export_openapi.py`)
- Modify: `saas-platform/platform-backend/tests/fake_supabase.py`
- Create: `saas-platform/platform-backend/tests/test_members.py`
- Modify: `saas-platform/platform-backend/tests/test_matrix_oidc.py`
- Modify: `saas-platform/platform-backend/tests/test_instance_sso.py`
- Modify: `saas-platform/platform-backend/tests/test_provisioner_real.py`

**Interfaces:**
- Consumes: Task 1 `instance_members` schema, `instances.multi_user_ready_at`, `Plan.max_members`.
- Produces:
  - `members_service.ensure_owner_member(sb, *, instance_id, owner_account_id, owner_email) -> dict[str, Any]`
  - `members_service.allocate_member_localpart(sb, *, instance_id, email) -> str`
  - `members_service.list_instance_members(sb, *, instance_id, owner_account_id) -> dict[str, Any]`
  - `members_service.invite_instance_member(sb, *, instance_id, owner_account_id, email) -> dict[str, Any]`
  - `members_service.remove_instance_member(sb, *, instance_id, owner_account_id, member_id) -> dict[str, Any]`
  - `members_service.list_user_memberships(sb, *, user) -> list[dict[str, Any]]`
  - `members_service.resolve_matrix_login_member(sb, *, instance_id, user, bind_if_invited: bool) -> dict[str, Any]`
  - Routes: `GET/POST /my/instances/{instance_id}/members`, `DELETE /my/instances/{instance_id}/members/{member_id}`, `GET /my/memberships`

- [ ] **Step 1: Write failing tests in `test_members.py`, `test_matrix_oidc.py`, `test_instance_sso.py`, `test_provisioner_real.py`**
  Cover all Review Focus cases (in-flight code revocation, unconfirmed email blocked, reserved `mindroom_*`/`mind` prefixing, collision `_2`, unjoined hard-delete vs active soft-revoke + re-invite reactivation, BYOK=1 cap vs Hobby=5 cap, `multi_user_ready_at` gate, downgrade over-limit keeping owner allowed while blocking non-owner OIDC, `/instance-sso/authorize` still 403 for members, provisioner passing `lobby` auto-join without `joinPolicy=public` and stamping `multi_user_ready_at`).

- [ ] **Step 2: Run new tests to verify failure**
  Run remotely: `cd saas-platform/platform-backend && uv run pytest tests/test_members.py tests/test_matrix_oidc.py tests/test_instance_sso.py tests/test_provisioner_real.py -x`

- [ ] **Step 3: Implement `deps.py`, `members_service.py`, `routes/members.py`, `matrix_oidc.py`, `gdpr.py`, `provisioner_service.py`, `models.py`, `main.py`**
  - Keep `sso.py:assert_instance_login_allowed` strictly owner-only.
  - Expose `email_confirmed` in `deps.py` (`bool(getattr(user.user, "email_confirmed_at", None))`).
  - Re-validate `resolve_matrix_login_member(..., bind_if_invited=True)` at `/matrix-oidc/token` (binding `account_id` + `status='active'` only on confirmed email) and emit frozen `preferred_username`.
  - In `provisioner_service.py`, remove `roomDefaults.joinPolicy=public`, switch `_HOSTED_MATRIX_AUTO_JOIN_ROOM_KEYS = ("lobby",)`, read owner's frozen localpart via `ensure_owner_member`, and stamp `multi_user_ready_at` on successful provision.
  - Extend `FakeSupabase` in `tests/fake_supabase.py` for `delete` and `ilike`/case-insensitive or normalized `invited_email` matching as needed.

- [ ] **Step 4: Regenerate `openapi.json` and run full `saas-platform/platform-backend` pytest suite + `scripts/check_schema_usage.py`**
  Run `cd saas-platform/platform-backend && uv run python scripts/export_openapi.py` and full pytest suite (`tests/`).

- [ ] **Step 5: Commit Task 2**

---

### Task 3: Tenant Helm Chart (`#lobby` + `#personal` PVC Migration) & MindRoom Runtime Join-Invite Hook

**Files:**
- Modify: `scripts/sync_config.py`
- Modify: `cluster/k8s/instance/default-config.yaml` (regenerated via `scripts/sync_config.py`)
- Modify: `cluster/k8s/instance/templates/deployment-mindroom.yaml`
- Modify: `src/mindroom/orchestration/rooms.py`
- Modify: `src/mindroom/steward_duties.py`
- Modify: `tests/test_helm_instance_worker_isolation.py`
- Modify: `tests/test_steward_duties.py` (or add focused test next to existing steward/room tests)

**Interfaces:**
- Consumes: Hosted instances auto-joining `#lobby` via Tuwunel and `room_defaults.join_policy: invite`.
- Produces:
  - Hosted seed `default-config.yaml` with `rooms.lobby` (`join_policy: public, listed: false, invite_users: []`) and invite-only `rooms.personal`.
  - Idempotent initContainer `migrate-hosted-personal-room` in `deployment-mindroom.yaml` (marker `${STORAGE}/.hosted-personal-room-private-v1`).
  - `RoomSetup` / `StewardDuties` helper `invite_configured_user_to_managed_rooms(user_id)` triggered when `self._is_owner` observes a human joining a managed room.

- [ ] **Step 1: Write failing Helm migration & runtime join-invite tests**
  - In `tests/test_helm_instance_worker_isolation.py`: verify `migrate-hosted-personal-room` initContainer renders, and execute its Python migration snippet against a temp PVC `config.yaml` containing `room_defaults.join_policy: public` + custom rooms to verify `room_defaults.join_policy` flips to `invite`, `rooms.lobby` is added, custom rooms are preserved, and a second run is a no-op.
  - In `tests/test_steward_duties.py`: verify that when the owner account observes a configured `invite_users` human join `#lobby`, it invites them to `#personal` and the root Space (and skips users not in `invite_users` or already joined/invited/banned).

- [ ] **Step 2: Run tests to verify failure**

- [ ] **Step 3: Implement `scripts/sync_config.py`, regenerate `default-config.yaml`, add initContainer to `deployment-mindroom.yaml`, and add owner join-invite hook in `orchestration/rooms.py` + `steward_duties.py`**

- [ ] **Step 4: Run targeted backend + Helm + `ruff` + `tach` checks**
  Run `tests/test_helm_instance_worker_isolation.py`, `tests/test_model_defaults.py`, `tests/test_foreign_homeserver_authorities.py`, `tests/test_steward_duties.py`, `helm lint cluster/k8s/instance`, `ruff check`, `tach check`.

- [ ] **Step 5: Commit Task 3**

---

### Task 4: Platform Frontend UI, Auth Redirect Preservation, Generated Types & Docs

**Files:**
- Modify: `saas-platform/platform-frontend/src/lib/api.generated.ts` (regenerated via `bun run generate:api`)
- Modify: `saas-platform/platform-frontend/src/lib/api.ts`
- Modify: `saas-platform/platform-frontend/src/lib/pricing-config.ts`
- Modify: `saas-platform/platform-frontend/src/app/auth/login/page.tsx`
- Modify: `saas-platform/platform-frontend/src/app/auth/signup/page.tsx`
- Create: `saas-platform/platform-frontend/src/components/dashboard/MembersCard.tsx`
- Create: `saas-platform/platform-frontend/src/components/dashboard/SharedWorkspacesCard.tsx`
- Modify: `saas-platform/platform-frontend/src/app/dashboard/instance/page.tsx`
- Modify: `saas-platform/platform-frontend/src/app/dashboard/page.tsx`
- Modify: `saas-platform/platform-frontend/src/app/page.tsx`
- Create: `saas-platform/platform-frontend/src/components/dashboard/__tests__/MembersCard.test.tsx`
- Create: `saas-platform/platform-frontend/src/components/dashboard/__tests__/SharedWorkspacesCard.test.tsx`
- Modify: `saas-platform/platform-frontend/src/app/auth/signup/__tests__/page.test.tsx`
- Modify: `docs/deployment/saas-platform.md`
- Modify: `docs/support.md`

**Interfaces:**
- Consumes: Task 2 OpenAPI schema (`openapi.json`) and new `/my/instances/{id}/members` + `/my/memberships` endpoints.
- Produces: Complete owner member management UI, invitee Shared Workspaces dashboard view, fixed Login↔Sign Up `redirect_to` propagation, updated pricing copy, and documentation.

- [ ] **Step 1: Regenerate `src/lib/api.generated.ts` from `openapi.json`**
  Run `cd saas-platform/platform-frontend && bun install && bun run generate:api && bun run check:api`.

- [ ] **Step 2: Write failing Jest tests for `MembersCard`, `SharedWorkspacesCard`, and `LoginPage`/`SignupPage` `redirect_to` propagation**

- [ ] **Step 3: Implement `api.ts`, `pricing-config.ts`, `login/page.tsx`, `signup/page.tsx`, `MembersCard.tsx`, `SharedWorkspacesCard.tsx`, `dashboard/instance/page.tsx`, `dashboard/page.tsx`, `page.tsx`, and docs**

- [ ] **Step 4: Run Jest suite, `bun run check:api`, `bun run build`, and capture UI screenshots (placeholder data)**

- [ ] **Step 5: Commit Task 4**
