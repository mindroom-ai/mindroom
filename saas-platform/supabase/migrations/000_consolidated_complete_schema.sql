-- MindRoom SaaS Platform - Complete Consolidated Schema
-- This single migration file contains all schema definitions and security fixes
-- Use this for fresh installations or complete resets
--
-- IMPORTANT: Service role keys automatically bypass RLS - no policies needed for them!
-- Date: 2025-09-16
-- Consolidates: 000_complete_schema + all security fixes + soft delete

-- ============================================================================
-- EXTENSIONS
-- ============================================================================
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Global sequence for numeric instance IDs
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_class WHERE relkind = 'S' AND relname = 'instance_id_seq'
    ) THEN
        CREATE SEQUENCE instance_id_seq START 1;
    END IF;
END$$;

-- ============================================================================
-- FUNCTION PRIVILEGES
-- ============================================================================
-- PostgreSQL grants EXECUTE on new functions to PUBLIC, Supabase also grants it
-- on new public functions to anon and authenticated, and PostgREST exposes every
-- executable public function as /rest/v1/rpc/<name>. Functions created by this
-- role are not executable by PUBLIC, anon, or authenticated unless a GRANT below
-- allows it.
ALTER DEFAULT PRIVILEGES REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC;
ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE EXECUTE ON FUNCTIONS FROM anon, authenticated;

-- ============================================================================
-- ACCOUNTS TABLE (Linked to auth.users)
-- ============================================================================
-- The accounts.id is the SAME as auth.users.id for perfect linking
CREATE TABLE accounts (
    id UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    email TEXT UNIQUE NOT NULL,
    full_name TEXT,
    company_name TEXT,
    stripe_customer_id TEXT UNIQUE,
    tier TEXT DEFAULT 'free' CHECK (tier <> ''),
    is_admin BOOLEAN DEFAULT FALSE,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'suspended', 'deleted', 'pending_verification')),

    -- Soft delete support (GDPR compliance)
    deleted_at TIMESTAMPTZ NULL,
    deletion_reason TEXT NULL,
    deletion_requested_by UUID NULL,
    deletion_requested_at TIMESTAMPTZ NULL,
    hard_delete_started_at TIMESTAMPTZ NULL, -- Set once cleanup claims the account; it can no longer be restored

    -- Consent tracking (GDPR)
    consent_marketing BOOLEAN DEFAULT FALSE,
    consent_analytics BOOLEAN DEFAULT FALSE,
    consent_updated_at TIMESTAMPTZ NULL,

    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_accounts_email ON accounts(email);
CREATE INDEX idx_accounts_stripe_customer_id ON accounts(stripe_customer_id);
CREATE INDEX idx_accounts_is_admin ON accounts(is_admin) WHERE is_admin = TRUE;
CREATE INDEX idx_accounts_status ON accounts(status);
CREATE INDEX idx_accounts_tier ON accounts(tier);
CREATE INDEX idx_accounts_deleted_at ON accounts(deleted_at);

-- ============================================================================
-- SUBSCRIPTIONS TABLE
-- ============================================================================
CREATE TABLE subscriptions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    account_id UUID NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    subscription_id TEXT UNIQUE, -- External subscription ID (e.g., from Stripe)
    stripe_subscription_id TEXT UNIQUE,
    stripe_price_id TEXT,
    tier TEXT NOT NULL DEFAULT 'free' CHECK (tier <> ''),
    billing_cycle TEXT CHECK (billing_cycle IN ('monthly', 'yearly')), -- Billing cycle of stripe_price_id
    price_cents INTEGER, -- Amount stripe_price_id bills per billing cycle, in US cents
    status TEXT NOT NULL DEFAULT 'trialing' CHECK (status IN ('trialing', 'active', 'cancelled', 'past_due', 'paused', 'incomplete', 'incomplete_expired', 'unpaid')),

    -- Billing periods
    trial_ends_at TIMESTAMPTZ,
    current_period_start TIMESTAMPTZ,
    current_period_end TIMESTAMPTZ,
    cancelled_at TIMESTAMPTZ,

    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_subscriptions_account_id ON subscriptions(account_id);
CREATE INDEX idx_subscriptions_status ON subscriptions(status);
CREATE INDEX idx_subscriptions_subscription_id ON subscriptions(subscription_id);
CREATE INDEX idx_subscriptions_stripe_subscription_id ON subscriptions(stripe_subscription_id);

-- ============================================================================
-- INSTANCES TABLE
-- ============================================================================
CREATE TABLE instances (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    account_id UUID REFERENCES accounts(id) ON DELETE CASCADE,
    subscription_id UUID NOT NULL UNIQUE REFERENCES subscriptions(id) ON DELETE CASCADE, -- One instance per subscription

    -- Instance identification
    instance_id INTEGER UNIQUE NOT NULL DEFAULT nextval('instance_id_seq'), -- Numeric K8s instance id
    subdomain TEXT UNIQUE NOT NULL,   -- Customer subdomain (defaults to instance_id as text)
    name TEXT, -- Display name for the instance

    -- Instance details
    status TEXT NOT NULL DEFAULT 'provisioning' CHECK (status IN ('provisioning', 'running', 'stopped', 'error', 'deprovisioned', 'restarting')),
    tier TEXT DEFAULT 'free', -- Copy of subscription tier for quick access

    -- URLs
    instance_url TEXT, -- Main instance URL
    frontend_url TEXT,
    backend_url TEXT,
    api_url TEXT,
    matrix_url TEXT, -- Synapse Matrix server URL
    matrix_server_url TEXT, -- Alias for compatibility

    -- Non-secret OpenRouter key metadata for included AI budget plans
    openrouter_key_hash TEXT,
    openrouter_key_label TEXT,
    openrouter_key_limit_usd INTEGER,
    openrouter_key_limit_reset TEXT,
    openrouter_key_created_at TIMESTAMPTZ,

    -- Resource limits
    memory_limit_mb INTEGER DEFAULT 512,
    cpu_limit DECIMAL(3,2) DEFAULT 0.5,
    agent_count INTEGER DEFAULT 0,

    -- Configuration
    config JSONB DEFAULT '{}'::jsonb,

    -- Kubernetes sync tracking
    kubernetes_synced_at TIMESTAMPTZ,
    multi_user_ready_at TIMESTAMPTZ NULL,

    -- Subscription lifecycle (set only when an inactive subscription stops the instance)
    lifecycle_stopped_at TIMESTAMPTZ,
    teardown_after TIMESTAMPTZ,
    lifecycle_error TEXT,
    lifecycle_error_at TIMESTAMPTZ,

    -- Lifecycle timestamps
    deprovisioned_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_instances_account_id ON instances(account_id);
CREATE INDEX idx_instances_status ON instances(status);
CREATE INDEX idx_instances_subdomain ON instances(subdomain);
CREATE INDEX idx_instances_instance_id ON instances(instance_id);
CREATE INDEX idx_instances_kubernetes_synced_at ON instances(kubernetes_synced_at);

-- ============================================================================
-- INSTANCE MEMBERS TABLE (service role only)
-- ============================================================================
CREATE TABLE instance_members (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    instance_id INTEGER NOT NULL REFERENCES instances(instance_id) ON DELETE CASCADE,
    account_id UUID NULL REFERENCES accounts(id) ON DELETE SET NULL,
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

CREATE UNIQUE INDEX idx_instance_members_active_email
    ON instance_members (instance_id, lower(invited_email)) WHERE status IN ('invited', 'active');
CREATE UNIQUE INDEX idx_instance_members_active_account
    ON instance_members (instance_id, account_id) WHERE account_id IS NOT NULL AND status IN ('invited', 'active');
CREATE UNIQUE INDEX idx_instance_members_single_owner
    ON instance_members (instance_id) WHERE role = 'owner' AND status = 'active';
CREATE INDEX idx_instance_members_account_id ON instance_members (account_id);
CREATE INDEX idx_instance_members_lower_email ON instance_members (lower(invited_email));

-- ============================================================================
-- PAYMENTS TABLE (with tenant isolation)
-- ============================================================================
CREATE TABLE payments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    account_id UUID REFERENCES accounts(id) ON DELETE SET NULL, -- For tenant isolation; kept after account deletion
    invoice_id TEXT UNIQUE,
    subscription_id TEXT,
    customer_id TEXT,
    amount DECIMAL(10,2),
    currency TEXT DEFAULT 'USD',
    status TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_payments_subscription_id ON payments(subscription_id);
CREATE INDEX idx_payments_customer_id ON payments(customer_id);
CREATE INDEX idx_payments_account_id ON payments(account_id);

-- ============================================================================
-- WEBHOOK EVENTS TABLE (with tenant isolation)
-- ============================================================================
CREATE TABLE webhook_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    account_id UUID REFERENCES accounts(id) ON DELETE SET NULL, -- For tenant isolation; kept after account deletion
    stripe_event_id TEXT UNIQUE NOT NULL,
    event_type TEXT NOT NULL,
    payload JSONB NOT NULL,
    processed_at TIMESTAMPTZ,
    error TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_webhook_events_stripe_event_id ON webhook_events(stripe_event_id);
CREATE INDEX idx_webhook_events_processed_at ON webhook_events(processed_at);
CREATE INDEX idx_webhook_events_account_id ON webhook_events(account_id);

-- ============================================================================
-- AUDIT LOGS TABLE
-- ============================================================================
CREATE TABLE audit_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    account_id UUID REFERENCES accounts(id) ON DELETE SET NULL,
    action TEXT NOT NULL,
    resource_type TEXT,
    resource_id TEXT,
    details JSONB DEFAULT '{}'::jsonb,
    ip_address INET,
    success BOOLEAN DEFAULT true,
    error_message TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_audit_logs_account_id ON audit_logs(account_id);
CREATE INDEX idx_audit_logs_created_at ON audit_logs(created_at DESC);
CREATE INDEX idx_audit_logs_action ON audit_logs(action);

-- ============================================================================
-- USAGE TABLE (for tracking)
-- ============================================================================
CREATE TABLE usage (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    subscription_id UUID REFERENCES subscriptions(id) ON DELETE CASCADE,
    instance_id INTEGER,
    metric_type TEXT NOT NULL,
    value DECIMAL(20,2) NOT NULL,
    unit TEXT,
    metadata JSONB DEFAULT '{}'::jsonb,
    recorded_at TIMESTAMPTZ DEFAULT NOW(),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_usage_subscription_id ON usage(subscription_id);
CREATE INDEX idx_usage_instance_id ON usage(instance_id);
CREATE INDEX idx_usage_recorded_at ON usage(recorded_at DESC);

-- ============================================================================
-- CLEANUP RUNS TABLE (nightly cleanup job results, service role only)
-- ============================================================================
CREATE TABLE cleanup_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ NOT NULL,
    ok BOOLEAN NOT NULL,
    summary JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- ============================================================================
-- UPDATE TRIGGERS
-- ============================================================================
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER update_accounts_updated_at BEFORE UPDATE ON accounts
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_subscriptions_updated_at BEFORE UPDATE ON subscriptions
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_instances_updated_at BEFORE UPDATE ON instances
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_instance_members_updated_at BEFORE UPDATE ON instance_members
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- Keep the Matrix localpart of every joined member reserved, without retaining the deleted account's email.
CREATE OR REPLACE FUNCTION scrub_deleted_account_instance_members()
RETURNS TRIGGER LANGUAGE plpgsql SECURITY DEFINER SET search_path = public AS $$
DECLARE v_confirmed_email TEXT;
BEGIN
    SELECT email INTO v_confirmed_email FROM auth.users WHERE id = OLD.id AND email_confirmed_at IS NOT NULL;
    IF v_confirmed_email IS NOT NULL AND v_confirmed_email <> '' THEN
        DELETE FROM public.instance_members
            WHERE account_id IS NULL AND joined_at IS NULL AND lower(invited_email) = lower(v_confirmed_email);
    END IF;
    IF TG_TABLE_SCHEMA = 'auth' THEN
        RETURN OLD;  -- Bound memberships are scrubbed by the accounts trigger on cascade.
    END IF;
    DELETE FROM public.instance_members WHERE account_id = OLD.id AND joined_at IS NULL;
    UPDATE public.instance_members SET account_id = NULL, invited_email = '', status = 'revoked',
        revoked_at = COALESCE(revoked_at, NOW()), updated_at = NOW()
        WHERE account_id = OLD.id AND joined_at IS NOT NULL;
    RETURN OLD;
END;
$$;

REVOKE EXECUTE ON FUNCTION scrub_deleted_account_instance_members() FROM PUBLIC, anon, authenticated;
CREATE TRIGGER scrub_deleted_account_instance_members BEFORE DELETE ON accounts
    FOR EACH ROW EXECUTE FUNCTION scrub_deleted_account_instance_members();
-- A cascaded accounts deletion runs after the auth row is no longer visible.
CREATE TRIGGER scrub_deleted_account_instance_members BEFORE DELETE ON auth.users
    FOR EACH ROW EXECUTE FUNCTION scrub_deleted_account_instance_members();

-- Serialize operations that can increase occupied or active seats across API workers.
-- The API supplies the price config's cap; verify that it still applies to the current tier.
CREATE OR REPLACE FUNCTION write_instance_member(
    p_instance_id INTEGER, p_tier TEXT, p_max_members INTEGER, p_member JSONB,
    p_expected_at TIMESTAMPTZ DEFAULT NULL
) RETURNS SETOF instance_members
LANGUAGE plpgsql SET search_path = public AS $$
DECLARE
    member instance_members := jsonb_populate_record(NULL::instance_members, p_member);
    claiming BOOLEAN := member.id IS NOT NULL;
    email TEXT := lower(btrim(member.invited_email));
    pending instance_members;
    prior instance_members;
BEGIN
    IF NULLIF(email, '') IS NULL OR (claiming AND member.account_id IS NULL) THEN
        RETURN;
    END IF;

    PERFORM 1 FROM instances i JOIN subscriptions s ON s.id = i.subscription_id
        WHERE i.instance_id = p_instance_id AND i.multi_user_ready_at IS NOT NULL AND s.tier = p_tier
        FOR NO KEY UPDATE OF i FOR SHARE OF s;
    IF NOT FOUND THEN
        RAISE SQLSTATE 'PT403' USING MESSAGE = 'Workspace readiness or plan changed; please try again.';
    END IF;

    IF claiming THEN
        SELECT m.* INTO pending FROM instance_members m
            WHERE m.instance_id = p_instance_id AND m.id = member.id AND m.role = 'member'
              AND m.status = 'invited' AND m.account_id IS NULL AND m.joined_at IS NULL
              AND m.invited_at = p_expected_at AND lower(m.invited_email) = email
            FOR UPDATE;
        IF NOT FOUND THEN
            RETURN;
        END IF;
    END IF;

    IF p_max_members IS NOT NULL AND (
        SELECT count(*) FROM instance_members
        WHERE instance_id = p_instance_id AND (status = 'active' OR (NOT claiming AND status = 'invited'))
    ) >= p_max_members THEN
        RAISE SQLSTATE 'PT403' USING MESSAGE = 'This workspace has reached its plan seat limit.';
    END IF;

    IF NOT claiming THEN
        RETURN QUERY INSERT INTO instance_members (instance_id, invited_email, matrix_localpart, role, status, invited_by)
            VALUES (p_instance_id, email, member.matrix_localpart, 'member', 'invited', member.invited_by)
            RETURNING *;
        RETURN;
    END IF;

    -- Tuwunel binds the MXID to the account's subject, not to its email address.
    SELECT m.* INTO prior FROM instance_members m
        WHERE m.instance_id = p_instance_id AND m.role = 'member' AND m.status = 'revoked'
          AND m.account_id = member.account_id AND m.joined_at IS NOT NULL
        ORDER BY m.joined_at, m.id LIMIT 1 FOR UPDATE;
    IF FOUND THEN
        DELETE FROM instance_members WHERE id = pending.id;
        RETURN QUERY UPDATE instance_members m SET status = 'active', invited_email = email,
            revoked_at = NULL, updated_at = NOW() WHERE m.id = prior.id RETURNING m.*;
    ELSE
        RETURN QUERY UPDATE instance_members m SET account_id = member.account_id, status = 'active',
            joined_at = NOW() WHERE m.id = pending.id RETURNING m.*;
    END IF;
END;
$$;

REVOKE ALL ON FUNCTION write_instance_member FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION write_instance_member TO service_role;

-- Subdomain default trigger to mirror numeric instance_id
CREATE OR REPLACE FUNCTION set_subdomain_from_instance_id()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW.subdomain IS NULL OR NEW.subdomain = '' THEN
        NEW.subdomain := NEW.instance_id::text;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_set_subdomain_from_instance_id
BEFORE INSERT ON instances
FOR EACH ROW EXECUTE FUNCTION set_subdomain_from_instance_id();

-- ============================================================================
-- HELPER FUNCTIONS
-- ============================================================================

-- Function to automatically create an account record when a new user signs up
CREATE OR REPLACE FUNCTION handle_new_user()
RETURNS TRIGGER AS $$
BEGIN
    INSERT INTO public.accounts (id, email, full_name, tier)
    VALUES (
        NEW.id,
        NEW.email,
        COALESCE(NEW.raw_user_meta_data->>'full_name', ''),
        'free'
    );
    RETURN NEW;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

-- Trigger that fires when a new user is created in auth.users
CREATE TRIGGER on_auth_user_created
    AFTER INSERT ON auth.users
    FOR EACH ROW EXECUTE FUNCTION handle_new_user();

-- Function to check if current user is an active admin
CREATE OR REPLACE FUNCTION is_admin()
RETURNS BOOLEAN AS $$
BEGIN
    RETURN EXISTS (
        SELECT 1 FROM accounts
        WHERE id = auth.uid()
        AND is_admin = TRUE
        AND status = 'active'
        AND deleted_at IS NULL
    );
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

-- Function to get current account_id
CREATE OR REPLACE FUNCTION get_current_account_id()
RETURNS UUID AS $$
BEGIN
    RETURN auth.uid();
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

-- ============================================================================
-- SOFT DELETE FUNCTIONS (GDPR Compliance)
-- ============================================================================

-- Soft delete function for accounts.
-- Only the account changes: the backend cancels Stripe billing and the instance lifecycle stops the
-- account's instances, so subscription status keeps coming from Stripe alone.
CREATE OR REPLACE FUNCTION soft_delete_account(
    target_account_id UUID,
    reason TEXT DEFAULT 'user_request',
    requested_by UUID DEFAULT NULL
) RETURNS VOID AS $$
BEGIN
    -- Mark account as deleted
    UPDATE accounts
    SET
        deleted_at = NOW(),
        deletion_reason = reason,
        deletion_requested_by = COALESCE(requested_by, target_account_id),
        deletion_requested_at = NOW(),
        -- A suspension outlives the deletion request, so restoring the account cannot lift it.
        status = CASE WHEN status = 'suspended' THEN status ELSE 'deleted' END,
        updated_at = NOW()
    WHERE id = target_account_id
    AND deleted_at IS NULL;

    -- Log the deletion
    INSERT INTO audit_logs (account_id, action, resource_type, resource_id, details, success)
    VALUES (
        target_account_id,
        'gdpr_deletion_scheduled',
        'account',
        target_account_id::text,
        jsonb_build_object(
            'reason', reason,
            'requested_by', COALESCE(requested_by, target_account_id)
        ),
        TRUE
    );
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

-- Restore function (for accidental deletions within the 7-day grace period); returns whether it restored.
-- Only the account changes; held instances resume through the instance lifecycle while their subscription is entitled.
CREATE OR REPLACE FUNCTION restore_account(
    target_account_id UUID
) RETURNS BOOLEAN AS $$
BEGIN
    -- Restore account
    UPDATE accounts
    SET
        deleted_at = NULL,
        deletion_reason = NULL,
        deletion_requested_by = NULL,
        deletion_requested_at = NULL,
        status = 'active',
        updated_at = NOW()
    WHERE id = target_account_id
    AND deleted_at IS NOT NULL
    -- Only what soft delete set is undone; a suspended account stays suspended and pending deletion.
    AND status = 'deleted'
    -- After the grace period, cleanup may already have uninstalled everything the account ran.
    AND deleted_at > NOW() - INTERVAL '7 days'
    AND hard_delete_started_at IS NULL;

    IF NOT FOUND THEN
        RETURN FALSE;
    END IF;

    -- Audit log entry
    INSERT INTO audit_logs (account_id, action, resource_type, resource_id, details, success)
    VALUES (
        target_account_id,
        'gdpr_deletion_cancelled',
        'account',
        target_account_id::text,
        jsonb_build_object('status', 'restored'),
        TRUE
    );
    RETURN TRUE;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

-- Claim an account whose grace period ended for teardown, using the database clock like restore_account.
-- A claimed account can no longer be restored, and it stays claimed so a failed teardown is simply retried.
CREATE OR REPLACE FUNCTION claim_account_hard_delete(
    target_account_id UUID
) RETURNS BOOLEAN AS $$
BEGIN
    UPDATE accounts
    SET hard_delete_started_at = COALESCE(hard_delete_started_at, NOW())
    WHERE id = target_account_id
    AND deleted_at IS NOT NULL
    AND deleted_at <= NOW() - INTERVAL '7 days';
    RETURN FOUND;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

-- Hard delete function (for permanent deletion after grace period)
CREATE OR REPLACE FUNCTION hard_delete_account(
    target_account_id UUID
) RETURNS VOID AS $$
BEGIN
    -- Only an account cleanup claimed is deleted, so a restored account keeps its rows.
    IF NOT EXISTS (
        SELECT 1 FROM accounts WHERE id = target_account_id AND hard_delete_started_at IS NOT NULL
    ) THEN
        RETURN;
    END IF;

    -- Delete related data (cascade will handle most)
    DELETE FROM instances WHERE account_id = target_account_id;
    DELETE FROM subscriptions WHERE account_id = target_account_id;
    DELETE FROM audit_logs WHERE account_id = target_account_id;

    -- The accounts row goes last, with its auth user (ON DELETE CASCADE), which the backend deletes through the
    -- Supabase admin API; until then the claimed row is what lets the next cleanup run finish the deletion.

    -- Audit entry for hard delete (system action), once per account, however often a failed deletion is retried.
    IF NOT EXISTS (
        SELECT 1 FROM audit_logs
        WHERE action = 'gdpr_account_hard_deleted' AND resource_id = target_account_id::text
    ) THEN
        INSERT INTO audit_logs (action, resource_type, resource_id, details, success)
        VALUES (
            'gdpr_account_hard_deleted',
            'account',
            target_account_id::text,
            jsonb_build_object('source', 'hard_delete_account'),
            TRUE
        );
    END IF;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

-- ============================================================================
-- ROW LEVEL SECURITY (RLS)
-- ============================================================================

-- Enable RLS on all tables
ALTER TABLE accounts ENABLE ROW LEVEL SECURITY;
ALTER TABLE subscriptions ENABLE ROW LEVEL SECURITY;
ALTER TABLE instances ENABLE ROW LEVEL SECURITY;
ALTER TABLE instance_members ENABLE ROW LEVEL SECURITY;
ALTER TABLE payments ENABLE ROW LEVEL SECURITY;
ALTER TABLE webhook_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE audit_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE usage ENABLE ROW LEVEL SECURITY;
ALTER TABLE cleanup_runs ENABLE ROW LEVEL SECURITY;

-- ============================================================================
-- RLS POLICIES
-- ============================================================================

-- Accounts table policies
CREATE POLICY "Users can view own active account" ON accounts
    FOR SELECT USING (auth.uid() = id AND deleted_at IS NULL);

CREATE POLICY "Users can update own account" ON accounts
    FOR UPDATE USING (auth.uid() = id AND deleted_at IS NULL)
    WITH CHECK (auth.uid() = id AND deleted_at IS NULL);

CREATE POLICY "Service role bypass" ON accounts
    FOR ALL USING (auth.jwt()->>'role' = 'service_role');

-- Subscriptions table policies
CREATE POLICY "Users can view own subscriptions" ON subscriptions
    FOR SELECT USING (account_id = auth.uid() OR is_admin());

-- Instances table policies
CREATE POLICY "Users can view own instances" ON instances
    FOR SELECT USING (
        account_id = auth.uid() OR
        subscription_id IN (SELECT id FROM subscriptions WHERE account_id = auth.uid()) OR
        is_admin()
    );

-- Payments table policies (with account_id for better isolation)
CREATE POLICY "Users can view own payments" ON payments
    FOR SELECT USING (
        account_id = auth.uid() OR
        is_admin()
    );

-- Webhook events - users can view their own
CREATE POLICY "Users can view own webhook events" ON webhook_events
    FOR SELECT USING (
        account_id = auth.uid() OR
        is_admin()
    );

-- Audit logs - only admins can view
CREATE POLICY "Only admins can view audit logs" ON audit_logs
    FOR SELECT USING (is_admin());

-- Usage table - users can view their own
CREATE POLICY "Users can view own usage data" ON usage
    FOR SELECT USING (
        subscription_id IN (SELECT id FROM subscriptions WHERE account_id = auth.uid()) OR
        is_admin()
    );

-- ============================================================================
-- ADMIN POLICIES
-- ============================================================================

-- Admins can update all accounts
CREATE POLICY "Admins can update all accounts" ON accounts
    FOR UPDATE USING (is_admin())
    WITH CHECK (is_admin());

-- Admins can manage subscriptions
CREATE POLICY "Admins can update subscriptions" ON subscriptions
    FOR UPDATE USING (is_admin())
    WITH CHECK (is_admin());

CREATE POLICY "Admins can insert subscriptions" ON subscriptions
    FOR INSERT WITH CHECK (is_admin() OR auth.jwt()->>'role' = 'service_role');

CREATE POLICY "Admins can delete subscriptions" ON subscriptions
    FOR DELETE USING (is_admin());

-- Admins can manage instances
CREATE POLICY "Admins can update instances" ON instances
    FOR UPDATE USING (is_admin())
    WITH CHECK (is_admin());

CREATE POLICY "Admins can insert instances" ON instances
    FOR INSERT WITH CHECK (is_admin() OR auth.jwt()->>'role' = 'service_role');

CREATE POLICY "Admins can delete instances" ON instances
    FOR DELETE USING (is_admin());

-- Admins can manage all payments
CREATE POLICY "Admins can manage all payments" ON payments
    FOR ALL USING (is_admin())
    WITH CHECK (is_admin());

-- Admins can manage all webhook events
CREATE POLICY "Admins can manage all webhook events" ON webhook_events
    FOR ALL USING (is_admin())
    WITH CHECK (is_admin());

-- RLS policies call is_admin() as the querying role.
GRANT EXECUTE ON FUNCTION is_admin() TO anon, authenticated;
GRANT EXECUTE ON FUNCTION soft_delete_account TO service_role;
GRANT EXECUTE ON FUNCTION restore_account TO service_role;
GRANT EXECUTE ON FUNCTION claim_account_hard_delete TO service_role;
GRANT EXECUTE ON FUNCTION hard_delete_account TO service_role;

GRANT ALL ON TABLE accounts TO service_role;
GRANT ALL ON TABLE subscriptions TO service_role;
GRANT ALL ON TABLE instances TO service_role;
REVOKE ALL ON TABLE instance_members FROM PUBLIC, anon, authenticated;
GRANT ALL ON TABLE instance_members TO service_role;
GRANT ALL ON TABLE payments TO service_role;
GRANT ALL ON TABLE webhook_events TO service_role;
GRANT ALL ON TABLE audit_logs TO service_role;
GRANT ALL ON TABLE usage TO service_role;
GRANT ALL ON TABLE cleanup_runs TO service_role;
REVOKE ALL ON TABLE cleanup_runs FROM PUBLIC, anon, authenticated;

-- Grant sequence permissions (required for instance_id generation)
-- Only USAGE is required for nextval(), SELECT allows currval()
GRANT USAGE, SELECT ON SEQUENCE instance_id_seq TO authenticated;
GRANT USAGE ON SEQUENCE instance_id_seq TO anon;  -- anon doesn't need UPDATE
GRANT USAGE, SELECT, UPDATE ON SEQUENCE instance_id_seq TO service_role;  -- service role needs full access

REVOKE INSERT, UPDATE ON TABLE accounts FROM authenticated;
GRANT SELECT ON TABLE accounts TO authenticated;
GRANT UPDATE (full_name, company_name, consent_marketing, consent_analytics, consent_updated_at) ON TABLE accounts TO authenticated;
GRANT SELECT, INSERT, UPDATE ON TABLE subscriptions TO authenticated;
GRANT SELECT, INSERT, UPDATE ON TABLE instances TO authenticated;

GRANT SELECT ON TABLE accounts TO anon;
GRANT SELECT ON TABLE subscriptions TO anon;
GRANT SELECT ON TABLE instances TO anon;
GRANT SELECT ON TABLE payments TO anon;
GRANT SELECT ON TABLE webhook_events TO anon;

-- ============================================================================
-- COMMENTS
-- ============================================================================

COMMENT ON TABLE payments IS
'Stores payment records from Stripe. Tenant-isolated via account_id and RLS policies.';

COMMENT ON COLUMN payments.account_id IS
'Account ID for tenant isolation. Required for all new payment records to ensure financial data segregation.';

COMMENT ON TABLE webhook_events IS
'Stores Stripe webhook events. Service role can insert/update. Users can only view their own events via RLS.';

COMMENT ON TABLE cleanup_runs IS
'Nightly cleanup job results (retention tasks and instance lifecycle). Service role only.';

COMMENT ON COLUMN webhook_events.account_id IS
'Account ID for tenant isolation. Required for all new webhook events to ensure proper data segregation.';

-- ============================================================================
-- END OF SCHEMA
-- ============================================================================
