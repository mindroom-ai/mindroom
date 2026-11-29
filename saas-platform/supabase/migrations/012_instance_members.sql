-- Hosted Matrix identities and data-driven subscription tiers.
ALTER TABLE accounts
    DROP CONSTRAINT IF EXISTS accounts_tier_check,
    ADD CONSTRAINT accounts_tier_check CHECK (tier <> '');
ALTER TABLE subscriptions
    DROP CONSTRAINT IF EXISTS subscriptions_tier_check,
    ADD CONSTRAINT subscriptions_tier_check CHECK (tier <> '');
ALTER TABLE instances ADD COLUMN IF NOT EXISTS multi_user_ready_at TIMESTAMPTZ NULL;

CREATE TABLE IF NOT EXISTS instance_members (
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

CREATE UNIQUE INDEX IF NOT EXISTS idx_instance_members_active_email
    ON instance_members (instance_id, lower(invited_email)) WHERE status IN ('invited', 'active');
CREATE UNIQUE INDEX IF NOT EXISTS idx_instance_members_active_account
    ON instance_members (instance_id, account_id) WHERE account_id IS NOT NULL AND status IN ('invited', 'active');
CREATE UNIQUE INDEX IF NOT EXISTS idx_instance_members_single_owner
    ON instance_members (instance_id) WHERE role = 'owner' AND status = 'active';
CREATE INDEX IF NOT EXISTS idx_instance_members_account_id ON instance_members (account_id);
CREATE INDEX IF NOT EXISTS idx_instance_members_lower_email ON instance_members (lower(invited_email));

ALTER TABLE instance_members ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE instance_members FROM PUBLIC, anon, authenticated;
GRANT ALL ON TABLE instance_members TO service_role;

DROP TRIGGER IF EXISTS update_instance_members_updated_at ON instance_members;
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
DROP TRIGGER IF EXISTS scrub_deleted_account_instance_members ON accounts;
CREATE TRIGGER scrub_deleted_account_instance_members BEFORE DELETE ON accounts
    FOR EACH ROW EXECUTE FUNCTION scrub_deleted_account_instance_members();
-- A cascaded accounts deletion runs after the auth row is no longer visible.
DROP TRIGGER IF EXISTS scrub_deleted_account_instance_members ON auth.users;
CREATE TRIGGER scrub_deleted_account_instance_members BEFORE DELETE ON auth.users
    FOR EACH ROW EXECUTE FUNCTION scrub_deleted_account_instance_members();
