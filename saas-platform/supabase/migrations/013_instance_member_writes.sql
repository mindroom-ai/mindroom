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
