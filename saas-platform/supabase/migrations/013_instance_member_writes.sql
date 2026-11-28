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

    IF p_max_members IS NOT NULL AND (
        SELECT count(*) FROM instance_members
        WHERE instance_id = p_instance_id AND (status = 'active' OR (NOT claiming AND status = 'invited'))
    ) >= p_max_members THEN
        RAISE SQLSTATE 'PT403' USING MESSAGE = 'This workspace has reached its plan seat limit.';
    END IF;

    IF NOT claiming THEN
        -- Re-invite by the address that was invited, never by the bound account's current email.
        SELECT m.* INTO prior FROM instance_members m
            WHERE m.instance_id = p_instance_id AND m.role = 'member' AND m.status = 'revoked'
              AND lower(m.invited_email) = email
            ORDER BY m.revoked_at DESC NULLS LAST, m.id LIMIT 1 FOR UPDATE;
        IF FOUND THEN
            RETURN QUERY UPDATE instance_members m SET invited_email = email, status = 'invited',
                invited_at = NOW(), revoked_at = NULL WHERE m.id = prior.id RETURNING m.*;
        ELSE
            RETURN QUERY INSERT INTO instance_members (instance_id, invited_email, matrix_localpart, role, status, invited_by)
                VALUES (p_instance_id, email, member.matrix_localpart, 'member', 'invited', member.invited_by)
                RETURNING *;
        END IF;
        RETURN;
    END IF;

    SELECT m.* INTO prior FROM instance_members m
        WHERE m.instance_id = p_instance_id AND m.id = member.id AND m.role = 'member'
          AND m.status = 'invited' AND m.invited_at = p_expected_at AND lower(btrim(m.invited_email)) = email
        FOR UPDATE;
    IF NOT FOUND THEN
        RETURN;
    END IF;
    IF prior.account_id IS NULL OR prior.account_id = member.account_id THEN
        RETURN QUERY UPDATE instance_members m SET account_id = member.account_id, status = 'active',
            joined_at = COALESCE(m.joined_at, NOW()) WHERE m.id = prior.id RETURNING m.*;
    ELSIF member.matrix_localpart IS NOT NULL THEN
        -- The email changed hands. Keep the old identity frozen and transfer only the seat.
        UPDATE instance_members SET status = 'revoked', revoked_at = NOW() WHERE id = prior.id;
        RETURN QUERY INSERT INTO instance_members (
            instance_id, account_id, invited_email, matrix_localpart, role, status, invited_by, invited_at, joined_at
        ) VALUES (
            p_instance_id, member.account_id, email, member.matrix_localpart, 'member', 'active',
            prior.invited_by, prior.invited_at, NOW()
        ) RETURNING *;
    END IF;
END;
$$;

REVOKE ALL ON FUNCTION write_instance_member FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION write_instance_member TO service_role;
