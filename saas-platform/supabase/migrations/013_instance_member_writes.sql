-- Serialize operations that can increase occupied or active seats across API workers.
-- The API supplies the price config's cap; verify that it still applies to the current tier.
CREATE OR REPLACE FUNCTION write_instance_member(
    p_instance_id INTEGER, p_tier TEXT, p_max_members INTEGER, p_member JSONB,
    p_expected_at TIMESTAMPTZ DEFAULT NULL
) RETURNS SETOF instance_members
LANGUAGE plpgsql SET search_path = public AS $$
DECLARE
    member instance_members := jsonb_populate_record(NULL::instance_members, p_member);
    claiming BOOLEAN := member.id IS NOT NULL AND member.account_id IS NOT NULL;
BEGIN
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

    IF member.id IS NULL THEN
        RETURN QUERY INSERT INTO instance_members (instance_id, invited_email, matrix_localpart, role, status, invited_by)
            VALUES (p_instance_id, member.invited_email, member.matrix_localpart, 'member', 'invited', member.invited_by)
            RETURNING *;
    ELSIF claiming THEN
        RETURN QUERY UPDATE instance_members m SET account_id = member.account_id, status = 'active', joined_at = NOW()
            WHERE m.instance_id = p_instance_id AND m.id = member.id AND m.role = 'member'
              AND m.status = 'invited' AND m.invited_at = p_expected_at
              AND (m.account_id IS NULL OR m.account_id = member.account_id)
            RETURNING m.*;
    ELSE
        RETURN QUERY UPDATE instance_members m SET invited_email = member.invited_email, invited_at = NOW(),
            status = CASE WHEN m.account_id IS NULL THEN 'invited' ELSE 'active' END, revoked_at = NULL
            WHERE m.instance_id = p_instance_id AND m.id = member.id AND m.role = 'member'
              AND m.status = 'revoked' AND m.revoked_at = p_expected_at
            RETURNING m.*;
    END IF;
END;
$$;

REVOKE ALL ON FUNCTION write_instance_member FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION write_instance_member TO service_role;
