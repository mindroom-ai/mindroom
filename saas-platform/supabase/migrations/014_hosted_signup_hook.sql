-- Install after 013 on upgrades or after 000 on fresh databases.
-- Activate separately as the Supabase Before User Created hook.
DO $migration$
BEGIN
    CREATE SCHEMA IF NOT EXISTS hosted_signup;
    ALTER SCHEMA hosted_signup OWNER TO postgres;
    REVOKE ALL ON SCHEMA hosted_signup FROM PUBLIC, anon, authenticated, service_role, supabase_auth_admin;
    GRANT USAGE ON SCHEMA hosted_signup TO supabase_auth_admin;

    CREATE OR REPLACE FUNCTION hosted_signup.before_user_created(event JSONB)
    RETURNS JSONB LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog AS $hook$
        SELECT CASE WHEN EXISTS (
            SELECT 1
            FROM public.instance_members AS m
            JOIN public.instances AS i ON i.instance_id = m.instance_id
            JOIN public.accounts AS a ON a.id = i.account_id
            JOIN public.subscriptions AS s ON s.id = i.subscription_id AND s.account_id = a.id
            WHERE jsonb_typeof(event #> '{user,email}') = 'string'
              AND m.invited_email = NULLIF(lower(btrim(event #>> '{user,email}')), '')
              AND m.role = 'member' AND m.status = 'invited'
              AND m.account_id IS NULL AND m.joined_at IS NULL AND m.revoked_at IS NULL
              AND i.multi_user_ready_at IS NOT NULL AND i.status <> 'deprovisioned'
              AND a.status = 'active' AND a.deleted_at IS NULL
              AND s.tier <> 'free'
              AND (s.status IN ('active', 'past_due') OR (s.status = 'trialing' AND s.trial_ends_at > now()))
        ) THEN '{}'::jsonb
          ELSE '{"error":{"http_code":403,"message":"An invitation is required to sign up."}}'::jsonb
        END;
    $hook$;

    ALTER FUNCTION hosted_signup.before_user_created(JSONB) OWNER TO postgres;
    REVOKE ALL ON FUNCTION hosted_signup.before_user_created(JSONB)
        FROM PUBLIC, anon, authenticated, service_role, supabase_auth_admin;
    GRANT EXECUTE ON FUNCTION hosted_signup.before_user_created(JSONB) TO supabase_auth_admin;
END;
$migration$;
