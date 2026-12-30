"""Account SQL migrations, run against a throwaway PostgreSQL with stand-ins for the Supabase `auth` objects.

The tests need the PostgreSQL server binaries (`initdb`, `pg_ctl`, `psql`). They use `POSTGRES_BIN_DIR`, else the
real directory of `initdb` on PATH (following links, which on NixOS keeps its share directory reachable), else
`pg_config --bindir`, else the newest `/usr/lib/postgresql/<version>/bin` (Debian and Ubuntu), and pass
`POSTGRES_SHARE_DIR` to `initdb` when set. Without a working installation they are skipped locally and fail in CI
(`CI` set), so CI can never lose this coverage silently. The server listens only on a Unix socket.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pytest

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "supabase/migrations"
BASELINE = MIGRATIONS_DIR / "000_consolidated_complete_schema.sql"
ACCOUNT_DELETION = MIGRATIONS_DIR / "005_account_deletion.sql"
ONE_INSTANCE = MIGRATIONS_DIR / "007_one_instance_per_subscription.sql"
ACTIVE_ADMIN = MIGRATIONS_DIR / "008_require_active_admin.sql"
DROP_SUBSCRIPTION_LIMITS = MIGRATIONS_DIR / "009_drop_subscription_limits.sql"
DROP_USAGE_METRICS = MIGRATIONS_DIR / "010_drop_usage_metrics.sql"
SUBSCRIPTION_PRICE = MIGRATIONS_DIR / "011_subscription_price.sql"
HOSTED_SIGNUP_HOOK = MIGRATIONS_DIR / "014_hosted_signup_hook.sql"

SUPABASE_STANDINS = """
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN CREATE ROLE anon NOLOGIN; END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN CREATE ROLE authenticated NOLOGIN; END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'service_role') THEN CREATE ROLE service_role NOLOGIN BYPASSRLS; END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'supabase_auth_admin') THEN CREATE ROLE supabase_auth_admin NOLOGIN; END IF;
END $$;
CREATE SCHEMA auth;
CREATE TABLE auth.users (id uuid PRIMARY KEY, email text, email_confirmed_at timestamptz, raw_user_meta_data jsonb DEFAULT '{}');
CREATE FUNCTION auth.uid() RETURNS uuid LANGUAGE sql AS $$ SELECT NULL::uuid $$;
CREATE FUNCTION auth.jwt() RETURNS jsonb LANGUAGE sql AS $$ SELECT '{}'::jsonb $$;
"""

ACCOUNT_A = "00000000-0000-0000-0000-00000000000a"
ACCOUNT_B = "00000000-0000-0000-0000-00000000000b"
ACCOUNT_C = "00000000-0000-0000-0000-00000000000c"

DELETION_LIFECYCLE = f"""
INSERT INTO auth.users (id, email) VALUES ('{ACCOUNT_A}', 'a@example.com'), ('{ACCOUNT_B}', 'b@example.com');
INSERT INTO subscriptions (id, account_id, tier, status, stripe_subscription_id)
    VALUES ('10000000-0000-0000-0000-00000000000a', '{ACCOUNT_A}', 'pro', 'incomplete', 'sub_a');
INSERT INTO instances (account_id, subscription_id, status)
    VALUES ('{ACCOUNT_A}', '10000000-0000-0000-0000-00000000000a', 'running');
INSERT INTO payments (account_id, invoice_id, subscription_id, customer_id, amount)
    VALUES ('{ACCOUNT_A}', 'in_1', 'sub_a', 'cus_a', 200);
INSERT INTO webhook_events (account_id, stripe_event_id, event_type, payload)
    VALUES ('{ACCOUNT_A}', 'evt_1', 'customer.subscription.updated', '{{}}');
DO $$
DECLARE a UUID := '{ACCOUNT_A}'; b UUID := '{ACCOUNT_B}';
BEGIN
    PERFORM soft_delete_account(a, 'gdpr_request', a);
    ASSERT (SELECT status FROM accounts WHERE id = a) = 'deleted', 'soft delete marks the account deleted';
    ASSERT (SELECT status FROM subscriptions WHERE account_id = a) = 'incomplete', 'soft delete keeps subscriptions';
    ASSERT (SELECT status FROM instances WHERE account_id = a) = 'running', 'soft delete keeps instances';
    ASSERT restore_account(a), 'restore within the grace period';
    ASSERT (SELECT status FROM accounts WHERE id = a) = 'active', 'restore reactivates the account';
    ASSERT (SELECT status FROM subscriptions WHERE account_id = a) = 'incomplete', 'restore never activates billing';
    ASSERT NOT restore_account(a), 'nothing to restore';

    UPDATE accounts SET status = 'suspended' WHERE id = b;
    PERFORM soft_delete_account(b);
    ASSERT (SELECT status FROM accounts WHERE id = b) = 'suspended', 'soft delete keeps a suspension';
    ASSERT NOT restore_account(b), 'restore never lifts a suspension';

    PERFORM soft_delete_account(a);
    ASSERT NOT claim_account_hard_delete(a), 'no claim inside the grace period';
    PERFORM hard_delete_account(a);
    ASSERT EXISTS (SELECT 1 FROM instances WHERE account_id = a), 'an unclaimed account keeps its rows';
    UPDATE accounts SET deleted_at = NOW() - INTERVAL '8 days' WHERE id = a;
    ASSERT NOT restore_account(a), 'no restore after the grace period';
    ASSERT claim_account_hard_delete(a), 'claim after the grace period';
    UPDATE accounts SET deleted_at = NOW() WHERE id = a;
    ASSERT NOT restore_account(a), 'no restore once claimed';
    UPDATE accounts SET deleted_at = NOW() - INTERVAL '8 days' WHERE id = a;

    PERFORM hard_delete_account(a);
    ASSERT NOT EXISTS (SELECT 1 FROM instances WHERE account_id = a), 'instances deleted';
    ASSERT NOT EXISTS (SELECT 1 FROM subscriptions WHERE account_id = a), 'subscriptions deleted';
    ASSERT EXISTS (SELECT 1 FROM accounts WHERE id = a), 'the account row waits for its auth user';
    ASSERT (SELECT count(*) FROM audit_logs WHERE action = 'gdpr_account_hard_deleted') = 1, 'one hard-delete record';
    ASSERT claim_account_hard_delete(a), 'a failed auth deletion can be retried';
    PERFORM hard_delete_account(a);
    ASSERT (SELECT count(*) FROM audit_logs WHERE action = 'gdpr_account_hard_deleted') = 1, 'a retry records nothing';

    DELETE FROM auth.users WHERE id = a;  -- What deleting the user through the Supabase admin API does to the row.
    ASSERT NOT EXISTS (SELECT 1 FROM accounts WHERE id = a), 'deleting the auth user removes the account row';
    ASSERT (SELECT account_id FROM payments WHERE invoice_id = 'in_1') IS NULL, 'payment kept without its link';
    ASSERT (SELECT account_id FROM webhook_events WHERE stripe_event_id = 'evt_1') IS NULL, 'event kept without link';

    ASSERT NOT has_function_privilege('anon', 'restore_account(uuid)', 'EXECUTE'), 'anon cannot restore';
    ASSERT NOT has_function_privilege('authenticated', 'claim_account_hard_delete(uuid)', 'EXECUTE'), 'no user claim';
    ASSERT has_function_privilege('service_role', 'claim_account_hard_delete(uuid)', 'EXECUTE'), 'backend claims';
    ASSERT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'instances_subscription_id_key'), 'one instance';
END $$;
"""

# The function before migration 008.
PRE_008_IS_ADMIN = """
CREATE OR REPLACE FUNCTION is_admin() RETURNS BOOLEAN AS $$
BEGIN
    RETURN EXISTS (SELECT 1 FROM accounts WHERE id = auth.uid() AND is_admin = TRUE AND deleted_at IS NULL);
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;
"""

ADMIN_STATUSES = f"""
CREATE OR REPLACE FUNCTION auth.uid() RETURNS uuid LANGUAGE sql AS $$ SELECT '{ACCOUNT_A}'::uuid $$;
INSERT INTO auth.users (id, email) VALUES ('{ACCOUNT_A}', 'admin@example.com');
UPDATE accounts SET is_admin = TRUE WHERE id = '{ACCOUNT_A}';
DO $$
DECLARE a UUID := '{ACCOUNT_A}';
BEGIN
    ASSERT is_admin(), 'an active admin passes';
    UPDATE accounts SET status = 'suspended' WHERE id = a;
    ASSERT NOT is_admin(), 'a suspended admin fails';
    UPDATE accounts SET status = 'pending_verification' WHERE id = a;
    ASSERT NOT is_admin(), 'an admin pending verification fails';
    UPDATE accounts SET status = 'deleted' WHERE id = a;
    ASSERT NOT is_admin(), 'a deleted admin fails';
    ASSERT has_function_privilege('authenticated', 'is_admin()', 'EXECUTE'), 'RLS policies can still call it';
END $$;
"""


@dataclass(frozen=True)
class Postgres:
    """A running throwaway server and the binaries that talk to it."""

    bin_dir: Path
    socket_dir: Path

    def create_database(self, name: str) -> None:
        subprocess.run([self.bin_dir / "createdb", "-h", self.socket_dir, "-U", "postgres", name], check=True)
        self.run(name, SUPABASE_STANDINS)

    def run(self, database: str, sql: str) -> subprocess.CompletedProcess[str]:
        """Run SQL in one psql session that stops at the first error."""
        command = [self.bin_dir / "psql", "-h", self.socket_dir, "-U", "postgres", "-d", database]
        return subprocess.run(
            [*command, "-v", "ON_ERROR_STOP=1", "-q", "-X"], input=sql, capture_output=True, text=True, check=False
        )

    def apply(self, database: str, *migrations: Path) -> subprocess.CompletedProcess[str]:
        return self.run(database, "\n".join(migration.read_text(encoding="utf-8") for migration in migrations))

    def value(self, database: str, sql: str) -> str:
        command = [self.bin_dir / "psql", "-h", self.socket_dir, "-U", "postgres", "-d", database, "-AtX", "-c", sql]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def _bin_dir() -> Path | None:
    if configured := os.environ.get("POSTGRES_BIN_DIR"):
        return Path(configured)
    candidates: list[Path] = []
    if initdb := shutil.which("initdb"):
        candidates.append(Path(initdb).resolve().parent)
    if pg_config := shutil.which("pg_config"):
        bindir = subprocess.run([pg_config, "--bindir"], capture_output=True, text=True, check=False).stdout.strip()
        if bindir:
            candidates.append(Path(bindir))
    versions = [path for path in Path("/usr/lib/postgresql").glob("*/bin") if path.parent.name.isdigit()]
    candidates += sorted(versions, key=lambda path: int(path.parent.name), reverse=True)
    return next((path for path in candidates if (path / "initdb").exists() and (path / "pg_ctl").exists()), None)


def _unavailable(reason: str) -> None:
    """Skip locally, but fail in CI, where the workflow installs PostgreSQL."""
    if os.environ.get("CI"):
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def postgres(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Postgres]:
    bin_dir = _bin_dir()
    if bin_dir is None:
        _unavailable("PostgreSQL server binaries are not installed")
    root = tmp_path_factory.mktemp("postgres")
    data_dir = root / "data"
    share = ["-L", os.environ["POSTGRES_SHARE_DIR"]] if os.environ.get("POSTGRES_SHARE_DIR") else []
    initdb = [bin_dir / "initdb", "-D", data_dir, "-U", "postgres", "--auth=trust", *share]
    initialized = subprocess.run(initdb, capture_output=True, text=True, check=False)
    if initialized.returncode != 0:
        _unavailable(f"initdb failed: {initialized.stderr.strip()[-300:]}")
    options = f"-c listen_addresses='' -c unix_socket_directories={root}"
    pg_ctl = [bin_dir / "pg_ctl", "-D", data_dir, "-w", "-l", root / "log", "-o", options]
    subprocess.run([*pg_ctl, "start"], check=True, capture_output=True)
    try:
        yield Postgres(bin_dir, root)
    finally:
        subprocess.run([bin_dir / "pg_ctl", "-D", data_dir, "-m", "fast", "stop"], check=False, capture_output=True)


def test_account_deletion_lifecycle_on_a_fresh_install(postgres: Postgres) -> None:
    postgres.create_database("fresh")
    assert postgres.apply("fresh", BASELINE).returncode == 0

    result = postgres.run("fresh", DELETION_LIFECYCLE)

    assert result.returncode == 0, result.stderr


def test_every_incremental_migration_reruns_cleanly_on_the_baseline(postgres: Postgres) -> None:
    postgres.create_database("rerun")
    incremental = sorted(path for path in MIGRATIONS_DIR.glob("*.sql") if path != BASELINE)

    applied = postgres.apply("rerun", BASELINE, *incremental, *incremental)

    assert applied.returncode == 0, applied.stderr
    assert postgres.run("rerun", DELETION_LIFECYCLE).returncode == 0


def test_member_writes_enforce_seats_and_keep_rows_private(postgres: Postgres) -> None:
    database = "members"
    postgres.create_database(database)
    applied = postgres.apply(database, BASELINE)
    assert applied.returncode == 0, applied.stderr
    setup = postgres.run(
        database,
        f"""
        INSERT INTO auth.users (id, email) VALUES ('{ACCOUNT_A}', 'owner@example.com'), ('{ACCOUNT_B}', 'b@example.com');
        UPDATE accounts SET tier = 'family' WHERE id = '{ACCOUNT_A}';
        INSERT INTO subscriptions (id, account_id, tier, status)
            VALUES ('10000000-0000-0000-0000-00000000000a', '{ACCOUNT_A}', 'family', 'active');
        INSERT INTO instances (instance_id, account_id, subscription_id, multi_user_ready_at)
            VALUES (42, '{ACCOUNT_A}', '10000000-0000-0000-0000-00000000000a', NOW());
        INSERT INTO instance_members (instance_id, account_id, invited_email, matrix_localpart, role, status)
            VALUES (42, '{ACCOUNT_A}', 'owner@example.com', 'owner', 'owner', 'active');
        DO $$ BEGIN
            ASSERT NOT has_table_privilege('anon', 'instance_members', 'SELECT');
            ASSERT NOT has_table_privilege('authenticated', 'instance_members', 'INSERT');
            ASSERT NOT has_function_privilege(
                'authenticated', 'write_instance_member(integer,text,integer,jsonb,timestamptz)', 'EXECUTE'
            );
        END $$;
    """,
    )
    assert setup.returncode == 0, setup.stderr

    def invite(localpart: str) -> subprocess.CompletedProcess[str]:
        return postgres.run(
            database,
            f"""
            SET ROLE service_role;
            SELECT id FROM write_instance_member(42, 'family', 2,
                '{{"matrix_localpart":"{localpart}","invited_email":"{localpart}@example.com"}}');
        """,
        )

    # Two requests competing for the one open seat cannot both reserve it.
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(invite, ["first", "second"]))
    assert sorted(result.returncode for result in results) == [0, 3], [result.stderr for result in results]
    assert "seat limit" in next(result.stderr for result in results if result.returncode)

    lifecycle = postgres.run(
        database,
        f"""
        DO $$ DECLARE pending instance_members; frozen instance_members; claimed instance_members; BEGIN
            SELECT * INTO STRICT pending FROM instance_members WHERE status = 'invited';
            SELECT * INTO STRICT frozen FROM write_instance_member(
                42, 'family', 2, jsonb_build_object('id', pending.id, 'account_id', '{ACCOUNT_B}',
                    'invited_email', pending.invited_email), pending.invited_at
            );
            ASSERT frozen.status = 'active' AND frozen.joined_at IS NOT NULL;
            UPDATE instance_members SET status = 'revoked', revoked_at = NOW() WHERE id = frozen.id;
            BEGIN
                PERFORM write_instance_member(42, 'family', 2, jsonb_build_object(
                    'invited_email', frozen.invited_email, 'matrix_localpart', frozen.matrix_localpart));
                RAISE EXCEPTION 'an invite cannot reuse a reserved Matrix localpart';
            EXCEPTION WHEN unique_violation THEN NULL;
            END;
            SELECT * INTO STRICT pending FROM write_instance_member(42, 'family', 2, jsonb_build_object(
                'invited_email', upper(frozen.invited_email), 'matrix_localpart', frozen.matrix_localpart || '_2'));
            ASSERT pending.status = 'invited' AND pending.revoked_at IS NULL AND pending.joined_at IS NULL;
            ASSERT pending.account_id IS NULL AND pending.id <> frozen.id;
            INSERT INTO auth.users (id, email) VALUES ('{ACCOUNT_C}', pending.invited_email);
            ASSERT NOT EXISTS (SELECT FROM write_instance_member(42, 'family', 2, jsonb_build_object(
                'id', pending.id, 'account_id', '{ACCOUNT_C}', 'invited_email', 'wrong@example.com'), pending.invited_at));
            SELECT * INTO STRICT claimed FROM write_instance_member(42, 'family', 2, jsonb_build_object(
                'id', pending.id, 'account_id', '{ACCOUNT_C}', 'invited_email', pending.invited_email), pending.invited_at);
            ASSERT claimed.id = pending.id AND claimed.status = 'active' AND claimed.account_id = '{ACCOUNT_C}';
            ASSERT claimed.matrix_localpart = frozen.matrix_localpart || '_2';
            ASSERT (SELECT status FROM instance_members WHERE id = frozen.id) = 'revoked';

            UPDATE accounts SET email = 'renamed@example.com' WHERE id = '{ACCOUNT_B}';
            SELECT * INTO STRICT pending FROM write_instance_member(42, 'family', 3,
                '{{"invited_email":"renamed@example.com","matrix_localpart":"renamed"}}');
            BEGIN
                PERFORM write_instance_member(42, 'family', 2, jsonb_build_object(
                    'id', pending.id, 'account_id', '{ACCOUNT_B}', 'invited_email', pending.invited_email), pending.invited_at);
                RAISE EXCEPTION 'reclaiming a Matrix identity still requires a seat';
            EXCEPTION WHEN SQLSTATE 'PT403' THEN NULL;
            END;
            ASSERT (SELECT status FROM instance_members WHERE id = pending.id) = 'invited';
            SELECT * INTO STRICT claimed FROM write_instance_member(42, 'family', 3, jsonb_build_object(
                'id', pending.id, 'account_id', '{ACCOUNT_B}', 'invited_email', pending.invited_email), pending.invited_at);
            ASSERT claimed.id = frozen.id AND claimed.status = 'active' AND claimed.account_id = '{ACCOUNT_B}';
            ASSERT claimed.matrix_localpart = frozen.matrix_localpart AND claimed.joined_at = frozen.joined_at;
            ASSERT claimed.invited_email = 'renamed@example.com' AND claimed.revoked_at IS NULL;
            ASSERT NOT EXISTS (SELECT FROM instance_members WHERE id = pending.id);
            ASSERT (SELECT count(*) FROM instance_members WHERE status IN ('active', 'invited')) = 3;
        END $$;
    """,
    )
    assert lifecycle.returncode == 0, lifecycle.stderr


def test_hosted_signup_hook_requires_an_eligible_pending_invite(postgres: Postgres) -> None:
    database = "hosted_signup"
    postgres.create_database(database)
    applied = postgres.apply(database, BASELINE, HOSTED_SIGNUP_HOOK)
    assert applied.returncode == 0, applied.stderr

    checked = postgres.run(
        database,
        f"""
        INSERT INTO auth.users (id, email) VALUES ('{ACCOUNT_A}', 'owner@example.com'), ('{ACCOUNT_B}', 'b@example.com');
        INSERT INTO subscriptions (id, account_id, tier, status)
            VALUES ('10000000-0000-0000-0000-00000000000a', '{ACCOUNT_A}', 'family', 'active');
        INSERT INTO instances (instance_id, account_id, subscription_id, multi_user_ready_at)
            VALUES (42, '{ACCOUNT_A}', '10000000-0000-0000-0000-00000000000a', NOW());
        CREATE TEMP TABLE before_signup AS SELECT * FROM write_instance_member(42, 'family', 2,
            '{{"invited_email":"Invitee@Example.com","matrix_localpart":"invitee"}}');

        DO $$ DECLARE hook regprocedure := 'hosted_signup.before_user_created(jsonb)'; caller oid; BEGIN
            -- OID zero represents PUBLIC, not a login role.
            FOREACH caller IN ARRAY ARRAY[0::oid, 'anon'::regrole::oid,
                'authenticated'::regrole::oid, 'service_role'::regrole::oid] LOOP
                ASSERT NOT has_schema_privilege(caller, 'hosted_signup', 'USAGE, CREATE');
                ASSERT NOT has_function_privilege(caller, hook, 'EXECUTE');
            END LOOP;
            ASSERT NOT has_schema_privilege('supabase_auth_admin', 'hosted_signup', 'CREATE');
            ASSERT NOT has_table_privilege('supabase_auth_admin', 'public.instance_members', 'SELECT, INSERT, UPDATE, DELETE');
        END $$;

        SET ROLE supabase_auth_admin;
        DO $$ DECLARE denied jsonb := hosted_signup.before_user_created('{{}}'); BEGIN
            ASSERT denied #> '{{error,http_code}}' = '403'::jsonb AND denied #>> '{{error,message}}' <> '';
            ASSERT hosted_signup.before_user_created('{{"user":{{"email":" Invitee@Example.COM ",
                "email_confirmed_at":null}}}}') = '{{}}'::jsonb, 'new email signup need not be confirmed yet';
            ASSERT hosted_signup.before_user_created('{{"user":{{"email":"Invitee@Example.COM",
                "app_metadata":{{"provider":"google"}}}}}}') = '{{}}'::jsonb, 'OAuth uses the same invited email';
            ASSERT hosted_signup.before_user_created('{{"user":{{"email":"   "}}}}') = denied;
            ASSERT hosted_signup.before_user_created('{{"user":{{"email":"invitee+alias@example.com"}}}}') = denied;
            ASSERT hosted_signup.before_user_created('{{"user":{{"email":"outsider@example.com",
                "app_metadata":{{"provider":"google"}},"user_metadata":{{"email":"invitee@example.com"}}}}}}') = denied;
            ASSERT hosted_signup.before_user_created('{{"user":{{"user_metadata":{{"email":"invitee@example.com"}}}}}}') = denied;
        END $$;
        RESET ROLE;
        DO $$ BEGIN
            ASSERT (SELECT to_jsonb(m) FROM instance_members m) = (SELECT to_jsonb(b) FROM before_signup b),
                'the hook never consumes or changes an invitation';
        END $$;
        """,
    )
    assert checked.returncode == 0, checked.stderr

    trial = "UPDATE subscriptions SET status = 'trialing'"
    for change, admitted in [
        ("DELETE FROM instance_members", False),
        ("UPDATE instance_members SET status = 'revoked'", False),
        ("UPDATE instance_members SET revoked_at = NOW()", False),
        ("UPDATE instance_members SET joined_at = NOW()", False),
        (f"UPDATE instance_members SET account_id = '{ACCOUNT_B}'", False),
        ("UPDATE instance_members SET role = 'owner'", False),
        ("UPDATE instance_members SET invited_email = ' ' || invited_email", False),
        ("UPDATE instances SET multi_user_ready_at = NULL", False),
        ("UPDATE instances SET status = 'deprovisioned'", False),
        (f"UPDATE accounts SET status = 'suspended' WHERE id = '{ACCOUNT_A}'", False),
        (f"UPDATE accounts SET deleted_at = NOW() WHERE id = '{ACCOUNT_A}'", False),
        (f"UPDATE subscriptions SET account_id = '{ACCOUNT_B}'", False),
        ("UPDATE subscriptions SET tier = 'free'", False),
        ("UPDATE subscriptions SET status = 'unpaid'", False),
        (trial, False),
        (f"{trial}, trial_ends_at = NOW()", False),
        (f"{trial}, trial_ends_at = NOW() + INTERVAL '1 day'", True),
        ("UPDATE subscriptions SET status = 'past_due', tier = 'future-tier'", True),
    ]:
        expected = "'{}'::jsonb" if admitted else "hosted_signup.before_user_created('{}')"
        result = postgres.run(
            database,
            f"""
            BEGIN;
            {change};
            SET LOCAL ROLE supabase_auth_admin;
            DO $$ BEGIN
                ASSERT hosted_signup.before_user_created('{{"user":{{"email":"invitee@example.com"}}}}') = {expected};
            END $$;
            ROLLBACK;
            """,
        )
        assert result.returncode == 0, f"{change}: {result.stderr}"


@pytest.mark.parametrize("delete_auth_user", [True, False])
def test_account_deletion_scrubs_joined_member_and_removes_unjoined_invite(
    postgres: Postgres, *, delete_auth_user: bool
) -> None:
    database = f"member_deletion_{int(delete_auth_user)}"
    delete_from = "auth.users" if delete_auth_user else "public.accounts"
    postgres.create_database(database)
    applied = postgres.apply(database, BASELINE)
    assert applied.returncode == 0, applied.stderr
    lifecycle = postgres.run(
        database,
        f"""
        INSERT INTO auth.users (id, email) VALUES
            ('{ACCOUNT_A}', 'owner@example.com'), ('{ACCOUNT_B}', 'lee@example.com'), ('{ACCOUNT_C}', 'signup@example.com');
        UPDATE auth.users SET email = 'unjoined@example.com', email_confirmed_at = NOW() WHERE id = '{ACCOUNT_C}';
        INSERT INTO subscriptions (id, account_id, tier, status)
            VALUES ('10000000-0000-0000-0000-00000000000a', '{ACCOUNT_A}', 'family', 'active');
        INSERT INTO instances (instance_id, account_id, subscription_id, multi_user_ready_at)
            VALUES (42, '{ACCOUNT_A}', '10000000-0000-0000-0000-00000000000a', NOW());
        INSERT INTO instance_members (instance_id, account_id, invited_email, matrix_localpart, role, status, joined_at)
            VALUES (42, '{ACCOUNT_B}', 'lee@example.com', 'lee', 'member', 'active', NOW()),
                   (42, '{ACCOUNT_C}', 'old@example.com', 'unjoined', 'member', 'invited', NULL),
                   (42, NULL, 'Unjoined@EXAMPLE.COM', 'pending', 'member', 'invited', NULL),
                   (42, NULL, 'signup@example.com', 'old_signup', 'member', 'invited', NULL),
                   (42, '{ACCOUNT_A}', 'unjoined@example.com', 'other_bound', 'member', 'revoked', NULL),
                   (42, NULL, 'unjoined@example.com', 'previously_joined', 'member', 'revoked', NOW());
        DO $$ DECLARE frozen_id uuid; BEGIN
            SELECT id INTO STRICT frozen_id FROM instance_members WHERE matrix_localpart = 'lee';
            ASSERT NOT has_function_privilege('anon', 'scrub_deleted_account_instance_members()', 'EXECUTE');
            ASSERT NOT has_function_privilege('authenticated', 'scrub_deleted_account_instance_members()', 'EXECUTE');
            DELETE FROM {delete_from} WHERE id IN ('{ACCOUNT_B}', '{ACCOUNT_C}');
            ASSERT NOT EXISTS (SELECT FROM instance_members WHERE matrix_localpart IN ('unjoined', 'pending'));
            ASSERT EXISTS (SELECT FROM instance_members WHERE matrix_localpart = 'old_signup');
            ASSERT EXISTS (SELECT FROM instance_members WHERE matrix_localpart = 'other_bound' AND account_id = '{ACCOUNT_A}');
            ASSERT EXISTS (SELECT FROM instance_members WHERE matrix_localpart = 'previously_joined' AND joined_at IS NOT NULL);
            ASSERT EXISTS (SELECT FROM instance_members WHERE id = frozen_id AND account_id IS NULL
                AND invited_email = '' AND matrix_localpart = 'lee' AND status = 'revoked' AND revoked_at IS NOT NULL);
            ASSERT NOT EXISTS (SELECT FROM write_instance_member(42, 'family', 2,
                '{{"invited_email":"","matrix_localpart":"blank"}}'));
            BEGIN
                PERFORM write_instance_member(42, 'family', 2, '{{"invited_email":"lee@example.com","matrix_localpart":"lee"}}');
                RAISE EXCEPTION 'the localpart must remain reserved';
            EXCEPTION WHEN unique_violation THEN NULL;
            END;
            ASSERT EXISTS (SELECT FROM write_instance_member(42, 'family', 2,
                '{{"invited_email":"lee@example.com","matrix_localpart":"lee_2"}}') WHERE id <> frozen_id AND status = 'invited');
            DELETE FROM instances WHERE instance_id = 42;
            ASSERT NOT EXISTS (SELECT FROM instance_members);
        END $$;
    """,
    )
    assert lifecycle.returncode == 0, lifecycle.stderr


def test_first_run_of_005_restarts_old_deletion_grace_periods_once(postgres: Postgres) -> None:
    # Older releases left these accounts running and billed, so the first cleanup must not tear them down unwarned.
    postgres.create_database("upgrade")
    assert postgres.apply("upgrade", BASELINE).returncode == 0
    old_request = f"""
        ALTER TABLE accounts DROP COLUMN hard_delete_started_at;  -- The schema before migration 005.
        INSERT INTO auth.users (id, email) VALUES ('{ACCOUNT_A}', 'old@example.com');
        UPDATE accounts SET deleted_at = NOW() - INTERVAL '10 days', status = 'deleted' WHERE id = '{ACCOUNT_A}';
    """
    assert postgres.run("upgrade", old_request).returncode == 0
    fresh_deleted_at = f"SELECT deleted_at > NOW() - INTERVAL '1 minute' FROM accounts WHERE id = '{ACCOUNT_A}'"

    assert postgres.apply("upgrade", ACCOUNT_DELETION).returncode == 0
    assert postgres.value("upgrade", fresh_deleted_at) == "t"

    postgres.run("upgrade", f"UPDATE accounts SET deleted_at = NOW() - INTERVAL '10 days' WHERE id = '{ACCOUNT_A}'")
    assert postgres.apply("upgrade", ACCOUNT_DELETION).returncode == 0
    assert postgres.value("upgrade", fresh_deleted_at) == "f"


def test_007_lists_duplicate_instances_and_changes_nothing(postgres: Postgres) -> None:
    postgres.create_database("duplicates")
    assert postgres.apply("duplicates", BASELINE).returncode == 0
    duplicates = f"""
        ALTER TABLE instances DROP CONSTRAINT instances_subscription_id_key;  -- The schema before migration 007.
        INSERT INTO auth.users (id, email) VALUES ('{ACCOUNT_A}', 'a@example.com');
        INSERT INTO subscriptions (id, account_id) VALUES ('10000000-0000-0000-0000-00000000000a', '{ACCOUNT_A}');
        INSERT INTO instances (account_id, subscription_id, status) VALUES
            ('{ACCOUNT_A}', '10000000-0000-0000-0000-00000000000a', 'deprovisioned'),
            ('{ACCOUNT_A}', '10000000-0000-0000-0000-00000000000a', 'running');
    """
    assert postgres.run("duplicates", duplicates).returncode == 0

    refused = postgres.apply("duplicates", ONE_INSTANCE)

    assert refused.returncode != 0
    assert "subscription 10000000-0000-0000-0000-00000000000a has instances {1,2}" in refused.stderr
    has_constraint = "SELECT count(*) FROM pg_constraint WHERE conname = 'instances_subscription_id_key'"
    assert postgres.value("duplicates", has_constraint) == "0"


@pytest.mark.parametrize("upgrade", [False, True], ids=["fresh", "upgrade"])
def test_only_active_admins_pass_is_admin(postgres: Postgres, upgrade: bool) -> None:  # noqa: FBT001
    database = "admin_upgrade" if upgrade else "admin_fresh"
    postgres.create_database(database)
    assert postgres.apply(database, BASELINE).returncode == 0
    if upgrade:
        assert postgres.run(database, PRE_008_IS_ADMIN).returncode == 0
        assert postgres.apply(database, ACTIVE_ADMIN).returncode == 0

    result = postgres.run(database, ADMIN_STATUSES)

    assert result.returncode == 0, result.stderr


def test_009_drops_the_subscription_limit_columns_and_keeps_the_rows(postgres: Postgres) -> None:
    postgres.create_database("limits")
    assert postgres.apply("limits", BASELINE).returncode == 0
    old_schema = f"""
        ALTER TABLE subscriptions  -- The schema before migration 009.
            ADD COLUMN max_agents INTEGER DEFAULT 1,
            ADD COLUMN max_messages_per_day INTEGER DEFAULT 100;
        INSERT INTO auth.users (id, email) VALUES ('{ACCOUNT_A}', 'a@example.com');
        INSERT INTO subscriptions (account_id, tier, status) VALUES ('{ACCOUNT_A}', 'hobby', 'active');
    """
    assert postgres.run("limits", old_schema).returncode == 0

    assert postgres.apply("limits", DROP_SUBSCRIPTION_LIMITS).returncode == 0

    limit_columns = (
        "SELECT count(*) FROM information_schema.columns WHERE table_name = 'subscriptions' "
        "AND column_name IN ('max_agents', 'max_messages_per_day')"
    )
    assert postgres.value("limits", limit_columns) == "0"
    assert postgres.value("limits", f"SELECT tier FROM subscriptions WHERE account_id = '{ACCOUNT_A}'") == "hobby"


def test_010_drops_the_usage_metrics_table(postgres: Postgres) -> None:
    postgres.create_database("usage")
    assert postgres.apply("usage", BASELINE).returncode == 0
    old_table = "CREATE TABLE usage_metrics (id UUID PRIMARY KEY, subscription_id UUID REFERENCES subscriptions(id));"
    assert postgres.run("usage", old_table).returncode == 0  # The schema before migration 010.

    assert postgres.apply("usage", DROP_USAGE_METRICS).returncode == 0

    assert postgres.value("usage", "SELECT to_regclass('usage_metrics') IS NULL") == "t"


@pytest.mark.parametrize("upgrade", [False, True], ids=["fresh", "upgrade"])
def test_subscriptions_record_a_monthly_or_yearly_price(postgres: Postgres, upgrade: bool) -> None:  # noqa: FBT001
    database = "price_upgrade" if upgrade else "price_fresh"
    postgres.create_database(database)
    assert postgres.apply(database, BASELINE).returncode == 0
    subscription = f"""
        INSERT INTO auth.users (id, email) VALUES ('{ACCOUNT_A}', 'a@example.com');
        INSERT INTO subscriptions (account_id, tier, status) VALUES ('{ACCOUNT_A}', 'byok', 'active');
    """
    if upgrade:
        old_schema = "ALTER TABLE subscriptions DROP COLUMN billing_cycle, DROP COLUMN price_cents;"  # Before 011.
        assert postgres.run(database, old_schema + subscription).returncode == 0
        assert postgres.apply(database, SUBSCRIPTION_PRICE).returncode == 0
    else:
        assert postgres.run(database, subscription).returncode == 0

    stored = f"SELECT tier, billing_cycle, price_cents FROM subscriptions WHERE account_id = '{ACCOUNT_A}'"
    assert postgres.value(database, stored) == "byok||"
    record = "UPDATE subscriptions SET billing_cycle = 'yearly', price_cents = 9600"
    assert postgres.run(database, record).returncode == 0
    assert postgres.value(database, stored) == "byok|yearly|9600"
    assert postgres.run(database, "UPDATE subscriptions SET billing_cycle = 'annual'").returncode != 0
