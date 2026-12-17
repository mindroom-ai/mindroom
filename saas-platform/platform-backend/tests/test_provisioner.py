"""Comprehensive HTTP API tests for provisioner endpoints."""

import base64
import inspect
import json
from functools import partial
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.openrouter import CreatedOpenRouterKey, OpenRouterError, OpenRouterKeyNotFoundError
from backend.pricing import get_plan_details
from backend.services import provisioner_service
from backend.services.provisioner_service import (
    OpenRouterKeyPolicy,
    openrouter_key_matches_plan,
    set_instance_openrouter_key_limit,
)
from tests.fake_supabase import FakeSupabase


def _helm_args(helm_args: list[str], flag: str) -> dict[str, str]:
    """Return the key/value pairs a captured Helm command passes with `flag`, such as --set; the last one wins."""
    values = {}
    for i, arg in enumerate(helm_args):
        if arg == flag:
            key, value = helm_args[i + 1].split("=", 1)
            values[key] = value
    return values


def _assert_helm_uses_external_instance_secret(helm_args: list[str]) -> None:
    """Assert Helm only receives the external instance Secret reference."""
    set_args = _helm_args(helm_args, "--set")
    set_file_args = _helm_args(helm_args, "--set-file")
    set_string_args = _helm_args(helm_args, "--set-string")

    assert set_args["instanceSecrets.create"] == "false"
    assert set_args["instanceSecrets.name"].startswith("mindroom-api-keys-")
    assert "instanceSecrets.hash" in set_string_args
    assert "credentials_encryption_key" not in set_args
    assert "credentials_encryption_key" not in set_file_args


_OWNER_ACCOUNT_ID = "11111111-1111-4111-8111-111111111111"
_PUBLIC_LOBBY = {"configured": True, "exists": True, "join_rule": "public"}
_ABSENT_PERSONAL = {"configured": False, "exists": False}


def _room_policy_response(rooms_ready: bool, _request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "rooms": {
                "lobby": _PUBLIC_LOBBY,
                "personal": {
                    "configured": False,
                    "exists": True,
                    "join_rule": "invite" if rooms_ready else "public",
                    "history_visibility": None,
                },
            }
        },
    )


def _mock_owner_account_tables(mock_supabase: MagicMock) -> MagicMock:
    """Route Supabase tables to a new instance row and an owner account with an email; return the accounts table."""
    instances_table = MagicMock()
    instances_table.insert.return_value.execute.return_value = Mock(data=[{"instance_id": "123"}])
    instances_table.update.return_value.eq.return_value.execute.return_value = Mock()
    accounts_table = MagicMock()
    accounts_table.select.return_value.eq.return_value.limit.return_value.execute.return_value = Mock(
        data=[{"email": "Owner.User+Test@example.com"}]
    )
    tables = {
        "accounts": accounts_table,
        "instances": instances_table,
        "subscriptions": MagicMock(),
        "instance_members": FakeSupabase().table("instance_members"),
    }
    mock_supabase.table.side_effect = tables.__getitem__
    return accounts_table


def _applied_instance_secret_data(apply_secret: AsyncMock) -> dict[str, str]:
    """Return the Secret payload passed to _apply_instance_secret."""
    from backend.services.provisioner_service import _apply_instance_secret

    apply_secret.assert_awaited()
    bound = inspect.signature(_apply_instance_secret).bind(
        *apply_secret.await_args.args, **apply_secret.await_args.kwargs
    )
    return bound.arguments["secret_data"]


def test_matrix_localpart_from_email_escapes_what_matrix_localparts_forbid() -> None:
    """Hosted owner MXIDs lowercase the email localpart and escape characters Matrix forbids or reserves."""
    assert provisioner_service.matrix_localpart_from_email("Owner.User+Test@Example.COM") == "owner.user+test"
    assert provisioner_service.matrix_localpart_from_email("_Owner=Test@example.com") == "=5fowner=3dtest"


@pytest.mark.parametrize("stored_limit", ["not-a-number", object()])
def test_matching_openrouter_metadata_treats_invalid_stored_limit_as_cache_miss(stored_limit: object) -> None:
    """Malformed advisory OpenRouter metadata should not block fresh provisioning."""
    assert (
        openrouter_key_matches_plan(
            {
                "openrouter_key_hash": "hash_123",
                "openrouter_key_limit_reset": "monthly",
                "openrouter_key_limit_usd": stored_limit,
            },
            OpenRouterKeyPolicy(15, 15, "monthly"),
        )
        is False
    )


def _stored_key_db(limit_usd: int) -> FakeSupabase:
    """An instance whose stored key has a limit the hobby tier does not include as-is."""
    return FakeSupabase(
        {
            "instances": [
                {
                    "instance_id": "123",
                    "openrouter_key_hash": "old_hash",
                    "openrouter_key_limit_usd": limit_usd,
                    "openrouter_key_limit_reset": "monthly",
                }
            ]
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("old_limit", "subscription", "limit", "reset"),
    [(10, None, 15, "monthly"), (150, None, 15, "monthly"), (150, {"status": "trialing"}, 5, None)],
)
async def test_a_stored_key_limit_changes_without_replacing_the_key(
    old_limit: int, subscription: dict[str, str] | None, limit: int, reset: str | None
) -> None:
    from backend.services.provisioner_service import _provision_openrouter_key

    db = _stored_key_db(old_limit)
    with (
        patch("backend.services.provisioner_service.OPENROUTER_PROVISIONING_API_KEY", "test-management"),
        patch("backend.services.provisioner_service.set_openrouter_key_limit") as set_limit,
        patch(
            "backend.services.provisioner_service._existing_instance_secret_value", AsyncMock(return_value="same-key")
        ),
    ):
        key, created = await _provision_openrouter_key(
            sb=db,
            account_id="acc_123",
            instance_id="123",
            tier="hobby",
            existing_instance_row=db.row("instances", instance_id="123"),
            namespace="test",
            subscription=subscription,
        )
    assert (key, created) == ("same-key", None)
    set_limit.assert_called_once_with(
        management_api_key="test-management", key_hash="old_hash", limit_usd=limit, limit_reset=reset
    )
    assert db.row("instances", instance_id="123")["openrouter_key_hash"] == "old_hash"
    assert db.row("instances", instance_id="123")["openrouter_key_limit_usd"] == limit


@pytest.mark.asyncio
async def test_limit_update_repairs_a_missing_reset_schedule() -> None:
    db = _stored_key_db(15)
    row = db.row("instances", instance_id="123")
    row["openrouter_key_limit_reset"] = None
    policy = OpenRouterKeyPolicy(15, 15, "monthly")
    assert not openrouter_key_matches_plan(row, policy)
    with (
        patch("backend.services.provisioner_service.OPENROUTER_PROVISIONING_API_KEY", "test-management"),
        patch("backend.openrouter._send_http_request", return_value=(200, b"{}")) as request,
    ):
        await set_instance_openrouter_key_limit(db, row, policy)

    method, url, _, body = request.call_args.args
    assert method == "PATCH"
    assert url.endswith("/keys/old_hash")
    assert json.loads(body) == {"limit": 15, "limit_reset": "monthly"}
    assert row["openrouter_key_hash"] == "old_hash"
    assert row["openrouter_key_limit_reset"] == "monthly"
    assert openrouter_key_matches_plan(row, policy)


@pytest.mark.asyncio
async def test_limit_update_does_not_write_metadata_for_a_replacement_key() -> None:
    db = _stored_key_db(15)
    snapshot = dict(db.row("instances", instance_id="123"))

    def replace_key(**_kwargs: object) -> None:
        db.row("instances", instance_id="123").update(openrouter_key_hash="other_hash", openrouter_key_limit_usd=150)

    with patch.object(provisioner_service, "set_openrouter_key_limit", side_effect=replace_key):
        await set_instance_openrouter_key_limit(db, snapshot, OpenRouterKeyPolicy(5, 5, None))

    row = db.row("instances", instance_id="123")
    assert (row["openrouter_key_hash"], row["openrouter_key_limit_usd"], row["openrouter_key_limit_reset"]) == (
        "other_hash",
        150,
        "monthly",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("tier", "budget", "limit"), [("hobby", 15, 5), ("hobby", 3, 3), ("byok", 0, 0)])
async def test_trial_key_provisioning_respects_the_smaller_of_trial_and_plan_budget(
    tier: str, budget: int, limit: int
) -> None:
    db = FakeSupabase({"instances": [{"instance_id": "123"}]})
    plan = get_plan_details(tier).model_copy(update={"included_ai_budget_usd": budget})
    with (
        patch.object(provisioner_service, "get_plan_details", return_value=plan),
        patch.object(
            provisioner_service,
            "create_openrouter_key",
            return_value=CreatedOpenRouterKey("key", "hash", "label", limit, None),
        ) as create,
    ):
        key, created = await provisioner_service._provision_openrouter_key(
            sb=db,
            account_id="owner",
            instance_id="123",
            tier=tier,
            existing_instance_row=None,
            namespace="test",
            subscription={"status": "trialing", "stripe_subscription_id": "sub_1"},
        )
    if not limit:
        create.assert_not_called()
        assert (key, created) == ("", None)
    else:
        create.assert_called_once()
        requested = create.call_args.kwargs["plan"]
        assert (requested.limit_usd, requested.limit_reset) == (limit, None)
        assert key == "key" and created is not None
        await provisioner_service._commit_openrouter_key(db, "123", created)
        row = db.row("instances", instance_id="123")
        assert (row["openrouter_key_limit_usd"], row["openrouter_key_limit_reset"]) == (limit, "none")


@pytest.mark.asyncio
async def test_a_failed_limit_update_preserves_stored_key_metadata() -> None:
    from backend.services.provisioner_service import _provision_openrouter_key

    db = _stored_key_db(150)
    with (
        patch(
            "backend.services.provisioner_service.set_openrouter_key_limit",
            side_effect=OpenRouterError("update failed"),
        ),
        pytest.raises(OpenRouterError, match="update failed"),
    ):
        await _provision_openrouter_key(
            sb=db,
            account_id="acc_123",
            instance_id="123",
            tier="hobby",
            existing_instance_row=db.row("instances", instance_id="123"),
            namespace="test",
        )
    assert db.row("instances", instance_id="123")["openrouter_key_hash"] == "old_hash"
    assert db.row("instances", instance_id="123")["openrouter_key_limit_usd"] == 150


def _is_existing_secret_value_lookup(args: list[str]) -> bool:
    """Return whether kubectl args read one existing instance Secret value."""
    return args[:3] == ["get", "secret", "mindroom-api-keys-456"] and any(
        arg.startswith("-o=jsonpath=") for arg in args
    )


async def _kubectl_without_credentials_encryption_secret(args: list[str], namespace: str | None = None):
    """Return an empty response for a missing existing instance API key Secret."""
    _ = namespace
    if args[:2] == ["get", "pvc"]:
        return (0, '{"items":[]}', "")
    if _is_existing_secret_value_lookup(args):
        assert "--ignore-not-found" in args
        return (0, "", "")
    return (0, "Success", "")


async def _kubectl_with_credentials_encryption_secret(args: list[str], namespace: str | None = None):
    """Return a non-empty existing credential encryption key for the instance API key Secret."""
    _ = namespace
    if args[:2] == ["get", "pvc"]:
        return (0, '{"items":[]}', "")
    if _is_existing_secret_value_lookup(args):
        assert "--ignore-not-found" in args
        existing_key = base64.urlsafe_b64encode(b"1" * 32).decode("ascii").rstrip("=")
        return (0, base64.b64encode(existing_key.encode("utf-8")).decode("ascii"), "")
    return (0, "Success", "")


async def _kubectl_credentials_encryption_secret_lookup_fails(args: list[str], namespace: str | None = None):
    """Return a real kubectl failure for the existing instance API key Secret lookup."""
    _ = namespace
    if args[:2] == ["get", "pvc"]:
        return (0, '{"items":[]}', "")
    if _is_existing_secret_value_lookup(args):
        assert "--ignore-not-found" in args
        return (1, "", "Forbidden")
    return (0, "Success", "")


class TestProvisionerEndpoints:
    """Test provisioner endpoints via HTTP API."""

    @pytest.fixture
    def client(self) -> TestClient:
        """Create test client."""
        from main import app  # noqa: PLC0415

        return TestClient(app)

    @pytest.fixture
    def mock_supabase(self):
        """Mock Supabase client."""
        with patch("backend.routes.provisioner.ensure_supabase") as mock:
            sb = MagicMock()
            # Instance lookups by id find a running instance with no lifecycle hold unless a test says otherwise.
            sb.table.return_value.select.return_value.eq.return_value.execute.return_value = Mock(
                data=[{"status": "running", "lifecycle_stopped_at": None}]
            )
            mock.return_value = sb
            yield sb

    @pytest.fixture
    def mock_kubectl(self):
        """Mock kubectl commands."""
        with patch("backend.services.provisioner_service.run_kubectl") as mock:
            mock.return_value = (0, "Success", "")  # Default success response
            yield mock

    @pytest.fixture
    def mock_helm(self):
        """Mock helm commands."""
        with patch("backend.services.provisioner_service.run_helm") as mock:
            mock.return_value = (0, "Success", "")  # Default success response
            yield mock

    @pytest.fixture
    def mock_check_deployment(self):
        """Mock deployment existence check."""
        with patch("backend.services.provisioner_service.check_deployment_exists") as mock:
            mock.return_value = True  # Default exists
            yield mock

    @pytest.fixture
    def mock_wait_for_deployment(self):
        """Mock deployment readiness check."""
        with patch("backend.services.provisioner_service.wait_for_deployment_ready") as mock:
            mock.return_value = True  # Default ready
            yield mock

    @pytest.fixture
    def mock_update_status(self):
        """Mock update instance status."""
        with patch("backend.services.provisioner_service.update_instance_status") as mock:
            mock.return_value = True  # Default success
            yield mock

    @pytest.fixture
    def valid_auth_header(self):
        """Get valid authorization header."""
        # Need to patch where it's used, not where it's defined: the route checks
        # the bearer token and the service derives stable instance secrets from it.
        with (
            patch("backend.routes.provisioner.PROVISIONER_API_KEY", "test-api-key"),
            patch("backend.services.provisioner_service.PROVISIONER_API_KEY", "test-api-key"),
        ):
            yield {"Authorization": "Bearer test-api-key"}

    @pytest.fixture
    def mock_config(self):
        """Mock configuration values."""
        with patch.multiple(
            "backend.services.provisioner_service",
            INSTANCE_BASE_DOMAIN="mindroom.test",
            PLATFORM_DOMAIN="mindroom.test",
            SUPABASE_URL="https://supabase.test",
            SUPABASE_ANON_KEY="test-anon-key",
        ):
            yield

    def test_provision_unauthorized(self, client: TestClient):
        """Test provision endpoint without authorization."""
        response = client.post("/system/provision", json={})
        assert response.status_code == 401
        assert response.json()["detail"] == "Unauthorized"

    def test_provision_invalid_auth(self, client: TestClient):
        """Test provision endpoint with invalid authorization."""
        with patch("backend.routes.provisioner.PROVISIONER_API_KEY", "real-key"):
            response = client.post("/system/provision", json={}, headers={"Authorization": "Bearer wrong-key"})
            assert response.status_code == 401
            assert response.json()["detail"] == "Unauthorized"

    def test_provision_new_instance_success(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """Test successful provisioning of a new instance."""
        # Setup
        mock_supabase.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])
        mock_supabase.table().update().eq().execute.return_value = Mock()

        provision_data = {"subscription_id": "sub_test_123", "account_id": "acc_test_123", "tier": "byok"}

        # Make request
        response = client.post("/system/provision", json=provision_data, headers=valid_auth_header)

        # Verify
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["customer_id"] == "123"
        assert data["frontend_url"] == "https://123.mindroom.test"
        assert data["api_url"] == "https://123.api.mindroom.test"
        assert data["matrix_url"] == "https://123.matrix.mindroom.test"
        assert "provisioned successfully" in data["message"]

        # Verify calls
        mock_kubectl.assert_called()
        mock_helm.assert_called()

    def test_byok_provisioning_secret_holds_only_instance_scoped_credentials(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """BYOK tenants get no platform OpenRouter or provider key, and no Supabase service-role key in their Secret."""
        mock_supabase.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])
        mock_supabase.table().update().eq().execute.return_value = Mock()

        with (
            patch(
                "backend.services.provisioner_service._apply_instance_secret", new_callable=AsyncMock
            ) as apply_secret,
            patch("backend.services.provisioner_service.create_openrouter_key", create=True) as create_key,
        ):
            apply_secret.return_value = "hash"
            response = client.post(
                "/system/provision",
                json={"subscription_id": "sub_test_123", "account_id": "acc_test_123", "tier": "byok"},
                headers=valid_auth_header,
            )

        assert response.status_code == 200
        secret_data = _applied_instance_secret_data(apply_secret)
        create_key.assert_not_called()
        assert secret_data["openrouter_key"] == ""
        assert secret_data["openai_key"] == ""
        assert secret_data["anthropic_key"] == ""
        assert secret_data["google_key"] == ""
        assert secret_data["deepseek_key"] == ""
        # A tenant that reads its own Secret must not obtain the platform's Supabase service-role key.
        # Review any new key for tenant scoping before extending this set.
        assert set(secret_data) == {
            "openai_key",
            "anthropic_key",
            "openrouter_key",
            "google_key",
            "deepseek_key",
            "sandbox_proxy_token",
            "credentials_encryption_key",
            "matrix_oidc_client_secret",
            "matrix_registration_shared_secret",
            "platform_sso_secret",
            "mindroom_api_key",
        }
        assert len(bytes.fromhex(secret_data["sandbox_proxy_token"])) == 32

    def test_hobby_provisioning_creates_monthly_limited_openrouter_key(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """Hobby instances get a per-customer $15 monthly OpenRouter key and no shared direct provider keys."""
        mock_supabase.table().select().eq().limit().execute.return_value = Mock(data=[{"status": "active"}])
        mock_supabase.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])
        mock_supabase.table().update().eq().execute.return_value = Mock()
        created_key = CreatedOpenRouterKey(
            key="sk-or-v1-hobby-customer",
            hash="hobby_hash",
            label="MindRoom hobby instance 123",
            limit_usd=15,
            limit_reset="monthly",
        )

        with (
            patch(
                "backend.services.provisioner_service.OPENROUTER_PROVISIONING_API_KEY",
                "sk-or-v1-management",
                create=True,
            ),
            patch(
                "backend.services.provisioner_service.create_openrouter_key", return_value=created_key, create=True
            ) as create_key,
            patch(
                "backend.services.provisioner_service._apply_instance_secret", new_callable=AsyncMock
            ) as apply_secret,
        ):
            apply_secret.return_value = "hash"
            response = client.post(
                "/system/provision",
                json={"subscription_id": "sub_test_123", "account_id": "acc_test_123", "tier": "hobby"},
                headers=valid_auth_header,
            )

        assert response.status_code == 200
        plan = create_key.call_args.kwargs["plan"]
        assert (plan.limit_usd, plan.limit_reset) == (15, "monthly")
        assert plan.name == "MindRoom hobby account acc_test_123 instance 123"
        secret_data = _applied_instance_secret_data(apply_secret)
        assert secret_data["openrouter_key"] == "sk-or-v1-hobby-customer"
        assert secret_data["openai_key"] == ""
        assert secret_data["anthropic_key"] == ""
        assert secret_data["google_key"] == ""
        assert secret_data["deepseek_key"] == ""
        update_payloads = [call_.args[0] for call_ in mock_supabase.table().update.call_args_list if call_.args]
        assert any(payload.get("openrouter_key_hash") == "hobby_hash" for payload in update_payloads)

    def test_hobby_provisioning_deletes_a_key_whose_metadata_cannot_be_recorded(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """A created key the instance row does not record is deleted, because only recorded keys are ever disabled."""
        mock_supabase.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])
        mock_supabase.table().update().eq().execute.return_value = Mock()
        created_key = CreatedOpenRouterKey(
            key="sk-or-v1-hobby-customer",
            hash="hobby_hash",
            label="MindRoom hobby instance 123",
            limit_usd=15,
            limit_reset="monthly",
        )

        with (
            patch(
                "backend.services.provisioner_service.OPENROUTER_PROVISIONING_API_KEY",
                "sk-or-v1-management",
                create=True,
            ),
            patch("backend.services.provisioner_service.create_openrouter_key", return_value=created_key, create=True),
            patch("backend.services.provisioner_service.delete_openrouter_key") as delete_key,
            patch(
                "backend.services.provisioner_service._persist_openrouter_key_metadata",
                side_effect=RuntimeError("supabase unavailable"),
            ),
            patch(
                "backend.services.provisioner_service._apply_instance_secret", new_callable=AsyncMock
            ) as apply_secret,
        ):
            apply_secret.return_value = "hash"
            response = client.post(
                "/system/provision",
                json={"subscription_id": "sub_test_123", "account_id": "acc_test_123", "tier": "hobby"},
                headers=valid_auth_header,
            )

        assert response.status_code == 500
        delete_key.assert_called_once_with(management_api_key="sk-or-v1-management", key_hash="hobby_hash")
        mock_helm.assert_not_called()

    def test_hobby_provisioning_missing_openrouter_management_key_returns_operator_error(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """Missing OpenRouter management configuration is a platform operator error."""
        mock_supabase.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])
        mock_supabase.table().update().eq().execute.return_value = Mock()

        with (
            patch("backend.services.provisioner_service.OPENROUTER_PROVISIONING_API_KEY", "", create=True),
            patch(
                "backend.services.provisioner_service._apply_instance_secret", new_callable=AsyncMock
            ) as apply_secret,
        ):
            response = client.post(
                "/system/provision",
                json={"subscription_id": "sub_test_123", "account_id": "acc_test_123", "tier": "hobby"},
                headers=valid_auth_header,
            )

        assert response.status_code == 500
        assert "OPENROUTER_PROVISIONING_API_KEY" in response.json()["detail"]
        apply_secret.assert_not_called()
        update_payloads = [call_.args[0] for call_ in mock_supabase.table().update.call_args_list if call_.args]
        assert any(payload.get("status") == "error" for payload in update_payloads)

    def test_pro_provisioning_uses_larger_resource_profile_and_openrouter_limit(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """Pro instances should get a $150 OpenRouter limit and larger Kubernetes resources."""
        mock_supabase.table().select().eq().limit().execute.return_value = Mock(data=[{"status": "active"}])
        mock_supabase.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])
        mock_supabase.table().update().eq().execute.return_value = Mock()
        created_key = CreatedOpenRouterKey(
            key="sk-or-v1-pro-customer",
            hash="pro_hash",
            label="MindRoom pro instance 123",
            limit_usd=150,
            limit_reset="monthly",
        )

        with (
            patch(
                "backend.services.provisioner_service.OPENROUTER_PROVISIONING_API_KEY",
                "sk-or-v1-management",
                create=True,
            ),
            patch(
                "backend.services.provisioner_service.create_openrouter_key", return_value=created_key, create=True
            ) as create_key,
            patch(
                "backend.services.provisioner_service._apply_instance_secret", new_callable=AsyncMock
            ) as apply_secret,
        ):
            apply_secret.return_value = "hash"
            response = client.post(
                "/system/provision",
                json={"subscription_id": "sub_test_123", "account_id": "acc_test_123", "tier": "pro"},
                headers=valid_auth_header,
            )

        assert response.status_code == 200
        plan = create_key.call_args.kwargs["plan"]
        assert (plan.limit_usd, plan.limit_reset) == (150, "monthly")
        secret_data = _applied_instance_secret_data(apply_secret)
        assert secret_data["openrouter_key"] == "sk-or-v1-pro-customer"
        set_args = _helm_args(mock_helm.call_args.args[0], "--set")
        assert set_args["storage"] == "25Gi"
        assert {key: value for key, value in set_args.items() if ".requests." in key} == {
            "mindroomResources.requests.memory": "640Mi",
            "mindroomResources.requests.cpu": "200m",
            "mindroomResources.requests.ephemeral-storage": "64Mi",
            "tuwunelResources.requests.memory": "384Mi",
            "tuwunelResources.requests.cpu": "100m",
            "tuwunelResources.requests.ephemeral-storage": "64Mi",
            "sandboxRunnerResources.requests.memory": "256Mi",
            "sandboxRunnerResources.requests.cpu": "50m",
            "sandboxRunnerResources.requests.ephemeral-storage": "64Mi",
        }
        assert set_args["mindroomResources.limits.memory"] == "4Gi"
        assert set_args["sandboxRunnerResources.limits.memory"] == "2Gi"

    @pytest.mark.parametrize("namespace", ["", "nginx"])
    def test_provision_forwards_the_configured_ingress_controller_namespace(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
        namespace: str,
    ):
        """Instance NetworkPolicies must admit the controller where the cluster actually runs it."""
        mock_supabase.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])
        mock_supabase.table().update().eq().execute.return_value = Mock()

        with patch("backend.services.provisioner_service.INSTANCE_INGRESS_CONTROLLER_NAMESPACE", namespace):
            response = client.post(
                "/system/provision",
                json={"subscription_id": "sub_test_123", "account_id": "acc_test_123", "tier": "byok"},
                headers=valid_auth_header,
            )

        assert response.status_code == 200
        set_args = _helm_args(mock_helm.call_args.args[0], "--set")
        assert set_args.get("ingressControllerNamespace") == (namespace or None)

    def test_provision_passes_owner_matrix_user_to_instance_chart(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """Provisioning should authorize the platform owner inside the hosted Matrix tenant."""
        _mock_owner_account_tables(mock_supabase)
        mock_wait_for_deployment.return_value = False

        with patch.multiple(
            "backend.services.provisioner_service",
            INSTANCE_MATRIX_OIDC_ENABLED="true",
            INSTANCE_MATRIX_OIDC_ISSUER="https://api.mindroom.test/matrix-oidc",
            INSTANCE_MATRIX_OIDC_CLIENT_ID="mindroom-matrix",
        ):
            response = client.post(
                "/system/provision",
                json={"subscription_id": "sub_test_123", "account_id": _OWNER_ACCOUNT_ID, "tier": "byok"},
                headers=valid_auth_header,
            )

        assert response.status_code == 200
        helm_args = mock_helm.call_args.args[0]
        set_args = _helm_args(helm_args, "--set")
        set_string_args = _helm_args(helm_args, "--set-string")
        assert "roomDefaults.joinPolicy" not in set_args
        assert set_args["roomDefaults.listed"] == "false"
        assert set_string_args["matrixAutoJoinRoomKeys[0]"] == "lobby"
        assert "matrixAutoJoinRoomKeys[1]" not in set_string_args
        assert set_string_args["administrators[0]"] == "@owner.user+test:123.mindroom.test"
        assert set_string_args["roomDefaults.inviteUsers[0]"] == "@owner.user+test:123.mindroom.test"
        assert set_string_args["roomDefaults.admins[0]"] == "@owner.user+test:123.mindroom.test"
        _assert_helm_uses_external_instance_secret(helm_args)

    def test_provision_does_not_authorize_unbound_owner_matrix_user_without_oidc(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """Without platform OIDC nothing binds the derived owner MXID to the account, so it gets no authority."""
        accounts_table = _mock_owner_account_tables(mock_supabase)

        with patch("backend.services.provisioner_service.INSTANCE_MATRIX_OIDC_ENABLED", ""):
            response = client.post(
                "/system/provision",
                json={"subscription_id": "sub_test_123", "account_id": _OWNER_ACCOUNT_ID, "tier": "byok"},
                headers=valid_auth_header,
            )

        assert response.status_code == 200
        set_string_args = _helm_args(mock_helm.call_args.args[0], "--set-string")
        assert "administrators[0]" not in set_string_args
        assert "roomDefaults.inviteUsers[0]" not in set_string_args
        assert "roomDefaults.admins[0]" not in set_string_args
        accounts_table.select.assert_not_called()

    def test_provision_re_provision_existing(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """Test re-provisioning an existing instance."""
        # Setup
        mock_supabase.table().update().eq().eq().execute.return_value = Mock(data=[{"instance_id": "456"}])
        mock_kubectl.side_effect = _kubectl_without_credentials_encryption_secret

        provision_data = {
            "subscription_id": "sub_test_123",
            "account_id": "acc_test_123",
            "tier": "byok",
            "instance_id": "456",  # Existing instance
        }

        # Make request
        response = client.post("/system/provision", json=provision_data, headers=valid_auth_header)

        # Verify
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["customer_id"] == "456"
        helm_args = mock_helm.call_args.args[0]
        _assert_helm_uses_external_instance_secret(helm_args)
        assert any(call_.args[0][:2] == ["apply", "-f"] for call_ in mock_kubectl.call_args_list)

    @pytest.mark.parametrize(("oidc_enabled", "rooms_ready"), [("true", False), ("true", True), ("false", True)])
    def test_provision_keep_stopped_checks_rooms_on_first_start(
        self,
        client: TestClient,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        mock_check_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
        oidc_enabled: str,
        rooms_ready: bool,
    ):
        """A stopped upgrade cannot enable members until the first start confirms the live room policies."""
        db = FakeSupabase(
            {
                "instances": [{"instance_id": 456, "account_id": _OWNER_ACCOUNT_ID, "status": "stopped"}],
                "accounts": [{"id": _OWNER_ACCOUNT_ID, "email": "owner@example.com", "status": "active"}],
            }
        )
        mock_kubectl.side_effect = _kubectl_without_credentials_encryption_secret
        ready_request = Mock(side_effect=partial(_room_policy_response, rooms_ready))
        client_factory = partial(httpx.AsyncClient, transport=httpx.MockTransport(ready_request))
        with (
            patch("backend.routes.provisioner.ensure_supabase", return_value=db),
            patch("backend.services.instances_data.ensure_supabase", return_value=db),
            patch.object(provisioner_service, "ensure_supabase", return_value=db),
            patch.object(provisioner_service, "INSTANCE_MATRIX_OIDC_ENABLED", oidc_enabled),
            patch.object(provisioner_service, "INSTANCE_MATRIX_OIDC_ISSUER", "https://api.example.test/matrix-oidc"),
            patch.object(provisioner_service, "INSTANCE_MATRIX_OIDC_CLIENT_ID", "mindroom-matrix"),
            patch.object(provisioner_service, "INSTANCE_MATRIX_OIDC_CLIENT_SECRET", "test-client-secret"),
            patch.object(provisioner_service.httpx, "AsyncClient", client_factory),
            patch.object(provisioner_service.anyio, "sleep", AsyncMock()),
        ):
            response = client.post(
                "/system/provision",
                json={
                    "subscription_id": "sub_test_123",
                    "account_id": _OWNER_ACCOUNT_ID,
                    "tier": "byok",
                    "instance_id": "456",
                    "keep_stopped": True,
                },
                headers=valid_auth_header,
            )
            assert response.status_code == 200, response.text
            assert response.json()["message"] == "Instance redeployed and kept stopped"
            mock_helm.assert_called_once()
            scales = [call_.args[0] for call_ in mock_kubectl.call_args_list if call_.args[0][0] == "scale"]
            assert scales == [
                ["scale", "deployment/mindroom-456", "--replicas=0"],
                ["scale", "deployment/tuwunel-456", "--replicas=0"],
            ]
            mock_wait_for_deployment.assert_not_called()
            ready_request.assert_not_called()
            row = db.row("instances", instance_id=456)
            assert row["status"] == "stopped"
            assert row.get("multi_user_ready_at") is None

            started = client.post("/system/instances/456/start", headers=valid_auth_header)
            assert started.status_code == 200, started.text
            mock_wait_for_deployment.assert_awaited_once()
            if oidc_enabled == "true":
                assert ready_request.call_count == (1 if rooms_ready else 5)
                assert str(ready_request.call_args.args[0].url) == (
                    f"{row['api_url']}/api/matrix/room-policies?key=lobby&key=personal"
                )
            else:
                ready_request.assert_not_called()
            assert row["status"] == "running"
            assert (row.get("multi_user_ready_at") is not None) is (rooms_ready and oidc_enabled == "true")

    @pytest.mark.parametrize(
        "opt_in",
        [pytest.param({}, id="default"), pytest.param({"enable_credentials_encryption": True}, id="opt-in")],
    )
    def test_provision_re_provision_existing_preserves_credentials_encryption(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
        opt_in: dict,
    ):
        """Re-provisioning an encrypted instance keeps the stable credential key, even with an explicit opt-in."""
        mock_supabase.table().update().eq().eq().execute.return_value = Mock(data=[{"instance_id": "456"}])
        mock_kubectl.side_effect = _kubectl_with_credentials_encryption_secret

        response = client.post(
            "/system/provision",
            json={
                "subscription_id": "sub_test_123",
                "account_id": "acc_test_123",
                "tier": "byok",
                "instance_id": "456",
                **opt_in,
            },
            headers=valid_auth_header,
        )

        assert response.status_code == 200
        helm_args = mock_helm.call_args.args[0]
        expected_key = base64.urlsafe_b64encode(b"1" * 32).decode("ascii").rstrip("=")
        assert expected_key not in " ".join(helm_args)
        _assert_helm_uses_external_instance_secret(helm_args)
        assert any(call_.args[0][:2] == ["apply", "-f"] for call_ in mock_kubectl.call_args_list)

    def test_provision_re_provision_existing_can_opt_into_credentials_encryption(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """An existing keyless instance can opt into credential encryption explicitly."""
        mock_supabase.table().update().eq().eq().execute.return_value = Mock(data=[{"instance_id": "456"}])
        mock_kubectl.side_effect = _kubectl_without_credentials_encryption_secret

        response = client.post(
            "/system/provision",
            json={
                "subscription_id": "sub_test_123",
                "account_id": "acc_test_123",
                "tier": "byok",
                "instance_id": "456",
                "enable_credentials_encryption": True,
            },
            headers=valid_auth_header,
        )

        assert response.status_code == 200
        helm_args = mock_helm.call_args.args[0]
        _assert_helm_uses_external_instance_secret(helm_args)
        assert any(call_.args[0][:2] == ["apply", "-f"] for call_ in mock_kubectl.call_args_list)

    @pytest.mark.parametrize(
        ("pvc_names", "keyless"),
        [
            pytest.param([], False, id="torn-down"),
            pytest.param(["mindroom-storage-456", "tuwunel-storage-456"], True, id="existing-volume"),
        ],
    )
    def test_reprovision_without_a_stored_key_keeps_plaintext_only_on_an_existing_volume(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
        pvc_names: list[str],
        keyless: bool,  # noqa: FBT001
    ):
        """A torn-down instance rebuilt on new volumes gets its derived key; only an old volume may stay keyless."""
        mock_supabase.table().update().eq().eq().execute.return_value = Mock(data=[{"instance_id": "456"}])

        async def kubectl(args: list[str], namespace: str | None = None) -> tuple[int, str, str]:
            if args[:2] == ["get", "pvc"]:
                return 0, json.dumps({"items": [{"metadata": {"name": name}, "spec": {}} for name in pvc_names]}), ""
            return await _kubectl_without_credentials_encryption_secret(args, namespace)

        mock_kubectl.side_effect = kubectl
        with patch(
            "backend.services.provisioner_service._apply_instance_secret", new_callable=AsyncMock
        ) as apply_secret:
            apply_secret.return_value = "hash"
            response = client.post(
                "/system/provision",
                json={
                    "subscription_id": "sub_test_123",
                    "account_id": "acc_test_123",
                    "tier": "byok",
                    "instance_id": "456",
                },
                headers=valid_auth_header,
            )

        assert response.status_code == 200
        key = _applied_instance_secret_data(apply_secret)["credentials_encryption_key"]
        assert key == ("" if keyless else provisioner_service._instance_credentials_encryption_key("456"))

    def test_provision_re_provision_existing_fails_when_existing_key_lookup_fails(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """A real kubectl failure while reading the existing key must not rotate it."""
        mock_supabase.table().update().eq().eq().execute.return_value = Mock(data=[{"instance_id": "456"}])
        mock_kubectl.side_effect = _kubectl_credentials_encryption_secret_lookup_fails

        response = client.post(
            "/system/provision",
            json={
                "subscription_id": "sub_test_123",
                "account_id": "acc_test_123",
                "tier": "byok",
                "instance_id": "456",
            },
            headers=valid_auth_header,
        )

        assert response.status_code == 500
        assert "Failed to inspect existing Secret value credentials_encryption_key" in response.json()["detail"]
        mock_helm.assert_not_called()

    @pytest.mark.parametrize(
        ("exists", "status", "detail"),
        [(False, 404, "Instance 999 not found"), (True, 409, "Instance is already being provisioned")],
        ids=["not-found", "implicit-claim-lost"],
    )
    def test_provision_instance_cannot_claim_existing_id(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        valid_auth_header: dict,
        *,
        exists: bool,
        status: int,
        detail: str,
    ) -> None:
        """An instance missing before the read is a 404, but a state change before the claim is a 409."""
        mock_supabase.table().select("status").eq("instance_id", "999").execute.return_value = Mock(
            data=[{"status": "deprovisioned"}] if exists else []
        )
        claim = mock_supabase.table().update().eq()
        claim.eq("status", "deprovisioned").execute.return_value = Mock(data=[])
        claim.eq.reset_mock()

        response = client.post("/system/provision", json={"instance_id": "999"}, headers=valid_auth_header)

        assert response.status_code == status
        assert response.json()["detail"] == detail
        if exists:
            claim.eq.assert_called_once_with("status", "deprovisioned")
        else:
            claim.eq.assert_not_called()

    def test_provision_kubectl_not_found(
        self, client: TestClient, mock_supabase: MagicMock, mock_kubectl: AsyncMock, valid_auth_header: dict
    ):
        """Test provisioning when kubectl is not available."""
        # Setup
        mock_supabase.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])
        mock_kubectl.side_effect = FileNotFoundError()

        provision_data = {"subscription_id": "sub_test_123", "account_id": "acc_test_123"}

        # Make request
        response = client.post("/system/provision", json=provision_data, headers=valid_auth_header)

        # Verify
        assert response.status_code == 503
        assert "Kubectl command not found" in response.json()["detail"]

    def test_provision_helm_failure(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """Test provisioning when helm deployment fails."""
        # Setup
        mock_supabase.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])
        mock_helm.return_value = (1, "", "Helm error")  # Failure

        provision_data = {"subscription_id": "sub_test_123", "account_id": "acc_test_123"}

        # Make request
        response = client.post("/system/provision", json=provision_data, headers=valid_auth_header)

        # Verify
        assert response.status_code == 500
        assert "Helm install failed" in response.json()["detail"]

    def test_provision_not_ready_with_background_task(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """Test provisioning when deployment is not immediately ready."""
        # Setup
        mock_supabase.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])
        mock_wait_for_deployment.return_value = False  # Not ready

        provision_data = {"subscription_id": "sub_test_123", "account_id": "acc_test_123"}

        # Make request
        response = client.post("/system/provision", json=provision_data, headers=valid_auth_header)

        # Verify
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "getting ready" in data["message"]

    @pytest.mark.usefixtures("byok_start_db")
    def test_start_instance_success(
        self,
        client: TestClient,
        mock_kubectl: AsyncMock,
        mock_check_deployment: AsyncMock,
        mock_update_status: Mock,
        valid_auth_header: dict,
    ):
        """Test starting an instance successfully."""
        # Make request
        response = client.post("/system/instances/123/start", headers=valid_auth_header)

        # Verify
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "started successfully" in data["message"]

        # Verify the full tenant stack was started in dependency order.
        mock_kubectl.assert_has_awaits(
            [
                call(["scale", "deployment/tuwunel-123", "--replicas=1"], namespace="mindroom-instances"),
                call(["scale", "deployment/mindroom-123", "--replicas=1"], namespace="mindroom-instances"),
            ]
        )
        assert mock_kubectl.await_count == 2
        mock_update_status.assert_called_with(123, "running")

    def test_start_instance_not_found(
        self, client: TestClient, mock_check_deployment: AsyncMock, valid_auth_header: dict
    ):
        """Test starting a non-existent instance."""
        # Setup
        mock_check_deployment.return_value = False

        # Make request
        response = client.post("/system/instances/999/start", headers=valid_auth_header)

        # Verify
        assert response.status_code == 404
        assert "not found" in response.json()["detail"]

    @pytest.mark.usefixtures("byok_start_db")
    def test_start_instance_kubectl_failure(
        self, client: TestClient, mock_kubectl: AsyncMock, mock_check_deployment: AsyncMock, valid_auth_header: dict
    ):
        """Test starting instance when kubectl fails."""
        # Setup
        mock_kubectl.return_value = (1, "", "kubectl error")

        # Make request
        response = client.post("/system/instances/123/start", headers=valid_auth_header)

        # Verify
        assert response.status_code == 500
        assert "Failed to start instance" in response.json()["detail"]

    @pytest.mark.usefixtures("byok_start_db")
    def test_start_instance_requires_full_stack_scale_success(
        self,
        client: TestClient,
        mock_kubectl: AsyncMock,
        mock_check_deployment: AsyncMock,
        mock_update_status: Mock,
        valid_auth_header: dict,
    ):
        """Test start only marks running after Tuwunel and MindRoom are both scaled."""
        # Setup
        mock_kubectl.side_effect = [(0, "tuwunel scaled", ""), (1, "", "mindroom error")]

        # Make request
        response = client.post("/system/instances/123/start", headers=valid_auth_header)

        # Verify
        assert response.status_code == 500
        assert "Failed to start instance" in response.json()["detail"]
        mock_kubectl.assert_has_awaits(
            [
                call(["scale", "deployment/tuwunel-123", "--replicas=1"], namespace="mindroom-instances"),
                call(["scale", "deployment/mindroom-123", "--replicas=1"], namespace="mindroom-instances"),
            ]
        )
        mock_update_status.assert_not_called()

    def test_stop_instance_success(
        self,
        client: TestClient,
        mock_kubectl: AsyncMock,
        mock_check_deployment: AsyncMock,
        mock_update_status: Mock,
        valid_auth_header: dict,
    ):
        """Test stopping an instance successfully."""
        # Make request
        response = client.post("/system/instances/123/stop", headers=valid_auth_header)

        # Verify
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "stopped successfully" in data["message"]

        # Verify the app stops before the homeserver to avoid reconnect churn.
        mock_kubectl.assert_has_awaits(
            [
                call(["scale", "deployment/mindroom-123", "--replicas=0"], namespace="mindroom-instances"),
                call(["scale", "deployment/tuwunel-123", "--replicas=0"], namespace="mindroom-instances"),
            ]
        )
        assert mock_kubectl.await_count == 2
        mock_update_status.assert_called_with(123, "stopped")

    def test_stop_instance_not_found(
        self, client: TestClient, mock_check_deployment: AsyncMock, valid_auth_header: dict
    ):
        """Test stopping a non-existent instance."""
        # Setup
        mock_check_deployment.return_value = False

        # Make request
        response = client.post("/system/instances/999/stop", headers=valid_auth_header)

        # Verify
        assert response.status_code == 404
        assert "not found" in response.json()["detail"]

    def test_restart_instance_success(
        self, client: TestClient, mock_kubectl: AsyncMock, mock_check_deployment: AsyncMock, valid_auth_header: dict
    ):
        """Test restarting an instance successfully."""
        # Make request
        response = client.post("/system/instances/123/restart", headers=valid_auth_header)

        # Verify
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "restarted successfully" in data["message"]

        # Verify both tenant deployments were restarted.
        mock_kubectl.assert_has_awaits(
            [
                call(["rollout", "restart", "deployment/tuwunel-123"], namespace="mindroom-instances"),
                call(["rollout", "restart", "deployment/mindroom-123"], namespace="mindroom-instances"),
            ]
        )
        assert mock_kubectl.await_count == 2

    def test_restart_instance_not_found(
        self, client: TestClient, mock_check_deployment: AsyncMock, valid_auth_header: dict
    ):
        """Test restarting a non-existent instance."""
        # Setup
        mock_check_deployment.return_value = False

        # Make request
        response = client.post("/system/instances/999/restart", headers=valid_auth_header)

        # Verify
        assert response.status_code == 404
        assert "not found" in response.json()["detail"]

    def test_uninstall_instance_success(
        self,
        client: TestClient,
        mock_helm: AsyncMock,
        mock_kubectl: AsyncMock,
        valid_auth_header: dict,
    ):
        """Uninstall removes the release, volumes, out-of-release Secrets, and the OpenRouter key."""
        instance = {"instance_id": 123, "status": "running", "openrouter_key_hash": "hash_123"}
        sb = FakeSupabase({"instances": [instance]})
        with (
            patch("backend.deps.supabase", sb),
            patch("backend.services.provisioner_service.OPENROUTER_PROVISIONING_API_KEY", "sk-or-v1-management"),
            patch("backend.services.provisioner_service.delete_openrouter_key") as delete_key,
        ):
            response = client.delete("/system/instances/123/uninstall", headers=valid_auth_header)

        # Verify
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "uninstalled successfully" in data["message"]
        # Note: instance_id is not in ActionResult model, so it won't be in response

        # Verify helm was called
        mock_helm.assert_called_with(["uninstall", "instance-123", "--namespace=mindroom-instances"])
        mock_kubectl.assert_has_calls(
            [
                call(
                    [
                        "delete",
                        "pvc",
                        "mindroom-storage-123",
                        "tuwunel-storage-123",
                        "--ignore-not-found",
                        "--wait=false",
                    ],
                    namespace="mindroom-instances",
                ),
                call(
                    [
                        "delete",
                        "secret",
                        "mindroom-api-keys-123",
                        "mindroom-primary-api-key-123",
                        "--ignore-not-found",
                        "--wait=false",
                    ],
                    namespace="mindroom-instances",
                ),
            ]
        )
        delete_key.assert_called_once_with(management_api_key="sk-or-v1-management", key_hash="hash_123")
        assert instance["openrouter_key_hash"] is None
        assert instance["status"] == "deprovisioned"

    @pytest.mark.usefixtures("mock_kubectl")
    def test_uninstall_instance_already_uninstalled(
        self,
        client: TestClient,
        mock_helm: AsyncMock,
        valid_auth_header: dict,
    ):
        """Uninstall succeeds when neither the release nor the database row exists."""
        # Setup
        mock_helm.return_value = (1, "", "release not found")

        # Make request
        with patch("backend.deps.supabase", FakeSupabase()):
            response = client.delete("/system/instances/123/uninstall", headers=valid_auth_header)

        # Verify - should succeed
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True

    def test_uninstall_instance_failure(self, client: TestClient, mock_helm: AsyncMock, valid_auth_header: dict):
        """Test uninstalling when helm fails."""
        # Setup
        mock_helm.return_value = (1, "", "some other error")

        # Make request
        response = client.delete("/system/instances/123/uninstall", headers=valid_auth_header)

        # Verify
        assert response.status_code == 500
        assert "Failed to uninstall instance" in response.json()["detail"]

    @pytest.mark.usefixtures("mock_helm", "mock_kubectl")
    def test_uninstall_roster_cleanup_failure_does_not_mark_deprovisioned(self, client, valid_auth_header):
        ready_at = "2026-11-28T00:00:00Z"
        instance = {"instance_id": 123, "status": "running", "multi_user_ready_at": ready_at}
        sb = FakeSupabase({"instances": [instance]})
        table = sb.table

        def fail_roster_query(name):
            if name == "instance_members":
                assert instance["multi_user_ready_at"] is None
                msg = "Member cleanup failed"
                raise RuntimeError(msg)
            return table(name)

        with patch("backend.deps.supabase", sb), patch.object(sb, "table", fail_roster_query):
            response = client.delete("/system/instances/123/uninstall", headers=valid_auth_header)

        assert response.status_code == 500
        assert "Member cleanup failed" in response.json()["detail"]
        assert instance["status"] == "running"
        assert instance["multi_user_ready_at"] is None

    def test_sync_instances_no_instances(self, client: TestClient, valid_auth_header: dict):
        """Test syncing with no instances."""
        with patch("backend.routes.provisioner.ensure_supabase", return_value=FakeSupabase()):
            response = client.post("/system/sync-instances", headers=valid_auth_header)

        # Verify
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 0
        assert data["synced"] == 0
        assert data["errors"] == 0
        assert data["updates"] == []

    def test_rate_limiting(self, client: TestClient, valid_auth_header: dict):
        """Test rate limiting on provisioner endpoints."""
        # The provision endpoint has a limit of 5/minute
        responses = []
        for _ in range(7):
            response = client.post("/system/provision", json={}, headers=valid_auth_header)
            responses.append(response.status_code)

        # At least one should be rate limited (429)
        assert 429 in responses

    def test_provision_database_insert_failure(
        self, client: TestClient, mock_supabase: MagicMock, valid_auth_header: dict
    ):
        """Test provisioning when database insert fails."""
        # Setup
        mock_supabase.table().insert().execute.return_value = Mock(data=[])

        provision_data = {"subscription_id": "sub_test_123", "account_id": "acc_test_123"}

        # Make request
        response = client.post("/system/provision", json=provision_data, headers=valid_auth_header)

        # Verify
        assert response.status_code == 500
        assert "Failed to insert instance" in response.json()["detail"]

    def test_provision_with_free_tier(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_kubectl: AsyncMock,
        mock_helm: AsyncMock,
        mock_wait_for_deployment: AsyncMock,
        valid_auth_header: dict,
        mock_config,
    ):
        """Test provisioning with free tier."""
        # Setup
        mock_supabase.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])

        provision_data = {
            "subscription_id": None,  # Free tier might not have subscription
            "account_id": "acc_test_123",
            "tier": "free",
        }

        # Make request
        response = client.post("/system/provision", json=provision_data, headers=valid_auth_header)

        # Verify
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["customer_id"] == "123"


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["remote_key", "secret_value"])
async def test_provisioning_recovers_an_unusable_stored_key(missing: str) -> None:
    from backend.services.provisioner_service import _provision_openrouter_key

    db = _stored_key_db(150 if missing == "remote_key" else 15)
    operations = []

    def request(method, url, headers, body):
        operations.append(method)
        if method == "PATCH":
            assert missing == "remote_key"
            return 404, b"{}"
        if method == "DELETE":
            return (404, b"{}") if missing == "remote_key" else (200, b'{"deleted": true}')
        assert method == "POST"
        assert db.row("instances", instance_id="123")["openrouter_key_hash"] is None
        return 201, json.dumps(
            {
                "key": "replacement",
                "data": {
                    "hash": "new_hash",
                    "label": "replacement",
                    "limit": 15,
                    "limit_reset": "monthly",
                },
            }
        ).encode()

    with (
        patch("backend.services.provisioner_service.OPENROUTER_PROVISIONING_API_KEY", "test-management"),
        patch("backend.services.provisioner_service._existing_instance_secret_value", AsyncMock(return_value="")),
        patch("backend.openrouter._send_http_request", side_effect=request),
    ):
        key, created = await _provision_openrouter_key(
            sb=db,
            account_id="acc_123",
            instance_id="123",
            tier="hobby",
            existing_instance_row=db.row("instances", instance_id="123"),
            namespace="test",
        )
    assert key == "replacement"
    assert created.hash == "new_hash"
    assert operations == (["PATCH", "DELETE", "POST"] if missing == "remote_key" else ["DELETE", "POST"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        pytest.param(
            httpx.Response(503, json={"rooms": {"lobby": _PUBLIC_LOBBY, "personal": _ABSENT_PERSONAL}}),
            id="unavailable",
        ),
        pytest.param(httpx.Response(200, json={"status": "ready", "multi_user_rooms_ready": True}), id="legacy-ready"),
        pytest.param(httpx.Response(200, json={"rooms": []}), id="malformed-rooms"),
        pytest.param(httpx.Response(200, text="not JSON"), id="invalid-json"),
        pytest.param(
            httpx.Response(
                200, json={"rooms": {"lobby": {**_PUBLIC_LOBBY, "exists": 1}, "personal": _ABSENT_PERSONAL}}
            ),
            id="lobby-exists-must-be-boolean",
        ),
        pytest.param(
            httpx.Response(
                200, json={"rooms": {"lobby": _PUBLIC_LOBBY, "personal": {"configured": True, "exists": False}}}
            ),
            id="configured-personal-not-created",
        ),
        pytest.param(
            httpx.Response(
                200,
                json={
                    "rooms": {
                        "lobby": _PUBLIC_LOBBY,
                        "personal": {
                            "exists": True,
                            "join_rule": "invite",
                            "history_visibility": "world_readable",
                        },
                    }
                },
            ),
            id="invite-only-room-with-public-history",
        ),
        pytest.param(
            httpx.Response(
                200, json={"rooms": {"lobby": _PUBLIC_LOBBY, "personal": {"exists": True, "join_rule": "invite"}}}
            ),
            id="missing-history-visibility",
        ),
    ],
)
async def test_check_instance_multi_user_rooms_ready_fails_closed(response):
    client_factory = partial(httpx.AsyncClient, transport=httpx.MockTransport(lambda request: response))
    with (
        patch.object(provisioner_service, "INSTANCE_CREDENTIALS_ENCRYPTION_SECRET", "test-root"),
        patch.object(provisioner_service.httpx, "AsyncClient", client_factory),
    ):
        assert not await provisioner_service.check_instance_multi_user_rooms_ready(
            "456", "https://456.api.example.test"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("oidc_enabled", "rooms_ready"), [("true", False), ("true", True), ("false", True)])
async def test_sync_only_stamps_running_instance_with_oidc_and_live_rooms_ready(oidc_enabled, rooms_ready):
    row = {"instance_id": 456, "api_url": "https://456.api.example.test", "status": "running"}
    sb = FakeSupabase({"instances": [row]})
    deployment = {"spec": {"replicas": 1}, "status": {"readyReplicas": 1, "availableReplicas": 1, "updatedReplicas": 1}}
    ready_request = Mock(side_effect=partial(_room_policy_response, rooms_ready))
    client_factory = partial(httpx.AsyncClient, transport=httpx.MockTransport(ready_request))
    with (
        patch.object(provisioner_service, "get_deployment", return_value=deployment),
        patch.object(provisioner_service, "INSTANCE_CREDENTIALS_ENCRYPTION_SECRET", "test-root"),
        patch.object(provisioner_service, "INSTANCE_MATRIX_OIDC_ENABLED", oidc_enabled),
        patch.object(provisioner_service.httpx, "AsyncClient", client_factory),
    ):
        assert await provisioner_service.sync_instance_status(sb, 456, "running") is None
        operator_key = provisioner_service._stable_instance_secret("operator-api-key", "456")
    if oidc_enabled == "true":
        ready_request.assert_called_once()
        request = ready_request.call_args.args[0]
        assert str(request.url) == f"{row['api_url']}/api/matrix/room-policies?key=lobby&key=personal"
        assert request.headers["Authorization"] == f"Bearer {operator_key}"
    else:
        ready_request.assert_not_called()
    assert (row.get("multi_user_ready_at") is not None) is (rooms_ready and oidc_enabled == "true")


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["provider-key", "secret", "revoked-key"])
async def test_unpaid_reprovision_cannot_reissue_a_trial_key(missing: str) -> None:
    db = _stored_key_db(15)
    row = db.row("instances", instance_id="123")
    row["openrouter_key_created_at"] = "2026-11-01T00:00:00Z"
    with (
        patch.object(
            provisioner_service,
            "set_openrouter_key_limit",
            side_effect=OpenRouterKeyNotFoundError("missing") if missing == "provider-key" else None,
        ),
        patch.object(provisioner_service, "_existing_instance_secret_value", AsyncMock(return_value="")),
        patch.object(provisioner_service, "delete_openrouter_key") as delete_key,
        patch.object(provisioner_service, "create_openrouter_key") as create_key,
    ):
        if missing == "revoked-key":
            await provisioner_service.revoke_instance_openrouter_key(db, "123")
            delete_key.reset_mock()
        for _ in range(2):
            with pytest.raises(HTTPException, match="cannot replace"):
                await provisioner_service._provision_openrouter_key(
                    sb=db,
                    account_id="owner",
                    instance_id="123",
                    tier="hobby",
                    existing_instance_row=row,
                    namespace="test",
                    subscription={"status": "active", "stripe_subscription_id": "sub_recheckout"},
                )
    create_key.assert_not_called()
    delete_key.assert_not_called()
    assert row["openrouter_key_hash"] == (None if missing == "revoked-key" else "old_hash")
    assert row["openrouter_key_created_at"] == "2026-11-01T00:00:00Z"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "old_limit", "amount", "fails"),
    [("trialing", 150, 0, False), ("active", 15, 0, False), ("active", 15, 0, True), ("active", 15, 15, False)],
)
async def test_start_lowers_an_unpaid_key_before_it_can_scale(
    status: str, old_limit: int, amount: int, fails: bool
) -> None:
    db = _stored_key_db(old_limit)
    row = db.row("instances", instance_id="123")
    row.update(subscription_id="local_1", status="stopped", tier="hobby")
    db.tables["subscriptions"] = [
        {"id": "local_1", "stripe_subscription_id": "sub_1", "status": status, "tier": "hobby"}
    ]
    db.tables["payments"] = [{"subscription_id": "sub_1", "amount": amount, "status": "succeeded"}]
    calls = Mock()
    scale = AsyncMock(wraps=calls.scale)
    with (
        patch.object(provisioner_service, "ensure_supabase", return_value=db),
        patch.object(provisioner_service, "_require_deployment", AsyncMock()),
        patch.object(provisioner_service, "_scale_tenant_deployments", scale),
        patch.object(provisioner_service, "_background_mark_running_when_ready", AsyncMock()),
        patch.object(provisioner_service, "set_openrouter_key_limit", calls.limit),
    ):
        if fails:
            calls.limit.side_effect = OpenRouterError("PATCH failed")
            with pytest.raises(HTTPException, match="PATCH failed"):
                await provisioner_service.start_instance(123)
            scale.assert_not_awaited()
            assert row["status"] == "stopped"
        else:
            await provisioner_service.start_instance(123)
            assert [c[0] for c in calls.mock_calls] == (["scale"] if amount else ["limit", "scale"])
            assert row["openrouter_key_limit_usd"] == (old_limit if amount else 5)
            assert row["openrouter_key_limit_reset"] == ("monthly" if amount else "none")
    if amount:
        calls.limit.assert_not_called()
    else:
        assert calls.limit.call_args.kwargs["limit_usd"] == 5
        assert calls.limit.call_args.kwargs["limit_reset"] is None
