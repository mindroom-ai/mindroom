"""Real integration tests for provisioner that actually test functionality."""

import base64
import json
import os
from datetime import datetime
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from fastapi import Request

# Set test environment before importing any modules that use config
os.environ["PLATFORM_DOMAIN"] = "test.mindroom.chat"
os.environ["ENVIRONMENT"] = "test"

from backend.services import provisioner_service  # noqa: E402
from tests.fake_supabase import FakeSupabase


class TestProvisionerCommandValidation:
    """Test that we generate correct Kubernetes and Helm commands."""

    @pytest.mark.asyncio
    async def test_kubectl_namespace_creation_command_structure(self):
        """Verify the actual kubectl command we generate is valid."""
        from backend.k8s import run_kubectl

        # Capture the actual command that would be executed
        captured_cmd = []

        async def mock_exec(*cmd, **kwargs):
            captured_cmd.extend(cmd)
            mock_proc = Mock()
            mock_proc.returncode = 0

            async def mock_communicate():
                return (b"", b"")

            mock_proc.communicate = mock_communicate
            return mock_proc

        with patch("asyncio.create_subprocess_exec", mock_exec):
            await run_kubectl(["create", "namespace", "test-namespace"])

            # Verify the ACTUAL command structure
            assert captured_cmd[0] == "kubectl"
            assert captured_cmd[1] == "create"
            assert captured_cmd[2] == "namespace"
            assert captured_cmd[3] == "test-namespace"

            # Verify we don't have typos like "deleet" or "naemspace"
            assert "delete" not in captured_cmd or captured_cmd[1] == "delete"
            assert all(arg != "deleet" for arg in captured_cmd)

    @pytest.mark.asyncio
    async def test_helm_install_command_validates_required_values(self):
        """Verify Helm command includes all required values."""
        from backend.routes.provisioner import provision_instance

        captured_helm_args = []
        captured_secret_manifests = []
        captured_secret_patches = []
        operations = []

        async def capture_helm_command(args):
            captured_helm_args.append(args)
            operations.append("helm")
            return (0, "Success", "")

        async def capture_kubectl_command(args, namespace=None):
            if args[:2] == ["apply", "-f"]:
                captured_secret_manifests.append(json.loads(Path(args[2]).read_text(encoding="utf-8")))
                operations.append("secret")
            if args[:3] == ["get", "secret", "mindroom-api-keys-123"] and "--ignore-not-found" not in args:
                # The live Secret still holds the platform key written by older releases.
                live_keys = [*captured_secret_manifests[-1]["stringData"], "supabase_service_key"]
                return (0, " ".join(live_keys), "")
            if args[:2] == ["patch", "secret"]:
                captured_secret_patches.append(json.loads(args[args.index("-p") + 1]))
            return (0, "Success", "")

        with (
            patch("backend.routes.provisioner.PROVISIONER_API_KEY", "test-key"),
            patch.multiple(
                "backend.services.provisioner_service",
                PROVISIONER_API_KEY="test-key",
                INSTANCE_BASE_DOMAIN="test.mindroom.chat",
            ),
        ):
            with patch("backend.services.provisioner_service.run_helm", side_effect=capture_helm_command):
                with patch("backend.services.provisioner_service.run_kubectl", side_effect=capture_kubectl_command):
                    with patch("backend.routes.provisioner.ensure_supabase") as mock_sb:
                        # Minimal mocking - just database
                        mock_sb.return_value.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])

                        # Run actual provisioning
                        await provision_instance(
                            Request({"type": "http", "path": "/system/provision"}),
                            {"subscription_id": "sub-123", "account_id": "acc-123", "tier": "byok"},
                            "Bearer test-key",  # authorization
                            None,  # background_tasks
                        )

        # Validate the ACTUAL helm command structure
        helm_args = captured_helm_args[0]

        # Critical: Verify --set arguments are correct
        set_args = {}
        set_string_args = {}
        set_file_args = {}
        for i, arg in enumerate(helm_args):
            if arg == "--set":
                key_value = helm_args[i + 1]
                key, value = key_value.split("=", 1)
                set_args[key] = value
            if arg == "--set-string":
                key, value = helm_args[i + 1].split("=", 1)
                set_string_args[key] = value
            if arg == "--set-file":
                key, value = helm_args[i + 1].split("=", 1)
                set_file_args[key] = value

        # These MUST be present and correct
        assert "customer" in set_args
        assert set_args["customer"] == "123"
        assert "baseDomain" in set_args
        # The domain should be test.mindroom.chat in test environment
        assert set_args["baseDomain"] == "test.mindroom.chat"
        assert "supabaseUrl" in set_args

        assert set_args["instanceSecrets.create"] == "false"
        assert set_args["instanceSecrets.name"] == "mindroom-api-keys-123"
        assert "instanceSecrets.hash" in set_string_args
        assert helm_args[helm_args.index("--history-max") + 1] == "2"
        assert "openrouter_key" not in set_args
        assert "openai_key" not in set_args
        assert "sandbox_proxy_token" not in set_args
        assert "credentials_encryption_key" not in set_args
        assert "matrix_registration_shared_secret" not in set_args
        assert "platform_sso_secret" not in set_args
        assert set_file_args == {}

        secret_data = captured_secret_manifests[0]["stringData"]
        assert secret_data["sandbox_proxy_token"]
        assert secret_data["credentials_encryption_key"]
        assert secret_data["matrix_registration_shared_secret"]
        assert secret_data["platform_sso_secret"]
        assert secret_data["platform_sso_secret"] != secret_data["matrix_registration_shared_secret"]
        assert "supabase_service_key" not in secret_data
        # Before Helm so restarted pods read new values; after Helm in case legacy pruning deleted it.
        assert operations == ["secret", "helm", "secret"]
        assert captured_secret_manifests[0] == captured_secret_manifests[1]
        # Stale-key cleanup removes only the retired platform key, never a key the provisioner still writes.
        assert captured_secret_patches == [{"data": {"supabase_service_key": None}}] * 2

    def test_instance_secrets_are_stable_and_instance_scoped(self):
        """Provisioner-derived instance secrets should be stable without being shared across tenants."""
        with patch.multiple(
            provisioner_service,
            INSTANCE_CREDENTIALS_ENCRYPTION_SECRET="root-secret",
            PROVISIONER_API_KEY="fallback-secret",
        ):
            first = provisioner_service._instance_credentials_encryption_key("123")
            second = provisioner_service._instance_credentials_encryption_key("123")
            other = provisioner_service._instance_credentials_encryption_key("456")
            registration_secret = provisioner_service._instance_matrix_registration_shared_secret("123")
            platform_sso_secret = provisioner_service.instance_platform_sso_secret("123")
            other_platform_sso_secret = provisioner_service.instance_platform_sso_secret("456")

        assert first == second
        assert first != other
        assert first != registration_secret
        assert platform_sso_secret not in {first, registration_secret, other_platform_sso_secret}
        assert len(base64.urlsafe_b64decode(f"{first}=")) == 32
        assert len(base64.urlsafe_b64decode(f"{registration_secret}=")) == 32

    @pytest.mark.asyncio
    async def test_instance_secret_apply_uses_private_manifest_file(self):
        """Provisioner should apply Secret manifests from a private temporary file."""
        captured = {}

        async def capture_kubectl_command(args, namespace=None):
            if args[:2] == ["apply", "-f"]:
                path = Path(args[2])
                captured["mode"] = path.stat().st_mode & 0o777
                captured["manifest"] = json.loads(path.read_text(encoding="utf-8"))
                return (0, "Success", "")
            return (0, "credentials_encryption_key ", "")

        with patch.object(provisioner_service, "run_kubectl", side_effect=capture_kubectl_command):
            await provisioner_service._apply_instance_secret(
                "123", "mindroom-instances", {"credentials_encryption_key": "secret-key-value"}
            )

        assert captured["mode"] == 0o600
        assert captured["manifest"]["metadata"]["name"] == "mindroom-api-keys-123"
        assert captured["manifest"]["stringData"]["credentials_encryption_key"] == "secret-key-value"

    @pytest.mark.asyncio
    async def test_instance_secret_apply_removes_keys_no_longer_written(self):
        """Re-applying must delete retired keys such as the old platform service key from tenant Secrets."""
        calls = []

        async def capture_kubectl_command(args, namespace=None):
            calls.append((args, namespace))
            if args[:2] == ["get", "secret"]:
                return (0, "credentials_encryption_key supabase_service_key ", "")
            return (0, "Success", "")

        with patch.object(provisioner_service, "run_kubectl", side_effect=capture_kubectl_command):
            await provisioner_service._apply_instance_secret(
                "123", "mindroom-instances", {"credentials_encryption_key": "secret-key-value"}
            )

        patch_args, patch_namespace = calls[-1]
        assert patch_args[:4] == ["patch", "secret", "mindroom-api-keys-123", "--type=merge"]
        assert json.loads(patch_args[5]) == {"data": {"supabase_service_key": None}}
        assert patch_namespace == "mindroom-instances"
        assert "secret-key-value" not in " ".join(arg for args, _ in calls for arg in args)

    @pytest.mark.asyncio
    async def test_instance_secret_apply_skips_patch_without_stale_keys(self):
        """An up-to-date Secret needs no follow-up patch."""
        calls = []

        async def capture_kubectl_command(args, namespace=None):
            calls.append(args)
            if args[:2] == ["get", "secret"]:
                return (0, "credentials_encryption_key ", "")
            return (0, "Success", "")

        with patch.object(provisioner_service, "run_kubectl", side_effect=capture_kubectl_command):
            await provisioner_service._apply_instance_secret(
                "123", "mindroom-instances", {"credentials_encryption_key": "secret-key-value"}
            )

        assert [args[0] for args in calls] == ["apply", "get"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rooms_ready", [False, True])
    async def test_helm_install_command_honors_instance_overrides(self, rooms_ready):
        """Provisioner should forward configured instance chart overrides to Helm."""
        from backend.routes.provisioner import provision_instance

        captured_helm_args = []
        captured_secret_manifests = []
        account_id = "11111111-1111-4111-8111-111111111111"
        instance = {"instance_id": "123", "account_id": account_id, "status": "running"}
        owner = {"id": account_id, "email": "changed@example.com"}
        db = FakeSupabase(
            {
                "accounts": [owner],
                "instances": [instance],
                "instance_members": [
                    {
                        "instance_id": "123",
                        "account_id": account_id,
                        "status": "active",
                        "role": "owner",
                        "matrix_localpart": "frozen",
                    }
                ],
            }
        )
        checks = []

        def readiness(request: httpx.Request) -> httpx.Response:
            checks.append(request)
            # The pod can be ready before the runtime can verify the hosted rooms.
            if len(checks) == 1:
                return httpx.Response(503)
            return httpx.Response(
                200,
                json={
                    "rooms": {
                        "lobby": {
                            "configured": True,
                            "exists": True,
                            "join_rule": "public" if rooms_ready else "invite",
                        },
                        "personal": {"configured": False, "exists": False},
                    }
                },
            )

        client_factory = partial(httpx.AsyncClient, transport=httpx.MockTransport(readiness))

        async def capture_helm_command(args):
            assert captured_secret_manifests[0]["stringData"]["mindroom_api_key"]
            captured_helm_args.append(args)
            return (0, "Success", "")

        async def capture_kubectl_command(args, namespace=None):
            if args[:2] == ["apply", "-f"]:
                captured_secret_manifests.append(json.loads(Path(args[2]).read_text(encoding="utf-8")))
            return (0, "", "")

        with (
            patch("backend.routes.provisioner.PROVISIONER_API_KEY", "test-key"),
            patch.multiple(
                "backend.services.provisioner_service",
                PROVISIONER_API_KEY="test-key",
                PLATFORM_DOMAIN="platform.example.test",
                INSTANCE_BASE_DOMAIN="local",
                INSTANCE_CREDENTIALS_ENCRYPTION_SECRET="test-root",
                INSTANCE_STORAGE_CLASS_NAME="standard",
                INSTANCE_MINDROOM_IMAGE="ghcr.io/mindroom-ai/mindroom:latest",
                INSTANCE_MINDROOM_IMAGE_PULL_POLICY="IfNotPresent",
                INSTANCE_IMAGE_PULL_SECRET_NAMES="ghcr-pull, secondary-pull",
                INSTANCE_TUWUNEL_IMAGE="ghcr.io/mindroom-ai/mindroom-tuwunel:latest",
                INSTANCE_TUWUNEL_IMAGE_PULL_POLICY="IfNotPresent",
                INSTANCE_TRUSTED_UPSTREAM_AUTH_ENABLED="true",
                INSTANCE_TRUSTED_UPSTREAM_EMAIL_DOMAIN="example.com",
                INSTANCE_TRUSTED_UPSTREAM_EMAIL_TO_MATRIX_USER_ID_TEMPLATE="@{localpart}:example.org",
                INSTANCE_TRUSTED_UPSTREAM_JWT_HEADER="X-Trusted-Jwt",
                INSTANCE_TRUSTED_UPSTREAM_JWKS_URL="https://issuer.example/jwks",
                INSTANCE_TRUSTED_UPSTREAM_JWT_AUDIENCE="mindroom-dashboard",
                INSTANCE_TRUSTED_UPSTREAM_JWT_ISSUER="https://issuer.example",
                INSTANCE_TRUSTED_UPSTREAM_JWT_EMAIL_CLAIM="email",
                INSTANCE_TRUSTED_UPSTREAM_JWT_USER_ID_CLAIM="sub",
                INSTANCE_TRUSTED_UPSTREAM_JWT_MATRIX_USER_ID_CLAIM="matrix_user_id",
                INSTANCE_MATRIX_OIDC_ENABLED="true",
                INSTANCE_MATRIX_OIDC_ISSUER="https://api.mindroom.chat/matrix-oidc",
                INSTANCE_MATRIX_OIDC_CLIENT_ID="mindroom-matrix",
                INSTANCE_MATRIX_OIDC_CLIENT_SECRET="matrix-client-secret",
            ),
            patch("backend.services.provisioner_service.run_helm", side_effect=capture_helm_command),
            patch("backend.services.provisioner_service.run_kubectl", side_effect=capture_kubectl_command),
            patch("backend.services.provisioner_service.wait_for_deployment_ready", return_value=True),
            patch("backend.routes.provisioner.ensure_supabase", return_value=db),
            patch.object(provisioner_service.httpx, "AsyncClient", client_factory),
            patch.object(provisioner_service.anyio, "sleep", AsyncMock()),
        ):
            await provision_instance(
                Request({"type": "http", "path": "/system/provision"}),
                {"instance_id": "123", "subscription_id": "sub-123", "account_id": account_id, "tier": "byok"},
                "Bearer test-key",
                None,
            )

        helm_args = captured_helm_args[0]
        set_args = {}
        set_string_args = {}
        set_file_args = {}
        for i, arg in enumerate(helm_args):
            if arg == "--set":
                key, value = helm_args[i + 1].split("=", 1)
                set_args[key] = value
            if arg == "--set-string":
                key, value = helm_args[i + 1].split("=", 1)
                set_string_args[key] = value
            if arg == "--set-file":
                key, value = helm_args[i + 1].split("=", 1)
                set_file_args[key] = value

        assert set_args["baseDomain"] == "local"
        assert set_args["platformDomain"] == "platform.example.test"
        assert set_args["storageClassName"] == "standard"
        assert set_args["mindroom_image"] == "ghcr.io/mindroom-ai/mindroom:latest"
        assert set_args["mindroom_image_pull_policy"] == "IfNotPresent"
        assert "imagePullSecrets[0].name" not in set_args
        assert set_string_args["imagePullSecrets[0].name"] == "ghcr-pull"
        assert set_string_args["imagePullSecrets[1].name"] == "secondary-pull"
        assert set_args["tuwunel_image"] == "ghcr.io/mindroom-ai/mindroom-tuwunel:latest"
        assert set_args["tuwunel_image_pull_policy"] == "IfNotPresent"
        assert set_args["trustedUpstreamAuth.enabled"] == "true"
        assert set_args["trustedUpstreamAuth.emailDomain"] == "example.com"
        assert set_args["trustedUpstreamAuth.emailToMatrixUserIdTemplate"] == "@{localpart}:example.org"
        assert set_args["trustedUpstreamAuth.jwtHeader"] == "X-Trusted-Jwt"
        assert set_args["trustedUpstreamAuth.jwksUrl"] == "https://issuer.example/jwks"
        assert set_args["trustedUpstreamAuth.jwtAudience"] == "mindroom-dashboard"
        assert set_args["trustedUpstreamAuth.jwtIssuer"] == "https://issuer.example"
        assert set_args["trustedUpstreamAuth.jwtEmailClaim"] == "email"
        assert set_args["trustedUpstreamAuth.jwtUserIdClaim"] == "sub"
        assert set_args["trustedUpstreamAuth.jwtMatrixUserIdClaim"] == "matrix_user_id"
        assert set_args["matrixOidc.enabled"] == "true"
        assert "roomDefaults.joinPolicy" not in set_args
        assert set_args["roomDefaults.listed"] == "false"
        assert set_string_args["matrixAutoJoinRoomKeys[0]"] == "lobby"
        assert set_string_args["administrators[0]"] == "@frozen:123.local"
        assert set_string_args["roomDefaults.admins[0]"] == "@frozen:123.local"
        assert set_string_args["roomDefaults.inviteUsers[0]"] == "@frozen:123.local"
        assert instance["status"] == "running"
        assert len(checks) == (2 if rooms_ready else 5)
        secret_data = captured_secret_manifests[0]["stringData"]
        operator_key = secret_data["mindroom_api_key"]
        for request in checks:
            assert request.method == "GET"
            assert str(request.url) == "https://123.api.local/api/matrix/room-policies?key=lobby&key=personal"
            assert request.headers["Authorization"] == f"Bearer {operator_key}"
        if rooms_ready:
            assert datetime.fromisoformat(instance["multi_user_ready_at"]).tzinfo is not None
        else:
            assert instance.get("multi_user_ready_at") is None
        assert set_args["matrixOidc.issuer"] == "https://api.mindroom.chat/matrix-oidc"
        assert set_args["matrixOidc.clientId"] == "mindroom-matrix"
        assert set_args["instanceSecrets.create"] == "false"
        assert set_args["instanceSecrets.name"] == "mindroom-api-keys-123"
        assert set_string_args["instanceSecrets.hash"] == provisioner_service._instance_secret_hash(secret_data)
        assert set_args["operatorApiKeyEnabled"] == "true"
        assert operator_key not in " ".join(helm_args)
        assert "mindroom_api_key" not in " ".join(helm_args)
        assert "matrix-client-secret" not in " ".join(helm_args)
        assert set_file_args == {}
        assert captured_secret_manifests[0]["stringData"]["matrix_oidc_client_secret"] == "matrix-client-secret"
        assert captured_secret_manifests[0]["stringData"]["matrix_registration_shared_secret"]

    @pytest.mark.asyncio
    async def test_reprovision_preserves_existing_pvc_storage_class(self):
        """Re-provisioning must not try to mutate bound PVC storage classes."""
        from backend.routes.provisioner import provision_instance

        captured_helm_args = []

        async def capture_helm_command(args):
            captured_helm_args.append(args)
            return (0, "Success", "")

        async def capture_kubectl_command(args, namespace=None):
            if args[:2] == ["get", "pvc"]:
                return (
                    0,
                    json.dumps(
                        {
                            "items": [
                                {
                                    "metadata": {"name": "mindroom-storage-1"},
                                    "spec": {"storageClassName": "local-path"},
                                },
                                {"metadata": {"name": "tuwunel-storage-1"}, "spec": {"storageClassName": "local-path"}},
                            ]
                        }
                    ),
                    "",
                )
            return (0, "", "")

        with (
            patch("backend.routes.provisioner.PROVISIONER_API_KEY", "test-key"),
            patch.multiple(
                "backend.services.provisioner_service",
                PROVISIONER_API_KEY="test-key",
                INSTANCE_STORAGE_CLASS_NAME="hcloud-volumes",
            ),
            patch("backend.services.provisioner_service.run_helm", side_effect=capture_helm_command),
            patch("backend.services.provisioner_service.run_kubectl", side_effect=capture_kubectl_command),
            patch("backend.services.provisioner_service.wait_for_deployment_ready", return_value=True),
            patch("backend.routes.provisioner.ensure_supabase") as mock_sb,
        ):
            mock_sb.return_value.table().update().eq().execute.return_value = Mock(data=[{"instance_id": "1"}])

            await provision_instance(
                Request({"type": "http", "path": "/system/provision"}),
                {"subscription_id": "sub-123", "account_id": "acc-123", "tier": "free", "instance_id": "1"},
                "Bearer test-key",
                None,
            )

        set_args = {}
        for i, arg in enumerate(captured_helm_args[0]):
            if arg == "--set":
                key, value = captured_helm_args[0][i + 1].split("=", 1)
                set_args[key] = value

        assert set_args["storageClassName"] == "local-path"

    @pytest.mark.asyncio
    async def test_kubectl_scale_command_uses_correct_syntax(self):
        """Verify scale commands use correct Kubernetes syntax."""
        from backend.routes.provisioner import stop_instance_provisioner

        captured_kubectl_args = []

        async def capture_kubectl(args, namespace=None):
            captured_kubectl_args.append((args, namespace))
            return (0, "Success", "")

        with (
            patch("backend.routes.provisioner.PROVISIONER_API_KEY", "test-key"),
            patch("backend.services.provisioner_service.PROVISIONER_API_KEY", "test-key"),
        ):
            with patch("backend.services.provisioner_service.run_kubectl", side_effect=capture_kubectl):
                with patch("backend.services.provisioner_service.check_deployment_exists", return_value=True):
                    await stop_instance_provisioner(
                        Request({"type": "http", "path": "/system/instances/123/stop"}), 123, "Bearer test-key"
                    )

        assert captured_kubectl_args == [
            (["scale", "deployment/mindroom-123", "--replicas=0"], "mindroom-instances"),
            (["scale", "deployment/tuwunel-123", "--replicas=0"], "mindroom-instances"),
        ]


class TestInstanceStatusUpdates:
    """Best-effort instance status writes."""

    def test_concurrent_status_updates_each_report_success(self):
        """Status updates from several threads at once each report success."""
        import threading

        from backend.services.instances_data import update_instance_status

        instance_id = 999
        results = []

        class _DummyTable:
            def update(self, *args, **kwargs):  # noqa: ANN002, ANN003
                return self

            def eq(self, *args, **kwargs):  # noqa: ANN002, ANN003
                return self

            def execute(self):  # noqa: ANN001
                return Mock(data=[{"status": "running"}])

        class _DummySB:
            def table(self, *args, **kwargs):  # noqa: ANN002, ANN003
                return _DummyTable()

        def update_state(new_state):
            success = update_instance_status(instance_id, new_state)
            results.append((new_state, success))

        with patch("backend.services.instances_data.ensure_supabase", return_value=_DummySB()):
            # Simulate concurrent updates
            threads = [
                threading.Thread(target=update_state, args=("running",)),
                threading.Thread(target=update_state, args=("stopped",)),
                threading.Thread(target=update_state, args=("error",)),
            ]

            for t in threads:
                t.start()
            for t in threads:
                t.join()

        assert sorted(results) == [("error", True), ("running", True), ("stopped", True)]


class TestProvisionerErrorRecovery:
    """Test real error scenarios and recovery mechanisms."""

    @pytest.mark.asyncio
    async def test_failed_helm_install_marks_the_instance_error(self):
        """A failed Helm install fails the provision and records the instance as errored, so it can be retried."""
        from fastapi import HTTPException

        from backend.routes.provisioner import provision_instance

        async def helm_with_failure(args):
            return (1, "", "Error: timed out waiting for deployment")

        with (
            patch("backend.routes.provisioner.PROVISIONER_API_KEY", "test-key"),
            patch("backend.services.provisioner_service.PROVISIONER_API_KEY", "test-key"),
        ):
            with patch("backend.services.provisioner_service.run_helm", side_effect=helm_with_failure):
                with patch("backend.routes.provisioner.ensure_supabase") as mock_sb:
                    mock_sb.return_value.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])
                    mock_sb.return_value.table().update().eq().execute.return_value = Mock()

                    with patch("backend.services.provisioner_service.run_kubectl") as mock_kubectl:
                        mock_kubectl.return_value = (0, "Success", "")

                        with pytest.raises(HTTPException, match="Helm install failed"):
                            await provision_instance(
                                Request({"type": "http", "path": "/system/provision"}),
                                {"subscription_id": "sub-123", "account_id": "acc-123"},
                                "Bearer test-key",  # authorization
                                None,  # background_tasks
                            )

                    assert mock_sb.return_value.table().update.call_args.args[0]["status"] == "error"

    @pytest.mark.asyncio
    async def test_failed_provision_keeps_the_shared_namespace(self):
        """A failed provision never deletes the namespace that every tenant instance shares."""
        from backend.routes.provisioner import provision_instance

        namespace_deleted = False

        async def track_namespace_operations(args, namespace=None):
            nonlocal namespace_deleted
            if args[0] == "delete" and args[1] == "namespace":
                namespace_deleted = True
            return (0, "Success", "")

        with (
            patch("backend.routes.provisioner.PROVISIONER_API_KEY", "test-key"),
            patch("backend.services.provisioner_service.PROVISIONER_API_KEY", "test-key"),
        ):
            with patch("backend.services.provisioner_service.run_kubectl", side_effect=track_namespace_operations):
                with patch("backend.services.provisioner_service.run_helm") as mock_helm:
                    # Make Helm fail after namespace creation
                    mock_helm.return_value = (1, "", "Deployment failed")

                    with patch("backend.routes.provisioner.ensure_supabase") as mock_sb:
                        mock_sb.return_value.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])

                        with pytest.raises(Exception, match="Helm install failed"):
                            await provision_instance(
                                Request({"type": "http", "path": "/system/provision"}),
                                {"subscription_id": "sub-123", "account_id": "acc-123"},
                                "Bearer test-key",  # authorization
                                None,  # background_tasks
                            )

        assert not namespace_deleted


class TestProvisionerRealScenarios:
    """Test real-world scenarios that have broken production systems."""

    @pytest.mark.asyncio
    async def test_provision_with_resource_quota_exceeded(self):
        """Test when namespace exceeds resource quotas."""
        from backend.routes.provisioner import provision_instance

        with (
            patch("backend.routes.provisioner.PROVISIONER_API_KEY", "test-key"),
            patch("backend.services.provisioner_service.PROVISIONER_API_KEY", "test-key"),
        ):
            with patch("backend.services.provisioner_service.run_helm") as mock_helm:
                # Real Kubernetes quota error
                mock_helm.return_value = (
                    1,
                    "",
                    "Error: failed to create resource: exceeded quota: compute-resources, requested: requests.cpu=2, used: requests.cpu=8, limited: requests.cpu=10",
                )

                with (
                    patch("backend.services.provisioner_service.run_kubectl", return_value=(0, "Success", "")),
                    patch("backend.routes.provisioner.ensure_supabase") as mock_sb,
                ):
                    mock_sb.return_value.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])

                    with pytest.raises(Exception) as exc_info:
                        await provision_instance(
                            Request({"type": "http", "path": "/system/provision"}),
                            {"subscription_id": "sub-123", "tier": "byok"},
                            "Bearer test-key",  # authorization
                            None,  # background_tasks
                        )

                    # Should surface quota error to help debugging
                    assert "quota" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_unreachable_cluster_is_not_a_missing_deployment(self):
        """A kubectl failure raises instead of reporting the deployment missing, which would redeploy or fail it."""
        from backend.k8s import check_deployment_exists

        with patch("backend.k8s.run_kubectl") as mock_kubectl:
            mock_kubectl.return_value = (0, "", "")
            assert await check_deployment_exists("123") is False

            mock_kubectl.return_value = (1, "", "The connection to the server was refused")
            with pytest.raises(RuntimeError, match="connection to the server was refused"):
                await check_deployment_exists("123")

    @pytest.mark.asyncio
    async def test_provision_with_pvc_mount_failure(self):
        """Test when PersistentVolumeClaim cannot be mounted."""
        from backend.k8s import wait_for_deployment_ready

        # Real scenario: PVC stuck in pending
        with patch("backend.k8s.run_kubectl") as mock_kubectl:
            # rollout status returns non-zero when deployment is not ready
            mock_kubectl.return_value = (
                1,  # Non-zero return code indicates failure
                "",
                'error: deployment "mindroom-test-instance" exceeded its progress deadline',
            )

            ready = await wait_for_deployment_ready("test-instance", timeout_seconds=5)
            assert ready is False, "Should detect PVC mount failures"


class TestProvisionerObservability:
    """Test that we can observe and debug provisioner operations."""

    @pytest.mark.asyncio
    async def test_provision_generates_traceable_logs(self):
        """Test that operations generate traceable log entries."""
        from backend.routes.provisioner import provision_instance

        # Capture logs
        with (
            patch("backend.routes.provisioner.PROVISIONER_API_KEY", "test-key"),
            patch("backend.services.provisioner_service.PROVISIONER_API_KEY", "test-key"),
        ):
            with patch("backend.services.provisioner_service.logger") as mock_logger:
                with patch("backend.routes.provisioner.ensure_supabase") as mock_sb:
                    mock_sb.return_value.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])
                    mock_sb.return_value.table().update().eq().execute.return_value = Mock()

                    with patch("backend.services.provisioner_service.run_kubectl") as mock_kubectl:
                        mock_kubectl.return_value = (0, "Success", "")

                        with patch("backend.services.provisioner_service.run_helm") as mock_helm:
                            mock_helm.return_value = (0, "Deployed", "")

                            with patch("backend.services.provisioner_service.wait_for_deployment_ready") as mock_wait:
                                mock_wait.return_value = True

                                await provision_instance(
                                    Request({"type": "http", "path": "/system/provision"}),
                                    {"subscription_id": "sub-123", "account_id": "acc-123"},
                                    "Bearer test-key",  # authorization
                                    None,  # background_tasks
                                )

            # Verify critical operations are logged
            log_messages = [str(call) for call in mock_logger.info.call_args_list]

            # Should log instance ID for tracing
            assert any("123" in msg for msg in log_messages), "Instance ID not in logs"

            # Should log subscription for debugging
            assert any("sub-123" in msg for msg in log_messages), "Subscription not in logs"

            # Should log tier for capacity planning
            assert any("tier" in msg.lower() for msg in log_messages), "Tier not in logs"

    @pytest.mark.asyncio
    async def test_provision_failures_include_debugging_context(self):
        """Test that failures include enough context for debugging."""
        from backend.routes.provisioner import provision_instance

        with (
            patch("backend.routes.provisioner.PROVISIONER_API_KEY", "test-key"),
            patch("backend.services.provisioner_service.PROVISIONER_API_KEY", "test-key"),
        ):
            with patch("backend.services.provisioner_service.run_kubectl") as mock_kubectl:
                mock_kubectl.return_value = (0, "Success", "")

                with patch("backend.services.provisioner_service.run_helm") as mock_helm:
                    mock_helm.return_value = (1, "", "Connection refused")

                    with patch("backend.routes.provisioner.ensure_supabase") as mock_sb:
                        mock_sb.return_value.table().insert().execute.return_value = Mock(data=[{"instance_id": "123"}])
                        mock_sb.return_value.table().update().eq().execute.return_value = Mock()

                        with pytest.raises(Exception) as exc_info:
                            await provision_instance(
                                Request({"type": "http", "path": "/system/provision"}),
                                {"subscription_id": "sub-123", "account_id": "acc-123", "tier": "byok"},
                                "Bearer test-key",  # authorization
                                None,  # background_tasks
                            )

                error = str(exc_info.value)

                # Error should include debugging context - helm failure message
                assert "helm" in error.lower() or "deploy" in error.lower()
                assert "failed" in error.lower() or "refused" in error.lower()
