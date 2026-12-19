"""Tests for centralized runtime env classification and projection."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

import pytest

from mindroom import constants, runtime_env_policy
from mindroom.api import sandbox_exec
from mindroom.workers.backends.dedicated_launch import DedicatedWorkerLayout, dedicated_worker_startup_runtime_paths
from mindroom.workers.backends.docker import configure_docker_worker_backend
from mindroom.workers.backends.kubernetes import configure_kubernetes_worker_backend

_POLICY_OWNED_ENV_PREFIXES = (
    "MINDROOM_CREDENTIAL_SEEDS_",
    "MINDROOM_DOCKER_WORKER_",
    "MINDROOM_KUBERNETES_WORKER_",
    "MINDROOM_SANDBOX_",
    "MINDROOM_SHARED_CREDENTIALS_",
    "MINDROOM_WORKER_BACKEND",
)
_POLICY_OWNED_ENV_EXTRA_NAMES = frozenset(
    {
        *runtime_env_policy.AWS_ENV_BY_KEY.values(),
        *runtime_env_policy.VERTEXAI_CLAUDE_ENV_BY_KEY.values(),
    },
)
_PYTHON_STRING_LITERAL_RE = re.compile(
    r"""(?P<prefix>[rubfRUBF]*)?(?P<quote>["'])(?P<value>[A-Z][A-Z0-9_]+)(?P=quote)""",
)
_PROJECTION_MATRIX_EXPECTATIONS = {
    runtime_env_policy.ALLOW_UNAUTHENTICATED_DASHBOARD_ENV: {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": False,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": False,
    },
    runtime_env_policy.MATRIX_APPSERVICE_TOKEN_ENV: {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": False,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": False,
    },
    runtime_env_policy.MATRIX_APPSERVICE_TOKEN_FILE_ENV: {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": False,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": False,
    },
    runtime_env_policy.MATRIX_MANAGED_ACCOUNT_AUTH_ENV: {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": False,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": False,
    },
    runtime_env_policy.CONTROL_STATE_PATH_ENV: {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": False,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": False,
    },
    runtime_env_policy.SESSION_STORAGE_PATH_ENV: {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": False,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": False,
    },
    runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV: {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": False,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": False,
    },
    runtime_env_policy.AWS_ENV_BY_KEY["access_key"]: {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": True,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": True,
    },
    runtime_env_policy.AWS_ENV_BY_KEY["secret_key"]: {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": True,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": True,
    },
    runtime_env_policy.AWS_ENV_BY_KEY["session_token"]: {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": True,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": True,
    },
    runtime_env_policy.AWS_ENV_BY_KEY["region"]: {
        "public_worker_startup_env": True,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": True,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": True,
    },
    runtime_env_policy.AWS_ENV_BY_KEY["default_region"]: {
        "public_worker_startup_env": True,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": True,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": True,
    },
    runtime_env_policy.AWS_ENV_BY_KEY["profile"]: {
        "public_worker_startup_env": True,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": True,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": True,
    },
    "GOOGLE_APPLICATION_CREDENTIALS": {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": True,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": True,
    },
    "GOOGLE_SERVICE_ACCOUNT_FILE": {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": True,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": True,
    },
    "GOOGLE_DELEGATED_USER": {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": True,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": True,
    },
    runtime_env_policy.KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY["extra_env_json"]: {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": False,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": False,
    },
    runtime_env_policy.KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY["storage_subpath_prefix"]: {
        "public_worker_startup_env": True,
        "isolated_worker_runtime_env": True,
        "trusted_tool_runtime_paths": True,
        "execution_tool_runtime_paths": True,
        "shell_passthrough_env": False,
    },
    runtime_env_policy.SANDBOX_RUNTIME_ENV_BY_KEY["proxy_token"]: {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": False,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": False,
    },
    runtime_env_policy.SHARED_CREDENTIALS_PATH_ENV: {
        "public_worker_startup_env": True,
        "isolated_worker_runtime_env": True,
        "trusted_tool_runtime_paths": True,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": True,
    },
    "OPENAI_API_KEY": {
        "public_worker_startup_env": False,
        "isolated_worker_runtime_env": False,
        "trusted_tool_runtime_paths": True,
        "execution_tool_runtime_paths": False,
        "shell_passthrough_env": True,
    },
}


def _policy_owned_env_values(value: object) -> set[str]:
    if isinstance(value, str):
        if value.startswith(_POLICY_OWNED_ENV_PREFIXES) or value in _POLICY_OWNED_ENV_EXTRA_NAMES:
            return {value}
        return set()
    if isinstance(value, Mapping):
        values: set[str] = set()
        for item in value.values():
            values.update(_policy_owned_env_values(item))
        return values
    if isinstance(value, frozenset | tuple):
        values = set()
        for item in value:
            values.update(_policy_owned_env_values(item))
        return values
    return set()


def _runtime_policy_owned_env_names() -> set[str]:
    names: set[str] = set()
    for export_name in runtime_env_policy.__all__:
        names.update(_policy_owned_env_values(getattr(runtime_env_policy, export_name)))
    return names


def test_public_worker_startup_env_excludes_control_and_secret_values() -> None:
    """Public worker startup serialization keeps only non-secret runtime values."""
    env = {
        "MINDROOM_CONFIG_PATH": "/app/config.yaml",
        "MINDROOM_CONTROL_STATE_PATH": "/app/control-state",
        "MINDROOM_STORAGE_PATH": "/app/storage",
        "MINDROOM_SANDBOX_PROXY_TOKEN": "proxy-secret",
        "MINDROOM_SANDBOX_PROXY_URL": "http://runner.example.invalid",
        "MINDROOM_SANDBOX_PROXY_TOOLS": "*",
        "MINDROOM_SANDBOX_CREDENTIAL_POLICY_JSON": '{"shell":["github"]}',
        "MINDROOM_SANDBOX_SHARED_STORAGE_ROOT": "/shared/storage",
        "MINDROOM_SANDBOX_FUTURE_CONTROL": "future-control",
        "MINDROOM_SANDBOX_STARTUP_MANIFEST_PATH": "/app/.runtime/startup.json",
        "MINDROOM_SANDBOX_RUNNER_MODE": "true",
        "MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE": "subprocess",
        "MINDROOM_SANDBOX_RUNNER_PORT": "8766",
        "MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS": "45",
        "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "worker-key",
        "MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT": "/app/worker/workers/worker-key",
        "MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX": "workers",
        "MINDROOM_CREDENTIAL_SEEDS_JSON": "{}",
        "MINDROOM_API_KEY": "runtime-secret",
        "OPENAI_API_KEY": "provider-secret",
        "SERVICE_TOKEN": "service-secret",
        "APP_PASSWORD": "password",
        "DATABASE_URL": "postgres://primary",
        "MINDROOM_EVENT_CACHE_DATABASE_URL": "postgres://cache",
        "MINDROOM_KUBERNETES_WORKER_ENV_JSON": json.dumps({"OPENAI_API_KEY": "nested-secret"}),
        "MINDROOM_KUBERNETES_WORKER_LABELS_JSON": "{}",
        "MINDROOM_KUBERNETES_WORKER_ANNOTATIONS_JSON": "{}",
        "MATRIX_HOMESERVER": "https://matrix.example.invalid",
        "OPENAI_BASE_URL": "https://models.example.invalid/v1",
        "DO_NOT_TRACK": "1",
        "POD_NAMESPACE": "mindroom",
        "CUSTOMER_ID": "customer-123",
        "AWS_ACCESS_KEY_ID": "aws-access-id",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "AWS_SESSION_TOKEN": "aws-session",
        "AWS_REGION": "us-east-1",
        "AWS_DEFAULT_REGION": "us-west-2",
        "AWS_PROFILE": "dev-profile",
    }

    result = runtime_env_policy.public_worker_startup_env(env)

    assert result == {
        "MINDROOM_CONFIG_PATH": "/app/config.yaml",
        "MINDROOM_STORAGE_PATH": "/app/storage",
        "MATRIX_HOMESERVER": "https://matrix.example.invalid",
        "OPENAI_BASE_URL": "https://models.example.invalid/v1",
        "DO_NOT_TRACK": "1",
        "POD_NAMESPACE": "mindroom",
        "CUSTOMER_ID": "customer-123",
        "AWS_REGION": "us-east-1",
        "AWS_DEFAULT_REGION": "us-west-2",
        "AWS_PROFILE": "dev-profile",
        "MINDROOM_SANDBOX_RUNNER_MODE": "true",
        "MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE": "subprocess",
        "MINDROOM_SANDBOX_RUNNER_PORT": "8766",
        "MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS": "45",
        "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "worker-key",
        "MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT": "/app/worker/workers/worker-key",
        "MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX": "workers",
    }


def test_public_runtime_paths_do_not_reintroduce_worker_local_file_secret_paths(tmp_path: Path) -> None:
    """Public startup serialization never re-admits ambient file-secret env vars."""
    storage_root = tmp_path / "worker"
    projected_secret = storage_root / ".runtime" / "file-secrets" / "OPENAI_API_KEY_FILE" / "openai.key"
    stray_secret = tmp_path / "other" / ".runtime" / "file-secrets" / "GITHUB_TOKEN_FILE" / "token"
    runtime_paths = constants.resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=storage_root,
        process_env={
            "OPENAI_API_KEY_FILE": str(projected_secret),
            "GITHUB_TOKEN_FILE": str(stray_secret),
            "MATRIX_HOMESERVER": "https://matrix.example.invalid",
        },
    )

    assert runtime_env_policy.public_worker_startup_env(runtime_paths.process_env) == {
        "MATRIX_HOMESERVER": "https://matrix.example.invalid",
    }

    public_runtime = constants.serialize_public_runtime_paths(runtime_paths)

    assert public_runtime["process_env"] == {"MATRIX_HOMESERVER": "https://matrix.example.invalid"}


def test_shell_passthrough_globs_do_not_expose_runtime_control_env() -> None:
    """Explicit broad shell passthrough still denies runtime control material."""
    env = {
        "MINDROOM_CONFIG_PATH": "/app/config.yaml",
        "MINDROOM_STORAGE_PATH": "/app/storage",
        "MINDROOM_SANDBOX_PROXY_TOKEN": "runner-secret",
        "MINDROOM_SANDBOX_RUNNER_MODE": "true",
        "MINDROOM_KUBERNETES_WORKER_IMAGE": "ghcr.io/mindroom-ai/mindroom:latest",
        "MINDROOM_KUBERNETES_WORKER_ENV_JSON": "{}",
        "MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX": "workers",
        "MINDROOM_USER_SELECTED": "allowed",
        "PUBLIC_TOOL_VALUE": "allowed",
    }

    assert runtime_env_policy.shell_passthrough_env(env, patterns=("MINDROOM_*",)) == {
        "MINDROOM_CONFIG_PATH": "/app/config.yaml",
        "MINDROOM_STORAGE_PATH": "/app/storage",
        "MINDROOM_USER_SELECTED": "allowed",
    }
    assert runtime_env_policy.shell_passthrough_env(env, patterns=("*",)) == {
        "MINDROOM_CONFIG_PATH": "/app/config.yaml",
        "MINDROOM_STORAGE_PATH": "/app/storage",
        "MINDROOM_USER_SELECTED": "allowed",
        "PUBLIC_TOOL_VALUE": "allowed",
    }


def test_env_projection_matrix_documents_sensitive_runtime_boundaries(tmp_path: Path) -> None:
    """Sensitive and credential-adjacent env names should have one documented projection policy."""
    process_env = {name: f"process:{name}" for name in _PROJECTION_MATRIX_EXPECTATIONS}
    env_file_values = {name: f"envfile:{name}" for name in _PROJECTION_MATRIX_EXPECTATIONS}
    config_path = tmp_path / "config.yaml"
    runtime_paths = constants.RuntimePaths(
        config_path=config_path,
        config_dir=tmp_path,
        env_path=tmp_path / ".env",
        storage_root=tmp_path / "storage",
        process_env=process_env,
        env_file_values=env_file_values,
    )
    trusted_tool_runtime_paths = sandbox_exec.tool_runtime_paths_with_request_env(
        runtime_paths,
        {},
        include_base_execution_env=True,
    )
    execution_tool_runtime_paths = sandbox_exec.tool_runtime_paths_with_request_env(
        runtime_paths,
        {},
        include_base_execution_env=False,
    )
    public_worker_startup_env = runtime_env_policy.public_worker_startup_env(process_env)
    isolated_worker_runtime_env = runtime_env_policy.isolated_worker_runtime_env(process_env)
    shell_passthrough_env = runtime_env_policy.shell_passthrough_env(process_env, patterns=("*",))

    actual = {
        name: {
            "public_worker_startup_env": name in public_worker_startup_env,
            "isolated_worker_runtime_env": name in isolated_worker_runtime_env,
            "trusted_tool_runtime_paths": trusted_tool_runtime_paths.env_value(name) is not None,
            "execution_tool_runtime_paths": execution_tool_runtime_paths.env_value(name) is not None,
            "shell_passthrough_env": name in shell_passthrough_env,
        }
        for name in _PROJECTION_MATRIX_EXPECTATIONS
    }

    assert actual == _PROJECTION_MATRIX_EXPECTATIONS


def test_the_user_appservice_token_never_reaches_a_worker(tmp_path: Path) -> None:
    """The token that lets an agent act as a person stays in the primary, out of every worker and tool env."""
    names = {
        runtime_env_policy.MATRIX_USER_APPSERVICE_TOKEN_ENV,
        runtime_env_policy.MATRIX_USER_APPSERVICE_TOKEN_FILE_ENV,
    }
    env = {name: f"value:{name}" for name in names}
    runtime_paths = constants.RuntimePaths(
        config_path=tmp_path / "config.yaml",
        config_dir=tmp_path,
        env_path=tmp_path / ".env",
        storage_root=tmp_path / "storage",
        process_env=env,
        env_file_values=env,
    )
    tool_runtime_paths = [
        sandbox_exec.tool_runtime_paths_with_request_env(runtime_paths, {}, include_base_execution_env=include_base)
        for include_base in (True, False)
    ]

    assert runtime_env_policy.public_worker_startup_env(env) == {}
    assert runtime_env_policy.isolated_worker_runtime_env(env) == {}
    assert runtime_env_policy.worker_extra_env(env) == {}
    assert runtime_env_policy.shell_passthrough_env(env, patterns=("*",)) == {}
    assert {name for paths in tool_runtime_paths for name in names if paths.env_value(name) is not None} == set()


def test_execution_runtime_env_keeps_safe_runtime_values_and_drops_runner_control() -> None:
    """Sandbox execution reconstruction uses the centralized control deny policy."""
    env = {
        "MINDROOM_CONFIG_PATH": "/app/config.yaml",
        "MINDROOM_STORAGE_PATH": "/app/storage",
        "MINDROOM_SANDBOX_PROXY_TOKEN": "runner-secret",
        "MINDROOM_SANDBOX_RUNNER_MODE": "true",
        "MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS": "45",
        "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "worker-key",
        "MINDROOM_SANDBOX_CREDENTIAL_POLICY_JSON": '{"shell":["github"]}',
        "MINDROOM_SANDBOX_FUTURE_CONTROL": "future-control",
        "MINDROOM_SHARED_CREDENTIALS_PATH": "/app/storage/.shared_credentials",
        "MATRIX_HOMESERVER": "https://matrix.example.invalid",
    }

    result = runtime_env_policy.isolated_worker_runtime_env(env)

    assert "MINDROOM_SANDBOX_PROXY_TOKEN" not in result
    assert "MINDROOM_SANDBOX_CREDENTIAL_POLICY_JSON" not in result
    assert "MINDROOM_SANDBOX_FUTURE_CONTROL" not in result
    assert result["MINDROOM_SANDBOX_RUNNER_MODE"] == "true"
    assert result["MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS"] == "45"
    assert result["MINDROOM_SANDBOX_DEDICATED_WORKER_KEY"] == "worker-key"
    assert result["MINDROOM_SHARED_CREDENTIALS_PATH"] == "/app/storage/.shared_credentials"
    assert result["MATRIX_HOMESERVER"] == "https://matrix.example.invalid"


def test_sandbox_runner_startup_process_env_keeps_ambient_values_and_drops_control() -> None:
    """Non-dedicated runner startup rehydration preserves ambient env without control material."""
    env = {
        "TEST_EXECUTION_ENV": "worker-visible",
        "MINDROOM_NAMESPACE": "alpha1234",
        "MINDROOM_SANDBOX_PROXY_TOKEN": "runner-secret",
        "MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE": "subprocess",
        "MINDROOM_SANDBOX_RUNNER_MODE": "true",
        "MINDROOM_SANDBOX_RUNNER_PORT": "8766",
        "MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS": "9",
        "MINDROOM_SANDBOX_SHARED_STORAGE_ROOT": "/shared/storage",
        "MINDROOM_SANDBOX_WORKER_ENDPOINT": "/api/sandbox-runner",
        "MINDROOM_SANDBOX_WORKER_IDLE_TIMEOUT_SECONDS": "60",
        "MINDROOM_SANDBOX_STARTUP_MANIFEST_PATH": "/app/.runtime/startup.json",
        "MINDROOM_KUBERNETES_WORKER_ENV_JSON": json.dumps({"OPENAI_API_KEY": "nested-secret"}),
        "MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX": "workers",
    }

    result = runtime_env_policy.sandbox_runner_startup_process_env(env)

    assert result == {
        "TEST_EXECUTION_ENV": "worker-visible",
        "MINDROOM_NAMESPACE": "alpha1234",
        "MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE": "subprocess",
        "MINDROOM_SANDBOX_RUNNER_MODE": "true",
        "MINDROOM_SANDBOX_RUNNER_PORT": "8766",
        "MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS": "9",
        "MINDROOM_SANDBOX_SHARED_STORAGE_ROOT": "/shared/storage",
        "MINDROOM_SANDBOX_WORKER_ENDPOINT": "/api/sandbox-runner",
        "MINDROOM_SANDBOX_WORKER_IDLE_TIMEOUT_SECONDS": "60",
    }


def test_sandbox_runner_runtime_state_keeps_dedicated_storage_subpath_prefix() -> None:
    """Dedicated runner subprocesses keep the worker storage prefix needed to resolve shared roots."""
    env = {
        "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "v1:tenant-123:shared:general",
        "MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT": "/shared/nested/workers/worker-dir",
        "MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX": "nested/workers",
        "MINDROOM_KUBERNETES_WORKER_ENV_JSON": json.dumps({"OPENAI_API_KEY": "nested-secret"}),
        "MINDROOM_SANDBOX_PROXY_TOKEN": "runner-secret",
    }

    assert runtime_env_policy.sandbox_runner_runtime_state_env(env) == {
        "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "v1:tenant-123:shared:general",
        "MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT": "/shared/nested/workers/worker-dir",
        "MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX": "nested/workers",
    }


def test_worker_backend_config_names_are_classified_and_filter_public_startup() -> None:
    """Only worker runtime state survives public startup filtering for backend config env names."""
    backend_names = {
        runtime_env_policy.WORKER_BACKEND_ENV,
        runtime_env_policy.SCRATCH_WORKER_BACKEND_ENV,
        runtime_env_policy.SCRATCH_WORKER_AUTH_TOKEN_ENV,
        *runtime_env_policy.KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY.values(),
        *runtime_env_policy.DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY.values(),
    }
    env = dict.fromkeys(backend_names, "value")

    assert all(runtime_env_policy._is_worker_backend_config_env_name(name) for name in backend_names)
    inode_flag = "MINDROOM_KUBERNETES_WORKER_RUNTIME_CLASS_PRESERVES_INODES"
    assert inode_flag in backend_names
    assert runtime_env_policy.worker_extra_env({inode_flag: "true"}) == {}
    assert runtime_env_policy.public_worker_startup_env(env) == {
        "MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX": "value",
    }
    assert runtime_env_policy.shell_passthrough_env(env, patterns=("*",)) == {}
    assert not any(runtime_env_policy.is_trusted_tool_runtime_env_file_name(name) for name in backend_names)


def test_sandbox_subprocess_system_env_uses_policy_allowlist() -> None:
    """Subprocess host env passthrough is centralized with the runtime env policy."""
    env = {
        "PATH": "/usr/bin",
        "PYTHONPATH": "/app/src",
        "HTTP_PROXY": "http://proxy.example.invalid",
        "TERM": "xterm-256color",
        "OPENAI_API_KEY": "provider-secret",
        "MINDROOM_SANDBOX_PROXY_TOKEN": "runner-secret",
        "MINDROOM_KUBERNETES_WORKER_ENV_JSON": json.dumps({"OPENAI_API_KEY": "nested-secret"}),
    }

    assert runtime_env_policy.sandbox_subprocess_system_env(env) == {
        "PATH": "/usr/bin",
        "PYTHONPATH": "/app/src",
        "HTTP_PROXY": "http://proxy.example.invalid",
    }


def test_sandbox_subprocess_system_env_excludes_host_cpu_thread_hints() -> None:
    """Host CPU/memory hint vars do not bypass Kubernetes worker gating through the subprocess system allowlist."""
    limit_env = {
        "MINDROOM_WORKER_CPUS": "4",
        "MINDROOM_WORKER_MEMORY_BYTES": "8589934592",
        "OMP_NUM_THREADS": "1",
        "PYTHON_CPU_COUNT": "1",
        "PYTEST_XDIST_AUTO_NUM_WORKERS": "1",
    }

    assert runtime_env_policy.sandbox_subprocess_system_env(limit_env) == {}
    assert runtime_env_policy.sandbox_shell_system_env(limit_env) == {}
    assert runtime_env_policy.isolated_worker_runtime_env(limit_env) == {
        "MINDROOM_WORKER_CPUS": "4",
        "MINDROOM_WORKER_MEMORY_BYTES": "8589934592",
    }
    assert runtime_env_policy.public_worker_startup_env(limit_env) == {
        "MINDROOM_WORKER_CPUS": "4",
        "MINDROOM_WORKER_MEMORY_BYTES": "8589934592",
    }
    assert runtime_env_policy.worker_extra_env(limit_env) == limit_env


def test_kubernetes_pod_limit_markers_never_leak_from_primary() -> None:
    """Kubernetes pod downward-API markers stay excluded from startup manifests, isolated env, passthrough, and extraEnv."""
    markers = {
        runtime_env_policy.KUBERNETES_POD_CPU_LIMIT_ENV: "4",
        runtime_env_policy.KUBERNETES_POD_MEMORY_LIMIT_BYTES_ENV: "8589934592",
    }

    assert runtime_env_policy.public_worker_startup_env(markers) == {}
    assert runtime_env_policy.isolated_worker_runtime_env(markers) == {}
    assert runtime_env_policy.sandbox_subprocess_system_env(markers) == {}
    assert runtime_env_policy.sandbox_shell_system_env(markers) == {}
    assert runtime_env_policy.shell_passthrough_env(markers, patterns=("*",)) == {}
    assert runtime_env_policy.worker_extra_env(markers) == {}
    assert not any(runtime_env_policy.is_trusted_tool_runtime_env_file_name(name) for name in markers)
    assert not any(runtime_env_policy.is_trusted_tool_runtime_process_env_name(name) for name in markers)


def test_worker_runtime_state_can_reintroduce_storage_subpath_after_backend_filtering() -> None:
    """Storage subpath is backend config when inherited, but explicit worker runtime state when re-added."""
    env = {
        "MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX": "workers",
        "MINDROOM_KUBERNETES_WORKER_IMAGE": "ghcr.io/mindroom-ai/mindroom:latest",
    }

    assert runtime_env_policy._is_worker_backend_config_env_name("MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX")
    assert runtime_env_policy._is_isolated_worker_runtime_env_name(
        "MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX",
    )
    assert runtime_env_policy.isolated_worker_runtime_env(env) == {
        "MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX": "workers",
    }


def test_worker_extra_env_drops_protected_controls_but_keeps_runner_timeout() -> None:
    """Kubernetes extra env may tune runner timeout without overriding generated worker controls."""
    env = {
        "HOME": "/unsafe/home",
        "MINDROOM_API_KEY": "runtime-api-key",
        "MINDROOM_CONFIG_PATH": "/unsafe/config.yaml",
        "MINDROOM_LOCAL_CLIENT_SECRET": "runtime-client-secret",
        "MINDROOM_PLATFORM_SSO_SECRET": "runtime-dashboard-signing-key",
        "MINDROOM_SHARED_CREDENTIALS_PATH": "/unsafe/shared-credentials",
        "MINDROOM_STORAGE_PATH": "/unsafe/storage",
        "MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS": "45",
        "MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT": "/unsafe/root",
        "MINDROOM_SANDBOX_PROXY_TOKEN": "unsafe-token",
        "MINDROOM_SANDBOX_STARTUP_MANIFEST_PATH": "/unsafe/startup.json",
        "MINDROOM_KUBERNETES_WORKER_ENV_JSON": json.dumps({"MINDROOM_SANDBOX_PROXY_TOKEN": "nested-token"}),
        "MINDROOM_KUBERNETES_WORKER_AUTH_SECRET_NAME": "primary-auth-secret",
        "DO_NOT_TRACK": "0",
        "PATH": "/unsafe/bin",
        "VIRTUAL_ENV": "/unsafe/venv",
        "MINDROOM_WORKER_TOOL_VALUE": "visible",
    }

    assert runtime_env_policy.worker_extra_env(env) == {
        "MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS": "45",
        "MINDROOM_WORKER_TOOL_VALUE": "visible",
    }


@pytest.mark.parametrize("name", ["MINDROOM_API_KEY", "MINDROOM_PLATFORM_SSO_SECRET"])
def test_dashboard_credentials_stay_out_of_tool_env(name: str) -> None:
    """Dashboard credentials and signing keys never reach shell passthrough or trusted tool env."""
    assert not runtime_env_policy.is_shell_passthrough_allowed_env_name(name)
    assert not runtime_env_policy.is_trusted_tool_runtime_process_env_name(name)
    assert not runtime_env_policy.is_trusted_tool_runtime_env_file_name(name)
    assert not runtime_env_policy._is_isolated_worker_runtime_env_name(name)


def test_runtime_control_env_literals_stay_in_policy_module() -> None:
    """Python callers should import centralized runtime env names from the policy module."""
    source_root = Path(__file__).resolve().parents[1] / "src" / "mindroom"
    allowed_path = source_root / "runtime_env_policy.py"
    policy_owned_env_names = _runtime_policy_owned_env_names()

    violations: dict[str, list[str]] = {}
    for path in source_root.rglob("*.py"):
        if path == allowed_path:
            continue
        text = path.read_text(encoding="utf-8")
        literal_names = {match.group("value") for match in _PYTHON_STRING_LITERAL_RE.finditer(text)}
        leaked_names = sorted(policy_owned_env_names & literal_names)
        if leaked_names:
            violations[str(path.relative_to(source_root))] = leaked_names

    assert violations == {}


def test_worker_computer_flag_survives_dedicated_startup_and_changes_backend_identity(tmp_path: Path) -> None:
    """Opt-in reaches both worker backends and invalidates cached backend configuration."""
    flag = runtime_env_policy.WORKER_COMPUTER_ENABLED_ENV
    env = {
        "MINDROOM_DOCKER_WORKER_IMAGE": "worker:test",
        "MINDROOM_DOCKER_WORKER_SECURITY_POLICY": "computer",
        "MINDROOM_KUBERNETES_WORKER_IMAGE": "worker:test",
        "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "storage",
    }
    disabled = constants.resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env=env,
    )
    enabled = constants.resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={**env, flag: "true"},
    )
    worker = dedicated_worker_startup_runtime_paths(
        DedicatedWorkerLayout(
            dedicated_root=str(tmp_path / "worker"),
            config_path=str(tmp_path / "worker-config.yaml"),
            worker_port=8766,
        ),
        worker_key="worker",
        process_env=enabled.process_env,
        env_file_values=enabled.env_file_values,
    )
    assert worker.env_flag(flag)
    assert runtime_env_policy.sandbox_runner_runtime_state_env(dict(worker.process_env))[flag] == "true"
    for configure in (configure_docker_worker_backend, configure_kubernetes_worker_backend):
        assert (
            configure(disabled, auth_token=None, storage_root=tmp_path).signature
            != configure(enabled, auth_token=None, storage_root=tmp_path).signature
        )


def test_computer_origins_remain_primary_runtime_configuration() -> None:
    """Browser origin policy must not enter worker startup or execution env."""
    env = {
        "MINDROOM_COMPUTER_ALLOWED_ORIGINS": '["https://chat.example.org"]',
        "MINDROOM_CONNECTIONS_ALLOWED_ORIGINS": '["https://chat.example.org"]',
    }
    assert runtime_env_policy.public_worker_startup_env(env) == {}
    assert runtime_env_policy.isolated_worker_runtime_env(env) == {}
    assert runtime_env_policy.worker_extra_env(env) == {}


def test_smtp_url_is_secret_env() -> None:
    """The SMTP URL carries a password, so no worker inherits it."""
    assert runtime_env_policy.public_worker_startup_env({"MINDROOM_SMTP_URL": "x"}) == {}
    assert runtime_env_policy.isolated_worker_runtime_env({"MINDROOM_SMTP_URL": "x"}) == {}
    assert not runtime_env_policy.is_shell_passthrough_allowed_env_name("MINDROOM_SMTP_URL")
    assert not runtime_env_policy._is_worker_extra_env_name("MINDROOM_SMTP_URL")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://proxy.example:3128", True),
        ("http://proxy.example:3128/", True),
        ("https://proxy.example:8443", True),
        ("socks5://proxy.example:1080", True),
        ("socks5h://proxy.example:1080", True),
        ("proxy.example:3128", True),
        ("https://proxy.example/?access_token=secret", False),
        ("http://proxy.example/token", False),
        ("http://proxy.example/#frag", False),
        ("http://proxy.example/;param=secret", False),
        ("ftp://proxy.example:21", False),
        ("http://user:pass@proxy.example:3128", False),
        ("socks5h://proxy.example:1080/?access_token=secret", False),
        ("http://proxy.example:badport", False),
        ("", False),
    ],
)
def test_is_credential_free_proxy_url(url: str, expected: bool) -> None:
    """Proxy URL allowlist accepts only credential-free http/https/socks5/socks5h origin URLs."""
    assert runtime_env_policy._is_credential_free_proxy_url(url) is expected


def test_sandbox_proxy_env_filters_reject_query_path_fragment_and_unsupported_schemes() -> None:
    """Sandbox proxy filters drop URLs carrying query strings, paths, fragments, or unsupported schemes."""
    env = {
        "HTTP_PROXY": "http://proxy.example:3128/",
        "HTTPS_PROXY": "https://proxy.example/?access_token=secret",
        "http_proxy": "http://proxy.example/token",
        "https_proxy": "http://proxy.example/#frag",
        "ALL_PROXY": "ftp://proxy.example:21",
        "all_proxy": "socks5h://proxy.example:1080",
        "NO_PROXY": "localhost,.svc",
    }
    expected = {
        "HTTP_PROXY": "http://proxy.example:3128/",
        "all_proxy": "socks5h://proxy.example:1080",
        "NO_PROXY": "localhost,.svc",
    }
    assert runtime_env_policy.strip_authenticated_proxy_env(env) == expected
    assert runtime_env_policy.sandbox_worker_extra_env(env) == expected
