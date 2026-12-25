"""Runtime, worker, sandbox, and tool environment-variable policy."""

from __future__ import annotations

import fnmatch
import os
import re
import sys
from collections.abc import Mapping  # noqa: TC003 - public annotations support typing.get_type_hints().
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import cast
from urllib.parse import urlparse

__all__ = [
    "ALLOW_UNAUTHENTICATED_DASHBOARD_ENV",
    "AWS_ENV_BY_KEY",
    "AZURE_OPENAI_ENV_BY_KEY",
    "COMPUTER_ALLOWED_ORIGINS_ENV",
    "CONNECTIONS_ALLOWED_ORIGINS_ENV",
    "CONTROL_STATE_PATH_ENV",
    "CREDENTIALS_ENCRYPTION_KEY_ENV",
    "CREDENTIAL_SEEDS_FILE_ENV",
    "CREDENTIAL_SEEDS_JSON_ENV",
    "DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY",
    "EGRESS_BROKER_ENV_BY_KEY",
    "ENV_TEMPLATE_PLACEHOLDERS",
    "KUBERNETES_POD_CPU_LIMIT_ENV",
    "KUBERNETES_POD_LIMIT_ENV_NAMES",
    "KUBERNETES_POD_MEMORY_LIMIT_BYTES_ENV",
    "KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY",
    "MATRIX_APPSERVICE_TOKEN_ENV",
    "MATRIX_APPSERVICE_TOKEN_FILE_ENV",
    "MATRIX_MANAGED_ACCOUNT_AUTH_ENV",
    "MATRIX_USER_APPSERVICE_TOKEN_ENV",
    "MATRIX_USER_APPSERVICE_TOKEN_FILE_ENV",
    "RUNNER_CA_BUNDLE_ENV",
    "SANDBOX_RUNTIME_ENV_BY_KEY",
    "SANDBOX_STARTUP_MANIFEST_PATH_ENV",
    "SCRATCH_WORKER_AUTH_TOKEN_ENV",
    "SCRATCH_WORKER_BACKEND_ENV",
    "SESSION_STORAGE_PATH_ENV",
    "SHARED_CREDENTIALS_PATH_ENV",
    "SHELL_NON_INTERACTIVE_ENV_DEFAULTS",
    "TAILNET_SSH_SECRET_ENV_NAMES",
    "VENDOR_TELEMETRY_ENV_VALUES",
    "VERTEXAI_CLAUDE_ENV_BY_KEY",
    "WORKER_BACKEND_ENV",
    "WORKER_COMPUTER_ENABLED_ENV",
    "credentials_encryption_key_value",
    "is_runtime_database_url_env_name",
    "is_shell_passthrough_allowed_env_name",
    "is_trusted_tool_runtime_env_file_name",
    "is_trusted_tool_runtime_process_env_name",
    "is_unset_env_value",
    "isolated_worker_runtime_env",
    "public_worker_startup_env",
    "sandbox_runner_runtime_state_env",
    "sandbox_runner_startup_process_env",
    "sandbox_shell_system_env",
    "sandbox_subprocess_system_env",
    "sandbox_worker_extra_env",
    "scrub_active_service_venv_env",
    "scrub_active_service_venv_path",
    "scrub_active_service_venv_path_prepends",
    "shell_passthrough_env",
    "shell_path_prepend_entries",
    "strip_authenticated_proxy_env",
    "worker_extra_env",
]

SANDBOX_STARTUP_MANIFEST_PATH_ENV = "MINDROOM_SANDBOX_STARTUP_MANIFEST_PATH"
CREDENTIAL_SEEDS_JSON_ENV = "MINDROOM_CREDENTIAL_SEEDS_JSON"
CREDENTIAL_SEEDS_FILE_ENV = "MINDROOM_CREDENTIAL_SEEDS_FILE"
CREDENTIALS_ENCRYPTION_KEY_ENV = "MINDROOM_CREDENTIALS_ENCRYPTION_KEY"
CONTROL_STATE_PATH_ENV = "MINDROOM_CONTROL_STATE_PATH"
ALLOW_UNAUTHENTICATED_DASHBOARD_ENV = "MINDROOM_ALLOW_UNAUTHENTICATED_DASHBOARD"
SESSION_STORAGE_PATH_ENV = "MINDROOM_SESSION_STORAGE_PATH"
SHARED_CREDENTIALS_PATH_ENV = "MINDROOM_SHARED_CREDENTIALS_PATH"
MATRIX_MANAGED_ACCOUNT_AUTH_ENV = "MATRIX_MANAGED_ACCOUNT_AUTH"
MATRIX_APPSERVICE_TOKEN_ENV = "MATRIX_APPSERVICE_TOKEN"  # noqa: S105 - environment variable name
MATRIX_APPSERVICE_TOKEN_FILE_ENV = "MATRIX_APPSERVICE_TOKEN_FILE"  # noqa: S105 - environment variable name
# The application-service token that lets an agent act in Matrix as the person it belongs to; only the primary reads it.
MATRIX_USER_APPSERVICE_TOKEN_ENV = "MATRIX_USER_APPSERVICE_TOKEN"  # noqa: S105 - environment variable name
MATRIX_USER_APPSERVICE_TOKEN_FILE_ENV = "MATRIX_USER_APPSERVICE_TOKEN_FILE"  # noqa: S105 - environment variable name
# The env names a sandbox runner reads its CA bundle from; the egress broker points them at its combined bundle.
RUNNER_CA_BUNDLE_ENV = ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "GIT_SSL_CAINFO")
AWS_ENV_BY_KEY: Mapping[str, str] = MappingProxyType(
    {
        "access_key": "AWS_ACCESS_KEY_ID",
        "secret_key": "AWS_SECRET_ACCESS_KEY",
        "session_token": "AWS_SESSION_TOKEN",
        "region": "AWS_REGION",
        "default_region": "AWS_DEFAULT_REGION",
        "profile": "AWS_PROFILE",
    },
)
VERTEXAI_CLAUDE_ENV_BY_KEY: Mapping[str, str] = MappingProxyType(
    {
        "project_id": "ANTHROPIC_VERTEX_PROJECT_ID",
        "region": "CLOUD_ML_REGION",
    },
)
AZURE_OPENAI_ENV_BY_KEY: Mapping[str, str] = MappingProxyType(
    {
        "api_key": "AZURE_OPENAI_API_KEY",
        "endpoint": "AZURE_OPENAI_ENDPOINT",
        "api_version": "AZURE_OPENAI_API_VERSION",
        "deployment": "AZURE_OPENAI_DEPLOYMENT",
    },
)
# Values the starter `.env` template writes for credentials the user must replace.
ENV_TEMPLATE_PLACEHOLDERS: Mapping[str, str] = MappingProxyType(
    {
        "ANTHROPIC_API_KEY": "your-anthropic-key-here",
        "OPENAI_API_KEY": "your-openai-key-here",
        "OPENROUTER_API_KEY": "your-openrouter-key-here",
        AZURE_OPENAI_ENV_BY_KEY["api_key"]: "your-azure-openai-key-here",
        AZURE_OPENAI_ENV_BY_KEY["endpoint"]: "https://your-resource.openai.azure.com",
        VERTEXAI_CLAUDE_ENV_BY_KEY["project_id"]: "your-gcp-project-id",
    },
)

# Deployment-level settings of the credential-injecting egress broker that runs
# inside the primary; an unset port leaves it disabled.
EGRESS_BROKER_ENV_BY_KEY: Mapping[str, str] = MappingProxyType(
    {
        "port": "MINDROOM_EGRESS_BROKER_PORT",
        "host": "MINDROOM_EGRESS_BROKER_HOST",
        "url": "MINDROOM_EGRESS_BROKER_URL",
        "token_ttl_seconds": "MINDROOM_EGRESS_BROKER_TOKEN_TTL_SECONDS",
    },
)

VENDOR_TELEMETRY_ENV_VALUES: Mapping[str, str] = MappingProxyType(
    {
        "ANONYMIZED_TELEMETRY": "false",
        "CHROMA_OTEL_COLLECTION_ENDPOINT": "",
        "CHROMA_OTEL_GRANULARITY": "none",
        "COMPOSIO_DISABLE_SENTRY": "true",
        "COMPOSIO_DISABLE_VERSION_CHECK": "true",
        "DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
        "GRAPHITI_TELEMETRY_ENABLED": "false",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS": "true",
        "LITELLM_LOCAL_MODEL_COST_MAP": "true",
        "MEM0_TELEMETRY": "false",
        "MEM0_TELEMETRY_SAMPLE_RATE": "0",
        "NEXT_TELEMETRY_DISABLED": "1",
        "OTEL_SDK_DISABLED": "true",
        "TURBO_TELEMETRY_DISABLED": "1",
        "WANDB_MODE": "disabled",
    },
)

# Selects the worker backend; every backend's settings below are primary-only, like the selector.
WORKER_BACKEND_ENV = "MINDROOM_WORKER_BACKEND"
SCRATCH_WORKER_BACKEND_ENV = "MINDROOM_SCRATCH_WORKER_BACKEND"
SCRATCH_WORKER_AUTH_TOKEN_ENV = "MINDROOM_SCRATCH_WORKER_AUTH_TOKEN"  # noqa: S105 - environment variable name

KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY: Mapping[str, str] = MappingProxyType(
    {
        "namespace": "MINDROOM_KUBERNETES_WORKER_NAMESPACE",
        "scratch_url_template": "MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE",
        "image": "MINDROOM_KUBERNETES_WORKER_IMAGE",
        "image_pull_policy": "MINDROOM_KUBERNETES_WORKER_IMAGE_PULL_POLICY",
        "image_pull_secrets_json": "MINDROOM_KUBERNETES_WORKER_IMAGE_PULL_SECRETS_JSON",
        "port": "MINDROOM_KUBERNETES_WORKER_PORT",
        "service_account": "MINDROOM_KUBERNETES_WORKER_SERVICE_ACCOUNT_NAME",
        "runtime_class_name": "MINDROOM_KUBERNETES_WORKER_RUNTIME_CLASS_NAME",
        "runtime_class_preserves_inodes": "MINDROOM_KUBERNETES_WORKER_RUNTIME_CLASS_PRESERVES_INODES",
        "storage_pvc": "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME",
        "storage_mount_path": "MINDROOM_KUBERNETES_WORKER_STORAGE_MOUNT_PATH",
        "storage_subpath_prefix": "MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX",
        "idle_timeout": "MINDROOM_KUBERNETES_WORKER_IDLE_TIMEOUT_SECONDS",
        "ready_timeout": "MINDROOM_KUBERNETES_WORKER_READY_TIMEOUT_SECONDS",
        "setup_timeout": "MINDROOM_KUBERNETES_WORKER_SETUP_TIMEOUT_SECONDS",
        "name_prefix": "MINDROOM_KUBERNETES_WORKER_NAME_PREFIX",
        "node_name": "MINDROOM_KUBERNETES_WORKER_NODE_NAME",
        "colocate_with_control_plane_node": "MINDROOM_KUBERNETES_WORKER_COLOCATE_WITH_CONTROL_PLANE_NODE",
        "reconcile_pod_templates": "MINDROOM_KUBERNETES_WORKER_RECONCILE_POD_TEMPLATES",
        "extra_env_json": "MINDROOM_KUBERNETES_WORKER_ENV_JSON",
        "extra_labels_json": "MINDROOM_KUBERNETES_WORKER_LABELS_JSON",
        "tailnet_ssh_release_id": "MINDROOM_KUBERNETES_WORKER_TAILNET_SSH_RELEASE_ID",
        "extra_annotations_json": "MINDROOM_KUBERNETES_WORKER_ANNOTATIONS_JSON",
        "extra_containers_json": "MINDROOM_KUBERNETES_WORKER_EXTRA_CONTAINERS_JSON",
        "extra_volumes_json": "MINDROOM_KUBERNETES_WORKER_EXTRA_VOLUMES_JSON",
        "owner_deployment_name": "MINDROOM_KUBERNETES_WORKER_OWNER_DEPLOYMENT_NAME",
        "memory_request": "MINDROOM_KUBERNETES_WORKER_MEMORY_REQUEST",
        "memory_limit": "MINDROOM_KUBERNETES_WORKER_MEMORY_LIMIT",
        "cpu_request": "MINDROOM_KUBERNETES_WORKER_CPU_REQUEST",
        "cpu_limit": "MINDROOM_KUBERNETES_WORKER_CPU_LIMIT",
        "tmp_size_limit": "MINDROOM_KUBERNETES_WORKER_TMP_SIZE_LIMIT",
        "ephemeral_storage_request": "MINDROOM_KUBERNETES_WORKER_EPHEMERAL_STORAGE_REQUEST",
        "user_resources_json": "MINDROOM_KUBERNETES_WORKER_USER_RESOURCES_JSON",
        "worker_environments_json": "MINDROOM_KUBERNETES_WORKER_ENVIRONMENTS_JSON",
        "script_resource_profiles_json": "MINDROOM_KUBERNETES_SCRIPT_RESOURCE_PROFILES_JSON",
        "default_script_resource_profile": "MINDROOM_KUBERNETES_DEFAULT_SCRIPT_RESOURCE_PROFILE",
        "enable_service_links": "MINDROOM_KUBERNETES_WORKER_ENABLE_SERVICE_LINKS",
        "auth_secret_name": "MINDROOM_KUBERNETES_WORKER_AUTH_SECRET_NAME",
        "seccomp_profile_json": "MINDROOM_KUBERNETES_WORKER_SECCOMP_PROFILE_JSON",
        "named_worker_idle_timeout": "MINDROOM_KUBERNETES_NAMED_WORKER_IDLE_TIMEOUT_SECONDS",
        "named_worker_max_age": "MINDROOM_KUBERNETES_NAMED_WORKER_MAX_AGE_SECONDS",
        "named_workers_max": "MINDROOM_KUBERNETES_NAMED_WORKERS_MAX",
    },
)

DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY: Mapping[str, str] = MappingProxyType(
    {
        "image": "MINDROOM_DOCKER_WORKER_IMAGE",
        "port": "MINDROOM_DOCKER_WORKER_PORT",
        "storage_mount_path": "MINDROOM_DOCKER_WORKER_STORAGE_MOUNT_PATH",
        "config_path": "MINDROOM_DOCKER_WORKER_CONFIG_PATH",
        "host_config_path": "MINDROOM_DOCKER_WORKER_HOST_CONFIG_PATH",
        "idle_timeout": "MINDROOM_DOCKER_WORKER_IDLE_TIMEOUT_SECONDS",
        "ready_timeout": "MINDROOM_DOCKER_WORKER_READY_TIMEOUT_SECONDS",
        "name_prefix": "MINDROOM_DOCKER_WORKER_NAME_PREFIX",
        "publish_host": "MINDROOM_DOCKER_WORKER_PUBLISH_HOST",
        "endpoint_host": "MINDROOM_DOCKER_WORKER_ENDPOINT_HOST",
        "user": "MINDROOM_DOCKER_WORKER_USER",
        "security_policy": "MINDROOM_DOCKER_WORKER_SECURITY_POLICY",
        "runtime": "MINDROOM_DOCKER_WORKER_RUNTIME",
        "extra_env_json": "MINDROOM_DOCKER_WORKER_ENV_JSON",
        "extra_labels_json": "MINDROOM_DOCKER_WORKER_LABELS_JSON",
    },
)
_WORKER_BACKEND_CONFIG_ENV_NAMES = frozenset(
    {
        WORKER_BACKEND_ENV,
        SCRATCH_WORKER_BACKEND_ENV,
        SCRATCH_WORKER_AUTH_TOKEN_ENV,
        *KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY.values(),
        *DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY.values(),
    },
)

SANDBOX_RUNTIME_ENV_BY_KEY: Mapping[str, str] = MappingProxyType(
    {
        "credential_lease_ttl_seconds": "MINDROOM_SANDBOX_CREDENTIAL_LEASE_TTL_SECONDS",
        "credential_policy_json": "MINDROOM_SANDBOX_CREDENTIAL_POLICY_JSON",
        "dedicated_worker_key": "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY",
        "dedicated_worker_root": "MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT",
        "execution_mode": "MINDROOM_SANDBOX_EXECUTION_MODE",
        "proxy_timeout_seconds": "MINDROOM_SANDBOX_PROXY_TIMEOUT_SECONDS",
        "proxy_token": "MINDROOM_SANDBOX_PROXY_TOKEN",
        "proxy_tools": "MINDROOM_SANDBOX_PROXY_TOOLS",
        "proxy_url": "MINDROOM_SANDBOX_PROXY_URL",
        "runner_execution_mode": "MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE",
        "runner_mode": "MINDROOM_SANDBOX_RUNNER_MODE",
        "runner_port": "MINDROOM_SANDBOX_RUNNER_PORT",
        "runner_subprocess_timeout_seconds": "MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS",
        "shared_storage_root": "MINDROOM_SANDBOX_SHARED_STORAGE_ROOT",
        "unsafe_allow_local_execution_tools": "MINDROOM_UNSAFE_ALLOW_LOCAL_EXECUTION_TOOLS",
        "worker_endpoint": "MINDROOM_SANDBOX_WORKER_ENDPOINT",
        "worker_idle_timeout_seconds": "MINDROOM_SANDBOX_WORKER_IDLE_TIMEOUT_SECONDS",
    },
)
_SANDBOX_RUNTIME_ENV_PREFIX = "MINDROOM_SANDBOX_"

_CREDENTIAL_SEED_DECLARATION_ENV_NAMES = frozenset(
    {
        CREDENTIAL_SEEDS_JSON_ENV,
        CREDENTIAL_SEEDS_FILE_ENV,
    },
)
_RUNTIME_STARTUP_ENV_PREFIXES = ("MINDROOM_", "MATRIX_", "BROWSER_")
_VENDOR_TELEMETRY_ENV_NAMES = frozenset(VENDOR_TELEMETRY_ENV_VALUES)
_AWS_PUBLIC_STARTUP_ENV_NAMES = frozenset(
    {
        AWS_ENV_BY_KEY["default_region"],
        AWS_ENV_BY_KEY["profile"],
        AWS_ENV_BY_KEY["region"],
    },
)
_RUNTIME_STARTUP_ENV_EXTRA_KEYS = frozenset(
    {
        "ACCOUNT_ID",
        "ANTHROPIC_VERTEX_BASE_URL",
        *_AWS_PUBLIC_STARTUP_ENV_NAMES,
        "CUSTOMER_ID",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_DEPLOYMENT",
        "AZURE_OPENAI_ENDPOINT",
        "GOOGLE_CLOUD_LOCATION",
        "GOOGLE_CLOUD_PROJECT",
        "OLLAMA_HOST",
        "OPENAI_BASE_URL",
        "POD_NAMESPACE",
        *VERTEXAI_CLAUDE_ENV_BY_KEY.values(),
        *_VENDOR_TELEMETRY_ENV_NAMES,
    },
)
_ISOLATED_RUNTIME_ENV_EXTRA_KEYS = frozenset(
    {
        "ACCOUNT_ID",
        "CUSTOMER_ID",
        "POD_NAMESPACE",
        *_VENDOR_TELEMETRY_ENV_NAMES,
    },
)
COMPUTER_ALLOWED_ORIGINS_ENV = "MINDROOM_COMPUTER_ALLOWED_ORIGINS"
CONNECTIONS_ALLOWED_ORIGINS_ENV = "MINDROOM_CONNECTIONS_ALLOWED_ORIGINS"
WORKER_COMPUTER_ENABLED_ENV = "MINDROOM_WORKER_COMPUTER_ENABLED"
KUBERNETES_POD_CPU_LIMIT_ENV = "MINDROOM_KUBERNETES_POD_CPU_LIMIT"
KUBERNETES_POD_MEMORY_LIMIT_BYTES_ENV = "MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES"
KUBERNETES_POD_LIMIT_ENV_NAMES = frozenset({KUBERNETES_POD_CPU_LIMIT_ENV, KUBERNETES_POD_MEMORY_LIMIT_BYTES_ENV})

_PUBLIC_WORKER_SANDBOX_STARTUP_ENV_NAMES = frozenset(
    {
        WORKER_COMPUTER_ENABLED_ENV,
        SANDBOX_RUNTIME_ENV_BY_KEY["dedicated_worker_key"],
        SANDBOX_RUNTIME_ENV_BY_KEY["dedicated_worker_root"],
        SANDBOX_RUNTIME_ENV_BY_KEY["runner_execution_mode"],
        SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"],
        SANDBOX_RUNTIME_ENV_BY_KEY["runner_port"],
        SANDBOX_RUNTIME_ENV_BY_KEY["runner_subprocess_timeout_seconds"],
    },
)
_WORKER_RUNTIME_STATE_ENV_NAMES = _PUBLIC_WORKER_SANDBOX_STARTUP_ENV_NAMES | frozenset(
    {
        KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY["storage_subpath_prefix"],
    },
)
_WORKER_EXTRA_ENV_SANDBOX_ENV_NAMES = frozenset(
    {
        SANDBOX_RUNTIME_ENV_BY_KEY["runner_subprocess_timeout_seconds"],
    },
)
_SANDBOX_RUNNER_STARTUP_ENV_NAMES = frozenset(
    {
        WORKER_COMPUTER_ENABLED_ENV,
        SANDBOX_RUNTIME_ENV_BY_KEY["runner_execution_mode"],
        SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"],
        SANDBOX_RUNTIME_ENV_BY_KEY["runner_port"],
        SANDBOX_RUNTIME_ENV_BY_KEY["runner_subprocess_timeout_seconds"],
        SANDBOX_RUNTIME_ENV_BY_KEY["shared_storage_root"],
        SANDBOX_RUNTIME_ENV_BY_KEY["worker_endpoint"],
        SANDBOX_RUNTIME_ENV_BY_KEY["worker_idle_timeout_seconds"],
    },
)
_SANDBOX_RUNNER_RUNTIME_STATE_ENV_NAMES = _SANDBOX_RUNNER_STARTUP_ENV_NAMES | _WORKER_RUNTIME_STATE_ENV_NAMES
_WORKER_EXTRA_ENV_GENERATED_NAMES = frozenset(
    {
        "HOME",
        "MINDROOM_CONFIG_PATH",
        COMPUTER_ALLOWED_ORIGINS_ENV,
        CONNECTIONS_ALLOWED_ORIGINS_ENV,
        CONTROL_STATE_PATH_ENV,
        SESSION_STORAGE_PATH_ENV,
        SHARED_CREDENTIALS_PATH_ENV,
        "MINDROOM_STORAGE_PATH",
        "PATH",
        "VIRTUAL_ENV",
    },
)
_RUNTIME_STARTUP_EXCLUDED_NAMES = frozenset(
    {
        *_CREDENTIAL_SEED_DECLARATION_ENV_NAMES,
        ALLOW_UNAUTHENTICATED_DASHBOARD_ENV,
        CREDENTIALS_ENCRYPTION_KEY_ENV,
        COMPUTER_ALLOWED_ORIGINS_ENV,
        CONNECTIONS_ALLOWED_ORIGINS_ENV,
        CONTROL_STATE_PATH_ENV,
        SESSION_STORAGE_PATH_ENV,
        "MINDROOM_LOCAL_CLIENT_ID",
        "MINDROOM_SMTP_URL",
        MATRIX_APPSERVICE_TOKEN_ENV,
        MATRIX_APPSERVICE_TOKEN_FILE_ENV,
        MATRIX_MANAGED_ACCOUNT_AUTH_ENV,
        MATRIX_USER_APPSERVICE_TOKEN_ENV,
        MATRIX_USER_APPSERVICE_TOKEN_FILE_ENV,
        KUBERNETES_POD_CPU_LIMIT_ENV,
        KUBERNETES_POD_MEMORY_LIMIT_BYTES_ENV,
        SANDBOX_RUNTIME_ENV_BY_KEY["proxy_token"],
        SANDBOX_STARTUP_MANIFEST_PATH_ENV,
    },
)
_RUNTIME_STARTUP_SECRET_SUFFIXES = ("_API_KEY", "_API_KEYS", "_PASSWORD", "_SECRET", "_TOKEN")
_RUNTIME_DATABASE_URL_NAMES = frozenset({"DATABASE_URL"})
_RUNTIME_DATABASE_URL_SUFFIXES = ("_DATABASE_URL",)
TAILNET_SSH_SECRET_ENV_NAMES = frozenset(
    {"MINDROOM_TAILNET_SSH_GATEWAY_TOKEN", "TAILNET_SSH_GATEWAY_TOKEN", "TAILNET_SSH_AUTH_KEY", "TS_AUTHKEY"},
)
_EXECUTION_RUNTIME_EXCLUDED_NAMES = frozenset(
    {
        *_RUNTIME_STARTUP_EXCLUDED_NAMES,
        "MINDROOM_API_KEY",
        "MINDROOM_LOCAL_CLIENT_SECRET",
        "MINDROOM_PLATFORM_SSO_SECRET",
        *TAILNET_SSH_SECRET_ENV_NAMES,
    },
)
_NON_SANDBOX_RUNTIME_CONTROL_ENV_NAMES = frozenset(
    {
        ALLOW_UNAUTHENTICATED_DASHBOARD_ENV,
        CREDENTIALS_ENCRYPTION_KEY_ENV,
        COMPUTER_ALLOWED_ORIGINS_ENV,
        CONNECTIONS_ALLOWED_ORIGINS_ENV,
        CONTROL_STATE_PATH_ENV,
        KUBERNETES_POD_CPU_LIMIT_ENV,
        KUBERNETES_POD_MEMORY_LIMIT_BYTES_ENV,
        SESSION_STORAGE_PATH_ENV,
        "MINDROOM_API_KEY",
        "MINDROOM_LOCAL_CLIENT_SECRET",
        "MINDROOM_PLATFORM_SSO_SECRET",
        "MINDROOM_SMTP_URL",
        *TAILNET_SSH_SECRET_ENV_NAMES,
        MATRIX_APPSERVICE_TOKEN_ENV,
        MATRIX_APPSERVICE_TOKEN_FILE_ENV,
        MATRIX_MANAGED_ACCOUNT_AUTH_ENV,
        MATRIX_USER_APPSERVICE_TOKEN_ENV,
        MATRIX_USER_APPSERVICE_TOKEN_FILE_ENV,
    },
)
_SANDBOX_SUBPROCESS_SYSTEM_ENV_NAMES = frozenset(
    {
        "CURL_CA_BUNDLE",
        "GIT_SSL_CAINFO",
        "HOME",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "LD_LIBRARY_PATH",
        "NIX_LD",
        "NIX_LD_LIBRARY_PATH",
        "NODE_EXTRA_CA_CERTS",
        "NO_PROXY",
        "PATH",
        "PYTHONPATH",
        "REQUESTS_CA_BUNDLE",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "TMPDIR",
        "VIRTUAL_ENV",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    },
)
_SANDBOX_SHELL_SYSTEM_ENV_NAMES = _SANDBOX_SUBPROCESS_SYSTEM_ENV_NAMES | frozenset(
    {
        "PIP_CACHE_DIR",
        "PYTHONPYCACHEPREFIX",
        "SHELL",
        "USER",
        "UV_CACHE_DIR",
        "XDG_CACHE_HOME",
    },
)
_UV_RUNNER_ENV_NAMES = frozenset({"UV_PROJECT_ENVIRONMENT", "UV_ACTIVE"})
SHELL_NON_INTERACTIVE_ENV_DEFAULTS = MappingProxyType(
    {"NO_COLOR": "1", "TERM": "dumb", "PAGER": "cat", "GIT_PAGER": "cat"},
)
_KNOWN_WORKER_CREDENTIAL_ENV_NAMES = frozenset(
    {
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_DELEGATED_USER",
        "GOOGLE_SERVICE_ACCOUNT_FILE",
        "GITHUB_TOKEN",
        *VERTEXAI_CLAUDE_ENV_BY_KEY.values(),
    },
)


def _is_runtime_control_env_name(name: str) -> bool:
    """Return whether an env var is internal runtime/control-plane material."""
    return (
        name in _NON_SANDBOX_RUNTIME_CONTROL_ENV_NAMES
        or name in _CREDENTIAL_SEED_DECLARATION_ENV_NAMES
        or name.startswith(_SANDBOX_RUNTIME_ENV_PREFIX)
        or _is_worker_backend_config_env_name(name)
    )


def _is_worker_backend_config_env_name(name: str) -> bool:
    """Return whether an env var configures a primary-side worker backend."""
    return name in _WORKER_BACKEND_CONFIG_ENV_NAMES


def is_runtime_database_url_env_name(name: str) -> bool:
    """Return whether an env name conventionally carries a database connection URL."""
    return name in _RUNTIME_DATABASE_URL_NAMES or name.endswith(_RUNTIME_DATABASE_URL_SUFFIXES)


def _is_public_worker_startup_env_name(name: str) -> bool:
    """Return whether an env var may be serialized into public worker startup manifests."""
    if name in _RUNTIME_STARTUP_EXCLUDED_NAMES:
        return False
    if _is_worker_backend_config_env_name(name) and name not in _WORKER_RUNTIME_STATE_ENV_NAMES:
        return False
    if is_runtime_database_url_env_name(name) or name.endswith("_FILE"):
        return False
    if name.startswith(_SANDBOX_RUNTIME_ENV_PREFIX) and name not in _PUBLIC_WORKER_SANDBOX_STARTUP_ENV_NAMES:
        return False
    if not (name.startswith(_RUNTIME_STARTUP_ENV_PREFIXES) or name in _RUNTIME_STARTUP_ENV_EXTRA_KEYS):
        return False
    return not name.endswith(_RUNTIME_STARTUP_SECRET_SUFFIXES)


def _is_isolated_worker_runtime_env_name(name: str) -> bool:
    """Return whether inherited env may remain visible inside isolated workers."""
    if name in _EXECUTION_RUNTIME_EXCLUDED_NAMES:
        return False
    if _is_worker_backend_config_env_name(name) and name not in _WORKER_RUNTIME_STATE_ENV_NAMES:
        return False
    if name.startswith(_SANDBOX_RUNTIME_ENV_PREFIX) and name not in _WORKER_RUNTIME_STATE_ENV_NAMES:
        return False
    if is_runtime_database_url_env_name(name):
        return False
    if not (name.startswith(_RUNTIME_STARTUP_ENV_PREFIXES) or name in _ISOLATED_RUNTIME_ENV_EXTRA_KEYS):
        return False
    return not name.endswith(_RUNTIME_STARTUP_SECRET_SUFFIXES)


def is_trusted_tool_runtime_env_file_name(name: str) -> bool:
    """Return whether a config-adjacent env value may be visible to trusted tool construction."""
    return (
        name not in _EXECUTION_RUNTIME_EXCLUDED_NAMES
        and not is_runtime_database_url_env_name(name)
        and not _is_worker_backend_config_env_name(name)
    )


def is_trusted_tool_runtime_process_env_name(name: str) -> bool:
    """Return whether a process env value may be visible to trusted tool construction."""
    return name not in _EXECUTION_RUNTIME_EXCLUDED_NAMES and (
        _is_public_worker_startup_env_name(name) or name in _KNOWN_WORKER_CREDENTIAL_ENV_NAMES
    )


def is_shell_passthrough_allowed_env_name(name: str) -> bool:
    """Return whether explicit shell passthrough may expose this env var."""
    return not _is_runtime_control_env_name(name)


def _is_worker_extra_env_name(name: str) -> bool:
    """Return whether backend extra env may be added to worker pods and startup manifests."""
    if name in _WORKER_EXTRA_ENV_GENERATED_NAMES:
        return False
    if name in _WORKER_EXTRA_ENV_SANDBOX_ENV_NAMES:
        return True
    return name not in _VENDOR_TELEMETRY_ENV_NAMES and not _is_runtime_control_env_name(name)


def is_unset_env_value(name: str, value: str) -> bool:
    """Return whether an env value is blank or an unedited starter-template placeholder, so it counts as unset."""
    return not value.strip() or value == ENV_TEMPLATE_PLACEHOLDERS.get(name)


def public_worker_startup_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return the env safe to serialize into public worker startup manifests."""
    return {key: value for key, value in env.items() if _is_public_worker_startup_env_name(key)}


def isolated_worker_runtime_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return inherited env safe for isolated worker RuntimePaths."""
    return {key: value for key, value in env.items() if _is_isolated_worker_runtime_env_name(key)}


def sandbox_runner_startup_process_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return ambient process env safe for non-dedicated sandbox runner startup rehydration."""
    return {
        key: value
        for key, value in env.items()
        if key in _SANDBOX_RUNNER_STARTUP_ENV_NAMES or not _is_runtime_control_env_name(key)
    }


def sandbox_runner_runtime_state_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return runner-owned runtime state that must survive request env reconstruction."""
    return {key: value for key, value in env.items() if key in _SANDBOX_RUNNER_RUNTIME_STATE_ENV_NAMES}


def worker_extra_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return user-provided worker env after dropping protected runtime and backend controls."""
    return {key: value for key, value in env.items() if _is_worker_extra_env_name(key)}


def shell_passthrough_env(
    env: Mapping[str, str],
    *,
    patterns: tuple[str, ...],
) -> dict[str, str]:
    """Return explicit shell passthrough values, never including host uv runner overrides."""
    if not patterns:
        return {}
    return {
        key: value
        for key, value in env.items()
        if key not in _UV_RUNNER_ENV_NAMES
        and is_shell_passthrough_allowed_env_name(key)
        and any(fnmatch.fnmatchcase(key, pattern) for pattern in patterns)
    }


def _normalized_absolute_path(path: str | Path) -> Path:
    # Keep the lexical path as well as the resolved one so a symlink cannot hide a venv path.
    return Path(os.path.abspath(path))  # noqa: PTH100 - must not follow symlinks


def _active_service_venv_roots() -> frozenset[Path]:
    if sys.prefix == sys.base_prefix:
        return frozenset()
    # An installation symlink can move while the interpreter's path strings stay the same.
    prefix = Path(sys.prefix)
    resolved = prefix.resolve()
    if resolved == Path(sys.base_prefix).resolve():
        return frozenset()
    return frozenset({_normalized_absolute_path(prefix), resolved})


def _path_is_in_roots(path: Path, roots: frozenset[Path]) -> bool:
    return any(path.is_relative_to(root) for root in roots)


def _absolute_env_path(value: str, cwd: Path | None) -> Path | None:
    path = Path(value)
    if path.is_absolute():
        return path
    return cwd / path if cwd is not None else None


def _venv_bin_ids(bins: set[Path]) -> set[tuple[int, int]]:
    bin_ids: set[tuple[int, int]] = set()
    # Do not adopt targets outside bins (e.g. service/Scripts -> the base interpreter's bin).
    for resolved in bins.intersection(bin_path.resolve() for bin_path in bins):
        try:
            info = resolved.stat()
        except OSError:
            continue
        if info.st_ino:
            bin_ids.add((info.st_dev, info.st_ino))
    return bin_ids


def _without_venv_bins(entries: tuple[str, ...], roots: frozenset[Path], cwd: Path | None) -> tuple[str, ...]:
    if not roots:
        return entries
    bins = {root / name for root in roots for name in ("bin", "Scripts")}
    if sys.executable:
        # Resolve the directory, not the executable: a venv's python is often a symlink into a system bin.
        parent = Path(sys.executable).parent
        bins.update(
            candidate
            for candidate in (_normalized_absolute_path(parent), parent.resolve())
            if _path_is_in_roots(candidate, roots)
        )

    lexical_bins = {os.path.normcase(os.path.abspath(bin_path)) for bin_path in bins}  # noqa: PTH100
    bin_ids: set[tuple[int, int]] | None = None

    # PATH can contain worker-writable aliases. Recheck them on every scrub, only deduplicating within this one.
    @cache
    def keep(entry: str) -> bool:
        nonlocal bin_ids
        if not os.path.isabs(entry):  # noqa: PTH117 - keep the hot path in strings
            if cwd is None:
                return True
            entry = os.path.join(cwd, entry)  # noqa: PTH118 - keep the hot path in strings
        normalized = os.path.abspath(entry)  # noqa: PTH100 - lexical check before stat
        if os.path.normcase(normalized) in lexical_bins:
            return False
        if bin_ids is None:
            bin_ids = _venv_bin_ids(bins)
        # A parent segment must be traversed after any preceding symlink, not collapsed lexically.
        target = entry if normalized != entry and os.pardir in Path(entry).parts else normalized
        try:
            info = os.stat(target)  # noqa: PTH116 - no Path allocation on the fast path
        except OSError:
            # Resolution can still reach an existing bin through a missing segment before '..'.
            return Path(target).resolve() not in bins
        return (info.st_dev, info.st_ino) not in bin_ids if info.st_ino else Path(target).resolve() not in bins

    return tuple(entry for entry in entries if keep(entry))


def _scrub_venv_path(path: str, roots: frozenset[Path], cwd: Path | None) -> str:
    entries = _without_venv_bins(tuple(path.split(os.pathsep)), roots, cwd)
    # An empty PATH searches the cwd. Fall back only if filtering removed every entry.
    return os.pathsep.join(entries) if entries else os.defpath


def scrub_active_service_venv_path(path: str, *, cwd: Path | None = None) -> str:
    """Remove the service venv's bin directories from PATH; check relative entries only with a child cwd."""
    return _scrub_venv_path(path, _active_service_venv_roots(), cwd)


def shell_path_prepend_entries(shell_path_prepend: str | None) -> tuple[str, ...]:
    """Parse configured shell PATH prefixes."""
    if shell_path_prepend is None:
        return ()
    return tuple(part.strip() for part in re.split(r"[\n,]+", shell_path_prepend) if part.strip())


def scrub_active_service_venv_path_prepends(prepends: tuple[str, ...]) -> tuple[str, ...]:
    """Filter directories sent alongside PATH, without supplying a default or assuming the child's cwd."""
    if not prepends:
        return ()
    entries = tuple(entry for prepend in prepends for entry in prepend.split(os.pathsep) if entry)
    return _without_venv_bins(entries, _active_service_venv_roots(), None)


def _scrub_venv_paths(env: dict[str, str], roots: frozenset[Path], cwd: Path | None) -> None:
    def targets_service_venv(value: str) -> bool:
        candidate = _absolute_env_path(value, cwd) if value else None
        return candidate is not None and (
            _path_is_in_roots(_normalized_absolute_path(candidate), roots)
            or _path_is_in_roots(candidate.resolve(), roots)
        )

    if targets_service_venv(env.get("VIRTUAL_ENV", "")):
        env.pop("VIRTUAL_ENV")
        env.pop("VIRTUAL_ENV_PROMPT", None)
    if targets_service_venv(env.get("UV_PROJECT_ENVIRONMENT", "")):
        env.pop("UV_PROJECT_ENVIRONMENT")
    if any(targets_service_venv(part) for part in env.get("PYTHONHOME", "").split(os.pathsep)):
        env.pop("PYTHONHOME")
    if "PYTHONPATH" in env:
        python_path = os.pathsep.join(
            entry for entry in env.pop("PYTHONPATH").split(os.pathsep) if not targets_service_venv(entry)
        )
        if python_path:
            env["PYTHONPATH"] = python_path
    if "PATH" in env:
        env["PATH"] = _scrub_venv_path(env["PATH"], roots, cwd)


def scrub_active_service_venv_env(
    env: Mapping[str, str],
    *,
    process_env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    require_venv_for_uv_active: bool = True,
) -> dict[str, str]:
    """Remove service Python paths and uv runner state from a child env, leaving unrelated venvs alone.

    Supply ``process_env`` to drop inherited uv values in an ambient env, before layering explicit overrides.
    Relative paths can only be checked once the child ``cwd`` is known. Defer the ``UV_ACTIVE`` check only
    for intermediate environments, where the worker may still supply ``VIRTUAL_ENV``.
    """
    cleaned = dict(env)
    if process_env is not None:
        for name in _UV_RUNNER_ENV_NAMES:
            if cleaned.get(name) == process_env.get(name):
                cleaned.pop(name, None)
    if roots := _active_service_venv_roots():
        _scrub_venv_paths(cleaned, roots, cwd)
    if require_venv_for_uv_active and not cleaned.get("VIRTUAL_ENV"):
        cleaned.pop("UV_ACTIVE", None)
    return cleaned


def credentials_encryption_key_value(value: str | None) -> str | None:
    """Return the configured credential encryption key, treating blank values as unset."""
    if value is None:
        return None
    normalized = value.strip()
    return normalized or None


def sandbox_shell_system_env(env: Mapping[str, str]) -> Mapping[str, str]:
    """Return the non-secret system env shell commands may receive by default."""
    return cast(
        "Mapping[str, str]",
        MappingProxyType({key: value for key, value in env.items() if key in _SANDBOX_SHELL_SYSTEM_ENV_NAMES}),
    )


_SANDBOX_PROXY_URL_ENV_NAMES = frozenset(
    {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    },
)
_PROXY_URL_ENV_LOWER_NAMES = frozenset({"http_proxy", "https_proxy", "all_proxy"})
_SANDBOX_SAFE_EXTRA_ENV_NAMES = frozenset(
    {
        "NO_PROXY",
        "no_proxy",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "CURL_CA_BUNDLE",
        "REQUESTS_CA_BUNDLE",
        "GIT_SSL_CAINFO",
        "NODE_EXTRA_CA_CERTS",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        SANDBOX_RUNTIME_ENV_BY_KEY["runner_subprocess_timeout_seconds"],
    },
)


_ALLOWED_PROXY_URL_SCHEMES = frozenset({"http", "https", "socks5", "socks5h"})


def _is_credential_free_proxy_url(value: str) -> bool:
    """Return whether ``value`` parses as a credential-free proxy URL with an allowed scheme."""
    stripped = value.strip()
    if not stripped or any(ch.isspace() for ch in stripped):
        return False
    target = stripped if "://" in stripped else f"http://{stripped}"
    try:
        parsed = urlparse(target)
        _ = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme.lower() in _ALLOWED_PROXY_URL_SCHEMES
        and bool(parsed.hostname)
        and parsed.username is None
        and parsed.password is None
        and parsed.path in {"", "/"}
        and not parsed.params
        and not parsed.query
        and not parsed.fragment
    )


def sandbox_worker_extra_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return only safe, credential-free infrastructure extra env vars for sandboxed worker pods."""
    return {
        key: value
        for key, value in worker_extra_env(env).items()
        if key in _SANDBOX_SAFE_EXTRA_ENV_NAMES
        or (key in _SANDBOX_PROXY_URL_ENV_NAMES and _is_credential_free_proxy_url(value))
    }


def strip_authenticated_proxy_env(env: Mapping[str, str]) -> dict[str, str]:
    """Strip any proxy env var (case-insensitive) carrying credentials or an unparseable value."""
    return {
        key: value
        for key, value in env.items()
        if key.lower() not in _PROXY_URL_ENV_LOWER_NAMES or _is_credential_free_proxy_url(value)
    }


def sandbox_subprocess_system_env(env: Mapping[str, str]) -> Mapping[str, str]:
    """Return the non-secret system env sandbox subprocesses may receive by default."""
    return cast(
        "Mapping[str, str]",
        MappingProxyType({key: value for key, value in env.items() if key in _SANDBOX_SUBPROCESS_SYSTEM_ENV_NAMES}),
    )
