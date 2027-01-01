"""Doctor command implementation for MindRoom CLI."""

from __future__ import annotations

import asyncio
import ipaddress
import os
import tempfile
from collections import defaultdict
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx
import typer

from mindroom import constants, storage_format
from mindroom.ai_policy import check_tags_allowed
from mindroom.config.resolution import memory_backend, team_uses_vector
from mindroom.constants import RuntimePaths, env_key_for_provider
from mindroom.credentials.environment import get_secret_from_env
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.credentials.sync import provider_key_with_source
from mindroom.embeddings.embedder_health import probe_embedder
from mindroom.embeddings.errors import EMBEDDER_UNREACHABLE_DETAIL
from mindroom.embeddings.factory import resolve_embedder_settings
from mindroom.embeddings.health_state import semantic_embedder_configured
from mindroom.embeddings.sentence_transformers_embedder import create_sentence_transformers_embedder
from mindroom.llm.errors import AuthenticationFailed, ProviderError
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, RequestOverrides, complete
from mindroom.matrix.health import (
    MSC4186_UNSTABLE_FEATURE,
    matrix_versions_url,
    response_advertises_sliding_sync,
    response_has_matrix_versions,
)
from mindroom.matrix.provisioning_env import (
    local_pairing_required,
    local_provisioning_client_credentials_from_env,
    provisioning_url_from_env,
    registration_token_from_env,
)
from mindroom.providers.credentials import (
    env_auth_header_override,
    model_uses_own_credential,
    unset_api_key_variable,
)
from mindroom.providers.key_checks import PROVIDER_KEY_CHECKS, model_uses_probe_endpoint
from mindroom.providers.key_checks import provider_endpoint_variables as _endpoint_variables
from mindroom.providers.names import provider_route
from mindroom.providers.ollama.settings import ollama_client_options
from mindroom.providers.reasoning import apply_reasoning_level
from mindroom.runtime_env_policy import VERTEXAI_CLAUDE_ENV_BY_KEY
from mindroom.startup_errors import PermanentStartupError

from .config import (
    activate_cli_runtime,
    automation_reference_issues,
    console,
    find_missing_env_variables,
    load_config_quiet,
    print_literal,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    from google.auth.exceptions import DefaultCredentialsError

    from mindroom.config.ai_policy import AIPurpose
    from mindroom.config.models import ModelConfig

from mindroom.config.main import CONFIG_LOAD_USER_ERROR_TYPES, Config, iter_config_validation_messages

__all__ = ["doctor"]


def doctor(config_path: Path | None = None, storage_path: Path | None = None) -> None:
    """Check your environment for common issues.

    Runs connectivity, configuration, and credential checks in a single pass
    so you can fix everything before running `mindroom run`.
    """
    console.print("[bold]MindRoom Doctor[/bold]\n")

    totals = [0, 0, 0]  # passed, failed, warnings

    def add(counts: Sequence[int]) -> None:
        totals[:] = [total + count for total, count in zip(totals, counts, strict=True)]

    runtime_paths = activate_cli_runtime(path=config_path, storage_path=storage_path)
    config_path = runtime_paths.config_path
    print_literal("[dim]Config directory:[/dim] ", runtime_paths.config_dir)

    storage_compatible, *counts = _run_doctor_step(
        "Checking storage format...",
        lambda: _check_storage_format(runtime_paths),
    )
    add(counts)
    if storage_compatible:
        # Report credential-store failures once without aborting the other checks.
        try:
            get_runtime_credentials_manager(runtime_paths)
        except (OSError, ValueError) as exc:
            print_literal("[yellow]![/yellow] ", f"Could not open the credential store ({exc})")
            add((0, 0, 1))
    else:
        # Full config validation can run plugins and provider checks can open credential stores.
        console.print("[dim]Skipping checks that can modify storage until the storage format is compatible.[/dim]")

    # 1. Config file exists
    add(_run_doctor_step("Checking config file...", lambda: _check_config_exists(config_path)))

    # 2+. Config validity + provider API key validation (skip if file missing)
    config: Config | None = None
    if storage_compatible and config_path.is_file():
        config, *counts = _run_doctor_step("Validating configuration...", lambda: _check_config_valid(runtime_paths))
        add(counts)
        if config is not None:
            # 3-4. Providers, then the memory LLM & embedder
            for message, check in (
                ("Checking providers...", lambda: _check_providers(config, runtime_paths=runtime_paths)),
                ("Checking memory config...", lambda: _check_memory_config(config, runtime_paths=runtime_paths)),
            ):
                add(_run_doctor_step(message, check))

    # Matrix homeserver and hosted pairing do not modify local storage.
    for message, check in (
        ("Checking Matrix homeserver...", lambda: _check_matrix_homeserver(runtime_paths=runtime_paths, config=config)),
        ("Checking pairing...", lambda: _check_pairing(runtime_paths)),
    ):
        add(_run_doctor_step(message, check))
    if storage_compatible:
        add(_run_doctor_step("Checking storage...", lambda: _check_storage_writable(runtime_paths)))
        add(_run_doctor_step("Checking encryption stores...", lambda: _check_e2ee_stores(runtime_paths)))

    # Summary
    passed, failed, warnings = totals
    console.print(f"\n{passed} passed, {failed} failed, {warnings} warning{'s' if warnings != 1 else ''}")

    if failed > 0:
        raise typer.Exit(1)


def _check_storage_format(runtime_paths: RuntimePaths) -> tuple[bool, int, int, int]:
    """Report the read-only storage-format inspection before any other diagnostics."""
    try:
        statuses = storage_format.check_storage_format(runtime_paths)
    except storage_format.StorageFormatError as exc:
        print_literal("[red]✗[/red] ", exc)
        return False, 0, len(exc.volumes), 0

    target = storage_format.CURRENT_STORAGE_FORMAT_VERSION
    summaries = []
    for volume in statuses:
        label = "Storage format" if len(statuses) == 1 else f"Storage format ({volume.label})"
        if volume.status == "fresh":
            summary = f"fresh (will initialize as v{target} on first run)"
        elif volume.status == "older_supported":
            summary = f"v{volume.format_version} (will be stamped to v{target} once startup migrations converge)"
        else:
            summary = f"v{volume.format_version} (current)"
        summaries.append(f"{label}: {summary}")
    pending = any(volume.status == "older_supported" for volume in statuses)
    print_literal("[yellow]⚠[/yellow] " if pending else "[green]✓[/green] ", "\n".join(summaries))
    return (True, 0, 0, 1) if pending else (True, 1, 0, 0)


def _check_e2ee_stores(runtime_paths: RuntimePaths) -> tuple[int, int, int]:
    """Check bots' persisted Matrix devices have their encryption stores on disk.

    The internal user joins rooms through an HTTP-only client, so its device never has a store.
    """
    from mindroom.matrix.client_session import olm_store_exists  # noqa: PLC0415
    from mindroom.matrix.state import matrix_state_for_runtime  # noqa: PLC0415
    from mindroom.matrix.users import INTERNAL_USER_ACCOUNT_KEY  # noqa: PLC0415

    state = matrix_state_for_runtime(runtime_paths)
    accounts_with_devices = [
        (key, account)
        for key, account in state.accounts.items()
        if key != INTERNAL_USER_ACCOUNT_KEY and account.device_id and account.domain
    ]
    if not accounts_with_devices:
        console.print("[green]✓[/green] Encryption stores: no persisted Matrix devices yet")
        return 1, 0, 0

    missing = [
        (key, account)
        for key, account in accounts_with_devices
        if not olm_store_exists(f"@{account.username}:{account.domain}", account.device_id or "", runtime_paths)
    ]
    if not missing:
        count = len(accounts_with_devices)
        console.print(f"[green]✓[/green] Encryption stores: {count} device store{'s' if count != 1 else ''} present")
        return 1, 0, 0

    for key, account in missing:
        print_literal(
            "[yellow]⚠[/yellow] ",
            f"Encryption store missing for {key} (@{account.username}:{account.domain}, device {account.device_id}); "
            "that bot does not start until its store is restored from a backup",
        )
    return 0, 0, len(missing)


def _run_doctor_step[T](message: str, check: Callable[[], T]) -> T:
    """Run one doctor step with a minimal terminal spinner."""
    with console.status(f"[dim]{message}[/dim]", spinner="dots"):
        return check()


def _check_config_exists(config_path: Path) -> tuple[int, int, int]:
    """Check config file exists. Returns (passed, failed, warnings)."""
    if config_path.is_file():
        print_literal("[green]✓[/green] Config file: ", config_path)
        return 1, 0, 0
    if config_path.exists():
        print_literal("[red]✗[/red] Config path is not a file: ", config_path)
        return 0, 1, 0
    print_literal("[red]✗[/red] Config file not found: ", config_path)
    return 0, 1, 0


def _check_config_valid(runtime_paths: RuntimePaths) -> tuple[Config | None, int, int, int]:
    """Validate the config file. Returns (config, passed, failed, warnings).

    A config that loads but fails plugin or automation validation still goes through the remaining checks.
    """
    from mindroom.tool_system.plugin_imports import PluginValidationError  # noqa: PLC0415

    try:
        config = load_config_quiet(runtime_paths=runtime_paths)
    except CONFIG_LOAD_USER_ERROR_TYPES as exc:
        issues = "; ".join(f"{location}: {message}" for location, message in iter_config_validation_messages(exc))
        print_literal("[red]✗[/red] Config invalid: ", issues)
        return None, 0, 1, 0
    try:
        reference_issues = automation_reference_issues(config, runtime_paths)
    except PluginValidationError as exc:
        reference_issues = [str(exc)]
    if reference_issues:
        print_literal("[red]✗[/red] Config invalid: ", "; ".join(reference_issues))
        return config, 0, 1, 0
    agents = len(config.agents)
    teams = len(config.teams)
    models = len(config.models)
    rooms = len(config.get_all_configured_rooms())
    console.print(
        f"[green]✓[/green] Config valid"
        f" ({agents} agent{'s' if agents != 1 else ''},"
        f" {teams} team{'s' if teams != 1 else ''},"
        f" {models} model{'s' if models != 1 else ''},"
        f" {rooms} room{'s' if rooms != 1 else ''})",
    )
    return config, 1, 0, 0


def _models_reading_shared_key(
    models: Mapping[str, ModelConfig],
    runtime_paths: RuntimePaths,
    *,
    policy_enabled: bool,
) -> Mapping[str, ModelConfig]:
    """Find permitted shared-key consumers; if credential lookup fails, assume consumers only when policy is off."""
    try:
        return {
            name: model for name, model in models.items() if not model_uses_own_credential(name, model, runtime_paths)
        }
    except (OSError, ValueError):
        return {} if policy_enabled else models


def _shared_key(
    provider: str,
    env_key: str,
    runtime_paths: RuntimePaths,
    *,
    allow_env_fallback: bool,
) -> tuple[str | None, str] | None:
    """Return the runtime key and its source label, or None when lookup fails and a fallback is not allowed."""
    try:
        api_key, variable = provider_key_with_source(provider, runtime_paths)
    except (OSError, ValueError):
        return (get_secret_from_env(env_key, runtime_paths=runtime_paths), env_key) if allow_env_fallback else None
    return api_key, variable or "key saved in the dashboard"


def _endpoint_settings(value: object, path: str) -> list[str]:
    """Return the path of each setting under ``value`` that can point a client at another server or credential.

    Any set key whose name contains ``base``, ``host``, ``endpoint``, or ``header`` counts, at any depth, so doctor
    never has to know which of them a provider's client reads.
    """
    if not isinstance(value, Mapping):
        return []
    found: list[str] = []
    for key, item in value.items():
        if item and any(part in str(key).lower() for part in ("base", "host", "endpoint", "header")):
            found.append(f"{path}.{key}")
        else:
            found.extend(_endpoint_settings(item, f"{path}.{key}"))
    return found


def _report_key_not_checked(subject: str, provider: str, key_name: str, reasons: Sequence[str]) -> bool:
    """Print that ``key_name`` is not checked, and return True, when ``reasons`` may redirect or replace it.

    A provider without a key check is never probed, so it reports nothing here and gets the probe's "no key check".
    """
    if not reasons or provider_route(provider) not in PROVIDER_KEY_CHECKS:
        return False
    effect = "may send it elsewhere or send another key in its place"
    print_literal("[yellow]![/yellow] ", f"{subject}: {key_name} not checked: {', '.join(reasons)} {effect}")
    return True


def _http_check(url: str, headers: dict[str, str] | None = None) -> tuple[bool | None, str]:
    """Make a lightweight GET request and return (True, ""), (False, reason), or (None, reason)."""
    try:
        resp = httpx.get(url, headers=headers or {}, timeout=5)
    except httpx.HTTPError as exc:
        return None, str(exc)
    if resp.is_success:
        return True, ""
    return False, f"HTTP {resp.status_code}"


def _is_local_network_host(host: str) -> bool:
    """Return True for .local, loopback, and private-link hosts."""
    normalized_host = host.strip().strip("[]").lower()
    if normalized_host in {"localhost", "127.0.0.1", "::1"} or normalized_host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(normalized_host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local


def _with_local_network_hint(detail: str, base_url: str | None) -> str:
    """Append a targeted hint for local host routing failures."""
    if not detail or not base_url:
        return detail

    parsed = urlparse(base_url)
    host = parsed.hostname
    if host is None or not _is_local_network_host(host):
        return detail

    lowered = detail.lower()
    route_signals = (
        "no route to host",
        "connection refused",
        "name or service not known",
        "nodename nor servname provided",
        EMBEDDER_UNREACHABLE_DETAIL,
    )
    if not any(signal in lowered for signal in route_signals):
        return detail

    return (
        f"{detail}; local host '{host}' may be unreachable from this Python runtime"
        " (try a reachable LAN IP instead of .local)"
    )


def _validate_provider_key(provider: str, api_key: str) -> tuple[bool | None, str]:
    """Validate an API key with the provider's key check, which goes to the provider's own API.

    A provider without a key check is never probed: its key style and a model list are unknown, so a probe could
    report a valid key as invalid.

    Returns (True, "") if valid, (False, reason) if invalid,
    (None, reason) if inconclusive (e.g. connection error, or a provider without a key check).
    """
    check = PROVIDER_KEY_CHECKS.get(provider_route(provider))
    if check is None:
        return None, "no key check for this provider"
    url, headers = check.request(api_key)
    return _http_check(url, headers)


def _classify_vertexai_claude_error(
    exc: ProviderError | DefaultCredentialsError | RuntimeError | TypeError | ValueError,
) -> tuple[bool | None, str]:
    """Classify one Vertex AI Claude validation failure for doctor output, with an actionable message.

    The Claude adapter types every failure of a request, rejected Google credentials included, so rejected
    credentials fail with the reason their error carries and another rejected request with its status. Credentials
    that cannot be found and a service that cannot be reached leave the check inconclusive.

    Model availability on Vertex is per project and region: a project can have
    the Vertex AI API enabled yet still 404 on a Claude model when Anthropic
    models are not enabled in its Model Garden or when the model id form is
    wrong for Vertex (current-generation ids are bare, e.g. the anthropic
    default; older ones are dated snapshots with an @ separator).
    """
    if isinstance(exc, AuthenticationFailed):
        return False, str(exc)
    if not isinstance(exc, ProviderError) or exc.status_code is None:
        return None, str(exc)
    if exc.status_code == httpx.codes.NOT_FOUND:
        return False, (
            "HTTP 404: model not available in this project/region — verify the Vertex model id form "
            "(bare current-generation id or dated @ snapshot) and that Anthropic models are enabled "
            f"in the project's Model Garden ({exc})"
        )
    if exc.status_code == httpx.codes.FORBIDDEN:
        if "SERVICE_DISABLED" in str(exc):
            return False, "HTTP 403: the Vertex AI API (aiplatform.googleapis.com) is not enabled in this project"
        return False, "HTTP 403: permission denied — check the credentials' IAM access to Vertex AI in this project"
    return False, f"HTTP {exc.status_code}"


def _validate_vertexai_claude_connection(
    model_config: ModelConfig,
    runtime_paths: RuntimePaths,
) -> tuple[bool | None, str]:
    """Validate the configured Vertex AI Claude model with one tiny request through the runtime's Claude adapter.

    A model the adapter finds no project or region for is not checked, and an unreachable endpoint or token service
    leaves the check inconclusive rather than failed.
    """
    # Google auth, the anthropic SDK, and its HTTP client load only when a Vertex Claude model is checked.
    from google.auth.exceptions import DefaultCredentialsError  # noqa: PLC0415

    from mindroom.providers.anthropic.messages import build_provider, vertex_project_and_region  # noqa: PLC0415
    from mindroom.providers.model_http_client import closing_model_connections  # noqa: PLC0415

    probe_kwargs = {"timeout": 10, **(model_config.extra_kwargs or {}), "max_tokens": 1}
    probe_config = model_config.model_copy(update={"extra_kwargs": probe_kwargs})
    request = ModelRequest(
        messages=[Message(role="user", content="Reply with OK.")],
        overrides=RequestOverrides(prompt_cache=False, omit_thinking_setting=True),
    )
    try:
        provider = build_provider(probe_config, runtime_paths)
        project_id, region = vertex_project_and_region(provider.settings)
        missing = [
            env_key
            for env_key, value in (
                (VERTEXAI_CLAUDE_ENV_BY_KEY["project_id"], project_id),
                (VERTEXAI_CLAUDE_ENV_BY_KEY["region"], region),
            )
            if not value
        ]
        if missing:
            return None, f"missing {', '.join(missing)}"
        asyncio.run(closing_model_connections(complete(provider, request)))
    except PermanentStartupError as exc:
        return False, str(exc)
    except (ProviderError, DefaultCredentialsError, RuntimeError, TypeError, ValueError) as exc:
        return _classify_vertexai_claude_error(exc)

    return True, ""


def _ollama_options(subject: str, read: Callable[[], Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """Return the Ollama client options the runtime builds, or None after a warning when its settings cannot be read.

    Building them can read the credential store, and an unreadable store must not end the remaining checks.
    """
    try:
        return read()
    except (OSError, ValueError) as exc:
        print_literal("[yellow]![/yellow] ", f"{subject}: could not read its Ollama settings ({exc})")
        return None


def _ollama_host(options: Mapping[str, Any]) -> str:
    """Return the server ``options`` reach, as doctor prints it; without a host the Ollama SDK reads ``OLLAMA_HOST``."""
    return str(options.get("host") or "OLLAMA_HOST or the Ollama SDK default")


def _ollama_reachable(options: Mapping[str, Any]) -> tuple[bool | None, str]:
    """List the server's models through an Ollama SDK client built from the runtime's ``options``, as requests go.

    The SDK completes a host such as ``gpu.example:11434`` with its scheme, and the options carry the runtime's key.
    Returns (True, "") when the server answers, (False, reason) when it rejects the request, and (None, reason) when
    it cannot be reached.
    """
    from ollama import Client, ResponseError  # noqa: PLC0415 - the SDK loads only when an Ollama server is checked

    client_options: dict[str, Any] = {**options, "timeout": 5}
    try:
        Client(**client_options).list()
    except ResponseError as exc:
        return False, f"HTTP {exc.status_code}"
    except (ConnectionError, httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        return None, str(exc)
    return True, ""


def _ollama_model_options(config: Config, model_name: str, runtime_paths: RuntimePaths) -> dict[str, Any]:
    """Return the client options of the Ollama adapter the runtime builds for ``model_name``, its saved key included."""
    from mindroom.providers.ollama.adapter import build_provider  # noqa: PLC0415 - loads the Ollama SDK
    from mindroom.providers.registry import configured_model  # noqa: PLC0415 - loads every provider family

    model_config = configured_model(config, runtime_paths, model_name)
    if variable := unset_api_key_variable(model_config, runtime_paths):
        # The reference itself must not reach the server as a key.
        msg = f"{variable} not set"
        raise ValueError(msg)
    return build_provider(model_config, runtime_paths).client_options()


def _memory_ollama_options(config: Config, runtime_paths: RuntimePaths) -> dict[str, Any]:
    """Return the settings of the Ollama memory extraction route."""
    from mindroom.memory.config import memory_model_config  # noqa: PLC0415 - only probe the selected route

    return ollama_client_options(memory_model_config(config, runtime_paths).host, None)


def _ollama_embedder_options(config: Config, runtime_paths: RuntimePaths, *, vector_memory: bool) -> dict[str, Any]:
    """Return the client options for the selected Ollama embedder route."""
    settings = resolve_embedder_settings(config, runtime_paths, vector_memory=vector_memory)
    return ollama_client_options(settings.host, settings.api_key)


def _check_ollama_server(subject: str, options: Mapping[str, Any]) -> tuple[int, int, int]:
    """Check the Ollama server the runtime's client ``options`` reach, reported under ``subject``."""
    host = _ollama_host(options)
    valid, detail = _ollama_reachable(options)
    return _print_validation(
        valid,
        detail,
        f"{subject} reachable ({host})",
        f"{subject} unreachable: {host}",
        f"{subject}: could not reach {host}",
    )


def _check_ollama_models(
    config: Config,
    runtime_paths: RuntimePaths,
    model_names: Collection[str],
) -> tuple[int, int, int]:
    """Check the server each Ollama model reaches through the client the runtime builds for it, once per client.

    The check sets its own timeout, so models whose other client options match, such as the same server and key,
    share one check, reported under their names; models on one server with different keys are each checked.
    """
    probes: list[tuple[list[str], Mapping[str, Any]]] = []
    passed = failed = warnings = 0
    for name in model_names:
        options = _ollama_options(f"models.{name}", partial(_ollama_model_options, config, name, runtime_paths))
        if options is None:
            warnings += 1
            continue
        probe = {key: value for key, value in options.items() if key != "timeout"}
        names = next((names for names, other in probes if other == probe), None)
        if names is None:
            probes.append(([name], probe))
        else:
            names.append(name)
    for names, options in probes:
        subject = ", ".join(f"models.{name}" for name in names)
        p, f, w = _check_ollama_server(f"{subject}: ollama", options)
        passed += p
        failed += f
        warnings += w
    return passed, failed, warnings


def _probe_skipped(config: Config, purpose: AIPurpose, destination: str, tags: Collection[str]) -> bool:
    error = check_tags_allowed(
        config.ai_policy,
        purpose=purpose,
        destination=destination,
        tags=tags,
        site="doctor",
        consequence="skipped",
    )
    if error:
        print_literal("[dim]Skipped due to AI policy:[/dim] ", str(error))
    return error is not None


def _check_providers(config: Config, runtime_paths: RuntimePaths) -> tuple[int, int, int]:
    """Print the providers by route and validate their API keys. Returns (passed, failed, warnings)."""
    routes: dict[str, dict[str, ModelConfig]] = defaultdict(dict)
    for name, model in config.models.items():
        if not _probe_skipped(config, "chat", f"models.{name}", model.tags):
            routes[provider_route(model.provider)][name] = model
    if not routes:
        return 0, 0, 0

    parts = [
        f"{provider} ({len(models)} model{'s' if len(models) != 1 else ''})"
        for provider, models in sorted(routes.items())
    ]
    console.print(f"  Providers: {', '.join(parts)}")

    # Check for missing variables only on models doctor is allowed to probe.
    permitted = config.model_copy(
        update={"models": {name: model for route in routes.values() for name, model in route.items()}},
    )
    passed = failed = warnings = 0
    for variable in find_missing_env_variables(permitted, runtime_paths):
        print_literal("[yellow]![/yellow] ", variable.message)
        warnings += 1

    for provider, models in sorted(routes.items()):
        p, f, w = _check_single_provider(provider, config, runtime_paths, models=models)
        passed += p
        failed += f
        warnings += w

    return passed, failed, warnings


def _print_validation(
    valid: bool | None,
    detail: str,
    pass_msg: str,
    fail_msg: str,
    warn_msg: str,
) -> tuple[int, int, int]:
    """Print a tri-state validation result. Returns (passed, failed, warnings)."""
    if valid is True:
        print_literal("[green]✓[/green] ", pass_msg)
        return 1, 0, 0
    if valid is False:
        print_literal("[red]✗[/red] ", f"{fail_msg} ({detail})")
        return 0, 1, 0
    print_literal("[yellow]![/yellow] ", f"{warn_msg} ({detail})")
    return 0, 0, 1


def _check_single_provider(  # noqa: PLR0911 - one result per provider route
    provider: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    models: Mapping[str, ModelConfig],
) -> tuple[int, int, int]:
    """Validate permitted models on one canonical route. Returns (passed, failed, warnings)."""
    if provider == "vertexai_claude":
        if config.model_stage is not None:
            print_literal("[yellow]![/yellow] ", "vertexai_claude: skipping bare connection probe with a model stage")
            return 0, 0, 1
        passed = failed = warnings = 0
        for model_config in models.values():
            valid, detail = _validate_vertexai_claude_connection(model_config, runtime_paths)
            p, f, w = _print_validation(
                valid,
                detail,
                f"{provider} connection valid for {model_config.id}",
                f"{provider} connection failed for {model_config.id}",
                f"{provider}: could not validate connection for {model_config.id}",
            )
            passed += p
            failed += f
            warnings += w
        return passed, failed, warnings

    if provider == "ollama":
        return _check_ollama_models(config, runtime_paths, models.keys())

    if provider == "claude_code":
        return _check_claude_code(models, runtime_paths)

    if provider == "github_copilot":
        return _check_github_copilot(config, runtime_paths, models.keys())

    env_key = env_key_for_provider(provider)
    if not env_key:
        return 0, 0, 0

    return _check_shared_key(provider, env_key, config, runtime_paths, models)


def _check_claude_code(models: Mapping[str, ModelConfig], runtime_paths: RuntimePaths) -> tuple[int, int, int]:
    """Check each Claude Code executable and profile pair. Returns (passed, failed, warnings).

    Claude Code is started as a request would start it and closed without a prompt, so the check spends nothing of
    the subscription and reads no credential.
    """
    from mindroom.providers.claude_code.builder import build_provider  # noqa: PLC0415 - loads the provider families

    passed = failed = warnings = 0
    checked: set[str] = set()
    sdk_unavailable = False
    for name, model_config in models.items():
        try:
            provider = build_provider(
                apply_reasoning_level(model_config),
                runtime_paths,
                execution_identity=None,
            )
            if provider.target.scope_key in checked:
                continue
            checked.add(provider.target.scope_key)
            asyncio.run(provider.preflight())
        except (ProviderError, ValueError, ImportError) as exc:
            # A process that did not start may start the next time. A refusal, a wrong setting, or a missing or
            # unfit Claude Agent SDK needs the user.
            valid = None if isinstance(exc, ProviderError) and exc.retryable else False
            detail = f"{name}: {exc}"
            sdk_unavailable = isinstance(exc, ImportError)
        else:
            valid, detail = True, ""
        p, f, w = _print_validation(
            valid,
            detail,
            "claude_code: Claude Code is signed in to a Claude subscription",
            "claude_code: Claude Code cannot answer",
            "claude_code: could not check Claude Code",
        )
        passed, failed, warnings = passed + p, failed + f, warnings + w
        if sdk_unavailable:
            break
    return passed, failed, warnings


def _check_github_copilot(
    config: Config,
    runtime_paths: RuntimePaths,
    model_names: Collection[str],
) -> tuple[int, int, int]:
    """Check each model's Copilot sign-in, entitlement, and settings without sending a prompt."""
    from mindroom.providers.github_copilot.builder import build_provider  # noqa: PLC0415 - optional SDK route
    from mindroom.providers.registry import configured_model  # noqa: PLC0415 - loads the provider families

    passed = failed = warnings = 0
    sdk_unavailable = False
    valid: bool | None
    for name in model_names:
        try:
            resolved = configured_model(config, runtime_paths, name)
            if variable := unset_api_key_variable(resolved, runtime_paths):
                valid, detail = False, f"{variable} not set"
            else:
                try:
                    provider = build_provider(
                        resolved,
                        runtime_paths,
                        execution_identity=None,
                        auto_install=not sdk_unavailable,
                    )
                except ImportError:
                    if sdk_unavailable:
                        continue
                    sdk_unavailable = True
                    raise
                asyncio.run(provider.preflight())
                valid, detail = True, ""
        except OSError as exc:
            valid, detail = None, str(exc)
        except (ProviderError, ValueError, ImportError) as exc:
            valid, detail = (None if isinstance(exc, ProviderError) and exc.retryable else False), str(exc)
        subject = f"github_copilot ({name})"
        p, f, w = _print_validation(
            valid,
            detail,
            f"{subject}: sign-in and model access verified",
            f"{subject}: GitHub Copilot cannot answer",
            f"{subject}: could not check GitHub Copilot",
        )
        passed, failed, warnings = passed + p, failed + f, warnings + w
    return passed, failed, warnings


def _skip_unbound_shared_key(subject: str) -> tuple[int, int, int]:
    """Report that a probe has no authorized destination for the shared key."""
    print_literal(
        "[dim]Skipped due to AI policy:[/dim] ",
        f"{subject}: no permitted destination is known to use the shared key at the probe endpoint",
    )
    return 0, 0, 0


def _check_shared_key(
    provider: str,
    env_key: str,
    config: Config,
    runtime_paths: RuntimePaths,
    models: Mapping[str, ModelConfig],
) -> tuple[int, int, int]:
    """Check a shared key at the provider's API; opted-in policy requires a permitted, unredirected consumer."""
    policy_enabled = config.ai_policy is not None
    require_binding = policy_enabled and provider in PROVIDER_KEY_CHECKS
    shared = _shared_key(provider, env_key, runtime_paths, allow_env_fallback=not require_binding)
    if shared is None:
        return _skip_unbound_shared_key(provider)
    api_key, key_name = shared
    if not api_key:
        # `_check_providers` already warned about the missing variable.
        return 0, 0, 0
    variables = _endpoint_variables(env_key, runtime_paths)
    for model in models.values():
        client_params = (model.extra_kwargs or {}).get("client_params")
        if variable := env_auth_header_override(provider, runtime_paths, client_params):
            variables.append(variable)
            break
    consumers = _models_reading_shared_key(models, runtime_paths, policy_enabled=policy_enabled)
    consumer_settings = [
        (model, _endpoint_settings({"host": model.host, "extra_kwargs": model.extra_kwargs}, f"models.{name}"))
        for name, model in consumers.items()
    ]
    if require_binding and (
        variables
        or not any(
            not reasons and model_uses_probe_endpoint(model, runtime_paths=runtime_paths)
            for model, reasons in consumer_settings
        )
    ):
        return _skip_unbound_shared_key(provider)
    if _report_key_not_checked(provider, provider, key_name, variables):
        return 0, 0, 1
    skipped = sum(_report_key_not_checked(provider, provider, key_name, reasons) for _, reasons in consumer_settings)
    if skipped and skipped == len(consumer_settings):
        return 0, 0, skipped
    passed, failed, warnings = _check_api_key(provider, provider, api_key, key_name)
    return passed, failed, warnings + skipped


def _check_api_key(subject: str, provider: str, api_key: str, key_name: str) -> tuple[int, int, int]:
    """Probe the provider's API and report the outcome without printing the key."""
    valid, detail = _validate_provider_key(provider, api_key)
    return _print_validation(
        valid,
        detail,
        f"{subject}: {key_name} valid",
        f"{subject}: {key_name} invalid",
        f"{subject}: could not validate {key_name}",
    )


def _check_memory_config(config: Config, runtime_paths: RuntimePaths) -> tuple[int, int, int]:
    """Check memory LLM and embedder configuration. Returns (passed, failed, warnings)."""
    backends = {memory_backend(config, name) for name in config.agents or (None,)}

    if len(backends) > 1:
        labels = "/".join("disabled" if backend == "none" else backend for backend in sorted(backends))
        console.print(f"[green]✓[/green] Memory backend: mixed (per-agent {labels})")
    else:
        backend = next(iter(backends))
        label = {"none": "disabled", "file": "file (markdown)", "vector": "vector memory"}.get(backend, backend)
        console.print(f"[green]✓[/green] Memory backend: {label}")
    uses_vector = "vector" in backends or any(team_uses_vector(config, name) for name in config.teams)
    passed, failed, warnings = _check_memory_llm(config, runtime_paths=runtime_paths) if uses_vector else (1, 0, 0)
    if semantic_embedder_configured(config):
        p, f, w = _check_memory_embedder(config, runtime_paths, vector_memory=uses_vector)
        return passed + p, failed + f, warnings + w
    return passed, failed, warnings


def _check_ollama_memory_llm(config: Config, runtime_paths: RuntimePaths) -> tuple[int, int, int]:
    """Check the Ollama server used by the configured or default memory LLM."""
    if (options := _ollama_options("Memory LLM", partial(_memory_ollama_options, config, runtime_paths))) is None:
        return 0, 0, 1
    if config.memory.llm is not None:
        return _check_ollama_server("Memory LLM: ollama", options)
    ollama_host = _ollama_host(options)
    print_literal(
        "[yellow]![/yellow] ",
        f"Memory LLM not configured (defaults to ollama at {ollama_host}; see memory/config.py fallback)",
    )
    valid, detail = _ollama_reachable(options)
    if valid is not True:
        print_literal("[red]✗[/red] ", f"Default Ollama for memory LLM unreachable ({ollama_host}: {detail})")
        return 0, 1, 0
    return 0, 0, 1


def _check_memory_llm(config: Config, runtime_paths: RuntimePaths) -> tuple[int, int, int]:  # noqa: PLR0911
    """Check memory LLM configuration. Returns (passed, failed, warnings)."""
    from mindroom.memory.config import (  # noqa: PLC0415 - only check when vector memory is selected
        LegacyMemoryLLMBindingError,
        resolve_memory_llm_binding,
    )

    llm = config.memory.llm
    if _probe_skipped(config, "memory", "memory.llm", llm.tags if llm else ()):
        return 0, 0, 0
    if llm is None or llm.provider == "ollama":
        return _check_ollama_memory_llm(config, runtime_paths)

    subject = f"Memory LLM ({llm.provider}/{llm.config.get('model', 'default')})"
    if llm.provider not in {"openai", "openrouter", "anthropic"}:
        print_literal("[yellow]![/yellow] ", f"{subject}: could not validate API key (no key check for this provider)")
        return 0, 0, 1
    try:
        binding = resolve_memory_llm_binding(llm, runtime_paths)
    except LegacyMemoryLLMBindingError as exc:
        print_literal("[red]✗[/red] ", str(exc))
        return 0, 1, 0
    except (OSError, ValueError):
        print_literal(
            "[yellow]![/yellow] ",
            f"{subject}: could not resolve extraction settings; check the credential store",
        )
        return 0, 0, 1
    variable = env_auth_header_override(llm.provider, runtime_paths)
    if llm.provider == "anthropic" and variable:
        print_literal("[yellow]![/yellow] ", f"{subject}: API key not checked (auth set by {variable})")
        return 0, 0, 1
    if not binding.api_key:
        print_literal("[yellow]![/yellow] ", f"{subject}: {env_key_for_provider(llm.provider)} not set")
        return 0, 0, 1
    if llm.config.get("host"):
        print_literal(
            "[yellow]![/yellow] ",
            f"{subject}: {binding.key_source} not checked: memory.llm.config.host does not establish the extraction endpoint",
        )
        return 0, 0, 1
    if _report_key_not_checked(
        subject,
        llm.provider,
        binding.key_source,
        [reason for reason in (binding.endpoint_override, variable) if reason],
    ):
        return 0, 0, 1
    return _check_api_key(subject, llm.provider, binding.api_key, binding.key_source)


def _check_memory_embedder(  # noqa: PLR0911
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    vector_memory: bool = False,
) -> tuple[int, int, int]:
    """Check memory embedder configuration. Returns (passed, failed, warnings)."""
    emb = config.memory.embedder
    if _probe_skipped(config, "embedding", "memory.embedder", emb.tags):
        return 0, 0, 0
    if emb.provider == "ollama":
        options = _ollama_options(
            "Memory embedder",
            partial(_ollama_embedder_options, config, runtime_paths, vector_memory=vector_memory),
        )
        return (0, 0, 1) if options is None else _check_ollama_server("Memory embedder: ollama", options)

    if emb.provider == "huggingface" and (
        not vector_memory or semantic_embedder_configured(config, include_vector=False)
    ):
        print_literal("[red]✗[/red] ", "Memory embedder: huggingface is only supported by vector memory")
        return 0, 1, 0

    if emb.provider in {"sentence_transformers", "huggingface"}:
        valid, detail = _validate_sentence_transformers_embedder(
            runtime_paths,
            emb.config.model,
            unprompted=vector_memory,
        )
        return _print_validation(
            valid,
            detail,
            f"Memory embedder: sentence_transformers/{emb.config.model} local model loaded",
            f"Memory embedder: sentence_transformers/{emb.config.model} local model failed",
            f"Memory embedder: sentence_transformers/{emb.config.model} could not validate",
        )

    if emb.provider in {"openai", "vertex_ai"}:
        # One real embedding round-trip through the shared probe, which builds
        # the configured embedder: openai resolves the key via get_embedder_api_key
        # (explicit config key > 'embedder' credential > openai fallback), and
        # vertex_ai authenticates with Google Cloud credentials.
        error = probe_embedder(config, runtime_paths)
        host_suffix = f" ({emb.config.host})" if emb.config.host else ""
        probe_valid = True if error is None else None if error == EMBEDDER_UNREACHABLE_DETAIL else False
        detail = error or ""
        if error is not None and emb.config.host:
            detail = _with_local_network_hint(detail, emb.config.host)
        return _print_validation(
            probe_valid,
            detail,
            f"Memory embedder: {emb.provider}/{emb.config.model} embedding round-trip succeeded{host_suffix}",
            f"Memory embedder: {emb.provider}/{emb.config.model} embedding request failed{host_suffix}",
            f"Memory embedder: {emb.provider}/{emb.config.model} could not reach embeddings endpoint{host_suffix}",
        )

    # Unknown embedding providers have no verified credential binding.
    if config.ai_policy is not None and provider_route(emb.provider) in PROVIDER_KEY_CHECKS:
        return _skip_unbound_shared_key(f"Memory embedder ({emb.provider})")
    env_key = env_key_for_provider(emb.provider)
    api_key = get_secret_from_env(env_key, runtime_paths=runtime_paths) if env_key else None
    if env_key and not api_key:
        console.print(
            f"[yellow]![/yellow] Memory embedder ({emb.provider}): {env_key} not set",
        )
        return 0, 0, 1
    variables = _endpoint_variables(env_key, runtime_paths) if env_key else []
    if _report_key_not_checked("Memory embedder", emb.provider, env_key or "", variables):
        return 0, 0, 1

    valid, detail = _validate_provider_key(emb.provider, api_key or "")
    return _print_validation(
        valid,
        detail,
        f"Memory embedder: {emb.provider}/{emb.config.model} API key valid",
        f"Memory embedder: {emb.provider}/{emb.config.model} API key invalid",
        f"Memory embedder: {emb.provider}/{emb.config.model} could not validate",
    )


def _validate_sentence_transformers_embedder(
    runtime_paths: RuntimePaths,
    model: str,
    *,
    unprompted: bool,
) -> tuple[bool, str]:
    """Validate a local sentence-transformers model with a tiny embedding request."""
    try:
        embedder = create_sentence_transformers_embedder(runtime_paths, model, unprompted=unprompted)
        embedding = embedder.embed(["mindroom doctor embedder check"], purpose="query")[0]
    except Exception as exc:
        return False, str(exc)

    if not embedding:
        return False, "empty embedding vector"
    return True, ""


def _check_matrix_homeserver(runtime_paths: RuntimePaths, config: Config | None = None) -> tuple[int, int, int]:
    """Check Matrix homeserver reachability. Returns (passed, failed, warnings)."""
    homeserver = constants.runtime_matrix_homeserver(runtime_paths=runtime_paths)
    url = matrix_versions_url(homeserver)
    try:
        response = httpx.get(url, timeout=5, verify=constants.runtime_matrix_ssl_verify(runtime_paths=runtime_paths))
    except httpx.TransportError as exc:
        print_literal("[red]✗[/red] ", f"Matrix homeserver unreachable: {homeserver} ({exc})")
        return 0, 1, 0
    if response_has_matrix_versions(response):
        sliding_configured = config is not None and config.matrix_sync.mode == "sliding"
        if sliding_configured and not response_advertises_sliding_sync(response):
            print_literal(
                "[red]✗[/red] ",
                f"Matrix homeserver does not advertise MSC4186 Simplified Sliding Sync ({MSC4186_UNSTABLE_FEATURE}): "
                f"{homeserver}. Set matrix_sync.mode: classic or upgrade the homeserver.",
            )
            return 0, 1, 0
        print_literal("[green]✓[/green] Matrix homeserver: ", homeserver)
        return 1, 0, 0
    detail = f"HTTP {response.status_code}" if not response.is_success else "returned invalid /versions payload"
    print_literal("[red]✗[/red] ", f"Matrix homeserver {detail}: {homeserver}")
    return 0, 1, 0


def _check_pairing(runtime_paths: RuntimePaths) -> tuple[int, int, int]:
    """Check hosted pairing state. Returns (passed, failed, warnings).

    An unpaired hosted install before its first run is normal because `mindroom run` pairs it, so it counts as passed.
    A warning would keep the macOS app's Check step at "Needs attention" on every first run.
    """
    if provisioning_url_from_env(runtime_paths) is None or registration_token_from_env(runtime_paths) is not None:
        # Without hosted provisioning, or with a registration token, agents register without pairing.
        return 0, 0, 0
    try:
        required = local_pairing_required(runtime_paths)
        paired = local_provisioning_client_credentials_from_env(runtime_paths) is not None
    except ValueError as exc:
        print_literal("[red]✗[/red] Pairing: ", exc)
        return 0, 1, 0
    if required:
        console.print(
            "[green]✓[/green] Not paired yet: `mindroom run` will print a link to approve "
            "with your MindRoom Chat account",
        )
        return 1, 0, 0
    if paired:
        console.print("[green]✓[/green] Paired with MindRoom Chat")
        return 1, 0, 0
    return 0, 0, 0


def _check_storage_writable(runtime_paths: RuntimePaths) -> tuple[int, int, int]:
    """Check storage directory is writable. Returns (passed, failed, warnings)."""
    storage = runtime_paths.storage_root
    try:
        storage.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=storage)
        os.close(fd)
        Path(tmp).unlink()
    except OSError as exc:
        print_literal("[red]✗[/red] ", f"Storage not writable: {storage} ({exc})")
        return 0, 1, 0
    print_literal("[green]✓[/green] Storage writable: ", f"{storage}/")
    return 1, 0, 0
