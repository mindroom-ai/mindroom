"""Run the egress broker inside the primary and give each worker-routed call and primary shell call its broker env."""

from __future__ import annotations

import asyncio
import functools
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.browser.destination_proxy import browser_egress, proxy_env_setting
from mindroom.config.egress_broker import EgressBrokerConfig
from mindroom.constants import trusted_tool_runtime_env_values
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.egress_broker.agent_scope import broker_serves_primary_shell
from mindroom.egress_broker.audit import AuditLog
from mindroom.egress_broker.ca import BrokerCA
from mindroom.egress_broker.dial import DialPolicy
from mindroom.egress_broker.env import (
    BROKER_CA_PEM_ENV,
    apply_runner_ca_bundle,
    broker_execution_env,
    broker_git_config,
    egress_broker_enabled,
    personal_page_served,
    primary_callback_hosts,
)
from mindroom.egress_broker.github_app import github_app_secret
from mindroom.egress_broker.messages import ScopeInfo
from mindroom.egress_broker.oauth_source import oauth_status, resolve_oauth_token
from mindroom.egress_broker.proxy import EgressBroker
from mindroom.egress_broker.rules import EgressRules
from mindroom.egress_broker.secrets import (
    PERSONAL_WORKER_SCOPES,
    Secret,
    SecretMissing,
    SecretNotForAgent,
    SecretResult,
    SecretServiceChanged,
    load_secret,
    service_status,
)
from mindroom.egress_broker.tokens import TokenSigner, WorkerClaims
from mindroom.egress_broker.user_services import consistent_read, effective_config, services_for_agent
from mindroom.github_app_auth import GitHubAppTokenProvider
from mindroom.logging_config import get_logger
from mindroom.origins import configured_public_url
from mindroom.runtime_env_policy import (
    CREDENTIALS_ENCRYPTION_KEY_ENV,
    EGRESS_BROKER_ENV_BY_KEY,
    credentials_encryption_key_value,
)
from mindroom.runtime_resolution import resolve_agent_execution
from mindroom.tool_system.tool_environment import ToolEnvironment
from mindroom.tool_system.worker_routing import normal_worker_key

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping

    from mindroom.browser.destination_proxy import BrowserEgress
    from mindroom.config.egress_broker import EgressService
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.egress_broker.secrets import SecretRequest
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, ToolExecutionIdentity

__all__ = [
    "active_audit_log",
    "active_ca_pem",
    "execution_env_for_local_child",
    "execution_env_for_primary_shell",
    "execution_env_for_worker",
    "manage_url",
    "serve_egress_broker",
    "turn_off_unusable_default_broker",
]

logger = get_logger(__name__)

_THREAD_NAME = "mindroom-egress-broker"
_DEFAULT_HOST = "0.0.0.0"  # noqa: S104 - workers reach the broker over the container or pod network
# Each wildcard bind address and the loopback address primary commands dial for it: a listener bound to `::` takes
# only IPv6 here, so it is reached on `::1`, never `127.0.0.1`.
_WILDCARD_LOOPBACK = {"0.0.0.0": "127.0.0.1", "::": "::1"}  # noqa: S104
_DEFAULT_TOKEN_TTL_SECONDS = 604800
_PROXY_NAMES = frozenset({"http_proxy", "https_proxy", "all_proxy"})
_STOP_TIMEOUT_SECONDS = 5.0
# OAuth lookups can wait up to a token endpoint's deadline, so they get a small pool of their own: a stalled
# provider holds at most these threads, never the loop's default executor that key lookups, audit writes, and
# leaf certificates share.
_OAUTH_LOOKUP_WORKERS = 4


@dataclass(frozen=True)
class _BrokerSettings:
    host: str
    port: int
    # None when no worker-facing URL is set: the default broker serves only the primary's shell calls.
    url: str | None
    token_ttl_seconds: int

    @property
    def primary_url(self) -> str:
        """Return where the primary's own commands reach the bound broker, since the worker-facing `url` may not."""
        host = _WILDCARD_LOOPBACK.get(self.host, self.host)
        return f"http://[{host}]:{self.port}" if ":" in host else f"http://{host}:{self.port}"


@dataclass(frozen=True)
class _BrokerRuntime:
    """What brokered calls and the admin API need from the running broker.

    `primary_url` and `primary_ca_env` are the broker URL and CA file variables of shell commands run in the primary.
    """

    url: str | None
    signer: TokenSigner
    ca_pem: str
    audit: AuditLog
    credentials_manager: CredentialsManager
    primary_url: str
    primary_ca_env: Mapping[str, str]
    local_child_ca_env: Mapping[str, str]


@dataclass
class _ActiveBroker:
    runtime: _BrokerRuntime | None = None


_active = _ActiveBroker()


def _positive_int(name: str, raw: str, *, maximum: int | None = None) -> int:
    value = int(raw) if raw.isascii() and raw.isdigit() else 0
    if value < 1 or (maximum is not None and value > maximum):
        bound = f"from 1 to {maximum}" if maximum is not None else "of at least 1"
        msg = f"{name} must be an integer {bound}."
        raise ValueError(msg)
    return value


def _require_proxy_url(name: str, url: str) -> None:
    """Reject a worker-facing URL that proxy clients cannot use: it needs an http(s) scheme and a host."""
    try:
        parts = urlsplit(url)
        valid = parts.scheme in {"http", "https"} and bool(parts.hostname)
    except ValueError:
        valid = False
    if not valid:
        msg = f"{name} must be an http:// or https:// URL with a host, such as http://host.docker.internal:8768."
        raise ValueError(msg)


def _broker_settings(runtime_paths: RuntimePaths) -> _BrokerSettings | None:
    """Read and validate the broker env; None when the port setting turns the broker off.

    Without a port the broker listens on a loopback port the system picks, for the primary's shell calls only: a
    fixed default could collide with another MindRoom on the machine, and nothing outside the process needs to know it.
    """

    def env(key: str) -> str:
        return (runtime_paths.env_value(EGRESS_BROKER_ENV_BY_KEY[key]) or "").strip()

    if not egress_broker_enabled(runtime_paths):
        return None
    raw_ttl = env("token_ttl_seconds")
    ttl = _positive_int(EGRESS_BROKER_ENV_BY_KEY["token_ttl_seconds"], raw_ttl) if raw_ttl else None
    if not env("port"):
        return _BrokerSettings(
            host="127.0.0.1",
            port=0,
            url=None,
            token_ttl_seconds=ttl or _DEFAULT_TOKEN_TTL_SECONDS,
        )
    port = _positive_int(EGRESS_BROKER_ENV_BY_KEY["port"], env("port"), maximum=65535)
    if not (url := env("url")):
        msg = f"{EGRESS_BROKER_ENV_BY_KEY['url']} is required when {EGRESS_BROKER_ENV_BY_KEY['port']} is set"
        raise ValueError(msg)
    _require_proxy_url(EGRESS_BROKER_ENV_BY_KEY["url"], url)
    return _BrokerSettings(
        host=env("host") or _DEFAULT_HOST,
        port=port,
        url=url,
        token_ttl_seconds=ttl or _DEFAULT_TOKEN_TTL_SECONDS,
    )


def _operator_egress(runtime_paths: RuntimePaths) -> BrowserEgress:
    """Return the operator proxies the primary's own env names, refusing any it names but cannot use.

    ``browser_egress`` ignores an unsupported proxy URL and dials directly. The broker must not: where the
    operator proxy is the only route out, a silent direct dial would just fail, and where it is a policy,
    it would be bypassed. So a proxy variable that is set but leaves its scheme without an upstream stops startup.
    The error names the variable and never its value, which may hold credentials.
    """
    envs = (runtime_paths.process_env, os.environ)
    egress = browser_egress(*envs, egress_control=False)
    upstreams = {"http": egress.upstream_for(80), "https": egress.upstream_for(443)}
    for scheme, variable in (("http", "HTTP_PROXY"), ("https", "HTTPS_PROXY")):
        if proxy_env_setting(envs, variable.lower()) and upstreams[scheme] is None:
            raise ValueError(_unusable_proxy_message(variable))
    # Past the checks above, a scheme without an upstream has no variable of its own, so ALL_PROXY was its fallback.
    if proxy_env_setting(envs, "all_proxy") and None in upstreams.values():
        raise ValueError(_unusable_proxy_message("ALL_PROXY"))
    return egress


def _unusable_proxy_message(variable: str) -> str:
    return (
        f"{variable} cannot be used by the egress broker: "
        "it supports only http:// or https:// proxies without credentials or paths."
    )


def manage_url(runtime_paths: RuntimePaths) -> str | None:
    """Return where a missing egress secret is set: the personal page where it is served, else the dashboard.

    The dashboard sets only shared and unscoped keys, so a refusal for a personal scope names no page without the
    personal one (see `ScopeInfo`).
    """
    public_url = configured_public_url(runtime_paths)
    if public_url is None:
        return None
    if personal_page_served(runtime_paths):
        return f"{public_url}/connections/egress"
    return f"{public_url}/"


class _LastGoodConfig:
    """The primary's config as the broker reads it: once per CONNECT, request, and secret lookup.

    While the provider has no valid config (it returns None or raises, for example after an invalid edit),
    the broker keeps the last config it read, so a broken save cannot turn ``deny`` into ``passthrough``.
    Before any good read the broker has no rules: nothing is injected.
    """

    def __init__(
        self,
        config_provider: Callable[[], Config | None],
        credentials_manager: CredentialsManager,
        *,
        personal_page: bool,
    ) -> None:
        self._config_provider = config_provider
        self._credentials_manager = credentials_manager
        self._personal_page = personal_page
        self._config: Config | None = None

    def current(self) -> Config | None:
        try:
            config = self._config_provider()
        except Exception:
            # The owner's config loader can raise anything mid-reload; the last good config stays.
            return self._config
        if config is not None:
            self._config = config
        return self._config

    def rules(self, claims: WorkerClaims) -> EgressRules:
        """Return the rules for one requester: the config's services plus their scope's own services.

        Reads the scope's store on a cache miss, so the broker calls it in a thread.
        """
        config = self.current()
        if config is None:
            return EgressRules.from_config(EgressBrokerConfig())
        operator = config.egress_broker
        effective = effective_config(operator, self._credentials_manager, claims.to_worker_target())
        if claims.public_only:
            operator, effective = _public_rules(operator), _public_rules(effective)
        return EgressRules(operator=operator, effective=effective)

    def scope_info(self, claims: WorkerClaims) -> ScopeInfo:
        """Return who can add a missing key for one requester: themselves, or a shared agent's credential managers.

        `user` and `user_agent` scopes are personal, and their users set keys only where the personal page is served;
        `shared` and unscoped agents are shared.
        """
        config = self.current()
        agent = None if config is None else config.agents.get(claims.agent_name)
        managers = () if agent is None else tuple(agent.credential_managers)
        return ScopeInfo(
            shared=claims.worker_scope not in PERSONAL_WORKER_SCOPES,
            managers=managers,
            personal_page=self._personal_page,
        )


def _public_rules(config: EgressBrokerConfig) -> EgressBrokerConfig:
    services = {
        name: service.model_copy(update={"restrict_only": True})
        for name, service in config.services.items()
        if service.restrict_only or service.restrict_to_rules
    }
    return config.model_copy(update={"private_networks": [], "services": services})


def _routed_key(
    config: _LastGoodConfig,
    credentials_manager: CredentialsManager,
    target: ResolvedWorkerTarget,
    name: str,
    routed: EgressService,
) -> Secret | SecretServiceChanged | None:
    """Return the scope's key for `name` if, once it is read, the effective config still defines `name` as `routed`.

    An `admin_key` service's key is its administrator key. None without a key, for a service with its own account
    (`oauth_separate_account`), which uses only that account, and for a `github_app` service, which uses only its
    App. Under `consistent_read` no user-service write lands during the read and the check. A config change does not
    take that lock, so the check reads the current config after the key: a key saved after the config moved `name` to
    other hosts is only read once the new config is current, and the check then refuses it.
    """
    with consistent_read():
        key = (
            None
            if routed.oauth_separate_account or routed.github_app is not None
            else load_secret(credentials_manager, target, name, admin_key=routed.admin_key)
        )
        current = config.current()
        effective = None if current is None else effective_config(current.egress_broker, credentials_manager, target)
        if effective is None or effective.services.get(name) != routed:
            return SecretServiceChanged()
    return Secret(key) if key else None


async def _resolve_secret(
    claims: WorkerClaims,
    name: str,
    routed: EgressService,
    request: SecretRequest,
    *,
    config: _LastGoodConfig,
    runtime_paths: RuntimePaths,
    credentials_manager: CredentialsManager,
    oauth_executor: ThreadPoolExecutor,
    github_app_tokens: GitHubAppTokenProvider,
) -> SecretResult:
    """Return the secret for service `name` in the claims' scope: the stored key, else the OAuth connection's token.

    A service whose `agents` list leaves out the claims' routing agent resolves nothing (`SecretNotForAgent`).
    A service with its own account gets only that account's token, never a key stored under its name, and a
    `github_app` service only a token its App mints for the request's repository (`github_app_secret`), which
    `github_app_tokens` caches until shortly before it expires.

    `routed` is the definition of `name` whose rule routed the request. The requester's effective config (the
    config's services plus the scope's own) must still define `name` as `routed`, or the result is
    `SecretServiceChanged`: a service saved since routing may be meant for other hosts. The key read and that check
    run in one call on the loop's default executor (`_routed_key`); the OAuth lookup, which may refresh, then
    runs on `oauth_executor` with the provider and `read_only` of the checked definition and the `request` facts, which
    an account allowed only to read is checked against. A stored key is never limited by that.
    """
    target = claims.to_worker_target()
    if not routed.serves_agent(target.routing_agent_name):
        return SecretNotForAgent()
    stored = await asyncio.to_thread(_routed_key, config, credentials_manager, target, name, routed)
    if stored is not None:
        return stored
    if routed.github_app is not None:
        return await github_app_secret(
            routed.github_app,
            request,
            service=name,
            credentials_manager=credentials_manager,
            tokens=github_app_tokens,
        )
    if routed.oauth_provider is None:
        return SecretMissing(admin_key=routed.admin_key)
    current = config.current()
    if current is None:
        # Without a config nothing defines `name`, so `routed` is not its definition.
        return SecretServiceChanged()
    lookup = functools.partial(
        resolve_oauth_token,
        service=name,
        provider_id=routed.oauth_provider,
        config=current,
        runtime_paths=runtime_paths,
        credentials_manager=credentials_manager,
        worker_target=target,
        request=request,
        read_only=routed.read_only,
        separate_account=routed.oauth_separate_account,
    )
    return await asyncio.get_running_loop().run_in_executor(oauth_executor, lookup)


class _BrokerService:
    """One broker: its state under ``<storage>/egress_broker/`` and the daemon thread whose own loop serves it.

    The bot's event loop never carries broker traffic. ``start`` and ``stop`` block, so callers on an event
    loop run them in a thread.
    """

    def __init__(
        self,
        runtime_paths: RuntimePaths,
        settings: _BrokerSettings,
        *,
        config_provider: Callable[[], Config | None],
        credentials_manager: CredentialsManager,
    ) -> None:
        self._runtime_paths = runtime_paths
        self._settings = settings
        self._config_provider = config_provider
        self._credentials_manager = credentials_manager
        self.runtime: _BrokerRuntime | None = None
        self._audit: AuditLog | None = None
        self._oauth_executor: ThreadPoolExecutor | None = None
        self._thread: threading.Thread | None = None
        self._listening = threading.Event()
        self._start_error: Exception | None = None
        self._request_stop: Callable[[], object] | None = None

    def start(self) -> None:
        """Load or create the broker state, then block until the listener is bound; re-raise the bind error."""
        # Upstream dials follow the primary's own HTTPS_PROXY and NO_PROXY, like its other outbound traffic.
        dial_policy = DialPolicy(egress=_operator_egress(self._runtime_paths))
        state_dir = self._runtime_paths.storage_root / "egress_broker"
        key = credentials_encryption_key_value(self._runtime_paths.env_value(CREDENTIALS_ENCRYPTION_KEY_ENV))
        ca = BrokerCA.load_or_create(state_dir, key_password=None if key is None else key.encode())
        signer = TokenSigner.load_or_create(state_dir / "token.key", ttl_seconds=self._settings.token_ttl_seconds)
        self._audit = audit = AuditLog(state_dir / "requests.sqlite3")
        credentials_manager = self._credentials_manager
        config = _LastGoodConfig(
            self._config_provider,
            credentials_manager,
            personal_page=personal_page_served(self._runtime_paths),
        )
        self._oauth_executor = oauth_executor = ThreadPoolExecutor(
            max_workers=_OAUTH_LOOKUP_WORKERS,
            thread_name_prefix="mindroom-egress-oauth",
        )
        broker = EgressBroker(
            ca=ca,
            signer=signer,
            rules_provider=config.rules,
            resolve_secret=functools.partial(
                _resolve_secret,
                config=config,
                runtime_paths=self._runtime_paths,
                credentials_manager=credentials_manager,
                oauth_executor=oauth_executor,
                # Its own provider: a provider's refresh lock serves one event loop, and this is the broker's.
                github_app_tokens=GitHubAppTokenProvider(),
            ),
            audit=audit,
            dial_policy=dial_policy,
            # None selects the broker's verifying context: system roots plus certifi.
            upstream_ssl_context=None,
            manage_url=manage_url(self._runtime_paths),
            scope_info=config.scope_info,
        )
        thread = threading.Thread(target=self._run, args=(broker,), name=_THREAD_NAME, daemon=True)
        thread.start()
        # Recorded only once running, so cleanup after a refused start never joins an unstarted thread.
        self._thread = thread
        self._listening.wait()
        if self._start_error is not None:
            raise self._start_error
        # Primary shell commands trust the broker CA through files of the primary's own; its process trust is unchanged.
        # The files keep what the primary's own CA variables name, because the commands inherited those until now:
        # the exported environment, then the runtime values with the `.env`, as the shell tool layers them.
        primary_ca_env = {BROKER_CA_PEM_ENV: ca.cert_pem}
        apply_runner_ca_bundle(
            primary_ca_env,
            state_dir / "primary_ca",
            trusted_before={
                **self._runtime_paths.process_env,
                **trusted_tool_runtime_env_values(self._runtime_paths),
            },
        )
        # Do not copy the primary's CA inputs into a directory child: a combined PEM can also contain a key.
        local_child_ca_env = {BROKER_CA_PEM_ENV: ca.cert_pem}
        apply_runner_ca_bundle(local_child_ca_env, state_dir / "local_child_ca", public_roots_only=True)
        self.runtime = _BrokerRuntime(
            url=self._settings.url,
            signer=signer,
            ca_pem=ca.cert_pem,
            audit=audit,
            credentials_manager=credentials_manager,
            # The bound port, which the system picks for the default broker.
            primary_url=replace(self._settings, port=broker.port).primary_url,
            primary_ca_env=primary_ca_env,
            local_child_ca_env=local_child_ca_env,
        )

    def stop(self) -> None:
        """Stop the broker's loop, which closes the listener and every connection, and join the thread."""
        if self._request_stop is not None:
            with suppress(RuntimeError):  # The loop already ended on its own.
                self._request_stop()
        if self._oauth_executor is not None:
            # A lookup stalled on a token endpoint ends within that endpoint's deadline; stopping never waits for it.
            self._oauth_executor.shutdown(wait=False, cancel_futures=True)
        if self._thread is not None:
            self._thread.join(_STOP_TIMEOUT_SECONDS)
            if self._thread.is_alive():
                # Leave the audit log open for the thread that may still write to it.
                logger.warning("egress_broker_stop_timed_out", timeout_seconds=_STOP_TIMEOUT_SECONDS)
                return
        if self._audit is not None:
            self._audit.close()

    def _run(self, broker: EgressBroker) -> None:
        try:
            asyncio.run(self._serve(broker))
        except Exception as exc:
            # Last-resort guard of the broker thread. A failure before listening is re-raised by start(); a later one
            # is logged.
            if self._listening.is_set():
                logger.exception("egress_broker_thread_failed")
            else:
                self._start_error = exc
        finally:
            self._listening.set()

    async def _serve(self, broker: EgressBroker) -> None:
        await broker.start(self._settings.host, self._settings.port)
        stopping = asyncio.Event()
        loop = asyncio.get_running_loop()
        self._request_stop = lambda: loop.call_soon_threadsafe(stopping.set)
        self._listening.set()
        try:
            await stopping.wait()
        finally:
            await broker.close()


@asynccontextmanager
async def serve_egress_broker(
    runtime_paths: RuntimePaths,
    *,
    config_provider: Callable[[], Config | None],
    credentials_manager: CredentialsManager | None = None,
) -> AsyncIterator[None]:
    """Run the egress broker on its own thread while the context is open; a no-op while its port setting is off.

    `config_provider` returns the primary's current config, read on the broker thread for every CONNECT, so
    service edits apply without a restart; while it returns None or raises, the broker keeps the last config it read.
    Keys are read through `credentials_manager`, by default the runtime's, which is resolved only when the broker
    starts. With a set port, any startup failure, such as invalid settings or a port in use, is raised; the default
    broker stops whatever it started, logs the failure, and MindRoom runs on without it.
    """
    service: _BrokerService | None = None
    try:
        if (settings := _broker_settings(runtime_paths)) is not None:
            service = _BrokerService(
                runtime_paths,
                settings,
                config_provider=config_provider,
                credentials_manager=(
                    credentials_manager
                    if credentials_manager is not None
                    else get_runtime_credentials_manager(runtime_paths)
                ),
            )
            # Startup finishes even if the owner is cancelled meanwhile, so it can be stopped.
            await run_blocking_until_complete(service.start)
    except BaseException as exc:
        if service is not None:
            await run_blocking_until_complete(service.stop)
        if not _default_port(runtime_paths) or not isinstance(exc, Exception):
            raise
        logger.warning("egress_broker_default_unavailable", error_type=type(exc).__name__, error=str(exc))
        service = None
    if service is None:
        yield
        return
    _active.runtime = runtime = service.runtime
    logger.info("egress_broker_started", url=runtime and runtime.primary_url)
    try:
        yield
    finally:
        _active.runtime = None
        await run_blocking_until_complete(service.stop)


def _default_port(runtime_paths: RuntimePaths) -> bool:
    """Whether the broker port is unset, so the broker runs only by default."""
    return not (runtime_paths.env_value(EGRESS_BROKER_ENV_BY_KEY["port"]) or "").strip()


def turn_off_unusable_default_broker(runtime_paths: RuntimePaths, *, api: bool) -> RuntimePaths:
    """Return `runtime_paths` with the default broker off where it cannot serve; a set port is left as it is.

    Without the API nobody can answer the tool's key cards. Any proxy a primary shell would inherit, from the exported
    environment or the `.env`, also keeps it off, so shells on a proxied network route as they did without the broker.
    The warning names the variable, never its value.
    """
    if not egress_broker_enabled(runtime_paths) or not _default_port(runtime_paths):
        return runtime_paths
    if api:
        # Python and curl read these names in any case, so the guard does too.
        layers = (os.environ, runtime_paths.process_env, runtime_paths.env_file_values)
        proxy = next((n for layer in layers for n, v in layer.items() if n.lower() in _PROXY_NAMES and v), None)
        if proxy is None:
            return runtime_paths
        logger.warning("egress_broker_default_off", reason=f"{proxy} is set; set a broker port to use one")
    return replace(runtime_paths, process_env={**runtime_paths.process_env, EGRESS_BROKER_ENV_BY_KEY["port"]: "off"})


def _signable_target(worker_target: ResolvedWorkerTarget) -> ResolvedWorkerTarget:
    """Give an unscoped target, which has no worker key of its own, the unscoped key a dedicated backend routes it by."""
    if worker_target.worker_scope is not None or worker_target.worker_key is not None:
        return worker_target
    worker_key = normal_worker_key(worker_target)
    return worker_target if worker_key is None else replace(worker_target, worker_key=worker_key)


def execution_env_for_worker(
    runtime_paths: RuntimePaths,
    *,
    config: Config | None,
    worker_target: ResolvedWorkerTarget | None,
    call_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return the broker env for one worker-routed call: a fresh scope-bound token, the CA, and placeholders.

    Empty when the broker is not running, there is no config, or the target has no worker identity to sign.
    Placeholders come only from services with a secret in the target's scope, a stored key or a usable OAuth
    connection, checked in the stores the broker injects from. The services are the config's plus the scope's own,
    less those whose `agents` list leaves out the target's agent.
    `call_env` is the env the call already carries; overlaying the result on it keeps its Git config entries.
    """
    runtime = _active.runtime
    if runtime is None or runtime.url is None or config is None or worker_target is None:
        return {}
    return _execution_env(runtime, runtime_paths, config, worker_target, call_env=call_env, broker_url=runtime.url)


def execution_env_for_primary_shell(
    runtime_paths: RuntimePaths,
    *,
    config: Config,
    agent_name: str,
    execution_identity: ToolExecutionIdentity | None,
) -> ToolEnvironment:
    """Return the broker env for one shell call that runs in the primary, as a worker-routed call gets it.

    Empty unless the broker is running and `agent_name` uses it with a shell that runs in the primary. The proxy is
    the broker's loopback URL and the CA the files materialized at start, never the PEM variable. The broker's Git
    config comes as entries the shell appends to the command's own, whatever sets them.
    The call runs without the broker env when building it fails.
    """
    runtime = _active.runtime
    if runtime is None:
        return ToolEnvironment()
    try:
        if not broker_serves_primary_shell(config, agent_name, runtime_paths):
            return ToolEnvironment()
        worker_target = resolve_agent_execution(
            agent_name,
            config,
            runtime_paths,
            execution_identity=execution_identity,
        ).worker_target
        env = _execution_env(
            runtime,
            runtime_paths,
            config,
            worker_target,
            call_env=None,
            broker_url=runtime.primary_url,
            primary_shell=True,
        )
    except Exception as exc:
        # Config, credential-store, and identity resolution can raise anything; the shell command still runs.
        logger.warning("egress_broker_primary_shell_env_failed", agent=agent_name, error_type=type(exc).__name__)
        return ToolEnvironment()
    if not env:
        return ToolEnvironment()
    env.pop(BROKER_CA_PEM_ENV)
    values = {name: value for name, value in env.items() if not name.startswith("GIT_CONFIG_")}
    return ToolEnvironment(
        values={**values, **runtime.primary_ca_env},
        git_config=broker_git_config(env["HTTPS_PROXY"]),
    )


def execution_env_for_local_child(target: ResolvedWorkerTarget) -> dict[str, str]:
    """Return the public-only proxy environment, with no credentials or placeholders."""
    runtime = _active.runtime
    claims = WorkerClaims.from_worker_target(_signable_target(target))
    if runtime is None or claims is None:
        msg = "Local sandbox internet needs a running egress broker and requester identity; use network=false."
        raise ValueError(msg)
    env = broker_execution_env(
        broker_url=runtime.primary_url,
        token=runtime.signer.mint(replace(claims, public_only=True)),
        ca_pem="",
        placeholder_env={},
        extra_no_proxy_hosts=(),
    )
    del env[BROKER_CA_PEM_ENV]
    return {**env, **runtime.local_child_ca_env}


def _execution_env(
    runtime: _BrokerRuntime,
    runtime_paths: RuntimePaths,
    config: Config,
    worker_target: ResolvedWorkerTarget,
    *,
    call_env: Mapping[str, str] | None,
    broker_url: str,
    primary_shell: bool = False,
) -> dict[str, str]:
    """Return the broker env of one call for `worker_target` through `broker_url`; empty without a signable target."""
    claims = WorkerClaims.from_worker_target(_signable_target(worker_target))
    if claims is None:
        return {}
    claims = replace(claims, primary_shell=primary_shell)
    # Check status for the target the broker will rebuild from the token, so both agree on the scope.
    scope_target = claims.to_worker_target()
    try:
        services = effective_config(config.egress_broker, runtime.credentials_manager, scope_target).services
    except Exception as exc:
        # The credential store's backends can raise anything; the broker answers 502 for this scope while the call
        # still gets the proxy env.
        logger.warning("egress_broker_user_services_failed", error_type=type(exc).__name__)
        services = config.egress_broker.services
    services = services_for_agent(services, scope_target.routing_agent_name)
    config_placeholders: dict[str, str] = {}
    user_placeholders: dict[str, str] = {}
    for name, egress_service in services.items():
        if not egress_service.placeholder_env:
            continue
        read_oauth_status = functools.partial(
            oauth_status,
            service=name,
            separate_account=egress_service.oauth_separate_account,
            config=config,
            runtime_paths=runtime_paths,
            credentials_manager=runtime.credentials_manager,
        )
        try:
            configured = service_status(
                runtime.credentials_manager,
                scope_target,
                egress_service,
                name,
                oauth_status=read_oauth_status,
            ).configured
        except Exception as exc:
            # Store and OAuth provider code; one unreadable secret must not fail the call (the broker reports it).
            logger.warning("egress_broker_secret_status_failed", service=name, error_type=type(exc).__name__)
            continue
        if configured:
            from_config = name in config.egress_broker.services
            (config_placeholders if from_config else user_placeholders).update(egress_service.placeholder_env)
    return broker_execution_env(
        broker_url=broker_url,
        token=runtime.signer.mint(claims),
        ca_pem=runtime.ca_pem,
        # A config service's placeholder wins over a user service's for the same variable.
        placeholder_env={**user_placeholders, **config_placeholders},
        extra_no_proxy_hosts=primary_callback_hosts(runtime_paths),
        call_env=call_env,
    )


def active_audit_log() -> AuditLog | None:
    """Return the running broker's request log, or None when the broker is not running."""
    runtime = _active.runtime
    return runtime.audit if runtime is not None else None


def active_ca_pem() -> str | None:
    """Return the running broker's CA certificate in PEM form, or None when the broker is not running."""
    runtime = _active.runtime
    return runtime.ca_pem if runtime is not None else None
