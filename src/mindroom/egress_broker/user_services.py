"""Services users define for their own scope, merged with the config services into the config the broker matches.

A user service has the shape of a config service (`EgressService`) and lives in the same primary-only store as
the scope's egress secrets: one document under the reserved credential name `egress__services`, holding
`{"services": {name: authored service}}`. No service's secret can take that name, since names start with `[a-z0-9]`.

`effective_config` puts the config services first and appends the scope's own services. A user service named like
a config service is ignored, so operator services never change; top-level settings such as `unmatched_hosts` come
from config only. Merged configs are cached per scope, and every save or delete in this process drops the cache.

User services can narrow operator policy, never widen it: `rules.EgressRules` keeps them inside `deny` and inside an
operator's `restrict_to_rules`. A new one never inherits a key stored under its name. On shared or unscoped agents
they cannot use an OAuth connection, since only the operator's services use connected accounts there.
Where they can, the connection only goes to the rule hosts of the built-in presets bound to its provider.
The broker resolves a credential only while the service still has the definition that routed the request
(`consistent_read`), so worker code cannot catch a key or account in the moment a service changes.
Their placeholders are limited to credential-like names and plain values, since a shared agent's services set env
in every requester's sandbox, and config placeholders win over theirs.
"""

from __future__ import annotations

import contextlib
import json
import re
import stat
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindroom.config.egress_broker import EgressService, validate_egress_service_name
from mindroom.config.egress_presets import EGRESS_PRESETS
from mindroom.credentials.manager import CredentialsUnreadableError, credential_layers
from mindroom.egress_broker.rules import config_covers_rule
from mindroom.egress_broker.secrets import (
    delete_egress_document,
    delete_secret,
    egress_store_write_lock,
    is_personal_target,
    load_egress_document,
    save_egress_document,
)
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping

    from mindroom.config.egress_broker import EgressBrokerConfig
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

__all__ = [
    "MAX_RULES_PER_SERVICE",
    "MAX_SERVICE_BYTES",
    "PLACEHOLDER_NAME",
    "PLACEHOLDER_NAME_WORDS",
    "PLACEHOLDER_REFUSED_PREFIX",
    "PLACEHOLDER_REFUSED_WORDS",
    "PLACEHOLDER_VALUE",
    "PLACEHOLDER_VALUE_MAX_LENGTH",
    "InactiveReason",
    "InactiveUserService",
    "ServiceSource",
    "UserServiceConflictError",
    "UserServiceEditor",
    "UserServicesUnavailableError",
    "add_user_service",
    "consistent_read",
    "delete_user_service",
    "edit_user_service",
    "effective_config",
    "inactive_user_services",
    "load_authored_user_service",
    "load_user_services",
    "save_user_service",
    "service_source",
    "services_for_agent",
    "user_service_editor",
    "user_service_hosts_error",
]

logger = get_logger(__name__)

_USER_SERVICES_CREDENTIAL_SERVICE = "egress__services"
_MAX_USER_SERVICES = 50
MAX_RULES_PER_SERVICE = 50
# Serialized authored JSON: one service, and the whole stored document.
MAX_SERVICE_BYTES = 16 * 1024
_MAX_DOCUMENT_BYTES = 256 * 1024

# User placeholder names: one underscore-separated word must be a credential word, so names such as LD_PRELOAD,
# NODE_OPTIONS, BASH_ENV, or PYTHONPATH (which only contains PAT inside a word) never qualify. No word may name a
# command, file, directory, helper, provider, or options setting, and no name may start with SSH_, because tools read
# such variables as programs or paths to run or load (RESTIC_PASSWORD_COMMAND, SOPS_AGE_KEY_CMD, SSH_AUTH_SOCK).
PLACEHOLDER_NAME = re.compile(r"[A-Z][A-Z0-9_]*")
# Tuples keep the order the error messages list the words in. The presets routes serve these constants, the name
# pattern above, and the caps above as `validation`, so the editor checks the same rules before it saves.
PLACEHOLDER_NAME_WORDS = ("TOKEN", "KEY", "SECRET", "PASSWORD", "PAT", "AUTH", "CREDENTIAL")
PLACEHOLDER_REFUSED_WORDS = ("COMMAND", "CMD", "FILE", "DIR", "PROVIDER", "HELPER", "OPTS", "OPTIONS", "EXTENSIONS")
PLACEHOLDER_REFUSED_PREFIX = "SSH_"
PLACEHOLDER_VALUE_MAX_LENGTH = 256
PLACEHOLDER_VALUE = re.compile(rf"[A-Za-z0-9._:-]{{1,{PLACEHOLDER_VALUE_MAX_LENGTH}}}")

type _ScopeKey = tuple[object, ...]
type ServiceSource = Literal["config", "user"]
type InactiveReason = Literal["shadowed", "invalid", "disabled"]


@dataclass(frozen=True)
class InactiveUserService:
    """A stored entry the broker ignores because it is shadowed, invalid, or disabled."""

    name: str
    reason: InactiveReason
    oauth_provider: str | None = None  # Best effort from the stored entry for shadowed or invalid services.


class UserServiceConflictError(Exception):
    """A user service cannot take the name of a config service: the operator's service wins (HTTP 409)."""

    def __init__(self, name: str) -> None:
        super().__init__(f"service name '{name}' is already used by a service your administrator configured")


class UserServicesUnavailableError(ValueError):
    """The editor could not read the scope's services; safe to show to the user."""

    def __init__(self) -> None:
        super().__init__("Agent Keys services are unavailable; try again")


def load_user_services(manager: CredentialsManager, target: ResolvedWorkerTarget | None) -> dict[str, EgressService]:
    """Return the scope's own services; `target=None` is the global store that unscoped agents read.

    An entry that no longer validates is skipped with a warning naming it, so one bad entry spares the rest.
    A placeholder that user services may not set is dropped with a warning naming the service and the variable.
    An entry's `oauth_provider` is dropped outside a personal scope, and when a rule names a host its provider's
    presets do not (`_oauth_hosts_error`), so no OAuth token is resolved or reported for it.
    """
    return _validate_services(_stored_services(manager, target), target)


def _validate_services(stored: Mapping[str, object], target: ResolvedWorkerTarget | None) -> dict[str, EgressService]:
    services: dict[str, EgressService] = {}
    for name, authored in stored.items():
        try:
            service = _validated(name, authored)
        except ValueError as exc:
            # The entry holds whatever the user typed, so only its name and the error type are logged.
            logger.warning("egress_broker_user_service_invalid", service=name, error_type=type(exc).__name__)
            continue
        refused = [
            variable for variable, value in service.placeholder_env.items() if _placeholder_error(variable, value)
        ]
        for variable in refused:
            logger.warning("egress_broker_user_service_placeholder_ignored", service=name, variable=variable)
        if refused:
            allowed = {key: value for key, value in service.placeholder_env.items() if key not in refused}
            service = service.model_copy(update={"placeholder_env": allowed})
        if service.oauth_provider is not None and (not is_personal_target(target) or _oauth_hosts_error(service)):
            logger.warning("egress_broker_user_service_oauth_ignored", service=name)
            service = service.model_copy(update={"oauth_provider": None, "oauth_separate_account": False})
        services[name] = service
    return services


def load_authored_user_service(
    manager: CredentialsManager,
    target: ResolvedWorkerTarget,
    name: str,
) -> tuple[object, EgressService] | None:
    """Read one exact stored entry and its validated model, without dropping any authored settings."""
    entries = _stored_services(manager, target)
    if name not in entries:
        return None
    return entries[name], _validated(name, entries[name])


def inactive_user_services(
    config: EgressBrokerConfig,
    manager: CredentialsManager,
    target: ResolvedWorkerTarget | None,
) -> list[InactiveUserService]:
    """List, by name, the scope's stored entries that `effective_config` leaves out, with the reason.

    An entry is `shadowed` when `config` has a service of that name, whether or not it would still validate, and
    `invalid` when it no longer validates, and otherwise `disabled` when switched off. All still count toward the
    scope's caps and can be deleted. This reads the credential store each time, so async callers run it in a
    thread, and logs nothing per entry, so a listing can call it.
    """
    inactive = []
    for name, authored in sorted(_stored_services(manager, target).items()):
        reason: InactiveReason
        if name in config.services:
            reason = "shadowed"
        else:
            try:
                service = _validated(name, authored)
            except ValueError:
                reason = "invalid"
            else:
                if not service.enabled:
                    inactive.append(InactiveUserService(name, "disabled", service.oauth_provider))
                continue
        named = authored if isinstance(authored, dict) else {}
        provider = named.get("oauth_provider", EGRESS_PRESETS.get(str(named.get("preset")), {}).get("oauth_provider"))
        inactive.append(InactiveUserService(name, reason, provider if isinstance(provider, str) else None))
    return inactive


def save_user_service(
    manager: CredentialsManager,
    target: ResolvedWorkerTarget | None,
    name: str,
    service: EgressService,
    *,
    config_services: Mapping[str, EgressService],
    oauth_providers: Collection[str],
    only_new: bool = False,
    write: bool = True,
) -> None:
    """Add or replace one of the scope's services, stored as authored so a preset stays a preset.

    A new name starts without a key: any key stored under it in the scope, for example one left by a removed config
    service, is deleted first. Replacing an existing service keeps its key, unless it becomes `restrict_only` or
    `oauth_separate_account`, which never use one, so unticking the box later brings back no key. `oauth_providers`
    holds the ids of the registry's providers (`ConfigPlugins.oauth_providers`). `only_new` refuses a name the scope
    already stores, an inactive entry's included, instead of replacing it, and `write=False` only checks.

    Raises UserServicesUnavailableError for an unreadable or malformed stored document,
    UserServiceConflictError when `config_services` has the name, and ValueError for an invalid name, a
    service that sets `oauth_on_shared_workers`, `admin_key`, `agents`, or `github_app`, an OAuth provider (a preset's
    included) that the registry does not know, that a shared or unscoped agent would use, or whose token a rule would
    send off its provider's preset hosts, a placeholder user services may not set, a service with more than 50 rules or
    over 16 KiB, a 51st service in the scope, or a scope document over 256 KiB.
    """
    with user_service_editor(manager, target, name, config_services=config_services, write=write) as editor:
        editor.stage(service, oauth_providers, only_new=only_new)


@dataclass
class UserServiceEditor:
    """One service in the scope's checked snapshot; only the owning context can publish a staged edit."""

    _entries: dict[str, object]
    _target: ResolvedWorkerTarget | None
    _name: str
    _pending: tuple[dict[str, object], bool] | None = None

    @property
    def exists(self) -> bool:
        """Whether the name is stored, even as an invalid or disabled entry."""
        return self._name in self._entries

    def current(self, *, authored: bool = False) -> EgressService | None:
        """Read the effective entry, or require a valid authored entry for toggling its enabled flag."""
        if not self.exists:
            return None
        entry = self._entries[self._name]
        if authored:
            return _validated(self._name, entry)
        return _validate_services({self._name: entry}, self._target).get(self._name)

    def stage(self, service: EgressService, oauth_providers: Collection[str], *, only_new: bool = False) -> None:
        """Validate the edit and final document size before the caller does any account cleanup."""
        validate_egress_service_name(self._name)
        _check_user_service(service)
        _check_service_credentials(service, self._target, oauth_providers)
        new = not self.exists
        if only_new and not new:
            msg = f"service name '{self._name}' is already used by a service of your own"
            raise ValueError(msg)
        if new and len(self._entries) >= _MAX_USER_SERVICES:
            msg = f"a scope can have at most {_MAX_USER_SERVICES} services of its own; delete one before adding another"
            raise ValueError(msg)
        document = _updated_service_document(self._entries, self._name, service)
        self._pending = document, new or service.restrict_only or service.oauth_separate_account

    def _publish(self, manager: CredentialsManager, store: CredentialsManager) -> None:
        if self._pending is None:
            return
        document, reset_key = self._pending
        try:
            if reset_key:
                delete_secret(manager, self._target, self._name)
            # The strict read of this same store is the guard: other service writers wait on this process-local
            # lock, and the editor's cleanup touches only key and account storage. No reread is needed.
            store.save_credentials(_USER_SERVICES_CREDENTIAL_SERVICE, document, replace_unreadable=True)
        finally:
            _cache.invalidate()


@contextlib.contextmanager
def user_service_editor(
    manager: CredentialsManager,
    target: ResolvedWorkerTarget | None,
    name: str,
    *,
    config_services: Mapping[str, EgressService],
    write: bool = True,
) -> Iterator[UserServiceEditor]:
    """Read the writable scope once and publish a staged edit only on successful exit."""
    with _checked_service_edit(manager, target, name, config_services) as (store, _, editor):
        yield editor
        if write:
            editor._publish(manager, store)


@contextlib.contextmanager
def _checked_service_edit(
    manager: CredentialsManager,
    target: ResolvedWorkerTarget | None,
    name: str,
    config_services: Mapping[str, EgressService],
) -> Iterator[tuple[CredentialsManager, dict[str, object] | None, UserServiceEditor]]:
    if name in config_services:
        raise UserServiceConflictError(name)
    with egress_store_write_lock:
        store, document = _read_service_document(manager, target)
        yield store, document, UserServiceEditor(_service_entries(document, strict=True), target, name)


def _read_service_document(
    manager: CredentialsManager,
    target: ResolvedWorkerTarget | None,
) -> tuple[CredentialsManager, dict[str, object] | None]:
    try:
        store = credential_layers(
            _USER_SERVICES_CREDENTIAL_SERVICE,
            credentials_manager=manager,
            worker_target=target,
        ).writable_store()
        return store, store.load_credentials(_USER_SERVICES_CREDENTIAL_SERVICE, fail_on_unreadable=True)
    except (OSError, CredentialsUnreadableError) as exc:
        raise UserServicesUnavailableError from exc


def edit_user_service[Snapshot](
    config: EgressBrokerConfig,
    manager: CredentialsManager,
    target: ResolvedWorkerTarget,
    name: str,
    *,
    prepare: Callable[[object, EgressService, EgressBrokerConfig], tuple[EgressService, Snapshot]],
    write: bool,
) -> Snapshot:
    """Prepare or replace an existing service from one fresh document read, without touching its key."""
    if name in config.services:
        raise UserServiceConflictError(name)
    with egress_store_write_lock:
        stored = _stored_services(manager, target)
        if name not in stored:
            msg = "Unknown service or not an editable API-key service."
            raise ValueError(msg)
        authored = stored[name]
        old = _validated(name, authored)
        candidate, snapshot = prepare(authored, old, _merge_services(config, _validate_services(stored, target)))
        _check_user_service(candidate)
        _check_service_credentials(candidate, target, ())
        document = _updated_service_document(stored, name, candidate)
        if write:
            try:
                save_egress_document(manager, target, _USER_SERVICES_CREDENTIAL_SERVICE, document)
            finally:
                # Dropped even when the write fails: it may have replaced the document before failing.
                _cache.invalidate()
        return snapshot


def _updated_service_document(stored: Mapping[str, object], name: str, service: EgressService) -> dict[str, object]:
    document = {"services": {**stored, name: service.authored_model_dump()}}
    if _json_size(document) > _MAX_DOCUMENT_BYTES:
        msg = f"a scope's own services can take at most {_MAX_DOCUMENT_BYTES // 1024} KiB together"
        raise ValueError(msg)
    return document


def delete_user_service(
    manager: CredentialsManager,
    target: ResolvedWorkerTarget | None,
    name: str,
    *,
    config_services: Mapping[str, EgressService],
) -> bool:
    """Delete one of the scope's services and its stored key; return whether the service existed.

    Any stored entry can be deleted, an inactive one (see `inactive_user_services`) included. The last service takes
    the document with it. The key stays when `config_services` has the name: that config service shadows the entry
    and uses the key in this scope.
    """
    with egress_store_write_lock:
        stored = _stored_services(manager, target)
        if name not in stored:
            return False
        del stored[name]
        try:
            if stored:
                save_egress_document(manager, target, _USER_SERVICES_CREDENTIAL_SERVICE, {"services": stored})
            else:
                delete_egress_document(manager, target, _USER_SERVICES_CREDENTIAL_SERVICE)
            if name not in config_services:
                # Only an entry written outside `save_user_service` can have a name the store rejects, and such a
                # name never had a key.
                with contextlib.suppress(ValueError):
                    delete_secret(manager, target, name)
        finally:
            _cache.invalidate()
    return True


def add_user_service(
    manager: CredentialsManager,
    target: ResolvedWorkerTarget | None,
    name: str,
    service: EgressService,
    *,
    config_services: Mapping[str, EgressService],
    then: Callable[[], bool],
) -> bool:
    """Add `service` as the scope's new key-only service `name`, then run `then` before any other user-service write.

    `then` stores its key and says whether to keep it; when it returns False or raises, the service and any key are
    taken back, which removes only this entry, since no other write could land meanwhile. Raises as
    `save_user_service(only_new=True)` does before adding anything.
    """
    with _checked_service_edit(manager, target, name, config_services) as (store, document, editor):
        editor.stage(service, (), only_new=True)
        before = document
        if before is not None:
            # The strict read may have returned a declaration, not a file to restore.
            path = store.get_credentials_path(_USER_SERVICES_CREDENTIAL_SERVICE)
            try:
                if not stat.S_ISREG(path.stat(follow_symlinks=False).st_mode):
                    before = None
            except FileNotFoundError:
                before = None
            except OSError as exc:
                raise UserServicesUnavailableError from exc
        editor._publish(manager, store)
        kept = False
        try:
            kept = then()
        finally:
            if not kept:
                try:
                    # Use the checked snapshot even when verification could not read the new document.
                    # Delete rather than persist a fallback when the original document was only declared.
                    if before is not None:
                        store.save_credentials(_USER_SERVICES_CREDENTIAL_SERVICE, before, replace_unreadable=True)
                    else:
                        store.delete_credentials(_USER_SERVICES_CREDENTIAL_SERVICE)
                    delete_secret(manager, target, name)
                finally:
                    _cache.invalidate()
    return kept


@contextlib.contextmanager
def consistent_read() -> Iterator[None]:
    """Hold off this process's user-service and API-key writes while the caller reads or updates a scope.

    Config commits are separate. This blocks, so callers on an event loop run it in a thread.
    """
    with egress_store_write_lock:
        yield


def effective_config(
    config: EgressBrokerConfig,
    manager: CredentialsManager,
    target: ResolvedWorkerTarget | None,
    *,
    strict: bool = False,
) -> EgressBrokerConfig:
    """Return the config one scope's requests match against: `config` plus the scope's own services after it.

    Returns `config` itself for a scope without services of its own. The result is cached per scope until the next
    save or delete in this process, or until another config object is passed. A strict read verifies the current
    store instead of using or filling the cache and distinguishes a read failure from an absent service.
    """
    if strict:
        _, document = _read_service_document(manager, target)
        return _merge_services(config, _validate_services(_service_entries(document, strict=True), target))
    key = _scope_key(manager, target)
    generation, cached = _cache.lookup(key, config)
    if cached is not None:
        return cached
    merged = _merge_services(config, load_user_services(manager, target))
    _cache.store(key, generation, config, merged)
    return merged


def _merge_services(config: EgressBrokerConfig, services: Mapping[str, EgressService]) -> EgressBrokerConfig:
    own = {name: service for name, service in services.items() if service.enabled and name not in config.services}
    return config.model_copy(update={"services": {**config.services, **own}}) if own else config


def services_for_agent(services: Mapping[str, EgressService], agent_name: str | None) -> dict[str, EgressService]:
    """Return, in order, the services whose credential `agent_name` may get: those whose `agents` does not leave it out.

    The broker routes the agent to one of the others only when none of these matches its request, and then refuses it;
    listings and placeholders leave them out.
    """
    return {name: service for name, service in services.items() if service.serves_agent(agent_name)}


def service_source(config: EgressBrokerConfig, name: str) -> ServiceSource:
    """Say whether a service of an effective config is the operator's (`config`) or the scope's own (`user`).

    `config` is the operator's config, without the scope's services; a user service never takes a config name.
    """
    return "config" if name in config.services else "user"


def _user_service_hosts_not_allowed(config: EgressBrokerConfig, service: EgressService) -> list[str]:
    """Return the hosts of `service`'s rules that could reach past the operator's `config`, for a save to refuse.

    Under `unmatched_hosts: deny` the broker applies a user rule only on hosts and ports a config rule names. This
    lists, in rule order without repeats, each rule host that config does not cover for every host and port the rule
    can match. Under `passthrough` every host is allowed, so the list is empty. A `restrict_only` service grants no
    access, and a host deny keeps closed stays closed whatever it lists, so its rules never count.
    """
    if config.unmatched_hosts != "deny" or service.restrict_only:
        return []
    hosts = [rule.host for rule in service.rules if not config_covers_rule(config, rule)]
    return list(dict.fromkeys(hosts))


def user_service_hosts_error(config: EgressBrokerConfig, service: EgressService) -> str | None:
    """Return why a save refuses `service`'s hosts (`_user_service_hosts_not_allowed`), or None when it does not."""
    hosts = _user_service_hosts_not_allowed(config, service)
    if not hosts:
        return None
    return (
        "Your administrator only allows requests to hosts that one of its own services covers, "
        f"so these hosts cannot be used: {', '.join(hosts)}"
    )


def _oauth_provider_hosts() -> dict[str, tuple[str, ...]]:
    """Return, per OAuth provider a built-in preset is bound to, the rule hosts of those presets in preset order."""
    hosts: dict[str, list[str]] = {}
    for preset_name in EGRESS_PRESETS:
        preset = EgressService.model_validate({"preset": preset_name})
        if preset.oauth_provider is not None:
            hosts.setdefault(preset.oauth_provider, []).extend(rule.host for rule in preset.rules)
    return {provider: tuple(dict.fromkeys(provider_hosts)) for provider, provider_hosts in hosts.items()}


# An OAuth token only works at its provider, so a user service may send one only to these hosts.
_OAUTH_PROVIDER_HOSTS = _oauth_provider_hosts()


def _check_service_credentials(
    service: EgressService,
    target: ResolvedWorkerTarget | None,
    oauth_providers: Collection[str],
) -> None:
    """Require current credential policy for every activation, but never prevent switching a service off."""
    if not service.enabled:
        return
    for variable, value in service.placeholder_env.items():
        if error := _placeholder_error(variable, value):
            raise ValueError(error)
    if error := _oauth_provider_error(service, target, oauth_providers):
        raise ValueError(error)


def _oauth_provider_error(
    service: EgressService,
    target: ResolvedWorkerTarget | None,
    oauth_providers: Collection[str],
) -> str | None:
    """Return why a user service of this scope may not save its OAuth provider; None when it may or names none."""
    if service.oauth_provider is None:
        return None
    if not is_personal_target(target):
        return (
            "oauth_provider is only available for services of user and user_agent agents; "
            "on a shared or unscoped agent set oauth_provider to null and use an API key"
        )
    if service.oauth_provider not in oauth_providers:
        known = ", ".join(sorted(oauth_providers)) or "none"
        return f"unknown oauth_provider '{service.oauth_provider}' (known providers: {known})"
    return _oauth_hosts_error(service)


def _oauth_hosts_error(service: EgressService) -> str | None:
    """Return why a user service may not send its OAuth provider's token to its rules' hosts; None when it may.

    The hosts compare exactly, so a wildcard rule passes only where a preset of the provider has the same wildcard.
    A provider no preset is bound to has no such hosts.
    """
    provider = service.oauth_provider
    if provider is None:
        return None
    allowed = _OAUTH_PROVIDER_HOSTS.get(provider)
    if allowed is None:
        return (
            f"oauth_provider '{provider}' has no built-in preset, so a service of your own cannot use it; "
            "use an API key"
        )
    outside = [rule.host for rule in service.rules if rule.host not in allowed]
    if not outside:
        return None
    return (
        f"oauth_provider '{provider}' can only be used on {', '.join(allowed)}, "
        f"so these hosts cannot be used with it: {', '.join(dict.fromkeys(outside))}"
    )


def _word_list(words: tuple[str, ...]) -> str:
    """Join words as `A, B, or C`."""
    return f"{', '.join(words[:-1])}, or {words[-1]}"


def _placeholder_error(variable: str, value: str) -> str | None:
    """Return why a user service may not set this placeholder, never quoting the value; None when it may.

    The texts are the ones the Connections editor shows beside the field.
    """
    words = set(variable.split("_"))
    if not PLACEHOLDER_NAME.fullmatch(variable) or words.isdisjoint(PLACEHOLDER_NAME_WORDS):
        return (
            f"{variable} is not allowed as a placeholder: name a credential, such as MY_API_KEY, "
            f"with {_word_list(PLACEHOLDER_NAME_WORDS)} as one of its words."
        )
    if variable.startswith(PLACEHOLDER_REFUSED_PREFIX) or not words.isdisjoint(PLACEHOLDER_REFUSED_WORDS):
        return (
            f"{variable} is not allowed: tools read names with {_word_list(PLACEHOLDER_REFUSED_WORDS)}, "
            f"or starting with {PLACEHOLDER_REFUSED_PREFIX}, as programs or paths."
        )
    if not PLACEHOLDER_VALUE.fullmatch(value):
        return f"The value of {variable} must be 1 to {PLACEHOLDER_VALUE_MAX_LENGTH} letters, digits, or . _ : -"
    return None


def _json_size(value: object) -> int:
    return len(json.dumps(value, separators=(",", ":")).encode())


def _stored_services(manager: CredentialsManager, target: ResolvedWorkerTarget | None) -> dict[str, object]:
    """Return the scope's stored entries as authored, unvalidated; a malformed document reads as none."""
    return _service_entries(load_egress_document(manager, target, _USER_SERVICES_CREDENTIAL_SERVICE))


def _service_entries(document: Mapping[str, object] | None, *, strict: bool = False) -> dict[str, object]:
    if document is None:
        return {}
    services = document.get("services")
    if not isinstance(services, dict):
        if strict:
            raise UserServicesUnavailableError
        logger.warning("egress_broker_user_services_malformed")
        return {}
    return dict(services)


def _validated(name: str, authored: object) -> EgressService:
    validate_egress_service_name(name)
    service = EgressService.model_validate(authored)
    _check_user_service(service)
    return service


def _check_user_service(service: EgressService) -> None:
    """Apply the caps that user services have on top of the config model's validators."""
    operator_fields = {
        "oauth_on_shared_workers": service.oauth_on_shared_workers,
        "admin_key": service.admin_key,
        "agents": service.agents is not None,
        "github_app": service.github_app is not None,
    }
    for operator_field, is_set in operator_fields.items():
        if is_set:
            msg = f"{operator_field} can only be set by an administrator in config.yaml"
            raise ValueError(msg)
    if len(service.rules) > MAX_RULES_PER_SERVICE:
        msg = f"a service can have at most {MAX_RULES_PER_SERVICE} rules"
        raise ValueError(msg)
    if _json_size(service.authored_model_dump()) > MAX_SERVICE_BYTES:
        msg = f"a service can take at most {MAX_SERVICE_BYTES // 1024} KiB"
        raise ValueError(msg)


def _scope_key(manager: CredentialsManager, target: ResolvedWorkerTarget | None) -> _ScopeKey:
    """Return a key at least as fine as the store `load_egress_document` reads, so two stores never share an entry.

    The store follows the manager's paths and the target's worker scope, routing agent, and requester.
    """
    stores = (manager.base_path, manager.shared_base_path)
    if target is None:
        return (*stores, "global")
    identity = target.execution_identity
    requester_id = identity.requester_id if identity is not None else None
    return (*stores, "target", target.worker_scope, target.routing_agent_name, requester_id)


def _same_config(cached: EgressBrokerConfig, config: EgressBrokerConfig) -> bool:
    """Return whether two configs list alike: equal, with their services in the same order.

    Pydantic equality ignores dict order, but the egress listings show services in config order. Rules sit in lists,
    which compare in order already.
    """
    return cached == config and list(cached.services) == list(config.services)


@dataclass(frozen=True)
class _Merged:
    config: EgressBrokerConfig
    effective: EgressBrokerConfig


class _EffectiveConfigCache:
    """Merged configs per scope, shared by the broker thread, the API, and the OAuth lookup pool.

    Every write bumps the generation and drops all entries. A merge is stored only while the generation it was read
    under is still current, so a read that a write overtook is never kept. An entry also serves an equal config with
    its services in the same order (`_same_config`): the broker reads the API's config object and tool calls the
    orchestrator's, which are separate but equal copies until a reload publishes the orchestrator's object to the API.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._generation = 0
        # Entries are evicted only on writes (and replaced when a scope's config changes); scopes are few.
        self._entries: dict[_ScopeKey, _Merged] = {}

    def lookup(self, key: _ScopeKey, config: EgressBrokerConfig) -> tuple[int, EgressBrokerConfig | None]:
        """Return the current generation and the cached merge of `config` for `key`, if there is one."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or not (entry.config is config or _same_config(entry.config, config)):
                return self._generation, None
            return self._generation, entry.effective

    def store(self, key: _ScopeKey, generation: int, config: EgressBrokerConfig, effective: EgressBrokerConfig) -> None:
        with self._lock:
            if generation == self._generation:
                self._entries[key] = _Merged(config=config, effective=effective)

    def invalidate(self) -> None:
        with self._lock:
            self._generation += 1
            self._entries.clear()


_cache = _EffectiveConfigCache()
