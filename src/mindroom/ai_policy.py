"""Evaluate the tag allowlist before using a configured AI destination."""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
from threading import Lock
from typing import TYPE_CHECKING, Protocol, Self, cast

from mindroom.config.ai_policy import AI_PURPOSES, AIPolicyConfig
from mindroom.config.model_policy import ModelPolicyError, member_allowed_models
from mindroom.config.models import split_model_reference
from mindroom.config.tool_aliases import canonical_tool_name
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping, Sequence
    from contextlib import AbstractContextManager

    from mindroom.config.ai_policy import AIPurpose
    from mindroom.config.main import Config
    from mindroom.config.models import ModelConfig

__all__ = [
    "AIPolicyError",
    "AIPolicyScope",
    "ModelPolicyError",
    "agent_ai_policy_scope",
    "allowed_tags",
    "check_active_model_allowed",
    "check_tags_allowed",
    "check_tool_allowed",
    "current_ai_policy_scope",
    "current_fallback_route_authorizer",
    "entity_ai_policy_scope",
    "fallback_route_authorizer",
    "intersect_allowlists",
    "is_mem0_extraction_allowed",
    "is_model_allowed",
    "model_selection_refusal",
    "model_tags",
    "narrowed_ai_policy",
    "rebind_ai_policy_scope",
    "refresh_active_ai_policy_scope",
    "require_embedder_allowed",
    "require_mem0_llm_allowed",
    "require_tags_allowed",
    "require_tool_allowed",
    "restricted_ai_policy_scope",
    "retained_destination",
    "selectable_models",
    "subagent_ai_policy_scope",
    "subagent_widens_ai_policy_scope",
    "team_ai_policy_scope",
    "with_agent_ai_policy_scope",
    "with_ai_policy_scope",
]

logger = get_logger(__name__)
_reported_blocks: set[tuple[int | None, str, AIPurpose, str, str | None, tuple[str, ...]]] = set()
_report_lock = Lock()


@dataclass(frozen=True, slots=True)
class _ModelFence:
    label: str
    members: tuple[str, ...]
    allowed: frozenset[str] | None


@dataclass(frozen=True, slots=True)
class AIPolicyScope:
    """An in-process ceiling on AI destinations for the current execution."""

    allowed: frozenset[str] | None
    label: str
    # Names are kept only in process, so retained work can check the new config.
    principals: tuple[str, ...] = ()
    model_fence: _ModelFence | None = field(default=None, repr=False, compare=False)


type _Scope = AbstractContextManager[None]
type _FallbackRouteAuthorizer = Callable[[str, Config], Awaitable[bool]]

_POLICY_SCOPE: ContextVar[AIPolicyScope | None] = ContextVar("ai_policy_scope", default=None)

_FALLBACK_ROUTE_AUTHORIZER: ContextVar[_FallbackRouteAuthorizer | None] = ContextVar(
    "fallback_route_authorizer",
    default=None,
)


@contextmanager
def fallback_route_authorizer(authorizer: _FallbackRouteAuthorizer | None) -> Iterator[None]:
    """Set the current turn's route check, which receives the alias and the config serving it."""
    token = _FALLBACK_ROUTE_AUTHORIZER.set(authorizer)
    try:
        yield
    finally:
        _FALLBACK_ROUTE_AUTHORIZER.reset(token)


def current_fallback_route_authorizer() -> _FallbackRouteAuthorizer | None:
    """Return the additional route check bound by the current turn, if any."""
    return _FALLBACK_ROUTE_AUTHORIZER.get()


def intersect_allowlists(*allowlists: Collection[str] | None) -> frozenset[str] | None:
    """Intersect concrete allowlists; None and 'any' impose no restriction."""
    concrete = [frozenset(tags) for tags in allowlists if tags not in (None, "any")]
    return concrete[0].intersection(*concrete[1:]) if concrete else None


def current_ai_policy_scope() -> AIPolicyScope | None:
    """Return the active execution scope."""
    return _POLICY_SCOPE.get()


def restricted_ai_policy_scope() -> AIPolicyScope | None:
    """Return only a scope that imposes a concrete restriction."""
    return scope if (scope := current_ai_policy_scope()) is not None and scope.allowed is not None else None


@contextmanager
def rebind_ai_policy_scope(scope: AIPolicyScope | None) -> Iterator[None]:
    """Apply captured tag ceilings and restore the captured entity's model fence, if any."""
    if scope is None:
        yield
        return
    if (outer := current_ai_policy_scope()) is not None:
        allowed = intersect_allowlists(outer.allowed, scope.allowed)
        label = " ∩ ".join(dict.fromkeys((outer.label, scope.label))) if allowed != outer.allowed else outer.label
        scope = AIPolicyScope(
            allowed,
            label,
            tuple(dict.fromkeys((*outer.principals, *scope.principals))),
            scope.model_fence or outer.model_fence,
        )
    token = _POLICY_SCOPE.set(scope)
    try:
        yield
    finally:
        _POLICY_SCOPE.reset(token)


def _narrow_ai_policy_scope(tags: Collection[str] | None, *, label: str) -> _Scope:
    """Bind an extra tag ceiling without replacing the active entity."""
    return rebind_ai_policy_scope(AIPolicyScope(intersect_allowlists(tags), label))


def _principal_allowlist(config: Config, names: Sequence[str]) -> frozenset[str] | None:
    return intersect_allowlists(*(config.agents[name].allow_ai_tags for name in names if name in config.agents))


def refresh_active_ai_policy_scope(config: Config) -> _Scope:
    """Refresh the entity's fence and narrow the active tag ceilings using the live config."""
    if (scope := current_ai_policy_scope()) is None:
        return rebind_ai_policy_scope(None)
    tags = _principal_allowlist(config, scope.principals)
    if (fence := scope.model_fence) is None:
        return _narrow_ai_policy_scope(tags, label=scope.label)
    return rebind_ai_policy_scope(
        replace(scope, allowed=tags, model_fence=replace(fence, allowed=member_allowed_models(config, fence.members))),
    )


def check_active_model_allowed(reference: str, *, site: str) -> ModelPolicyError | None:
    """Check the active entity's model fence, separately from the stacked AI tag ceilings."""
    scope = current_ai_policy_scope()
    fence = scope.model_fence if scope is not None else None
    if fence is None or fence.allowed is None or split_model_reference(reference)[0] in fence.allowed:
        return None
    return ModelPolicyError(entity=fence.label, model=reference, allowed=fence.allowed, site=site)


def _entity_policy_scope(config: Config, members: tuple[str, ...], label: str) -> _Scope:
    return rebind_ai_policy_scope(
        AIPolicyScope(
            _principal_allowlist(config, members),
            label,
            members,
            _ModelFence(label, members, member_allowed_models(config, members)),
        ),
    )


def agent_ai_policy_scope(config: Config, agent_name: str) -> _Scope:
    """Bind the agent's tag ceiling and replace any enclosing entity's alias fence."""
    if agent_name not in config.agents:
        return rebind_ai_policy_scope(None)
    return _entity_policy_scope(config, (agent_name,), f"agents.{agent_name}")


@contextmanager
def _own_agent_ai_policy_scope(config: Config, agent_name: str) -> Iterator[None]:
    token = _POLICY_SCOPE.set(None)
    try:
        with agent_ai_policy_scope(config, agent_name):
            yield
    finally:
        _POLICY_SCOPE.reset(token)


def subagent_ai_policy_scope(config: Config, caller_name: str, agent_name: str) -> _Scope:
    """Bind a subagent's own zone in place of its caller's; a copy of the caller stays within the caller's scope.

    Messaging the target directly would start a turn under only its zone, as no taint follows data across turns, so
    the caller's zone is no boundary for what it hands over and keeping it would only stop delegation to a wider zone.
    """
    # An unknown target keeps the active scope; authorization refuses its turn before it runs.
    if agent_name == caller_name or agent_name not in config.agents:
        return agent_ai_policy_scope(config, agent_name)
    return _own_agent_ai_policy_scope(config, agent_name)


def subagent_widens_ai_policy_scope(config: Config, caller_name: str, agent_name: str) -> bool:
    """Return whether the child can use a tag for a purpose its caller's live scope does not allow for that purpose."""
    if agent_name == caller_name or agent_name not in config.agents:
        return False
    with refresh_active_ai_policy_scope(config), agent_ai_policy_scope(config, caller_name):
        caller_caps = tuple(allowed_tags(config.ai_policy, purpose) for purpose in AI_PURPOSES)
    with _own_agent_ai_policy_scope(config, agent_name):
        child_caps = tuple(allowed_tags(config.ai_policy, purpose) for purpose in AI_PURPOSES)
    return any(
        caller_cap is not None and (child_cap is None or not child_cap <= caller_cap)
        for caller_cap, child_cap in zip(caller_caps, child_caps, strict=True)
    )


def team_ai_policy_scope(config: Config, member_names: Sequence[str], *, team_name: str | None = None) -> _Scope:
    """Bind the intersection of the participating members' live allowlists."""
    label = f"teams.{team_name}" if team_name else ", ".join(member_names)
    return _entity_policy_scope(config, tuple(member_names), label)


def entity_ai_policy_scope(config: Config, entity: str | Sequence[str], member_names: Sequence[str] = ()) -> _Scope:
    """Bind an agent, configured team, or ad-hoc team execution."""
    if not isinstance(entity, str):
        return team_ai_policy_scope(config, entity)
    if member_names or entity in config.teams:
        members = member_names or config.teams[entity].agents
        return team_ai_policy_scope(config, members, team_name=config.configured_team_name(entity))
    return agent_ai_policy_scope(config, entity)


def narrowed_ai_policy(policy: AIPolicyConfig | None) -> AIPolicyConfig | None:
    """Materialize the active restriction in a policy for a worker snapshot."""
    if (scope := restricted_ai_policy_scope()) is None:
        return policy
    if policy is None:
        return AIPolicyConfig(default=sorted(scope.allowed or ()))
    return AIPolicyConfig(
        default=sorted(intersect_allowlists(policy.default, scope.allowed) or ()),
        purposes={purpose: sorted(allowed_tags(policy, purpose) or ()) for purpose in policy.purposes},
        tool_tags=policy.tool_tags,
    )


class _ScopeDecorator(Protocol):
    def __call__[**P, T](self, operation: Callable[P, T], /) -> Callable[P, T]: ...


def with_ai_policy_scope(factory: Callable[..., AbstractContextManager[object]]) -> _ScopeDecorator:
    """Bind policy from named arguments for an ordinary function or coroutine."""

    def decorate[**P, T](operation: Callable[P, T]) -> Callable[P, T]:
        if inspect.isgeneratorfunction(operation) or inspect.isasyncgenfunction(operation):
            msg = "Bind the AI policy inside the generator, not with @with_ai_policy_scope"
            raise TypeError(msg)
        bind = inspect.signature(operation).bind

        def scope(*args: P.args, **kwargs: P.kwargs) -> AbstractContextManager[object]:
            bound = bind(*args, **kwargs)
            bound.apply_defaults()
            return factory(**bound.arguments)

        if inspect.iscoroutinefunction(operation):

            @wraps(operation)
            async def run(*args: P.args, **kwargs: P.kwargs) -> object:
                with scope(*args, **kwargs):
                    return await operation(*args, **kwargs)

            return cast("Callable[P, T]", run)

        @wraps(operation)
        def call(*args: P.args, **kwargs: P.kwargs) -> T:
            with scope(*args, **kwargs):
                return operation(*args, **kwargs)

        return call

    return decorate


with_agent_ai_policy_scope = with_ai_policy_scope(
    lambda *, config, agent_name, **_: agent_ai_policy_scope(config, agent_name),
)


class AIPolicyError(RuntimeError):
    """A denied destination, not a transient provider failure."""

    def __init__(
        self,
        purpose: AIPurpose,
        destination: str,
        tags: Collection[str],
        accepted: frozenset[str],
        hint: str | None,
        *,
        scope: str | None = None,
    ) -> None:
        self.purpose = purpose
        self.destination = destination
        self.destination_tags = tuple(sorted(tags))
        self.allowed_tags = tuple(sorted(accepted))
        self.hint = hint
        self.scope = scope
        accepted_text = ", ".join(self.allowed_tags) or "none"
        location = f" in {scope}" if scope else ""
        message = f"{destination} is blocked for {purpose}{location} (accepted tags: {accepted_text})."
        super().__init__(f"{message} {hint}" if hint else message)


def allowed_tags(
    policy: AIPolicyConfig | None,
    purpose: AIPurpose,
    *,
    include_active_scope: bool = True,
) -> frozenset[str] | None:
    """Return the effective allowlist, or None when unrestricted."""
    entry = policy.purposes.get(purpose, policy.default) if policy else None
    scope = restricted_ai_policy_scope() if include_active_scope else None
    return intersect_allowlists(entry, scope.allowed if scope else None)


def check_tags_allowed(
    policy: AIPolicyConfig | None,
    *,
    purpose: AIPurpose,
    destination: str,
    tags: Collection[str],
    site: str | None = None,
    consequence: str = "refused",
) -> AIPolicyError | None:
    """Describe a denial without raising it; report it only when a runtime site is supplied."""
    accepted = allowed_tags(policy, purpose)
    if accepted is None or not accepted.isdisjoint(tags):
        return None
    scope = restricted_ai_policy_scope()
    hint = None
    if policy is not None and policy.default != "any" and isinstance(override := policy.purposes.get(purpose), list):
        candidates = intersect_allowlists(policy.default, tags, scope.allowed if scope else None) or ()
        if omitted := min(set(candidates).difference(override), default=None):
            hint = f"purposes.{purpose} replaces default; include '{omitted}' to allow both"
    error = AIPolicyError(purpose, destination, tags, accepted, hint, scope=scope.label if scope else None)
    if site is not None:
        _report_block(policy, error, site=site, consequence=consequence)
    return error


def require_tags_allowed(
    policy: AIPolicyConfig | None,
    *,
    purpose: AIPurpose,
    destination: str,
    tags: Collection[str],
    site: str | None = None,
    consequence: str = "refused",
) -> None:
    """Log and raise a denial before using a destination."""
    if error := check_tags_allowed(
        policy,
        purpose=purpose,
        destination=destination,
        tags=tags,
        site=site or destination,
        consequence=consequence,
    ):
        raise error


class _TaggedDestination(Protocol):
    @property
    def tags(self) -> list[str]: ...

    def model_copy(self, *, update: Mapping[str, object]) -> Self: ...


def retained_destination[T: _TaggedDestination](pinned: T, live: _TaggedDestination | None) -> T:
    """Keep routing intact; live tags attest to the retained destination only if its settings still match."""
    if live == pinned:
        return pinned
    tags = (
        [tag for tag in pinned.tags if tag in live.tags]
        if live is not None and live.model_copy(update={"tags": pinned.tags}) == pinned
        else []
    )
    return pinned.model_copy(update={"tags": tags})


def require_embedder_allowed(config: Config) -> None:
    """Refuse to use the configured memory embedder before constructing a client."""
    tags = config.memory.embedder.tags
    require_tags_allowed(config.ai_policy, purpose="embedding", destination="memory.embedder", tags=tags)


def require_mem0_llm_allowed(config: Config) -> None:
    """Refuse to use the configured or implicit Mem0 extraction model."""
    tags = llm.tags if (llm := config.memory.llm) is not None else ()
    require_tags_allowed(config.ai_policy, purpose="memory", destination="memory.llm", tags=tags)


def is_mem0_extraction_allowed(config: Config, live: Config) -> bool:
    """Check whether the incoming policy still allows both retained Mem0 extraction destinations."""
    policy = live.ai_policy
    if (embed := allowed_tags(policy, "embedding")) is not None and embed.isdisjoint(
        retained_destination(config.memory.embedder, live.memory.embedder).tags,
    ):
        return False
    if (extract_tags := allowed_tags(policy, "memory")) is None:
        return True
    llm = config.memory.llm
    return llm is not None and not extract_tags.isdisjoint(retained_destination(llm, live.memory.llm).tags)


def model_tags(models: Mapping[str, ModelConfig], model_name: str) -> tuple[str, ...]:
    """Return a configured model's tags; reasoning levels inherit their base model's tags."""
    model = models.get(model_name.partition("@")[0])
    return () if model is None else tuple(model.tags)


def is_model_allowed(
    policy: AIPolicyConfig | None,
    models: Mapping[str, ModelConfig],
    model_name: str,
    *,
    purpose: AIPurpose,
) -> bool:
    """Return whether this model is allowed for the purpose."""
    accepted = allowed_tags(policy, purpose)
    return accepted is None or not accepted.isdisjoint(model_tags(models, model_name))


def selectable_models(config: Config, entities: Sequence[str]) -> frozenset[str]:
    """Return reply models allowed by the alias fence and AI tag policy of every selected entity."""
    models = frozenset(
        name for name in config.models if is_model_allowed(config.ai_policy, config.models, name, purpose="chat")
    )
    for entity in entities:
        with entity_ai_policy_scope(config, entity):
            models = frozenset(
                name
                for name in models
                if check_active_model_allowed(name, site="model selection") is None
                and is_model_allowed(config.ai_policy, config.models, name, purpose="chat")
            )
    return models


def model_selection_refusal(reference: str) -> str:
    """Explain a denied selection without exposing responder identities or their private fences."""
    return f"`{reference}` is not allowed here."


def check_tool_allowed(
    policy: AIPolicyConfig | None,
    tool_name: str,
    *,
    is_ai_service: bool,
    site: str | None = None,
    consequence: str = "refused",
) -> AIPolicyError | None:
    """Describe a denial for an AI-service toolkit; other tools are outside this policy."""
    if not is_ai_service:
        return None
    name = canonical_tool_name(tool_name)
    return check_tags_allowed(
        policy,
        purpose="ai_tool",
        destination=f"tools.{name}",
        tags=policy.tool_tags.get(name, ()) if policy else (),
        site=site,
        consequence=consequence,
    )


def require_tool_allowed(policy: AIPolicyConfig | None, tool_name: str, *, is_ai_service: bool) -> None:
    """Refuse to use a disallowed AI-service toolkit."""
    if error := check_tool_allowed(policy, tool_name, is_ai_service=is_ai_service, site="ai_tool"):
        raise error


def _report_block(policy: AIPolicyConfig | None, error: AIPolicyError, *, site: str, consequence: str) -> None:
    """Report the block once per site, purpose, destination and policy revision."""
    revision = policy._policy_instance_id if policy else None
    key = (revision, site, error.purpose, error.destination, error.scope, error.allowed_tags)
    with _report_lock:
        if key in _reported_blocks:
            return
        if len(_reported_blocks) >= 1024:
            _reported_blocks.pop()
        _reported_blocks.add(key)
    logger.warning(
        "ai_policy_blocked",
        site=site,
        purpose=error.purpose,
        destination=error.destination,
        destination_tags=error.destination_tags,
        allowed_tags=error.allowed_tags,
        consequence=consequence,
        scope=error.scope,
    )


def _reset_reported_blocks() -> None:
    """Forget prior block reports."""
    with _report_lock:
        _reported_blocks.clear()
