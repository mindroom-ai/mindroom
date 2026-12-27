"""Which configured models one entity may run, and where a disallowed choice is refused."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.config.models import fallback_references, split_model_reference

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from mindroom.config.main import Config

__all__ = [
    "ModelPolicyError",
    "check_model_allowed",
    "member_allowed_models",
    "transitive_fallback_refusal",
]


class ModelPolicyError(RuntimeError):
    """A model an entity's ``allowed_models`` fence refuses, not a transient provider failure."""

    def __init__(self, *, entity: str, model: str, allowed: Collection[str], site: str) -> None:
        self.entity = entity
        self.model = model
        self.allowed_models = tuple(sorted(allowed))
        self.site = site
        # This message can become a tool result or a persisted turn failure.
        super().__init__(f"Model `{model}` is not allowed.")


def _entity_allowed_models(config: Config, entity: str) -> frozenset[str] | None:
    """Return the configured model aliases ``entity`` may run, or None when it is unrestricted.

    A configured team inherits the intersection of its members' fences, because a team's access reaches its members.
    An agent without ``allowed_models`` is unrestricted, as is the router, which never answers.
    """
    if entity in config.teams:
        return member_allowed_models(config, config.teams[entity].agents)
    agent = config.agents.get(entity)
    return None if agent is None or agent.allowed_models is None else frozenset(agent.allowed_models)


def member_allowed_models(config: Config, members: Sequence[str]) -> frozenset[str] | None:
    """Return the intersection of the participating agents' fences; None imposes no restriction."""
    fences = [
        frozenset(agent.allowed_models)
        for name in members
        if (agent := config.agents.get(name)) is not None and agent.allowed_models is not None
    ]
    return fences[0].intersection(*fences[1:]) if fences else None


def check_model_allowed(
    config: Config,
    entity: str,
    reference: str,
    *,
    site: str,
) -> ModelPolicyError | None:
    """Describe a denial for ``entity`` running ``reference`` at ``site``, without raising it.

    A reasoning level is allowed when its base alias is, matching ``allowed_subagent_models``.
    """
    allowed = _entity_allowed_models(config, entity)
    if allowed is None or split_model_reference(reference)[0] in allowed:
        return None
    return ModelPolicyError(entity=entity, model=reference, allowed=allowed, site=site)


def transitive_fallback_refusal(
    config: Config,
    entity: str,
    reference: str,
    *,
    allowed: Collection[str] | None = None,
) -> str | None:
    """Return why ``reference``'s configured fallback chain leaves ``entity``'s fence, or None.

    ``_fallback_order`` already returns the whole chain, so this reports a route that cannot serve the entity at all
    rather than re-walking it at runtime, where each candidate is checked on its own attempt.
    """
    if allowed is None:
        allowed = _entity_allowed_models(config, entity)
    if allowed is None:
        return None
    name, _ = split_model_reference(reference)
    if name not in config.models:
        return None
    for target in fallback_references(config.models, reference):
        base = split_model_reference(target)[0]
        if base not in allowed:
            return (
                f"{entity} may not run {reference}, whose fallback {target} is not in its allowed_models "
                f"({', '.join(sorted(allowed))})"
            )
    return None
