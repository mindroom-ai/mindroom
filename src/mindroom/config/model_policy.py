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
    "entities_selectable_models",
    "entity_allowed_models",
    "require_model_allowed",
    "selectable_models",
    "transitive_fallback_refusal",
]


class ModelPolicyError(RuntimeError):
    """A model an entity's ``allowed_models`` fence refuses, not a transient provider failure."""

    def __init__(self, *, entity: str, model: str, allowed: Collection[str], site: str) -> None:
        self.entity = entity
        self.model = model
        self.allowed_models = tuple(sorted(allowed))
        self.site = site
        accepted = ", ".join(self.allowed_models) or "none"
        super().__init__(f"{entity} is not allowed to run {model} ({site}); allowed models: {accepted}.")


def entity_allowed_models(config: Config, entity: str) -> frozenset[str] | None:
    """Return the configured model aliases ``entity`` may run, or None when it is unrestricted.

    A configured team inherits the intersection of its members' fences, because a team's access reaches its members.
    An agent without ``allowed_models`` is unrestricted, as is the router, which never answers.
    """
    if entity in config.teams:
        members = [config.agents[name] for name in config.teams[entity].agents if name in config.agents]
        fences = [agent.allowed_models for agent in members if agent.allowed_models is not None]
        if not fences:
            return None
        return frozenset.intersection(*(frozenset(fence) for fence in fences))
    agent = config.agents.get(entity)
    return None if agent is None or agent.allowed_models is None else frozenset(agent.allowed_models)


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
    allowed = entity_allowed_models(config, entity)
    if allowed is None or split_model_reference(reference)[0] in allowed:
        return None
    return ModelPolicyError(entity=entity, model=reference, allowed=allowed, site=site)


def require_model_allowed(config: Config, entity: str, reference: str, *, site: str) -> None:
    """Refuse a model ``entity``'s fence does not allow."""
    if denial := check_model_allowed(config, entity, reference, site=site):
        raise denial


def selectable_models(config: Config, entities: Sequence[str]) -> frozenset[str]:
    """Return the models every entity in ``entities`` may run, so one choice is valid for all of them.

    A surface that changes several entities at once offers only this intersection, never a model one of them refuses.
    """
    fences = [entity_allowed_models(config, entity) for entity in entities]
    concrete = [fence for fence in fences if fence is not None]
    if not concrete:
        return frozenset(config.models)
    return frozenset.intersection(*concrete) & frozenset(config.models)


def entities_selectable_models(config: Config, entities: Sequence[str]) -> dict[str, frozenset[str]]:
    """Return each entity's own selectable aliases, for a surface that reports availability per entity."""
    return {entity: frozenset(entity_allowed_models(config, entity) or config.models) for entity in entities}


def transitive_fallback_refusal(config: Config, entity: str, reference: str) -> str | None:
    """Return why ``reference``'s configured fallback chain leaves ``entity``'s fence, or None.

    ``_fallback_order`` already returns the whole chain, so this reports a route that cannot serve the entity at all
    rather than re-walking it at runtime, where each candidate is checked on its own attempt.
    """
    allowed = entity_allowed_models(config, entity)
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
