"""Evaluate the tag allowlist before using a configured AI destination."""

from __future__ import annotations

from collections import OrderedDict
from threading import Lock
from typing import TYPE_CHECKING

from mindroom.config.ai_policy import canonical_tool_name
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mindroom.config.ai_policy import AIPolicyConfig, AIPurpose
    from mindroom.config.models import ModelConfig

__all__ = [
    "AIPolicyError",
    "allowed_tags",
    "check_tags_allowed",
    "check_tool_allowed",
    "is_model_allowed",
    "log_ai_policy_blocked",
    "model_tags",
    "require_model_allowed",
    "require_tags_allowed",
    "require_tool_allowed",
]

logger = get_logger(__name__)
_reported_blocks: OrderedDict[tuple[str, AIPurpose, str, tuple[int, int]], None] = OrderedDict()
_report_lock = Lock()


class AIPolicyError(RuntimeError):
    """A denied destination, not a transient provider failure."""

    def __init__(
        self,
        purpose: AIPurpose,
        destination: str,
        tags: Collection[str],
        accepted: frozenset[str],
        hint: str | None,
        policy_fingerprint: tuple[int, int],
    ) -> None:
        self.purpose = purpose
        self.destination = destination
        self.destination_tags = tuple(sorted(tags))
        self.allowed_tags = tuple(sorted(accepted))
        self.hint = hint
        self.policy_fingerprint = policy_fingerprint
        accepted_text = ", ".join(self.allowed_tags) or "none"
        message = f"{destination} is blocked for {purpose} (accepted tags: {accepted_text})."
        super().__init__(f"{message} {hint}" if hint else message)


def allowed_tags(
    policy: AIPolicyConfig | None,
    purpose: AIPurpose,
    *,
    scope_allowed: Collection[str] | None = None,
) -> frozenset[str] | None:
    """Return the effective allowlist, or None when unrestricted."""
    entry = "any" if policy is None else policy.purposes.get(purpose, policy.default)
    base = None if entry == "any" else frozenset(entry)
    if scope_allowed is None:
        return base
    return frozenset(scope_allowed) if base is None else base.intersection(scope_allowed)


def check_tags_allowed(
    policy: AIPolicyConfig | None,
    *,
    purpose: AIPurpose,
    destination: str,
    tags: Collection[str],
    scope_allowed: Collection[str] | None = None,
) -> AIPolicyError | None:
    """Describe a denial without logging or raising it."""
    accepted = allowed_tags(policy, purpose, scope_allowed=scope_allowed)
    if accepted is None or not accepted.isdisjoint(tags):
        return None
    hint = None
    override = None if policy is None else policy.purposes.get(purpose)
    if (
        policy is not None
        and policy.default != "any"
        and isinstance(override, list)
        and (omitted := sorted(set(policy.default).intersection(tags).difference(override)))
    ):
        hint = f"purposes.{purpose} replaces default; include '{omitted[0]}' to allow both"
    fingerprint = (id(policy), 0 if policy is None else hash(policy.model_dump_json()))
    return AIPolicyError(purpose, destination, tags, accepted, hint, fingerprint)


def require_tags_allowed(
    policy: AIPolicyConfig | None,
    *,
    purpose: AIPurpose,
    destination: str,
    tags: Collection[str],
    scope_allowed: Collection[str] | None = None,
    site: str | None = None,
    consequence: str = "refused",
) -> None:
    """Log and raise a denial before using a destination."""
    if error := check_tags_allowed(
        policy,
        purpose=purpose,
        destination=destination,
        tags=tags,
        scope_allowed=scope_allowed,
    ):
        log_ai_policy_blocked(
            site=site or destination,
            purpose=purpose,
            destination=destination,
            error=error,
            consequence=consequence,
        )
        raise error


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


def require_model_allowed(
    policy: AIPolicyConfig | None,
    models: Mapping[str, ModelConfig],
    model_name: str,
    *,
    purpose: AIPurpose,
) -> None:
    """Refuse to use a model that does not match the purpose's allowlist."""
    require_tags_allowed(
        policy,
        purpose=purpose,
        destination=f"models.{model_name}",
        tags=model_tags(models, model_name),
        site="model_provider",
    )


def check_tool_allowed(policy: AIPolicyConfig | None, tool_name: str, *, is_ai_service: bool) -> AIPolicyError | None:
    """Describe a denial for an AI-service toolkit; other tools are outside this policy."""
    if not is_ai_service or policy is None:
        return None
    name = canonical_tool_name(tool_name)
    return check_tags_allowed(
        policy,
        purpose="ai_tool",
        destination=f"tools.{name}",
        tags=policy.tool_tags.get(name, []),
    )


def require_tool_allowed(policy: AIPolicyConfig | None, tool_name: str, *, is_ai_service: bool) -> None:
    """Refuse to use a disallowed AI-service toolkit."""
    if error := check_tool_allowed(policy, tool_name, is_ai_service=is_ai_service):
        log_ai_policy_blocked(
            site="ai_tool",
            purpose=error.purpose,
            destination=error.destination,
            error=error,
            consequence="refused",
        )
        raise error


def log_ai_policy_blocked(
    *,
    site: str,
    purpose: AIPurpose,
    destination: str,
    error: AIPolicyError,
    consequence: str,
) -> None:
    """Report the block once per site, purpose, destination and policy revision."""
    key = (site, purpose, destination, error.policy_fingerprint)
    with _report_lock:
        if key in _reported_blocks:
            return
        _reported_blocks[key] = None
        if len(_reported_blocks) > 1024:
            _reported_blocks.popitem(last=False)
    logger.warning(
        "ai_policy_blocked",
        site=site,
        purpose=purpose,
        destination=destination,
        destination_tags=error.destination_tags,
        allowed_tags=error.allowed_tags,
        consequence=consequence,
    )
