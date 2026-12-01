"""Evaluate the tag allowlist before using a configured AI destination."""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING, Protocol, Self

from mindroom.config.ai_policy import canonical_tool_name
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mindroom.config.ai_policy import AIPolicyConfig, AIPurpose
    from mindroom.config.main import Config
    from mindroom.config.models import ModelConfig

__all__ = [
    "AIPolicyError",
    "allowed_tags",
    "check_tags_allowed",
    "check_tool_allowed",
    "is_mem0_extraction_allowed",
    "is_model_allowed",
    "model_tags",
    "require_embedder_allowed",
    "require_mem0_llm_allowed",
    "require_tags_allowed",
    "require_tool_allowed",
    "reset_reported_blocks",
    "retained_destination",
]

logger = get_logger(__name__)
_reported_blocks: set[tuple[int, str, AIPurpose, str]] = set()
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
    ) -> None:
        self.purpose = purpose
        self.destination = destination
        self.destination_tags = tuple(sorted(tags))
        self.allowed_tags = tuple(sorted(accepted))
        self.hint = hint
        accepted_text = ", ".join(self.allowed_tags) or "none"
        message = f"{destination} is blocked for {purpose} (accepted tags: {accepted_text})."
        super().__init__(f"{message} {hint}" if hint else message)


def allowed_tags(policy: AIPolicyConfig | None, purpose: AIPurpose) -> frozenset[str] | None:
    """Return the effective allowlist, or None when unrestricted."""
    entry = "any" if policy is None else policy.purposes.get(purpose, policy.default)
    return None if entry == "any" else frozenset(entry)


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
    if policy is None:
        return None
    accepted = allowed_tags(policy, purpose)
    if accepted is None or not accepted.isdisjoint(tags):
        return None
    hint = None
    override = policy.purposes.get(purpose)
    if (
        policy.default != "any"
        and isinstance(override, list)
        and (omitted := min(set(policy.default).intersection(tags).difference(override), default=None)) is not None
    ):
        hint = f"purposes.{purpose} replaces default; include '{omitted}' to allow both"
    error = AIPolicyError(purpose, destination, tags, accepted, hint)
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
    require_tags_allowed(
        config.ai_policy,
        purpose="embedding",
        destination="memory.embedder",
        tags=config.memory.embedder.tags,
    )


def require_mem0_llm_allowed(config: Config) -> None:
    """Refuse to use the configured or implicit Mem0 extraction model."""
    require_tags_allowed(
        config.ai_policy,
        purpose="memory",
        destination="memory.llm",
        tags=llm.tags if (llm := config.memory.llm) is not None else (),
    )


def is_mem0_extraction_allowed(config: Config, live: Config) -> bool:
    """Check whether the incoming policy still allows both retained Mem0 extraction destinations."""
    if (policy := live.ai_policy) is None:
        return True
    embedder = retained_destination(config.memory.embedder, live.memory.embedder)
    llm = config.memory.llm
    llm_tags = retained_destination(llm, live.memory.llm).tags if llm is not None else ()
    return (
        check_tags_allowed(policy, purpose="memory", destination="memory.llm", tags=llm_tags) is None
        and check_tags_allowed(
            policy,
            purpose="embedding",
            destination="memory.embedder",
            tags=embedder.tags,
        )
        is None
    )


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


def check_tool_allowed(
    policy: AIPolicyConfig | None,
    tool_name: str,
    *,
    is_ai_service: bool,
    site: str | None = None,
    consequence: str = "refused",
) -> AIPolicyError | None:
    """Describe a denial for an AI-service toolkit; other tools are outside this policy."""
    if not is_ai_service or policy is None:
        return None
    name = canonical_tool_name(tool_name)
    return check_tags_allowed(
        policy,
        purpose="ai_tool",
        destination=f"tools.{name}",
        tags=policy.tool_tags.get(name, []),
        site=site,
        consequence=consequence,
    )


def require_tool_allowed(policy: AIPolicyConfig | None, tool_name: str, *, is_ai_service: bool) -> None:
    """Refuse to use a disallowed AI-service toolkit."""
    if error := check_tool_allowed(policy, tool_name, is_ai_service=is_ai_service, site="ai_tool"):
        raise error


def _report_block(policy: AIPolicyConfig, error: AIPolicyError, *, site: str, consequence: str) -> None:
    """Report the block once per site, purpose, destination and policy revision."""
    key = (policy._policy_instance_id, site, error.purpose, error.destination)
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
    )


def reset_reported_blocks() -> None:
    """Forget prior block reports."""
    with _report_lock:
        _reported_blocks.clear()
