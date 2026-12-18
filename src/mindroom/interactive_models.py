"""Dependency-free value objects for interactive questions and selections."""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - public prompt annotations are resolvable
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = [
    "INTERACTIVE_PROMPT_KEY",
    "InteractivePrompt",
    "InteractiveSelection",
    "interactive_answer_delivery_id",
    "interactive_prompt_content",
    "interactive_prompt_from_content",
    "reaction_key_appearance",
    "valid_option_order",
    "valid_recommended_key",
]

INTERACTIVE_PROMPT_KEY = "io.mindroom.interactive"


@dataclass(frozen=True, slots=True)
class InteractivePrompt:
    """One prompt revision carried by its Matrix event content."""

    creator_agent: str
    question_text: str
    options: Mapping[str, str]
    option_labels: Mapping[str, str]
    source_event_id: str
    recommended_key: str | None = None
    # A display hint, not part of the six-argument API or prompt equality.
    option_order: tuple[str, ...] | None = field(default=None, init=False, compare=False)

    def __post_init__(self) -> None:  # noqa: D105
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))
        object.__setattr__(self, "option_labels", MappingProxyType(dict(self.option_labels)))


def interactive_answer_delivery_id(revision_event_id: str) -> str:
    """Give a winner receipt its own outbox identity, separate from the answer turn."""
    return f"interactive-answer-receipt:{revision_event_id}"


def reaction_key_appearance(key: str) -> str:
    """Ignore presentation selectors when comparing visually identical reaction keys."""
    return key.replace("\ufe0f", "").replace("\ufe0e", "").strip()


def valid_recommended_key(value: object, option_keys: Iterable[str]) -> str | None:
    """Accept only an exact, unambiguous reaction key, never a numbered reply alias."""
    if not isinstance(value, str):
        return None
    appearance = reaction_key_appearance(value)
    if not appearance or (appearance.isascii() and appearance.isdigit()):
        return None
    matches = [key for key in option_keys if reaction_key_appearance(key) == appearance]
    return value if matches == [value] else None


def valid_option_order(
    value: object,
    options: Mapping[str, str],
    option_labels: Mapping[str, str],
) -> tuple[str, ...] | None:
    """Accept an exact, complete pairing of reaction keys with their one-based aliases."""
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(key, str) or not key or (key.isascii() and key.isdigit()) for key in value)
    ):
        return None
    keys = tuple(cast("list[str]", value))
    pairs = [(key, str(i)) for i, key in enumerate(keys, 1)]
    expected = {key for pair in pairs for key in pair}
    if len(expected) != 2 * len(keys) or options.keys() != expected or option_labels.keys() != expected:
        return None
    return (
        keys if all(options[key] == options[n] and option_labels[key] == option_labels[n] for key, n in pairs) else None
    )


def interactive_prompt_content(
    prompt: InteractivePrompt,
    *,
    option_order: tuple[str, ...] | None = None,
) -> dict[str, object]:
    """Encode one prompt into namespaced Matrix message content."""
    payload: dict[str, object] = {
        "creator_agent": prompt.creator_agent,
        "option_labels": dict(prompt.option_labels),
        "options": dict(prompt.options),
        "question_text": prompt.question_text,
        "source_event_id": prompt.source_event_id,
    }
    if prompt.recommended_key is not None:
        payload["recommended_key"] = prompt.recommended_key
    order = option_order if option_order is not None else prompt.option_order
    if order is not None:
        payload["option_order"] = list(order)
    return {INTERACTIVE_PROMPT_KEY: payload}


def _string_mapping(value: object) -> dict[str, str] | None:
    """Return a copied string mapping, or reject malformed Matrix metadata."""
    if not isinstance(value, dict):
        return None
    mapping = cast("dict[object, object]", value)
    if not mapping or any(not isinstance(key, str) or not isinstance(item, str) for key, item in mapping.items()):
        return None
    return cast("dict[str, str]", dict(mapping))


def interactive_prompt_from_content(content: Mapping[str, object]) -> InteractivePrompt | None:
    """Decode one complete prompt from Matrix message content."""
    raw = content.get(INTERACTIVE_PROMPT_KEY)
    if not isinstance(raw, dict):
        return None
    payload = cast("dict[str, object]", raw)
    creator_agent = payload.get("creator_agent")
    question_text = payload.get("question_text")
    source_event_id = payload.get("source_event_id")
    options = _string_mapping(payload.get("options"))
    option_labels = _string_mapping(payload.get("option_labels"))
    if (
        not isinstance(creator_agent, str)
        or not creator_agent
        or not isinstance(question_text, str)
        or not question_text
        or options is None
        or option_labels is None
        or not isinstance(source_event_id, str)
        or not source_event_id
    ):
        return None
    prompt = InteractivePrompt(
        creator_agent=creator_agent,
        question_text=question_text,
        options=options,
        option_labels=option_labels,
        source_event_id=source_event_id,
        recommended_key=valid_recommended_key(payload.get("recommended_key"), options),
    )
    object.__setattr__(prompt, "option_order", valid_option_order(payload.get("option_order"), options, option_labels))
    return prompt


@dataclass(frozen=True, slots=True)
class InteractiveSelection:
    """One durable source's validated answer to an interactive question."""

    question_event_id: str
    question_text: str
    selection_key: str
    selected_label: str
    selected_value: str
    thread_id: str | None
