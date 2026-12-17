"""Ephemeral STT vocabulary drawn only from verified participants in a live native call."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from unicodedata import category, normalize

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["NameLookup", "participant_prompt"]

type NameLookup = Callable[[str], str | None]

_MAX_NAMES = 8
_MAX_NAME_CHARS = 48
_MAX_RAW_NAME_CHARS = 512
_MAX_PROMPT_CHARS = 360
_SEPARATOR = ", "
# Discard Matrix URIs and identifier tokens, including historical localparts containing spaces.
_MATRIX_REFERENCE = re.compile(
    r"(?:https?://matrix\.to/|matrix:|mxc://)\S*|[@!#$](?:[^:@!#$]{0,255}:)?\S*",
    re.IGNORECASE,
)


def _clean_name(value: str) -> str | None:
    if len(value) > _MAX_RAW_NAME_CHARS:
        return None
    text = "".join(
        " " if char.isspace() else char for char in value if char.isspace() or category(char) not in {"Cc", "Cf", "Cs"}
    )
    text = _MATRIX_REFERENCE.sub(" ", normalize("NFKC", text))
    # Keep word characters and name punctuation, not separators or markup.
    words = "".join(char if char in "-'\u2019" or category(char)[0] in "LMN" else " " for char in text)
    name = " ".join(words.split())
    return name if len(name) <= _MAX_NAME_CHARS and any(char.isalnum() for char in name) else None


def participant_prompt(recorder: str, present: frozenset[str], name_for: NameLookup) -> str | None:
    """Build a bounded prompt from active users with verified names, starting with the recorder."""
    names: list[str] = []
    seen: set[str] = set()
    chars = 0
    for user in sorted(present, key=lambda user: (user != recorder, user)):
        display_name = name_for(user)
        name = _clean_name(display_name) if display_name else None
        if name is None or (key := name.casefold()) in seen:
            continue
        chars += len(name) + (len(_SEPARATOR) if names else 0)
        if chars > _MAX_PROMPT_CHARS:
            break
        names.append(name)
        seen.add(key)
        if len(names) == _MAX_NAMES:
            break
    return _SEPARATOR.join(names) or None
