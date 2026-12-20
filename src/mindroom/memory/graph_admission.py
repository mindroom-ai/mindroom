"""Record which original user inputs may teach the selected Graph memory scope."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.memory.prompting import redact_memory_text

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["human_input_record"]


def human_input_record(
    sources: Sequence[tuple[str, str]],
    *,
    scope: str,
    cap: int,
) -> dict[str, object]:
    """Carry bounded normalized originals; only the journal can authorize learning them."""
    return {
        "scope": scope,
        "sources": [[event_id, redact_memory_text(text)[:cap]] for event_id, text in sources],
    }
