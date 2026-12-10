"""The namespaces MindRoom's runtime and its chat client reserve for their own metadata in Matrix content and event types."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

__all__ = [
    "MATRIX_CONTENT_KEY_PREFIXES",
    "MINDROOM_RESERVED_PREFIXES",
    "reserved_content_keys",
    "validate_plugin_content_keys",
]

# Matrix owns the unnamespaced top-level keys (e.g. body and msgtype) and these prefixes.
MATRIX_CONTENT_KEY_PREFIXES = ("m.", "org.matrix.")

# MindRoom Chat trusts its `chat.mindroom.` keys on an agent account's notice, such as the call-failure notice.
MINDROOM_RESERVED_PREFIXES = ("com.mindroom.", "io.mindroom.", "chat.mindroom.")


def reserved_content_keys(value: object, prefixes: tuple[str, ...]) -> list[str]:
    """Return every key starting with one of *prefixes* placed anywhere in *value*.

    A managed Matrix account speaks for the runtime and its plugins, so
    content composed for it must never carry the namespaces they read
    as their own metadata. Nested payloads count: edits and sidecars
    promote inner objects into the content receivers read.

    The walk keeps its own stack: such content can nest deeply enough to
    exhaust the interpreter's, and a rejection is only useful if it
    reaches the caller.
    """
    return sorted({key for key in _content_keys(value) if isinstance(key, str) and key.startswith(prefixes)})


def _content_keys(value: object) -> Iterator[object]:
    pending = [value]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if not isinstance(current, (dict, list, tuple)) or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, dict):
            yield from current
            pending.extend(current.values())
        else:
            pending.extend(current)


def validate_plugin_content_keys(
    content: Mapping[str, object] | None,
    plugin_namespaces: tuple[str, ...] = (),
) -> dict[str, object]:
    """Copy plugin content, refusing top-level Matrix keys and MindRoom or plugin namespaces at any depth."""
    disallowed_prefixes = (*MINDROOM_RESERVED_PREFIXES, *plugin_namespaces)
    extra = dict(content) if content is not None else {}
    keys = list(_content_keys(extra))
    if any(not isinstance(key, str) for key in keys):
        msg = "content keys must be strings."
        raise ValueError(msg)
    if matrix_keys := sorted(key for key in extra if "." not in key or key.startswith(MATRIX_CONTENT_KEY_PREFIXES)):
        msg = f"content must not set Matrix's own keys ({', '.join(matrix_keys)})."
        raise ValueError(msg)
    if reserved := sorted({key for key in keys if isinstance(key, str) and key.startswith(disallowed_prefixes)}):
        msg = f"content must not set keys MindRoom or another plugin reserves ({', '.join(reserved)})."
        raise ValueError(msg)
    return extra
