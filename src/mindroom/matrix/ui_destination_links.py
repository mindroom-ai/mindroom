"""Syntax of public MindRoom Chat destination links carried in Matrix messages."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from urllib.parse import unquote_plus

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["UI_DESTINATION_SCHEME", "is_mindroom_ui_href", "is_ui_destination_id", "valid_ui_destination_params"]

UI_DESTINATION_SCHEME = "mindroom://ui/"
_SEGMENT = r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}"
_ID = re.compile(rf"{_SEGMENT}(?:/{_SEGMENT}){{0,5}}")
_PARAM_NAME = re.compile(_SEGMENT)
_UNSAFE_TEXT = re.compile(r"[\\\x00-\x1f\x7f-\x9f\ud800-\udfff]")
_BAD_ESCAPE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_MAX_PARAMS = 8


def is_ui_destination_id(destination: object) -> bool:
    """Require one to six literal path segments; do not normalize authorities or paths."""
    return isinstance(destination, str) and _ID.fullmatch(destination) is not None


def valid_ui_destination_params(params: Mapping[str, str]) -> bool:
    """Check the common parameter envelope before looking up a destination's own schema."""
    return len(params) <= _MAX_PARAMS and all(
        isinstance(key, str)
        and _PARAM_NAME.fullmatch(key) is not None
        and isinstance(value, str)
        and len(value) <= 255
        and _UNSAFE_TEXT.search(value) is None
        for key, value in params.items()
    )


def is_mindroom_ui_href(href: str) -> bool:
    """Allow only the navigation scheme in message anchors, even for unknown future destinations."""
    if not href.startswith(UI_DESTINATION_SCHEME) or "#" in href or any(char.isspace() for char in href):
        return False
    destination, separator, query = href[len(UI_DESTINATION_SCHEME) :].partition("?")
    if not is_ui_destination_id(destination):
        return False
    if not separator:
        return True
    # Maximum encoding expansion is four UTF-8 bytes per character.
    if not query or len(query) > _MAX_PARAMS * ((64 + 255) * 12 + 2) or _BAD_ESCAPE.search(query):
        return False
    params = _decode_query(query)
    return params is not None and valid_ui_destination_params(params)


def _decode_query(query: str) -> dict[str, str] | None:
    params: dict[str, str] = {}
    for pair in query.split("&", _MAX_PARAMS):
        raw_key, equals, raw_value = pair.partition("=")
        if not equals:
            return None
        try:
            key = unquote_plus(raw_key, errors="strict")
            value = unquote_plus(raw_value, errors="strict")
        except UnicodeError:
            return None
        if key in params:
            return None
        params[key] = value
    return params
