"""Inline dollar math boundaries shared with the MindRoom Chat renderer."""

import re

__all__ = ["match_inline_dollar"]

_ASCII_WHITESPACE = " \t\n\r\f\v"
_ASCII_WORD = re.compile(r"[A-Za-z]+")
_INTEGRAL_COMMANDS = frozenset({"int", "iint", "iiint", "oint", "oiint", "oiiint"})
_SCRIPTED_VARIABLE = re.compile(r"[A-Za-z](?:[\^_](?:[A-Za-z0-9]|\{[^{}]+\}))+")
_COEFFICIENT_GROUP = re.compile(r"\([ \t]*[A-Za-z0-9]+(?:[ \t]*[-+*/=][ \t]*[A-Za-z0-9]+)+[ \t]*\)")
_CURRENCY_AMOUNT = r"(?:\.[0-9]+|(?:[0-9]{1,3}(?:[.,][0-9]{3})+|[0-9]+)(?:[.,][0-9]+)?)"
_CURRENCY_AMOUNT_START = re.compile(_CURRENCY_AMOUNT)
_RATE_SUFFIX = re.compile(r"/[A-Za-z][A-Za-z0-9-]*")
_CURRENCY_UNIT = re.compile(
    rf"(?:(?:USD|EUR|GBP|CAD|AUD|JPY|CHF|CNY|INR|BRL|MXN)\b|(?:bucks?|cents?|dollars?)\b|{_RATE_SUFFIX.pattern}$)",
    re.IGNORECASE | re.ASCII,
)
# Spell out JavaScript's \s so the two renderers agree at delimiters and inside currency ranges.
_DOLLAR_WHITESPACE = re.compile(r"[ \t\n\r\f\v\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]")
_CURRENCY_RANGE = re.compile(
    rf"[-\u2013]{_DOLLAR_WHITESPACE.pattern}*\\?\$?{_CURRENCY_AMOUNT}"
    r"(?:/(?:hr|hour|day|wk|week|mo|month|yr|year))?$",
    re.IGNORECASE | re.ASCII,
)
_TRAILING_CURRENCY_OPENER = re.compile(r"[(\[](?:\*{1,3}|_{1,3}|~~)?[A-Za-z]{0,3}$")


def _is_ascii_alphanumeric(char: str) -> bool:
    return char.isascii() and char.isalnum()


def _is_backslash_escaped(source: str, pos: int) -> bool:
    before = pos - 1
    while before >= 0 and source[before] == "\\":
        before -= 1
    return (pos - 1 - before) % 2 == 1


def _is_terminal_differential(text: str, pos: int, word_end: int, ws_start: int, *, has_integral: bool) -> bool:
    if word_end != len(text) or word_end - pos != 2 or text[pos] != "d" or not "a" <= text[pos + 1] <= "z":
        return False
    if has_integral:
        return True
    token_start = ws_start
    while token_start > 0 and text[token_start - 1] not in _ASCII_WHITESPACE:
        token_start -= 1
        if text[token_start] == "}":
            # The scripted-variable pattern allows only non-nested braced scripts.
            token_start = text.rfind("{", 0, token_start)
            if token_start < 0:
                return False
    return _SCRIPTED_VARIABLE.fullmatch(text, token_start, ws_start) is not None


def _has_loose_prose_word(text: str) -> bool:
    # A simple arithmetic group attached to a coefficient is not a spaced price annotation.
    group = _COEFFICIENT_GROUP.match(text)
    pos = group.end() if group else 0
    depth = 0
    has_integral = False
    while pos < len(text):
        char = text[pos]
        if char == "\\":
            control_word = _ASCII_WORD.match(text, pos + 1)
            if depth == 0 and control_word and control_word.group() in _INTEGRAL_COMMANDS:
                has_integral = True
            pos = control_word.end() if control_word else pos + 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
        elif depth == 0 and char in _ASCII_WHITESPACE:
            ws_start = pos
            while pos < len(text) and text[pos] in _ASCII_WHITESPACE:
                pos += 1
            word = _ASCII_WORD.match(text, pos)
            if word:
                word_end = word.end()
                if word_end - pos >= 2 and not text.startswith(("(", "_", "^"), word_end):
                    # A terminal differential needs an integral command or a preceding scripted variable.
                    return not _is_terminal_differential(text, pos, word_end, ws_start, has_integral=has_integral)
                pos = word_end
            continue
        pos += 1
    return False


def _is_currency_like_inline_math(content: str, source: str, start: int) -> bool:
    """Veto price-like numeric spans without excluding math that starts with a number."""
    amount = _CURRENCY_AMOUNT_START.match(content)
    if amount is None:
        return False

    after_amount = content[amount.end() :]
    # Do not re-interpret a longer marker as a shorter one if it fails this check.
    for marker in ("***", "___", "**", "__", "~~", "*", "_"):
        if source.endswith(marker, 0, start):
            rate_suffix = _RATE_SUFFIX.match(after_amount)
            price_tail = after_amount[rate_suffix.end() :] if rate_suffix else after_amount
            following = price_tail[len(marker) : len(marker) + 1]
            if price_tail.startswith(marker) and following != marker[0] and not _is_ascii_alphanumeric(following):
                return True
            break

    trimmed = after_amount.strip(_ASCII_WHITESPACE)
    if not trimmed or _CURRENCY_UNIT.match(trimmed) or _CURRENCY_RANGE.match(trimmed):
        return True
    if content[-1] in "/{" and not _is_backslash_escaped(content, len(content) - 1):
        return True
    # The candidate's closing dollar can start a currency annotation instead.
    opener = _TRAILING_CURRENCY_OPENER.search(content)
    if opener and not _is_backslash_escaped(content, opener.start()):
        return True
    return _has_loose_prose_word(after_amount)


def match_inline_dollar(source: str, start: int, limit: int) -> tuple[int, str] | None:
    """Match a single-dollar span within the inline parser's current range, as in MindRoom Chat."""
    limit = min(limit, len(source))
    if not 0 <= start < limit - 1 or source[start] != "$":
        return None
    if start > 0 and (source[start - 1] == "$" or _is_ascii_alphanumeric(source[start - 1])):
        return None
    if source[start + 1] == "$" or _DOLLAR_WHITESPACE.match(source, start + 1) or _is_backslash_escaped(source, start):
        return None

    pos = start + 1
    while pos < limit:
        char = source[pos]
        if char in "\n\r`":
            return None
        if char == "$":
            break  # Decide at the first unescaped dollar, even when it cannot close math.
        if char == "\\" and pos + 1 < limit and source[pos + 1] not in "\n\r":
            pos += 2
        else:
            pos += 1
    end = pos + 1
    if (
        pos == limit
        or _DOLLAR_WHITESPACE.match(source, pos - 1)
        or (end < limit and (source[end] == "$" or _is_ascii_alphanumeric(source[end])))
    ):
        return None
    content = source[start + 1 : pos]
    return None if _is_currency_like_inline_math(content, source, start) else (end, content)
