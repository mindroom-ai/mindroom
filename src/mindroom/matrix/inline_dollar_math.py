"""Inline dollar math boundaries shared with the MindRoom Chat renderer."""

import re

__all__ = ["match_inline_dollar"]

# Spell out JavaScript's \s, which differs from Python's.
_DOLLAR_WHITESPACE = (
    " \t\n\r\f\v\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000\ufeff"
)
_CURRENCY_AMOUNT = r"(?:\.[0-9]{2,}|(?:[0-9]{1,3}(?:[.,][0-9]{3})+|[0-9]+)(?:[.,][0-9]+)?)"
_CURRENCY_AMOUNT_START = re.compile(_CURRENCY_AMOUNT)
_RATE_SUFFIX = re.compile(r"/[A-Za-z]{2}[A-Za-z0-9-]*")
_CURRENCY_RANGE_START = re.compile(rf"[-\u2013][{_DOLLAR_WHITESPACE}]*\\?\$?{_CURRENCY_AMOUNT}")
_CURRENCY_WORD_START = re.compile(
    r"(?:USD|EUR|GBP|CAD|AUD|JPY|CHF|CNY|INR|BRL|MXN|bucks?|cents?|dollars?)\b",
    re.IGNORECASE | re.ASCII,
)
_REGIONAL_DOLLAR_PREFIX = re.compile(
    r"(?:^|[^A-Za-z\\{])(?:US|CA|AU|NZ|HK|SG|MX|NT|TW|USD|CAD|AUD|NZD|HKD|SGD|MXN)$",
)
_TRAILING_OPENER_BEFORE_DOLLAR = re.compile(
    rf"[{_DOLLAR_WHITESPACE}(\[\{{\u2014\u2013](?:\*{{1,3}}|_{{1,3}}|~{{1,2}}|[\"'\u201c\u2018])$",
)


def _is_ascii_alnum(char: str) -> bool:
    return char.isascii() and char.isalnum()


def _is_backslash_escaped(source: str, pos: int) -> bool:
    start = pos
    while start > 0 and source[start - 1] == "\\":
        start -= 1
    return (pos - start) % 2 == 1


def _completed_formatted_price(source: str, start: int, rest: str) -> bool:
    pos = 0
    for pattern in (_CURRENCY_RANGE_START, _RATE_SUFFIX):
        if match := pattern.match(rest, pos):
            pos = match.end()
    if pos == len(rest) or (marker := rest[pos]) not in "*_~":
        return False
    end = pos + 1
    while end < min(len(rest), pos + 4) and rest[end] == marker:
        end += 1
    close_size = end - pos
    if (marker == "~" and close_size != 2) or not 2 <= close_size <= 3:
        return False
    if end < len(rest) and rest[end] not in _DOLLAR_WHITESPACE + ".,;:!?\u2014\u2013-)]}/":
        return False
    raw_start = start
    while raw_start > max(0, start - 4) and source[raw_start - 1] == marker:
        raw_start -= 1
    open_size = start - raw_start - _is_backslash_escaped(source, raw_start)
    return open_size == 2 if marker == "~" else close_size <= open_size <= 3


def _is_currency_like_inline_math(content: str, source: str, start: int) -> bool:
    if (amount := _CURRENCY_AMOUNT_START.match(content)) is None:
        return False
    after_amount = content[amount.end() :]
    trimmed = after_amount.strip(_DOLLAR_WHITESPACE)
    range_match = _CURRENCY_RANGE_START.match(trimmed)
    after_range = trimmed[range_match.end() :] if range_match else trimmed
    after_range_trimmed = after_range.lstrip(_DOLLAR_WHITESPACE)
    if (
        not after_range_trimmed
        or _CURRENCY_WORD_START.match(after_range_trimmed)
        or _RATE_SUFFIX.fullmatch(after_range)
    ):
        return True
    last = content[-1]
    return (
        _completed_formatted_price(source, start, after_amount)
        or (last in "/({" and not _is_backslash_escaped(content, len(content) - 1))
        or (last == "[" and len(content) >= 2 and content[-2] in _DOLLAR_WHITESPACE)
        or _REGIONAL_DOLLAR_PREFIX.search(content) is not None
        or _TRAILING_OPENER_BEFORE_DOLLAR.search(content) is not None
    )


def match_inline_dollar(source: str, start: int, limit: int) -> tuple[int, str] | None:
    """Match a single-dollar span within the inline parser's current range, as in MindRoom Chat."""
    end_limit = min(limit, len(source))
    if not 0 <= start < end_limit - 1 or source[start] != "$" or _is_backslash_escaped(source, start):
        return None
    if start > 0 and (source[start - 1] == "$" or _is_ascii_alnum(source[start - 1])):
        return None
    if source[start + 1] in "$" + _DOLLAR_WHITESPACE:
        return None

    pos = start + 1
    while pos < end_limit:
        char = source[pos]
        if char in "\n\r`":
            return None
        if char == "$":
            break  # Never scan past the first unescaped dollar.
        pos += 2 if char == "\\" and pos + 1 < end_limit and source[pos + 1] not in "\n\r" else 1
    end = pos + 1
    after = source[end] if end < end_limit else ""
    if pos == end_limit or source[pos - 1] in _DOLLAR_WHITESPACE or after == "$" or _is_ascii_alnum(after):
        return None
    content = source[start + 1 : pos]
    return None if _is_currency_like_inline_math(content, source, start) else (end, content)
