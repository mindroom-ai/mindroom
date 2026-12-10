"""Inline dollar math boundaries shared with the MindRoom Chat renderer."""

import re
from string import punctuation

__all__ = ["match_inline_dollar"]

_ASCII_WHITESPACE = " \t\n\r\f\v"
_ASCII_LETTER = re.compile(r"[A-Za-z]")
_DOLLAR_REGION_PREFIXES_1 = frozenset({"C", "A", "S", "R"})
_DOLLAR_REGION_PREFIXES_2 = frozenset(
    {"US", "CA", "AU", "NZ", "HK", "SG", "NT", "TW", "MX", "RD", "BR", "AR", "CL", "CO", "TT", "JM", "BZ", "NA", "ZW"},
)
_DOLLAR_REGION_PREFIXES_3 = frozenset({"USD", "CAD", "AUD", "NZD", "HKD", "SGD", "TWD", "MXN"})
_REGIONAL_SYMBOL_FOLLOW_PUNCTUATION = ".,;:!?\u2014\u2013-"
_FORMATTED_PRICE_FOLLOW = _ASCII_WHITESPACE + _REGIONAL_SYMBOL_FOLLOW_PUNCTUATION + ")]}/"
_CURRENCY_AMOUNT = r"(?:\.[0-9]+|(?:[0-9]{1,3}(?:[.,][0-9]{3})+|[0-9]+)(?:[.,][0-9]+)?)"
_CURRENCY_AMOUNT_START = re.compile(_CURRENCY_AMOUNT)
_RATE_SUFFIX = re.compile(r"/[A-Za-z][A-Za-z0-9-]*")
_CURRENCY_UNIT = re.compile(
    rf"(?:(?:USD|EUR|GBP|CAD|AUD|JPY|CHF|CNY|INR|BRL|MXN)\b|(?:bucks?|cents?|dollars?)\b|{_RATE_SUFFIX.pattern}$)",
    re.IGNORECASE | re.ASCII,
)
# Spell out JavaScript's \s so the two renderers agree at delimiters and inside currency ranges.
_DOLLAR_WHITESPACE = re.compile(r"[ \t\n\r\f\v\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]")
_CURRENCY_RANGE_START = re.compile(rf"[-\u2013]{_DOLLAR_WHITESPACE.pattern}*\\?\$?{_CURRENCY_AMOUNT}")
_CURRENCY_RANGE = re.compile(
    rf"{_CURRENCY_RANGE_START.pattern}"
    r"(?:/(?:hr|hour|day|wk|week|mo|month|yr|year))?$",
    re.IGNORECASE | re.ASCII,
)


def _is_ascii_alphanumeric(char: str) -> bool:
    return char.isascii() and char.isalnum()


def _is_dollar_boundary_word_char(char: str) -> bool:
    return _is_ascii_alphanumeric(char) or char.isdecimal()


def _is_backslash_escaped(source: str, pos: int) -> bool:
    before = pos - 1
    while before >= 0 and source[before] == "\\":
        before -= 1
    return (pos - 1 - before) % 2 == 1


def _marker_end(text: str, pos: int) -> int:
    """Read a whole emphasis run, never a valid prefix of a longer run."""
    if pos >= len(text) or text[pos] not in "*_~":
        return pos
    char = text[pos]
    end = pos + 1
    while end < len(text) and text[end] == char:
        end += 1
    size = end - pos
    valid = size == 2 if char == "~" else size <= 3
    return end if valid else pos


def _completed_formatted_price(source: str, start: int, rest: str) -> bool:
    size = _marker_end(rest, 0)
    if not size or rest[size : size + 1] not in _FORMATTED_PRICE_FOLLOW:
        return False
    marker = rest[0]
    pos = start - 1
    while pos >= 0:
        char = source[pos]
        if char in "\n\r$" or (char == "`" and not _is_backslash_escaped(source, pos)):
            return False
        if char != marker:
            pos -= 1
            continue
        run_end = pos + 1
        raw_start = pos
        while raw_start > 0 and source[raw_start - 1] == marker:
            raw_start -= 1
        run_start = raw_start + 1 if _is_backslash_escaped(source, raw_start) else raw_start
        if run_end - run_start == size:
            # The nearest matching run must open emphasis, not close it.
            next_char = source[run_end]
            if _DOLLAR_WHITESPACE.match(next_char):
                return False
            prev_is_word = run_start > 0 and _is_ascii_alphanumeric(source[run_start - 1])
            if marker == "_" and prev_is_word:
                return False
            return not prev_is_word or next_char not in punctuation
        pos = raw_start - 1
    return False


def _dollar_region_prefix_start(content: str) -> int:
    idx = len(content)
    while idx > 0 and len(content) - idx < 3 and "A" <= content[idx - 1] <= "Z":
        idx -= 1
    # Do not peel an otherwise valid code from the end of a longer word.
    if idx > 0 and _ASCII_LETTER.match(content, idx - 1):
        return len(content)
    region = content[idx:]
    if (
        region in _DOLLAR_REGION_PREFIXES_1
        or region in _DOLLAR_REGION_PREFIXES_2
        or region in _DOLLAR_REGION_PREFIXES_3
    ):
        return idx
    return len(content)


def _closing_dollar_is_currency_symbol(content: str, source: str, end: int, limit: int) -> bool:
    idx = len(content)
    if content[-1] == "/" and not _is_backslash_escaped(content, idx - 1):
        return True

    idx = _dollar_region_prefix_start(content)
    region_len = len(content) - idx
    marker = ""
    if idx > 0 and (char := content[idx - 1]) in "*_~":
        raw_start = idx - 1
        while raw_start > 0 and content[raw_start - 1] == char:
            raw_start -= 1
        marker_start = raw_start + 1 if _is_backslash_escaped(content, raw_start) else raw_start
        size = idx - marker_start
        valid = size == 2 if char == "~" else 1 <= size <= 3
        if valid and (marker_start == 0 or content[marker_start - 1] != char):
            marker = content[marker_start:idx]
            idx = marker_start

    if idx == 0:
        return False
    before = content[idx - 1]
    bracket = "([{".find(before) if not _is_backslash_escaped(content, idx - 1) else -1
    before_is_sep = before in _ASCII_WHITESPACE + "\u2014\u2013,:;-"
    if end + 1 < limit and source[end] == "/" and _ASCII_LETTER.match(source, end + 1):
        return bracket >= 0 or (before_is_sep and (bool(marker) or region_len >= 2))

    suffix_pos = end + len(marker)
    if not source.startswith(marker, end, limit) or (bracket >= 0 and suffix_pos >= limit):
        return False
    if bracket >= 0:
        next_char = source[suffix_pos]
        return next_char == ")]}"[bracket] or (
            region_len >= 2
            and (next_char in _REGIONAL_SYMBOL_FOLLOW_PUNCTUATION or _DOLLAR_WHITESPACE.match(next_char) is not None)
        )
    return bool(marker) and before_is_sep


def _is_currency_like_inline_math(content: str, source: str, start: int, end: int, limit: int) -> bool:
    """Veto price-like numeric spans without excluding math that starts with a number."""
    amount = _CURRENCY_AMOUNT_START.match(content)
    if amount is None:
        return False

    after_amount = content[amount.end() :]
    trimmed = after_amount.strip(_ASCII_WHITESPACE)
    if not trimmed or _CURRENCY_UNIT.match(trimmed) or _CURRENCY_RANGE.match(trimmed):
        return True

    range_tail = _CURRENCY_RANGE_START.match(after_amount)
    h_end = range_tail.end() if range_tail else 0
    rate_suffix = _RATE_SUFFIX.match(after_amount, h_end)
    rest = after_amount[rate_suffix.end() if rate_suffix else h_end :]
    if _completed_formatted_price(source, start, rest):
        return True
    return _closing_dollar_is_currency_symbol(content, source, end, limit)


def match_inline_dollar(source: str, start: int, limit: int) -> tuple[int, str] | None:
    """Match a single-dollar span within the inline parser's current range, as in MindRoom Chat."""
    limit = min(limit, len(source))
    if not 0 <= start < limit - 1 or source[start] != "$":
        return None
    if start > 0 and (source[start - 1] == "$" or _is_dollar_boundary_word_char(source[start - 1])):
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
        or (end < limit and (source[end] == "$" or _is_dollar_boundary_word_char(source[end])))
    ):
        return None
    content = source[start + 1 : pos]
    return None if _is_currency_like_inline_math(content, source, start, end, limit) else (end, content)
