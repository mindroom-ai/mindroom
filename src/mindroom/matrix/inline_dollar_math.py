"""Inline dollar math boundaries shared with the MindRoom Chat renderer."""

import re
from string import punctuation

__all__ = ["match_inline_dollar"]

_ASCII_WHITESPACE = " \t\n\r\f\v"
_PRICE_SEPARATORS = _ASCII_WHITESPACE + "\u2014\u2013,:;+.-"
_ASCII_WHITESPACE_RUN = re.compile(r"[ \t\n\r\f\v]+")
_TEX_SPACING_SYMBOLS = ",:;! "
_ARITHMETIC_OPERATORS = frozenset("+-*/=")
_ASCII_WORD = re.compile(r"[A-Za-z]+")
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
    if not size or _is_ascii_alphanumeric(rest[size : size + 1]):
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


def _skip_price_layout(rest: str, *, allow_markers: bool) -> int:
    pos = 0
    while pos < len(rest):
        if rest[pos] in _PRICE_SEPARATORS:
            pos += 1
        elif rest.startswith("\\\\", pos):
            pos += 2
        else:
            marker_end = _marker_end(rest, pos) if allow_markers else pos
            if marker_end == pos:
                break
            pos = marker_end
    return pos


def _price_to_symbol_bridge(rest: str, source: str, end: int, limit: int) -> bool:
    # A bracket may introduce a currency symbol, with optional emphasis and region.
    pos = _skip_price_layout(rest, allow_markers=True)
    if pos < len(rest) and rest[pos] in "([{":
        pos = _marker_end(rest, pos + 1)
        if pos == len(rest) or (len(rest) - pos <= 3 and _ASCII_WORD.fullmatch(rest, pos)):
            return True

    # Without a bracket, require both a separator and evidence after the dollar.
    pos = _skip_price_layout(rest, allow_markers=False)
    marker_end = _marker_end(rest, pos)
    if not pos or marker_end == pos or len(rest) - marker_end > 3:
        return False
    if not all("A" <= char <= "Z" for char in rest[marker_end:]):
        return False
    return (end + 1 < limit and source[end] == "/" and _ASCII_WORD.fullmatch(source, end + 1, end + 2) is not None) or (
        source.startswith(rest[pos:marker_end], end, limit)
    )


def _has_loose_prose_word(text: str) -> bool:
    coeff_paren_depth = 1 if text.startswith("(") else 0
    pos = coeff_paren_depth
    last_non_ws = "(" if coeff_paren_depth else ""
    depth = 0
    has_prose = False
    after_tex_space = False
    factor_has_script = False
    while pos < len(text):
        char = text[pos]
        if char == "\\":
            control_word = _ASCII_WORD.match(text, pos + 1)
            if control_word and control_word.end() - pos > 2:
                return False  # Explicit TeX overrides loose prose, even inside braces.
            if depth == 0:
                after_tex_space = pos + 1 < len(text) and text[pos + 1] in _TEX_SPACING_SYMBOLS
                last_non_ws = ""
            pos += 2
            continue
        if char in "{}":
            depth = depth + 1 if char == "{" else max(0, depth - 1)
            after_tex_space = False
            pos += 1
            continue
        if depth > 0:
            pos += 1
            continue

        if coeff_paren_depth and char in "()":
            coeff_paren_depth += 1 if char == "(" else -1
        whitespace = _ASCII_WHITESPACE_RUN.match(text, pos)
        if whitespace:
            prev_factor_has_script = factor_has_script
            factor_has_script = False
            pos = whitespace.end()
            word = _ASCII_WORD.match(text, pos)
            if word:
                word_end = word.end()
                licensed_coeff = coeff_paren_depth > 0 and last_non_ws in _ARITHMETIC_OPERATORS
                is_diff = word_end - pos == 2 and text[pos] == "d" and "a" <= text[pos + 1] <= "z"
                licensed_diff = is_diff and (after_tex_space or (word_end == len(text) and prev_factor_has_script))
                has_prose = has_prose or (
                    word_end - pos >= 2
                    and not text.startswith(("(", "_", "^"), word_end)
                    and not (licensed_coeff or licensed_diff)
                )
                after_tex_space = False
                last_non_ws = text[word_end - 1]
                pos = word_end
            continue
        factor_has_script = factor_has_script or char in "^_"
        after_tex_space = False
        last_non_ws = char
        pos += 1
    return has_prose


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
    if _completed_formatted_price(source, start, rest) or _price_to_symbol_bridge(rest, source, end, limit):
        return True
    if content[-1] in "/{" and not _is_backslash_escaped(content, len(content) - 1):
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
    return None if _is_currency_like_inline_math(content, source, start, end, limit) else (end, content)
