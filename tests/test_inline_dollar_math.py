"""Unit tests for the inline dollar math matcher shared with MindRoom Chat."""

from time import process_time

import pytest

from mindroom.matrix.inline_dollar_math import match_inline_dollar


@pytest.mark.parametrize(
    ("source", "start"),
    [
        ("$x$", -1),
        ("$x$", 3),
        ("$", 0),
        ("x$x$", 0),
        ("a$x$", 1),
        ("1$x$", 1),
        ("$$x$", 0),
        ("$$x$", 1),
        (r"\$x$", 1),
        ("$\u00a0x$", 0),
    ],
)
def test_invalid_openers(source: str, start: int) -> None:
    """Check escaping, delimiter boundaries, and bounds before scanning."""
    assert match_inline_dollar(source, start, len(source)) is None


@pytest.mark.parametrize(
    "source",
    ["$x$y + z$", "$x$2", "$x$$", "$x\ufeff$", "$x\ny$", "$x\\\ry$", "$x`y$", r"$x\$"],
)
def test_invalid_closers(source: str) -> None:
    """Never cross a break or look past an invalid first closer."""
    assert match_inline_dollar(source, 0, len(source)) is None


@pytest.mark.parametrize(
    ("source", "start", "content"),
    [
        (r"\\$x$", 2, "x"),
        (r"$x\$+y$", 0, r"x\$+y"),
        (r"$x\`y$", 0, r"x\`y"),
        ("é$x$β", 1, "x"),
        ("\u0665$x$\u0665", 1, "x"),
        ("\U0001d7d9$x$\U0001d7d9", 1, "x"),
        ("\U00011bf1$x$\U00011bf1", 1, "x"),
        ("$\x85x$", 0, "\x85x"),  # Not JavaScript whitespace.
    ],
)
def test_preserves_content(source: str, start: int, content: str) -> None:
    """Return the exclusive end and the original TeX, not Markdown-unescaped text."""
    assert match_inline_dollar(source, start, len(source)) == (start + len(content) + 2, content)


def test_exclusive_limit() -> None:
    """Neither the closer nor the character after it may be read past the parser range."""
    source = "[$x$2"
    assert match_inline_dollar(source, 1, 1) is None
    assert match_inline_dollar(source, 1, 3) is None
    assert match_inline_dollar(source, 1, 4) == (4, "x")
    assert match_inline_dollar(source, 1, 99) is None
    assert match_inline_dollar("$x$", 0, 99) == (3, "x")


@pytest.mark.parametrize(
    "price",
    ["1234", "1,000.00", ".50", "5 usd", "5\u00a0/mo", "5\u201310", r"10 - \$20", "5-10/mo"],
)
def test_amounts_units_and_ranges_are_literal(price: str) -> None:
    """Bare prices and full currency/rate units are not math."""
    source = f"${price}$"
    assert match_inline_dollar(source, 0, len(source)) is None


@pytest.mark.parametrize(
    "source",
    ["**$5-10/mo** —$", "***$5 USD**,$", "___$5__,$", "~~$5~~/$", r"\****$5*** +$"],
)
def test_completed_formatted_price_is_literal(source: str) -> None:
    """A completed price uses the same marker on both sides of the amount."""
    assert match_inline_dollar(source, source.index("$"), len(source)) is None


@pytest.mark.parametrize("punctuation", ["/", "(", "[", "{"])
def test_unfinished_rate_or_group_is_literal(punctuation: str) -> None:
    """A numeric price cannot pair with a dollar inside unfinished punctuation."""
    source = f"$5 + {punctuation}$"
    assert match_inline_dollar(source, 0, len(source)) is None
    escaped = f"5 + \\{punctuation}"
    assert match_inline_dollar(f"${escaped}$", 0, len(escaped) + 2) == (len(escaped) + 2, escaped)


@pytest.mark.parametrize("content", ["5 for 2", "5 in US", "5\u2009items", r"5 \{ items \}", "5 } items"])
def test_loose_prose_is_literal(content: str) -> None:
    """Count prose only outside actual (not escaped) TeX groups."""
    source = f"${content}$"
    assert match_inline_dollar(source, 0, len(source)) is None


@pytest.mark.parametrize(
    "content",
    [
        "1 - 2 = -1",
        "5-10/x",
        "2x + 3y",
        r"2 \int_0^1 x\, dx",
        r"2\, dx\, dy",
        r"2 \int_0^1 \int_0^1 xy\, dx\, dy",
        "1 + 2 xy",
        r"10 \text{{ sample words} in braces}",
        "2 sin(x) + log_2 x + abc^2",
    ],
)
def test_numeric_math_is_preserved(content: str) -> None:
    """Math can start with a price-shaped amount without being a currency span."""
    source = f"${content}$"
    assert match_inline_dollar(source, 0, len(source)) == (len(source), content)


@pytest.mark.parametrize(
    "source",
    ["*$2*(x+1)$*", "*$2* (x+1)$*", "*$2*3$*", "**$2*** +$", "****$2** +$", r"\**$2** +$"],
)
def test_emphasis_cannot_veto_multiplication_or_partial_runs(source: str) -> None:
    """Veto only full valid emphasis runs, not multiplication or escaped openers."""
    start, end = source.index("$"), source.rindex("$") + 1
    assert match_inline_dollar(source, start, len(source)) == (end, source[start + 1 : end - 1])


def test_long_whitespace_and_group_runs() -> None:
    """Price recognition and prose scanning stay linear on long non-price inputs."""
    content = "5-" + " " * 50_000 + "1" + ",000" * 10_000 + r" + \text{ some words }" * 2_000
    source = f"${content}$"
    start = process_time()
    assert match_inline_dollar(source, 0, len(source)) == (len(source), content)
    assert process_time() - start < 0.5
