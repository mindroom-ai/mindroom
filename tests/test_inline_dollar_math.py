"""Unit tests for the inline dollar math matcher shared with MindRoom Chat."""

import pytest

from mindroom.matrix.inline_dollar_math import match_inline_dollar
from tests.cpu_budget_helpers import cpu_budget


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
        (r"\\$$p_0$", 3),
        ("$$p_0$$", 0),
        ("$$p_0$$", 1),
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
        (r"\$$p_0$", 2, "p_0"),
        (r"\\\$$p_0$", 4, "p_0"),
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
    [
        "Rates from **$5\u201310 per seat**\u2014$/unit.",
        "Tickets are $5\u201310; members pay ||$.50||.",
        "Tickets are $5\u201310 ([$/seat calculator](https://example.org)).",
        "$1 - 2 = -1$",
        "$10 - 5 = 5$",
        "$5-10/x$",
    ],
)
def test_range_prefix_vetoes_even_with_trailing_content(source: str) -> None:
    """Match Chat's policy that a numeric range prefix is enough to veto math."""
    assert match_inline_dollar(source, source.index("$"), len(source)) is None


@pytest.mark.parametrize("amount", ["5", "5\u201310"])
def test_currency_word_does_not_pair_with_a_later_rate(amount: str) -> None:
    """A currency word after an amount or range can be followed by prose."""
    source = f"It costs ${amount} USD; rate in **$/unit**."
    assert match_inline_dollar(source, source.index("$"), len(source)) is None


@pytest.mark.parametrize(
    ("source", "following_math"),
    [
        ("It costs $5-10 per seat; rate in **$/unit**.", None),
        ("Tickets are $15\u201325 each; see **$/seat** pricing.", None),
        ("Plans run $10-20/mo, i.e. **$/month**.", None),
        ("Budget $5-10k per month; rate **$/unit**.", None),
        (r"Price is $5 and **$\frac{1}{2}$**", r"\frac{1}{2}"),
        (r"Price is $5 and *$\pi$*", r"\pi"),
        ('Price is $5 and "$/unit"', None),
    ],
)
def test_price_does_not_consume_dollar_after_inline_opener(source: str, following_math: str | None) -> None:
    """A later dollar after a formatting or quote opener must not close a price."""
    start = source.index("$")
    assert match_inline_dollar(source, start, len(source)) is None
    if following_math is not None:
        next_start = source.index("$", start + 1)
        assert match_inline_dollar(source, next_start, len(source)) == (
            next_start + len(following_math) + 2,
            following_math,
        )


@pytest.mark.parametrize(
    "source",
    ["**$5/mo** —$", "***$5 USD**,$", "___$5__,$", "~~$5~~/$", r"\****$5*** +$"],
)
def test_completed_formatted_price_is_literal(source: str) -> None:
    """A completed price uses the same marker on both sides of the amount."""
    assert match_inline_dollar(source, source.index("$"), len(source)) is None


@pytest.mark.parametrize("punctuation", ["/", "(", "{"])
def test_unfinished_rate_or_group_is_literal(punctuation: str) -> None:
    """A numeric price cannot pair with a dollar inside unfinished punctuation."""
    source = f"$5 + {punctuation}$"
    assert match_inline_dollar(source, 0, len(source)) is None
    escaped = f"5 + \\{punctuation}"
    assert match_inline_dollar(f"${escaped}$", 0, len(escaped) + 2) == (len(escaped) + 2, escaped)


@pytest.mark.parametrize(
    "source",
    ["**Tickets: $15\u201325** (US$).", "Budget: **up to $5** (US$/seat).", "$5 in US$", "$5 (CAD$)"],
)
def test_regional_dollar_does_not_close_math(source: str) -> None:
    """A regional currency prefix can introduce a dollar sign, not a closer."""
    assert match_inline_dollar(source, source.index("$"), len(source)) is None


@pytest.mark.parametrize("space", [" ", "\u00a0"])
def test_whitespace_before_left_bracket_keeps_currency_literal(space: str) -> None:
    """A detached opening bracket can introduce another dollar, unlike an interval endpoint."""
    source = f"$5{space}[$/unit]"
    assert match_inline_dollar(source, 0, len(source)) is None


@pytest.mark.parametrize(
    "content",
    [
        "x - 2 = -1",
        "(1 - 2) = -1",
        "1 + 2 = 3",
        "2^*",
        "1 + x^*",
        "2 * 3",
        '10"',
        "10'",
        r"1 + \*",
        r"0 \to \ast",
        "1/xy + 1",
        r"5\text{ USD}",
        "2x + 3y",
        r"2 \int_0^1 x\, dx",
        r"2\, dx\, dy",
        r"2 \int_0^1 \int_0^1 xy\, dx\, dy",
        "1 + 2 xy",
        r"10 \text{{ sample words} in braces}",
        r"2(ab + bc + ca)\,\mathrm{cm}^2",
        r"1 \le xyz \le 8",
        "1 ft = 30.48 cm",
        r"2 \cdot AB \cdot CD",
        "2 sin x",
        r"2x \in ]0,\,1[",
        r"2 \in \left[0;\,3\right[",
        "2 + us",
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
    """Price recognition stays linear when a grouped amount is not a range."""
    content = "1" + ",000" * 10_000 + " -" + " " * 50_000 + r"\text{ some words }" * 2_000
    source = f"${content}$"
    with cpu_budget(0.5):
        assert match_inline_dollar(source, 0, len(source)) == (len(source), content)
