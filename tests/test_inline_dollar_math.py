"""Unit tests for the inline dollar math matcher shared with MindRoom Chat."""

import pytest

from mindroom.matrix.inline_dollar_math import match_inline_dollar


@pytest.mark.parametrize(
    "content",
    [
        r"e^{i\pi}+1=0",
        "x^2",
        "2*x",
        "2_n",
        "2(a + b)",
        "2(ab + bc + ca)",
        "2sin(x)",
        "2 sin(x)",
        r"2 \sin x",
        r"2 \text{ meters}",
        "2_{x {loose words} more words}",
        "2 log_2 x",
        "2 sin^2 x",
        "2 e^x dx",
        "2 x^2 dx",
        "2 e^{-x} dx",
        r"2 e^{x\, + 1} dx",
        "2 x_i dx",
        r"2 \int_0^1 x\, dx",
        r"2 \int x\, dx = x^2 + C",
        r"2 \int x dx = x^2 + C",
        r"2 \times xy",
        r"2 xy \times 3",
        r"2 \sin x = 1",
        r"2 xy + {\pi}",
        r"2 \oint_C z^2\, dz",
        ".99x^2",
        "1 - 2 = -1",
        "5usd!",
        "1 + 2 = 3",
        "0 < x < 1",
        r"100\text{ USD}",
        r"2\sin(x)",
        r"2x\, dx + dy = 0",
        "2y dx + 3x dy = 0",
        r"2y \, dx + 3x \, dy = 0",
        r"2 x^2\, dx",
        "2 e^{x + 1} dx",
        r"2x \in ]0,\,1[",
        "1/2",
        "2x/y",
        "2 ~",
        "5-10/x",
        "5-10/x + 1",
        r"5-10/hr (x + 1)\, \times 3",
        r"5 + \(x",
        r"5 + \[x",
        "10 x + 5",
        "a + b",
        r"a \$ b",
        r"x\$",
        r"x\\",
        r"a \` b",
        r"5 \/",
        "5-\x8510",
    ],
)
def test_inline_dollar_match_preserves_math_content(content: str) -> None:
    """Valid math, including numeric-leading math, is captured without unescaping it."""
    source = f"${content}$"
    assert match_inline_dollar(source, 0, len(source)) == (len(source), content)


@pytest.mark.parametrize(
    "source",
    [
        "$5\u201310 per item$",
        "$5 (all in USD$)",
        "$5 (a (b) in US$)",
        "$5 (a \\) in US$)",
        "$5 [a in CA$]",
        "$1234$",
        "$1,000.00$",
        "$1.000,00$",
        "$.99$",
        "$.50$",
        "$5 USD$",
        "$5 dollars$",
        "$19.99/mo$",
        "$5-10$",
        "$5-10/mo$",
        "$5\u201310$",
        "$5-\ufeff10$",
        "$5-$10$",
        r"$5-\$10$",
        "$10 /$",
        "$10 ($)",
        "$10 [$]",
        "$10 {$}",
        "$10 [__CA$/unit__]",
        "$10 (~~USD$~~)",
        "$5, **$/unit**",
        "$5-10/seat (**CA$/seat**)",
        r"$5 \\/$",
        "$5/$",
        "$5+$10$",
        "$12.50 on `$HOME/app` and $4.00.",
        "$5 \u2014 CA$/unit",
        "$5 - CA$/unit",
        "$5:CA$/unit",
        "$5 to **$/unit**",
        "$5 on ($/unit)",
        "$5 on items/$",
        "$5 per item (**CA$**)",
        "$5 per item (US$)",
        "$5\u201310 (US$ equivalent).",
        "$5\u201310 (**US$** equivalent).",
        "$5 (USD$, approx).",
        "$5 (CA$\u00a0per seat).",
        "$5 (R$/unit)",
        "$5 \u2014 **A$/unit**",
        "$5 (C$)",
        "$5 ($)",
    ],
)
def test_inline_dollar_match_rejects_currency_like_spans(source: str) -> None:
    """Positive currency evidence leaves the candidate to regular Markdown parsing."""
    assert match_inline_dollar(source, 0, len(source)) is None


@pytest.mark.parametrize("marker", ["***", "___", "**", "__", "~~"])
@pytest.mark.parametrize("suffix", ["$", " [+3]/$", " (US$/month)", " +$)"])
def test_adjacent_formatted_price_cannot_open_math(marker: str, suffix: str) -> None:
    """A complete adjacent emphasis run keeps the price out of math."""
    source = f"{marker}$2{marker}{suffix}"
    assert match_inline_dollar(source, len(marker), len(source)) is None


@pytest.mark.parametrize(
    ("source", "start"),
    [
        ("The plan costs $5-10 per seat, quoted in US$.", 15),
        ("**Was $10, now $5** — US$ per seat.", 15),
        ("**Was $10, now $5** \u2013 US$", 15),
        ("**Price: $5** (all prices in US$ per seat).", 9),
        ("**Price: $5 USD** (all prices in US$ unless noted).", 9),
        ("Price: $5 — CA$/unit", 7),
        ("Price: $5 (US$/mo)", 7),
        ("Price: $5 — **CA$/unit**", 7),
        ("$5 [all in CA$, approx]", 0),
        ("$5 {all in CA$ per item}", 0),
        ("$5 \\\\times USD$/yr", 0),
        ("Cost is $10 ($HOME)", 8),
        ("Cost is $10 ($x$)", 8),
        ("$10 [$VAR]", 0),
        ("$10 {$VAR}", 0),
        ("$5-10\u00a0PER\u00a0seat, quoted in US$.", 0),
        ("$5\u00a0—\u00a0CA$ per seat", 0),
        ("Rates: $5\u201310 per seat (all prices in US$).", 7),
        ("Rates: $5-10 per seat (all prices in US$).", 7),
        ("**Was $10, now $5** — USD$ per seat.", 15),
        ("***$10** foo*$", 3),
        ("\\****$5** foo$", 5),
        ("**$5/month usd** then xy$", 2),
        ("**$5-10 DoLLaRs** then xy$", 2),
    ],
)
def test_formatted_price_and_regional_symbol_do_not_open_math(source: str, start: int) -> None:
    """Prices and detached regional symbols should remain plain text."""
    assert match_inline_dollar(source, start, len(source)) is None


@pytest.mark.parametrize(
    ("source", "start"),
    [
        ("**$\u0665** vs **$\u0661\u0660**", 2),
        ("\u0665$x$", 1),
        ("$x$\u0665", 0),
        ("\U0001d7d9$x$", 1),
        ("$x$\U0001d7d9", 0),
        ("$", 0),
        ("$\tx$", 0),
        ("$x\t$", 0),
        ("$\u00a0x$", 0),
        ("$x\u00a0$", 0),
        ("a$x^2$", 1),
        ("$$x$$", 0),
        ("$$x$", 1),
        ("$x$$", 0),
        (r"\$x^2$", 1),
        (r"\$5\$", 1),
        ("$x$2 + z$", 0),
        ("$a $+ c$", 0),
        ("$a `b` c$", 0),
        (r"$a \\`b` c$", 0),
        ("$a\nb$", 0),
        ("$a\rb$", 0),
        ("$a\\\nb$", 0),
        ("$a\\\rb$", 0),
    ],
)
def test_inline_dollar_match_stops_at_invalid_boundaries(source: str, start: int) -> None:
    """Invalid delimiters cannot be bypassed to reach a later dollar."""
    assert match_inline_dollar(source, start, len(source)) is None


def test_inline_dollar_match_respects_the_parser_range() -> None:
    """Do not read delimiters or their neighbors past the inline parser's limit."""
    source = r"\\$x^2$tail"
    assert match_inline_dollar(source, 2, 6) is None
    assert match_inline_dollar(source, 2, 7) == (7, "x^2")
    assert match_inline_dollar(source, -1, 7) is None
    assert match_inline_dollar(source, 7, 7) is None
    assert match_inline_dollar("$x$", 0, 99) == (3, "x")
    assert match_inline_dollar("[$x$2", 1, 4) == (4, "x")
    assert match_inline_dollar("[$x$2", 1, 5) is None


@pytest.mark.parametrize(
    ("source", "content"),
    [
        ("At $20 USD + 3\\,\\mathrm{USD}$ the total is higher.", "20 USD + 3\\,\\mathrm{USD}"),
        ("The $k_{i\\!+\\!1}$th element is zero.", "k_{i\\!+\\!1}"),
        ("The total is $2.5 \\times 10^6 USD$.", "2.5 \\times 10^6 USD"),
        ("$n$th", "n"),
        ("$2n$th", "2n"),
        ("$x$y", "x"),
        ("$5 in USD$.", "5 in USD"),
        ("$5 in USD$\u00a0per seat", "5 in USD"),
        ("$5\u201310=-5$", "5\u201310=-5"),
        ("$5\u201310 person-hours$", "5\u201310 person-hours"),
        ("$10 \\($HOME)", "10 \\("),
        ("*Compute $2* (3+4)=14$.*", "2* (3+4)=14"),
        ("*Evaluate $2* (x+1)$.*", "2* (x+1)"),
        ("*$2* (x+1)$*", "2* (x+1)"),
        ("The ratio is $.5/x$.", ".5/x"),
        ("$5/x$", "5/x"),
        ("$0.5/x$", "0.5/x"),
        ("$.50/x$", ".50/x"),
        ("$.5$", ".5"),
        ("($2 + CA$)", "2 + CA"),
        ("$2 + AR$ square units", "2 + AR"),
        ("$5 (all in USD$]", "5 (all in USD"),
        ("$1/n$", "1/n"),
        ("$5-10=-5$", "5-10=-5"),
        ("$2 + CA$", "2 + CA"),
        ("$5 (a) in US$)", "5 (a) in US"),
        ("$5 \\(all in USD$)", "5 \\(all in USD"),
        ("****$5** foo$", "5** foo"),
        ("\\*****$5** foo$", "5** foo"),
        ("**Label $5** foo$", "5** foo"),
        ("**$5 USDT** foo$", "5 USDT** foo"),
        ("*$2*(x+1)$*", "2*(x+1)"),
        ("*Compute $2*(3+4)=14$.*", "2*(3+4)=14"),
        ("_Binary: $1011_{2}$._", "1011_{2}"),
        ("_$2_{n}$_", "2_{n}"),
        ("$x$\u00b2", "x"),
        ("The rate is $2 + AB$/s.", "2 + AB"),
        ("$2 + BONUS$/s", "2 + BONUS"),
        ("$2 + AUSD$/s", "2 + AUSD"),
        ("$2 + xUS$/s", "2 + xUS"),
        ("$5:C$/s", "5:C"),
        ("$5 (**AB$** dollars)", "5 (**AB"),
        ("$5 (**US$**] equivalent)", "5 (**US"),
        ("$5 (C$ equivalent)", "5 (C"),
        ("*$2*3$*", "2*3"),
        ("**$2* (3)$**", "2* (3)"),
        ("*$2 * (3)$*", "2 * (3)"),
        ("(**foo**), $5**$", "5**"),
        ("**foo** $5**$", "5**"),
        ("foo_bar $5_$", "5_"),
        ("$10^6$/s", "10^6"),
        ("$2 + 2$/unit", "2 + 2"),
        ("$5 + C$/s", "5 + C"),
        ("$2x$/s", "2x"),
        ("$5 - C$/s", "5 - C"),
        ("$5 [$/", "5 ["),
        ("The total is $2.5 \\times 10^6\\, USD$/yr.", "2.5 \\times 10^6\\, USD"),
        ("$2 \\\\\\times USD$/yr", "2 \\\\\\times USD"),
        ("$2 + (1) + US$ square units", "2 + (1) + US"),
        ("$2 + \\(1 + US$ square units", "2 + \\(1 + US"),
        ("$5 [CA$)", "5 [CA"),
        ("$5 (****CA$/unit", "5 (****CA"),
        (r"$5 \(CA$/unit", r"5 \(CA"),
        ("$2x [$", "2x ["),
        ("$2x {$", "2x {"),
        ("$5 — **CA$", "5 — **CA"),
    ],
)
def test_inline_dollar_match_keeps_math_near_formatting_and_units(source: str, content: str) -> None:
    """Price recognition does not absorb unrelated Markdown context or units after math."""
    start = source.index("$")
    assert match_inline_dollar(source, start, len(source)) == (start + len(content) + 2, content)


def test_closing_currency_symbol_respects_the_parser_range() -> None:
    """A closing currency symbol only uses suffixes inside the exclusive limit."""
    source = "$5 — **CA$/unit**"
    end = source.index("/")
    assert match_inline_dollar(source, 0, end + 1) == (end, "5 — **CA")
    assert match_inline_dollar(source, 0, end + 2) is None

    source = "$5 (**CA$**)"
    end = source.index("$", 1) + 1
    assert match_inline_dollar(source, 0, end + 2) == (end, "5 (**CA")
    assert match_inline_dollar(source, 0, end + 3) is None


def test_bracketed_region_prose_must_start_inside_the_parser_range() -> None:
    """Only a boundary after the complete marker establishes a regional currency symbol."""
    source = "$5 (**US$** equivalent)"
    end = source.index("$", 1) + 1
    assert match_inline_dollar(source, 0, end + 2) == (end, "5 (**US")
    assert match_inline_dollar(source, 0, end + 3) is None


def test_regional_currency_suffix_is_limited_by_the_parser_range() -> None:
    """A bracket after a code is only evidence when it is inside the limit."""
    source = "$5 (all in US$)"
    end = source.index("$", 1) + 1
    assert match_inline_dollar(source, 0, end) == (end, "5 (all in US")
    assert match_inline_dollar(source, 0, end + 1) is None


@pytest.mark.parametrize("content", ["5 — US", "5 \u2013 USD"])
def test_prose_dash_currency_suffix_respects_the_parser_range(content: str) -> None:
    """A detached currency code can end the range but cannot open parentheses."""
    source = f"${content}$(x)"
    end = len(content) + 2
    assert match_inline_dollar(source, 0, end) is None
    assert match_inline_dollar(source, 0, end + 1) == (end, content)


def test_bracketed_dollar_only_checks_letters_inside_the_parser_range() -> None:
    """The unseen shell variable cannot veto the candidate."""
    source = "$10 ($HOME)"
    end = source.index("H")
    assert match_inline_dollar(source, 0, end) == (end, "10 (")
    assert match_inline_dollar(source, 0, end + 1) is None


@pytest.mark.parametrize("source", ["Rate: $/unit; see ($x$).", "Rate: $/unit,$x$"])
def test_rate_symbol_does_not_consume_inline_math(source: str) -> None:
    """Only the formula, not the preceding price-per-unit symbol, is math."""
    math_start = source.index("$x$")
    assert match_inline_dollar(source, source.index("$"), math_start + 1) is None
    assert match_inline_dollar(source, source.index("$"), len(source)) is None
    assert match_inline_dollar(source, math_start, math_start + 2) is None
    assert match_inline_dollar(source, math_start, math_start + 3) == (math_start + 3, "x")


def test_parenthesized_regional_prose_respects_the_parser_range() -> None:
    """Only an in-range separator after the regional symbol vetoes the candidate."""
    source = "**Price: $5** (all prices in US$ per seat)."
    start = source.index("$")
    end = source.index("$", start + 1) + 1
    assert match_inline_dollar(source, start, end) == (end, "5** (all prices in US")
    assert match_inline_dollar(source, start, end + 1) is None
