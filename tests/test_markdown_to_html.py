"""Tests for markdown_to_html() after the markdown-it-py migration."""

from __future__ import annotations

import pytest

from mindroom.matrix.inline_dollar_math import match_inline_dollar
from mindroom.matrix.message_builder import markdown_to_html
from mindroom.tool_system.events import ensure_visible_tool_marker_spacing
from tests.cpu_budget_helpers import cpu_budget

# --- Core bug fix: tables without blank lines ---


def test_table_without_preceding_blank_line() -> None:
    """Tables must parse even without a blank line before them."""
    html = markdown_to_html("Some text\n| A | B |\n| --- | --- |\n| 1 | 2 |")
    assert "<table>" in html
    assert "<td>1</td>" in html
    assert "| A |" not in html  # no raw pipe characters


def test_table_with_preceding_blank_line() -> None:
    """Tables with a blank line before them still work."""
    html = markdown_to_html("Some text\n\n| A | B |\n| --- | --- |\n| 1 | 2 |")
    assert "<table>" in html
    assert "<td>1</td>" in html


def test_multiple_tables() -> None:
    """Multiple tables separated by text both render."""
    md = "| A |\n| - |\n| 1 |\n\nText\n| B |\n| - |\n| 2 |"
    html = markdown_to_html(md)
    assert html.count("<table>") == 2


def test_table_after_heading() -> None:
    """Table immediately after a heading renders correctly."""
    html = markdown_to_html("## Results\n| K | V |\n| - | - |\n| a | b |")
    assert "<table>" in html
    assert "<h2>" in html


def test_quoted_table_renders_at_every_streamed_prefix() -> None:
    """A streamed quoted table cut off on a bare quote marker renders instead of raising IndexError."""
    quoted_table = "> | A | B |\n> | - | - |\n> | 1 | 2 |\n>\n> after"
    for end in range(1, len(quoted_table) + 1):
        assert markdown_to_html(quoted_table[:end]).startswith("<blockquote>")
    html = markdown_to_html("> | A | B |\n> | - | - |\n> | 1 | 2 |\n>")
    assert "<td>1</td>" in html
    assert html.endswith("</table>\n</blockquote>\n")


# --- nl2br replacement (breaks: True) ---


def test_newlines_become_br_in_paragraphs() -> None:
    """Single newlines inside paragraphs produce <br> tags."""
    html = markdown_to_html("Line 1\nLine 2\nLine 3")
    assert "<br" in html


def test_double_newline_creates_paragraphs() -> None:
    """Double newlines create separate paragraphs."""
    html = markdown_to_html("Para 1\n\nPara 2")
    assert html.count("<p>") == 2


# --- Fenced code blocks ---


def test_fenced_code_with_language() -> None:
    """Fenced code with a language tag gets Pygments highlighting."""
    html = markdown_to_html("```python\nprint('hi')\n```")
    assert "<pre>" in html
    assert "<code" in html
    # Pygments produces inline-style spans
    assert "style=" in html


def test_fenced_code_without_language() -> None:
    """Fenced code without a language tag renders as plain code."""
    html = markdown_to_html("```\nplain code\n```")
    assert "<pre>" in html
    assert "<code>" in html
    assert "plain code" in html


def test_fenced_code_unknown_language() -> None:
    """Unknown language falls back to plain escaped code."""
    html = markdown_to_html("```nosuchlang\nfoo\n```")
    assert "<pre>" in html
    assert "<code" in html
    assert "foo" in html


def test_tilde_fenced_code_does_not_double_escape_html() -> None:
    """Tilde-fenced code should preserve literal tags without double-escaping."""
    html = markdown_to_html("~~~\n<tool>test</tool>\n~~~")
    assert "<pre>" in html
    assert "<code>" in html
    assert "&lt;tool&gt;test&lt;/tool&gt;" in html
    assert "&amp;lt;tool&amp;gt;" not in html


def test_unclosed_fenced_code_is_not_mangled() -> None:
    """Unclosed fences should still preserve the remaining content as code."""
    html = markdown_to_html("```python\n<tool>code\nmore code")
    assert "<pre>" in html
    assert "<code" in html
    assert "tool" in html
    assert "code" in html
    assert "&amp;lt;tool&amp;gt;" not in html


# --- Inline formatting ---


def test_bold() -> None:
    """Bold markdown renders as <strong>."""
    assert "<strong>bold</strong>" in markdown_to_html("**bold**")


def test_italic() -> None:
    """Italic markdown renders as <em>."""
    assert "<em>italic</em>" in markdown_to_html("*italic*")


def test_strikethrough() -> None:
    """Strikethrough markdown renders as <s>."""
    assert "<s>strike</s>" in markdown_to_html("~~strike~~")


def test_inline_code() -> None:
    """Backtick-delimited text renders as <code>."""
    assert "<code>code</code>" in markdown_to_html("`code`")


def test_inline_code_escapes_html_without_double_escaping() -> None:
    """Pre-escaping must not corrupt literal tags inside inline code spans."""
    html = markdown_to_html("`<tool>`")
    assert "<code>&lt;tool&gt;</code>" in html
    assert "&amp;lt;tool&amp;gt;" not in html


def test_inline_math_preserves_latex_escapes() -> None:
    """Inline math content should survive markdown parsing verbatim."""
    html = markdown_to_html(r"$\text{previous\_speaker}$")
    assert r"$\text{previous\_speaker}$" in html
    assert r"$\text{previous_speaker}$" not in html


def test_display_math_preserves_latex_escapes() -> None:
    """Display math blocks should preserve escaped underscores."""
    html = markdown_to_html("$$\n\\text{previous\\_speaker} = \\text{Latone}\n$$")
    assert "$$\n\\text{previous\\_speaker} = \\text{Latone}\n$$" in html
    assert r"\text{previous_speaker}" not in html


def test_mixed_markdown_around_math_preserves_formatting() -> None:
    """Normal markdown should still render around protected math spans."""
    html = markdown_to_html(
        "Paragraph text with **bold text**, `inline_code`, and "
        r"$\text{previous\_speaker}$"
        "\n- bullet item",
    )
    assert "<strong>bold text</strong>" in html
    assert "<code>inline_code</code>" in html
    assert r"$\text{previous\_speaker}$" in html
    assert "<ul>" in html
    assert "<li>bullet item</li>" in html


def test_code_spans_containing_dollar_delimiters_remain_untouched() -> None:
    """Math protection must not rewrite code spans."""
    html = markdown_to_html(r"`$\text{previous\_speaker}$`")
    assert r"<code>$\text{previous\_speaker}$</code>" in html


def test_non_math_markdown_escaping_behavior_is_unchanged() -> None:
    """Escapes outside math should keep current markdown semantics."""
    html = markdown_to_html(r"outside \_ math")
    assert "<p>outside _ math</p>" in html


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
        "$1234$",
        "$1,000.00$",
        "$1.000,00$",
        "$.99$",
        "$.50$",
        "$5 USD$",
        "$5usd!$",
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
        "$10 (~~ABC$~~)",
        "$5, **$/unit**",
        "$5-10/seat (**CA$/seat**)",
        r"$5 \\/$",
        "$5/$",
        "$5+$10$",
        "$12.50 on `$HOME/app` and $4.00.",
        "$5 \u2014 CA$/unit",
        "$5 - CA$/unit",
        "$5:C$/unit",
        "$5 to **$/unit**",
        "$5 on ($/unit)",
        "$5 on items/$",
        "$5 per item (**CA$**)",
        "$5 per item (US$)",
        "$5 ($)",
    ],
)
def test_inline_dollar_match_rejects_currency_like_spans(source: str) -> None:
    """Positive currency evidence leaves the candidate to regular Markdown parsing."""
    assert match_inline_dollar(source, 0, len(source)) is None


@pytest.mark.parametrize(
    ("source", "start"),
    [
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
        ("$a$b + c$", 0),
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


@pytest.mark.parametrize(
    ("source", "content"),
    [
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


@pytest.mark.parametrize("price", ["$5", "$5/mo", "$5/month", "$5/unit"])
@pytest.mark.parametrize(
    ("marker", "tag"),
    [("**", "strong"), ("__", "strong"), ("~~", "s"), ("*", "em"), ("_", "em")],
)
def test_completed_formatted_price_cannot_open_math(price: str, marker: str, tag: str) -> None:
    """A formatted price followed by a non-math dollar keeps its formatting."""
    assert markdown_to_html(f"{marker}{price}{marker} +$)") == f"<p><{tag}>{price}</{tag}> +$)</p>\n"


@pytest.mark.parametrize(
    ("source", "html"),
    [
        ("*$2*3$*", "<p><em>$2*3$</em></p>\n"),
        ("***$5*2$***", "<p><em><strong>$5*2$</strong></em></p>\n"),
        ("***$5*** (US$/hr)", "<p><em><strong>$5</strong></em> (US$/hr)</p>\n"),
        ("___$5___ (US$/hr)", "<p><em><strong>$5</strong></em> (US$/hr)</p>\n"),
        ("Seats cost $5-10/seat (**CA$/seat**).", "<p>Seats cost $5-10/seat (<strong>CA$/seat</strong>).</p>\n"),
        ("Rates: $5/seat (**US$/seat**).", "<p>Rates: $5/seat (<strong>US$/seat</strong>).</p>\n"),
        ("Cost $5 (**US$**) only.", "<p>Cost $5 (<strong>US$</strong>) only.</p>\n"),
        (r"\$5\$ and $a \$ b$", "<p>$5$ and $a \\$ b$</p>\n"),
        ("[math $a ] b$](https://example.org)", '<p><a href="https://example.org">math $a ] b$</a></p>\n'),
        ("Text $$x$$\n\n$$\nx^2\n$$", "<p>Text $$x$$</p>\n<div>$$\nx^2\n$$</div>\n"),
        ("**Lunch:** ($$), **Dinner:** ($$).", "<p><strong>Lunch:</strong> ($$), <strong>Dinner:</strong> ($$).</p>\n"),
        (
            "**Lunch:** ($$), **Dinner:** $40 ($$).",
            "<p><strong>Lunch:</strong> ($$), <strong>Dinner:</strong> $40 ($$).</p>\n",
        ),
    ],
)
def test_dollar_math_preserves_wire_format_inside_markdown(source: str, html: str) -> None:
    """Preserve math and escapes alongside Markdown, including link-label lookahead and display math."""
    assert markdown_to_html(source) == html


# --- Links, images, lists, blockquotes ---


def test_link() -> None:
    """Markdown links render as <a> tags."""
    html = markdown_to_html("[text](http://example.com)")
    assert '<a href="http://example.com">text</a>' in html


def test_image() -> None:
    """Markdown images render as <img> tags."""
    html = markdown_to_html("![alt](http://example.com/img.png)")
    assert "<img" in html
    assert 'alt="alt"' in html


def test_unordered_list() -> None:
    """Dash-prefixed items render as <ul>/<li>."""
    html = markdown_to_html("- a\n- b")
    assert "<ul>" in html
    assert "<li>" in html


def test_ordered_list() -> None:
    """Numbered items render as <ol>."""
    html = markdown_to_html("1. a\n2. b")
    assert "<ol>" in html


def test_blockquote() -> None:
    """Lines prefixed with > render as <blockquote>."""
    html = markdown_to_html("> quoted")
    assert "<blockquote>" in html


# --- HTML tag handling ---


def test_unsupported_tags_escaped() -> None:
    """Unknown HTML tags get entity-escaped."""
    html = markdown_to_html("<tool>content</tool>")
    assert "&lt;tool&gt;" in html
    assert "<tool>" not in html


@pytest.mark.parametrize(
    ("md", "html"),
    [
        ("Before <!-- <title --> **after**", "<p>Before &lt;!-- &lt;title --&gt; <strong>after</strong></p>\n"),
        (
            'See <img src="mxc://example.org/image" alt="<title excerpt"> then **bold**',
            '<p>See <img src="mxc://example.org/image" alt="&lt;title excerpt"> then <strong>bold</strong></p>\n',
        ),
        (
            """<p><img 1=2 src="mxc://example.org/image" alt="<title name='&amp;'>"></p>""",
            '<p><img src="mxc://example.org/image" alt="&lt;title name=&#x27;&amp;&#x27;&gt;"></p>',
        ),
    ],
    ids=["comment", "quoted-attribute", "attribute-markdown-it-rejects"],
)
def test_a_raw_text_tag_name_inside_other_html_is_not_a_tag(md: str, html: str) -> None:
    """A ``<title`` inside a comment or a quoted attribute value is left to the sanitizer, as on main."""
    assert markdown_to_html(md) == html


def test_unterminated_processing_instructions_render_as_on_main() -> None:
    """Many unterminated processing instructions in block HTML stay escaped text."""
    assert markdown_to_html("<p>" + "<? note " * 4000 + "</p>") == "<p>" + "&lt;? note " * 4000 + "&lt;/p&gt;"


def test_tag_followed_by_long_whitespace_renders_within_a_cpu_budget() -> None:
    """A line opening a tag and trailing off into whitespace classifies in linear time."""
    for line in ("<a" + " " * 1_000, "<a" + " " * 60_000, "<a" + " " * 60_000 + "x"):
        with cpu_budget(0.5):
            html = markdown_to_html(f"Title\n\n{line}\n<custom   x>\n")
        assert "&lt;a" in html
        assert "&lt;custom   x&gt;" in html


def test_many_tag_openers_before_a_closing_bracket_render_within_a_cpu_budget() -> None:
    """Tag openers closed by a later ``>`` on the same line are classified in linear time."""
    openers = "<a" * 32_000
    for text, expected in (
        (f"<div {openers}>x", "<div>x"),
        (f'hello <span title="{openers}">x</span>', "<p>hello <span>x</span></p>\n"),
    ):
        with cpu_budget(0.5):
            html = markdown_to_html(text)
        assert html == expected


def test_supported_tags_pass_through() -> None:
    """Known Matrix tags are preserved."""
    html = markdown_to_html("<code>example</code>")
    assert "<code>example</code>" in html


def test_matrix_specific_attributes_are_preserved() -> None:
    """Matrix-safe attributes and URL schemes should survive sanitization."""
    html = markdown_to_html(
        '<font data-mx-color="#00ff00">ok</font>'
        '<img src="mxc://matrix.org/abc123" alt="img">'
        '<span data-mx-bg-color="#001122" data-mx-color="#00ff00" data-mx-spoiler="reason" data-mx-maths="x^2">ok</span>'
        '<ol start="3"><li>third</li></ol>',
    )
    assert 'data-mx-color="#00ff00"' in html
    assert 'src="mxc://matrix.org/abc123"' in html
    assert 'data-mx-bg-color="#001122"' in html
    assert 'data-mx-spoiler="reason"' in html
    assert 'data-mx-maths="x^2"' in html
    assert '<ol start="3">' in html


def test_class_is_restricted_to_code_and_pre() -> None:
    """Only code/pre should retain class attributes."""
    html = markdown_to_html(
        '<span class="spoiler">secret</span><pre class="language-python"><code class="language-python">x=1</code></pre>',
    )
    assert "<span>secret</span>" in html
    assert '<pre class="language-python">' in html
    assert '<code class="language-python">x=1</code>' in html


def test_unterminated_supported_tag_fragment_is_preserved_as_text() -> None:
    """Malformed supported tag fragments should not disappear."""
    html = markdown_to_html('<div class="x"')
    assert html
    assert "&lt;div class=" in html
    assert '<div class="x"' not in html


def test_mixed_known_unknown_tags() -> None:
    """Known and unknown tags in the same input are handled correctly."""
    html = markdown_to_html("<code>ok</code>\n<search>query</search>")
    assert "<code>ok</code>" in html
    assert "&lt;search&gt;" in html


# --- HTML block interaction (review findings 1 & 2) ---


def test_supported_block_html_followed_by_markdown() -> None:
    """Markdown after a supported block-level tag must still be parsed."""
    html = markdown_to_html("<div>ok</div>\n**bold**")
    assert "<strong>bold</strong>" in html
    assert "<div>ok</div>" in html
    assert "<p><div>" not in html


def test_supported_block_html_followed_by_markdown_with_crlf() -> None:
    """CRLF line endings should not break supported block HTML handling."""
    html = markdown_to_html("<div>ok</div>\r\n**bold**")
    assert "<div>ok</div>" in html
    assert "<strong>bold</strong>" in html


def test_supported_block_html_followed_by_indented_markdown() -> None:
    """Indented markdown after block HTML should still be parsed."""
    html = markdown_to_html("<div>ok</div>\n  **bold**")
    assert "<div>ok</div>" in html
    assert "<strong>bold</strong>" in html


def test_unsupported_block_html_followed_by_markdown() -> None:
    """Markdown after an unsupported block-level tag must still be parsed."""
    html = markdown_to_html("<search>q</search>\n**bold**")
    assert "<strong>bold</strong>" in html
    assert "&lt;search&gt;" in html
    assert "<search>" not in html


def test_void_block_html_followed_by_markdown() -> None:
    """Void block tags should also get the CommonMark boundary fix."""
    html = markdown_to_html("<hr>\n**bold**")
    assert "<hr>" in html
    assert "<strong>bold</strong>" in html


def test_fenced_code_is_not_rewritten_by_html_preprocessing() -> None:
    """Fence contents should not pick up escaping or boundary rewrites."""
    html = markdown_to_html("```\n<tool>\n</div>\n**bold**\n```")
    assert "<pre>" in html
    assert "&lt;tool&gt;" in html
    assert "&lt;/div&gt;\n**bold**" in html
    assert "&amp;lt;tool&amp;gt;" not in html
    assert "\n\n**bold**" not in html
    assert "<strong>bold</strong>" not in html


def test_indented_code_block_is_not_rewritten_by_html_preprocessing() -> None:
    """Indented code blocks should not be altered by prose-only preprocessing."""
    html = markdown_to_html("    <tool>\n    </div>\n    **bold**")
    assert "<pre><code>" in html
    assert "&lt;tool&gt;" in html
    assert "&lt;/div&gt;" in html
    assert "**bold**" in html
    assert "&amp;lt;tool&amp;gt;" not in html
    assert "<strong>bold</strong>" not in html


def test_block_html_before_fenced_code_keeps_the_fence() -> None:
    """Supported block HTML should not swallow a following fenced code block."""
    html = markdown_to_html("<div>ok</div>\n```\n<tool>\n```")
    assert "<div>ok</div>" in html
    assert "<pre>" in html
    assert "&lt;tool&gt;" in html


def test_unsafe_raw_html_attributes_are_stripped() -> None:
    """Supported tags keep only safe attributes after sanitization."""
    html = markdown_to_html(
        '<a href="javascript:alert(1)" onclick="alert(1)">click</a>\n'
        '<img src="javascript:alert(1)" onerror="alert(1)" alt="safe">',
    )
    assert "<a>click</a>" in html
    assert 'href="javascript:alert(1)"' not in html
    assert "onclick=" not in html
    assert "<img" not in html
    assert "⚠️ Image not sent: safe (no uploaded file)" in html
    assert "javascript:" not in html
    assert "onerror=" not in html


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        ("[open](obsidian://open?vault=notes)", '<p><a href="obsidian://open?vault=notes">open</a></p>\n'),
        (
            "[open](readdlespark://bl=QTpqb2huQGV4YW1wbGUuY29tO0lEOjxhYmNAeC5jb20+)",
            '<p><a href="readdlespark://bl=QTpqb2huQGV4YW1wbGUuY29tO0lEOjxhYmNAeC5jb20+">open</a></p>\n',
        ),
        ("[open](OBSIDIAN://open)", '<p><a href="OBSIDIAN://open">open</a></p>\n'),
        ('<a href="&#111;bsidian://open">open</a>', '<p><a href="obsidian://open">open</a></p>\n'),
        ('<a href=" readdlespark://bl=abc ">open</a>', '<p><a href="readdlespark://bl=abc">open</a></p>\n'),
    ],
)
def test_app_links_keep_their_href(markdown: str, expected: str) -> None:
    """Links to the apps MindRoom Chat opens by default stay clickable."""
    assert markdown_to_html(markdown) == expected


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        ("[open](someapp://x)", "<p><a>open</a></p>\n"),
        ("![x](readdlespark://bl=abc)", "<p>⚠️ Image not sent: x (no uploaded file)</p>\n"),
        ('<img src="obsidian://open" alt="x">', "⚠️ Image not sent: x (no uploaded file)"),
    ],
)
def test_other_app_urls_are_dropped(markdown: str, expected: str) -> None:
    """Unknown schemes lose their link, and an app-scheme image becomes a note."""
    assert markdown_to_html(markdown) == expected


def test_data_uri_attributes_are_stripped() -> None:
    """Dangerous data: URIs should be removed from otherwise allowed tags."""
    html = markdown_to_html('<a href="data:text/html,<script>alert(1)</script>">click</a>')
    assert "<a>click</a>" in html
    assert 'href="data:' not in html


def test_malformed_ipv6_url_attribute_is_dropped_without_crashing() -> None:
    """A URL with an unbalanced IPv6 bracket must not abort the whole render (ISSUE-230)."""
    html = markdown_to_html('<a href="http://[">x</a>\n<img src="http://[" alt="safe">')
    assert "<a>x</a>" in html
    assert 'href="http://["' not in html
    assert "⚠️ Image not sent: safe (no uploaded file)" in html
    assert "<img" not in html


@pytest.mark.parametrize(
    ("raw_html", "expected_fragment", "forbidden_fragment"),
    [
        ('<span style="color: red">ok</span>', 'style="color: red"', None),
        ('<span style="width: expression(alert(1))">ok</span>', "<span>ok</span>", "expression"),
        ('<span style="background: url(javascript:alert(1))">ok</span>', "<span>ok</span>", "url("),
        ('<span style="color: red; width: expression(x)">ok</span>', 'style="color: red"', "expression"),
        ('<span style="position: absolute">ok</span>', "<span>ok</span>", 'style="position: absolute"'),
    ],
    ids=[
        "style-allowed",
        "style-expression-blocked",
        "style-url-blocked",
        "style-multi-declaration-filtered",
        "style-unknown-property-dropped",
    ],
)
def test_style_sanitization(raw_html: str, expected_fragment: str, forbidden_fragment: str | None) -> None:
    """Only safe CSS properties and values should survive sanitization."""
    html = markdown_to_html(raw_html)
    assert expected_fragment in html
    if forbidden_fragment is not None:
        assert forbidden_fragment not in html


def test_html_comments_are_escaped() -> None:
    """HTML comments should survive only as visible escaped text."""
    html = markdown_to_html("<!-- secret -->")
    assert "&lt;!-- secret --&gt;" in html
    assert "<!-- secret -->" not in html


def test_malformed_html_comment_does_not_swallow_following_markdown() -> None:
    """Unclosed comment openers should be escaped before markdown parsing."""
    html = markdown_to_html("<!-- secret\n**bold**")
    assert "&lt;!-- secret" in html
    assert "<strong>bold</strong>" in html


def test_cdata_is_escaped() -> None:
    """CDATA-like declarations should survive only as literal text."""
    html = markdown_to_html("<![CDATA[secret]]>")
    assert "&lt;![CDATA[secret]]&gt;" in html


def test_entities_are_not_double_escaped() -> None:
    """Plain text entities should be escaped exactly once."""
    html = markdown_to_html("Tom & Jerry say 5 < 10")
    assert "&amp;" in html
    assert "&lt;" in html
    assert "&amp;amp;" not in html


def test_xhtml_self_closing_br_is_normalized() -> None:
    """Self-closing inline HTML tags should render as Matrix-safe HTML."""
    html = markdown_to_html("<br/>text")
    assert "<br>" in html
    assert "<br/>" not in html


def test_entity_encoded_javascript_scheme_is_stripped() -> None:
    """URL sanitization should decode entities before rejecting schemes."""
    html = markdown_to_html('<a href="&#106;avascript:alert(1)">click</a>')
    assert "<a>click</a>" in html
    assert "javascript" not in html


# --- Edge cases from real agent output ---


def test_tool_marker_emoji_code_span() -> None:
    """V2 tool markers with emoji and backtick code spans render correctly."""
    html = markdown_to_html("\n\n\U0001f527 `search_web` [1] \u23f3\n")
    assert "<code>search_web</code>" in html
    assert "\U0001f527" in html


def test_tool_marker_followed_by_thematic_break_does_not_render_as_setext_heading() -> None:
    """ISSUE-195: tool placeholder + `---` must render as <p>+<hr>, NOT <h2>."""
    html = markdown_to_html(ensure_visible_tool_marker_spacing("🔧 `tool` [1]\n---\n"))
    assert "<p>🔧 <code>tool</code> [1]</p>" in html
    assert "<hr>" in html
    assert "<h2>" not in html


def test_setext_h1_is_preserved_for_normal_markdown() -> None:
    """Normal CommonMark setext h1 syntax should keep rendering as a heading."""
    html = markdown_to_html("Heading\n===\n")
    assert "<h1>Heading</h1>" in html


def test_setext_h2_is_preserved_for_normal_markdown() -> None:
    """Normal CommonMark setext h2 syntax should keep rendering as a heading."""
    html = markdown_to_html("Heading\n---\n")
    assert "<h2>Heading</h2>" in html


@pytest.mark.parametrize(
    ("md", "forbidden_markers", "required_html"),
    [
        ("**bold** and *italic*", ("**bold**", "*italic*"), "<strong>bold</strong>"),
        ("text\n| H |\n| - |\n| v |", ("| H |",), "<table>"),
        ("```python\nx=1\n```", ("```python", "```"), "<pre>"),
        ("~~~\nx=1\n~~~", ("~~~",), "<pre>"),
        ("## Heading", ("## Heading",), "<h2>"),
        ("- item", ("- item",), "<ul>"),
        ("> quote\n\ntext", ("> quote",), "<blockquote>"),
    ],
    ids=["inline", "table-no-blank", "code", "tilde-code", "heading", "list", "blockquote"],
)
def test_no_raw_markdown_leaks(md: str, forbidden_markers: tuple[str, ...], required_html: str) -> None:
    """Rendered HTML should never contain raw markdown delimiters in output."""
    html = markdown_to_html(md)
    for marker in forbidden_markers:
        assert marker not in html
    assert required_html in html


def test_mxc_image_source_is_preserved() -> None:
    """Inline Matrix images survive markdown rendering and HTML sanitization."""
    html = markdown_to_html("![cat](mxc://hs/abc)")
    assert '<img src="mxc://hs/abc"' in html
    assert 'alt="cat"' in html
