"""Tests for interactive response parsing and Matrix reaction buttons."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from structlog.testing import capture_logs

from mindroom import interactive
from mindroom.ai_policy import agent_ai_policy_scope, team_ai_policy_scope
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.interactive_models import InteractiveSelection, interactive_prompt_from_content
from mindroom.llm.request_context import bind_logging_config
from mindroom.matrix.message_builder import markdown_to_html
from mindroom.tool_system.runtime_context import live_config_context
from tests.cpu_budget_helpers import cpu_budget
from tests.runtime_fixture_helpers import make_matrix_client_mock


@pytest.mark.parametrize("case", ["permitted", "default", "veto", "team", "unknown", "unpublished", "unavailable"])
def test_interactive_diagnostics_use_only_current_permitted_text(case: str) -> None:
    """Malformed interactive input uses the current policy without changing the reply or retaining credentials."""
    config = Config(agents={"fixture": AgentConfig(display_name="Fixture")})
    config.debug.log_llm_requests = case != "default"
    config.agents["fixture"].log_llm_requests = False if case == "veto" else None
    payload = '{"question": "Synthetic question", "options": ], "api_key": "synthetic-parser-secret"}'
    response_text = f"```interactive\n{payload}\n```"

    def published() -> Config | None:
        if case == "unavailable":
            msg = "Synthetic publication failure"
            raise RuntimeError(msg)
        return None if case == "unpublished" else config

    additional_scope = (
        team_ai_policy_scope(config, ("fixture",))
        if case == "team"
        else agent_ai_policy_scope(config, "unknown" if case == "unknown" else "fixture")
    )
    with (
        agent_ai_policy_scope(config, "fixture"),
        additional_scope,
        live_config_context(lambda: config),
        bind_logging_config(published),
        capture_logs() as logs,
    ):
        response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

    assert response.formatted_text == response_text
    [event] = logs
    assert event["event"] == "Interactive JSON parse failed"
    assert event["error_type"] == "JSONDecodeError"
    assert "synthetic-parser-secret" not in repr(logs)
    if case == "permitted":
        assert "json_shape" not in event
        assert event["json_text"] == payload.replace("synthetic-parser-secret", "***redacted***")
    else:
        assert "json_shape" in event
        assert "json_text" not in event


def test_hide_unfinished_interactive_handles_long_whitespace() -> None:
    """Long whitespace runs finish promptly, including the stray-backtick fence line a backtracking matcher stalls on."""
    for line, shown_before in (
        (" " * 20_000, "Before."),
        # Not a fence, because its info string holds a backtick; matching that by backtracking takes cubic time.
        ("```" + " " * 2_000 + "`", "Before.\n```" + " " * 2_000 + "`"),
    ):
        text = f"Before.\n{line}\n```interactive\n{{"
        with cpu_budget(0.5):
            shown = interactive.hide_unfinished_interactive(text)
        assert shown == shown_before


def test_parse_and_format_interactive_handles_many_unclosed_openers() -> None:
    """Thousands of interactive openers that never close parse in linear time, and the closed block still renders."""
    block = (
        '```interactive\n{"question": "Pick one", "options": [{"emoji": "✅", "label": "Yes", "value": "yes"}]}\n```\n'
    )
    for opener_count in (4_000, 9_000):
        text = block + "```interactive\n" * opener_count
        with cpu_budget(0.5):
            response = interactive.parse_and_format_interactive(text, extract_mapping=True)
        assert response.interactive_metadata is not None
        assert response.formatted_text.startswith("Pick one\n")


def test_nonfirst_recommendation_round_trips_through_frozen_metadata_and_matrix_content() -> None:
    """The hint identifies a reaction, not an answer or a change to the fallback text."""
    text = """```interactive
{"question":"Which format?","options":[{"emoji":"📄","label":"PDF","value":"pdf"},
{"emoji":"🗂️","label":"Archive","value":"zip","recommended":true}]}
```"""
    response = interactive.parse_and_format_interactive(text, extract_mapping=True)
    plain = interactive.parse_and_format_interactive(text.replace(',"recommended":true', ""), extract_mapping=True)
    assert response.formatted_text == plain.formatted_text
    assert response.interactive_metadata is not None
    assert plain.interactive_metadata is not None
    assert response.interactive_metadata.options_list == plain.interactive_metadata.options_list
    frozen = json.loads(json.dumps(response.interactive_metadata.to_metadata()))
    restored = interactive.InteractiveMetadata.from_metadata(frozen)
    assert restored is not None
    assert restored == response.interactive_metadata
    content = interactive.build_prompt_content(restored, creator_agent="exporter", source_event_id="$request")
    payload = {
        "creator_agent": "exporter",
        "option_labels": {"1": "PDF", "2": "Archive", "📄": "PDF", "🗂️": "Archive"},
        "options": {"1": "pdf", "2": "zip", "📄": "pdf", "🗂️": "zip"},
        "question_text": "Which format?",
        "source_event_id": "$request",
        "recommended_key": "🗂️",
    }
    assert content["io.mindroom.interactive"] == payload
    prompt = interactive_prompt_from_content(content)
    assert prompt is not None
    assert prompt.recommended_key == "🗂️"

    # Old payloads and corrupt hints must still decode as the same answerable question.
    old_content = interactive.build_prompt_content(
        plain.interactive_metadata,
        creator_agent="exporter",
        source_event_id="$request",
    )
    assert old_content["io.mindroom.interactive"] == {
        key: value for key, value in payload.items() if key != "recommended_key"
    }
    old_prompt = interactive_prompt_from_content(old_content)
    assert old_prompt is not None
    assert old_prompt.recommended_key is None
    old_frozen = plain.interactive_metadata.to_metadata()
    assert "recommended_key" not in old_frozen
    assert interactive.InteractiveMetadata.from_metadata(old_frozen) == plain.interactive_metadata
    for bad_key in (True, "2", "zip", "🗂", "🔍"):
        frozen["recommended_key"] = bad_key
        bad_content = {"io.mindroom.interactive": {**payload, "recommended_key": bad_key}}
        assert interactive.InteractiveMetadata.from_metadata(frozen) == plain.interactive_metadata
        assert interactive_prompt_from_content(bad_content) == old_prompt


@pytest.mark.parametrize(
    ("emojis", "hints"),
    [
        pytest.param(["📄", "🗂️"], {1: "true"}, id="truthy-string"),
        pytest.param(["📄", "🗂️"], {1: 1}, id="truthy-number"),
        pytest.param(["📄", "🗂️"], {0: True, 1: True}, id="multiple"),
        pytest.param(["☎", "☎️"], {0: True}, id="first-duplicate"),
        pytest.param(["☎", "☎️"], {1: True}, id="rewritten-duplicate"),
        pytest.param(["📄", "1️"], {1: True}, id="numeric-alias"),
        pytest.param(["📄", None], {1: True}, id="default-emoji"),
        pytest.param(["📄", "🗂️", "🔍", "📊", "📦", "🖨️"], {5: True}, id="truncated"),
    ],
)
def test_unusable_recommendations_leave_the_question_unchanged(
    emojis: list[str | None],
    hints: dict[int, object],
) -> None:
    """Malformed or ambiguous advice must not change rendering, answers or registration."""
    options: list[dict[str, object]] = [{"emoji": key, "label": f"Choice {i}"} for i, key in enumerate(emojis)]
    advised = [{**opt, "recommended": hints.get(i, False)} for i, opt in enumerate(options)]

    def block(items: list[dict[str, object]]) -> str:
        return f"```interactive\n{json.dumps({'options': items})}\n```"

    plain = interactive.parse_and_format_interactive(block(options), extract_mapping=True)
    assert plain.interactive_metadata is not None
    assert plain.interactive_metadata.recommended_key is None
    assert interactive.parse_and_format_interactive(block(advised), extract_mapping=True) == plain


def test_only_the_recommendation_is_dropped_if_it_overflows_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Budget for the escaped key exactly; one byte less still keeps the whole question."""
    text = '```interactive\n{"options":[{"emoji":"🗂️","label":"Archive","recommended":true}]}\n```'
    hinted = interactive.parse_and_format_interactive(text, extract_mapping=True)
    assert hinted.interactive_metadata is not None
    assert hinted.interactive_metadata.recommended_key == "🗂️"
    payload = {
        "question_text": hinted.interactive_metadata.question_text,
        "options": hinted.interactive_metadata.option_map,
        "option_labels": hinted.interactive_metadata.option_labels,
        "recommended_key": "🗂️",
    }
    size = len(json.dumps(payload, ensure_ascii=True, separators=(",", ":")))
    monkeypatch.setattr(interactive, "_MAX_PROMPT_METADATA_BYTES", size)
    assert interactive.parse_and_format_interactive(text, extract_mapping=True) == hinted
    monkeypatch.setattr(interactive, "_MAX_PROMPT_METADATA_BYTES", size - 1)
    plain = interactive.parse_and_format_interactive(text.replace(',"recommended":true', ""), extract_mapping=True)
    assert interactive.parse_and_format_interactive(text, extract_mapping=True) == plain


@pytest.fixture
def mock_client() -> AsyncMock:
    """Create a mock Matrix client."""
    client = make_matrix_client_mock()
    client.user_id = "@mindroom_test:localhost"
    return client


class TestInteractiveFunctions:
    """Test pure interactive formatting and Matrix button delivery."""

    @pytest.mark.parametrize(
        ("streamed", "shown"),
        [
            ('Two things.\n\n```interactive\n{"question": "What next?", "opt', "Two things."),
            ("Two things.\n\n```interactive json\n", "Two things."),
            ("Two things.\n\n```\ninteractive\n{", "Two things."),
            ("Two things.\n\n```inter", "Two things.\n\n```inter"),
            ("Two things.\n\n```", "Two things.\n\n```"),
            ("Two things.\n\n```\nin", "Two things.\n\n```\nin"),
            ("Two things.\n\n```python\nprint(", "Two things.\n\n```python\nprint("),
            ('Two things.\n\n```json\n{"a": 1', 'Two things.\n\n```json\n{"a": 1'),
            ("Two things.\n\nWhat next?\n1. 📊 Numbers", "Two things.\n\nWhat next?\n1. 📊 Numbers"),
            ("Two things.\n\n```interactive js", "Two things.\n\n```interactive js"),
            ("Notes:\n\n```text\ninteractive\n{", "Notes:\n\n```text\ninteractive\n{"),
            ("Two things.\r\n\r\n```interactive\r\n{", "Two things."),
            ("Before.\n\n```python\nprint(1)\n```", "Before.\n\n```python\nprint(1)\n```"),
            (
                'Pick:\n\n```interactive\n{"question": "Pick", "options": ["Yes", "No"]}\n```\n\nMore text.',
                'Pick:\n\n```interactive\n{"question": "Pick", "options": ["Yes", "No"]}\n```\n\nMore text.',
            ),
            ("Code:\n\n````md\n```interactive\n{\n", "Code:\n\n````md\n```interactive\n{\n"),
            ("Before.\n \t````\tinteractive json \t\r\n{", "Before."),
            ("Before.\n``interactive\n{", "Before.\n``interactive\n{"),
            ("Before.\n```interactive`\n{", "Before.\n```interactive`\n{"),
            ("Before.\n\v```interactive\n{", "Before.\n\v```interactive\n{"),
            ("Before.\n\r```interactive\n{", "Before.\n\r```interactive\n{"),
            ("Before.\n````interactive\n{\n```", "Before."),
            ("Before.\n```interactive\n{\n \t```` \t\r", "Before.\n```interactive\n{\n \t```` \t\r"),
            ("Before.\n```interactive\n{\n```\r ", "Before."),
            ("Before.\n```interactive\n{\n```\r\r", "Before."),
        ],
    )
    def test_hide_unfinished_interactive_cuts_only_a_block_still_arriving(self, streamed: str, shown: str) -> None:
        """Only a block marked exactly interactive is cut; partial markers and other code blocks stay as streamed."""
        assert interactive.hide_unfinished_interactive(streamed) == shown

    @pytest.mark.parametrize(
        "response_text",
        [
            """Please choose.

``` interactive
{
    "question": "Which option?",
    "options": [
        {"emoji": "✅", "label": "Approve", "value": "approve"}
    ]
}
```""",
            """Please choose.

```Interactive
{
    "question": "Which option?",
    "options": [
        {"emoji": "✅", "label": "Approve", "value": "approve"}
    ]
}
```""",
            """Please choose.

    ```interactive
{
    "question": "Which option?",
    "options": [
        {"emoji": "✅", "label": "Approve", "value": "approve"}
    ]
}
    ```""",
            """Please choose.

```interactive json
{
    "question": "Which option?",
    "options": [
        {"emoji": "✅", "label": "Approve", "value": "approve"}
    ]
}
```""",
            """Please choose.

```
interactive
{
    "question": "Which option?",
    "options": [
        {"emoji": "✅", "label": "Approve", "value": "approve"}
    ]
}
```""",
        ],
    )
    def test_parse_and_format_interactive_matches_common_variants(self, response_text: str) -> None:
        """Parser should handle common interactive fence variants."""
        response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert "Please choose." in response.formatted_text
        assert "Which option?" in response.formatted_text
        assert "1. ✅ Approve" in response.formatted_text
        assert "```" not in response.formatted_text
        assert response.interactive_metadata is not None
        assert response.interactive_metadata.option_map == {"✅": "approve", "1": "approve"}
        assert response.interactive_metadata.options_as_list() == [
            {"emoji": "✅", "label": "Approve", "value": "approve"},
        ]
        assert response.interactive_metadata.question_text == "Which option?"
        assert response.interactive_metadata.option_labels == {"✅": "Approve", "1": "Approve"}

    def test_parse_and_format_interactive_accepts_inline_intro_before_fence(self) -> None:
        """Parser should separate inline prose before the opening fence with a blank line."""
        response_text = """Please choose: ```interactive
{
    "question": "Which option?",
    "options": [
        {"emoji": "✅", "label": "Approve", "value": "approve"}
    ]
}
```"""

        response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert response.formatted_text == (
            "Please choose:\n\nWhich option?\n\n1. ✅ Approve\n\nReact with an emoji or type the number to respond."
        )
        assert response.interactive_metadata is not None
        assert response.interactive_metadata.option_map == {"✅": "approve", "1": "approve"}
        assert response.interactive_metadata.options_as_list() == [
            {"emoji": "✅", "label": "Approve", "value": "approve"},
        ]
        assert response.interactive_metadata.question_text == "Which option?"
        assert response.interactive_metadata.option_labels == {"✅": "Approve", "1": "Approve"}

    def test_parse_and_format_interactive_renders_question_in_place(self) -> None:
        """The question should replace the block where it was written, not move to the end."""
        response_text = """Lock the decision:

```interactive
{
    "question": "Which option?",
    "options": [
        {"emoji": "✅", "label": "Approve", "value": "approve"}
    ]
}
```

Whichever you pick, tell the other tool."""

        response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert response.formatted_text == (
            "Lock the decision:\n"
            "\n"
            "Which option?\n"
            "\n"
            "1. ✅ Approve\n"
            "\n"
            "React with an emoji or type the number to respond.\n"
            "\n"
            "Whichever you pick, tell the other tool."
        )
        assert response.interactive_metadata is not None
        assert response.interactive_metadata.option_map == {"✅": "approve", "1": "approve"}

    _SAMPLE_PAYLOAD = (
        '{"question": "Which option?", "options": [{"emoji": "✅", "label": "Approve", "value": "approve"}]}'
    )
    _SAMPLE_RENDERED = "Which option?\n\n1. ✅ Approve\n\nReact with an emoji or type the number to respond."
    _SAMPLE_HTML = (
        "<p>Which option?</p>\n<ol>\n<li>✅ Approve</li>\n</ol>\n"
        "<p>React with an emoji or type the number to respond.</p>\n"
    )

    @pytest.mark.parametrize(
        ("prefix", "suffix", "expected_prefix", "expected_suffix", "html_prefix", "html_suffix"),
        [
            pytest.param("Choose one?", "", "Choose one?\n\n", "", "<p>Choose one?</p>\n", "", id="zero-newline"),
            pytest.param(
                "Choose one?\n",
                "\nAfterward.",
                "Choose one?\n\n",
                "\n\nAfterward.",
                "<p>Choose one?</p>\n",
                "<p>Afterward.</p>\n",
                id="single-newline",
            ),
            pytest.param(
                "Choose one?\r\n",
                "\r\nAfterward.",
                "Choose one?\n\n",
                "\n\nAfterward.",
                "<p>Choose one?</p>\n",
                "<p>Afterward.</p>\n",
                id="crlf",
            ),
            pytest.param(
                "Choose one.\n\n    ",
                "",
                "Choose one.\n\n",
                "",
                "<p>Choose one.</p>\n",
                "",
                id="indented-fence",
            ),
            pytest.param("    ", "", "", "", "", "", id="leading-indented-fence"),
        ],
    )
    def test_parse_and_format_interactive_separates_surrounding_text_into_paragraphs(
        self,
        prefix: str,
        suffix: str,
        expected_prefix: str,
        expected_suffix: str,
        html_prefix: str,
        html_suffix: str,
    ) -> None:
        """Rendered questions should stand as separate Markdown paragraphs regardless of fence spacing."""
        nl = "\r\n" if "\r\n" in prefix else "\n"
        block = f"```interactive{nl}{self._SAMPLE_PAYLOAD}{nl}```"

        response = interactive.parse_and_format_interactive(f"{prefix}{block}{suffix}", extract_mapping=True)
        html = markdown_to_html(response.formatted_text)

        assert response.formatted_text == f"{expected_prefix}{self._SAMPLE_RENDERED}{expected_suffix}"
        assert html == f"{html_prefix}{self._SAMPLE_HTML}{html_suffix}"
        assert "<pre>" not in html
        assert "<code>" not in html

    def test_parse_and_format_interactive_preserves_following_block_indentation(self) -> None:
        """Blank-line separation after a fence should keep meaningful indentation on the next line."""
        block = f"```interactive\n{self._SAMPLE_PAYLOAD}\n```"

        response = interactive.parse_and_format_interactive(f"{block}\n    indented_call()", extract_mapping=True)
        html = markdown_to_html(response.formatted_text)

        assert response.formatted_text == f"{self._SAMPLE_RENDERED}\n\n    indented_call()"
        assert html == f"{self._SAMPLE_HTML}<pre><code>indented_call()\n</code></pre>\n"

    @pytest.mark.parametrize(
        ("template", "expected_text", "extra_html"),
        [
            pytest.param(
                "{good}\n{second}",
                "{rendered}\n\nNext step?\n\n1. 🔎 Verify",
                "<p>Next step?</p>",
                id="adjacent-valid-blocks",
            ),
            pytest.param(
                "Before\n{bad}\n{good}\nAfter",
                "Before\n\n{rendered}\n\nAfter",
                "<p>After</p>",
                id="invalid-before-valid",
            ),
            pytest.param(
                "Before\n{good}\n{bad}\nAfter",
                "Before\n\n{rendered}\n\nAfter",
                "<p>After</p>",
                id="invalid-after-valid",
            ),
            pytest.param(
                "Before\n{good}\n{bad}   \n",
                "Before\n\n{rendered}",
                "<p>Before</p>",
                id="invalid-after-valid-at-end",
            ),
        ],
    )
    def test_parse_and_format_interactive_separates_adjacent_and_invalid_blocks(
        self,
        template: str,
        expected_text: str,
        extra_html: str,
    ) -> None:
        """Adjacent valid blocks and stripped invalid blocks should keep blank-line paragraph separation."""
        good = f"```interactive\n{self._SAMPLE_PAYLOAD}\n```"
        second = '```interactive\n{"question": "Next step?", "options": [{"emoji": "🔎", "label": "Verify", "value": "verify"}]}\n```'
        bad = "```interactive\n{bad}\n```"

        response = interactive.parse_and_format_interactive(
            template.format(good=good, second=second, bad=bad),
            extract_mapping=True,
        )
        html = markdown_to_html(response.formatted_text)

        assert response.formatted_text == expected_text.format(rendered=self._SAMPLE_RENDERED)
        assert self._SAMPLE_HTML in html
        assert extra_html in html

    def test_interactive_question_with_unloadable_image_renders_a_note(self) -> None:
        """An image with no uploaded file inside a question reaches formatted_body as a note."""
        response_text = """```interactive
{"question": "Which logo? ![logo](mxc://placeholder)", "options": [{"emoji": "✅", "label": "This", "value": "a"}]}
```"""

        response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)
        html = markdown_to_html(response.formatted_text)

        assert "Which logo? ⚠️ Image not sent: logo (no uploaded file)" in html
        assert "<img" not in html

    def test_parse_and_format_interactive_renders_extra_blocks_as_plain_text(self) -> None:
        """Only the first block gets reactions; later blocks render readably instead of as raw JSON."""
        response_text = """First question:

```interactive
{
    "question": "Which option?",
    "options": [
        {"emoji": "✅", "label": "Approve", "value": "approve"}
    ]
}
```

Second question:

```interactive
{
    "question": "What next?",
    "options": [
        {"emoji": "🔎", "label": "Verify", "value": "verify"},
        {"emoji": "✋", "label": "Hold", "value": "hold"}
    ]
}
```"""

        with patch.object(interactive.logger, "warning") as mock_warning:
            response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert response.formatted_text == (
            "First question:\n"
            "\n"
            "Which option?\n"
            "\n"
            "1. ✅ Approve\n"
            "\n"
            "React with an emoji or type the number to respond.\n"
            "\n"
            "Second question:\n"
            "\n"
            "What next?\n"
            "\n"
            "1. 🔎 Verify\n"
            "2. ✋ Hold"
        )
        assert response.interactive_metadata is not None
        assert response.interactive_metadata.option_map == {"✅": "approve", "1": "approve"}
        assert response.interactive_metadata.question_text == "Which option?"
        mock_warning.assert_called_once()
        assert mock_warning.call_args.args == (
            "Multiple interactive blocks in one response; only the first gets reaction buttons",
        )
        assert mock_warning.call_args.kwargs["block_count"] == 2

    @pytest.mark.parametrize("invalid_payload", ['{"options": []}', '{"options": "invalid"}', "{invalid}"])
    @pytest.mark.parametrize("extract_mapping", [False, True])
    def test_first_valid_block_after_invalid_payload(
        self,
        invalid_payload: str,
        extract_mapping: bool,
    ) -> None:
        """An invalid matched payload must not hide the next valid question."""
        response_text = (
            f"Before\n\n```interactive\n{invalid_payload}\n```\n\nBetween\n\n"
            '```interactive\n{"question":"Choose one","options":[{"emoji":"✅","label":"Yes","value":"yes"}]}\n```'
            "\n\nAfter active\n\n"
            '```interactive\n{"question":"Later question","options":[{"emoji":"🔎","label":"Look","value":"look"}]}\n```'
            "\n\nEnd"
        )

        response = interactive.parse_and_format_interactive(response_text, extract_mapping=extract_mapping)

        assert "```" not in response.formatted_text
        assert invalid_payload not in response.formatted_text
        assert response.formatted_text.count("React with an emoji or type the number to respond.") == 1
        expected_parts = [
            "Before",
            "Between",
            "Choose one",
            "1. ✅ Yes",
            "After active",
            "Later question",
            "1. 🔎 Look",
            "End",
        ]
        positions = [response.formatted_text.index(part) for part in expected_parts]
        assert positions == sorted(positions)
        if extract_mapping:
            assert response.interactive_metadata is not None
            assert response.interactive_metadata.question_text == "Choose one"
            assert response.interactive_metadata.option_map == {"✅": "yes", "1": "yes"}
        else:
            assert response.interactive_metadata is None

    def test_parse_and_format_interactive_ignores_invalid_options_shape(self) -> None:
        """Malformed option containers should not crash the interactive parser."""
        payload = '{"options": "invented-options-秘密"}'
        response_text = f"```interactive\n{payload}\n```"

        with capture_logs() as logs:
            response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert response.formatted_text == response_text
        assert response.interactive_metadata is None
        assert logs == [
            {
                "event": "Interactive JSON options must be a list",
                "log_level": "warning",
                "options_type": "str",
                "json_shape": {"chars": len(payload), "lines": 1, "triple_backticks": 0, "ascii": False},
            },
        ]

    def test_parse_and_format_interactive_defaults_null_option_fields(self) -> None:
        """Explicit null option fields should use the same defaults as missing fields."""
        response_text = """```interactive
{
    "question": "Which option?",
    "options": [
        {"emoji": null, "label": null, "value": null}
    ]
}
```"""

        response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert response.formatted_text == (
            "Which option?\n\n1. ❓ Option\n\nReact with an emoji or type the number to respond."
        )
        assert response.interactive_metadata is not None
        assert response.interactive_metadata.option_map == {"❓": "option", "1": "option"}
        assert response.interactive_metadata.options_as_list() == [
            {"emoji": "❓", "label": "Option", "value": "option"},
        ]
        assert response.interactive_metadata.option_labels == {"❓": "Option", "1": "Option"}

    def test_parse_and_format_interactive_replaces_repeated_emojis(self) -> None:
        """A repeated emoji would merge two options into one reaction, so later repeats get their own keycap or a spare."""
        response_text = """```interactive
{
    "question": "How?",
    "options": [
        {"emoji": "🛟", "label": "Backup and PR", "value": "both"},
        {"emoji": "🛟", "label": "Backup only", "value": "backup"},
        {"emoji": "2️⃣", "label": "Cleanup", "value": "cleanup"},
        {"emoji": "🛟", "label": "Nothing", "value": "nothing"}
    ]
}
```"""

        response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert response.interactive_metadata is not None
        assert [opt["emoji"] for opt in response.interactive_metadata.options_as_list()] == [
            "🛟",
            "🔹",
            "2️⃣",
            "4️⃣",
        ]
        assert response.interactive_metadata.option_map == {
            "🛟": "both",
            "🔹": "backup",
            "2️⃣": "cleanup",
            "4️⃣": "nothing",
            "1": "both",
            "2": "backup",
            "3": "cleanup",
            "4": "nothing",
        }
        assert "2. 🔹 Backup only" in response.formatted_text

    @pytest.mark.parametrize(
        ("emojis", "expected"),
        [
            (["🛟", "🛟", "2\u20e3"], ["🛟", "🔹", "2\u20e3"]),
            (["☎", "☎\ufe0e"], ["☎", "2️⃣"]),
            (["2", "2"], ["1️⃣", "2️⃣"]),
            (["❶", "❷"], ["❶", "❷"]),
            (["🛟", "🛟", "2️⃣ ", " "], ["🛟", "🔹", "2️⃣", "❓"]),
            (["🛟", "🛟", "2\u20e3 \ufe0f"], ["🛟", "🔹", "2\u20e3 \ufe0f"]),
            (["2\ufe0e", "✅"], ["1️⃣", "✅"]),
            (["2\ufe0f", "✅"], ["1️⃣", "✅"]),
        ],
    )
    def test_parse_and_format_interactive_treats_lookalike_and_digit_emojis_as_taken(
        self,
        emojis: list[str],
        expected: list[str],
    ) -> None:
        """Emojis differing only by a variation selector look alike, and a bare digit is a numbered reply, so neither is free."""
        options = [{"emoji": emoji, "label": f"Option {i}", "value": f"v{i}"} for i, emoji in enumerate(emojis)]
        response_text = f"```interactive\n{json.dumps({'question': 'Q?', 'options': options})}\n```"

        response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert response.interactive_metadata is not None
        assert [opt["emoji"] for opt in response.interactive_metadata.options_as_list()] == expected

    def test_parse_and_format_interactive_removes_malformed_extra_blocks(self) -> None:
        """Malformed extra blocks should not leak raw interactive fences into the message."""
        response_text = """First question:

```interactive
{
    "question": "Which option?",
    "options": [
        {"emoji": "✅", "label": "Approve", "value": "approve"}
    ]
}
```

Broken extra:

```interactive
{
    "question": "Bad extra",
    "options":
}
```

Last question:

```interactive
{
    "question": "What next?",
    "options": [
        {"emoji": "🔎", "label": "Verify", "value": "verify"}
    ]
}
```"""

        response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert "```interactive" not in response.formatted_text
        assert '"question": "Bad extra"' not in response.formatted_text
        assert response.formatted_text == (
            "First question:\n"
            "\n"
            "Which option?\n"
            "\n"
            "1. ✅ Approve\n"
            "\n"
            "React with an emoji or type the number to respond.\n"
            "\n"
            "Broken extra:\n"
            "\n"
            "\n"
            "\n"
            "Last question:\n"
            "\n"
            "What next?\n"
            "\n"
            "1. 🔎 Verify"
        )

    def test_parse_and_format_interactive_removes_unmatched_malformed_extra_blocks(self) -> None:
        """Malformed extra fences that do not match the parser regex should not leak after a valid block."""
        extra_fence = ' ```interactive {"question": "Bad extra"}```'
        response_text = (
            """First question:

```interactive
{
    "question": "Which option?",
    "options": [
        {"emoji": "✅", "label": "Approve", "value": "approve"}
    ]
}
```

Broken extra:"""
            + extra_fence
        )

        with capture_logs() as logs:
            response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert "```interactive" not in response.formatted_text
        assert '"question": "Bad extra"' not in response.formatted_text
        assert response.formatted_text == (
            "First question:\n"
            "\n"
            "Which option?\n"
            "\n"
            "1. ✅ Approve\n"
            "\n"
            "React with an emoji or type the number to respond.\n"
            "\n"
            "Broken extra:"
        )
        assert logs == [
            {
                "event": "Interactive block not parsed",
                "log_level": "warning",
                "response_shape": {
                    "chars": len(response.formatted_text) + len(extra_fence),
                    "lines": 9,
                    "triple_backticks": 2,
                    "ascii": False,
                },
            },
        ]

    def test_parse_and_format_interactive_defaults_null_question_text(self) -> None:
        """Explicit JSON null question text should use the default prompt."""
        response_text = """```interactive
{
    "question": null,
    "options": [
        {"emoji": "✅", "label": "Approve", "value": "approve"}
    ]
}
```"""

        response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert response.interactive_metadata is not None
        assert response.interactive_metadata.question_text == interactive._DEFAULT_QUESTION
        assert interactive._DEFAULT_QUESTION in response.formatted_text

    def test_parse_and_format_interactive_logs_warning_when_block_does_not_match(self) -> None:
        """Malformed interactive-looking blocks should log a warning."""
        response_text = 'Malformed block: ```interactive {"question": "invented-marker-秘密"}```'

        with capture_logs() as logs:
            response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert response.formatted_text == response_text
        assert response.interactive_metadata is None
        assert logs == [
            {
                "event": "Interactive block not parsed",
                "log_level": "warning",
                "response_shape": {"chars": len(response_text), "lines": 1, "triple_backticks": 2, "ascii": False},
            },
        ]

    def test_parse_and_format_interactive_logs_json_error_position_without_text(self) -> None:
        """An invalid document keeps its formatting, and the log identifies only the syntax error's position."""
        payload = '{"question": "invented-json-秘密",\n"options": ]}'
        response_text = f"```interactive\n{payload}\n```"

        with capture_logs() as logs:
            response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert response.formatted_text == response_text
        assert response.interactive_metadata is None
        assert logs == [
            {
                "event": "Interactive JSON parse failed",
                "log_level": "warning",
                "error_type": "JSONDecodeError",
                "line": 2,
                "column": 12,
                "position": payload.index("]"),
                "json_shape": {"chars": len(payload), "lines": 2, "triple_backticks": 0, "ascii": False},
            },
        ]

    @pytest.mark.parametrize(
        "response_text",
        [
            """To make the widget interactive, update the example.

```python
interactive = True
print("hello")
```""",
            """```interactive.py
print("hello")
```""",
            """```
interactive = True
print("hello")
```""",
        ],
    )
    def test_parse_and_format_interactive_skips_false_positive_warnings(self, response_text: str) -> None:
        """Non-interactive code blocks should not log interactive warnings."""
        with patch.object(interactive.logger, "warning") as mock_warning:
            response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert response.formatted_text == response_text
        assert response.interactive_metadata is None
        mock_warning.assert_not_called()

    def test_parse_and_format_interactive_skips_warning_for_closing_fence_followed_by_prose(self) -> None:
        """Closing fences should not be treated as interactive openings."""
        response_text = """Docs:
```
text
```
interactive"""

        with patch.object(interactive.logger, "warning") as mock_warning:
            response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert response.formatted_text == response_text
        assert response.interactive_metadata is None
        mock_warning.assert_not_called()

    @pytest.mark.parametrize(
        ("payload", "payload_type"),
        [('["invented-list"]', "list"), ("true", "bool"), ("42", "int")],
    )
    def test_parse_and_format_interactive_rejects_non_object_json_payloads(
        self,
        payload: str,
        payload_type: str,
    ) -> None:
        """Interactive payloads must decode to objects."""
        response_text = f"```Interactive\n{payload}\n```"

        with capture_logs() as logs:
            response = interactive.parse_and_format_interactive(response_text, extract_mapping=True)

        assert response.formatted_text == response_text
        assert response.interactive_metadata is None
        assert logs == [
            {
                "event": "Interactive JSON payload must be an object",
                "log_level": "warning",
                "payload_type": payload_type,
                "json_shape": {"chars": len(payload), "lines": 1, "triple_backticks": 0, "ascii": True},
            },
        ]

    @pytest.mark.asyncio
    async def test_add_reaction_buttons_uses_each_option_emoji(self, mock_client: AsyncMock) -> None:
        """Each visible option becomes one Matrix annotation."""
        mock_client.room_send.return_value = MagicMock(spec=nio.RoomSendResponse)

        await interactive.add_reaction_buttons(
            mock_client,
            "!room:localhost",
            "$question",
            [{"emoji": "🚀"}, {"emoji": "🔍"}],
        )

        assert [call.kwargs["content"] for call in mock_client.room_send.await_args_list] == [
            {
                "m.relates_to": {
                    "rel_type": "m.annotation",
                    "event_id": "$question",
                    "key": "🚀",
                },
            },
            {
                "m.relates_to": {
                    "rel_type": "m.annotation",
                    "event_id": "$question",
                    "key": "🔍",
                },
            },
        ]

    def test_build_selection_prompt_anchors_question_and_escapes_user_text(self) -> None:
        """Selection prompts anchor the durable question without markdown fences."""
        selection = InteractiveSelection(
            question_event_id="$question:localhost",
            question_text='Choose safely\n```json\n{"breakout": true}\n```',
            selection_key="✅",
            selected_label="Approve",
            selected_value="approve",
            thread_id="$thread:localhost",
        )

        prompt = interactive.build_selection_prompt(selection)

        assert "question_event_id" in prompt
        assert "$question:localhost" in prompt
        assert "question_text" in prompt
        assert "selected_option" in prompt
        assert '"key": "✅"' in prompt
        assert '"label": "Approve"' in prompt
        assert '"value": "approve"' in prompt
        assert "Use the question_event_id and question_text" in prompt
        assert "\n```" not in prompt
