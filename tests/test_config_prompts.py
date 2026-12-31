"""Tests for configurable built-in prompt overrides."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mindroom.config.main import Config
from mindroom.prompt_rendering.templates import _PromptTemplateError, render_prompt_template


def test_config_accepts_known_prompt_override() -> None:
    """Prompt overrides accept known globals and return configured text."""
    config = Config.model_validate(
        {
            "prompts": {
                "AGENT_IDENTITY_CONTEXT_TEMPLATE": "Custom identity for {display_name}.",
            },
        },
    )

    assert config.get_prompt("AGENT_IDENTITY_CONTEXT_TEMPLATE") == "Custom identity for {display_name}."


def test_config_render_prompt_replaces_bare_fields_and_escaped_braces() -> None:
    """Configured prompt templates render exact placeholders and escaped braces."""
    config = Config.model_validate(
        {
            "prompts": {
                "ROUTER_AGENT_SELECTION_PROMPT_TEMPLATE": "{{message}} {message} {agents_info}",
            },
        },
    )

    assert (
        config.render_prompt(
            "ROUTER_AGENT_SELECTION_PROMPT_TEMPLATE",
            agents_info="General: general assistant",
            message="hello",
        )
        == "{message} hello General: general assistant"
    )


def test_config_accepts_thread_summary_enrichment_prompt_fields() -> None:
    """The summary prompt accepts the conversation and optional tag vocabulary."""
    config = Config.model_validate(
        {
            "prompts": {
                "THREAD_SUMMARY_USER_PROMPT_TEMPLATE": ("Vocabulary:\n{tag_vocabulary}\nThread:\n{conversation}"),
            },
        },
    )

    assert (
        config.render_prompt(
            "THREAD_SUMMARY_USER_PROMPT_TEMPLATE",
            tag_vocabulary="- bug (2)",
            conversation="Please fix login",
        )
        == "Vocabulary:\n- bug (2)\nThread:\nPlease fix login"
    )


@pytest.mark.parametrize(
    ("name", "template"),
    [
        ("THREAD_SUMMARY_USER_PROMPT_TEMPLATE", "{conversation} {room_id}"),
        ("THREAD_SUMMARY_ROOM_INSTRUCTIONS_TEMPLATE", "{instructions} {conversation}"),
    ],
)
def test_config_rejects_unsupported_thread_summary_prompt_field(name: str, template: str) -> None:
    """The summary prompts reject placeholders absent from their call sites."""
    with pytest.raises(ValidationError, match="Unsupported prompt placeholder"):
        Config.model_validate({"prompts": {name: template}})


def test_config_rejects_unknown_prompt_override() -> None:
    """Unknown prompt override names fail config validation."""
    with pytest.raises(ValidationError, match="Unknown prompt override"):
        Config.model_validate(
            {
                "prompts": {
                    "NOT_A_REAL_PROMPT": "Custom prompt.",
                },
            },
        )


@pytest.mark.parametrize(
    "name",
    [
        "DEFAULT_UNSEEN_MESSAGES_HEADER",
        "INTERRUPTED_PARTIAL_REPLY_HEADER",
        "MIXED_PARTIAL_REPLY_HEADER",
        "PREVIOUS_CONVERSATION_THREAD_HEADER",
    ],
)
def test_config_rejects_overrides_of_headers_no_prompt_renders(name: str) -> None:
    """An override naming a header no prompt renders fails validation as an unknown prompt."""
    with pytest.raises(ValidationError, match=f"Unknown prompt override\\(s\\): {name}\\."):
        Config.model_validate({"prompts": {name: "Custom header."}})


def test_config_rejects_prompt_override_with_unsupported_placeholder() -> None:
    """Prompt placeholder overrides must use fields supplied by their call site."""
    with pytest.raises(ValidationError, match="Unsupported prompt placeholder"):
        Config.model_validate(
            {
                "prompts": {
                    "ROUTER_AGENT_SELECTION_PROMPT_TEMPLATE": "{agents_info} {message} {thread_context}",
                },
            },
        )


@pytest.mark.parametrize(
    "template",
    [
        "{message.nope}",
        "{message[999]}",
    ],
)
def test_config_rejects_prompt_override_with_compound_placeholder(template: str) -> None:
    """Prompt placeholder overrides must not use compound field access."""
    with pytest.raises(ValidationError, match="Compound prompt placeholders are not supported"):
        Config.model_validate(
            {
                "prompts": {
                    "ROUTER_AGENT_SELECTION_PROMPT_TEMPLATE": template,
                },
            },
        )


@pytest.mark.parametrize(
    "template",
    [
        "{message:.2f}",
        "{message:}",
        "{message:{agents_info}}",
        "{message:{message.nope}}",
    ],
)
def test_config_rejects_prompt_override_with_placeholder_format_spec(template: str) -> None:
    """Prompt placeholder overrides must not use field format specs."""
    match = (
        "Only exact \\{field_name\\} prompt placeholders are supported"
        if template == "{message:}"
        else "Prompt placeholder format specs are not supported"
    )
    with pytest.raises(ValidationError, match=match):
        Config.model_validate(
            {
                "prompts": {
                    "ROUTER_AGENT_SELECTION_PROMPT_TEMPLATE": template,
                },
            },
        )


def test_config_rejects_prompt_override_with_placeholder_conversion() -> None:
    """Prompt placeholder overrides must not use field conversion syntax."""
    with pytest.raises(ValidationError, match="Prompt placeholder conversions are not supported"):
        Config.model_validate(
            {
                "prompts": {
                    "ROUTER_AGENT_SELECTION_PROMPT_TEMPLATE": "{message!r}",
                },
            },
        )


def test_render_prompt_template_rejects_missing_field_value() -> None:
    """Runtime rendering fails clearly when a call site forgets a field value."""
    with pytest.raises(_PromptTemplateError, match="Missing prompt placeholder value: agents_info"):
        render_prompt_template("{message} {agents_info}", message="hello")


def test_config_accepts_and_validates_cross_room_fork_prompt_override() -> None:
    """Cross-room fork prompt accepts its four fields while same-room fork template stays untouched."""
    config = Config.model_validate(
        {
            "prompts": {
                "CROSS_ROOM_THREAD_FORK_CONTEXT_TEMPLATE": (
                    "Forked from {parent_room_label} ({parent_room_id}) thread {parent_thread_id} at {fork_point_event_id}."
                ),
            },
        },
    )

    assert (
        config.render_prompt(
            "CROSS_ROOM_THREAD_FORK_CONTEXT_TEMPLATE",
            parent_room_id="!src:localhost",
            parent_room_label="'Source' (room ID !src:localhost)",
            parent_thread_id="$parent",
            fork_point_event_id="$point",
        )
        == "Forked from 'Source' (room ID !src:localhost) (!src:localhost) thread $parent at $point."
    )
    with pytest.raises(ValidationError, match="Unsupported prompt placeholder"):
        Config.model_validate({"prompts": {"CROSS_ROOM_THREAD_FORK_CONTEXT_TEMPLATE": "{unknown_field}"}})
    with pytest.raises(ValidationError, match="Unsupported prompt placeholder"):
        Config.model_validate({"prompts": {"THREAD_FORK_CONTEXT_TEMPLATE": "{parent_room_id}"}})
