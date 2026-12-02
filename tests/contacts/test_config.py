"""Tests for the per-agent contacts configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from mindroom.config.agent import AgentConfig
from mindroom.config.contacts import CONTACT_CONTROL_TOOLS, ContactsConfig
from mindroom.config.judgment_resolution import contacts_judgment
from mindroom.config.main import Config

if TYPE_CHECKING:
    from mindroom.config.models import ToolDeferMode


def test_contacts_are_off_by_default() -> None:
    """An agent without a contacts object offers no contacts."""
    assert AgentConfig(display_name="A").contacts is None
    assert ContactsConfig() == ContactsConfig(rules=[], tools=[], judgment=None)


@pytest.mark.parametrize("name", sorted(CONTACT_CONTROL_TOOLS))
def test_contacts_config_refuses_control_tools(name: str) -> None:
    """A contact may not drive tools that act with the owner's authority beyond the conversation."""
    with pytest.raises(ValidationError, match=f"contacts.tools may not include {name}"):
        ContactsConfig(tools=["calculator", name])


def test_contacts_config_refuses_retired_dynamic_workflow() -> None:
    """A removed workflow toolkit fails with guidance, not the replacement's contact-turn error."""
    with pytest.raises(ValidationError, match=r"contacts\.tools: Tool 'dynamic_workflow' was removed"):
        ContactsConfig(tools=["dynamic_workflow"])


def test_contacts_config_accepts_ordinary_tools_and_rejects_unknown_fields() -> None:
    """Ordinary tool names pass, and a misspelled field fails instead of being ignored."""
    assert ContactsConfig(tools=["calculator"], rules=["Be brief."]).tools == ["calculator"]
    with pytest.raises(ValidationError, match="rule"):
        ContactsConfig.model_validate({"rule": ["Be brief."]})


def test_contacts_judgment_alias_must_exist() -> None:
    """Contacts refer to a configured backend, not directly to its LLM model."""
    payload = {
        "agents": {"helper": {"display_name": "Helper", "contacts": {"judgment": "review"}}},
        "models": {"fast": {"provider": "openai", "id": "fast-model"}},
    }
    with pytest.raises(
        ValidationError,
        match=r"agents\.helper\.contacts\.judgment references unknown judgment 'review'",
    ):
        Config.model_validate(payload)

    config = Config.model_validate({**payload, "judgments": {"review": {"provider": "llm", "model": "fast"}}})
    assert contacts_judgment(config, "helper") is config.judgments["review"]


def test_contacts_reject_code_mode_only_matrix_message() -> None:
    """A contact turn needs to reply without going through Code Mode."""
    agent = {"display_name": "Helper", "contacts": {}, "tools": [{"matrix_message": {"defer": "code_mode"}}]}
    with pytest.raises(
        ValidationError,
        match=r"agents\.helper\.tools: contact turns require direct matrix_message access; "
        r"override matrix_message to defer: false or defer: true",
    ):
        Config.model_validate({"agents": {"helper": agent}})


@pytest.mark.parametrize(
    "defer",
    [None, "code_mode", False, True],
    ids=["inherited", "code-mode-override", "eager-override", "tool-search-override"],
)
def test_contacts_matrix_message_defaults_and_overrides(defer: ToolDeferMode | None) -> None:
    """Only Code Mode deferral is invalid when an agent overrides the default matrix_message entry."""
    agent = {
        "display_name": "Helper",
        "contacts": {},
        "tools": [] if defer is None else [{"matrix_message": {"defer": defer}}],
    }
    data = {"defaults": {"tools": ["matrix_message"]}, "agents": {"helper": agent}}
    if defer == "code_mode":
        with pytest.raises(ValidationError, match="contact turns require direct matrix_message access"):
            Config.model_validate(data)
    else:
        (entry,) = Config.model_validate(data).resolve_agent("helper").tools.authored
        assert entry.name == "matrix_message"
        assert entry.defer is bool(defer)


def test_remote_agents_default_to_none_and_refuse_duplicates() -> None:
    """Contacts stay within the deployment until patterns name agents of other deployments, each named once."""
    assert ContactsConfig().remote_agents == []
    assert ContactsConfig(remote_agents=["@mindroom_*:other.org"]).remote_agents == ["@mindroom_*:other.org"]
    with pytest.raises(ValidationError, match="remote_agents"):
        ContactsConfig(remote_agents=["@a:other.org", "@a:other.org"])
