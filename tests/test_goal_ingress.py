"""The goal modifier parses at the human-source boundary, outside command dispatch."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mindroom.commands.parsing import GoalInvocation, command_parser, get_command_help, parse_goal_invocation
from mindroom.dispatch_source import (
    EDIT_SOURCE_KIND,
    EXTERNAL_TRIGGER_SOURCE_KIND,
    HOOK_DISPATCH_SOURCE_KIND,
    IMAGE_SOURCE_KIND,
    MEDIA_SOURCE_KIND,
    MESSAGE_SOURCE_KIND,
    REACTIVE_TRIGGER_SOURCE_KIND,
    SCHEDULED_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    VOICE_SOURCE_KIND,
)
from mindroom.turns.facts import IngressFacts, goal_invocation_for


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "🎤 @Research Expert @Code !GoAl\n  inspect\nthis  ",
            GoalInvocation("@Research Expert @Code inspect\nthis", False),
        ),
        ("/goal inspect", GoalInvocation("inspect", False)),
        (" /goal inspect this", GoalInvocation("inspect this", False)),
        (" /goal inspect this  ", GoalInvocation("inspect this", False)),
        (" !goal inspect this  ", GoalInvocation("inspect this", False)),
        ("  /goal  ", GoalInvocation("", True)),
        ("@Code /goal\n\t", GoalInvocation("@Code ", True)),
        ("/goalkeeper", None),
        ("/goal/task", None),
        ("> /goal inspect", None),
        ('"/goal inspect"', None),
        ("@Unknown /goal inspect", None),
        ("Code /goal inspect", GoalInvocation("Code inspect", False)),
        ("Code !goal inspect", GoalInvocation("Code inspect", False)),
    ],
)
def test_goal_invocation(message: str, expected: GoalInvocation | None) -> None:
    """A goal starts at the command token after known mentions; other text is not changed."""
    names = ("Research Expert", "Research", "Code")
    assert parse_goal_invocation(message, names) == expected
    if expected is not None:
        assert command_parser.parse(message, names) is None


def test_leading_whitespace_does_not_make_bang_goal_unknown() -> None:
    """A goal with leading whitespace is still a turn modifier, not a command."""
    assert command_parser.parse(" !goal inspect this") is None


def test_goal_is_documented_without_being_a_command() -> None:
    """The help index and topic advertise the modifier without registering a command."""
    assert "/goal <task>" in get_command_help()
    assert "complete_goal" in get_command_help("goal")
    assert parse_goal_invocation("@Code " * 17 + "/goal inspect", ("Code",)) is None


_HUMAN = IngressFacts("@human:localhost", MESSAGE_SOURCE_KIND, "@human:localhost")


@pytest.mark.parametrize(
    "kind",
    [MESSAGE_SOURCE_KIND, EDIT_SOURCE_KIND, IMAGE_SOURCE_KIND, MEDIA_SOURCE_KIND, VOICE_SOURCE_KIND],
)
def test_human_source_can_request_goal(kind: str) -> None:
    """All ordinary human input modalities use the same modifier."""
    assert goal_invocation_for(replace(_HUMAN, source_kind=kind), "/goal inspect") == GoalInvocation("inspect", False)


@pytest.mark.parametrize(
    "facts",
    [
        replace(_HUMAN, source_kind=SCHEDULED_SOURCE_KIND),
        replace(_HUMAN, source_kind=HOOK_DISPATCH_SOURCE_KIND),
        replace(_HUMAN, source_kind=EXTERNAL_TRIGGER_SOURCE_KIND),
        replace(_HUMAN, source_kind=REACTIVE_TRIGGER_SOURCE_KIND),
        replace(_HUMAN, source_kind=TRUSTED_INTERNAL_RELAY_SOURCE_KIND),
        replace(_HUMAN, sender_entity_name="calculator"),
        replace(_HUMAN, sender_is_human=False),
        replace(_HUMAN, acting_requester_id="@owner:localhost"),
        replace(_HUMAN, aimed_at_owner=True),
    ],
)
def test_goal_does_not_run_from_managed_automated_or_proxied_sources(facts: IngressFacts) -> None:
    """Goal mode only derives from eligible human-written sources."""
    assert goal_invocation_for(facts, "/goal inspect") is None
