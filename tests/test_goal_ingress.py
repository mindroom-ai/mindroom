"""Recognize goal commands and model-bearing tasks without rewriting human sources."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.commands.parsing import command_parser, get_command_help
from mindroom.dispatch_source import (
    EDIT_SOURCE_KIND,
    EXTERNAL_TRIGGER_SOURCE_KIND,
    HOOK_DISPATCH_SOURCE_KIND,
    IMAGE_SOURCE_KIND,
    MEDIA_SOURCE_KIND,
    MESSAGE_SOURCE_KIND,
    REACTIVE_TRIGGER_SOURCE_KIND,
    SCHEDULED_SOURCE_KIND,
    SILENT_SCHEDULE_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    VOICE_SOURCE_KIND,
)
from mindroom.turn_record import SourceDisposition
from mindroom.turns.facts import IngressFacts, source_disposition_for
from tests.fakes.scripted_model import answer, calls, tool_call
from tests.support.turn_inputs import drain_coalescing
from tests.test_reply_endings_characterization import _SOURCE, _dispatch_room_message, _turn

if TYPE_CHECKING:
    from pathlib import Path

_HUMAN = IngressFacts("@human:localhost", MESSAGE_SOURCE_KIND, "@human:localhost", physical_sender_is_human=True)
_NAMES = ("Research Expert", "Research", "Code")


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("🎤 @Research Expert @Code !GoAl\n  inspect\nthis  ", SourceDisposition.GOAL),
        ("/goal inspect", SourceDisposition.GOAL),
        (" /goal inspect this  ", SourceDisposition.GOAL),
        (" !goal inspect this  ", SourceDisposition.GOAL),
        ("  /goal  ", SourceDisposition.GOAL_USAGE),
        ("!goal", SourceDisposition.GOAL_USAGE),
        ("/goal edit foo", SourceDisposition.GOAL_USAGE),
        ("@Code /goal\n\t", SourceDisposition.GOAL_USAGE),
        ("/goalkeeper", None),
        ("/goal/task", None),
        ("> /goal inspect", None),
        ('"/goal inspect"', None),
        ("@Unknown /goal inspect", None),
        ("@Code " * 17 + "/goal inspect", None),
        ("Code /goal inspect", SourceDisposition.GOAL),
        ("Code !goal inspect", SourceDisposition.GOAL),
    ],
)
def test_goal_invocation(message: str, expected: SourceDisposition | None) -> None:
    """Recognize a full modifier token after any known mentions and the voice prefix."""
    assert source_disposition_for(replace(_HUMAN, mention_names=_NAMES), message) is expected
    if expected is SourceDisposition.GOAL:
        assert command_parser.parse(message, _NAMES) is None


def test_builtin_goal_command_is_documented() -> None:
    """Help advertises the built-in command and its completion tool."""
    assert "/goal <task>" in get_command_help()
    assert "complete_goal" in get_command_help("goal")


@pytest.mark.parametrize(
    "kind",
    [MESSAGE_SOURCE_KIND, EDIT_SOURCE_KIND, IMAGE_SOURCE_KIND, MEDIA_SOURCE_KIND, VOICE_SOURCE_KIND],
)
def test_human_source_can_request_goal(kind: str) -> None:
    """All authored input modalities use the same modifier."""
    facts = replace(_HUMAN, source_kind=kind)
    assert source_disposition_for(facts, "/goal inspect") is SourceDisposition.GOAL
    assert source_disposition_for(facts, "/goal clear") is SourceDisposition.GOAL_USAGE


@pytest.mark.parametrize(
    "facts",
    [
        replace(_HUMAN, source_kind=SCHEDULED_SOURCE_KIND),
        replace(_HUMAN, source_kind=SILENT_SCHEDULE_SOURCE_KIND),
        replace(_HUMAN, source_kind=HOOK_DISPATCH_SOURCE_KIND),
        replace(_HUMAN, source_kind=EXTERNAL_TRIGGER_SOURCE_KIND),
        replace(_HUMAN, source_kind=REACTIVE_TRIGGER_SOURCE_KIND),
        replace(_HUMAN, source_kind=TRUSTED_INTERNAL_RELAY_SOURCE_KIND, original_sender_is_human=True),
        replace(_HUMAN, sender_entity_name="calculator"),
        replace(_HUMAN, physical_sender_is_human=False),
        replace(_HUMAN, acting_requester_id="@owner:localhost"),
        replace(_HUMAN, aimed_at_owner=True),
    ],
)
def test_goal_rejects_managed_automated_or_proxied_sources(facts: IngressFacts) -> None:
    """The physical sender must be human, writing on their own behalf in a conversational source."""
    assert source_disposition_for(facts, "/goal inspect") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("task", ["/goal inspect", " !goal inspect", " /goal inspect", "!GoAl\n  inspect\nthis"])
async def test_model_sees_authored_goal_verbatim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str) -> None:
    """The lexical match must never become a rewrite of the model-facing message."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={"default": [calls(tool_call("complete_goal", "finish", status="achieved")), answer("Done.")]},
    )
    await _dispatch_room_message(turn, _SOURCE, 2, {"msgtype": "m.text", "body": task})
    await drain_coalescing(turn.bot)

    first, _ = turn.models["default"].requests
    assert f"<![CDATA[{task}]]>" in first.messages[-1].get_content_string()
    assert "complete_goal" in {tool.name for tool in first.tools}
    assert "Done." in turn.homeserver.bodies[-1]
