"""Room power levels across room versions, including room version 12's privileged creators."""

from __future__ import annotations

import math
import sys
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import pytest

from mindroom.matrix.room_power import (
    has_privileged_creators,
    invite_power_level,
    privileged_creators,
    send_power_level,
    state_power_level,
    user_power_level,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

_MESSAGE = "m.room.message"
_STATE = "m.room.topic"
_ARABIC_INDIC_FIFTY = "\u0665\u0660"


@pytest.mark.parametrize(
    ("room_version", "privileged"),
    [
        ("1", False),
        ("10", False),
        ("11", False),
        ("12", True),
        ("13", True),
        ("org.matrix.hydra.11", True),
        ("x", False),
    ],
)
def test_only_room_version_12_and_later_privilege_creators(room_version: str, privileged: bool) -> None:
    """Version 12 and its hydra preview give creators unlimited power; older and unknown versions do not."""
    assert has_privileged_creators(room_version) is privileged


def test_a_version_12_create_event_names_its_sender_and_additional_creators() -> None:
    """The creators are the create event's sender plus additional_creators."""
    create_event = {
        "sender": "@router:example.com",
        "content": {"room_version": "12", "additional_creators": ["@owner:example.com", 7]},
    }

    assert privileged_creators(create_event) == {"@router:example.com", "@owner:example.com"}


@pytest.mark.parametrize("content", [{"room_version": "11"}, {}, "not a mapping"])
def test_older_rooms_have_no_privileged_creators(content: object) -> None:
    """A pre-12 or versionless create event privileges nobody."""
    assert privileged_creators({"sender": "@router:example.com", "content": content}) == frozenset()


def test_user_power_level_gives_creators_unlimited_power() -> None:
    """A privileged creator outranks every listed level; others fall back to users_default."""
    users = MappingProxyType({"@admin:example.com": 100, "@flag:example.com": True})
    content = {"users": users, "users_default": "+10"}
    creators = frozenset({"@router:example.com"})

    assert user_power_level(content, "@router:example.com", creators) == math.inf
    assert user_power_level(content, "@admin:example.com", creators) == 100
    assert user_power_level(content, "@flag:example.com", creators) == 10
    assert user_power_level({}, "@anyone:example.com") == 0


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ({"events": {_MESSAGE: "50"}}, 50),
        ({"events_default": " 50 "}, 50),
        ({"events": {_MESSAGE: "-5"}}, -5),
        (MappingProxyType({"events": MappingProxyType({_MESSAGE: "\t+10 "}), "events_default": None}), 10),
        ({"events": {"m.reaction": "50"}, "events_default": 10}, 10),
        ({"state_default": 50}, 0),
    ],
)
def test_send_power_level(content: Mapping[str, object], expected: int) -> None:
    """Use the explicit event level, then events_default, then zero, accepting legacy strings."""
    assert send_power_level(content, _MESSAGE) == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ({}, 50),
        ({"events_default": 0}, 50),
        ({"events": {_MESSAGE: 0}, "state_default": " +75 "}, 75),
        ({"events": {_STATE: "-5"}, "state_default": 50}, -5),
        ({"events": {_STATE: None}, "state_default": 50}, None),
        ({"state_default": True}, None),
    ],
)
def test_state_power_level(content: Mapping[str, object], expected: int | None) -> None:
    """State events use their own default, only for a missing event level."""
    assert state_power_level(content, _STATE) == expected


@pytest.mark.parametrize("value", ["fifty", True, 1.5, None, "50.0", _ARABIC_INDIC_FIFTY, "50\n", [], {}])
def test_malformed_send_level_does_not_fall_back(value: object) -> None:
    """An explicitly malformed event level or default is not a missing level."""
    assert send_power_level({"events": {_MESSAGE: value}, "events_default": 0}, _MESSAGE) is None
    assert send_power_level({"events_default": value}, _MESSAGE) is None


def test_send_power_level_rejects_a_string_that_exceeds_the_integer_conversion_limit() -> None:
    """A numeric legacy string that Python cannot convert is unreadable, not an exception."""
    limit = sys.get_int_max_str_digits()
    if not limit:
        pytest.skip("Python's integer conversion limit is disabled")

    value = "1" * (limit + 1)
    assert send_power_level({"events": {_MESSAGE: value}, "events_default": 0}, _MESSAGE) is None


@pytest.mark.parametrize("events", ["bad", [], None])
def test_send_power_level_rejects_non_mapping_events(events: object) -> None:
    """A malformed events map cannot establish whether the default applies."""
    assert send_power_level({"events": events, "events_default": 0}, _MESSAGE) is None


@pytest.mark.parametrize("content", [None, []])
def test_power_level_readers_reject_non_mapping_content(content: object) -> None:
    """Message, state and invite thresholds all require mapping content."""
    levels = cast("Mapping[str, object]", content)  # Deliberately invalid input at runtime.
    assert invite_power_level(levels) is None
    assert send_power_level(levels, _MESSAGE) is None
    assert state_power_level(levels, _STATE) is None


@pytest.mark.parametrize("value", [_ARABIC_INDIC_FIFTY, "50\n"])
def test_invite_power_level_rejects_non_ascii_digits_and_vertical_whitespace(value: str) -> None:
    """Legacy integer strings accept only ASCII digits and horizontal whitespace."""
    assert invite_power_level({"invite": value}) is None
