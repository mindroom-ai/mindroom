"""Tests that fitted desktop replies stay within one encrypted to-device message."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mindroom.desktop.accessibility import (
    _MAX_ACCESSIBILITY_ELEMENTS,
    AccessibilityElement,
    AccessibilityState,
    DesktopRect,
)
from mindroom.desktop.protocol import MAX_INLINE_RESPONSE_BYTES, DesktopResponse
from mindroom.desktop.reply_fitting import (
    _WIDEST_METRICS,
    fits_inline,
    leftmost_fitting,
    response_metrics,
    success_response,
)
from tests.desktop_helpers import _LONGEST_SESSION_ID, MEDIA, _command, _longest_request_id


def test_success_response_answers_the_command_with_its_result_and_screenshot() -> None:
    """A success reply carries the command's identifiers, the result, and an optional screenshot."""
    command = _command("list_apps", request_id="request-7", session_id="session-7")
    assert success_response(command, result={"apps": []}) == DesktopResponse(
        request_id="request-7",
        session_id="session-7",
        ok=True,
        result={"apps": []},
    )
    assert success_response(command, result={}, screenshot=MEDIA).screenshot == MEDIA


def test_fitting_reserves_the_widest_value_of_every_metric() -> None:
    """Fitting reserves room for each metric the bridge adds, at the largest integer JSON holds exactly."""
    assert response_metrics(elapsed_ms=1, structured_bytes=2, screenshot_bytes=3) == {
        "elapsed_ms": 1,
        "structured_bytes": 2,
        "screenshot_bytes": 3,
    }
    assert dict.fromkeys(("elapsed_ms", "structured_bytes", "screenshot_bytes"), 2**53 - 1) == _WIDEST_METRICS


@pytest.mark.parametrize("character", ["x", "\x01", "€", "😀"], ids=["ascii", "control", "bmp", "astral"])
def test_fits_inline_admits_exactly_the_results_whose_widest_envelope_fits(character: str) -> None:
    """The largest result that fits with the widest metrics is admitted, and one more character is not."""
    command = replace(_command("read_file", request_id=_longest_request_id("fit-")), session_id=_LONGEST_SESSION_ID)

    def envelope_bytes(count: int) -> int:
        result = {"text": character * count, "metrics": _WIDEST_METRICS}
        return success_response(command, result=result).content_bytes()

    low, high = 0, MAX_INLINE_RESPONSE_BYTES
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if envelope_bytes(middle) <= MAX_INLINE_RESPONSE_BYTES else (low, middle - 1)
    assert fits_inline(command, {"text": character * low})
    assert not fits_inline(command, {"text": character * (low + 1)})


def test_leftmost_fitting_finds_the_fewest_characters_to_drop() -> None:
    """The search returns the smallest drop whose reply fits, so one fewer would overflow."""
    command = replace(_command("read_file", request_id=_longest_request_id("drop-")), session_id=_LONGEST_SESSION_ID)
    text = "\x01" * MAX_INLINE_RESPONSE_BYTES

    def reply(dropped: int) -> dict[str, object]:
        return {"text": text[: len(text) - dropped]}

    dropped = leftmost_fitting(command, 0, len(text), reply)
    assert fits_inline(command, reply(dropped))
    assert not fits_inline(command, reply(dropped - 1))


def test_leftmost_fitting_keeps_everything_when_the_whole_reply_fits() -> None:
    """Nothing is dropped from a reply that already fits."""
    command = _command("list_folders")
    entries = [{"name": str(number)} for number in range(10)]
    assert (
        leftmost_fitting(command, 0, len(entries), lambda dropped: {"folders": entries[: len(entries) - dropped]}) == 0
    )


def test_fits_inline_and_leftmost_fitting_account_for_screenshot_metadata() -> None:
    """Screenshot envelope bytes are counted when deciding whether a reply fits inline."""
    command = replace(
        _command("get_app_state", request_id=_longest_request_id("shot-")),
        session_id=_LONGEST_SESSION_ID,
    )
    text = "a" * MAX_INLINE_RESPONSE_BYTES

    def build(dropped: int) -> dict[str, object]:
        return {"text": text[: len(text) - dropped]}

    dropped_without = leftmost_fitting(command, 0, len(text), build)
    dropped_with = leftmost_fitting(command, 0, len(text), build, screenshot=MEDIA)

    assert dropped_with > dropped_without
    assert fits_inline(command, build(dropped_with), screenshot=MEDIA)
    assert not fits_inline(command, build(dropped_with - 1), screenshot=MEDIA)
    assert (
        success_response(
            command,
            result={**build(dropped_with), "metrics": _WIDEST_METRICS},
            screenshot=MEDIA,
        ).content_bytes()
        <= MAX_INLINE_RESPONSE_BYTES
    )


def _synthetic_condensed_state(count: int) -> AccessibilityState:
    """Build a realistic mixed AX tree (75% passive nodes, 20% buttons/links, 5% text inputs)."""
    window = DesktopRect(0, 0, 1440, 900)
    elements: list[AccessibilityElement] = [
        AccessibilityElement(0, 0, None, "AXWindow", None, "Workspace", None, True, False, window, ()),
    ]
    for index in range(1, count):
        slot = index % 20
        rect = DesktopRect(20 + (index % 10) * 100, 40 + (index // 10) * 20, 90, 24)
        if slot < 15:
            role = ("AXStaticText", "AXGroup", "AXScrollArea", "AXLayoutArea")[slot % 4]
            elements.append(
                AccessibilityElement(index, 2, 0, role, None, f"Item {index}", None, True, False, rect, ()),
            )
        elif slot < 19:
            role = "AXButton" if slot % 2 == 0 else "AXLink"
            actions = ("AXPress",) if slot < 17 else ()
            elements.append(
                AccessibilityElement(index, 2, 0, role, None, f"Btn {index}", None, True, False, rect, actions),
            )
        else:
            elements.append(
                AccessibilityElement(
                    index,
                    2,
                    0,
                    "AXTextField",
                    None,
                    f"Input {index}",
                    f"v{index}",
                    True,
                    True,
                    rect,
                    (),
                ),
            )
    return AccessibilityState("a" * 32, "com.example.App", "Workspace", window, tuple(elements), False)


def test_condensed_350_element_tree_fits_comfortably_within_inline_budget() -> None:
    """350 condensed elements plus screenshot metadata fit within MAX_INLINE_RESPONSE_BYTES."""
    assert _MAX_ACCESSIBILITY_ELEMENTS == 350
    command = replace(
        _command("get_app_state", request_id=_longest_request_id("ax-")),
        session_id=_LONGEST_SESSION_ID,
    )
    state = _synthetic_condensed_state(_MAX_ACCESSIBILITY_ELEMENTS)
    condensed_result = {"action": "get_app_state", "state": state.to_result()}

    assert fits_inline(command, condensed_result, screenshot=MEDIA)
    reply_bytes = success_response(
        command,
        result={**condensed_result, "metrics": _WIDEST_METRICS},
        screenshot=MEDIA,
    ).content_bytes()
    assert reply_bytes <= MAX_INLINE_RESPONSE_BYTES

    # With include_bounds=True on every passive node, leftmost_fitting still enforces the inline cap.
    with_bounds_result = {"action": "get_app_state", "state": state.to_result(include_bounds=True)}
    assert not fits_inline(command, with_bounds_result, screenshot=MEDIA)
    total = len(state.elements)

    def build(dropped: int) -> dict[str, object]:
        trimmed = replace(state, elements=state.elements[: total - dropped], truncated=True, stability="truncated")
        return {"action": "get_app_state", "state": trimmed.to_result(include_bounds=True)}

    dropped = leftmost_fitting(command, 1, total, build, screenshot=MEDIA)
    assert 0 < dropped < total
    assert fits_inline(command, build(dropped), screenshot=MEDIA)
    assert not fits_inline(command, build(dropped - 1), screenshot=MEDIA)
