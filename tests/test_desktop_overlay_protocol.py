"""Bound visual guidance and local confirmation at both ends of a desktop command."""

from __future__ import annotations

import json

import pytest

from mindroom.custom_tools.desktop import DesktopTools
from mindroom.desktop import protocol
from mindroom.desktop.protocol import (
    DesktopCommand,
    DesktopProtocolError,
    DesktopResponse,
    desktop_observation_mode,
    desktop_settle_ms,
    normalize_gui_control_action,
    validate_batch_steps,
)
from mindroom.tool_system.invocation import parse_tool_arguments
from tests.agent_tool_helpers import toolkit_offers
from tests.test_desktop_tool import _configured_tool, _route_desktop_requests

_TARGET = {"app": "primary-screen", "state_id": "s1"}
_RECT = {"kind": "rect", "x": 700, "y": 900, "width": 300, "height": 100}
_CIRCLE = {"kind": "circle", "cx": 500, "cy": 500, "r": 500}
_ARROW = {"kind": "arrow", "x1": 0, "y1": 1000, "x2": 1000, "y2": 0}
_LABEL = {"kind": "label", "x": 0, "y": 0, "text": "1. Format → Legend"}
_CLICK = {"x": 50, "y": 900}
_DRAG = {"start_x": 50, "start_y": 900, "end_x": 1, "end_y": 2}


def test_overlay_actions_are_standalone_controls_without_follow_up_observation() -> None:
    """Only drawing requires app authorization and a fresh observation; clearing still requires control."""
    overlays = protocol.DESKTOP_OVERLAY_ACTIONS
    assert overlays == {"annotate", "clear_annotations"}
    assert overlays <= set(protocol.DESKTOP_NATIVE_CONTROL_ACTIONS)
    assert overlays <= protocol.DESKTOP_CONTROL_ACTIONS
    assert overlays & protocol.DESKTOP_APP_ACTIONS == {"annotate"}
    for action in overlays:
        assert desktop_observation_mode(action) == "both"
        for mode in ("none", "tree", "screenshot"):
            with pytest.raises(DesktopProtocolError):
                desktop_observation_mode(action, mode)
        with pytest.raises(DesktopProtocolError):
            desktop_settle_ms(action, 0, supplied=True)
        with pytest.raises(DesktopProtocolError):
            validate_batch_steps([{"action": action, "primitives": [_RECT]}])


def test_tool_advertises_overlays_only_on_standalone_desktop_control() -> None:
    """The model can clear without an app; no overlay fields or actions leak into steps or reads."""
    tool = DesktopTools()
    control = toolkit_offers(tool, "desktop_control").parameters
    props = control["properties"]
    step = props["steps"]["items"]["properties"]
    read = toolkit_offers(tool, "desktop_read").parameters["properties"]
    extras = {"primitives", "annotation_id", "ttl_ms", "confirm"}
    assert control["required"] == ["action"]
    assert extras <= props.keys()
    assert props["primitives"]["items"]["additionalProperties"] is False
    assert props["primitives"]["maxItems"] == 10
    assert {"strokeWidth", "fillAlpha"} <= props["primitives"]["items"]["properties"].keys()
    for other in (step, read):
        assert extras.isdisjoint(other)
        assert protocol.DESKTOP_OVERLAY_ACTIONS.isdisjoint(other["action"]["enum"])


@pytest.mark.asyncio
async def test_overlay_tool_round_trip_without_screenshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start from model JSON and verify normalized wire parameters, bounded ownership, and successful receipts."""
    tool = toolkit_offers(_configured_tool(monkeypatch), "desktop_control")
    shapes = [
        {**_RECT, "color": "red", "strokeWidth": 8, "fillAlpha": 0.35},
        {**_CIRCLE, "color": "violet", "strokeWidth": 1, "fillAlpha": 0},
        {**_ARROW, "color": "amber", "strokeWidth": 2.5},
        {**_LABEL, "color": "green"},
    ]
    draw = {**_TARGET, "primitives": shapes}
    reply = DesktopResponse("req", "s", True, {"action_completed": True})
    request = _route_desktop_requests(monkeypatch, reply, reply, reply)
    for action, raw, expected in (
        ("annotate", {**draw, "observation": "both"}, {**draw, "ttl_ms": 10000}),
        ("clear_annotations", {"annotation_id": "null"}, {"annotation_id": "null"}),
        ("clear_annotations", {}, {}),
    ):
        parsed = parse_tool_arguments(json.dumps({"action": action, **raw}), tool)
        assert isinstance(parsed, dict)
        result = await tool.entrypoint(**parsed)
        assert json.loads(result.content)["status"] == "ok"
        sent = request.await_args.args[1]
        command = DesktopCommand.from_content(json.loads(json.dumps(sent.to_content())))
        assert command.action == action
        assert command.parameters == expected
        assert protocol.normalize_overlay_action(action, command.parameters) == expected
    assert request.await_count == 3


@pytest.mark.parametrize("ttl", [1000, 60000])
def test_normalization_preserves_identifiers_and_unicode_within_bounds(ttl: int) -> None:
    """Boundary values round-trip, and a mutation to the input cannot replace a validated primitive."""
    label = {**_LABEL, "text": "é" * 160}
    raw = {
        **_TARGET,
        "app": "com.example.Editor",
        "annotation_id": "A-2_" * 16,
        "ttl_ms": ttl,
        "primitives": [label] * 10,
    }
    normalized = protocol.normalize_overlay_action("annotate", raw)
    label["text"] = "changed"
    assert normalized["primitives"][0]["text"] == "é" * 160
    assert normalized["ttl_ms"] == ttl
    assert normalized["annotation_id"] == raw["annotation_id"]
    assert protocol.normalize_overlay_action("annotate", normalized) == normalized


@pytest.mark.parametrize("missing", ["app", "state_id", "primitives"])
def test_annotation_requires_complete_target_and_content(missing: str) -> None:
    """The paired helper never guesses a missing target, observation or primitive list."""
    raw = {**_TARGET, "primitives": [_ARROW]}
    del raw[missing]
    with pytest.raises(DesktopProtocolError):
        protocol.normalize_overlay_action("annotate", raw)


@pytest.mark.parametrize(
    "bad",
    [
        {"app": "  "},
        {"state_id": ""},
        {"app": "x\t"},
        {"state_id": "s" * 257},
        {"ttl_ms": 999},
        {"ttl_ms": 60001},
        {"ttl_ms": True},
        {"ttl_ms": 1000.0},
        {"annotation_id": None},
        {"annotation_id": "X" * 65},
        {"annotation_id": "unsafe/1"},
        {"settle_ms": 0},
        {"confirm": True},
        {"display_id": "abc"},
        {"window_id": 22},
        {"primitives": []},
        {"primitives": [_RECT] * 11},
        {"primitives": "[]"},
        {"primitives": [None]},
    ],
)
def test_malformed_overlay_envelopes(bad: dict[str, object]) -> None:
    """An exact overlay envelope cannot retarget an observation or smuggle extra control options."""
    with pytest.raises(DesktopProtocolError):
        protocol.normalize_overlay_action("annotate", {**_TARGET, "primitives": [_RECT], **bad})
    with pytest.raises(DesktopProtocolError):
        protocol.normalize_overlay_action("clear_annotations", bad)


@pytest.mark.parametrize(
    "shape",
    [
        {"kind": []},
        {"kind": "pulse"},
        {"kind": "rect", "x": 3, "y": 5},
        {**_RECT, "x": -1},
        {**_RECT, "width": 0},
        {**_RECT, "width": 301},
        {**_RECT, "height": 101},
        {**_CIRCLE, "cx": 499},
        {**_CIRCLE, "cy": 501},
        {**_CIRCLE, "r": 0},
        {**_CIRCLE, "r": True},
        {**_ARROW, "x1": 1.0},
        {**_ARROW, "y2": 1001},
        {**_ARROW, "x2": 0, "y2": 1000},
        {**_ARROW, "fillAlpha": 0.1},
        {**_ARROW, "color": "teal"},
        {**_ARROW, "stroke_width": 1},
        {**_RECT, "strokeWidth": 0.9},
        {**_RECT, "strokeWidth": 9},
        {**_RECT, "strokeWidth": True},
        {**_RECT, "fillAlpha": -0.1},
        {**_RECT, "fillAlpha": 0.36},
        {**_RECT, "fillAlpha": float("nan")},
        {**_RECT, "strokeWidth": float("inf")},
        {**_LABEL, "strokeWidth": 2},
        {**_LABEL, "summary": "x"},
    ],
)
def test_malformed_primitive_rejects_whole_group(shape: dict[str, object]) -> None:
    """Reject invalid numbers, shapes, styles and extents, even after a valid primitive."""
    with pytest.raises(DesktopProtocolError):
        protocol.normalize_overlay_action("annotate", {**_TARGET, "primitives": [_LABEL, shape]})


@pytest.mark.parametrize(
    "text",
    [" ", "x" * 161, "x\n", "x\x00", "x\u202e", "x\u2066", "x\u2028", "x\ud800", "Bearer test12345678"],
)
def test_unsafe_label_is_rejected_without_echo(text: str) -> None:
    """Never include the supplied label in the protocol rejection."""
    with pytest.raises(DesktopProtocolError) as error:
        protocol.normalize_overlay_action("annotate", {**_TARGET, "primitives": [{**_LABEL, "text": text}]})
    if text.strip():
        assert text not in str(error.value)


@pytest.mark.parametrize(("action", "target"), [("click", _CLICK), ("double_click", _CLICK), ("drag", _DRAG)])
@pytest.mark.asyncio
async def test_confirmation_round_trips_only_on_standalone_pointer_input(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    target: dict[str, int],
) -> None:
    """Do not strip the gate during normalization, dispatch or a helper version mismatch."""
    args = {**target, "confirm": True}
    expected = normalize_gui_control_action(action, args)
    assert expected["confirm"] is True
    with pytest.raises(DesktopProtocolError):
        validate_batch_steps([{"action": action, **args}])
    request = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r", "s", False, error="Unexpected desktop parameters: confirm."),
    )
    result = await _configured_tool(monkeypatch).desktop_control(action, **_TARGET, **args)
    assert json.loads(result.content)["status"] == "error"
    request.assert_awaited_once()
    command = DesktopCommand.from_content(request.await_args.args[1].to_content())
    assert command.parameters == {**_TARGET, **expected}


@pytest.mark.asyncio
async def test_tool_rejects_invalid_requests_before_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """No implicit all-clear, dropped confirmation or cross-action option can reach the transport."""
    tool = toolkit_offers(_configured_tool(monkeypatch), "desktop_control")
    request = _route_desktop_requests(monkeypatch)
    for action, raw in (
        ("annotate", {"primitives": [_LABEL]}),
        ("annotate", {**_TARGET, "primitives": [_LABEL], "observation": "none"}),
        ("annotate", {**_TARGET, "primitives": [_LABEL], "settle_ms": 0}),
        ("annotate", {**_TARGET, "primitives": [_LABEL], "x": 1}),
        ("clear_annotations", {"app": "primary-screen"}),
        ("clear_annotations", {"state_id": "s1"}),
        ("clear_annotations", {"annotation_id": None}),
        ("launch_app", {"app": "primary-screen", "annotation_id": "a"}),
        ("launch_app", {"app": "primary-screen", "confirm": True}),
        ("hover", {**_TARGET, **_CLICK, "confirm": True}),
        ("drag", {**_TARGET, **_DRAG, "confirm": True, "waypoints": [_CLICK]}),
        ("click_element", {**_TARGET, "element_index": 1, "confirm": True}),
        ("click", {**_TARGET, **_CLICK, "ttl_ms": 10000}),
        *(("click", {**_TARGET, **_CLICK, "confirm": bad}) for bad in (0, 1, False, "true", None)),
    ):
        parsed = parse_tool_arguments(json.dumps({"action": action, **raw}), tool)
        assert isinstance(parsed, dict)
        result = await tool.entrypoint(**parsed)
        assert json.loads(result.content)["status"] == "error"
    request.assert_not_awaited()


def test_confirmed_drag_must_not_hide_a_path_behind_its_endpoints() -> None:
    """The native pill describes a straight drag, not an arbitrary lasso."""
    args = {**_DRAG, "confirm": True}
    assert normalize_gui_control_action("drag", {**args, "waypoints": []})["confirm"] is True
    with pytest.raises(DesktopProtocolError, match="waypoints"):
        normalize_gui_control_action("drag", {**args, "waypoints": [_CLICK]})
