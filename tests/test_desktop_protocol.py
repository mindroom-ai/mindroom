"""Tests for the versioned Matrix desktop wire protocol."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import cast

import pytest

from mindroom.custom_tools.desktop import _DESKTOP_CONTROL_PARAMETERS, _action_parameters, _AppArguments
from mindroom.desktop.accessibility import InputDestination
from mindroom.desktop.gui_actions import execute_fallback_control, execute_semantic_control
from mindroom.desktop.protocol import (
    _BATCH_STEP_ACTIONS,
    _MAX_BATCH_TOTAL_WAIT_MS,
    DEFAULT_WAIT_FOR_TIMEOUT_MS,
    DESKTOP_APP_ACTIONS,
    DESKTOP_APP_CONTROL_ACTIONS,
    DESKTOP_CONTROL_ACTIONS,
    DESKTOP_DISCONNECT_CONFIRMED_EVENT_TYPE,
    DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE,
    DESKTOP_GUI_CONTROL_ACTIONS,
    DESKTOP_NATIVE_CONTROL_ACTIONS,
    DESKTOP_PAIRING_CONFIRM_EVENT_TYPE,
    DESKTOP_PAIRING_CONFIRMED_EVENT_TYPE,
    DESKTOP_SEMANTIC_CONTROL_ACTIONS,
    DESKTOP_SETUP_OFFER_EVENT_TYPE,
    DESKTOP_SETUP_REQUEST_EVENT_TYPE,
    MAX_BATCH_STEP_WAIT_MS,
    MAX_BATCH_STEPS,
    MAX_COMMAND_TTL_MS,
    MAX_SETTLE_MS,
    MAX_SHELL_OUTPUT_BYTES,
    MAX_WAIT_FOR_TIMEOUT_MS,
    SHELL_OUTPUT_MIME_TYPE,
    DesktopAppStateOptions,
    DesktopCommand,
    DesktopDisconnectConfirmed,
    DesktopDisconnectRequest,
    DesktopPairingAccepted,
    DesktopPairingClaim,
    DesktopPairingConfirm,
    DesktopPairingConfirmed,
    DesktopPairingMetadata,
    DesktopProtocolError,
    DesktopResponse,
    DesktopSetupDescriptor,
    DesktopSetupOffer,
    DesktopSetupRequest,
    DesktopTargetedDeviceRequest,
    EncryptedDesktopMedia,
    desktop_app_state_options,
    desktop_full_state,
    desktop_observation_mode,
    desktop_pairing_verification,
    desktop_settle_ms,
    desktop_wait_for_timeout_ms,
    desktop_wait_state,
    desktop_window_id,
    normalize_gui_control_action,
    validate_batch_steps,
)
from tests.desktop_helpers import APP_ID, FakeProvider
from tests.desktop_helpers import _command as _helper_command


def test_native_setup_descriptor_preserves_exact_pairing_scope() -> None:
    """Native setup imports one explicit controller and requester-agent scope."""
    descriptor = DesktopSetupDescriptor(
        homeserver="https://matrix.example.org",
        user_id="@alice:example.org",
        code="pairing-code",
        controller_user_id="@computer:example.org",
        controller_device_id="CLOUD",
        controller_ed25519="fingerprint",
        requester_id="@alice:example.org",
        agent_name="computer",
        cloudflare_access=False,
    )
    content = descriptor.to_content()
    assert DesktopSetupDescriptor.from_content(content) == descriptor
    local = {**content, "homeserver": "http://localhost:8008"}
    assert DesktopSetupDescriptor.from_content(local).homeserver == "http://localhost:8008"
    for change in (
        {"v": True},
        {"kind": "another_setup"},
        {"unknown": "value"},
        {"cloudflare_access": "false"},
        {"homeserver": "https://matrix.example.org@evil.example"},
        {"homeserver": "https://m\u0430trix.example.org"},  # Cyrillic a
        {"homeserver": "http://matrix.example.org"},
    ):
        with pytest.raises(DesktopProtocolError):
            DesktopSetupDescriptor.from_content({**content, **change})


def test_pairing_claim_contains_only_protocol_version_and_token() -> None:
    """Device identity comes from the authenticated Olm envelope, not claim content."""
    claim = DesktopPairingClaim("short-lived-code")

    assert DesktopPairingClaim.from_content(claim.to_content()) == claim
    assert set(claim.to_content()) == {"v", "token"}
    assert desktop_pairing_verification(claim.token, "first-key") != desktop_pairing_verification(
        claim.token,
        "second-key",
    )


def test_pairing_acknowledgement_round_trips_without_bearer_token() -> None:
    """Controller acknowledgement correlates without echoing the code."""
    acknowledgement = DesktopPairingAccepted("VERIFY123")

    assert DesktopPairingAccepted.from_content(acknowledgement.to_content()) == acknowledgement
    assert "token" not in acknowledgement.to_content()


def _media() -> EncryptedDesktopMedia:
    return EncryptedDesktopMedia(
        url="mxc://example.org/screenshot",
        key="secret-key",
        iv="initialization-vector",
        sha256="ciphertext-hash",
        mime_type="image/jpeg",
        size=123,
    )


def _command() -> DesktopCommand:
    return DesktopCommand(
        request_id="request-1",
        session_id="session-1",
        sequence=7,
        issued_at_ms=1_000,
        expires_at_ms=2_000,
        action="click",
        requester_id="@alice:example.org",
        agent_name="computer",
        parameters={"x": 10, "y": 20, "button": "left"},
    )


def test_command_round_trip_preserves_authorization_provenance() -> None:
    """Commands retain their caller, agent, expiry, sequence, and parameters."""
    command = _command()

    assert DesktopCommand.from_content(command.to_content()) == command


@pytest.mark.parametrize("action", ["browser_observe", "browser_control"])
def test_browser_commands_share_the_pinned_desktop_wire_protocol(action: str) -> None:
    """Browser-native calls retain the same Matrix identity and replay envelope."""
    command = DesktopCommand(
        request_id="browser-request",
        session_id="browser-session",
        sequence=3,
        issued_at_ms=1_000,
        expires_at_ms=2_000,
        action=action,
        requester_id="@alice:example.org",
        agent_name="computer",
        parameters={
            "browser_action": "snapshot" if action == "browser_observe" else "navigate",
            "browser_parameters": {"targetId": "1"},
        },
    )

    assert DesktopCommand.from_content(command.to_content()) == command


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("action", "shell", "Unsupported desktop action"),
        ("action", "check_direct_capture", "Unsupported desktop action"),
        ("sequence", -1, "non-negative"),
        ("expires_at_ms", 1_000, "TTL"),
        ("expires_at_ms", 1_000 + MAX_COMMAND_TTL_MS + 1, "TTL"),
    ],
)
def test_command_rejects_unsafe_or_unbounded_values(field: str, value: object, match: str) -> None:
    """The local bridge never receives unsupported actions or invalid replay metadata."""
    content = _command().to_content()
    content[field] = value

    with pytest.raises(DesktopProtocolError, match=match):
        DesktopCommand.from_content(content)


@pytest.mark.parametrize(
    ("parameters", "match"),
    [
        ({"text": "x" * (16 * 1024 + 1)}, "encoded bytes"),
        ({"x": float("nan")}, "finite JSON"),
        ({"nested": object()}, "finite JSON"),
    ],
)
def test_command_rejects_oversized_or_non_json_parameters(
    parameters: dict[str, object],
    match: str,
) -> None:
    """Pinned senders still cannot make the local bridge process unbounded command data."""
    content = _command().to_content()
    content["parameters"] = parameters

    with pytest.raises(DesktopProtocolError, match=match):
        DesktopCommand.from_content(content)


def test_success_response_round_trip_includes_encrypted_media() -> None:
    """Successful screenshots use the strict Matrix encrypted-file shape."""
    response = DesktopResponse(
        request_id="request-1",
        session_id="session-1",
        ok=True,
        result={"screen": {"width": 1920, "height": 1080}},
        screenshot=_media(),
    )

    assert DesktopResponse.from_content(response.to_content()) == response
    assert response.to_content()["screenshot"] == {
        "url": "mxc://example.org/screenshot",
        "key": {
            "alg": "A256CTR",
            "ext": True,
            "k": "secret-key",
            "key_ops": ["encrypt", "decrypt"],
            "kty": "oct",
        },
        "iv": "initialization-vector",
        "hashes": {"sha256": "ciphertext-hash"},
        "v": "v2",
        "mimetype": "image/jpeg",
        "size": 123,
    }


@pytest.mark.parametrize(
    "content",
    [
        DesktopResponse(request_id="r", session_id="s", ok=True, error="bad").to_content(),
        DesktopResponse(request_id="r", session_id="s", ok=False).to_content(),
        DesktopResponse(request_id="r", session_id="s", ok=False, error="bad", screenshot=_media()).to_content(),
    ],
)
def test_response_rejects_inconsistent_success_state(content: dict[str, object]) -> None:
    """Peers cannot combine success, failure, and screenshot fields ambiguously."""
    with pytest.raises(DesktopProtocolError):
        DesktopResponse.from_content(content)


def test_encrypted_media_requires_matrix_uri_and_expected_key_algorithm() -> None:
    """Only bounded Matrix media encrypted with the declared algorithm is accepted."""
    content = _media().to_content()
    content["url"] = "https://example.org/screenshot"

    with pytest.raises(DesktopProtocolError, match="mxc://"):
        EncryptedDesktopMedia.from_content(content)

    content = _media().to_content()
    assert isinstance(content["key"], dict)
    content["key"]["alg"] = "none"

    with pytest.raises(DesktopProtocolError, match="A256CTR"):
        EncryptedDesktopMedia.from_content(content)


@pytest.mark.parametrize(("key_field", "value"), [("kty", "RSA"), ("ext", False)])
def test_encrypted_media_rejects_keys_the_serializer_never_emits(key_field: str, value: object) -> None:
    """Receivers accept only the octet, extractable key description the shared serializer writes."""
    content = _media().to_content()
    assert isinstance(content["key"], dict)
    content["key"][key_field] = value

    with pytest.raises(
        DesktopProtocolError,
        match=r"^screenshot\.key must describe an extractable A256CTR octet key\.$",
    ):
        EncryptedDesktopMedia.from_content(content)


def test_encrypted_media_rejects_envelope_versions_the_serializer_never_emits() -> None:
    """Receivers accept only the encrypted-file version the shared serializer writes."""
    with pytest.raises(DesktopProtocolError, match=r"^screenshot\.v must be v2\.$"):
        EncryptedDesktopMedia.from_content({**_media().to_content(), "v": "v1"})


@pytest.mark.parametrize(
    ("action", "parameters"),
    [
        ("run_shell", {"command": "make test", "timeout_seconds": 5}),
        ("check_shell", {"handle": "shell:0123abcd"}),
        ("kill_shell", {"handle": "shell:0123abcd", "force": True}),
    ],
)
def test_shell_handle_actions_share_the_pinned_wire_protocol(action: str, parameters: dict[str, object]) -> None:
    """Starting, polling, and stopping a local command all travel as ordinary replay-protected commands."""
    command = replace(_command(), action=action, parameters=parameters)

    assert DesktopCommand.from_content(command.to_content()) == command


def test_shell_output_attachment_descriptor_is_distinct_from_screenshots() -> None:
    """Output attachments carry bounded text only, and screenshot fields still carry images only."""
    output = replace(_media(), mime_type=SHELL_OUTPUT_MIME_TYPE, size=MAX_SHELL_OUTPUT_BYTES)
    content = output.to_content()

    assert EncryptedDesktopMedia.from_content(content, kind="output_attachment") == output
    with pytest.raises(DesktopProtocolError, match=r"screenshot\.mimetype"):
        EncryptedDesktopMedia.from_content(content)
    with pytest.raises(DesktopProtocolError, match=r"output_attachment\.mimetype"):
        EncryptedDesktopMedia.from_content(_media().to_content(), kind="output_attachment")
    with pytest.raises(DesktopProtocolError, match=r"output_attachment\.size"):
        EncryptedDesktopMedia.from_content({**content, "size": MAX_SHELL_OUTPUT_BYTES + 1}, kind="output_attachment")
    with pytest.raises(DesktopProtocolError, match=r"output_attachment\.url"):
        EncryptedDesktopMedia.from_content({**content, "url": "https://example.org/x"}, kind="output_attachment")


def test_response_content_bytes_match_the_olm_plaintext_serializer() -> None:
    """The inline limit is measured with the ASCII-escaping serializer nio uses before Olm encryption."""
    response = DesktopResponse(
        request_id="request-1",
        session_id="session-1",
        ok=True,
        result={"output": "\x01é😀\n"},
    )

    expected = len(json.dumps(response.to_content(), separators=(",", ":")).encode())
    assert response.content_bytes() == expected
    assert expected > len(json.dumps(response.to_content(), ensure_ascii=False, separators=(",", ":")).encode())


def test_olm_setup_and_disconnect_requests_round_trip_and_validate() -> None:
    """Olm setup and disconnect requests enforce version 1, bounded nonces, and agent names."""
    assert DESKTOP_SETUP_REQUEST_EVENT_TYPE == "io.mindroom.desktop.setup_request.v1"
    assert DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE == "io.mindroom.desktop.disconnect_request.v1"
    nonce = "nonce-0123456789"
    for cls in (DesktopSetupRequest, DesktopDisconnectRequest):
        req = cls(nonce=nonce, agent_name="computer")
        content = req.to_content()
        assert content == {"v": 1, "nonce": nonce, "agent_name": "computer"}
        assert cls.from_content(content) == req
        for change in (
            {"v": 2},
            {"v": True},
            {"nonce": "short"},
            {"nonce": " " * 20},
            {"nonce": "x" * 129},
            {"nonce": 123},
            {"agent_name": "   "},
            {"agent_name": "a" * 129},
            {"agent_name": None},
        ):
            with pytest.raises(DesktopProtocolError):
                cls.from_content({**content, **change})


def test_olm_setup_offer_round_trips_and_enforces_eligibility_invariants() -> None:
    """Setup offers strictly separate eligible pairing codes from ineligible error replies."""
    assert DESKTOP_SETUP_OFFER_EVENT_TYPE == "io.mindroom.desktop.setup_offer.v1"
    nonce = "nonce-0123456789"
    eligible = DesktopSetupOffer(
        nonce=nonce,
        agent_name="computer",
        eligible=True,
        homeserver="https://matrix.example.org",
        user_id="@alice:example.org",
        code="short-lived-code",
        cloudflare_access=True,
    )
    content = eligible.to_content()
    assert content["v"] == 1
    assert DesktopSetupOffer.from_content(content) == eligible
    assert DesktopSetupOffer.from_content({**content, "homeserver": "http://localhost:8008"}).homeserver == (
        "http://localhost:8008"
    )

    ineligible = DesktopSetupOffer(
        nonce=nonce,
        agent_name="computer",
        eligible=False,
        error="Desktop pairing is disabled.",
    )
    ineligible_content = ineligible.to_content()
    assert ineligible_content["v"] == 1
    assert DesktopSetupOffer.from_content(ineligible_content) == ineligible

    for payload in (
        {**content, "v": 2},
        {**content, "nonce": "too-short"},
        {**content, "eligible": "true"},
        {**content, "cloudflare_access": "false"},
        {**content, "error": "should not be present"},
        {**content, "code": None},
        {**content, "user_id": None},
        {**content, "homeserver": "http://matrix.example.org"},
        {**content, "homeserver": "https://matrix.example.org@evil.example"},
        {**ineligible_content, "error": None},
        {**ineligible_content, "error": "   "},
        {**ineligible_content, "code": "leaked-code"},
    ):
        with pytest.raises(DesktopProtocolError):
            DesktopSetupOffer.from_content(payload)


def test_olm_pairing_confirm_and_status_responses_round_trip_and_validate() -> None:
    """Confirmation requests and ok/error status replies enforce version 1 and strict invariants."""
    assert DESKTOP_PAIRING_CONFIRM_EVENT_TYPE == "io.mindroom.desktop.pairing_confirm.v1"
    assert DESKTOP_PAIRING_CONFIRMED_EVENT_TYPE == "io.mindroom.desktop.pairing_confirmed.v1"
    assert DESKTOP_DISCONNECT_CONFIRMED_EVENT_TYPE == "io.mindroom.desktop.disconnect_confirmed.v1"
    nonce = "nonce-0123456789"
    code = "pair-code"
    confirm = DesktopPairingConfirm(
        nonce=nonce,
        token=code,
        verification="ABCDEF0123456789",
        device_id="HELPER1",
        device_ed25519="helper-key",
    )
    confirm_content = confirm.to_content()
    assert confirm_content["v"] == 1
    assert "multi_computer" not in confirm_content
    assert DesktopPairingConfirm.from_content(confirm_content) == confirm
    multi = replace(confirm, multi_computer=True)
    assert multi.to_content()["multi_computer"] is True
    assert DesktopPairingConfirm.from_content(multi.to_content()) == multi
    for change in (
        {"v": 2},
        {"nonce": "   "},
        {"token": ""},
        {"token": "t" * 257},
        {"verification": "v" * 65},
        {"device_id": "d" * 257},
        {"device_ed25519": "k" * 257},
        {"multi_computer": "true"},
        {"multi_computer": 1},
        {"multi_computer": None},
    ):
        with pytest.raises(DesktopProtocolError):
            DesktopPairingConfirm.from_content({**confirm_content, **change})
    with pytest.raises(DesktopProtocolError, match="label cannot start with 'pair:'"):
        DesktopPairingConfirm.from_content({**confirm_content, "label": " PaIr:desk "})

    for cls in (DesktopPairingConfirmed, DesktopDisconnectConfirmed):
        ok_reply = cls(nonce=nonce, agent_name="computer", ok=True)
        err_reply = cls(nonce=nonce, agent_name="computer", ok=False, error="rejected")
        assert ok_reply.to_content()["v"] == 1
        assert cls.from_content(ok_reply.to_content()) == ok_reply
        assert cls.from_content(err_reply.to_content()) == err_reply
        for bad in (
            {**ok_reply.to_content(), "v": 2},
            {**ok_reply.to_content(), "ok": "true"},
            {**ok_reply.to_content(), "error": "unexpected"},
            {**err_reply.to_content(), "error": None},
            {**err_reply.to_content(), "error": "   "},
            {**err_reply.to_content(), "nonce": "short"},
            {**err_reply.to_content(), "agent_name": "a" * 129},
        ):
            with pytest.raises(DesktopProtocolError):
                cls.from_content(bad)


def test_observation_mode_and_settle_ms_validation() -> None:
    """observation='none' and settle_ms are restricted to app control actions with bounded values."""
    assert "click" in DESKTOP_APP_CONTROL_ACTIONS
    assert "browser_control" not in DESKTOP_APP_CONTROL_ACTIONS
    assert desktop_observation_mode("click", "none") == "none"
    assert desktop_observation_mode("launch_app", "none") == "none"

    for action, value, pattern in (
        ("click", "invalid", "none, tree, screenshot, or both"),
        ("screenshot", "none", "screenshot action requires a screenshot"),
        ("get_app_state", "none", "get_app_state action requires an observation"),
        ("status", "none", "requires an application action"),
        ("list_folders", "none", "requires an application action"),
        ("browser_control", "none", "requires an application action"),
    ):
        with pytest.raises(DesktopProtocolError, match=pattern):
            desktop_observation_mode(action, value)

    assert desktop_settle_ms("screenshot", None, supplied=False) == 0
    assert desktop_settle_ms("click", 0, supplied=True, mode="none") == 0
    assert desktop_settle_ms("click", MAX_SETTLE_MS, supplied=True, mode="screenshot") == MAX_SETTLE_MS

    for action, value, supplied, mode, pattern in (
        ("click", None, True, "both", "integer from 0 to 2000"),
        ("click", True, True, "both", "integer from 0 to 2000"),
        ("click", -1, True, "both", "integer from 0 to 2000"),
        ("click", MAX_SETTLE_MS + 1, True, "both", "integer from 0 to 2000"),
        ("screenshot", 0, True, "screenshot", "requires an application control action"),
        ("get_app_state", 500, True, "both", "requires an application control action"),
        ("list_folders", 100, True, "both", "requires an application control action"),
        ("browser_control", 100, True, "both", "requires an application control action"),
        ("click", 500, True, "none", "cannot be positive when observation is none"),
    ):
        with pytest.raises(DesktopProtocolError, match=pattern):
            desktop_settle_ms(action, value, supplied=supplied, mode=mode)


def test_wait_for_protocol_classification_and_parameter_validators() -> None:
    """wait_for is a read-only app action with bounded timeout_ms and present/absent state validation."""
    assert "wait_for" in DESKTOP_APP_ACTIONS
    assert "wait_for" not in DESKTOP_CONTROL_ACTIONS
    assert "wait_for" not in DESKTOP_APP_CONTROL_ACTIONS

    command = DesktopCommand(
        request_id="req-wait-1",
        session_id="sess-1",
        sequence=1,
        issued_at_ms=1_000,
        expires_at_ms=11_000,
        action="wait_for",
        requester_id="@alice:example.org",
        agent_name="computer",
        parameters={"app": "com.example.Editor", "text": "Confirm", "state": "present", "timeout_ms": 2_000},
    )
    assert DesktopCommand.from_content(command.to_content()) == command

    for mode in ("tree", "screenshot", "both"):
        assert desktop_observation_mode("wait_for", mode) == mode
    with pytest.raises(DesktopProtocolError, match="wait_for action requires an observation"):
        desktop_observation_mode("wait_for", "none")
    with pytest.raises(DesktopProtocolError, match="requires an application control action"):
        desktop_settle_ms("wait_for", 100, supplied=True, mode="both")

    assert desktop_wait_state() == "present"
    assert desktop_wait_state("present") == "present"
    assert desktop_wait_state("absent") == "absent"
    for bad_state in ("", "visible", None, 1):
        with pytest.raises(DesktopProtocolError, match="present or absent"):
            desktop_wait_state(bad_state)

    assert desktop_wait_for_timeout_ms() == DEFAULT_WAIT_FOR_TIMEOUT_MS
    assert desktop_wait_for_timeout_ms(1, supplied=True) == 1
    assert desktop_wait_for_timeout_ms(MAX_WAIT_FOR_TIMEOUT_MS, supplied=True) == MAX_WAIT_FOR_TIMEOUT_MS
    for bad_timeout in (None, True, False, 0, -5, MAX_WAIT_FOR_TIMEOUT_MS + 1, "1000"):
        with pytest.raises(DesktopProtocolError, match=f"integer from 1 to {MAX_WAIT_FOR_TIMEOUT_MS}"):
            desktop_wait_for_timeout_ms(bad_timeout, supplied=True)


def test_window_id_protocol_validation() -> None:
    """window_id is accepted only as a positive 32-bit integer on get_app_state, wait_for, and screenshot."""
    assert desktop_window_id("get_app_state", None, supplied=False) is None
    assert desktop_window_id("get_app_state", 1, supplied=True) == 1
    assert desktop_window_id("wait_for", 42, supplied=True) == 42
    assert desktop_window_id("screenshot", 0xFFFFFFFF, supplied=True) == 0xFFFFFFFF

    for action, value, supplied, pattern in (
        ("get_app_state", None, True, "positive integer"),
        ("get_app_state", 0, True, "positive integer"),
        ("get_app_state", -5, True, "positive integer"),
        ("get_app_state", True, True, "positive integer"),
        ("get_app_state", 0x100000000, True, "positive integer"),
        ("get_app_state", "42", True, "positive integer"),
        ("wait_for", 0, True, "positive integer"),
        ("click", 42, True, "only supported for get_app_state, wait_for, and screenshot"),
        ("status", 42, True, "only supported for get_app_state, wait_for, and screenshot"),
        ("list_folders", 42, True, "only supported for get_app_state, wait_for, and screenshot"),
    ):
        with pytest.raises(DesktopProtocolError, match=pattern):
            desktop_window_id(action, value, supplied=supplied)


def test_app_state_filter_options_validation() -> None:
    """get_app_state filter options validate types, bounds, action scope, and tree observation mode."""
    assert desktop_app_state_options("get_app_state", {}) == DesktopAppStateOptions()
    options = desktop_app_state_options(
        "get_app_state",
        {"interactive_only": True, "query": "Save", "root_ref": "a1b2c3d4", "include_bounds": True},
        mode="tree",
    )
    assert options == DesktopAppStateOptions(
        interactive_only=True,
        query="Save",
        root_ref="a1b2c3d4",
        include_bounds=True,
    )
    assert options._is_filtered is True
    assert desktop_app_state_options("get_app_state", {"include_bounds": True})._is_filtered is False
    assert desktop_app_state_options("screenshot", {}) == DesktopAppStateOptions()

    for action, params, mode, pattern in (
        ("screenshot", {"interactive_only": True}, "screenshot", "Unexpected desktop parameters"),
        ("click_element", {"query": "Save"}, "both", "Unexpected desktop parameters"),
        ("get_app_state", {"interactive_only": "yes"}, "both", "interactive_only must be a boolean"),
        ("get_app_state", {"include_bounds": 1}, "both", "include_bounds must be a boolean"),
        ("get_app_state", {"query": ""}, "both", "query must be a non-empty string"),
        ("get_app_state", {"query": "   "}, "both", "query must be a non-empty string"),
        ("get_app_state", {"query": "q" * 257}, "both", "query must not exceed 256"),
        ("get_app_state", {"root_ref": ""}, "both", "root_ref must be a non-empty string"),
        ("get_app_state", {"root_ref": 123}, "both", "root_ref must be a non-empty string"),
        ("get_app_state", {"interactive_only": True}, "screenshot", "require a tree observation"),
        ("get_app_state", {"query": "Save"}, "screenshot", "require a tree observation"),
        ("get_app_state", {"root_ref": "a1b2c3d4"}, "screenshot", "require a tree observation"),
        ("get_app_state", {"include_bounds": True}, "screenshot", "require a tree observation"),
    ):
        with pytest.raises(DesktopProtocolError, match=pattern):
            desktop_app_state_options(action, params, mode=mode)


def test_full_state_validation() -> None:
    """full_state accepts booleans on get_app_state and rejects non-booleans or other actions."""
    assert desktop_full_state("get_app_state", False, supplied=False) is False
    assert desktop_full_state("get_app_state", False, supplied=True) is False
    assert desktop_full_state("get_app_state", True, supplied=True) is True
    assert desktop_full_state("screenshot", False, supplied=False) is False

    for action, value, supplied, pattern in (
        ("get_app_state", "true", True, "must be a boolean"),
        ("get_app_state", 1, True, "must be a boolean"),
        ("screenshot", True, True, "requires the get_app_state action"),
        ("screenshot", False, True, "requires the get_app_state action"),
        ("list_apps", True, True, "requires the get_app_state action"),
        ("click", True, True, "requires the get_app_state action"),
    ):
        with pytest.raises(DesktopProtocolError, match=pattern):
            desktop_full_state(action, value, supplied=supplied)


def test_validate_batch_steps_normalizes_valid_steps_and_enforces_limits() -> None:
    """Every allowed batch step validates and defaults cleanly; disallowed actions, keys, and waits fail closed."""
    assert "batch" not in _BATCH_STEP_ACTIONS
    assert "launch_app" not in _BATCH_STEP_ACTIONS
    normalized = validate_batch_steps(
        [
            {"action": "click_element", "element_ref": "ref-0"},
            {"action": "set_value", "element_index": 1, "value": ""},
            {"action": "scroll_element", "element_ref": "ref-1", "direction": "down"},
            {"action": "perform_action", "element_index": 0, "action_name": "AXPress"},
            {"action": "click", "x": 10, "y": 20},
            {"action": "double_click", "x": 10, "y": 20, "button": "right"},
            {"action": "hover", "x": 50, "y": 60},
            {"action": "drag", "start_x": 1, "start_y": 2, "end_x": 3, "end_y": 4},
            {"action": "type_text", "text": "hello"},
            {"action": "keypress", "element_ref": "ref-1", "keys": ["Return"]},
        ],
        settle_ms=1_000,
    )
    assert len(normalized) == MAX_BATCH_STEPS
    assert normalized[2]["pages"] == 1
    assert normalized[4]["button"] == "left"
    assert normalized[7]["duration_ms"] == 500
    assert normalized[9] == {"action": "keypress", "element_ref": "ref-1", "keys": ["return"]}

    with_waits = validate_batch_steps(
        [
            {"action": "wait", "ms": MAX_BATCH_STEP_WAIT_MS},
            {"action": "scroll", "direction": "up", "x": 5, "y": 6},
            {"action": "wait", "ms": 500},
        ],
        settle_ms=500,
    )
    assert with_waits[1] == {"action": "scroll", "direction": "up", "pages": 1, "x": 5, "y": 6}

    for bad_steps, settle_ms, pattern in (
        ([], 0, "1 to 10"),
        ("not-a-list", 0, "1 to 10"),
        ([{"action": "wait", "ms": 1}] * (MAX_BATCH_STEPS + 1), 0, "1 to 10"),
        ([{"action": "batch", "steps": []}], 0, "Unsupported batch step 0"),
        ([{"action": "launch_app"}], 0, "Unsupported batch step 0"),
        ([{"action": "run_shell"}], 0, "Unsupported batch step 0"),
        ([{"action": "browser_control"}], 0, "Unsupported batch step 0"),
        ([{"action": "get_app_state"}], 0, "Unsupported batch step 0"),
        ([{"action": "wait", "ms": 0}], 0, "between 1 and 2000"),
        ([{"action": "wait", "ms": True}], 0, "between 1 and 2000"),
        ([{"action": "wait", "ms": MAX_BATCH_STEP_WAIT_MS + 1}], 0, "between 1 and 2000"),
        ([{"action": "wait", "ms": 100, "state_id": "s1"}], 0, "Unexpected parameters"),
        ([{"action": "click_element", "element_index": 0, "app": "com.other"}], 0, "Unexpected parameters"),
        ([{"action": "click_element"}], 0, "element_ref or element_index"),
        ([{"action": "keypress", "keys": ["command", "q"]}], 0, "not allowed"),
        ([{"action": "type_text", "text": "line1\nline2"}], 0, "control characters"),
        ([{"action": "scroll", "direction": "down", "x": 10}], 0, "supplied together"),
        (
            [{"action": "wait", "ms": 2_000}, {"action": "wait", "ms": 1_001}],
            0,
            f"exceed {_MAX_BATCH_TOTAL_WAIT_MS}ms",
        ),
        (
            [{"action": "wait", "ms": 2_000}],
            1_001,
            f"exceed {_MAX_BATCH_TOTAL_WAIT_MS}ms",
        ),
        (
            [
                {"action": "drag", "start_x": 0, "start_y": 0, "end_x": 10, "end_y": 10, "duration_ms": 2_000},
                {"action": "drag", "start_x": 0, "start_y": 0, "end_x": 10, "end_y": 10, "duration_ms": 1_001},
            ],
            0,
            f"exceed {_MAX_BATCH_TOTAL_WAIT_MS}ms",
        ),
        (
            [{"action": "drag", "start_x": 0, "start_y": 0, "end_x": 10, "end_y": 10}, {"action": "wait", "ms": 2_000}],
            501,
            f"exceed {_MAX_BATCH_TOTAL_WAIT_MS}ms",
        ),
    ):
        with pytest.raises(DesktopProtocolError, match=pattern):
            validate_batch_steps(bad_steps, settle_ms=settle_ms)


_CONTRACT_VALID_CASES: tuple[tuple[str, dict[str, object], dict[str, object]], ...] = (
    ("click_element", {"element_index": 0}, {"element_index": 0}),
    (
        "click_element",
        {"element_index": 0, "click_count": 3, "modifiers": ["Command", "Option"]},
        {"element_index": 0, "click_count": 3, "modifiers": ["cmd", "alt"]},
    ),
    ("set_value", {"element_index": 1, "value": ""}, {"element_index": 1, "value": ""}),
    (
        "scroll_element",
        {"element_index": 2, "direction": "down"},
        {"element_index": 2, "direction": "down", "pages": 1},
    ),
    (
        "perform_action",
        {"element_index": 0, "action_name": "AXPress"},
        {"element_index": 0, "action_name": "AXPress"},
    ),
    ("select_text", {"element_index": 0, "text": "Save"}, {"element_index": 0, "text": "Save"}),
    (
        "select_text",
        {"element_index": 0, "start": 0, "end": 5},
        {"element_index": 0, "start": 0, "end": 5},
    ),
    (
        "select_text",
        {"element_index": 0, "start": 3, "end": 3},
        {"element_index": 0, "start": 3, "end": 3},
    ),
    ("click", {"x": 10, "y": 20}, {"x": 10, "y": 20, "button": "left"}),
    (
        "click",
        {"x": 10, "y": 20, "button": "right", "click_count": 2, "modifiers": ["Shift"]},
        {"x": 10, "y": 20, "button": "right", "click_count": 2, "modifiers": ["shift"]},
    ),
    ("double_click", {"x": 10, "y": 20}, {"x": 10, "y": 20, "button": "left"}),
    ("hover", {"x": 50, "y": 60}, {"x": 50, "y": 60}),
    (
        "drag",
        {"start_x": 1, "start_y": 2, "end_x": 3, "end_y": 4},
        {"start_x": 1, "start_y": 2, "end_x": 3, "end_y": 4, "duration_ms": 500},
    ),
    ("type_text", {"text": "hello"}, {"text": "hello"}),
    ("type_text", {"element_index": 0, "text": "line1\nline2"}, {"element_index": 0, "text": "line1\nline2"}),
    ("paste", {"text": "a\nb\tc"}, {"text": "a\nb\tc", "format": "text"}),
    (
        "paste",
        {"element_index": 0, "text": "**bold**", "format": "md"},
        {"element_index": 0, "text": "**bold**", "format": "md"},
    ),
    ("scroll", {"element_index": 2}, {"element_index": 2}),
    ("scroll", {"element_index": 2, "direction": "up"}, {"element_index": 2, "direction": "up", "pages": 1}),
    ("scroll", {"direction": "down"}, {"direction": "down", "pages": 1}),
    ("scroll", {"direction": "left", "pixels": 2000}, {"direction": "left", "pixels": 2000}),
    ("scroll", {"direction": "up", "pages": 2, "x": 5, "y": 6}, {"direction": "up", "pages": 2, "x": 5, "y": 6}),
    ("keypress", {"keys": ["Return"]}, {"keys": ["return"]}),
    (
        "keypress",
        {"element_index": 0, "keys": ["Command", "A"]},
        {"element_index": 0, "keys": ["command", "a"]},
    ),
)

_CONTRACT_INVALID_CASES: tuple[tuple[str, dict[str, object]], ...] = (
    ("select_text", {"element_index": 0}),
    ("select_text", {"element_index": 0, "text": "hi", "start": 0, "end": 2}),
    ("select_text", {"element_index": 0, "text": "hi", "start": 0}),
    ("select_text", {"element_index": 0, "start": 0}),
    ("select_text", {"element_index": 0, "end": 4}),
    ("select_text", {"element_index": 0, "start": 5, "end": 2}),
    ("select_text", {"element_index": 0, "start": -1, "end": 2}),
    ("select_text", {"element_index": 0, "text": ""}),
    ("scroll", {"element_index": 0, "pages": 2}),
    ("scroll", {"element_index": 0, "x": 10, "y": 20}),
    ("scroll", {"element_index": 0, "direction": "down", "x": 10}),
    ("scroll", {"direction": "down", "x": 10}),
    ("scroll", {"direction": "down", "y": 20}),
    ("scroll", {"pages": 2}),
    ("scroll", {"direction": "diagonal"}),
    ("scroll", {"direction": "down", "pages": 11}),
    ("scroll", {"direction": "down", "pixels": 1, "pages": 1}),
    ("scroll", {"direction": "down", "pixels": True}),
    ("scroll", {"direction": "down", "pixels": 0}),
    ("scroll", {"direction": "down", "pixels": 2001}),
    ("scroll", {"element_index": 2, "pixels": 1}),
    ("scroll", {"direction": "down", "x": 1001, "y": 0}),
    ("click_element", {"element_index": 0, "click_count": 4}),
    ("click_element", {"element_index": 0, "click_count": True}),
    ("click_element", {"element_index": 0, "modifiers": ["cmd", "command"]}),
    ("click_element", {"element_index": 0, "modifiers": ["super"]}),
    ("click_element", {"element_index": 0, "x": 10}),
    ("click", {"x": 10, "y": 20, "button": "back"}),
    ("click", {"x": 1001, "y": 20}),
    ("hover", {"x": 10, "y": 20, "button": "right"}),
    ("drag", {"start_x": 0, "start_y": 0, "end_x": 10, "end_y": 10, "duration_ms": 50}),
    ("drag", {"start_x": 0, "start_y": 0, "end_x": 10, "end_y": 10, "duration_ms": True}),
    ("type_text", {"text": "line1\nline2"}),
    ("type_text", {"text": "bad\ttext"}),
    ("paste", {"text": "bad\x00char"}),
    ("paste", {"text": "ok", "format": "rtf"}),
    ("keypress", {"keys": ["command", "tab"]}),
    ("keypress", {"keys": ["symbolic:spotlight"]}),
    ("keypress", {"symbolic_hotkey": "lock_screen"}),
    ("keypress", {"symbolic_hotkey": "spotlight", "keys": ["tab"]}),
    ("keypress", {"symbolic_hotkey": "spotlight", "element_index": 1}),
)


def test_motion_parameters_are_bounded_and_round_trip_in_batches() -> None:
    """Wire values are normalized once, then validated again on the helper."""
    properties = cast("dict[str, dict[str, object]]", _DESKTOP_CONTROL_PARAMETERS["properties"])
    assert properties["waypoints"]["maxItems"] == 16
    assert properties["pixels"]["maximum"] == 2000
    assert properties["symbolic_hotkey"]["enum"] == [
        "input_source_next",
        "input_source_prev",
        "next_window",
        "spotlight",
    ]
    drag = {"start_x": 0, "start_y": 0, "end_x": 1000, "end_y": 1000, "duration_ms": 100}
    points = [{"x": i, "y": 1000} for i in range(16)]
    for invalid in (
        points * 2,
        [0],
        [{"x": 0}],
        [{"x": True, "y": 0}],
        [{"x": -1, "y": 0}],
        [{"x": 1, "y": 2, "z": 3}],
    ):
        with pytest.raises(DesktopProtocolError):
            normalize_gui_control_action("drag", {**drag, "waypoints": invalid})
    steps = [
        {"action": "drag", **drag, "waypoints": points},
        {"action": "scroll", "pixels": 1, "direction": "right"},
        {"action": "keypress", "symbolic_hotkey": "spotlight"},
    ]
    assert validate_batch_steps(validate_batch_steps(steps)) == steps


def _standalone_args(raw: dict[str, object]) -> _AppArguments:
    kwargs: dict[str, object] = {"app": APP_ID, "state_id": "s1"}
    for key, value in raw.items():
        kwargs["paste_format" if key == "format" else key] = value
    return _AppArguments(**kwargs)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_gui_control_action_contract_matches_across_standalone_batch_and_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone tool, batch step, and gui_actions execution share identical normalization and rejection rules."""
    monkeypatch.setattr("mindroom.desktop.macos_keycodes._current_layout_letters", lambda **_: None)
    assert set(_BATCH_STEP_ACTIONS) - {"wait", "wait_for"} == set(DESKTOP_GUI_CONTROL_ACTIONS)
    assert len(DESKTOP_GUI_CONTROL_ACTIONS) == 13

    properties = cast("dict[str, dict[str, object]]", _DESKTOP_CONTROL_PARAMETERS["properties"])
    step_schema = cast("dict[str, dict[str, object]]", properties["steps"]["items"])
    step_properties = step_schema["properties"]
    assert properties["action"]["enum"] == list(DESKTOP_NATIVE_CONTROL_ACTIONS)
    assert cast("dict[str, object]", step_properties["action"])["enum"] == list(_BATCH_STEP_ACTIONS)

    for action, raw, expected in _CONTRACT_VALID_CASES:
        assert raw.keys() <= properties.keys() & step_properties.keys()
        assert normalize_gui_control_action(action, raw) == expected
        assert _action_parameters(action, _standalone_args(raw)) == {"app": APP_ID, "state_id": "s1", **expected}
        assert validate_batch_steps([{"action": action, **raw}]) == [{"action": action, **expected}]

        provider = FakeProvider()
        runner = execute_semantic_control if action in DESKTOP_SEMANTIC_CONTROL_ACTIONS else execute_fallback_control
        cmd = _helper_command(action, parameters={"app": APP_ID, "state_id": "s1", **raw})
        await runner(provider, cmd, destination=InputDestination(APP_ID, "s1"))
        assert len(provider.calls) == 1
        assert provider.calls[0][0] == action

    # element_ref works identically on standalone and batch (including control chars in element-targeted type_text).
    for action, raw in (
        ("click_element", {"element_ref": "ref-0"}),
        ("scroll", {"element_ref": "ref-1"}),
        ("type_text", {"element_ref": "ref-2", "text": "line1\nline2"}),
    ):
        assert normalize_gui_control_action(action, raw) == raw
        assert _action_parameters(action, _standalone_args(raw)) == {"app": APP_ID, "state_id": "s1", **raw}
        assert validate_batch_steps([{"action": action, **raw}]) == [{"action": action, **raw}]

    # Wire-default invariants: standalone omits default click_count=1/modifiers=[], while explicit batch keys stay.
    assert _action_parameters(
        "click_element",
        _AppArguments(app=APP_ID, state_id="s1", element_index=0, click_count=1, modifiers=[]),
    ) == {"app": APP_ID, "state_id": "s1", "element_index": 0}
    assert _action_parameters(
        "click",
        _AppArguments(app=APP_ID, state_id="s1", x=10, y=20, click_count=1, modifiers=[]),
    ) == {"app": APP_ID, "state_id": "s1", "x": 10, "y": 20, "button": "left"}
    assert validate_batch_steps([{"action": "click_element", "element_index": 0}]) == [
        {"action": "click_element", "element_index": 0},
    ]
    assert validate_batch_steps(
        [{"action": "click_element", "element_index": 0, "click_count": 1, "modifiers": []}],
    ) == [{"action": "click_element", "element_index": 0, "click_count": 1, "modifiers": []}]

    for action, raw in _CONTRACT_INVALID_CASES:
        with pytest.raises(DesktopProtocolError):
            normalize_gui_control_action(action, raw)
        with pytest.raises(DesktopProtocolError):
            _action_parameters(action, _standalone_args(raw))
        with pytest.raises(DesktopProtocolError):
            validate_batch_steps([{"action": action, **raw}])
        provider = FakeProvider()
        runner = execute_semantic_control if action in DESKTOP_SEMANTIC_CONTROL_ACTIONS else execute_fallback_control
        cmd = _helper_command(action, parameters={"app": APP_ID, "state_id": "s1", **raw})
        with pytest.raises(DesktopProtocolError):
            await runner(provider, cmd, destination=InputDestination(APP_ID, "s1"))
        assert provider.calls == []


def test_pairing_metadata_is_additive_and_sanitized() -> None:
    """Old payloads still parse; new optional display strings are bounded and cannot carry control characters."""
    old = DesktopPairingClaim("code").to_content()
    claim = DesktopPairingClaim.from_content(
        {**old, "hostname": " mac.local ", "platform": "darwin", "label": "Desk", "computer_name": "unused"},
    )
    assert "computer_name" not in claim.to_content()
    assert claim.metadata == DesktopPairingMetadata(label="Desk", hostname="mac.local", platform="darwin")
    for invalid in ("a\nb", "a" * 256, 1, "  "):
        with pytest.raises(DesktopProtocolError, match="hostname"):
            DesktopPairingClaim.from_content({**old, "hostname": invalid})
    with pytest.raises(DesktopProtocolError, match="label cannot start with 'pair:'"):
        DesktopPairingClaim.from_content({**old, "label": " PaIr:desk "})
    assert DesktopPairingClaim.from_content({**old, "hostname": "pair:desk", "platform": "pair:mac"}).metadata == (
        DesktopPairingMetadata(hostname="pair:desk", platform="pair:mac")
    )


def test_targeted_disconnect_has_a_distinct_version_and_rename_requires_label_field() -> None:
    """Old disconnect parsers must never accept a targeted payload, and null explicitly clears a label."""
    request = DesktopTargetedDeviceRequest("nonce-test-0123456", "code", "DEVICE", "Ref_1")
    content = request.to_content()
    assert DesktopTargetedDeviceRequest.from_content(content) == request
    with pytest.raises(DesktopProtocolError, match="version"):
        DesktopDisconnectRequest.from_content(content)
    for fields in ({"device_id": " "}, {"pairing_ref": "invalid.ref"}, {"pairing_ref": None}):
        with pytest.raises(DesktopProtocolError):
            DesktopTargetedDeviceRequest.from_content({**content, **fields})
    rename = request.to_content(update_label=True)
    assert DesktopTargetedDeviceRequest.from_content(rename, update_label=True) == request
    with pytest.raises(DesktopProtocolError, match="label cannot start with 'pair:'"):
        DesktopTargetedDeviceRequest.from_content({**rename, "label": " PaIr:desk "}, update_label=True)
    del rename["label"]
    with pytest.raises(DesktopProtocolError, match="missing label"):
        DesktopTargetedDeviceRequest.from_content(rename, update_label=True)
