"""Validation, selection, and concurrency invariants for the managed Desktop roster."""

from __future__ import annotations

import asyncio
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from threading import Barrier
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from mindroom.agent_loop.run import decide_requirements
from mindroom.agent_loop.tools import dispatch_tool_calls, plan_tool_batch
from mindroom.approval.response import plan_approval_calls, timed_grant_operation
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.credentials.manager import (
    _ENCRYPTED_CREDENTIALS_MAGIC,
    CredentialsManager,
    CredentialsUnreadableError,
    get_runtime_credentials_manager,
)
from mindroom.custom_tools.browser import BrowserTools
from mindroom.custom_tools.desktop import DesktopTools
from mindroom.desktop.client import DesktopRequestError, _DeviceCapabilitiesCache
from mindroom.desktop.configuration import (
    DesktopComputerError,
    DesktopConfigurationStatus,
    desktop_configuration_state,
    resolve_desktop_computer,
)
from mindroom.desktop.credentials import load_desktop_credentials, mutate_desktop_computer, pair_desktop_computer
from mindroom.desktop.pairing import DesktopPairingError, claim_desktop_pairing, create_desktop_pairing
from mindroom.desktop.protocol import DesktopPairingMetadata, DesktopResponse, desktop_pairing_verification
from mindroom.llm.runs import RunRecord, ToolExecution
from mindroom.tool_jobs.authorization import authority_snapshot, locally_allowed
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_jobs.runtime import BackgroundOutcome
from mindroom.tool_system.construction import tool_config_signature
from mindroom.tool_system.context_scope import tool_runtime_context
from mindroom.tool_system.invocation import parse_tool_arguments
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext
from mindroom.tool_system.tool_function import ToolGate, ToolValue
from mindroom.tool_system.toolkits import toolkit_function
from mindroom.turn_restrictions import TurnRestrictions
from tests.agent_loop.helpers import context
from tests.desktop_roster_helpers import seed_desktop_document
from tests.fakes.scripted_model import tool_call
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.tool_job_helpers import job_owner, tool_job_runtime

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.desktop.protocol import DesktopCommand
    from mindroom.matrix.device_identity import PinnedMatrixDevice
    from mindroom.tool_jobs.runtime import BackgroundJob, JobGrant

_USER = "@alice:example.org"
_SCOPE = {"requester_id": _USER, "agent_name": "computer"}
_FLAT = {"device_user_id": _USER, "device_id": "ONE", "device_ed25519": "one-key"}
_ROW = {**_FLAT, "pairing_ref": "first", "paired_at_ms": 10, "updated_at_ms": 11}
_TOMBSTONE = {"v": 2, "legacy_untargeted_ok": False, "devices": []}


@pytest.mark.parametrize(
    "document",
    [
        {"api_key": "unexpected"},
        {"timeout_seconds": True},
        {"device_id": "ONE"},
        {**_TOMBSTONE, "v": 3},
        {**_TOMBSTONE, "v": 2.0},
        {**_TOMBSTONE, **_FLAT},
        {**_TOMBSTONE, "devices": {}},
        {**_TOMBSTONE, "devices": [None]},
        {**_TOMBSTONE, "devices": [{**_ROW, "device_ed25519": "  "}]},
        {**_TOMBSTONE, "devices": [{**_ROW, "timeout_seconds": True}]},
        {**_TOMBSTONE, "devices": [{**_ROW, "timeout_seconds": 121}]},
        {**_TOMBSTONE, "devices": [{**_ROW, "timeout_seconds": float("nan")}]},
        {**_TOMBSTONE, "devices": [{**_ROW, "label": "Unsafe\nAlias"}]},
        {**_TOMBSTONE, "devices": [{**_ROW, "updated_at_ms": -1}]},
        {**_TOMBSTONE, "devices": [_ROW, {**_ROW, "pairing_ref": "other"}]},
        {**_TOMBSTONE, "devices": [_ROW, {**_ROW, "device_id": "TWO"}]},
        {**_TOMBSTONE, "legacy_untargeted_ok": True},
    ],
)
def test_malformed_desktop_roster_is_never_partially_ready(document: dict[str, object]) -> None:
    """Any invalid row or envelope fails the whole scope closed, not just the bad row."""
    state = desktop_configuration_state(document)
    assert state.status is DesktopConfigurationStatus.INVALID
    assert state.devices == ()
    with pytest.raises(DesktopComputerError) as exc_info:
        resolve_desktop_computer(state, "pair:first")
    assert exc_info.value.code == "invalid_configuration"


def test_legacy_pin_has_a_stable_case_sensitive_reference() -> None:
    """Legacy documents get an exact selector without a write or a dependence on the fingerprint."""
    legacy = desktop_configuration_state({**_FLAT, "timeout_seconds": 1})
    assert legacy.legacy_untargeted_ok
    (one,) = legacy.devices
    assert one.timeout_seconds == 1
    assert one.summary.selector.startswith("pair:")
    rotated = desktop_configuration_state({**_FLAT, "device_ed25519": "different-key"})
    assert rotated.devices[0].summary.selector == one.summary.selector
    different_case = desktop_configuration_state({**_FLAT, "device_id": "one"})
    assert different_case.devices[0].summary.selector != one.summary.selector
    assert desktop_configuration_state(_TOMBSTONE).status is DesktopConfigurationStatus.SETUP_REQUIRED


@pytest.mark.parametrize("timeout", [None, 42])
def test_first_pairing_upgrades_legacy_settings_only_document(tmp_path: Path, timeout: int | None) -> None:
    """Old dashboard setup documents are not pairings, but do not prevent the first pairing."""
    paths = test_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    document = {} if timeout is None else {"timeout_seconds": timeout, "_source": "ui"}
    seed_desktop_document(manager, document, **_SCOPE)
    assert desktop_configuration_state(document).status is DesktopConfigurationStatus.SETUP_REQUIRED
    token, verification = _claim(paths, "ONE", "one-key")
    row = pair_desktop_computer(paths, **_SCOPE, token=token, verification=verification)
    assert row.timeout_seconds == timeout
    assert load_desktop_credentials(manager, **_SCOPE) == {
        "v": 2,
        "legacy_untargeted_ok": True,
        "devices": [row.to_document()],
    }


@pytest.mark.parametrize("encrypted", [False, True], ids=["plaintext", "encrypted"])
@pytest.mark.parametrize("duplicate", ["devices", "device_id"])
def test_duplicate_desktop_json_keys_refuse_reads_and_mutations(
    tmp_path: Path,
    encrypted: bool,
    duplicate: str,
) -> None:
    """A later envelope or row key cannot conceal conflicting data or let a mutation discard it."""
    key = bytes(range(32))
    manager = CredentialsManager(
        tmp_path / "credentials",
        encryption_key=base64.urlsafe_b64encode(key).decode() if encrypted else None,
    )
    store = manager.for_primary_runtime_scope(_USER, _SCOPE["agent_name"])
    row = json.dumps(_ROW)
    if duplicate == "device_id":
        row = '{"device_id":"OTHER",' + row[1:]
    envelope = '"devices":[],' if duplicate == "devices" else ""
    payload = f'{{{envelope}"v":2,"legacy_untargeted_ok":false,"devices":[{row}]}}'.encode()
    if encrypted:
        nonce = bytes(12)
        ciphertext = AESGCM(key).encrypt(nonce, payload, b"desktop")
        payload = _ENCRYPTED_CREDENTIALS_MAGIC + base64.urlsafe_b64encode(nonce + ciphertext)
    path = store.get_credentials_path("desktop")
    path.write_bytes(payload)

    with pytest.raises(ValueError, match="duplicate object keys"):
        store.decode_credentials("desktop", payload)
    with pytest.raises(CredentialsUnreadableError):
        load_desktop_credentials(manager, **_SCOPE)
    with pytest.raises(CredentialsUnreadableError):
        mutate_desktop_computer(manager, **_SCOPE, target=("ONE", "first"))
    assert path.read_bytes() == payload


def test_resolver_uses_exact_precedence_and_never_falls_back() -> None:
    """Labels and DNS names match whole names only; canonical selectors disambiguate across Matrix accounts."""
    state = desktop_configuration_state(
        {
            **_TOMBSTONE,
            "devices": [
                {**_ROW, "label": "Laptop", "hostname": "lab.example.org"},
                {**_ROW, "pairing_ref": "second", "device_id": "one", "label": "ONE", "hostname": "lab.example.net"},
                {**_ROW, "pairing_ref": "third", "device_user_id": "@bridge:example.org", "hostname": "remote.lan"},
            ],
        },
    )
    first, second, third = state.devices
    for selector, row in (
        (" one ", second),
        ("OnE", second),
        ("LaPToP", first),
        ("pair:third", third),
        ("remote", third),
        ("LAB.EXAMPLE.NET", second),
    ):
        assert resolve_desktop_computer(state, selector) == row
    for selector, code, expected_choices in (
        (None, "computer_required", [first, second, third]),
        ("ONE", "computer_ambiguous", [first, third]),
        ("Lab", "computer_ambiguous", [first, second]),
        ("pair:SECOND", "computer_not_found", [first, second, third]),
        ("lap", "computer_not_found", [first, second, third]),
        (" ", "computer_not_found", [first, second, third]),
    ):
        with pytest.raises(DesktopComputerError) as exc_info:
            resolve_desktop_computer(state, selector)
        assert exc_info.value.code == code
        assert exc_info.value.choices == [row.receipt() for row in expected_choices]
    single = desktop_configuration_state(_FLAT)
    assert resolve_desktop_computer(single, None) == single.devices[0]
    with pytest.raises(DesktopComputerError, match="No paired computer matches"):
        resolve_desktop_computer(single, "missing")


def _claim(
    paths: RuntimePaths,
    device_id: str,
    key: str,
    *,
    metadata: DesktopPairingMetadata | None = None,
) -> tuple[str, str]:
    pending = create_desktop_pairing(paths, **_SCOPE)
    claim_desktop_pairing(
        paths,
        token=pending.token,
        agent_name=_SCOPE["agent_name"],
        device_user_id=_USER,
        device_id=device_id,
        device_ed25519=key,
        metadata=metadata,
    )
    return pending.token, desktop_pairing_verification(pending.token, key)


def test_roster_mutations_preserve_identity_metadata_and_revoke_legacy_disconnect(tmp_path: Path) -> None:
    """Rename lazily upgrades; re-pair rotates a ref without losing the alias; tombstones stay revoked after re-pair."""
    paths = test_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    seed_desktop_document(manager, {**_FLAT, "timeout_seconds": 42}, **_SCOPE)
    (legacy,) = desktop_configuration_state(load_desktop_credentials(manager, **_SCOPE)).devices
    mutate_desktop_computer(
        manager,
        **_SCOPE,
        target=("ONE", legacy.summary.pairing_ref),
        update_label=True,
        label=" Travel Mac ",
    )
    saved = load_desktop_credentials(manager, **_SCOPE)
    assert saved is not None
    assert saved.keys() == _TOMBSTONE.keys()
    assert saved["legacy_untargeted_ok"] is True
    (renamed,) = desktop_configuration_state(saved).devices
    assert renamed.summary.label == "Travel Mac"
    token, verification = _claim(paths, "ONE", "new-key", metadata=DesktopPairingMetadata(hostname="new.local"))
    refreshed = pair_desktop_computer(
        paths,
        **_SCOPE,
        token=token,
        verification=verification,
        metadata=DesktopPairingMetadata(hostname="fallback.local", platform="darwin"),
    )
    assert refreshed.pin.ed25519 == "new-key"
    assert refreshed.summary.pairing_ref != renamed.summary.pairing_ref
    assert refreshed.summary.paired_at_ms == renamed.summary.paired_at_ms
    assert refreshed.summary.updated_at_ms >= renamed.summary.updated_at_ms
    assert refreshed.timeout_seconds == 42
    assert (refreshed.summary.label, refreshed.summary.hostname, refreshed.summary.platform) == (
        "Travel Mac",
        "new.local",
        "darwin",
    )
    with pytest.raises(DesktopComputerError, match="no longer matches"):
        mutate_desktop_computer(manager, **_SCOPE, target=("ONE", legacy.summary.pairing_ref))
    with pytest.raises(DesktopComputerError, match="targeted disconnect"):
        mutate_desktop_computer(manager, **_SCOPE, target=None)
    mutate_desktop_computer(manager, **_SCOPE, target=("ONE", refreshed.summary.pairing_ref))
    assert load_desktop_credentials(manager, **_SCOPE) == _TOMBSTONE
    token, verification = _claim(paths, "TWO", "other-key")
    pair_desktop_computer(paths, **_SCOPE, token=token, verification=verification)
    with pytest.raises(DesktopComputerError, match="targeted disconnect"):
        mutate_desktop_computer(manager, **_SCOPE, target=None)
    (survivor,) = desktop_configuration_state(load_desktop_credentials(manager, **_SCOPE)).devices
    assert survivor.pin.device_id == "TWO"


def test_concurrent_confirms_and_targeted_disconnect_do_not_lose_updates(tmp_path: Path) -> None:
    """Competing writers preserve all distinct mutations, and one token can only publish once."""
    paths = test_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    seed_desktop_document(manager, _FLAT, **_SCOPE)
    (original,) = desktop_configuration_state(load_desktop_credentials(manager, **_SCOPE)).devices
    new_claim = _claim(paths, "TWO", "two-key")
    other_claim = _claim(paths, "THREE", "three-key")
    ready = Barrier(4)

    def confirm(claim: tuple[str, str]) -> str:
        ready.wait(timeout=5)
        try:
            return pair_desktop_computer(paths, **_SCOPE, token=claim[0], verification=claim[1]).pin.device_id
        except DesktopPairingError as exc:
            return str(exc)

    def disconnect() -> None:
        ready.wait(timeout=5)
        mutate_desktop_computer(manager, **_SCOPE, target=("ONE", original.summary.pairing_ref))

    with ThreadPoolExecutor(4) as pool:
        results = [pool.submit(confirm, claim) for claim in (new_claim, new_claim, other_claim)]
        revocation = pool.submit(disconnect)
        assert sorted(result.result(timeout=10) for result in results) == [
            "Desktop pairing code is invalid or expired.",
            "THREE",
            "TWO",
        ]
        revocation.result(timeout=10)
    state = desktop_configuration_state(load_desktop_credentials(manager, **_SCOPE))
    assert {row.pin.device_id for row in state.devices} == {"TWO", "THREE"}
    assert not state.legacy_untargeted_ok


@pytest.mark.asyncio
async def test_desktop_and_browser_list_select_and_recover_without_cross_device_traffic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both remote surfaces select from the same roster and keep per-pin sequence and receipt identities."""
    paths = test_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    seed_desktop_document(
        manager,
        {
            **_TOMBSTONE,
            "devices": [
                {**_ROW, "label": "Office"},
                {**_ROW, "device_id": "TWO", "pairing_ref": "second", "hostname": "travel.local"},
            ],
        },
        **_SCOPE,
    )
    context = SimpleNamespace(**_SCOPE, client=object())
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr("mindroom.custom_tools.browser.get_tool_runtime_context", lambda: context)
    send = AsyncMock(return_value=DesktopResponse("request", "session", True, result={}))
    router = SimpleNamespace(
        request=send,
        capabilities=_DeviceCapabilitiesCache(),
        browser_stable_targeting=lambda *_: None,
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.desktop_response_router", lambda _: router)
    monkeypatch.setattr("mindroom.custom_tools.browser.desktop_response_router", lambda _: router)
    desktop = DesktopTools(credentials_manager=manager)
    browser = BrowserTools(
        paths,
        credentials_manager=manager,
        device_user_id="@static:example.org",
        device_id="STATIC",
        device_ed25519="static-key",
    )
    listing = json.loads((await desktop.desktop_read("list_computers")).content)
    assert set(listing["computers"][0]) == {
        "selector",
        "pairing_ref",
        "device_user_id",
        "device_id",
        "label",
        "hostname",
        "platform",
        "paired_at_ms",
        "updated_at_ms",
    }
    assert [row["selector"] for row in listing["computers"]] == ["pair:first", "pair:second"]
    for value in (await desktop.desktop_read("status"), await browser.browser_read("tabs", target="desktop")):
        assert isinstance(value, ToolValue)
        assert json.loads(value.content)["code"] == "computer_required"
    invalid = await browser.browser_control(
        "open",
        target="desktop",
        targetUrl="https://example.org/",
        computer="STATIC",
    )
    assert isinstance(invalid, ToolValue)
    assert json.loads(invalid.content)["code"] == "computer_not_found"
    with pytest.raises(ValueError, match="computer requires target=desktop"):
        await browser.browser_read("tabs", target="host", computer="ONE")
    send.assert_not_awaited()

    for surface in ("desktop", "browser"):
        send.reset_mock()
        for selector, expected in (("office", "pair:first"), ("travel", "pair:second"), ("ONE", "pair:first")):
            result = (
                await desktop.desktop_read("status", computer=selector)
                if surface == "desktop"
                else await browser.browser_read("tabs", target="desktop", computer=selector)
            )
            payload = json.loads(result if isinstance(result, str) else result.content)
            assert payload["computer"]["selector"] == expected
        calls = [call.args for call in send.await_args_list]
        assert [pin.device_id for pin, _ in calls] == ["ONE", "TWO", "ONE"]
        first, second, third = [command for _, command in calls]
        assert first.session_id == third.session_id != second.session_id
        assert [first.sequence, second.sequence, third.sequence] == [0, 0, 1]

    err = DesktopRequestError("Timed out", request_id="recover-this")
    send.side_effect = err
    for result in (
        await desktop.desktop_control("launch_app", "app", computer="travel"),
        await browser.browser_read("tabs", target="desktop", computer="travel"),
    ):
        assert isinstance(result, ToolValue)
        payload = json.loads(result.content)
        assert payload["computer"]["selector"] == "pair:second"
        assert payload["request_id"] == "recover-this"
        assert 'computer="pair:second"' in (payload.get("message") or payload["error"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("desktop_read", {"action": "status"}),
        ("desktop_control", {"action": "launch_app", "app": "example.app"}),
        ("run_desktop_shell", {"args": "pwd"}),
        ("browser_read", {"action": "tabs", "target": "desktop"}),
        ("browser_control", {"action": "stop", "target": "desktop"}),
    ],
)
async def test_offered_computer_selector_preserves_literal_null_words(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    arguments: dict[str, str],
) -> None:
    """An unmatched literal never sends a command; JSON null and omission still select a sole computer."""
    paths = test_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    seed_desktop_document(manager, {**_TOMBSTONE, "devices": [{**_ROW, "label": "Office"}]}, **_SCOPE)
    send = AsyncMock(return_value=DesktopResponse("request", "session", True, result={"exit_code": 0}))
    router = SimpleNamespace(
        request=send,
        capabilities=_DeviceCapabilitiesCache(),
        browser_stable_targeting=lambda *_: None,
    )
    for module in ("desktop", "desktop_shell", "browser"):
        monkeypatch.setattr(f"mindroom.custom_tools.{module}.desktop_response_router", lambda _: router)

    toolkit = (
        BrowserTools(paths, credentials_manager=manager)
        if name.startswith("browser_")
        else DesktopTools(credentials_manager=manager)
    )
    with tool_runtime_context(Mock(spec=ToolRuntimeContext, **_SCOPE, client=object())):
        function = toolkit_function(toolkit, name)
        assert function is not None

        async def invoke(**extra: object) -> str:
            parsed = parse_tool_arguments(json.dumps({**arguments, **extra}), function)
            assert isinstance(parsed, dict)
            result = await function.entrypoint(**parsed)
            return result.content if isinstance(result, ToolValue) else result

        for word in (" NuLl ", "NoNe"):
            assert "computer_not_found" in await invoke(computer=word)
        if name.startswith("browser_"):
            with pytest.raises(ValueError, match="computer requires target=desktop"):
                await invoke(target="host", computer="null")
        send.assert_not_awaited()
        for extra in ({}, {"computer": None}):
            await invoke(**extra)
            send.assert_awaited_once()
            assert send.await_args.args[0].device_id == "ONE"
            send.reset_mock()

        # With two paired computers, these labels must resolve explicitly rather than act as omission.
        seed_desktop_document(
            manager,
            {
                **_TOMBSTONE,
                "devices": [
                    {**_ROW, "label": "None"},
                    {**_ROW, "device_id": "TWO", "pairing_ref": "second", "label": "Null"},
                ],
            },
            **_SCOPE,
        )
        for word, device_id in ((" NuLl ", "TWO"), ("NoNe", "ONE")):
            await invoke(computer=word)
            send.assert_awaited_once()
            assert send.await_args.args[0].device_id == device_id
            send.reset_mock()


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True], ids=["same-pairing", "disconnected"])
async def test_desktop_shell_approval_survives_alias_move_without_retargeting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disconnect: bool,
) -> None:
    """An approval shown while Office names A cannot authorize B, even after a restart."""
    paths = test_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    seed_desktop_document(
        manager,
        {
            **_TOMBSTONE,
            "devices": [
                {**_ROW, "label": "Office"},
                {**_ROW, "device_id": "TWO", "pairing_ref": "second"},
            ],
        },
        **_SCOPE,
    )
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {"computer": {"display_name": "Computer", "role": "Test Desktop", "tools": []}},
            "tool_approval": {
                "rules": [
                    {"match": "run_desktop_shell", "arguments": {"computer": "Office"}, "action": "require_approval"},
                ],
            },
        },
        paths,
    )
    send = AsyncMock(return_value=DesktopResponse("request", "session", True, result={"exit_code": 0}))
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop_shell.desktop_response_router",
        lambda _: SimpleNamespace(request=send),
    )
    monkeypatch.setattr("mindroom.approval.response.human_gate", lambda *_args, **_kwargs: None)
    desktop = DesktopTools(credentials_manager=manager)
    live_context = Mock(
        spec=ToolRuntimeContext,
        **_SCOPE,
        client=object(),
        runtime_paths=paths,
        turn_restrictions=TurnRestrictions(),
        tool_output_paths=False,
    )
    with tool_runtime_context(live_context):
        function = toolkit_function(desktop, "run_desktop_shell")
        assert function is not None
        batch = plan_tool_batch(
            [tool_call("run_desktop_shell", "shell-1", args="pwd", computer="Office")],
            {function.name: replace(function, gate=ToolGate.POLICY)},
            calls_so_far=0,
            max_tool_calls_per_turn=None,
            entity="computer",
            failing_tools={},
        )
        (call,) = batch.planned
        plan = await plan_approval_calls(
            [(call.execution, "computer")],
            config=config,
            runtime_paths=paths,
            requester_id=_USER,
            toolkit_owners={("computer", function.name): "desktop"},
            room_id="!room:example.org",
            thread_id=None,
        )
        (approval,) = plan.calls
        assert approval.decision is None  # The alias-specific rule matched the original input.
        assert plan.tools[0].exact_arguments == {"args": "pwd", "computer": "pair:first"}
        grant = timed_grant_operation(config, plan.tools[0], approval, runtime_paths=paths)
        assert grant is not None
        assert "pair:first" in grant.key
        mutate_desktop_computer(manager, **_SCOPE, target=("ONE", "first"), update_label=not disconnect)
        mutate_desktop_computer(manager, **_SCOPE, target=("TWO", "second"), update_label=True, label="Office")

        restored = ToolExecution.from_dict(call.execution.to_dict())
        record = RunRecord(run_id="run", session_id="session", agent_id="computer", tools=[restored])
        decide_requirements(record, approved=[approval], denied={}, external_results={})
        restored.requires_confirmation = False
        events = [
            event
            async for event in dispatch_tool_calls(
                [replace(call, function=function, execution=restored)],
                run=context(),
                middleware=(),
            )
        ]
    if disconnect:
        send.assert_not_awaited()
        assert events
        assert restored.result is not None
        assert "new call for approval" in restored.result
    else:
        send.assert_awaited_once()
        assert send.await_args.args[0].device_id == "ONE"


@pytest.mark.asyncio
@pytest.mark.parametrize("rotate", [False, True], ids=["disconnect", "rotate"])
async def test_managed_desktop_shell_revokes_only_its_selected_pairing(  # noqa: PLR0915 - Keep the two-job lifecycle together.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rotate: bool,
) -> None:
    """Revoking A stops its job and owned shell; B's job keeps its grant."""
    paths = test_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    seed_desktop_document(
        manager,
        {
            **_TOMBSTONE,
            "devices": [
                {**_ROW, "label": "Office"},
                {**_ROW, "device_id": "TWO", "pairing_ref": "second"},
            ],
        },
        **_SCOPE,
    )
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {"computer": {"display_name": "Computer", "role": "Test Desktop", "tools": []}},
        },
        paths,
    )
    owner = replace(
        job_owner(),
        agent_name="computer",
        requester_id=_USER,
        room_id="!room:example.org",
    )
    tools = builtin_tool_registry()
    authority = {
        **authority_snapshot(config, owner.agent_name),
        "construction": {
            "name": "desktop",
            "config_signature": tool_config_signature({}),
            "factory_origin": tools.origin("desktop"),
        },
    }

    def grant(job: BackgroundJob) -> JobGrant:
        allowed = locally_allowed(
            config,
            job.owner,
            tools=tools,
            tool_name=job.tool_name,
            toolkit_name=job.toolkit_name,
            origin=job.adapter.get("origin", {}),
            depth=job.depth,
            authority=job.adapter["authority"],
            runtime_paths=paths,
        )
        return "allowed" if allowed else "denied"

    polling = {name: asyncio.Event() for name in ("ONE", "TWO")}
    killed = {name: asyncio.Event() for name in polling}
    finish_second = asyncio.Event()

    async def request(pin: PinnedMatrixDevice, command: DesktopCommand, *, timeout_seconds: float) -> DesktopResponse:
        assert timeout_seconds > 0
        result: dict[str, object] = {"state": "completed", "exit_code": 0}
        if command.action == "run_shell":
            result = {"state": "running", "handle": f"shell:{pin.device_id}"}
        elif command.action == "check_shell":
            polling[pin.device_id].set()
            await (finish_second if pin.device_id == "TWO" else asyncio.Event()).wait()
        else:
            assert command.action == "kill_shell"
            killed[pin.device_id].set()
        return DesktopResponse(command.request_id, command.session_id, True, result=result)

    runtime = await tool_job_runtime(paths.storage_root, grant=grant)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop_shell.desktop_response_router",
        lambda _: SimpleNamespace(request=request),
    )
    desktop = DesktopTools(credentials_manager=manager)

    async def operation(selector: str) -> BackgroundOutcome:
        with tool_runtime_context(Mock(spec=ToolRuntimeContext, **_SCOPE, client=object(), runtime_paths=paths)):
            result = await desktop.run_desktop_shell("pwd", computer=selector)
        assert isinstance(result, str)
        return BackgroundOutcome("succeeded", result)

    async def launch(ref: str, selector: str, *, reattach: bool = False) -> None:
        await runtime.start(
            ref,
            owner=owner,
            tool_name="run_desktop_shell",
            toolkit_name="desktop",
            depth=0,
            adapter={"authority": authority, "origin": {}},
            operation=partial(operation, selector),
            reattach=reattach,
        )

    try:
        with background_runtime_scope(paths, runtime):
            await launch("first", "Office")
            await launch("second", "pair:second")
            async with asyncio.timeout(5):
                await asyncio.gather(*(event.wait() for event in polling.values()))
            await launch("first", "Office", reattach=True)
        if rotate:
            token, verification = _claim(paths, "ONE", "one-new-key")
            pair_desktop_computer(paths, **_SCOPE, token=token, verification=verification)
        else:
            mutate_desktop_computer(manager, **_SCOPE, target=("ONE", "first"))
        await runtime.cancel_revoked()
        async with asyncio.timeout(5):
            await killed["ONE"].wait()
        assert not killed["TWO"].is_set()
        assert {job.job_id: job.status for job in runtime.live_jobs()}["second"] == "running"
    finally:
        finish_second.set()
        await runtime.shutdown()
