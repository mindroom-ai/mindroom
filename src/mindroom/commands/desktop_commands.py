"""Matrix-native self-service Desktop pairing commands."""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.constants import runtime_matrix_homeserver
from mindroom.credentials.manager import CredentialsUnreadableError, get_runtime_credentials_manager
from mindroom.desktop import DESKTOP_PAIRING_GUIDANCE
from mindroom.desktop.configuration import (
    DesktopComputerError,
    DesktopConfigurationState,
    DesktopConfigurationStatus,
    desktop_configuration_state,
    desktop_disconnect_error,
    desktop_pairing_error,
    desktop_pairing_owners,
    public_desktop_pairing_requesters,
    public_desktop_share_config,
    resolve_desktop_computer,
    uses_public_desktop_pairing,
)
from mindroom.desktop.credentials import (
    DesktopPairingPostConsumeError,
    has_paired_desktop_computer,
    load_desktop_credentials,
    mutate_desktop_computer,
    pair_desktop_computer,
)
from mindroom.desktop.identity import DesktopIdentityError
from mindroom.desktop.pairing import (
    DesktopPairingError,
    create_desktop_pairing,
)
from mindroom.desktop.protocol import DesktopPairingMetadata, DesktopSetupDescriptor, desktop_metadata_text
from mindroom.entity_resolution import entity_identity_registry
from mindroom.matrix.room_membership import (
    cached_joined_member_ids,
    cached_member_ids,
    ensure_room_membership_synced,
    room_has_only,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.desktop.identity import DesktopControllerIdentity
    from mindroom.desktop.protocol import DesktopComputerSummary


@dataclass(frozen=True, slots=True)
class DesktopCommandScope:
    """Trusted command context used to resolve one requester-agent Desktop store."""

    config: Config
    runtime_paths: RuntimePaths
    agent_name: str
    requester_id: str
    controller_identity: Callable[[str], DesktopControllerIdentity]
    sender_id: str | None = None
    applied_share_config: Callable[[], Config] | None = None


@dataclass(frozen=True, slots=True)
class _ParsedDesktopCommand:
    operation: str
    target_agent: str | None = None
    token: str | None = None
    verification: str | None = None
    confirmed: bool = False
    computer: str | None = None
    label: str | None = None


def _parse_desktop_args(args_text: str) -> _ParsedDesktopCommand | None:
    try:
        parts = shlex.split(args_text)
    except ValueError:
        return None
    op = parts[0].lower() if parts else "status"
    if op == "confirm":
        return _parse_desktop_confirmation(parts[1:])
    arguments = _split_desktop_options(parts[1:])
    if arguments is None:
        return None
    rest, options = arguments
    allowed = {
        "rotate": {"--computer"},
        "disconnect": {"--computer"},
        "rename": {"--computer", "--label"},
    }
    if options.keys() - allowed.get(op, set()) or (op == "rename" and "--label" not in options):
        return None
    confirmed = op == "disconnect" and bool(rest) and rest[-1].lower() == "confirm"
    if confirmed:
        rest.pop()
    if op not in {"setup", "rotate", "status", "list", "rename", "disconnect"} or len(rest) > 1:
        return None
    return _ParsedDesktopCommand(
        op,
        rest[0] if rest else None,
        confirmed=confirmed,
        computer=options.get("--computer"),
        label=options.get("--label"),
    )


def _parse_desktop_confirmation(parts: list[str]) -> _ParsedDesktopCommand | None:
    # The URL-safe pairing code can start with "--". Only scan for the trailing label option.
    label = None
    if len(parts) >= 4 and parts[-2] == "--label":
        parts, label = parts[:-2], parts[-1]
    if len(parts) not in {2, 3} or parts[-1].startswith("--"):
        return None
    target_agent = parts[0] if len(parts) == 3 else None
    if target_agent is not None and target_agent.startswith("--"):
        return None
    return _ParsedDesktopCommand("confirm", target_agent, token=parts[-2], verification=parts[-1], label=label)


def _split_desktop_options(parts: list[str]) -> tuple[list[str], dict[str, str]] | None:
    options: dict[str, str] = {}
    rest = []
    args = iter(parts)
    for arg in args:
        if not arg.startswith("--"):
            rest.append(arg)
            continue
        # A selector or label can start with dashes too; the next word is the option's value.
        value = next(args, None)
        if arg in options or value is None:
            return None
        options[arg] = value
    return rest, options


def desktop_room_agent(
    config: Config,
    runtime_paths: RuntimePaths,
    room: nio.MatrixRoom,
    requester: str,
    *,
    args_text: str = "",
) -> str | None:
    """Return the Desktop agent of a room holding only the requester and MindRoom accounts.

    Without an explicit agent name in ``args_text``, the room must hold exactly one answering entity.
    With an explicit agent name (such as ``setup <agent>``), multiple MindRoom agents may be in the room,
    while any other human account is still refused.
    """
    registry = entity_identity_registry(config, runtime_paths)
    others = cached_member_ids(room) - {requester}
    names = [registry.current_entity_name_for_user_id(user_id) for user_id in others]
    if None in names or not room_has_only(config, room, {requester, *others}):
        return None
    answering = [name for name in names if name in config.agents or name in config.teams]
    parsed = _parse_desktop_args(args_text)
    target_agent = parsed.target_agent if parsed is not None else None
    eligibility_check = (
        desktop_disconnect_error
        if parsed is not None and parsed.operation in {"disconnect", "list", "status", "rename"}
        else desktop_pairing_error
    )
    if target_agent is not None:
        if target_agent not in answering:
            return None
        return target_agent if eligibility_check(config, target_agent) is None else None
    if len(answering) != 1:
        return None
    return answering[0] if eligibility_check(config, answering[0]) is None else None


async def admits_desktop_revocation(
    config: Config,
    runtime_paths: RuntimePaths,
    room: nio.MatrixRoom,
    *,
    client: nio.AsyncClient | None,
    agent_name: str,
    requester_id: str,
    args_text: str,
) -> bool:
    """Allow revocation without chat access only for an existing pairing in its private room."""
    parsed = _parse_desktop_args(args_text)
    if (
        parsed is None
        or parsed.operation != "disconnect"
        or (config.generated_agent_owners(agent_name) is None and not uses_public_desktop_pairing(runtime_paths))
        or client is None
    ):
        return False
    if not await ensure_room_membership_synced(client, room, sender_id=requester_id):
        return False
    joined = cached_joined_member_ids(room)
    if requester_id not in joined or client.user_id not in joined:
        return False
    if desktop_room_agent(config, runtime_paths, room, requester_id, args_text=args_text) != agent_name:
        return False
    return await asyncio.to_thread(has_paired_desktop_computer, runtime_paths, agent_name, requester_id)


def _validate_desktop_scope(scope: DesktopCommandScope) -> bool:
    if (error := desktop_pairing_error(scope.config, scope.agent_name)) is not None:
        raise DesktopPairingError(error)
    share_config = public_desktop_share_config(
        scope.config,
        scope.agent_name,
        scope.runtime_paths,
        scope.applied_share_config,
    )
    if share_config is None:
        return False
    if (error := desktop_pairing_error(share_config, scope.agent_name)) is not None:
        raise DesktopPairingError(error)
    requesters = public_desktop_pairing_requesters(share_config, scope.agent_name, scope.runtime_paths)
    if requesters == ():
        msg = "This install has no linked owner. Ask its operator to run `mindroom connect` again."
        raise DesktopPairingError(msg)
    if (
        not requesters
        or scope.requester_id not in requesters
        or (scope.sender_id or scope.requester_id) != scope.requester_id
    ):
        msg = "This agent has not been shared with you for Desktop pairing."
        raise DesktopPairingError(msg)
    return scope.requester_id != requesters[0]


def _configuration(scope: DesktopCommandScope) -> DesktopConfigurationState:
    try:
        saved = load_desktop_credentials(
            get_runtime_credentials_manager(scope.runtime_paths),
            requester_id=scope.requester_id,
            agent_name=scope.agent_name,
        )
    except CredentialsUnreadableError:
        return DesktopConfigurationState(
            DesktopConfigurationStatus.INVALID,
            error="Stored Desktop credentials could not be read.",
        )
    return desktop_configuration_state(saved)


def _setup_response(
    scope: DesktopCommandScope,
    *,
    explicit_agent: bool = False,
    rotation: DesktopComputerSummary | None = None,
) -> str:
    shared = _validate_desktop_scope(scope)
    controller = scope.controller_identity(scope.agent_name)
    pairing = create_desktop_pairing(
        scope.runtime_paths,
        requester_id=scope.requester_id,
        agent_name=scope.agent_name,
        rotate_pairing_ref=rotation.pairing_ref if rotation is not None else None,
    )
    homeserver = scope.runtime_paths.env_value("MINDROOM_DESKTOP_MATRIX_HOMESERVER") or runtime_matrix_homeserver(
        scope.runtime_paths,
    )
    cloudflare_access = scope.runtime_paths.env_flag("MINDROOM_DESKTOP_CLOUDFLARE_ACCESS")
    setup_parts = [
        "mindroom desktop setup",
        f"--user-id {shlex.quote(scope.requester_id)}",
        f"--homeserver {shlex.quote(homeserver)}",
        f"--code {shlex.quote(pairing.token)}",
        f"--controller-user-id {shlex.quote(controller.user_id)}",
        f"--controller-device-id {shlex.quote(controller.device_id)}",
        f"--controller-ed25519 {shlex.quote(controller.ed25519)}",
        f"--allow-requester {shlex.quote(scope.requester_id)}",
        f"--allow-agent {shlex.quote(scope.agent_name)}",
    ]
    if cloudflare_access:
        setup_parts.append("--cloudflare-access")
    setup_command = " ".join(setup_parts)
    # LEGACY_COMPAT: v1 JSON setup for the MindRoom.app menu-bar importer.
    # Last legacy release: the replacement handoff is unreleased; v2026.12.132 and v2026.12.216 still have the importer.
    # Handling: emit the same setup descriptor and pairing code after the current instructions.
    # Coverage: tests/test_desktop_pairing.py::test_setup_command_uses_public_homeserver_and_access_flag.
    descriptor = DesktopSetupDescriptor(
        homeserver=homeserver,
        user_id=scope.requester_id,
        code=pairing.token,
        controller_user_id=controller.user_id,
        controller_device_id=controller.device_id,
        controller_ed25519=controller.ed25519,
        requester_id=scope.requester_id,
        agent_name=scope.agent_name,
        cloudflare_access=cloudflare_access,
    )
    if rotation is None and _configuration(scope).devices:
        intro = (
            "🔐 **Desktop pairing started**\n\n"
            "**Warning:** Older MindRoom Chat versions replace a sole legacy pairing instead of adding a second "
            "computer.\n\n"
            "To add another computer, choose **Give Mac Access** in the agent's room with a multi-computer-capable "
            "MindRoom Chat client or, on the computer you want to add, run the terminal command below. "
        )
    elif rotation is None:
        intro = (
            "🔐 **Desktop pairing started**\n\n"
            "To pair in MindRoom Chat for macOS, choose **Give Mac Access** in the agent's room "
            "and follow the prompts instead.\n\n"
            "For terminal setup, run this command on your computer. "
        )
    else:
        name = _display_text(rotation.label or rotation.hostname or rotation.device_id)
        intro = (
            f"🔐 **Desktop rotation started** for {name} (`{rotation.selector}`).\n\n"
            "Run this command on the replacement computer to claim this rotation code. "
        )
    warning = (
        "**Shared agent:** Only continue if you trust the operator of this agent with the access you grant.\n\n"
        if shared
        else ""
    )
    return (
        f"{warning}{intro}It logs in if needed, claims the pairing, and saves the terminal setup:\n\n"
        f"```bash\n{setup_command}\n```\n\n"
        + (
            f"Then return here and run `/desktop confirm {scope.agent_name} <code> <verification>` "
            "using the code and verification it prints.\n\n"
            if explicit_agent
            else "Then return here and run the exact `!desktop confirm ...` command it prints.\n\n"
        )
        + "Current Desktop pairings remain unchanged until confirmation.\n\n"
        "**Legacy setup for the MindRoom menu bar app**\n\n"
        "If you still use the older MindRoom.app, paste this JSON into **Computer access > Connect** "
        "and follow the app's prompts. MindRoom Chat does not need this JSON.\n\n"
        f"```json\n{json.dumps(descriptor.to_content(), indent=2)}\n```"
    )


def _status_response(scope: DesktopCommandScope) -> str:
    state = _configuration(scope)
    if state.status is DesktopConfigurationStatus.READY:
        lines = []
        for row in state.devices:
            info = row.summary
            details = " · ".join(
                _display_text(value) for value in (info.label, info.hostname, info.platform, info.device_id) if value
            )
            lines.append(f"- {details} — `{info.selector}`")
        return f"✅ Desktop is configured for you and agent `{scope.agent_name}`.\n\n" + "\n".join(lines)
    if state.status is DesktopConfigurationStatus.INVALID:
        return f"⚠️ Desktop configuration is invalid: {state.error} Ask an administrator to repair the stored roster."
    return f"Desktop setup is required for you and agent `{scope.agent_name}`. {DESKTOP_PAIRING_GUIDANCE}"


def _display_text(value: str) -> str:
    # Pairing metadata is user-controlled; avoid turning it into markup in a status reply.
    return re.sub(r"([\\`*_{}\[\]()<>!~])", r"\\\1", value)


def _run_command(scope: DesktopCommandScope, controller: DesktopControllerIdentity) -> str:
    """Return the current local bridge command with only the app choice left open."""
    parts = [
        "mindroom desktop run",
        f"--controller-user-id {shlex.quote(controller.user_id)}",
        f"--controller-device-id {shlex.quote(controller.device_id)}",
        f"--controller-ed25519 {shlex.quote(controller.ed25519)}",
        f"--allow-requester {shlex.quote(scope.requester_id)}",
        f"--allow-agent {shlex.quote(scope.agent_name)}",
        "--allow-app APPLICATION_ID",
    ]
    return " \\\n  ".join(parts)


def _confirm_response(scope: DesktopCommandScope, token: str, verification: str, label: str | None) -> str:
    _validate_desktop_scope(scope)
    controller = scope.controller_identity(scope.agent_name)
    run_command = _run_command(scope, controller)
    computer = pair_desktop_computer(
        scope.runtime_paths,
        token=token,
        requester_id=scope.requester_id,
        agent_name=scope.agent_name,
        verification=verification,
        metadata=DesktopPairingMetadata(label=desktop_metadata_text(label, "label")),
    )
    return (
        f"✅ Desktop paired for you and agent `{scope.agent_name}`: `{computer.summary.selector}`.\n\n"
        "For a first terminal run with no saved access, use this command to allow an app for this run:\n\n"
        f"```bash\n{run_command}\n```\n\n"
        "Replace `APPLICATION_ID` with one exact local application ID and repeat `--allow-app` as needed. "
        "Add `--allow-control` for a short local control lease; otherwise the bridge is observe-only. "
        "If setup used `--config` or `--storage-path`, add the same option to this command.\n\n"
        "If you pasted the legacy JSON into an older MindRoom.app, return there and click **I've Confirmed in Chat**. "
        "Do not run the old app's bridge and `mindroom desktop run` at the same time."
    )


def _targeted_response(scope: DesktopCommandScope, parsed: _ParsedDesktopCommand) -> str:
    if parsed.operation == "rotate":
        _validate_desktop_scope(scope)
    elif (error := desktop_disconnect_error(scope.config, scope.agent_name)) is not None:
        raise DesktopPairingError(error)
    row = resolve_desktop_computer(_configuration(scope), parsed.computer)
    selector = row.summary.selector
    explicit_agent = parsed.target_agent is not None
    if parsed.operation == "rotate":
        return _setup_response(scope, explicit_agent=explicit_agent, rotation=row.summary)
    rename = parsed.operation == "rename"
    if not rename and not parsed.confirmed:
        agent = f" {scope.agent_name}" if explicit_agent else ""
        confirm_cmd = f"/desktop disconnect{agent} --computer {selector} confirm"
        return f"This removes computer `{selector}` for agent `{scope.agent_name}`. Run `{confirm_cmd}` to continue."
    mutate_desktop_computer(
        get_runtime_credentials_manager(scope.runtime_paths),
        requester_id=scope.requester_id,
        agent_name=scope.agent_name,
        target=(row.pin.device_id, row.summary.pairing_ref),
        update_label=rename,
        label=parsed.label,
    )
    action = "renamed" if rename else "disconnected"
    return f"✅ Desktop {action} for you and agent `{scope.agent_name}`: `{selector}`."


def handle_desktop_command(args_text: str, *, scope: DesktopCommandScope) -> str:
    """Execute one requester-bound Desktop setup command."""
    parsed = _parse_desktop_args(args_text)
    if parsed is None:
        return (
            "Usage: `/desktop setup [agent]`, `/desktop status|list [agent]`, "
            "`/desktop confirm [agent] <code> <verification> [--label <name>]`, "
            "`/desktop rotate [agent] [--computer <selector>]`, "
            "`/desktop rename [agent] [--computer <selector>] --label <name>`, "
            "or `/desktop disconnect [agent] [--computer <selector>] [confirm]`."
        )
    if parsed.target_agent is not None and parsed.target_agent != scope.agent_name:
        return (
            f"❌ Desktop setup failed: Desktop command targets agent '{parsed.target_agent}', not '{scope.agent_name}'."
        )
    if parsed.operation != "disconnect":
        owners = desktop_pairing_owners(scope.config, scope.agent_name, scope.runtime_paths)
        if owners is not None and scope.requester_id not in owners:
            return "❌ Desktop setup failed: Only this agent's owners can set up or inspect its Desktop pairing."
    try:
        return _execute_desktop_command(scope, parsed)
    except DesktopComputerError as exc:
        choices = ", ".join(
            f"`{choice['selector']}` ({_display_text(str(choice['label'] or choice['hostname'] or choice['device_id']))})"
            for choice in exc.choices
        )
        guidance = f" Use `--computer <selector>`: {choices}." if choices else ""
        response = f"❌ Desktop command failed ({exc.code}): {exc}{guidance}"
    except DesktopPairingPostConsumeError as exc:
        response = f"❌ {exc} To continue, start setup or rotation again."
    except (CredentialsUnreadableError, OSError, sqlite3.Error):
        response = "❌ Desktop setup is temporarily unavailable. Please try again."
    except (DesktopIdentityError, DesktopPairingError, ValueError) as exc:
        response = f"❌ Desktop setup failed: {exc}"
    return response


def _execute_desktop_command(scope: DesktopCommandScope, parsed: _ParsedDesktopCommand) -> str:
    if parsed.operation == "setup":
        response = _setup_response(scope, explicit_agent=parsed.target_agent is not None)
    elif parsed.operation in {"status", "list"}:
        response = _status_response(scope)
    elif parsed.operation == "confirm":
        assert parsed.token is not None
        assert parsed.verification is not None
        response = _confirm_response(scope, parsed.token, parsed.verification, parsed.label)
    else:
        response = _targeted_response(scope, parsed)
    return response


__all__ = [
    "DesktopCommandScope",
    "admits_desktop_revocation",
    "desktop_room_agent",
    "handle_desktop_command",
]
