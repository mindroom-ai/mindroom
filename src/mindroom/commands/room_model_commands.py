"""Chat-based room defaults and locks for the `!room_model` command."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import aiohttp

from mindroom.commands.model_commands import available_models_text
from mindroom.commands.parsing import room_model_lock_operation
from mindroom.config.models import split_model_reference, unsupported_level_message
from mindroom.config.resolution import entity_model_name
from mindroom.entity_resolution import configured_routable_entity_names_for_room, resolve_room_scoped_value
from mindroom.matrix.client_room_admin import get_room_members, room_admin_power_user
from mindroom.room_model_lock_status import external_tool_agents, public_matrix_lock_aliases, room_lock_service_statuses
from mindroom.room_model_policy import (
    configured_room_model_ceiling,
    refresh_joined_room_model_lock,
    resolve_room_model_policy,
    room_model_selection_denial,
)
from mindroom.room_settings import (
    ALLOWED_MODELS,
    MODEL,
    cached_allowed_models_state,
    classify_room_model,
    refresh_room_setting,
    write_room_setting,
)
from mindroom.steward_duties import setting_write_failure_message

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.room_model_policy import RoomModelPolicy
    from mindroom.room_settings import SettingRead

_RESET_ARGUMENTS = frozenset({"reset", "clear"})
_LOCK_READ_FAILURE = "❌ Could not verify the current Matrix model lock."


def _aliases(aliases: Iterable[str], *, empty: str = "none") -> str:
    return ", ".join(f"`{name}`" for name in aliases) or empty


def _default_model(config: Config, paths: RuntimePaths, room_id: str, model: str | None) -> str | None:
    override = classify_room_model(model, config.models).active or resolve_room_scoped_value(
        config.room_models,
        room_id,
        paths,
    )
    if override is not None:
        return override
    bases = {
        split_model_reference(entity_model_name(config, name))[0]
        for name in configured_routable_entity_names_for_room(config, room_id, paths)
    }
    return next(iter(bases)) if len(bases) == 1 else None


async def _service_summary(
    client: nio.AsyncClient,
    config: Config,
    paths: RuntimePaths,
    room_id: str,
    policy: RoomModelPolicy | None,
) -> str:
    status = ", ".join(f"{name}: {value}" for name, value in room_lock_service_statuses(config, policy).items())
    try:
        joined = await get_room_members(client, room_id)
    except (aiohttp.ClientError, OSError):
        joined = None
    if joined is None:
        return f"Services: {status}.\nCould not verify which room agents carry external tools."
    agents = external_tool_agents(config, paths, joined)
    warning = (
        f"\n⚠️ Agents with external tools: {_aliases(agents)}. A model lock does not restrict those tools' egress."
        if agents
        else ""
    )
    return f"Services: {status}.{warning}"


async def _show_room_model(
    client: nio.AsyncClient,
    config: Config,
    paths: RuntimePaths,
    room_id: str,
    read: SettingRead[str],
    *,
    lock_verified: bool,
) -> str:
    model = classify_room_model(read.value, config.models)
    if not read.ok:
        current = "❌ Could not read this room's model setting. Showing the last known or configured default."
    elif model.active is not None:
        current = f"This room uses the `{model.active}` override."
    elif model.stale is not None:
        label = _aliases(public_matrix_lock_aliases((model.stale,)), empty="")
        current = f"Stored room model override{' ' + label if label else ''} is unavailable and ignored."
    else:
        current = "No room model override is set; configured room or entity models define the room default."
    default = _default_model(config, paths, room_id, read.value)
    default_label = f"`{default}`" if default is not None else "no single configured model"
    if not lock_verified:
        return f"{current}\n\nRoom default: {default_label}\n{_LOCK_READ_FAILURE}"
    state = cached_allowed_models_state(paths, room_id)
    policy = resolve_room_model_policy(config, paths, room_id)
    ceiling = configured_room_model_ceiling(config, paths, room_id)
    matrix = "malformed" if state.malformed else _aliases(public_matrix_lock_aliases(state.values))
    effective = "unrestricted" if policy is None else _aliases(policy.allowed_models)
    reason = (
        f"\nModel lock is fail-closed: {policy.fail_closed_reason or 'No models are permitted'}."
        if (policy is not None and policy.is_fail_closed)
        else ""
    )
    return (
        f"{current} Thread model overrides still take precedence when permitted.\n\n"
        f"Room default: {default_label}\n"
        f"YAML ceiling: {_aliases(ceiling or ())}\nMatrix lock: {matrix}\nEffective models: {effective}{reason}\n"
        f"{await _service_summary(client, config, paths, room_id, policy)}\n\n"
        f"**Available models:**\n{available_models_text(config)}\n\n"
        "Use `/room_model <name>` to set a default, `/room_model reset` to clear it, "
        "or `/room_model lock <model ...>` and `/room_model /unlock` to change the Matrix model lock."
    )


def _lock_validation(aliases: tuple[str, ...], config: Config, ceiling: list[str] | None) -> str | None:
    if len(set(aliases)) != len(aliases):
        return "❌ Model aliases in a room lock must be unique."
    if any("@" in alias or alias not in config.models for alias in aliases):
        return "❌ A room lock requires configured base model aliases (without `@level`)."
    if ceiling is not None and any(alias not in ceiling for alias in aliases):
        return f"❌ A room lock cannot exceed its YAML ceiling. Permitted models: {_aliases(ceiling)}."
    return None


_IMPLICIT_LOCK_HINT = "Specify model aliases with `/room_model lock <model ...>`."


async def _implicit_lock_denial(
    client: nio.AsyncClient,
    config: Config,
    paths: RuntimePaths,
    room_id: str,
    alias: str,
) -> str | None:
    if not await refresh_joined_room_model_lock(paths, room_id, client, force=True):
        return f"{_LOCK_READ_FAILURE} {_IMPLICIT_LOCK_HINT}"
    policy = resolve_room_model_policy(config, paths, room_id)
    if (
        cached_allowed_models_state(paths, room_id).values is not None
        and policy is not None
        and not policy.is_fail_closed
        and not policy.allows_model(alias)
    ):
        return f"❌ The room default is outside the current Matrix model lock. {_IMPLICIT_LOCK_HINT}"
    return None


async def _change_model_lock(  # noqa: PLR0911 - each validation and write outcome has its own reply
    operation: Literal["lock", "unlock"],
    aliases: tuple[str, ...],
    *,
    client: nio.AsyncClient,
    config: Config,
    paths: RuntimePaths,
    room_id: str,
    put_state: Callable[..., Awaitable[nio.RoomPutStateResponse | nio.RoomPutStateError | None]],
) -> str:
    ceiling = configured_room_model_ceiling(config, paths, room_id)
    values = None
    if operation == "unlock":
        if aliases:
            return "❌ Use `/room_model /unlock` without model aliases."
    else:
        values = aliases
        if not aliases:
            read = await refresh_room_setting(MODEL, client, paths, room_id, force=True, put_state=put_state)
            if not read.ok:
                return f"❌ Could not read the room default. {_IMPLICIT_LOCK_HINT}"
            default = _default_model(config, paths, room_id, read.value)
            if default is None:
                return f"❌ No single room default could be resolved. {_IMPLICIT_LOCK_HINT}"
            values = (split_model_reference(default)[0],)
        if error := _lock_validation(values, config, ceiling):
            return error if aliases else f"{error} {_IMPLICIT_LOCK_HINT}"
        if not aliases and (denial := await _implicit_lock_denial(client, config, paths, room_id, values[0])):
            return denial
    taken = await write_room_setting(ALLOWED_MODELS, client, paths, room_id, values, put_state=put_state)
    if not taken:
        return setting_write_failure_message(taken, "change the room model lock")
    if values is None:
        remains = f" The YAML ceiling remains active: {_aliases(ceiling)}." if ceiling is not None else ""
        return f"✅ Matrix model lock removed.{remains}"
    policy = resolve_room_model_policy(config, paths, room_id)
    return (
        f"✅ Matrix model lock set to {_aliases(values)}.\n"
        f"{await _service_summary(client, config, paths, room_id, policy)}"
    )


async def handle_room_model_command(  # noqa: C901, PLR0911 - one answer per command outcome
    args_text: str,
    *,
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    room_id: str,
    requester_user_id: str,
    sender_user_id: str,
    put_state: Callable[..., Awaitable[nio.RoomPutStateResponse | nio.RoomPutStateError | None]],
) -> str:
    """Inspect publicly; write defaults and locks as a room admin through the room steward."""
    requested = args_text.strip()
    operation = room_model_lock_operation(requested, config.models)
    named_model = requested in config.models
    inspect = operation == "inspect"
    if operation is None and not named_model and requested.lower() not in _RESET_ARGUMENTS:
        reason = unsupported_level_message(config.models, requested) or f"Unknown model `{requested}`"
        return f"❌ {reason}. Available models:\n{available_models_text(config)}"
    if not inspect and await room_admin_power_user(client, room_id, (requester_user_id, sender_user_id)) is None:
        return "❌ Room admin only."
    if operation in ("lock", "unlock"):
        return await _change_model_lock(
            operation,
            tuple(requested.split()[1:]),
            client=client,
            config=config,
            paths=runtime_paths,
            room_id=room_id,
            put_state=put_state,
        )

    read = await refresh_room_setting(
        MODEL,
        client,
        runtime_paths,
        room_id,
        force=True,
        put_state=None if inspect else put_state,
    )
    lock_verified = await refresh_joined_room_model_lock(runtime_paths, room_id, client, force=True)
    if inspect:
        return await _show_room_model(client, config, runtime_paths, room_id, read, lock_verified=bool(lock_verified))
    if not lock_verified:
        return _LOCK_READ_FAILURE

    model_name = requested if named_model else None
    if model_name is not None:
        policy = resolve_room_model_policy(config, runtime_paths, room_id)
        if denial := room_model_selection_denial(policy, model_name):
            return f"❌ {denial}"
    if model_name is None and read.ok and read.value is None:
        return "This room has no model override."
    taken = await write_room_setting(MODEL, client, runtime_paths, room_id, model_name, put_state=put_state)
    if not taken:
        return setting_write_failure_message(taken, "change the room model")
    if model_name is None:
        return (
            "✅ Room model override removed. Room default returns to configured room or entity models. "
            "Thread model overrides still take precedence."
        )
    model = config.models[model_name]
    return (
        f"✅ This room now uses `{model_name}` ({model.provider} {model.id}) as its model default.\n"
        "Thread model overrides still take precedence."
    )
