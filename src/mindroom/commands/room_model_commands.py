"""Chat-based room model override handling for the `!room_model` command."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.ai_policy import selectable_models
from mindroom.commands.model_commands import available_models_text, model_selection_error
from mindroom.config.models import split_model_reference
from mindroom.entity_resolution import configured_routable_entity_names_for_room, entity_identity_registry
from mindroom.matrix.client_room_admin import room_admin_power_user
from mindroom.matrix.room_membership import cached_joined_member_ids, room_membership_is_complete
from mindroom.room_settings import MODEL, classify_room_model, refresh_room_setting, write_room_setting
from mindroom.steward_duties import setting_write_failure_message

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["handle_room_model_command"]

_RESET_ARGUMENTS = frozenset({"reset", "clear"})
_LIST_ARGUMENTS = frozenset({"list", "show", "status"})
_INCOMPLETE_MEMBERSHIP = "❌ Couldn't confirm this room's membership; try again in a moment."


def _room_selectable_models(config: Config, runtime_paths: RuntimePaths, room: nio.MatrixRoom) -> frozenset[str] | None:
    if not room_membership_is_complete(room):
        return None
    aliases = (room.canonical_alias,) if room.canonical_alias else ()
    entities = set(configured_routable_entity_names_for_room(config, room.room_id, runtime_paths, room_aliases=aliases))
    registry = entity_identity_registry(config, runtime_paths)
    entities.update(
        name
        for user_id in cached_joined_member_ids(room)
        if (name := registry.current_entity_name_for_user_id(user_id, include_router=False)) is not None
    )
    return selectable_models(config, entities)


def _show_room_model(config: Config, setting: str | None, allowed: frozenset[str]) -> str:
    state = classify_room_model(setting, config.models)
    if state.active is not None and split_model_reference(state.active)[0] not in allowed:
        current = f"Stored room model override `{state.active}` is not selectable for this room."
    elif state.active is not None:
        model = config.models[state.active]
        current = f"This room uses the `{state.active}` override ({model.provider} {model.id})."
    elif state.stale is not None:
        current = f"Stored room model override `{state.stale}` is unavailable and ignored."
    else:
        current = (
            "No room model override is set; configured room or entity models define the room default. "
            "Thread model overrides still take precedence."
        )
    return (
        f"{current}\n\n**Available models:**\n{available_models_text(config, allowed)}\n\n"
        "Use `/room_model <name>` or `/room_model <name>@<level>` to switch this room, "
        "or `/room_model reset` to remove the override."
    )


async def handle_room_model_command(  # noqa: C901, PLR0911 - one answer per outcome
    args_text: str,
    *,
    client: nio.AsyncClient,
    get_config: Callable[[], Config],
    runtime_paths: RuntimePaths,
    room: nio.MatrixRoom,
    requester_user_id: str,
    sender_user_id: str,
    put_state: Callable[..., Awaitable[nio.RoomPutStateResponse | nio.RoomPutStateError | None]],
) -> str:
    """Show, set, or clear the room's `model` setting, written through ``put_state``, the room steward's."""
    config = get_config()
    requested, room_id = args_text.strip(), room.room_id
    named_model = requested in config.models
    reset = not named_model and requested.lower() in _RESET_ARGUMENTS
    show = not named_model and (not requested or requested.lower() in _LIST_ARGUMENTS)
    if show:
        read = await refresh_room_setting(MODEL, client, runtime_paths, room_id, force=True, put_state=put_state)
        if not read.ok:
            return "❌ Could not read this room's model setting. Try again."
        live = get_config()
        allowed = _room_selectable_models(live, runtime_paths, room)
        return _INCOMPLETE_MEMBERSHIP if allowed is None else _show_room_model(live, read.value, allowed)

    def selection_error() -> str | None:
        if get_config() is not config:
            return "❌ The configuration changed. Run the command again to retry."
        allowed = _room_selectable_models(config, runtime_paths, room)
        if allowed is None:
            return _INCOMPLETE_MEMBERSHIP
        if error := model_selection_error(config, requested, allowed):
            return f"❌ {error} Available models:\n{available_models_text(config, allowed)}"
        return None

    if not (reset or named_model):
        error = selection_error()
        assert error is not None
        return error

    reset_read = (
        await refresh_room_setting(MODEL, client, runtime_paths, room_id, force=True, put_state=None) if reset else None
    )
    if await room_admin_power_user(client, room_id, (requester_user_id, sender_user_id)) is None:
        return "❌ Room admin only."

    if reset_read is not None and reset_read.ok and reset_read.value is None:
        return "This room has no model override."
    model_name = None if reset else requested
    refusal = None

    def write_allowed() -> bool:
        nonlocal refusal
        refusal = selection_error()
        return refusal is None

    taken = await write_room_setting(
        MODEL,
        client,
        runtime_paths,
        room_id,
        model_name,
        put_state=put_state,
        write_allowed=None if reset else write_allowed,
    )
    if not taken:
        return refusal or setting_write_failure_message(taken, "change the room model")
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
