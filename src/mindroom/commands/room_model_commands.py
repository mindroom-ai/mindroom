"""Chat-based room model override handling for the `!room_model` command."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from mindroom.ai_policy import model_selection_refusal, selectable_models
from mindroom.commands.model_commands import available_models_text
from mindroom.config.models import split_model_reference, unsupported_level_message
from mindroom.entity_resolution import configured_routable_entity_names_for_room, entity_identity_registry
from mindroom.matrix.client_room_admin import room_admin_power_user
from mindroom.matrix.room_membership import cached_joined_member_ids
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


def _room_selectable_models(
    config: Config,
    runtime_paths: RuntimePaths,
    room_id: str,
    client: nio.AsyncClient,
    room: nio.MatrixRoom | None,
) -> frozenset[str]:
    if room is None and isinstance(client.rooms, Mapping):
        room = client.rooms.get(room_id)
    aliases = (room.canonical_alias,) if room is not None and room.canonical_alias else ()
    entities = set(configured_routable_entity_names_for_room(config, room_id, runtime_paths, room_aliases=aliases))
    if room is not None:
        registry = entity_identity_registry(config, runtime_paths)
        entities.update(
            name
            for user_id in cached_joined_member_ids(room)
            if (name := registry.current_entity_name_for_user_id(user_id, include_router=False)) is not None
        )
    return selectable_models(config, sorted(entities)) if entities else frozenset(config.models)


def _show_room_model(config: Config, setting: str | None, allowed: frozenset[str]) -> str:
    state = classify_room_model(setting, config.models)
    if state.active is not None and split_model_reference(state.active)[0] not in allowed:
        current = f"Stored room model override `{state.active}` is not allowed for all responders."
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


async def handle_room_model_command(  # noqa: PLR0911 - one answer per outcome
    args_text: str,
    *,
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    room_id: str,
    requester_user_id: str,
    sender_user_id: str,
    put_state: Callable[..., Awaitable[nio.RoomPutStateResponse | nio.RoomPutStateError | None]],
    room: nio.MatrixRoom | None = None,
) -> str:
    """Show, set, or clear the room's `model` setting, written through ``put_state``, the room steward's."""
    requested = args_text.strip()
    model_name = requested if requested in config.models else None
    if model_name is None and requested.lower() not in _RESET_ARGUMENTS:
        allowed = _room_selectable_models(config, runtime_paths, room_id, client, room)
        if not requested or requested.lower() in _LIST_ARGUMENTS:
            read = await refresh_room_setting(MODEL, client, runtime_paths, room_id, force=True, put_state=put_state)
            if not read.ok:
                return "❌ Could not read this room's model setting. Try again."
            return _show_room_model(config, read.value, allowed)
        reason = unsupported_level_message(config.models, requested) or f"Unknown model `{requested}`"
        return f"❌ {reason}. Available models:\n{available_models_text(config, allowed)}"

    if await room_admin_power_user(client, room_id, (requester_user_id, sender_user_id)) is None:
        return "❌ Room admin only."

    if model_name is None:
        # Check the live state without migrating a legacy override just to clear it.
        read = await refresh_room_setting(MODEL, client, runtime_paths, room_id, force=True, put_state=None)
        if read.ok and read.value is None:
            return "This room has no model override."
    else:
        allowed = _room_selectable_models(config, runtime_paths, room_id, client, room)
        if split_model_reference(model_name)[0] not in allowed:
            return (
                f"❌ {model_selection_refusal(model_name)} Available models:\n{available_models_text(config, allowed)}"
            )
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
