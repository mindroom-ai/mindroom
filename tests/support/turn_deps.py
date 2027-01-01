"""Helpers for replacing dependencies at extracted bot and turn seams."""

import asyncio
from collections.abc import (
    Awaitable,
    Callable,
    Mapping,
)
from dataclasses import replace
from itertools import count
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

import nio
from nio.durable.transport import HttpError

import mindroom.matrix.client_room_admin as client_room_admin_module
from mindroom.bot import AgentBot
from mindroom.commands.turn_executor import CommandTurnExecutor
from mindroom.delivery_gateway import DeliveryGateway
from mindroom.edit_regenerator import EditRegenerator
from mindroom.ingress_validation import IngressValidator
from mindroom.matrix.client_room_admin import RoomJoinOutcome
from mindroom.reaction_dispatch import ReactionDispatcher
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_payload_preparation import (
    DispatchPayloadInputs,
    ResponsePayloadPreparation,
    ResponsePayloadPreparer,
)
from mindroom.response_runner import ResponseRunner
from mindroom.response_sources import ResponseSources
from mindroom.turn_policy import PreparedDispatch, TurnPolicy
from mindroom.turn_store import TurnStore
from mindroom.turns.dispatch import TurnDispatcher
from mindroom.turns.ingress import TurnIngress
from mindroom.turns.interactive_selection import InteractiveSelections
from mindroom.user_stop_reconciliation import UserStopReconciler
from mindroom.visible_response_reconciliation import VisibleResponseReconciler
from mindroom.voice.ingress import VoiceIngress

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from mindroom.dispatch_handoff import DispatchEvent


RuntimeBot = AgentBot


class _ExtractedCollaboratorProxy[CollaboratorT]:
    """Mutable proxy that keeps real collaborator attributes visible to tests."""

    def __init__(self, wrapped: CollaboratorT) -> None:
        object.__setattr__(self, "_wrapped", wrapped)

    def __getattr__(self, name: str) -> object:
        proxy_dict = object.__getattribute__(self, "__dict__")
        if name in proxy_dict:
            return proxy_dict[name]
        return getattr(object.__getattribute__(self, "_wrapped"), name)

    def __setattr__(self, name: str, value: object) -> None:
        object.__getattribute__(self, "__dict__")[name] = value

    def __delattr__(self, name: str) -> None:
        proxy_dict = object.__getattribute__(self, "__dict__")
        if name in proxy_dict:
            del proxy_dict[name]
            return
        msg = f"{type(self).__name__!s} has no attribute {name!r}"
        raise AttributeError(msg)


def unwrap_extracted_collaborator[T](collaborator: T) -> T:
    """Return the real extracted collaborator behind one test wrapper."""
    if isinstance(collaborator, MagicMock):
        wrapped = collaborator._mock_wraps
        if wrapped is not None:
            return wrapped
    wrapped = getattr(collaborator, "_wrapped", None)
    if wrapped is not None:
        return wrapped
    return collaborator


def wrap_extracted_collaborators(bot: RuntimeBot, *names: str) -> RuntimeBot:
    """Wrap frozen extracted collaborators so tests can patch their methods."""
    sync_bot_runtime_state(bot)
    collaborator_names = names or (
        "_turn_policy",
        "_delivery_gateway",
        "_response_runner",
        "_turn_store",
        "_visible_voice_echo",
        "_edit_regenerator",
        "_inbound_turn_normalizer",
        "_conversation_resolver",
        "_conversation_state_writer",
    )
    for name in collaborator_names:
        collaborator = getattr(bot, name)
        if isinstance(collaborator, MagicMock | _ExtractedCollaboratorProxy):
            continue
        setattr(bot, name, _ExtractedCollaboratorProxy(collaborator))
    _sync_request_payload_preparer(bot)
    return bot


def _sync_request_payload_preparer(bot: RuntimeBot) -> None:
    """Repoint the response runner's payload preparer at the current collaborators.

    The preparer captures the normalizer and ingress hook runner; tests swap
    those for proxies after construction, so rebuild the preparer to track them.
    """
    runner = unwrap_extracted_collaborator(bot._response_runner)
    preparer = ResponsePayloadPreparer(
        normalizer=bot._inbound_turn_normalizer,
        ingress_hook_runner=bot._ingress_hook_runner,
        ingress=bot._ingress_validator,
        agent_name=runner.deps.agent_name,
        logger=runner.deps.logger,
    )
    bot._request_payload_preparer = preparer
    runner.locked.deps = replace(runner.deps, request_preparer=preparer)


async def prepare_payload_via_seam(bot: RuntimeBot, execute_args: tuple[object, ...]) -> None:
    """Drive the execution-side payload preparation from captured dispatch args."""
    event = cast("DispatchEvent", execute_args[1])
    dispatch = cast("PreparedDispatch", execute_args[2])
    payload_inputs = cast("DispatchPayloadInputs", execute_args[4])
    await bot._request_payload_preparer.prepare(
        ResponseRequest(
            sources=ResponseSources(
                pending_event_ids=(dispatch.envelope.source_event_id,),
                logical_source_event_ids=(dispatch.envelope.source_event_id,),
            ),
            thread_history=dispatch.context.thread_history,
            prompt=event.body,
            response_envelope=dispatch.envelope,
            payload_preparation=ResponsePayloadPreparation(
                room=cast("nio.MatrixRoom", execute_args[0]),
                dispatch=dispatch,
                prompt=event.body,
                action_kind="individual",
                payload_inputs=payload_inputs,
                target_member_names=None,
                dispatch_started_at=0.0,
                context_ready_monotonic=0.0,
            ),
        ),
    )


def sync_bot_runtime_state(bot: RuntimeBot) -> None:
    """Give a client a test swapped in the bot's user id, as a logged-in client has."""
    client = bot.client
    if client is not None and getattr(client, "user_id", None) is None:
        client.user_id = bot.matrix_id.full_id


def install_runtime_journal_support(bot: RuntimeBot) -> RuntimeBot:
    """Install the durable-runtime stand-ins used by lightweight bot tests.

    These tests deliberately do not open an owned ingestion session. Route
    their membership work through the mocked Matrix transports while keeping
    production's durable gateway fail-closed when no session is attached.
    """

    async def change_membership(
        room_id: str,
        target_membership: str,
        *,
        is_authorized: Callable[[], bool] | None = None,
        on_http_error: Callable[[HttpError], None] | None = None,  # noqa: ARG001 - fake only returns an outcome
    ) -> bool:
        client = bot.client
        if client is None:
            msg = "Matrix client is not ready for test room membership work"
            raise RuntimeError(msg)
        if target_membership == "join":
            position = await bot.journal_principal().ingestion_membership_position(room_id)
            if is_authorized is not None and not is_authorized():
                return False
            rooms = client.rooms
            if (
                isinstance(rooms, Mapping)
                and any(joined_room_id == room_id for joined_room_id in rooms)
                and (position is None or position.membership == "join")
            ):
                return True
            outcome = await client_room_admin_module.join_room(client, room_id)
            joined = outcome is RoomJoinOutcome.JOINED or outcome is True
            if joined:
                client.rooms[room_id] = nio.MatrixRoom(room_id, client.user_id)
                if isinstance(client.invited_rooms, dict):
                    client.invited_rooms.pop(room_id, None)
            return joined
        if target_membership == "leave":
            return await client_room_admin_module.leave_room(client, room_id)
        msg = f"Unsupported test room membership target: {target_membership}"
        raise ValueError(msg)

    bot._room_lifecycle.deps = replace(
        bot._room_lifecycle.deps,
        change_membership=change_membership,
    )
    bot.change_local_membership = change_membership  # type: ignore[method-assign]
    bot.personal_rooms.change_membership = change_membership
    sync_bot_runtime_state(bot)
    return bot


def replace_turn_policy_deps(bot: RuntimeBot, **changes: object) -> TurnPolicy:
    """Rebuild the turn policy after swapping collaborators captured at construction."""
    sync_bot_runtime_state(bot)
    policy = unwrap_extracted_collaborator(bot._turn_policy)
    policy_field_names = set(policy.deps.__dataclass_fields__)
    policy_changes = {name: value for name, value in changes.items() if name in policy_field_names}
    rebuilt = TurnPolicy(replace(policy.deps, **policy_changes)) if policy_changes else policy
    bot._turn_policy = rebuilt
    wrap_extracted_collaborators(bot, "_turn_policy")
    store_field_names = set(unwrap_extracted_collaborator(bot._turn_store).deps.__dataclass_fields__)
    store_changes = {name: value for name, value in changes.items() if name in store_field_names}
    if store_changes:
        replace_turn_store_deps(bot, **store_changes)
    owner_field_names = _turn_owner_field_names(bot)
    owner_changes = {name: value for name, value in changes.items() if name in owner_field_names}
    if policy_changes:
        owner_changes["turn_policy"] = bot._turn_policy
    if store_changes:
        owner_changes["turn_store"] = bot._turn_store
    if owner_changes:
        replace_turn_deps(bot, **owner_changes)
    return rebuilt


def replace_turn_store_deps(bot: RuntimeBot, **changes: object) -> TurnStore:
    """Rebuild the turn store after swapping collaborators captured at construction."""
    sync_bot_runtime_state(bot)
    store = unwrap_extracted_collaborator(bot._turn_store)
    rebuilt = TurnStore(replace(store.deps, **changes))
    bot._turn_store = rebuilt
    wrap_extracted_collaborators(bot, "_turn_store")
    return rebuilt


def replace_delivery_gateway_deps(bot: RuntimeBot, **changes: object) -> DeliveryGateway:
    """Rebuild the delivery gateway after swapping captured collaborators."""
    sync_bot_runtime_state(bot)
    gateway = unwrap_extracted_collaborator(bot._delivery_gateway)
    rebuilt = DeliveryGateway(replace(gateway.deps, **changes))
    bot._delivery_gateway = rebuilt
    wrap_extracted_collaborators(bot, "_delivery_gateway")
    replace_turn_deps(bot, delivery_gateway=bot._delivery_gateway)
    replace_response_runner_deps(bot, delivery_gateway=bot._delivery_gateway)
    return rebuilt


def replace_response_runner_deps(bot: RuntimeBot, **changes: object) -> ResponseRunner:
    """Rebuild the response runner after swapping captured collaborators."""
    sync_bot_runtime_state(bot)
    coordinator = unwrap_extracted_collaborator(bot._response_runner)
    bot._build_reply_turn_owners(replace(coordinator.deps, **changes))
    rebuilt = bot._response_runner
    wrap_extracted_collaborators(bot, "_response_runner")
    replace_turn_deps(bot, response_runner=bot._response_runner)
    return rebuilt


async def finish_edit_regenerations(bot: RuntimeBot) -> None:
    """Wait for the regenerations edits started off the room's lane, as a test checks their effects."""
    runner = unwrap_extracted_collaborator(bot._response_runner)
    await asyncio.gather(*tuple(runner.inbox._inbox_response_tasks), return_exceptions=True)


def replace_edit_regenerator_deps(bot: RuntimeBot, **changes: object) -> EditRegenerator:
    """Rebuild the edit regenerator after swapping captured collaborators."""
    install_runtime_journal_support(bot)
    regenerator = unwrap_extracted_collaborator(bot._edit_regenerator)
    regenerator_field_names = set(regenerator.deps.__dataclass_fields__)
    store_field_names = set(unwrap_extracted_collaborator(bot._turn_store).deps.__dataclass_fields__)
    unknown = set(changes) - regenerator_field_names - store_field_names
    assert not unknown, f"not an edit regenerator or turn store collaborator: {sorted(unknown)}"
    rebuilt_changes: dict[str, Any] = {
        name: value for name, value in changes.items() if name in regenerator_field_names
    }
    if "receipt_order" not in rebuilt_changes:
        receipt_orders = count(1)

        async def next_receipt_order() -> int:
            return next(receipt_orders)

        rebuilt_changes["receipt_order"] = next_receipt_order
    store_changes = {name: value for name, value in changes.items() if name in store_field_names}
    if store_changes:
        replace_turn_store_deps(bot, **store_changes)
        rebuilt_changes["turn_store"] = bot._turn_store
    rebuilt = EditRegenerator(replace(regenerator.deps, **rebuilt_changes))
    bot._edit_regenerator = rebuilt
    wrap_extracted_collaborators(bot, "_edit_regenerator")
    replace_turn_deps(bot, edit_regenerator=bot._edit_regenerator)
    return rebuilt


def install_edit_regeneration_mock(
    bot: RuntimeBot,
    generate_response: Callable[[ResponseRequest], Awaitable[object]],
) -> EditRegenerator:
    """Answer the bot's edit regenerations of an agent's turns through ``generate_response``, as its runner would."""
    runner = _ExtractedCollaboratorProxy(unwrap_extracted_collaborator(bot._response_runner))
    runner.generate_response = generate_response
    return replace_edit_regenerator_deps(bot, response_runner=runner)


def replace_reaction_dispatcher_deps(bot: RuntimeBot, **changes: object) -> ReactionDispatcher:
    """Rebuild reaction dispatch after swapping collaborators captured at construction."""
    rebuilt = ReactionDispatcher(replace(bot._reaction_dispatcher.deps, **changes))
    bot._reaction_dispatcher = rebuilt
    return rebuilt


def replace_interactive_selection_handlers(
    bot: RuntimeBot,
    *,
    handle: Callable[..., Awaitable[bool]] | None = None,
    start: Callable[..., Awaitable[None]] | None = None,
) -> None:
    """Replace the interactive-selection handlers for one test bot."""
    selections = bot._interactive_selections
    if handle is not None:
        selections._handle_interactive_selection = handle  # type: ignore[method-assign]
    if start is not None:
        selections._start_interactive_selection = start  # type: ignore[method-assign]


def _changes_for(deps: "DataclassInstance", changes: Mapping[str, object]) -> dict[str, object]:
    """Return the changes that name one owner's deps fields."""
    return {name: value for name, value in changes.items() if name in deps.__dataclass_fields__}


_VOICE_READINESS_FIELDS = frozenset({"normalizer", "turn_store", "logger"})


def _turn_owners(bot: RuntimeBot) -> tuple[TurnIngress, TurnDispatcher, InteractiveSelections, VoiceIngress]:
    """Return the bot's turn owners: ingress, dispatch, interactive selections, and voice ingress."""
    return bot._turn_ingress, bot._turn_dispatcher, bot._interactive_selections, bot._voice_ingress


def _turn_owner_field_names(bot: RuntimeBot) -> set[str]:
    """Return every deps field some turn owner has."""
    return set().union(*(owner.deps.__dataclass_fields__ for owner in _turn_owners(bot)))


def _held_turn_collaborator(bot: RuntimeBot, field_name: str) -> object:
    """Return the collaborator the turn owners hold for one deps field."""
    return next(
        getattr(owner.deps, field_name) for owner in _turn_owners(bot) if field_name in owner.deps.__dataclass_fields__
    )


def update_turn_owner_deps(bot: RuntimeBot, **changes: object) -> None:
    """Swap collaborators in place on every turn owner whose deps name them, voice readiness included.

    In place, because the gate and the reaction dispatcher keep the owners they were built with.
    """
    owners = _turn_owners(bot)
    known = _VOICE_READINESS_FIELDS | _turn_owner_field_names(bot)
    unknown = set(changes) - known
    assert not unknown, f"not a turn owner collaborator: {sorted(unknown)}"
    for owner in owners:
        if owner_changes := _changes_for(owner.deps, changes):
            owner.deps = replace(owner.deps, **owner_changes)
    readiness_changes = {name: changes[name] for name in _VOICE_READINESS_FIELDS if name in changes}
    if readiness_changes:
        voice = bot._voice_ingress
        voice.deps = replace(voice.deps, readiness=replace(voice.deps.readiness, **readiness_changes))


def replace_turn_deps(bot: RuntimeBot, **changes: object) -> None:
    """Swap turn collaborators captured at construction, rebuilding the collaborators that capture them too."""
    sync_bot_runtime_state(bot)
    owner_field_names = _turn_owner_field_names(bot)
    rebuilt_changes = {name: value for name, value in changes.items() if name in owner_field_names}
    default_collaborators = {
        "resolver": "_conversation_resolver",
        "normalizer": "_inbound_turn_normalizer",
        "command_executor": "_command_turn_executor",
        "turn_policy": "_turn_policy",
        "ingress_hook_runner": "_ingress_hook_runner",
        "response_runner": "_response_runner",
        "delivery_gateway": "_delivery_gateway",
        "turn_store": "_turn_store",
        "edit_regenerator": "_edit_regenerator",
        "visible_responses": "_visible_responses",
    }
    # The owners are updated in place, so a collaborator a test passed in stays until
    # the test passes another; only a bot attribute swapped since the last call replaces it.
    propagated = bot.__dict__.setdefault("_propagated_turn_collaborators", {})
    for field_name, attr_name in default_collaborators.items():
        held = _held_turn_collaborator(bot, field_name)
        propagated.setdefault(attr_name, held)
        if field_name not in rebuilt_changes:
            current = getattr(bot, attr_name)
            rebuilt_changes[field_name] = current if current is not propagated[attr_name] else held
    store_field_names = set(unwrap_extracted_collaborator(bot._turn_store).deps.__dataclass_fields__)
    store_changes = {name: value for name, value in changes.items() if name in store_field_names}
    if store_changes:
        replace_turn_store_deps(bot, **store_changes)
        rebuilt_changes["turn_store"] = bot._turn_store
    if "edit_regenerator" not in rebuilt_changes:
        rebuilt_changes["edit_regenerator"] = bot._edit_regenerator
    if "ingress" not in rebuilt_changes:
        validator_deps = bot._ingress_validator.deps
        rebuilt_changes["ingress"] = IngressValidator(
            replace(
                validator_deps,
                turn_store=rebuilt_changes["turn_store"],
                turn_policy=rebuilt_changes["turn_policy"],
                **{name: changes[name] for name in ("settle_ignored_sources",) if name in changes},
            ),
        )
    bot._ingress_validator = rebuilt_changes["ingress"]
    visible_voice_echo = unwrap_extracted_collaborator(bot._visible_voice_echo)
    bot._visible_voice_echo = replace(
        visible_voice_echo,
        runtime=rebuilt_changes.get("runtime", _held_turn_collaborator(bot, "runtime")),
        agent_name=rebuilt_changes.get("agent_name", _held_turn_collaborator(bot, "agent_name")),
        delivery_gateway=rebuilt_changes["delivery_gateway"],
        turn_store=rebuilt_changes["turn_store"],
    )
    wrap_extracted_collaborators(bot, "_visible_voice_echo")
    visible_responses = unwrap_extracted_collaborator(bot._visible_responses)
    visible_response_changes = {
        name: value
        for name, value in changes.items()
        if name in visible_responses.deps.__dataclass_fields__
        and name not in {"runtime", "logger", "turn_store", "delivery_gateway"}
    }
    bot._visible_responses = VisibleResponseReconciler(
        replace(
            visible_responses.deps,
            runtime=rebuilt_changes.get("runtime", _held_turn_collaborator(bot, "runtime")),
            logger=rebuilt_changes.get("logger", _held_turn_collaborator(bot, "logger")),
            turn_store=rebuilt_changes["turn_store"],
            delivery_gateway=rebuilt_changes["delivery_gateway"],
            **visible_response_changes,
        ),
    )
    wrap_extracted_collaborators(bot, "_visible_responses")
    rebuilt_changes["visible_responses"] = bot._visible_responses
    command_executor = unwrap_extracted_collaborator(bot._command_turn_executor)
    command_changes = {
        name: value
        for name, value in changes.items()
        if name in command_executor.deps.__dataclass_fields__
        and name
        not in {
            "runtime",
            "logger",
            "runtime_paths",
            "normalizer",
            "turn_policy",
            "turn_store",
            "visible_responses",
        }
    }
    bot._command_turn_executor = CommandTurnExecutor(
        replace(
            command_executor.deps,
            runtime=rebuilt_changes.get("runtime", _held_turn_collaborator(bot, "runtime")),
            logger=rebuilt_changes.get("logger", _held_turn_collaborator(bot, "logger")),
            runtime_paths=rebuilt_changes.get("runtime_paths", _held_turn_collaborator(bot, "runtime_paths")),
            normalizer=rebuilt_changes["normalizer"],
            turn_policy=rebuilt_changes["turn_policy"],
            turn_store=rebuilt_changes["turn_store"],
            visible_responses=rebuilt_changes["visible_responses"],
            **command_changes,
        ),
    )
    wrap_extracted_collaborators(bot, "_command_turn_executor")
    rebuilt_changes["command_executor"] = bot._command_turn_executor
    user_stop_reconciler = unwrap_extracted_collaborator(bot._user_stop_reconciler)
    bot._user_stop_reconciler = UserStopReconciler(
        replace(
            user_stop_reconciler.deps,
            turn_store=rebuilt_changes["turn_store"],
            delivery_gateway=rebuilt_changes["delivery_gateway"],
        ),
    )
    wrap_extracted_collaborators(bot, "_user_stop_reconciler")
    update_turn_owner_deps(bot, **rebuilt_changes, visible_voice_echo=bot._visible_voice_echo)
    ingress = bot._turn_ingress
    reaction_dispatcher = bot._reaction_dispatcher
    replace_reaction_dispatcher_deps(
        bot,
        runtime=ingress.deps.runtime,
        logger=ingress.deps.logger,
        runtime_paths=ingress.deps.runtime_paths,
        agent_name=ingress.deps.agent_name,
        user_stop_reconciler=bot._user_stop_reconciler,
        ingress=ingress.deps.ingress,
        reserve_prompt_ingress_order=ingress.reserve_prompt_ingress_order,
        enqueue_interactive_selection=bot._interactive_selections.enqueue_interactive_selection,
        config_confirmation=replace(
            reaction_dispatcher.deps.config_confirmation,
            runtime=ingress.deps.runtime,
            runtime_paths=ingress.deps.runtime_paths,
            build_message_target=ingress.deps.resolver.build_message_target,
            delivery_gateway=ingress.deps.delivery_gateway,
        ),
    )
    edit_changes = {
        name: value
        for name, value in changes.items()
        if name in unwrap_extracted_collaborator(bot._edit_regenerator).deps.__dataclass_fields__
    }
    if edit_changes:
        replace_edit_regenerator_deps(bot, **edit_changes)
    propagated.update({attr_name: getattr(bot, attr_name) for attr_name in default_collaborators.values()})
