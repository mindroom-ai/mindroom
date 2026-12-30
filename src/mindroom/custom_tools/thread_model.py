"""Per-thread model switching tools for AI agents."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindroom.ai_policy import immediate_switch_models, selectable_models
from mindroom.authorization import addressable_responder_names
from mindroom.budgets.monitor import resolve_budget_fallback
from mindroom.config.main import Config  # noqa: TC001  # resolved by tool contract introspection
from mindroom.config.models import split_model_reference, unsupported_level_message
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.delegation.lifecycle import running_child_run
from mindroom.matrix.room_membership import ensure_room_membership_synced, room_membership_is_complete
from mindroom.model_selection_scope import joined_model_picker_entities, model_selection_targets
from mindroom.thread_models import (
    THREAD_MODEL_STORAGE_ERROR,
    clear_thread_model_override,
    resolve_thread_model_override,
    set_thread_model_override,
)
from mindroom.tool_jobs.control import job_checkpoint
from mindroom.tool_jobs.execution_authority import check_current_execution_authority
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.native_helpers import validate_action_params
from mindroom.tool_system.tool_function import ToolOutcome

if TYPE_CHECKING:
    import nio

    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = ["ThreadModelTools"]

_Action = Literal["list", "get", "switch", "reset"]
_SwitchWhen = Literal["after-toolcall", "next-turn"]
_ALLOWED_PARAMS: dict[str, frozenset[str]] = {
    "list": frozenset(),
    "get": frozenset(),
    "switch": frozenset({"model_name", "when"}),
    "reset": frozenset(),
}


class ThreadModelTools(Toolkit):
    """Tools for switching the model used by the requester's agents and teams in the current Matrix thread."""

    offer_background_after = False
    offer_output_path = False

    def __init__(self, *, runtime_config: Config | None = None) -> None:
        self._runtime_config = runtime_config
        super().__init__(
            name="thread_model",
            tools=[self.thread_model],
        )

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Mark `thread_model` non-strict and stop-capable so optional switch args stay optional."""
        if function.name == "thread_model":
            return replace(function, may_stop_run=True, strict=False)
        return function

    @staticmethod
    def _payload(status: str, **kwargs: object) -> str:
        return custom_tool_payload("thread_model", status, **kwargs)

    @classmethod
    def _thread_context(cls) -> tuple[ToolRuntimeContext, str] | str:
        if isinstance(context := tool_context_or_error(cls._payload, "Thread model"), str):
            return context
        if context.resolved_thread_id is None:
            return cls._payload("error", message="Thread model switching requires an active thread context.")
        return context, context.resolved_thread_id

    @classmethod
    async def _selection_room(cls, context: ToolRuntimeContext, action: _Action) -> nio.MatrixRoom | str:
        room = context.room or context.client.rooms.get(context.room_id)
        if room is not None and room_membership_is_complete(room):
            return room
        if room is None or not await ensure_room_membership_synced(
            context.client,
            room,
            sender_id=context.requester_id,
        ):
            return cls._payload("error", action=action, message="Room membership is unavailable for model selection.")
        # The membership wait may have stopped the job or revoked the admitted call's grant.
        job_checkpoint()
        check_current_execution_authority()
        return room

    @staticmethod
    def _selection_entities(context: ToolRuntimeContext, room: nio.MatrixRoom, config: Config) -> tuple[str, ...]:
        return tuple(
            name
            for name, _ in joined_model_picker_entities(
                room,
                context.requester_id,
                config,
                context.runtime_paths,
                context.require_agent_reply_memberships(),
            )
        )

    @staticmethod
    def _available_models(
        context: ToolRuntimeContext,
        config: Config,
        entities: tuple[str, ...],
        child_grant: frozenset[str] | None,
    ) -> frozenset[str]:
        if not entities:
            return frozenset()
        if running_child_run() is not None:
            entities = (*entities, context.agent_name)
        available = selectable_models(config, entities)
        return available if child_grant is None else available & child_grant

    @staticmethod
    def _child_allowed_models(context: ToolRuntimeContext, *, immediate: bool = False) -> frozenset[str] | None:
        if (observation := running_child_run()) is None:
            return None
        caller_name = observation.child.caller_agent_name
        snapshot = context.config.agents.get(caller_name)
        caller = context.current_config.agents.get(caller_name) or snapshot
        allowed = caller.allowed_subagent_models if caller is not None else None
        # Only a pinned fork must exclude newly granted destinations for the current reply.
        if (
            immediate
            and observation.child.workflow_fork_policy is not None
            and snapshot is not None
            and (original := snapshot.allowed_subagent_models) is not None
        ):
            return frozenset(original) if allowed is None else frozenset(original).intersection(allowed)
        return None if allowed is None else frozenset(allowed)

    async def thread_model(  # noqa: PLR0911
        self,
        action: _Action,
        model_name: str | None = None,
        when: _SwitchWhen | None = None,
    ) -> str | ToolOutcome:
        """List models or inspect, switch, or reset this thread's model override.

        - `list`: list configured models, providers, and reasoning levels (works outside a thread).
        - `get`: inspect this thread's active/stale model override.
        - `switch`: set thread model to `model_name` (`name` or `name@level`) until reset; `when` is `next-turn` (default) or `after-toolcall` to continue this reply now.
        - `reset`: clear override, restoring room selection.
        """
        if (
            error := validate_action_params(
                "thread_model",
                action,
                _ALLOWED_PARAMS,
                {"model_name": model_name, "when": when},
            )
        ) is not None:
            return self._payload("error", **({"action": action} if action in _ALLOWED_PARAMS else {}), message=error)
        if action == "list":
            return await self._list_models()
        if action == "get":
            return await self._get_thread_model()
        if action == "reset":
            return await self._reset_thread_model()
        if not isinstance(model_name, str) or not model_name.strip():
            return self._payload("error", action="switch", message="model_name is required for action='switch'.")
        resolved_when: _SwitchWhen = "next-turn" if when is None else when
        if resolved_when not in ("after-toolcall", "next-turn"):
            return self._payload(
                "error",
                action="switch",
                message=f"Unsupported when value {resolved_when!r}. Expected 'after-toolcall' or 'next-turn'.",
            )
        return await self._switch_thread_model(model_name.strip(), when=resolved_when)

    async def _list_models(self) -> str:
        if isinstance(context := tool_context_or_error(self._payload, "Thread model"), str):
            return context
        if isinstance(room := await self._selection_room(context, "list"), str):
            return room
        config = context.current_config
        entities = self._selection_entities(context, room, config)
        allowed = self._available_models(context, config, entities, self._child_allowed_models(context))
        return self._payload(
            "ok",
            action="list",
            models=[
                {
                    "name": name,
                    "provider": model.provider,
                    "model_id": model.id,
                    **({"reasoning": model.reasoning.model_dump()} if model.reasoning else {}),
                }
                for name, model in sorted(config.models.items())
                if name in allowed
            ],
        )

    async def _get_thread_model(self) -> str:
        resolved = self._thread_context()
        if isinstance(resolved, str):
            return resolved
        context, thread_id = resolved
        if isinstance(room := await self._selection_room(context, "get"), str):
            return room
        config = context.current_config
        entities = self._selection_entities(context, room, config)
        override = resolve_thread_model_override(context.runtime_paths, thread_id, config=config)
        allowed = self._available_models(context, config, entities, self._child_allowed_models(context))
        visible_entities = addressable_responder_names(
            context.requester_id,
            context.room_id,
            config,
            context.runtime_paths,
            context.require_agent_reply_memberships(),
        )
        stale = {name: model for name, model in override.stale.items() if name in visible_entities}
        stale_fields: dict[str, object] = {}
        if stale:
            stale_fields["stale_overrides"] = stale
            stale_fields["note"] = (
                "Stale overrides name models that are no longer configured, so room-level model selection applies "
                "to those entities."
            )
        return self._payload(
            "ok",
            action="get",
            thread_id=thread_id,
            overrides={name: model for name, model in override.active.items() if name in visible_entities},
            available_models=sorted(allowed),
            **stale_fields,
        )

    async def _switch_thread_model(
        self,
        model_name: str,
        *,
        when: _SwitchWhen,
    ) -> str | ToolOutcome:
        if isinstance(resolved := self._thread_context(), str):
            return resolved
        context, thread_id = resolved
        if isinstance(room := await self._selection_room(context, "switch"), str):
            return room
        return self._apply_switch(context, thread_id, room, model_name, when)

    def _apply_switch(
        self,
        context: ToolRuntimeContext,
        thread_id: str,
        room: nio.MatrixRoom,
        model_name: str,
        when: _SwitchWhen,
    ) -> str | ToolOutcome:
        """Validate and write without yielding after the roster sync."""
        child_run = running_child_run()
        fixed_model = when == "after-toolcall" and context._resumed_team_reply and child_run is None
        when = "next-turn" if fixed_model else when
        immediate = when == "after-toolcall"
        current = context.current_config
        entities = self._selection_entities(context, room, current)
        if not entities:
            return self._payload("error", action="switch", message="This thread is unavailable for model selection.")
        child = self._child_allowed_models(context, immediate=immediate)
        switchable = self._available_models(context, current, entities, child)
        config = (self._runtime_config or context.config) if immediate else current
        entity = context.recipient if child_run is None else context.agent_name
        if immediate:
            switchable = immediate_switch_models(config, current, entity, switchable)
        available = sorted(switchable)
        if (refusal := _switch_refusal(model_name, config, current, switchable, child)) is not None:
            return self._payload("error", action="switch", message=refusal, available_models=available)
        fallback = resolve_budget_fallback(
            config,
            context.runtime_paths,
            context.budget_monitor,
            context.requester_id,
            model_name,
        )
        fallback_name = fallback.model_name if fallback is not None else None
        response_model = fallback_name if immediate and fallback_name is not None else model_name
        # Only the requested alias is saved and subject to the child grant.
        # The automatic swap needs permission to run on this turn's retained route, not to be saved under live config.
        if response_model != model_name and not immediate_switch_models(config, current, entity, (response_model,)):
            return self._payload(
                "error",
                action="switch",
                message="The budget-adjusted model is not allowed for this response.",
                available_models=available,
            )
        try:
            set_thread_model_override(
                context.runtime_paths,
                thread_id=thread_id,
                model_name=model_name,
                entity_names=model_selection_targets(
                    model_name,
                    context.requester_id,
                    context.room_id,
                    current,
                    context.runtime_paths,
                    context.require_agent_reply_memberships(),
                ),
                config=current,
            )
        except OSError:
            return self._payload("error", action="switch", message=THREAD_MODEL_STORAGE_ERROR)
        if immediate and fallback is not None:
            fallback.log()
        model = config.models[response_model]
        result = self._payload(
            "ok",
            action="switch",
            thread_id=thread_id,
            model=response_model,
            provider=model.provider,
            model_id=model.id,
            when=when,
            note=_switch_note(model_name, fallback_name, immediate=immediate, fixed_model=fixed_model),
            **({"requested_model": model_name} if response_model != model_name else {}),
        )
        return ToolOutcome(content=result, stop_after_call=True) if immediate else result

    async def _reset_thread_model(self) -> str:
        resolved = self._thread_context()
        if isinstance(resolved, str):
            return resolved
        context, thread_id = resolved
        config = context.current_config
        entity_names = addressable_responder_names(
            context.requester_id,
            context.room_id,
            config,
            context.runtime_paths,
            context.require_agent_reply_memberships(),
        )
        try:
            cleared = clear_thread_model_override(
                context.runtime_paths,
                thread_id,
                entity_names=entity_names,
                config=config,
            )
        except OSError:
            return self._payload("error", action="reset", message=THREAD_MODEL_STORAGE_ERROR)
        return self._payload(
            "ok",
            action="reset",
            thread_id=thread_id,
            cleared=cleared,
        )


def _switch_note(model_name: str, fallback_name: str | None, *, immediate: bool, fixed_model: bool) -> str:
    if immediate:
        if fallback_name is not None:
            return (
                f"The requester's monthly budget is used up, so the current response continues with "
                f"`{fallback_name}`; `{model_name}` stays selected for this thread."
            )
        return "The current response will continue with the new model after this tool call."
    note = "The new model applies from the next message in this thread"
    if fallback_name is not None:
        note += f", but the requester's monthly budget is used up, so replies use `{fallback_name}` until it resets."
    else:
        note += "."
    return f"This reply can't change models now. {note}" if fixed_model else note


def _switch_refusal(
    model_name: str,
    pinned: Config,
    live: Config,
    switchable: frozenset[str],
    child: frozenset[str] | None,
) -> str | None:
    base, _ = split_model_reference(model_name)
    if base not in switchable:
        if (child is not None and base not in child) or (base in pinned.models and base in live.models):
            choices = ", ".join(sorted(switchable))
            return (
                f"Model is not allowed. Allowed models: {choices}."
                if choices
                else "Model is not allowed. No allowed models are available for this turn."
            )
        return f"Unknown model '{model_name}'."
    for config in (live, pinned):
        if model_name not in config.models:
            reason = unsupported_level_message(config.models, model_name) or f"Unknown model '{model_name}'"
            return f"{reason}."
    return None
