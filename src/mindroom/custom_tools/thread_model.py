"""Per-thread model switching tools for AI agents."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindroom.ai_policy import model_selection_refusal, selectable_models
from mindroom.authorization import is_sender_allowed_for_responder
from mindroom.config.models import split_model_reference, unsupported_level_message
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.delegation.lifecycle import running_child_run
from mindroom.delegation.policy import authorize_child_route
from mindroom.model_selection_scope import (
    joined_model_picker_entities,
    model_reset_targets,
    model_selection_targets,
    resolve_selectable_model,
)
from mindroom.thread_models import (
    THREAD_MODEL_STORAGE_ERROR,
    clear_thread_model_override,
    resolve_thread_model_override,
    set_thread_model_override,
)
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tools.native_helpers import validate_action_params
from mindroom.turn_model import TurnBudget

if TYPE_CHECKING:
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

    def __init__(self) -> None:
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

    @staticmethod
    def _responders(context: ToolRuntimeContext) -> tuple[str, ...]:
        rooms = getattr(context.client, "rooms", None)
        room = (
            context.room
            if context.room is not None
            else (rooms.get(context.room_id) if isinstance(rooms, Mapping) else None)
        )
        config = context.current_config
        membership_index = context.require_agent_reply_memberships()
        if room is None:
            # Detached or recovered turns can lack a roster; still enforce the requester's responder access.
            return tuple(
                name
                for name in (*config.agents, *config.teams)
                if is_sender_allowed_for_responder(
                    context.requester_id,
                    name,
                    context.room_id,
                    config,
                    context.runtime_paths,
                    membership_index,
                )
            )
        return tuple(
            name
            for name, _ in joined_model_picker_entities(
                room,
                context.requester_id,
                config,
                context.runtime_paths,
                membership_index,
            )
        )

    @staticmethod
    def _storage_targets(context: ToolRuntimeContext, responders: tuple[str, ...]) -> tuple[str, ...]:
        return model_selection_targets(
            responders,
            requester_id=context.requester_id,
            room_id=context.room_id,
            config=context.current_config,
            runtime_paths=context.runtime_paths,
            membership_index=context.require_agent_reply_memberships(),
        )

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

    def _offered(self, context: ToolRuntimeContext, responders: tuple[str, ...]) -> frozenset[str]:
        allowed = selectable_models(context.current_config, responders) if responders else frozenset()
        child = self._child_allowed_models(context)
        return allowed if child is None else allowed & child

    async def _list_models(self) -> str:
        if isinstance(context := tool_context_or_error(self._payload, "Thread model"), str):
            return context
        allowed = self._offered(context, self._responders(context))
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
                for name, model in sorted(context.current_config.models.items())
                if name in allowed
            ],
        )

    async def _get_thread_model(self) -> str:
        resolved = self._thread_context()
        if isinstance(resolved, str):
            return resolved
        context, thread_id = resolved
        override = resolve_thread_model_override(context.runtime_paths, thread_id, config=context.current_config)
        responders = self._responders(context)
        allowed = self._offered(context, responders)
        entities = self._storage_targets(context, responders)
        stale_fields: dict[str, object] = {}
        if stale := {entity: name for entity, name in override.stale.items() if entity in entities}:
            stale_fields["stale_overrides"] = stale
            stale_fields["note"] = (
                "Stale overrides name models that are no longer configured, so room-level model selection applies "
                "to those entities."
            )
        return self._payload(
            "ok",
            action="get",
            thread_id=thread_id,
            overrides={
                entity: name
                for entity, name in override.active.items()
                if entity in entities and split_model_reference(name)[0] in allowed
            },
            available_models=sorted(allowed),
            **stale_fields,
        )

    @staticmethod
    def _resolve_switch(
        context: ToolRuntimeContext,
        model_name: str,
        switchable: frozenset[str],
        *,
        immediate: bool,
    ) -> str:
        # A removed model must not be saved, and this turn cannot switch to one added after it started.
        current = context.current_config
        config = context.config if immediate else current
        for catalog in (current.models, config.models):
            if model_name not in catalog:
                reason = unsupported_level_message(catalog, model_name) or f"Unknown model '{model_name}'"
                message = f"{reason}."
                raise ValueError(message)
        budget = TurnBudget(context.budget_monitor, context.requester_id, log_fallback=False)
        resolved = resolve_selectable_model(current, context.runtime_paths, model_name, switchable, budget)
        if immediate:
            resolved = resolve_selectable_model(
                config,
                context.runtime_paths,
                model_name,
                switchable,
                replace(budget, log_fallback=True),
            )
            if resolved not in current.models:
                raise ValueError(model_selection_refusal(resolved))
        return resolved

    async def _switch_thread_model(  # noqa: C901, PLR0911, PLR0912 - one answer per refusal or switch outcome
        self,
        model_name: str,
        *,
        when: _SwitchWhen = "next-turn",
    ) -> str | ToolOutcome:
        resolved = self._thread_context()
        if isinstance(resolved, str):
            return resolved
        context, thread_id = resolved
        fixed_model = when == "after-toolcall" and context._resumed_team_reply and running_child_run() is None
        if fixed_model:
            when = "next-turn"
        current = context.current_config
        responders = self._responders(context)
        if not responders:
            return self._payload("error", action="switch", message="This thread is unavailable for model selection.")
        immediate = when == "after-toolcall"
        # The current turn can belong to an unjoined child; only an immediate switch runs its model.
        entities = (*responders, context.agent_name) if immediate else responders
        switchable = selectable_models(current, entities)
        if immediate:
            switchable &= selectable_models(context.config, entities)
        child = self._child_allowed_models(context, immediate=immediate)
        # The caller's grant controls the alias the child can request, not the requester's budget swap.
        # Do not distinguish nonexistent aliases from aliases outside that grant.
        if child is not None and split_model_reference(model_name)[0] not in child:
            return self._payload("error", action="switch", message="Model is not allowed.")
        try:
            budgeted_model_name = self._resolve_switch(context, model_name, switchable, immediate=immediate)
        except ValueError as error:
            return self._payload("error", action="switch", message=str(error))
        if immediate and (observation := running_child_run()) is not None:
            denial = await authorize_child_route(
                observation,
                requested_model=model_name,
                resolved_model=budgeted_model_name,
                pinned_config=context.config,
                runtime_paths=context.runtime_paths,
            )
            if denial is not None:
                return self._payload("error", action="switch", message=denial)
        try:
            set_thread_model_override(
                context.runtime_paths,
                thread_id=thread_id,
                model_name=model_name,
                entity_names=self._storage_targets(context, responders),
                config=current,
            )
        except OSError:
            return self._payload("error", action="switch", message=THREAD_MODEL_STORAGE_ERROR)
        if when == "after-toolcall":
            fields: dict[str, object] = {
                "note": "The current response will continue with the new model after this tool call.",
            }
            if budgeted_model_name != model_name:
                fields = {
                    "requested_model": model_name,
                    "note": (
                        f"The requester's monthly budget is used up, so the current response continues with "
                        f"`{budgeted_model_name}`; `{model_name}` stays selected for this thread."
                    ),
                }
            model = context.config.models[budgeted_model_name]
            # Only this switch stops the run: the turn continues the response on the model it names.
            return ToolOutcome(
                content=self._payload(
                    "ok",
                    action="switch",
                    thread_id=thread_id,
                    model=budgeted_model_name,
                    provider=model.provider,
                    model_id=model.id,
                    when=when,
                    **fields,
                ),
                stop_after_call=True,
            )
        if budgeted_model_name != model_name:
            note = (
                "The new model applies from the next message in this thread, but the requester's monthly budget "
                f"is used up, so replies use `{budgeted_model_name}` until it resets."
            )
        else:
            note = "The new model applies from the next message in this thread."
        if fixed_model:
            note = f"This reply can't change models now. {note}"
        model = current.models[model_name]
        return self._payload(
            "ok",
            action="switch",
            thread_id=thread_id,
            model=model_name,
            provider=model.provider,
            model_id=model.id,
            when=when,
            note=note,
        )

    async def _reset_thread_model(self) -> str:
        resolved = self._thread_context()
        if isinstance(resolved, str):
            return resolved
        context, thread_id = resolved
        config = context.current_config
        entity_names = model_reset_targets(
            context.requester_id,
            context.room_id,
            config,
            context.runtime_paths,
            context.require_agent_reply_memberships(),
        )
        if not entity_names:
            return self._payload("error", action="reset", message="This thread is unavailable for model selection.")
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
