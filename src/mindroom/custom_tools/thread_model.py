"""Per-thread model switching tools for AI agents."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindroom.authorization import addressable_responder_names
from mindroom.config.models import unsupported_level_message
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.room_model_policy import RoomModelPolicyViolation, resolve_room_model_policy, room_model_policy_scope
from mindroom.thread_models import (
    THREAD_MODEL_STORAGE_ERROR,
    clear_thread_model_override,
    resolve_thread_model_override,
    set_thread_model_override,
)
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tools.native_helpers import validate_action_params
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model

if TYPE_CHECKING:
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_function import ToolFunction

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
    def _addressable_entities(context: ToolRuntimeContext) -> tuple[str, ...]:
        return addressable_responder_names(
            context.requester_id,
            context.room_id,
            context.config,
            context.runtime_paths,
            context.require_agent_reply_memberships(),
        )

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
                for name, model in sorted(context.config.models.items())
            ],
        )

    async def _get_thread_model(self) -> str:
        resolved = self._thread_context()
        if isinstance(resolved, str):
            return resolved
        context, thread_id = resolved
        override = resolve_thread_model_override(context.runtime_paths, thread_id, config=context.config)
        stale_fields: dict[str, object] = {}
        if override.stale:
            stale_fields["stale_overrides"] = override.stale
            stale_fields["note"] = (
                "Stale overrides name models that are no longer configured, so room-level model selection applies "
                "to those entities."
            )
        return self._payload(
            "ok",
            action="get",
            thread_id=thread_id,
            overrides=override.active,
            available_models=sorted(context.config.models),
            **stale_fields,
        )

    async def _switch_thread_model(
        self,
        model_name: str,
        *,
        when: _SwitchWhen = "next-turn",
    ) -> str | ToolOutcome:
        resolved = self._thread_context()
        if isinstance(resolved, str):
            return resolved
        context, thread_id = resolved
        # The turn runs on its own config while live reloads move on: a model removed since must not be saved for
        # later turns, and this turn cannot continue on one added since.
        current = context.current_config
        switchable = context.config.models.keys() & current.models.keys()
        if model_name not in context.config.models or model_name not in current.models:
            reason = unsupported_level_message(current.models, model_name)
            return self._payload(
                "error",
                action="switch",
                message=f"{reason}." if reason else f"Unknown model '{model_name}'.",
                available_models=sorted(switchable),
            )
        # Check the live room lock as well as the turn's inherited scope; validate both the selection and any budget
        # fallback before writing. Continuation uses the turn's own model config, future replies use the current one.
        config = context.config if when == "after-toolcall" else current
        try:
            with room_model_policy_scope(resolve_room_model_policy(current, context.runtime_paths, context.room_id)):
                budgeted_model_name = resolve_turn_model(
                    config,
                    context.runtime_paths,
                    ModelScope(entity=context.agent_name, explicit=model_name),
                    TurnBudget(
                        monitor=context.budget_monitor,
                        requester_id=context.requester_id,
                        log_fallback=when == "after-toolcall",
                    ),
                ).model_name
        except RoomModelPolicyViolation as exc:
            return self._payload("error", action="switch", message=str(exc))
        entity_names = self._addressable_entities(context)
        try:
            set_thread_model_override(
                context.runtime_paths,
                thread_id=thread_id,
                model_name=model_name,
                entity_names=entity_names,
                config=context.config,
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
        model = config.models[model_name]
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
        entity_names = self._addressable_entities(context)
        try:
            cleared = clear_thread_model_override(
                context.runtime_paths,
                thread_id,
                entity_names=entity_names,
                config=context.config,
            )
        except OSError:
            return self._payload("error", action="reset", message=THREAD_MODEL_STORAGE_ERROR)
        return self._payload(
            "ok",
            action="reset",
            thread_id=thread_id,
            cleared=cleared,
        )
