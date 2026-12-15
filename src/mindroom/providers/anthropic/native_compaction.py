"""Claude native compaction: the request edit, the replay projection, and the checkpoint recorded on each response.

Claude compacts a long conversation server-side when a request carries the ``compact_20260112`` edit, and
returns a ``compaction`` block whose encrypted content replaces the earlier prefix on later requests. MindRoom
stores that checkpoint on the assistant message in ``meta.native_compaction`` without changing the
canonical conversation, so another model or the portable compactor can still read the original messages.
The shared selection and route rules live in :mod:`mindroom.native_compaction`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final, Literal

from mindroom.model_defaults import ANTHROPIC_BASE_URL_DEFAULT, ANTHROPIC_OPENROUTER_BASE_URL
from mindroom.native_compaction import (
    checkpoint_items,
    native_checkpoint_state,
    native_replay,
    native_replay_route_matches,
)
from mindroom.providers.anthropic.legacy_stored_turns import current_claude_turn
from mindroom.providers.claude_wire_blocks import CLAUDE_BLOCKS_KEY
from mindroom.providers.model_families import parse_claude_model

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelRequest
    from mindroom.providers.anthropic.settings import ClaudeRouteKind, ClaudeSettings

COMPACTION_BETA: Final = "compact-2026-01-12"
ON_DEMAND_COMPACTION_BETA: Final = "compact-2026-09-04"
_COMPACTION_EDIT_TYPE = "compact_20260112"
_EPHEMERAL_THINKING_KEY = "claude_thinking_with_ephemeral_input"
_THINKING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})
# Claude requires at least this many input tokens before it compacts.
MIN_COMPACTION_THRESHOLD = 50_000
_NATIVE_COMPACTION_ROUTES: frozenset[ClaudeRouteKind] = frozenset({"anthropic", "vertexai_claude"})
_COMPACTION_INSTRUCTIONS = (
    "Summarize the conversation for continuation inside <summary></summary> tags. "
    "Preserve user requests, decisions, constraints, completed work, and next steps. "
    "Do not repeat system instructions. Do not call any tools; respond with text only."
)


def _compact_edits(context_management: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    edits = context_management.get("edits", []) if isinstance(context_management, dict) else []
    return [edit for edit in edits if isinstance(edit, dict) and edit.get("type") == _COMPACTION_EDIT_TYPE]


def authored_native_compaction_supported(*, route: ClaudeRouteKind, settings: ClaudeSettings) -> bool:
    """Return whether the model's own ``context_management`` carries a compaction edit MindRoom can replay."""
    edits = _compact_edits(settings.effective_context_management()) if route in _NATIVE_COMPACTION_ROUTES else []
    return bool(edits) and not any(edit.get("pause_after_compaction") for edit in edits)


def _supports_native_compaction(model_id: str) -> bool:
    if (model := parse_claude_model(model_id)) is None:
        return False
    return model.is_mythos_preview or model.released_since((5, 0), opus=(4, 6), sonnet=(4, 6), haiku=(5, 5))


def managed_native_compaction_protocol(
    *,
    route: ClaudeRouteKind,
    model_id: str,
    settings: ClaudeSettings,
    endpoint: str | None,
) -> Literal["compact-2026-09-04", "compact-2026-01-12"] | None:
    """Select the managed compaction beta, or leave the provider's request policy alone."""
    if (
        route not in _NATIVE_COMPACTION_ROUTES
        or not _supports_native_compaction(model_id)
        or settings.context_management is not None
        or settings.has_body_overrides(("context_management",))
        # OpenRouter can switch to another model without notice.
        or (endpoint == ANTHROPIC_OPENROUTER_BASE_URL and settings.has_body_overrides(("models", "fallbacks")))
    ):
        return None
    if route == "vertexai_claude" or endpoint == ANTHROPIC_OPENROUTER_BASE_URL:
        return COMPACTION_BETA
    if endpoint != ANTHROPIC_BASE_URL_DEFAULT:
        return None
    # The signed block cannot replay alongside a remaining task budget, and MindRoom needs to own the prefix.
    task_budget = (settings.effective_output_config() or {}).get("task_budget") or {}
    if (
        task_budget.get("remaining") is not None
        or COMPACTION_BETA in settings.authored_beta_options(settings.authored_default_headers(route))[1]
        or settings.has_body_overrides(("messages", "thread"))
    ):
        return None
    return ON_DEMAND_COMPACTION_BETA


def on_demand_compaction() -> dict[str, str]:
    """Ask Claude to return a signed compaction block instead of an answer."""
    return {"type": "summarize", "instructions": _COMPACTION_INSTRUCTIONS}


def compaction_context_management(threshold: int) -> dict[str, Any]:
    """Return the ``context_management`` edit that asks Claude to compact once the input reaches ``threshold``."""
    return {
        "edits": [
            {
                "type": _COMPACTION_EDIT_TYPE,
                "trigger": {"type": "input_tokens", "value": threshold},
                "pause_after_compaction": False,
                "instructions": _COMPACTION_INSTRUCTIONS,
            },
        ],
    }


def uses_compaction_edit(context_management: Mapping[str, Any] | None) -> bool:
    """Return whether the effective context management asks Claude to compact, so the request needs the beta.

    An edit that pauses after compaction is refused, because MindRoom requires automatic continuation.
    """
    edits = _compact_edits(context_management)
    if any(edit.get("pause_after_compaction") for edit in edits):
        msg = "pause_after_compaction=True is unsupported; MindRoom requires automatic continuation."
        raise ValueError(msg)
    return bool(edits)


def _is_unsigned_thinking(block: dict[str, Any]) -> bool:
    """Return whether a stored thinking block was never signed, as when a stream stops mid-block.

    The API rejects an unsigned thinking block on replay. Empty thinking text is normal and stays; only the
    missing signature makes the block invalid.
    """
    return block.get("type") == "thinking" and not block.get("signature")


def native_replay_messages_for_route(
    messages: Sequence[Message],
    *,
    route: str | None,
    manual_thinking: bool,
) -> tuple[list[Message], bool]:
    """Project the conversation for one request: the latest checkpoint plus its tail, with replayable thinking.

    Also returns whether the projection replays a stored checkpoint of ``route``. Thinking after a removed
    checkpoint is signed against a different prefix, so its whole later chain is dropped on routes that do not
    replay that checkpoint; a response produced after fallback starts a new valid chain. Thinking bound to
    ephemeral input is dropped only from the historical response that saw it. Legacy manual thinking requires
    unchanged thinking inside a tool turn and predates prefix binding, so it keeps every signed block.
    Unsigned thinking never replays. Each change is to a turn's stored blocks, the only part of a stored Claude turn
    that replays. The input messages are not mutated.
    """
    projected = native_replay(messages, route)
    active_route = projected.route
    prepared = [current_claude_turn(message) for message in projected.messages]
    replays_checkpoint = active_route is not None and any(
        checkpoint_items(message, active_route) for message in prepared
    )
    thinking_route = active_route if replays_checkpoint else None
    result: list[Message] = []
    stale_thinking = False
    for message in prepared:
        data = message.provider_data or {}
        items = checkpoint_items(message, active_route)
        blocks = data.get(CLAUDE_BLOCKS_KEY)
        if items:
            stale_thinking = False
        elif isinstance(blocks, list) and any(
            block.get("type") == "compaction" and block.get("content") for block in blocks
        ):
            stale_thinking = True
        elif (matches := native_replay_route_matches(message, thinking_route)) is not None:
            stale_thinking = not matches
        dropped_types = {"compaction"}
        ephemeral_thinking = message.from_history and data.get(_EPHEMERAL_THINKING_KEY) is True
        if (stale_thinking or ephemeral_thinking) and not manual_thinking:
            dropped_types.update(_THINKING_BLOCK_TYPES)
        if items:
            replayed = [item for item in items if not _is_unsigned_thinking(item)]
        elif isinstance(blocks, list):
            replayed = [
                block for block in blocks if block.get("type") not in dropped_types and not _is_unsigned_thinking(block)
            ]
        else:
            result.append(message)
            continue
        result.append(replace(message, provider_data={**data, CLAUDE_BLOCKS_KEY: replayed}))
    return result, replays_checkpoint


def record_native_checkpoint_on(
    message: Message,
    request: ModelRequest,
    *,
    checkpoint_prefix: bool,
) -> None:
    """Record a response's native checkpoint and whether its thinking was bound to ephemeral input."""
    provider_data = message.provider_data or {}
    # An operator-authored edit can return a raw summary even with managed compaction off.
    if request.has_ephemeral_messages and CLAUDE_BLOCKS_KEY in provider_data:
        blocks = provider_data[CLAUDE_BLOCKS_KEY]
        provider_data[CLAUDE_BLOCKS_KEY] = [block for block in blocks if block.get("type") != "compaction"]
        if any(block.get("type") in _THINKING_BLOCK_TYPES for block in blocks):
            provider_data[_EPHEMERAL_THINKING_KEY] = True
    # The API serializes a no-op compaction with a null summary, which the stored blocks omit; restore the
    # explicit marker so the shared selector sees the no-op rather than an opaque payload.
    items = [
        {**block, "content": block.get("content")} if block.get("type") == "compaction" else block
        for block in provider_data.get(CLAUDE_BLOCKS_KEY, [])
    ]
    message.meta = replace(
        message.meta,
        native_compaction=native_checkpoint_state(
            items,
            request.native_compaction,
            checkpoint_prefix=checkpoint_prefix,
            on_demand=request.compact_on_demand,
        ),
    )


__all__ = [
    "COMPACTION_BETA",
    "MIN_COMPACTION_THRESHOLD",
    "ON_DEMAND_COMPACTION_BETA",
    "authored_native_compaction_supported",
    "compaction_context_management",
    "managed_native_compaction_protocol",
    "native_replay_messages_for_route",
    "on_demand_compaction",
    "record_native_checkpoint_on",
    "uses_compaction_edit",
]
