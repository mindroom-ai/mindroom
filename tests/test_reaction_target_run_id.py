"""Reaction hooks correlate only with a run ID already visible to their principal."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import AI_RUN_METADATA_KEY
from mindroom.conversation_resolver import ConversationResolver, ConversationResolverDeps
from mindroom.event_journal import EventClass, EventKind
from mindroom.event_journal.identity import journal_principal_id
from mindroom.hooks import EVENT_REACTION_RECEIVED, HookContextSupport, HookRegistry, HookRegistryState, hook
from mindroom.logging_config import get_logger
from mindroom.matrix.conversation_hydration import ConversationHydrator
from mindroom.matrix.conversation_reads import ConversationReader
from mindroom.matrix.identity import MatrixID
from mindroom.matrix.journal_ingress import _inbound_event, _projected_event
from mindroom.matrix.relation_lookup import RelationLookup
from mindroom.reaction_dispatch import ReactionDispatcher, ReactionDispatcherDeps
from tests.bot_helpers import _hook_plugin
from tests.conftest import bind_runtime_paths, test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.event_journal import EventJournalStore, PrincipalStore
    from mindroom.hooks import ReactionReceivedContext

_ROOM = "!room:localhost"
_OWNER = "@mindroom_test:localhost"
_PEER = "@mindroom_peer:localhost"
_TARGET = "$target"
_THREAD = "$thread"


def _event(event_id: str, sender: str, content: dict[str, object], **fields: object) -> nio.Event:
    event = nio.Event.parse_event(
        {
            "type": "m.room.message",
            "event_id": event_id,
            "sender": sender,
            "origin_server_ts": 1,
            "content": content,
            **fields,
        },
    )
    assert isinstance(event, nio.Event)
    return event


async def _admit(store: PrincipalStore, event: nio.Event, *, project: bool = True) -> None:
    kind = EventKind.REDACTION if isinstance(event, nio.RedactionEvent) else EventKind.MESSAGE
    event_class = EventClass.CONTEXT_ONLY if project else EventClass.ACTIONABLE
    await store.admit(
        _inbound_event(_ROOM, event, kind, event_class),
        _projected_event(_ROOM, event, kind, self_sender=_OWNER) if project else None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sender", "state", "expected"),
    [
        pytest.param(_OWNER, "visible", "initial-run", id="own"),
        pytest.param(_PEER, "visible", "initial-run", id="peer"),
        pytest.param(_OWNER, "edited", "edited-run", id="current-edit"),
        pytest.param(_PEER, "miss", None, id="other-principal-only"),
        pytest.param(_OWNER, "redacted", None, id="redacted-message"),
        pytest.param(_PEER, "edit-redacted", None, id="redacted-edit-awaits-refetch"),
    ],
)
async def test_reaction_hook_resolves_run_id_without_matrix_reads(
    journal_store: EventJournalStore,
    tmp_path: Path,
    sender: str,
    state: str,
    expected: str | None,
) -> None:
    """Read the current visible revision, not a journal payload, another principal, or a stale revision."""
    principal = journal_store.principal(journal_principal_id("test", _OWNER))
    content = {
        "msgtype": "m.text",
        "body": "Reply",
        "m.relates_to": {"rel_type": "m.thread", "event_id": _THREAD},
        AI_RUN_METADATA_KEY: {"version": 1, "run_id": "initial-run"},
    }
    original = _event(_TARGET, sender, content)
    # A journal admission alone does not make its content visible.
    await _admit(principal, original, project=state != "miss")
    if state == "miss":
        await _admit(journal_store.principal(journal_principal_id("peer", _PEER)), original)
    if state in {"edited", "edit-redacted"}:
        edit = {
            **content,
            "m.relates_to": {"rel_type": "m.replace", "event_id": _TARGET},
            "m.new_content": {**content, AI_RUN_METADATA_KEY: {"version": 1, "run_id": "edited-run"}},
        }
        await _admit(principal, _event("$edit", sender, edit, origin_server_ts=2))
    if state in {"redacted", "edit-redacted"}:
        redacts = "$edit" if state == "edit-redacted" else _TARGET
        await _admit(principal, _event("$redaction", sender, {}, type="m.room.redaction", redacts=redacts))

    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(Config(agents={"test": AgentConfig(display_name="Test")}), paths)
    client = AsyncMock(spec=nio.AsyncClient, user_id=_OWNER)
    orchestrator = SimpleNamespace(agent_bots={}, room_steward=None)
    runtime = SimpleNamespace(client=client, config=config, orchestrator=orchestrator, runtime_started_at=0)
    logger = get_logger(__name__)
    reader = ConversationReader(store=principal, hydrator=ConversationHydrator(principal, runtime, _OWNER))
    relations = RelationLookup(principal, runtime)
    resolver = ConversationResolver(
        ConversationResolverDeps(runtime, logger, paths, "test", MatrixID.parse(_OWNER), reader, relations),
    )
    seen: list[tuple[str | None, str | None]] = []

    @hook(EVENT_REACTION_RECEIVED)
    async def record(context: ReactionReceivedContext) -> None:
        seen.append((context.thread_id, context.target_run_id))

    registry = HookRegistryState(HookRegistry.from_plugins([_hook_plugin("reactions", [record])]))
    dispatcher = ReactionDispatcher(
        ReactionDispatcherDeps(
            runtime=runtime,
            logger=logger,
            runtime_paths=paths,
            agent_name="test",
            journal_dispatcher=MagicMock(),
            user_stop_reconciler=MagicMock(),
            ingress=MagicMock(),
            reserve_prompt_ingress_order=MagicMock(),
            enqueue_interactive_selection=AsyncMock(),
            hook_context=HookContextSupport(runtime, paths, "test", registry, reader, logger),
            resolver=resolver,
            config_confirmation=MagicMock(),
        ),
    )
    reaction = _event(
        "$reaction",
        "@user:localhost",
        {"m.relates_to": {"rel_type": "m.annotation", "event_id": _TARGET, "key": "👍"}},
        type="m.reaction",
    )
    assert isinstance(reaction, nio.ReactionEvent)
    # The independent, pre-existing thread lookup can contact Matrix; only the run-ID lookup must not.
    with patch.object(
        resolver,
        "resolve_related_event_thread_id_dispatch_snapshot_best_effort",
        return_value=_THREAD,
    ):
        await dispatcher._emit_reaction_hooks(_ROOM, reaction)
    assert seen == [(_THREAD, expected)]
    assert not client.mock_calls
