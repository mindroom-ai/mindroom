"""Reaction hooks correlate only with a run ID already visible to their principal."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import AI_RUN_METADATA_KEY, TURN_RESTRICTIONS_KEY
from mindroom.conversation_resolver import ConversationResolver, ConversationResolverDeps
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.event_journal import EventClass, EventKind, SemanticConsumer
from mindroom.event_journal.identity import journal_principal_id
from mindroom.hooks import EVENT_REACTION_RECEIVED, HookContextSupport, HookRegistry, HookRegistryState, hook
from mindroom.ingress_validation import IngressValidator, IngressValidatorDeps
from mindroom.logging_config import get_logger
from mindroom.matrix.conversation_hydration import ConversationHydrator
from mindroom.matrix.conversation_reads import ConversationReader
from mindroom.matrix.identity import MatrixID
from mindroom.matrix.journal_ingress import _inbound_event, _projected_event
from mindroom.matrix.relation_lookup import RelationLookup
from mindroom.reaction_dispatch import ReactionDispatcher, ReactionDispatcherDeps
from mindroom.turn_restrictions import SLACK_WRITE_CAPABILITY
from tests.bot_helpers import _hook_plugin
from tests.conftest import bind_runtime_paths, test_runtime_paths
from tests.identity_helpers import entity_ids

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


_CONTENT = {"msgtype": "m.text", "body": "Reply", AI_RUN_METADATA_KEY: {"version": 1, "run_id": "initial-run"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["✅", "🛑"], ids=["approval", "stop"])
@pytest.mark.parametrize("target", ["$target\x00suffix", "$target\ud800"], ids=["nul", "surrogate"])
async def test_unstorable_reaction_target_is_ignored_before_dispatch(key: str, target: str) -> None:
    """Invalid targets never reach any consumer, including approval and stop lookups."""
    deps = MagicMock()
    dispatcher = ReactionDispatcher(deps)
    reaction = _event(
        "$reaction",
        "@user:localhost",
        {"m.relates_to": {"rel_type": "m.annotation", "event_id": target, "key": key}},
        type="m.reaction",
    )
    assert isinstance(reaction, nio.ReactionEvent)

    assert (
        await dispatcher.dispatch(nio.MatrixRoom(_ROOM, _OWNER), reaction) is TurnDispatchOutcome.INTENTIONALLY_IGNORED
    )
    assert deps.mock_calls == []


@pytest.mark.asyncio
async def test_run_id_is_local_to_the_principal_and_current_revision(journal_store: EventJournalStore) -> None:
    """A peer can project the message independently; an edit or redaction changes the read."""
    owner = journal_store.principal(journal_principal_id("test", _OWNER))
    peer = journal_store.principal(journal_principal_id("peer", _PEER))
    target = {"room_id": _ROOM, "event_id": _TARGET}
    original = _event(_TARGET, _OWNER, _CONTENT)
    await _admit(owner, original)
    await _admit(peer, original, project=False)
    assert await owner.visible_ai_run_id(**target) == "initial-run"
    assert await peer.visible_ai_run_id(**target) is None

    edit = {
        **_CONTENT,
        "m.relates_to": {"rel_type": "m.replace", "event_id": _TARGET},
        "m.new_content": {**_CONTENT, AI_RUN_METADATA_KEY: {"version": 1, "run_id": "edited-run"}},
    }
    await _admit(owner, _event("$edit", _OWNER, edit, origin_server_ts=2))
    assert await owner.visible_ai_run_id(**target) == "edited-run"
    for redacts in ("$edit", _TARGET):
        await _admit(owner, _event(f"$redact-{redacts[1:]}", _OWNER, {}, type="m.room.redaction", redacts=redacts))
        assert await owner.visible_ai_run_id(**target) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [False, True], ids=["untrusted", "managed"])
async def test_reaction_hook_resolves_run_id_without_matrix_reads(
    journal_store: EventJournalStore,
    tmp_path: Path,
    *,
    managed: bool,
) -> None:
    """Run linkage comes from the local projection; policy comes only from a managed reaction sender."""
    principal = journal_store.principal(journal_principal_id("test", _OWNER))
    await _admit(principal, _event(_TARGET, _PEER, _CONTENT))
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(agents={"test": AgentConfig(display_name="Test"), "peer": AgentConfig(display_name="Peer")}),
        paths,
    )
    client = AsyncMock(spec=nio.AsyncClient, user_id=_OWNER)
    orchestrator = SimpleNamespace(agent_bots={}, room_steward=None, reactive_triggers=None)
    runtime = SimpleNamespace(
        client=client,
        config=config,
        orchestrator=orchestrator,
        runtime_started_at=0,
        admission_fence=nullcontext,
    )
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
        await context.send_message(_ROOM, "Noted the reaction")

    registry = HookRegistryState(HookRegistry.from_plugins([_hook_plugin("reactions", [record])]))
    ingress = IngressValidator(
        IngressValidatorDeps(
            runtime=runtime,
            runtime_paths=paths,
            agent_name="test",
            matrix_id=MatrixID.parse(_OWNER),
            turn_store=MagicMock(),
            turn_policy=MagicMock(can_reply_to_sender_in_room=MagicMock(return_value=True)),
            settle_ignored_sources=AsyncMock(),
        ),
    )
    dispatcher = ReactionDispatcher(
        ReactionDispatcherDeps(
            runtime=runtime,
            logger=logger,
            runtime_paths=paths,
            agent_name="test",
            journal_dispatcher=MagicMock(semantic_consumer=MagicMock(return_value=SemanticConsumer.REACTION_HOOKS)),
            user_stop_reconciler=MagicMock(),
            ingress=ingress,
            reserve_prompt_ingress_order=MagicMock(),
            enqueue_interactive_selection=AsyncMock(),
            hook_context=HookContextSupport(runtime, paths, "test", registry, reader, logger),
            resolver=resolver,
            config_confirmation=MagicMock(),
        ),
    )
    reaction = _event(
        "$reaction",
        entity_ids(config, paths)["peer"].full_id if managed else "@user:localhost",
        {
            "m.relates_to": {"rel_type": "m.annotation", "event_id": _TARGET, "key": "👍"},
            TURN_RESTRICTIONS_KEY: {"denied": [SLACK_WRITE_CAPABILITY]},
        },
        type="m.reaction",
    )
    assert isinstance(reaction, nio.ReactionEvent)
    # The independent, pre-existing thread lookup can contact Matrix; only the run-ID lookup must not.
    sender = AsyncMock(return_value="$hook")
    with (
        patch.object(resolver, "resolve_related_event_thread_id_dispatch_snapshot_best_effort", return_value=_THREAD),
        patch.object(dispatcher.deps.hook_context, "send_message", sender),
    ):
        assert (
            await dispatcher.dispatch(nio.MatrixRoom(_ROOM, _OWNER), reaction)
            is TurnDispatchOutcome.INTENTIONALLY_IGNORED
        )
    assert seen == [(_THREAD, "initial-run")]
    sent_content = sender.await_args.args[4]
    if managed:
        assert sent_content[TURN_RESTRICTIONS_KEY] == {"denied": [SLACK_WRITE_CAPABILITY]}
    else:
        assert TURN_RESTRICTIONS_KEY not in sent_content
    assert not client.mock_calls
