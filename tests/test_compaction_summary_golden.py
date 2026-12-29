"""The compaction summary request is the ``compaction_summary`` prompt golden's, byte for byte, from production code.

The golden's first turn stores its run and manual compaction is scheduled; the next reply compacts that run before it
answers, with one summary request. Here the run the first turn stores is seeded from the golden's own
requests, and the runtime's pre-reply compaction (summarizer loading through the provider registry, the summary input,
and the summary call) sends the summary request to the recorder the prompt goldens were captured with.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mindroom.config.resolution import entity_model_name
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import estimate_summary_wrapper_tokens
from mindroom.history.runtime import _compact_stored_scope
from mindroom.history.session_context import ScopeSessionContext
from mindroom.history.storage import read_scope_state
from mindroom.history.types import HistoryScope, with_force_compaction
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from tests.agno_parity.golden_files import render
from tests.agno_parity.prompt_scenarios import SCENARIOS, Recorder, call_dict, load_golden, normalize
from tests.fakes.scripted_model import ScriptedModel
from tests.support.sessions import seed_session

if TYPE_CHECKING:
    from pathlib import Path

_GOLDEN = "compaction_summary"
# What the first turn stores beside its messages: the Matrix event ids it read and answered, and its requester.
_FIRST_TURN_METADATA = {
    "correlation_id": "correlation-1",
    "matrix_event_id": "$current:localhost",
    "matrix_seen_event_ids": ["$current:localhost", "$earlier:localhost"],
    "reply_to_event_id": "$current:localhost",
    "requester_id": "@user:localhost",
    "room_id": "!room:localhost",
    "thread_id": "$thread:localhost",
}


def _first_turn_run(golden: dict[str, object]) -> RunRecord:
    """Return the run the first turn stores: its user messages without the system prompt, then its answer."""
    requests = golden["requests"]
    assert isinstance(requests, list)
    first_messages = [Message.from_dict(message) for message in requests[0]["messages"] if message["role"] != "system"]
    return RunRecord(
        run_id="run-compact",
        agent_id="assistant",
        session_id="!room:localhost:$thread:localhost",
        status=RunStatus.completed,
        messages=[*first_messages, Message(role="assistant", content="ok")],
        metadata=dict(_FIRST_TURN_METADATA),
    )


@pytest.mark.asyncio
async def test_the_compaction_summary_request_equals_the_golden(tmp_path: Path) -> None:
    """Compacting the first turn's run sends the golden's summary request: prompt, serialized run, model, and shape."""
    golden = load_golden(_GOLDEN)
    scenario = SCENARIOS[_GOLDEN]
    assert scenario.turn is not None
    turn = scenario.turn(tmp_path)
    session = ConversationSession(
        session_id="!room:localhost:$thread:localhost",
        kind="agent",
        owner_id=turn.agent_name,
        runs=[_first_turn_run(golden)],
    )
    session.metadata = with_force_compaction(session.metadata)
    storage = create_session_storage(turn.agent_name, turn.config, turn.runtime_paths, execution_identity=None)
    seed_session(storage, session)
    inputs = resolve_history_preparation_inputs(
        config=turn.config,
        history_settings=turn.config.resolve_scope(turn.agent_name).history_settings,
        active_model_name=entity_model_name(turn.config, turn.agent_name),
    )
    recorder = Recorder(responder=scenario.responder)
    destination = ScriptedModel([])
    wrapper_tokens = estimate_summary_wrapper_tokens(destination)
    assert wrapper_tokens is not None
    # The public golden scenario leaves 181,373 body tokens: 183,616 limit - 2,151 static - 92 replay wrapper.
    max_summary_tokens = 181_373 + wrapper_tokens

    with recorder.installed():
        result = await _compact_stored_scope(
            ScopeSessionContext(
                HistoryScope(kind="agent", scope_id=session.owner_id),
                storage,
                session,
                session.session_id,
                lambda: storage,
            ),
            inputs,
            destination,
            turn.config,
            turn.runtime_paths,
            state=read_scope_state(session),
            history_budget=None,
            max_summary_tokens=max_summary_tokens,
            before_tokens=0,
            runs_before=1,
            lifecycle=None,
        )

    summary_request = golden["requests"][-1]
    requests = normalize([call_dict(call) for call in recorder.ordered_calls()], tmp_path)
    assert requests == [summary_request]
    assert render(requests) == render([summary_request])
    assert result.outcome is not None
    assert result.outcome.compacted_run_count == 1
    stored = storage.load_session(session.session_id)
    assert stored is not None
    assert stored.summary is not None
    assert stored.runs == []
