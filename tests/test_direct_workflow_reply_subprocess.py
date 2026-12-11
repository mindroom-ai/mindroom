"""Direct workflow replies that execute the saved script in a subprocess."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mindroom.config.models import ToolConfigEntry
from mindroom.history.request_messages import scope_history_messages
from mindroom.history.storage import remove_history_of_redacted_events
from mindroom.matrix.event_types import WORKFLOW_RUN_CONTENT_KEY
from mindroom.matrix.visible_body import visible_content_from_content
from mindroom.run_metadata_keys import MATRIX_RESPONSE_EVENT_ID_METADATA_KEY
from mindroom.script_runs.store import ScriptRunStore
from mindroom.shell.supervisor import background_script_supervision_supported
from mindroom.workflow_runs.models import WorkflowRunState
from mindroom.workflow_runs.view import RunViews
from tests.test_direct_workflow_reply import _after_start, _attributed_request, _tool_hooks
from tests.test_reply_endings_characterization import _turn
from tests.test_workflow_direct_accounting import _payload, _planner, _wire
from tests.test_workflow_local_integration import local_stack  # noqa: F401 - pytest fixture
from tests.usage_helpers import usage_rows

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.models import ToolDeferMode
    from mindroom.hooks.context import ToolAfterCallContext, ToolBeforeCallContext
    from tests.test_workflow_local_integration import LocalWorkflowStack

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize(
    ("structured", "defer"),
    [(False, False), (True, False), (True, "code_mode")],
    ids=["plain", "structured", "code-mode"],
)
@pytest.mark.skipif(
    not background_script_supervision_supported(),
    reason="Local execution requires process supervision",
)
async def test_saved_workflow_creates_one_reply_and_an_independent_graph_card(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    local_stack: LocalWorkflowStack,  # noqa: F811 - pytest fixture
    structured: bool,
    defer: ToolDeferMode,
) -> None:
    """The planner starts a saved workflow even when its toolkit is hidden from ordinary model calls."""
    turn = await _turn(
        tmp_path / "bot",
        monkeypatch,
        streaming=True,
        scripts={"default": []},
        tools=(ToolConfigEntry(name="workflow", defer=defer),),
    )
    local_stack.script_store = ScriptRunStore(turn.bot.runtime_paths)
    local_stack.scripts.store = local_stack.broker.store = local_stack.script_store
    context = _wire(turn, local_stack)
    assert turn.bot.config.agents["general"].show_tool_calls is True
    events: list[ToolBeforeCallContext | ToolAfterCallContext] = []
    plans, ended = _planner(turn, *_tool_hooks(events))
    request, prompt_block = _attributed_request(structured=structured)
    views = RunViews(
        local_stack.engine,
        client=lambda _: turn.bot.client,
        homeserver_url="http://localhost",
        live_frames=lambda: False,
    )
    await views.start()
    try:
        await turn.runner.generate_response(request)
        (run,) = local_stack.store.list_runs()
        assert run.state == WorkflowRunState.COMPLETED, (run.state, run.error)
        await views.show(run.run_id)
    finally:
        await views.close()
    assert [ctx.available_workflows for ctx in plans] == [("report",)]
    assert turn.models["default"].requests == []
    cards = [visible_content_from_content(write) for write in turn.homeserver.writes]
    card = next(content for content in reversed(cards) if WORKFLOW_RUN_CONTENT_KEY in content)
    assert card["msgtype"] == "m.notice"
    assert "graph" in card[WORKFLOW_RUN_CONTENT_KEY]
    (record,) = turn.agent_runs()
    assert record.model is record.model_name is record.metrics is None
    assert record.metadata is not None
    assert record.metadata["workflow_run_id"] == run.run_id
    assert record.metadata[MATRIX_RESPONSE_EVENT_ID_METADATA_KEY] == (await turn.reply()).event_id
    assert record.messages[0].role == "user"
    after = _after_start(events)
    assert (after.result, after.error, after.blocked) == ("Saved answer", None, False)
    payload = _payload(turn)
    assert payload["status"] == "completed"
    assert payload["usage"].keys() == {"duration"}
    assert ended[-1].run is not None
    assert ended[-1].run.provider_calls == ()
    storage = turn.runner.deps.state_writer.create_storage(context.execution_identity)
    assert usage_rows(storage, record.run_id) == []
    scope = turn.runner.deps.state_writer.history_scope()
    session = storage.load_session(context.session_id)
    assert session is not None
    history = scope_history_messages(
        session.runs,
        scope=scope,
        num_history_runs=1,
        num_history_messages=None,
        max_tool_calls_from_history=None,
    )
    intro = turn.bot.config.get_prompt("CURRENT_MESSAGE_PROMPT_INTRO")
    assert [(m.role, m.content) for m in history] == [("user", intro + prompt_block), ("assistant", "Saved answer")]

    async def redacted(event_ids: tuple[str, ...]) -> dict[str, str | None]:
        assert "$event" in event_ids
        return {"$event": None}

    assert await remove_history_of_redacted_events(storage, session, redacted) == ["$event"]
    assert storage.get_run(record.run_id) is None
