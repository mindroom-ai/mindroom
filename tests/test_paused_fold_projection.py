"""The first fold of a stored approval retires the private state in its old assistant row."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.config.main import Config
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.runs import RunStatus
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.dialect import relation
from tests.delegation_helpers import approval_calls_for, approval_executor, respond, resume
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.fakes.summary_model import summary_model
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import test_runtime_paths as make_runtime_paths
from tests.support.composable_graph_memory import GRAPH_TEXT, composed_graph_config, matrix_identity
from tests.support.composable_graph_memory import graph_search as graph_search  # noqa: PLC0414 - pytest fixture
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.database import ResolvedStoreDatabase
    from mindroom.session_storage.store import ConversationStore

_MARKERS = ("REASONING_SENTINEL", "REDACTED_SENTINEL", "PROVIDER_SENTINEL", "CHECKPOINT_SENTINEL", "SIGNATURE_SENTINEL")


def _raw_rows(store: ConversationStore, run_id: str) -> dict[str, tuple[int | None, dict[str, Any]]]:
    with store.transaction(write=False) as connection:
        target = relation(connection, store.names.log_messages)
        return {
            message_id: (folded_by, json.loads(data))
            for message_id, folded_by, data in connection.execute(
                f"SELECT message_id, folded_by, data FROM {target} WHERE run_id = ?",  # noqa: S608
                (run_id,),
            )
        }


def _paused_steps() -> tuple[str, list[Any]]:
    steps = calls(
        {**tool_call("calculate", "sum", action="add", a=1, b=2), "thought_signature": "SIGNATURE_SENTINEL"},
        content="The visible saved answer. " * 2_200,
        metrics=usage(11_000, 30),
    )
    completed = steps[-1]
    assert isinstance(completed, TurnCompleted)
    assistant = replace(
        completed.message,
        reasoning_content="REASONING_SENTINEL",
        redacted_reasoning_content="REDACTED_SENTINEL",
        provider_data={"stored-replay": "PROVIDER_SENTINEL"},
        meta=MessageMeta(native_compaction={"route": "CHECKPOINT_SENTINEL"}),
    )
    steps[-1] = replace(completed, message=assistant)
    return assistant.id, steps


@pytest.mark.asyncio
@pytest.mark.parametrize("revoked", [False, True], ids=["authorized", "revoked"])
@pytest.mark.usefixtures("graph_search")
async def test_ordinary_approval_fold_projects_the_stored_pause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    conversation_database: ResolvedStoreDatabase,
    *,
    revoked: bool,
) -> None:
    """No resume checkpoint: observe the actual folded payload before and after the final save."""
    paths = make_runtime_paths(tmp_path)
    monkeypatch.setattr(
        "mindroom.session_storage.agent_storage.session_database_settings",
        lambda *_args: conversation_database,
    )
    config = composed_graph_config(
        "none",
        models={
            "default": {"provider": "openai", "id": "test-model", "context_window": 60_000},
            "summary": {"provider": "openai", "id": "summary-model", "context_window": 60_000},
        },
        defaults={
            "tools": [],
            "num_history_runs": 10,
            "compaction": {"replay_window_tokens": 12_000, "reserve_tokens": 1_000, "model": "summary"},
        },
        agents={"mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["calculator"]}},
        tool_approval={"rules": [{"match": "calculate", "action": "require_approval"}]},
        background_tool_jobs={"enabled": False},
    )
    persist_entity_accounts(config, paths)
    identity = matrix_identity()
    store = create_session_storage("mind", config, paths, identity)
    assistant_id, steps = _paused_steps()
    model = ScriptedModel([steps])
    summarizer = summary_model("## Goal\nCompute the sum.")
    install_model_providers(monkeypatch, {"default": model, "summary": summarizer})
    prompt = "Atlas observatory: add 1 and 2."
    paused = await respond("mind", prompt, config=config, runtime_paths=paths, identity=identity)
    assert isinstance(paused, PausedAttempt), paused
    before = _raw_rows(store, paused.run_id)
    assert before[assistant_id][0] is None
    assert all(marker in repr(before[assistant_id][1]) for marker in _MARKERS)
    assert GRAPH_TEXT in repr(before)
    [user] = [
        payload for _, payload in before.values() if payload["role"] == "user" and prompt in str(payload.get("content"))
    ]
    authored = config.authored_model_dump()
    if revoked:
        authored["memory"].pop("recall", None)
    current = Config.model_validate(authored)
    during: list[dict[str, tuple[int | None, dict[str, Any]]]] = []

    async def inspect_fold() -> None:
        assert (run := store.get_run(paused.run_id)) is not None
        assert run.status is RunStatus.paused
        during.append(_raw_rows(store, paused.run_id))

    model.turns.append([Await(inspect_fold), *answer("Done.", metrics=usage(200, 4))])
    result = await resume(
        approval_executor(current, paths),
        paused,
        approval_calls_for(paused, default_agent="mind", toolkit_names={"calculate": "calculator"}),
        agent_name="mind",
        identity=identity,
        config=current,
        runtime_paths=paths,
        decisions={"sum": True},
        request_body=prompt,
    )
    assert isinstance(result, CompletedApprovalRun), result
    assert (run := store.get_run(paused.run_id)) is not None
    assert run.status is RunStatus.completed
    assert len(summarizer.requests) == 1
    assert any(GRAPH_TEXT in message.get_content_string() for message in model.requests[1].messages) is not revoked
    [at_fold] = during
    after = _raw_rows(store, paused.run_id)
    _assert_first_fold(before[assistant_id][1], at_fold, after, user)


def _assert_first_fold(
    original: dict[str, Any],
    during: dict[str, tuple[int | None, dict[str, Any]]],
    after: dict[str, tuple[int | None, dict[str, Any]]],
    user: dict[str, Any],
) -> None:
    message_id = original["id"]
    fold_id, assistant = after[message_id]
    assert fold_id is not None
    assert during[message_id] == after[message_id]
    assert during[user["id"]][1] == user
    assert after[user["id"]][1]["content"] == user["content"]
    assert assistant["content"] == original["content"]
    assert assistant["metrics"] == original["metrics"]
    [call] = assistant["tool_calls"]
    assert call["function"] == original["tool_calls"][0]["function"]
    [receipt] = [
        payload for row, payload in after.values() if payload.get("tool_call_id") == call["id"] and row == fold_id
    ]
    assert '"result": 3.0' in receipt["content"]
    assert during[receipt["id"]] == after[receipt["id"]]
    assert not [marker for marker in _MARKERS if marker in repr(after)]
    assert GRAPH_TEXT not in repr(after)
