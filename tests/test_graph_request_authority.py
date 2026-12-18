"""The graph loop uses the same live config that admitted the detached request."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from mindroom.constants import resolve_runtime_paths
from mindroom.knowledge_graph import store as store_module
from mindroom.knowledge_graph.runtime import KnowledgeGraphRuntime
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.tool_system.runtime_context import live_runtime_config
from tests.api.conftest import publish_api_config, request_for, save_edited_config
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.runtime_fakes import openai_compat_app
from tests.runtime_fixture_helpers import bind_runtime_paths
from tests.support.composable_graph_memory import composed_graph_config
from tests.support.turn_mocks import install_model_providers
from tests.test_knowledge_graph_ingestion import _no_redactions

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths


@pytest.mark.asyncio
@pytest.mark.parametrize("deny_embedding", [True, False], ids=["new-denial", "new-embedder"])
async def test_dashboard_enable_reaches_the_graph_loop_with_the_live_policy_and_embedder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    deny_embedding: bool,
) -> None:
    """Use the real detached completion and store, before the runtime applies the save."""
    from mindroom.knowledge_graph.clients import MindRoomGraphiti  # noqa: PLC0415

    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={"OPENAI_COMPAT_ALLOW_UNAUTHENTICATED": "true"},
    )
    applied = bind_runtime_paths(
        composed_graph_config(
            "none",
            memory={"backend": "none", "embedder": {"provider": "openai", "config": {"model": "old-embedder"}}},
            agents={"mind": {"display_name": "Mind", "knowledge_graph": False, "tools": ["memory"]}},
        ),
        paths,
    )
    app = openai_compat_app(paths)
    publish_api_config(app, applied)
    runtime = KnowledgeGraphRuntime(paths, lambda: applied, live_runtime_config, _no_redactions)
    model = ScriptedModel([answer("Done.")])
    install_model_providers(monkeypatch, {"default": model})
    sent: list[str] = []
    request_loop = asyncio.get_running_loop()

    def fake_embedder(config: Config, _paths: RuntimePaths) -> SimpleNamespace:
        name = config.memory.embedder.config.model

        async def embed(texts: list[str], *, purpose: str) -> list[list[float]]:
            assert asyncio.get_running_loop() is not request_loop
            assert purpose == "query"
            sent.append(name)
            return [[1.0] * 32 for _ in texts]

        return SimpleNamespace(aembed=embed, sends_batches=False)

    async def search(client: MindRoomGraphiti, query: str, **_kwargs: object) -> SimpleNamespace:
        await client.embedder.create([query])
        return SimpleNamespace(edges=[])

    def edit(payload: dict[str, Any]) -> None:
        payload["agents"]["mind"]["knowledge_graph"] = True
        payload["memory"]["recall"] = ["knowledge_graph"]
        if deny_embedding:
            payload["ai_policy"] = {"default": "any", "purposes": {"embedding": []}}
        else:
            payload["memory"]["embedder"]["config"]["model"] = "new-embedder"

    monkeypatch.setattr(store_module, "create_configured_embedder", fake_embedder)
    monkeypatch.setattr(store_module, "ensure_tool_deps", lambda *_args: None)
    monkeypatch.setattr(MindRoomGraphiti, "search_", search)
    store = runtime.bind_store(applied)
    try:
        await asyncio.to_thread(save_edited_config, request_for(app), edit)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "mind", "messages": [{"role": "user", "content": "What about Atlas?"}]},
            )
        assert response.status_code == 200, response.text
        assert sent == ([] if deny_embedding else ["new-embedder"])
        [request] = model.requests
        blocked = any("blocked by AI policy" in message.get_content_string() for message in request.messages)
        assert blocked is deny_embedding
        assert not applied.knowledge_graph_agents()
        # No request context: a scoped store operation uses the applied config, not the API snapshot.
        await store.search_facts(graph_scope("mind", applied, paths, None), "Applied config probe", limit=1)
        assert sent[-1] == "old-embedder"
    finally:
        await runtime.stop()
