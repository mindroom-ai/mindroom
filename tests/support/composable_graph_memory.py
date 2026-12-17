"""Config shared by graph-memory composition tests."""

from __future__ import annotations

from mindroom.config.main import Config

COMPOSED_TEST_MODELS = {"default": {"provider": "openai", "id": "test-model"}}


def composed_graph_config(selector: object, *, private: bool = False, **extra: object) -> Config:
    """Give an agent a graph and select its memory backend."""
    agent = {"display_name": "Mind", "knowledge_graph": True, "tools": ["memory"]}
    if private:
        agent["private"] = {"per": "user"}
    return Config.model_validate(
        {
            "models": COMPOSED_TEST_MODELS,
            "defaults": {"tools": []},
            "agents": {"mind": agent},
            "knowledge_graph": {"model": "default"},
            "memory": {"backend": selector},
            **extra,
        },
    )
