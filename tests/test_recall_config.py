"""The opt-in recall service inspects and pins one configured embedding destination."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from mindroom.ai_policy import AIPolicyError
from mindroom.config.main import Config
from mindroom.embeddings import factory
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths


def _config(**settings: object) -> Config:
    return Config.model_validate(
        {
            "recall": {"enabled": True},
            "memory": {
                "backend": "none",
                "embedder": {"tags": ["approved"], "config": {"model": "fixture-embedding", **settings}},
            },
        },
    )


def _signature(config: Config, paths: RuntimePaths) -> str:
    prepared = factory.prepare_recall_embedder(config, paths)
    assert prepared is not None
    return prepared.signature


def test_recall_is_strictly_opt_in() -> None:
    """Recall starts off and enabling it does not require storing agent memory."""
    assert Config().recall.enabled is False
    assert _config().recall.enabled is True
    assert _config().memory.backend == "none"
    for value in ({"enabled": "yes"}, {"endpoint": "https://unrelated.example"}):
        with pytest.raises(ValidationError):
            Config.model_validate({"recall": value})


def test_signature_pins_identity_but_not_the_credential(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Inspecting settings is inert, including when the effective endpoint comes from runtime resolution."""
    paths = test_runtime_paths(tmp_path)
    monkeypatch.setattr(factory, "get_secret_from_env", lambda *_args, **_kwargs: "https://a.example/v1")
    signature = _signature(_config(), paths)
    assert _signature(_config(api_key="rotated"), paths) == signature
    assert _signature(_config(host="https://a.example/v1/"), paths) == signature
    for variant in (
        {"host": "https://b.example/v1"},
        {"host": "https://a.example/other"},
        {"model": "another-model"},
        {"dimensions": 42},
        {"query_prefix": "query: "},
        {"document_prefix": "document: "},
    ):
        assert _signature(_config(**variant), paths) != signature
    assert _signature(_config(query_prefix="q:"), paths) != _signature(_config(query_prefix="q: "), paths)
    assert _signature(_config(document_prefix="d:"), paths) != _signature(_config(document_prefix="d: "), paths)
    retagged = _config()
    retagged.memory.embedder.tags.append("additional")
    assert _signature(retagged, paths) != signature
    monkeypatch.setattr(factory, "get_secret_from_env", lambda *_args, **_kwargs: "https://b.example/v1")
    assert _signature(_config(), paths) != signature


def test_embedding_policy_precedes_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Changing live policy changes the signature or blocks the destination before even resolving it."""
    paths = test_runtime_paths(tmp_path)
    raw = _config(host="http://embedder.example/v1").model_dump()
    unrestricted = _signature(Config.model_validate(raw), paths)
    raw["ai_policy"] = {"default": "any", "purposes": {"embedding": ["approved"]}}
    assert _signature(Config.model_validate(raw), paths) != unrestricted
    raw["ai_policy"] = {"default": "any", "purposes": {"embedding": []}}

    def unexpected_resolution(*_args: object) -> None:
        pytest.fail("Resolved a denied destination")

    monkeypatch.setattr(factory, "resolve_embedder_settings", unexpected_resolution)
    with pytest.raises(AIPolicyError):
        factory.prepare_recall_embedder(Config.model_validate(raw), paths)


@pytest.mark.parametrize("host", [None, "https://user@host.example/v1", "file:///private", "https://host/v1?token=x"])
def test_recall_does_not_guess_a_destination(tmp_path: Path, host: str | None) -> None:
    """Missing or ambiguous destinations cannot fall back to a different endpoint."""
    assert factory.prepare_recall_embedder(_config(host=host), test_runtime_paths(tmp_path)) is None


def test_recall_requires_explicit_model_and_refuses_missing_named_key(tmp_path: Path) -> None:
    """Defaults remain available to memory, but never select a recall model or substitute another provider's key."""
    paths = test_runtime_paths(tmp_path)
    unset_model = Config.model_validate({"memory": {"embedder": {"config": {"host": "https://embed.example/v1"}}}})
    assert factory.prepare_recall_embedder(unset_model, paths) is None
    paths = replace(paths, process_env={**paths.process_env, "OPENAI_API_KEY": "synthetic-shared"})
    missing_key = _config(host="https://embed.example/v1", credentials_service="embedder")
    assert factory.prepare_recall_embedder(missing_key, paths) is None
