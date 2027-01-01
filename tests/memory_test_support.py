"""Shared helpers for memory tests."""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import patch

from mindroom.memory import vector_store
from mindroom.memory._policy import caller_memory_backend
from mindroom.memory.contracts import MemoryCallContext
from mindroom.providers import registry as provider_registry
from mindroom.providers.openai import build as openai_build
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.runtime_fixture_helpers import runtime_paths_for

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from threading import Event

    import pytest

    from mindroom.config.main import Config
    from mindroom.embeddings.base import EmbeddingPurpose
    from mindroom.llm.provider import ModelProvider, ModelRequest, StreamEvent
    from mindroom.memory.contracts import MemoryOperation
    from tests.providers.golden_support import Wire


def memory_context(
    config: Config,
    caller: str | tuple[str, ...],
    operation: MemoryOperation,
    session_id: str | None = None,
) -> MemoryCallContext:
    """Construct a direct adapter call, independent of the facade's context builder."""
    return MemoryCallContext(
        backend=caller_memory_backend(config, caller),
        caller=caller,
        config=config,
        runtime_paths=runtime_paths_for(config),
        session_id=session_id,
        identity=None,
        operation=operation,
        requester_id=None,
        room_state_events_querier=None,
        scope=None,
    )


class MockTeamConfig:
    """Mock team configuration for tests."""

    def __init__(self, agents: list[str]) -> None:
        self.agents = agents


class TestMemoryEmbedder:
    """Deterministic unit vectors for test words; independent of the store and its scope logic."""

    __test__ = False
    sends_batches = True

    def __init__(self) -> None:
        self.words: dict[str, int] = {}
        self.calls: list[tuple[EmbeddingPurpose, list[str]]] = []

    async def aembed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
        """Orthogonal for unrelated texts, with real squared L2 ranking for term overlap."""
        self.calls.append((purpose, list(texts)))
        output = []
        for text in texts:
            words = set(re.findall(r"\w+", text.lower())) or {""}
            vector = [0.0] * 512
            for word in sorted(words):
                vector[self.words.setdefault(word, len(self.words))] = len(words) ** -0.5
            output.append(vector)
        return output


class EchoExtraction(ScriptedModel):
    """Return the final new message as one fact, after the real facade's redaction and handoff."""

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Read the structured prompt and report one valid model reply."""
        evidence = extraction_new_messages(request.messages[-1].get_content_string())
        fact = ("\n" + evidence).rsplit("\nuser: ", maxsplit=1)[1].removesuffix("\n")
        fact = re.sub(r"^@\S+?: ", "", fact, count=1)
        self.turns.append(answer(json.dumps({"memory": [{"text": fact}]})))
        async for event in super().stream(request):
            yield event


def extraction_new_messages(prompt: str) -> str:
    """Read the new evidence section of a captured vector extraction request."""
    return prompt.split("\n\n## New Messages\n", 1)[1].rsplit("\n\n## Observation Date\n", 1)[0]


@asynccontextmanager
async def offline_vector_memory(
    model: ModelProvider | None = None,
    *,
    embedder: TestMemoryEmbedder | None = None,
) -> AsyncIterator[ModelProvider]:
    """Replace only AI destinations; run the facade, helper and native SQLite store unchanged."""
    model = model or EchoExtraction([])

    @asynccontextmanager
    async def extraction(*_args: object) -> AsyncIterator[ModelProvider]:
        yield model

    with (
        patch("mindroom.providers.registry.open_extraction_provider", extraction),
        patch("mindroom.memory.config.create_configured_embedder", return_value=embedder or TestMemoryEmbedder()),
    ):
        yield model


def wire_openai_extraction(monkeypatch: pytest.MonkeyPatch, wire: Wire) -> None:
    """Use the real extraction adapter without making a network request."""
    build = openai_build.build_provider
    monkeypatch.setattr(
        provider_registry,
        "build_openai_provider",
        lambda cfg, runtime: build(cfg, replace(runtime, http_client=wire.client)),
    )


def pause_insert_facts(monkeypatch: pytest.MonkeyPatch, entered: Event, release: Event) -> None:
    """Pause after inserting facts within the caller's open transaction."""
    original = vector_store.insert_facts

    def paused(*args: object) -> None:
        original(*args)
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(vector_store, "insert_facts", paused)
