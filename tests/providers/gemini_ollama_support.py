"""Replay the provider goldens of the Gemini and Ollama routes through the owned adapters.

The harness builds the owned adapter from the golden's model config, answers its single HTTP request with
the golden's canned reply through an httpx mock transport, and hands the request to the shared golden harness
in ``golden_support``, which runs it through the production pipeline stages.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx
from google.oauth2.credentials import Credentials

from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import resolve_runtime_paths
from mindroom.providers.gemini.adapter import build_provider as build_gemini_provider
from mindroom.providers.ollama.adapter import build_provider as build_ollama_provider
from tests.providers.golden_support import (
    FIXTURE_ROOT,
    Replay,
    encoded_response,
    ndjson_response,
    normalized_request,
    pipeline_provider,
    replay_through_pipeline,
    sse_response,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider, ModelRequest, StreamEvent

FAMILIES = ("gemini", "gemini_vertexai", "ollama")


@dataclass(frozen=True)
class Golden:
    """One provider golden."""

    family: str
    scenario: str
    data: dict[str, Any]

    @property
    def id(self) -> str:
        """The pytest id."""
        return f"{self.family}/{self.scenario}"

    @property
    def path(self) -> Path:
        """The golden's file."""
        return FIXTURE_ROOT / self.family / f"{self.scenario}.json"


def goldens() -> list[Golden]:
    """Return every golden of the Gemini, Gemini on Vertex AI, and Ollama routes."""
    return [
        Golden(family=family, scenario=path.stem, data=json.loads(path.read_text(encoding="utf-8")))
        for family in FAMILIES
        for path in sorted((FIXTURE_ROOT / family).glob("*.json"))
    ]


def runtime_paths_for(root: Path) -> RuntimePaths:
    """Return an isolated runtime with an empty process environment under ``root``."""
    config_path = root / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    return resolve_runtime_paths(config_path=config_path, storage_path=root / "data", process_env={})


def build_adapter(
    model_config: dict[str, Any],
    root: Path,
    handler: Callable[[httpx.Request], httpx.Response],
) -> ModelProvider:
    """Build the owned adapter for a golden model config with its HTTP traffic sent to ``handler``."""
    config = copy.deepcopy(model_config)
    extra_kwargs = config.setdefault("extra_kwargs", {})
    transport = httpx.MockTransport(handler)
    if config["provider"] == "ollama":
        extra_kwargs["client_params"] = {"transport": transport}
        return build_ollama_provider(ModelConfig(**config), runtime_paths_for(root))
    extra_kwargs["client_params"] = {
        **extra_kwargs.get("client_params", {}),
        "http_options": {"httpx_async_client": httpx.AsyncClient(transport=transport)},
    }
    if extra_kwargs.get("vertexai"):
        extra_kwargs["client_params"]["credentials"] = Credentials(token="parity-google-token")  # noqa: S106
    return build_gemini_provider(ModelConfig(**config), runtime_paths_for(root))


async def replay(golden: Golden, root: Path) -> Replay:
    """Send one golden's request through the pipeline around the owned adapter and return what it produced."""
    recorded: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        recorded.append(request)
        return encoded_response(golden.data["response_raw"])

    adapter = build_adapter(golden.data["input"]["model_config"], root, respond)
    return await replay_through_pipeline(adapter, golden.data["input"], recorded)


def gemini_sse(*chunks: dict[str, Any], status: int = 200) -> httpx.Response:
    """Return a streamed Gemini reply made of ``chunks``."""
    return sse_response(chunks, status=status)


def priced_gemini_model() -> ModelConfig:
    """Return fresh settings for the provisional-usage fixture's $1/M input model."""
    return ModelConfig(provider="gemini", id="gemini-test", api_key="test-key", pricing=ModelPricing(input=1, output=2))


def gemini_without_final_usage(model: ModelConfig, root: Path, *, with_tool: bool) -> ModelProvider:
    """Stream a provisional $0.02 reply, optionally after a tool call with $0.10 final usage at $1/M input."""
    root.mkdir()
    sends = 0

    def respond(_request: httpx.Request) -> httpx.Response:
        nonlocal sends
        sends += 1
        if with_tool and sends == 1:
            call = {"id": "echo-id", "name": "echo", "args": {"text": "example"}}
            candidate = {
                "index": 0,
                "finishReason": "STOP",
                "content": {"role": "model", "parts": [{"functionCall": call}]},
            }
            return gemini_sse({"candidates": [candidate], "usageMetadata": {"promptTokenCount": 100_000}})
        return gemini_sse(
            {
                "candidates": [{"index": 0, "content": {"role": "model", "parts": [{"text": "Done."}]}}],
                "usageMetadata": {"promptTokenCount": 20_000},
            },
            {"candidates": [{"index": 0, "finishReason": "STOP"}]},
        )

    return pipeline_provider(build_adapter(model.model_dump(exclude_none=True), root, respond))


def ollama_ndjson(*chunks: dict[str, Any], status: int = 200) -> httpx.Response:
    """Return a streamed Ollama reply made of ``chunks``."""
    return ndjson_response(chunks, status=status)


async def run_adapter(
    model_config: dict[str, Any],
    request: ModelRequest,
    root: Path,
    response: httpx.Response | Exception,
) -> tuple[dict[str, Any], list[StreamEvent]]:
    """Send ``request`` through the bare adapter for ``model_config`` and return its HTTP request and events."""
    recorded: list[httpx.Request] = []

    def respond(http_request: httpx.Request) -> httpx.Response:
        recorded.append(http_request)
        if isinstance(response, Exception):
            raise response
        return response

    adapter = build_adapter(model_config, root, respond)
    events = [event async for event in adapter.stream(request)]
    return normalized_request(recorded[0]), events
