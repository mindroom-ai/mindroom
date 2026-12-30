"""Replay the provider wire goldens through the owned OpenAI-family adapters.

The helpers here build the owned adapter from a golden's model config through ``build_provider``, answer its
HTTP request with the canned reply, and hand the request to the shared golden harness in ``golden_support``.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx2

from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.prompts import CODEX_DEFAULT_INSTRUCTIONS
from mindroom.providers.model_http_client import MODEL_HTTP_CLIENT
from mindroom.providers.openai.build import ProviderRuntime, build_provider
from mindroom.providers.openai.responses import ResponsesAdapter
from tests.providers.golden_support import (
    Replay,
    encoded_response,
    httpx2_transport,
    pipeline_provider,
    replay_through_pipeline,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import httpx

    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider
    from tests.providers.golden_support import SentRequest

OPENAI_FAMILIES = (
    "openai_chat",
    "openai_responses",
    "codex",
    "azure",
    "openrouter",
    "deepseek",
    "zai",
    "llama_cpp",
    "kimi",
    "groq",
    "cerebras",
)
_CODEX_HOME = "<codex_home>"
_KIMI_HOME = "<kimi_home>"
# Far-future expiry so borrowed OAuth tokens never refresh: 2100-01-01T00:00:00Z.
_TOKEN_EXPIRY = 4102444800


def provider_runtime(
    runtime_paths: RuntimePaths,
    *,
    http_client: httpx2.AsyncClient = MODEL_HTTP_CLIENT,
    codex_default_instructions: str = CODEX_DEFAULT_INSTRUCTIONS,
) -> ProviderRuntime:
    """Return the runtime a test builds a provider with: the production prompt and client unless given."""
    return ProviderRuntime(
        runtime_paths=runtime_paths,
        execution_identity=None,
        codex_default_instructions=codex_default_instructions,
        http_client=http_client,
    )


def unsigned_jwt(claims: dict[str, Any]) -> str:
    """Return an unsigned JWT carrying ``claims``, the shape the Codex CLI's access token has."""

    def encode(part: dict[str, Any]) -> str:
        return base64.urlsafe_b64encode(json.dumps(part).encode()).rstrip(b"=").decode()

    return f"{encode({'alg': 'none', 'typ': 'JWT'})}.{encode(claims)}.parity"


def write_cli_logins(root: Path) -> dict[str, str]:
    """Write the Codex and Kimi CLI credential files the golden placeholders stand for."""
    codex_home = root / "codex"
    codex_home.mkdir()
    (codex_home / "auth.json").write_text(
        json.dumps(
            {
                "auth_mode": "chatgpt",
                "tokens": {
                    "access_token": unsigned_jwt({"exp": _TOKEN_EXPIRY}),
                    "refresh_token": "parity-refresh-token",
                    "account_id": "parity-account",
                },
            },
        ),
        encoding="utf-8",
    )
    (codex_home / "installation_id").write_text("parity-installation\n", encoding="utf-8")
    kimi_home = root / "kimi"
    (kimi_home / "credentials").mkdir(parents=True)
    (kimi_home / "credentials" / "kimi-code.json").write_text(
        json.dumps(
            {"access_token": "parity-kimi-token", "refresh_token": "parity-refresh-token", "expires_at": _TOKEN_EXPIRY},
        ),
        encoding="utf-8",
    )
    return {_CODEX_HOME: str(codex_home), _KIMI_HOME: str(kimi_home)}


@dataclass(frozen=True, slots=True)
class GoldenProvider:
    """An owned provider built from a golden's config, answering HTTP with the golden's canned reply.

    ``provider`` is the adapter inside the request pipeline; ``adapter`` is the bare adapter.
    """

    provider: ModelProvider
    adapter: ModelProvider
    requests: list[SentRequest]


def openai_family_adapter(
    model_config: dict[str, Any],
    root: Path,
    respond: Callable[[SentRequest], httpx.Response],
) -> ModelProvider:
    """Build the owned adapter of a model config under ``root``, with its HTTP traffic answered by ``respond``.

    The CLI-login placeholders in ``extra_kwargs`` resolve to credential files written under ``root``.
    """
    placeholders = write_cli_logins(root)
    config = json.loads(json.dumps(model_config))
    for key, value in list((config.get("extra_kwargs") or {}).items()):
        if isinstance(value, str) and value in placeholders:
            config["extra_kwargs"][key] = placeholders[value]
    config_path = root / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    runtime = provider_runtime(
        resolve_runtime_paths(config_path=config_path, storage_path=root / "data", process_env={}),
        http_client=httpx2.AsyncClient(transport=httpx2_transport(respond)),
    )
    return build_provider(ModelConfig(**config), runtime)


def video_adapter(
    root: Path,
    respond: Callable[[SentRequest], httpx.Response],
    model_id: str,
    **extra_kwargs: Any,  # noqa: ANN401 - model config fields vary by test
) -> ResponsesAdapter:
    """Build the official Responses route with a canned transport for a native video test."""
    adapter = openai_family_adapter(
        {"provider": "openai", "id": model_id, "api": "responses", "api_key": "test-key", "extra_kwargs": extra_kwargs},
        root,
        respond,
    )
    assert isinstance(adapter, ResponsesAdapter)
    return adapter


def offered_video_ids(body: dict[str, Any]) -> list[str]:
    """Return the offered wire references in input order."""
    return [
        part["video_id"]
        for item in body["input"]
        if isinstance(item.get("content"), list)
        for part in item["content"]
        if isinstance(part, dict) and part.get("type") == "input_video_reference"
    ]


def video_metadata_call(ref: str, item_id: str, call_id: str) -> dict[str, Any]:
    """Build one genuine client metadata call for a canned response."""
    return {"type": "video_metadata_call", "execution": "client", "id": item_id, "call_id": call_id, "video_id": ref}


async def stub_video_metadata(*_args: object, **_kwargs: object) -> dict[str, float]:
    """Make the expected native result independent of decoder availability in a wire-only test."""
    return {"duration_seconds": 1.0}


def golden_provider(
    golden: dict[str, Any],
    root: Path,
    *,
    response_raw: dict[str, Any] | None = None,
    idle_timeout_seconds: float | None = None,
) -> GoldenProvider:
    """Build the owned adapter and pipeline for a golden's model config under ``root``."""
    reply = response_raw if response_raw is not None else golden["response_raw"]
    recorded: list[SentRequest] = []

    def respond(request: SentRequest) -> httpx.Response:
        recorded.append(request)
        return encoded_response(reply)

    adapter = openai_family_adapter(golden["input"]["model_config"], root, respond)
    return GoldenProvider(
        provider=pipeline_provider(adapter, idle_timeout_seconds=idle_timeout_seconds),
        adapter=adapter,
        requests=recorded,
    )


def responses_adapter(root: Path, model_id: str = "gpt-6-astra", **extra_kwargs: Any) -> ResponsesAdapter:  # noqa: ANN401
    """Build the bare Responses adapter of an ``openai`` model with ``api: responses``, without network access."""
    paths = resolve_runtime_paths(config_path=root / "config.yaml", storage_path=root / "data", process_env={})
    config = ModelConfig(
        provider="openai",
        id=model_id,
        api="responses",
        extra_kwargs={"api_key": "test-key", **extra_kwargs},
    )
    adapter = build_provider(config, provider_runtime(paths))
    assert isinstance(adapter, ResponsesAdapter)
    return adapter


async def replay_golden(golden: dict[str, Any], root: Path) -> Replay:
    """Send a golden's request through the owned provider pipeline and return what it sent and produced."""
    built = golden_provider(golden, root)
    return await replay_through_pipeline(built.adapter, golden["input"], built.requests)
