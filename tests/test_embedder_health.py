"""Tests for embedder health classification, state, and probes."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, AuthenticationError, PermissionDeniedError
from openai.resources.embeddings import Embeddings
from openai.types import CreateEmbeddingResponse, Embedding

import mindroom.knowledge.refresh_runner as refresh_runner_module
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.config.models import RouterConfig
from mindroom.constants import resolve_primary_runtime_paths
from mindroom.embeddings import embedder_health, factory, health_state
from mindroom.embeddings import errors as embedding_errors
from mindroom.embeddings.embedder_health import (
    check_embedder_health,
    handle_embedder_config_reload,
    probe_embedder,
)
from mindroom.embeddings.errors import (
    describe_embedder_error,
    is_embedder_auth_failure_detail,
)
from mindroom.embeddings.factory import create_configured_embedder
from mindroom.embeddings.health_state import (
    EmbedderHealthRecorder,
    capture_embedder_health_recorder,
    embedder_in_use,
    get_embedder_failure,
    reset_embedder_health_generation,
)
from mindroom.embeddings.openai_embedder import OpenAIEmbedder
from mindroom.knowledge import registry
from tests.knowledge_test_support import run_refresh_child_in_process
from tests.support.common import SETTLE_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

SECRET = "sk-super-secret-embedder-key"  # noqa: S105
EMBEDDER_AUTH_FAILED_DETAIL = "embedder authentication failed (HTTP 401)"
EMBEDDER_PERMISSION_DENIED_DETAIL = "embedder permission denied (HTTP 403)"


def _status_error(status_code: int, message: str = "boom") -> APIStatusError:
    request = httpx.Request("POST", "http://embeddings.local/v1/embeddings")
    response = httpx.Response(
        status_code,
        request=request,
        json={"error": {"message": f"{message} key={SECRET}"}},
    )
    if status_code == 401:
        return AuthenticationError(message, response=response, body=None)
    if status_code == 403:
        return PermissionDeniedError(message, response=response, body=None)
    return APIStatusError(message, response=response, body=None)


def _runtime_paths(tmp_path: Path) -> RuntimePaths:
    return resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")


def _config(
    memory: dict | str | None = None,
    knowledge_bases: dict | None = None,
    agents: dict | None = None,
) -> Config:
    return Config(
        memory=memory or {},
        knowledge_bases=knowledge_bases or {},
        agents=agents or {},
        router=RouterConfig(model="default"),
    )


class _HealthyEmbedder:
    def embed(self, _texts: list[str], *, purpose: str) -> list[list[float]]:
        assert purpose == "query"
        return [[0.1, 0.2]]


class _AuthFailingEmbedder:
    def embed(self, _texts: list[str], *, purpose: str) -> list[list[float]]:
        del purpose
        raise embedding_errors.openai_embedder_error(_status_error(401))


class _EmptyVectorEmbedder:
    def embed(self, _texts: list[str], *, purpose: str) -> list[list[float]]:
        del purpose
        return [[]]


def test_authentication_error_maps_to_fixed_401_detail() -> None:
    """401 maps to the fixed auth-failed detail."""
    exc = _status_error(401)
    assert is_embedder_auth_failure_detail(describe_embedder_error(embedding_errors.openai_embedder_error(exc)))
    assert describe_embedder_error(embedding_errors.openai_embedder_error(exc)) == EMBEDDER_AUTH_FAILED_DETAIL
    assert (
        describe_embedder_error(embedding_errors.openai_embedder_error(exc))
        == "embedder authentication failed (HTTP 401)"
    )


def test_a_key_rejected_with_another_client_status_reads_as_a_credential_rejection() -> None:
    """Some OpenAI-compatible endpoints reject a key with HTTP 400, which still needs credential advice, not a retry."""
    error = embedding_errors.openai_embedder_error(
        _status_error(400, message="API key not valid. Please pass a valid API key."),
    )

    assert (str(error), error.retryable) == ("embedder authentication failed (HTTP 400)", False)
    assert is_embedder_auth_failure_detail(str(error))
    assert embedding_errors.extract_classified_embedder_detail(f"Last error: {error}") == str(error)
    assert SECRET not in str(error)


def test_permission_denied_maps_to_distinct_403_detail() -> None:
    """403 stays distinct from 401 so operators repair the right thing."""
    exc = _status_error(403)
    assert is_embedder_auth_failure_detail(describe_embedder_error(embedding_errors.openai_embedder_error(exc)))
    assert describe_embedder_error(embedding_errors.openai_embedder_error(exc)) == EMBEDDER_PERMISSION_DENIED_DETAIL
    assert describe_embedder_error(embedding_errors.openai_embedder_error(exc)) != EMBEDDER_AUTH_FAILED_DETAIL


def test_other_http_status_uses_fixed_message_without_body() -> None:
    """Non-auth HTTP failures use a fixed message without the response body."""
    exc = _status_error(500, message=f"internal error at http://user:{SECRET}@embeddings.local/v1")
    assert not is_embedder_auth_failure_detail(describe_embedder_error(embedding_errors.openai_embedder_error(exc)))
    detail = describe_embedder_error(embedding_errors.openai_embedder_error(exc))
    assert detail == "embedder request failed (HTTP 500)"
    assert SECRET not in detail


def test_transport_error_uses_fixed_message_without_host() -> None:
    """Transport failures never leak the configured host."""
    request = httpx.Request("POST", "http://embeddings.internal.example/v1/embeddings")
    exc = APIConnectionError(request=request)
    # The SDK raises its connection error from the transport failure.
    exc.__cause__ = httpx.ConnectError("connection refused", request=request)
    detail = describe_embedder_error(embedding_errors.openai_embedder_error(exc))
    assert detail == "embedder endpoint unreachable"
    assert "embeddings.internal.example" not in detail


def test_generic_exception_maps_to_type_only_detail() -> None:
    """Unknown exception text never passes through, only the type name does."""
    exc = RuntimeError(f"provider rejected api_key={SECRET}")
    detail = describe_embedder_error(exc)
    assert detail == "embedder request failed (RuntimeError)"
    assert SECRET not in detail


def test_embedder_request_error_detail_passes_through() -> None:
    """Already-classified errors keep their exact detail."""
    exc = embedding_errors.EmbedderRequestError("embedder authentication failed (HTTP 401)", kind="credentials")
    assert describe_embedder_error(exc) == "embedder authentication failed (HTTP 401)"


def test_extract_classified_detail_from_refresh_summary() -> None:
    """The classified cause is extracted from an indexing summary."""
    summary = "Indexed 0 of 3 managed knowledge files (first error: embedder authentication failed (HTTP 401))"
    detail = embedding_errors.extract_classified_embedder_detail(summary)
    assert detail == "embedder authentication failed (HTTP 401)"


def test_extract_classified_detail_exact_forms() -> None:
    """Exact classified strings extract unchanged; None stays None."""
    assert (
        embedding_errors.extract_classified_embedder_detail("embedder endpoint unreachable")
        == "embedder endpoint unreachable"
    )
    assert (
        embedding_errors.extract_classified_embedder_detail("embedder request failed (HTTP 503)")
        == "embedder request failed (HTTP 503)"
    )
    assert embedding_errors.extract_classified_embedder_detail(None) is None


def test_extract_classified_detail_rejects_free_text() -> None:
    """Operator free text — including embedder-prefixed hostile text — never extracts."""
    assert embedding_errors.extract_classified_embedder_detail("git sync failed: fatal: repo unreachable") is None
    # The type-name fallback form is deliberately not extractable: an
    # identifier-shaped token inside persisted free text could be a secret.
    assert embedding_errors.extract_classified_embedder_detail(f"embedder request failed ({SECRET})") is None
    assert embedding_errors.extract_classified_embedder_detail("embedder exploded near api_key=sk-secret") is None


def test_auth_failure_detail_membership() -> None:
    """Only the two fixed auth details classify as credential rejections."""
    assert is_embedder_auth_failure_detail(EMBEDDER_AUTH_FAILED_DETAIL)
    assert is_embedder_auth_failure_detail(EMBEDDER_PERMISSION_DENIED_DETAIL)
    assert not is_embedder_auth_failure_detail(None)
    assert not is_embedder_auth_failure_detail("embedder request failed (HTTP 500)")


def test_record_and_get_round_trip() -> None:
    """Recording a failure and clearing it round-trips."""
    assert get_embedder_failure() is None
    capture_embedder_health_recorder().record(EMBEDDER_AUTH_FAILED_DETAIL)
    assert get_embedder_failure() == EMBEDDER_AUTH_FAILED_DETAIL
    capture_embedder_health_recorder().record(None)
    assert get_embedder_failure() is None


def test_non_openai_provider_is_never_in_use() -> None:
    """Keyless providers never count as keyed embedder use."""
    config = _config(memory={"backend": "mem0", "embedder": {"provider": "ollama"}})
    assert not embedder_in_use(config)


def test_vector_backend_uses_embedder() -> None:
    """The vector backend always embeds."""
    assert embedder_in_use(_config(memory={"backend": "vector"}))


def test_plugin_backend_only_embeds_for_independent_consumers(tmp_path: Path) -> None:
    """File search preferences do not turn a plugin into a core embedder consumer."""
    memory = {"backend": "plugin:notes", "search": {"mode": "semantic"}}
    assert not embedder_in_use(_config(memory=memory))
    assert embedder_in_use(
        _config(memory=memory, knowledge_bases={"docs": {"mode": "semantic", "path": str(tmp_path)}}),
    )


def test_file_backend_keyword_mode_does_not_use_embedder() -> None:
    """Keyword-only file memory never embeds."""
    assert not embedder_in_use(_config(memory={"backend": "file"}))


def test_file_backend_semantic_mode_uses_embedder() -> None:
    """Semantic file memory embeds."""
    assert embedder_in_use(_config(memory={"backend": "file", "search": {"mode": "semantic"}}))


def test_knowledge_graph_uses_embedder_with_keyword_file_memory() -> None:
    """A graph-only deployment needs the embedder probe even without semantic search or knowledge bases."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test"}},
            "memory": {"embedder": {"provider": "openai"}},
            "agents": {
                "helper": {
                    "display_name": "Helper",
                    "memory_backend": "file",
                    "memory_search": {"mode": "keyword"},
                    "knowledge_graph": True,
                },
            },
            "knowledge_graph": {"model": "default"},
        },
    )

    assert embedder_in_use(config)
    config.agents["helper"].knowledge_graph = False
    assert not embedder_in_use(config)


def test_semantic_knowledge_base_uses_embedder(tmp_path: Path) -> None:
    """Any semantic knowledge base embeds."""
    config = _config(
        memory="none",
        knowledge_bases={"docs": {"mode": "semantic", "path": str(tmp_path)}},
    )
    assert embedder_in_use(config)


def test_files_mode_knowledge_base_does_not_use_embedder(tmp_path: Path) -> None:
    """Files-mode knowledge bases skip embeddings."""
    config = _config(
        memory="none",
        knowledge_bases={"docs": {"mode": "files", "path": str(tmp_path)}},
    )
    assert not embedder_in_use(config)


def test_per_agent_file_semantic_override_uses_embedder() -> None:
    """A per-agent semantic override counts even when defaults do not embed."""
    config = _config(
        memory="none",
        agents={
            "helper": {
                "display_name": "Helper",
                "role": "test",
                "memory_backend": "file",
                "memory_search": {"mode": "semantic"},
            },
        },
    )
    assert embedder_in_use(config)


def test_probe_returns_none_on_non_empty_vector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A successful embedding round-trip reports healthy."""
    monkeypatch.setattr(
        "mindroom.embeddings.factory.create_configured_embedder",
        lambda *_args, **_kwargs: _HealthyEmbedder(),
    )
    assert probe_embedder(_config(), _runtime_paths(tmp_path)) is None


def test_probe_reports_auth_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A 401 during the probe surfaces the canonical auth detail."""
    monkeypatch.setattr(
        "mindroom.embeddings.factory.create_configured_embedder",
        lambda *_args, **_kwargs: _AuthFailingEmbedder(),
    )
    assert probe_embedder(_config(), _runtime_paths(tmp_path)) == EMBEDDER_AUTH_FAILED_DETAIL


def test_probe_rejects_empty_vector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty vector is a failure, never a silent success."""
    monkeypatch.setattr(
        "mindroom.embeddings.factory.create_configured_embedder",
        lambda *_args, **_kwargs: _EmptyVectorEmbedder(),
    )
    assert probe_embedder(_config(), _runtime_paths(tmp_path)) == "embedder returned an empty vector"


def test_probe_builds_its_embedder_with_the_callers_health_recorder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A probe builds its embedder with the health recorder its caller passes, and with none when it passes none."""
    recorders: list[EmbedderHealthRecorder | None] = []

    def create(*_args: object, health_recorder: EmbedderHealthRecorder | None) -> _HealthyEmbedder:
        recorders.append(health_recorder)
        return _HealthyEmbedder()

    monkeypatch.setattr("mindroom.embeddings.factory.create_configured_embedder", create)
    retired = EmbedderHealthRecorder(generation=-1)

    assert probe_embedder(_config(), _runtime_paths(tmp_path), retired) is None
    assert probe_embedder(_config(), _runtime_paths(tmp_path)) is None
    assert recorders == [retired, None]


def test_factory_gives_the_openai_embedder_its_health_recorder(tmp_path: Path) -> None:
    """The recorder a caller passes reaches the embedder, and none passed means the current generation's."""
    config = _config(
        memory={"embedder": {"provider": "openai", "config": {"model": "text-embedding-3-small", "api_key": SECRET}}},
    )
    runtime_paths = _runtime_paths(tmp_path)
    retired = EmbedderHealthRecorder(generation=-1)

    passed = create_configured_embedder(config, runtime_paths, health_recorder=retired)
    default = create_configured_embedder(config, runtime_paths)

    assert isinstance(passed, OpenAIEmbedder)
    assert isinstance(default, OpenAIEmbedder)
    assert passed.health_recorder is retired
    assert default.health_recorder == capture_embedder_health_recorder()


def test_probe_bounds_openai_client_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Probes cap the SDK client so a stalled endpoint fails in seconds, not minutes."""
    client = MagicMock()
    client.embeddings.create.return_value = SimpleNamespace(
        data=[Embedding(index=0, embedding=[0.1, 0.2], object="embedding")],
        usage=None,
    )
    embedder = OpenAIEmbedder(
        model="text-embedding-3-small",
        api_key="sk-x",
        client=client,
        health_recorder=capture_embedder_health_recorder(),
    )
    monkeypatch.setattr(
        "mindroom.embeddings.factory.create_configured_embedder",
        lambda *_args, **_kwargs: embedder,
    )

    assert probe_embedder(_config(), _runtime_paths(tmp_path)) is None
    assert (embedder.timeout, embedder.max_retries) == (10.0, 0)


@pytest.mark.asyncio
async def test_check_embedder_health_records_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failing probe records the failure detail."""
    monkeypatch.setattr(embedder_health, "probe_embedder", lambda *_args: EMBEDDER_AUTH_FAILED_DETAIL)
    config = _config(memory={"backend": "mem0"})

    await check_embedder_health(config, _runtime_paths(tmp_path), reason="startup")

    assert get_embedder_failure() == EMBEDDER_AUTH_FAILED_DETAIL


@pytest.mark.asyncio
async def test_check_embedder_health_success_clears_previous_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A healthy probe clears an earlier recorded failure (degrade then recover)."""
    capture_embedder_health_recorder().record(EMBEDDER_AUTH_FAILED_DETAIL)
    monkeypatch.setattr(embedder_health, "probe_embedder", lambda *_args: None)

    await check_embedder_health(_config(memory={"backend": "mem0"}), _runtime_paths(tmp_path), reason="startup")

    assert get_embedder_failure() is None


@pytest.mark.asyncio
async def test_check_embedder_health_skips_probe_when_not_in_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No probe runs when the config cannot send keyed embedder requests."""

    def _fail(*_args: object) -> str:
        msg = "probe must not run"
        raise AssertionError(msg)

    monkeypatch.setattr(embedder_health, "probe_embedder", _fail)

    await check_embedder_health(_config(memory="none"), _runtime_paths(tmp_path), reason="startup")

    assert get_embedder_failure() is None


@pytest.mark.asyncio
async def test_files_refresh_does_not_probe_after_embedder_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Publishing a file listing doesn't exercise the embedder used by other features."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.md").write_text("A file to list", encoding="utf-8")
    config = _config(memory={"backend": "mem0"}, knowledge_bases={"docs": {"path": str(docs), "mode": "files"}})
    capture_embedder_health_recorder().record(EMBEDDER_AUTH_FAILED_DETAIL)
    probe = MagicMock(return_value=None)
    monkeypatch.setattr(embedder_health, "probe_embedder", probe)
    monkeypatch.setattr(refresh_runner_module, "_run_refresh_child", run_refresh_child_in_process)

    result = await refresh_runner_module.refresh_knowledge_binding_in_subprocess(
        "docs",
        config=config,
        runtime_paths=_runtime_paths(tmp_path),
    )

    assert result.index_published
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS)
    probe.assert_not_called()
    assert get_embedder_failure() == EMBEDDER_AUTH_FAILED_DETAIL


@pytest.mark.asyncio
async def test_reload_with_embedder_change_resets_health_and_reprobes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing memory.embedder on reload clears stale health and probes again."""
    capture_embedder_health_recorder().record(EMBEDDER_AUTH_FAILED_DETAIL)
    probes: list[str] = []

    async def fake_check(
        _config: Config,
        _runtime_paths: RuntimePaths,
        *,
        reason: str,
        health_recorder: EmbedderHealthRecorder,
    ) -> None:
        assert health_recorder.is_current()
        probes.append(reason)

    monkeypatch.setattr(embedder_health, "check_embedder_health", fake_check)
    current = _config(memory={"backend": "mem0"})
    new = _config(memory={"backend": "mem0", "embedder": {"config": {"model": "other-model"}}})

    handle_embedder_config_reload(current, new, _runtime_paths(tmp_path))
    await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS)

    assert get_embedder_failure() is None
    assert probes == ["config_reload"]


@pytest.mark.asyncio
async def test_reload_without_embedder_change_keeps_recorded_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unrelated reload never clears a recorded embedder failure."""
    capture_embedder_health_recorder().record(EMBEDDER_AUTH_FAILED_DETAIL)

    async def fake_check(
        _config: Config,
        _runtime_paths: RuntimePaths,
        *,
        reason: str,
        health_recorder: EmbedderHealthRecorder,
    ) -> None:
        msg = f"no probe expected: {reason} (generation {health_recorder.generation})"
        raise AssertionError(msg)

    monkeypatch.setattr(embedder_health, "check_embedder_health", fake_check)

    handle_embedder_config_reload(
        _config(memory={"backend": "mem0"}),
        _config(memory={"backend": "mem0"}),
        _runtime_paths(tmp_path),
    )

    assert get_embedder_failure() == EMBEDDER_AUTH_FAILED_DETAIL


@pytest.mark.parametrize("change", ["consumer", "policy"])
@pytest.mark.asyncio
async def test_reload_reprobes_when_use_or_policy_changes(
    change: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unchanged embedder block still re-probes when use or the embedding allowlist changes."""
    probes: list[str] = []

    async def fake_check(
        _config: Config,
        _runtime_paths: RuntimePaths,
        *,
        reason: str,
        health_recorder: EmbedderHealthRecorder,
    ) -> None:
        assert health_recorder.is_current()
        probes.append(reason)

    monkeypatch.setattr(embedder_health, "check_embedder_health", fake_check)

    new = _config(memory={"backend": "mem0"})
    if change == "consumer":
        current = _config(memory="none")
    else:
        current = new.model_copy(deep=True)
        new.ai_policy = AIPolicyConfig(default="any", purposes={"embedding": []})
    handle_embedder_config_reload(current, new, _runtime_paths(tmp_path))
    await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS)

    assert probes == ["config_reload"]


@pytest.mark.parametrize("provider", ["openai", "ollama"])
@pytest.mark.asyncio
async def test_reload_disabling_embedder_use_clears_health_without_probe(
    provider: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabling the last semantic consumer clears stale health instead of pinning it forever."""
    capture_embedder_health_recorder().record(EMBEDDER_AUTH_FAILED_DETAIL)

    async def fake_check(
        _config: Config,
        _runtime_paths: RuntimePaths,
        *,
        reason: str,
        health_recorder: EmbedderHealthRecorder,
    ) -> None:
        msg = f"no probe expected: {reason} (generation {health_recorder.generation})"
        raise AssertionError(msg)

    monkeypatch.setattr(embedder_health, "check_embedder_health", fake_check)

    old = _config(memory={"backend": "mem0", "embedder": {"provider": provider}})
    disabled = _config(memory={"backend": "none", "embedder": {"provider": provider}})
    handle_embedder_config_reload(old, disabled, _runtime_paths(tmp_path))

    assert not capture_embedder_health_recorder(old).record(EMBEDDER_AUTH_FAILED_DETAIL)
    assert get_embedder_failure() is None


@pytest.mark.asyncio
async def test_stale_probe_result_is_discarded_after_generation_bump(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A probe finishing after a reload bump cannot overwrite the newer health state."""

    def slow_probe(
        _config: Config,
        _runtime_paths: RuntimePaths,
        _recorder: health_state.EmbedderHealthRecorder,
    ) -> str:
        # A reload lands while this probe is still in flight.
        reset_embedder_health_generation()
        return EMBEDDER_AUTH_FAILED_DETAIL

    monkeypatch.setattr(embedder_health, "probe_embedder", slow_probe)

    await check_embedder_health(_config(memory={"backend": "mem0"}), _runtime_paths(tmp_path), reason="startup")

    assert get_embedder_failure() is None


def test_stale_embedder_failure_cannot_replace_new_generation_health() -> None:
    """An old embedder cannot report failure after credentials reload."""
    recorder = capture_embedder_health_recorder()
    reset_embedder_health_generation()
    capture_embedder_health_recorder().record(None)

    assert not recorder.record(EMBEDDER_AUTH_FAILED_DETAIL)
    assert get_embedder_failure() is None


def test_stale_embedder_success_cannot_clear_new_generation_failure() -> None:
    """An old embedder cannot clear a failure from replacement credentials."""
    recorder = capture_embedder_health_recorder()
    reset_embedder_health_generation()
    capture_embedder_health_recorder().record(EMBEDDER_AUTH_FAILED_DETAIL)

    assert not recorder.record(None)
    assert get_embedder_failure() == EMBEDDER_AUTH_FAILED_DETAIL


@pytest.mark.asyncio
async def test_probe_captures_health_generation_before_thread_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reload between scheduling and worker execution invalidates all probe writes."""
    captured_recorders: list[health_state.EmbedderHealthRecorder] = []

    def fake_probe(
        _config: Config,
        _runtime_paths: RuntimePaths,
        recorder: health_state.EmbedderHealthRecorder,
    ) -> str:
        captured_recorders.append(recorder)
        recorder.record(EMBEDDER_AUTH_FAILED_DETAIL)
        return EMBEDDER_AUTH_FAILED_DETAIL

    async def fake_to_thread(function: object, *args: object) -> object:
        reset_embedder_health_generation()
        return function(*args)  # type: ignore[operator]

    monkeypatch.setattr(embedder_health, "probe_embedder", fake_probe)
    monkeypatch.setattr(asyncio, "to_thread", fake_to_thread)

    await check_embedder_health(_config(memory={"backend": "mem0"}), _runtime_paths(tmp_path), reason="reload")

    assert captured_recorders
    assert get_embedder_failure() is None


def test_current_generation_embedder_records_failure_and_recovery() -> None:
    """The active generation still records both degraded and healthy outcomes."""
    recorder = capture_embedder_health_recorder()

    assert recorder.record(EMBEDDER_AUTH_FAILED_DETAIL)
    assert get_embedder_failure() == EMBEDDER_AUTH_FAILED_DETAIL
    assert recorder.record(None)
    assert get_embedder_failure() is None


@pytest.mark.parametrize("old_fails", [True, False])
@pytest.mark.asyncio
async def test_late_factory_for_replaced_config_cannot_write_health(
    old_fails: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Work reaching the factory late still uses its own model without reporting into its replacement's health."""
    old = _config(memory={"backend": "mem0", "embedder": {"config": {"model": "old", "api_key": SECRET}}})
    new = _config(memory={"backend": "mem0", "embedder": {"config": {"model": "new", "api_key": SECRET}}})
    paths = _runtime_paths(tmp_path)
    failing_models = {"old" if old_fails else "new"}

    def response(_self: Embeddings, *, model: str, **_kwargs: object) -> CreateEmbeddingResponse:
        return _embedding_response(model, fails=model in failing_models)

    monkeypatch.setattr(Embeddings, "create", response)
    handle_embedder_config_reload(old, new, paths)
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS)
    expected = None if old_fails else "embedder returned 0 embeddings for 1 inputs"
    assert get_embedder_failure() == expected

    retained = create_configured_embedder(old, paths)
    if old_fails:
        with pytest.raises(embedding_errors.EmbedderRequestError, match="returned 0 embeddings"):
            retained.embed(["old request"], purpose="query")
    else:
        assert retained.embed(["old request"], purpose="query") == [[0.1]]
    assert get_embedder_failure() == expected

    failing_models.symmetric_difference_update({"new"})
    active = create_configured_embedder(new, paths)
    if old_fails:
        with pytest.raises(embedding_errors.EmbedderRequestError, match="returned 0 embeddings"):
            active.embed(["new request"], purpose="query")
        assert get_embedder_failure() == "embedder returned 0 embeddings for 1 inputs"
    else:
        assert active.embed(["new request"], purpose="query") == [[0.1]]
        assert get_embedder_failure() is None


def _embedding_response(model: str, *, fails: bool = False) -> CreateEmbeddingResponse:
    return CreateEmbeddingResponse(
        object="list",
        model=model,
        data=[] if fails else [{"index": 0, "object": "embedding", "embedding": [0.1]}],
        usage={"prompt_tokens": 1, "total_tokens": 1},
    )


def test_factory_binds_health_before_credential_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A client made with old credentials cannot clear a failure from their replacement."""
    config = _config(memory={"embedder": {"config": {"api_key": SECRET}}})
    resolve = factory.resolve_embedder_settings

    def resolve_then_rotate(
        config: Config,
        paths: RuntimePaths,
        *,
        vector_memory: bool,
    ) -> factory._ResolvedEmbedderSettings:
        settings = resolve(config, paths, vector_memory=vector_memory)
        reset_embedder_health_generation(config).record(EMBEDDER_AUTH_FAILED_DETAIL)
        return settings

    monkeypatch.setattr(factory, "resolve_embedder_settings", resolve_then_rotate)
    monkeypatch.setattr(Embeddings, "create", lambda *_args, **_kwargs: _embedding_response("test"))

    embedder = create_configured_embedder(config, _runtime_paths(tmp_path))

    assert embedder.embed(["query"], purpose="query") == [[0.1]]
    assert get_embedder_failure() == EMBEDDER_AUTH_FAILED_DETAIL


@pytest.mark.asyncio
async def test_cached_reader_can_report_after_a_round_trip_config_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An A→B→A reload with no reads on B cannot keep A's retired writer in the cache."""
    config = _config(
        memory={"embedder": {"config": {"model": "a", "api_key": SECRET}}},
        knowledge_bases={"docs": {"mode": "semantic", "path": str(tmp_path / "docs")}},
    )
    other = config.model_copy(deep=True)
    other.memory.embedder.config.model = "b"
    paths = _runtime_paths(tmp_path)
    key = registry.resolve_published_index_key("docs", config=config, runtime_paths=paths)
    monkeypatch.setattr(registry, "_published_indexes", {})
    # This test exercises reader reuse and its real embedder, not vector search.
    monkeypatch.setattr(registry, "ensure_optional_deps", lambda *_args: None)
    monkeypatch.setattr(Embeddings, "create", lambda *_args, **_kwargs: _embedding_response("a"))
    old = registry._cached_reader(key, config=config, runtime_paths=paths)

    handle_embedder_config_reload(config, other, paths)
    reloaded = config.model_copy(deep=True)
    handle_embedder_config_reload(other, reloaded, paths)
    assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS)
    capture_embedder_health_recorder(reloaded).record(EMBEDDER_AUTH_FAILED_DETAIL)

    assert old.embedder.embed(["old query"], purpose="query") == [[0.1]]
    assert get_embedder_failure() == EMBEDDER_AUTH_FAILED_DETAIL
    latest = registry._cached_reader(key, config=reloaded, runtime_paths=paths)
    assert latest.embedder.embed(["new query"], purpose="query") == [[0.1]]
    assert get_embedder_failure() is None
