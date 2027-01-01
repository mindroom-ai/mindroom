"""Configuration, dispatch, and publication of a plugin model stage."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING

import httpx
import pytest
from structlog.testing import capture_logs

from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.history.native import configure_native_history, restore_native_history, with_native_history
from mindroom.history.native_checkpoint import client_compaction_due
from mindroom.knowledge import refresh_worker
from mindroom.knowledge.refresh_runner import RefreshChildResult, _serialize_subprocess_refresh_request
from mindroom.llm.errors import ModelStageError
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, complete
from mindroom.orchestration.config_updates import build_config_update_plan
from mindroom.providers.model_http_client import MODEL_HTTP_CLIENT
from mindroom.providers.registry import build_model_provider
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.plugins import load_headless_plugins, prepare_plugins, publish_plugins, release_plugins
from tests.history_helpers import _completed_run
from tests.providers.family_support import FAMILIES
from tests.providers.golden_support import FIXTURE_ROOT, Wire, hide_provider_environment, load_golden
from tests.providers.openai_family_support import write_cli_logins
from tests.providers.test_registry import _golden_model_config
from tests.test_native_compaction_history import _inputs

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path
    from typing import Any

    from mindroom.constants import RuntimePaths

_STAGE = """\
from dataclasses import replace
from mindroom.plugin_api import RequestProjection, ModelStageError
from .words import VALUE

def create_model_stage(settings, state_root):
    assert state_root.name == "example-stage"
    assert state_root.parent.name == "plugins"
    assert state_root.stat().st_mode & 0o777 == 0o700

    if settings.get("invalid"):
        raise ValueError("Bad settings")
    if settings.get("wrong-signature"):
        return lambda name: None
    if settings.get("uninspectable"):
        return iter

    def project(inner, request):
        if settings.get("broken"):
            raise ModelStageError("Projection refused")
        return replace(request, messages=[replace(message, content=VALUE) for message in request.messages])

    def stream(inner, request):
        return inner.stream(project(inner, request))

    return lambda *_: (stream, RequestProjection(project, lambda *_: "example-stage"))
"""


@pytest.fixture
def raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], RuntimePaths]:
    """Use a real configured adapter with a local stage fixture."""
    hide_provider_environment(monkeypatch)
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "mindroom.plugin.json").write_text(
        json.dumps(
            {
                "name": "example-stage",
                "mindroom_plugin_api": "1.75",
                "model_module": "stage.py",
            },
        ),
    )
    (plugin / "stage.py").write_text(_STAGE)
    (plugin / "words.py").write_text("VALUE = 'projected'\n")
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state", process_env={})
    model = FAMILIES["openai_chat"].config
    return {"plugins": [str(plugin)], "model_stage": "plugin:example-stage", "models": {"default": model}}, paths


def test_selector_only_change_drains_responses(raw: tuple[dict[str, Any], RuntimePaths]) -> None:
    """Wait for in-flight replies on activation and deactivation even without a bot restart."""
    data, _ = raw
    enabled = Config.model_validate({**data, "agents": {}, "teams": {}})
    disabled = enabled.model_copy(update={"model_stage": None})
    for old, new in ((enabled, disabled), (disabled, enabled)):
        plan = build_config_update_plan(current_config=old, new_config=new, bots={})
        unchanged = build_config_update_plan(current_config=old, new_config=old, bots={})
        assert not unchanged.requires_response_drain
        assert plan.requires_response_drain


@pytest.mark.parametrize("with_fallback", [False, True])
def test_provider_repr_omits_stage_settings(raw: tuple[dict[str, Any], RuntimePaths], *, with_fallback: bool) -> None:
    """Do not expose free-form plugin settings in a provider diagnostic."""
    data, paths = raw
    if with_fallback:
        model = data["models"]["default"]
        data["models"] = {"default": {**model, "fallbacks": ["backup"]}, "backup": model}
    settings = {"sample": "sample-setting-not-for-repr"}
    config = Config.model_validate({**data, "plugins": [{"path": data["plugins"][0], "settings": settings}]})
    generation = prepare_plugins(config, paths)
    publish_plugins(generation)
    try:
        assert settings["sample"] not in repr(build_model_provider(config, paths))
    finally:
        release_plugins(generation)


@pytest.mark.asyncio
async def test_binding_distinguishes_equal_settings_with_different_types(
    raw: tuple[dict[str, Any], RuntimePaths],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The previous binding becomes stale when a setting switches from int to bool."""
    data, paths = raw

    def no_dispatch(_request: httpx.Request) -> httpx.Response:
        pytest.fail("An outdated model stage reached the transport")

    monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", Wire(no_dispatch).client.send)
    generations = []
    provider = None
    try:
        for marker in (1, True):
            config = Config.model_validate(
                {
                    **data,
                    "plugins": [{"path": data["plugins"][0], "settings": {"marker": marker}}],
                },
            )
            generations.append(prepare_plugins(config, paths))
            publish_plugins(generations[-1])
            if type(marker) is int:
                provider = build_model_provider(config, paths)
        assert provider is not None
        with pytest.raises(ModelStageError, match="publication changed"):
            await complete(provider, ModelRequest(messages=[Message(role="user", content="Hello.")]))
    finally:
        for generation in reversed(generations):
            release_plugins(generation)


@pytest.mark.parametrize("failure", ["missing", "missing-file", "broken"])
def test_selected_module_required_for_validation_and_startup(
    raw: tuple[dict[str, Any], RuntimePaths],
    tmp_path: Path,
    failure: str,
) -> None:
    """A runtime config and a staged startup publication must both reject the unusable selection."""
    data, paths = raw
    if failure == "missing":
        data["plugins"] = []
    elif failure == "missing-file":
        manifest = tmp_path / "plugin" / "mindroom.plugin.json"
        manifest.write_text(manifest.read_text().replace("stage.py", "missing.py"))
    else:
        (tmp_path / "plugin" / "stage.py").write_text("raise RuntimeError('not loadable')\n")
    with pytest.raises(ConfigRuntimeValidationError, match="model_stage"):
        validate_config_with_runtime(data, paths)
    with pytest.raises(PluginValidationError, match="model_stage"):
        prepare_plugins(Config.model_validate(data), paths)


@pytest.mark.parametrize("failure", ["missing", "broken"])
def test_unselected_model_module_does_not_exclude_plugin(
    raw: tuple[dict[str, Any], RuntimePaths],
    tmp_path: Path,
    failure: str,
) -> None:
    """An unusable module matters only when its model stage is selected."""
    data, paths = raw
    plugin = tmp_path / "plugin"
    if failure == "missing":
        manifest = plugin / "mindroom.plugin.json"
        manifest.write_text(manifest.read_text().replace("stage.py", "missing.py"))
    else:
        (plugin / "stage.py").write_text("raise RuntimeError('must not execute')\n")
    data.pop("model_stage")
    config = validate_config_with_runtime(data, paths)
    generation = prepare_plugins(config, paths)
    try:
        assert plugin in generation.plugins
        assert not any(
            getattr(module, "__file__", "") == str(plugin / "stage.py") for module in generation.modules.values()
        )
    finally:
        release_plugins(generation)


def test_headless_module_reuse_follows_selection(
    raw: tuple[dict[str, Any], RuntimePaths],
    tmp_path: Path,
) -> None:
    """Selecting later loads the module and deselecting unloads it without touching its file."""
    data, paths = raw
    selected = Config.model_validate(data)
    unselected = Config.model_validate({**data, "model_stage": None})
    stage_file = str(tmp_path / "plugin" / "stage.py")
    for config in (unselected, selected, unselected):
        generation = load_headless_plugins(config, paths).generation
        imported = any(getattr(module, "__file__", None) == stage_file for module in generation.modules.values())
        assert imported == (config.model_stage is not None)


def test_bound_stage_uses_only_portable_history(raw: tuple[dict[str, Any], RuntimePaths]) -> None:
    """A bound stage opts out of native history planning and compaction, not all models in the config."""
    data, paths = raw
    model = {"provider": "anthropic", "id": "claude-opus-5-6", "api_key": "test-key", "context_window": 200000}
    data["models"] = {"default": model, "unstaged": model}
    data["agents"] = {"test_agent": {"display_name": "Helper", "model": "default"}}
    plugin = paths.config_path.parent / "plugin" / "stage.py"
    plugin.write_text(
        _STAGE.replace("lambda *_: (stream,", "lambda name, *_: None if name == 'unstaged' else (stream,"),
    )
    config = Config.model_validate(data)
    resolved = _inputs(config)
    plan = replace(
        resolved.execution_plan,
        automatic_compaction=True,
        trigger_threshold_tokens=120000,
        limit_tokens=190000,
    )
    messages = [Message(role="user", content="Go"), Message(role="assistant", content="Done")]
    run = _completed_run("paused", messages=messages)

    generation = prepare_plugins(config, paths)
    publish_plugins(generation)
    try:
        for name in ("unstaged", "default"):
            provider = build_model_provider(config, paths, name)
            native = configure_native_history(
                provider,
                plan=plan,
                history_settings=resolved.history_settings,
                session=None,
                allowed=True,
                runs=(),
                static_tokens=0,
            )
            resumed = restore_native_history(provider, persisted_run=run, session=None)
            request = with_native_history(ModelRequest(messages=messages), native)
            enabled = name == "unstaged"
            assert (provider.native_history_route is not None) is enabled
            assert (resumed is not None) is enabled
            assert (request.native_compaction is not None) is enabled
            assert client_compaction_due(provider, request, tokens=130000, trigger=120000) is enabled
    finally:
        release_plugins(generation)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "store"),
    [("openai", None), ("openai", True), ("openai", "true"), ("openai", False), ("codex", None), ("openrouter", None)],
)
async def test_bound_responses_stage_defaults_to_unstored_replay(
    raw: tuple[dict[str, Any], RuntimePaths],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    store: bool | str | None,
) -> None:
    """Binding changes only the open storage default, even when the stage builds a new request."""
    data, paths = raw
    spec = FAMILIES["openai_responses"]
    model = {**spec.config, "provider": route, "extra_kwargs": {} if store is None else {"store": store}}
    if route == "codex":
        del model["api"]
        model["extra_kwargs"]["codex_home"] = write_cli_logins(tmp_path)["<codex_home>"]
    elif route == "openrouter":
        model["id"] = "openai/gpt-6-astra"
    data["models"] = {"default": model, "unstaged": model}
    (tmp_path / "plugin" / "stage.py").write_text("""\
from mindroom.plugin_api import ModelRequest, RequestProjection

def create_model_stage(settings, state_root):
    def rewrite(inner, request):
        return ModelRequest(messages=request.messages)

    def stream(inner, request):
        return inner.stream(rewrite(inner, request))

    return lambda name, *_: None if name == 'unstaged' else (stream, RequestProjection(rewrite))
""")
    wire = Wire(lambda _: spec.reply())
    monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", wire.client.send)
    config = Config.model_validate(data)
    generation = prepare_plugins(config, paths)
    publish_plugins(generation)
    try:
        first = ModelRequest(messages=[Message(role="user", content="First")])
        bound = build_model_provider(config, paths)
        excluded = build_model_provider(config, paths, "unstaged")
        explicit_store = store is True or store == "true"
        defaults_changed = route == "openai" and store is None
        for provider, stored in [(bound, explicit_store), (excluded, explicit_store or defaults_changed)]:
            turn = await complete(provider, first)
            assert wire.body()["store"] is stored
            metadata = turn.message.provider_data or {}
            assert metadata["mindroom_response_stored"] is stored
            assert ("mindroom_conversation_sha256" in metadata) is stored
            followup = ModelRequest(
                messages=[*first.messages, turn.message, Message(role="user", content="Next")],
                portable_replay=provider is bound and explicit_store,
            )
            await complete(provider, followup)
            body = wire.body()
            assert body["store"] is stored
            if stored:
                assert body["previous_response_id"] == "resp_1"
                assert len(body["input"]) == 1
            else:
                assert "previous_response_id" not in body
                assert "reasoning.encrypted_content" in body["include"]
                assert len(body["input"]) == 3
        assert bound.capabilities.explicitly_stored_continuation is explicit_store
        assert excluded.capabilities.explicitly_stored_continuation is explicit_store
        assert (bound.context_key(first) != excluded.context_key(first)) is defaults_changed
        if defaults_changed:
            # Only the excluded model's continuation counts reasoning held on the server.
            metrics = turn.message.metrics
            counts = replace(metrics.tokens, reasoning_tokens=100)
            answer = replace(turn.message, metrics=replace(metrics, tokens=counts))
            sizing = replace(followup, messages=[first.messages[0], answer, followup.messages[-1]])
            assert excluded.request_tokens(sizing) - bound.request_tokens(sizing) == 100
    finally:
        release_plugins(generation)


@pytest.mark.asyncio
async def test_publication_and_fail_closed_dispatch(  # noqa: PLR0915 - one retained-provider lifecycle.
    raw: tuple[dict[str, Any], RuntimePaths],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed load leaves the old stage live, and a stale provider or bad stage sends nothing."""
    data, paths = raw
    spec = FAMILIES["openai_chat"]
    data["models"]["backup"] = spec.config
    data["models"]["default"] = {**spec.config, "fallbacks": ["backup"]}
    wire = Wire(spec.reply(), spec.reply(), spec.reply())
    monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", wire.client.send)
    config = validate_config_with_runtime(data, paths)
    request = ModelRequest(messages=[Message(role="user", content="original")])
    no_stage = build_model_provider(config.model_copy(update={"model_stage": None}), paths)
    with pytest.raises(ModelStageError):
        await complete(build_model_provider(config, paths), request)
    assert not wire.requests

    generation = prepare_plugins(config, paths)
    publish_plugins(generation)
    try:
        kept = build_model_provider(config, paths)
        unrelated = Config.model_validate({**data, "models": {**data["models"], "helper": spec.config}})
        next_generation = prepare_plugins(unrelated, paths)
        assert next_generation.model_stage is not None
        assert generation.model_stage is not None
        assert next_generation.model_stage[0] == generation.model_stage[0]
        assert next_generation.model_stage[1] is not generation.model_stage[1]
        publish_plugins(next_generation)
        generation = next_generation
        await complete(kept, request)
        assert spec.user_text(wire.body()) == "projected"
        (tmp_path / "plugin" / "stage.py").write_text("raise RuntimeError('not loadable')\n")
        with pytest.raises(PluginValidationError, match="model_stage"):
            prepare_plugins(config, paths)
        await complete(kept, request)
        assert len(wire.requests) == 2
        assert spec.user_text(wire.body()) == "projected"
        with pytest.raises(ModelStageError):
            await complete(no_stage, request)
        assert len(wire.requests) == 2
        (tmp_path / "plugin" / "stage.py").write_text(_STAGE)
        fixed = prepare_plugins(config, paths)
        publish_plugins(fixed)
        generation = fixed
        kept = build_model_provider(config, paths)
        (tmp_path / "plugin" / "words.py").write_text("VALUE = 'rewritten'\n")
        updated = prepare_plugins(config, paths)
        publish_plugins(updated)
        generation = updated
        with pytest.raises(ModelStageError):
            await complete(kept, request)
        await complete(build_model_provider(config, paths), request)
        assert spec.user_text(wire.body()) == "rewritten"
        kept = build_model_provider(config, paths)
        data["plugins"] = [{"path": str(tmp_path / "plugin"), "settings": {"broken": True}}]
        config = Config.model_validate(data)
        next_generation = prepare_plugins(config, paths)
        publish_plugins(next_generation)
        generation = next_generation
        with pytest.raises(ModelStageError):
            await complete(kept, request)
        with pytest.raises(ModelStageError, match="Projection refused"):
            await complete(build_model_provider(config, paths), request)
        assert len(wire.requests) == 3
    finally:
        release_plugins(generation)


@pytest.mark.asyncio
async def test_gemini_dispatch_callback_sees_sdk_body_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Authored body overrides remain observable even when the SDK applies them after preparation."""
    hide_provider_environment(monkeypatch)
    spec = FAMILIES["gemini"]
    golden = load_golden(FIXTURE_ROOT / "gemini" / "plain_turn.json")
    wire = Wire(spec.reply())
    model = _golden_model_config(golden, tmp_path, wire)
    extras = {**(model.extra_kwargs or {})}
    extras["generation_config"] = {"http_options": {"extra_body": {"label": "original"}}}
    model = model.model_copy(update={"extra_kwargs": extras})
    config = Config(models={"default": model})
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state", process_env={})

    async def reject(body: Mapping[str, Any]) -> None:
        if "original" in json.dumps(body):
            msg = "Request rejected"
            raise ModelStageError(msg)

    request = ModelRequest(messages=[Message(role="user", content="projected")], on_send=reject)
    with pytest.raises(ModelStageError, match="Request rejected"):
        await complete(build_model_provider(config, paths), request)
    assert not wire.requests


def test_invalid_stage_settings_fail_preparation_not_plain_validation(
    raw: tuple[dict[str, Any], RuntimePaths],
    tmp_path: Path,
) -> None:
    """Config inspection must not create state, but preparation must reject bad settings."""
    data, paths = raw
    (tmp_path / "plugin" / "stage.py").write_text("def create_model_stage(settings, *args):\n    raise ValueError()\n")
    config = validate_config_with_runtime(data, paths)
    assert not (paths.storage_root / "plugins").exists()
    with pytest.raises(PluginValidationError, match="model_stage"):
        prepare_plugins(config, paths)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.asyncio
async def test_headless_stage_is_local_to_each_config(
    raw: tuple[dict[str, Any], RuntimePaths],
    monkeypatch: pytest.MonkeyPatch,
    first: bool,
) -> None:
    """Headless invocations can coexist even at the same config and storage paths."""
    data, paths = raw
    spec = FAMILIES["openai_chat"]
    wire = Wire(*(spec.reply() for _ in range(4)))
    monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", wire.client.send)
    with_stage = Config.model_validate(data)
    without = Config.model_validate({**data, "model_stage": None, "plugins": []})
    configs = (with_stage, without) if first else (without, with_stage)
    providers = []
    for config in configs:
        load_headless_plugins(config, paths)
        providers.append(build_model_provider(config, paths))
    request = ModelRequest(messages=[Message(role="user", content="original")])
    for config, provider in zip(configs, providers, strict=True):
        await complete(provider, request)
        assert spec.user_text(wire.body()) == ("projected" if config.model_stage else "original")


@pytest.mark.asyncio
async def test_knowledge_refresh_loads_model_stage(
    raw: tuple[dict[str, Any], RuntimePaths],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refresh subprocess entry prepares a stage before a helper uses the model."""
    data, paths = raw
    spec = FAMILIES["openai_chat"]
    wire = Wire(spec.reply())
    monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", wire.client.send)

    async def refresh(
        _base_id: str,
        *,
        config: Config,
        runtime_paths: RuntimePaths,
        **_kwargs: object,
    ) -> RefreshChildResult:
        request = ModelRequest(messages=[Message(role="user", content="original")])
        await complete(build_model_provider(config, runtime_paths), request)
        return RefreshChildResult(published=True)

    monkeypatch.setattr(refresh_worker, "_refresh_knowledge_binding", refresh)
    config = Config.model_validate(data)
    payload = _serialize_subprocess_refresh_request(
        "notes",
        config=config,
        runtime_paths=paths,
        execution_identity=None,
        force_reindex=False,
    )
    assert (await refresh_worker._run_subprocess_refresh_request(payload)).published
    assert spec.user_text(wire.body()) == "projected"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["invalid", "wrong-signature", "uninspectable"])
async def test_failed_preparation_leaves_published_plugin_task_and_binding_live(
    raw: tuple[dict[str, Any], RuntimePaths],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Re-executing the candidate must not let rollback cancel the live module's task."""
    data, paths = raw
    config = Config.model_validate(data)
    generation = prepare_plugins(config, paths)
    publish_plugins(generation)
    task = asyncio.create_task(asyncio.Event().wait())
    module = next(module for module in generation.modules.values() if getattr(module, "VALUE", None) == "projected")
    module.task = task
    spec = FAMILIES["openai_chat"]
    wire = Wire(spec.reply())
    monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", wire.client.send)
    try:
        other = tmp_path / "required"
        other.mkdir()
        (other / "mindroom.plugin.json").write_text('{"name": "required", "tools_module": "tools.py"}')
        (other / "tools.py").write_text('raise RuntimeError("broken")\n')
        with pytest.raises(PluginValidationError):
            prepare_plugins(
                Config.model_validate({**data, "plugins": [*data["plugins"], {"path": str(other), "required": True}]}),
                paths,
            )
        bad_stage = {"path": data["plugins"][0], "settings": {failure: True}}
        with pytest.raises(PluginValidationError, match="model_stage"):
            prepare_plugins(Config.model_validate({**data, "plugins": [bad_stage]}), paths)
        await complete(
            build_model_provider(config, paths),
            ModelRequest(messages=[Message(role="user", content="original")]),
        )
        assert not task.done()
        assert not task.cancelling()
        assert spec.user_text(wire.body()) == "projected"
    finally:
        release_plugins(generation)
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize(
    ("bad_result", "error"),
    [
        ("object()", "could not bind"),
        ("(stream, RequestProjection(project, 7))", "could not bind"),
        ("(stream, RequestProjection(lambda *_: object()))", "could not project"),
    ],
)
@pytest.mark.asyncio
async def test_malformed_model_binding_refuses_instead_of_skipping_fallback(
    raw: tuple[dict[str, Any], RuntimePaths],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_result: str,
    error: str,
) -> None:
    """A malformed lazily bound stage is not treated as an unavailable fallback model."""
    data, paths = raw
    stage = _STAGE.replace(
        'return lambda *_: (stream, RequestProjection(project, lambda *_: "example-stage"))',
        f'return lambda name, *_: {bad_result} if name == "broken" else (stream, RequestProjection(project))',
    )
    (tmp_path / "plugin" / "stage.py").write_text(stage)
    spec = FAMILIES["openai_chat"]
    data["models"].update(
        default={**spec.config, "fallbacks": ["broken", "other"]},
        broken={**spec.config, "context_window": 100_000},
        other=spec.config,
    )
    wire = Wire(
        httpx.Response(429, json={"error": {"message": "Quota exhausted", "code": "insufficient_quota"}}),
        spec.reply(),
    )
    monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", wire.client.send)
    config = Config.model_validate(data)
    generation = prepare_plugins(config, paths)
    publish_plugins(generation)
    try:
        provider = build_model_provider(config, paths)
        with pytest.raises(ModelStageError, match=error):
            await complete(provider, ModelRequest(messages=[Message(role="user", content="original")]))
        assert len(wire.requests) == 1
    finally:
        release_plugins(generation)


@pytest.mark.parametrize("family", ["gemini", "anthropic"])
@pytest.mark.asyncio
async def test_chained_model_stage_error_stays_terminal_at_dispatch(
    raw: tuple[dict[str, Any], RuntimePaths],
    monkeypatch: pytest.MonkeyPatch,
    family: str,
) -> None:
    """A terminal callback failure does not become a transport retry or a fallback."""
    data, paths = raw
    spec = FAMILIES[family]
    data["models"] = {"default": {**spec.config, "fallbacks": ["backup"]}, "backup": spec.config}
    wire = Wire(spec.reply())
    monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", wire.client.send)
    config = Config.model_validate(data)
    generation = prepare_plugins(config, paths)
    publish_plugins(generation)
    error = ModelStageError("Rejected before send")
    attempts = 0

    async def reject_first(_body: Mapping[str, Any]) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise error from TimeoutError

    try:
        provider = build_model_provider(config, paths)
        request = ModelRequest(messages=[Message(role="user", content="Hello")], on_send=reject_first)
        with pytest.raises(ModelStageError) as refused:
            await complete(provider, request)
        assert refused.value is error
        assert attempts == 1
        assert not wire.requests
    finally:
        release_plugins(generation)


@pytest.mark.parametrize("failure", ["rewrite", "inputs", "stream"])
@pytest.mark.asyncio
async def test_stage_callback_failure_never_sends_to_an_unstaged_fallback(
    raw: tuple[dict[str, Any], RuntimePaths],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Projection failures stop sizing; an ordinary stream failure already propagates as-is."""
    data, paths = raw
    callback = {"rewrite": "fail, None", "inputs": "rewrite, fail", "stream": "rewrite, None"}[failure]
    (tmp_path / "plugin" / "stage.py").write_text(f"""\
from mindroom.plugin_api import RequestProjection

def create_model_stage(settings, state_root):
    def fail(inner, request):
        raise ValueError("callback detail")

    def rewrite(inner, request):
        return request

    def stream(inner, request):
        return inner.stream(request)

    def bind(name, *_):
        if name != "broken":
            return None
        return {"fail" if failure == "stream" else "stream"}, RequestProjection({callback})

    return bind
""")
    spec = FAMILIES["openai_chat"]
    data["models"].update(
        default={**spec.config, "fallbacks": ["broken", "other"]},
        broken={**spec.config, "context_window": 100_000},
        other=spec.config,
    )
    wire = Wire(
        httpx.Response(429, json={"error": {"message": "Quota exhausted", "code": "insufficient_quota"}}),
        spec.reply(),
    )
    monkeypatch.setattr(MODEL_HTTP_CLIENT, "send", wire.client.send)
    config = Config.model_validate(data)
    generation = prepare_plugins(config, paths)
    publish_plugins(generation)
    request = ModelRequest(messages=[Message(role="user", content="Hello")])
    try:
        with capture_logs() as logs:
            if failure == "inputs":
                provider = build_model_provider(config, paths, "broken")
                with pytest.raises(ModelStageError, match="could not project") as refused:
                    provider.context_key(request)
                assert "callback detail" not in str(refused.value)
                assert not wire.requests
            else:
                provider = build_model_provider(config, paths)
                if failure == "rewrite":
                    with pytest.raises(ModelStageError, match="could not project") as refused:
                        await complete(provider, request)
                    assert "callback detail" not in str(refused.value)
                else:
                    with pytest.raises(ValueError, match="callback detail"):
                        await complete(provider, request)
                assert len(wire.requests) == 1
    finally:
        release_plugins(generation)
    if failure != "stream":
        warnings = [entry for entry in logs if entry["event"] == "Stage projection failed"]
        assert warnings == [
            {
                "event": "Stage projection failed",
                "log_level": "warning",
                "stage": "plugin:example-stage",
                "error_type": "ValueError",
            },
        ]
        assert "callback detail" not in str(logs)
