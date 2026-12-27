"""Configuration, dispatch, and publication of a plugin model stage."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.llm.errors import ModelStageError
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, complete
from mindroom.providers.model_http_client import MODEL_HTTP_CLIENT
from mindroom.providers.registry import build_model_provider
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.plugins import prepare_plugins, publish_plugins, release_plugins
from tests.providers.family_support import FAMILIES
from tests.providers.golden_support import FIXTURE_ROOT, Wire, hide_provider_environment, load_golden
from tests.providers.test_registry import _golden_model_config

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path
    from typing import Any

    from mindroom.constants import RuntimePaths

_STAGE = """\
from dataclasses import replace
from mindroom.plugin_api import RequestProjection, ModelStageError
from .words import VALUE

def create_model_stage(context):
    assert context.state_root.name == "example-stage"
    assert context.state_root.parent.name == "plugins"
    assert context.state_root.stat().st_mode & 0o777 == 0o700

    def project(inner, request):
        if context.settings.get("broken"):
            raise ModelStageError("Projection refused")
        return replace(request, messages=[replace(message, content=VALUE) for message in request.messages])

    def stream(inner, request):
        return inner.stream(project(inner, request))

    return stream, RequestProjection(project, lambda *_: "example-stage")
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


@pytest.mark.parametrize("failure", ["missing", "broken"])
def test_selected_module_required_for_validation_and_startup(
    raw: tuple[dict[str, Any], RuntimePaths],
    tmp_path: Path,
    failure: str,
) -> None:
    """A runtime config and a staged startup publication must both reject the unusable selection."""
    data, paths = raw
    if failure == "missing":
        data["plugins"] = []
    else:
        (tmp_path / "plugin" / "stage.py").write_text("raise RuntimeError('not loadable')\n")
    with pytest.raises(ConfigRuntimeValidationError, match="model_stage"):
        validate_config_with_runtime(data, paths)
    with pytest.raises(PluginValidationError, match="model_stage"):
        prepare_plugins(Config.model_validate(data), paths)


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
        assert next_generation.model_stage[2] is generation.model_stage[2]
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
