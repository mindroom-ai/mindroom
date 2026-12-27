"""Tests for generated Vertex Claude endpoints.

No authenticated provider requests are sent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pytest
import yaml

from mindroom.cli.config import _full_template, _write_env_file
from mindroom.cli.setup_matrix import hosted_matrix_selection, unconfigured_self_hosted_matrix_selection
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.providers.anthropic.messages import ClaudeProvider
from mindroom.providers.registry import build_model_provider
from tests.providers.bare_adapter import bare_adapter

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths


def _vertex_adapter(config: Config, runtime_paths: RuntimePaths) -> ClaudeProvider:
    adapter = bare_adapter(build_model_provider(config, runtime_paths))
    assert isinstance(adapter, ClaudeProvider)
    assert adapter.route == "vertexai_claude"
    return adapter


@pytest.fixture(autouse=True)
def _clear_vertex_endpoint_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ambient SDK endpoint overrides outside these generated-default checks."""
    monkeypatch.delenv("ANTHROPIC_VERTEX_BASE_URL", raising=False)


@pytest.mark.parametrize(
    ("matrix_server", "authored_region", "replace_existing", "expected_region", "expected_endpoint"),
    [
        ("mindroom.chat", None, False, "global", "https://aiplatform.googleapis.com/v1"),
        ("self-hosted", None, False, "global", "https://aiplatform.googleapis.com/v1"),
        ("mindroom.chat", "eu", True, "global", "https://aiplatform.googleapis.com/v1"),
        ("self-hosted", "us", True, "global", "https://aiplatform.googleapis.com/v1"),
        ("mindroom.chat", "eu", False, "eu", "https://aiplatform.eu.rep.googleapis.com/v1"),
        ("self-hosted", "us", False, "us", "https://aiplatform.us.rep.googleapis.com/v1"),
    ],
)
def test_generated_vertex_environment_reaches_runtime_endpoint(
    tmp_path: Path,
    matrix_server: Literal["mindroom.chat", "self-hosted"],
    authored_region: str | None,
    replace_existing: bool,
    expected_region: str,
    expected_endpoint: str,
) -> None:
    """Fresh and replaced files use global; preserved files retain their region."""
    env_path = tmp_path / ".env"
    if authored_region is not None:
        env_path.write_text(
            f"ANTHROPIC_VERTEX_PROJECT_ID=authored-project\nCLOUD_ML_REGION={authored_region}\n",
            encoding="utf-8",
        )
    matrix_selection = (
        hosted_matrix_selection() if matrix_server == "mindroom.chat" else unconfigured_self_hosted_matrix_selection()
    )
    _write_env_file(
        resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={}),
        matrix_selection,
        "vertexai_claude",
        storage_root=tmp_path / "state",
        replace_existing=replace_existing,
        saved_key_assignment="",
    )
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    starter = yaml.safe_load(_full_template("vertexai_claude", matrix_selection=matrix_selection))
    config = Config(models={"default": starter["models"]["default"]})

    model = _vertex_adapter(config, runtime_paths)
    assert model.identity.id == "claude-sonnet-5-6"
    assert model.settings.region == expected_region
    if authored_region is not None and not replace_existing:
        assert model.settings.project_id == "authored-project"
        assert model.identity.endpoint == (f"{expected_endpoint}|authored-project|{expected_region}")
    else:
        # The generated project ID is a starter placeholder, which counts as unset.
        assert model.settings.project_id is None


@pytest.mark.parametrize(
    ("process_region", "model_region", "expected_region"),
    [(None, None, "global"), ("", None, "global"), ("us", None, "us"), ("us", "eu", "eu")],
    ids=["unset", "blank-process", "process", "model"],
)
def test_vertex_generated_environment_keeps_override_precedence(
    tmp_path: Path,
    process_region: str | None,
    model_region: str | None,
    expected_region: str,
) -> None:
    """Process and model choices must still override the generated global endpoint; a blank export is unset."""
    matrix_selection = hosted_matrix_selection()
    _write_env_file(
        resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={}),
        matrix_selection,
        "vertexai_claude",
        storage_root=tmp_path / "state",
        replace_existing=False,
        saved_key_assignment="",
    )
    process_env = {"CLOUD_ML_REGION": process_region} if process_region is not None else {}
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env=process_env)
    starter = yaml.safe_load(_full_template("vertexai_claude", matrix_selection=matrix_selection))
    config = Config(models={"default": starter["models"]["default"]})
    if model_region is not None:
        config.models["default"].extra_kwargs = {"region": model_region}

    assert _vertex_adapter(config, runtime_paths).settings.region == expected_region


def test_client_params_name_the_vertex_route_the_client_reaches(tmp_path: Path) -> None:
    """Native-compaction checkpoints follow the project, region, and endpoint ``client_params`` send requests to, as on main."""
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={})
    model = {
        "provider": "vertexai_claude",
        "id": "claude-sonnet-5-6",
        "extra_kwargs": {
            "project_id": "authored-project",
            "region": "us",
            "base_url": "https://authored.example/v1",
            "client_params": {
                "project_id": "override-project",
                "region": "eu",
                "base_url": "https://proxy.example/v1/",
            },
        },
    }

    adapter = _vertex_adapter(Config(models={"default": model}), runtime_paths)

    assert adapter.identity.endpoint == "https://proxy.example/v1|override-project|eu"
