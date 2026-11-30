"""Schema and pure policy semantics, independent of credentials and providers."""

from __future__ import annotations

import json
import socket
from typing import TYPE_CHECKING

import pytest
import yaml
from pydantic import TypeAdapter, ValidationError
from structlog.testing import capture_logs
from typer.testing import CliRunner

from mindroom.ai_policy import (
    AIPolicyError,
    allowed_tags,
    check_tags_allowed,
    check_tool_allowed,
    model_tags,
    require_tags_allowed,
)
from mindroom.ai_policy_audit import audit_ai_policy
from mindroom.cli import config as config_cli
from mindroom.cli.main import app
from mindroom.config.ai_policy import AI_PURPOSES, AIPolicyConfig, AITags
from mindroom.config.calls import CascadedCallProfile, LiveCallProfile, RealtimeCallProfile
from mindroom.config.judgment import LLMJudgmentConfig, OpenAIDecisionsJudgmentConfig
from mindroom.config.knowledge import RerankerConfig
from mindroom.config.main import Config
from mindroom.config.memory import MemoryConfig
from mindroom.config.models import ModelConfig
from mindroom.config.voice import SpeechServiceConfig
from mindroom.config.worker_projection import worker_config_data
from mindroom.credentials.manager import CredentialsManager
from mindroom.orchestration.config_warnings import warn_about_config_risks
from mindroom.providers import registry
from mindroom.tool_system import plugins
from tests.conftest import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "tags",
    [["any"], [" "], ["UPPER"], ["lo cal"], ["*"], ["-local"], ["a" * 65], ["local", " local "]],
)
def test_invalid_tags(tags: list[str]) -> None:
    """Reject malformed, reserved or duplicate tags, including duplicates after trimming."""
    with pytest.raises(ValidationError):
        TypeAdapter(AITags).validate_python(tags)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"default": "any"},
        {"default": ["any"]},
        {"default": [], "purposes": {"compaction": []}},
        {"default": [], "tool_tags": {"file": [], "coding": []}},
    ],
)
def test_invalid_policy(payload: dict[str, object]) -> None:
    """Do not silently accept absent defaults, unknown purposes or colliding tool tags."""
    with pytest.raises(ValidationError):
        Config.model_validate({"ai_policy": payload})


def test_destination_fields_and_inheritance() -> None:
    """All configured destinations carry validated tags; aliases cannot override inherited tags."""
    config = Config.model_validate(
        {
            "models": {
                "default": {
                    "provider": "openai",
                    "id": "test-model",
                    "tags": [" eu-zdr ", "a" * 64],
                    "reasoning": {"levels": ["low", "high"], "default": "low"},
                },
            },
        },
    )
    assert (
        model_tags(config.models, "default@high") == tuple(config.models["default@high"].tags) == ("eu-zdr", "a" * 64)
    )
    assert ModelConfig(provider="openai", id="test-model").tags == []
    memory = MemoryConfig.model_validate({"embedder": {"tags": ["local"]}, "llm": {"tags": ["local"]}})
    assert memory.llm is not None
    assert memory.embedder.tags == memory.llm.tags == ["local"]
    assert all(
        TypeAdapter(RerankerConfig)
        .validate_python(
            {"provider": backend, "tags": ["local"], **({"model": "test"} if backend == "cohere" else {})},
        )
        .tags
        == ["local"]
        for backend in ("cohere", "typesafe", "openai_decisions")
    )
    assert OpenAIDecisionsJudgmentConfig(provider="openai_decisions").tags == []
    assert SpeechServiceConfig(model="test", credentials_service="openai", tags=["local"]).tags == ["local"]
    for backend, profile in (("realtime", RealtimeCallProfile), ("live", LiveCallProfile)):
        assert profile.model_validate(
            {"backend": backend, "model": "test", "voice": "test", "credentials_service": "openai", "tags": ["local"]},
        ).tags == ["local"]
    assert "tags" not in CascadedCallProfile.model_fields
    with pytest.raises(ValidationError, match="tags"):
        LLMJudgmentConfig.model_validate({"provider": "llm", "model": "default", "tags": ["local"]})


def test_workflows_and_scope() -> None:
    """Check every purpose under each operator workflow, including a narrower scope."""
    local = AIPolicyConfig(default=["local"])
    mixed = AIPolicyConfig(
        default=["local"],
        purposes={"chat": ["local", "zdr"], "judgment": ["local", "zdr"], "rerank": ["local", "zdr"]},
    )
    incremental = AIPolicyConfig(default="any", purposes={"embedding": ["local"], "speech": ["local"]})
    exceptions = AIPolicyConfig(default=["local", "zdr"], purposes={"speech": ["local"], "ai_tool": []})
    for purpose in AI_PURPOSES:
        assert allowed_tags(None, purpose) is None
        assert allowed_tags(local, purpose) == {"local"}
        assert allowed_tags(mixed, purpose) == (
            {"local", "zdr"} if purpose in {"chat", "judgment", "rerank"} else {"local"}
        )
        assert allowed_tags(incremental, purpose) == ({"local"} if purpose in {"embedding", "speech"} else None)
        assert allowed_tags(exceptions, purpose) == {"speech": {"local"}, "ai_tool": set()}.get(
            purpose,
            {"local", "zdr"},
        )
        assert check_tags_allowed(AIPolicyConfig(default=[]), purpose=purpose, destination="test", tags=["local"])
    assert allowed_tags(incremental, "chat", scope_allowed=["zdr"]) == {"zdr"}
    assert allowed_tags(mixed, "chat", scope_allowed=["zdr", "untrusted"]) == {"zdr"}
    assert allowed_tags(local, "chat", scope_allowed=["zdr"]) == set()
    assert check_tags_allowed(local, purpose="chat", destination="test", tags=[]) is not None
    assert check_tags_allowed(mixed, purpose="chat", destination="test", tags=["untrusted", "zdr"]) is None


def test_replacement_hint_and_logging_reset_on_reload() -> None:
    """Explain a replaced default and issue one log per loaded policy."""
    old = AIPolicyConfig(default=["local"], purposes={"chat": ["zdr"]})
    reloaded = old.model_copy(deep=True)
    with capture_logs() as logs:
        for policy in (old, old, reloaded):
            with pytest.raises(AIPolicyError, match=r"purposes\.chat replaces default; include 'local'") as blocked:
                require_tags_allowed(policy, purpose="chat", destination="test", tags=["local"])
    assert blocked.value.allowed_tags == ("zdr",)
    assert [(event["event"], event["destination_tags"]) for event in logs] == [("ai_policy_blocked", ("local",))] * 2
    scoped = check_tags_allowed(old, purpose="chat", destination="test", tags=["zdr"], scope_allowed=[])
    assert scoped is not None
    assert scoped.hint is None


def test_worker_projection_preserves_policy_not_provider_secrets() -> None:
    """Ship trust rules to workers without sending provider settings."""
    config = Config.model_validate(
        {
            "ai_policy": {"default": ["local"], "tool_tags": {"file": ["local"]}},
            "models": {"default": {"provider": "openai", "id": "test", "api_key": "test-key"}},
        },
    )
    projected = worker_config_data(config.runtime_model_dump())
    policy = Config.model_validate(projected).ai_policy
    assert policy is not None
    assert policy == config.ai_policy
    assert policy.tool_tags == {"filesystem": ["local"]}
    assert "models" not in projected
    assert check_tool_allowed(policy, "file", is_ai_service=True) is None
    assert check_tool_allowed(policy, "openai", is_ai_service=True) is not None
    assert check_tool_allowed(policy, "shell", is_ai_service=False) is None


@pytest.fixture
def mixed_trust() -> Config:
    """A deployment with purpose overrides, model chains, and both governed and ungoverned tools."""
    speech = {
        "provider": "openai_compatible",
        "model": "speech-model",
        "host": "https://speaker:speech-secret@[2001:db8::1]:8443/voice?secret=query-value#private-fragment",
        "api_key": "speech-key",
        "tags": ["local"],
    }
    realtime = {
        "backend": "realtime",
        "model": "rt",
        "voice": "alloy",
        "credentials_service": "openai",
        "tags": ["zdr"],
    }
    return Config.model_validate(
        {
            "ai_policy": {
                "default": ["local", "phantom"],
                "purposes": {"chat": ["zdr"], "judgment": ["local", "zdr"], "rerank": ["zdr"]},
                "tool_tags": {"gemini": ["local"]},
            },
            "models": {
                "default": {
                    "provider": "openai",
                    "id": "chat-model",
                    "tags": ["zdr"],
                    "context_window": 100_000,
                    "api_key": "inline-key",
                    "reasoning": {"levels": ["low", "high"], "default": "low"},
                    "extra_kwargs": {"client_params": {"base_url": "https://user:secret@host:8443/v1/chat?token=xyz"}},
                    "fallbacks": ["onbox"],
                },
                "onbox": {
                    "provider": "ollama",
                    "id": "local-model",
                    "tags": ["local"],
                    "context_window": 100_000,
                    "host": "http://127.0.0.1:11434/api",
                    "fallbacks": ["backup"],
                },
                "backup": {"provider": "openai", "id": "backup-model", "tags": ["zdr", "unclaimed"]},
            },
            "agents": {
                "mind": {
                    "display_name": "Mind",
                    "model": "default@high",
                    "cheap_model": "onbox",
                    "compaction": {"model": "default", "fallback_model": "onbox"},
                    "participation": {},
                    "mid_turn": {},
                    "cold_cache": {},
                    "contacts": {},
                    "knowledge_graph": True,
                    "skill_learning": {"enabled": True, "model": "onbox"},
                    "tools": ["gemini", "openai", "shell", "browser"],
                },
                "other": {"display_name": "Other", "memory_backend": "file"},
                "voice": {"display_name": "Voice"},
            },
            "teams": {"helpers": {"display_name": "Helpers", "role": "Help", "agents": ["mind", "other"]}},
            "room_models": {"work": "default"},
            "room_thread_summary_models": {"work": "onbox"},
            "budgets": {"fallback_model": "default"},
            "router": {"model": "onbox"},
            "judgments": {
                "default": {"provider": "llm", "model": "default@high"},
                "probability": {"provider": "typesafe", "tags": ["local"]},
            },
            "defaults": {"thread_summary_model": "onbox", "compaction": {"enabled": True, "model": "default"}},
            "memory": {
                "backend": "mem0",
                "embedder": {"provider": "ollama", "tags": ["local"], "config": {"host": "http://embed.test/v1"}},
                "auto_flush": {"enabled": True, "extractor": {"model": "onbox"}},
            },
            "knowledge_graph": {"model": "onbox"},
            "knowledge_bases": {"docs": {"mode": "semantic", "chunk_context_model": "onbox"}},
            "reranker": {"provider": "cohere", "model": "rerank-model", "tags": ["zdr"]},
            "voice": {"enabled": True, "stt": speech, "intelligence": {"model": "onbox"}},
            "calls": {
                "enabled": True,
                "agents": {"mind": "cascade", "other": "direct", "voice": "live"},
                "profiles": {
                    "cascade": {"backend": "cascaded", "model": "default", "stt": speech, "tts": speech},
                    "direct": realtime,
                    "live": {**realtime, "backend": "live", "agent_model": "default"},
                    "unused": realtime,
                },
                "transcripts": {"enabled": True, "notes_model": "onbox"},
            },
            "mcp_servers": {"extra": {"transport": "stdio", "command": "extra-tool", "args": ["private-argument"]}},
            "plugins": [{"path": "./private/plugin.py"}, {"path": "disabled-plugin", "enabled": False}],
        },
    )


def test_audit_mixed_trust(mixed_trust: Config) -> None:
    """Inventory active sources, inherited references and transitive fallback trust without any SDK settings."""
    report = audit_ai_policy(mixed_trust)
    entries = {entry.site: entry for entry in report.entries}
    assert report.active
    assert report.by_purpose["chat"] == ["zdr"]
    assert report.by_tag["zdr"] == ["chat", "judgment", "rerank"]
    assert report.unused_policy_tags == ("phantom",)
    assert report.unused_destination_tags == ("unclaimed",)
    assert report.blocked_primary_count == 5
    assert report.degraded_fallback_count > 0
    assert {entry.site for entry in entries.values() if entry.verdict == "BLOCK"} == {
        "agents.mind.cheap_model",
        "memory.llm",
        "calls.profiles.direct",
        "calls.profiles.live",
        "agents.mind.tools.openai",
    }
    assert not any("calls.profiles.unused" in site for site in entries)
    assert {
        "teams.helpers",
        "room_models.work",
        "room_thread_summary_models.work",
        "budgets.fallback_model",
        "router.model",
        "router.judgment",
        "judgments.default",
        "judgments.probability",
        "agents.mind.participation",
        "agents.mind.mid_turn",
        "agents.mind.cold_cache",
        "agents.mind.contacts",
        "defaults.thread_summary_model",
        "defaults.compaction.model",
        "calls.transcripts.notes_model",
        "memory.auto_flush.extractor.model",
        "knowledge_graph.model",
        "knowledge_bases.docs.chunk_context_model",
        "agents.mind.skill_learning.model",
        "reranker",
        "voice.stt",
        "voice.intelligence.model",
        "calls.profiles.cascade.stt",
        "calls.profiles.cascade.tts",
        "calls.profiles.cascade.model",
        "calls.profiles.live.agent_model",
        "agents.mind.tools.gemini",
    } <= entries.keys()
    assert entries["memory.llm"].destination == "ollama/default"
    assert entries["memory.llm"].tags == []
    assert entries["memory.embedder"].host == "http://embed.test"
    assert entries["judgments.default"].destination == entries["agents.mind"].destination == "models.default@high"
    first, second = entries["agents.mind"].fallbacks
    assert (first.destination, first.tags, first.host, first.verdict) == (
        "models.onbox",
        ["local"],
        "http://127.0.0.1:11434",
        "EXCLUDED",
    )
    assert (second.destination, second.verdict) == ("models.backup", "ALLOW")
    assert first.hint == "purposes.chat replaces default; include 'local' to allow both"
    assert "agents.mind.compaction.fallback_model" in {
        item.site for item in entries["agents.mind.compaction.model"].fallbacks
    }
    assert {entry.site for entry in report.ungoverned_egress} == {
        "mcp_servers.extra",
        "agents.mind.tools.shell",
        "agents.mind.tools.browser",
        "agents.mind.tools.matrix_message",
        "plugins[0]",
    }


def test_audit_off_is_secret_free(mixed_trust: Config) -> None:
    """Policy off still inventories destinations without rendering userinfo, paths, query parameters, or keys."""
    report = audit_ai_policy(mixed_trust.model_copy(update={"ai_policy": None}))
    assert not report.active
    assert report.unused_destination_tags == report.unused_policy_tags == ()
    assert set(report.by_purpose.values()) == {"any"}
    assert report.blocked_primary_count == report.degraded_fallback_count == 0
    assert all(entry.verdict == "ALLOW" and entry.accepted == "any" for entry in report.entries)
    assert all(fallback.verdict == "ALLOW" for entry in report.entries for fallback in entry.fallbacks)
    entries = {entry.site: entry for entry in report.entries}
    assert (entries["agents.mind"].provider, entries["agents.mind"].host) == ("openai", "https://host:8443")
    assert entries["voice.stt"].host == "https://[2001:db8::1]:8443"
    assert entries["memory.llm"].host == "<provider default>"
    serialized = json.dumps(report.to_dict())
    for secret in (
        "secret",
        "user:",
        "/v1",
        "token=",
        "xyz",
        "inline-key",
        "private-argument",
        "private/plugin.py",
        "speaker:",
        "speech-key",
        "query-value",
        "private-fragment",
    ):
        assert secret not in serialized


def test_audit_reports_wildcards_and_dormant_tags(mixed_trust: Config) -> None:
    """An unrestricted purpose grants each tag; dormant configured destinations still count for tag diagnostics."""
    policy = AIPolicyConfig(default="any", purposes={"chat": ["dormant"]})
    config = mixed_trust.model_copy(update={"ai_policy": policy})
    dormant = config.calls.profiles["unused"]
    assert isinstance(dormant, RealtimeCallProfile)
    dormant.tags = ["dormant"]
    report = audit_ai_policy(config)
    assert report.by_purpose["chat"] == ["dormant"]
    assert report.by_tag["dormant"] == list(AI_PURPOSES)
    assert report.by_tag["local"] == [purpose for purpose in AI_PURPOSES if purpose != "chat"]
    assert report.unused_policy_tags == ()
    assert report.unused_destination_tags == ("local", "unclaimed", "zdr")
    assert all(entry.site != "calls.profiles.unused" for entry in report.entries)


def _audit_config_path(tmp_path: Path, *, primary_blocked: bool) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "ai_policy": {"default": ["local", "phantom"]},
                "models": {
                    "default": {"provider": "ollama", "id": "main", "tags": ["local"], "fallbacks": ["cloud"]},
                    "cloud": {"provider": "ollama", "id": "cloud", "tags": ["unclaimed"], "fallbacks": ["backup"]},
                    "backup": {"provider": "ollama", "id": "backup", "tags": ["local"]},
                },
                "agents": {
                    "mind": {
                        "display_name": "Mind",
                        "model": "cloud" if primary_blocked else "default",
                        "tools": ["shell"],
                    },
                },
                "memory": "none",
            },
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("primary_blocked", [False, True])
def test_ai_policy_cli(tmp_path: Path, primary_blocked: bool) -> None:
    """Strict fails only on blocked primary calls; filters work in JSON and human mode."""
    path = _audit_config_path(tmp_path, primary_blocked=primary_blocked)
    runner = CliRunner()
    args = ["config", "ai-policy", "-p", str(path), "--strict", "--blocked-only"]
    result = runner.invoke(app, [*args, "--json"])
    assert result.exit_code == int(primary_blocked), result.output
    report = json.loads(result.stdout)
    assert report["blocked_primary_count"] == int(primary_blocked)
    assert report["degraded_fallback_count"] == (1 if primary_blocked else 2)
    assert report["ungoverned_egress"][0]["site"] == "agents.mind.tools.shell"
    assert {entry["site"] for entry in report["entries"]} == {"agents.mind", "router.model"}
    assert {fallback["verdict"] for entry in report["entries"] for fallback in entry["fallbacks"]} == {"EXCLUDED"}
    if primary_blocked:
        full = runner.invoke(app, ["config", "ai-policy", "-p", str(path), "--json"])
        assert full.exit_code == 0, full.output
        agent = next(entry for entry in json.loads(full.stdout)["entries"] if entry["site"] == "agents.mind")
        assert [fallback["verdict"] for fallback in agent["fallbacks"]] == ["UNREACHED"]
    result = runner.invoke(app, args, terminal_width=160)
    assert result.exit_code == int(primary_blocked), result.output
    for label in ("Accepted by purpose", "Granted by tag", "Ungoverned egress", "egress_broker", "EXCLUDED"):
        assert label in result.output


@pytest.mark.parametrize("policy_enabled", [True, False])
def test_cli_audit_is_offline(
    tmp_path: Path,
    mixed_trust: Config,
    monkeypatch: pytest.MonkeyPatch,
    policy_enabled: bool,
) -> None:
    """Audit authored YAML without loading a plugin, resolving credentials, or using a transport."""

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("offline audit ran runtime code")

    monkeypatch.setattr(config_cli, "activate_cli_runtime", forbidden)
    monkeypatch.setattr(CredentialsManager, "load_credentials", forbidden)
    monkeypatch.setattr(registry, "configured_model", forbidden)
    monkeypatch.setattr(plugins, "prepare_plugins", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    path = tmp_path / "config.yaml"
    source = mixed_trust.authored_model_dump()
    if not policy_enabled:
        source.pop("ai_policy")
    path.write_text(yaml.safe_dump(source), encoding="utf-8")
    result = CliRunner().invoke(app, ["config", "ai-policy", "--path", str(path), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["active"] is policy_enabled
    assert report["blocked_primary_count"] == (5 if policy_enabled else 0)
    assert report["entries"]


def test_audit_validate_and_startup_warn_without_rejecting(tmp_path: Path) -> None:
    """A valid mixed-policy configuration emits warnings, but excluded fallbacks are informational only."""
    paths = test_runtime_paths(tmp_path)
    path = _audit_config_path(tmp_path, primary_blocked=True)
    result = CliRunner().invoke(app, ["config", "validate", "--path", str(path)])
    assert result.exit_code == 0, result.output
    for text in ("Configuration is valid", "agents.mind", "is blocked", "phantom", "unclaimed", "excluded"):
        assert text in result.output
    with capture_logs() as logs:
        warn_about_config_risks(Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8"))), paths)
    warning = "\n".join(log["event"] for log in logs if log["log_level"] == "warning")
    info = "\n".join(log["event"] for log in logs if log["log_level"] == "info")
    for text in ("agents.mind", "phantom", "unclaimed"):
        assert text in warning
    assert "excluded" not in warning
    assert "router.model: fallback models.cloud excluded" in info
