"""AI policy schema, allowlist semantics, denial reporting, and offline audit."""

from __future__ import annotations

import json
import socket
from dataclasses import replace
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
    reset_reported_blocks,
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
from mindroom.embeddings.embedder_health import embedder_in_use
from mindroom.orchestration.config_warnings import warn_about_config_risks
from mindroom.providers import registry
from mindroom.reactive_triggers.models import (
    ReactiveTriggerRecord,
    RoomMessageSourceSpec,
    TriageSpec,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from mindroom.tool_system import plugins
from tests.conftest import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from mindroom.ai_policy_audit import AIPolicyAuditReport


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
    """Check every purpose under each operator workflow."""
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
    assert check_tags_allowed(local, purpose="chat", destination="test", tags=[]) is not None
    assert check_tags_allowed(mixed, purpose="chat", destination="test", tags=["untrusted", "zdr"]) is None


def test_replacement_hint_only_applies_to_replaced_default_tags() -> None:
    """Explain a replaced default only when it would allow this destination."""
    policy = AIPolicyConfig(default=["local"], purposes={"chat": ["zdr"]})
    with pytest.raises(AIPolicyError, match=r"purposes\.chat replaces default; include 'local'") as blocked:
        require_tags_allowed(policy, purpose="chat", destination="test", tags=["local"])
    assert blocked.value.allowed_tags == ("zdr",)
    unrelated = check_tags_allowed(policy, purpose="chat", destination="test", tags=["cloud"])
    assert unrelated is not None
    assert unrelated.hint is None


def test_block_reporting_resets_for_a_reloaded_policy() -> None:
    """An identical reload gets its own report, while a check without a runtime site stays quiet."""
    policy = AIPolicyConfig(default=["local"])
    reloaded = AIPolicyConfig.model_validate(policy.model_dump())
    assert policy == reloaded
    with capture_logs() as logs:
        assert check_tags_allowed(policy, purpose="chat", destination="models.test", tags=[])
        for snapshot in (policy, policy, reloaded):
            assert check_tags_allowed(
                snapshot,
                purpose="chat",
                destination="models.test",
                tags=[],
                site="model_fallback",
                consequence="excluded_fallback",
            )
        assert check_tags_allowed(reloaded, purpose="chat", destination="models.test", tags=[], site="model_provider")
        reset_reported_blocks()
        assert check_tags_allowed(reloaded, purpose="chat", destination="models.test", tags=[], site="model_provider")
    assert [(event["site"], event["consequence"]) for event in logs] == [
        ("model_fallback", "excluded_fallback"),
        ("model_fallback", "excluded_fallback"),
        ("model_provider", "refused"),
        ("model_provider", "refused"),
    ]


def test_worker_projection_preserves_policy_not_provider_secrets() -> None:
    """Ship trust rules to workers without sending provider settings."""
    config = Config.model_validate(
        {
            "ai_policy": {"default": ["local"], "tool_tags": {"file": ["local"]}},
            "models": {"default": {"provider": "openai", "id": "test", "api_key": "test-key"}},
        },
    )
    projected = worker_config_data(config.runtime_model_dump(), include_ai_policy=True)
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
                    "tools": ["gemini", "openai", "shell", "browser", "yfinance", "matrix_user"],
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
    entries = {row["site"]: row for row in report["entries"] if row["fallback_of"] is None}
    assert report["active"]
    assert report["by_purpose"]["chat"] == ["zdr"]
    assert report["by_tag"]["zdr"] == ["chat", "judgment", "rerank"]
    assert ("warning", "ai_policy tags matching no configured destination: phantom") in report["findings"]
    assert ("warning", "Destination tags not referenced by ai_policy: unclaimed") in report["findings"]
    assert report["blocked_primary_count"] == 6
    assert report["degraded_fallback_count"] > 0
    assert {entry["site"] for entry in entries.values() if entry["verdict"] == "BLOCK"} == {
        "agents.mind.cheap_model",
        "room_models.work.routing",
        "memory.llm",
        "calls.profiles.direct",
        "calls.profiles.live",
        "agents.mind.tools.openai",
    }
    assert "calls.profiles.unused" not in entries
    assert not any(site.startswith("judgments.") for site in entries)
    assert {
        "teams.helpers",
        "room_models.work",
        "room_thread_summary_models.work",
        "budgets.fallback_model",
        "router.model",
        "router.judgment",
        "agents.mind.participation",
        "agents.mind.mid_turn",
        "agents.mind.cold_cache",
        "agents.mind.contacts",
        "defaults.thread_summary_model",
        "agents.other.compaction.model",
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
    assert entries["memory.llm"]["destination"] == "ollama/default"
    assert entries["memory.llm"]["tags"] == []
    assert entries["memory.embedder"]["host"] == "http://embed.test"
    assert entries["router.judgment"]["destination"] == entries["agents.mind"]["destination"] == "models.default@high"
    first, second = (row for row in report["entries"] if row["fallback_of"] == "agents.mind")
    assert (first["destination"], first["tags"], first["host"], first["verdict"]) == (
        "models.onbox",
        ["local"],
        "http://127.0.0.1:11434",
        "EXCLUDED",
    )
    assert (second["destination"], second["verdict"]) == ("models.backup", "ALLOW")
    assert first["hint"] == "purposes.chat replaces default; include 'local' to allow both"
    assert "agents.mind.compaction.fallback_model" in {
        row["site"] for row in report["entries"] if row["fallback_of"] == "agents.mind.compaction.model"
    }
    assert "unresolved" in report["ungoverned_egress"]["plugins[0]"]
    assert report["ungoverned_egress"].keys() == {
        "mcp_servers.extra",
        "agents.mind.tools.shell",
        "agents.mind.tools.browser",
        "agents.mind.tools.yfinance",
        "plugins[0]",
    }


def test_audit_off_is_secret_free(mixed_trust: Config) -> None:
    """Policy off still inventories destinations without rendering userinfo, paths, query parameters, or keys."""
    report = audit_ai_policy(mixed_trust.model_copy(update={"ai_policy": None}))
    assert not report["active"]
    assert report["findings"] == []
    assert set(report["by_purpose"].values()) == {"any"}
    assert report["blocked_primary_count"] == report["degraded_fallback_count"] == 0
    assert all(entry["verdict"] == "ALLOW" for entry in report["entries"])
    entries = {row["site"]: row for row in report["entries"] if row["fallback_of"] is None}
    assert (entries["agents.mind"]["provider"], entries["agents.mind"]["host"]) == ("openai", "https://host:8443")
    assert entries["voice.stt"]["host"] == "https://[2001:db8::1]:8443"
    assert entries["memory.llm"]["host"] == "<provider default>"
    serialized = json.dumps(report)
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


def test_audit_manual_compaction_when_automatic_compaction_is_disabled() -> None:
    """Manual compaction can use explicit primary and fallback models while automatic compaction is off."""
    config = Config.model_validate(
        {
            "models": {
                name: {"provider": "openai", "id": name, "context_window": 100_000}
                for name in ("default", "summary", "backup")
            },
            "agents": {
                "mind": {
                    "display_name": "Mind",
                    "compaction": {"enabled": False, "model": "summary", "fallback_model": "backup"},
                },
            },
        },
    )
    destinations = {row["site"]: row["destination"] for row in audit_ai_policy(config)["entries"]}
    assert destinations["agents.mind.compaction.model"] == "models.summary"
    assert destinations["agents.mind.compaction.fallback_model"] == "models.backup"


def test_audit_ad_hoc_team_compaction_when_every_agent_overrides_it() -> None:
    """Ad hoc teams use defaults for compaction even when their members clear the fallback."""
    config = Config.model_validate(
        {
            "models": {
                name: {"provider": "openai", "id": name, "context_window": 100_000}
                for name in ("default", "member", "backup")
            },
            "defaults": {"compaction": {"fallback_model": "backup"}},
            "agents": {
                name: {"display_name": name, "model": "member", "compaction": {"fallback_model": None}}
                for name in ("mind", "guest")
            },
        },
    )
    destinations = {row["site"]: row["destination"] for row in audit_ai_policy(config)["entries"]}
    assert destinations["defaults.compaction.model"] == "models.default"
    assert destinations["defaults.compaction.fallback_model"] == "models.backup"
    solo = config.model_copy(update={"agents": {"mind": config.agents["mind"]}})
    assert not any(".compaction." in row["site"] for row in audit_ai_policy(solo)["entries"])


def test_audit_ai_tool_hosts_use_effective_overrides_without_secrets() -> None:
    """Audit inherited and per-agent endpoints without exposing userinfo, paths, or queries."""
    tool = "matrix_voice_message"
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test"}},
            "defaults": {"tools": [{tool: {"base_url": "https://user:pw@kokoro.internal:8880/v1?k=v"}}]},
            "agents": {
                "mind": {
                    "display_name": "Mind",
                    "tools": [tool, {"claude_agent": {"anthropic_base_url": "https://anthropic-gateway.test/v1"}}],
                },
                "guest": {"display_name": "Guest", "tools": [{tool: {"base_url": "https://other.test/speech"}}]},
            },
        },
    )
    hosts = {row["site"]: row["host"] for row in audit_ai_policy(config)["entries"] if row["purpose"] == "ai_tool"}
    assert hosts == {
        f"agents.mind.tools.{tool}": "https://kokoro.internal:8880",
        f"agents.guest.tools.{tool}": "https://other.test",
        "agents.mind.tools.claude_agent": "https://anthropic-gateway.test",
    }


def test_audit_reports_wildcards_and_dormant_tags(mixed_trust: Config) -> None:
    """An unrestricted purpose grants each tag; dormant configured destinations still count for tag diagnostics."""
    policy = AIPolicyConfig(default="any", purposes={"chat": ["dormant"]})
    config = mixed_trust.model_copy(update={"ai_policy": policy})
    dormant = config.calls.profiles["unused"]
    assert isinstance(dormant, RealtimeCallProfile)
    dormant.tags = ["dormant"]
    report = audit_ai_policy(config)
    assert report["by_purpose"]["chat"] == ["dormant"]
    assert report["by_tag"]["dormant"] == list(AI_PURPOSES)
    assert report["by_tag"]["local"] == [purpose for purpose in AI_PURPOSES if purpose != "chat"]
    assert not any("matching no configured destination" in text for _, text in report["findings"])
    assert ("warning", "Destination tags not referenced by ai_policy: local, unclaimed, zdr") in report["findings"]
    assert all(entry["site"] != "calls.profiles.unused" for entry in report["entries"])


def _audit_source(*, primary_blocked: bool = False) -> dict[str, Any]:
    return {
        "ai_policy": {"default": ["local", "phantom"]},
        "models": {
            "default": {"provider": "ollama", "id": "main", "tags": ["local"], "fallbacks": ["cloud"]},
            "cloud": {
                "provider": "ollama",
                "id": "cloud",
                "tags": ["unclaimed"],
                "fallbacks": ["backup"],
                "context_window": 100_000,
            },
            "backup": {"provider": "ollama", "id": "backup", "tags": ["local"]},
        },
        "agents": {
            "mind": {
                "display_name": "Mind",
                "model": "cloud" if primary_blocked else "default",
                "tools": ["shell"],
            },
        },
        "defaults": {"thread_summary_model": "backup"},
        "memory": "none",
    }


def _write_config(tmp_path: Path, source: dict[str, Any]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")
    return path


def _strict_report(path: Path, *, exit_code: int = 0, blocked_only: bool = False) -> AIPolicyAuditReport:
    args = ["config", "ai-policy", "-p", str(path), "--strict", "--json"]
    if blocked_only:
        args.append("--blocked-only")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == exit_code, result.output
    return json.loads(result.stdout)


def _primary_by_site(report: AIPolicyAuditReport) -> dict[str, dict[str, Any]]:
    return {row["site"]: row for row in report["entries"] if row["fallback_of"] is None}


def test_strict_ignores_dormant_reranker(tmp_path: Path) -> None:
    """An unused reranker contributes tag inventory but cannot fail strict mode."""
    source = _audit_source()
    source["reranker"] = {"provider": "cohere", "model": "test", "tags": ["reranker-only"]}
    source["ai_policy"]["purposes"] = {"rerank": []}
    source["ai_policy"]["default"].append("reranker-only")
    path = _write_config(tmp_path, source)
    report = _strict_report(path)
    assert all(row["site"] != "reranker" for row in report["entries"])
    assert not any("reranker-only" in text for _, text in report["findings"])

    source["knowledge_bases"] = {"docs": {"mode": "semantic"}}
    path = _write_config(tmp_path, source)
    primary = _primary_by_site(_strict_report(path, exit_code=1))
    assert primary["reranker"]["verdict"] == "BLOCK"


@pytest.mark.parametrize(
    ("overrides", "active"),
    [
        pytest.param({"memory": {"backend": "mem0"}}, False, id="mem0-only"),
        pytest.param({"knowledge_bases": {"docs": {"mode": "files"}}}, False, id="files-only"),
        pytest.param({"memory": {"backend": "file", "search": {"mode": "keyword"}}}, False, id="keyword-file-memory"),
        pytest.param(
            {"memory": {"backend": "file", "search": {"mode": "semantic", "rerank": True}}},
            True,
            id="file-memory-rerank",
        ),
        pytest.param(
            {"memory": {"backend": "file", "search": {"mode": "semantic"}}, "reranker": {"provider": "typesafe"}},
            True,
            id="file-memory-default-rerank",
        ),
        pytest.param(
            {
                "memory": {"backend": "file", "search": {"mode": "semantic", "rerank": False}},
            },
            True,
            id="file-memory-overlay-still-reranks",
        ),
    ],
)
def test_strict_counts_only_active_reranker_consumers(
    tmp_path: Path,
    overrides: dict[str, Any],
    active: bool,
) -> None:
    """Embedding or file-listing alone does not activate reranking."""
    source = _audit_source() | {"reranker": {"provider": "cohere", "model": "test"}} | overrides
    source["ai_policy"]["purposes"] = {"memory": "any", "embedding": "any", "rerank": []}
    report = _strict_report(_write_config(tmp_path, source), exit_code=int(active))
    rows = [row["verdict"] for row in report["entries"] if row["site"] == "reranker"]
    assert rows == (["BLOCK"] if active else [])


@pytest.mark.parametrize("has_judge", [False, True])
def test_audit_classifies_the_reply_model_as_a_participation_judgment_destination(
    tmp_path: Path,
    has_judge: bool,
) -> None:
    """A standalone reply-model check is primary; an external judge's optional fallback is not."""
    source = _audit_source()
    source["ai_policy"]["purposes"] = {"judgment": ["judge"]}
    source["agents"]["mind"]["participation"] = {}
    source["judgments"] = {"default": {"provider": "typesafe", "tags": ["judge"]}} if has_judge else {}

    report = _strict_report(_write_config(tmp_path, source), exit_code=int(not has_judge))

    [reply, *other] = [
        row
        for row in report["entries"]
        if row["site"].startswith("agents.mind.participation") and row["destination"] == "models.default"
    ]
    assert not other
    assert reply["purpose"] == "judgment"
    assert reply["verdict"] == ("EXCLUDED" if has_judge else "BLOCK")
    assert reply["fallback_of"] == ("agents.mind.participation" if has_judge else None)


@pytest.mark.parametrize("has_judge", [False, True])
def test_audit_checks_budget_fallback_for_adaptive_participation(tmp_path: Path, has_judge: bool) -> None:
    """The over-budget model needs judgment permission separately from chat permission."""
    source = _audit_source() | {"budgets": {"fallback_model": "cloud"}}
    source["agents"]["mind"]["participation"] = {}
    source["models"]["default"]["tags"].append("judge")
    source["models"]["cloud"]["tags"] = ["local"]
    source["ai_policy"]["purposes"] = {"judgment": ["judge"]}
    if has_judge:
        source["judgments"] = {"default": {"provider": "typesafe", "tags": ["judge"]}}

    report = _strict_report(_write_config(tmp_path, source), exit_code=int(not has_judge))

    [budget] = [
        row
        for row in report["entries"]
        if row["site"].startswith("agents.mind.participation")
        and row["site"].endswith(".budgets.fallback_model")
        and row["destination"] == "models.cloud"
    ]
    assert budget["purpose"] == "judgment"
    assert budget["verdict"] == ("EXCLUDED" if has_judge else "BLOCK")
    assert report["blocked_primary_count"] == int(not has_judge)


@pytest.mark.parametrize("has_judge", [False, True])
def test_audit_checks_room_model_overrides_for_adaptive_participation(tmp_path: Path, has_judge: bool) -> None:
    """The model used in the agent's room can be blocked for judgment even though chat and its default model are allowed."""
    source = _audit_source() | {"room_models": {"work": "cloud"}}
    source["agents"]["mind"].update(rooms=["#work:example.org"], participation={})
    source["models"]["default"]["tags"].append("judge")
    source["models"]["cloud"]["tags"] = ["local"]
    source["ai_policy"]["purposes"] = {"judgment": ["judge"]}
    if has_judge:
        source["judgments"] = {"default": {"provider": "typesafe", "tags": ["judge"]}}

    report = _strict_report(_write_config(tmp_path, source), exit_code=int(not has_judge))

    [room] = [
        row
        for row in report["entries"]
        if row["site"].endswith(".room_models.work") and row["destination"] == "models.cloud"
    ]
    assert (room["purpose"], room["destination"]) == ("judgment", "models.cloud")
    assert room["verdict"] == ("EXCLUDED" if has_judge else "BLOCK")
    assert report["blocked_primary_count"] == int(not has_judge)


@pytest.mark.parametrize(
    ("rooms", "override", "learning", "warns"),
    [
        (["lobby"], "!opaque:hs", {"enabled": True}, True),
        (["lobby", "!opaque:hs"], "!opaque:hs", {"enabled": True}, False),
        (["#work:hs"], "!opaque:hs", {"enabled": True}, True),
        (["!opaque:hs"], "#work:hs", {"enabled": True}, True),
        (["!opaque:hs"], "!different:hs", {"enabled": True}, False),
        (["lobby"], "!opaque:hs", {"enabled": True, "model": "default"}, False),
        (["lobby"], "!opaque:hs", {"enabled": False}, False),
    ],
)
def test_audit_warns_about_opaque_room_overrides_for_inherited_skill_reviews(
    rooms: list[str],
    override: str,
    learning: dict[str, object],
    warns: bool,
) -> None:
    """An offline audit cannot join opaque IDs to aliases or managed room names in either direction."""
    source = _audit_source() | {"room_models": {override: "cloud"}}
    source["agents"]["mind"].update(rooms=rooms, skill_learning=learning)
    report = audit_ai_policy(Config.model_validate(source))
    warnings = [(level, message) for level, message in report["findings"] if "opaque room IDs" in message]
    if warns:
        assert len(warnings) == 1
        [(level, message)] = warnings
        assert level == "warning"
        assert message.startswith("agents.mind.skill_learning:")
    else:
        assert warnings == []


@pytest.mark.parametrize("primary_blocked", [False, True])
def test_ai_policy_cli(tmp_path: Path, primary_blocked: bool) -> None:
    """Strict fails only on blocked primary calls; filters work in JSON and human mode."""
    path = _write_config(tmp_path, _audit_source(primary_blocked=primary_blocked))
    runner = CliRunner()
    args = ["config", "ai-policy", "-p", str(path), "--strict", "--blocked-only"]
    result = runner.invoke(app, [*args, "--json"])
    assert result.exit_code == int(primary_blocked), result.output
    report = json.loads(result.stdout)
    assert report["blocked_primary_count"] == int(primary_blocked)
    assert report["degraded_fallback_count"] == (1 if primary_blocked else 2)
    assert report["ungoverned_egress"]["agents.mind.tools.shell"] == "tool"
    assert {entry["site"] for entry in report["entries"]} == {"agents.mind", "router.model"}
    assert {row["verdict"] for row in report["entries"]} == ({"EXCLUDED", "BLOCK"} if primary_blocked else {"EXCLUDED"})
    if primary_blocked:
        full = runner.invoke(app, ["config", "ai-policy", "-p", str(path), "--json"])
        assert full.exit_code == 0, full.output
        assert [
            row["verdict"] for row in json.loads(full.stdout)["entries"] if row["fallback_of"] == "agents.mind"
        ] == [
            "UNREACHED",
        ]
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
    source = mixed_trust.authored_model_dump()
    source["personal_agents"] = {"pet": {"agent": {"display_name": "Pet", "memory_backend": "none"}}}
    source["calls"]["agents"]["pet"] = "unused"
    if not policy_enabled:
        source.pop("ai_policy")
    path = _write_config(tmp_path, source)
    result = CliRunner().invoke(app, ["config", "ai-policy", "--path", str(path), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["active"] is policy_enabled
    assert report["blocked_primary_count"] == (7 if policy_enabled else 0)
    (template_call,) = [row for row in report["entries"] if row["site"] == "calls.profiles.unused"]
    assert template_call["verdict"] == ("BLOCK" if policy_enabled else "ALLOW")


@pytest.mark.parametrize(
    ("agent_name", "template_name", "profile", "expected_status"),
    [
        ("pet_bob", "assistant_{username}_voice", "other", 0),
        ("assistant_bob_voice", "assistant_{username}_voice", "other", 0),
        ("pet_bob", "assistant_{username}_voice", "missing", 1),
        ("pet_bob", None, "invalid", 1),
        ("other", None, "other", 0),
    ],
)
def test_cli_audits_explicit_personal_call_assignments_without_roster(
    tmp_path: Path,
    agent_name: str,
    template_name: str | None,
    profile: str,
    expected_status: int,
) -> None:
    """The roster may retain old names, but every assigned profile must still validate."""
    source = _audit_source()
    source["personal_agents"] = {
        "pet": {"name": template_name, "agent": {"display_name": "Pet", "compaction": {"enabled": False}}},
    }
    source["calls"] = {
        "enabled": True,
        "agents": {"pet": "template", agent_name: profile},
        "profiles": {
            name: {
                "backend": "realtime",
                "voice": "cedar",
                "model": name,
                "credentials_service": "openai",
                "tags": ["local"],
            }
            for name in ("template", "other")
        },
    }
    if profile == "invalid":
        source["calls"]["profiles"][profile] = {
            **source["calls"]["profiles"]["other"],
            "backend": "live",
            "agent_model": "unknown_model",
        }
    path = _write_config(tmp_path, source)

    result = CliRunner().invoke(app, ["config", "ai-policy", "-p", str(path), "--strict", "--json"])
    assert result.exit_code == expected_status, result.output
    if expected_status:
        assert "Could not load the config source" in result.output
    else:
        report = json.loads(result.stdout)
        assert ["warning", f"calls.agents: roster not loaded; unverified instances: {agent_name}"] in report["findings"]
        assert {
            (row["site"], row["destination"], row["verdict"]) for row in report["entries"] if row["purpose"] == "speech"
        } == {("calls.profiles.template", "template", "ALLOW"), ("calls.profiles.other", "other", "ALLOW")}


def test_audit_validate_and_startup_warn_without_rejecting(tmp_path: Path) -> None:
    """A valid mixed-policy configuration emits warnings, but excluded fallbacks are informational only."""
    paths = test_runtime_paths(tmp_path)
    path = _write_config(tmp_path, _audit_source(primary_blocked=True))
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


def test_audit_openai_only_reports_endpoints_its_builder_uses() -> None:
    """ModelConfig.host is not a base URL for the OpenAI-family model builder."""
    config = Config.model_validate(
        {
            "models": {
                "default": {"provider": "openai", "id": "test", "host": "http://never-used.test:8765"},
                "top": {"provider": "openai", "id": "test", "extra_kwargs": {"base_url": "https://top.test/v1"}},
                "nested": {
                    "provider": "openai",
                    "id": "test",
                    "extra_kwargs": {
                        "base_url": "https://top.test/v1",
                        "client_params": {"base_url": "https://nested.test/v1"},
                    },
                },
            },
            "agents": {name: {"display_name": name, "model": name} for name in ("default", "top", "nested")},
        },
    )
    hosts = {row["site"]: row["host"] for row in audit_ai_policy(config)["entries"]}
    assert hosts["agents.default"] == "<provider default>"
    assert hosts["agents.top"] == "https://top.test"
    assert hosts["agents.nested"] == "https://nested.test"


def test_strict_includes_implicit_active_helpers_and_authored_personal_agents(tmp_path: Path) -> None:
    """Allowed chat alone must not hide blocked helpers, a team's own compaction or an empty roster's template."""
    path = _write_config(
        tmp_path,
        {
            "ai_policy": {"default": ["chat"], "purposes": {"summary": ["private"], "memory": ["private"]}},
            "models": {
                "default": {"provider": "ollama", "id": "test", "tags": ["chat"], "context_window": 100_000},
                "author": {"provider": "ollama", "id": "test", "tags": ["chat"], "context_window": 100_000},
                "external": {"provider": "openai", "id": "test", "context_window": 100_000},
            },
            "agents": {
                "mind": {
                    "display_name": "Mind",
                    "model": "author",
                    "cheap_model": "external",
                    "cold_cache": {"enabled": False},
                    "rooms": ["work"],
                    "tools": ["memory", "react"],
                    "listen": {"rooms": ["work"], "model": "external"},
                },
                "guest": {"display_name": "Guest", "memory_backend": "none"},
            },
            "teams": {
                "helpers": {
                    "display_name": "Helpers",
                    "role": "Help",
                    "agents": ["mind", "guest"],
                    "compaction": {"model": "external"},
                },
            },
            "personal_agents": {
                "pet": {
                    "agent": {"display_name": "Pet", "model": "external", "memory_backend": "none"},
                    "users": {"@alice:example.org": {"model": "default"}},
                },
            },
            "rooms": {"work": {}},
            "defaults": {"automations": [{"name": "dreaming", "model": "external"}]},
            "memory": {"backend": "file", "search": {"mode": "keyword"}, "auto_flush": {"enabled": True}},
        },
    )
    entries = _primary_by_site(_strict_report(path, exit_code=1))
    assert {site for site, entry in entries.items() if entry["verdict"] == "BLOCK"} == {
        "defaults.thread_summary_model",
        "topic_generator",
        "agents.mind.memory.auto_flush",
        "agents.mind.listen.model",
        "agents.mind.automations.dreaming.model",
        "memory.llm",
        "memory.embedder",
        "teams.helpers.compaction.model",
        "personal_agents.pet.agent",
    }
    assert "agents.mind.cheap_model" not in entries
    assert entries["agents.mind.memory.auto_flush"]["destination"] == "models.author"
    assert entries["defaults.thread_summary_model"]["destination"] == "models.default"
    assert entries["personal_agents.pet.users[@alice:example.org]"]["verdict"] == "ALLOW"


@pytest.mark.parametrize(
    ("first_room", "second_room", "override", "model"),
    [
        ("!alpha:s", "!beta:s", "!beta:s", None),
        ("!work:s", "!work:t", "!work:t", None),
        ("!work:s", "!work:s", "!work:t", "default"),
        ("work", "#work:example.org", "work", "backup"),
        ("work", "work", "!work:s", "backup"),
        ("!work:s", "!work:s", "work", "backup"),
        ("!work:s", "work", "!work:t", "default"),
    ],
)
def test_strict_audits_the_implicit_thread_responder_judgment(
    tmp_path: Path,
    first_room: str,
    second_room: str,
    override: str,
    model: str | None,
) -> None:
    """Only shared rooms judge responses, using their room override instead of the router default where present."""
    source = _audit_source()
    source["ai_policy"]["purposes"] = {"judgment": []}
    source["agents"]["mind"]["rooms"] = [first_room]
    source["agents"]["buddy"] = {"display_name": "Buddy", "rooms": [second_room]}
    source["room_models"] = {override: "backup"}
    path = _write_config(tmp_path, source)

    primary = _primary_by_site(_strict_report(path, exit_code=int(model is not None)))
    assert primary["router.model"]["verdict"] == "ALLOW"
    blocked = {(site, row["purpose"], row["destination"]) for site, row in primary.items() if row["verdict"] == "BLOCK"}
    site = f"room_models.{override}.judgment" if model == "backup" else "router.judgment"
    assert blocked == ({(site, "judgment", f"models.{model}")} if model is not None else set())


@pytest.mark.parametrize(
    ("room", "override", "unrelated", "review_model"),
    [
        ("!alpha:s", "!alpha:s", "!beta:s", None),
        ("work", "!work:s", "!beta:s", None),
        ("!work:s", "work", "!work:t", None),
        ("work", "#work:example.org", "unrelated", None),
        ("work", "#work:example.org", "unrelated", "default"),
    ],
)
def test_strict_skill_review_can_inherit_its_rooms_model(
    tmp_path: Path,
    room: str,
    override: str,
    unrelated: str,
    review_model: str | None,
) -> None:
    """A chat-allowed room override still needs memory trust unless review pins its own model."""
    path = _write_config(
        tmp_path,
        {
            "ai_policy": {"default": ["local", "cloud"], "purposes": {"memory": ["local"]}},
            "models": {
                "default": {"provider": "ollama", "id": "chat", "tags": ["local"]},
                "cloud": {"provider": "openai", "id": "chat", "tags": ["cloud"]},
            },
            "agents": {
                "mind": {
                    "display_name": "Mind",
                    "rooms": [room],
                    "skill_learning": {"enabled": True, "model": review_model},
                },
                "solo": {"display_name": "Solo", "skill_learning": {"enabled": True}},
            },
            "room_models": {override: "cloud", unrelated: "cloud"},
            "memory": "none",
        },
    )
    blocked = _strict_report(path, exit_code=int(review_model is None), blocked_only=True)["entries"]
    expected = (
        {(f"agents.mind.skill_learning.room_models.{override}", "memory", "models.cloud")}
        if review_model is None
        else set()
    )
    assert {(row["site"], row["purpose"], row["destination"]) for row in blocked} == expected


@pytest.mark.parametrize(
    ("cold_cache", "review_model", "blocked"),
    [
        (True, None, {"cheap_model", "budgets.fallback_model"}),
        (False, None, {"budgets.fallback_model"}),
        (True, "default", set()),
    ],
)
def test_strict_skill_review_can_inherit_cheap_or_budget_model(
    tmp_path: Path,
    cold_cache: bool,
    review_model: str | None,
    blocked: set[str],
) -> None:
    """A captured response can use either substitute, even when the agent's primary model is memory-allowed."""
    source = _audit_source()
    source["ai_policy"] = {"default": "any", "purposes": {"memory": ["local"]}}
    source["models"]["default"]["context_window"] = 100_000
    source["models"]["budget"] = {"provider": "ollama", "id": "budget"}
    source["budgets"] = {"fallback_model": "budget"}
    source["agents"]["mind"].update(
        cheap_model="cloud",
        cold_cache={"enabled": cold_cache},
        skill_learning={"enabled": True, "model": review_model},
    )
    path = _write_config(tmp_path, source)

    entries = _strict_report(path, exit_code=int(bool(blocked)))["entries"]
    assert {row["site"] for row in entries if row["verdict"] == "BLOCK"} == {
        f"agents.mind.skill_learning.{site}" for site in blocked
    }


@pytest.mark.parametrize(
    ("backend", "private_knowledge", "blocked"),
    [("none", False, set()), ("none", True, {"memory.embedder"}), (None, False, {"memory.embedder", "memory.llm"})],
)
def test_strict_memory_respects_effective_backend_and_private_knowledge(
    tmp_path: Path,
    backend: str | None,
    private_knowledge: bool,
    blocked: set[str],
) -> None:
    """Private semantic knowledge embeds even with memory off; only active Mem0 backends run its extractor."""
    source = _audit_source()
    source["memory"] = {"backend": "mem0"}
    source["agents"]["mind"].update(
        memory_backend=backend,
        private={"per": "user", "knowledge": {"path": "notes", "enabled": private_knowledge}},
    )
    path = _write_config(tmp_path, source)

    assert embedder_in_use(Config.model_validate(source)) is ("memory.embedder" in blocked)
    entries = _strict_report(path, exit_code=int(bool(blocked)))["entries"]
    assert {row["site"] for row in entries if row["verdict"] == "BLOCK"} == blocked


@pytest.mark.parametrize("has_plugin", [False, True])
def test_audit_counts_possible_plugin_and_avatar_tags(has_plugin: bool) -> None:
    """Offline audit cannot rule out a plugin-provided AI toolkit, but an ordinary built-in is not an AI destination."""
    config = Config.model_validate(
        {
            "ai_policy": {
                "default": ["image", "plugin", "ordinary"],
                "tool_tags": {"avatar_generation": ["image"], "plugin_ai": ["plugin"], "filesystem": ["ordinary"]},
            },
            "plugins": [{"path": "./local-plugin.py"}] if has_plugin else [],
            "memory": "none",
        },
    )
    unused = "ordinary" if has_plugin else "ordinary, plugin"
    assert audit_ai_policy(config)["findings"] == [
        ("warning", f"ai_policy tags matching no configured destination: {unused}"),
    ]


def test_strict_only_counts_judgments_used_by_persisted_active_triage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A catalog-only judgment grants tag inventory, but a real active rule makes it a strict audit site."""
    paths = test_runtime_paths(tmp_path)
    assert paths.control_state_root is not None
    monkeypatch.setenv("MINDROOM_CONTROL_STATE_PATH", str(paths.control_state_root))
    path = _write_config(
        tmp_path,
        {
            "ai_policy": {"default": ["local", "external"], "purposes": {"judgment": []}},
            "models": {"default": {"provider": "ollama", "id": "test", "tags": ["local"]}},
            "agents": {"mind": {"display_name": "Mind"}},
            "judgments": {"cheap": {"provider": "typesafe", "tags": ["external"]}},
            "memory": "none",
        },
    )
    before_report = _strict_report(path)
    assert "external" in before_report["by_tag"]
    assert not any("matching no configured destination" in text for _, text in before_report["findings"])
    assert not paths.control_state_root.exists()

    store = ReactiveTriggerStore(paths)
    room = "!test:example.org"
    rule = ReactiveTriggerRecord(
        trigger_id="watch",
        owner_user_id="@test:example.org",
        created_at=1,
        updated_at=1,
        source=RoomMessageSourceSpec(room_id=room),
        target=TriggerTargetSpec(agent="mind", room_id=room, prompt="Check the watch"),
        triage=TriageSpec(instructions="Check the condition", judgment="cheap"),
    )
    store.create_trigger(rule)
    blocked = [e for e in _strict_report(path, exit_code=1)["entries"] if e["verdict"] == "BLOCK"]
    assert [(e["site"], e["purpose"], e["provider"]) for e in blocked] == [
        ("reactive_triggers.watch.triage", "judgment", "typesafe"),
    ]


@pytest.mark.parametrize("storage_from_env", [False, True])
@pytest.mark.parametrize("state_source", ["cli", "process_env"])
def test_offline_audit_warns_about_dotenv_path_and_accepts_explicit_state_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    storage_from_env: bool,
    state_source: str,
) -> None:
    """The audit skips .env but accepts config-relative state paths from a flag or the process snapshot."""
    monkeypatch.delenv("MINDROOM_CONTROL_STATE_PATH", raising=False)
    if storage_from_env:
        monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / "env-storage"))
    else:
        monkeypatch.delenv("MINDROOM_STORAGE_PATH", raising=False)
    (tmp_path / ".env").write_text("MINDROOM_CONTROL_STATE_PATH=custom-state\n", encoding="utf-8")
    state_path = tmp_path / "custom-state"
    paths = replace(test_runtime_paths(tmp_path), control_state_root=state_path)
    room = "!test:example.org"
    ReactiveTriggerStore(paths).create_trigger(
        ReactiveTriggerRecord(
            trigger_id="watch",
            owner_user_id="@test:example.org",
            created_at=1,
            updated_at=1,
            source=RoomMessageSourceSpec(room_id=room),
            target=TriggerTargetSpec(agent="mind", room_id=room, prompt="Check the watch"),
            triage=TriageSpec(instructions="Check the condition", judgment="cheap"),
        ),
    )
    source = _audit_source() | {"judgments": {"cheap": {"provider": "typesafe", "tags": ["local"]}}}
    path = _write_config(tmp_path, source)
    runner = CliRunner()
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(path))
    args = ["config", "ai-policy", "--json"]

    implicit = runner.invoke(app, args)
    if state_source == "cli":
        explicit = runner.invoke(app, [*args, "--control-state-path", "custom-state"])
    else:
        monkeypatch.setenv("MINDROOM_CONTROL_STATE_PATH", "custom-state")
        explicit = runner.invoke(app, args)

    assert implicit.exit_code == explicit.exit_code == 0
    implicit_report, explicit_report = (json.loads(result.stdout) for result in (implicit, explicit))
    finding = next(
        message for level, message in implicit_report["findings"] if level == "warning" and ".env" in message
    )
    assert "--control-state-path" in finding
    assert not any(".env" in message for _, message in explicit_report["findings"])
    site = "reactive_triggers.watch.triage"
    assert site not in _primary_by_site(implicit_report)
    assert _primary_by_site(explicit_report)[site]["verdict"] == "ALLOW"
