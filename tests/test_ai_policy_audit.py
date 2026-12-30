"""Offline AI policy audit inventory and CLI behavior."""

from __future__ import annotations

import json
import socket
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import yaml
from structlog.testing import capture_logs
from typer.testing import CliRunner

from mindroom.ai_policy import AIPolicyError
from mindroom.ai_policy_audit import audit_ai_policy
from mindroom.call_transcripts.notes import _notes_model
from mindroom.cli import config as config_cli
from mindroom.cli.main import app
from mindroom.config import judgment_resolution as judgments
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AI_PURPOSES, AIPolicyConfig
from mindroom.config.calls import RealtimeCallProfile
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.config.personal_agents import PersonalAgentRoster, PersonalAgentRosterEntry
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.config.voice import SpeechServiceConfig
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.credentials.manager import CredentialsManager
from mindroom.embeddings.embedder_health import embedder_in_use
from mindroom.knowledge import utils as knowledge_utils
from mindroom.knowledge.file_memory_knowledge import resolve_agent_file_memory_knowledge
from mindroom.knowledge.utils import _agent_knowledge_base_ids, _resolve_agent_knowledge_access
from mindroom.matrix_rtc.call_backends import resolve_voice_backend
from mindroom.orchestration.config_warnings import warn_about_config_risks
from mindroom.origins import normalized_origin
from mindroom.providers import registry
from mindroom.providers.anthropic.messages import build_provider as build_claude
from mindroom.providers.gemini.adapter import build_provider as build_gemini
from mindroom.providers.openai.build import build_provider as build_openai
from mindroom.reactive_triggers.models import (
    ReactiveTriggerRecord,
    RoomMessageSourceSpec,
    TriageSpec,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from mindroom.skill_learning.reviewer import editor_model_name
from mindroom.tool_system import plugins
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.declarations import _BUILTIN_AI_SERVICE_TOOLS
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.turn_model import (
    ModelScope,
    TurnBudget,
    resolve_inherited_model,
    resolve_team_turn_models,
    resolve_turn_model,
)
from mindroom.voice.handler import require_voice_message_stt_allowed, resolve_stt_connection
from tests.fakes.knowledge import published_index_lookup
from tests.providers.openai_family_support import provider_runtime
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from mindroom.ai_policy_audit import AIPolicyAuditReport
    from mindroom.constants import RuntimePaths
    from mindroom.knowledge.registry import PublishedIndexResolution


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
                    "compaction": {"model": "default"},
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
            "defaults": {
                "thread_summary_model": "onbox",
                "composer_edit_model": "default@high",
                "compaction": {"enabled": True, "model": "default"},
            },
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


def test_offline_plugin_team_does_not_invent_mem0_destinations() -> None:
    """A missing personal agent is not an inheriting Mem0 agent."""
    config = Config.model_validate(
        {
            "agents": {"writer": {"display_name": "Writer", "memory_backend": "plugin:notes"}},
            "personal_agents": {"pet": {"agent": {"display_name": "Pet", "memory_backend": "plugin:notes"}}},
            "teams": {"research": {"display_name": "R", "role": "Help", "agents": ["writer", "pet_a"]}},
        },
        context={"allow_unexpanded_personal_agents": True},
    )
    assert not embedder_in_use(config)
    sites = _primary_by_site(audit_ai_policy(config))
    assert {"memory.embedder", "memory.llm", "memory.auto_flush.extractor.model"}.isdisjoint(sites)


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
    assert entries["defaults.composer_edit_model"]["destination"] == "models.default@high"
    assert entries["defaults.composer_edit_model"]["purpose"] == "chat"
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
        "agents.mind.calls.profiles.cascade.model",
        "agents.voice.calls.profiles.live.agent_model",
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
    assert [
        row["destination"] for row in report["entries"] if row["fallback_of"] == "agents.mind.compaction.model"
    ] == [
        "models.onbox",
        "models.default@high",
    ]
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
                    "compaction": {"enabled": False, "model": "summary"},
                },
            },
        },
    )
    config.models["summary"].fallbacks = ["backup"]
    assert [
        row["destination"]
        for row in audit_ai_policy(config)["entries"]
        if row["site"] == "agents.mind.compaction.model"
    ] == ["models.summary", "models.backup", "models.default"]


def test_audit_compaction_omits_fallbacks_without_a_usable_summary_budget() -> None:
    """Neither a missing window nor one below the retry floor creates a degraded compaction route."""
    config = Config.model_validate(
        {
            "ai_policy": {"default": ["local"]},
            "models": {
                "default": {"provider": "openai", "id": "reply", "context_window": 4000, "tags": ["local"]},
                "summary": {
                    "provider": "openai",
                    "id": "summary",
                    "context_window": 100_000,
                    "tags": ["local"],
                    "fallbacks": ["unknown", "tiny", "backup"],
                },
                "unknown": {"provider": "openai", "id": "unknown", "tags": ["cloud"]},
                "tiny": {"provider": "openai", "id": "tiny", "context_window": 4000, "tags": ["cloud"]},
                "backup": {"provider": "openai", "id": "backup", "context_window": 100_000, "tags": ["local"]},
            },
            "agents": {"mind": {"display_name": "Mind", "compaction": {"model": "summary", "reserve_tokens": 500}}},
        },
    )
    report = audit_ai_policy(config)
    assert [
        (row["destination"], row["verdict"])
        for row in report["entries"]
        if row["site"] == "agents.mind.compaction.model"
    ] == [("models.summary", "ALLOW"), ("models.backup", "ALLOW")]
    assert report["degraded_fallback_count"] == 0


@pytest.mark.parametrize(
    ("summary", "active", "authored_fallback"),
    [("summary@high", "reply", "reply@high"), ("summary", "reply@high", "reply")],
)
def test_audit_compaction_deduplicates_implicit_fallback_at_default_reasoning_level(
    summary: str,
    active: str,
    authored_fallback: str,
) -> None:
    """The authored fallback already represents the reply route at the same reasoning level."""
    config = Config.model_validate(
        {
            "models": {
                "summary": {
                    "provider": "openai",
                    "id": "summary",
                    "context_window": 100_000,
                    "reasoning": {"levels": ["high"], "default": "high"},
                    "fallbacks": ["reply"],
                },
                "reply": {
                    "provider": "openai",
                    "id": "reply",
                    "context_window": 100_000,
                    "reasoning": {"levels": ["low", "high"], "default": "high"},
                },
            },
            "agents": {"mind": {"display_name": "Mind", "model": active, "compaction": {"model": summary}}},
        },
    )
    assert [
        row["destination"]
        for row in audit_ai_policy(config)["entries"]
        if row["site"] == "agents.mind.compaction.model"
    ] == [f"models.{summary}", f"models.{authored_fallback}"]


def test_audit_ad_hoc_team_compaction_when_every_agent_overrides_it() -> None:
    """Ad hoc teams use defaults for compaction even when their members clear the summary model."""
    config = Config.model_validate(
        {
            "models": {
                name: {"provider": "openai", "id": name, "context_window": 100_000}
                for name in ("default", "member", "backup")
            },
            "defaults": {"compaction": {"model": "backup"}},
            "agents": {
                name: {"display_name": name, "model": "member", "compaction": {"model": None}}
                for name in ("mind", "guest")
            },
        },
    )
    assert [
        row["destination"] for row in audit_ai_policy(config)["entries"] if row["site"] == "defaults.compaction.model"
    ] == ["models.backup", "models.default"]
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


@pytest.mark.parametrize("personal", [False, True], ids=["agent", "template"])
@pytest.mark.parametrize("grant", [None, "workflow", "delegate"], ids=["no-grant", "workflow", "delegate"])
def test_strict_checks_subagent_models_only_with_a_grant(
    tmp_path: Path,
    personal: bool,
    grant: str | None,
) -> None:
    """Strict audit checks each offered model only when the owner can use delegation or workflows."""
    source = _audit_source()
    source.pop("ai_policy")
    agent: dict[str, object] = {
        "display_name": "Mind",
        "allow_ai_tags": ["local"],
        "default_subagent_model": "cloud",
        "allowed_subagent_models": ["default", "cloud"],
    }
    if grant == "workflow":
        agent["tools"] = ["workflow"]
    elif grant == "delegate":
        agent["delegate_to"] = ["pet" if personal else "mind"]
    if personal:
        source.pop("agents")
        source["personal_agents"] = {"pet": {"agent": agent}}
    else:
        source["agents"] = {"mind": agent}
    site = "personal_agents.pet.agent" if personal else "agents.mind"

    blocked = int(grant is not None)
    report = _strict_report(_write_config(tmp_path, source), exit_code=blocked)
    assert report["blocked_primary_count"] == 2 * blocked
    primary = _primary_by_site(report)
    assert primary[site]["verdict"] == "ALLOW"
    default = primary.get(f"{site}.default_subagent_model")
    denied = primary.get(f"{site}.allowed_subagent_models.cloud")
    local = primary.get(f"{site}.allowed_subagent_models.default")
    if grant is None:
        assert default is denied is local is None
    else:
        for row in (default, denied):
            assert row is not None
            assert (row["purpose"], row["destination"], row["verdict"]) == ("chat", "models.cloud", "BLOCK")
        assert local is not None
        assert local["verdict"] == "ALLOW"


@pytest.mark.parametrize("case", ["narrowing", "mixed", "disjoint", "personal"])
def test_strict_audits_subagent_allowlists_under_target_zones(tmp_path: Path, case: str) -> None:
    """Only routes that can use the caller's zone alone receive an unqualified allowlist row."""
    source = _audit_source()
    source.pop("ai_policy")
    source["models"]["cloud"]["tags"] = ["cloud"]
    alias = "default" if case == "disjoint" else "cloud"
    caller = {"display_name": "Leader", "delegate_to": ["worker"], "allowed_subagent_models": [alias]}
    worker = {"display_name": "Worker", "allow_ai_tags": ["local"]}
    source["agents"] = {"worker": worker}
    if case == "disjoint":
        caller["allow_ai_tags"] = ["local"]
        worker.update(model="cloud", allow_ai_tags=["cloud"])
        source["models"]["backup"]["tags"] = ["local", "cloud"]  # Both agents can still use the summary model.
    if case == "mixed":
        caller["delegate_to"] = ["open_worker", "worker"]
        source["agents"]["open_worker"] = {"display_name": "Open Worker"}
    if case == "personal":
        source["personal_agents"] = {"pet": {"agent": caller}}
        site = "personal_agents.pet.agent"
    else:
        source["agents"]["leader"] = caller
        site = "agents.leader"

    report = _strict_report(_write_config(tmp_path, source), exit_code=1)
    primary = _primary_by_site(report)
    assert report["blocked_primary_count"] == 1
    rows = {key: row["verdict"] for key, row in primary.items() if ".allowed_subagent_models." in key}
    expected = {f"{site}.delegate_to.worker.allowed_subagent_models.{alias}": "BLOCK"}
    if case == "mixed":
        expected[f"{site}.allowed_subagent_models.cloud"] = "ALLOW"
    assert rows == expected


def test_strict_audits_another_agents_subagent_under_its_wider_zone(tmp_path: Path) -> None:
    """A model the caller's zone refuses stays usable by another agent's subagent whose own zone allows it."""
    source = _audit_source()
    source.pop("ai_policy")
    source["models"]["cloud"]["tags"] = ["cloud"]
    source["agents"] = {
        "leader": {
            "display_name": "Leader",
            "allow_ai_tags": ["local"],
            "delegate_to": ["leader", "worker"],
            "allowed_subagent_models": ["default", "cloud"],
        },
        "worker": {"display_name": "Worker"},
    }

    report = _strict_report(_write_config(tmp_path, source), exit_code=1)
    primary = _primary_by_site(report)
    rows = {key: row["verdict"] for key, row in primary.items() if ".allowed_subagent_models." in key}
    assert report["blocked_primary_count"] == 1
    assert rows == {
        "agents.leader.allowed_subagent_models.default": "ALLOW",
        "agents.leader.allowed_subagent_models.cloud": "BLOCK",
        "agents.leader.delegate_to.worker.allowed_subagent_models.default": "ALLOW",
        "agents.leader.delegate_to.worker.allowed_subagent_models.cloud": "ALLOW",
    }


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


def test_strict_checks_cold_cache_model_for_adaptive_participation(tmp_path: Path) -> None:
    """An allowed cold-cache judge can select a chat model that is not allowed to judge participation."""
    source = _audit_source()
    source["models"]["default"]["context_window"] = 100_000
    source["models"]["default"]["tags"].append("judge")
    source["models"]["cloud"]["tags"] = ["local"]
    source["ai_policy"]["purposes"] = {"judgment": ["judge"]}
    source["judgments"] = {"cache": {"provider": "typesafe", "tags": ["judge"]}}
    source["agents"]["mind"].update(cheap_model="cloud", cold_cache={"judgment": "cache"}, participation={})

    report = _strict_report(_write_config(tmp_path, source), exit_code=1)

    primary = _primary_by_site(report)
    assert primary["agents.mind.cold_cache"]["verdict"] == "ALLOW"
    assert primary["agents.mind.cheap_model"]["verdict"] == "ALLOW"
    blocked = primary["agents.mind.participation.cheap_model"]
    assert (blocked["purpose"], blocked["destination"], blocked["verdict"]) == ("judgment", "models.cloud", "BLOCK")
    assert report["blocked_primary_count"] == 1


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


@pytest.mark.parametrize("explicit_model", [False, True])
def test_audit_manual_skill_compaction_model_when_learning_is_disabled(explicit_model: bool) -> None:
    """Manual skill compaction uses the explicit memory model even when automatic learning is off."""
    source = _audit_source(primary_blocked=True)
    source["ai_policy"] = {"default": "any", "purposes": {"memory": ["local"]}}
    source["room_models"] = {"lobby": "cloud"}
    learning = {"enabled": False, "model": "cloud"} if explicit_model else {"enabled": False}
    source["agents"]["mind"].update(rooms=["lobby"], skill_learning=learning)

    blocked = [row for row in audit_ai_policy(Config.model_validate(source))["entries"] if row["verdict"] == "BLOCK"]
    expected = [("agents.mind.skill_learning.model", "memory", "models.cloud")] if explicit_model else []
    assert [(row["site"], row["purpose"], row["destination"]) for row in blocked] == expected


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
    assert report["degraded_fallback_count"] == (2 if primary_blocked else 3)
    assert report["ungoverned_egress"]["agents.mind.tools.shell"] == "tool"
    assert {entry["site"] for entry in report["entries"]} == {
        "agents.mind",
        "router.model",
        "defaults.composer_edit_model",
    }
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


def test_strict_skill_review_does_not_inherit_cheap_or_budget_model(tmp_path: Path) -> None:
    """Chat-only fallback destinations are not memory readers, even if both are configured."""
    source = _audit_source()
    source["ai_policy"] = {"default": "any", "purposes": {"memory": ["local"]}}
    source["models"]["default"]["context_window"] = 100_000
    source["models"]["budget"] = {"provider": "ollama", "id": "budget"}
    source["budgets"] = {"fallback_model": "budget"}
    source["agents"]["mind"].update(
        cheap_model="cloud",
        cold_cache={},
        skill_learning={"enabled": True},
    )
    assert all(row["verdict"] != "BLOCK" for row in _strict_report(_write_config(tmp_path, source))["entries"])


@pytest.mark.parametrize(
    ("backend", "private_knowledge", "blocked"),
    [
        ("none", False, set()),
        ("none", True, {"memory.embedder", "reranker"}),
        (None, False, {"memory.embedder", "memory.llm"}),
    ],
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
    source["reranker"] = {"provider": "cohere", "model": "test"}
    source["agents"]["mind"].update(
        memory_backend=backend,
        private={"per": "user", "knowledge": {"path": "notes", "enabled": private_knowledge}},
    )
    path = _write_config(tmp_path, source)

    assert embedder_in_use(Config.model_validate(source)) is ("memory.embedder" in blocked)
    entries = _strict_report(path, exit_code=int(bool(blocked)))["entries"]
    assert {row["site"] for row in entries if row["verdict"] == "BLOCK"} == blocked


@pytest.mark.parametrize("enabled", [False, True], ids=["recall-off", "recall-on"])
@pytest.mark.parametrize("backend", ["none", "file"], ids=["memory-off", "semantic-memory"])
def test_strict_counts_recall_embedder_once(tmp_path: Path, enabled: bool, backend: str) -> None:
    """Recall can use the embedder independently of semantic memory without duplicating its audit row."""
    source = _audit_source()
    source["recall"] = {"enabled": enabled}
    source["memory"] = {
        "backend": backend,
        "search": {"mode": "semantic"},
        "embedder": {"provider": "openai", "config": {"model": "fixture", "host": "https://embed.example/v1"}},
    }
    source["ai_policy"]["purposes"] = {"embedding": []}
    blocked = enabled or backend == "file"
    report = _strict_report(_write_config(tmp_path, source), exit_code=int(blocked))
    rows = [(row["purpose"], row["verdict"]) for row in report["entries"] if row["site"] == "memory.embedder"]
    assert rows == ([("embedding", "BLOCK")] if blocked else [])
    assert report["blocked_primary_count"] == int(blocked)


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


def _triage_record(
    judgment: str | None,
    room: str = "!test:example.org",
    *,
    trigger_id: str = "watch",
    agent: str = "mind",
) -> ReactiveTriggerRecord:
    return ReactiveTriggerRecord(
        trigger_id=trigger_id,
        owner_user_id="@test:example.org",
        created_at=1,
        updated_at=1,
        source=RoomMessageSourceSpec(room_id=room),
        target=TriggerTargetSpec(agent=agent, room_id=room, prompt="Check the watch"),
        triage=TriageSpec(instructions="Check the condition", judgment=judgment),
    )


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

    ReactiveTriggerStore(paths).create_trigger(_triage_record("cheap"))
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
    ReactiveTriggerStore(paths).create_trigger(_triage_record("cheap"))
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


_WORK = "!work:example.org"
_ALICE = "@alice:example.org"
_BUDGET = TurnBudget(monitor=None, requester_id=_ALICE, log_fallback=False)
_IDENTITY = ToolExecutionIdentity("matrix", "mind", _ALICE, _WORK, None, None, None)


def _parity_source() -> dict[str, Any]:
    return {
        "ai_policy": {"default": ["trusted"]},
        "models": {
            name: {"provider": "ollama", "id": name, "tags": ["trusted"], "pricing": {"input": 1.0, "output": 1.0}}
            for name in ("default", "room", "budget", "cheap", "team")
        },
        "agents": {"mind": {"display_name": "Mind", "rooms": [_WORK], "cheap_model": "cheap", "cold_cache": {}}},
        "room_models": {_WORK: "room"},
        "budgets": {"monthly_limit_usd": 0.0, "fallback_model": "budget"},
        "memory": "none",
    }


def _reply_models(config: Config, paths: RuntimePaths) -> tuple[str, str, str, str]:
    cold = judgments.cold_cache(config, "mind")
    assert cold is not None
    room = ModelScope(entity="mind", room_id=_WORK)
    return (
        resolve_turn_model(config, paths, ModelScope(entity="mind"), None).model_name,
        resolve_turn_model(config, paths, room, None).model_name,
        resolve_turn_model(config, paths, room, _BUDGET).model_name,
        resolve_turn_model(config, paths, replace(room, planned=cold[1]), None).model_name,
    )


def test_parity_model_selection_resolvers(tmp_path: Path) -> None:
    """Every selectable authored chat model has an offline destination at its owning site."""
    source = _parity_source()
    source["agents"]["buddy"] = {"display_name": "Buddy"}
    source["teams"] = {"help": {"display_name": "Help", "role": "Help", "agents": ["mind", "buddy"], "model": "team"}}
    config, paths = Config.model_validate(source), test_runtime_paths(tmp_path)
    default, room, budget, cheap = _reply_models(config, paths)
    assert (default, room, budget, cheap) == ("default", "room", "budget", "cheap")
    assert resolve_inherited_model(config, paths, "mind", _WORK) == (room, "room_config")
    team, members = ModelScope(entity="help"), ("mind", "buddy")
    normal = resolve_team_turn_models(config, paths, team, members, None)
    capped = resolve_team_turn_models(config, paths, team, members, _BUDGET)
    assert (normal.team_model_name, normal.member_model_names) == ("team", dict.fromkeys(members, default))
    assert (capped.team_model_name, capped.member_model_names) == (budget, dict.fromkeys(members, budget))
    rows = _primary_by_site(audit_ai_policy(config))
    for site, name in {
        **{f"agents.{name}": model for name, model in normal.member_model_names.items()},
        "agents.mind.cheap_model": cheap,
        f"room_models.{_WORK}": room,
        "budgets.fallback_model": budget,
        "teams.help": normal.team_model_name,
    }.items():
        assert (rows[site]["purpose"], rows[site]["destination"]) == ("chat", f"models.{name}")


@pytest.mark.parametrize("has_judge", [False, True])
def test_parity_participation_fallback(tmp_path: Path, has_judge: bool) -> None:
    """The separate judgment is primary; all planned reply-model alternatives retain fallback attribution."""
    source = _parity_source()
    source["agents"]["mind"]["participation"] = {}
    source["ai_policy"]["purposes"] = {"judgment": ["judge"]}
    if has_judge:
        source["judgments"] = {"default": {"provider": "typesafe", "tags": ["judge"]}}
    config = Config.model_validate(source)
    settings = judgments.participation(config, "mind")
    assert settings is not None
    judge = judgments.participation_judgment(config, settings)
    assert (judge is not None) is has_judge
    site = "agents.mind.participation"
    fallback_of = site if has_judge else None
    reply = f"{site}.reply_model" if has_judge else site
    expected = {
        (f"{reply}{suffix}", "judgment", f"models.{name}", fallback_of, "EXCLUDED" if has_judge else "BLOCK")
        for suffix, name in zip(
            ("", f".room_models.{_WORK}", ".budgets.fallback_model", ".cheap_model"),
            _reply_models(config, test_runtime_paths(tmp_path)),
            strict=True,
        )
    }
    if judge is not None:
        expected.add((site, "judgment", judge.provider, None, "ALLOW"))
    rows = audit_ai_policy(config)["entries"]
    assert {
        (r["site"], r["purpose"], r["destination"], r["fallback_of"], r["verdict"])
        for r in rows
        if r["site"].startswith(site)
    } == expected


@pytest.mark.parametrize("review_model", [None, "team"])
@pytest.mark.parametrize("triage_model", [None, "cheap"])
def test_parity_skill_learning_review_fallback(
    tmp_path: Path,
    review_model: str | None,
    triage_model: str | None,
) -> None:
    """Audit both independently configured memory stages and only live inherited editor routes."""
    source = _parity_source()
    source["agents"]["mind"]["skill_learning"] = {"enabled": True, "model": review_model, "triage_model": triage_model}
    config, paths = Config.model_validate(source), test_runtime_paths(tmp_path)
    default, room, _, _ = _reply_models(config, paths)
    resolved = [editor_model_name(config, paths, "mind", context) for context in (None, _IDENTITY)]
    assert resolved == ([review_model] * 2 if review_model else [default, room])
    expected = {("model", "memory", f"models.{resolved[0]}")}
    if review_model is None:
        expected.add((f"room_models.{_WORK}", "memory", f"models.{resolved[1]}"))
    if triage_model is not None:
        expected.add(("triage_model", "memory", f"models.{triage_model}"))
    prefix = "agents.mind.skill_learning."
    rows = audit_ai_policy(config)["entries"]
    assert {
        (r["site"].removeprefix(prefix), r["purpose"], r["destination"]) for r in rows if r["site"].startswith(prefix)
    } == expected


@pytest.mark.parametrize(
    "consumer",
    ["file-semantic", "semantic-kb", "private-semantic-kb", "mem0-only", "files-only", "keyword-only"],
)
def test_parity_semantic_reranker_and_embedder_consumers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    consumer: str,
) -> None:
    """Only semantic knowledge needs reranking; the embedder also serves Mem0."""
    source = _parity_source() | {"reranker": {"provider": "cohere", "model": "rerank-test", "tags": ["trusted"]}}
    agent = source["agents"]["mind"]
    if consumer in {"file-semantic", "keyword-only", "mem0-only"}:
        backend = "mem0" if consumer == "mem0-only" else "file"
        source["memory"] = {
            "backend": backend,
            "search": {"mode": "semantic" if consumer == "file-semantic" else "keyword"},
        }
    elif consumer == "private-semantic-kb":
        agent["private"] = {"per": "user", "knowledge": {"path": "notes"}}
    else:
        source["knowledge_bases"] = {"docs": {"mode": "semantic" if consumer == "semantic-kb" else "files"}}
        agent["knowledge_bases"] = ["docs"]
    config, paths = Config.model_validate(source), test_runtime_paths(tmp_path)

    def ready_lookup(base_id: str, **_kwargs: object) -> PublishedIndexResolution:
        return published_index_lookup(base_id, object())  # The reader is retained but never searched.

    monkeypatch.setattr(knowledge_utils, "_lookup_knowledge_for_base", ready_lookup)
    overlay = resolve_agent_file_memory_knowledge("mind", config, paths, _IDENTITY)
    bases = _agent_knowledge_base_ids("mind", config, overlay.base_id if overlay else None, None)
    knowledge = _resolve_agent_knowledge_access("mind", config, paths, execution_identity=_IDENTITY).knowledge
    sources = {source.description.base_id for source in knowledge.sources} if knowledge is not None else set()
    policy = config.get_agent_policies()["mind"]
    assert policy.private_agent_knowledge_enabled is (consumer == "private-semantic-kb")
    if consumer == "private-semantic-kb":
        assert policy.private_knowledge_base_id in sources
    assert sources == set(bases)
    runtime_reranks = knowledge is not None and knowledge.reranker is not None
    expected_reranks = consumer in {"file-semantic", "semantic-kb", "private-semantic-kb"}
    assert runtime_reranks is expected_reranks
    if expected_reranks:
        disabled = config.model_copy(update={"reranker": None})
        unranked = _resolve_agent_knowledge_access("mind", disabled, paths, execution_identity=_IDENTITY).knowledge
        assert unranked is not None
        assert unranked.reranker is None
    embeds = embedder_in_use(config)
    assert embeds is (runtime_reranks or consumer == "mem0-only")
    rows = _primary_by_site(audit_ai_policy(config))
    assert {site: rows[site]["purpose"] for site in {"reranker", "memory.embedder"} & rows.keys()} == (
        ({"reranker": "rerank"} if runtime_reranks else {}) | ({"memory.embedder": "embedding"} if embeds else {})
    )


@pytest.mark.parametrize("has_router_judge", [False, True])
def test_parity_judgments(tmp_path: Path, has_router_judge: bool) -> None:
    """Explicit judges, shared-room router replies, and persisted triage resolve to the audited destinations."""
    other = "!other:example.org"
    source = _parity_source() | {
        "router": {"model": "team", "judgment": "external" if has_router_judge else None},
        "judgments": {"external": {"provider": "typesafe"}, "llm": {"provider": "llm", "model": "budget"}},
    }
    source["agents"]["mind"].update(
        rooms=[_WORK, other],
        participation={"judgment": "external"},
        mid_turn={"judgment": "llm"},
        contacts={"judgment": "external"},
    )
    source["agents"]["buddy"] = {"display_name": "Buddy", "rooms": [_WORK, other]}
    config, paths = Config.model_validate(source), test_runtime_paths(tmp_path)
    store = ReactiveTriggerStore(paths)
    store.create_trigger(_triage_record("llm", _WORK))
    rule = store.get_trigger("watch")
    assert rule is not None
    assert rule.triage is not None
    participation = judgments.participation(config, "mind")
    mid_turn = judgments.mid_turn(config, "mind")
    cold = judgments.cold_cache(config, "mind")
    assert participation is not None
    assert mid_turn is not None
    assert cold is not None
    router = judgments.router_judgment(config)
    assert (router is not None) is has_router_judge
    resolved = {
        "agents.mind.participation": judgments.participation_judgment(config, participation),
        "agents.mind.mid_turn": judgments.mid_turn_judgment(config, mid_turn),
        "agents.mind.cold_cache": judgments.cold_cache_judgment(config, *cold),
        "agents.mind.contacts": judgments.contacts_judgment(config, "mind"),
        "reactive_triggers.watch.triage": judgments.resolve_judgment(config, rule.triage.judgment),
    }
    if router is None:
        for room, site in ((_WORK, f"room_models.{_WORK}.judgment"), (other, "router.judgment")):
            turn = resolve_turn_model(config, paths, ModelScope(entity=ROUTER_AGENT_NAME, room_id=room), None)
            resolved[site] = LLMJudgmentConfig(provider="llm", model=turn.model_name)
    else:
        resolved["router.judgment"] = router
    rows = _primary_by_site(audit_ai_policy(config, control_state_root=paths.control_state_root))
    for site, judge in resolved.items():
        assert judge is not None
        destination = f"models.{judge.model}" if isinstance(judge, LLMJudgmentConfig) else judge.provider
        assert (rows[site]["purpose"], rows[site]["destination"]) == ("judgment", destination)
    assert (f"room_models.{_WORK}.judgment" in rows) is not has_router_judge


@pytest.mark.parametrize("mode", ["all_allowed", "stt_only", "none_allowed"])
def test_parity_voice_and_calls(tmp_path: Path, mixed_trust: Config, mode: str) -> None:
    """Cascade STT and TTS are gated separately; either block prevents the backend from joining."""
    stt = SpeechServiceConfig(model="stt-model", host="https://stt.example/v1", tags=["stt-ok"], api_key="test")
    tts = SpeechServiceConfig(model="tts-model", host="https://tts.example/v1", tags=["tts-ok"], api_key="test")
    cascade = mixed_trust.calls.profiles["cascade"].model_copy(update={"stt": stt, "tts": tts})
    calls = mixed_trust.calls.model_copy(update={"profiles": mixed_trust.calls.profiles | {"cascade": cascade}})
    allowed = mode == "all_allowed"
    stt_allowed = mode != "none_allowed"
    speech_tags = ["stt-ok", "tts-ok", "zdr"] if allowed else (["stt-ok"] if stt_allowed else [])
    policy = AIPolicyConfig(default="any", purposes={"speech": speech_tags, "summary": ["local"] if allowed else []})
    voice = mixed_trust.voice.model_copy(update={"stt": stt})
    config = mixed_trust.model_copy(update={"ai_policy": policy, "calls": calls, "voice": voice})
    paths = test_runtime_paths(tmp_path)
    paths = replace(paths, process_env=paths.process_env | {"OPENAI_API_KEY": "live-key"})
    if stt_allowed:
        require_voice_message_stt_allowed(config)
        assert resolve_stt_connection(config, paths) == ("https://stt.example/v1/audio/transcriptions", "test")
    else:
        with pytest.raises(AIPolicyError):
            require_voice_message_stt_allowed(config)
        with pytest.raises(AIPolicyError):
            resolve_stt_connection(config, paths)
    rows = _primary_by_site(audit_ai_policy(config))
    for agent in ("mind", "voice"):
        profile = config.calls.resolve_agent_config(agent)
        resolved = resolve_voice_backend(profile, paths, ai_policy=policy, agent_name=agent, room_id=_WORK)
        assert (resolved is not None) is allowed
        if profile.backend == "cascaded" and resolved is not None:
            for suffix, service in (("stt", resolved.stt), ("tts", resolved.tts)):
                assert service is not None
                row = rows[f"calls.profiles.cascade.{suffix}"]
                assert (row["destination"], row["host"]) == (service.model, normalized_origin(service.base_url))
    notes_model = config.calls.transcripts.notes_model
    assert _notes_model(config) == (notes_model if allowed else None)
    live = calls.profiles["live"]
    assert live.backend == "live"
    for site, purpose, dest, permitted in (
        ("voice.stt", "speech", stt.model, stt_allowed),
        ("calls.profiles.cascade.stt", "speech", stt.model, stt_allowed),
        ("calls.profiles.cascade.tts", "speech", tts.model, allowed),
        ("calls.profiles.live", "speech", live.model, allowed),
        ("calls.transcripts.notes_model", "summary", f"models.{notes_model}", allowed),
    ):
        verdict = "ALLOW" if permitted else "BLOCK"
        assert (rows[site]["purpose"], rows[site]["destination"], rows[site]["verdict"]) == (purpose, dest, verdict)


@pytest.mark.parametrize("gemini_allowed", [False, True])
def test_parity_builtin_ai_service_tools(gemini_allowed: bool) -> None:
    """All registered AI services are governed, unlike general-purpose code and network tools."""
    reg = builtin_tool_registry()
    assert not (_BUILTIN_AI_SERVICE_TOOLS - reg.entries.keys())
    services = _BUILTIN_AI_SERVICE_TOOLS | {name for name, meta in reg.entries.items() if meta.ai_service_tool}
    source = _parity_source()
    source["agents"]["mind"]["tools"] = sorted(services | {"shell"})
    source["ai_policy"].update(
        purposes={"ai_tool": ["trusted"] if gemini_allowed else []},
        tool_tags={"gemini": ["trusted"]},
    )
    config = Config.model_validate(source)
    offered = set(resolve_agent_tools(config, "mind", reg).tool_names)
    report = audit_ai_policy(config)
    rows = {row["site"]: row for row in report["entries"] if row["purpose"] == "ai_tool"}
    assert rows.keys() == {f"agents.mind.tools.{name}" for name in services}
    for name in services:
        row = rows[f"agents.mind.tools.{name}"]
        assert row["destination"] == f"tools.{name}"
        assert row["verdict"] == ("ALLOW" if name in offered else "BLOCK")
    assert offered & (services | {"shell"}) == ({"shell", "gemini"} if gemini_allowed else {"shell"})
    assert rows.keys().isdisjoint(report["ungoverned_egress"])
    assert "agents.mind.tools.shell" in report["ungoverned_egress"]


@pytest.mark.parametrize(
    ("provider", "settings", "audited"),
    [
        *[
            (
                provider,
                {"base_url": "https://outer.example", "client_params": {"base_url": "https://client.example/v1"}},
                "https://client.example",
            )
            for provider in ("openai", "anthropic")
        ],
        ("anthropic", {"base_url": "https://outer.example", "client_params": {"base_url": None}}, "<provider default>"),
        (
            "google",
            {"generation_config": {"httpOptions": {"baseUrl": "https://generation.example/v1"}}},
            "https://generation.example",
        ),
        (
            "google",
            {
                "generation_config": {"http_options": {"base_url": "https://generation.example/v1"}},
                "generative_model_kwargs": {
                    "http_options": {"base_url": "https://request.example/v1", "baseUrl": "https://alias.example"},
                    "httpOptions": {"baseUrl": "https://ignored.example"},
                },
                "client_params": {"http_options": {"baseUrl": "https://client.example/v1"}},
            },
            "https://request.example",
        ),
    ],
)
def test_audit_model_host_matches_builder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    settings: dict[str, object],
    audited: str,
) -> None:
    """Audit shows the authored origin used by the real builder, never an SDK's fallback URL."""
    paths = test_runtime_paths(tmp_path)
    # Authored YAML normalizes null; SDK options may still contain an explicit null from a runtime overlay.
    model = ModelConfig(provider=provider, id="test", api_key="test").model_copy(update={"extra_kwargs": settings})
    config = Config(models={"default": model}, agents={"mind": AgentConfig(display_name="Mind")}, memory="none")
    if provider == "anthropic":
        monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
        endpoint = str(build_claude(model, paths)._client().base_url)
    elif provider == "google":
        gemini = build_gemini(model, paths).settings
        endpoint = (
            gemini.resolved_generation_config()["http_options"].get("base_url") or gemini.effective_client_base_url
        )
    else:
        endpoint = build_openai(model, provider_runtime(paths)).identity.endpoint
    host = _primary_by_site(audit_ai_policy(config))["agents.mind"]["host"]
    assert host == audited
    assert normalized_origin(endpoint) == ("https://api.anthropic.com" if host == "<provider default>" else host)


_GENERATION_URL = "https://gen-user:gen-secret@generation.example/gen-path?gen-query#gen-fragment"
_FILES_URL = "https://files-user:files-secret@files.example/files-path?files-query#files-fragment"


@pytest.mark.parametrize(
    ("request_url", "client_url", "vertex", "notice"),
    [
        (_GENERATION_URL, None, {}, "when using the Gemini Developer API, file uploads use <provider default>."),
        (
            _GENERATION_URL,
            _FILES_URL,
            {"vertexai": False},
            "Gemini Developer API file uploads use https://files.example.",
        ),
        (_GENERATION_URL, "https://generation.example", {}, None),
        (None, _FILES_URL, {}, None),
        ("https://example.org", "https://example.org:443", {"vertexai": False}, None),
        (_GENERATION_URL, _FILES_URL, {"vertexai": True}, None),
        (_GENERATION_URL, _FILES_URL, {"vertexai": False, "client_params": {"vertexai": True}}, None),
        (_GENERATION_URL, _FILES_URL, {"client_params": {"enterprise": True, "vertexai": False}}, None),
    ],
)
def test_audit_warns_about_gemini_files_on_a_different_host(
    monkeypatch: pytest.MonkeyPatch,
    request_url: str | None,
    client_url: str | None,
    vertex: dict[str, Any],
    notice: str | None,
) -> None:
    """Report split Developer API egress using only authored mode and sanitized hosts."""
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")  # Offline audit must not resolve an unset mode from env.
    opts = dict(vertex)
    if request_url:
        opts["generation_config"] = {"httpOptions": {"baseUrl": request_url}}
    if client_url:
        opts["client_params"] = vertex.get("client_params", {}) | {"http_options": {"base_url": client_url}}
    model = ModelConfig(provider="gemini", id="test", extra_kwargs=opts)
    config = Config(models={"default": model}, agents={"mind": AgentConfig(display_name="Mind")}, memory="none")
    report = audit_ai_policy(config)
    findings = [message for level, message in report["findings"] if level == "warning" and "file uploads" in message]
    if notice is None:
        assert not findings
    else:
        assert (
            f"agents.mind: models.default sends generation requests to https://generation.example; {notice}" in findings
        )
    output = json.dumps(report)
    assert not any(
        f"{prefix}-{part}" in output
        for prefix in ("gen", "files")
        for part in ("user", "secret", "path", "query", "fragment")
    )


@pytest.mark.parametrize("global_policy", [None, {"default": ["local", "remote"]}])
def test_strict_audits_agent_team_and_personal_zones(tmp_path: Path, global_policy: dict[str, object] | None) -> None:
    """A shared destination carrying both members' separate tags does not satisfy the team's empty intersection."""
    source = {
        "ai_policy": global_policy,
        "models": {"default": {"provider": "openai", "id": "test", "tags": ["local", "remote"]}},
        "agents": {
            "local": {"display_name": "Local", "allow_ai_tags": ["local"]},
            "remote": {"display_name": "Remote", "allow_ai_tags": ["remote"]},
        },
        "teams": {"pair": {"display_name": "Pair", "role": "Help", "agents": ["local", "remote"]}},
        "personal_agents": {"pet": {"agent": {"display_name": "Pet", "allow_ai_tags": ["typo"]}}},
        "memory": "none",
    }
    path = _write_config(tmp_path, source)
    report = _strict_report(path, exit_code=1)
    assert report["active"]
    assert {row["site"] for row in report["entries"] if row["verdict"] == "BLOCK"} == {
        "teams.pair",
        "teams.pair.thread_summary",
        "teams.pair.agents.local",
        "teams.pair.agents.remote",
        "personal_agents.pet.agent",
        "personal_agents.pet.agent.thread_summary",
    }
    assert ["warning", "ai_policy tags matching no configured destination: typo"] in report["findings"]
    assert not any("Destination tags not referenced" in text for _, text in report["findings"])
    result = CliRunner().invoke(app, ["config", "validate", "--path", str(path)])
    assert result.exit_code == 0, result.output
    assert "teams.pair: models.default is blocked" in result.output
    assert "typo" in result.output


@pytest.mark.parametrize(
    ("template_zone", "user_zone"),
    [(None, ["local"]), (["local"], ["local", "cloud"]), (["local"], "any"), (["local"], None)],
    ids=["user-only", "wider-list", "any", "null"],
)
def test_audits_each_users_zone_without_global_policy_or_agents(
    tmp_path: Path,
    template_zone: list[str] | None,
    user_zone: object,
) -> None:
    """One user's override is audited under the narrowed zone before that user has an agent."""
    source = {
        "models": {"default": {"provider": "openai", "id": "test", "tags": ["cloud"]}},
        "personal_agents": {
            "pet": {
                "agent": {"display_name": "Pet", "allow_ai_tags": template_zone},
                "users": {"@alice:example.org": {"allow_ai_tags": user_zone}, "@bob:example.org": {"role": "Help"}},
            },
        },
        "memory": "none",
    }
    path = _write_config(tmp_path, source)
    zoned = ["personal_agents.pet.users[@alice:example.org]"]
    if template_zone is not None:
        zoned += ["personal_agents.pet.agent", "personal_agents.pet.users[@bob:example.org]"]

    report = _strict_report(path, exit_code=1, blocked_only=True)

    assert report["active"]
    assert {row["site"] for row in report["entries"]} == {
        f"{site}{suffix}" for site in zoned for suffix in ("", ".thread_summary")
    }
    config = Config.model_validate(source)
    with capture_logs() as logs:
        warn_about_config_risks(config, test_runtime_paths(tmp_path / "runtime"))
    assert any(f"{zoned[0]}: models.default is blocked" in log["event"] for log in logs)


@pytest.mark.parametrize(
    ("user_tag", "unknown", "exit_code"),
    [("lcoal", "lcoal", 1), (" lcoal ", "lcoal", 1), (" local ", None, 0), (b"lcoal", "lcoal", 1)],
    ids=["typo", "padded-typo", "padded", "binary-typo"],
)
def test_audit_warns_about_user_tags_that_narrowing_drops(
    tmp_path: Path,
    user_tag: str | bytes,
    unknown: str | None,
    exit_code: int,
) -> None:
    """A misspelled user tag under a template zone denies everything, so it is still reported as unknown."""
    source = {
        "models": {"default": {"provider": "ollama", "id": "test", "tags": ["local"]}},
        "personal_agents": {
            "pet": {
                "agent": {"display_name": "Pet", "allow_ai_tags": ["local"]},
                "users": {"@alice:example.org": {"allow_ai_tags": [user_tag]}},
            },
        },
        "memory": "none",
    }

    report = _strict_report(_write_config(tmp_path, source), exit_code=exit_code)

    prefix = "ai_policy tags matching no configured destination: "
    warnings = [message for _, message in report["findings"] if message.startswith(prefix)]
    assert warnings == ([f"{prefix}{unknown}"] if unknown else [])


@pytest.mark.parametrize(("collection", "name"), [("agents", "local"), ("teams", "pair")])
def test_strict_audits_zoned_thread_summaries(tmp_path: Path, collection: str, name: str) -> None:
    """A zoned entity may override a disallowed default summary model with a local model."""
    source: dict[str, Any] = {
        "models": {
            "default": {"provider": "ollama", "id": "local", "tags": ["local"]},
            "cloud": {"provider": "openai", "id": "cloud", "tags": ["cloud"]},
        },
        "agents": {
            "local": {"display_name": "Local", "allow_ai_tags": ["local"]},
            "open": {"display_name": "Open"},
        },
        "defaults": {"thread_summary_model": "cloud"},
        "memory": "none",
    }
    if collection == "teams":
        source["teams"] = {"pair": {"display_name": "Pair", "role": "Help", "agents": ["local", "open"]}}
        source["room_thread_summary_models"] = {"local": "default"}

    site = f"{collection}.{name}.thread_summary"
    blocked = _primary_by_site(_strict_report(_write_config(tmp_path, source), exit_code=1, blocked_only=True))
    assert set(blocked) == {site}
    assert (blocked[site]["purpose"], blocked[site]["destination"]) == ("summary", "models.cloud")

    source.setdefault("room_thread_summary_models", {})[name] = "default"
    allowed = _primary_by_site(_strict_report(_write_config(tmp_path, source)))[site]
    assert (allowed["verdict"], allowed["destination"]) == ("ALLOW", "models.default")


@pytest.mark.parametrize(("collection", "name"), [("agents", "local"), ("teams", "pair")])
@pytest.mark.parametrize(("field", "purpose"), [("room_models", "chat"), ("room_thread_summary_models", "summary")])
def test_strict_audits_zoned_room_overrides(
    tmp_path: Path,
    collection: str,
    name: str,
    field: str,
    purpose: str,
) -> None:
    """A globally allowed room override may violate the responding entity's trust zone."""
    source: dict[str, Any] = {
        "ai_policy": {"default": ["local", "cloud"]},
        "models": {
            "default": {"provider": "ollama", "id": "local", "tags": ["local"]},
            "cloud": {"provider": "openai", "id": "cloud", "tags": ["cloud"]},
        },
        "agents": {"local": {"display_name": "Local", "allow_ai_tags": ["local"]}},
        "rooms": {"ops": {}, "lobby": {}},
        "defaults": {"thread_summary_model": "default"},
        field: {"ops": "cloud", "lobby": "cloud"},
        "memory": "none",
    }
    if collection == "teams":
        source["teams"] = {"pair": {"display_name": "Pair", "role": "Help", "agents": ["local"]}}
    source[collection][name]["rooms"] = ["ops"]

    blocked = _primary_by_site(_strict_report(_write_config(tmp_path, source), exit_code=1, blocked_only=True))
    site = f"{collection}.{name}.{field}.ops"
    assert set(blocked) == {site}
    assert (blocked[site]["purpose"], blocked[site]["destination"]) == (purpose, "models.cloud")


def test_strict_audits_zoned_voice_stt_but_not_optional_normalization(tmp_path: Path) -> None:
    """Each zone must permit STT, while the normalizer may fall back to the raw transcript."""
    source = _audit_source()
    source.pop("ai_policy")
    source["models"]["cloud"].update(provider="openai", tags=["cloud"])
    source["agents"]["mind"]["allow_ai_tags"] = ["local"]
    source["teams"] = {"pair": {"display_name": "Pair", "role": "Help", "agents": ["mind"]}}
    source["voice"] = {
        "enabled": True,
        "stt": {"model": "whisper-1", "tags": ["cloud"]},
        "intelligence": {"model": "cloud"},
    }

    sites = {"agents.mind.voice.stt", "teams.pair.voice.stt"}
    blocked = _primary_by_site(_strict_report(_write_config(tmp_path, source), exit_code=1, blocked_only=True))
    assert set(blocked) == sites
    assert {(row["purpose"], row["destination"]) for row in blocked.values()} == {("speech", "whisper-1")}

    source["voice"]["stt"]["tags"] = ["local"]
    allowed = _primary_by_site(_strict_report(_write_config(tmp_path, source)))
    assert all(allowed[site]["verdict"] == "ALLOW" for site in sites)
    assert allowed["voice.intelligence.model"]["destination"] == "models.cloud"


def test_strict_audits_explicit_auto_flush_model_under_the_file_memory_agents_zone(tmp_path: Path) -> None:
    """The extractor runs as the file-memory agent even when the model is explicitly configured."""
    source = _audit_source()
    source.pop("ai_policy")
    source["agents"]["mind"]["allow_ai_tags"] = ["local"]
    source["memory"] = {"backend": "file", "auto_flush": {"enabled": True, "extractor": {"model": "cloud"}}}

    blocked = _primary_by_site(_strict_report(_write_config(tmp_path, source), exit_code=1, blocked_only=True))
    assert set(blocked) == {"agents.mind.memory.auto_flush"}
    assert blocked["agents.mind.memory.auto_flush"]["destination"] == "models.cloud"


@pytest.mark.parametrize("backend", ["cascaded", "live"])
@pytest.mark.parametrize("personal", [False, True], ids=["agent", "template"])
def test_strict_audits_call_responder_model_under_the_assigned_agents_zone(
    tmp_path: Path,
    backend: str,
    personal: bool,
) -> None:
    """Speech stays global, while an explicit responder model runs under its owning agent's zone."""
    source = _audit_source()
    source.pop("ai_policy")
    if personal:
        source["personal_agents"] = {"pet": {"agent": {"display_name": "Pet", "allow_ai_tags": ["local"]}}}
    else:
        source["agents"]["mind"]["allow_ai_tags"] = ["local"]
    speech = {"model": "speech", "tags": ["cloud"], "credentials_service": "openai"}
    profile = (
        {"backend": "cascaded", "model": "cloud", "stt": speech, "tts": speech}
        if backend == "cascaded"
        else {"backend": "live", "agent_model": "cloud", "voice": "cedar", **speech}
    )
    source["calls"] = {
        "enabled": True,
        "agents": {"pet" if personal else "mind": "work"},
        "profiles": {"work": profile},
    }

    blocked = _primary_by_site(_strict_report(_write_config(tmp_path, source), exit_code=1, blocked_only=True))
    owner = "personal_agents.pet.agent" if personal else "agents.mind"
    field = "model" if backend == "cascaded" else "agent_model"
    site = f"{owner}.calls.profiles.work.{field}"
    assert set(blocked) == {site}
    assert (blocked[site]["purpose"], blocked[site]["destination"]) == ("chat", "models.cloud")


@pytest.mark.parametrize(("backend", "field"), [("live", "agent_model"), ("cascaded", "model")])
def test_audit_projects_template_call_responder_only_for_users_who_inherit_it(
    tmp_path: Path,
    backend: str,
    field: str,
) -> None:
    """An explicit call profile replaces the template's for one onboarded user, not the others."""
    speech = {"model": "speech", "credentials_service": "openai"}
    transport = {"stt": speech, "tts": speech} if backend == "cascaded" else {**speech, "voice": "cedar"}
    source = {
        "models": {
            "default": {"provider": "ollama", "id": "test", "tags": ["local"]},
            "cloud": {"provider": "openai", "id": "test", "tags": ["cloud"]},
        },
        "personal_agents": {
            "pet": {
                "agent": {"display_name": "Pet"},
                "users": {"@alice:example.org": {"allow_ai_tags": ["local"]}, "@bob:example.org": {"role": "Help"}},
            },
        },
        "calls": {
            "enabled": True,
            "agents": {"pet": "general", "pet_alice": "restricted"},
            "profiles": {
                "general": {**transport, "backend": backend, field: "cloud"},
                "restricted": {**transport, "backend": backend, field: "default"},
            },
        },
        "memory": "none",
    }
    roster = PersonalAgentRoster(
        entries=[
            PersonalAgentRosterEntry(
                template="pet",
                user_id=f"@{user}:example.org",
                username=user,
                agent_name=f"pet_{user}",
                matrix_username=None,
                user_display_name=user,
                source_room_id="!lobby:example.org",
            )
            for user in ("alice", "bob")
        ],
    )
    config = validate_config_with_runtime(source, test_runtime_paths(tmp_path), roster=roster)

    rows = _primary_by_site(audit_ai_policy(config))

    general = f"calls.profiles.general.{field}"
    assert f"personal_agents.pet.users[@alice:example.org].{general}" not in rows
    alice = rows[f"agents.pet_alice.calls.profiles.restricted.{field}"]
    assert (alice["destination"], alice["verdict"]) == ("models.default", "ALLOW")
    bob = rows[f"personal_agents.pet.users[@bob:example.org].{general}"]
    assert (bob["destination"], bob["verdict"]) == ("models.cloud", "ALLOW")


@pytest.mark.parametrize("global_policy", [None, {"default": ["local", "remote"]}])
def test_strict_audits_configured_team_member_chat_under_team_meet(
    tmp_path: Path,
    global_policy: dict[str, object] | None,
) -> None:
    """An allowed coordinator model must not hide a team member whose own chat model violates the team meet."""
    source: dict[str, Any] = {
        "ai_policy": global_policy,
        "models": {
            "default": {"provider": "ollama", "id": "local", "tags": ["local"]},
            "remote": {"provider": "openai", "id": "remote", "tags": ["remote"]},
        },
        "agents": {
            "local": {"display_name": "Local", "model": "default", "allow_ai_tags": ["local"]},
            "open": {"display_name": "Open", "model": "remote"},
        },
        "teams": {"pair": {"display_name": "Pair", "role": "Help", "model": "default", "agents": ["local", "open"]}},
        "memory": "none",
    }
    report = _strict_report(_write_config(tmp_path, source), exit_code=1)
    primary = _primary_by_site(report)
    assert {site for site, row in primary.items() if row["verdict"] == "BLOCK"} == {"teams.pair.agents.open"}
    blocked = primary["teams.pair.agents.open"]
    assert (blocked["purpose"], blocked["destination"]) == ("chat", "models.remote")
    for site in ("agents.local", "agents.open", "teams.pair", "teams.pair.agents.local"):
        assert primary[site]["verdict"] == "ALLOW"

    source["agents"]["open"]["model"] = "default"
    clean = _strict_report(_write_config(tmp_path, source), exit_code=0)
    assert clean["blocked_primary_count"] == 0


@pytest.mark.parametrize("global_policy", [None, {"default": ["local", "remote"]}])
def test_strict_audits_scoped_mem0_destinations_including_implicit_llm(
    tmp_path: Path,
    global_policy: dict[str, object] | None,
) -> None:
    """Scoped Mem0 consumers audit embedder and LLM destinations, including the implicit untagged Mem0 LLM."""
    source: dict[str, Any] = {
        "ai_policy": global_policy,
        "models": {"default": {"provider": "ollama", "id": "local", "tags": ["local"]}},
        "agents": {
            "local": {"display_name": "Local", "allow_ai_tags": ["local"]},
            "open": {"display_name": "Open"},
        },
        "memory": {
            "backend": "mem0",
            "embedder": {"provider": "ollama", "tags": ["local"]},
        },
    }
    expected_global = {"memory.llm"} if global_policy is not None else set()
    report = _strict_report(_write_config(tmp_path, source), exit_code=1)
    primary = _primary_by_site(report)
    assert {site for site, row in primary.items() if row["verdict"] == "BLOCK"} == expected_global | {
        "agents.local.memory.llm",
    }
    assert (primary["agents.local.memory.llm"]["purpose"], primary["agents.local.memory.llm"]["destination"]) == (
        "memory",
        "ollama/default",
    )
    assert primary["agents.local.memory.embedder"]["verdict"] == "ALLOW"
    assert "agents.open.memory.llm" not in primary
    assert "agents.open.memory.embedder" not in primary

    source["memory"]["embedder"]["tags"] = ["remote"]
    source["memory"]["llm"] = {"provider": "openai", "tags": ["remote"], "config": {"model": "extract"}}
    both_blocked = _primary_by_site(_strict_report(_write_config(tmp_path, source), exit_code=1))
    assert {site for site, row in both_blocked.items() if row["verdict"] == "BLOCK"} == {
        "agents.local.memory.embedder",
        "agents.local.memory.llm",
    }

    source["memory"]["embedder"]["tags"] = ["local"]
    source["memory"]["llm"]["tags"] = ["local"]
    assert _strict_report(_write_config(tmp_path, source), exit_code=0)["blocked_primary_count"] == 0

    # Mixed member memory backends fall back to Mem0 for the configured team, audited under the team meet.
    source["agents"]["local"]["memory_backend"] = "file"
    source["agents"]["open"]["memory_backend"] = "none"
    source["teams"] = {"pair": {"display_name": "Pair", "role": "Help", "agents": ["local", "open"]}}
    source["memory"].pop("llm")
    team_primary = _primary_by_site(_strict_report(_write_config(tmp_path, source), exit_code=1))
    assert {site for site, row in team_primary.items() if row["verdict"] == "BLOCK"} == expected_global | {
        "teams.pair.memory.llm",
    }
    assert team_primary["teams.pair.memory.embedder"]["verdict"] == "ALLOW"
    assert "agents.local.memory.llm" not in team_primary


@pytest.mark.parametrize("global_policy", [None, {"default": ["local", "external"]}])
def test_strict_audits_reactive_trigger_triage_under_target_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    global_policy: dict[str, object] | None,
) -> None:
    """Persisted reactive trigger triage inherits its target agent or team trust zone."""
    paths = test_runtime_paths(tmp_path)
    assert paths.control_state_root is not None
    monkeypatch.setenv("MINDROOM_CONTROL_STATE_PATH", str(paths.control_state_root))
    store = ReactiveTriggerStore(paths)
    store.create_trigger(_triage_record("external", trigger_id="watch_local", agent="local"))
    store.create_trigger(_triage_record("external", trigger_id="watch_open", agent="open"))
    store.create_trigger(_triage_record("external", trigger_id="watch_team", agent="pair"))
    store.create_trigger(_triage_record("local_judge", trigger_id="watch_local_ok", agent="local"))
    path = _write_config(
        tmp_path,
        {
            "ai_policy": global_policy,
            "models": {"default": {"provider": "ollama", "id": "local", "tags": ["local"]}},
            "agents": {
                "local": {"display_name": "Local", "allow_ai_tags": ["local"]},
                "open": {"display_name": "Open"},
            },
            "teams": {"pair": {"display_name": "Pair", "role": "Help", "agents": ["local", "open"]}},
            "judgments": {
                "external": {"provider": "typesafe", "tags": ["external"]},
                "local_judge": {"provider": "typesafe", "tags": ["local"]},
            },
            "memory": "none",
        },
    )
    primary = _primary_by_site(_strict_report(path, exit_code=1))
    assert {site for site, row in primary.items() if row["verdict"] == "BLOCK"} == {
        "reactive_triggers.watch_local.triage",
        "reactive_triggers.watch_team.triage",
    }
    assert primary["reactive_triggers.watch_open.triage"]["verdict"] == "ALLOW"
    assert primary["reactive_triggers.watch_local_ok.triage"]["verdict"] == "ALLOW"


def test_audit_guarded_codex_uses_the_standard_fallback_policy() -> None:
    """Show all authored candidates in order, including those reachable after an excluded model."""
    config = Config.model_validate(
        {
            "ai_policy": {"default": ["allowed"]},
            "models": {
                "default": {
                    "provider": "codex",
                    "id": "gpt-5.6-sol",
                    "tags": ["allowed"],
                    "fallbacks": ["broker", "direct", "personal"],
                    "extra_kwargs": {
                        "connection": "work",
                        "auth_scope": "user",
                        "require_included_usage": True,
                    },
                },
                "direct": {"provider": "openai", "id": "gpt-5.6-sol"},
                "broker": {"provider": "openrouter", "id": "openai/gpt-5.6-sol", "tags": ["allowed"]},
                "personal": {
                    "provider": "codex",
                    "id": "gpt-5.6-sol",
                    "tags": ["allowed"],
                    "extra_kwargs": {"connection": "personal", "auth_scope": "user"},
                },
            },
            "agents": {"mind": {"display_name": "Mind", "model": "default", "skill_learning": {"model": "default"}}},
        },
    )
    rows = audit_ai_policy(config)["entries"]
    for site in ("agents.mind", "defaults.composer_edit_model", "defaults.thread_summary_model"):
        assert [(row["destination"], row["verdict"]) for row in rows if row["site"] == site] == [
            ("models.default", "ALLOW"),
            ("models.broker", "ALLOW"),
            ("models.direct", "EXCLUDED"),
            ("models.personal", "ALLOW"),
        ]
