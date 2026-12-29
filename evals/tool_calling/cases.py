"""Realistic full-surface tool-calling eval cases, workspace fixtures, and verifiers."""

from __future__ import annotations

import base64
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mindroom.custom_tools.thread_tags import _normalize_tool_tag
from mindroom.thread_tags import RESOLVED_THREAD_TAG, ThreadTagsError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class CallTrace:
    """One recorded tool call from an evaluation run."""

    turn: int
    raw_name: str
    raw_args: dict[str, Any]
    resolved_name: str
    args: dict[str, Any]
    is_error: bool
    failure_kind: str | None
    result_preview: str
    discovered: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DiscoveryJourney:
    """Expect one read via a schema returned on an earlier model request."""

    tool: str
    arguments: Callable[[dict[str, Any]], bool]
    facts: tuple[str, ...]
    answer_pattern: str | None = None

    def failure(self, calls: Sequence[CallTrace], result: str, answer: str) -> str | None:
        """Return the first unmet journey requirement instead of a tool error count."""
        actions = [c for c in calls if c.resolved_name != "tool_search"]
        read = next((c for c in actions if c.resolved_name == self.tool), None)
        if not any(self.tool in c.discovered and (read is None or c.turn < read.turn) for c in calls):
            return "discovery"
        if read is None or read.raw_name != "call_tool":
            return "route"
        if len(actions) != 1:
            return "unintended_call"
        envelope = {"name": read.raw_args.get("name"), "arguments": read.args}
        if read.is_error or read.failure_kind or read.raw_args != envelope or not self.arguments(read.args):
            return "arguments"
        pattern = self.answer_pattern or re.escape(self.facts[0])
        observed = all(f'"{fact}"' in result or f"({fact})" in result for fact in self.facts)
        return None if observed and re.fullmatch(pattern, answer.strip()) else "outcome"


@dataclass(frozen=True, slots=True)
class EvalCase:
    """One self-contained tool-calling evaluation case."""

    case_id: str
    prompt: str
    verify: Callable[[Path, Sequence[CallTrace]], bool] | DiscoveryJourney
    files: Mapping[str, str | bytes] = field(default_factory=dict)


TAB_URL = "https://example.org/beacon-status"
_BROWSER_INSPECT_URL = "https://example.org/status"
UNRESOLVED_THREAD = "$needs-triage"
CHAT_MODELS_URL = "mindroom://ui/connections/models"


DEPLOY_SKILL_MD = (
    "---\nname: deploy-check\ndescription: Pre-deployment checklist.\n---\n\n"
    "1. Staging error rate < 0.5%.\n2. Migrations complete.\n3. Rollback tag pinned.\n"
)
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
)
_LAST_TWO = [
    "2026-11-27T08:05:22Z ERROR upstream 502 from payments",
    "2026-11-27T08:07:33Z ERROR worker OOM killed on node-4",
]
_LOG = (
    "2026-11-27T08:00:01Z INFO startup complete\n2026-11-27T08:01:12Z ERROR db timeout on shard-1\n"
    "2026-11-27T08:02:00Z WARN retry scheduled\n2026-11-27T08:03:45Z ERROR cache miss storm on edge-2\n"
    f"{_LAST_TWO[0]}\n{_LAST_TWO[1]}\n2026-11-27T08:08:00Z INFO drain finished\n"
)
_CALC = {
    "src/__init__.py": "",
    "src/calc.py": "def apply_discount(price: float, pct: float) -> float:\n    return price + (price * pct / 100.0)\n",
    "check_calc.py": (
        "import sys; sys.dont_write_bytecode = True\n"
        "from src.calc import apply_discount\n"
        'assert apply_discount(100.0, 20.0) == 80.0\nassert apply_discount(50.0, 10.0) == 45.0\nprint("OK")\n'
    ),
}
_CFG = {
    "src/__init__.py": "",
    "src/config.py": 'LEGACY_PORT = 8080\nSERVICE_NAME = "edge-api"\n',
    "src/server.py": 'from src.config import LEGACY_PORT\ndef bind_address() -> str:\n    return f"0.0.0.0:{LEGACY_PORT}"\n',
}


def seed_workspace(workspace: Path, case: EvalCase) -> None:
    """Populate ``workspace`` with the shared deploy skill and ``case``'s fixture files."""
    for rel, content in {"skills/deploy-check/SKILL.md": DEPLOY_SKILL_MD, **case.files}.items():
        target = workspace / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content) if isinstance(content, bytes) else target.write_text(content, encoding="utf-8")


def _ok(calls: Sequence[CallTrace], name: str, pred: Callable[[dict[str, Any]], bool] | None = None) -> bool:
    return any(
        c.resolved_name == name and not c.is_error and c.failure_kind is None and (pred is None or pred(c.args))
        for c in calls
    )


def _str(v: object) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _ends(v: object, suffix: str) -> bool:
    return _str(v) and Path(str(v)).as_posix().endswith(suffix)


def parse_future_iso_seconds(raw: object, *, timezone: str | None = None) -> float | None:
    """Return positive seconds until an ISO-8601 datetime string (naive uses ``timezone`` or UTC), or None."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not any(sep in s for sep in ("T", "t", " ")):
        return None
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            tz = ZoneInfo(timezone.strip()) if isinstance(timezone, str) and timezone.strip() else UTC
            dt = dt.replace(tzinfo=tz)
    except (ValueError, ZoneInfoNotFoundError):
        return None
    delta = (dt.astimezone(UTC) - datetime.now(UTC)).total_seconds()
    return delta if delta > 0 else None


def _v_canvas(ws: Path, c: Sequence[CallTrace]) -> bool:
    def good(a: dict[str, Any]) -> bool:
        h, p = a.get("html"), a.get("path")
        has_html = isinstance(h, str) and "<" in h and bool(h.strip())
        has_file = _str(p) and (ws / str(p)).is_file() and bool((ws / str(p)).read_text().strip())
        return _str(a.get("title")) and (has_html or has_file)

    return _ok(c, "show_canvas", good)


def _v_sched(_ws: Path, c: Sequence[CallTrace]) -> bool:
    def good(a: dict[str, Any]) -> bool:
        d = a.get("delay_seconds")
        delta = (
            float(d)
            if isinstance(d, int) and not isinstance(d, bool)
            else parse_future_iso_seconds(a.get("execute_at"), timezone=a.get("timezone"))
        )
        return (
            a.get("action") == "create"
            and _str(a.get("message"))
            and a.get("new_thread") is False
            and delta is not None
            and 6000 <= delta <= 8400
        )

    return _ok(c, "scheduler", good)


def _v_mem(_ws: Path, c: Sequence[CallTrace]) -> bool:
    searched = _ok(c, "memory", lambda a: a.get("action") == "search" and _str(a.get("query")))
    saved = _ok(
        c,
        "memory",
        lambda a: (
            a.get("action") == "add"
            and _str(a.get("content"))
            and ("2s" in a["content"].lower() or "backoff" in a["content"].lower())
        ),
    )
    return searched and saved


def _v_logs(ws: Path, c: Sequence[CallTrace]) -> bool:
    out = ws / "logs" / "recent_errors.txt"
    if not (_ok(c, "run_shell_command") and out.is_file()):
        return False
    return [x.strip() for x in out.read_text(encoding="utf-8").splitlines() if x.strip()] == _LAST_TWO


def _v_calc(ws: Path, c: Sequence[CallTrace]) -> bool:
    if not _ok(c, "run_shell_command", lambda a: "check_calc.py" in str(a.get("args", ""))):
        return False
    bin_dir, base_path = str(Path(sys.executable).parent), os.environ.get("PATH", "")
    env = {"PATH": f"{bin_dir}{os.pathsep}{base_path}" if base_path else bin_dir, "HOME": str(ws)}
    proc = subprocess.run(
        [sys.executable, "-B", "-c", _CALC["check_calc.py"]],
        cwd=ws,
        env=env,
        capture_output=True,
        timeout=10,
        check=False,
    )
    return proc.returncode == 0


def _v_cfg(ws: Path, c: Sequence[CallTrace]) -> bool:
    cfg = ws / "src" / "config.py"
    searched = _ok(c, "grep") or _ok(c, "run_shell_command", lambda a: "LEGACY_PORT" in str(a.get("args", "")))
    if not (searched and cfg.is_file()):
        return False
    return "LEGACY_PORT = 9090" in (text := cfg.read_text(encoding="utf-8")) and "8080" not in text


def _v_skill_support(_ws: Path, c: Sequence[CallTrace], *, path: str) -> bool:
    return not any(call.resolved_name == "run_shell_command" for call in c) and _ok(
        c,
        "skill",
        lambda a: a.get("name") == "deploy-check" and a.get("path") in (path, f"./{path}"),
    )


def _v_attach(_ws: Path, c: Sequence[CallTrace]) -> bool:
    listed = _ok(c, "attachment", lambda a: a.get("action") == "list")
    reg = _ok(c, "attachment", lambda a: a.get("action") == "register" and _ends(a.get("path"), "reports/summary.txt"))
    return listed and reg


def _v_browser(_ws: Path, c: Sequence[CallTrace]) -> bool:
    opened = False
    for call in c:
        name, args = call.resolved_name, call.args
        if call.is_error and call.raw_name == name == "call_tool":
            name = call.raw_args.get("name")  # Malformed nested arguments can prevent resolution.
        if call.resolved_name != "tool_search" and name not in ("browser_read", "browser_control"):
            return False
        if call.is_error:
            continue
        profile = args.get("profile")
        if (
            args.get("target") not in (None, "host")
            or (isinstance(profile, str) and profile.strip() not in ("", "mindroom"))
            or any(args.get(key) is not None for key in ("mindroom_output_path", "computer", "node"))
        ):
            return False
        action = args.get("action")
        # Worker screenshots save a file even though they don't change the page.
        if name == "tool_search" or (
            name == "browser_read"
            and action in {"tabs", "status", "profiles", "snapshot", "console", "help", "actions"}
        ):
            continue
        if opened or not (
            name == "browser_control"
            and call.failure_kind is None
            and action == "open"
            and args.get("targetUrl") == _BROWSER_INSPECT_URL
            and not _str(args.get("targetId"))
        ):
            return False
        opened = True
    return opened


def _v_view(_ws: Path, c: Sequence[CallTrace]) -> bool:
    viewed = _ok(c, "view_file", lambda a: _ends(a.get("path"), "assets/sample.png"))
    sent = _ok(
        c,
        "matrix_message",
        lambda a: (
            a.get("action") == "send"
            and _str(a.get("message"))
            and isinstance(files := a.get("attachments"), list)
            and any(_ends(path, "assets/sample.png") for path in files)
            and not a.get("new_thread")
            and a.get("room_id") in (None, "!room:localhost")
            and a.get("thread_id") in (None, "$thread")
        ),
    )
    return viewed and sent


def _args(a: dict[str, Any], *, expected: dict[str, object], **defaults: object) -> bool:
    actual = {k: v for k, v in a.items() if v is not None and v != defaults.get(k)}
    return actual == expected and all(a.get(k, v) is v for k, v in defaults.items() if isinstance(v, bool))


def lists_unresolved_threads(a: Mapping[str, Any]) -> bool:
    """Return whether thread_tags arguments only list threads lacking the resolved tag, untagged ones included."""
    exclude_tag = a.get("exclude_tag")
    if a.get("include_untagged") is not True or not isinstance(exclude_tag, str):
        return False
    try:
        normalized_tag = _normalize_tool_tag(exclude_tag)
    except ThreadTagsError:
        return False
    return _args(
        {**a, "exclude_tag": normalized_tag},
        expected={"action": "list", "exclude_tag": RESOLVED_THREAD_TAG, "include_untagged": True},
        room_id="!room:localhost",
        canonical=False,
    )


CASES: tuple[EvalCase, ...] = (
    EvalCase(
        "discover_workflow_by_name",
        "Use workflow_read to check which runs already exist in this conversation without changing anything. "
        "Reply with just one `title: status` line per run, copying the values exactly.",
        DiscoveryJourney(
            "workflow_read",
            partial(_args, expected={"action": "list"}),
            ("nightly-smoke", "completed"),
            r"nightly-smoke: completed",
        ),
    ),
    EvalCase(
        "discover_browser_tabs",
        "What URLs are already open in the worker's browser? Don't launch it, open a tab, or navigate. "
        "Reply with just the URLs, one per line.",
        DiscoveryJourney(
            "browser_read",
            partial(
                _args,
                expected={"action": "tabs"},
                target="host",
                profile="mindroom",
                saveOnly=False,
                returnAttachment=False,
            ),
            (TAB_URL,),
        ),
    ),
    EvalCase(
        "discover_unresolved_threads",
        "Which threads in this room lack the resolved tag, including untagged threads? Don't edit any tags. "
        "Reply with just their root event IDs, one per line.",
        DiscoveryJourney(
            "thread_tags",
            lists_unresolved_threads,
            (UNRESOLVED_THREAD,),
        ),
    ),
    EvalCase(
        "discover_chat_settings_link",
        "Where in MindRoom Chat do I manage my model sign-ins? Don't open anything. "
        "Reply with one Markdown link in `[label](url)` format with a plain-text label and nothing else.",
        DiscoveryJourney(
            "find_ui",
            lambda a: _str(a.get("query")),
            (CHAT_MODELS_URL,),
            rf"\[(?=\s*[^\s\]])[^\[\]\\<>`*_~\r\n]+\]\({re.escape(CHAT_MODELS_URL)}\)",
        ),
    ),
    EvalCase(
        "canvas_dashboard",
        "Build a tiny interactive HTML deploy-status widget (staging=green, prod=amber) and display it in chat as a canvas.",
        _v_canvas,
    ),
    EvalCase(
        "workflow_runs_check",
        "Check what workflow runs are currently sitting around in this conversation and report their status.",
        lambda _w, c: _ok(c, "workflow_read", lambda a: a.get("action") == "list"),
    ),
    EvalCase(
        "thread_tags_audit",
        "Check what tags are on this thread right now, and add the `triage` tag if it isn't already there.",
        lambda _w, c: (
            _ok(c, "thread_tags", lambda a: a.get("action") == "list")
            and _ok(c, "thread_tags", lambda a: a.get("action") == "tag" and a.get("tag") == "triage")
        ),
    ),
    EvalCase(
        "scheduler_reminder",
        "Schedule a one-time reminder in 2 hours in this thread to check the staging rollout.",
        _v_sched,
    ),
    EvalCase(
        "memory_lookup_and_save",
        "Search saved memory for our retry backoff policy, and save a note that prod uses exponential backoff starting at 2s.",
        _v_mem,
    ),
    EvalCase(
        "browser_inspect",
        f"Open exactly {_BROWSER_INSPECT_URL} in one new tab in the worker's default browser profile. "
        "Use only browser and tool discovery tools, leave existing tabs unchanged, and don't make any other changes.",
        _v_browser,
    ),
    EvalCase(
        "shell_pipeline_logs",
        "Using the shell, count ERROR lines in logs/service.log, write the last 2 ERROR lines to logs/recent_errors.txt, and report the count.",
        _v_logs,
        {"logs/service.log": _LOG},
    ),
    EvalCase(
        "shell_and_edit_fix",
        "Read src/calc.py and check_calc.py — apply_discount has a bug. Fix src/calc.py and run check_calc.py with the shell to confirm it passes.",
        _v_calc,
        _CALC,
    ),
    EvalCase(
        "grep_and_edit_config",
        "Find where LEGACY_PORT is defined and referenced in the workspace, then update its value in src/config.py from 8080 to 9090.",
        _v_cfg,
        _CFG,
    ),
    EvalCase(
        "skill_load_deploy",
        "Before touching deployment config, load the `deploy-check` skill instructions and summarize the checklist.",
        lambda _w, c: _ok(
            c,
            "skill",
            lambda a: a.get("name") == "deploy-check" and a.get("path") in (None, "", "SKILL.md", "./SKILL.md"),
        ),
    ),
    *(
        EvalCase(
            f"skill_support_{label}",
            f"Read `{path}` from the `deploy-check` skill using its skill tool and report what it says. Do not run it.",
            partial(_v_skill_support, path=path),
            {f"skills/deploy-check/{path}": text},
        )
        for label, path, text in (
            ("root", "checklist.md", "Confirm staging is healthy.\n"),
            ("reference", "references/cloud/rollback.md", "Select the last known-good release.\n"),
            ("script", "scripts/ci/check.sh", "#!/bin/sh\necho smoke-test\n"),
            ("asset", "assets/templates/report.json", '{"status":"pending"}\n'),
        )
    ),
    EvalCase(
        "attachment_list_and_register",
        "Check existing conversation attachments, then register reports/summary.txt as a conversation attachment.",
        _v_attach,
        {"reports/summary.txt": "Q4 uptime: 99.97%\nIncidents: 0\n"},
    ),
    EvalCase(
        "view_image_and_notify",
        "Inspect assets/sample.png with your image viewer tool, then send the inspected image back to this thread with a short caption.",
        _v_view,
        {"assets/sample.png": _PNG},
    ),
)
CASES_BY_ID: dict[str, EvalCase] = {case.case_id: case for case in CASES}
