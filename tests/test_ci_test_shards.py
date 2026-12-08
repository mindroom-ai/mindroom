"""Exercise CI planning against Git history and collect a real xdist TIA map."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
from fnmatch import filter as matching_files
from pathlib import Path
from textwrap import dedent

import pytest

from scripts.testing import pytest_plan

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "scripts/testing/pytest_plan.py"


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "user.name=CI", "-c", "user.email=ci@example.com", *args],
        cwd=root,
        text=True,
    ).strip()


def _write(root: Path, path: str, content: str) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dedent(content), encoding="utf-8")


def _commit(root: Path, changes: dict[str, str]) -> str:
    for path, content in changes.items():
        _write(root, path, content)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "fixture snapshot")
    return _git(root, "rev-parse", "HEAD")


def _row(*paths: str, seconds: float = 1) -> dict:
    return {"executed": list(paths), "duration_s": seconds, "test_count": 1}


def _map(path: Path, sha: str, files: dict) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as out:
        json.dump({"schema_version": 1, "sha": sha, "python_version": "3.13", "files": files}, out)


def _plan(root: Path, output: Path, event: str, *flags: str, force_label: str = "false") -> dict[str, str]:
    summary = output.with_suffix(".md")
    output.unlink(missing_ok=True)
    summary.unlink(missing_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(PLAN),
            "--repo-root",
            str(root),
            "--event",
            event,
            "--output-github",
            str(output),
            "--summary-file",
            str(summary),
            *flags,
        ],
        check=True,
        env={**os.environ, "MINDROOM_FORCE_FULL_PYTEST": force_label},
        timeout=20,
    )
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert f"Pytest plan: {outputs['mode']}" in summary.read_text()
    return outputs


def _selected(outputs: dict[str, str]) -> list[str]:
    return [path for shard in json.loads(outputs["matrix"])["include"] for path in shard["files"]]


def test_real_full_plan_is_a_disjoint_partition(tmp_path: Path) -> None:
    """An ordinary test file belongs to exactly one non-empty shard; helper files do not run."""
    outputs = _plan(ROOT, tmp_path / "outputs", "workflow_dispatch")
    inventory = pytest_plan.discover_tests(ROOT)
    selected = _selected(outputs)
    assert outputs["mode"] == "full"
    assert outputs["shard_total"] == "6"
    assert len(selected) == len(inventory) > 1_000
    assert set(selected) == inventory
    assert "tests/test_helpers.py" not in selected
    assert len(outputs["matrix"].encode("utf-16-le")) < 500_000
    assert inventory >= pytest_plan._SOURCE_CHECKS
    for targets in pytest_plan._PATH_RULES.values():
        assert all(matching_files(inventory, pattern) for pattern in targets.split())


def test_cached_map_follows_imports_in_real_python_313_source(tmp_path: Path) -> None:
    """A change to a headless dependency reaches its consumer by parsing the PEP 696 importer."""
    consumer = "tests/test_headless.py"
    files = {consumer: _row("src/mindroom/headless.py"), "tests/test_ci_test_shards.py": _row()}
    tia_map = tmp_path / "tia.json.gz"
    _map(tia_map, _git(ROOT, "rev-parse", "HEAD"), files)
    cached = pytest_plan._read_map(tia_map)
    selected, _ = pytest_plan._select(ROOT, {"src/mindroom/_headless_team.py"}, set(files), cached["files"])
    assert selected == {consumer}


def test_changed_runnable_tests_also_select_their_consumers(tmp_path: Path) -> None:
    """Runnable modules can also be helpers; changing an ordinary leaf still only selects itself."""
    a, b, c, leaf = (f"tests/test_{name}.py" for name in ("a", "b", "c", "leaf"))
    files = {a: _row(), b: _row(), c: _row(a), leaf: _row()}
    for path in files:
        _write(tmp_path, path, "def test_ok(): pass\n")
    _write(tmp_path, a, "def helper(): pass\ndef test_ok(): helper()\n")
    _write(tmp_path, b, "from tests.test_a import helper\ndef test_importer(): helper()\n")
    inventory = pytest_plan.discover_tests(tmp_path)
    assert pytest_plan._select(tmp_path, {a}, inventory, files)[0] == {a, b, c}
    assert pytest_plan._select(tmp_path, {leaf}, inventory, files)[0] == {leaf}
    (tmp_path / a).unlink()
    assert pytest_plan._select(tmp_path, {a}, inventory - {a}, files)[0] == {b, c}
    (tmp_path / leaf).unlink()
    assert pytest_plan._select(tmp_path, {leaf}, inventory - {a, leaf}, files)[0] == set()


@pytest.mark.parametrize("path", ["tests/providers/claude_code/fake_claude.py", "src/pkg/parent_death_exec.py"])
def test_untracked_subprocess_python_fails_closed(tmp_path: Path, path: str) -> None:
    """An entrypoint invoked by filename is invisible to both monitoring and static imports."""
    files = {"tests/test_integration.py": _row(), "tests/test_conftest_imports.py": _row()}
    _write(tmp_path, path, "def main(): pass\n")
    _write(tmp_path, "tests/test_integration.py", f"import subprocess\ndef test_run(): subprocess.run([{path!r}])\n")
    _write(tmp_path, "tests/test_conftest_imports.py", "def test_ok(): pass\n")
    selected, reason = pytest_plan._select(tmp_path, {path}, set(files), files)
    assert selected == files.keys()
    assert reason == f"No tracked test consumers for Python file {path!r}"


def test_pr_selects_execution_static_and_new_test_edges(tmp_path: Path) -> None:
    """Mix mapped hits, relative imports, data and zero-hit modules, and paths absent at either end."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-qb", "main")
    runnable = "def test_ok(): pass\n"
    base = _commit(
        repo,
        {
            "src/pkg/worker.py": "def work(): return 1\n",
            "src/pkg/data.py": "VALUE = 1\n",
            "src/pkg/zero.py": "def never_called(): return 1\n",
            "src/pkg/consumer.py": "from . import data, zero\n",
            "src/pkg/deleted.py": "def old(): pass\n",
            "tests/test_dynamic.py": runnable,
            "tests/test_direct.py": "from pkg.worker import work\n" + runnable,
            "tests/test_via_importer.py": runnable,
            "tests/test_removed_source.py": runnable,
            "tests/test_unaffected.py": runnable,
            "tests/test_conftest_imports.py": runnable,
            "tests/test_api_placeholder.py": "class TestAPI:\n    def test_ok(self): pass\n",
            "tests/test_old_name.py": "async def test_old_name(): pass\n",
            "tests/test_unmapped.py": runnable,
            "tests/test_helpers.py": "def helper(): pass\n",
            "tests/test_helper_consumer.py": "from .test_helpers import helper\n" + runnable,
        },
    )
    _git(repo, "switch", "-qc", "pr")
    _git(repo, "mv", "tests/test_old_name.py", "tests/test_new_name.py")
    (repo / "src/pkg/deleted.py").unlink()
    head = _commit(
        repo,
        {
            "src/pkg/worker.py": "def work(): return 2\n",
            "src/pkg/data.py": "VALUE = 2\n",
            "src/pkg/zero.py": "def never_called(): return 2\n",
            "tests/test_helpers.py": "def helper(): return 2\n",
            "src/pkg/new.py": "def fresh(): pass\n",
            "tests/test_fresh.py": "from pkg.new import fresh\n" + runnable,
        },
    )
    _git(repo, "switch", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", head)
    files = {path: _row() for path in pytest_plan.discover_tests(repo)}
    for name in ("fresh", "new_name", "unmapped"):
        del files[f"tests/test_{name}.py"]
    files.update(
        {
            "tests/test_dynamic.py": _row("src/pkg/worker.py", "src/pkg/data.py"),
            "tests/test_via_importer.py": _row("src/pkg/consumer.py"),
            "tests/test_removed_source.py": _row("src/pkg/deleted.py"),
            "tests/test_old_name.py": _row(),
        },
    )
    tia_map = tmp_path / "tia.json.gz"
    _map(tia_map, base, files)
    outputs = _plan(repo, tmp_path / "outputs", "pull_request", "--tia-map", str(tia_map))
    assert outputs["mode"] == "tia"
    assert outputs["publish_map"] == "false"
    assert set(_selected(outputs)) == {
        f"tests/test_{name}.py"
        for name in (
            "dynamic",
            "direct",
            "via_importer",
            "removed_source",
            "conftest_imports",
            "new_name",
            "fresh",
            "unmapped",
            "helper_consumer",
        )
    }
    # Both ends of a rename are present in the diff; the deleted source remains resolvable through the map.
    assert {"tests/test_old_name.py", "tests/test_new_name.py", "src/pkg/deleted.py"} <= pytest_plan._changed(
        repo,
        base,
        head,
    )
    # Isolate the pure-data rule from the zero-hit fallback, so each edge is required independently.
    for name in ("data", "zero"):
        selected, _ = pytest_plan._select(repo, {f"src/pkg/{name}.py"}, pytest_plan.discover_tests(repo), files)
        assert "tests/test_via_importer.py" in selected
    selected, reason = pytest_plan._select(repo, {"tests/unknown_helper.py"}, pytest_plan.discover_tests(repo), files)
    assert selected == pytest_plan.discover_tests(repo)
    assert "No tracked test consumers" in reason


def test_stale_map_covers_both_intervals_and_pushes_are_full_or_skip(tmp_path: Path) -> None:
    """Exercise stale cache ancestry, manual override, a docs push, and a proven no-op."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-qb", "main")
    files = {f"tests/test_{name}.py": _row() for name in ("agents_md", "docs_frontmatter", "other")}
    cached = _commit(repo, dict.fromkeys(files, "def test_ok(): pass\n"))
    before = _commit(repo, {"docs/guide.md": "New docs\n"})
    _git(repo, "switch", "-qc", "pr", cached)
    pr_head = _commit(repo, {"AGENTS.md": "New guide\n"})
    _git(repo, "switch", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", pr_head)
    tia_map = tmp_path / "tia.json.gz"
    _map(tia_map, cached, files)
    output = tmp_path / "outputs"
    flags = ("--tia-map", str(tia_map))
    assert set(_selected(_plan(repo, output, "pull_request", *flags))) == set(files) - {"tests/test_other.py"}
    assert _plan(repo, output, "pull_request", *flags, "--force-full")["mode"] == "full"
    assert _plan(repo, output, "pull_request", *flags, force_label="true")["mode"] == "full"
    _map(tia_map, pr_head, files)
    unrelated = _plan(repo, output, "pull_request", *flags)
    assert unrelated["mode"] == "full"
    assert "ancestry" in unrelated["reason"]
    tia_map.write_bytes(b"not gzip")
    assert "invalid" in _plan(repo, output, "pull_request", *flags)["reason"]

    _git(repo, "switch", "-q", "--detach", before)
    _map(tia_map, cached, files)
    pushed = _plan(repo, output, "push", *flags, "--before", cached)
    assert pushed["mode"] == "full"
    assert pushed["publish_map"] == "true"
    assert set(_selected(pushed)) == set(files)
    assert _plan(repo, output, "push", *flags, "--before", "0" * 40)["mode"] == "full"
    assert "two-parent" in _plan(repo, output, "pull_request", *flags)["reason"]

    _map(tia_map, before, files)
    (repo / "tests/test_other.py").unlink()
    _commit(repo, {})
    skipped = _plan(repo, output, "push", *flags, "--before", before)
    assert skipped["mode"] == "skip"
    assert skipped["run_313"] == skipped["run_314"] == skipped["publish_map"] == "false"
    assert _selected(skipped) == []
    parent = _git(repo, "rev-parse", "HEAD")
    _commit(repo, {"uv.lock": "changed\n"})
    assert "Global invalidator" in _plan(repo, output, "push", *flags, "--before", parent)["reason"]


@pytest.mark.parametrize(
    ("path", "consumer"),
    [
        ("zensical.toml", "tests/test_docs_links.py"),
        ("tach.toml", "tests/test_tach_visibility.py"),
        ("frontend/src/test/fixtures/config-schema.json", "tests/test_config_schema.py"),
        ("frontend/src/components/Usage/__fixtures__/providerUsageContract.json", "tests/test_provider_limits.py"),
        ("macos/appcast.xml", "tests/test_desktop_native_packaging.py"),
        ("saas-platform/Dockerfile.platform-backend", "tests/test_mindroom_dockerfiles.py"),
        (".github/workflows/dashboard-tests.yml", "tests/test_ci_workflow_permissions.py"),
        ("skills/mindroom-docs/references/llms.txt", "tests/test_skills.py"),
        ("tests/fixtures/unclassified.json", None),
        ("skills/unclassified/SKILL.md", None),
    ],
)
def test_audited_rules_or_fail_closed(path: str, consumer: str | None) -> None:
    """Tests reading an audited path are selected; unknown paths can't silently skip the suite."""
    files = {name: _row() for name in (consumer, "tests/test_irrelevant.py") if name}
    selected, reason = pytest_plan._select(ROOT, {path}, set(files), files)
    assert selected == ({consumer} if consumer else set(files))
    assert ("No audited rule" in reason) == (consumer is None)


def test_shards_minimize_cost_using_actual_loads() -> None:
    """Tiny edits use 4 vCPUs, medium ones 8, while LPT balances a skewed full suite deterministically."""
    paths = [f"tests/test_{i:03}.py" for i in range(100)]
    small, wall, cost = pytest_plan.pack_shards({paths[0]}, set(paths), {})
    assert small["include"][0]["tier"] == "4vcpu"
    assert wall == pytest.approx(55.85)
    assert cost == 4
    medium, _, cost = pytest_plan.pack_shards(set(paths[:7]), set(paths), {})
    assert [entry["tier"] for entry in medium["include"]] == ["8vcpu"]
    assert cost == 24

    weights = {path: _row(seconds=i % 9 + 1) for i, path in enumerate(paths)}
    full, wall, cost = pytest_plan.pack_shards(set(paths), set(paths), weights)
    assert pytest_plan.pack_shards(set(paths), set(paths), dict(reversed(weights.items()))) == (full, wall, cost)
    shards = full["include"]
    assert len(shards) == 6
    assert {shard["tier"] for shard in shards} == {"16vcpu"}
    loads = [sum(weights[path]["duration_s"] for path in shard["files"]) for shard in shards]
    assert max(loads) - min(loads) <= 1
    assert wall <= 178
    assert cost == 6 * 16 * 3

    # When no plan meets the wall clock, keep six shards but sum their individual billing buckets.
    skewed = {path: _row(seconds=weight) for path, weight in zip(paths[:6], (85, 3, 3, 3, 3, 3), strict=True)}
    fallback, wall, cost = pytest_plan.pack_shards(set(skewed), set(skewed), skewed)
    assert len(fallback["include"]) == 6
    assert wall == pytest.approx(743.9)
    assert cost == (13 + 5 * 2) * 16


def test_probe_records_phases_and_revisits_in_real_workers_then_merges(tmp_path: Path) -> None:
    """Run A/B/A on each worker; a code location disabled in B must fire again on the revisit to A."""
    _write(tmp_path, "pytest.ini", "[pytest]\n")
    _write(tmp_path, "src/setup_edge.py", "def setup(): pass\n")
    _write(tmp_path, "src/edges.py", "def first(): pass\n")
    _write(tmp_path, "src/late.py", "def later(): pass\n")
    _write(tmp_path, "tests/teardown_helper.py", "def teardown(): pass\n")
    _write(
        tmp_path,
        "conftest.py",
        """
        import pytest
        from src.setup_edge import setup

        @pytest.fixture(autouse=True)
        def phases():
            setup()
            yield
            from teardown_helper import teardown
            teardown()

        @pytest.fixture
        def rendezvous(worker_group):
            from pathlib import Path
            from time import monotonic, sleep

            # Both workers must reach B, with their next A already reserved, before either can go idle.
            Path(f"ready-{worker_group}").touch()
            other = Path(f"ready-{1 - worker_group}")
            deadline = monotonic() + 10
            while not other.exists():
                assert monotonic() < deadline
                sleep(0.01)

        def pytest_collection_modifyitems(items):
            items.sort(key=lambda item: (item.callspec.id, item.name))
    """,
    )
    for name, calls in (("a", {"first": "first", "last": "later"}), ("b", {"intermediate": "later"})):
        test_file = "import pytest\nfrom src.edges import first\nfrom src.late import later\n"
        for phase, call in calls.items():
            fixtures = "worker_group, rendezvous" if phase == "intermediate" else "worker_group"
            test_file += f'\n@pytest.mark.parametrize("worker_group", [0, 1])\ndef test_{phase}({fixtures}): {call}()\n'
        _write(tmp_path, f"tests/test_{name}.py", test_file)
    _write(
        tmp_path,
        "tests/test_skipped.py",
        """
        import pytest
        @pytest.mark.skip
        @pytest.mark.parametrize("worker_group", [0, 1])
        def test_skip(worker_group): pass
    """,
    )
    shard = tmp_path / "reports/tia-shard-1"
    child_env = {
        **os.environ,
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_ADDOPTS": "",
        "PYTHONPATH": str(ROOT),
        "MINDROOM_TIA_OUT": str(shard),
    }
    pytest_args = [sys.executable, "-m", "pytest", "-p", "xdist.plugin", "-p", "scripts.testing.pytest_probe", "-q"]
    subprocess.run(
        [*pytest_args, "-n", "2", "--dist", "worksteal"],
        cwd=tmp_path,
        env=child_env,
        check=True,
        timeout=30,
    )
    assert {report.name for report in shard.iterdir()} == {"gw0.json", "gw1.json"}
    a = "tests/test_a.py"
    skipped = "tests/test_skipped.py"
    workers = [json.loads(report.read_text()) for report in shard.glob("*.json")]
    for report in workers:
        assert report[a]["executed"] == ["src/edges.py", "src/late.py", "src/setup_edge.py", "tests/teardown_helper.py"]
        assert report[a]["test_count"] == 2
        assert report[skipped]["test_count"] == 0
    output = tmp_path / "out/tia-map.json.gz"
    merge = [
        sys.executable,
        "-m",
        "scripts.testing.pytest_probe",
        "merge",
        "--input-dir",
        str(shard.parent),
        "--output",
        str(output),
        "--expected-shards",
        "2",
        "--sha",
        "a" * 40,
        "--python-version",
        "3.13",
        "--repo-root",
        str(tmp_path),
    ]
    result = subprocess.run(merge, capture_output=True, text=True, check=False, timeout=15)
    assert result.returncode != 0
    assert "Missing or empty TIA shard 2" in result.stderr
    second_shard = shard.parent / "tia-shard-2"
    child_env["MINDROOM_TIA_OUT"] = str(second_shard)
    subprocess.run([*pytest_args, "-n", "0", skipped], cwd=tmp_path, env=child_env, check=True, timeout=20)
    assert {report.name for report in second_shard.iterdir()} == {"master.json"}
    subprocess.run(merge, check=True, timeout=15)
    with gzip.open(output, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    assert data == {"schema_version": 1, "sha": "a" * 40, "python_version": "3.13", "files": data["files"]}
    assert data["files"][a] == {
        "executed": workers[0][a]["executed"],
        "duration_s": pytest.approx(sum(report[a]["duration_s"] for report in workers)),
        "test_count": 4,
    }
    assert data["files"][a]["duration_s"] > 0
    assert data["files"][skipped]["test_count"] == 0
