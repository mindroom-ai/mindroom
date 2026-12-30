"""Exercise CI planning against Git history and collect a real xdist TIA map."""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
import subprocess
import sys
from fnmatch import filter as matching_files
from pathlib import Path
from textwrap import dedent

import pytest
import yaml

from scripts.testing import pytest_plan, pytest_probe

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "scripts/testing/pytest_plan.py"


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "user.name=CI", "-c", "user.email=ci@example.com", *args],
        cwd=root,
        text=True,
    ).strip()


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-qb", "main")
    return repo


def _merge_into_main(repo: Path, head: str) -> None:
    _git(repo, "switch", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", head)


def _write(root: Path, path: str, content: str) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dedent(content), encoding="utf-8")


def _write_sources(root: Path, sources: dict[str, str]) -> None:
    for path, source in sources.items():
        _write(root, path, source)


def _commit(root: Path, changes: dict[str, str]) -> str:
    _write_sources(root, changes)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "fixture snapshot")
    return _git(root, "rev-parse", "HEAD")


def _row(
    *paths: str,
    seconds: float = 1,
    opened: tuple[str, ...] = (),
    dirs: tuple[str, ...] = (),
    spawns_subprocess: bool = False,
) -> dict:
    return {
        "executed": list(paths),
        "opened": list(opened),
        "dirs": list(dirs),
        "spawns_subprocess": spawns_subprocess,
        "skipped": False,
        "duration_s": seconds,
        "test_count": 1,
    }


def _map(path: Path, sha: str, files: dict, *, schema: int = 3, static_analysis: dict | None = None) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as out:
        json.dump(
            {
                "schema_version": schema,
                "sha": sha,
                "python_version": "3.13",
                "files": files,
                "static_analysis": static_analysis if static_analysis is not None else {},
            },
            out,
        )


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
    matrix = json.loads(outputs["matrix"])["include"]
    shards = [row["files"] for row in matrix]
    selected = [path for shard in shards for path in shard]
    assert all(shards)
    assert [row["shard_index"] for row in matrix] == list(range(1, int(outputs["shard_total"]) + 1))
    assert outputs["mode"] == "full"
    assert outputs["run_314"] == "true"
    assert outputs["shard_total"] == "6"
    assert {row["tier"] for row in matrix} == {"16vcpu"}
    assert len(selected) == len(inventory) > 1_000
    assert set(selected) == inventory
    assert "tests/test_helpers.py" not in selected
    assert len(outputs["matrix"].encode("utf-16-le")) < 500_000
    for targets in pytest_plan._PATH_RULES.values():
        assert all(matching_files(inventory, pattern) for pattern in targets.split())


def test_plan_stdout_matches_output_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """GitHub mode logs one summary line; plain mode prints only job outputs."""
    test = "tests/test_example.py"
    _write(tmp_path, test, "def test_ok(): pass\n")
    matrix = {"include": [{"shard": "1/1", "shard_index": 1, "tier": "4vcpu", "files": [test]}]}
    monkeypatch.setattr(pytest_plan, "pack_shards", lambda *_: (matrix, 61.24, 4.08))
    output = tmp_path / "outputs"
    summary = tmp_path / "summary.md"
    args = [str(PLAN), "--event", "workflow_dispatch", "--repo-root", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*args, "--output-github", str(output), "--summary-file", str(summary)])
    pytest_plan.main()
    assert capsys.readouterr().out == (
        "Pytest plan: mode=full files=1/1 shards=1 (4vcpu) wall=61.2s cost=4.1vcpu-min reason=Full suite requested\n"
    )
    assert "wall-clock on AWS Spot: **61.2 s**\n- Estimated cost: **4.1 vCPU-min**" in summary.read_text()

    monkeypatch.setattr(sys, "argv", args)
    pytest_plan.main()
    stdout = capsys.readouterr().out
    assert stdout == output.read_text(encoding="utf-8")
    keys = dict(line.split("=", 1) for line in stdout.splitlines()).keys()
    assert keys == {"mode", "reason", "run_313", "run_314", "publish_map", "shard_total", "matrix"}


def test_discovery_keeps_unittest_and_reexported_pytest_classes(tmp_path: Path) -> None:
    """A full plan must include tests collected without a local top-level test definition."""
    parser, facade = "tests/test_parser.py", "tests/test_facade.py"
    _write(
        tmp_path,
        parser,
        """
        import unittest

        class ParserTests(unittest.TestCase):
            def test_empty(self): pass
    """,
    )
    _write(tmp_path, "tests/cases.py", "class TestExported:\n    def test_exported(self): pass\n")
    _write(tmp_path, facade, "from cases import TestExported\n")
    _write(tmp_path, "tests/test_helpers.py", "def helper(): pass\n")
    assert pytest_plan.discover_tests(tmp_path) == {parser, facade}
    helper = subprocess.run(
        [sys.executable, "-m", "pytest", "-n", "0", "--collect-only", "--noconftest", "tests/test_helpers.py"],
        cwd=ROOT,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert helper.returncode == pytest.ExitCode.NO_TESTS_COLLECTED, helper.stdout + helper.stderr


def test_mixed_constant_and_function_imports_reach_runtime_consumers(tmp_path: Path) -> None:
    """Execution of b.helper() in one test does not account for every use of b.TIMEOUT."""
    a, b = "src/pkg/a.py", "src/pkg/b.py"
    _write(tmp_path, a, "from .b import TIMEOUT\ndef go(): return TIMEOUT\n")
    _write(tmp_path, b, "TIMEOUT = 5\ndef helper(): pass\n")
    files = {"tests/test_a.py": _row(a), "tests/test_b.py": _row(b), "tests/test_other.py": _row()}
    selected, _ = pytest_plan._select(tmp_path, {b}, set(files), files)
    assert selected == {"tests/test_a.py", "tests/test_b.py"}


@pytest.mark.parametrize(
    ("statement", "signature", "read"),
    [
        ("from pkg import facade", "", "assert facade.TIMEOUT == 5"),
        ("import pkg.facade", "", "assert pkg.facade.TIMEOUT == 5"),
        ("import pkg.facade as alias", "", "assert alias.TIMEOUT == 5"),
        ("from pkg import facade", "", "assert getattr(facade, 'TIMEOUT') == 5"),
        ("import pkg.facade", "", "assert getattr(pkg.facade, 'TIMEOUT') == 5"),
        ("from pkg import facade", "monkeypatch", "monkeypatch.setattr(facade, 'TIMEOUT', 9)"),
    ],
)
def test_qualified_and_dynamic_reads_follow_only_the_relevant_reexports(
    tmp_path: Path,
    statement: str,
    signature: str,
    read: str,
) -> None:
    """One named consumer of TIMEOUT must not inherit opaque readers' dependencies on OTHER."""
    impl, other = "src/pkg/impl.py", "src/other.py"
    _write(tmp_path, impl, "TIMEOUT = 5\ndef helper(): return 1\n")
    _write(tmp_path, other, "OTHER = 1\n")
    _write(tmp_path, "src/pkg/__init__.py", "")
    _write(tmp_path, "src/pkg/facade.py", "from pkg.impl import TIMEOUT\nfrom other import OTHER\n")
    prefix = "from pkg import facade\n"
    opaque = {
        "getattr": prefix + "def test_timeout(): assert getattr(facade, NAME) == 5\nNAME = 'TIMEOUT'\n",
        "vars": "import pkg.facade\ndef test_timeout(): assert vars(pkg.facade)['TIMEOUT'] == 5\n",
        "indirect": "from reader import read\ndef test_timeout(): assert read('TIMEOUT') == 5\n",
    }
    _write(tmp_path, "src/reader.py", prefix + "def read(name): return getattr(facade, name)\n")
    sources = opaque | {
        "api": f"{statement}\ndef test_timeout({signature}): {read}\n",
        "impl": "from pkg.impl import helper\ndef test_helper(): assert helper() == 1\n",
        "typing": prefix + "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    vars(facade)\n",
        "unrelated": "def test_ok(): pass\n",
    }
    _write_sources(tmp_path, {f"tests/test_{name}.py": source for name, source in sources.items()})
    tests = pytest_plan.discover_tests(tmp_path)
    matched = pytest_plan._python_tests(tmp_path, {impl, other}, tests, {impl: {"tests/test_impl.py"}})
    assert matched[impl] == {f"tests/test_{name}.py" for name in opaque.keys() | {"api", "impl", "typing"}}
    assert matched[other] == {f"tests/test_{name}.py" for name in opaque}


def test_reexported_modules_preserve_direct_and_transitive_consumers(tmp_path: Path) -> None:
    """A re-exported module keeps its dependencies even when its public name is not a module path."""
    impl, inner, other = (f"src/pkg/{name}.py" for name in ("impl", "inner_impl", "other_impl"))
    sources = {
        "src/pkg/__init__.py": "",
        impl: "TIMEOUT = 5\ndef helper(): return 1\n",
        inner: "RETRIES = 3\n",
        other: "OTHER = 9\n",
        "src/pkg/settings.py": "from pkg.impl import TIMEOUT\nfrom pkg import inner\n",
        "src/pkg/inner.py": "from pkg.inner_impl import RETRIES\n",
        "src/pkg/unused.py": "from pkg.other_impl import OTHER\n",
        "src/pkg/api.py": "from pkg import settings, unused\n",
        "src/pkg/public.py": "from pkg.api import settings\n",
        "tests/test_api.py": "from pkg.api import settings\ndef test_timeout(): assert settings.TIMEOUT == 5\n",
        "tests/test_public.py": """
            from pkg.public import settings as config

            def test_config():
                assert config.TIMEOUT == 5
                assert config.inner.RETRIES == 3
        """,
        "tests/test_impl.py": "from pkg.impl import helper\ndef test_helper(): assert helper() == 1\n",
        "tests/test_shadowing.py": """
            from types import SimpleNamespace
            from pkg import settings

            def attributes(settings):
                return vars(settings)

            def test_shadowed_parameter():
                assert settings.__name__ == "pkg.settings"
                assert attributes(SimpleNamespace(local=1)) == {"local": 1}
        """,
        "tests/test_other.py": "from pkg.other_impl import OTHER\ndef test_other(): assert OTHER == 9\n",
    }
    _write_sources(tmp_path, sources)
    tests = pytest_plan.discover_tests(tmp_path)
    matched = pytest_plan._python_tests(tmp_path, {impl, inner, other}, tests, {impl: {"tests/test_impl.py"}})
    public = {"tests/test_api.py", "tests/test_public.py"}
    assert matched[impl] == public | {"tests/test_impl.py"}
    assert matched[inner] == public
    assert matched[other] == {"tests/test_other.py"}


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_opaque_module_reads_follow_lexical_imports(tmp_path: Path, warm: bool) -> None:
    """Unrelated imports cannot unshadow parameters, but imports in the body can rebind them."""
    repo = _init_repo(tmp_path)
    settings, other = "src/mindroom/settings_impl.py", "src/mindroom/other_impl.py"
    unrelated, direct, nested, consumer = (
        f"tests/test_{name}.py" for name in ("unrelated", "direct", "nested", "consumer")
    )
    _commit(
        repo,
        {
            settings: "VALUE = 1\n",
            other: "VALUE = 1\n",
            "src/mindroom/settings.py": "from mindroom.settings_impl import VALUE\n",
            "src/mindroom/other.py": "from mindroom.other_impl import VALUE\n",
            unrelated: """
                import mindroom.settings as settings

                def external():
                    import external as settings

                def other(settings):
                    return vars(settings)
            """,
            direct: """
                import mindroom.settings as settings

                def f(settings):
                    import mindroom.other as settings
                    return vars(settings)
            """,
            nested: """
                import mindroom.settings as settings

                def outer(settings):
                    vars(settings)

                    def inner():
                        import mindroom.other as settings
                        return vars(settings)

                    return inner()
            """,
            consumer: "import mindroom.settings_impl\nimport mindroom.other_impl\n",
        },
    )
    cache = pytest_plan.build_static_analysis(repo) if warm else None
    _commit(repo, {settings: "VALUE = 2\n", other: "VALUE = 2\n"})
    tests = pytest_plan.discover_tests(repo)
    assert pytest_plan._python_tests(repo, {settings, other}, tests, {}, cache) == {
        settings: {consumer},
        other: {consumer, direct, nested},
    }


def test_module_values_propagate_through_reexports_but_not_typing_edges(tmp_path: Path) -> None:
    """Follow package, implicit and explicit exports through module-level values, not typing-only uses."""
    impl = "src/pkg/_impl.py"
    sources = {
        impl: "def get(): return 5\n",
        "src/pkg/__init__.py": "from ._impl import get as getter\n",
        "src/facade.py": "from pkg import getter as provide\n",  # implicit re-export
        "src/relay.py": "from facade import *\n",  # star re-export
        "src/public.py": "from relay import provide as get_timeout\n__all__ = ['get_timeout']\n",
        "src/consumer.py": """
            import typing
            from public import get_timeout
            if typing.TYPE_CHECKING:
                from missing import NeverUsed
            else:
                class Settings:
                    TIMEOUT = get_timeout()
            def go(timeout=Settings.TIMEOUT): return timeout
        """,
        "src/forward.py": "from consumer import Settings\ndef go(): return Settings.TIMEOUT\n",
        "src/typing_only.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from pkg._impl import get\n",
        "src/runtime_only.py": """
            import typing
            def go():
                if not typing.TYPE_CHECKING:
                    from pkg._impl import get
                return get()
        """,
        "tests/test_consumer.py": "from forward import go\n",
    }
    _write_sources(tmp_path, sources)
    files = {
        "tests/test_consumer.py": _row("src/forward.py"),
        "tests/test_typing.py": _row("src/typing_only.py"),
        "tests/test_runtime.py": _row("src/runtime_only.py"),
    }
    assert pytest_plan._select(tmp_path, {impl}, set(files), files)[0] == set(files) - {"tests/test_typing.py"}


def test_runtime_imports_only_propagate_one_hop(tmp_path: Path) -> None:
    """Function bodies alone are not module-level uses; do not grow the full reverse closure."""
    changed = "src/changed.py"
    _write(tmp_path, changed, "def get(): return 5\n")
    _write(tmp_path, "src/middle.py", "from changed import get\ndef work(): return get()\n")
    _write(tmp_path, "src/leaf.py", "from middle import work\ndef run(): return work()\n")
    reverse = {"src/middle.py": {"tests/test_middle.py"}, "src/leaf.py": {"tests/test_leaf.py"}}
    assert pytest_plan._python_tests(tmp_path, {changed}, set().union(*reverse.values()), reverse) == {
        changed: {"tests/test_middle.py"},
    }


def test_cached_map_follows_imports_in_real_python_313_source(tmp_path: Path) -> None:
    """Parse PEP 696 source and follow real imports and fixture patch targets."""
    headless = "tests/test_headless.py"
    emoji = "tests/test_command_with_emoji.py"
    api = "tests/api/test_connections_auth.py"
    constants = "src/mindroom/constants.py"
    team = "src/mindroom/headless_runtime/team.py"
    sandbox_runner = "src/mindroom/api/sandbox_runner.py"
    files = {
        headless: _row("src/mindroom/headless.py"),
        emoji: _row("src/mindroom/commands/parsing.py"),
        api: _row("tests/api/conftest.py"),
        "tests/test_ci_test_shards.py": _row(constants),
    }
    tia_map = tmp_path / "tia.json.gz"
    _map(tia_map, _git(ROOT, "rev-parse", "HEAD"), files)
    cached = pytest_plan._read_map(tia_map)["files"]
    reverse = pytest_plan._reverse(cached, set(cached), "executed")
    changed = {team, constants, sandbox_runner}
    # Exercise the real dependency chains without compiling the entire checkout in one test.
    _write_sources(tmp_path, {path: (ROOT / path).read_text(encoding="utf-8") for path in changed | reverse.keys()})
    matched = pytest_plan._python_tests(tmp_path, changed, set(cached), reverse)
    assert headless in matched[team]
    assert emoji in matched[constants]
    assert api in matched[sandbox_runner]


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
    integration = "tests/test_integration.py"
    files = {
        integration: _row(spawns_subprocess=True),
        "tests/test_scan.py": _row(opened=(path,), dirs=(str(Path(path).parent),)),
        "tests/test_leaf.py": _row(),
    }
    _write(tmp_path, path, "def main(): pass\n")
    _write(tmp_path, integration, f"import subprocess\ndef test_run(): subprocess.run([{path!r}])\n")
    selected, reason = pytest_plan._select(tmp_path, {path}, set(files), files)
    assert selected == files.keys()
    assert reason == f"No tracked test consumers for Python file {path!r}"


def test_pr_selects_execution_static_and_new_test_edges(tmp_path: Path) -> None:
    """Mix mapped hits, relative imports, data and zero-hit modules, and paths absent at either end."""
    repo = _init_repo(tmp_path)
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
            **dict.fromkeys(pytest_plan._TESTS_314, runnable),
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
    _merge_into_main(repo, head)
    inventory = pytest_plan.discover_tests(repo)
    files = {path: _row() for path in inventory}
    for name in ("fresh", "new_name", "unmapped"):
        del files[f"tests/test_{name}.py"]
    files.update(
        {
            "tests/test_dynamic.py": _row("src/pkg/worker.py", "src/pkg/data.py", opened=("src/pkg/zero.py",)),
            "tests/test_conftest_imports.py": _row(dirs=("src",)),
            "tests/test_via_importer.py": _row("src/pkg/consumer.py"),
            "tests/test_removed_source.py": _row("src/pkg/deleted.py"),
            "tests/test_old_name.py": _row(),
        },
    )
    tia_map = tmp_path / "tia.json.gz"
    _map(tia_map, base, files)
    outputs = _plan(repo, tmp_path / "outputs", "pull_request", "--tia-map", str(tia_map))
    assert outputs["mode"] == "tia"
    assert outputs["run_314"] == "false"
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
    # Both module-scope imports reach the runtime consumer independently.
    for name in ("data", "zero"):
        selected, _ = pytest_plan._select(repo, {f"src/pkg/{name}.py"}, inventory, files)
        assert "tests/test_via_importer.py" in selected
    selected, reason = pytest_plan._select(repo, {"tests/unknown_helper.py"}, inventory, files)
    assert selected == inventory
    assert "No tracked test consumers" in reason


def test_stale_map_covers_both_intervals_and_pushes_are_full_or_skip(tmp_path: Path) -> None:
    """Exercise stale cache ancestry, manual override, a docs push, and a proven no-op."""
    repo = _init_repo(tmp_path)
    paths = {f"tests/test_{name}.py" for name in ("agents_md", "docs_frontmatter", "other")} | pytest_plan._TESTS_314
    files = {path: _row() for path in paths}
    cached = _commit(repo, dict.fromkeys(files, "def test_ok(): pass\n"))
    before = _commit(repo, {"docs/guide.md": "New docs\n"})
    _git(repo, "switch", "-qc", "pr", cached)
    pr_head = _commit(repo, {"AGENTS.md": "New guide\n"})
    _merge_into_main(repo, pr_head)
    tia_map = tmp_path / "tia.json.gz"
    _map(tia_map, cached, files)
    output = tmp_path / "outputs"
    flags = ("--tia-map", str(tia_map))
    assert set(_selected(_plan(repo, output, "pull_request", *flags))) == {
        "tests/test_agents_md.py",
        "tests/test_docs_frontmatter.py",
    }
    assert _plan(repo, output, "pull_request", *flags, "--force-full")["mode"] == "full"
    assert _plan(repo, output, "pull_request", *flags, force_label="true")["mode"] == "full"
    _map(tia_map, pr_head, files)
    unrelated = _plan(repo, output, "pull_request", *flags)
    assert unrelated["mode"] == "full"
    assert "ancestry" in unrelated["reason"]
    # A map for the merge commit itself is newer than its first parent (the PR base).
    _map(tia_map, _git(repo, "rev-parse", "HEAD"), files)
    newer_than_base = _plan(repo, output, "pull_request", *flags)
    assert newer_than_base["mode"] == "full"
    assert "ancestry" in newer_than_base["reason"]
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


def test_cache_restore_keys_follow_first_parent_history(tmp_path: Path) -> None:
    """Both restore attempts stay within the cache action's 10-key limit and preserve ancestry order."""
    repo = _init_repo(tmp_path)
    main = [_commit(repo, {"main.txt": str(i)}) for i in range(18)]
    _git(repo, "switch", "-qc", "side", main[-3])
    side = _commit(repo, {"side.txt": "side"})
    _merge_into_main(repo, side)
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "switch", "-qc", "pr", base)
    pr = _commit(repo, {"pr.txt": "pr"})
    _merge_into_main(repo, pr)
    merge = _git(repo, "rev-parse", "HEAD")
    _commit(repo, {"main.txt": "newer than PR"})
    step = next(
        step
        for step in yaml.safe_load((ROOT / ".github/workflows/pytest.yml").read_text())["jobs"]["plan"]["steps"]
        if step.get("id") == "tia_keys"
    )
    output = tmp_path / "github-output"
    for event, checkout, key_base, ancestors in (
        ("pull_request", merge, base, main[::-1]),
        ("pull_request", pr, pr, [base, *main[::-1]]),
        ("push", merge, merge, [base, *main[::-1]]),
        ("push", main[0], main[0], []),
        ("push", main[9], main[9], main[:9][::-1]),
        ("push", main[10], main[10], main[:10][::-1]),
    ):
        output.unlink(missing_ok=True)
        _git(repo, "switch", "-q", "--detach", checkout)
        subprocess.run(
            ["/bin/bash" if sys.platform == "darwin" else "bash", "-euo", "pipefail", "-c", step["run"]],
            cwd=repo,
            check=True,
            timeout=10,
            env={**os.environ, "BASH_ENV": "", "GITHUB_EVENT_NAME": event, "GITHUB_OUTPUT": str(output)},
        )
        primary = [
            f"key=tia-map-v3-{key_base}",
            "restore_keys<<EOF",
            *(f"tia-map-v3-{sha}" for sha in ancestors[:9]),
            "EOF",
        ]
        fallback = (
            [
                f"fallback_key=tia-map-v3-{ancestors[9]}",
                "fallback_restore_keys<<EOF",
                *(f"tia-map-v3-{sha}" for sha in ancestors[10:15]),
                "EOF",
            ]
            if len(ancestors) > 9
            else []
        )
        assert output.read_text().splitlines() == primary + fallback


def test_no_renames_diff_reports_changed_paths_without_copy_sources(tmp_path: Path) -> None:
    """A move includes both ends, while a copy does not change the original path."""
    repo = _init_repo(tmp_path)
    base = _commit(
        repo,
        {"move-from": "move me\n", "copy-from": "copy me\n", "removed": "remove me\n", "edit": "old\n"},
    )
    moved, copied = "move\tto", "copy\nto"
    _git(repo, "mv", "move-from", moved)
    (repo / "removed").unlink()
    head = _commit(repo, {copied: "copy me\n", "edit": "new\n", "new": "unrelated\n"})
    detected = _git(repo, "diff", "--name-status", "-M", "-C", "--find-copies-harder", "-z", base, head)
    assert {"R100", "C100"} <= set(detected.split("\0"))
    assert pytest_plan._changed(repo, base, head) == {"move-from", moved, copied, "removed", "edit", "new"}


@pytest.mark.parametrize(
    ("miss", "source"),
    [("added", "def invalid(:\n"), ("dirty", "return\n"), ("symlink", "return\n")],
)
def test_malformed_python_fixture_falls_back_to_full_plan(tmp_path: Path, miss: str, source: str) -> None:
    """An invalid Python fixture must not prevent the plan from handing control to pytest."""
    repo = _init_repo(tmp_path)
    test = "tests/test_fixture.py"
    invalid = "tests/fixtures/invalid_plugin.py"
    initial = {test: "def test_ok(): pass\n"}
    if miss != "added":
        initial[invalid] = "VALUE = 1\n"
    base = _commit(repo, initial)
    cache = pytest_plan.build_static_analysis(repo)
    _git(repo, "switch", "-qc", "pr")
    if miss == "symlink":
        outside = tmp_path / "external.py"
        outside.write_text(source)
        (repo / invalid).unlink()
        (repo / invalid).symlink_to(outside)
    changes = {invalid: source} if miss == "added" else {test: "def test_ok(): assert True\n"}
    _merge_into_main(repo, _commit(repo, changes))
    if miss == "dirty":
        _write(repo, invalid, source)
    elif miss == "symlink":
        # Even an otherwise matching cache identity must never stand in for the symlink target.
        cache[invalid]["blob"] = _git(repo, "rev-parse", f"HEAD:{invalid}")
    tia_map = tmp_path / "tia.json.gz"
    _map(tia_map, base, {test: _row()}, static_analysis=cache)
    outputs = _plan(repo, tmp_path / "outputs", "pull_request", "--tia-map", str(tia_map))
    assert outputs["mode"] == "full"
    assert outputs["reason"] == f"Cannot parse Python file {invalid!r}"
    assert _selected(outputs) == [test]


def test_static_cache_resolves_against_a_new_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Clean, unchanged importers need no compilation when their targets become real modules."""
    repo = _init_repo(tmp_path)
    target, caller = "src/pkg/added.py", "src/pkg/caller.py"
    literal, direct, unrelated = (f"tests/test_{name}.py" for name in ("literal", "direct", "other"))
    _commit(
        repo,
        {
            caller: "from pkg import added\nDEFAULT = added.option()\n",
            direct: "from pkg import added\ndef test_option(): assert added.option() == 1\n",
            literal: 'def test_option(): return "pkg." + "ab"[0] + "d" * 2 + "ed"\n',
            unrelated: "def test_ok(): pass\n",
        },
    )
    cache = pytest_plan.build_static_analysis(repo)
    _commit(repo, {target: "def option(): return 1\n"})
    fresh = pytest_plan._importers(repo, {target})
    parse = pytest_plan._parse_python

    def parse_only_new(source: bytes, path: str) -> tuple:
        assert path == target
        return parse(source, path)

    monkeypatch.setattr(pytest_plan, "_parse_python", parse_only_new)
    runtime, _, top_callers = warm = pytest_plan._importers(repo, {target}, cache)
    assert warm == fresh
    assert runtime[target] == {caller, direct, literal}
    assert top_callers[target] == {caller}


def test_tia_shard_upload_supports_workflow_reruns() -> None:
    """Reruns reuse the run ID and may need reports from earlier attempts."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/pytest.yml").read_text())
    [upload] = [
        step["with"]
        for step in workflow["jobs"]["test"]["steps"]
        if step.get("uses", "").startswith("actions/upload-artifact@") and step["with"]["name"].startswith("tia-shard-")
    ]
    assert upload["overwrite"] is True
    assert upload["retention-days"] == 7


def test_314_guard_paths_match_workflow() -> None:
    """The 3.14 job runs exactly the tests that the planner guards."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/pytest.yml").read_text())
    [command] = [
        step["run"].split() for step in workflow["jobs"]["test-314"]["steps"] if "uv run pytest " in step.get("run", "")
    ]
    assert command[:3] == ["uv", "run", "pytest"]
    assert sorted(command[3:]) == sorted(pytest_plan._TESTS_314)


@pytest.mark.parametrize(("case", "run_314"), [("selected", "true"), ("unaffected", "false"), ("missing", "true")])
def test_314_runs_for_selected_or_missing_guarded_tests(tmp_path: Path, case: str, run_314: str) -> None:
    """Missing files must reach the 3.14 job even when none of its remaining tests were selected."""
    repo = _init_repo(tmp_path)
    tool = min(pytest_plan._TESTS_314)
    other = "tests/test_other.py"
    paths = pytest_plan._TESTS_314 | {other}
    runnable = "def test_ok(): pass\n"
    base = _commit(repo, dict.fromkeys(paths, runnable))
    _git(repo, "switch", "-qc", "pr")
    if case == "missing":
        (repo / tool).unlink()
    changed = tool if case == "selected" else other
    head = _commit(repo, {changed: runnable + "# changed\n"})
    _merge_into_main(repo, head)
    tia_map = tmp_path / "tia.json.gz"
    _map(tia_map, base, {path: _row() for path in paths})
    outputs = _plan(repo, tmp_path / "outputs", "pull_request", "--tia-map", str(tia_map))
    assert outputs["mode"] == "tia"
    assert _selected(outputs) == [changed]
    assert outputs["run_314"] == run_314


@pytest.mark.parametrize(
    ("path", "consumer"),
    [
        ("zensical.toml", "tests/test_docs_links.py"),
        ("tach.toml", "tests/test_tach_visibility.py"),
        ("frontend/src/test/fixtures/config-schema.json", "tests/test_config_schema.py"),
        ("frontend/src/components/Usage/__fixtures__/providerUsageContract.json", "tests/test_provider_limits.py"),
        ("macos/appcast.xml", "tests/test_desktop_native_packaging.py"),
        ("saas-platform/Dockerfile.platform-backend", "tests/test_mindroom_dockerfiles.py"),
        ("saas-platform/platform-backend/uv.lock", "tests/test_ci_workflow_permissions.py"),
        ("cluster/k8s/kind/build_load_images.sh", "tests/test_kind_build_load_images.py"),
        ("cluster/k8s/runtime/values.yaml", "tests/test_runtime_chart_layered_values.py"),
        ("cluster/k8s/instance/default-config.yaml", "tests/test_model_defaults.py"),
        ("cluster/k8s/client/templates/configmap-config.yaml", "tests/test_helm_client_chart_config.py"),
        ("cluster/k8s/platform/templates/ingress.yaml", "tests/test_helm_instance_worker_isolation.py"),
        ("cluster/k8s/matrixrtc/values.yaml", "tests/test_helm_matrixrtc_chart.py"),
        ("cluster/k8s/tuwunel/values.yaml", "tests/test_helm_tuwunel_chart_settings.py"),
        ("cluster/terraform/terraform-k8s/hcloud-microos-snapshots.pkr.hcl", "tests/test_microos_snapshot_template.py"),
        ("cluster/scripts/db/apply-migration.sh", "tests/test_apply_migration_script.py"),
        ("scripts/smoke_mindroom_stack.py", "tests/test_smoke_mindroom_stack.py"),
        ("scripts/smoke_helpers.py", "tests/test_model_defaults.py"),
        (".github/workflows/dashboard-tests.yml", "tests/test_ci_workflow_permissions.py"),
        ("skills/mindroom-docs/references/llms.txt", "tests/test_skills.py"),
        ("vulture_whitelist.py", "tests/test_vulture_whitelist.py"),
        ("src/mindroom/tools_metadata.json", "tests/test_model_defaults.py"),
        ("src/mindroom/desktop/browser_extension/manifest.json", "tests/test_desktop_extension_cdp_relay.py"),
        ("tests/fixtures/agno_parity/summary.json", "tests/test_compaction_summary_golden.py"),
        ("evals/code_mode/run.py", "tests/evals/test_code_mode.py"),
        ("evals/memory_recall/run.py", "tests/evals/test_memory_recall_run.py"),
        ("evals/memory_recall/turns.py", "tests/test_prompt_cache_review.py"),
        ("evals/tool_calling/run.py", "tests/evals/test_tool_calling.py"),
        ("tailnet-gateway/testdata/status.json", "tests/api/test_tailnet_ssh_gateway_api.py"),
        (".github/scripts/dependency-license-allowlist.toml", "tests/test_check_dependency_licenses.py"),
        ("scripts/testing/fuzz_live_matrix.py", "tests/test_live_matrix_fuzz_sync_mode.py"),
        ("scripts/utilities/import_slack_emoji.py", "tests/test_import_slack_emoji.py"),
        ("local/instances/deploy/bridge.py", "tests/test_local_bridge_instructions.py"),
        ("local/instances/deploy/docker-compose.yml", "tests/test_live_matrix_fuzz.py"),
        ("tests/fixtures/dedicated_worker_launch/docker_shared.json", "tests/test_dedicated_worker_launch_goldens.py"),
        ("tests/fixtures/unclassified.json", None),
        ("tests/live_frames/fixtures/unclassified.json", None),
        ("skills/unclassified/SKILL.md", None),
        ("cluster/k8s/cert-manager/cluster-issuer-prod.yaml", None),
        ("scripts/unclassified.py", None),
    ],
)
def test_audited_rules_or_fail_closed(path: str, consumer: str | None) -> None:
    """Tests reading an audited path are selected; unknown paths can't silently skip the suite."""
    owners = {consumer} if consumer else set()
    if targets := pytest_plan._PATH_RULES.get(path):
        owners.update(set(targets.split()) & pytest_plan.discover_tests(ROOT))
    files = {name: _row() for name in owners | {"tests/test_irrelevant.py"}}
    selected, reason = pytest_plan._select(ROOT, {path}, set(files), files)
    assert selected == (owners if consumer else set(files))
    assert ("No audited rule" in reason) == (consumer is None)


@pytest.mark.parametrize(
    ("path", "targets"),
    [
        ("tests/live_frames/fixtures/live-markdown-parity-v1.json", "tests/live_frames/test_markdown_parity.py"),
        ("tests/fixtures/helper_usage_rows.json", "tests/test_helper_usage_rows.py"),
        (
            "local/instances/deploy/Dockerfile.mindroom",
            "tests/test_mindroom_dockerfiles.py tests/test_worker_browser_proxy.py tests/test_local_instance_deploy.py "
            "tests/test_kind_build_load_images.py tests/test_live_matrix_fuzz.py",
        ),
        (
            "local/instances/deploy/Dockerfile.mindroom-minimal",
            "tests/test_mindroom_dockerfiles.py tests/test_kind_build_load_images.py tests/test_live_matrix_fuzz.py",
        ),
        ("README.md", "tests/test_docs_links.py tests/test_release_workflow.py tests/test_ci_test_shards.py"),
        (".github/plugin-fleet.json", "tests/test_plugin_check.py"),
        ("scripts/sync_config.py", "tests/test_model_defaults.py tests/test_reexport_ratchet.py"),
        (
            "scripts/check_vulture.py",
            "tests/test_vulture_whitelist.py tests/test_model_defaults.py tests/test_reexport_ratchet.py",
        ),
        ("scripts/check_schema_usage.py", "tests/test_model_defaults.py tests/test_reexport_ratchet.py"),
        (
            "scripts/local_mindroom_provisioning_service.py",
            "tests/test_local_mindroom_provisioning_service.py tests/test_cli_setup_matrix.py "
            "tests/test_model_defaults.py tests/test_reexport_ratchet.py",
        ),
        ("scripts/local_mindroom_provisioning_service.nix", "tests/test_local_mindroom_provisioning_service.py"),
        (
            "scripts/test-worker-computer.py",
            "tests/test_worker_computer_acceptance.py tests/test_model_defaults.py tests/test_reexport_ratchet.py",
        ),
        ("scripts/README.md", "tests/test_live_matrix_fuzz.py"),
        ("tests/fixtures/thread-workflow-cases.json", "tests/test_thread_workflow.py"),
        (
            "tests/fixtures/tool-positions-v1.json",
            "tests/test_conversation_hydration.py tests/test_matrix_api_tool.py tests/test_matrix_message_tool.py "
            "tests/test_matrix_user_tool.py tests/test_response_delivery_gateway.py "
            "tests/test_thread_export_projected_history.py tests/test_thread_move_tool.py tests/test_tool_positions.py",
        ),
        ("tests/live_frames/fixtures/live-frames-v1.json", "tests/live_frames/test_frames.py"),
        ("tests/live_frames/fixtures/subagent-frames-v1.json", "tests/live_frames/test_subagents.py"),
        ("justfile", "tests/test_local_matrix_reset.py tests/test_live_matrix_fuzz.py"),
    ],
)
def test_exact_audited_rules_require_all_owners(path: str, targets: str) -> None:
    """Exact rules add to observed edges but cannot silently drop any declared owner."""
    owners = set(targets.split())
    reader, watcher, unrelated = (f"tests/test_{name}.py" for name in ("reader", "watcher", "unrelated"))
    files = dict.fromkeys(owners, _row()) | {
        reader: _row(opened=(path,)),
        watcher: _row(dirs=(Path(path).parent.as_posix(),)),
        unrelated: _row(),
    }
    assert pytest_plan._select(ROOT, {path}, set(files), files)[0] == owners | {reader, watcher}

    del files[min(owners)]
    selected, reason = pytest_plan._select(ROOT, {path}, set(files), files)
    assert selected == files.keys()
    assert min(owners) in reason


@pytest.mark.parametrize("path", [".pre-commit-config.yaml", "tests/README.md", "tests/workflow_live/README.md"])
def test_zero_consumer_audited_rules_skip_without_observed_edges(tmp_path: Path, path: str) -> None:
    """An audited zero-consumer change skips pytest instead of falling back to full."""
    repo = _init_repo(tmp_path)
    test = "tests/test_other.py"
    base = _commit(repo, {test: "def test_ok(): pass\n", path: "Before\n"})
    _git(repo, "switch", "-qc", "pr")
    _commit(repo, {path: "After\n"})
    _merge_into_main(repo, "pr")
    tia_map = tmp_path / "tia-map.json.gz"
    _map(tia_map, base, {test: _row()})

    outputs = _plan(repo, tmp_path / "outputs", "pull_request", "--tia-map", str(tia_map))
    assert outputs["mode"] == "skip"
    assert outputs["reason"] == "No affected test files"
    assert _selected(outputs) == []


def test_shards_minimize_cost_using_actual_loads() -> None:
    """Small plans use cheaper runners, while LPT balances a skewed full suite deterministically."""
    paths = [f"tests/test_{i:03}.py" for i in range(100)]
    small, wall, cost = pytest_plan.pack_shards({paths[0]}, set(paths), {})
    assert small["include"][0]["tier"] == "4vcpu"
    assert wall == pytest.approx(57.75)
    assert cost == 4
    medium, _, cost = pytest_plan.pack_shards(set(paths[:7]), set(paths), {})
    assert [entry["tier"] for entry in medium["include"]] == ["4vcpu", "4vcpu"]
    assert cost == pytest.approx(16.95)

    weights = {path: _row(seconds=i % 9 + 1) for i, path in enumerate(paths)}
    full, wall, cost = pytest_plan.pack_shards(set(paths), set(paths), weights)
    assert pytest_plan.pack_shards(set(paths), set(paths), dict(reversed(weights.items()))) == (full, wall, cost)
    shards = full["include"]
    assert len(shards) == 6
    assert {shard["tier"] for shard in shards} == {"16vcpu"}
    loads = [sum(weights[path]["duration_s"] for path in shard["files"]) for shard in shards]
    assert max(loads) - min(loads) <= 1
    assert wall <= 220.0
    assert cost == pytest.approx(344.0)

    # When no plan meets the wall clock, bill the slow shard by the second and apply the minimum to the short ones.
    skewed = {path: _row(seconds=weight) for path, weight in zip(paths[:6], (90, 2, 2, 2, 2, 2), strict=True)}
    fallback, wall, cost = pytest_plan.pack_shards(set(skewed), set(skewed), skewed)
    assert len(fallback["include"]) == 6
    assert wall == pytest.approx(1029.0)
    assert cost == pytest.approx(354.4)


@pytest.mark.parametrize(("percent", "count", "tier"), [(40, 6, "4vcpu"), (60, 6, "8vcpu"), (80, 5, "16vcpu")])
def test_shards_scale_down_for_partial_selections(percent: int, count: int, tier: str) -> None:
    """Partial selections spend less than a full six-shard 16-vCPU plan without missing the target."""
    paths = [f"tests/test_{index}.py" for index in range(1500)]
    matrix, wall, cost = pytest_plan.pack_shards(set(paths[: len(paths) * percent // 100]), set(paths), {})
    assert [shard["tier"] for shard in matrix["include"]] == [tier] * count
    assert wall <= 220.0
    assert cost < 344.0


@pytest.mark.parametrize("seconds", [1e308, 5e-324], ids=["overflowing-sum", "subnormal"])
def test_shards_handle_extreme_cached_durations(seconds: float) -> None:
    """Finite per-file durations must not crash normalization or billing."""
    paths = {"tests/test_a.py", "tests/test_b.py"}
    assert pytest_plan.pack_shards(paths, paths, {path: _row(seconds=seconds) for path in paths}) == (
        pytest_plan.pack_shards(paths, paths, {})
    )


def test_plan_rejects_file_lists_that_are_too_large_for_the_shard_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A single shard can exceed its environment limit within the matrix output budget."""
    shard = {"tier": "16vcpu", "files": [f"tests/{'a' * 200}/test_{index}.py" for index in range(500)]}
    _write(tmp_path, "tests/test_example.py", "def test_ok(): pass\n")
    monkeypatch.setattr(sys, "argv", [str(PLAN), "--event", "workflow_dispatch", "--repo-root", str(tmp_path)])
    monkeypatch.setattr(pytest_plan, "pack_shards", lambda *_: ({"include": [shard]}, 0.0, 0))
    with pytest.raises(SystemExit, match="2"):
        pytest_plan.main()
    assert "Pytest shard file list exceeds the 100,000 byte budget" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("schema", "malformed"),
    [(2, {}), (3, {"opened": [7]}), (3, {"dirs": "src"}), (3, {"spawns_subprocess": 1}), (3, {"skipped": 0})],
)
def test_tia_map_rejects_old_or_malformed_audit_schema(tmp_path: Path, schema: int, malformed: dict) -> None:
    """An old or partial audit map must not silently disable the new dependency tracking."""
    path = tmp_path / "map.json.gz"
    _map(path, "a" * 40, {"tests/test_a.py": _row() | malformed}, schema=schema)
    assert not pytest_plan._read_map(path)


@pytest.mark.parametrize("invalid", [{"blob": "bad"}, {"imports": [["pkg", "pkg", "pkg", 1]]}, {"attr_reads": [[]]}])
def test_tia_map_rejects_malformed_static_analysis(tmp_path: Path, invalid: dict) -> None:
    """Invalid facts cannot silently substitute for live analysis."""
    repo = _init_repo(tmp_path)
    test = "tests/test_ok.py"
    sha = _commit(repo, {test: "def test_ok(): pass\n"})
    cache = pytest_plan.build_static_analysis(repo)
    path = tmp_path / "map.json.gz"
    _map(path, sha, {test: _row()}, static_analysis={test: cache[test] | invalid})
    assert not pytest_plan._read_map(path)


def test_runnable_test_changes_select_cached_spawners(tmp_path: Path) -> None:
    """A test may run another test by filename, without importing or executing it in-process."""
    tokenizer = "tests/test_token_counting.py"
    spawner = "tests/test_conftest_imports.py"
    files = {tokenizer: _row(), spawner: _row(spawns_subprocess=True), "tests/test_other.py": _row()}
    _write(tmp_path, tokenizer, "def test_token_count(): pass\n")
    selected, _ = pytest_plan._select(tmp_path, {tokenizer}, set(files), files)
    assert selected == {tokenizer, spawner}
    (tmp_path / tokenizer).unlink()
    selected, _ = pytest_plan._select(tmp_path, {tokenizer}, set(files) - {tokenizer}, files)
    assert selected == {spawner}


def test_open_and_directory_edges_also_apply_to_non_python() -> None:
    """An audited path's explicit rule is additive, not a substitute for observed reads."""
    path = "docs/guide.md"
    files = {
        "tests/test_docs_links.py": _row(),
        "tests/test_reader.py": _row(opened=(path,)),
        "tests/test_root_scan.py": _row(dirs=(".",)),
        "tests/test_spawner.py": _row(spawns_subprocess=True),
    }
    selected, _ = pytest_plan._select(ROOT, {path}, set(files), files)
    assert selected == set(files) - {"tests/test_spawner.py"}


def _probe_env(output: Path) -> dict[str, str]:
    return {
        **os.environ,
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_ADDOPTS": "",
        "PYTHONPATH": str(ROOT),
        "MINDROOM_TIA_OUT": str(output),
    }


def _probe_serial(root: Path, *args: str) -> dict:
    output = root / "probe"
    subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "xdist.plugin", "-n", "0", "-p", "scripts.testing.pytest_probe", *args],
        cwd=root,
        env=_probe_env(output),
        check=True,
        timeout=20,
    )
    return json.loads((output / "master.json").read_text())


def test_fixture_plugin_execution_selects_sync_and_async_consumers(tmp_path: Path) -> None:
    """Local fixture imports remain test-file dependencies even after the target module is warm."""
    plugin, target = "tests/pytest_fixtures/limits.py", "src/pkg/target.py"
    sync, async_, other = (f"tests/test_{name}.py" for name in ("sync", "async", "other"))
    _write_sources(
        tmp_path,
        {
            "pytest.ini": "[pytest]\npythonpath = . src\n",
            "tests/__init__.py": "",
            "tests/pytest_fixtures/__init__.py": "",
            "tests/conftest.py": 'pytest_plugins = ("tests.pytest_fixtures.limits",)\n',
            plugin: """
                import pytest
                import pytest_asyncio

                @pytest.fixture
                def limit():
                    from pkg.target import LIMIT
                    return LIMIT

                @pytest_asyncio.fixture
                async def async_limit():
                    from pkg.target import LIMIT
                    return LIMIT
            """,
            target: "LIMIT = 1\n",
            sync: "def test_limit(limit): assert limit == 1\n",
            async_: "import pytest\n@pytest.mark.asyncio\nasync def test_limit(async_limit): assert async_limit == 1\n",
            other: "def test_ok(): pass\n",
        },
    )
    report = _probe_serial(tmp_path, "-p", "pytest_asyncio.plugin", sync, async_, other)
    assert plugin in report[sync]["executed"]
    assert plugin in report[async_]["executed"]
    assert plugin not in report[other]["executed"]
    assert target not in report[async_]["executed"]

    _write(tmp_path, target, "LIMIT = 2\n")
    assert pytest_plan._select(tmp_path, {target}, set(report), report)[0] == {sync, async_}


@pytest.mark.parametrize(
    "path",
    [
        "tests/pytest_fixtures/limits.py",
        "tests/pytest_fixtures/data/limits.json",
        "scripts/testing/__init__.py",
        "scripts/testing/pytest_plan.py",
        "scripts/testing/pytest_probe.py",
    ],
)
def test_global_paths_invalidate_a_complete_tia_map(tmp_path: Path, path: str) -> None:
    """Global invalidators force a full plan even when an audited rule could otherwise match."""
    repo = _init_repo(tmp_path)
    tests = {"tests/test_one.py", "tests/test_two.py"}
    base = _commit(repo, dict.fromkeys(tests, "def test_ok(): pass\n") | {"tests/conftest.py": ""})
    tia_map = tmp_path / "tia-map.json.gz"
    _map(tia_map, base, {test: _row() for test in tests}, static_analysis=pytest_plan.build_static_analysis(repo))
    _git(repo, "switch", "-qc", "branch")
    _commit(repo, {path: "\n"})
    _merge_into_main(repo, "branch")

    outputs = _plan(repo, tmp_path / "outputs", "pull_request", "--tia-map", str(tia_map))
    assert outputs["mode"] == "full"
    assert outputs["reason"] == f"Global invalidator {path!r}"
    assert set(_selected(outputs)) == tests


@pytest.mark.skipif(sys.version_info[:2] != (3, 13), reason="TIA digests use Python 3.13 ASTs")
@pytest.mark.parametrize("path", sorted(pytest_plan._SCOPED_SUBDIR_CONFTESTS))
def test_checked_in_scoped_subdir_conftest(path: str) -> None:
    """The audited digests match real conftests without requiring Git history."""
    tree = ast.parse((ROOT / path).read_bytes(), filename=path)
    assert not any(pytest_plan._may_define_pytest_global(node) for node in ast.walk(tree))
    assert pytest_plan._conftest_init_digest(tree) == pytest_plan._SCOPED_SUBDIR_CONFTESTS[path]


@pytest.mark.parametrize(
    "change",
    ["edit", "hook", "plugins", "mutate-env", "existing-env-mutation", "unknown", "delete", "rename", "remove-hook"],
)
def test_scoped_subdir_conftest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """Only known fixture-local initialization may scope; fixture body edits still select every consumer."""
    repo = _init_repo(tmp_path)
    path = "tests/api/conftest.py"
    subtree = {"tests/api/test_example.py", "tests/api/nested/test_example.py"}
    importer = "tests/test_credentials_api.py"
    runtime, spawner, skipped, unrelated = (f"tests/test_{name}.py" for name in ("dynamic", "spawn", "skip", "other"))
    runnable = "def test_ok(): pass\n"
    fixture = "import os\nimport pytest\n@pytest.fixture\ndef setting(): return 1\n"
    audit = pytest_plan._conftest_init_digest(ast.parse(fixture))
    monkeypatch.setitem(pytest_plan._SCOPED_SUBDIR_CONFTESTS, path, audit)
    hook = "\ndef pytest_configure(config): pass\n"
    env_mutation = 'os.environ["TIA_TEST_SETTING"] = "1"\n'
    base_extra = {"remove-hook": hook, "existing-env-mutation": env_mutation}.get(change, "")
    files = dict.fromkeys(subtree | {unrelated, importer}, _row()) | {
        runtime: _row(path),
        spawner: _row(spawns_subprocess=True),
        skipped: _row() | {"skipped": True},
    }
    base = _commit(
        repo,
        dict.fromkeys(files, runnable)
        | {
            importer: "from tests.api.conftest import setting\n" + runnable,
            path: fixture + base_extra,
        },
    )
    data = {"sha": base, "files": files, "static_analysis": pytest_plan.build_static_analysis(repo)}
    _git(repo, "switch", "-qc", "branch")
    unknown = "tests/api/nested/conftest.py"
    match change:
        case "delete":
            _git(repo, "rm", path)
        case "rename":
            _git(repo, "mv", path, unknown)
        case "unknown":
            _write(repo, unknown, fixture)
        case _:
            extra = {
                "hook": hook,
                "plugins": 'pytest_plugins = ("pkg.plugin",)\n',
                "mutate-env": env_mutation,
                "existing-env-mutation": env_mutation,
            }.get(change, "")
            _write(repo, path, fixture.replace("return 1", "return 2") + extra)
    _commit(repo, {})
    _merge_into_main(repo, "branch")

    args = argparse.Namespace(event="pull_request", before="", head="HEAD", force_full=False)
    mode, reason, selected = pytest_plan._selection(repo, args, set(files), data)
    if change == "edit":
        assert mode == "tia"
        assert selected == set(files) - {unrelated}
    else:
        assert mode == "full"
        assert reason.startswith("Global invalidator ")
        assert selected == files.keys()


@pytest.mark.parametrize(
    ("source", "eager"),
    [
        pytest.param("import pkg.target\n", True, id="direct"),
        pytest.param("import pkg.helper\n", True, id="transitive"),
        pytest.param("def fixture():\n    import pkg.helper\n", False, id="deferred"),
    ],
)
def test_fixture_plugin_imports_fail_closed_only_when_eager(tmp_path: Path, source: str, eager: bool) -> None:
    """Only a plugin's eager imports run on behalf of the entire suite, even if unused."""
    plugin, target = "tests/pytest_fixtures/extra.py", "src/pkg/target.py"
    consumer, other = "tests/test_consumer.py", "tests/test_other.py"
    _write_sources(
        tmp_path,
        {
            "tests/conftest.py": 'pytest_plugins = ("tests.pytest_fixtures.extra",)\n',
            plugin: source,
            "src/pkg/helper.py": "import pkg.target\n",
            target: "VALUE = 1\n",
            consumer: "import pkg.target\n",
            other: "def test_ok(): pass\n",
        },
    )
    files = {consumer: _row(plugin), other: _row()}
    selected, _ = pytest_plan._select(tmp_path, {target}, set(files), files)
    assert selected == (set(files) if eager else {consumer})


def test_module_level_skip_selects_file_for_python_changes(tmp_path: Path) -> None:
    """A collection skip must not hide potential dependencies of an uncollected test."""
    skipped, consumer, other = (f"tests/test_{name}.py" for name in ("skipped", "consumer", "other"))
    target = "src/availability.py"
    _write_sources(
        tmp_path,
        {
            "pytest.ini": "[pytest]\npythonpath = src\n",
            target: "ENABLED = False\n",
            skipped: 'import pytest\npytest.skip("disabled", allow_module_level=True)\n',
            consumer: "from availability import ENABLED\ndef test_flag(): assert not ENABLED\n",
            other: "def test_ok(): pass\n",
        },
    )
    report = _probe_serial(tmp_path, skipped, consumer, other)
    assert report[skipped]["skipped"] is True
    _write(tmp_path, target, "ENABLED = True\n")
    selected, _ = pytest_plan._select(tmp_path, {target}, pytest_plan.discover_tests(tmp_path), report)
    assert selected == {skipped, consumer}


def test_cached_fixture_skips_do_not_hide_consumers(tmp_path: Path) -> None:
    """A skip still selects a consumer whose cached fixture ran in a different test file."""
    first, second, other = (f"tests/sub/test_{name}.py" for name in ("first", "second", "other"))
    target = "src/pkg/availability.py"
    consumer = "def test_available(available): assert available\n"
    _write_sources(
        tmp_path,
        {
            "pytest.ini": "[pytest]\npythonpath = src\n",
            "tests/sub/conftest.py": """
                import pytest

                @pytest.fixture(scope="session")
                def available():
                    from pkg.availability import ENABLED
                    if not ENABLED:
                        pytest.skip("unavailable")
                    return ENABLED
            """,
            target: "ENABLED = False\n",
            first: consumer,
            second: consumer + "\ndef test_always_runs(): pass\n",
            other: "def test_ok(): pass\n",
        },
    )
    report = _probe_serial(tmp_path, first, second, other)
    assert "tests/sub/conftest.py" not in report[second]["executed"]
    assert report[first]["skipped"]
    assert report[second]["skipped"]
    _write(tmp_path, target, "ENABLED = True\n")
    assert pytest_plan._select(tmp_path, {target}, set(report), report)[0] == {first, second}
    updated = _probe_serial(tmp_path, first, second)
    assert not any(row["skipped"] for row in updated.values())


@pytest.mark.parametrize(
    ("expression", "passive"),
    [
        ('_loaded_module_for_isolation("pkg.target")', True),
        ('watch.when_loaded(stack, "pkg.target", callback)', True),
        ('when_loaded("pkg.target", callback)', True),
        ('patch_when_loaded("pkg.target", callback)', True),
        ('_isolate_loaded_module_state(patch, "pkg.target", attr, factory)', True),
        ('sys.modules.get("pkg.target").VALUE', False),
        ('_loaded_module_for_isolation("pkg." + "target")', False),
        ('when_loaded("pkg.target", importlib.import_module("pkg.target"))', False),
        ("from pkg import target", False),
    ],
)
def test_conftest_global_edges_except_passive(tmp_path: Path, expression: str, passive: bool) -> None:
    """Only audited isolation calls are exempt; any other conftest dependency selects all tests."""
    target, conftest = "src/pkg/target.py", "tests/conftest.py"
    importer, other = "tests/test_importer.py", "tests/test_other.py"
    _write(tmp_path, conftest, f"def fixture():\n    {expression}\n")
    _write(tmp_path, target, "VALUE = 1\n")
    _write(tmp_path, importer, "import pkg.target\ndef test_ok(): pass\n")
    tests = {importer, other}
    assert pytest_plan._python_tests(tmp_path, {target}, tests, {})[target] == ({importer} if passive else tests)


def test_root_conftest_worker_hook_dependencies_select_non_fixture_users(tmp_path: Path) -> None:
    """Dependencies of controller hooks are not limited to tests using the same worker helper."""
    target = "tests/support/postgres.py"
    _write_sources(
        tmp_path,
        {
            target: "def configure_postgres_worker(node): pass\n",
            "tests/conftest.py": """
            def pytest_configure_node(node):
                _configure_worker(node)

            def _configure_worker(node):
                from tests.support.postgres import configure_postgres_worker
                configure_postgres_worker(node)
            """,
        },
    )
    files = {"tests/test_uses_postgres.py": _row(target), "tests/test_other.py": _row()}
    assert pytest_plan._select(tmp_path, {target}, set(files), files)[0] == set(files)


def test_file_lock_change_does_not_select_unrelated_tests_through_root_conftest(tmp_path: Path) -> None:
    """A cold image pull still depends on file locks, but xdist controller setup does not."""
    postgres, docker = "tests/test_event_journal_store.py", "tests/test_pytest_docker_images.py"
    harness = "tests/support/postgres.py"
    _write_sources(tmp_path, {path: (ROOT / path).read_text() for path in ("tests/conftest.py", harness, docker)})
    files = {
        postgres: _row(harness),
        docker: _row(),
        "tests/test_unrelated.py": _row(),
    }
    assert pytest_plan._select(tmp_path, {"src/mindroom/file_locks.py"}, set(files), files)[0] == {postgres, docker}

    # The controller hook imports the harness outside module initialization, so selection alone misses this.
    module = "mindroom.file_locks"
    assert not any(
        eager and (name == module or name.startswith(f"{module}."))
        for name, _, _, eager in pytest_plan._live_facts(tmp_path, harness)["imports"]
    ), "The Postgres harness must defer importing file locks"


def test_ignore_harness_spawns_is_reentrant_and_context_local(tmp_path: Path) -> None:
    """Only contained spawns are suppressed, without dropping execution, open, or directory edges."""
    _write_sources(
        tmp_path,
        {
            "pytest.ini": "[pytest]\n",
            "src/harness.py": "def setup(): return 1\n",
            "src/input.txt": "input",
            "tests/test_harness.py": """
            import subprocess
            import sys
            from pathlib import Path

            import pytest
            from scripts.testing.pytest_probe import ignore_harness_spawns

            def spawn():
                subprocess.run([sys.executable, "-c", "pass"], check=True)

            def test_harness():
                with ignore_harness_spawns():
                    with pytest.raises(ValueError), ignore_harness_spawns():
                        spawn()
                        raise ValueError
                    spawn()
                    from src.harness import setup
                    assert setup() == 1
                    Path("src/input.txt").read_text()
                    list(Path("src").iterdir())
        """,
            "tests/test_thread.py": """
            from concurrent.futures import ThreadPoolExecutor
            from test_harness import ignore_harness_spawns, spawn

            def test_thread():
                with ignore_harness_spawns(), ThreadPoolExecutor() as pool:
                    pool.submit(spawn).result()
        """,
            "tests/test_async.py": """
            import asyncio

            from test_harness import ignore_harness_spawns, spawn

            async def concurrently(should_spawn):
                entered = asyncio.Event()
                finished = asyncio.Event()

                async def other_task():
                    await entered.wait()
                    if should_spawn:
                        spawn()
                    finished.set()

                task = asyncio.create_task(other_task())
                with ignore_harness_spawns():
                    entered.set()
                    await finished.wait()
                    spawn()
                await task

            def test_other_task_spawns():
                asyncio.run(concurrently(True))
        """,
            "tests/test_async_harness.py": """
            import asyncio

            from test_async import concurrently

            def test_only_harness_spawns():
                asyncio.run(concurrently(False))
        """,
            "tests/test_after.py": "from test_harness import spawn\ndef test_after(): spawn()\n",
        },
    )
    report = _probe_serial(
        tmp_path,
        "tests/test_harness.py",
        "tests/test_thread.py",
        "tests/test_async.py",
        "tests/test_async_harness.py",
        "tests/test_after.py",
    )
    harness = report["tests/test_harness.py"]
    assert not harness["spawns_subprocess"]
    assert "src/harness.py" in harness["executed"]
    assert "src/input.txt" in harness["opened"]
    assert "src" in harness["dirs"]
    assert report["tests/test_thread.py"]["spawns_subprocess"]
    assert report["tests/test_async.py"]["spawns_subprocess"]
    assert not report["tests/test_async_harness.py"]["spawns_subprocess"]
    assert report["tests/test_after.py"]["spawns_subprocess"]


@pytest.mark.parametrize(
    "reference",
    [pytest.param('"pkg.target.LIMIT"', id="literal"), pytest.param('"pkg." "target.LIMIT"', id="adjacent-literals")],
)
def test_warm_dotted_patch_target_selects_autouse_fixture_consumers(tmp_path: Path, reference: str) -> None:
    """A fixture can patch an already loaded module without executing code from it."""
    target, conftest = "src/pkg/target.py", "tests/sub/conftest.py"
    warmer, consumer = "tests/sub/test_warmer.py", "tests/sub/test_consumer.py"
    _write_sources(
        tmp_path,
        {
            "pytest.ini": "[pytest]\npythonpath = src\n",
            target: "LIMIT = 5\n",
            conftest: f"""
                import pytest

                @pytest.fixture(autouse=True)
                def patch_limit(monkeypatch):
                    monkeypatch.setattr({reference}, 10)
            """,
            warmer: "from pkg import target\ndef test_limit(): assert target.LIMIT == 10\n",
            consumer: "def test_no_direct_import(): pass\n",
        },
    )
    report = _probe_serial(tmp_path, warmer, consumer)
    assert target in report[warmer]["executed"]
    assert conftest in report[consumer]["executed"]
    assert target not in report[consumer]["executed"]

    selected, _ = pytest_plan._select(tmp_path, {target}, {warmer, consumer}, report)
    assert selected == {warmer, consumer}


@pytest.mark.parametrize(
    "invocation",
    [("-m", "scripts.testing.pytest_probe"), ("scripts/testing/pytest_probe.py",)],
    ids=["module", "script"],
)
def test_probe_cli_help_without_pythonpath(invocation: tuple[str, ...]) -> None:
    """Both CLI entry points work without PYTHONPATH putting the repository on sys.path."""
    result = subprocess.run(
        [sys.executable, *invocation, "--help"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": ""},
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert "--expected-shards" in result.stdout


def _merge_command(root: Path, input_dir: Path, output: Path, count: int) -> list[str]:
    command = [sys.executable, "-S", "-m", "scripts.testing.pytest_probe", "merge"]
    return [
        *command,
        f"--input-dir={input_dir}",
        f"--output={output}",
        f"--expected-shards={count}",
        f"--sha={'a' * 40}",
        "--python-version=3.13",
        f"--repo-root={root}",
    ]


def test_merge_omits_invalid_python_from_optional_static_cache(tmp_path: Path) -> None:
    """A passing suite can publish a map even when it tracks invalid Python as test data."""
    repo = _init_repo(tmp_path)
    test = "tests/test_fixture.py"
    invalid = {"tests/fixtures/bad_syntax.py": "def invalid(:\n", "tests/fixtures/bad_compile.py": "return\n"}
    _commit(repo, {test: "def test_ok(): pass\n", **invalid})
    reports, output = tmp_path / "reports", tmp_path / "tia.json.gz"
    _write(reports, "tia-shard-1/master.json", json.dumps({test: _row()}))
    subprocess.run(_merge_command(repo, reports, output, 1), cwd=ROOT, check=True, timeout=15)
    data = pytest_plan._read_map(output)
    assert data["files"] == {test: _row()}
    assert set(data["static_analysis"]) == {test}


@pytest.mark.parametrize(
    "warm_helper",
    [
        pytest.param("", id="parametrize-call"),
        pytest.param("import defaults\n\ndef _timeout(): return defaults.TIMEOUT\n", id="warm-module-default"),
        pytest.param("def _timeout():\n    from defaults import TIMEOUT\n    return TIMEOUT\n", id="warm-local-import"),
    ],
)
def test_collection_time_defaults_select_the_consumer(tmp_path: Path, warm_helper: str) -> None:
    """Collection can call a helper, or read a default already computed for a different test."""
    defaults, settings = "src/defaults.py", "src/settings.py"
    consumer = "tests/test_settings.py"
    files = {
        "pytest.ini": "[pytest]\npythonpath = src\n",
        defaults: "TIMEOUT = 5\nUNCHANGED = 1\n",
        settings: "from defaults import TIMEOUT\ndef default_timeout(): return TIMEOUT\n",
        "tests/test_defaults.py": "from defaults import UNCHANGED\ndef test_unchanged(): assert UNCHANGED == 1\n",
        "tests/test_other.py": "def test_unrelated(): pass\n",
        consumer: """
            import pytest
            from settings import default_timeout

            @pytest.mark.parametrize('timeout', [default_timeout()])
            def test_timeout(timeout): assert timeout == 5
        """,
    }
    warm = bool(warm_helper)
    if warm:
        files[settings] = warm_helper + "\ndef _build(): return _timeout()\nDEFAULT = _build()\n"
        files["tests/test_other.py"] = "from settings import DEFAULT\ndef test_other(): assert DEFAULT > 0\n"
        files[consumer] = "from settings import DEFAULT\ndef test_timeout(): assert DEFAULT == 5\n"
    _write_sources(tmp_path, files)
    order = ["tests/test_defaults.py", "tests/test_other.py", consumer]
    report = _probe_serial(tmp_path, "--collect-only", *order)
    selected, _ = pytest_plan._select(tmp_path, {defaults}, set(order), report)
    assert consumer in selected
    assert (settings in report[consumer]["executed"]) is not warm
    assert defaults not in report[consumer]["executed"]  # The first collector already imported defaults.
    assert ("tests/test_other.py" in selected) is warm


@pytest.mark.parametrize(
    "initializer",
    [
        pytest.param("from pkg.settings import get_timeout\nDEFAULT = get_timeout()\n", id="direct"),
        pytest.param("from pkg import get_timeout\nDEFAULT = get_timeout()\n", id="package-reexport"),
        pytest.param("from pkg import settings\nDEFAULT = settings.get_timeout()\n", id="qualified"),
        pytest.param("import pkg.settings\nDEFAULT = pkg.settings.get_timeout()\n", id="dotted-module"),
        pytest.param(
            "def _init():\n    from pkg.settings import get_timeout\n    return get_timeout()\nDEFAULT = _init()\n",
            id="local-helper",
        ),
    ],
)
def test_imported_initializer_calls_reach_warm_consumers(tmp_path: Path, initializer: str) -> None:
    """Only the first test sees the initializer execute, but both depend on its result."""
    defaults, settings, policy = "src/pkg/defaults.py", "src/pkg/settings.py", "src/policy.py"
    first, second, unrelated = "tests/test_first.py", "tests/test_second.py", "tests/test_unrelated.py"
    _write_sources(
        tmp_path,
        {
            "pytest.ini": "[pytest]\npythonpath = src\n",
            defaults: "TIMEOUT = 5\n",
            "src/pkg/__init__.py": "from pkg.settings import get_timeout\n",
            settings: "from pkg.defaults import TIMEOUT\ndef get_timeout(): return TIMEOUT\n",
            policy: initializer,
            first: "from policy import DEFAULT\ndef test_positive(): assert DEFAULT > 0\n",
            second: "from policy import DEFAULT\ndef test_exact(): assert DEFAULT == 5\n",
            unrelated: "def test_unrelated(): pass\n",
        },
    )
    report = _probe_serial(tmp_path, first, second, unrelated)
    cold_only = {defaults, settings, policy}
    assert cold_only <= set(report[first]["executed"])
    assert cold_only.isdisjoint(report[second]["executed"])

    _write(tmp_path, defaults, "TIMEOUT = 6\n")
    selected, _ = pytest_plan._select(tmp_path, {defaults}, {first, second, unrelated}, report)
    assert selected == {first, second}


@pytest.mark.parametrize(
    ("prefix", "definition"),
    [
        pytest.param("", "@decorate\ndef target(): pass\n", id="local-function"),
        pytest.param("from decorators import decorate\n", "@decorate\nasync def target(): pass\n", id="imported-async"),
        pytest.param("import decorators\n", "@decorators.decorate\nclass target: pass\n", id="qualified-class"),
    ],
)
def test_bare_decorators_reach_warm_consumers(tmp_path: Path, prefix: str, definition: str) -> None:
    """Bare decorators also initialize values before any test body runs."""
    defaults, decorators, policy = "src/defaults.py", "src/decorators.py", "src/policy.py"
    first, second = "tests/test_first.py", "tests/test_second.py"
    decorate = "from defaults import LIMIT\ndef decorate(value):\n    value.limit = LIMIT\n    return value\n"
    sources = {
        "pytest.ini": "[pytest]\npythonpath = src\n",
        defaults: "LIMIT = 5\n",
        policy: (prefix or decorate) + definition,
        first: "from policy import target\ndef test_positive(): assert target.limit > 0\n",
        second: "from policy import target\ndef test_exact(): assert target.limit == 5\n",
    }
    if prefix:
        sources[decorators] = decorate
    _write_sources(tmp_path, sources)
    report = _probe_serial(tmp_path, first, second)
    assert defaults in report[first]["executed"]
    assert defaults not in report[second]["executed"]
    assert pytest_plan._select(tmp_path, {defaults}, {first, second}, report)[0] == {first, second}


def test_cached_initializer_calls_select_both_calling_test_files(tmp_path: Path) -> None:
    """The second test's collection reads a cached result without executing its dependencies."""
    defaults, settings = "src/defaults.py", "src/settings.py"
    first, second = "tests/test_first.py", "tests/test_second.py"
    initializer = "from settings import get_timeout\nLIMIT = get_timeout()\n"
    _write_sources(
        tmp_path,
        {
            "pytest.ini": "[pytest]\npythonpath = src\n",
            defaults: "TIMEOUT = 5\n",
            settings: "from functools import cache\nfrom defaults import TIMEOUT\n@cache\ndef get_timeout(): return TIMEOUT\n",
            first: initializer + "def test_positive(): assert LIMIT > 0\n",
            second: initializer + "def test_exact(): assert LIMIT == 5\n",
        },
    )
    report = _probe_serial(tmp_path, first, second)
    assert {defaults, settings} <= set(report[first]["executed"])
    assert {defaults, settings}.isdisjoint(report[second]["executed"])

    _write(tmp_path, defaults, "TIMEOUT = 6\n")
    selected, _ = pytest_plan._select(tmp_path, {defaults}, {first, second}, report)
    assert selected == {first, second}


def test_real_probe_captures_scanners_and_both_kinds_of_shim_consumers(tmp_path: Path) -> None:
    """The same Python edit reaches runtime, subprocess, and collection-only dependencies."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-n",
            "0",
            "-p",
            "scripts.testing.pytest_probe",
            "tests/test_config_architecture_boundaries.py::test_config_modules_do_not_import_matrix_runtime_modules",
            "tests/test_model_defaults.py::test_default_model_strings_are_not_redeclared_in_source",
            "tests/test_agents_md.py",
            "tests/test_shell_supervisor.py::test_script_shim_cleanup_permission_error_preserves_source_validation[stat]",
            "tests/test_workflow_local_integration.py::test_real_local_script_returns_its_report",
            "tests/test_provider_limits.py::test_claude_code_fake_cli_isolation_rejection_and_timeout",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTEST_ADDOPTS": "", "MINDROOM_TIA_OUT": str(tmp_path)},
        check=True,
        timeout=60,
    )
    files = json.loads((tmp_path / "master.json").read_text())
    arch = "tests/test_config_architecture_boundaries.py"
    defaults = "tests/test_model_defaults.py"
    agents = "tests/test_agents_md.py"
    shim = "src/mindroom/script_runs/shim.py"
    workflow = "tests/test_workflow_local_integration.py"
    providers = "tests/test_provider_limits.py"
    assert "src/mindroom" in files[arch]["dirs"]
    assert {"scripts", "src/mindroom"} <= set(files[defaults]["dirs"])
    assert "AGENTS.md" in files[agents]["opened"]
    assert shim in files["tests/test_shell_supervisor.py"]["executed"]
    for spawner in (providers, workflow):
        assert files[spawner]["spawns_subprocess"] is True
        assert shim not in files[spawner]["executed"]
    # Use only the observed edges, not the real repo's static graph, to prove the map suffices.
    selected, _ = pytest_plan._select(tmp_path, {shim}, set(files), files)
    assert selected == set(files) - {agents}

    new, new_test = "src/mindroom/new_module.py", "tests/test_new.py"
    neighbor = "tests/test_neighbor.py"
    files[neighbor] = _row(dirs=("src/mind",))
    _write(tmp_path, new, "VALUE = 1\n")
    _write(tmp_path, new_test, "from mindroom.new_module import VALUE\ndef test_new(): assert VALUE == 1\n")
    selected, _ = pytest_plan._select(tmp_path, {new, new_test}, set(files) | {new_test}, files)
    assert {arch, defaults, new_test} <= selected
    assert neighbor not in selected


def test_probe_recognizes_warm_unix_daemon_clients(tmp_path: Path) -> None:
    """Both socket APIs can dispatch work to a running daemon without spawning again."""
    _write(tmp_path, "pytest.ini", "[pytest]\n")
    _write(
        tmp_path,
        "tests/conftest.py",
        """
        import socket
        import pytest

        @pytest.fixture(scope="session")
        def daemon():
            with socket.socket(socket.AF_UNIX) as server:
                server.bind("daemon.sock")
                server.listen()
                yield server
    """,
    )
    _write(
        tmp_path,
        "tests/test_first.py",
        """
        import socket

        def test_connect(daemon):
            with socket.socket(socket.AF_UNIX) as client:
                client.connect(daemon.getsockname())
                daemon.accept()[0].close()
    """,
    )
    _write(
        tmp_path,
        "tests/test_warm.py",
        """
        import asyncio

        def test_reuse(daemon):
            async def connect():
                _, writer = await asyncio.open_unix_connection(daemon.getsockname())
                writer.close()
                await writer.wait_closed()

            asyncio.run(connect())
            daemon.accept()[0].close()
    """,
    )
    _write(
        tmp_path,
        "tests/test_tcp.py",
        """
        import socket

        def test_connect():
            with socket.socket() as server, socket.socket() as client:
                server.bind(("127.0.0.1", 0))
                server.listen()
                client.connect(server.getsockname())
                server.accept()[0].close()
    """,
    )
    out = tmp_path / "report"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "xdist.plugin",
            "-n",
            "0",
            "-p",
            "scripts.testing.pytest_probe",
            "tests/test_first.py",
            "tests/test_warm.py",
            "tests/test_tcp.py",
        ],
        cwd=tmp_path,
        env=_probe_env(out),
        check=True,
        timeout=20,
    )
    report = json.loads((out / "master.json").read_text())
    assert {name: row["spawns_subprocess"] for name, row in report.items()} == {
        "tests/test_first.py": True,
        "tests/test_warm.py": True,
        "tests/test_tcp.py": False,
    }


def test_nested_probe_preserves_outer_audit_across_inner_test_and_help(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """Nested pytest runs belong to the active outer test, even with the same report path."""
    if (outer := pytest_probe._ACTIVE_PROBE) is None:
        outer = pytest_probe._Probe(ROOT, tmp_path / "outer/master.json")
        request.addfinalizer(outer.close)
        outer.pytest_runtest_logstart(request.node.nodeid)
    row = outer.active
    assert row is not None
    opened = row["opened"]
    owners = [sys.monitoring.get_tool(tool) for tool in range(6)]

    class Observe:
        @pytest.hookimpl(trylast=True)
        def pytest_configure(self) -> None:
            assert pytest_probe._ACTIVE_PROBE is outer
            assert [sys.monitoring.get_tool(tool) for tool in range(6)] == owners

    _write(tmp_path, "pytest.ini", "[pytest]\n")
    inner_test = tmp_path / "tests/test_nested_probe_reader.py"
    _write(
        tmp_path,
        inner_test.relative_to(tmp_path).as_posix(),
        f"""
        from pathlib import Path

        def test_read():
            assert Path({str(ROOT / "uv.lock")!r}).read_bytes()
    """,
    )
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.delenv("PYTEST_PLUGINS", raising=False)
    args = ["-c", str(tmp_path / "pytest.ini"), "--noconftest", "-o", "addopts=", "-p", "scripts.testing.pytest_probe"]
    (ROOT / "pyproject.toml").read_bytes()
    for output, extra in (
        (tmp_path / "inner", "--help"),
        (tmp_path / "inner", str(inner_test)),
        (outer.output.parent, str(inner_test)),
    ):
        report = output / "master.json"
        before = report.read_bytes() if report.is_file() else None
        monkeypatch.setenv("MINDROOM_TIA_OUT", str(output))
        opened.discard("uv.lock")
        assert pytest.main([*args, extra], plugins=[Observe()]) == pytest.ExitCode.OK
        if extra != "--help":
            assert "uv.lock" in opened
        assert pytest_probe._ACTIVE_PROBE is outer
        assert [sys.monitoring.get_tool(tool) for tool in range(6)] == owners
        assert (report.read_bytes() if report.is_file() else None) == before
    opened.discard("README.md")
    (ROOT / "README.md").read_bytes()
    assert {"pyproject.toml", "uv.lock", "README.md"} <= opened
    assert not (tmp_path / "inner").exists()


def test_probe_releases_monitoring_and_records_twice_for_multiprocessing_spawn(tmp_path: Path) -> None:
    """Configure-only runs leave no state, and a coverage tool can coexist with the real probe."""
    _write(tmp_path, "pytest.ini", "[pytest]\n")
    for name in ("test_first_spawn", "test_second_spawn"):
        _write(
            tmp_path,
            f"tests/{name}.py",
            """
            import multiprocessing

            def test_spawn():
                process = multiprocessing.get_context("spawn").Process(target=int)
                process.start()
                try:
                    process.join(5)
                    assert process.exitcode == 0
                finally:
                    if process.is_alive():
                        process.kill()
                        process.join()
                    process.close()
        """,
        )
    out = tmp_path / "report"
    script = dedent("""
        import gc
        import os
        import sys
        import weakref
        from pathlib import Path

        import pytest
        from scripts.testing import pytest_probe

        monitor = sys.monitoring
        monitor.use_tool_id(monitor.COVERAGE_ID, "coverage stand-in")
        reports = Path(os.environ["MINDROOM_TIA_OUT"])
        args = ["-p", "xdist.plugin", "-n", "0", "-o", "addopts=", "-p", "scripts.testing.pytest_probe"]
        tool_ids = []

        class Observe:
            @pytest.hookimpl(trylast=True)
            def pytest_configure(self):
                probe = pytest_probe._ACTIVE_PROBE
                assert probe is not None
                assert probe.tool != monitor.COVERAGE_ID
                assert monitor.get_tool(probe.tool) == "mindroom-tia"
                tool_ids.append(probe.tool)

        for extra in ("--help", "--help", "tests"):
            assert not reports.exists()
            assert pytest.main([*args, extra], plugins=[Observe()]) == 0
            assert all(monitor.get_tool(i) != "mindroom-tia" for i in range(6))
            assert monitor.get_tool(monitor.COVERAGE_ID) == "coverage stand-in"
            assert pytest_probe._ACTIVE_PROBE is None
        assert len(tool_ids) == 3

        # Test retention independently of pytest's own references to configured plugins.
        probe = pytest_probe._Probe(Path.cwd(), reports / "not-written.json")
        ref = weakref.ref(probe)
        probe.close()
        del probe
        gc.collect()
        assert ref() is None
    """)
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        check=True,
        timeout=30,
        env=_probe_env(out),
    )
    report = json.loads((out / "master.json").read_text())
    assert {name: row["spawns_subprocess"] for name, row in report.items()} == {
        "tests/test_first_spawn.py": True,
        "tests/test_second_spawn.py": True,
    }


def _write_probe_suite(tmp_path: Path) -> None:
    _write(tmp_path, "pytest.ini", "[pytest]\n")
    _write(tmp_path, "src/setup_edge.py", "def setup(): pass\n")
    _write(tmp_path, "src/nested/input.txt", "covered")
    _write(tmp_path, "fixture.txt", "kept")
    _write(tmp_path, ".git/irrelevant", "ignored")
    _write(
        tmp_path,
        "src/edges.py",
        """
        import os
        import subprocess
        import sys
        from pathlib import Path
        from tempfile import NamedTemporaryFile

        def first(worker_group):
            list(Path("src").rglob("*.py"))
            os.listdir(".")  # The importlib event must not create a root directory watcher.
            for path in ("src/nested/input.txt", "fixture.txt", ".git/irrelevant"):
                Path(path).read_bytes()
            with NamedTemporaryFile(dir=".", prefix="transient-") as scratch:
                Path(scratch.name).read_bytes()
            if worker_group == 0:
                subprocess.run([sys.executable, "-IS", "-c", "pass"], check=True)
    """,
    )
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
    for name, calls in (("a", {"first": "first(worker_group)", "last": "later()"}), ("b", {"intermediate": "later()"})):
        test_file = "import pytest\nfrom src.edges import first\nfrom src.late import later\n"
        for phase, call in calls.items():
            fixtures = "worker_group, rendezvous" if phase == "intermediate" else "worker_group"
            test_file += f'\n@pytest.mark.parametrize("worker_group", [0, 1])\ndef test_{phase}({fixtures}): {call}\n'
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


def test_probe_records_phases_and_revisits_in_real_workers_then_merges(tmp_path: Path) -> None:
    """Run A/B/A on each worker; a code location disabled in B must fire again on the revisit to A."""
    _git(tmp_path, "init", "-qb", "main")
    _write_probe_suite(tmp_path)
    _commit(tmp_path, {})
    shard = tmp_path / "reports/tia-shard-1"
    pytest_args = [sys.executable, "-m", "pytest", "-p", "xdist.plugin", "-p", "scripts.testing.pytest_probe", "-q"]
    subprocess.run(
        [*pytest_args, "-n", "2", "--dist", "worksteal"],
        cwd=tmp_path,
        env=_probe_env(shard),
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
    assert {worker[a]["spawns_subprocess"] for worker in workers} == {True, False}
    output = tmp_path / "out/tia-map.json.gz"
    merge = _merge_command(tmp_path, shard.parent, output, 2)
    result = subprocess.run(merge, cwd=ROOT, capture_output=True, text=True, check=False, timeout=15)
    assert result.returncode != 0
    assert "Missing or empty TIA shard 2" in result.stderr
    second_shard = shard.parent / "tia-shard-2"
    subprocess.run(
        [*pytest_args, "-n", "0", skipped],
        cwd=tmp_path,
        env=_probe_env(second_shard),
        check=True,
        timeout=20,
    )
    assert {report.name for report in second_shard.iterdir()} == {"master.json"}
    subprocess.run(merge, cwd=ROOT, check=True, timeout=15)
    data = pytest_plan._read_map(output)
    assert data["schema_version"] == 3
    assert data["sha"] == "a" * 40
    assert data["static_analysis"][a]["blob"] == _git(tmp_path, "rev-parse", f"HEAD:{a}")
    merged = data["files"][a]
    assert merged["executed"] == workers[0][a]["executed"]
    assert merged["dirs"] == ["src"]
    assert merged["spawns_subprocess"] is True
    for report in workers:
        raw = report[a]["opened"]
        assert "src/nested" in report[a]["dirs"]
        assert "src/nested/input.txt" in raw
        assert any(path.startswith("transient-") for path in raw)
        assert ".git/irrelevant" not in raw
    assert "fixture.txt" in merged["opened"]
    assert all(not path.startswith(("src/", "transient-")) for path in merged["opened"])
    assert merged["duration_s"] == pytest.approx(sum(report[a]["duration_s"] for report in workers))
    assert merged["duration_s"] > 0
    assert merged["test_count"] == 4
    assert data["files"][skipped]["test_count"] == 0
    assert data["files"][skipped]["skipped"]
    assert not merged["skipped"]
