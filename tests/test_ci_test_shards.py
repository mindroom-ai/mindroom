"""CI shards split the test files so every file runs in exactly one shard."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests import conftest

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTEST_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "pytest.yml"


def test_every_test_file_lands_in_exactly_one_workflow_shard(monkeypatch: pytest.MonkeyPatch) -> None:
    """The workflow's full-suite shards form a complete, disjoint partition of test files."""
    workflow = yaml.safe_load(PYTEST_WORKFLOW.read_text(encoding="utf-8"))
    matrix = workflow["jobs"]["test"]["strategy"]["matrix"]["include"]
    shards = [entry["shard"] for entry in matrix if entry["python-version"] == "3.13"]
    total = len(shards)
    expected = {f"{index}/{total}" for index in range(1, total + 1)}
    assert shards
    assert set(shards) == expected

    config = SimpleNamespace(rootpath=REPO_ROOT)
    test_files = sorted((REPO_ROOT / "tests").rglob("test_*.py"))
    assert len(test_files) > 100
    kept_by: dict[Path, list[str]] = {path: [] for path in test_files}
    for shard in shards:
        monkeypatch.setenv("MINDROOM_TEST_SHARD", shard)
        for path in test_files:
            if conftest.pytest_ignore_collect(path, config) is None:
                kept_by[path].append(shard)
    assert {path: matches for path, matches in kept_by.items() if len(matches) != 1} == {}
    assert {matches[0] for matches in kept_by.values()} == expected


def test_unset_shard_collects_everything_and_leaves_non_test_files_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Local runs without the variable, directories, and conftests are never skipped."""
    config = SimpleNamespace(rootpath=REPO_ROOT)
    monkeypatch.delenv("MINDROOM_TEST_SHARD", raising=False)
    assert conftest.pytest_ignore_collect(Path(__file__), config) is None
    monkeypatch.setenv("MINDROOM_TEST_SHARD", "1/3")
    assert conftest.pytest_ignore_collect(REPO_ROOT / "tests", config) is None
    assert conftest.pytest_ignore_collect(REPO_ROOT / "tests" / "conftest.py", config) is None


@pytest.mark.parametrize("value", ["3", "0/3", "4/3", "a/b", "1/0"])
def test_malformed_shard_is_a_usage_error(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    """A typo in the CI matrix fails loudly instead of silently running the wrong files."""
    monkeypatch.setenv("MINDROOM_TEST_SHARD", value)
    with pytest.raises(pytest.UsageError, match="MINDROOM_TEST_SHARD"):
        conftest.pytest_ignore_collect(Path(__file__), SimpleNamespace(rootpath=REPO_ROOT))
