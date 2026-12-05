"""Test scoped Vulture export handling and keep the manual whitelist current."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from scripts.check_vulture import (
    PUBLIC_ALL_FILES,
    REPO_ROOT,
    WHITELIST_PATH,
    ScopedAllVulture,
    load_vulture_settings,
    main,
    scavenge_vulture,
)

if TYPE_CHECKING:
    from pathlib import Path


def _whitelist_names() -> set[str]:
    names = set()
    for line in WHITELIST_PATH.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if entry and not entry.startswith("#"):
            names.add(entry.split()[0].removeprefix("_."))
    return names


def test_every_whitelist_entry_is_still_reported_by_vulture() -> None:
    """Vulture never fails on an entry it does not need, so this test catches stale ones."""
    settings = load_vulture_settings()
    scanner = scavenge_vulture(settings, include_whitelist=False)
    unused = {item.name for item in scanner.get_unused_code(min_confidence=settings.min_confidence)}
    stale = sorted(_whitelist_names() - unused)
    assert not stale, (
        f"vulture no longer reports these vulture_whitelist.py entries as unused; delete them: {', '.join(stale)}"
    )


@pytest.fixture
def scanner() -> ScopedAllVulture:
    """Use the same decorator rules as the repository check."""
    return ScopedAllVulture(ignore_decorators=load_vulture_settings().ignore_decorators)


def test_public_all_paths_exist() -> None:
    """Catch renamed or deleted files in the export allowlist."""
    missing = sorted(path for path in PUBLIC_ALL_FILES if not (REPO_ROOT / path).is_file())
    assert not missing


def test_internal_all_does_not_hide_unused_model(scanner: ScopedAllVulture) -> None:
    """An internal export list alone does not make a model used."""
    scanner.scan(
        "from pydantic import BaseModel\nclass UnusedModel(BaseModel): ...\n__all__ = ['UnusedModel']\n",
        filename="src/mindroom/api/headless.py",
    )

    assert {item.name for item in scanner.get_unused_code()} == {"UnusedModel"}


def test_internal_all_does_not_hide_a_field_in_another_module(scanner: ScopedAllVulture) -> None:
    """An export list cannot make another module's field look used."""
    scanner.scan("def shared_name(): ...\n__all__ = ['shared_name']\n", filename="src/mindroom/internal.py")
    model_file = REPO_ROOT / "src/mindroom/response.py"
    scanner.scan(
        "from pydantic import BaseModel\nclass Response(BaseModel):\n    shared_name: str\nResponse(shared_name='test')\n",
        filename=model_file,
    )

    assert (model_file, "shared_name") in {(item.filename, item.name) for item in scanner.get_unused_code()}


@pytest.mark.parametrize("absolute", [False, True])
def test_public_all_marks_exports_as_used(
    scanner: ScopedAllVulture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    absolute: bool,
) -> None:
    """Recognize repo-relative and absolute public paths regardless of the working directory."""
    monkeypatch.chdir(tmp_path)
    path = "src/mindroom/headless.py"
    scanner.scan("def exported(): ...\n__all__ = ['exported']\n", filename=REPO_ROOT / path if absolute else path)

    assert not scanner.get_unused_code()


def test_route_decorator_does_not_hide_unused_model(scanner: ScopedAllVulture) -> None:
    """Ignore FastAPI's registered route, not the module's unused model."""
    scanner.scan(
        """\
from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()

@router.get("/health")
def health(): ...

class UnusedModel(BaseModel): ...

__all__ = ["UnusedModel"]
""",
        filename="src/mindroom/api/internal.py",
    )

    assert {item.name for item in scanner.get_unused_code()} == {"UnusedModel"}


def test_vulture_main_is_clean() -> None:
    """The configured repository scan exits successfully with its manual whitelist."""
    assert main() == 0
