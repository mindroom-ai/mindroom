"""Tests for the mindroom-docs skill reference generator."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType


def _load_generator() -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "generate_skill_references.py"
    spec = importlib.util.spec_from_file_location("generate_skill_references", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_source_page_reference_preserves_authored_markdown(tmp_path: Path) -> None:
    """Generated references should preserve authored Markdown exactly after frontmatter."""
    generator = _load_generator()
    source_text = """\
## Room Access

```yaml
matrix_room_access:
  encrypt_managed_rooms: false
```
"""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "delivery.md").write_text(f"---\ntitle: Delivery\n---\n{source_text}", encoding="utf-8")

    original_docs_dir = generator.DOCS_DIR
    generator.DOCS_DIR = docs_dir
    try:
        page = generator.NavPage(title="Delivery", source_path="delivery.md", built_path="delivery/index.md")
        assert generator._source_page_reference(page, site_url="https://docs.example/") == source_text
    finally:
        generator.DOCS_DIR = original_docs_dir


def test_source_page_reference_rewrites_relative_docs_links_to_published_urls(tmp_path: Path) -> None:
    """Generated references should keep source formatting while resolving local docs links."""
    generator = _load_generator()
    source_text = """\
See [Voice](../voice.md), [Models](models.md#file-based-secrets), and [External](https://example.com).
"""
    docs_dir = tmp_path / "docs"
    config_dir = docs_dir / "configuration"
    config_dir.mkdir(parents=True)
    (config_dir / "router.md").write_text(f"---\ntitle: Router\n---\n{source_text}", encoding="utf-8")
    (config_dir / "models.md").write_text("# Models\n", encoding="utf-8")
    (docs_dir / "voice.md").write_text("# Voice\n", encoding="utf-8")

    original_docs_dir = generator.DOCS_DIR
    generator.DOCS_DIR = docs_dir
    try:
        page = generator.NavPage(
            title="Router",
            source_path="configuration/router.md",
            built_path="configuration/router/index.md",
        )
        assert generator._source_page_reference(page) == (
            "See [Voice](https://docs.mindroom.chat/voice/), "
            "[Models](https://docs.mindroom.chat/configuration/models/#file-based-secrets), "
            "and [External](https://example.com).\n"
        )
    finally:
        generator.DOCS_DIR = original_docs_dir


def test_source_page_reference_does_not_rewrite_links_inside_nested_fences(tmp_path: Path) -> None:
    """Generated references should preserve nested Markdown examples as literal code."""
    generator = _load_generator()
    source_text = """\
````markdown
```interactive
[Voice](voice.md)
```
````

[Voice](voice.md)
"""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "example.md").write_text(f"---\ntitle: Example\n---\n{source_text}", encoding="utf-8")
    (docs_dir / "voice.md").write_text("# Voice\n", encoding="utf-8")

    original_docs_dir = generator.DOCS_DIR
    generator.DOCS_DIR = docs_dir
    try:
        page = generator.NavPage(title="Example", source_path="example.md", built_path="example/index.md")
        assert generator._source_page_reference(page, site_url="https://docs.example/") == (
            "````markdown\n```interactive\n[Voice](voice.md)\n```\n````\n\n[Voice](https://docs.example/voice/)\n"
        )
    finally:
        generator.DOCS_DIR = original_docs_dir


def test_normalize_published_doc_urls_removes_index_markdown() -> None:
    """Generated plugin URLs should match the published trailing-slash docs routes."""
    generator = _load_generator()

    assert generator._normalize_published_doc_urls(
        "[Automation](https://docs.mindroom.chat/tools/automation-and-platforms/index.md) "
        "[Root](https://docs.mindroom.chat/index.md) "
        "[Anchor](https://docs.mindroom.chat/configuration/models/index.md#file-based-secrets)",
        site_url="https://docs.mindroom.chat/",
    ) == (
        "[Automation](https://docs.mindroom.chat/tools/automation-and-platforms/) "
        "[Root](https://docs.mindroom.chat/) "
        "[Anchor](https://docs.mindroom.chat/configuration/models/#file-based-secrets)"
    )


def test_reference_parts_follow_rendered_anchors_and_ignore_fences() -> None:
    """Keep code examples intact and route even duplicate heading titles by their rendered IDs."""
    generator = _load_generator()
    page = generator.NavPage("Plugins", "plugins.md", "plugins/index.md")
    intro = "# Plugins\n\n## Install\n\n````markdown\n```text\n## Author\n```\n````\n\n### Example\n\n"
    author = "## Author\n\n### Example\n\n[Installation](#install)\n"
    rendered = (
        '<h1 id="plugins">Plugins</h1><h2 id="install">Install</h2><h3 id="example">Example</h3>'
        '<h2 id="author">Author</h2><h3 id="example_1">Example</h3>'
    )

    files = generator._split_reference(
        page,
        intro + author,
        rendered,
        {"Author": "Write a plugin"},
        "https://docs.example/",
    )

    index = files["page__plugins__index.md"]
    assert "https://docs.example/plugins/" in index
    assert "`#plugins` `#install` `#example`" in index
    assert "`#author` `#example_1`" in index
    assert list(files)[1:] == ["page__plugins__overview.md", "page__plugins__write-a-plugin.md"]
    assert files["page__plugins__overview.md"].partition("\n\n")[2] == intro.removesuffix("\n")
    assert files["page__plugins__write-a-plugin.md"].partition("\n\n")[2] == "\n" + author


def test_split_boundary_must_still_exist() -> None:
    """A renamed boundary must not silently merge unrelated tasks."""
    generator = _load_generator()
    page = generator.NavPage("Plugins", "plugins.md", "plugins/index.md")
    with pytest.raises(AssertionError, match=r"plugins\.md.*Author"):
        generator._split_reference(
            page,
            "# Plugins\n\n## Write a plugin\n",
            '<h1 id="plugins">Plugins</h1><h2 id="write-a-plugin">Write a plugin</h2>',
            {"Author": "Write a plugin"},
            "https://docs.example/",
        )


def test_bundled_references_cover_the_entire_nav_corpus() -> None:
    """The installed corpus has one entry point per nav page and no dropped or extra payloads."""
    generator = _load_generator()
    project, nav = generator._load_project_and_nav()
    references = generator.REFERENCES_DIR
    index = (references / "reference-index.md").read_text()
    assert "`page__index.md`" in index
    expected = {"reference-index.md", "llms.txt", "llms-full.txt"}
    for page in nav:
        name = f"page__{page.built_path.replace('/', '__')}"
        assert f"`{name}`" in index
        expected.add(name)
        text = (references / name).read_text()
        if page.source_path in {"plugins.md", "cli.md", "configuration/models.md", "tools/workflows.md"}:
            pieces = re.findall(r"^- .*: `(page__[^`]+\.md)`$", text, re.MULTILINE)
            assert len(pieces) > 1
            assert len(pieces) == len(set(pieces))
            expected.update(pieces)
            text = "".join((references / piece).read_text().partition("\n\n")[2] for piece in pieces)
        assert text == generator._source_page_reference(page, site_url=project["site_url"])
    assert {file.name for file in references.iterdir()} == expected


@pytest.mark.parametrize(
    ("referrer", "link", "piece", "needle"),
    [
        (
            "plugins__plugin-api-structure-manifest",
            "plugins/#embedding-with-a-configured-model",
            "write-plugin-tools",
            "### Embedding with a configured model",
        ),
        ("oauth-framework__index", "plugins/#oauth-providers", "register-oauth-providers", "## OAuth providers"),
        ("getting-started__index", "cli/#config-init", "config", "### config init"),
        ("configuration__threads__index", "configuration/models/#reasoning-levels", "reasoning", "## Reasoning Levels"),
        (
            "tools__workflows__enable-start-manage-runs",
            "tools/workflows/#saved-workflows",
            "saved-workflows-script-runtime",
            "## Saved Workflows",
        ),
        (
            "tools__workflows__saved-workflows-script-runtime",
            "tools/workflows/#resume-a-run",
            "resume-interruptions-working-time",
            "## Resume A Run",
        ),
    ],
)
def test_real_links_route_to_the_piece_that_contains_the_heading(
    referrer: str,
    link: str,
    piece: str,
    needle: str,
) -> None:
    """Follow canonical links and bare fragments without treating a piece as a public URL."""
    references = _load_generator().REFERENCES_DIR
    page, _, fragment = link.partition("#")
    stem = f"page__{page.removesuffix('/').replace('/', '__')}"
    source = references / f"page__{referrer}.md"
    assert any(target in source.read_text() for target in (f"](https://docs.mindroom.chat/{link})", f"](#{fragment})"))
    index = (references / f"{stem}__index.md").read_text()
    route = next(entry for entry in index.split("\n\n") if f"`#{fragment}`" in entry)
    assert f"`{stem}__{piece}.md`" in route
    assert needle in (references / f"{stem}__{piece}.md").read_text()
