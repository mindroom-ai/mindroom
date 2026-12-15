"""Generate reference files for the bundled mindroom-docs skill."""

from __future__ import annotations

import hashlib
import posixpath
import re
import shutil
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from collections.abc import Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"
ZENSICAL_CONFIG = REPO_ROOT / "zensical.toml"
SKILL_DIR = REPO_ROOT / "skills" / "mindroom-docs"
REFERENCES_DIR = SKILL_DIR / "references"
CACHE_PATH = REPO_ROOT / ".cache" / "mindroom-docs-skill-references.sha256"
_MARKDOWN_LINK_TARGET_PATTERN = re.compile(r"(!?\[[^\]\n]+\]\()([^)]+)(\))")
_FENCE_PATTERN = re.compile(r"^\s*([`~]{3,})")
_ANCHOR_TAG_PATTERN = re.compile(r'<a id="[^"]+"></a>')
_RENDERED_ANCHOR_PATTERN = re.compile(r'<(h[1-6]|a)\b[^>]*?\sid="([^"]+)"')

# Start tasks on authored H2s; the empty key names the opening task.
_SPLIT_PAGES = {
    "plugins.md": {
        "": "Install, configure & update",
        "Plugin API versions": "Plugin API, structure & manifest",
        "Tools module": "Write plugin tools",
        "OAuth providers": "Register OAuth providers",
        "MCP servers": "MCP servers & HTTP routes",
        "Plugin context": "Plugin context & lifecycle",
        "Memory backends": "Build a memory backend",
        "Event sources": "Build plugin event sources",
        "Worker services": "Run services on workers",
        "Origins of your own": "Serve apps on plugin origins",
        "Deciding approvals from a plugin": "Approvals, identity, skills, hooks & commands",
        "Automations": "Automations & plugin testing",
    },
    "cli.md": {"": "Overview & commands"},  # Each command family gets its own task.
    "configuration/models.md": {
        "": "Providers, model fields & examples",
        "Environment Variables": "Environment variables & file-based secrets",
        "OpenAI API Models": "OpenAI and OpenAI-compatible APIs",
        "Codex Models with ChatGPT Login": "Codex with ChatGPT login",
        "Kimi Models with Kimi Code Login": "Kimi with Kimi Code login",
        "Claude Models with a Claude Subscription": "Claude with a subscription",
        "Models with GitHub Copilot": "GitHub Copilot",
        "OpenRouter Provider Routing": "OpenRouter provider routing",
        "Azure OpenAI": "Azure, Bedrock, Ollama & synthetic models",
        "Claude Through OpenRouter": "Claude and GPT through OpenRouter",
        "Extra Kwargs": "Extra kwargs",
        "Prompt Caching": "Prompt caching & cold-cache models",
        "Retries": "Retries, stalled streams & fallbacks",
        "Reasoning Levels": "Reasoning",
        "Hot Reload": "Hot reload & chat overrides",
    },
    "tools/workflows.md": {
        "": "Enable, start & manage runs",
        "What The Script Can Call": "Script calls, agents & sessions",
        "Questions": "Questions, peers & shared state",
        "Runs Inside Runs": "Nested runs, cost limits & run cards",
        "Fan-Out": "Fan-out & parallel edits",
        "Resume A Run": "Resume, interruptions & working time",
        "Where The Script Runs": "Saved workflows & script runtime",
    },
}


@dataclass(frozen=True)
class NavPage:
    """Structured docs page entry extracted from zensical.toml navigation."""

    title: str
    source_path: str
    built_path: str
    section: tuple[str, ...] = ()


def _source_to_built_path(source_path: str) -> str:
    source = Path(source_path)
    parent = source.parent.as_posix()
    if source.name in {"index.md", "README.md"}:
        return "index.md" if parent == "." else f"{parent}/index.md"

    stem = source.stem
    return f"{stem}/index.md" if parent == "." else f"{parent}/{stem}/index.md"


def _collect_nav_pages(items: list[Any], pages: list[NavPage], section: tuple[str, ...] = ()) -> None:
    for item in items:
        assert isinstance(item, dict), "Expected each project.nav entry to be a table in zensical.toml"
        for title, value in item.items():
            if isinstance(value, str):
                pages.append(
                    NavPage(
                        title=str(title),
                        source_path=value,
                        built_path=_source_to_built_path(value),
                        section=section,
                    ),
                )
                continue
            assert isinstance(value, list), f"Expected nested nav list for {title!r} in zensical.toml"
            _collect_nav_pages(value, pages, (*section, str(title)))


def _load_project_and_nav() -> tuple[dict[str, Any], list[NavPage]]:
    parsed = tomllib.loads(ZENSICAL_CONFIG.read_text(encoding="utf-8"))
    project = parsed.get("project", {})
    assert isinstance(project, dict), "Expected [project] table in zensical.toml"
    nav = project.get("nav", [])
    assert isinstance(nav, list), "Expected project.nav to be a list in zensical.toml"

    pages: list[NavPage] = []
    _collect_nav_pages(nav, pages)
    return project, pages


def _digest_paths(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        relative_path = path.relative_to(REPO_ROOT).as_posix()
        digest.update(relative_path.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _cache_key() -> str:
    inputs = sorted([Path(__file__).resolve(), ZENSICAL_CONFIG, *DOCS_DIR.rglob("*.md")])
    references = sorted(path for path in REFERENCES_DIR.rglob("*") if path.is_file()) if REFERENCES_DIR.exists() else []
    return f"{_digest_paths(inputs)}\n{_digest_paths(references)}"


def _is_redirect_stub(path: Path) -> bool:
    """Return whether a docs page is a body-less redirect stub rendered by Zensical's redirect template."""
    text = path.read_text(encoding="utf-8")
    front, separator, _ = text.removeprefix("---\n").partition("\n---\n")
    return text.startswith("---\n") and bool(separator) and "template: redirect.html" in front.splitlines()


def _mkdocs_config(project: dict[str, Any], nav_pages: list[NavPage], site_dir: Path) -> dict[str, Any]:
    site_name = str(project.get("site_name", "MindRoom"))
    site_description = str(project.get("site_description", "MindRoom documentation"))
    site_url = str(project.get("site_url", "https://docs.mindroom.chat/"))
    nav = project.get("nav", [])
    assert isinstance(nav, list), "Expected project.nav to be a list in zensical.toml"

    redirect_stubs = sorted(
        path.relative_to(DOCS_DIR).as_posix() for path in DOCS_DIR.rglob("*.md") if _is_redirect_stub(path)
    )
    return {
        # MkDocs has no redirect.html template, and stubs carry no content worth indexing.
        "exclude_docs": "\n".join(redirect_stubs),
        "site_name": site_name,
        "site_description": site_description,
        "site_url": site_url,
        "docs_dir": str(DOCS_DIR),
        "site_dir": str(site_dir),
        "nav": nav,
        "markdown_extensions": ["attr_list"],
        "plugins": [
            "search",
            {
                "llmstxt": {
                    "sections": {
                        "MindRoom Docs": [page.source_path for page in nav_pages],
                    },
                },
            },
        ],
    }


def _run_mkdocs_build(config: dict[str, Any], temp_dir: Path) -> Path:
    config_path = temp_dir / "mkdocs.llms.yml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    subprocess.run(
        [
            "uvx",
            "--with",
            "mkdocs",
            "--with",
            "mkdocs-llmstxt",
            "mkdocs",
            "build",
            "-f",
            str(config_path),
        ],
        cwd=REPO_ROOT,
        check=True,
    )

    return Path(config["site_dir"]).resolve()


def _clear_reference_dir() -> None:
    REFERENCES_DIR.mkdir(parents=True, exist_ok=True)
    for path in REFERENCES_DIR.iterdir():
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)


def _copy_main_outputs(site_dir: Path, project: dict[str, Any], nav_pages: list[NavPage]) -> None:
    llms_index = site_dir / "llms.txt"
    assert llms_index.exists(), f"Expected generated file: {llms_index}"
    site_url = str(project.get("site_url", "https://docs.mindroom.chat/"))
    normalized_llms_index = _normalize_published_doc_urls(
        llms_index.read_text(encoding="utf-8"),
        site_url=site_url,
    )
    (REFERENCES_DIR / "llms.txt").write_text(normalized_llms_index, encoding="utf-8")

    # Keep the combined corpus for existing raw GitHub links, not for the bundled skill.
    (REFERENCES_DIR / "llms-full.txt").write_text(_source_full_reference(project, nav_pages), encoding="utf-8")


def _strip_frontmatter(text: str) -> str:
    if not text.startswith("---\n"):
        return text

    _, separator, rest = text[4:].partition("\n---\n")
    return rest if separator else text


def _site_url() -> str:
    project, _nav_pages = _load_project_and_nav()
    return str(project.get("site_url", "https://docs.mindroom.chat/"))


def _normalize_published_doc_urls(text: str, *, site_url: str) -> str:
    published_base_url = re.escape(site_url.rstrip("/") + "/")
    return re.sub(
        rf"({published_base_url})([^)\s#]*?)index\.md",
        lambda match: f"{match.group(1)}{match.group(2)}",
        text,
    )


def _resolve_source_link(source_path: str, target: str, site_url: str) -> str | None:
    if (
        "://" in target
        or target.startswith(("#", "mailto:", "tel:", "matrix:", "urn:"))
        or not target.split("#", 1)[0].endswith(".md")
    ):
        return None

    target_path, separator, fragment = target.partition("#")
    source_parent = Path(source_path).parent.as_posix()
    resolved_source_path = posixpath.normpath(posixpath.join(source_parent, target_path))
    if resolved_source_path.startswith("../") or resolved_source_path == "..":
        return None
    if not (DOCS_DIR / resolved_source_path).exists():
        return None

    public_path = _source_to_public_path(resolved_source_path)
    resolved_url = f"{site_url.rstrip('/')}/{public_path}"
    return f"{resolved_url}{separator}{fragment}" if separator else resolved_url


def _source_to_public_path(source_path: str) -> str:
    source = Path(source_path)
    if source.name in {"index.md", "README.md"}:
        parent = source.parent.as_posix()
        return "" if parent == "." else f"{parent}/"
    return f"{source.with_suffix('').as_posix()}/"


def _outside_fences(lines: list[str]) -> Iterator[tuple[int, str]]:
    active_fence: str | None = None
    for i, line in enumerate(lines):
        if fence_match := _FENCE_PATTERN.match(line):
            fence = fence_match.group(1)
            if active_fence is None:
                active_fence = fence
            elif fence[0] == active_fence[0] and len(fence) >= len(active_fence):
                active_fence = None
        elif active_fence is None:
            yield i, line


def _rewrite_source_links(text: str, source_path: str, site_url: str) -> str:
    def replace_match(match: re.Match[str]) -> str:
        resolved_target = _resolve_source_link(source_path, match.group(2), site_url)
        if resolved_target is None:
            return match.group(0)
        return f"{match.group(1)}{resolved_target}{match.group(3)}"

    lines = text.splitlines(keepends=True)
    for i, line in _outside_fences(lines):
        lines[i] = _MARKDOWN_LINK_TARGET_PATTERN.sub(replace_match, _ANCHOR_TAG_PATTERN.sub("", line))
    return "".join(lines)


def _source_page_reference(page: NavPage, *, site_url: str | None = None) -> str:
    source_path = DOCS_DIR / page.source_path
    assert source_path.exists(), f"Expected docs source page: {source_path}"
    source_text = _strip_frontmatter(source_path.read_text(encoding="utf-8")).strip() + "\n"
    return _rewrite_source_links(source_text, page.source_path, site_url or _site_url())


def _source_full_reference(project: dict[str, Any], nav_pages: list[NavPage]) -> str:
    site_name = str(project.get("site_name", "MindRoom"))
    site_description = str(project.get("site_description", "MindRoom documentation"))
    site_url = str(project.get("site_url", "https://docs.mindroom.chat/"))
    sections = [f"# {site_name}", "", f"> {site_description}", "", "# MindRoom Docs"]
    sections.extend(_source_page_reference(page, site_url=site_url).strip() for page in nav_pages)
    return "\n\n".join(section for section in sections if section) + "\n"


def _reference_name(page: NavPage) -> str:
    return f"page__{page.built_path.replace('/', '__')}"


def _split_reference(
    page: NavPage,
    text: str,
    rendered: str,
    starts: dict[str, str],
    site_url: str,
) -> dict[str, str]:
    lines = text.splitlines(keepends=True)
    headings = [(i, line[3:].strip()) for i, line in _outside_fences(lines) if line.startswith("## ")]
    missing = starts.keys() - {"", *(heading for _, heading in headings)}
    assert not missing, f"Stale task boundary on {page.source_path}: {sorted(missing)}"

    # Use the page-wide rendered IDs, including Python-Markdown's suffixes for duplicate titles.
    anchors: list[list[str]] = [[]]
    for tag, fragment in _RENDERED_ANCHOR_PATTERN.findall(rendered):
        if tag == "h2":
            anchors.append([])
        anchors[-1].append(f"`#{fragment}`")
    assert len(anchors) == len(headings) + 1, f"Authored and rendered H2s differ on {page.source_path}"

    map_name = _reference_name(page)
    url = f"{site_url.rstrip('/')}/{_source_to_public_path(page.source_path)}"
    tasks = [(0, 0, starts.get("", "Overview"))]
    for group, (heading_line, title) in enumerate(headings, 1):
        if title in starts or (page.source_path == "cli.md" and title != "Commands"):
            # Keep inter-section whitespace with the next task, not at the end of a file.
            start = heading_line
            while start > tasks[-1][1] and not lines[start - 1].strip():
                start -= 1
            tasks.append((group, start, starts.get(title, title)))
    ends = [*tasks[1:], (len(anchors), len(lines), "")]
    parts = {}
    routes = [f"# {page.title} task references", f"Public page: {url}", "Choose a task or match the URL fragment:"]
    for (group, line, title), (next_group, end, _) in zip(tasks, ends):
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        name = f"{map_name.removesuffix('index.md')}{slug}.md"
        assert name != map_name, f"Task name collides with the map: {page.source_path}: {title}"
        assert name not in parts, f"Duplicate reference name: {name}"
        fragments = " ".join(fragment for section in anchors[group:next_group] for fragment in section)
        routes.append(f"- {title}: `{name}`\n  {fragments}")
        parts[name] = f"> {page.title} — {title}. Public page: {url} · Task map: `{map_name}`\n\n" + "".join(
            lines[line:end],
        )
    return {map_name: "\n\n".join(routes) + "\n", **parts}


def _page_references(site_dir: Path, nav_pages: list[NavPage], project: dict[str, Any]) -> dict[str, str]:
    site_url = str(project.get("site_url", "https://docs.mindroom.chat/"))
    files: dict[str, str] = {}
    for page in nav_pages:
        generated = site_dir / page.built_path
        assert generated.exists(), f"Expected generated page: {generated}"
        text = _source_page_reference(page, site_url=site_url)
        if (starts := _SPLIT_PAGES.get(page.source_path)) is not None:
            html = generated.with_suffix(".html").read_text(encoding="utf-8")
            # Exclude theme navigation and modal headings, keeping only the rendered docs body.
            body = html.split('role="main">', 1)[1].split("<footer", 1)[0]
            files.update(_split_reference(page, text, body, starts, site_url))
        else:
            files[_reference_name(page)] = text
    return files


def _write_reference_index(nav_pages: list[NavPage], project: dict[str, Any]) -> None:
    site_url = str(project.get("site_url", "https://docs.mindroom.chat/"))
    lines = [
        "# MindRoom Docs Reference Index",
        "",
        f"For a listed page under {site_url}, take its URL path without the leading slash, append `index.md` "
        "(add a trailing slash first if needed), replace `/` with `__`, and prefix `page__`.",
        "The site root is `page__index.md`.",
        "For an unlisted page, give its public link and say it is not bundled.",
        "For a task map, choose a task or match the URL's `#fragment` to its file.",
        "A bare `#fragment` in a task file refers to its public page; use that page's task map.",
    ]
    section: tuple[str, ...] | None = None
    for page in nav_pages:
        if section != page.section:
            section = page.section
            lines.extend(("", f"## {' > '.join(section) or 'Overview'}", ""))
        label = " (task map)" if page.source_path in _SPLIT_PAGES else ""
        lines.append(f"- {page.title}: `{_reference_name(page)}`{label}")

    (REFERENCES_DIR / "reference-index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Build and sync generated docs references into the mindroom-docs skill."""
    if CACHE_PATH.exists() and CACHE_PATH.read_text(encoding="utf-8") == _cache_key():
        print(f"Generated references already up to date in {REFERENCES_DIR}")
        return

    project, nav_pages = _load_project_and_nav()
    assert nav_pages, "No docs pages found in zensical.toml navigation"
    with tempfile.TemporaryDirectory(prefix="mindroom-docs-skill-") as tmp:
        tmp_dir = Path(tmp)
        site_dir = tmp_dir / "site"
        config = _mkdocs_config(project, nav_pages, site_dir)
        generated_site_dir = _run_mkdocs_build(config, tmp_dir)

        files = _page_references(generated_site_dir, nav_pages, project)
        _clear_reference_dir()
        _copy_main_outputs(generated_site_dir, project, nav_pages)
        for name, text in files.items():
            (REFERENCES_DIR / name).write_text(text, encoding="utf-8")
        _write_reference_index(nav_pages, project)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(_cache_key(), encoding="utf-8")
    print(f"Generated {len(list(REFERENCES_DIR.glob('*')))} files in {REFERENCES_DIR}")


if __name__ == "__main__":
    main()
