"""Report dead code without treating internal module exports as uses."""

import ast
import tomllib
from dataclasses import dataclass
from pathlib import Path

from vulture import Vulture

REPO_ROOT = Path(__file__).resolve().parents[1]
WHITELIST_PATH = REPO_ROOT / "vulture_whitelist.py"

# Only external APIs and dynamic lookups can use exports without an in-repo reference.
PUBLIC_ALL_FILES = frozenset(
    {
        "src/mindroom/__init__.py",
        "src/mindroom/headless.py",
        "src/mindroom/hooks/__init__.py",
        "src/mindroom/memory/__init__.py",
        "src/mindroom/plugin_api.py",
        "src/mindroom/plugin_http.py",
        "src/mindroom/plugin_testing.py",
        "src/mindroom/prompts.py",
        "src/mindroom/script_sdk.py",
        "src/mindroom/tool_system/tool_calls.py",
        "src/mindroom/workflow.py",
    },
)


@dataclass(frozen=True)
class VultureSettings:
    """Dead-code settings from pyproject.toml."""

    paths: list[str]
    ignore_decorators: list[str]
    min_confidence: int
    sort_by_size: bool


class ScopedAllVulture(Vulture):
    """Honor __all__ only for modules with external consumers."""

    def __init__(self, *, ignore_decorators: list[str], repo_root: Path = REPO_ROOT) -> None:
        """Resolve the allowlist relative to the repository, not the working directory."""
        super().__init__(ignore_decorators=ignore_decorators)
        self._repo_root = repo_root.resolve()
        self._public_all_files = frozenset((self._repo_root / path).resolve() for path in PUBLIC_ALL_FILES)

    def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802 - AST visitor name
        """Suppress only Vulture's special handling of internal __all__ strings."""
        # Vulture.visit already visits the children; visit_Assign only records __all__ strings.
        assigns_all = any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets)
        if assigns_all and (self._repo_root / self.filename).resolve() not in self._public_all_files:
            return
        super().visit_Assign(node)


def load_vulture_settings() -> VultureSettings:
    """Load the shared Vulture configuration."""
    with (REPO_ROOT / "pyproject.toml").open("rb") as config:
        return VultureSettings(**tomllib.load(config)["tool"]["vulture"])


def scavenge_vulture(settings: VultureSettings, *, include_whitelist: bool = True) -> ScopedAllVulture:
    """Analyze the configured paths, optionally omitting the manual whitelist."""
    scanner = ScopedAllVulture(ignore_decorators=settings.ignore_decorators)
    paths = [REPO_ROOT / path for path in settings.paths]
    scanner.scavenge([path for path in paths if include_whitelist or path != WHITELIST_PATH])
    return scanner


def main() -> int:
    """Run the repository's dead-code check and return Vulture's exit code."""
    settings = load_vulture_settings()
    scanner = scavenge_vulture(settings)
    return scanner.report(min_confidence=settings.min_confidence, sort_by_size=settings.sort_by_size)


if __name__ == "__main__":
    raise SystemExit(main())
