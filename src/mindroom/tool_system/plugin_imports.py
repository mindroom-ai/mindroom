"""Low-level plugin manifest and import helpers for the tool system."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from dataclasses import dataclass, replace
from importlib import import_module, machinery, util
from pathlib import Path
from types import CodeType, ModuleType
from typing import TYPE_CHECKING, Any

from mindroom.config.plugin import PluginEntryConfig  # noqa: TC001
from mindroom.constants import RuntimePaths, resolve_config_relative_path
from mindroom.logging_config import get_logger
from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess, ToolMetadata
from mindroom.tool_system.plugin_identity import LOCAL_HOOK_PLUGIN_NAME, validate_plugin_name
from mindroom.tool_system.registry import PLUGIN_MODULE_PREFIX, record_plugin_root

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "DNS_LABEL",
    "MODULE_IMPORT_CACHE",
    "PLUGIN_API_VERSION",
    "PLUGIN_CACHE",
    "PLUGIN_MANIFEST",
    "ModuleCacheEntry",
    "PluginBase",
    "PluginValidationError",
    "SkippedPlugin",
    "agno_migration_error",
    "collect_plugin_bases",
    "declared_tool_metadata",
    "import_by_name",
    "import_name",
    "load_plugin_base",
    "log_failed_plugin_entry",
    "log_skipped_plugin_entry",
    "module_name",
    "outside_other_plugins",
    "package_parts",
    "plugin_package_name",
    "prepare_module",
    "resolve_plugin_root",
    "restore_plugin_package_chain",
]

logger = get_logger(__name__)

# The (major, minor) plugin API version `mindroom.plugin_api` exports; docs/plugins.md says when to bump it.
PLUGIN_API_VERSION = (1, 76)
_PLUGIN_API_PATTERN = re.compile(r"([0-9]+)\.([0-9]+)")
PLUGIN_MANIFEST = "mindroom.plugin.json"
# One DNS label, as a plugin origin's host takes its plugin's name and a label the plugin picks.
DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_REPO_ROOT = Path(__file__).resolve().parents[3]
_WARNED_PLUGIN_MESSAGES: set[tuple[str, Path]] = set()
_PreparedPluginModule = tuple[ModuleType, dict[str, ModuleType | None]] | None


class PluginValidationError(ValueError):
    """Raised when plugin config or plugin runtime validation fails for authored config."""


def agno_migration_error(error: BaseException, *, tool_name: str | None = None) -> ValueError | None:
    """Return an actionable migration error when ``error`` or its cause is a missing ``agno`` import."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if (
            isinstance(current, ModuleNotFoundError)
            and current.name is not None
            and (current.name == "agno" or current.name.startswith("agno."))
        ):
            subject = f"Tool {tool_name!r}" if tool_name is not None else "Plugin"
            msg = (
                f"{subject} imports removed dependency {current.name!r}; "
                "MindRoom removed Agno support — migrate this plugin to mindroom.plugin_api.Toolkit"
            )
            return ValueError(msg)
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return None


@dataclass(frozen=True)
class _PluginManifest:
    """Validated plugin manifest data."""

    name: str
    # The plugin API version the plugin needs, as the manifest states it.
    mindroom_plugin_api: str | None
    tools_module: str | None
    hooks_module: str | None
    oauth_module: str | None
    memory_module: str | None
    model_module: str | None
    routes_module: str | None
    lifecycle_module: str | None
    origin_module: str | None
    skills: list[str]
    reserved_namespaces: tuple[str, ...]
    worker_preload: bool = False


@dataclass(frozen=True)
class PluginBase:
    """Loaded plugin details that depend only on the manifest."""

    name: str
    mindroom_plugin_api: str | None
    root: Path
    manifest_path: Path
    tools_module_path: Path | None
    hooks_module_path: Path | None
    oauth_module_path: Path | None
    memory_module_path: Path | None
    model_module_path: Path | None
    routes_module_path: Path | None
    lifecycle_module_path: Path | None
    origin_module_path: Path | None
    skill_dirs: list[Path]
    reserved_namespaces: tuple[str, ...]
    # The name Python's import system gives the root of a plugin configured as a package, such as ``my_plugin``.
    package: str | None = None
    # The manifest's promise that importing the plugin once per worker, before any request, equals importing it per call.
    worker_preload: bool = False


@dataclass
class _PluginCacheEntry:
    manifest_mtime: float
    manifest: _PluginManifest


@dataclass(frozen=True, eq=False)
class ModuleCacheEntry:
    """One imported plugin module and the tools it registered while executing."""

    module: ModuleType
    # The tools the module registered while it executed.
    registrations: Mapping[str, ToolMetadata]


@dataclass(frozen=True)
class SkippedPlugin:
    """One configured plugin a load left out, and why; ``root`` is None when its path did not resolve."""

    path: str
    error: Exception
    root: Path | None = None


PLUGIN_CACHE: dict[Path, _PluginCacheEntry] = {}
# Keyed by module name, because nested plugin roots can import one file under several owners.
MODULE_IMPORT_CACHE: dict[str, ModuleCacheEntry] = {}


class _SourceFileLoader(machinery.SourceFileLoader):
    """Compile a plugin module from its source, never a bytecode cache a same-size edit within a second leaves valid."""

    def get_code(self, fullname: str) -> CodeType:
        path = self.get_filename(fullname)
        return self.source_to_code(self.get_data(path), path)


class _PreparedModuleLoader(_SourceFileLoader):
    """Find and load one plugin module into the module prepared for it, which stays at hand when its import fails."""

    module: ModuleType | None = None

    def find_spec(self, name: str, path: object = None, target: object = None) -> machinery.ModuleSpec | None:  # noqa: ARG002
        return self.module.__spec__ if self.module is not None and name == self.name else None

    def create_module(self, spec: machinery.ModuleSpec) -> ModuleType | None:  # noqa: ARG002
        return self.module


# A plugin package directory's file loaders: the default ones, with source compiled as the plugin loader does.
_PLUGIN_FILE_LOADERS = (
    (machinery.ExtensionFileLoader, machinery.EXTENSION_SUFFIXES),
    (_SourceFileLoader, machinery.SOURCE_SUFFIXES),
    (machinery.SourcelessFileLoader, machinery.BYTECODE_SUFFIXES),
)


def _warn_once(message: str, *, path: Path) -> None:
    """Emit one plugin-path warning once per process for the same message/path pair."""
    warning_key = (message, path)
    if warning_key in _WARNED_PLUGIN_MESSAGES:
        return
    _WARNED_PLUGIN_MESSAGES.add(warning_key)
    logger.warning(message, path=str(path))


def collect_plugin_bases(
    plugin_entries: list[PluginEntryConfig],
    runtime_paths: RuntimePaths,
    *,
    retained_names: Mapping[Path, str] | None = None,
) -> tuple[list[tuple[PluginBase, PluginEntryConfig]], list[SkippedPlugin], list[Path]]:
    """Resolve one config's enabled plugins into fresh bases, skipped entries, and retained roots.

    Retained roots use their published names without reading their manifests. Duplicate names raise before imports.
    """
    plugin_bases: list[tuple[PluginBase, PluginEntryConfig]] = []
    skipped: list[SkippedPlugin] = []
    retained_roots: list[Path] = []
    manifest_paths_by_name: dict[str, list[Path]] = {}
    for plugin_entry in plugin_entries:
        if not plugin_entry.enabled:
            continue

        root: Path | None = None
        try:
            root, package = _locate_plugin(plugin_entry.path, runtime_paths)
            # Before its manifest loads, so a plugin whose manifest fails still adds no built-in tools.
            record_plugin_root(root)
            if retained_names is not None and (name := retained_names.get(root)) is not None:
                retained_roots.append(root)
                manifest_paths_by_name.setdefault(name, []).append(root / PLUGIN_MANIFEST)
                continue
            plugin_base = replace(load_plugin_base(root), package=package)
        except Exception as exc:
            log_failed_plugin_entry(plugin_entry, root, exc)
            skipped.append(SkippedPlugin(plugin_entry.path, exc, root))
            continue

        plugin_bases.append((plugin_base, plugin_entry))
        manifest_paths_by_name.setdefault(plugin_base.name, []).append(plugin_base.manifest_path)
    _reject_duplicate_plugin_manifest_names(manifest_paths_by_name)
    return plugin_bases, skipped, retained_roots


def log_failed_plugin_entry(plugin_entry: PluginEntryConfig, root: Path | None, exc: BaseException) -> None:
    """Log one configured plugin that failed to load, not calling a required one skipped, since the primary refuses it."""
    if plugin_entry.required:
        logger.warning("Required plugin failed to load", plugin_path=plugin_entry.path, error=str(exc))
    else:
        log_skipped_plugin_entry(plugin_entry.path, root, exc)


def log_skipped_plugin_entry(
    plugin_path: str,
    root: Path | None,
    exc: BaseException,
) -> None:
    """Log one broken plugin entry without aborting the rest of startup."""
    if root is not None and (not root.exists() or not root.is_dir()):
        _warn_once("Plugin path does not exist, skipping", path=root)
        return

    if isinstance(exc, PluginValidationError) and str(exc).startswith(
        "Configured plugin module could not be resolved:",
    ):
        logger.warning("Plugin module could not be resolved, skipping", spec=plugin_path)
        return

    log_kwargs: dict[str, object] = {"plugin_path": plugin_path, "error": str(exc)}
    if root is not None:
        log_kwargs["path"] = str(root)
    logger.warning("Failed to load plugin, skipping", **log_kwargs)


def _reject_duplicate_plugin_manifest_names(manifest_paths_by_name: Mapping[str, list[Path]]) -> None:
    """Fail plugin loading when configured plugins reuse the same name."""
    duplicates = {name: paths for name, paths in manifest_paths_by_name.items() if len(paths) > 1}
    if not duplicates:
        return

    duplicate_descriptions = ", ".join(
        f"{name}: {', '.join(str(path) for path in paths)}" for name, paths in sorted(duplicates.items())
    )
    logger.error("Duplicate plugin manifest names configured", duplicates=duplicates)
    msg = f"Duplicate plugin manifest names configured: {duplicate_descriptions}"
    raise PluginValidationError(msg)


def resolve_plugin_root(plugin_path: str, runtime_paths: RuntimePaths) -> Path:
    """Resolve a configured plugin path or package spec to its root directory."""
    return _locate_plugin(plugin_path, runtime_paths)[0]


def _locate_plugin(plugin_path: str, runtime_paths: RuntimePaths) -> tuple[Path, str | None]:
    """Return a plugin's root and, for a plugin configured as a package, the package name of that root."""
    parsed_python_spec = _parse_python_plugin_spec(plugin_path)
    if parsed_python_spec is not None and parsed_python_spec[2]:
        located = _locate_python_plugin(plugin_path)
        if located is not None:
            return located
        msg = f"Configured plugin module could not be resolved: {plugin_path}"
        raise PluginValidationError(msg)

    relative = resolve_config_relative_path(plugin_path, runtime_paths)
    if relative.exists():
        return relative, None

    return _locate_python_plugin(plugin_path) or (relative, None)


def _locate_python_plugin(plugin_path: str) -> tuple[Path, str | None] | None:
    parsed = _parse_python_plugin_spec(plugin_path)
    if parsed is None:
        return None

    module_name, subpath, _explicit = parsed
    # Find each later part on disk inside the one before, so finding a plugin runs no package's __init__.py.
    first, *rest = module_name.split(".")
    try:
        # The first part goes through sys.modules and sys.meta_path, which raise for a module without a spec.
        spec = util.find_spec(first)
    except Exception as exc:
        msg = f"Failed to resolve plugin module {plugin_path}: {exc}"
        raise PluginValidationError(msg) from exc
    for part in rest:
        if spec is None or not spec.submodule_search_locations:
            return None
        # By its bare name, a namespace package's path never looks up its unimported parent in sys.modules.
        spec = machinery.PathFinder.find_spec(part, list(spec.submodule_search_locations))
    if spec is None:
        return None

    package: str | None = None
    if spec.submodule_search_locations:
        root = Path(next(iter(spec.submodule_search_locations)))
        # Python imports the subpath's directories inside the package as packages too.
        package = ".".join((module_name, *Path(subpath or "").parts))
    elif spec.origin:
        root = Path(spec.origin).parent
    else:
        return None

    resolved_root = (root / subpath).resolve() if subpath else root.resolve()
    if not resolved_root.exists() or not resolved_root.is_dir():
        return None

    return resolved_root, package


def _parse_python_plugin_spec(plugin_path: str) -> tuple[str, str | None, bool] | None:
    prefixes = ("python:", "pkg:", "module:")
    for prefix in prefixes:
        if plugin_path.startswith(prefix):
            spec = plugin_path[len(prefix) :]
            explicit = True
            break
    else:
        spec = plugin_path
        explicit = False
        if "/" in spec or spec.startswith("."):
            return None

    parts = spec.split(":", 1)
    module_name = parts[0].strip()
    if not module_name:
        return None
    subpath = parts[1].strip() if len(parts) > 1 else None
    if subpath == "":
        subpath = None
    return module_name, subpath, explicit


def load_plugin_base(root: Path) -> PluginBase:
    """Validate and load the manifest and declared paths at a plugin root."""
    if not root.exists() or not root.is_dir():
        msg = f"Configured plugin path does not exist: {root}"
        raise PluginValidationError(msg)

    manifest_path = root / PLUGIN_MANIFEST
    if not manifest_path.exists():
        msg = f"Plugin manifest missing: {manifest_path}"
        logger.error("Plugin manifest missing", path=str(manifest_path))
        raise PluginValidationError(msg)

    if not root.is_relative_to(_REPO_ROOT):
        _warn_once("Loading non-bundled plugin", path=root)

    try:
        manifest_mtime = manifest_path.stat().st_mtime
    except OSError as exc:
        msg = f"Failed to stat plugin manifest {manifest_path}: {exc}"
        logger.exception("Failed to stat plugin manifest", path=str(manifest_path), error=str(exc))
        raise PluginValidationError(msg) from exc

    cached = PLUGIN_CACHE.get(manifest_path)
    if cached and cached.manifest_mtime == manifest_mtime:
        manifest = cached.manifest
    else:
        manifest = _parse_manifest(manifest_path)
        PLUGIN_CACHE[manifest_path] = _PluginCacheEntry(manifest_mtime=manifest_mtime, manifest=manifest)

    tools_module_path = _resolve_module_path(root, manifest.tools_module, kind="tools")
    hooks_module_path = _resolve_module_path(root, manifest.hooks_module, kind="hooks")
    oauth_module_path = _resolve_module_path(root, manifest.oauth_module, kind="oauth")
    memory_module_path = _resolve_module_path(root, manifest.memory_module, kind="memory")
    routes_module_path = _resolve_module_path(root, manifest.routes_module, kind="routes")
    lifecycle_module_path = _resolve_module_path(root, manifest.lifecycle_module, kind="lifecycle")
    origin_module_path = _resolve_module_path(root, manifest.origin_module, kind="origin")
    skill_dirs = _resolve_skill_dirs(root, manifest.skills)

    return PluginBase(
        name=manifest.name,
        mindroom_plugin_api=manifest.mindroom_plugin_api,
        root=root,
        manifest_path=manifest_path,
        tools_module_path=tools_module_path,
        hooks_module_path=hooks_module_path,
        oauth_module_path=oauth_module_path,
        memory_module_path=memory_module_path,
        model_module_path=(root / manifest.model_module).resolve() if manifest.model_module else None,
        routes_module_path=routes_module_path,
        lifecycle_module_path=lifecycle_module_path,
        origin_module_path=origin_module_path,
        skill_dirs=skill_dirs,
        reserved_namespaces=manifest.reserved_namespaces,
        worker_preload=manifest.worker_preload,
    )


def _manifest_name(name: object, path: Path) -> str:
    if not isinstance(name, str):
        msg = f"Plugin manifest missing valid string name ({path})"
        logger.error("Plugin manifest missing valid string name", path=str(path))
        raise PluginValidationError(msg)
    try:
        normalized_name = validate_plugin_name(name)
    except ValueError as exc:
        logger.error("Invalid plugin manifest name", path=str(path), plugin_name=name, error=str(exc))  # noqa: TRY400
        msg = f"{exc} ({path})"
        raise PluginValidationError(msg) from exc
    if normalized_name == LOCAL_HOOK_PLUGIN_NAME:
        msg = f"Plugin name {normalized_name!r} is reserved for in-process hooks ({path})"
        raise PluginValidationError(msg)
    return normalized_name


def _parse_manifest(path: Path) -> _PluginManifest:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"Failed to parse plugin manifest {path}: {exc}"
        logger.exception("Failed to parse plugin manifest", path=str(path), error=str(exc))
        raise PluginValidationError(msg) from exc

    if not isinstance(data, dict):
        msg = f"Plugin manifest must be a JSON object: {path}"
        logger.error("Plugin manifest must be a JSON object", path=str(path))
        raise PluginValidationError(msg)

    normalized_name = _manifest_name(data.get("name"), path)
    mindroom_plugin_api = _check_plugin_api(data.get("mindroom_plugin_api"), normalized_name, path)

    tools_module = _manifest_module(data, "tools_module", path)
    hooks_module = _manifest_module(data, "hooks_module", path)
    oauth_module = _manifest_module(data, "oauth_module", path)
    memory_module = _manifest_module(data, "memory_module", path)
    routes_module = _manifest_module(data, "routes_module", path)
    lifecycle_module = _manifest_module(data, "lifecycle_module", path)
    origin_module = _manifest_module(data, "origin_module", path)
    if origin_module and not DNS_LABEL.fullmatch(normalized_name):
        msg = (
            f"Plugin {normalized_name!r} cannot serve origins: a plugin with an origin_module needs a name of at most"
            f" 63 lowercase letters, digits, and hyphens, starting and ending with a letter or digit ({path})"
        )
        raise PluginValidationError(msg)

    raw_skills = data.get("skills", [])
    if raw_skills is None:
        raw_skills = []
    if not isinstance(raw_skills, list) or any(not isinstance(item, str) for item in raw_skills):
        msg = f"Plugin skills must be a list of strings: {path}"
        logger.error("Plugin skills must be a list of strings", path=str(path))
        raise PluginValidationError(msg)

    reserved_namespaces = data.get("reserved_namespaces", [])
    if not isinstance(reserved_namespaces, list) or not all(
        isinstance(namespace, str) and namespace for namespace in reserved_namespaces
    ):
        event = "Plugin reserved_namespaces must be a list of non-empty strings"
        logger.error(event, path=str(path))
        msg = f"{event}: {path}"
        raise PluginValidationError(msg)

    worker_preload = data.get("worker_preload", False)
    if not isinstance(worker_preload, bool):
        msg = f"Plugin worker_preload must be true or false: {path}"
        raise PluginValidationError(msg)

    return _PluginManifest(
        name=normalized_name,
        mindroom_plugin_api=mindroom_plugin_api,
        tools_module=tools_module,
        hooks_module=hooks_module,
        oauth_module=oauth_module,
        memory_module=memory_module,
        model_module=_manifest_module(data, "model_module", path),
        routes_module=routes_module,
        lifecycle_module=lifecycle_module,
        origin_module=origin_module,
        skills=raw_skills,
        reserved_namespaces=tuple(reserved_namespaces),
        worker_preload=worker_preload,
    )


def _check_plugin_api(needed: object, plugin_name: str, path: Path) -> str | None:
    """Return the plugin API version the manifest needs, refusing another major or a later minor of this one."""
    if needed is None:
        return None
    match = _PLUGIN_API_PATTERN.fullmatch(needed) if isinstance(needed, str) else None
    if match is None:
        msg = f'Plugin mindroom_plugin_api must be a "MAJOR.MINOR" string such as "1.0": {path}'
        raise PluginValidationError(msg)
    major, minor = PLUGIN_API_VERSION
    version = (int(match[1]), int(match[2]))
    if not (major, 0) <= version <= (major, minor):
        advice = "upgrade MindRoom" if version > (major, minor) else "update the plugin"
        msg = f"Plugin {plugin_name!r} needs plugin API {needed}, but this MindRoom provides {major}.{minor}: {advice} ({path})"
        raise PluginValidationError(msg)
    return match[0]


def _manifest_module(data: dict[str, Any], field: str, path: Path) -> str | None:
    """Return the manifest's optional module path ``field``, refusing one that is not a string."""
    module = data.get(field)
    if module is not None and not isinstance(module, str):
        event = f"Plugin {field} must be a string"
        logger.error(event, path=str(path))
        msg = f"{event}: {path}"
        raise PluginValidationError(msg)
    return module


def _resolve_module_path(root: Path, module_path: str | None, *, kind: str) -> Path | None:
    if not module_path:
        return None
    resolved_path = (root / module_path).resolve()
    if not resolved_path.exists() or not resolved_path.is_file():
        msg = f"Plugin {kind} module not found: {resolved_path}"
        logger.error("Plugin module not found", kind=kind, path=str(resolved_path))
        raise PluginValidationError(msg)
    return resolved_path


def _resolve_skill_dirs(root: Path, skills: list[str]) -> list[Path]:
    skill_dirs: list[Path] = []
    for relative_path in skills:
        path = (root / relative_path).resolve()
        if not path.exists() or not path.is_dir():
            msg = f"Plugin skill path is not a directory: {path}"
            logger.error("Plugin skill path is not a directory", path=str(path))
            raise PluginValidationError(msg)
        skill_dirs.append(path)
    return skill_dirs


def _plugin_slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_") or "plugin"


def plugin_package_name(plugin_name: str, plugin_root: Path, prefix: str = PLUGIN_MODULE_PREFIX) -> str:
    """Build the synthetic package name for one plugin root and namespace."""
    digest = hashlib.sha256(str(plugin_root.resolve()).encode()).hexdigest()
    return f"{prefix}{_plugin_slug(plugin_name)}_{digest}"


def _relative_module_name(plugin_root: Path, module_path: Path) -> str:
    relative_path = module_path.relative_to(plugin_root).with_suffix("")
    return ".".join(_plugin_slug(part) for part in relative_path.parts)


def module_name(plugin_name: str, plugin_root: Path, module_path: Path, prefix: str = PLUGIN_MODULE_PREFIX) -> str:
    """Build a plugin module's full name under its synthetic package."""
    package_name = plugin_package_name(plugin_name, plugin_root, prefix)
    return f"{package_name}.{_relative_module_name(plugin_root, module_path)}"


def package_parts(root: Path, module_path: Path) -> tuple[str, ...]:
    """Return the parts of the name a module file inside ``root`` has below it, a package by its ``__init__.py``."""
    parts = module_path.relative_to(root).with_suffix("").parts
    return parts[:-1] if parts[-1:] == ("__init__",) else parts


def outside_other_plugins(plugin: PluginBase) -> PluginBase:
    """Return ``plugin``, keeping names of its own when it lies in another plugin's directory, a manifest above it."""
    if plugin.package is None or not any((parent / PLUGIN_MANIFEST).exists() for parent in plugin.root.parents):
        return plugin
    return replace(plugin, package=None)


def import_name(plugin: PluginBase, module_path: Path) -> str | None:
    """Return the name Python's import system gives one of a package plugin's modules, or None when it gives none."""
    if plugin.package is None:
        return None
    parts = (*plugin.package.split("."), *package_parts(plugin.root, module_path))
    return ".".join(parts) if all(part.isidentifier() for part in parts) else None


def _package_chain_names(plugin_name: str, plugin_root: Path, module_path: Path, prefix: str) -> list[tuple[str, Path]]:
    package_name = plugin_package_name(plugin_name, plugin_root, prefix)
    chain = [(package_name, plugin_root)]
    package_root = plugin_root
    relative_parent = module_path.relative_to(plugin_root).parent
    parent_package_name = package_name
    for part in relative_parent.parts:
        package_root /= part
        parent_package_name = f"{parent_package_name}.{_plugin_slug(part)}"
        chain.append((parent_package_name, package_root))
    return chain


def _snapshot_plugin_package_chain(
    plugin_name: str,
    plugin_root: Path,
    module_path: Path,
    prefix: str,
) -> dict[str, ModuleType | None]:
    return {
        package_name: sys.modules.get(package_name)
        for package_name, _ in _package_chain_names(plugin_name, plugin_root, module_path, prefix)
    }


def _install_plugin_package_chain(
    plugin_name: str,
    plugin_root: Path,
    module_path: Path,
    prefix: str,
    *,
    packages: bool = True,
) -> None:
    for package_name, package_root in _package_chain_names(plugin_name, plugin_root, module_path, prefix):
        sys.path_importer_cache[str(package_root)] = machinery.FileFinder(str(package_root), *_PLUGIN_FILE_LOADERS)
        if not packages or package_name in sys.modules:
            continue
        package = ModuleType(package_name)
        package.__file__ = str(package_root / "__init__.py")
        package.__package__ = package_name
        package.__path__ = [str(package_root)]
        sys.modules[package_name] = package


def restore_plugin_package_chain(previous_packages: dict[str, ModuleType | None]) -> None:
    """Restore the package entries touched while preparing a plugin module."""
    for package_name, previous_module in previous_packages.items():
        if previous_module is None:
            sys.modules.pop(package_name, None)
        else:
            sys.modules[package_name] = previous_module


def prepare_module(
    name: str,
    root: Path,
    path: Path,
    module_name: str,
    prefix: str,
    *,
    by_name: bool = False,
) -> _PreparedPluginModule:
    """Make one plugin module, in sys.modules under its separate namespace, or for ``import_by_name`` when ``by_name``."""
    previous_packages = {} if by_name else _snapshot_plugin_package_chain(name, root, path, prefix)
    _install_plugin_package_chain(name, root, path, prefix, packages=not by_name)
    loader = _PreparedModuleLoader(module_name, str(path)) if by_name else None
    if (spec := util.spec_from_file_location(module_name, path, loader=loader)) is None or spec.loader is None:
        restore_plugin_package_chain(previous_packages)
        return None

    # Made before ``loader.module`` is set, so this one call creates it; the import's own call then returns it.
    module = util.module_from_spec(spec)
    if loader is None:
        sys.modules[module_name] = module
    else:
        loader.module = module
    return module, previous_packages


def import_by_name(module: ModuleType) -> ModuleType:
    """Import ``module``'s name, executing it as any import does: the packages' ``__init__.py`` first, under its lock."""
    loader = module.__spec__.loader if module.__spec__ is not None else None
    assert isinstance(loader, _PreparedModuleLoader)
    # Replaced, never changed in place, so an import another thread runs through the finders skips none of them.
    sys.meta_path = [loader, *sys.meta_path]
    try:
        return import_module(module.__name__)
    finally:
        sys.meta_path = [finder for finder in sys.meta_path if finder is not loader]


def declared_tool_metadata(module_path: Path) -> dict[str, ToolMetadata]:
    """Return the literal tool declarations in one plugin module's source, for a plugin that did not load."""
    try:
        module_tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    except (OSError, SyntaxError, UnicodeError):
        return {}

    module_constants = _module_level_string_constants(module_tree)
    metadata_by_name: dict[str, ToolMetadata] = {}
    for node in ast.walk(module_tree):
        if not isinstance(node, ast.Call):
            continue
        if not _is_register_tool_with_metadata_call(node.func):
            continue
        tool_name = _literal_string_keyword(node, "name", module_constants)
        if tool_name is None:
            continue
        metadata_by_name[tool_name] = ToolMetadata(
            name=tool_name,
            display_name=_literal_string_keyword(node, "display_name", module_constants) or tool_name,
            description=_literal_string_keyword(node, "description", module_constants) or "Unavailable plugin tool",
            category=ToolCategory.INTEGRATIONS,
            # Placeholder for a plugin module that failed to load; the tool is never constructed.
            file_access=ToolFileAccess.NONE,
        )
    return metadata_by_name


def _module_level_string_constants(module_tree: ast.Module) -> dict[str, str]:
    """Map module-level names assigned one string literal, for name=SOME_CONSTANT registrations."""
    constants: dict[str, str] = {}
    for node in module_tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            value = node.value
        else:
            continue
        if not (isinstance(value, ast.Constant) and isinstance(value.value, str)):
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                constants[target.id] = value.value
    return constants


def _is_register_tool_with_metadata_call(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "register_tool_with_metadata"
    if isinstance(node, ast.Attribute):
        return node.attr == "register_tool_with_metadata"
    return False


def _literal_string_keyword(
    node: ast.Call,
    keyword_name: str,
    module_constants: Mapping[str, str],
) -> str | None:
    for keyword in node.keywords:
        if keyword.arg != keyword_name:
            continue
        if isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str):
            return keyword.value.value
        if isinstance(keyword.value, ast.Name):
            return module_constants.get(keyword.value.id)
    return None
