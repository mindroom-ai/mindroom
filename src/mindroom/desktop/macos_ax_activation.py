"""Electron and Chromium macOS Accessibility detection, lazy enablement, and teardown cleanup."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

# PyObjC ApplicationServices exposes dynamic runtime symbols.
# ruff: noqa: ANN401

CHROMIUM_APP_IDS = frozenset(
    {
        "com.google.Chrome",
        "com.google.Chrome.canary",
        "com.brave.Browser",
        "com.microsoft.edgemac",
        "org.chromium.Chromium",
        "company.thebrowser.Browser",
        "com.vivaldi.Vivaldi",
        "com.operasoftware.Opera",
    },
)
ELECTRON_FRAMEWORK_NAMES = (
    "Electron Framework.framework",
    "Chromium Embedded Framework.framework",
)
SPARSE_TREE_INTERACTIVE_THRESHOLD = 2
_MAX_CACHE_ENTRIES = 256


def _application_launch_date(application: object) -> object:
    getter = getattr(application, "launchDate", None)
    return getter() if callable(getter) else None


def _application_pid(application: object) -> int:
    getter = getattr(application, "processIdentifier", None)
    if not callable(getter):
        msg = "Running application does not expose processIdentifier()."
        raise TypeError(msg)
    return int(getter())


def bundle_path_for_application(application: object) -> str | None:
    """Resolve the local filesystem ``.app`` bundle path for an ``NSRunningApplication``."""
    getter = getattr(application, "bundleURL", None)
    if not callable(getter):
        return None
    bundle_url = getter()
    if bundle_url is None:
        return None
    path_getter = getattr(bundle_url, "path", None)
    if callable(path_getter):
        resolved = path_getter()
        return str(resolved) if isinstance(resolved, str) and resolved else None
    if isinstance(bundle_url, str) and bundle_url:
        if bundle_url.startswith("file://"):
            parsed = unquote(urlsplit(bundle_url).path)
            return parsed or None
        if bundle_url.startswith("/"):
            return bundle_url
    return None


def _bundle_has_electron_or_cef(bundle_path: str) -> bool:
    frameworks_dir = Path(bundle_path) / "Contents" / "Frameworks"
    try:
        return any((frameworks_dir / framework).exists() for framework in ELECTRON_FRAMEWORK_NAMES)
    except OSError:
        return False


def _bounded_set[K, V](cache: dict[K, V], key: K, value: V) -> None:
    if key not in cache and len(cache) >= _MAX_CACHE_ENTRIES:
        cache.pop(next(iter(cache)))
    cache[key] = value


@dataclass(slots=True)
class AXEnablementTracker:
    """Detect Electron/Chromium apps, flip AX enablement attributes lazily, and reset flips on teardown."""

    enabled_pids: dict[int, object]
    _bundle_framework_cache: dict[str, bool]
    _pid_chromium_cache: dict[tuple[int, object], bool]
    _flipped: dict[tuple[int, object, str], None]

    @classmethod
    def create(cls) -> AXEnablementTracker:
        """Create an empty enablement tracker."""
        return cls(
            enabled_pids={},
            _bundle_framework_cache={},
            _pid_chromium_cache={},
            _flipped={},
        )

    def is_chromium_or_electron(self, application: object, app_id: str) -> bool:
        """Return whether ``application`` is a known Chromium/Electron app or embeds Electron/CEF frameworks."""
        pid = _application_pid(application)
        launch_date = _application_launch_date(application)
        pid_key = (pid, launch_date)
        cached = self._pid_chromium_cache.get(pid_key)
        if cached is not None:
            return cached
        detected = app_id in CHROMIUM_APP_IDS or app_id.startswith("com.electron.")
        if not detected:
            bundle_path = bundle_path_for_application(application)
            if bundle_path is not None:
                bundle_cached = self._bundle_framework_cache.get(bundle_path)
                if bundle_cached is None:
                    bundle_cached = _bundle_has_electron_or_cef(bundle_path)
                    _bounded_set(self._bundle_framework_cache, bundle_path, bundle_cached)
                detected = bundle_cached
        _bounded_set(self._pid_chromium_cache, pid_key, detected)
        return detected

    def ensure_enabled(
        self,
        services: Any,
        application: object,
        app_id: str,
        *,
        allow_unlisted_probe: bool = False,
    ) -> bool:
        """Enable AX for detected Chromium/Electron apps (or sparse unlisted apps).

        Returns ``True`` only when an attribute was newly flipped from non-True to ``True``.
        """
        pid = _application_pid(application)
        launch_date = _application_launch_date(application)
        if pid in self.enabled_pids and self.enabled_pids[pid] == launch_date:
            return False
        chromium_electron = self.is_chromium_or_electron(application, app_id)
        if not chromium_electron and not allow_unlisted_probe:
            return False
        app_element = services.AXUIElementCreateApplication(pid)
        success = services.kAXErrorSuccess
        unsupported = getattr(services, "kAXErrorAttributeUnsupported", -25205)

        flipped, settled, err = self._try_enable_attribute(
            services,
            app_element,
            "AXManualAccessibility",
            pid=pid,
            launch_date=launch_date,
        )
        if settled:
            _bounded_set(self.enabled_pids, pid, launch_date)
            return flipped
        if err == unsupported:
            if chromium_electron:
                fb_flipped, fb_settled, fb_err = self._try_enable_attribute(
                    services,
                    app_element,
                    "AXEnhancedUserInterface",
                    pid=pid,
                    launch_date=launch_date,
                )
                if fb_settled or fb_err in {success, unsupported}:
                    _bounded_set(self.enabled_pids, pid, launch_date)
                return fb_flipped
            _bounded_set(self.enabled_pids, pid, launch_date)
        return False

    def _try_enable_attribute(
        self,
        services: Any,
        app_element: object,
        attribute: str,
        *,
        pid: int,
        launch_date: object,
    ) -> tuple[bool, bool, int]:
        """Return ``(newly_flipped, settled, ax_error)`` while preserving user-enabled attributes."""
        copy_err, prior = services.AXUIElementCopyAttributeValue(app_element, attribute, None)
        if copy_err == services.kAXErrorSuccess and prior is not None and bool(prior):
            return False, True, services.kAXErrorSuccess
        error = int(services.AXUIElementSetAttributeValue(app_element, attribute, True))
        if error == services.kAXErrorSuccess:
            _bounded_set(self._flipped, (pid, launch_date, attribute), None)
            return True, True, error
        return False, False, error

    def reset_all(self, services: Any, workspace: object | None = None) -> int:
        """Restore every tracked ``False -> True`` AX attribute flip back to ``False``."""
        live_launch_dates: dict[int, object] | None = None
        if workspace is not None:
            running_getter = getattr(workspace, "runningApplications", None)
            if callable(running_getter):
                live_launch_dates = {}
                for app in running_getter():
                    with suppress(Exception):
                        live_launch_dates[_application_pid(app)] = _application_launch_date(app)
        reset_count = 0
        for pid, launch_date, attribute in list(self._flipped):
            if live_launch_dates is not None and (
                pid not in live_launch_dates or live_launch_dates[pid] != launch_date
            ):
                continue
            with suppress(Exception):
                app_element = services.AXUIElementCreateApplication(pid)
                services.AXUIElementSetAttributeValue(app_element, attribute, False)
                reset_count += 1
        self._flipped.clear()
        self.enabled_pids.clear()
        self._pid_chromium_cache.clear()
        return reset_count


__all__ = [
    "CHROMIUM_APP_IDS",
    "ELECTRON_FRAMEWORK_NAMES",
    "SPARSE_TREE_INTERACTIVE_THRESHOLD",
    "AXEnablementTracker",
    "bundle_path_for_application",
]
