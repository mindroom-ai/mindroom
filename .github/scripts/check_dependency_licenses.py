"""Check the repository's locked dependencies against the SPDX license policy."""

from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import tempfile
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    from collections.abc import Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCKFILES = (
    Path("uv.lock"),
    Path("saas-platform/platform-backend/uv.lock"),
    Path("frontend/bun.lock"),
    Path("saas-platform/platform-frontend/bun.lock"),
)
CACHE_SCHEMA = 1

# Each exception matches a release and exactly what was reviewed (empty = missing metadata).
# For an external source, use the source diagnostic instead of a license expression.
ALLOWLIST: dict[tuple[str, str], tuple[str, str]] = {
    ("npm", "@giscus/react"): ("3.1.0", ""),  # MIT in the source tree at the published gitHead.
    ("npm", "@supabase/auth-ui-react"): ("0.4.7", ""),  # MIT in the npm tarball.
    ("pypi", "cuda-toolkit"): ("13.2.2", ""),  # Metapackage; its component wheels are checked separately.
    ("pypi", "daytona-analytics-api-client"): ("0.234.1", ""),  # Apache-2.0 in sdist.
    ("pypi", "daytona-analytics-api-client-async"): ("0.234.1", ""),  # Apache-2.0 in sdist.
    ("pypi", "docutils"): (
        "0.22.4",
        "(BSD) AND (GPL) AND (Public-Domain)",
    ),  # GPL notice covers the rst.el editor mode.
    ("pypi", "fal-client"): ("1.0.3", ""),  # Apache-2.0 in wheel.
    # Apache-2.0 inference code; the separate model terms are not a software copyleft license.
    ("pypi", "livekit-local-inference"): (
        "0.3.2",
        "(Apache-2.0 AND LicenseRef-LiveKit-Model) AND (Other/Proprietary License)",
    ),
    ("pypi", "nvidia-cublas"): ("13.4.1.3", ""),  # NVIDIA CUDA EULA in wheel.
    ("pypi", "nvidia-cuda-cccl"): (
        "13.3.5.0.6",
        "LicenseRef-NVIDIA-Proprietary",
    ),  # CUDA EULA plus open component notices.
    ("pypi", "nvidia-cuda-cupti"): ("13.2.86", ""),  # NVIDIA CUDA EULA in wheel.
    ("pypi", "nvidia-cuda-nvrtc"): ("13.2.86", ""),  # NVIDIA CUDA EULA in wheel.
    ("pypi", "nvidia-cuda-runtime"): ("13.2.86", ""),  # NVIDIA CUDA EULA in wheel.
    ("pypi", "nvidia-cudnn-cu13"): ("9.26.0.51", ""),  # NVIDIA SDK agreement in wheel.
    ("pypi", "nvidia-cufft"): ("12.2.0.57", ""),  # NVIDIA CUDA EULA in wheel.
    ("pypi", "nvidia-cufile"): ("1.17.1.22", ""),  # NVIDIA CUDA EULA in wheel.
    ("pypi", "nvidia-cusolver"): ("12.2.0.11", ""),  # NVIDIA CUDA EULA in wheel.
    ("pypi", "nvidia-cusparse"): ("12.7.10.12", ""),  # NVIDIA CUDA EULA in wheel.
    ("pypi", "nvidia-cusparselt-cu13"): ("0.8.1", "NVIDIA Proprietary Software"),  # NVIDIA SDK agreement in wheel.
    ("pypi", "nvidia-nccl-cu13"): ("2.30.7", ""),  # BSD-3-Clause in wheel.
    ("pypi", "nvidia-nvjitlink"): ("13.5.37", "LicenseRef-NVIDIA-Proprietary"),  # NVIDIA CUDA EULA in wheel.
    ("pypi", "nvidia-nvshmem-cu13"): ("3.7.2", ""),  # NVIDIA CUDA EULA in wheel.
    ("pypi", "nvidia-nvtx"): ("13.2.86", ""),  # Apache-2.0 in wheel.
    ("pypi", "peewee"): ("4.5.3", ""),  # MIT in wheel.
    # Dev build tool; the Bootloader Exception covers generated executables.
    ("pypi", "pyinstaller"): ("6.22.3", "(GPL-2.0-or-later WITH Bootloader-exception) AND (GPL)"),
    # Companion build hooks; only the Apache-2.0 runtime hooks ship in executables.
    ("pypi", "pyinstaller-hooks-contrib"): ("2026.10", "(Apache-2.0) AND (GPL)"),
    # SciPy is BSD; the GPL declaration covers GCC runtime libraries with the GCC exception.
    ("pypi", "scipy"): (
        "1.18.1",
        "(BSD) AND (BSD-3-Clause) AND (BSD-3-Clause-Open-MPI) AND (GPL-3.0-or-later WITH GCC-exception-3.1) AND (LGPL-2.1-or-later)",
    ),
    ("pypi", "vodozemac"): ("0.10.0", ""),  # MIT in sdist.
    ("pypi", "zep-cloud"): ("3.30.0", ""),  # Apache-2.0 in sdist.
}

# SPDX identifiers and common legacy equivalents approved by this policy.
_PERMISSIVE_AND_WEAK = """
    0bsd apache-1.1 apache-2.0 artistic-2.0 bakoma-fonts-licence bitstream-charter blueoak-1.0.0
    bsd bsd-2-clause bsd-2-clause-patent bsd-3-clause bsd-3-clause-clear bsd-3-clause-open-mpi
    bsd-4-clause bsl-1.0 cc-by-4.0 cc0-1.0 cddl-1.0 cddl-1.1 cnri-python ecl-2.0 epl-1.0 epl-2.0
    ftl hpnd isc lgpl lgpl-2.0 lgpl-2.1 lgpl-3.0 lgpl-2.0-only lgpl-2.1-only lgpl-3.0-only
    lgpl-2.0-or-later lgpl-2.1-or-later lgpl-3.0-or-later mit mit-0 mit-cmu mit-modern-variant
    mpl-1.0 mpl-1.1 mpl-2.0 mpl-2.0-no-copyleft-exception ofl-1.1 postgresql psf-2.0 public-domain
    python-2.0 python-2.0.1 qhull unlicense upl-1.0 wtfpl x11 zlib zpl-2.1
"""
ALLOWED_IDS = frozenset(_PERMISSIVE_AND_WEAK.split())
LEGACY_NAMES = {
    "Apache-2.0": r"apache(?: license,?| software license)?(?: version)? ?2(?:\.0)?(?: license)?|apache software license",
    "BSD": r"bsd(?: license)?|bsd-style license for gist/yorick colormaps\.",
    "BSD-2-Clause": r"2-clause bsd(?: license)?|bsd 2-clause(?: license)?",
    "BSD-3-Clause": r"3-clause bsd(?: license)?|bsd 3-clause(?: license)?",
    "ISC": r"(?:isc|internet systems consortium) license(?: \(iscl\))?",
    "MIT": r"(?:the )?mit license(?: \(mit\))?",
    "MPL-2.0": r"mozilla public license 2\.0(?: \(mpl 2\.0\))?",
    "PSF-2.0": r"psfl?|python software foundation license",
    "Unlicense": r"the unlicense(?: \(unlicense\))?",
    "BaKoMa-Fonts-Licence": r"bakoma fonts licen[cs]e",
    "HPND": r"historical permission notice and disclaimer(?: \(hpnd\))?",
    "Public-Domain": r"public domain",
    "LGPL": r"lgplv[23](?:\.[01])?|(?:gnu )?(?:library or lesser |lesser |library )general public license(?: \(lgpl\))?(?: v?[23](?:\.[01])?)?",
    "GPL": r"gnu general public license(?: \(gpl\))?(?: v?[123](?:\.0)?(?: \(gplv[123]\))?)?",
    "GPL-2.0-or-later WITH Bootloader-exception": r"gplv2-or-later with a special exception which allows to use pyinstaller to build and distribute non-free programs \(including commercial ones\)",
    "AGPL": r"affero|(?:gnu )?affero general public license(?: v?3(?:\.0)?)?",
    "SSPL": r"server side public license(?: v?1(?:\.0)?)?",
    "BUSL": r"business source license(?: v?1\.1)?",
}
IDENTIFIER = r"[a-z0-9][a-z0-9.-]*(?::LicenseRef-[a-z0-9.-]+)?\+?"
TOKEN = re.compile(rf"[()]|{IDENTIFIER}|[^\s]", re.IGNORECASE)
NPM_NAME = re.compile(r"(?:@[a-z0-9_~][a-z0-9_~.-]*/)?[a-z0-9_~][a-z0-9_~.-]*", re.IGNORECASE | re.ASCII)
NPM_VERSION = re.compile(r"\d+\.\d+\.\d+(?:-[a-z0-9.-]+)?(?:\+[a-z0-9.-]+)?", re.IGNORECASE | re.ASCII)
PYPI_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
PYPI_VERSION = re.compile(r"v?\d[a-z0-9.!+_-]*", re.IGNORECASE | re.ASCII)
# Protect whole JSON strings before matching comments; then remove trailing commas the same way.
JSON_STRING = r'"(?:[^"\\]|\\.)*"'
JSONC_COMMENTS = re.compile(rf"{JSON_STRING}|//[^\r\n]*|/\*[\s\S]*?\*/")
JSONC_COMMAS = re.compile(rf"{JSON_STRING}|,(?=\s*[}}\]])")


class Package(NamedTuple):
    """A normalized registry release, or an external source requiring explicit review."""

    ecosystem: str
    name: str
    version: str
    source_issue: str = ""

    @property
    def key(self) -> str:
        """Return the cache and diagnostic identifier."""
        return f"{self.ecosystem}:{self.name}@{self.version or '(unresolved)'}"


def _local_path(value: str, lockfile: Path) -> bool:
    base = lockfile.parent.resolve()
    root = REPO_ROOT if base.is_relative_to(REPO_ROOT) else base
    return (base / value).resolve().is_relative_to(root)


def _uv_packages(text: str, path: Path) -> Iterator[Package]:
    for entry in tomllib.loads(text)["package"]:
        source = entry["source"]
        kind = next(iter(source), "unknown")
        if len(source) == 1 and kind in {"editable", "directory", "virtual"} and _local_path(source[kind], path):
            continue
        name = re.sub(r"[-_.]+", "-", entry["name"]).lower()
        version = entry.get("version", "")
        if not PYPI_NAME.fullmatch(name):
            msg = "invalid PyPI package name"
            raise ValueError(msg)
        if not PYPI_VERSION.fullmatch(version):
            version = ""
        registry = urlsplit(source.get("registry", ""))
        if len(source) != 1 or (registry.scheme, registry.netloc.lower()) not in {
            ("https", "pypi.org"),
            ("https", "pypi.org:443"),
        }:
            issue = f"unsupported uv source ({kind})"
        else:
            issue = "" if version else "missing or invalid PyPI version"
        yield Package("pypi", name, version, issue)


def _bun_packages(text: str, path: Path) -> Iterator[Package]:
    stripped = JSONC_COMMENTS.sub(lambda m: m[0] if m[0].startswith('"') else " ", text)
    data = json.loads(JSONC_COMMAS.sub(lambda m: m[0] if m[0].startswith('"') else "", stripped))
    for alias, entry in data["packages"].items():
        if not isinstance(entry, list):
            msg = "expected a Bun package array"
            raise TypeError(msg)
        resolved = entry[0]
        name, sep, version = resolved.rpartition("@")
        if resolved.startswith("workspace:") or (sep and version.startswith("workspace:")):
            workspace = (resolved if resolved.startswith("workspace:") else version).removeprefix("workspace:")
            if ":" not in workspace and _local_path(workspace, path):
                continue
        if not NPM_NAME.fullmatch(name):
            name, version = alias, ""
        if not NPM_VERSION.fullmatch(version):
            # Opaque source locators are not suitable as release identifiers.
            version, issue = "", "unsupported Bun source"
        else:
            issue = "unsupported Bun tarball override" if len(entry) > 1 and entry[1] else ""
        yield Package("npm", name.lower(), version, issue)


def _read_lockfile(path: Path) -> Iterator[Package]:
    text = path.read_text(encoding="utf-8")
    if path.name == "uv.lock":
        return _uv_packages(text, path)
    if path.name == "bun.lock":
        return _bun_packages(text, path)
    msg = "expected a uv.lock or bun.lock"
    raise ValueError(msg)


def _legacy_name(value: str) -> str:
    cleaned = " ".join(value.split())
    for license_id, pattern in LEGACY_NAMES.items():
        if re.fullmatch(pattern, cleaned, re.IGNORECASE):
            return license_id
    return cleaned


def _legacy_expression(text: str) -> str:
    # Normalize full names before splitting (e.g. "GNU Library or Lesser …").
    name = _legacy_name(text)
    if name != " ".join(text.split()):
        return name
    return " ".join(
        _legacy_name(part) for part in re.split(r"([()]|(?<![\w.-])(?:OR|AND)(?![\w.-]))", name, flags=re.IGNORECASE)
    ).strip()


def _combined(terms: list[str]) -> str:
    # Absent explicit alternatives, require every independently declared license.
    unique = list(dict.fromkeys(terms))
    return " AND ".join(f"({term})" for term in unique) if len(unique) > 1 else (unique[0] if unique else "")


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _declared_heading(expression: str) -> bool:
    # An SPDX-like declaration may itself be disallowed. Retain it even if a classifier disagrees.
    try:
        return _Expression(expression).parse() or bool(
            re.search(r"\b(?:(?:a?gpl|sspl|busl)(?:\b|v[23])|bsl-1\.1|licenseref-)", expression, re.IGNORECASE),
        )
    except (ValueError, RecursionError):
        return False


def _pypi_license(info: dict) -> str:
    if expression := _text(info.get("license_expression")):
        return expression
    terms = [
        _legacy_name(classifier.split(" :: ")[-1])
        for classifier in (info.get("classifiers") or [])
        if classifier.startswith("License ::")
        and classifier not in {"License :: OSI Approved", "License :: DFSG approved"}
    ]
    text = _text(info.get("license"))
    if not text or text.lower() in {"unknown", "dual license", "n/a"}:
        return _combined(terms)

    # Look at the title/declaration, not incidental words in license boilerplate.
    lines = text.splitlines()
    heading = lines[0].removeprefix("SPDX-License-Identifier:").strip()
    heading = re.sub(
        r"^(?:this (?:software|package) is )?(?:licensed|distributed|released) under (?:the terms of )?(?:the )?",
        "",
        heading,
        flags=re.IGNORECASE,
    ).rstrip(".")
    for pattern, license_id in (
        (r"apache license\s+version 2\.0, january 2004", "Apache-2.0"),
        (r"bsd license \(see license\.[a-z]+ for details\), copyright", "BSD"),
        (
            r"(?:copyright .{1,400}?\s+)?(?:all rights reserved\.\s+)?redistribution and use in source and binary forms",
            "BSD",
        ),
        (
            r"(?:(?:the )?mit license(?: \(mit\))?\s+)?(?:copyright .{1,400}?\s+)?permission is hereby granted, free of charge, to any person obtaining a copy",
            "MIT",
        ),
    ):
        if re.match(pattern, text, re.IGNORECASE | re.DOTALL):
            heading = license_id
            break
    primary = _legacy_expression(heading)
    if len(lines) == 1 or _declared_heading(primary):
        # A classifier can repeat one half of an explicitly declared dual license.
        ids = {token.upper() for token in TOKEN.findall(primary)}
        terms = [primary, *(term for term in terms if term.upper() not in ids)]
    for line in lines[1:]:
        if match := re.match(r"\s*(?:License|SPDX-License-Identifier):\s*(\S.*?)\s*$", line, re.IGNORECASE):
            terms.append(_legacy_expression(match[1]))
    return _combined(terms) or primary


def _npm_license(info: dict) -> str:
    license_value = info.get("license")
    direct = _text(license_value.get("type") if isinstance(license_value, dict) else license_value)
    if direct:
        return _legacy_expression(direct)
    return _combined([_legacy_expression(_text(item.get("type"))) for item in info.get("licenses", []) or []])


class _Expression:
    def __init__(self, text: str) -> None:
        self.tokens = iter(TOKEN.findall(text.upper()))
        self.token = next(self.tokens, "")

    def take(self, token: str) -> bool:
        if self.token != token:
            return False
        self.token = next(self.tokens, "")
        return True

    def parse(self) -> bool:
        allowed = self.either()
        if self.token:
            msg = "unexpected token in SPDX expression"
            raise ValueError(msg)
        return allowed

    def identifier(self) -> str:
        token = self.token
        if token in {"AND", "OR", "WITH"} or not re.fullmatch(IDENTIFIER, token, re.IGNORECASE):
            msg = "expected an SPDX identifier"
            raise ValueError(msg)
        self.take(token)
        return token

    def atom(self) -> bool:
        if self.take("("):
            allowed = self.either()
            if not self.take(")"):
                msg = "unclosed SPDX group"
                raise ValueError(msg)
            return allowed
        base = self.identifier()
        if self.take("WITH") and self.identifier().endswith("+"):
            msg = "an SPDX exception cannot end in '+'"
            raise ValueError(msg)
        return base.lower().removesuffix("+") in ALLOWED_IDS

    def both(self) -> bool:
        allowed = self.atom()
        while self.take("AND"):
            allowed &= self.atom()
        return allowed

    def either(self) -> bool:
        allowed = self.both()
        while self.take("OR"):
            allowed |= self.both()
        return allowed


def license_allowed(expression: str) -> bool:
    """Evaluate the whole SPDX expression; unrecognized licenses never grant permission."""
    try:
        return _Expression(_legacy_expression(expression)).parse()
    except (ValueError, RecursionError):
        return False


def _retry_delay(header: str) -> float:
    if header.isdecimal():
        return float(header)
    try:
        return max(0.0, (parsedate_to_datetime(header) - datetime.now(UTC)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return 0.0


def fetch_license(package: Package) -> str:
    """Fetch and extract metadata for a pinned PyPI or npm release."""
    name, version = quote(package.name, safe="@"), quote(package.version, safe="")
    pypi = package.ecosystem == "pypi"
    url = f"https://pypi.org/pypi/{name}/{version}/json" if pypi else f"https://registry.npmjs.org/{name}/{version}"
    if urlsplit(url).scheme != "https":
        msg = "registry metadata requires HTTPS"
        raise ValueError(msg)
    request = Request(  # noqa: S310 -- URL is built from fixed HTTPS registry origins.
        url,
        headers={"User-Agent": "mindroom-dependency-license-check/1.0", "Accept": "application/json"},
    )
    for attempt in range(4):
        delay = 0.5 * 2**attempt
        try:
            with urlopen(request, timeout=15) as response:  # noqa: S310
                data = json.load(response)
            if not isinstance(data, dict) or "error" in data:
                msg = "unexpected registry metadata response"
                raise ValueError(msg)
            return _pypi_license(data["info"]) if pypi else _npm_license(data)
        except HTTPError as exc:
            delay = max(delay, _retry_delay(exc.headers.get("Retry-After", "")))
            if attempt == 3 or (exc.code != 429 and not 500 <= exc.code < 600) or delay > 60:
                raise
        except (OSError, http.client.HTTPException):
            if attempt == 3:
                raise
        time.sleep(delay)
    msg = "registry retry limit reached"
    raise RuntimeError(msg)


def _read_cache(path: Path) -> dict[str, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == CACHE_SCHEMA and isinstance(data.get("entries"), dict):
            return {key: value for key, value in data["entries"].items() if isinstance(value, str)}
    except (OSError, ValueError):
        pass  # An unavailable or obsolete cache is a miss, not permission to skip a lookup.
    return {}


def _write_cache(path: Path, entries: dict[str, str]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False) as tmp:
        json.dump({"schema": CACHE_SCHEMA, "entries": entries}, tmp, sort_keys=True)
        tmp.close()
        Path(tmp.name).replace(path)


def _collect(paths: list[Path]) -> tuple[dict[Package, set[Path]], list[str]]:
    references: dict[Package, set[Path]] = {}
    errors = []
    for path in paths:
        try:
            for package in _read_lockfile(REPO_ROOT / path):
                references.setdefault(package, set()).add(path)
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            errors.append(f"{path}: invalid lockfile: {exc}")
    return references, errors


def _resolve(
    references: dict[Package, set[Path]],
    cache: dict[str, str],
) -> tuple[dict[str, str], dict[Package, str], int]:
    entries, errors = {}, {}
    releases = [package for package in references if not package.source_issue]
    with ThreadPoolExecutor(max_workers=20) as executor:
        pending = {}
        for package in releases:
            if package.key in cache:
                entries[package.key] = cache[package.key]
            else:
                pending[executor.submit(fetch_license, package)] = package
        for future in as_completed(pending):
            package = pending[future]
            try:
                entries[package.key] = future.result()
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError) as exc:
                errors[package] = f"registry lookup failed: {exc}"
    return entries, errors, len(pending)


def _check_policy(
    references: dict[Package, set[Path]],
    entries: dict[str, str],
    lookup_errors: dict[Package, str],
) -> tuple[list[str], list[Package]]:
    errors, exceptions = [], []
    for package, paths in sorted(references.items()):
        expression = entries.get(package.key, "") if not package.source_issue else ""
        issue = package.source_issue or lookup_errors.get(package)
        if not issue and license_allowed(expression):
            continue
        if package not in lookup_errors and ALLOWLIST.get((package.ecosystem, package.name)) == (
            package.version,
            package.source_issue or expression,
        ):
            exceptions.append(package)
            continue
        reason = issue or ("license not permitted by policy" if expression else "missing license metadata")
        detected = repr(expression[:300]) if expression else "(none)"
        errors.append(f"{package.key} [{', '.join(map(str, sorted(paths)))}]: {reason}; license: {detected}")
    return errors, exceptions


def main(argv: list[str] | None = None) -> int:
    """Check the default lockfiles, or explicitly supplied files, and report all violations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lockfiles", nargs="*", type=Path, help="lockfiles to check instead of the repository defaults")
    parser.add_argument("--cache-file", type=Path, help="use and update this JSON metadata cache")
    args = parser.parse_args(argv)
    paths = args.lockfiles or list(LOCKFILES)
    references, errors = _collect(paths)
    entries, lookup_errors, misses = _resolve(references, _read_cache(args.cache_file) if args.cache_file else {})
    errors_found, exceptions = _check_policy(references, entries, lookup_errors)
    errors.extend(errors_found)
    if args.cache_file:
        try:
            _write_cache(args.cache_file, entries)
        except OSError as exc:
            errors.append(f"could not write metadata cache: {exc}")
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    pypi_count = sum(package.ecosystem == "pypi" for package in references)
    print(
        f"OK: {len(paths)} lockfiles, {pypi_count} unique PyPI and {len(references) - pypi_count} unique npm releases; "
        f"cache {len(entries) - misses} hits / {misses} misses; {len(exceptions)} allowlisted.",
    )
    if exceptions:
        print(f"Allowlist: {', '.join(package.key for package in exceptions)}")
    if not args.lockfiles and (unused := ALLOWLIST.keys() - {(p.ecosystem, p.name) for p in exceptions}):
        print(
            f"Unused license exceptions: {', '.join(f'{eco}:{name}' for eco, name in sorted(unused))}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
