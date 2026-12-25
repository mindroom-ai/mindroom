"""Export the live Matrix HTTP route contract consumed by MindRoom Chat."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi.routing import APIRoute, iter_route_contexts
from starlette.routing import Mount, Route

from mindroom.api.client_api import create_client_api_app
from mindroom.matrix.http_asgi import SECRET_ANSWER_PATH

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastapi import FastAPI


def _operations(app: FastAPI) -> set[tuple[str, str]]:
    operations = set()
    for route in iter_route_contexts(app.routes):
        if not isinstance(route.original_route, Route) or route.path is None or not route.methods:
            continue
        methods = route.methods
        # Starlette adds HEAD to GET; FastAPI's APIRoute records only explicit methods. Neither adds OPTIONS.
        if not isinstance(route.original_route, APIRoute) and "GET" in methods:
            methods = methods - {"HEAD"}
        operations.update((method, route.path) for method in methods)
    return operations


def _group_operations(operations: set[tuple[str, str]]) -> list[dict[str, str | list[str]]]:
    by_path = defaultdict(list)
    for method, path in operations:
        by_path[path].append(method)
    return [{"methods": sorted(methods), "path": path} for path, methods in sorted(by_path.items())]


def build_matrix_http_routes_contract(main_app: FastAPI) -> dict[str, object]:
    """Inspect the apps without starting their lifespans or resolving the live plugins behind the mount."""
    client_app = create_client_api_app(main_app)
    client_operations = _operations(client_app)
    pinned_operations = client_operations & {("POST", SECRET_ANSWER_PATH)}
    generic_operations = client_operations - pinned_operations
    return {
        "version": 1,
        "client_api_routes": _group_operations(generic_operations),
        "pinned_device_routes": _group_operations(pinned_operations),
        # Also exclude device-pinned operations from generic dispatch on older consumers.
        "direct_only_routes": _group_operations(_operations(main_app) - generic_operations),
        "client_api_mounts": sorted(
            route.path
            for route in iter_route_contexts(client_app.routes)
            if isinstance(route.original_route, Mount) and route.path is not None
        ),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Write the canonical JSON fixture without requiring a Matrix server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Output JSON path, or - for stdout")
    args = parser.parse_args(argv)
    with redirect_stdout(sys.stderr):
        from mindroom.api.main import app  # noqa: PLC0415 - keep incidental import logs out of JSON stdout

        serialized = json.dumps(build_matrix_http_routes_contract(app), indent=2, sort_keys=True) + "\n"
    if args.output == "-":
        print(serialized, end="")
        return
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
