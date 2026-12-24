"""Guard synchronous tests against raw wall-clock CPU-budget assertions."""

from __future__ import annotations

import ast
from pathlib import Path

_TESTS_ROOT = Path(__file__).parent


def _perf_counter_names(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Return module names bound to ``time`` and names bound directly to ``perf_counter``."""
    time_modules: set[str] = set()
    perf_counters: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            time_modules.update(alias.asname or alias.name for alias in node.names if alias.name == "time")
        elif isinstance(node, ast.ImportFrom) and node.module == "time":
            perf_counters.update(alias.asname or alias.name for alias in node.names if alias.name == "perf_counter")
    return time_modules, perf_counters


def _is_perf_counter_call(call: ast.Call, time_modules: set[str], perf_counters: set[str]) -> bool:
    """Return whether ``call`` invokes ``time.perf_counter`` through an imported name."""
    if isinstance(call.func, ast.Name):
        return call.func.id in perf_counters
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "perf_counter"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in time_modules
    )


def _is_cpu_budget_with(node: ast.With) -> bool:
    """Return whether ``node`` is a ``with cpu_budget(...)`` block."""
    return any(
        isinstance(item.context_expr, ast.Call)
        and isinstance(item.context_expr.func, ast.Name)
        and item.context_expr.func.id == "cpu_budget"
        for item in node.items
    )


def _unbudgeted_perf_counter_lines(source: str) -> list[tuple[int, str]]:
    """Return raw ``perf_counter`` calls in synchronous tests outside ``cpu_budget`` blocks."""
    tree = ast.parse(source)
    time_modules, perf_counters = _perf_counter_names(tree)
    violations: list[tuple[int, str]] = []

    def visit(node: ast.AST, test_name: str | None = None, *, budgeted: bool = False) -> None:
        if isinstance(node, ast.AsyncFunctionDef):
            return
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            test_name, budgeted = node.name, False
        budgeted_with = isinstance(node, ast.With) and _is_cpu_budget_with(node)
        if (
            test_name is not None
            and not budgeted
            and not budgeted_with
            and isinstance(node, ast.Call)
            and _is_perf_counter_call(node, time_modules, perf_counters)
        ):
            violations.append((node.lineno, test_name))
        child_budgeted = True if budgeted_with else budgeted
        for child in ast.iter_child_nodes(node):
            visit(child, test_name, budgeted=child_budgeted)

    visit(tree)
    return violations


def test_synchronous_tests_use_cpu_budget_for_wall_clock_limits() -> None:
    """Synchronous tests bound CPU work with cpu_budget instead of raw perf_counter wall-clock ceilings."""
    violations: list[str] = []
    for path in sorted(_TESTS_ROOT.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "perf_counter" in source:
            violations.extend(
                f"{path.relative_to(_TESTS_ROOT.parent)}:{line}: {test_name}"
                for line, test_name in _unbudgeted_perf_counter_lines(source)
            )

    assert violations == []


def test_guard_flags_sync_tests_but_allows_async_and_budgeted_calls() -> None:
    """Raw perf_counter calls are flagged only in synchronous tests outside cpu_budget."""
    source = (
        "import time\n"
        "from time import perf_counter\n\n"
        "def test_raw():\n"
        "    time.perf_counter()\n"
        "    perf_counter()\n\n"
        "async def test_async():\n"
        "    time.perf_counter()\n\n"
        "def test_budgeted():\n"
        "    with cpu_budget(1):\n"
        "        time.perf_counter()\n"
        "    time.perf_counter()\n\n"
        "def test_mocked(monkeypatch):\n"
        '    monkeypatch.setattr(time, "perf_counter", object())\n'
    )

    assert _unbudgeted_perf_counter_lines(source) == [(5, "test_raw"), (6, "test_raw"), (14, "test_budgeted")]
