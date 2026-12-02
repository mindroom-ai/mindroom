"""Run the live A/B benchmark (requires OPENROUTER_API_KEY and a Pi 1.7.0 binary for the Pi arm)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import signal
import statistics
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from .pi import pi_working_directory
from .runners import ARMS, MINDROOM_ARMS, ROOT, SCRATCH_PREFIX, RunResult, RunSpec, run_arm, run_single_mindroom
from .tasks import TASKS_BY_ID

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Sequence


def _selection(raw: str, name: str, parser: argparse.ArgumentParser, choices: Collection[str] = ()) -> list[str]:
    values = list(dict.fromkeys(value.strip() for value in raw.split(",") if value.strip()))
    if not values:
        parser.error(f"--{name} must not be empty")
    if choices and (unknown := [value for value in values if value not in choices]):
        parser.error(f"unknown --{name}: {', '.join(unknown)}; choose from {', '.join(choices)}")
    return values


def _binary(raw: str, parser: argparse.ArgumentParser) -> str:
    explicit = os.sep in raw or (os.altsep and os.altsep in raw)
    found = shutil.which(str(Path(raw).expanduser().absolute()) if explicit else raw)
    if found is None:
        parser.error(f"executable not found: {raw}")
    # Keep the venv's Python symlink; resolving it would run the base interpreter instead.
    return str(Path(found).absolute())


def _cell(value: str) -> str:
    return value.replace("|", r"\|").replace("\r", " ").replace("\n", " ")


def _median_range(values: Sequence[int | float], format_spec: str, unit: str = "") -> str:
    if not values:
        return "—"
    median = format(statistics.median(values), format_spec)
    if len(values) == 1:
        return f"{median}{unit}"
    return f"{median}{unit} [{format(min(values), format_spec)}-{format(max(values), format_spec)}{unit}]"


def render_markdown(results: list[RunResult], models: list[str], arms: list[str], tasks: list[str]) -> str:
    """Summarize answer, procedure, and runtime metrics by model, arm, and task."""
    lines = [
        "## Results",
        "",
        "| Model | Arm | Passes (overall / answer / procedure) | Avg turns | Avg code / help / top / nested / MCP | Script errors / expected faults / unexpected tool errors | Total tokens | First input | Cost (USD) | Loop wall | Total wall |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    indexed: dict[tuple[str, str, str], list[RunResult]] = {}
    for row in results:
        indexed.setdefault((row.model, row.arm, row.task_id), []).append(row)
    for model in models:
        for arm in arms:
            rows = [r for task in tasks for r in indexed[model, arm, task]]
            costs = [r.cost_usd for r in rows if r.cost_usd is not None]
            cost = f"${sum(costs):.5f}" if costs else "—"
            if costs and len(costs) != len(rows):
                cost += f" ({len(costs)}/{len(rows)} priced)"
            graded = [r for r in rows if r.procedure_passed is not None]
            procedure = f"{sum(r.procedure_passed is True for r in graded)}/{len(graded)}" if graded else "—"
            passes = f"{sum(r.passed for r in rows)}/{len(rows)} / {sum(r.answer_passed for r in rows)}/{len(rows)} / {procedure}"
            first_inputs = [r.first_turn_input_tokens for r in rows if r.first_turn_input_tokens is not None]
            loop_times = [r.loop_elapsed_s for r in rows if r.loop_elapsed_s is not None]
            lines.append(
                f"| {_cell(model)} | {arm} | {passes} | "
                f"{statistics.mean(r.turns for r in rows):.1f} | "
                f"{statistics.mean(r.code_mode_calls for r in rows):.1f} / "
                f"{statistics.mean(r.help_calls for r in rows):.1f} / "
                f"{statistics.mean(r.top_level_tool_calls for r in rows):.1f} / "
                f"{statistics.mean(r.nested_tool_calls for r in rows):.1f} / "
                f"{statistics.mean(r.mcp_server_calls for r in rows):.1f} | "
                f"{sum(r.script_errors for r in rows)} / {sum(r.expected_faults for r in rows)} / "
                f"{sum(r.unexpected_tool_errors for r in rows)} | "
                f"{sum(r.total_tokens for r in rows):,} | {_median_range(first_inputs, ',.0f')} | {cost} | "
                f"{_median_range(loop_times, '.2f', 's')} | {_median_range([r.elapsed_s for r in rows], '.2f', 's')} |",
            )
    lines.extend(
        [
            "",
            "Tokens include all input (cache misses, writes and reads) plus output. "
            "First input and wall times are medians [min-max] over available runs. "
            "Pi loop wall falls back to subprocess runtime without event timestamps. "
            "Pi cost is reported or estimated by Pi; MindRoom cost uses catalog base rates. "
            "A timeout can leave partial counters.",
        ],
    )

    for model in models:
        lines.extend(
            [
                "",
                f"### Task by arm — {_cell(model)}",
                "",
                "Cells: passes/runs · turns · tokens · total wall (median [min-max] across seeds).",
                "",
                "| Task | " + " | ".join(arms) + " |",
                "| --- |" + " --- |" * len(arms),
            ],
        )
        for task in tasks:
            cells = []
            for arm in arms:
                rows = indexed[model, arm, task]
                cells.append(
                    f"{sum(r.passed for r in rows)}/{len(rows)} · "
                    f"{_median_range([r.turns for r in rows], '.1f')} · "
                    f"{_median_range([r.total_tokens for r in rows], ',.0f')} · "
                    f"{_median_range([r.elapsed_s for r in rows], '.1f', 's')}",
                )
            lines.append(f"| {task} | " + " | ".join(cells) + " |")

    lines.extend(["", "### Failure diagnostics", ""])
    failures = [r for r in results if not r.passed]
    if not failures:
        lines.append("None.")
    for r in failures:
        details = _cell(r.error or f"Answer: {r.answer_notes}; procedure: {r.procedure_notes}")[:600]
        preview = f" Reply: {_cell(r.final_text_preview)[:220]}" if r.final_text_preview else ""
        lines.append(f"- **{_cell(r.model)} / {r.arm} / {r.task_id} / seed {r.seed}:** {details}{preview}")
    return "\n".join(lines)


@contextmanager
def _cancel_on_sigterm(*, enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    loop = asyncio.get_running_loop()
    coordinator = asyncio.current_task()
    assert coordinator is not None
    previous = signal.getsignal(signal.SIGTERM)
    terminated = False

    def terminate() -> None:
        nonlocal terminated
        # Repeated signals must not interrupt the cleanup started by the first one.
        if not terminated:
            terminated = True
            coordinator.cancel()

    loop.add_signal_handler(signal.SIGTERM, terminate)
    try:
        yield
    except asyncio.CancelledError:
        if terminated:
            raise SystemExit(128 + signal.SIGTERM) from None
        raise
    finally:
        loop.remove_signal_handler(signal.SIGTERM)
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


async def _run_all(specs: list[RunSpec], concurrency: int, *, handle_sigterm: bool = False) -> list[RunResult]:
    semaphore = asyncio.Semaphore(concurrency)

    async def run(index: int, spec: RunSpec) -> tuple[int, RunResult]:
        async with semaphore:
            return index, await run_arm(spec, pi_cwd=pi_cwd)

    results: dict[int, RunResult] = {}
    with (
        _cancel_on_sigterm(enabled=handle_sigterm),
        pi_working_directory(enabled=any(spec.arm == "pi_codemode" for spec in specs)) as pi_cwd,
    ):
        async with asyncio.TaskGroup() as group:
            pending = [group.create_task(run(i, spec)) for i, spec in enumerate(specs)]
            for future in asyncio.as_completed(pending):
                index, r = await future
                results[index] = r
                print(
                    f"[{len(results)}/{len(specs)}] {'PASS' if r.passed else 'FAIL'} {r.model} {r.arm} {r.task_id} seed {r.seed} "
                    f"· {r.turns} turns · {r.code_mode_calls} code / {r.help_calls} help / "
                    f"{r.top_level_tool_calls} top / {r.nested_tool_calls} nested / {r.mcp_server_calls} mcp "
                    f"· {r.total_tokens:,} tokens · {r.elapsed_s:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
    return [results[i] for i in range(len(specs))]


async def _worker(payload: str) -> None:
    spec = RunSpec(**json.loads(payload))
    directory = Path.cwd()
    tmpdir = os.environ.get("TMPDIR")
    if (
        directory.is_relative_to(ROOT)
        or not directory.name.startswith(SCRATCH_PREFIX)
        or not tmpdir
        or directory != Path(tmpdir).resolve()
        or spec.arm not in MINDROOM_ARMS
    ):
        msg = "Internal MindRoom worker must run from an isolated benchmark scratch directory"
        raise ValueError(msg)
    result = RunResult(spec.task_id, spec.arm, spec.model, seed=spec.seed)
    if os.environ.get("OPENROUTER_API_KEY"):
        loop = asyncio.get_running_loop()
        worker = asyncio.current_task()
        assert worker is not None
        loop.add_signal_handler(signal.SIGTERM, worker.cancel)
        try:
            await run_single_mindroom(spec, directory, result=result)
        except asyncio.CancelledError:
            result.passed = False
            result.error = "MindRoom worker cancelled"
        finally:
            loop.remove_signal_handler(signal.SIGTERM)
    else:
        result.error = "OPENROUTER_API_KEY is required"
    pending = directory / "result.tmp"
    pending.write_text(json.dumps(asdict(result), ensure_ascii=False, allow_nan=False), encoding="utf-8")
    pending.replace(directory / "result.json")


def main(argv: Sequence[str] | None = None) -> None:
    """Run the selected comparison cells or dispatch an isolated MindRoom worker."""
    parser = argparse.ArgumentParser(prog="python -m evals.code_mode.run", description=__doc__)
    parser.add_argument("--models", help="Required for live runs: comma-separated OpenRouter model IDs")
    parser.add_argument(
        "--arms",
        default=",".join(MINDROOM_ARMS),
        help="Comma-separated (default: all MindRoom arms): " + ", ".join(ARMS),
    )
    parser.add_argument("--tasks", default="all", help="Comma-separated task IDs, or all")
    parser.add_argument(
        "--thinking",
        default="medium",
        choices=("off", "minimal", "low", "medium", "high", "xhigh", "max"),
    )
    parser.add_argument("--pi-bin", default="pi", help="Pi 1.7.0 executable (the earendil-works implementation)")
    parser.add_argument(
        "--python-bin",
        default=sys.executable,
        help="Python in a MindRoom venv with the code_mode extra",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="Independent repetitions per cell (not a provider RNG seed)",
    )
    parser.add_argument("--timeout", type=float, default=180, metavar="SECONDS")
    parser.add_argument("--json-out", type=Path, help="Write the full JSON report")
    parser.add_argument("--md-out", type=Path, help="Write the Markdown summary")
    parser.add_argument("--internal-mindroom-run", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.internal_mindroom_run is not None:
        asyncio.run(_worker(args.internal_mindroom_run))
        return
    if args.models is None:
        parser.error("--models is required for live runs")
    if args.concurrency < 1 or args.seeds < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--concurrency, --seeds and --timeout must be positive; timeout must be finite")
    models = _selection(args.models, "models", parser)
    arms = _selection(args.arms, "arms", parser, ARMS)
    tasks = list(TASKS_BY_ID) if args.tasks == "all" else _selection(args.tasks, "tasks", parser, TASKS_BY_ID)
    if not os.environ.get("OPENROUTER_API_KEY"):
        parser.error("OPENROUTER_API_KEY is required for live OpenRouter evaluations")
    python_bin = _binary(args.python_bin, parser)
    pi_bin = _binary(args.pi_bin, parser) if "pi_codemode" in arms else args.pi_bin
    specs = [
        RunSpec(
            task,
            arm,
            model,
            python_bin=python_bin,
            pi_bin=pi_bin,
            thinking=args.thinking,
            timeout_s=args.timeout,
            seed=seed,
        )
        for seed in range(1, args.seeds + 1)
        for model in models
        for task in tasks
        for arm in arms
    ]
    results = asyncio.run(_run_all(specs, args.concurrency, handle_sigterm=True))
    markdown = render_markdown(results, models, arms, tasks)
    print(markdown)
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(markdown + "\n", encoding="utf-8")
    if args.json_out is not None:
        report = {
            "models": models,
            "arms": arms,
            "tasks": tasks,
            "thinking": args.thinking,
            "concurrency": args.concurrency,
            "timeout_s": args.timeout,
            "seeds": args.seeds,
            "results": [asdict(r) for r in results],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
