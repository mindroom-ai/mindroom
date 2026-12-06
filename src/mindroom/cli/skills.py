"""Operator commands for workspace skills."""

from __future__ import annotations

import asyncio
from pathlib import Path  # noqa: TC003

import typer

from mindroom.cli.config import activate_cli_runtime, load_config_quiet

__all__ = ["skills_app"]

skills_app = typer.Typer(help="Inspect and maintain workspace skills.")


@skills_app.command("compact")
def _compact(
    agent: str = typer.Option(..., "--agent", help="Configured agent whose workspace to compact."),
    skill: list[str] | None = typer.Option(None, "--skill", "-s", help="Repeat to select skills by name."),  # noqa: B008
    model: str | None = typer.Option(None, "--model", help="Override the compaction model alias."),
    apply: bool = typer.Option(False, "--apply/--dry-run", help="Back up and write changes instead of previewing."),
    force: bool = typer.Option(
        False,
        "--force",
        help="Include skills within their caps and allow applying with truncated evidence.",
    ),
    diff: bool = typer.Option(False, "--diff", help="Show the unified SKILL.md diff."),
    requester: str | None = typer.Option(None, "--requester", help="Workspace owner's Matrix ID for a private agent."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="Select the MindRoom config file."),  # noqa: B008
) -> None:
    """Condense learner-owned workspace skills that exceed their size caps."""
    # Keep model and workspace machinery off the CLI help path.
    from mindroom.config.main import CONFIG_LOAD_USER_ERROR_TYPES, config_validation_summary  # noqa: PLC0415
    from mindroom.matrix.identity import try_parse_historical_matrix_user_id  # noqa: PLC0415
    from mindroom.skill_learning.compact import compact_skills  # noqa: PLC0415
    from mindroom.tool_system.worker_routing import build_requester_execution_identity  # noqa: PLC0415

    requester_id = try_parse_historical_matrix_user_id(requester)
    if requester is not None and requester_id is None:
        msg = "Use a full Matrix user ID such as @requester:example.org."
        raise typer.BadParameter(msg, param_hint="--requester")
    try:
        runtime_paths = activate_cli_runtime(config_path)
        config = load_config_quiet(runtime_paths)
        identity = (
            build_requester_execution_identity(agent_name=agent, runtime_paths=runtime_paths, requester_id=requester_id)
            if requester_id is not None
            else None
        )
        results = asyncio.run(
            compact_skills(
                config,
                runtime_paths,
                agent,
                skill_names=skill,
                model_name=model,
                identity=identity,
                force=force,
                apply=apply,
            ),
        )
    except (ValueError, *CONFIG_LOAD_USER_ERROR_TYPES) as exc:
        typer.echo(f"Skill compaction failed: {config_validation_summary(exc)}", err=True)
        raise typer.Exit(1) from None
    if not results:
        typer.echo(f"No workspace skills found for {agent!r}.")
    for result in results:
        detail = f"{result.name}: {result.status}"
        if (before := result.before) is not None and (after := result.after) is not None:
            detail += (
                f" | SKILL.md {before.markdown_chars:,} → {after.markdown_chars:,} chars"
                f" | total {before.total_bytes:,} → {after.total_bytes:,} bytes"
                f" | support files {before.support_files} → {after.support_files}"
            )
        if result.truncated:
            detail += " | WARNING: Compaction evidence truncated."
        typer.echo(f"{detail} — {message}" if (message := result.error or result.summary) else detail)
        if result.backup_path is not None:
            typer.echo(f"  Backup: {result.backup_path}")
        if diff and result.diff:
            typer.echo(result.diff, nl=False)
    if any(result.status == "error" for result in results):
        raise typer.Exit(1)
