"""The canonical command functions offered by the shell toolkit."""

__all__ = ["SHELL_FUNCTION", "WORKER_SHELL_FUNCTION", "is_shell_command"]

SHELL_FUNCTION = "run_shell_command"
WORKER_SHELL_FUNCTION = "run_worker_command"


def is_shell_command(toolkit: str | None, function: str) -> bool:
    """Match either command belonging to the shell toolkit, not a lookalike function elsewhere."""
    return toolkit == "shell" and function in {SHELL_FUNCTION, WORKER_SHELL_FUNCTION}
