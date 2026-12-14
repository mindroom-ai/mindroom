"""Python Sandbox tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import ConfigField, SetupType, ToolCategory, ToolFileAccess, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.python_sandbox import PythonSandboxTools

__all__ = ["python_sandbox_tools"]


@register_tool_with_metadata(
    name="python_sandbox",
    display_name="Python Sandbox",
    description=(
        "Run sandboxed Python code (Monty) for math, data parsing, dates, and text processing with no filesystem, "
        "network, or environment access"
    ),
    category=ToolCategory.DEVELOPMENT,
    file_access=ToolFileAccess.NONE,
    executes_code=False,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="FileCode2",
    icon_color="text-emerald-500",
    config_fields=[
        ConfigField(
            name=name,
            label=label,
            type="number",
            required=False,
            default=default,
            validation={"min": minimum, "max": maximum},
        )
        for name, label, default, minimum, maximum in (
            ("max_memory_mb", "Maximum Memory (MiB)", 64, 8, 512),
            ("timeout_seconds", "Timeout (Seconds)", 10, 0.5, 60),
            ("max_output_bytes", "Maximum Output (Bytes)", 51_200, 1024, 1_048_576),
        )
    ],
    dependencies=["pydantic-monty"],
    docs_url="https://docs.mindroom.chat/tools/execution-and-coding/#python_sandbox",
    function_names=("python_sandbox",),
    action_scoped_grants=("python_sandbox",),
)
def python_sandbox_tools() -> type[PythonSandboxTools]:
    """Return the toolkit for isolated Python snippets."""
    from mindroom.custom_tools.python_sandbox import PythonSandboxTools

    return PythonSandboxTools
