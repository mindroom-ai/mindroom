> Workflows — Saved workflows & script runtime. Public page: https://docs.mindroom.chat/tools/workflows/ · Task map: `page__tools__workflows__index.md`


## Where The Script Runs

- With a worker backend (Docker or Kubernetes), each run's script runs in a dedicated worker of its own, as a [background script](https://docs.mindroom.chat/tools/background-scripts/#worker-and-network-requirements) does, and never falls back to the host when that backend is down.
- Without a worker backend, the script runs as a child process of MindRoom on Linux, only when `defaults.allow_shell_without_worker` is `true` or `MINDROOM_SANDBOX_EXECUTION_MODE` selects [local execution](https://docs.mindroom.chat/tools/background-scripts/#local-execution).
  Otherwise `workflow_write(action="start", ...)` fails with `Workflows run code. Route this agent to a worker, or set defaults.allow_shell_without_worker: true to run it on this machine.`
- The script never runs inside the MindRoom process itself.

## Saved Workflows

A saved workflow is a Python file at `workflows/<name>.py` in the agent's workspace, where `<name>` matches `[a-z0-9][a-z0-9_-]{0,63}`.
Its description is the first non-empty line of its module docstring, and an optional top-level literal `ARGS = {"base": "Branch to compare against"}` documents its arguments.
Listing a saved workflow does not run it.

- `workflow_write(action="save", run_id=..., name=..., description=None)` writes an owned run's script to `workflows/<name>.py`.
  If the script has no module docstring, MindRoom adds one from the explicit `description` or, when omitted, the run's description.
  Saving the exact same content again succeeds; if the file already exists with different content, it refuses with `workflows/<name>.py already exists with different content. Pick another name or edit the file.`
- Store scripts as regular files inside the workspace, with no symlinks in the path, including the `workflows/` directory.
  `workflow_write(action="start", name=...)` snapshots `workflows/<name>.py` at start, so later edits do not affect a running attempt.
- Inside a script, `run(name, args=None)` executes a saved workflow inside a child lane under a `group` node that records the source's SHA-256.
  MindRoom snapshots the file on first use.
  Resume and restart replay use the group's recorded snapshot, even if the file was edited or deleted.
  To pick up an edit, name the `run(name)` group's node ID in `workflow_write(action="resume", ..., rerun=["n4"])`.
  This refreshes the targeted group's source without changing the source pinned by other groups that call the same workflow.
  Before resuming, check what can repeat: plain Python side effects inside the refreshed workflow and [calls after the group](#resume-a-run), even if those calls already succeeded.
  Rerunning an upstream or inner call does not refresh the group's source.
  `run(name, args)` is an inline call inside the current run and adds no delegation depth.
- `!workflows` (or `/workflows`) lists your recent runs in this conversation and saved workflows from workflow-enabled agents you can address in the room.
  If the runtime cannot run workflows, it replies `Workflows are not running here.`
- Saved workflows are workspace code, like skills: anyone who can make that agent write workspace files can create or edit them, and agents that share a workspace share its `workflows/` directory.
  MindRoom writes no run results into the workspace; stored run records and reports stay in MindRoom's workflow store behind the per-requester owner check.

## Moving From Dynamic Workflows

The Dynamic Workflows YAML engine was removed, and configs that still list `dynamic_workflow` fail to load with migration guidance.
Remove the old entry and explicitly add `workflow` only if you intend to let the agent execute arbitrary Python.
The legacy `allowed_tools` setting no longer applies because a workflow inherits its caller's tools.
Rewrite any YAML workflows you want to keep as Python scripts with `def main(args):` under `workflows/<name>.py`, and review your `tool_approval` rules for `workflow_read` and `workflow_write`.

- Old Dynamic Workflow runs and revisions are no longer queryable, while previously published public report links remain usable if their artifacts still exist.
