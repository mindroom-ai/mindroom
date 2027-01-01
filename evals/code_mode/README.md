# Code Mode A/B Eval

Compare tool-use strategies against the same deterministic 22-tool stdio MCP server.
Ten synthetic ops tasks cover fan-out, cursor pagination, discovery, mixed structured/text responses, partial failure and retry, bulk updates, large logs, a write/read-back/notify flow, and incident target decisions.
Every task checks the answer and exact final state, and tasks with procedural requirements also verify actual calls from the server audit log.
The paired incident-comment tasks distinguish asking the user to choose between the exact matching incidents from completing the comment on a unique match.
Both require a complete scan before any write handler runs, and the unique match requires exactly one saved comment and a successful receipt.
A comment rejected by its handler because the incident ID is unknown may be corrected after discovery, but in the ambiguous case no call may reach a write handler.
The audit grades server execution order only for calls that reach a handler, including calls rejected by that handler.
It excludes calls rejected by schema validation before dispatch and does not show whether the client consumed a response before issuing the next call.
Offline scripted runs include a different service not registered as a live task and reject reusing the original choices, but do not measure any model's ability to generalize.

The default is all five MindRoom arms:

- `mindroom_monty`: native Monty Code Mode with a deferred MCP catalog.
- `mindroom_monty_only`: native Monty Code Mode with `defer: "code_mode"` on the MCP toolkit, so its tools are available inside Monty but not offered directly or through tool search.
- `mindroom_minimal`: minimal mode exposes Bash with `mindroom-agent python` for programmatic MCP calls.
- `mindroom_cli`: standard mode exposes shell and deferred MCP tools, including the CLI bridge.
- `mindroom_direct`: MCP tools are offered directly, without Code Mode or shell.

**Security note:** the CLI arms run model-selected shell commands and local Python in temporary directories. The process environment is reduced, but a temporary directory is not a filesystem or network sandbox. Run live comparisons only on a machine or VM suitable for untrusted commands.
The CLI arms run with the repo on `PYTHONPATH` and assume a cooperative model rather than providing adversarial anti-cheating isolation.

## Usage

Live comparisons require an explicit `--models` list to avoid starting paid runs by default.

```bash
# Offline, with real stdio MCP and scripted providers (Monty arms need the extra):
uv run pytest tests/evals/test_code_mode.py
uv run --extra code_mode pytest tests/evals/test_code_mode.py

# Paid OpenRouter evaluation; the key must be explicitly supplied in the environment.
OPENROUTER_API_KEY=... uv run --extra code_mode python -m evals.code_mode.run \
  --models anthropic/claude-sonnet-5.6,openai/gpt-6.2-sol \
  --tasks catalog_discovery,partial_failure_batch --seeds 2 \
  --json-out /tmp/code-mode-eval.json --md-out /tmp/code-mode-eval.md

# Optional comparison with the Pi 1.7.0 (earendil-works) binary; otherwise Pi is not used.
OPENROUTER_API_KEY=... uv run --extra code_mode python -m evals.code_mode.run \
  --models anthropic/claude-sonnet-5.6 --arms pi_codemode,mindroom_monty --pi-bin /path/to/pi
```

Markdown is printed to stdout and progress goes to stderr. Files are written only when `--json-out` or `--md-out` is passed. Keep raw JSON reports and call traces out of git. The MCP server can also be run directly with `python -B -m evals.code_mode.ops_mcp_server --state-file /tmp/ops-state.json`.
