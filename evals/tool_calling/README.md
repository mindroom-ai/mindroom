# Tool-Calling Eval

Lean full-surface evaluation of MindRoom's real `create_agent` + `run_agent` tool-calling loop with deterministic verifiers.

## What It Tests

Every case builds a real MindRoom agent in a fresh temporary workspace with:
- **Inline toolkits:** `shell`, `filesystem`, `attachments` (`attachment` + `view_file`), `matrix_message`, workspace `skill` (`deploy-check`), and `dynamic_tools` (`tool_search`, `call_tool`).
- **Portable deferred toolkits (`defer: true`):** `chat_ui` (`enable_show_canvas: true`), `workflow`, `thread_tags`, `scheduler`, `memory`, `browser`.

Workspace-local tools (`run_shell_command`, `filesystem`, `skill`, `view_file`, `tool_search`, `call_tool`) execute for real against the temporary workspace.
Matrix, browser, and other external tools validate calls against their real signature and JSON schema before returning per-case stubs.

### Tracked Failure Kinds

- `nested_call_tool_name`: `call_tool` failed to rewrite due to missing/nested `name` or non-object `arguments`.
- `shell_argv_syntax`: `run_shell_command` passed a multi-item argv `list` with shell syntax (`|`, `&&`, `||`, `;`, `>`, `<`, `~`, `$(`, `<<`).
- `hallucinated_action`: passed `action=` to a function whose schema has no `action` parameter (e.g. `show_canvas`, `view_file`).
- `missing_required_param`, `unexpected_param`, `invalid_param_value`, `unknown_tool`, `tool_error`.

## No-cost regression checks

The [schema goldens](../../tests/tool_system/test_toolkits.py) pin the static tool surface.
Scripted agent flows and discovery ranking tests check intent scoring and discovery without a model provider, live browser, or Matrix server.

```bash
uv run --extra browser --extra website pytest -n 0 --no-cov tests/evals/test_tool_calling.py tests/test_dynamic_toolkits.py
```

## Opt-in model comparison

For periodic comparisons or reviews of tool description, schema, or discovery changes, run the affected cases with a weaker local model and optionally repeat with `--model openrouter:<id>`.
Compare first-try passes, recovered passes, and mis-calls on the same cases and turn budget.
The case list, request cap, and concurrency limit are not limits on shell access or provider charges.

**Security note:** Even browser-only live runs expose model-selected shell commands, and `shell_and_edit_fix` imports model-edited Python in its verifier.
A temporary workspace, stripped environment, and isolated `HOME` are not a filesystem or network sandbox.
Run live models only by explicit opt-in in an isolated disposable VM or container with synthetic data, no host mounts or unrelated credentials, and only the network access needed for the provider.
Do not run live evaluations automatically in CI or on a developer host.

```bash
uv run --extra browser python -m evals.tool_calling.run \
  --config /path/to/disposable-eval-config.yaml \
  --model local:inkling-2:mini-vllm \
  --base-url http://127.0.0.1:8000/v1 \
  --cases browser_inspect,discover_browser_tabs \
  --max-turns 5 \
  --concurrency 1
```

The summary goes to `stdout`, logs go to `stderr`, and `--out` optionally saves JSON with call traces that should stay out of git.
