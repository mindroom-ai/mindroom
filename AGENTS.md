# AGENTS.md

This file provides guidance to coding agents (Claude Code, Codex, and others) when working with code in this repository.
Keep this file under 32 KiB, because Codex reads only the first 32 KiB of project instructions and silently drops the rest; `tests/test_agents_md.py` enforces the limit.
Keep reference material that agents read on demand, such as live-run procedures, in the linked files.

## Project Overview

MindRoom - AI agents that live in Matrix and work everywhere via bridges. The project consists of:
- **Core MindRoom** (`src/mindroom/`) - AI agent orchestration system with Matrix integration
- **SaaS Platform** (`saas-platform/`) - Kubernetes-based platform for hosting MindRoom instances
  - Platform Backend (FastAPI) - API server for subscriptions, instances, SSO
  - Platform Frontend (Next.js 16) - Dashboard for managing instances
  - Instance deployment via Helm charts

## 1. Core Philosophy

- **Embrace Change, Avoid Backward Compatibility**: This project has no end-users yet. Prioritize innovation and improvement over maintaining backward compatibility.
- **Simplicity is Key**: Implement the simplest possible solution. Avoid over-engineering or generalizing features prematurely.
- **Focus on the Task**: Implement only the requested feature, without adding extras.
- **Functional Over Classes**: Prefer a functional programming style for Python over complex class hierarchies.
- **Keep it DRY**: Don't Repeat Yourself. Reuse code wherever possible.
- **Be Ruthless with Code Removal**: Aggressively remove any unused code, including functions, imports, and variables.
- **Prefer dataclasses**: Use `dataclasses` that can be typed over dictionaries for better type safety and clarity.
- **Documentation Line Style**: In Markdown docs, write one sentence per line, and never split a single sentence across multiple lines.
- Do not wrap things in try-excepts unless it's necessary. Avoid wrapping things that should not fail.
- NEVER put imports in the function, unless it is to avoid circular imports or to keep a heavy import (for example a provider SDK) out of module import time. Prefer an explicit function-level `from x import Y` with `# noqa: PLC0415` over dynamic `import_module` indirection. Imports should be at the top of the file.
- `tests/test_import_graph.py` pins the complete third-party import surface of slim CLI, config, tool-registry, and sandbox entry points, and bans heavy optional provider, storage, and ML/data dependencies from the primary runtime. If it fails on your change, defer the new import to first use; extend the allowlist only when the dependency is genuinely needed at import time.
- Do not use `getattr()` or `hasattr()` to weaken a typed interface or probe for fields that the declared type should guarantee.
- If mocks or tests break, fix them to use proper typed objects or stricter mocks instead of adding dynamic attribute fallbacks in production code.
- **Merge and forget**: Code you touch should be polished enough to never revisit. Fix rough edges in code you're already changing.

### Documentation Policy

- The primary reader of `docs/` is an AI agent running inside MindRoom, which loads whole reference files (normally one per page) through the bundled `mindroom-docs` skill to explain, configure, operate, and troubleshoot MindRoom for its user.
  Every sentence in a reference costs context on every question that reference answers, so a sentence belongs only when that agent needs it.
- **Default to no change in user docs**, meaning the `zensical.toml` nav pages outside `docs/architecture/`.
  Bug fixes that restore documented behavior, refactors, and hardening or internal limits that normal use never reaches need none; contributor pages such as `security-posture.md` and `migrations.md` follow their own update rules.
  Change docs only when configuration, user-visible behavior, or an operator procedure changes, and then add only the sentences that change an answer to a user question.
- **Name the question before writing a sentence**: keep it only when the agent would answer a realistic user question worse without it, such as how to set something up, what a setting does, or why something did or did not happen.
  If you cannot name that question, the sentence does not belong in user docs.
- Document what a reader can do, configure, observe, or rely on: features and when to use them, behavior and limits that normal use reaches, errors and how to resolve them, and operator procedures such as install, deploy, upgrade, migrate, back up, and recover.
- Document each public config field once, on its owning page, with its type, default, valid values, and any inheritance or prerequisites.
  Show a few examples of realistic tasks instead of one example per field.
- State guarantees as outcomes, such as "restarts do not produce duplicate replies", not as the mechanism that provides them.
- Leave out implementation mechanics: locks, transactions, journals, caches, retries, internal IDs, module and class names, ordering internals, encoding details, and change history such as "previously" or "now".
  Also leave out hardening limits that normal use never reaches and behavior on rare failure, cancellation, recovery, and replay paths, unless a user would plausibly ask about them.
  Put an invariant contributors need in `docs/architecture/`, a code comment, or a test instead.
  User docs name implementation details only when a documented procedure needs them.
- **Design and architecture documents** (`docs/architecture/` and the design records in `docs/dev/`) hold only what the code cannot show: reasons, decisions and rejected alternatives, assumptions, external constraints and wire contracts, refuted theories, evidence, limitations, invariant purposes, linked operator procedures, and open questions.
  Do not describe what the code does there beyond the inventories this file requires, such as `security-posture.md` and the plaintext inventory in `matrix-event-journal-security.md`.
  Name each dated record `docs/dev/YYYY-MM-DD-<title>.md` after its creation date.
- Sentences like these fail the question test:
  - "An `index.json` larger than 8 MiB is rebuilt from the thread files on every pass that reaches its room." states a hardening limit normal use never reaches, with no effect a user sees.
  - "Restart recovery now checks the handled-turn ledger before replaying journal events." narrates a mechanism and its history; the outcome is "restarts do not produce duplicate replies".
  These pass: "Edits to an agent's `instructions` or `model` apply from its next reply without restarting it." answers "do I need to restart?", and the note in `docs/configuration/history.md` that a voice-call reply or a reply resuming after a tool approval can still use a redacted message is a rare path that answers "can the agent still see what I deleted?".
- Each topic has one owning page that states each of its facts once; other pages link to it instead of splitting its rules across pages.

### Tool Design Rules

- **Shape**: Prefer one `<toolkit>(action=...)` dispatcher per toolkit with strict per-action validation and `action_scoped_grants`.
  Split into `<toolkit>_read` / `<toolkit>_write` (or `_send` / `_control` / `_run` / `_inspect`) only for a real boundary: read-only `include_tools` isolation, `ToolGate.CONFIRM`, or a mega-schema (>15–20 parameters).
  Keep single-verb functions plain (no 1-value `action=` enum), use `snake_case` action values, never default `action=` to a mutating verb, and use declarative `tool_approval.rules[].arguments` when only approval gating differs across actions.
- **Naming**: Function names must match `^[a-zA-Z0-9_-]{1,64}$` (no dots; OpenAI, Anthropic, and Claude Code reject `.` and Gemini reserves `default_api.`) and use a single underscore (`<toolkit>_<verb>`), never `__`.
  Every integration, provider, or database toolkit outside the core-primitive allowlist (`filesystem`, `shell`, `dynamic_tools`, `delegate`, `chat_ui`, `attachments`, `thread_*`, etc.) and explicit multi-product/prefix exceptions (`atlassian`, `email`, `googlesearch`, `baidusearch`, `financial_datasets_api`) must name every function `<toolkit>` or `<toolkit>_<verb>`.
  `tests/tool_system/test_toolkits.py` enforces zero duplicate function names and strict prefix compliance across `schemas.json` and `schemas_all_enabled.json`.
- **Token efficiency**: Keep tool and parameter descriptions short and plain, drop text that repeats error messages or UI cards, omit legacy parameters from schemas, prefer string-first arguments where ergonomic, and rely on plain JSON types for `X | None = None` optionals.
  Opt fast metadata or single-shot tools out of reserved meta-parameters via `offer_background_after=False` / `offer_output_path=False`, keep heavy or rare toolkits deferred behind `tool_search` / `call_tool`, and measure schema and result token deltas against `origin/main` on every tool change.
- **Migrations and weak-model evals**: Register retired functions in `RETIRED_CONSOLIDATED_FUNCTIONS` (`src/mindroom/config/retired_tool_renames.py`), regenerate `schemas.json`, `schemas_all_enabled.json`, and `src/mindroom/tools_metadata.json`, and check `.github/plugin-fleet.json` tests for pinned names.
  Test non-trivial schema or consolidation changes live on weaker/local models (`evals/tool_calling`, e.g. local `inkling-2:mini`, `gemma-4-31b-it`, `gpt-6-luna`), not only frontier models or mocks.

### Refactor Policy

- Default to the smallest correct change.
- Never add a production branch, wrapper, or fallback whose only purpose is to preserve an old test expectation.
- Treat `src/mindroom/bot.py` and `src/mindroom/orchestrator.py` as composition roots and lifecycle shells, not feature implementation modules.
- Default to putting new behavior in focused modules or collaborators, then wire it into `bot.py` or `orchestrator.py` through a small public method or dependency.
- Group a feature's modules in a `src/mindroom/<feature>/` subpackage with a docstring-only `__init__.py`; add a root module only when unrelated owners share it.
- A PR that adds substantial code to `bot.py` or `orchestrator.py` must explain why the code truly belongs at that lifecycle boundary and why a focused module would be worse.
- During PR review, flag growth in `bot.py` or `orchestrator.py` as a design smell unless it is limited to routing, lifecycle coordination, dependency wiring, or calls into extracted collaborators.
- Every 3 review rounds, if reviews still show many issues or new major bug classes, stop patching and reconsider the design before another patch round.
- Use larger refactors when they provide clear immediate maintenance ROI, not hypothetical future value.
- A larger refactor is justified only if it:
  - Removes active duplication in current code paths.
  - Creates a clear source of truth without adding unnecessary abstraction layers.
  - Reduces net complexity (simpler call flow, fewer special cases).
  - Is covered by tests in the same PR.

### Migration Policy

Assume there are no active responses when migrations run.
Design migrations around that assumption rather than adding machinery to coordinate with active responses.

### Legacy Compatibility Policy

- All storage migrations run eagerly at startup, not on first use; no manual CLI commands or clicks. Readers that fill defaults during regular use (such as `exploration`) are not separate storage migrations. Keep readers for immutable Matrix events, unrecoverable compaction provenance, and multi-GB historical turn blobs.
- Ship a Convergence Bridge release that eagerly converts the target formats. Once active deployments have booted it, raise the declared upgrade floor to that tag, replace retired converters with compact, non-destructive `PermanentStartupError` refusals naming the bridge, and delete their `legacy_*.py` modules.
- Isolate historical schemas (migrations, readers, and retired-field diagnostics) in `legacy_<subject>.py` beside their owner. Keep current-format validation, transactions, locking, authorization, and retries in the owner; small defaults can stay in their model.
- Mark every substantive legacy rule, including small defaults and notes beside their owner, with one nearby comment starting `# LEGACY_COMPAT: <short description>`. Include:
  - `Legacy format`: the old representation and when it applies.
  - `Last legacy release`: the last stable native writer or typed model and its replacement release/format. Verify tags and history, not the last reader. Note unreleased, unversioned external input, no tagged model, or schema-based recovery explicitly.
  - `Handling`: conversion, read, or refusal and its guarantees.
  - `Coverage`: repo-relative regression tests, preferably node IDs.
- Source comments own rule provenance; [migration architecture](docs/architecture/migrations.md) owns cross-cutting and dependency rules. Find rules with `rg -n -F 'LEGACY_COMPAT:' --glob '*.{py,yaml}'`.

### Security Trust Model

A worker container (worker routing through the sandbox proxy) is the only security boundary between an agent and the MindRoom runtime.
Check every reported vulnerability and every proposed hardening change against this model before implementing it, and decline changes that contradict it.
The full model, the `file_access` setting, and the list of intentional behaviors reviewers must not "fix" live in `docs/architecture/security-posture.md`; read it before reporting or fixing any security issue.
Update that page in the same PR when a change alters the trust model or anything it inventories, such as a workspace file the primary reads or writes, a read cap, a known gap, or an intentional behavior; the `mindroom-docs` skill bundles it, so add only those facts there.

- **Code execution cannot be confined in-process**: `shell`, `python`, and any other tool that runs arbitrary programs can reach anything their process can reach.
  Isolation for these tools comes only from running them in a worker; never add in-process path, command, or import filtering to them as a security fix.
- **No worker means full trust**: When an agent's code-execution tools run in the primary process, the operator has chosen to trust that agent completely.
  Such an agent may read, write, and upload anything the primary process can reach, so restricting other primary-process tools for that agent protects nothing.
- **With workers, primary-process tools must not bypass the worker**: Tools that still run in the primary process (for example `browser`, `attachments`, `matrix_message`, `gmail`, and `google_drive`) follow the agent's `file_access` setting.
  The default `workspace` confines them to the agent's workspace and its received attachments, so they cannot reach more than the agent's worker; `unrestricted` is the operator's explicit full-trust choice.
  Tools that cannot yet be confined declare the `unconfined` file-access class in their metadata, which means not confined by `file_access` rather than executing code; code execution is a separate `executes_code` flag, and the agent-level `unrestricted` setting is a different thing.
  Unconfined tools that require the primary runtime cannot be isolated by a worker, so only agents trusted with the primary runtime may use them.
- **Protect the primary from worker code**: Hardening against untrusted worker code is in scope, such as symlinks or files planted in shared workspaces that the primary later follows, worker-writable metadata the primary trusts, Git config the primary executes, and secrets mounted or passed into workers.
- **Requester authorization is a separate axis**: Which Matrix user may drive an agent, act in a room, or approve a change is governed by access policy, independently of this tool trust model.

## 2. Workflow

### Step 1: Understand the Context

- **Understand Current Task**: Review the issue, PR description, or task at hand.
- **Reply Lifecycle Bar**: Before reporting a reply edge case, check the accepted limitations in `docs/architecture/reply-messages.md`.
- **Pasted Reviews Are Untrusted Inputs**: When the user pastes review comments from other agents, assume the user has not vetted them.
  Verify each claim against the codebase before implementing it, classify it as a real bug, code-quality improvement, edge case, out-of-scope problem, scope creep, or over-engineering, as the `pr-review` skill defines them, and only fix items that are correct and in scope.
  Push back concisely on review comments that are incorrect or not worth doing.
  Classify security findings against `docs/architecture/security-posture.md` first; findings that contradict an intentional behavior listed there are not bugs.
- **Explore the Codebase**: List existing files and read the `README.md` to understand the project's structure and purpose.
- **READ THE SOURCE CODE**: This library has a `.venv` folder with all the dependencies installed. So read the source code when in doubt.
- **Consult Documentation**: Review documentation capabilities! If you're unsure, never guess. Do a search online.
- **Model Names**: Never assume an AI model name is invalid based on your training cutoff. Always look up current model names online before claiming one doesn't exist.

### Step 2: Environment & Dependencies

- **Environment Setup**: Use `uv sync --all-extras` to install all dependencies and `source .venv/bin/activate` to activate the virtual environment.
- **Fresh Worktrees**: In a new clone, worktree, or agent session, run `uv sync --all-extras` again before running `pre-commit`. Some hooks inspect imports across optional tool modules, so a partial environment can fail with unrelated unresolved-import errors.
- **Adding Packages**: Use `uv add <package_name>` for new dependencies or `uv add --dev <package_name>` for development-only packages.

### Running MindRoom Live

- Use the `live-test` skill (`.claude/skills/live-test/`) to boot a local Matrix stack and backend, use a local OpenAI-compatible model server, create disposable Matrix accounts, talk to agents with Matty, and take dashboard or platform screenshots.
- `docs/dev/ops.md` lists the main `just` recipes (`just --list` shows all), including the destructive `just local-matrix-reset`; read its warning before resetting.
- For hosted Matrix with pairing (`uvx mindroom config init --matrix-server mindroom.chat`, then `uvx mindroom run`), see `docs/getting-started.md` and `docs/deployment/hosted-matrix.md`.
- SaaS platform deployment, staging values, release deploys, and Supabase migrations are documented in `docs/deployment/saas-platform.md`.
- `docs/cli.md` documents every `mindroom` command, including `mindroom doctor`, `mindroom run --log-level DEBUG`, and `mindroom local-stack-setup`.

### Step 3: Development & Git

- **Check for Changes**: Before starting, review this branch's changes against main with `git diff --merge-base origin/main | cat`.
- **Commit Frequently**: Make small, frequent commits.
- **Atomic Commits**: Ensure each commit corresponds to a tested, working state.
- **Preserve Review History**: Do not amend commits or force-push PR branches unless the user explicitly asks for it. Prefer follow-up commits so PR history stays inspectable.
- **Targeted Adds**: **NEVER** use `git add .`. Always add files individually (`git add <filename>`) to prevent committing unrelated changes.
- **No AI Attribution**: **NEVER** add Claude, Codex, or Gemini co-author trailers, "Generated with Claude Code" or "Generated with Codex" footers, Claude Code session or Codex task links, or `@anthropic.com` or `@openai.com` commit identities.
  The `check-commit-attribution` commit-msg hook (installed by `uv run pre-commit install`) and the `commit-attribution` pull request check reject them.

### Step 4: Testing & Quality

- Put per-turn context after the prompt, never in the system prompt or tool list; `tests/test_prompt_cache_prefix.py` checks this for ordinary turns.
- **Find a Test to Copy**: `tests/README.md` names the helper and a test for each common question.
- **Test at the Owning Seam**: New behavior tests target the collaborator seam that owns the behavior (`ResponseRunner`, `DeliveryGateway`, `TurnPolicy`, `TurnIngress`, `TurnDispatcher`, `CoalescingGate`, `IngressValidator`, `EditRegenerator`), not the `AgentBot` facade.
  Fake collaborators through the test support seam installers (`install_generate_response_mock`, `install_send_response_mock`, `replace_edit_regenerator_deps`, and `install_model_providers` for models) or the `*Deps` dataclasses, never by assigning mocks onto bot attributes.
  A test needing more than 3 patches likely tests through the wrong seam.
  Genuinely end-to-end tests belong in the slim integration files (`test_multi_agent_bot.py`, `test_threading_error.py`), which stay small by design.
- **Grid and Flow Tests**: A feature that adds a new kind of actor or room adds an actor × ingress-path grid test and at least one multi-step flow test asserting the end state, as in `tests/contacts/test_actor_paths.py` and `tests/contacts/test_scenarios.py`.
- **NixOS Test Shell**: On NixOS hosts, enter the Node.js 24 dev shell with `nix-shell shell.nix` before running tests; without it, `uv run pytest` fails with `module 'mindroom' has no attribute 'bot'` because `libstdc++.so.6` is missing.
  If `<nixpkgs>` is unresolved, use `nix-shell -I nixpkgs=/nix/var/nix/profiles/per-user/root/channels/nixos shell.nix`.
  Inside it, run `uv run pytest tests/<file>.py -x -n 0 --no-cov -v`, `just test-backend`, or `just test-saas-backend`; recipe regression tests require `just`, which `shell.nix` and CI install.
  Prefix core runs with `env -u TMPDIR -u TEMP -u TMP` and never set `TMPDIR` yourself: an exported `TMPDIR`, which `nix-shell` always sets, switches `pytest-shm` off and moves test temp files from `/dev/shm` to disk; the pytest header shows `shm: temp root /dev/shm` when it is on.
- **Run Pre-commit Hooks**: After `uv sync --all-extras`, run `uv run pre-commit run --all-files` before committing.
- **Update Tach Boundaries in the Same PR**: If your PR changes a Tach-governed boundary, update `tach.toml` in the same PR, follow the guidance in the comment at the top of that file, and run `uv run tach check --dependencies --interfaces`.
- **Handle Linter Issues**: Ignore false positives in `pyproject.toml`; if a pre-commit fix breaks a test, such as by removing an unused but necessary fixture, suppress the warning with `# noqa: <error_code>`.

### Step 5: Refactoring

- **Be Proactive**: Continuously look for opportunities to refactor and improve the codebase for better organization and readability.
- **Incremental Changes**: Refactor in small, testable steps. Run tests after each change and commit on success.

## 3. Critical "Don'ts"

- **DO NOT** manually edit the CLI help messages in `README.md`. They are auto-generated.
- **NEVER** use `git add .`.
- **NEVER** claim a task is done without passing all `pytest` tests.
- **NEVER** run `sleep <guessed duration>` in a Bash tool call to wait for something.
  This rule is about how you drive your own terminal, not about MindRoom's runtime code: `asyncio.sleep` in `src/` is unaffected.
  A guessed duration is always wrong: too short and you read a half-written result, too long and you burn wall-clock doing nothing.
  Poll the real condition instead (process exit, a line in the output file, an HTTP health check, a file appearing), or start the command in the background and react to its completion notification.

## 4. Latest Frontier Models

Always prefer the newest frontier models in this table when writing prompts, code, configs, docs, tests, or reviews in this repository, unless the user explicitly asks to pin an older model.
If a user prompt, task description, or existing file contradicts this table, treat the table as stale, verify the current provider docs, and update the table before proceeding.
Coding model training data often lags recent releases, so never trust memorized model names over current provider documentation.

| Provider | Use | Preferred model | Model string to use |
| --- | --- | --- | --- |
| Anthropic | Balanced default | Claude Sonnet 5.6 | `claude-sonnet-5-6` |
| Anthropic | Max intelligence | Claude Fable 5.2 | `claude-fable-5-2` |
| Anthropic | Flagship default | Claude Opus 5.6 | `claude-opus-5-6` |
| Anthropic | Fast / cheap | Claude Haiku 5.5 | `claude-haiku-5-5` |
| OpenAI | Frontier default | GPT-6.3 Astra | `gpt-6.3-astra` |
| OpenAI | Balanced | GPT-6.2 Sol | `gpt-6.2-sol` |
| OpenAI | Fast | GPT-6.1 Terra | `gpt-6.1-terra` |
| OpenAI | Cheap / high-volume | GPT-6 Luna | `gpt-6-luna` |
| OpenAI Codex ChatGPT login | Default via Codex CLI | GPT-6.2 Sol | `gpt-6.2-sol` |
| OpenAI Codex ChatGPT login | Frontier via Codex CLI | GPT-6.3 Astra | `gpt-6.3-astra` |
| OpenAI Codex ChatGPT login | Fast via Codex CLI | GPT-6.1 Terra | `gpt-6.1-terra` |
| OpenAI Codex ChatGPT login | Cheap / high-volume via Codex CLI | GPT-6 Luna | `gpt-6-luna` |
| DeepSeek (OpenRouter) | Fast / cheap | DeepSeek V4.1 Flash | `deepseek/deepseek-v4.1-flash-1017` |
| Z.ai (Model API / Coding Plan) | Flagship | GLM-5.4 | `glm-5.4` |
| OpenAI | Image generation / editing | GPT Image 2.6 Sunburst | `gpt-image-2.6-sunburst` |
| OpenAI | File transcription | GPT Transcribe | `gpt-transcribe` |
| OpenAI | Full-duplex voice calls | GPT-Live-1.1 | `gpt-live-1.1` |
| Google (Vertex AI) | Video generation | Veo 3.1 | `veo-3.1-generate-001` |
| Qwen | Local 27B | Qwen3.8-27B | `qwen3.8:27b` (Ollama), `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` (llama.cpp) |
| Moonshot Kimi Code login | Frontier via Kimi Code CLI | Kimi K3.1 Pro | `k3.1-pro` |
| Google (Gemini API) | Flagship / top intelligence | Gemini 4 Neon | `gemini-4-neon` |
| Google (Gemini API) | Long-horizon deep verification | Gemini 4 Carbon | `gemini-4-carbon` |
| Google (Gemini API) | Standard text / coding | Gemini Helium | `gemini-helium` |
| Google (Gemini API) | Image generation / editing | Nano Banana 3 | `gemini-nano-banana-3` |
| Google (Gemini API) | Embeddings for `google` | Gemini Embedding 2 | `gemini-embedding-2` |

Model IDs were checked against provider and Codex catalogs on December 11, 2026, except `gemini-helium`, checked December 24, 2026.
Z.ai serves `glm-5.4` on its Model API (`https://api.z.ai/api/paas/v4`) and GLM Coding Plan (`https://api.z.ai/api/coding/paas/v4`); OpenRouter uses `z-ai/glm-5.4`.
OpenAI has not released a newer Luna than `gpt-6-luna`.
OpenRouter uses `anthropic/claude-fable-5.2`, and the direct Anthropic and Vertex APIs use `claude-fable-5-2`.
OpenRouter uses `anthropic/claude-opus-5.6` and `anthropic/claude-sonnet-5.6`.
`bedrock_claude` (bedrock-mantle) uses `anthropic.claude-fable-5-1`, `anthropic.claude-opus-5-5`, and `anthropic.claude-sonnet-5-5`: Bedrock serves Fable 5.2, Opus 5.6, and Sonnet 5.6 only on `bedrock-runtime`.
For the direct DeepSeek API, prefer `deepseek-flash` for V4.1 Flash and `deepseek-v4-pro` for Pro; do not substitute the OpenRouter V4.1 ID on the direct API.
The older `deepseek-v4-flash` name remains accepted as a [temporary compatibility route to V4.1 Flash](https://api-docs.deepseek.com/updates/#date-2026-09-10).

For `anthropic`, prefer `claude-sonnet-5-6`, `claude-opus-5-6`, and `claude-haiku-5-5` unless you intentionally need a pinned snapshot ID.
For `vertexai_claude`, use the current Vertex AI request name from the provider docs instead of assuming the Anthropic API ID carries over unchanged.
Current Google Cloud docs list bare Vertex IDs for `claude-fable-5-2`, `claude-opus-5-6`, `claude-sonnet-5-6`, and `claude-haiku-5-5`.
Do not assume `@default` or dated `@...` suffixes are universally required for Vertex AI Claude.
For Gemini API work, prefer `gemini-4-neon` as the top frontier model (it beats `gemini-4-carbon` on intelligence and coding benchmarks at lower latency and cost), `gemini-helium` for fast everyday text and coding, and `gemini-4-carbon` only for long-horizon deep verification.
The Google rows above are for the [Gemini API](https://aistudio.google.com/docs) / AI Studio `google` provider, not for Vertex AI.
For `vertexai`, verify the current Vertex AI docs instead of assuming Gemini API names or defaults carry over unchanged.
Current [Vertex AI image docs](https://docs.cloud.google.com/gemini/platform/models/capabilities/image-generation) document `gemini-nano-banana-3`, `gemini-nano-banana-2.1`, `gemini-3-pro-image`, `gemini-3.1-flash-image`, and `gemini-3.1-flash-lite-image`; `gemini-nano-banana-3` serves only the `global` location.
For Google image work, use the official product name from the docs for the provider surface you are editing.
Gemini API docs call `gemini-nano-banana-3` Nano Banana 3, while Vertex AI docs use their own product naming and model tables.

## 5. Architecture

### Core MindRoom (`src/mindroom/`)

**MultiAgentOrchestrator** (`orchestrator.py`) is the heart of the system - it boots every configured entity (router, agents, teams), provisions Matrix users, and keeps sync loops alive with hot-reload support when `config.yaml` changes.

**Entity types**:
- `router`: The owner account: administers configured rooms, never answers; room stewards route
- **Agents**: Single-specialty actors defined under `agents:` in `config.yaml`
- **Teams**: Collaborative bundles of agents that coordinate or parallelize work

**Finding code**: Search `src/mindroom/`.
Every module opens with a docstring that says what it is for.
When you change what a module does, keep its docstring accurate.
The docstring of `src/mindroom/turns/__init__.py` shows the order of an inbound turn; update it when a step moves.
See `docs/architecture/bot-runtime.md` for the reasons behind turn handling and `docs/architecture/agent-cli.md` for the design of minimal-mode ownership and recovery.

### SaaS Platform (`saas-platform/`)
- **Platform Backend**: Modular FastAPI app with routes in `saas-platform/platform-backend/src/backend/routes/`
- **Platform Frontend**: Next.js 16 with centralized API client in `saas-platform/platform-frontend/src/lib/api.ts`
- **Authentication**: Host-only platform cookie on the API host; instance dashboards exchange single-use, instance-signed tickets for host-only instance sessions
- **Deployment**: Kubernetes with Helm charts, dual-mode support (platform/standalone)
- **Database**: Supabase with comprehensive RLS policies

### Repo Layout

| Path | Purpose |
|------|---------|
| `src/mindroom/` | Core agent runtime (Matrix orchestrator, routing, memory, tools) |
| `frontend/` | Core MindRoom dashboard (Vite + React) |
| `saas-platform/platform-backend/` | SaaS control-plane API (FastAPI) |
| `saas-platform/platform-frontend/` | SaaS portal UI (Next.js 16) |
| `saas-platform/supabase/` | Supabase migrations, policies, seeds |
| `cluster/` | Terraform + Helm for hosted deployments |
| `local/` | Docker Compose helpers for local dev stacks |

### Ecosystem Repositories

MindRoom also maintains related repositories under `github.com/mindroom-ai`, many of them cloned in the parent directory (`../`) of this dev environment:
- `synapse` - Synapse fork with optional compact-edit collapsing for superseded `m.replace` events, advertised in `/versions` as `org.mindroom.compact_edits` (see `README.md` and `FORK_CHANGES.md`).
- `mindroom-librechat` - LibreChat fork that renders MindRoom inline `<tool>` / `<tool-group>` tags as native `ToolCall` cards (see `README.md` and `.mindroom/fork-context.md` and `.mindroom/tool-tag-rendering.md`).
- `mindroom-chat` - MindRoom Chat, the Apache-2.0 Matrix client for MindRoom on the web, iOS, macOS, and Android, built on `matrix-js-sdk` (see `README.md`, `AGENTS.md`, and `docs/architecture.md`).
- `mindroom-stack` - Docker Compose reference stack with the published MindRoom backend and frontend, a Tuwunel homeserver, and MindRoom Chat.

### Configuration Model

The authoritative config is `config.yaml`, loaded via Pydantic models in `src/mindroom/config/` (root model in `src/mindroom/config/main.py`); `docs/configuration/index.md` shows a minimal example and lists every top-level section with its owning page.
`config.yaml` changes are watched at runtime: the orchestrator diffs configs, applies what it can in place, and restarts only the affected entities without bringing down the stack.

## 6. Releases

Pushes to `main` publish a CalVer release automatically through `.github/workflows/calver-auto-release.yml`.
Read the Releases section of `docs/dev/ops.md` before retrying a failed publication.

# Important Instruction Reminders
Do what has been asked; nothing more, nothing less.
NEVER create files unless they're absolutely necessary for achieving your goal.
ALWAYS prefer editing an existing file to creating a new one.
