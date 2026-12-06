---
name: mindroom-docs
description: MindRoom documentation corpus for accurate product, configuration, and workflow guidance.
metadata: '{openclaw:{always:true}}'
---

# MindRoom Docs

Use this skill when the user asks how MindRoom works, how to configure it, or which commands/workflows to follow.

## Inputs

- Use the current conversation request.

## Workflow

1. Call `skill(name="mindroom-docs", path="references/reference-index.md")` first to discover the best page files.
2. Load the smallest number of page references needed with `skill(name="mindroom-docs", path="references/<page-file>.md")`.
3. Use `references/llms.txt` for high-level navigation only.
4. Use `references/llms-full.txt` only when the answer spans many sections and page-level references are insufficient.
5. For setup or administration requests, inspect the available capabilities before claiming the change cannot be performed. Discover and use `config_manager` for changes it supports, then use the documented config-file workflow for other requested changes.
6. Keep the Matrix homeserver, Matrix client, and MindRoom dashboard distinct.
   Use the runtime context for the active homeserver instead of assuming one.
   MindRoom Chat at `https://chat.mindroom.chat` supports custom homeservers.
   Canonical links: docs at `https://docs.mindroom.chat`, backend repo at `https://github.com/mindroom-ai/mindroom`, and MindRoom Chat repo at `https://github.com/mindroom-ai/mindroom-chat`.
   For questions about the MindRoom-hosted service, load `references/page__deployment__hosted-matrix__index.md`; for dashboard questions, load the dashboard page reference.
7. Answer with concrete steps and include the exact reference filenames used.

## Rules

- Prefer page-level references (`references/page__*.md`) over `references/llms-full.txt`.
- Do not invent behavior not present in the references.
- Inspect live configuration when the answer depends on current state; do not infer it from generic documentation.
- If information is missing, state that it is not documented in this skill corpus.

## Available references

- `references/reference-index.md`: mapping of docs pages to reference files.
- `references/llms.txt`: compact docs index.
- `references/llms-full.txt`: full combined docs corpus.
- `references/page__*.md`: per-page rendered markdown references.
