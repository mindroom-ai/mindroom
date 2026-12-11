import { isPlainObject } from "./configSchema";

type SafeEdit =
  "scalar" | "string" | "strings" | "subtree" | { [key: string]: SafeEdit };

// Exact paths only: provider maps can carry routing or credential overrides.
const SAFE_EDITS: SafeEdit = {
  tags: "subtree",
  metadata: "subtree",
  display_name: "scalar",
  icon: "scalar",
  context_window: "scalar",
  stream_idle_timeout_seconds: "scalar",
  timeout_seconds: "scalar",
  threshold: "scalar",
  speed: "scalar",
  voice: "string",
  temperature: "scalar",
  timeout: "scalar",
  max_tokens: "scalar",
  pricing: {
    input: "scalar",
    output: "scalar",
    cache_read: "scalar",
    cache_write: "scalar",
    tiers: "subtree",
  },
  reasoning: { levels: "strings", default: "scalar" },
  http_options: { timeout: "scalar" },
  extra_kwargs: {
    temperature: "scalar",
    timeout: "scalar",
    max_tokens: "scalar",
    max_completion_tokens: "scalar",
    max_output_tokens: "scalar",
    top_p: "scalar",
    top_k: "scalar",
    stop: "strings",
    stop_sequences: "strings",
    reasoning_effort: "scalar",
    speed: "scalar",
    language: "string",
    prompt: "string",
    voice: "string",
    metadata: "subtree",
    http_options: { timeout: "scalar" },
    client_params: { timeout: "scalar", http_options: { timeout: "scalar" } },
  },
};

function hasOwn(value: object, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(value, key);
}

function equalConfigValue(before: unknown, after: unknown): boolean {
  if (Object.is(before, after)) return true;
  if (Array.isArray(before) && Array.isArray(after)) {
    return (
      before.length === after.length &&
      before.every((entry, index) => equalConfigValue(entry, after[index]))
    );
  }
  return (
    isPlainObject(before) &&
    isPlainObject(after) &&
    Object.keys(before).length === Object.keys(after).length &&
    Object.entries(before).every(
      ([key, entry]) =>
        hasOwn(after, key) && equalConfigValue(entry, after[key]),
    )
  );
}

function onlySafeEdits(
  before: unknown,
  after: unknown,
  rule: SafeEdit,
): boolean {
  if (rule === "subtree" || equalConfigValue(before, after)) return true;
  if (typeof rule === "string") {
    return [before, after].every((value) => {
      if (value == null || typeof value === "string") return true;
      return rule === "scalar"
        ? typeof value === "number" || typeof value === "boolean"
        : rule === "strings" &&
            Array.isArray(value) &&
            value.every((item) => typeof item === "string");
    });
  }
  const left = before ?? {};
  const right = after ?? {};
  if (!isPlainObject(left) || !isPlainObject(right)) return false;
  return Object.keys({ ...left, ...right }).every((key) => {
    if (hasOwn(rule, key))
      return onlySafeEdits(left[key], right[key], rule[key]);
    return (
      hasOwn(left, key) &&
      hasOwn(right, key) &&
      equalConfigValue(left[key], right[key])
    );
  });
}

/** Drop trust tags unless every edit is known not to change the destination. */
export function withoutStaleDestinationTags<T extends object>(
  before: unknown,
  after: T,
  { variantChanged = false } = {},
): T {
  if (!hasOwn(after, "tags")) return after;
  if (!variantChanged && onlySafeEdits(before, after, SAFE_EDITS)) return after;

  const updated = { ...after };
  Reflect.deleteProperty(updated, "tags");
  return updated;
}
