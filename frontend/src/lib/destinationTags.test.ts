import { describe, expect, it } from "vitest";

import { setPathValue } from "./configSchema";
import { withoutStaleDestinationTags } from "./destinationTags";

const tags = ["trusted"];

const unsafeEdits = [
  [["provider"], "openai", "openrouter"],
  [["id"], "@preset/private", "@preset/other"],
  [["voice"], "alloy", { id: "voice_a" }],
  [["voice", "id"], "voice_a", "voice_b"],
  [["model"], "local-transcriber", "other-transcriber"],
  [["host"], "http://localhost:1234", undefined],
  [["api"], "responses", "chat_completions"],
  [["api_key"], "old-key", "new-key"],
  [["credentials_service"], "private-account", "other-account"],
  [["fallbacks"], ["local-model"], ["cloud-model"]],
  [["extra_kwargs", "extra_body", "route"], "local", "fallback"],
  [["extra_kwargs", "models"], ["model-a"], ["model-b"]],
  [["extra_kwargs", "request_params", "preset"], "private", "other"],
  [
    ["extra_kwargs", "default_headers", "OpenAI-Project"],
    "project-a",
    "project-b",
  ],
  [["extra_kwargs", "azure_deployment"], "deployment-a", "deployment-b"],
  [["extra_kwargs", "aws_profile"], "profile-a", "profile-b"],
  [["extra_kwargs", "client_params", "enterprise"], false, true],
  [
    ["extra_kwargs", "client_params", "http_options", "base_url"],
    "https://a.example",
    "https://b.example",
  ],
  [["config", "openai_base_url"], "https://a.example", "https://b.example"],
  [["config", "temperature"], 0.1, 0.2],
  [["extra_kwargs", "request_params", "temperature"], 0.1, 0.2],
  [["extra_kwargs", "client_params.timeout"], 5, 10],
  [["extra_kwargs", "temperature"], 0.1, { route: "other" }],
  [["extra_kwargs", "voice", "id"], "voice_a", "voice_b"],
  [["extra_kwargs", "client_params"], { timeout: 5 }, [["host", "other"]]],
  [["future_option"], undefined, {}],
] as const;

const safeEdits = [
  [["display_name"], "Model", "Friendly name"],
  [["context_window"], 16384, 32768],
  [["pricing", "input"], 3, 4],
  [
    ["pricing", "tiers"],
    [],
    [{ above_input_tokens: 100000, input: 10, output: 50 }],
  ],
  [["reasoning", "levels"], ["low"], ["low", "high"]],
  [["threshold"], 0.3, 0.7],
  [["timeout_seconds"], 3, 4],
  [["temperature"], 0.1, 0.2],
  [["voice"], "alloy", "coral"],
  [["extra_kwargs", "temperature"], undefined, 0.2],
  [["extra_kwargs", "timeout"], 5, undefined],
  [["extra_kwargs", "max_tokens"], 100, 200],
  [["extra_kwargs", "stop"], "end", ["end", "stop"]],
  [["extra_kwargs", "speed"], 1, 1.5],
  [["extra_kwargs", "language"], "en", "de"],
  [["extra_kwargs", "prompt"], undefined, "Transcription vocabulary"],
  [["extra_kwargs", "voice"], "alloy", "coral"],
  [["http_options", "timeout"], 5, 10],
  [["extra_kwargs", "client_params", "timeout"], 5, 10],
  [["extra_kwargs", "client_params", "http_options", "timeout"], 5, 10],
  [["extra_kwargs", "metadata", "audit", "region"], "label-a", "label-b"],
] as const;

describe("withoutStaleDestinationTags", () => {
  it.each(unsafeEdits)(
    "clears tags on an unsafe edit at %j",
    (path, previous, next) => {
      const before = setPathValue({ tags }, path, previous);
      const after = setPathValue(before, path, next);
      const { tags: _tags, ...untagged } = after;
      expect(withoutStaleDestinationTags(before, after)).toEqual(untagged);
      expect(before.tags).toBe(tags);
      expect(after.tags).toBe(tags);
    },
  );

  it.each(safeEdits)(
    "preserves tags on a safe edit at %j",
    (path, previous, next) => {
      const before = setPathValue({ tags }, path, previous);
      const after = setPathValue(before, path, next);
      expect(withoutStaleDestinationTags(before, after)).toBe(after);
    },
  );

  it("preserves tags when unchanged identity values are rebuilt in a different key order", () => {
    const before = {
      extra_kwargs: {
        client_params: {
          http_options: { base_url: "https://same.example", timeout: 5 },
        },
        extra_body: { provider: { only: ["a", "b"], allow_fallbacks: false } },
      },
      tags,
    };
    const after = {
      extra_kwargs: {
        extra_body: { provider: { allow_fallbacks: false, only: ["a", "b"] } },
        client_params: {
          http_options: { timeout: 10, base_url: "https://same.example" },
        },
      },
      tags,
    };
    expect(withoutStaleDestinationTags(before, after)).toBe(after);
  });

  it("clears tags when a safe edit also changes an unclassified sibling", () => {
    const before = {
      tags,
      http_options: { timeout: 5, base_url: "https://a.example" },
    };
    const after = {
      tags,
      http_options: { timeout: 10, base_url: "https://b.example" },
    };
    expect(withoutStaleDestinationTags(before, after)).not.toHaveProperty(
      "tags",
    );
  });

  it("allows editing the tags themselves", () => {
    const after = { id: "same", tags: ["edited"] };
    expect(withoutStaleDestinationTags({ id: "same", tags }, after)).toBe(
      after,
    );
  });

  it("clears tags on a variant switch even when no field changes", () => {
    const before = { model: "same", tags };
    expect(
      withoutStaleDestinationTags(before, before, { variantChanged: true }),
    ).toEqual({ model: "same" });
  });

  it("returns destinations without own tags untouched, even on a variant switch", () => {
    const after = Object.setPrototypeOf({ provider: "openrouter" }, { tags });
    expect(
      withoutStaleDestinationTags({ provider: "openai", tags }, after, {
        variantChanged: true,
      }),
    ).toBe(after);
  });
});
