import { describe, expect, it } from "vitest";

import { setPathValue } from "./configSchema";
import { withoutStaleDestinationTags } from "./destinationTags";

const tags = ["trusted"];

describe("withoutStaleDestinationTags", () => {
  it.each([
    "provider",
    "host",
    "base_url",
    "url",
    "endpoint",
    "azure_endpoint",
    "project",
    "location",
    "vertexai",
    "api_base",
    "anthropic_base_url",
  ])("drops tags when %s changes", (key) => {
    const before = { [key]: "old", tags };
    const after = { [key]: "new", tags };
    expect(withoutStaleDestinationTags(before, after)).toEqual({
      [key]: "new",
    });
    expect(after.tags).toEqual(tags);
  });

  it.each([
    [
      { extra_kwargs: { azure_endpoint: "https://old.example" } },
      { extra_kwargs: { azure_endpoint: "https://new.example" } },
    ],
    [
      { extra_kwargs: { client_params: { vertexai: true } } },
      { extra_kwargs: { client_params: { vertexai: false } } },
    ],
    [{ config: { project: "trusted-project" } }, { config: {} }],
    [
      { extra_kwargs: { client_params: { host: "https://old.example" } } },
      { extra_kwargs: { client_params: { host: null } } },
    ],
  ])("compares nested identity from %j to %j", (before, after) => {
    expect(
      withoutStaleDestinationTags({ ...before, tags }, { ...after, tags }),
    ).toEqual(after);
  });

  it.each([
    [
      "Gemini HTTP base_url",
      ["extra_kwargs", "client_params", "http_options", "base_url"],
      "https://a.example",
      "https://b.example",
    ],
    [
      "Gemini HTTP baseUrl",
      ["extra_kwargs", "client_params", "http_options", "baseUrl"],
      "https://a.example",
      "https://b.example",
    ],
    [
      "Gemini enterprise mode",
      ["extra_kwargs", "client_params", "enterprise"],
      false,
      true,
    ],
    [
      "Vertex Claude region",
      ["extra_kwargs", "region"],
      "us-east1",
      "us-west1",
    ],
    [
      "Vertex Claude project",
      ["extra_kwargs", "project_id"],
      "project-a",
      "project-b",
    ],
    [
      "Bedrock region",
      ["extra_kwargs", "aws_region"],
      "us-east-1",
      "us-west-2",
    ],
    [
      "Mem0 OpenAI base URL",
      ["config", "openai_base_url"],
      "https://a.example",
      "https://b.example",
    ],
    [
      "Mem0 Ollama base URL",
      ["config", "ollama_base_url"],
      "https://a.example",
      undefined,
    ],
    [
      "Mem0 OpenRouter base URL",
      ["config", "openrouter_base_url"],
      "https://a.example",
      "https://b.example",
    ],
    [
      "OpenRouter provider list",
      ["extra_kwargs", "extra_body", "provider", "only"],
      ["a", "b"],
      ["b", "a"],
    ],
    [
      "Anthropic client profile",
      ["extra_kwargs", "client_params", "profile"],
      "profile-a",
      "profile-b",
    ],
    [
      "Anthropic client config",
      ["extra_kwargs", "client_params", "config"],
      { team: "a" },
      { team: "b" },
    ],
    [
      "Bedrock AWS profile",
      ["extra_kwargs", "aws_profile"],
      "profile-a",
      "profile-b",
    ],
    [
      "OpenRouter preset",
      ["extra_kwargs", "extra_body", "preset"],
      "preset-a",
      "preset-b",
    ],
    [
      "deeply nested mixed-case host",
      ["config", "nested", "defaults", "Proxy_Host"],
      "proxy-a",
      "proxy-b",
    ],
  ] as const)(
    "drops tags for a change to the %s",
    (_name, path, previous, next) => {
      const before = setPathValue({ tags }, path, previous);
      const after = setPathValue(before, path, next);
      expect(withoutStaleDestinationTags(before, after)).not.toHaveProperty(
        "tags",
      );
      expect(after.tags).toEqual(tags);
    },
  );

  it.each([
    [
      "Gemini HTTP timeout",
      ["extra_kwargs", "client_params", "http_options", "timeout"],
      5,
      10,
    ],
    [
      "request metadata region",
      ["extra_kwargs", "metadata", "region"],
      "label-a",
      "label-b",
    ],
    [
      "preset outside extra_body",
      ["extra_kwargs", "preset"],
      "mode-a",
      "mode-b",
    ],
  ] as const)(
    "preserves tags on a change to %s",
    (_name, path, previous, next) => {
      const before = setPathValue({ tags }, path, previous);
      const after = setPathValue(before, path, next);
      expect(withoutStaleDestinationTags(before, after)).toBe(after);
    },
  );

  it("preserves tags on unrelated edits", () => {
    const before = {
      provider: "cohere",
      model: "old",
      id: "old",
      api_key: "old",
      threshold: 0.3,
      extra_kwargs: {
        url: "https://same.example",
        timeout: 3,
        temperature: 0.3,
        max_tokens: 100,
        stop: ["a"],
      },
      tags,
    };
    const after = {
      ...before,
      model: "new",
      id: "new",
      api_key: "new",
      threshold: 0.7,
      extra_kwargs: {
        ...before.extra_kwargs,
        timeout: 9,
        temperature: 0.7,
        max_tokens: 200,
        stop: ["b"],
      },
    };
    expect(withoutStaleDestinationTags(before, after)).toBe(after);
  });

  it("preserves tags when equal routing objects are rebuilt in a different key order", () => {
    const before = {
      extra_kwargs: {
        client_params: {
          http_options: {
            base_url: "https://same.example",
            headers: { "x-example": "test" },
          },
        },
        extra_body: { provider: { only: ["a", "b"], allow_fallbacks: false } },
      },
      tags,
    };
    const after = {
      extra_kwargs: {
        extra_body: { provider: { allow_fallbacks: false, only: ["a", "b"] } },
        client_params: {
          http_options: {
            headers: { "x-example": "test" },
            base_url: "https://same.example",
          },
        },
      },
      tags,
    };
    expect(withoutStaleDestinationTags(before, after)).toBe(after);
  });

  it("does not look for routing keys inside tags", () => {
    const before = { tags: { provider: "old" } };
    const after = { tags: { provider: "new" } };
    expect(withoutStaleDestinationTags(before, after)).toBe(after);
  });

  it("drops tags on a variant switch even when no identity key changes", () => {
    expect(
      withoutStaleDestinationTags(
        { backend: "live", tags },
        { backend: "realtime", tags },
        { variantChanged: true },
      ),
    ).toEqual({ backend: "realtime" });
  });

  it("leaves untagged destinations untouched", () => {
    const after = { host: "https://new.example" };
    expect(
      withoutStaleDestinationTags({ host: "https://old.example" }, after),
    ).toBe(after);
  });
});
