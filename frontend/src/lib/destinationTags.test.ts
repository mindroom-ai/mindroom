import { describe, expect, it } from "vitest";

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

  it("preserves tags on unrelated edits", () => {
    const before = {
      provider: "cohere",
      model: "old",
      extra_kwargs: { url: "https://same.example", timeout: 3 },
      tags,
    };
    const after = {
      ...before,
      model: "new",
      extra_kwargs: { ...before.extra_kwargs, timeout: 9 },
    };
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
