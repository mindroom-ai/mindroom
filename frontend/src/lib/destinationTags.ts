import { getPathValue, type ConfigPath } from "./configSchema";

const IDENTITY_KEYS = [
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
] as const;

const IDENTITY_LAYERS = [
  [],
  ["extra_kwargs"],
  ["extra_kwargs", "client_params"],
  ["config"],
] as const;

/** Drop trust tags when the configured destination changes, without mutating either object. */
export function withoutStaleDestinationTags<T extends object>(
  before: unknown,
  after: T,
  { variantChanged = false } = {},
): T {
  if (!Object.prototype.hasOwnProperty.call(after, "tags")) return after;

  const identityChanged =
    variantChanged ||
    IDENTITY_LAYERS.some((layer) =>
      IDENTITY_KEYS.some((key) => {
        const path: ConfigPath = [...layer, key];
        return !Object.is(
          getPathValue(before, path),
          getPathValue(after, path),
        );
      }),
    );
  if (!identityChanged) return after;

  const updated = { ...after };
  Reflect.deleteProperty(updated, "tags");
  return updated;
}
