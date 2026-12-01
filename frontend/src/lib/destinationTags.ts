import { isPlainObject } from "./configSchema";

const ROUTING_KEYS = new Set([
  "provider",
  "host",
  "url",
  "endpoint",
  "apibase",
  "project",
  "projectid",
  "location",
  "region",
  "vertexai",
  "enterprise",
  "awsprofile",
]);
const ROUTING_SUFFIXES = ["baseurl", "endpoint", "url", "host", "region"];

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
        Object.prototype.hasOwnProperty.call(after, key) &&
        equalConfigValue(entry, after[key]),
    )
  );
}

/** Compare whole routing values, walking other maps only to find nested routing keys. */
function routingFieldsChanged(
  before: unknown,
  after: unknown,
  parent = "",
): boolean {
  if (Object.is(before, after)) return false;
  const left = isPlainObject(before) ? before : {};
  const right = isPlainObject(after) ? after : {};
  return Object.keys({ ...left, ...right }).some((key) => {
    const normalized = key.toLowerCase().replace(/_/g, "");
    if (normalized === "tags" || normalized === "metadata") return false;
    const routing =
      ROUTING_KEYS.has(normalized) ||
      ROUTING_SUFFIXES.some((suffix) => normalized.endsWith(suffix)) ||
      (parent === "clientparams" &&
        (normalized === "profile" || normalized === "config")) ||
      (parent === "extrabody" && normalized === "preset");
    return routing
      ? !equalConfigValue(left[key], right[key])
      : routingFieldsChanged(left[key], right[key], normalized);
  });
}

/** Drop trust tags when the configured destination changes, without mutating either object. */
export function withoutStaleDestinationTags<T extends object>(
  before: unknown,
  after: T,
  { variantChanged = false } = {},
): T {
  if (!Object.prototype.hasOwnProperty.call(after, "tags")) return after;
  if (!variantChanged && !routingFieldsChanged(before, after)) return after;

  const updated = { ...after };
  Reflect.deleteProperty(updated, "tags");
  return updated;
}
