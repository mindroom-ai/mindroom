/** Links are never reused as API endpoints. Insecure URLs are only for loopback development. */
export function safeExternalLink(value: unknown): string | null {
  if (typeof value !== "string") return null;
  try {
    const url = new URL(value);
    if (url.username || url.password) return null;
    if (url.protocol === "https:") return url.href;
    const host = url.hostname.replace(/\.$/, "");
    return url.protocol === "http:" &&
      (host === "localhost" ||
        host === "[::1]" ||
        /^\[::ffff:7f[0-9a-f]{2}:[0-9a-f]{1,4}\]$/.test(host) ||
        /^127(?:\.\d+){3}$/.test(host))
      ? url.href
      : null;
  } catch {
    return null;
  }
}
