import {
  OAUTH_FLOW_TIMEOUT_MS,
  watchOAuthCompletion,
} from "@/lib/oauthCompletion";

export interface OAuthAuthorization {
  provider: string;
  auth_url: string;
  completion_origin: string;
  flow_id?: string | null;
}

/** Loopback names and addresses, or a literal private address, where MindRoom serves the portal over plain HTTP. */
function isLocalHostname(hostname: string): boolean {
  const normalized = hostname.toLowerCase().replace(/\.$/, "");
  if (
    normalized === "localhost" ||
    normalized.endsWith(".localhost") ||
    normalized === "[::1]" ||
    /^\[f[cd][\da-f]{2}:/.test(normalized)
  )
    return true;
  const octets = normalized.split(".");
  if (
    octets.length !== 4 ||
    !octets.every((octet) => /^\d{1,3}$/.test(octet) && Number(octet) <= 255)
  )
    return false;
  const [first, second] = octets.map(Number);
  return (
    first === 127 ||
    first === 10 ||
    (first === 172 && second >= 16 && second <= 31) ||
    (first === 192 && second === 168)
  );
}

function isAllowedOAuthUrl(url: URL, allowLocalHttp: boolean): boolean {
  return (
    url.protocol === "https:" ||
    (allowLocalHttp &&
      url.protocol === "http:" &&
      isLocalHostname(url.hostname))
  );
}

/**
 * Open the provider's consent page in a popup and settle when it answers.
 * A `provider` of null accepts the provider the authorization names, for a
 * sign-in whose leading provider the server picks.
 * `confirmConnected`, when given, is asked once about that provider if the
 * popup closes without answering, so a connection that completed before the
 * answer was read is not reported as cancelled.
 */
export async function connectWithPopup(
  provider: string | null,
  authorize: () => Promise<OAuthAuthorization>,
  signal: AbortSignal,
  confirmConnected?: (provider: string) => Promise<boolean>,
): Promise<void> {
  if (signal.aborted) throw new Error("Authorization was cancelled.");
  const pageUrl = new URL(window.location.href);
  const allowLocalHttp =
    pageUrl.protocol === "http:" && isLocalHostname(pageUrl.hostname);
  // Keep this before the first await so browsers retain the click's user activation.
  const popup = window.open("about:blank", "_blank", "width=500,height=700");
  if (!popup)
    throw new Error("The popup was blocked. Allow popups and try again.");
  // Say what is coming instead of a blank window; navigating to the authorization page replaces it.
  const placeholder = popup.document;
  placeholder.title = "Opening sign-in…";
  placeholder.documentElement.style.colorScheme =
    document.documentElement.classList.contains("dark") ? "dark" : "light";
  placeholder.body.style.cssText =
    "margin:0;min-height:100vh;display:grid;place-items:center;font:16px system-ui,sans-serif";
  placeholder.body.textContent = "Opening sign-in…";

  return new Promise((resolve, reject) => {
    let expectedOrigin: string | null = null;
    let authorization: OAuthAuthorization | undefined;
    const expectedProvider = () => authorization?.provider ?? provider;
    const completion = watchOAuthCompletion(popup, {
      provider: expectedProvider,
      expectedOrigin: () => expectedOrigin,
      flowId: () => authorization?.flow_id ?? null,
      pollIntervalMs: 500,
      cancellationMessage: "Authorization was cancelled.",
      errorMessage: "Could not connect. Try again.",
      confirmConnected:
        confirmConnected &&
        (() => {
          const provider = expectedProvider();
          return provider === null
            ? Promise.resolve(false)
            : confirmConnected(provider);
        }),
      onSettled: (error, popupClosesItself) => {
        window.clearTimeout(deadline);
        signal.removeEventListener("abort", onAbort);
        // A page that answered closes itself after a moment, or stays open, so its text can be read.
        if (!popup.closed && !popupClosesItself) popup.close();
        if (error) reject(error);
        else resolve();
      },
    });
    const onAbort = () =>
      completion.finish(new Error("Authorization was cancelled."));
    const deadline = window.setTimeout(
      () =>
        completion.finish(
          new Error("Authorization timed out. Try connecting again."),
        ),
      OAUTH_FLOW_TIMEOUT_MS,
    );
    signal.addEventListener("abort", onAbort, { once: true });
    void authorize()
      .then((data) => {
        if (completion.finished) return;
        const authUrl = new URL(data.auth_url);
        const completionUrl = new URL(data.completion_origin);
        if (
          !data.provider ||
          (provider !== null && data.provider !== provider) ||
          !isAllowedOAuthUrl(authUrl, allowLocalHttp) ||
          !isAllowedOAuthUrl(completionUrl, allowLocalHttp)
        )
          throw new Error("Could not start the connection. Try again.");
        expectedOrigin = completionUrl.origin;
        authorization = data;
        popup.location.href = authUrl.href;
      })
      .catch((error) =>
        completion.finish(
          error instanceof Error
            ? error
            : new Error("Could not start the connection. Try again."),
        ),
      );
  });
}
