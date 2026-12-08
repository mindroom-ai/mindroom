interface OAuthCompletionOptions {
  /** The provider whose answer counts; none counts while it is null. */
  provider: () => string | null;
  expectedOrigin: () => string | null;
  pollIntervalMs: number;
  /** What a popup that was closed or answered `cancelled` reports. */
  cancellationMessage: string;
  /** What a popup that answered `error` reports. */
  errorMessage?: string;
  /**
   * Verify a same-origin broadcast, which may be for another connection, or
   * recover a completion when the popup appears closed without answering.
   */
  confirmConnected?: () => Promise<boolean>;
  /**
   * Called once. `popupClosesItself` is true when the popup's own page
   * answered: it closes itself after a moment so that its text can be read,
   * or stays open for the user to close when it has more to say.
   */
  onSettled: (error?: Error, popupClosesItself?: boolean) => void;
}

type Outcome = "connected" | "cancelled" | "error";
type BroadcastHandler = (
  status: Outcome,
  provider: string,
) => boolean | Promise<boolean>;

// The pages of the OAuth popup answer `connected`, `cancelled`, or `error`.
const OUTCOME_TYPE = "mindroom-oauth";
const OUTCOMES: readonly unknown[] = ["connected", "cancelled", "error"];

function readOutcomeData(
  data: unknown,
): { status: Outcome; provider: string } | null {
  if (data === null || typeof data !== "object") return null;
  const { type, provider, status } = data as Record<string, unknown>;
  if (
    type === OUTCOME_TYPE &&
    typeof provider === "string" &&
    OUTCOMES.includes(status)
  )
    return { status: status as Outcome, provider };
  return null;
}

const watchers = new Set<BroadcastHandler>();
const connectedSubscribers = new Set<(provider: string) => void>();
let channel: BroadcastChannel | null = null;

function openChannel() {
  if (channel || typeof BroadcastChannel !== "function") return;
  try {
    channel = new BroadcastChannel(OUTCOME_TYPE);
  } catch {
    return; // Direct popup messages and close checks still work.
  }
  channel.onmessage = async ({ data }: MessageEvent<unknown>) => {
    const outcome = readOutcomeData(data);
    if (!outcome) return;
    const { status, provider } = outcome;
    const handled = [...watchers].map((watch) => watch(status, provider));
    if (status === "connected" && !(await Promise.all(handled)).some(Boolean)) {
      for (const onConnected of connectedSubscribers) onConnected(provider);
    }
  };
}

function closeChannelIfIdle() {
  if (watchers.size || connectedSubscribers.size) return;
  channel?.close();
  channel = null;
}

export function subscribeOAuthConnected(
  onConnected: (provider: string) => void,
): () => void {
  connectedSubscribers.add(onConnected);
  openChannel();
  return () => {
    connectedSubscribers.delete(onConnected);
    closeChannelIfIdle();
  };
}

const visibleAndFocused = () =>
  document.visibilityState === "visible" &&
  (typeof document.hasFocus !== "function" || document.hasFocus());

/** Own completion filtering, single settlement, and popup-observer cleanup. */
export function watchOAuthCompletion(
  popup: Window,
  options: OAuthCompletionOptions,
) {
  let result: "connected" | "failed" | undefined;
  let popupClosed = false;
  let confirming = false;
  let closedCheckPending = false;
  const finish = (error?: Error, popupClosesItself = false) => {
    if (result) return;
    result = error ? "failed" : "connected";
    window.clearInterval(poll);
    window.removeEventListener("message", onMessage);
    window.removeEventListener("focus", onFocus);
    document.removeEventListener("visibilitychange", onVisibilityChange);
    watchers.delete(onBroadcast);
    closeChannelIfIdle();
    options.onSettled(error, popupClosesItself);
  };
  const settleOutcome = (outcome: Outcome) =>
    finish(
      outcome === "connected"
        ? undefined
        : new Error(
            outcome === "cancelled"
              ? options.cancellationMessage
              : (options.errorMessage ?? "Authorization failed. Try again."),
          ),
      true, // The popup's own page answered, so it closes itself.
    );
  const onMessage = (event: MessageEvent<unknown>) => {
    if (event.origin !== options.expectedOrigin() || event.source !== popup)
      return;
    const outcome = readOutcomeData(event.data);
    if (outcome && outcome.provider === options.provider())
      settleOutcome(outcome.status);
  };
  const runClosedCheck = () => {
    if (result) return;
    if (confirming) {
      // Remember the return even if Safari didn't report focus on visibilitychange.
      closedCheckPending = true;
      return;
    }
    confirming = true;
    const cancelled = new Error(options.cancellationMessage);
    if (!options.confirmConnected) {
      finish(cancelled);
      return;
    }
    return options.confirmConnected().then(
      (connected) => finish(connected ? undefined : cancelled),
      () => finish(cancelled),
    );
  };
  const onBroadcast: BroadcastHandler = (status, provider) => {
    if (
      options.expectedOrigin() !== window.location.origin ||
      provider !== options.provider()
    )
      return false;
    if (status !== "connected" || !options.confirmConnected) {
      settleOutcome(status);
      return true;
    }
    if (confirming) return true;
    confirming = true;
    return options
      .confirmConnected()
      .catch(() => false)
      .then(async (ok) => {
        confirming = false;
        if (ok) settleOutcome(status);
        else if (closedCheckPending || (popupClosed && visibleAndFocused()))
          await runClosedCheck();
        return result === "connected";
      });
  };
  const onFocus = () => {
    if (popupClosed) void runClosedCheck();
  };
  const onVisibilityChange = () => {
    if (popupClosed && document.visibilityState === "visible")
      void runClosedCheck();
  };
  const poll = window.setInterval(() => {
    if (!popup.closed) return;
    // COOP can make the popup look closed while the user is still signing in.
    popupClosed = true;
    window.clearInterval(poll);
    if (visibleAndFocused()) void runClosedCheck();
  }, options.pollIntervalMs);
  window.addEventListener("message", onMessage);
  window.addEventListener("focus", onFocus);
  document.addEventListener("visibilitychange", onVisibilityChange);
  watchers.add(onBroadcast);
  openChannel();
  return {
    finish,
    get finished() {
      return result !== undefined;
    },
  };
}
