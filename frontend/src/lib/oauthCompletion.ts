interface OAuthCompletionOptions {
  /** The provider whose answer counts; none counts while it is null. */
  provider: () => string | null;
  expectedOrigin: () => string | null;
  flowId?: () => string | null;
  pollIntervalMs: number;
  signal?: AbortSignal;
  timeoutMs?: number;
  timeoutMessage?: string;
  /** What a popup that was closed or answered `cancelled` reports. */
  cancellationMessage: string;
  /** What a popup that answered `error` reports. */
  errorMessage?: string;
  /** Recover a completion when the popup appears closed without answering. */
  confirmConnected?: () => Promise<boolean>;
  onSettled: (error?: Error) => void;
}

type Outcome = "connected" | "cancelled" | "error";
type OAuthOutcome = {
  status: Outcome;
  provider: string;
  flowId: string | null;
};
type BroadcastHandler = (outcome: OAuthOutcome) => boolean;

// Match _PENDING_OAUTH_STATE_TTL_SECONDS in src/mindroom/api/credentials_oauth_flows.py.
export const OAUTH_FLOW_TIMEOUT_MS = 10 * 60 * 1000;

// The pages of the OAuth popup answer `connected`, `cancelled`, or `error`.
const OUTCOME_TYPE = "mindroom-oauth";
const OUTCOMES: readonly unknown[] = ["connected", "cancelled", "error"];

function readOutcomeData(data: unknown): OAuthOutcome | null {
  if (data === null || typeof data !== "object") return null;
  const { type, provider, status, flow_id } = data as Record<string, unknown>;
  if (
    type === OUTCOME_TYPE &&
    typeof provider === "string" &&
    OUTCOMES.includes(status)
  )
    return {
      status: status as Outcome,
      provider,
      flowId: typeof flow_id === "string" ? flow_id : null,
    };
  return null;
}

const watchers = new Set<BroadcastHandler>();
const connectedSubscribers = new Set<(provider: string) => void>();
let channel: BroadcastChannel | null = null;

function notifyConnected(provider: string) {
  for (const onConnected of connectedSubscribers) onConnected(provider);
}

function openChannel() {
  if (channel || typeof BroadcastChannel !== "function") return;
  try {
    channel = new BroadcastChannel(OUTCOME_TYPE);
  } catch {
    return; // Direct popup messages and close checks still work.
  }
  channel.onmessage = ({ data }: MessageEvent<unknown>) => {
    const outcome = readOutcomeData(data);
    if (!outcome) return;
    const handled = [...watchers].some((watch) => watch(outcome));
    if (outcome.status === "connected" && !handled)
      notifyConnected(outcome.provider);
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
  const { signal, confirmConnected } = options;
  const cancelled = () => new Error(options.cancellationMessage);
  let finished = false;
  let stopped = false;
  let popupClosed = false;
  let confirming = false;
  const stopChecking = () => {
    stopped = true;
    window.clearTimeout(deadline);
    signal?.removeEventListener("abort", onAbort);
    window.removeEventListener("focus", onFocus);
    document.removeEventListener("visibilitychange", onVisibilityChange);
  };
  const finish = (
    error?: Error,
    popupClosesItself = false,
    keepChecking = false,
  ) => {
    if (finished) return;
    finished = true;
    window.clearInterval(poll);
    window.removeEventListener("message", onMessage);
    watchers.delete(onBroadcast);
    closeChannelIfIdle();
    if (!keepChecking) stopChecking();
    // A page that answered closes itself or stays open so its text can be read.
    if (!popup.closed && !popupClosesItself) popup.close();
    options.onSettled(error);
  };
  const end = (error: Error) => {
    if (finished) stopChecking();
    else finish(error);
  };
  const onAbort = () => end(cancelled());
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
  const reportClosedStatus = (connected: boolean | null) => {
    confirming = false;
    if (stopped) return;
    if (finished) {
      if (connected) {
        stopChecking();
        const provider = options.provider();
        if (provider !== null) notifyConnected(provider);
      }
      return;
    }
    const origin = options.expectedOrigin();
    // A split-origin callback cannot broadcast here. Settle now but check again on return.
    const keepChecking =
      connected === false &&
      origin !== null &&
      origin !== window.location.origin;
    finish(connected ? undefined : cancelled(), false, keepChecking);
  };
  const runClosedCheck = () => {
    if (stopped || confirming) return;
    if (!confirmConnected) {
      finish(cancelled());
      return;
    }
    confirming = true;
    void confirmConnected().then(reportClosedStatus, () =>
      reportClosedStatus(null),
    );
  };
  const onBroadcast: BroadcastHandler = ({ status, provider, flowId }) => {
    const expectedFlowId = options.flowId?.() ?? null;
    if (
      options.expectedOrigin() !== window.location.origin ||
      provider !== options.provider() ||
      expectedFlowId === null ||
      flowId !== expectedFlowId
    )
      return false;
    settleOutcome(status);
    return true;
  };
  const checkClosedOnReturn = () => {
    if (!popupClosed && !popup.closed) return;
    popupClosed = true;
    window.clearInterval(poll);
    runClosedCheck();
  };
  const onFocus = checkClosedOnReturn;
  const onVisibilityChange = () => {
    if (document.visibilityState === "visible") checkClosedOnReturn();
  };
  const poll = window.setInterval(() => {
    if (!popup.closed) return;
    // COOP can make the popup look closed while the user is still signing in.
    popupClosed = true;
    window.clearInterval(poll);
    if (visibleAndFocused()) runClosedCheck();
  }, options.pollIntervalMs);
  const deadline = window.setTimeout(
    () =>
      end(
        new Error(
          options.timeoutMessage ??
            "Authorization timed out. Try connecting again.",
        ),
      ),
    options.timeoutMs ?? OAUTH_FLOW_TIMEOUT_MS,
  );
  window.addEventListener("message", onMessage);
  window.addEventListener("focus", onFocus);
  document.addEventListener("visibilitychange", onVisibilityChange);
  watchers.add(onBroadcast);
  openChannel();
  if (signal?.aborted) onAbort();
  else signal?.addEventListener("abort", onAbort, { once: true });
  return {
    finish,
    get finished() {
      return finished;
    },
  };
}
