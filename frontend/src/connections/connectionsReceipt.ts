/** The callback offers only correlation and a one-use receipt, never a grant. */
export function listenForConnectionsReceipt(
  origin: string,
  flowId: string,
  redeem: (receipt: string) => void,
): (() => void) | undefined {
  if (
    origin !== window.location.origin ||
    !/^[A-Za-z0-9_-]{16,64}$/.test(flowId) ||
    typeof BroadcastChannel !== "function"
  )
    return;

  try {
    const channel = new BroadcastChannel(
      `mindroom-connections-oauth:${flowId}`,
    );
    channel.addEventListener("message", (event: MessageEvent<unknown>) => {
      const { data } = event;
      if (event.origin !== origin || typeof data !== "object" || data === null)
        return;
      const message = data as { flow_id?: unknown; receipt?: unknown };
      if (
        Object.keys(message).length === 2 &&
        message.flow_id === flowId &&
        typeof message.receipt === "string" &&
        /^[A-Za-z0-9_-]{43}$/.test(message.receipt)
      )
        redeem(message.receipt);
    });
    return () => channel.close();
  } catch {
    // Some browser contexts cannot create channels. Manual entry still works.
  }
}
