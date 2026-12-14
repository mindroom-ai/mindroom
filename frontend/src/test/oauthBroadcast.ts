import { vi } from "vitest";

/** Deliver messages from a separate tab or an OAuth callback with no opener. */
export function mockOAuthBroadcast() {
  const channel = {
    onmessage: null as ((event: MessageEvent) => void) | null,
    close: vi.fn(() => {
      channel.onmessage = null;
    }),
  };
  const open = vi.fn(function () {
    return channel;
  });
  vi.stubGlobal("BroadcastChannel", open);
  return {
    open,
    close: channel.close,
    send: (provider: string, status = "connected", flowId?: string) =>
      channel.onmessage?.(
        new MessageEvent("message", {
          data: { type: "mindroom-oauth", provider, status, flow_id: flowId },
        }),
      ),
  };
}
