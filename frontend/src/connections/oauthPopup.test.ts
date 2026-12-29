/// <reference types="vitest/jsdom" />
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  OAUTH_FLOW_TIMEOUT_MS,
  subscribeOAuthConnected,
} from "@/lib/oauthCompletion";
import { mockOAuthBroadcast } from "@/test/oauthBroadcast";
import { connectWithPopup } from "./oauthPopup";

const authorization = {
  provider: "mail",
  auth_url: "https://auth.example.com/start",
  completion_origin: "https://portal.example.com",
  flow_id: "mail-flow",
};
const initialPageUrl = window.location.href;

describe("connection popup", () => {
  let popup: {
    closed: boolean;
    close: ReturnType<typeof vi.fn>;
    location: { href: string };
    document: Document;
  };
  let controller: AbortController;
  let broadcast: ReturnType<typeof mockOAuthBroadcast>;
  beforeEach(() => {
    vi.useFakeTimers();
    vi.spyOn(document, "hasFocus").mockReturnValue(true);
    broadcast = mockOAuthBroadcast();
    popup = {
      closed: false,
      close: vi.fn(),
      location: { href: "about:blank" },
      document: document.implementation.createHTMLDocument(),
    };
    controller = new AbortController();
    vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
  });
  afterEach(() => {
    controller.abort();
    jsdom.reconfigure({ url: initialPageUrl });
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  const say = (
    status: unknown,
    overrides: { provider?: unknown; type?: unknown } & MessageEventInit = {},
  ) => {
    const { provider = "mail", type = "mindroom-oauth", ...init } = overrides;
    window.dispatchEvent(
      new MessageEvent("message", {
        origin: authorization.completion_origin,
        source: popup as unknown as Window,
        data: { type, provider, status },
        ...init,
      }),
    );
  };
  const open = async (
    confirmConnected?: () => Promise<boolean>,
    data = authorization,
  ) => {
    const operation = connectWithPopup(
      "mail",
      async () => data,
      controller.signal,
      confirmConnected,
    );
    await Promise.resolve();
    return { operation };
  };

  it("ignores wrong origin, source, and provider before accepting completion", async () => {
    const { operation } = await open();
    say("connected", { origin: "https://untrusted.example.com" });
    say("connected", { source: window });
    say("connected", { provider: "other" });
    for (const data of [
      null,
      "connected",
      { type: "other", provider: "mail", status: "connected" },
      { type: "mindroom-oauth", provider: "mail", status: "pending" },
      { type: "mindroom-oauth", provider: "mail", status: undefined },
    ]) {
      say("connected", { data });
    }
    expect(popup.close).not.toHaveBeenCalled();
    expect(popup.location.href).toBe(authorization.auth_url);
    say("connected");
    await expect(operation).resolves.toBeUndefined();
    // The page that answered closes itself.
    expect(popup.close).not.toHaveBeenCalled();
    expect(broadcast.close).toHaveBeenCalledOnce();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("refuses an authorization for another provider than the one asked for", async () => {
    const operation = connectWithPopup(
      "mail",
      async () => ({ ...authorization, provider: "calendar" }),
      controller.signal,
    );
    await expect(operation).rejects.toThrow(
      "Could not start the connection. Try again.",
    );
    expect(popup.location.href).toBe("about:blank");
  });

  it("follows the provider the authorization names when none is asked for", async () => {
    const confirmConnected = vi.fn(async () => true);
    const operation = connectWithPopup(
      null,
      async () => ({ ...authorization, provider: "calendar" }),
      controller.signal,
      confirmConnected,
    );
    await Promise.resolve();
    await Promise.resolve();
    expect(popup.location.href).toBe(authorization.auth_url);
    say("connected", { provider: "mail" });
    expect(popup.close).not.toHaveBeenCalled();
    popup.closed = true;
    await vi.advanceTimersByTimeAsync(500);
    await expect(operation).resolves.toBeUndefined();
    expect(confirmConnected).toHaveBeenCalledExactlyOnceWith("calendar");
  });

  it("accepts the named provider's answer when none is asked for", async () => {
    const operation = connectWithPopup(
      null,
      async () => ({ ...authorization, provider: "calendar" }),
      controller.signal,
    );
    await Promise.resolve();
    await Promise.resolve();
    say("connected", { provider: "calendar" });
    await expect(operation).resolves.toBeUndefined();
  });

  it("shows a themed placeholder until the authorization page replaces it", async () => {
    document.documentElement.classList.add("dark");
    const confirm = vi.fn(async () => true);
    let answer!: (value: typeof authorization) => void;
    const operation = connectWithPopup(
      "mail",
      () =>
        new Promise((resolve) => {
          answer = resolve;
        }),
      controller.signal,
      confirm,
    );
    document.documentElement.classList.remove("dark");
    expect(popup.document.body.textContent).toBe("Opening sign-in…");
    expect(popup.document.documentElement.style.colorScheme).toBe("dark");
    expect(popup.location.href).toBe("about:blank");
    window.dispatchEvent(new Event("focus"));
    expect(confirm).not.toHaveBeenCalled();
    answer(authorization);
    await Promise.resolve();
    expect(popup.location.href).toBe(authorization.auth_url);
    say("connected");
    await expect(operation).resolves.toBeUndefined();
  });

  it("rejects blocked popup without starting authorization", async () => {
    vi.mocked(window.open).mockReturnValue(null);
    const authorize = vi.fn(async () => authorization);
    await expect(
      connectWithPopup("mail", authorize, controller.signal),
    ).rejects.toThrow(/popup.*blocked/i);
    expect(authorize).not.toHaveBeenCalled();
  });

  it("closes popup and removes listeners when authorization fails", async () => {
    await expect(
      connectWithPopup(
        "mail",
        async () => {
          throw new Error("Could not start connection.");
        },
        controller.signal,
      ),
    ).rejects.toThrow("Could not start connection.");
    say("connected");
    expect(popup.close).toHaveBeenCalledOnce();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("cancels when popup closes", async () => {
    const operation = connectWithPopup(
      "mail",
      async () => authorization,
      controller.signal,
    );
    const rejection = expect(operation).rejects.toThrow(/cancelled/i);
    await Promise.resolve();
    popup.closed = true;
    await vi.advanceTimersByTimeAsync(1000);
    await rejection;
    expect(vi.getTimerCount()).toBe(0);
  });

  it("aborts an outstanding authorization request and ignores its late response", async () => {
    let finish!: (value: typeof authorization) => void;
    const operation = connectWithPopup(
      "mail",
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
      controller.signal,
    );
    const rejection = expect(operation).rejects.toThrow(/cancelled/i);
    controller.abort();
    await rejection;
    finish(authorization);
    await Promise.resolve();
    expect(popup.location.href).toBe("about:blank");
    expect(popup.close).toHaveBeenCalledOnce();
    expect(broadcast.close).toHaveBeenCalledOnce();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("times out an open popup and releases every flow resource", async () => {
    const removeWindowListener = vi.spyOn(window, "removeEventListener");
    const removeDocumentListener = vi.spyOn(document, "removeEventListener");
    const removeAbortListener = vi.spyOn(
      controller.signal,
      "removeEventListener",
    );
    const settled = vi.fn();
    const operation = connectWithPopup(
      "mail",
      async () => authorization,
      controller.signal,
    ).then(() => settled("connected"), settled);
    try {
      await vi.advanceTimersByTimeAsync(599_999);
      expect(settled).not.toHaveBeenCalled();
      expect(popup.location.href).toBe(authorization.auth_url);
      await vi.advanceTimersByTimeAsync(1);
      expect(settled).toHaveBeenCalledWith(
        expect.objectContaining({
          message: expect.stringMatching(/timed out/i),
        }),
      );
      expect(popup.close).toHaveBeenCalledOnce();
      expect(vi.getTimerCount()).toBe(0);
      expect(broadcast.close).toHaveBeenCalledOnce();
      for (const type of ["message", "focus", "pageshow"])
        expect(removeWindowListener).toHaveBeenCalledWith(
          type,
          expect.any(Function),
        );
      expect(removeDocumentListener).toHaveBeenCalledWith(
        "visibilitychange",
        expect.any(Function),
      );
      expect(removeAbortListener).toHaveBeenCalledWith(
        "abort",
        expect.any(Function),
      );
      say("connected");
      controller.abort();
      expect(popup.close).toHaveBeenCalledOnce();
      expect(settled).toHaveBeenCalledOnce();
    } finally {
      controller.abort();
      await operation;
    }
  });

  it("ignores an authorization response arriving after the flow deadline", async () => {
    let authorize!: (value: typeof authorization) => void;
    const settled = vi.fn();
    const operation = connectWithPopup(
      "mail",
      () =>
        new Promise((resolve) => {
          authorize = resolve;
        }),
      controller.signal,
    ).then(() => settled("connected"), settled);
    try {
      await vi.advanceTimersByTimeAsync(OAUTH_FLOW_TIMEOUT_MS);
      expect(settled).toHaveBeenCalledWith(
        expect.objectContaining({
          message: expect.stringMatching(/timed out/i),
        }),
      );
      authorize(authorization);
      await Promise.resolve();
      expect(popup.location.href).toBe("about:blank");
      expect(popup.close).toHaveBeenCalledOnce();
      expect(vi.getTimerCount()).toBe(0);
    } finally {
      controller.abort();
      await operation;
    }
  });

  it.each([
    ["http://localhost:3000", "auth_url", "http://auth.example.com/start"],
    ["http://localhost:3000", "completion_origin", "http://portal.example.com"],
    ["https://portal.example.com", "auth_url", "http://localhost/start"],
    ["https://portal.example.com", "completion_origin", "http://localhost"],
    ["https://localhost", "auth_url", "http://localhost/start"],
    ["http://portal.example.com", "auth_url", "http://localhost/start"],
    ["http://localhost:3000", "auth_url", "http://localhost.example.com/start"],
    ["http://localhost:3000", "auth_url", "http://127.0.0.1.example.com/start"],
    ["http://192.168.1.10:8765", "completion_origin", "http://100.64.0.1:8765"],
    ["http://192.168.1.10:8765", "completion_origin", "http://172.32.0.1:8765"],
    ["https://portal.example.com", "completion_origin", "http://192.168.1.10"],
    ["http://localhost:3000", "auth_url", "javascript:alert(1)"],
    ["http://localhost:3000", "completion_origin", "data:text/html,hello"],
  ])(
    "rejects %s portal's unsafe %s %s before navigating",
    async (pageUrl, field, targetUrl) => {
      jsdom.reconfigure({ url: pageUrl });
      const settled = vi.fn();
      const operation = connectWithPopup(
        "mail",
        async () => ({ ...authorization, [field]: targetUrl }),
        controller.signal,
      ).then(() => settled("connected"), settled);
      try {
        await vi.advanceTimersByTimeAsync(0);
        expect(settled).toHaveBeenCalledWith(
          expect.objectContaining({
            message: expect.stringMatching(/could not start/i),
          }),
        );
        expect(popup.location.href).toBe("about:blank");
        expect(popup.close).toHaveBeenCalledOnce();
        expect(vi.getTimerCount()).toBe(0);
      } finally {
        controller.abort();
        await operation;
      }
    },
  );

  it.each([
    "localhost",
    "127.8.2.1",
    "[::1]",
    "app.localhost",
    "192.168.1.10",
    "10.0.0.2",
    "172.16.5.4",
    "[fd00::1]",
  ])(
    "allows HTTP local targets when the portal runs on HTTP %s",
    async (hostname) => {
      jsdom.reconfigure({ url: `http://${hostname}:3000/connections/` });
      const authUrl = `http://${hostname}:8765/start`;
      const completionOrigin = `http://${hostname}:8765`;
      const operation = connectWithPopup(
        "mail",
        async () => ({
          provider: "mail",
          auth_url: authUrl,
          completion_origin: completionOrigin,
        }),
        controller.signal,
      );
      await Promise.resolve();
      expect(popup.location.href).toBe(authUrl);
      say("connected", { origin: completionOrigin });
      await expect(operation).resolves.toBeUndefined();
      expect(popup.close).not.toHaveBeenCalled();
      expect(vi.getTimerCount()).toBe(0);
    },
  );

  describe("what the popup's own page says", () => {
    it.each([
      [
        "stops Connecting as soon as it says cancelled, and the popup shows its words until it closes",
        "cancelled",
        "Authorization was cancelled.",
      ],
      [
        "stops Connecting on error with a message of its own",
        "error",
        "Could not connect. Try again.",
      ],
    ])("%s", async (_title, status, message) => {
      const { operation } = await open();
      const rejection = expect(operation).rejects.toThrow(message);
      say(status);
      await rejection;
      expect(popup.close).not.toHaveBeenCalled();
      expect(vi.getTimerCount()).toBe(0);
    });

    it("does not mistake the popup closing itself for a second answer", async () => {
      const { operation } = await open();
      say("cancelled");
      await expect(operation).rejects.toThrow(/cancelled/i);
      popup.closed = true;
      await vi.advanceTimersByTimeAsync(2000);
      expect(vi.getTimerCount()).toBe(0);
    });
  });

  describe("a popup that closes without answering", () => {
    it.each(["focus", "visibilitychange"])(
      "waits for %s before cancelling an unfocused popup",
      async (event) => {
        vi.mocked(document.hasFocus).mockReturnValue(false);
        const { operation } = await open();
        const settled = vi.fn();
        void operation.then(settled, settled);
        popup.closed = true;
        await vi.advanceTimersByTimeAsync(500);
        expect(settled).not.toHaveBeenCalled();

        (event === "focus" ? window : document).dispatchEvent(new Event(event));
        await expect(operation).rejects.toThrow(/cancelled/i);
      },
    );

    it("checks status once when visibility then focus return before the first poll", async () => {
      vi.mocked(document.hasFocus).mockReturnValue(false);
      const confirm = vi.fn(async () => true);
      const { operation } = await open(confirm);
      popup.closed = true;
      await vi.advanceTimersByTimeAsync(499);
      expect(confirm).not.toHaveBeenCalled();

      document.dispatchEvent(new Event("visibilitychange"));
      window.dispatchEvent(new Event("focus"));
      await expect(operation).resolves.toBeUndefined();
      expect(confirm).toHaveBeenCalledOnce();
    });

    it("counts it as connected when the status says so, asking once", async () => {
      const confirm = vi.fn(async () => true);
      const { operation } = await open(confirm);
      popup.closed = true;
      await vi.advanceTimersByTimeAsync(3000);
      await expect(operation).resolves.toBeUndefined();
      expect(confirm).toHaveBeenCalledTimes(1);
      expect(vi.getTimerCount()).toBe(0);
    });

    it("says cancelled when the status says nothing was connected", async () => {
      const confirm = vi.fn(async () => false);
      const { operation } = await open(confirm);
      const rejection = expect(operation).rejects.toThrow(
        "Authorization was cancelled.",
      );
      popup.closed = true;
      await vi.advanceTimersByTimeAsync(3000);
      await rejection;
      expect(confirm).toHaveBeenCalledTimes(1);
    });

    it("reports a late split-origin connection on return without overlapping status checks", async () => {
      let answer!: (connected: boolean) => void;
      const confirm = vi
        .fn<() => Promise<boolean>>()
        .mockResolvedValueOnce(false)
        .mockImplementationOnce(
          () =>
            new Promise((resolve) => {
              answer = resolve;
            }),
        );
      const onConnected = vi.fn();
      const unsubscribe = subscribeOAuthConnected(onConnected);
      try {
        const { operation } = await open(confirm);
        const rejection = expect(operation).rejects.toThrow(/cancelled/i);
        popup.closed = true;
        window.dispatchEvent(new Event("focus"));
        await rejection;
        expect(onConnected).not.toHaveBeenCalled();
        expect(vi.getTimerCount()).toBe(1);

        document.dispatchEvent(new Event("visibilitychange"));
        window.dispatchEvent(new Event("focus"));
        expect(confirm).toHaveBeenCalledTimes(2);
        answer(true);
        await Promise.resolve();

        expect(onConnected).toHaveBeenCalledExactlyOnceWith("mail");
        expect(vi.getTimerCount()).toBe(0);
        window.dispatchEvent(new Event("focus"));
        expect(confirm).toHaveBeenCalledTimes(2);
      } finally {
        unsubscribe();
      }
    });

    it.each(["abort", "deadline"])(
      "ignores an in-flight late split-origin check after %s",
      async (ending) => {
        let answer!: (connected: boolean) => void;
        const confirm = vi
          .fn<() => Promise<boolean>>()
          .mockResolvedValueOnce(false)
          .mockImplementationOnce(
            () =>
              new Promise((resolve) => {
                answer = resolve;
              }),
          );
        const onConnected = vi.fn();
        const unsubscribe = subscribeOAuthConnected(onConnected);
        try {
          const { operation } = await open(confirm);
          const rejection = expect(operation).rejects.toThrow(/cancelled/i);
          await vi.advanceTimersByTimeAsync(OAUTH_FLOW_TIMEOUT_MS - 1000);
          popup.closed = true;
          window.dispatchEvent(new Event("focus"));
          await rejection;
          window.dispatchEvent(new Event("focus"));
          expect(confirm).toHaveBeenCalledTimes(2);

          if (ending === "abort") controller.abort();
          else await vi.advanceTimersByTimeAsync(1000);
          answer(true);
          await Promise.resolve();

          expect(onConnected).not.toHaveBeenCalled();
          expect(vi.getTimerCount()).toBe(0);
          window.dispatchEvent(new Event("focus"));
          document.dispatchEvent(new Event("visibilitychange"));
          expect(confirm).toHaveBeenCalledTimes(2);
        } finally {
          unsubscribe();
        }
      },
    );

    it("says cancelled when the status cannot be read", async () => {
      const { operation } = await open(async () => {
        throw new Error("Could not load connection status.");
      });
      const rejection = expect(operation).rejects.toThrow(
        "Authorization was cancelled.",
      );
      popup.closed = true;
      await vi.advanceTimersByTimeAsync(3000);
      await rejection;
    });

    it("does not ask when the popup answered, or when nothing asks for it", async () => {
      const confirm = vi.fn(async () => true);
      const { operation } = await open(confirm);
      say("cancelled");
      await expect(operation).rejects.toThrow(/cancelled/i);
      popup.closed = true;
      await vi.advanceTimersByTimeAsync(3000);
      expect(confirm).not.toHaveBeenCalled();
    });

    it("lets an abort win while the status is still being read", async () => {
      let answer!: (connected: boolean) => void;
      const { operation } = await open(
        () =>
          new Promise<boolean>((resolve) => {
            answer = resolve;
          }),
      );
      const rejection = expect(operation).rejects.toThrow(/cancelled/i);
      popup.closed = true;
      await vi.advanceTimersByTimeAsync(1000);
      controller.abort();
      await rejection;
      answer(true);
      await Promise.resolve();
      expect(vi.getTimerCount()).toBe(0);
    });
  });

  describe("returning while the popup still appears open", () => {
    it.each(["focus", "visibilitychange", "pageshow"])(
      "checks status on %s without cancelling an open popup",
      async (event) => {
        const confirm = vi
          .fn<() => Promise<boolean>>()
          .mockResolvedValueOnce(false)
          .mockRejectedValueOnce(new Error("Could not load connection status."))
          .mockResolvedValueOnce(true);
        const { operation } = await open(confirm);
        const settled = vi.fn();
        void operation.then(settled, settled);
        const returnToPage = () => {
          if (event === "pageshow")
            window.dispatchEvent(
              new PageTransitionEvent(event, { persisted: true }),
            );
          else
            (event === "focus" ? window : document).dispatchEvent(
              new Event(event),
            );
        };
        window.dispatchEvent(new PageTransitionEvent("pageshow"));
        expect(confirm).not.toHaveBeenCalled();

        returnToPage();
        await Promise.resolve();
        expect(confirm).toHaveBeenCalledOnce();
        expect(settled).not.toHaveBeenCalled();
        expect(popup.close).not.toHaveBeenCalled();
        returnToPage();
        await Promise.resolve();
        expect(confirm).toHaveBeenCalledTimes(2);
        expect(settled).not.toHaveBeenCalled();

        returnToPage();
        await expect(operation).resolves.toBeUndefined();
        expect(confirm).toHaveBeenCalledTimes(3);
        expect(popup.close).toHaveBeenCalledOnce();
        expect(vi.getTimerCount()).toBe(0);
      },
    );

    it("settles as cancelled if the popup closes during a negative return probe", async () => {
      let answer!: (connected: boolean) => void;
      const confirm = vi.fn(
        () =>
          new Promise<boolean>((resolve) => {
            answer = resolve;
          }),
      );
      const { operation } = await open(confirm);

      window.dispatchEvent(new Event("focus"));
      expect(confirm).toHaveBeenCalledOnce();
      popup.closed = true;
      answer(false);

      await expect(operation).rejects.toThrow(/cancelled/i);
      expect(vi.getTimerCount()).toBe(1);
    });
  });

  describe("a same-origin callback with no opener", () => {
    beforeEach(() =>
      jsdom.reconfigure({ url: authorization.completion_origin }),
    );

    it.each(["status check", "broadcast"])(
      "refreshes once via late %s after a negative focus check",
      async (completion) => {
        const confirm = vi
          .fn<() => Promise<boolean>>()
          .mockResolvedValueOnce(false)
          .mockResolvedValueOnce(true);
        const onConnected = vi.fn();
        const unsubscribe = subscribeOAuthConnected(onConnected);
        try {
          const { operation } = await open(confirm);
          popup.closed = true;
          window.dispatchEvent(new Event("focus"));
          await expect(operation).rejects.toThrow(/cancelled/i);
          expect(vi.getTimerCount()).toBe(1);
          expect(onConnected).not.toHaveBeenCalled();

          if (completion === "broadcast") {
            broadcast.send("mail", "cancelled", "other-flow");
            expect(vi.getTimerCount()).toBe(1);
            broadcast.send("mail", "connected", authorization.flow_id);
          } else {
            // No broadcast arrived while the mobile tab was suspended.
            document.dispatchEvent(new Event("visibilitychange"));
          }
          await Promise.resolve();
          expect(onConnected).toHaveBeenCalledExactlyOnceWith("mail");
          expect(vi.getTimerCount()).toBe(0);
          window.dispatchEvent(new Event("focus"));
          expect(confirm).toHaveBeenCalledTimes(
            completion === "broadcast" ? 1 : 2,
          );
          expect(onConnected).toHaveBeenCalledOnce();
        } finally {
          unsubscribe();
        }
      },
    );

    it("refreshes for another flow and accepts a correlated partial consent without checking the lead", async () => {
      const onConnected = vi.fn();
      const unsubscribe = subscribeOAuthConnected(onConnected);
      const confirm = vi.fn(async () => false);
      try {
        const { operation } = await open(confirm);
        const settled = vi.fn();
        void operation.then(settled, settled);
        broadcast.send("mail", "connected", "other-flow");
        await Promise.resolve();
        expect(settled).not.toHaveBeenCalled();
        expect(onConnected).toHaveBeenCalledExactlyOnceWith("mail");
        expect(broadcast.open).toHaveBeenCalledExactlyOnceWith(
          "mindroom-oauth",
        );

        broadcast.send("mail", "connected", authorization.flow_id);
        await expect(operation).resolves.toBeUndefined();
        expect(confirm).not.toHaveBeenCalled();
        expect(popup.close).not.toHaveBeenCalled();
        expect(onConnected).toHaveBeenCalledOnce();
        expect(broadcast.close).not.toHaveBeenCalled();
      } finally {
        unsubscribe();
      }
      expect(broadcast.close).toHaveBeenCalledOnce();
    });

    it("cancels only the popup with the matching flow ID for the same provider", async () => {
      const first = await open();
      const secondPopup = {
        ...popup,
        close: vi.fn(),
        location: { href: "about:blank" },
        document: document.implementation.createHTMLDocument(),
      };
      vi.mocked(window.open).mockReturnValueOnce(
        secondPopup as unknown as Window,
      );
      const second = await open(undefined, {
        ...authorization,
        flow_id: "second-flow",
      });
      const cancelled = expect(first.operation).rejects.toThrow(/cancelled/i);
      const settled = vi.fn();
      void second.operation.then(settled, settled);

      broadcast.send("mail", "cancelled", authorization.flow_id);
      await cancelled;
      expect(settled).not.toHaveBeenCalled();
      broadcast.send("mail", "connected", "second-flow");
      await expect(second.operation).resolves.toBeUndefined();
      expect(broadcast.close).toHaveBeenCalledOnce();
    });
  });
});
