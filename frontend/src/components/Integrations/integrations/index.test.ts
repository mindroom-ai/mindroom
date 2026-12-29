import { createElement } from "react";
import {
  SiGmail,
  SiGooglecalendar,
  SiGooglecloud,
  SiGoogledocs,
  SiGoogledrive,
  SiGooglesheets,
  SiGoogletasks,
  SiHomeassistant,
} from "react-icons/si";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { OAUTH_FLOW_TIMEOUT_MS } from "@/lib/oauthCompletion";
import { mockOAuthBroadcast } from "@/test/oauthBroadcast";
import { builtInProviderCards, oauthIntegrationProvider } from "./index";

const fetchMock = vi.fn();
global.fetch = fetchMock as typeof fetch;
const openMock = vi.fn();
window.open = openMock as typeof window.open;

const drive = oauthIntegrationProvider("google_drive", "Google Drive");
const authorizationUrl = "https://accounts.example.test/auth";

function mockPopup() {
  const popup = {
    closed: false,
    location: { href: "about:blank" },
    close: vi.fn(() => {
      popup.closed = true;
    }),
  };
  openMock.mockReturnValue(popup);
  return popup;
}

function openPopup(
  connectBody: Record<string, unknown> = {
    auth_url: authorizationUrl,
  },
) {
  fetchMock.mockResolvedValueOnce({ ok: true, json: async () => connectBody });
  return mockPopup();
}

const waitForNavigation = (popup: ReturnType<typeof mockPopup>) =>
  vi.waitFor(() => expect(popup.location.href).toBe(authorizationUrl));

function postOutcome(
  popup: object,
  status: string,
  origin = window.location.origin,
) {
  window.dispatchEvent(
    new MessageEvent("message", {
      data: { type: "mindroom-oauth", provider: "google_drive", status },
      source: popup as Window,
      origin,
    }),
  );
}

describe("Generic OAuth integration provider", () => {
  beforeEach(() => {
    vi.useRealTimers();
    vi.clearAllMocks();
    fetchMock.mockReset();
    mockPopup();
  });
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("lists the built-in provider cards in display order", () => {
    expect(builtInProviderCards).toEqual([
      {
        id: "google_calendar",
        name: "Google Calendar",
        description:
          "View and schedule meetings with your connected Google Calendar",
        category: "productivity",
        setup_type: "oauth",
        icon: createElement(SiGooglecalendar, {
          className: "h-5 w-5 text-blue-600",
        }),
        oauth_provider_id: "google_calendar",
      },
      {
        id: "google_cloud",
        name: "Google Cloud",
        description:
          "Connect Google Cloud with read-only access for Google Cloud tools",
        category: "development",
        setup_type: "oauth",
        icon: createElement(SiGooglecloud, {
          className: "h-5 w-5 text-blue-600",
        }),
        oauth_provider_id: "google_cloud",
      },
      {
        id: "google_docs",
        name: "Google Docs",
        description: "Create, read, and edit documents with Google Docs",
        category: "productivity",
        setup_type: "oauth",
        icon: createElement(SiGoogledocs, {
          className: "h-5 w-5 text-blue-600",
        }),
        oauth_provider_id: "google_docs",
      },
      {
        id: "google_drive",
        name: "Google Drive",
        description:
          "Search, read, upload, and organize files in your connected Google Drive",
        category: "productivity",
        setup_type: "oauth",
        icon: createElement(SiGoogledrive, {
          className: "h-5 w-5 text-green-600",
        }),
        oauth_provider_id: "google_drive",
      },
      {
        id: "google_gmail",
        name: "Gmail",
        description: "Read, search, and manage Gmail emails",
        category: "email",
        setup_type: "oauth",
        icon: createElement(SiGmail, { className: "h-5 w-5 text-red-500" }),
        oauth_provider_id: "google_gmail",
      },
      {
        id: "google_sheets",
        name: "Google Sheets",
        description: "Read, create, and update Google Sheets spreadsheets",
        category: "development",
        setup_type: "oauth",
        icon: createElement(SiGooglesheets, {
          className: "h-5 w-5 text-green-600",
        }),
        oauth_provider_id: "google_sheets",
      },
      {
        id: "google_tasks",
        name: "Google Tasks",
        description:
          "List, create, update, complete, and delete tasks with Google Tasks",
        category: "productivity",
        setup_type: "oauth",
        icon: createElement(SiGoogletasks, {
          className: "h-5 w-5 text-blue-600",
        }),
        oauth_provider_id: "google_tasks",
      },
      {
        id: "homeassistant",
        name: "Home Assistant",
        description: "Control and monitor your smart home devices",
        category: "smart_home",
        setup_type: "special",
        icon: createElement(SiHomeassistant, { className: "h-5 w-5" }),
      },
    ]);
  });

  it("resolves connect once and releases observers after popup completion", async () => {
    vi.useFakeTimers();
    const removeListener = vi.spyOn(window, "removeEventListener");
    const popup = openPopup();

    const connectPromise = drive.connect();

    await waitForNavigation(popup);
    postOutcome(popup, "connected");

    await connectPromise;
    postOutcome(popup, "connected");

    expect(popup.close).not.toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0);
    expect(removeListener).toHaveBeenCalledWith(
      "message",
      expect.any(Function),
    );
    removeListener.mockRestore();
  });

  it("rejects a cancelled popup and leaves it to close itself", async () => {
    const cancelled = openPopup();
    const cancel = drive.connect();
    const rejection = expect(cancel).rejects.toThrow(
      "Google Drive authorization was cancelled",
    );
    await waitForNavigation(cancelled);
    postOutcome(cancelled, "cancelled");
    await rejection;
    // The popup's page closes itself, so it is left alone.
    expect(cancelled.close).not.toHaveBeenCalled();
  });

  it("does not start an already-aborted authorization", async () => {
    await expect(drive.connect(undefined, AbortSignal.abort())).rejects.toThrow(
      "Google Drive authorization was cancelled",
    );
    expect(fetchMock).not.toHaveBeenCalled();
    expect(openMock).not.toHaveBeenCalled();
  });

  it("closes the blank popup if aborted before the connect response", async () => {
    const controller = new AbortController();
    const popup = openPopup();
    const connecting = drive.connect(undefined, controller.signal);
    controller.abort();

    expect(popup.close).toHaveBeenCalledOnce();
    await expect(connecting).rejects.toThrow(
      "Google Drive authorization was cancelled",
    );
    expect(popup.location.href).toBe("about:blank");
  });

  it("aborts a pending connect and cleans up its popup, observers, and deadline", async () => {
    vi.useFakeTimers();
    const controller = new AbortController();
    const { signal } = controller;
    const abortListener = vi.spyOn(signal, "removeEventListener");
    const windowListeners = vi.spyOn(window, "removeEventListener");
    const documentListeners = vi.spyOn(document, "removeEventListener");
    const broadcast = mockOAuthBroadcast();
    const popup = openPopup();
    const scope = { agentName: "mind", executionScope: "user" as const };
    const cancelled = expect(drive.connect(scope, signal)).rejects.toThrow(
      "Google Drive authorization was cancelled",
    );
    await waitForNavigation(popup);

    controller.abort();

    expect(popup.close).toHaveBeenCalledOnce();
    await cancelled;
    expect(fetchMock).toHaveBeenCalledExactlyOnceWith(
      "/api/oauth/google_drive/connect?agent_name=mind&execution_scope=user",
      { method: "POST", signal },
    );
    expect(abortListener).toHaveBeenCalledWith("abort", expect.any(Function));
    expect(broadcast.close).toHaveBeenCalledOnce();
    for (const type of ["message", "focus"])
      expect(windowListeners).toHaveBeenCalledWith(type, expect.any(Function));
    expect(documentListeners).toHaveBeenCalledWith(
      "visibilitychange",
      expect.any(Function),
    );
    expect(vi.getTimerCount()).toBe(0);
  });

  it("accepts OAuth completion from the backend origin returned by connect", async () => {
    const popup = openPopup({
      auth_url: "https://accounts.example.test/auth",
      completion_origin: "https://backend.example.test",
    });

    const connectPromise = drive.connect();

    await waitForNavigation(popup);
    postOutcome(popup, "connected", "https://backend.example.test");

    await connectPromise;

    expect(popup.close).not.toHaveBeenCalled();
  });

  it("confirms a COOP-severed split-origin popup in its agent scope on focus return", async () => {
    vi.useFakeTimers();
    vi.spyOn(document, "hasFocus").mockReturnValue(false);
    const popup = openPopup({
      auth_url: "https://accounts.example.test/auth",
      completion_origin: "https://backend.example.test",
    });
    fetchMock.mockResolvedValueOnce({
      ok: true,
      json: async () => ({ connected: true }),
    });
    const connected = drive.connect({
      agentName: "mind",
      executionScope: "user",
    });
    await waitForNavigation(popup);

    popup.closed = true;
    await vi.advanceTimersByTimeAsync(1000);
    expect(fetchMock).toHaveBeenCalledOnce();
    window.dispatchEvent(new Event("focus"));

    await expect(connected).resolves.toBeUndefined();
    expect(fetchMock).toHaveBeenLastCalledWith(
      "/api/oauth/google_drive/status?agent_name=mind&execution_scope=user",
    );
    expect(popup.close).not.toHaveBeenCalled();
  });

  it("accepts a same-origin broadcast only for this authorization's flow ID", async () => {
    const broadcast = mockOAuthBroadcast();
    const popup = openPopup({
      auth_url: "https://accounts.example.test/auth",
      flow_id: "drive-flow",
    });
    const connected = drive.connect();
    const settled = vi.fn();
    void connected.then(settled, settled);
    await waitForNavigation(popup);

    broadcast.send("google_drive", "cancelled", "other-flow");
    await Promise.resolve();
    expect(settled).not.toHaveBeenCalled();
    broadcast.send("google_drive", "connected", "drive-flow");
    await expect(connected).resolves.toBeUndefined();
    expect(fetchMock).toHaveBeenCalledOnce();
    expect(popup.close).not.toHaveBeenCalled();
    expect(broadcast.close).toHaveBeenCalledOnce();
  });

  it("times out an abandoned COOP-severed popup and releases its observers", async () => {
    vi.useFakeTimers();
    vi.spyOn(document, "hasFocus").mockReturnValue(false);
    const windowListeners = vi.spyOn(window, "removeEventListener");
    const documentListeners = vi.spyOn(document, "removeEventListener");
    const broadcast = mockOAuthBroadcast();
    const popup = openPopup();
    const timedOut = expect(drive.connect()).rejects.toThrow(
      /authorization timed out/i,
    );
    await waitForNavigation(popup);
    popup.closed = true;

    await vi.advanceTimersByTimeAsync(OAUTH_FLOW_TIMEOUT_MS);
    await timedOut;
    expect(fetchMock).toHaveBeenCalledOnce();
    expect(broadcast.close).toHaveBeenCalledOnce();
    for (const type of ["message", "focus"])
      expect(windowListeners).toHaveBeenCalledWith(type, expect.any(Function));
    expect(documentListeners).toHaveBeenCalledWith(
      "visibilitychange",
      expect.any(Function),
    );
    expect(vi.getTimerCount()).toBe(0);
  });

  it("ignores OAuth completion messages from other origins", async () => {
    vi.useFakeTimers();
    vi.spyOn(document, "hasFocus").mockReturnValue(true);
    const popup = openPopup();
    fetchMock.mockResolvedValueOnce({
      ok: true,
      json: async () => ({ connected: false }),
    });

    const connectPromise = drive.connect();

    await waitForNavigation(popup);
    postOutcome(popup, "connected", "https://evil.example.test");

    const rejection = expect(connectPromise).rejects.toThrow(
      "Google Drive authorization was cancelled",
    );
    popup.closed = true;
    await vi.advanceTimersByTimeAsync(1000);

    await rejection;
    expect(popup.close).not.toHaveBeenCalled();
  });

  it.each([
    { body: { detail: "server error" }, error: "server error" },
    { body: {}, error: "Failed to load Google Drive OAuth status." },
  ])(
    "fails closed when OAuth status fails with $body",
    async ({ body, error }) => {
      fetchMock.mockResolvedValueOnce({
        ok: false,
        status: 500,
        json: async () => body,
      });

      const status = await drive.loadStatus();

      expect(status).toMatchObject({
        status: "not_connected",
        status_error: error,
        oauth_client_configured: false,
        oauth_custom_client_configured: false,
      });
    },
  );

  it("fails closed when OAuth status cannot be loaded", async () => {
    fetchMock.mockRejectedValueOnce(new Error("network error"));

    const status = await drive.loadStatus();

    expect(status).toMatchObject({
      status: "not_connected",
      status_error: "Failed to load Google Drive OAuth status.",
      oauth_client_configured: false,
      oauth_custom_client_configured: false,
    });
  });

  it("maps OAuth client config service from provider status", async () => {
    fetchMock.mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        connected: false,
        has_client_config: true,
        has_custom_client_config: true,
        has_service_account_config: false,
        client_config_service: "google_oauth_client",
        client_config_redirect_uri_supported: true,
        default_redirect_uri:
          "https://mindroom.example.org/api/oauth/google_drive/callback",
      }),
    });

    const status = await drive.loadStatus();

    expect(fetchMock).toHaveBeenCalledWith("/api/oauth/google_drive/status");
    expect(status).toMatchObject({
      status: "available",
      oauth_client_configured: true,
      oauth_custom_client_configured: true,
      oauth_client_config_service: "google_oauth_client",
      oauth_client_redirect_uri_supported: true,
      oauth_default_redirect_uri:
        "https://mindroom.example.org/api/oauth/google_drive/callback",
    });
  });

  it.each([
    ["temporarily_unavailable", "not_connected", true],
    ["reauth_required", "available", false],
    ["destination_mismatch", "available", false],
  ])(
    "maps %s to the right integration action and helper copy",
    async (issue, expected, retry) => {
      const detail = "MindRoom could not verify this connection.";
      fetchMock.mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          connected: false,
          has_client_config: true,
          issue,
          issue_detail: detail,
        }),
      });

      const status = await drive.loadStatus();

      expect(status).toMatchObject({
        status: expected,
        helper_text: detail,
        oauth_reset_required: false,
        oauth_client_configured: true,
      });
      expect(status.status_error).toBe(retry ? detail : undefined);
    },
  );

  it.each(["", "  \t"])(
    "uses the fallback for a blank temporary issue detail %j",
    async (detail) => {
      fetchMock.mockResolvedValueOnce(
        Response.json({
          connected: false,
          issue: "temporarily_unavailable",
          issue_detail: detail,
        }),
      );

      const fallback = "Failed to load Google Drive OAuth status.";
      expect(await drive.loadStatus()).toMatchObject({
        status: "not_connected",
        oauth_issue: "temporarily_unavailable",
        status_error: fallback,
        helper_text: fallback,
      });
    },
  );

  it("maps an unreadable OAuth status to a reset-required integration", async () => {
    fetchMock.mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        connected: false,
        has_client_config: true,
        has_custom_client_config: false,
        has_service_account_config: false,
        client_config_service: "google_oauth_client",
        reset_required: true,
      }),
    });

    const status = await drive.loadStatus();

    expect(status).toMatchObject({
      status: "not_connected",
      oauth_client_configured: true,
      oauth_reset_required: true,
    });
  });

  it("keeps service-account auth connected while offering unreadable OAuth reset", async () => {
    fetchMock.mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        connected: true,
        has_client_config: false,
        has_custom_client_config: false,
        has_service_account_config: true,
        client_config_service: "google_oauth_client",
        reset_required: true,
      }),
    });

    const status = await drive.loadStatus();

    expect(status).toMatchObject({
      status: "connected",
      oauth_service_account_configured: true,
      oauth_reset_required: true,
      helper_text:
        "Stored OAuth credentials cannot be read. Reset the OAuth connection to remove them.",
    });
  });

  it("reports why connect or disconnect failed", async () => {
    fetchMock
      .mockResolvedValueOnce({
        ok: false,
        json: async () => ({ detail: "Client is not allowed" }),
      })
      .mockResolvedValueOnce({ ok: false, json: async () => ({}) });

    await expect(drive.connect()).rejects.toThrow("Client is not allowed");
    await expect(drive.disconnect()).rejects.toThrow(
      "Failed to disconnect Google Drive",
    );
  });

  it("opens the popup before Connect resolves and closes it if the request fails", async () => {
    const popup = mockPopup();
    let finishRequest!: (response: Response) => void;
    fetchMock.mockReturnValueOnce(
      new Promise<Response>((resolve) => {
        finishRequest = resolve;
      }),
    );

    const connecting = drive.connect();

    expect(openMock).toHaveBeenCalledExactlyOnceWith(
      "about:blank",
      "_blank",
      "width=500,height=700",
    );
    expect(openMock).toHaveBeenCalledBefore(fetchMock);
    expect(popup.close).not.toHaveBeenCalled();
    finishRequest(
      Response.json({ detail: "Client setup required" }, { status: 503 }),
    );

    await expect(connecting).rejects.toThrow("Client setup required");
    expect(popup.close).toHaveBeenCalledOnce();
    expect(popup.location.href).toBe("about:blank");
  });

  it("falls back to a generic connect error for a non-JSON error body", async () => {
    fetchMock.mockResolvedValueOnce({
      ok: false,
      json: async () => {
        throw new SyntaxError("Unexpected token <");
      },
    });

    await expect(drive.connect()).rejects.toThrow(
      "Failed to connect Google Drive",
    );
  });

  it("fails connect when the backend returns no authorization URL", async () => {
    const popup = mockPopup();
    fetchMock.mockResolvedValueOnce({
      ok: true,
      json: async () => ({ auth_url: "" }),
    });

    await expect(drive.connect()).rejects.toThrow(
      "Failed to connect Google Drive",
    );
    expect(popup.close).toHaveBeenCalledOnce();
  });

  it("sends the selected agent scope with status, connect, and disconnect", async () => {
    const scope = { agentName: "mind", executionScope: "user" as const };
    const popup = mockPopup();
    fetchMock
      .mockResolvedValueOnce({ ok: true, json: async () => ({}) })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ auth_url: authorizationUrl }),
      })
      .mockResolvedValueOnce({ ok: true });

    await drive.loadStatus(scope);
    const connecting = drive.connect(scope);
    await waitForNavigation(popup);
    postOutcome(popup, "connected");
    await connecting;
    await drive.disconnect(scope);

    expect(fetchMock.mock.calls).toEqual([
      ["/api/oauth/google_drive/status?agent_name=mind&execution_scope=user"],
      [
        "/api/oauth/google_drive/connect?agent_name=mind&execution_scope=user",
        { method: "POST" },
      ],
      [
        "/api/oauth/google_drive/disconnect?agent_name=mind&execution_scope=user",
        { method: "POST" },
      ],
    ]);
  });

  it("does not provision a client when the OAuth popup is blocked", async () => {
    openMock.mockReturnValue(null);
    await expect(drive.connect()).rejects.toThrow("OAuth popup was blocked");
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
