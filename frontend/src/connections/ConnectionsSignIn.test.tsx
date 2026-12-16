import { StrictMode, useState } from "react";
import { act, cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ConnectionsSignIn } from "./ConnectionsSignIn";
import { openAgentLink, openChatSignIn } from "./navigation";
import { requestConnection, setSignedInUser } from "./request";

vi.mock("./navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("./navigation")>()),
  openAgentLink: vi.fn(),
  openChatSignIn: vi.fn(),
}));

const SESSION = "/api/connections/session";
const ROOT = "/connections/";
const OPEN_FROM_CHAT =
  "Sign in to MindRoom Chat in your browser, then go to Settings → Agents & servers → Open Connections. If offered, select Open in Browser.";
const NOT_AVAILABLE = "Connections are not available for this account.";
const REJECTED = "MindRoom did not accept the sign-in from MindRoom Chat.";
const RELOAD = "Could not sign in. Reload this page to try again.";
const chatOrigin = "https://chat.example.org";
const CHAT_SIGN_IN = `${chatOrigin}/connections`;
const json = (value: unknown, status = 200) =>
  new Response(JSON.stringify(value), { status });
const tokenFor = (name: string) => ({ access_token: name, expires_in: 3600 });
// What the session probe answers a browser that is signed out, on a deployment that lists its MindRoom Chat.
const signedOut = (sign_in_url: unknown = CHAT_SIGN_IN) =>
  json({ detail: "Connections sign-in required", sign_in_url }, 401);

let opener: { postMessage: ReturnType<typeof vi.fn>; closed?: boolean } | null;

// Fake backend: GET reports `get`, POST signs in the token's user unless `post` says otherwise.
// Like a real fetch, requests whose signal is aborted are rejected.
function installBackend({
  get = json({}, 401),
  post,
}: { get?: Response | Error; post?: Response | Error } = {}) {
  vi.mocked(fetch).mockImplementation(async (input, init) => {
    if (String(input) !== SESSION)
      throw new Error(`Unexpected request: ${String(input)}`);
    await Promise.resolve();
    if (init?.signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const isPost = init?.method === "POST";
    const outcome = isPost ? post : get;
    if (outcome instanceof Error) throw outcome;
    if (outcome) return outcome.clone();
    const body = JSON.parse(init!.body as string) as {
      openid_token: { access_token: string };
    };
    return json({
      matrix_user_id: `@${body.openid_token.access_token}:example.org`,
    });
  });
}

const sessionCalls = (method: string) =>
  vi
    .mocked(fetch)
    .mock.calls.filter(([, init]) => (init?.method ?? "GET") === method);

function PortalContent() {
  const [path] = useState(() =>
    window.location.href.slice(window.location.origin.length),
  );
  return (
    <>
      <p>Portal content</p>
      <output aria-label="Initial portal address">{path}</output>
    </>
  );
}

function renderGate() {
  return render(
    <StrictMode>
      <ConnectionsSignIn>
        <PortalContent />
      </ConnectionsSignIn>
    </StrictMode>,
  );
}

function message(
  data: unknown,
  { source = opener as unknown, origin = chatOrigin } = {},
) {
  act(() => {
    window.dispatchEvent(
      new MessageEvent("message", {
        origin,
        source: source as MessageEventSource | null,
        data,
      }),
    );
  });
}

const answerFromOpener = (name = "alice") =>
  message({
    type: "mindroom:connections-openid",
    openid_token: tokenFor(name),
  });

function setOpener(value: typeof opener) {
  opener = value;
  Object.defineProperty(window, "opener", { configurable: true, value });
}

// The account the portal's later API requests prove they show, read from one request.
async function sentUser() {
  vi.mocked(fetch).mockClear();
  vi.mocked(fetch).mockImplementation(async () => json({}));
  await requestConnection("/api/connections", new AbortController().signal);
  const [, init] = vi.mocked(fetch).mock.calls[0];
  return (init?.headers as Record<string, string>)[
    "X-MindRoom-Connections-User"
  ];
}

const messageListeners = (spy: { mock: { calls: unknown[][] } }) =>
  spy.mock.calls.filter(([type]) => type === "message").length;

beforeEach(() => {
  setOpener({ postMessage: vi.fn() });
  vi.mocked(openAgentLink).mockClear();
  vi.mocked(openChatSignIn).mockClear();
});
afterEach(() => {
  cleanup();
  window.sessionStorage.clear();
  window.history.replaceState({}, "", "/");
  setSignedInUser(null);
  vi.useRealTimers();
  vi.restoreAllMocks();
  setOpener(null);
});

describe("ConnectionsSignIn with an opener", () => {
  it("signs in through the opener with one POST and no session probe", async () => {
    installBackend();
    renderGate();
    expect(screen.getByRole("status")).toHaveTextContent("Signing in");
    // StrictMode runs the effect twice: one ready message per run, but only the live run listens.
    expect(opener!.postMessage).toHaveBeenCalledTimes(2);
    expect(opener!.postMessage).toHaveBeenCalledWith(
      { type: "mindroom:connections-ready" },
      "*",
    );
    answerFromOpener();
    expect(await screen.findByText("Portal content")).toBeInTheDocument();
    expect(sessionCalls("GET")).toHaveLength(0);
    const posts = sessionCalls("POST");
    expect(posts).toHaveLength(1);
    expect(posts[0][1]).toMatchObject({ credentials: "same-origin" });
    expect(JSON.parse(posts[0][1]!.body as string)).toEqual({
      openid_token: tokenFor("alice"),
      client_origin: chatOrigin,
    });
    // A second answer (Chat replies to every ready message) is ignored.
    answerFromOpener("bob");
    await act(() => Promise.resolve());
    expect(sessionCalls("POST")).toHaveLength(1);
    expect(await sentUser()).toBe("@alice:example.org");
  });

  it("sends the signed-in user on every request after sign-in", async () => {
    installBackend();
    renderGate();
    answerFromOpener("alice");
    expect(await screen.findByText("Portal content")).toBeInTheDocument();
    vi.mocked(fetch).mockClear();
    vi.mocked(fetch).mockImplementation(async () => json({}));
    const signal = new AbortController().signal;
    await requestConnection("/api/connections", signal);
    await requestConnection("/api/connections/agents/a/p/status", signal);
    await requestConnection(
      "/api/connections/agents/a/p/connect",
      signal,
      "POST",
    );
    const calls = vi.mocked(fetch).mock.calls;
    expect(calls).toHaveLength(3);
    for (const [, init] of calls)
      expect(init?.headers).toMatchObject({
        "X-MindRoom-Connections-User": "@alice:example.org",
      });
    expect(calls[2][1]?.headers).toMatchObject({
      "Content-Type": "application/json",
    });
  });

  it("ignores an existing session and shows only the account Chat signs in", async () => {
    installBackend({ get: json({ matrix_user_id: "@alice:example.org" }) });
    renderGate();
    expect(screen.queryByText("Portal content")).not.toBeInTheDocument();
    answerFromOpener("bob");
    expect(await screen.findByText("Portal content")).toBeInTheDocument();
    expect(sessionCalls("GET")).toHaveLength(0);
    expect(await sentUser()).toBe("@bob:example.org");
  });

  it("goes through Chat's page, not an existing session, when the opener does not answer within five seconds", async () => {
    // The session may belong to another account than the one Chat is signed in to.
    vi.useFakeTimers();
    installBackend({
      get: json({
        matrix_user_id: "@alice:example.org",
        sign_in_url: CHAT_SIGN_IN,
      }),
    });
    renderGate();
    await act(() => vi.advanceTimersByTimeAsync(4_999));
    expect(fetch).not.toHaveBeenCalled();
    await act(() => vi.advanceTimersByTimeAsync(1));
    expect(openChatSignIn).toHaveBeenCalledWith(CHAT_SIGN_IN);
    expect(screen.queryByText("Portal content")).not.toBeInTheDocument();
    expect(screen.getByRole("status")).toBeInTheDocument();
  });

  it("does not show an existing session when the opener does not answer and nothing names a Chat", async () => {
    vi.useFakeTimers();
    installBackend({ get: json({ matrix_user_id: "@alice:example.org" }) });
    renderGate();
    await act(() => vi.advanceTimersByTimeAsync(5_000));
    expect(screen.getByText(OPEN_FROM_CHAT)).toBeInTheDocument();
    expect(screen.queryByText("Portal content")).not.toBeInTheDocument();
  });

  it("signs in a late answer from Chat", async () => {
    // A slow homeserver can make Chat answer after the five seconds.
    vi.useFakeTimers();
    installBackend();
    renderGate();
    await act(() => vi.advanceTimersByTimeAsync(5_000));
    expect(screen.getByText(OPEN_FROM_CHAT)).toBeInTheDocument();
    answerFromOpener("bob");
    await act(() => vi.advanceTimersByTimeAsync(0));
    expect(screen.getByText("Portal content")).toBeInTheDocument();
    expect(sessionCalls("POST")).toHaveLength(1);
    // Chat answers every ready message, but one late answer is enough.
    answerFromOpener("carol");
    await act(() => vi.advanceTimersByTimeAsync(0));
    expect(sessionCalls("POST")).toHaveLength(1);
    expect(vi.getTimerCount()).toBe(0);
    vi.useRealTimers();
    expect(await sentUser()).toBe("@bob:example.org");
  });

  it.each([
    ["names Chat's page", () => signedOut()],
    ["names no Chat", () => json({}, 401)],
  ])(
    "keeps a late sign-in when a session probe that %s answers after it",
    async (_case, probe) => {
      vi.useFakeTimers();
      let releaseProbe = () => {};
      vi.mocked(fetch).mockImplementation(async (_input, init) => {
        if (init?.method === "POST")
          return json({ matrix_user_id: "@bob:example.org" });
        await new Promise<void>((resolve) => {
          releaseProbe = resolve;
        });
        return probe();
      });
      renderGate();
      await act(() => vi.advanceTimersByTimeAsync(5_000));
      answerFromOpener("bob");
      await act(() => vi.advanceTimersByTimeAsync(0));
      expect(screen.getByText("Portal content")).toBeInTheDocument();
      releaseProbe();
      await act(() => vi.advanceTimersByTimeAsync(0));
      expect(screen.getByText("Portal content")).toBeInTheDocument();
      expect(screen.queryByText(OPEN_FROM_CHAT)).not.toBeInTheDocument();
      expect(openChatSignIn).not.toHaveBeenCalled();
    },
  );

  it("sends a signed-out visitor to MindRoom Chat when the opener does not answer", async () => {
    vi.useFakeTimers();
    installBackend({ get: signedOut() });
    renderGate();
    await act(() => vi.advanceTimersByTimeAsync(5_000));
    expect(openChatSignIn).toHaveBeenCalledTimes(1);
    expect(openChatSignIn).toHaveBeenCalledWith(CHAT_SIGN_IN);
    expect(screen.getByRole("status")).toBeInTheDocument();
  });

  it("shows the open-from-Chat copy when the opener does not answer and nothing names a Chat", async () => {
    vi.useFakeTimers();
    installBackend();
    renderGate();
    await act(() => vi.advanceTimersByTimeAsync(5_000));
    expect(screen.getByText(OPEN_FROM_CHAT)).toBeInTheDocument();
    expect(screen.queryByText("Portal content")).not.toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    expect(openChatSignIn).not.toHaveBeenCalled();
  });

  it.each([
    [401, "OpenID server does not match the configured Matrix server."],
    [403, "Connections sign-in is not allowed from this client"],
  ])(
    "shows the server detail when sign-in fails with %i",
    async (status, detail) => {
      installBackend({ post: json({ detail }, status) });
      renderGate();
      answerFromOpener();
      expect(await screen.findByText(detail)).toBeInTheDocument();
      expect(screen.queryByText("Portal content")).not.toBeInTheDocument();
      expect(screen.queryByRole("button")).not.toBeInTheDocument();
    },
  );

  it.each([
    ["a body that is not JSON", new Response("Forbidden", { status: 403 })],
    ["a detail that is not a string", json({ detail: [{ msg: "x" }] }, 401)],
    ["an empty detail", json({ detail: "" }, 401)],
  ])("falls back to a fixed message for %s", async (_case, post) => {
    installBackend({ post });
    renderGate();
    answerFromOpener();
    expect(await screen.findByText(REJECTED)).toBeInTheDocument();
    expect(screen.queryByText("Portal content")).not.toBeInTheDocument();
  });

  it.each([
    ["a 503", json({ detail: "Verifier is unavailable." }, 503)],
    ["a network error", new TypeError("Failed to fetch")],
    ["a success body that is not JSON", new Response("ok", { status: 200 })],
    ["a success body without a user", json({ matrix_user_id: 7 })],
  ])("shows the reload copy after %s", async (_case, post) => {
    installBackend({ post });
    renderGate();
    answerFromOpener();
    expect(await screen.findByText(RELOAD)).toBeInTheDocument();
    expect(screen.queryByText("Portal content")).not.toBeInTheDocument();
    expect(screen.queryByText(/Verifier/)).not.toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    expect(opener!.postMessage).toHaveBeenCalledTimes(2);
    expect(sessionCalls("POST")).toHaveLength(1);
  });

  it("accepts only an openid message from the opener with an object token", async () => {
    installBackend();
    renderGate();
    const answer = { type: "mindroom:connections-openid" };
    message({ ...answer, openid_token: tokenFor("mallory") }, { source: {} });
    message({ ...answer, openid_token: tokenFor("mallory") }, { source: null });
    for (const data of [
      null,
      "mindroom:connections-openid",
      { type: "mindroom:connections-ready", openid_token: tokenFor("mallory") },
      answer,
      { ...answer, openid_token: "mallory" },
      { ...answer, openid_token: null },
    ])
      message(data);
    await act(() => Promise.resolve());
    expect(fetch).not.toHaveBeenCalled();
    expect(screen.queryByText("Portal content")).not.toBeInTheDocument();
    answerFromOpener("alice");
    expect(await screen.findByText("Portal content")).toBeInTheDocument();
    expect(sessionCalls("POST")).toHaveLength(1);
    expect(await sentUser()).toBe("@alice:example.org");
  });

  it("uses the origin of the answering message as the client origin", async () => {
    installBackend();
    renderGate();
    message(
      { type: "mindroom:connections-openid", openid_token: tokenFor("alice") },
      { origin: "https://other-chat.example.org" },
    );
    await screen.findByText("Portal content");
    expect(
      JSON.parse(sessionCalls("POST")[0][1]!.body as string),
    ).toMatchObject({
      client_origin: "https://other-chat.example.org",
    });
  });

  it("leaves no listener, timer, or POST behind when unmounted while waiting", async () => {
    vi.useFakeTimers();
    installBackend();
    const add = vi.spyOn(window, "addEventListener");
    const remove = vi.spyOn(window, "removeEventListener");
    renderGate().unmount();
    expect(messageListeners(add)).toBe(2);
    expect(messageListeners(remove)).toBe(2);
    expect(vi.getTimerCount()).toBe(0);
    answerFromOpener();
    await act(() => vi.advanceTimersByTimeAsync(5_000));
    expect(fetch).not.toHaveBeenCalled();
  });

  it("cancels an in-flight POST and ignores its result when unmounted", async () => {
    let posted: AbortSignal | undefined;
    vi.mocked(fetch).mockImplementation(
      (_input, init) =>
        new Promise<Response>((_resolve, reject) => {
          posted = init!.signal!;
          posted.addEventListener("abort", () =>
            reject(new DOMException("Aborted", "AbortError")),
          );
        }),
    );
    const errors = vi.spyOn(console, "error");
    const view = renderGate();
    answerFromOpener();
    await act(() => Promise.resolve());
    expect(posted).toBeDefined();
    view.unmount();
    await act(() => Promise.resolve());
    expect(posted!.aborted).toBe(true);
    expect(errors).not.toHaveBeenCalled();
  });
});

describe("ConnectionsSignIn without an opener", () => {
  beforeEach(() => setOpener(null));

  it("renders the session the server reports without asking anyone", async () => {
    installBackend({ get: json({ matrix_user_id: "@alice:example.org" }) });
    renderGate();
    expect(await screen.findByText("Portal content")).toBeInTheDocument();
    expect(sessionCalls("POST")).toHaveLength(0);
    expect(fetch).toHaveBeenCalledWith(
      SESSION,
      expect.objectContaining({ credentials: "same-origin" }),
    );
    expect(await sentUser()).toBe("@alice:example.org");
  });

  it.each([
    [401, OPEN_FROM_CHAT],
    [403, NOT_AVAILABLE],
    [500, RELOAD],
  ])("shows the copy for a %i probe", async (status, copy) => {
    installBackend({ get: json({}, status) });
    renderGate();
    expect(await screen.findByText(copy)).toBeInTheDocument();
    expect(screen.queryByText("Portal content")).not.toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    expect(sessionCalls("POST")).toHaveLength(0);
  });

  it("uses the session when the Chat tab that opened the portal has closed", async () => {
    setOpener({ postMessage: vi.fn(), closed: true });
    installBackend({ get: json({ matrix_user_id: "@alice:example.org" }) });
    renderGate();
    expect(await screen.findByText("Portal content")).toBeInTheDocument();
    expect(opener!.postMessage).not.toHaveBeenCalled();
    expect(sessionCalls("POST")).toHaveLength(0);
    expect(await sentUser()).toBe("@alice:example.org");
  });

  it.each([
    ["a user that is not a string", json({ matrix_user_id: null })],
    ["a body that is not JSON", new Response("ok", { status: 200 })],
    ["a network error", new TypeError("Failed to fetch")],
  ])("shows the reload copy for %s", async (_case, get) => {
    installBackend({ get });
    renderGate();
    expect(await screen.findByText(RELOAD)).toBeInTheDocument();
    expect(screen.queryByText("Portal content")).not.toBeInTheDocument();
  });
});

describe("ConnectionsSignIn sending signed-out visitors to MindRoom Chat", () => {
  beforeEach(() => setOpener(null));

  const openedChat = (times: number) =>
    vi.waitFor(() => expect(openChatSignIn).toHaveBeenCalledTimes(times));

  it("opens Chat's Connections page, which signs the browser in", async () => {
    installBackend({ get: signedOut() });
    renderGate();
    await openedChat(1);
    expect(openChatSignIn).toHaveBeenCalledWith(CHAT_SIGN_IN);
    expect(screen.getByRole("status")).toHaveTextContent("Signing in");
  });

  async function leaveForChat(path: string) {
    window.history.replaceState(null, "", path);
    installBackend({ get: signedOut() });
    renderGate();
    await openedChat(1);
    expect(openChatSignIn).toHaveBeenCalledExactlyOnceWith(CHAT_SIGN_IN);
    cleanup();
  }

  async function returnSignedIn(path = ROOT) {
    window.history.replaceState(null, "", path);
    installBackend({ get: json({ matrix_user_id: "@alice:example.org" }) });
    renderGate();
    return (await screen.findByLabelText("Initial portal address")).textContent;
  }

  it.each([
    ["/connections/apps", "/connections/apps"],
    ["/connections/#model-accounts", "/connections/#model-accounts"],
    [
      "/connections/egress#egress-agent-mind-agent",
      "/connections/egress#egress-agent-mind-agent",
    ],
    ["/connections/#agent-mind%5Fagent", "/connections/#agent-mind_agent"],
  ])(
    "restores %s before the portal mounts and never replays it",
    async (path, expected) => {
      await leaveForChat(path);
      const length = window.history.length;
      expect(await returnSignedIn()).toBe(expected);
      expect(window.history.length).toBe(length);
      cleanup();
      expect(await returnSignedIn()).toBe(ROOT);
    },
  );

  it.each([
    "/connections/apps/other",
    "/connections/apps?notice=admin-only",
    "/connections/egress#egress-agent-mind%2Fother",
    "/connections/#unknown",
  ])("does not save %s as a return address", async (path) => {
    await leaveForChat(path);
    expect(await returnSignedIn()).toBe(ROOT);
  });

  it.each([
    "/connections/contacts",
    "/connections/#agent-new",
    "/connections/?notice=admin-only",
  ])(
    "keeps the explicit return address %s and discards the old one",
    async (path) => {
      await leaveForChat("/connections/apps");
      expect(await returnSignedIn(path)).toBe(path);
      cleanup();
      expect(await returnSignedIn()).toBe(ROOT);
    },
  );

  it("opens a next link in preference to the saved address", async () => {
    await leaveForChat("/connections/apps");
    const link = "/api/oauth/slack/authorize?connect_token=t";
    window.history.replaceState(
      null,
      "",
      `${ROOT}?next=${encodeURIComponent(link)}`,
    );
    installBackend({ get: json({ matrix_user_id: "@alice:example.org" }) });
    renderGate();
    await vi.waitFor(() =>
      expect(openAgentLink).toHaveBeenCalledExactlyOnceWith(link),
    );
    expect(screen.queryByText("Portal content")).not.toBeInTheDocument();
    cleanup();
    expect(await returnSignedIn()).toBe(ROOT);
  });

  it("keeps the destination through an aborted probe", async () => {
    await leaveForChat("/connections/apps");
    window.history.replaceState(null, "", ROOT);
    let finish!: () => void;
    const pending = new Promise<void>((resolve) => {
      finish = resolve;
    });
    vi.mocked(fetch).mockImplementation(async () => {
      await pending;
      return json({ matrix_user_id: "@alice:example.org" });
    });
    renderGate().unmount();
    await act(async () => finish());
    expect(await returnSignedIn()).toBe("/connections/apps");
  });

  it.each([
    (mark: string) => `${mark} unexpected`,
    () => `${Date.now()} //other.example/connections/apps`,
    () => `${Date.now() - 600_000} /connections/apps`,
  ])("discards an unusable stored destination", async (corrupt) => {
    await leaveForChat("/connections/apps");
    const key = "mindroom-connections-sent-to-chat";
    window.sessionStorage.setItem(
      key,
      corrupt(window.sessionStorage.getItem(key)!),
    );
    expect(await returnSignedIn()).toBe(ROOT);
    expect(window.sessionStorage.getItem(key)).toBeNull();
  });

  it("offers a link and drops the destination if leaving for Chat throws", async () => {
    vi.mocked(openChatSignIn).mockImplementationOnce(() => {
      throw new DOMException("Navigation failed");
    });
    window.history.replaceState(null, "", "/connections/apps");
    installBackend({ get: signedOut() });
    renderGate();
    expect(
      await screen.findByRole("link", { name: "Open MindRoom Chat" }),
    ).toHaveAttribute("href", CHAT_SIGN_IN);
    cleanup();
    expect(await returnSignedIn()).toBe(ROOT);
  });

  it("drops the destination when a handoff returns without a session", async () => {
    await leaveForChat("/connections/apps");
    window.history.replaceState(null, "", ROOT);
    installBackend({ get: signedOut() });
    renderGate();
    expect(
      await screen.findByRole("link", { name: "Open MindRoom Chat" }),
    ).toHaveAttribute("href", CHAT_SIGN_IN);
    expect(openChatSignIn).toHaveBeenCalledTimes(1);
    cleanup();
    expect(await returnSignedIn()).toBe(ROOT);
  });

  it("shows the copy instead of sending the visitor to Chat twice in a row", async () => {
    installBackend({ get: signedOut() });
    renderGate();
    await openedChat(1);
    // Back from Chat in the same tab, still signed out.
    cleanup();
    renderGate();
    expect(await screen.findByText(OPEN_FROM_CHAT)).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: "Open MindRoom Chat" }),
    ).toHaveAttribute("href", CHAT_SIGN_IN);
    expect(openChatSignIn).toHaveBeenCalledTimes(1);
    // The next visit tries Chat again.
    cleanup();
    renderGate();
    await openedChat(2);
  });

  it("tries Chat again after a sign-in succeeds", async () => {
    installBackend({ get: signedOut() });
    renderGate();
    await openedChat(1);
    cleanup();
    installBackend({ get: json({ matrix_user_id: "@alice:example.org" }) });
    renderGate();
    expect(await screen.findByText("Portal content")).toBeInTheDocument();
    cleanup();
    installBackend({ get: signedOut() });
    renderGate();
    await openedChat(2);
  });

  it("offers the link instead of leaving when this tab cannot remember the trip", async () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("Quota exceeded", "QuotaExceededError");
    });
    installBackend({ get: signedOut() });
    renderGate();
    expect(await screen.findByText(OPEN_FROM_CHAT)).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: "Open MindRoom Chat" }),
    ).toHaveAttribute("href", CHAT_SIGN_IN);
    expect(openChatSignIn).not.toHaveBeenCalled();
  });

  it.each([
    ["no address", null],
    ["an address that is not a string", 7],
    ["an address that is not a web page", "javascript:alert(1)"],
  ])("shows the copy for %s", async (_case, url) => {
    installBackend({ get: signedOut(url) });
    renderGate();
    expect(await screen.findByText(OPEN_FROM_CHAT)).toBeInTheDocument();
    expect(openChatSignIn).not.toHaveBeenCalled();
  });
});

describe("ConnectionsSignIn with an agent link to open", () => {
  const CONNECT_LINK =
    "/api/oauth/slack/authorize?connect_token=t&agent_name=mind_alice&execution_scope=user";
  const openWith = (next: string) =>
    window.history.replaceState(
      {},
      "",
      `/connections/?next=${encodeURIComponent(next)}`,
    );

  it.each([
    CONNECT_LINK,
    "/api/oauth/google_gmail/reset?reset_token=t&agent_name=mind_alice",
    `${window.location.origin}${CONNECT_LINK}`,
  ])("opens %s once Chat signs in, instead of the portal", async (next) => {
    openWith(next);
    installBackend();
    renderGate();
    expect(openAgentLink).not.toHaveBeenCalled();
    answerFromOpener();
    await vi.waitFor(() => expect(openAgentLink).toHaveBeenCalledTimes(1));
    expect(vi.mocked(openAgentLink).mock.calls[0][0]).toBe(
      next.replace(window.location.origin, ""),
    );
    expect(screen.queryByText("Portal content")).not.toBeInTheDocument();
  });

  it.each([
    "https://evil.example/api/oauth/slack/authorize?connect_token=t",
    "//evil.example/api/oauth/slack/authorize?connect_token=t",
    "/api/oauth/slack/callback?code=c&state=s",
    "/api/oauth/slack/../../connections/egress",
    "/connections/egress",
  ])("shows the portal and opens nothing for %s", async (next) => {
    openWith(next);
    installBackend();
    renderGate();
    answerFromOpener();
    expect(await screen.findByText("Portal content")).toBeInTheDocument();
    expect(openAgentLink).not.toHaveBeenCalled();
  });

  it("still opens the link when sign-in fails, as a plain click would", async () => {
    openWith(CONNECT_LINK);
    installBackend({ post: json({ detail: "No" }, 403) });
    renderGate();
    answerFromOpener();
    await vi.waitFor(() =>
      expect(openAgentLink).toHaveBeenCalledWith(CONNECT_LINK),
    );
    expect(screen.queryByText("No")).not.toBeInTheDocument();
  });

  it("opens the link with the existing session when nothing opened the portal", async () => {
    setOpener(null);
    openWith(CONNECT_LINK);
    installBackend({ get: signedOut() });
    renderGate();
    await vi.waitFor(() =>
      expect(openAgentLink).toHaveBeenCalledWith(CONNECT_LINK),
    );
    // The link checks its own sign-in, so the portal does not send it to Chat.
    expect(openChatSignIn).not.toHaveBeenCalled();
  });
});
