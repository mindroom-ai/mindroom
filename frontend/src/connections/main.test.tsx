import {
  act,
  cleanup,
  createEvent,
  fireEvent,
  screen,
  within,
  waitFor,
} from "@testing-library/react";
import type { Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

// main.tsx renders into its own root, which Testing Library's cleanup does not know about.
const roots: Root[] = [];

const json = (value: unknown) => new Response(JSON.stringify(value));

const agent = {
  agent_name: "mind",
  agent_display_name: "Mind",
  is_shared: false,
  can_use: true,
  managers: [],
  mcp_available: false,
  services: [],
  tools: [],
};
const egressAgent = {
  agent_name: "mind",
  agent_display_name: "Mind",
  shared: false,
  scope: "user",
  scope_agents: [],
  managers: [],
  can_manage: true,
  services: [],
  inactive_services: [],
};

/** The Chat tab that opened the portal, answering its ready message with a token as Chat does. */
function openFromChat() {
  const opener = {
    postMessage: vi.fn(() =>
      window.dispatchEvent(
        new MessageEvent("message", {
          origin: "https://chat.example.org",
          source: opener as unknown as MessageEventSource,
          data: {
            type: "mindroom:connections-openid",
            openid_token: { access_token: "bob" },
          },
        }),
      ),
    ),
  };
  Object.defineProperty(window, "opener", {
    configurable: true,
    value: opener,
  });
}

const handshakes = () =>
  vi
    .mocked(fetch)
    .mock.calls.filter(
      ([input, init]) =>
        String(input) === "/api/connections/session" && init?.method === "POST",
    ).length;

async function loadEntry(pathname: string) {
  // An explicit theme keeps ThemeProvider from needing matchMedia in jsdom.
  localStorage.setItem("theme", "light");
  document.body.innerHTML = '<div id="root"></div>';
  window.history.pushState({}, "", pathname);
  vi.resetModules();
  const client = await import("react-dom/client");
  const createRoot = client.default.createRoot;
  vi.spyOn(client.default, "createRoot").mockImplementation((...args) => {
    const root = createRoot(...args);
    roots.push(root);
    return root;
  });
  await act(async () => {
    await import("./main");
  });
}

beforeEach(() => {
  identity = () => json(account);
  vi.mocked(fetch).mockImplementation(async (input) => {
    const path = String(input);
    if (path === "/api/connections/egress")
      return json({ agents: [egressAgent] });
    if (path === "/api/connections") return json({ agents: [agent] });
    if (path === "/api/connections/egress/presets") return json({});
    if (path === "/api/connections/matrix-account")
      return new Response(null, { status: 404 });
    if (path === "/api/connections/model-accounts")
      return json({ accounts: [] });
    if (path === "/api/connections/agents/mind/state")
      return json({ connected: {}, egress_services: [] });
    if (path === "/api/connections/session")
      return json({ matrix_user_id: "@bob:example.org" });
    if (path === "/api/connections/me") return identity();
    if (path === "/api/connections/contacts")
      return json({ agents: [], contacts: [] });
    if (path === "/api/connections/mcp/selection")
      return json({ enabled: false, agents: {} });
    if (path === "/api/connections/mcp/clients")
      return json({ enabled: false, clients: [] });
    throw new Error(`Unexpected request: ${path}`);
  });
});

const account = {
  matrix_user_id: "@bob:example.org",
  display_name: "Bob Builder",
  email: null,
  is_administrator: false,
  egress_enabled: true,
  contacts_enabled: true,
  dashboard_url: "/",
};
let identity = () => json(account);

afterEach(() => {
  cleanup();
  act(() => roots.splice(0).forEach((root) => root.unmount()));
  Object.defineProperty(window, "opener", { configurable: true, value: null });
  document.body.innerHTML = "";
  window.localStorage.clear();
  window.sessionStorage.clear();
  window.history.pushState({}, "", "/");
  vi.restoreAllMocks();
});

it.each([
  "/connections/egress",
  "/connections/egress/",
  "/connections/egress/x",
])("renders the egress page on %s", async (pathname) => {
  await loadEntry(pathname);
  expect(
    await screen.findByRole("heading", { name: "Agent Keys" }),
  ).toBeInTheDocument();
});

it("signs the egress page in, so its requests name the account it shows", async () => {
  await loadEntry("/connections/egress");
  await screen.findByRole("heading", { name: "Agent Keys" });
  await screen.findByRole("button", { name: "Expand Mind" });
  const egress = vi
    .mocked(fetch)
    .mock.calls.filter(
      ([input]) => String(input) === "/api/connections/egress",
    );
  expect(egress.length).toBeGreaterThan(0);
  for (const [, init] of egress)
    expect(init?.headers).toMatchObject({
      "X-MindRoom-Connections-User": "@bob:example.org",
    });
});

it.each(["/connections/contacts", "/connections/contacts/"])(
  "renders the contacts page on %s",
  async (pathname) => {
    await loadEntry(pathname);
    expect(
      await screen.findByRole("heading", { name: "Contacts" }),
    ).toBeInTheDocument();
  },
);

// The server serves the egress page for its own path segment only, so a
// longer segment gets the portal.
it.each(["/connections", "/connections/", "/connections/egressx"])(
  "renders the connections portal on %s",
  async (pathname) => {
    await loadEntry(pathname);
    expect(
      await screen.findByRole("heading", { name: "Agents & tools" }),
    ).toBeInTheDocument();
  },
);

it("switches tabs without signing in to Chat again, and back follows them", async () => {
  openFromChat();
  await loadEntry("/connections");
  await screen.findByRole("heading", { name: "Agents & tools" });
  await screen.findByText("Bob Builder");
  const signedIn = handshakes();
  expect(signedIn).toBeGreaterThan(0);
  const tab = (name: string) =>
    within(
      screen.getByRole("navigation", { name: "Connections sections" }),
    ).getByRole("link", { name });

  fireEvent.click(tab("Agent Keys"));
  expect(window.location.pathname).toBe("/connections/egress");
  expect(screen.getByRole("heading", { name: "Agent Keys" })).toBeVisible();
  // The header keeps the account it already showed instead of blinking out.
  expect(screen.getByText("Bob Builder")).toBeVisible();

  fireEvent.click(tab("Agents & tools"));
  expect(window.location.pathname).toBe("/connections");
  expect(tab("Agent Keys")).toBeVisible();

  const move = (direction: "back" | "forward") =>
    act(async () => {
      const moved = new Promise((resolve) =>
        window.addEventListener("popstate", resolve, { once: true }),
      );
      window.history[direction]();
      await moved;
    });
  await move("back");
  expect(window.location.pathname).toBe("/connections/egress");
  expect(screen.getByRole("heading", { name: "Agent Keys" })).toBeVisible();
  await move("forward");
  expect(window.location.pathname).toBe("/connections");
  expect(screen.getByRole("heading", { name: "Agents & tools" })).toBeVisible();
  expect(handshakes()).toBe(signedIn);
});

it("opens the agent Manage services links to on the Agent Keys page", async () => {
  openFromChat();
  await loadEntry("/connections");
  const signedIn = handshakes();
  fireEvent.click(await screen.findByRole("button", { name: "Expand Mind" }));
  fireEvent.click(await screen.findByRole("link", { name: "Manage services" }));
  expect(window.location.pathname).toBe("/connections/egress");
  expect(window.location.hash).toBe("#egress-agent-mind");
  expect(
    await screen.findByRole("button", { name: "Collapse Mind" }),
  ).toHaveAttribute("aria-expanded", "true");
  expect(handshakes()).toBe(signedIn);
});

it("leaves a modified click on a tab to the browser", async () => {
  await loadEntry("/connections");
  await screen.findByRole("heading", { name: "Agents & tools" });
  const link = await screen.findByRole("link", { name: "Agent Keys" });
  const click = createEvent.click(link, { ctrlKey: true });
  fireEvent(link, click);
  expect(click.defaultPrevented).toBe(false);
  expect(window.location.pathname).toBe("/connections");
});

it("adds no history entry for the page already open", async () => {
  await loadEntry("/connections?notice=admin-only");
  await screen.findByRole("heading", { name: "Agents & tools" });
  const entries = window.history.length;
  fireEvent.click(await screen.findByRole("link", { name: "Agents & tools" }));
  expect(window.history.length).toBe(entries);
});

it("offers service grouping in the standalone agent directory without Chat", async () => {
  await loadEntry("/connections");
  fireEvent.click(await screen.findByRole("radio", { name: "By service" }));
  expect(screen.getByText(/No tool accounts are available/)).toBeVisible();
  expect(handshakes()).toBe(0);
});

it("follows the model-account hash in both directions without loading the document", async () => {
  await loadEntry("/connections/");
  await screen.findByText("Bob Builder");
  const followHash = (hash: string) => {
    act(() => {
      window.history.replaceState({}, "", `/connections/${hash}`);
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    });
  };
  followHash("#model-accounts");
  expect(
    await screen.findByRole("heading", { name: "Model accounts" }),
  ).toBeVisible();
  followHash("");
  expect(screen.getByRole("heading", { name: "Agents & tools" })).toBeVisible();
  expect(handshakes()).toBe(0);
});

it("gates the disabled sections and an agent’s Manage services link", async () => {
  identity = () =>
    json({ ...account, egress_enabled: false, contacts_enabled: false });
  await loadEntry("/connections/egress");
  expect(
    await screen.findByText(/This section is not available/),
  ).toBeVisible();
  expect(fetch).not.toHaveBeenCalledWith(
    "/api/connections/egress",
    expect.anything(),
  );
  fireEvent.click(screen.getByRole("link", { name: "Agents & tools" }));
  fireEvent.click(await screen.findByRole("button", { name: "Expand Mind" }));
  expect(
    await screen.findByRole("heading", { name: "API keys and accounts" }),
  ).toBeVisible();
  expect(screen.queryByRole("link", { name: "Manage services" })).toBeNull();
  expect(screen.queryByRole("link", { name: "Agent Keys" })).toBeNull();
  expect(screen.queryByRole("link", { name: "Contacts" })).toBeNull();
  expect(screen.queryByRole("link", { name: "Dashboard" })).toBeNull();
});

it.each([
  "/connections/#agent-%6Dind",
  "/connections/egress#egress-agent-%6Dind",
])("opens the agent named in the encoded anchor %s", async (path) => {
  await loadEntry(path);
  expect(
    await screen.findByRole("button", { name: "Collapse Mind" }),
  ).toBeVisible();
});

it.each(["%E0%A4%A", "%2Fmind", "%256Dind"])(
  "does not open an agent for unsafe anchor %s",
  async (suffix) => {
    await loadEntry(`/connections/egress#egress-agent-${suffix}`);
    expect(
      await screen.findByRole("button", { name: "Expand Mind" }),
    ).toBeVisible();
  },
);

it("keeps a dismissible dashboard notice and an administrator dashboard link", async () => {
  identity = () =>
    json({ ...account, is_administrator: true, dashboard_url: "/admin" });
  await loadEntry("/connections?notice=admin-only");
  expect(
    await screen.findByRole("link", { name: "Dashboard" }),
  ).toHaveAttribute("href", "/admin");
  const dismiss = screen.getByRole("button", { name: "Dismiss" });
  expect(dismiss.closest("[role=status]")).toHaveTextContent(
    "The dashboard is for administrators.",
  );
  fireEvent.click(dismiss);
  expect(screen.queryByText(/The dashboard is for administrators/)).toBeNull();
  act(() => roots.splice(0).forEach((root) => root.unmount()));
  vi.restoreAllMocks();
  await loadEntry("/connections?notice=admin-only");
  await screen.findByRole("link", { name: "Dashboard" });
  expect(screen.queryByText(/The dashboard is for administrators/)).toBeNull();
});

it("requires the signed-in identity before loading any sections and can retry", async () => {
  identity = () => new Response(null, { status: 500 });
  await loadEntry("/connections/contacts?notice=constructor");
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Could not complete the request",
  );
  expect(screen.queryByRole("navigation")).toBeNull();
  expect(screen.queryByRole("button", { name: "Dismiss" })).toBeNull();
  expect(fetch).not.toHaveBeenCalledWith(
    "/api/connections/contacts",
    expect.anything(),
  );
  identity = () => json({ ...account, matrix_user_id: "@alice:example.org" });
  fireEvent.click(screen.getByRole("button", { name: "Retry identity" }));
  expect(await screen.findByText(/Your session has changed/)).toBeVisible();
  expect(fetch).not.toHaveBeenCalledWith(
    "/api/connections/contacts",
    expect.anything(),
  );
  identity = () => json(account);
  fireEvent.click(screen.getByRole("button", { name: "Retry identity" }));
  await waitFor(() =>
    expect(screen.getByRole("link", { name: "Contacts" })).toHaveAttribute(
      "aria-current",
      "page",
    ),
  );
});
