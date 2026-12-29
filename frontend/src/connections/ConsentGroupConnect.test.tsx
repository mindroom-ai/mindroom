import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { ConsentGroupConnect } from "./ConsentGroupConnect";
import { ConnectionsHostContext } from "./connectionsHost";
import { popupConnections } from "./oauthPopup";
import type { AgentConnections, ConnectionService } from "./types";

const google = { key: "google", display_name: "Google" };
const service = (
  provider: string,
  display_name: string,
): ConnectionService => ({
  provider,
  display_name,
  account_scope: "user_agent",
  is_shared: false,
  can_manage: true,
  description: "",
  icon: null,
  tools: [provider],
  consent_group: google,
});
const drive = service("drive", "Drive");
const docs = service("docs", "Docs");
const groupPath = "/api/connections/agents/personal/consent-groups/google";
const valid = { providers: { drive: "user_agent", docs: "user_agent" } };
const json = (value: unknown, status = 200) =>
  new Response(JSON.stringify(value), { status });
const check = () =>
  screen.getByRole("button", {
    name: "Check Google sign-in options for Personal assistant",
  });

function renderGroup(services: ConnectionService[] = [drive, docs]) {
  const agent: AgentConnections = {
    agent_name: "personal",
    agent_display_name: "Personal assistant",
    is_shared: false,
    can_use: true,
    managers: [],
    mcp_available: true,
    tools: [],
    services,
  };
  const changed = vi.fn();
  render(
    <ConnectionsHostContext value={popupConnections}>
      <ConsentGroupConnect agent={agent} onConnectionChange={changed} />
    </ConnectionsHostContext>,
  );
  return changed;
}

const makePopup = () => ({
  closed: false,
  close: vi.fn(),
  location: { href: "about:blank" },
  document: document.implementation.createHTMLDocument(),
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

it("checks a plausible family only on request and explains when no group exists", async () => {
  const fetchMock = vi.mocked(fetch);
  const open = vi.spyOn(window, "open");
  fetchMock.mockResolvedValue(
    json(
      {
        detail:
          "No group sign-in is available. Connect each service individually.",
      },
      409,
    ),
  );
  renderGroup();
  expect(check()).toBeEnabled();
  expect(fetchMock).not.toHaveBeenCalled();
  fireEvent.click(check());
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Connect each service individually.",
  );
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(open).not.toHaveBeenCalled();
  expect(fetchMock).toHaveBeenCalledExactlyOnceWith(
    `${groupPath}/prepare`,
    expect.objectContaining({ method: "POST" }),
  );
});

it("does not suggest a group check when only one manageable service is waiting", () => {
  renderGroup([
    drive,
    { ...docs, connected: true },
    { ...service("calendar", "Calendar"), can_manage: false },
  ]);
  expect(
    screen.queryByRole("button", { name: /Check .* sign-in options/ }),
  ).toBeNull();
});

it.each([
  { drive: "user_agent", docs: "user_agent", unknown: "user_agent" },
  { drive: "user_agent", docs: "shared" },
])(
  "rejects an unknown member or stale scope instead of reviewing a subset: %j",
  async (providers) => {
    const open = vi.spyOn(window, "open");
    vi.mocked(fetch).mockResolvedValue(json({ providers }));
    renderGroup();
    fireEvent.click(check());
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /Account access changed/,
    );
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(open).not.toHaveBeenCalled();
  },
);

it("discards a late check after cancel and keeps the next check explicit", async () => {
  let respond!: (response: Response) => void;
  const fetchMock = vi.mocked(fetch).mockImplementation(
    () =>
      new Promise((resolve) => {
        respond = resolve;
      }),
  );
  renderGroup();
  const trigger = check();
  trigger.focus();
  fireEvent.click(trigger);
  expect(trigger).toBeEnabled();
  expect(trigger).toHaveFocus();
  expect(trigger).toHaveAttribute("aria-disabled", "true");
  fireEvent.click(trigger);
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
  await act(async () => respond(json(valid)));
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(check()).toBeEnabled();
  expect(fetchMock).toHaveBeenCalledTimes(1);
});

it("closing review discards its result without starting or keeping the previous offer", async () => {
  const open = vi.spyOn(window, "open");
  const fetchMock = vi
    .mocked(fetch)
    .mockResolvedValueOnce(json(valid))
    .mockResolvedValueOnce(
      json({ detail: "Connect each service individually." }, 409),
    );
  renderGroup();
  const trigger = check();
  trigger.focus();
  fireEvent.click(trigger);
  const dialog = within(await screen.findByRole("dialog"));
  expect(
    dialog.getByText(/Sign in to Drive and Docs for Personal assistant/),
  ).toBeVisible();
  expect(trigger).toBeEnabled();
  expect(trigger).toHaveAttribute("aria-disabled", "true");
  fireEvent.click(trigger);
  fireEvent.click(dialog.getByRole("button", { name: "Cancel" }));
  await waitFor(() => expect(trigger).toHaveFocus());
  expect(open).not.toHaveBeenCalled();
  expect(fetchMock).toHaveBeenCalledTimes(1);
  fireEvent.click(check());
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Connect each service individually.",
  );
  expect(screen.queryByRole("dialog")).toBeNull();
});

it("does not retry a refused provider set and closes the unused popup", async () => {
  const popup = makePopup();
  vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
  const fetchMock = vi
    .mocked(fetch)
    .mockResolvedValueOnce(json(valid))
    .mockResolvedValueOnce(
      json({ detail: "The available services changed." }, 409),
    );
  const changed = renderGroup();
  fireEvent.click(check());
  fireEvent.click(
    within(await screen.findByRole("dialog")).getByRole("button", {
      name: "Continue",
    }),
  );
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "The available services changed.",
  );
  expect(check()).toBeDisabled();
  expect(popup.close).toHaveBeenCalledOnce();
  expect(changed).not.toHaveBeenCalled();
  expect(fetchMock.mock.calls.map(([path]) => path)).toEqual([
    `${groupPath}/prepare`,
    `${groupPath}/connect`,
  ]);
});

it("confirms partial consent on focus return even if the server-picked lead was not granted", async () => {
  const popup = makePopup();
  vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
  vi.mocked(fetch).mockImplementation(async (input) => {
    const path = String(input);
    if (path.endsWith("/prepare")) return json(valid);
    if (path === `${groupPath}/connect`)
      return json({
        provider: "docs",
        auth_url: "https://auth.example.test/consent",
        completion_origin: window.location.origin,
      });
    if (path.endsWith("/status"))
      return json({ connected: path.endsWith("/drive/status") });
    throw new Error(`Unexpected request ${path}`);
  });
  const changed = renderGroup();
  fireEvent.click(check());
  fireEvent.click(
    within(await screen.findByRole("dialog")).getByRole("button", {
      name: "Continue",
    }),
  );
  await waitFor(() =>
    expect(popup.location.href).toBe("https://auth.example.test/consent"),
  );
  expect(check()).toBeDisabled();
  window.dispatchEvent(new Event("focus"));
  await waitFor(() => expect(changed).toHaveBeenCalledOnce());
});
