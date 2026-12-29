import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { ConnectionsWorkspace, type AgentDeviceHost } from "./library";
import type { AgentConnections } from "./types";

const agent: AgentConnections = {
  agent_name: "mind",
  agent_display_name: "Mind",
  is_shared: false,
  can_use: true,
  managers: [],
  mcp_available: false,
  services: [],
  tools: [
    {
      name: "matrix_user",
      display_name: "Matrix as you",
      description: "Read and send messages",
      provider: null,
      icon: null,
      mcp_available: false,
    },
  ],
};
const api = "/api/connections";
const devicePath = `${api}/agents/mind/matrix-device`;
const off = { allowed: true, state: "off", reason: null };
const on = {
  ...off,
  state: "on",
  device_id: "DEVICE",
  fingerprint: "fingerprint",
};
const parts = [
  { key_file: "first", passphrase: "one" },
  { key_file: "second", passphrase: "two" },
];
const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status });
function pending<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

function openAgent({
  device = off,
  listed = agent,
  denied = false,
  withoutHost = false,
} = {}) {
  const steps: unknown[] = [];
  let status = device;
  let verified = false;
  const host = {
    prepare: vi.fn(async () => true),
    isVerified: vi.fn(async () => verified),
    verify: vi.fn(async (id, key) => {
      steps.push(["verify", id, key]);
      verified = true;
    }),
    exportRoomKeys: vi.fn(async () => {
      steps.push("export");
      return parts;
    }),
  } satisfies AgentDeviceHost;
  const upload = vi.fn(
    async (body: string, _signal: AbortSignal | null | undefined) => {
      steps.push(JSON.parse(body));
      return json({ imported: 1 });
    },
  );
  const requests = vi.fn(
    (
      path: string,
      method?: string,
      body?: string,
      signal?: AbortSignal | null,
    ) => {
      if (path === api) return json({ agents: [listed] });
      if (path === `${api}/mcp/selection`)
        return json({ enabled: false, agents: {} });
      if (path.endsWith("/state"))
        return json({ connected: {}, egress_services: null });
      if (path.endsWith("/avatar")) return new Response(null, { status: 204 });
      if (path === `${devicePath}/keys`) return upload(body!, signal);
      if (path !== devicePath) throw new Error(`Unexpected request: ${path}`);
      if (denied)
        return json({ detail: "Only the owner can manage this device." }, 403);
      if (method === "POST") {
        steps.push("turn on");
        status = on;
      }
      if (method === "DELETE") {
        status = off;
        return json(
          { detail: "The keys were deleted, but the device is still listed." },
          409,
        );
      }
      return json(status);
    },
  );
  return {
    host,
    requests,
    upload,
    steps,
    user: userEvent.setup(),
    ...render(
      <ConnectionsWorkspace
        backendOrigin="https://gateway.example.com"
        identity={{
          matrix_user_id: "@alice:example.com",
          display_name: "Alice",
          email: null,
          is_administrator: false,
          contacts_enabled: false,
          egress_enabled: false,
          dashboard_url: "",
        }}
        view="agents"
        agentName="mind"
        navigate={vi.fn()}
        onBack={vi.fn()}
        agentDevice={withoutHost ? undefined : host}
        request={async (path, init, read) =>
          read(await requests(path, init.method, init.body, init.signal))
        }
      />,
    ),
  };
}

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.restoreAllMocks();
});
const button = (name: string) => screen.findByRole("button", { name });
async function turnOn(user: ReturnType<typeof userEvent.setup>, older = true) {
  await user.click(await button("Turn on"));
  const dialog = within(await screen.findByRole("dialog"));
  expect(
    dialog.getByRole("checkbox", { name: "Also read older messages" }),
  ).toBeChecked();
  if (!older) await user.click(dialog.getByRole("checkbox"));
  await user.click(dialog.getByRole("button", { name: "Turn on" }));
}

it("turns on encrypted rooms, then verifies, then uploads each part", async () => {
  const { user, host, steps } = openAgent();
  const verification = pending<void>();
  const finishVerification = host.verify.getMockImplementation()!;
  host.verify.mockImplementationOnce(async (id, key) => {
    await verification.promise;
    await finishVerification(id, key);
  });
  await turnOn(user);
  expect(await screen.findByText(/device isn’t verified yet/)).toBeVisible();
  expect(screen.getByRole("status")).toHaveTextContent("Verifying device…");
  expect(screen.getByRole("button", { name: "Turn off" })).toBeDisabled();
  expect(steps).toEqual(["turn on"]);
  verification.resolve();
  expect(await button("Add older messages")).toBeEnabled();
  expect(await screen.findByText("Older messages added.")).toHaveAttribute(
    "role",
    "status",
  );
  expect(steps).toEqual([
    "turn on",
    ["verify", "DEVICE", "fingerprint"],
    "export",
    ...parts,
  ]);
});

it("ignores a second confirm click during the dialog’s exit animation", async () => {
  // jsdom does not run the scoped CSS animation that keeps the old dialog mounted.
  const getStyle = window.getComputedStyle;
  vi.spyOn(window, "getComputedStyle").mockImplementation((node, pseudo) => {
    const style = getStyle(node, pseudo);
    if (node.getAttribute("role") === "dialog") {
      Object.defineProperty(style, "animationName", {
        get: () =>
          node.getAttribute("data-state") === "closed" ? "fadeOut" : "fadeIn",
      });
    }
    return style;
  });
  const { user, requests } = openAgent();
  await user.click(await button("Turn on"));
  const dialog = await screen.findByRole("dialog");
  const confirm = within(dialog).getByRole("button", { name: "Turn on" });
  fireEvent.click(confirm);
  expect(dialog).toHaveAttribute("data-state", "closed");
  expect(confirm).toBeInTheDocument();
  fireEvent.click(confirm);
  await act(async () => {});
  expect(
    requests.mock.calls
      .filter(([path, method]) => path === devicePath && method !== "GET")
      .map(([, method]) => method),
  ).toEqual(["POST"]);
});

it("verifies without exporting when older messages are unticked", async () => {
  const { user, steps, upload } = openAgent();
  await turnOn(user, false);
  expect(await button("Add older messages")).toBeEnabled();
  expect(steps).toEqual(["turn on", ["verify", "DEVICE", "fingerprint"]]);
  expect(upload).not.toHaveBeenCalled();
});

it("keeps the verified device on when an upload fails and retries older messages", async () => {
  const { user, host, upload } = openAgent();
  const detail =
    "Could not read the Matrix key export. Check the file and passphrase.";
  upload.mockResolvedValueOnce(json({ detail }, 409));
  await turnOn(user);
  expect(await screen.findByRole("alert")).toHaveTextContent(detail);
  expect(screen.getByText(/Its device is verified/)).toBeVisible();
  await user.click(await button("Add older messages"));
  expect(await screen.findByText("Older messages added.")).toHaveAttribute(
    "role",
    "status",
  );
  expect(host.verify).toHaveBeenCalledOnce();
  expect(upload).toHaveBeenCalledTimes(3);
});

it("says when there are no older room keys on this device", async () => {
  const { user, host, upload } = openAgent();
  host.exportRoomKeys.mockResolvedValueOnce([]);
  await turnOn(user);
  expect(
    await screen.findByText("This device has no keys for older messages."),
  ).toHaveAttribute("role", "status");
  expect(upload).not.toHaveBeenCalled();
});

it("aborts the upload and does not send more parts after leaving", async () => {
  const { user, upload, unmount } = openAgent();
  const firstPart = pending<Response>();
  upload.mockReturnValueOnce(firstPart.promise);
  await turnOn(user);
  expect(await screen.findByText("Adding older messages…")).toBeVisible();
  const signal = upload.mock.calls[0]?.[1];
  expect(signal?.aborted).toBe(false);
  unmount();
  expect(signal?.aborted).toBe(true);
  await act(async () => firstPart.resolve(json({ imported: 1 })));
  expect(upload).toHaveBeenCalledOnce();
});

it("does not send older keys when verification fails and offers Verify", async () => {
  const { user, host, steps } = openAgent();
  host.verify.mockRejectedValueOnce(
    new Error("The device could not be verified."),
  );
  await turnOn(user);
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "The device could not be verified.",
  );
  expect(await button("Verify")).toBeEnabled();
  expect(steps).toEqual(["turn on"]);
});

it("lets the client show its own setup instead of turning on", async () => {
  const { user, host, steps } = openAgent();
  host.prepare.mockResolvedValueOnce(false);
  await user.click(await button("Turn on"));
  expect(host.prepare).toHaveBeenCalledOnce();
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  expect(steps).toEqual([]);
});

it("resumes a half-finished device without automatically uploading keys", async () => {
  const { user, steps } = openAgent({ device: on });
  expect(await screen.findByText(/device isn’t verified yet/)).toBeVisible();
  await user.click(await button("Verify"));
  expect(await button("Add older messages")).toBeEnabled();
  expect(steps).toEqual([["verify", "DEVICE", "fingerprint"]]);
});

it("shows the sign-out conflict and refreshes to Off", async () => {
  const { user } = openAgent({ device: on });
  await user.click(await button("Turn off"));
  await user.click(
    within(await screen.findByRole("dialog")).getByRole("button", {
      name: "Turn off",
    }),
  );
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "The keys were deleted, but the device is still listed.",
  );
  expect(await button("Turn on")).toBeEnabled();
});

it("does not show the row to a non-owner", async () => {
  const { requests } = openAgent({ denied: true });
  await screen.findByText("Other tools");
  expect(requests).toHaveBeenCalledWith(
    devicePath,
    "GET",
    undefined,
    expect.any(AbortSignal),
  );
  expect(screen.queryByText("Encrypted rooms")).not.toBeInTheDocument();
});

it.each([
  { withoutHost: true },
  { listed: { ...agent, is_shared: true } },
  { listed: { ...agent, tools: [{ ...agent.tools[0], name: "notes" }] } },
])("does not request a device for an ineligible row (%o)", async (options) => {
  const { requests } = openAgent(options);
  await screen.findByText("Other tools");
  expect(requests).not.toHaveBeenCalledWith(
    devicePath,
    "GET",
    undefined,
    expect.any(AbortSignal),
  );
  expect(screen.queryByText("Encrypted rooms")).not.toBeInTheDocument();
});
