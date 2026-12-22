import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import egressPresets from "@/test/fixtures/egressPresets.json";
import {
  credentialService,
  expectNoAction,
  limitRules,
  oauthStatus,
  presetsReady,
  pressInDialog,
  rowAction,
  ruleSummaries,
  storedLimit,
} from "@/test/egressServiceTestKit";
import { mockOAuthBroadcast } from "@/test/oauthBroadcast";
import { ConnectionsHostContext } from "./connectionsHost";
import { EgressCredentialsPanel } from "./EgressCredentialsPanel";
import { popupConnections } from "./oauthPopup";
import type {
  AuthoredEgressService,
  EgressCredentialAgent,
  EgressCredentialService,
  EgressLogRecord,
} from "./types";

const service = credentialService();
const account = oauthStatus();
const agents: EgressCredentialAgent[] = [
  {
    agent_name: "personal",
    agent_display_name: "Personal Mind",
    shared: false,
    scope: "user_agent",
    scope_agents: [],
    managers: [],
    inactive_services: [],
    can_manage: true,
    services: [service],
  },
  {
    agent_name: "shared_dev",
    agent_display_name: "Shared Dev",
    shared: true,
    scope: "shared",
    scope_agents: [],
    managers: [],
    inactive_services: [],
    can_manage: false,
    services: [{ ...service, is_shared: true, can_manage: false }],
  },
  {
    agent_name: "bare",
    agent_display_name: "Bare Agent",
    shared: false,
    scope: "user_agent",
    scope_agents: [],
    managers: [],
    inactive_services: [],
    can_manage: true,
    services: [],
  },
];

const json = (value: unknown, status = 200) =>
  new Response(JSON.stringify(value), { status });

beforeEach(() => {
  vi.mocked(fetch).mockImplementation(async (input) => {
    if (String(input) === "/api/connections/egress") return json({ agents });
    throw new Error(`Unexpected request: ${String(input)}`);
  });
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const renderKeys = (agentName?: string) =>
  render(
    <ConnectionsHostContext value={popupConnections}>
      <EgressCredentialsPanel agentName={agentName} />
    </ConnectionsHostContext>,
  );

/** The page with every agent opened, as their rows start closed. */
async function renderPage() {
  renderKeys();
  for (const button of await screen.findAllByRole("button", {
    name: /^Expand /,
  }))
    fireEvent.click(button);
}

describe("egress credentials page", () => {
  it("renders one section per agent with its services", async () => {
    await renderPage();
    const personal = await screen.findByRole("region", {
      name: "Personal Mind",
    });
    expect(
      within(personal).getByRole("button", { name: "Set key for GitHub" }),
    ).toBeInTheDocument();
    const shared = screen.getByRole("region", { name: "Shared Dev" });
    expect(within(shared).getByText("Not set")).toBeInTheDocument();
    // Nobody who cannot manage the agent can change anything on it, but the log is theirs.
    expect(
      within(shared)
        .getAllByRole("button")
        .map((button) => button.textContent),
    ).toEqual(["Recent requests"]);
    expect(screen.getAllByRole("region")).toHaveLength(3);
    expect(
      within(screen.getByRole("region", { name: "Bare Agent" })).getByText(
        "No services are configured yet.",
      ),
    ).toBeInTheDocument();
  });

  it("lists the agents closed, with their type and how many keys and accounts are set", async () => {
    const limit = { ...service, name: "limit", restrict_only: true };
    vi.mocked(fetch).mockImplementation(async () => {
      return json({
        agents: [
          {
            ...agents[0],
            services: [
              { ...service, configured: true, key_configured: true },
              { ...service, name: "other" },
              limit,
            ],
          },
          agents[1],
          agents[2],
        ],
      });
    });
    renderKeys();
    const table = await screen.findByRole("table", { name: "Agents" });
    expect(
      within(table)
        .getAllByRole("row")
        .slice(1)
        .map((row) => {
          const [agent, keys] = within(row).getAllByRole("cell");
          const button = within(agent).getByRole("button");
          // The agent's type sits under its name and is read with its button.
          return [
            button.getAttribute("aria-label"),
            button.getAttribute("aria-describedby") &&
              document.getElementById(button.getAttribute("aria-describedby")!)
                ?.textContent,
            keys.textContent,
          ];
        }),
    ).toEqual([
      // A limit is neither a key nor an account.
      ["Expand Personal Mind", "Personal", "1 of 2 set"],
      ["Expand Shared Dev", "Shared", "0 of 1 set"],
      ["Expand Bare Agent", "Personal", "None"],
    ]);
    expect(screen.queryByRole("region")).toBeNull();
    expect(
      screen.getByRole("button", { name: "Expand Shared Dev" }),
    ).toHaveAccessibleDescription("Shared");
    fireEvent.click(
      screen.getByRole("button", { name: "Expand Personal Mind" }),
    );
    expect(
      screen.getByRole("region", { name: "Personal Mind" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Collapse Personal Mind" }),
    ).toHaveAttribute("aria-expanded", "true");
    fireEvent.click(
      screen.getByRole("button", { name: "Collapse Personal Mind" }),
    );
    expect(screen.queryByRole("region")).toBeNull();
  });

  it("opens and scrolls to the requested agent once the listing arrives", async () => {
    renderKeys("shared_dev");
    expect(
      await screen.findByRole("region", { name: "Shared Dev" }),
    ).toBeInTheDocument();
    expect(screen.getAllByRole("region")).toHaveLength(1);
    expect(vi.mocked(Element.prototype.scrollIntoView).mock.contexts).toEqual([
      document.getElementById("egress-agent-shared_dev"),
    ]);
  });

  it("explains when no agent is available", async () => {
    vi.mocked(fetch).mockImplementation(async () => json({ agents: [] }));
    renderKeys();
    expect(
      await screen.findByText(
        "None of the agents available to you use Agent Keys.",
      ),
    ).toBeInTheDocument();
  });

  it("shows an error when the listing cannot be loaded", async () => {
    vi.mocked(fetch).mockImplementation(async () => json({}, 500));
    renderKeys();
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not complete the request",
    );
  });

  it("reloads the listing after a key is saved", async () => {
    let configured = false;
    vi.mocked(fetch).mockImplementation(async (_input, options) => {
      if (options?.method === "PUT") {
        configured = true;
        return new Response(null, { status: 204 });
      }
      return json({
        agents: [
          {
            ...agents[0],
            services: [
              {
                ...service,
                configured,
                key_configured: configured,
                active_source: configured ? "key" : null,
              },
            ],
          },
        ],
      });
    });
    await renderPage();
    fireEvent.click(
      await screen.findByRole("button", { name: "Set key for GitHub" }),
    );
    fireEvent.change(screen.getByLabelText("GitHub API key"), {
      target: { value: "abc" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(async () =>
      expect(await rowAction("Replace key for GitHub")).toBeInTheDocument(),
    );
  });

  it("reloads the listing once a connected account is allowed and stopped for Agent Keys", async () => {
    let reuse = false;
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      if (String(input) === PRESETS) return json(egressPresets);
      if (String(input).endsWith("/oauth-reuse")) {
        reuse = options?.method === "PUT";
        return new Response(null, { status: 204 });
      }
      return json({
        agents: [
          {
            ...agents[0],
            services: [
              {
                ...service,
                configured: reuse,
                active_source: reuse ? "oauth" : null,
                oauth: {
                  ...account,
                  connected: true,
                  account_label: "octocat",
                  reuse_enabled: reuse,
                },
              },
            ],
          },
        ],
      });
    });
    await renderPage();
    expect(
      await screen.findByText("Connected for tools only"),
    ).toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("button", { name: "Let commands use GitHub" }),
    );
    await pressInDialog("Let commands use it");
    expect(
      await screen.findByText("Using connected account"),
    ).toBeInTheDocument();
    expect(
      vi
        .mocked(fetch)
        .mock.calls.filter(([input]) => String(input).endsWith("/oauth-reuse"))
        .map(([input, options]) => [String(input), options?.method]),
    ).toEqual([
      ["/api/connections/egress/agents/personal/github/oauth-reuse", "PUT"],
    ]);

    fireEvent.click(await rowAction("Stop using GitHub account for GitHub"));
    expect(
      await screen.findByText("Connected for tools only"),
    ).toBeInTheDocument();
  });

  it.each([true, false])("refreshes on broadcast (local=%s)", async (local) => {
    const broadcast = mockOAuthBroadcast();
    let connected = false;
    const popup = {
      closed: false,
      close: vi.fn(),
      location: { href: "about:blank" },
      document: document.implementation.createHTMLDocument(),
    };
    vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      const path = String(input);
      if (path === PRESETS) return json(egressPresets);
      if (path.endsWith("/connect"))
        return json({
          provider: "github",
          auth_url: "https://github.com/login/oauth/authorize",
          completion_origin: window.location.origin,
          flow_id: "github-flow",
        });
      if (path.endsWith("/disconnect")) {
        connected = false;
        return json({ status: "disconnected", provider: "github" });
      }
      expect(options?.method ?? "GET").toBe("GET");
      return json({
        agents: [
          {
            ...agents[0],
            services: [
              {
                ...service,
                configured: connected,
                active_source: connected ? "oauth" : null,
                oauth: {
                  ...account,
                  connected,
                  account_label: connected ? "octocat" : null,
                },
              },
            ],
          },
        ],
      });
    });
    await renderPage();
    if (local) {
      fireEvent.click(
        await screen.findByRole("button", {
          name: "Connect GitHub for Agent Keys for GitHub",
        }),
      );
      await waitFor(() =>
        expect(popup.location.href).toBe(
          "https://github.com/login/oauth/authorize",
        ),
      );
    }
    connected = true;
    act(() =>
      broadcast.send(
        "github",
        "connected",
        local ? "github-flow" : "other-flow",
      ),
    );
    expect(await screen.findByText("octocat")).toBeInTheDocument();
    expect(
      vi
        .mocked(fetch)
        .mock.calls.filter(
          ([input]) => String(input) === "/api/connections/egress",
        ),
    ).toHaveLength(2);

    fireEvent.click(await rowAction("Disconnect for GitHub"));
    await pressInDialog("Disconnect");
    expect(
      await screen.findByRole("button", {
        name: "Connect GitHub for Agent Keys for GitHub",
      }),
    ).toBeInTheDocument();
    expect(screen.queryByText("octocat")).toBeNull();
  });
});

const userService: EgressCredentialService = {
  ...service,
  name: "mine",
  display_name: "My API",
  description: "My own API",
  source: "user",
};
const configService: EgressCredentialService = {
  ...service,
  source: "config",
  rules: [{ host: "api.github.com", port: null, path_prefix: "/" }],
};

const SERVICES = "/api/connections/egress/agents/personal/services";
const KEYS = "/api/connections/egress/agents/personal";
const PRESETS = "/api/connections/egress/presets";

describe("egress services on the personal page", () => {
  let listing: EgressCredentialAgent[];
  let authored: Record<string, AuthoredEgressService>;
  let mutation: (
    method: string,
    path: string,
    body: unknown,
  ) => Response | Promise<Response>;
  let calls: { method: string; path: string; body: unknown }[];
  let presets: () => Response;

  beforeEach(() => {
    presets = () => json(egressPresets);
    listing = [
      {
        agent_name: "personal",
        agent_display_name: "Personal Mind",
        shared: false,
        scope: "user_agent",
        scope_agents: [],
        managers: [],
        inactive_services: [],
        can_manage: true,
        services: [configService, userService],
      },
    ];
    authored = { mine: { preset: "openai", restrict_to_rules: true } };
    mutation = () => new Response(null, { status: 204 });
    calls = [];
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      const path = String(input);
      const method = options?.method ?? "GET";
      const body = options?.body ? JSON.parse(String(options.body)) : undefined;
      calls.push({ method, path, body });
      if (path === "/api/connections/egress") return json({ agents: listing });
      if (path === PRESETS) return presets();
      if (method === "GET" && path.startsWith(`${SERVICES}/`))
        return json(authored[decodeURIComponent(path.split("/").pop() ?? "")]);
      if (path.startsWith(SERVICES) || path.startsWith(`${KEYS}/`))
        return mutation(method, path, body);
      throw new Error(`Unexpected request: ${method} ${path}`);
    });
  });

  const personal = () => screen.findByRole("region", { name: "Personal Mind" });
  const writes = () => calls.filter((call) => call.method !== "GET");
  const openAdd = async () => {
    fireEvent.click(
      within(await personal()).getByRole("button", {
        name: "Add service for Personal Mind",
      }),
    );
    await presetsReady();
  };
  const fill = (name: string, preset: string) => {
    fireEvent.change(screen.getByLabelText("Name"), {
      target: { value: name },
    });
    fireEvent.change(screen.getByLabelText("Preset"), {
      target: { value: preset },
    });
  };
  const trySaving = async () => {
    await openAdd();
    fill("x", "openai");
    fireEvent.click(screen.getByRole("button", { name: "Save service" }));
  };

  it("adds a service and reloads the listing", async () => {
    await renderPage();
    await openAdd();
    fill("gh", "github");
    listing[0].services = [
      ...listing[0].services,
      { ...userService, name: "gh", display_name: "GitHub work" },
    ];
    fireEvent.click(screen.getByRole("button", { name: "Save service" }));

    expect(await screen.findByLabelText("GitHub work")).toBeInTheDocument();
    expect(writes()).toEqual([
      { method: "PUT", path: `${SERVICES}/gh`, body: { preset: "github" } },
    ]);
    // The editor closes once the service is saved.
    expect(screen.queryByRole("form")).toBeNull();
    expect(
      calls.filter((call) => call.path === "/api/connections/egress"),
    ).toHaveLength(2);
  });

  it("adds a service only as a new one, so it never replaces another's key", async () => {
    const putHeaders = () =>
      vi
        .mocked(fetch)
        .mock.calls.filter(([, options]) => options?.method === "PUT")
        .map(([, options]) => options?.headers as Record<string, string>);
    await renderPage();
    await openAdd();
    fill("gh", "github");
    fireEvent.click(screen.getByRole("button", { name: "Save service" }));

    await waitFor(() => expect(putHeaders()).toHaveLength(1));
    expect(putHeaders()[0]).toMatchObject({ "If-None-Match": "*" });
  });

  it.each(["Add service", "Limit to repositories"])(
    "%s keeps its draft when an earlier Edit finishes",
    async (action) => {
      let finish: (response: Response) => void = () => {};
      const read = new Promise<Response>((resolve) => {
        finish = resolve;
      });
      const respond = vi.mocked(fetch).getMockImplementation()!;
      vi.mocked(fetch).mockImplementation((input, options) =>
        String(input) === `${SERVICES}/mine` && options?.method === "GET"
          ? read
          : respond(input, options),
      );
      await renderPage();
      fireEvent.click(await rowAction("Edit service for My API"));
      if (action === "Add service") await openAdd();
      else fireEvent.click(await rowAction("Limit to repositories for GitHub"));
      const form = await screen.findByRole("form", { name: action });
      const input = within(form).getByLabelText("Name");
      fireEvent.change(input, { target: { value: "draft" } });

      await act(async () => finish(json(authored.mine)));
      expect(input).toBeVisible();
      expect(input).toHaveValue("draft");
    },
  );

  it("keeps the editor and what is typed when the agent is closed and opened again", async () => {
    await renderPage();
    await openAdd();
    fill("gh", "github");
    fireEvent.click(
      screen.getByRole("button", { name: "Collapse Personal Mind" }),
    );
    expect(screen.queryByRole("region", { name: "Personal Mind" })).toBeNull();
    fireEvent.click(
      screen.getByRole("button", { name: "Expand Personal Mind" }),
    );
    expect(within(await personal()).getByLabelText("Name")).toHaveValue("gh");
  });

  it("finishes a save under way after the agent is closed", async () => {
    let finish: (response: Response) => void = () => {};
    mutation = () =>
      new Promise<Response>((done) => {
        finish = done;
      });
    await renderPage();
    await openAdd();
    fill("gh", "github");
    fireEvent.click(screen.getByRole("button", { name: "Save service" }));
    fireEvent.click(
      screen.getByRole("button", { name: "Collapse Personal Mind" }),
    );
    finish(new Response(null, { status: 204 }));
    // The saved service is read back, as when the agent stays open.
    await waitFor(() =>
      expect(
        calls.filter((call) => call.path === "/api/connections/egress"),
      ).toHaveLength(2),
    );
  });

  describe("with the key in the same step", () => {
    const fillOpenAi = (key: string) => {
      fill("ai", "openai");
      if (key)
        fireEvent.change(screen.getByLabelText("API key"), {
          target: { value: key },
        });
      fireEvent.click(screen.getByRole("button", { name: "Save service" }));
    };
    const loads = () =>
      calls.filter((call) => call.path === "/api/connections/egress").length;

    it("saves the service, then the key, then closes the editor", async () => {
      await renderPage();
      await openAdd();
      fillOpenAi("sk-secret");
      await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
      expect(writes()).toEqual([
        { method: "PUT", path: `${SERVICES}/ai`, body: { preset: "openai" } },
        { method: "PUT", path: `${KEYS}/ai`, body: { secret: "sk-secret" } },
      ]);
      // The page reloaded after each write, so the row shows the key.
      expect(loads()).toBe(3);
    });

    it("saves only the service when no key is typed", async () => {
      await renderPage();
      await openAdd();
      fillOpenAi("");
      await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
      expect(writes()).toEqual([
        { method: "PUT", path: `${SERVICES}/ai`, body: { preset: "openai" } },
      ]);
      expect(loads()).toBe(2);
    });

    it("never writes the key when the service is refused", async () => {
      mutation = () =>
        json({ detail: "service name 'ai' is already used" }, 409);
      await renderPage();
      await openAdd();
      fillOpenAi("sk-secret");
      expect(await screen.findByRole("alert")).toHaveTextContent(
        "service name 'ai' is already used",
      );
      expect(writes().map((write) => write.path)).toEqual([`${SERVICES}/ai`]);
      expect(screen.getByRole("form", { name: "Add service" })).toBeVisible();
    });

    it("says when only the key failed, and keeps the saved service open for a retry", async () => {
      let keyAttempts = 0;
      mutation = (_method, path) => {
        if (!path.startsWith(SERVICES) && keyAttempts++ === 0)
          return json({ detail: "The key vault is read-only" }, 409);
        return new Response(null, { status: 204 });
      };
      await renderPage();
      await openAdd();
      listing[0].services = [
        ...listing[0].services,
        { ...userService, name: "ai", display_name: "OpenAI" },
      ];
      fillOpenAi("sk-secret");
      expect(await screen.findByRole("alert")).toHaveTextContent(
        "The service was saved, but its key was not: The key vault is read-only.",
      );
      // The service is listed already, and the editor stays for the retry.
      expect(await screen.findByLabelText("OpenAI")).toBeInTheDocument();
      expect(screen.getByLabelText("Name")).toBeDisabled();
      expect(screen.getByLabelText("API key")).toHaveValue("sk-secret");

      fireEvent.click(screen.getByRole("button", { name: "Save service" }));
      await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
      // The service was not written twice.
      expect(writes().map((write) => write.path)).toEqual([
        `${SERVICES}/ai`,
        `${KEYS}/ai`,
        `${KEYS}/ai`,
      ]);
    });

    it("adds only once: a change saved after its own create replaces it, whatever the list says", async () => {
      let keyAttempts = 0;
      mutation = (_method, path) =>
        !path.startsWith(SERVICES) && keyAttempts++ === 0
          ? json({ detail: "The key vault is read-only" }, 409)
          : new Response(null, { status: 204 });
      const putHeaders = () =>
        vi
          .mocked(fetch)
          .mock.calls.filter(
            ([input, options]) =>
              options?.method === "PUT" && String(input).startsWith(SERVICES),
          )
          .map(
            ([, options]) =>
              (options?.headers as Record<string, string>)["If-None-Match"],
          );
      await renderPage();
      await openAdd();
      // The list has not caught up with this editor's own create.
      fillOpenAi("sk-secret");
      await screen.findByRole("alert");
      fireEvent.click(screen.getByRole("button", { name: "More options" }));
      fireEvent.change(screen.getByLabelText("Description"), {
        target: { value: "Changed" },
      });
      fireEvent.click(screen.getByRole("button", { name: "Save service" }));

      await waitFor(() => expect(putHeaders()).toHaveLength(2));
      expect(putHeaders()).toEqual(["*", undefined]);
    });

    it("remembers its own create when Keep editing answers another row's Edit", async () => {
      let keyAttempts = 0;
      mutation = (_method, path) =>
        !path.startsWith(SERVICES) && keyAttempts++ === 0
          ? json({ detail: "The key vault is read-only" }, 409)
          : new Response(null, { status: 204 });
      const putHeaders = () =>
        vi
          .mocked(fetch)
          .mock.calls.filter(
            ([input, options]) =>
              options?.method === "PUT" && String(input).startsWith(SERVICES),
          )
          .map(
            ([, options]) =>
              (options?.headers as Record<string, string>)["If-None-Match"],
          );
      await renderPage();
      await openAdd();
      fillOpenAi("sk-secret");
      await screen.findByText(/its key was not/);
      fireEvent.click(screen.getByRole("button", { name: "More options" }));
      fireEvent.change(screen.getByLabelText("Description"), {
        target: { value: "Changed" },
      });
      fireEvent.click(await rowAction("Edit service for My API"));
      fireEvent.click(screen.getByRole("button", { name: "Keep editing" }));
      fireEvent.click(screen.getByRole("button", { name: "Save service" }));

      await waitFor(() => expect(putHeaders()).toHaveLength(2));
      expect(putHeaders()).toEqual(["*", undefined]);
    });

    it("sets a key while editing a service", async () => {
      await renderPage();
      fireEvent.click(await rowAction("Edit service for My API"));
      await presetsReady();
      fireEvent.change(screen.getByLabelText("API key"), {
        target: { value: "sk-new" },
      });
      fireEvent.click(screen.getByRole("button", { name: "Save service" }));
      await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
      expect(writes().map((write) => write.path)).toEqual([
        `${SERVICES}/mine`,
        `${KEYS}/mine`,
      ]);
      expect(writes()[1].body).toEqual({ secret: "sk-new" });
    });
  });

  describe("the editor's notes", () => {
    it("warns about a placeholder an administrator's service also sets", async () => {
      listing[0].services = [
        {
          ...configService,
          placeholder_names: ["GH_TOKEN", "GITHUB_TOKEN"],
        },
        userService,
      ];
      await renderPage();
      await openAdd();
      fireEvent.click(screen.getByRole("button", { name: "More options" }));
      fireEvent.click(screen.getByRole("button", { name: "Add placeholder" }));
      fireEvent.change(screen.getByLabelText("Placeholder 1 name"), {
        target: { value: "GITHUB_TOKEN" },
      });
      expect(
        screen.getByText(
          "GITHUB_TOKEN is also set by GitHub from your administrator; when both are set, theirs is used.",
        ),
      ).toBeInTheDocument();
      fireEvent.change(screen.getByLabelText("Placeholder 1 name"), {
        target: { value: "MY_API_KEY" },
      });
      expect(
        screen.queryByText(/from your administrator; when both/),
      ).toBeNull();
    });

    it("does not count the user's own services as the administrator's", async () => {
      listing[0].services = [
        { ...userService, placeholder_names: ["GH_TOKEN"] },
      ];
      await renderPage();
      await openAdd();
      fireEvent.click(screen.getByRole("button", { name: "More options" }));
      fireEvent.click(screen.getByRole("button", { name: "Add placeholder" }));
      fireEvent.change(screen.getByLabelText("Placeholder 1 name"), {
        target: { value: "GH_TOKEN" },
      });
      expect(
        screen.queryByText(/from your administrator; when both/),
      ).toBeNull();
    });

    it("says only this agent uses a user_agent service", async () => {
      await renderPage();
      await openAdd();
      expect(
        screen.getByText(
          "Only your Personal Mind uses this service and its key.",
        ),
      ).toBeInTheDocument();
    });

    it("lists the agents that share a user's store", async () => {
      listing[0].scope = "user";
      listing[0].scope_agents = ["Personal Mind", "Research Mind"];
      await renderPage();
      await openAdd();
      expect(
        screen.getByText(
          "All your agents that share your personal workspace use this service and its key: Personal Mind, Research Mind.",
        ),
      ).toBeInTheDocument();
    });
  });

  it("refuses a name that is already listed before asking the server", async () => {
    await renderPage();
    await openAdd();
    fill("mine", "openai");
    fireEvent.click(screen.getByRole("button", { name: "Save service" }));
    expect(screen.getByLabelText("Name")).toHaveAccessibleDescription(
      /A service named mine already exists/,
    );
    expect(writes()).toEqual([]);
  });

  it("closes the editor on cancel", async () => {
    await renderPage();
    await openAdd();
    expect(
      screen.getByRole("form", { name: "Add service" }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("form")).toBeNull();
    expect(writes()).toEqual([]);
  });

  it("edits a user service from its authored form and keeps the name", async () => {
    await renderPage();
    fireEvent.click(await rowAction("Edit service for My API"));
    const form = await screen.findByRole("form", { name: "Edit mine" });
    expect(within(form).getByLabelText("Name")).toBeDisabled();
    expect(within(form).getByLabelText("Preset")).toHaveValue("openai");
    expect(
      within(form).getByLabelText("Refuse other paths on these hosts"),
    ).toBeChecked();
    fireEvent.change(within(form).getByLabelText("Display name"), {
      target: { value: "Renamed" },
    });
    fireEvent.click(within(form).getByRole("button", { name: "Save service" }));
    await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
    expect(writes()).toEqual([
      {
        method: "PUT",
        path: `${SERVICES}/mine`,
        body: {
          preset: "openai",
          display_name: "Renamed",
          restrict_to_rules: true,
        },
      },
    ]);
  });

  it("disables a service across its scope and enables it from the refreshed listing", async () => {
    const mine = { ...userService, configured: true, key_configured: true };
    listing[0].services = [configService, mine];
    listing[0].scope = "user";
    listing[0].scope_agents = ["Personal Mind", "Research Mind"];
    await renderPage();
    fireEvent.click(await rowAction("Disable service for My API"));
    const dialog = await screen.findByRole("dialog", {
      name: "Disable My API?",
    });
    expect(dialog).toHaveTextContent("Personal Mind, Research Mind");
    expect(dialog).toHaveTextContent("path limits");
    expect(dialog).toHaveTextContent("Other services may still apply");
    expect(dialog).toHaveTextContent("key and rules stay saved");
    expect(writes()).toEqual([]);

    listing[0].services = [configService];
    listing[0].inactive_services = [{ name: "mine", reason: "disabled" }];
    await pressInDialog("Disable service");
    const row = await screen.findByLabelText("Inactive service mine");
    expect(row).toHaveTextContent("Disabled");
    expect(screen.queryByLabelText("My API")).toBeNull();
    const path = `${SERVICES}/mine/enabled`;
    expect(writes()).toEqual([
      { method: "PUT", path, body: { enabled: false } },
    ]);

    listing[0].services = [configService, mine];
    listing[0].inactive_services = [];
    fireEvent.click(
      within(row).getByRole("button", { name: "Enable service mine" }),
    );
    expect(await screen.findByLabelText("My API")).toHaveTextContent(
      "Key saved",
    );
    expect(row).not.toBeInTheDocument();
    expect(writes()[1]).toEqual({
      method: "PUT",
      path,
      body: { enabled: true },
    });
  });

  it("keeps Disable off while editing the service or typing its key", async () => {
    await renderPage();
    fireEvent.click(await rowAction("Edit service for My API"));
    const form = await screen.findByRole("form", { name: "Edit mine" });
    fireEvent.change(within(form).getByLabelText("Display name"), {
      target: { value: "Unsaved" },
    });
    expect(await rowAction("Disable service for My API")).toHaveAttribute(
      "aria-disabled",
      "true",
    );
    fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
    fireEvent.click(within(form).getByRole("button", { name: "Cancel" }));
    fireEvent.click(screen.getByRole("button", { name: "Set key for My API" }));
    fireEvent.change(screen.getByLabelText("My API API key"), {
      target: { value: "unsaved" },
    });
    expect(await rowAction("Disable service for My API")).toHaveAttribute(
      "aria-disabled",
      "true",
    );
  });

  it("keeps a disabled service available for retry if enabling fails", async () => {
    listing[0].services = [];
    listing[0].inactive_services = [{ name: "mine", reason: "disabled" }];
    mutation = () => json({ detail: "Rules conflict" }, 409);
    await renderPage();
    const enable = await screen.findByRole("button", {
      name: "Enable service mine",
    });
    fireEvent.click(enable);
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Rules conflict",
    );
    expect(enable).toBeEnabled();
  });

  it("deletes a user service after confirmation", async () => {
    await renderPage();
    fireEvent.click(await rowAction("Delete service for My API"));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("deletes the service and its saved key");
    expect(writes()).toEqual([]);
    listing[0].services = [configService];
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(screen.queryByLabelText("My API")).toBeNull());
    expect(writes()).toEqual([
      { method: "DELETE", path: `${SERVICES}/mine`, body: undefined },
    ]);
  });

  it("deletes from inside the editor too", async () => {
    await renderPage();
    fireEvent.click(await rowAction("Edit service for My API"));
    await screen.findByRole("form", { name: "Edit mine" });
    listing[0].services = [configService];
    fireEvent.click(screen.getByRole("button", { name: "Delete service" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm delete" }));
    await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
    expect(writes().map((call) => call.method)).toEqual(["DELETE"]);
  });

  it("shows a failed delete on the row", async () => {
    mutation = () =>
      json({ detail: "Service is not a service of your own" }, 404);
    await renderPage();
    fireEvent.click(await rowAction("Delete service for My API"));
    await pressInDialog("Delete");
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "no longer available",
    );
    expect(screen.getByLabelText("My API")).toBeInTheDocument();
  });

  it("shows the administrator's services read-only, without a source label on the row", async () => {
    await renderPage();
    const row = await screen.findByLabelText("GitHub");
    expect(within(row).queryByText(/administrator/)).toBeNull();
    await expectNoAction(/Edit|Delete|Disable/, row);
    // The key can still be set on it, as before.
    expect(
      within(row).getByRole("button", { name: "Set key for GitHub" }),
    ).toBeInTheDocument();
    expect(
      within(screen.getByLabelText("My API")).queryByText(/administrator/),
    ).toBeNull();
  });

  it("offers Add service by the agent's own can_manage flag", async () => {
    listing = [
      {
        agent_name: "readonly",
        agent_display_name: "Read Only",
        shared: true,
        scope: "shared",
        scope_agents: [],
        managers: [],
        inactive_services: [],
        can_manage: false,
        services: [{ ...configService, is_shared: true, can_manage: false }],
      },
      {
        agent_name: "readonly_empty",
        agent_display_name: "Read Only Empty",
        shared: true,
        scope: "shared",
        scope_agents: [],
        managers: [],
        inactive_services: [],
        can_manage: false,
        services: [],
      },
      {
        agent_name: "managed",
        agent_display_name: "Managed",
        shared: true,
        scope: "shared",
        scope_agents: [],
        managers: [],
        inactive_services: [],
        can_manage: true,
        services: [{ ...userService, is_shared: true, can_manage: true }],
      },
      {
        agent_name: "empty",
        agent_display_name: "Empty",
        shared: false,
        scope: "user_agent",
        scope_agents: [],
        managers: [],
        inactive_services: [],
        can_manage: true,
        services: [],
      },
    ];
    await renderPage();
    const section = async (name: string) =>
      screen.findByRole("region", { name });
    expect(
      within(await section("Read Only")).queryByRole("button", {
        name: /Add service/,
      }),
    ).toBeNull();
    // An agent without services is told by its own flag, not guessed.
    expect(
      within(await section("Read Only Empty")).queryByRole("button", {
        name: /Add service/,
      }),
    ).toBeNull();
    const managed = await section("Managed");
    expect(
      within(managed).getByRole("button", { name: "Add service for Managed" }),
    ).toBeInTheDocument();
    expect(
      await rowAction("Edit service for My API", managed),
    ).toBeInTheDocument();
    // The agent's row says whether it is shared.
    const agentRow = (name: string) =>
      screen.getByRole("button", { name: `Collapse ${name}` }).closest("tr")!;
    expect(within(agentRow("Managed")).getByText("Shared")).toBeInTheDocument();
    expect(
      within(await section("Empty")).getByRole("button", {
        name: "Add service for Empty",
      }),
    ).toBeInTheDocument();
    expect(within(agentRow("Empty")).getByText("Personal")).toBeInTheDocument();
  });

  it("turns off account login for a service on a shared agent", async () => {
    listing = [
      {
        agent_name: "personal",
        agent_display_name: "Personal Mind",
        shared: true,
        scope: "shared",
        scope_agents: [],
        managers: [],
        inactive_services: [],
        can_manage: true,
        services: [{ ...userService, is_shared: true, can_manage: true }],
      },
    ];
    await renderPage();
    await openAdd();
    fill("gh", "github");
    fireEvent.click(screen.getByRole("button", { name: "Save service" }));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0].body).toEqual({
      preset: "github",
      oauth_provider: null,
    });
  });

  const limitToRepository = async () => {
    await openAdd();
    fill("limited", "github");
    fireEvent.change(screen.getByLabelText("GitHub repositories"), {
      target: { value: "o/r" },
    });
    fireEvent.click(
      screen.getByRole("button", { name: "Use these repositories" }),
    );
  };

  it("says a limit also limits the administrator's services on those hosts", async () => {
    listing[0].services = [
      {
        ...configService,
        rules: [
          { host: "api.github.com", port: null, path_prefix: "/" },
          { host: "github.com", port: null, path_prefix: "/" },
        ],
      },
    ];
    await renderPage();
    await limitToRepository();

    // The helper opened More options, where the restriction and its help are.
    expect(
      screen.getByLabelText("Refuse other paths on these hosts"),
    ).toBeChecked();
    expect(
      screen.getByText(
        /This also limits services from your administrator on these hosts, for this agent only\./,
      ),
    ).toBeInTheDocument();
    expect(screen.queryByRole("note")).toBeNull();
  });

  it.each<[Partial<EgressCredentialAgent>, string]>([
    [{}, "for this agent only."],
    [
      { scope: "user", scope_agents: ["Personal Mind", "Writer"] },
      "for all your agents that share your personal workspace.",
    ],
    [{ shared: true, scope: "shared" }, "for everyone using this agent."],
    [{ shared: true, scope: "unscoped" }, "for every agent without a scope."],
  ])(
    "tells whom the restriction reaches for the agent's scope (%j)",
    async (change, audience) => {
      listing[0] = { ...listing[0], ...change };
      await renderPage();
      await openAdd();
      fireEvent.click(screen.getByRole("button", { name: "More options" }));
      expect(
        screen
          .getByLabelText("Refuse other paths on these hosts")
          .closest("div"),
      ).toHaveTextContent(
        `This also limits services from your administrator on these hosts, ${audience}`,
      );
    },
  );

  it.each([
    [
      "shows a name conflict from the server",
      409,
      {
        detail:
          "service name 'x' is already used by a service your administrator configured",
      },
      "already used by a service your administrator configured",
    ],
    [
      "shows the size cap from the server",
      413,
      { detail: "A service can take at most 16 KiB" },
      "A service can take at most 16 KiB",
    ],
    [
      "shows a validation message sent as a string",
      422,
      { detail: "rules.0.host: host must not contain scheme" },
      "rules.0.host: host must not contain scheme",
    ],
    [
      "shows why the server refused a write",
      403,
      { detail: "Credential management is required" },
      "Credential management is required",
    ],
    [
      "falls back to a general message for a refusal without a reason",
      403,
      {},
      "You are not allowed to change the services of this agent.",
    ],
  ])("%s", async (_title, status, body, alert) => {
    mutation = () => json(body, status);
    await renderPage();
    await trySaving();
    expect(await screen.findByRole("alert")).toHaveTextContent(alert);
    // The editor stays open with the user's input.
    expect(screen.getByLabelText("Name")).toHaveValue("x");
  });

  it("shows a validation message sent as FastAPI's list without echoing the input", async () => {
    mutation = () =>
      json(
        {
          detail: [
            {
              type: "string_type",
              loc: ["body", "rules", 0, "host"],
              msg: "Input should be a valid string",
              input: "SECRET-INPUT",
            },
            { type: "missing", loc: ["body"], msg: "Field required" },
          ],
        },
        422,
      );
    await renderPage();
    await trySaving();
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(
      "rules.0.host: Input should be a valid string; Field required",
    );
    expect(alert).not.toHaveTextContent("SECRET-INPUT");
  });

  it("explains when a service to edit cannot be loaded", async () => {
    vi.mocked(fetch).mockImplementation(async (input) =>
      String(input) === "/api/connections/egress"
        ? json({ agents: listing })
        : json({ detail: "Service is not a service of your own" }, 404),
    );
    await renderPage();
    fireEvent.click(await rowAction("Edit service for My API"));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "no longer available",
    );
    expect(screen.queryByRole("form")).toBeNull();
  });
});

describe("presets and unsaved edits on the personal page", () => {
  let listing: EgressCredentialAgent[];
  let writeResponse: () => Response | Promise<Response>;
  let calls: { method: string; path: string }[];

  beforeEach(() => {
    listing = [
      {
        agent_name: "personal",
        agent_display_name: "Personal Mind",
        shared: false,
        scope: "user_agent",
        scope_agents: [],
        managers: [],
        inactive_services: [],
        can_manage: true,
        services: [
          { ...userService, name: "one", display_name: "One" },
          { ...userService, name: "two", display_name: "Two" },
        ],
      },
    ];
    writeResponse = () => new Response(null, { status: 204 });
    calls = [];
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      const path = String(input);
      const method = options?.method ?? "GET";
      calls.push({ method, path });
      if (path === "/api/connections/egress") return json({ agents: listing });
      if (path === PRESETS) return json(egressPresets);
      if (method === "GET") return json({ preset: "openai" });
      return writeResponse();
    });
  });

  const description = () => {
    const more = screen.getByRole("button", { name: "More options" });
    if (more.getAttribute("aria-expanded") === "false") fireEvent.click(more);
    return screen.getByLabelText("Description");
  };
  const edit = async (name: string) => {
    fireEvent.click(await rowAction(`Edit service for ${name}`));
    await screen.findByRole("form", { name: `Edit ${name.toLowerCase()}` });
    await presetsReady();
  };
  const presetRequests = () =>
    calls.filter((call) => call.path === PRESETS).length;

  it("fetches the presets from the personal API for the page and again when an editor opens", async () => {
    await renderPage();
    await rowAction("Edit service for One");
    expect(presetRequests()).toBe(1);

    await edit("One");
    expect(presetRequests()).toBe(2);
    expect(
      within(screen.getByLabelText("Preset"))
        .getAllByRole("option")
        .map((option) => option.textContent),
    ).toEqual(["Custom", ...egressPresets.presets.map((p) => p.display_name)]);
  });

  it("keeps Edit and Delete off while a save is running", async () => {
    let finish: (response: Response) => void = () => {};
    writeResponse = () =>
      new Promise<Response>((done) => {
        finish = done;
      });
    await renderPage();
    await edit("One");
    fireEvent.click(screen.getByRole("button", { name: "Save service" }));

    await waitFor(async () =>
      expect(await rowAction("Edit service for Two")).toHaveAttribute(
        "aria-disabled",
        "true",
      ),
    );
    expect(await rowAction("Delete service for One")).toHaveAttribute(
      "aria-disabled",
      "true",
    );
    expect(await rowAction("Delete service for Two")).toHaveAttribute(
      "aria-disabled",
      "true",
    );

    finish(new Response(null, { status: 204 }));
    await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
    expect(await rowAction("Edit service for Two")).not.toHaveAttribute(
      "aria-disabled",
    );
    // The write ran to the end: nothing started after it replaced or aborted it.
    expect(calls.filter((call) => call.method === "PUT")).toHaveLength(1);
  });

  it("asks before replacing an editor that has unsaved changes", async () => {
    await renderPage();
    await edit("One");
    fireEvent.change(description(), {
      target: { value: "typed but not saved" },
    });

    fireEvent.click(await rowAction("Edit service for Two"));
    expect(screen.getByRole("alert")).toHaveTextContent(
      "You have unsaved changes in the open editor.",
    );
    expect(screen.getByRole("form", { name: "Edit one" })).toBeInTheDocument();
    expect(calls.filter((call) => call.path.endsWith("/services/two"))).toEqual(
      [],
    );

    fireEvent.click(screen.getByRole("button", { name: "Keep editing" }));
    expect(screen.queryByText(/unsaved changes in the open editor/)).toBeNull();
    expect(description()).toHaveValue("typed but not saved");

    fireEvent.click(await rowAction("Edit service for Two"));
    fireEvent.click(screen.getByRole("button", { name: "Discard changes" }));
    expect(
      await screen.findByRole("form", { name: "Edit two" }),
    ).toBeInTheDocument();
    expect(description()).toHaveValue("");
    expect(screen.queryByText(/unsaved changes in the open editor/)).toBeNull();
  });

  it("scrolls the editor, and the notice before replacing it, into view from the row's menu", async () => {
    await renderPage();
    const scroll = vi.spyOn(Element.prototype, "scrollIntoView");
    await edit("One");
    expect(scroll.mock.contexts).toEqual([
      screen.getByRole("heading", { name: "Edit one" }),
    ]);
    expect(scroll).toHaveBeenLastCalledWith({ block: "nearest" });

    // Typing re-renders the editor without scrolling it again.
    fireEvent.change(description(), {
      target: { value: "typed but not saved" },
    });
    expect(scroll).toHaveBeenCalledTimes(1);

    fireEvent.click(await rowAction("Edit service for Two"));
    expect(scroll.mock.contexts).toEqual([
      screen.getByRole("heading", { name: "Edit one" }),
      screen.getByRole("alert"),
    ]);
  });

  it("keeps Edit off for the service whose editor is open", async () => {
    await renderPage();
    await edit("One");
    // Opening it again would only offer to throw away what is typed.
    expect(await rowAction("Edit service for One")).toHaveAttribute(
      "aria-disabled",
      "true",
    );
    expect(await rowAction("Edit service for Two")).not.toHaveAttribute(
      "aria-disabled",
    );
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(await rowAction("Edit service for One")).not.toHaveAttribute(
      "aria-disabled",
    );
  });

  it("drops the question about another service when the editor is cancelled", async () => {
    await renderPage();
    await edit("One");
    fireEvent.change(description(), {
      target: { value: "typed but not saved" },
    });
    fireEvent.click(await rowAction("Edit service for Two"));
    expect(
      screen.getByText(/unsaved changes in the open editor/),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("form")).toBeNull();
    expect(screen.queryByText(/unsaved changes in the open editor/)).toBeNull();

    // A later editor starts with no question waiting.
    await edit("Two");
    expect(screen.queryByText(/unsaved changes in the open editor/)).toBeNull();
  });

  it("drops the question about another service when the editor's service is deleted", async () => {
    await renderPage();
    await edit("One");
    fireEvent.change(description(), {
      target: { value: "typed but not saved" },
    });
    fireEvent.click(await rowAction("Edit service for Two"));
    listing[0].services = [listing[0].services[1]];
    fireEvent.click(screen.getByRole("button", { name: "Delete service" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm delete" }));
    await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
    expect(screen.queryByText(/unsaved changes in the open editor/)).toBeNull();
  });

  it("opens another service straight away when nothing was changed", async () => {
    await renderPage();
    await edit("One");
    fireEvent.click(await rowAction("Edit service for Two"));
    expect(
      await screen.findByRole("form", { name: "Edit two" }),
    ).toBeInTheDocument();
    expect(screen.queryByText(/unsaved changes in the open editor/)).toBeNull();
  });

  it("does not ask again once the changes are undone", async () => {
    await renderPage();
    await edit("One");
    const field = description();
    fireEvent.change(field, { target: { value: "x" } });
    fireEvent.change(field, { target: { value: "" } });
    fireEvent.click(await rowAction("Edit service for Two"));
    expect(
      await screen.findByRole("form", { name: "Edit two" }),
    ).toBeInTheDocument();
  });
});

describe("what deleting a service says about its scope", () => {
  const open = async (agent: Partial<EgressCredentialAgent>) => {
    vi.mocked(fetch).mockImplementation(async (input) => {
      if (String(input) === "/api/connections/egress")
        return json({
          agents: [
            {
              agent_name: "personal",
              agent_display_name: "Personal Mind",
              shared: false,
              scope: "user_agent",
              scope_agents: [],
              managers: [],
              can_manage: true,
              services: [userService],
              inactive_services: [],
              ...agent,
            },
          ],
        });
      throw new Error(`Unexpected request: ${String(input)}`);
    });
    await renderPage();
    fireEvent.click(await rowAction("Delete service for My API"));
    return (await screen.findByRole("dialog")).textContent;
  };

  it("says the agent alone loses access on a user_agent scope", async () => {
    expect(await open({})).toContain(
      "This deletes the service and its saved key. Your Personal Mind loses access through it.",
    );
  });

  it("names every agent that shares a user scope's workspace", async () => {
    expect(
      await open({
        scope: "user",
        scope_agents: ["Personal Mind", "Writer", "Scripter"],
      }),
    ).toContain(
      "This deletes the service and its saved key. All your agents that share your personal workspace lose access through it: Personal Mind, Writer, Scripter.",
    );
  });

  it.each([
    ["shared", "Everyone using Personal Mind loses access through it."],
    ["unscoped", "Every agent without a scope loses access through it."],
  ] as const)(
    "says who loses access on a %s scope",
    async (scope, consequence) => {
      const text = await open({
        shared: true,
        scope,
        scope_agents: [],
        managers: [],
        can_manage: true,
        services: [{ ...userService, is_shared: true }],
      });
      expect(text).toContain(
        `This deletes the service and its shared key. ${consequence}`,
      );
      expect(text).not.toContain("personal workspace");
    },
  );
});

describe("inactive services on the personal page", () => {
  const inactive = [
    { name: "taken", reason: "shadowed" as const },
    { name: "broken", reason: "invalid" as const },
  ];
  let listing: EgressCredentialAgent[];
  let remove: () => Response | Promise<Response>;
  let save: () => Response | Promise<Response>;
  let calls: { method: string; path: string }[];

  beforeEach(() => {
    listing = [
      {
        agent_name: "personal",
        agent_display_name: "Personal Mind",
        shared: false,
        scope: "user_agent",
        scope_agents: [],
        managers: [],
        can_manage: true,
        services: [configService, userService],
        inactive_services: inactive,
      },
    ];
    remove = () => new Response(null, { status: 204 });
    save = () => new Response(null, { status: 204 });
    calls = [];
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      const path = String(input);
      const method = options?.method ?? "GET";
      calls.push({ method, path });
      if (path === "/api/connections/egress") return json({ agents: listing });
      if (method === "DELETE") return remove();
      if (method === "PUT") return save();
      if (path === PRESETS) return json(egressPresets);
      if (path.includes("/services/")) return json({ preset: "openai" });
      throw new Error(`Unexpected request: ${method} ${path}`);
    });
  });

  const section = async () =>
    within(await screen.findByRole("rowgroup", { name: "Inactive services" }));
  const deletes = () => calls.filter((call) => call.method === "DELETE");

  it("lists each entry with its reason under the agent's services", async () => {
    await renderPage();
    const inactiveServices = await section();
    expect(inactiveServices.getByRole("heading")).toHaveTextContent("Inactive");
    const taken = inactiveServices.getByLabelText("Inactive service taken");
    expect(taken).toHaveTextContent(
      "your administrator provides a service with this name",
    );
    expect(taken).toHaveTextContent("Inactive");
    expect(
      inactiveServices.getByLabelText("Inactive service broken"),
    ).toHaveTextContent("no longer valid");
    // They are the agent's own entries: they sit inside its section, after its services.
    const agent = screen.getByRole("region", { name: "Personal Mind" });
    expect(agent).toContainElement(
      screen.getByRole("rowgroup", { name: "Inactive services" }),
    );
    expect(
      screen
        .getByRole("rowgroup", { name: "Inactive services" })
        .compareDocumentPosition(screen.getByLabelText("My API")) &
        Node.DOCUMENT_POSITION_PRECEDING,
    ).toBeTruthy();
  });

  it("shows nothing for an agent without inactive entries", async () => {
    listing[0].inactive_services = [];
    await renderPage();
    await screen.findByRole("region", { name: "Personal Mind" });
    expect(
      screen.queryByRole("rowgroup", { name: "Inactive services" }),
    ).toBeNull();
    expect(screen.queryByText("Inactive")).toBeNull();
  });

  it("deletes a shadowed entry after confirmation, saying the key stays", async () => {
    await renderPage();
    fireEvent.click(
      (await section()).getByRole("button", {
        name: "Delete inactive service taken",
      }),
    );
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("Delete inactive taken?");
    expect(dialog).toHaveTextContent(
      "The administrator's service with this name stays, and so does the key saved for it.",
    );
    expect(deletes()).toEqual([]);

    listing[0].inactive_services = [inactive[1]];
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }));
    await waitFor(() =>
      expect(screen.queryByLabelText("Inactive service taken")).toBeNull(),
    );
    expect(deletes()).toEqual([
      {
        method: "DELETE",
        path: "/api/connections/egress/agents/personal/services/taken",
      },
    ]);
    // The list is read again, and the other entry is still there.
    expect(
      calls.filter((call) => call.path === "/api/connections/egress"),
    ).toHaveLength(2);
    expect(
      screen.getByLabelText("Inactive service broken"),
    ).toBeInTheDocument();
  });

  it("deletes an invalid entry, saying its key goes too", async () => {
    await renderPage();
    fireEvent.click(
      (await section()).getByRole("button", {
        name: "Delete inactive service broken",
      }),
    );
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent(
      "removes the invalid entry and any key saved under its name",
    );
    listing[0].inactive_services = [inactive[0]];
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }));
    await waitFor(() =>
      expect(screen.queryByLabelText("Inactive service broken")).toBeNull(),
    );
    expect(deletes().map((call) => call.path)).toEqual([
      "/api/connections/egress/agents/personal/services/broken",
    ]);
  });

  it("does not delete when the confirmation is cancelled", async () => {
    await renderPage();
    fireEvent.click(
      (await section()).getByRole("button", {
        name: "Delete inactive service taken",
      }),
    );
    await pressInDialog("Cancel");
    expect(deletes()).toEqual([]);
    expect(screen.getByLabelText("Inactive service taken")).toBeInTheDocument();
  });

  it("shows why a delete failed and keeps the entry", async () => {
    remove = () =>
      json({ detail: "Service is not a service of your own" }, 404);
    await renderPage();
    fireEvent.click(
      (await section()).getByRole("button", {
        name: "Delete inactive service taken",
      }),
    );
    await pressInDialog("Delete");
    expect(
      await within(screen.getByLabelText("Inactive service taken")).findByRole(
        "alert",
      ),
    ).toHaveTextContent("no longer available");
    expect(
      screen.getByRole("button", { name: "Delete inactive service taken" }),
    ).toBeEnabled();
  });

  it("lists the entries without actions when the caller cannot manage the agent", async () => {
    listing = [
      {
        agent_name: "personal",
        agent_display_name: "Personal Mind",
        shared: true,
        scope: "shared",
        scope_agents: [],
        managers: [],
        can_manage: false,
        services: [{ ...configService, is_shared: true, can_manage: false }],
        inactive_services: [...inactive, { name: "mine", reason: "disabled" }],
      },
    ];
    await renderPage();
    const inactiveServices = await section();
    expect(
      inactiveServices.getByLabelText("Inactive service taken"),
    ).toBeInTheDocument();
    expect(inactiveServices.queryByRole("button")).toBeNull();
  });

  it("keeps Delete off while a service is being saved", async () => {
    let finish: (response: Response) => void = () => {};
    save = () =>
      new Promise<Response>((done) => {
        finish = done;
      });
    await renderPage();
    fireEvent.click(await rowAction("Edit service for My API"));
    await screen.findByRole("form", { name: "Edit mine" });
    await presetsReady();
    fireEvent.click(screen.getByRole("button", { name: "Save service" }));

    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Delete inactive service taken" }),
      ).toBeDisabled(),
    );
    finish(new Response(null, { status: 204 }));
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Delete inactive service taken" }),
      ).toBeEnabled(),
    );
  });
});

describe("recent requests on the personal page", () => {
  const record = (changes: Partial<EgressLogRecord> = {}): EgressLogRecord => ({
    at: "2026-10-09T10:30:00+00:00",
    kind: "request",
    agent_name: "personal",
    requester_id: "@bob:example.org",
    method: "POST",
    host: "api.github.com",
    path: "/repos/acme/app/issues",
    service: "github",
    status: 201,
    code: null,
    ...changes,
  });
  let logs: () => Response;

  beforeEach(() => {
    logs = () =>
      json({
        records: [
          record(),
          record({
            at: "2026-10-09T10:00:00+00:00",
            method: "GET",
            host: "example.com",
            path: "/",
            service: null,
            status: 403,
            kind: "denied",
            code: "path_not_allowed",
          }),
          record({ method: "CONNECT", path: "", status: 200, kind: "tunnel" }),
        ],
      });
    vi.mocked(fetch).mockImplementation(async (input) => {
      const path = String(input);
      if (path === "/api/connections/egress") return json({ agents });
      if (path.startsWith("/api/connections/egress/logs")) return logs();
      throw new Error(`Unexpected request: ${path}`);
    });
  });

  const logRequests = () =>
    vi
      .mocked(fetch)
      .mock.calls.map(([input]) => String(input))
      .filter((path) => path.startsWith("/api/connections/egress/logs"));
  const toggle = async (agentName = "Personal Mind") =>
    within(await screen.findByRole("region", { name: agentName })).getByRole(
      "button",
      {
        name: "Recent requests",
      },
    );

  const OWN_HEADING =
    "Your last 50 requests through this agent's sandbox, newest first. Only the method, host, and path are kept, never what was sent.";
  const columns = (table: HTMLElement) =>
    within(table)
      .getAllByRole("columnheader")
      .map((header) => header.textContent);
  const openLog = async () => {
    fireEvent.click(await toggle());
    return screen.findByRole("table", { name: "Recent requests for personal" });
  };
  /** Opens a log of count requests to site0 to siteN, one minute apart, newest first. */
  const openLogOf = async (count: number) => {
    logs = () =>
      json({
        records: Array.from({ length: count }, (_, index) =>
          record({
            at: new Date(
              Date.UTC(2026, 9, 9, 12, 0, 0) - index * 60_000,
            ).toISOString(),
            method: "GET",
            host: `site${index}.example.com`,
            path: "/",
            service: null,
            status: 200,
          }),
        ),
      });
    await renderPage();
    return openLog();
  };

  it("starts collapsed and does not load anything until it is opened", async () => {
    await renderPage();
    expect(await toggle()).toHaveAttribute("aria-expanded", "false");
    expect(
      screen.queryByRole("table", { name: /^Recent requests for / }),
    ).toBeNull();
    expect(logRequests()).toEqual([]);
  });

  it("loads the caller's 50 latest requests for that agent", async () => {
    await renderPage();
    const table = await openLog();
    expect(logRequests()).toEqual([
      "/api/connections/egress/logs?agent_name=personal&limit=50",
    ]);
    expect(screen.getByText(OWN_HEADING)).toBeInTheDocument();
    expect(columns(table)).toEqual([
      "Time",
      "Method",
      "Host",
      "Path",
      "Service",
      "Status",
    ]);
    const rows = within(table).getAllByRole("row");
    expect(rows).toHaveLength(4);
    const first = within(rows[1]).getAllByRole("cell");
    expect(first[0]).toHaveTextContent(
      new Date("2026-10-09T10:30:00+00:00").toLocaleString(),
    );
    expect(first.slice(1).map((cell) => cell.textContent)).toEqual([
      "POST",
      "api.github.com",
      "/repos/acme/app/issues",
      "github",
      "201",
    ]);
  });

  it("shows a refusal code, and dashes for a missing service or path", async () => {
    await renderPage();
    const rows = within(await openLog()).getAllByRole("row");
    const refused = within(rows[2]).getAllByRole("cell");
    expect(refused[4]).toHaveTextContent("-");
    expect(refused[5]).toHaveTextContent("403");
    expect(refused[5]).toHaveTextContent("path_not_allowed");
    const tunnel = within(rows[3]).getAllByRole("cell");
    expect(tunnel[3]).toHaveTextContent("-");
    expect(tunnel[5]).not.toHaveTextContent("refused");
  });

  it("calls a denied request refused when the API sends no code", async () => {
    logs = () => json({ records: [record({ kind: "denied", status: 403 })] });
    await renderPage();
    fireEvent.click(await toggle());
    expect(
      await screen.findByText("refused", { selector: "div" }),
    ).toBeInTheDocument();
  });

  it("collapses and opens again, loading fresh rows each time", async () => {
    await renderPage();
    const button = await toggle();
    fireEvent.click(button);
    await screen.findByRole("table", { name: /^Recent requests for / });
    expect(button).toHaveAttribute("aria-expanded", "true");
    fireEvent.click(button);
    expect(
      screen.queryByRole("table", { name: /^Recent requests for / }),
    ).toBeNull();
    expect(button).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(button);
    await screen.findByRole("table", { name: /^Recent requests for / });
    expect(logRequests()).toHaveLength(2);
  });

  it("refreshes on request", async () => {
    await renderPage();
    fireEvent.click(await toggle());
    await screen.findByRole("table", { name: /^Recent requests for / });
    logs = () => json({ records: [] });
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(
      await screen.findByText("No requests logged yet."),
    ).toBeInTheDocument();
    expect(logRequests()).toHaveLength(2);
  });

  it("keeps each agent's log separate", async () => {
    await renderPage();
    fireEvent.click(await toggle("Shared Dev"));
    await screen.findByRole("table", { name: /^Recent requests for / });
    expect(logRequests()).toEqual([
      "/api/connections/egress/logs?agent_name=shared_dev&limit=50",
    ]);
    expect(
      within(screen.getByRole("region", { name: "Personal Mind" })).queryByRole(
        "table",
        {
          name: /^Recent requests for /,
        },
      ),
    ).toBeNull();
  });

  it("keeps the caller's own view on a shared agent they do not manage", async () => {
    await renderPage();
    fireEvent.click(await toggle("Shared Dev"));
    const table = await screen.findByRole("table", {
      name: "Recent requests for shared_dev",
    });
    expect(screen.getByText(OWN_HEADING)).toBeInTheDocument();
    expect(columns(table)).toEqual([
      "Time",
      "Method",
      "Host",
      "Path",
      "Service",
      "Status",
    ]);
    expect(table.querySelector("caption")).toHaveTextContent(
      "Requests to sites without a service pass straight through; MindRoom sees only the host. Administrators and this agent's credential managers can also see these requests (method, host, and path). Only your own requests are shown.",
    );
    expect(screen.queryByText("@bob:example.org")).toBeNull();
  });

  it("shows the managers of a shared agent everyone's requests and who made each", async () => {
    const managed = agents.map((agent) =>
      agent.agent_name === "shared_dev"
        ? { ...agent, can_manage: true }
        : agent,
    );
    logs = () =>
      json({
        records: [
          record({
            agent_name: "shared_dev",
            requester_id: "@alice:example.org",
          }),
          record({
            agent_name: "shared_dev",
            at: "2026-10-09T10:00:00+00:00",
            requester_id: null,
          }),
        ],
      });
    vi.mocked(fetch).mockImplementation(async (input) => {
      const path = String(input);
      if (path === "/api/connections/egress") return json({ agents: managed });
      if (path.startsWith("/api/connections/egress/logs")) return logs();
      throw new Error(`Unexpected request: ${path}`);
    });
    await renderPage();
    fireEvent.click(await toggle("Shared Dev"));
    const table = await screen.findByRole("table", {
      name: "Recent requests for shared_dev",
    });
    expect(
      screen.getByText(
        "The last 50 requests through this agent's sandbox, from everyone who uses it, newest first. Only the method, host, and path are kept, never what was sent.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText(OWN_HEADING)).toBeNull();
    expect(columns(table)).toEqual([
      "Time",
      "User",
      "Method",
      "Host",
      "Path",
      "Service",
      "Status",
    ]);
    const rows = within(table).getAllByRole("row");
    expect(within(rows[1]).getAllByRole("cell")[1]).toHaveTextContent(
      "@alice:example.org",
    );
    expect(within(rows[1]).getAllByRole("cell")[2]).toHaveTextContent("POST");
    // A request with no requester, such as one from a scheduled task, says so with a dash.
    expect(within(rows[2]).getAllByRole("cell")[1]).toHaveTextContent("-");
    const caption = table.querySelector("caption");
    expect(caption).toHaveTextContent(
      "Requests to sites without a service pass straight through; MindRoom sees only the host. Administrators and this agent's credential managers can also see these requests (method, host, and path). Requests from everyone who uses this agent are shown.",
    );
    expect(caption).not.toHaveTextContent("Only your own requests are shown.");
  });

  it("shows why the log is unavailable", async () => {
    logs = () => json({ detail: "Egress broker is not running" }, 409);
    await renderPage();
    fireEvent.click(await toggle());
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Egress broker is not running",
    );
    expect(
      screen.queryByRole("table", { name: /^Recent requests for / }),
    ).toBeNull();
  });

  it("falls back to a general message for other failures", async () => {
    logs = () => json({ detail: "Egress logs are unavailable" }, 503);
    await renderPage();
    fireEvent.click(await toggle());
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not complete the request. Try again.",
    );
  });

  describe("wording and wrapping", () => {
    beforeEach(() => {
      logs = () =>
        json({
          records: [
            record({
              kind: "tunnel",
              method: "CONNECT",
              host: "example.com",
              path: "",
              service: null,
              status: 200,
            }),
            record({
              at: "2026-10-09T10:00:00+00:00",
              kind: "denied",
              method: "GET",
              host: "api.github.com",
              path: "/repos/a/b",
              status: 403,
              code: "credential_not_configured",
            }),
            record({
              at: "2026-10-09T09:00:00+00:00",
              kind: "denied",
              method: "CONNECT",
              host: "blocked.example",
              path: "",
              service: null,
              status: 403,
              code: "host_not_allowed",
            }),
          ],
        });
    });

    it("says a relayed CONNECT passed through with no key added", async () => {
      await renderPage();
      const rows = within(await openLog()).getAllByRole("row");
      expect(within(rows[1]).getAllByRole("cell")[4]).toHaveTextContent(
        "Passed through (no key added)",
      );
      // A refused CONNECT was not passed through, and a request with a service names it.
      expect(within(rows[2]).getAllByRole("cell")[4]).toHaveTextContent(
        "github",
      );
      expect(within(rows[3]).getAllByRole("cell")[4]).not.toHaveTextContent(
        "Passed through",
      );
    });

    it("explains in a caption that other sites pass straight through and that administrators can see the requests", async () => {
      await renderPage();
      const table = await openLog();
      const caption = table.querySelector("caption");
      expect(caption).toHaveTextContent(
        "Requests to sites without a service pass straight through; MindRoom sees only the host. Administrators can also see these requests (method, host, and path). Only your own requests are shown.",
      );
      // A personal agent has no credential managers.
      expect(caption).not.toHaveTextContent("credential managers");
    });

    it("lets a refusal code wrap after each underscore and never mid-word", async () => {
      await renderPage();
      const table = await openLog();
      const code = within(table)
        .getByText("credential_not_configured")
        .closest("div")!;
      expect(code.className).not.toContain("break-all");
      expect(code.textContent).toBe("credential_not_configured");
      expect(code.querySelectorAll("wbr")).toHaveLength(2);
      // The break opportunities sit right after the underscores.
      expect(code.innerHTML).toBe("credential_<wbr>not_<wbr>configured");
    });
  });

  it("keeps the chevron of Recent requests still for someone who prefers reduced motion", async () => {
    await renderPage();
    expect((await toggle()).querySelector("svg")).toHaveClass(
      "motion-reduce:transition-none",
    );
  });

  it("points Recent requests at its table only while the table is shown", async () => {
    await renderPage();
    const button = await toggle();
    expect(button).not.toHaveAttribute("aria-controls");
    fireEvent.click(button);
    expect(
      document.getElementById(button.getAttribute("aria-controls") ?? ""),
    ).not.toBeNull();
    fireEvent.click(button);
    expect(button).not.toHaveAttribute("aria-controls");
  });

  it("shows the newest ten and a Show all button with the count", async () => {
    const table = await openLogOf(25);
    expect(within(table).getAllByRole("row")).toHaveLength(11);
    expect(within(table).getByText("site0.example.com")).toBeVisible();
    expect(within(table).getByText("site9.example.com")).toBeVisible();
    expect(within(table).queryByText("site10.example.com")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Show all (25)" }));
    expect(within(table).getAllByRole("row")).toHaveLength(26);
    expect(within(table).getByText("site24.example.com")).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: "Show latest 10" }));
    expect(within(table).getAllByRole("row")).toHaveLength(11);
  });

  it("has no Show all button when there are ten or fewer", async () => {
    const table = await openLogOf(10);
    expect(within(table).getAllByRole("row")).toHaveLength(11);
    expect(screen.queryByRole("button", { name: /Show all/ })).toBeNull();
  });
});

it("warns about keys in responses in the Agent Keys explanation", async () => {
  await renderPage();
  const toggle = screen.getByText("How Agent Keys works", {
    selector: "summary",
  });
  const disclosure = toggle.closest("details")!;
  expect(disclosure).not.toHaveAttribute("open");
  fireEvent.click(toggle);
  expect(disclosure).toHaveAttribute("open");
  expect(
    within(disclosure).getByText(/A website can return a key in its response/),
  ).toBeVisible();
});

describe("rows grouped by who added them", () => {
  const config = (name: string, display: string): EgressCredentialService => ({
    ...service,
    name,
    display_name: display,
    source: "config",
  });
  const own = (name: string, display: string): EgressCredentialService => ({
    ...service,
    name,
    display_name: display,
    source: "user",
  });
  const agentOf = (
    changes: Partial<EgressCredentialAgent>,
  ): EgressCredentialAgent => ({
    ...agents[0],
    ...changes,
  });
  const show = async (listing: EgressCredentialAgent[]) => {
    vi.mocked(fetch).mockImplementation(async () => {
      return json({ agents: listing });
    });
    await renderPage();
  };
  const groupsOf = (region: HTMLElement) =>
    within(region)
      .getAllByRole("rowgroup", { name: /./ })
      .map((group) => [
        group.getAttribute("aria-label"),
        within(group)
          .getAllByRole("row")
          .flatMap((item) => item.getAttribute("aria-label") ?? []),
      ]);

  it("lists the administrator's services apart from the ones you added", async () => {
    await show([
      agentOf({
        services: [
          own("mine", "My API"),
          config("github", "GitHub"),
          config("openai", "OpenAI"),
        ],
      }),
    ]);
    const region = await screen.findByRole("region", { name: "Personal Mind" });
    expect(groupsOf(region)).toEqual([
      ["From your administrator", ["GitHub", "OpenAI"]],
      ["Added by you", ["My API"]],
    ]);
    expect(
      within(region).getByRole("heading", { name: "From your administrator" }),
    ).toBeVisible();
    expect(
      within(region).getByRole("heading", { name: "Added by you" }),
    ).toBeVisible();
    expect(
      within(region).queryByText("Added by your administrator"),
    ).toBeNull();
  });

  it("names the credential managers as the source on a shared agent", async () => {
    await show([
      agentOf({
        agent_name: "shared_dev",
        agent_display_name: "Shared Dev",
        shared: true,
        scope: "shared",
        managers: ["@bob:example.org"],
        services: [own("team", "Team API"), config("github", "GitHub")],
      }),
    ]);
    const region = await screen.findByRole("region", { name: "Shared Dev" });
    expect(groupsOf(region).map(([name]) => name)).toEqual([
      "From your administrator",
      "Added by its credential managers",
    ]);
  });

  it("shows only the groups that have rows", async () => {
    await show([agentOf({ services: [config("github", "GitHub")] })]);
    const region = await screen.findByRole("region", { name: "Personal Mind" });
    expect(groupsOf(region).map(([name]) => name)).toEqual([
      "From your administrator",
    ]);
  });

  it("keeps the agents in the order the API sends them", async () => {
    const listing = [
      agentOf({ agent_name: "z", agent_display_name: "Zed", services: [] }),
      agentOf({ agent_name: "a", agent_display_name: "Alpha", services: [] }),
      agentOf({ agent_name: "m", agent_display_name: "Mid", services: [] }),
    ];
    await show(listing);
    const names = () =>
      screen
        .getAllByRole("region")
        .map((region) => region.getAttribute("aria-labelledby"));
    await screen.findByRole("region", { name: "Zed" });
    expect(names()).toEqual([
      "egress-agent-z",
      "egress-agent-a",
      "egress-agent-m",
    ]);
  });
});

describe("who can change a shared agent's keys", () => {
  const shared = (
    changes: Partial<EgressCredentialAgent>,
  ): EgressCredentialAgent => ({
    ...agents[1],
    managers: ["@bob:example.org", "@carol:example.org"],
    ...changes,
  });
  const show = async (listing: EgressCredentialAgent[]) => {
    vi.mocked(fetch).mockImplementation(async () => json({ agents: listing }));
    await renderPage();
  };

  it("tells a non-manager which managers can", async () => {
    await show([shared({})]);
    const region = await screen.findByRole("region", { name: "Shared Dev" });
    expect(
      within(region).getByText(
        "Only @bob:example.org and @carol:example.org can change keys for this shared agent.",
      ),
    ).toBeVisible();
  });

  it("falls back to administrators when no manager is named", async () => {
    await show([shared({ managers: [] })]);
    expect(
      await screen.findByText(
        "Only administrators can change keys for this shared agent.",
      ),
    ).toBeVisible();
  });

  it("tells a manager they manage the keys, and that everyone shares them", async () => {
    await show([
      shared({
        can_manage: true,
        services: [{ ...agents[1].services[0], can_manage: true }],
      }),
    ]);
    expect(
      await screen.findByText(
        "You manage this shared agent's keys. Everyone who uses it shares them.",
      ),
    ).toBeVisible();
    expect(screen.queryByText(/Only .* can change keys/)).toBeNull();
  });

  it("says nothing of the sort on an agent that is only yours", async () => {
    await show([agents[0]]);
    await screen.findByRole("region", { name: "Personal Mind" });
    expect(screen.queryByText(/shared agent's keys/)).toBeNull();
    expect(screen.queryByText(/can change keys/)).toBeNull();
  });

  it("tells a viewer why their personal account is refused, by role", async () => {
    const refused = {
      ...service,
      is_shared: true,
      can_manage: false,
      oauth: {
        ...account,
        can_connect: false,
        unavailable_reason: "shared_sandbox" as const,
      },
    };
    await show([shared({ services: [refused] })]);
    expect(
      await screen.findByText(
        "Personal GitHub accounts can't be used by shared agents. Ask @bob:example.org and @carol:example.org to add a team API key.",
      ),
    ).toBeVisible();
    cleanup();
    await show([
      shared({
        can_manage: true,
        services: [{ ...refused, can_manage: true }],
      }),
    ]);
    expect(
      await screen.findByText(
        "Personal GitHub accounts can't be used by shared agents. Add a team API key instead.",
      ),
    ).toBeVisible();
  });

  it("asks before connecting a shared account and uses the agent's name", async () => {
    vi.spyOn(window, "open").mockReturnValue({
      closed: false,
      close: vi.fn(),
      location: { href: "about:blank" },
      document: document.implementation.createHTMLDocument(),
    } as unknown as Window);
    const google = {
      ...service,
      name: "gmail",
      display_name: "Gmail",
      is_shared: true,
      can_manage: true,
      oauth: { ...account, provider: "google", display_name: "Google" },
    };
    await show([shared({ can_manage: true, services: [google] })]);
    fireEvent.click(
      await screen.findByRole("button", {
        name: "Connect Google for Agent Keys for Gmail",
      }),
    );
    expect(
      within(
        await screen.findByRole("dialog", {
          name: "Connect a shared account?",
        }),
      ).getByText(
        "Everyone who uses Shared Dev will act as the Google account you pick. Use a team account, not your personal one.",
      ),
    ).toBeVisible();
    expect(
      vi
        .mocked(fetch)
        .mock.calls.filter(([input]) => String(input).endsWith("/connect")),
    ).toHaveLength(0);
  });
});

describe("limiting a GitHub service to repositories", () => {
  let listing: EgressCredentialAgent[];
  let calls: { method: string; path: string; body: unknown }[];
  const githubRules = [
    { host: "api.github.com", port: null, path_prefix: "/" },
    { host: "github.com", port: null, path_prefix: "/" },
  ];
  const limited = (
    name: string,
    repositories: string,
  ): EgressCredentialService => ({
    ...service,
    name,
    display_name: `GitHub (${repositories})`,
    description: `Limited to ${repositories}`,
    source: "user",
    restrict_only: true,
    rules: ruleSummaries(limitRules(repositories)),
  });
  const github = (): EgressCredentialService => ({
    ...service,
    source: "config",
    rules: githubRules,
  });
  // A GitHub service of the user's own that is not a limit.
  const mine = (): EgressCredentialService => ({
    ...service,
    name: "my-github",
    display_name: "My GitHub",
    source: "user",
    rules: githubRules,
  });
  const githubRow = () => screen.findByLabelText("GitHub");

  beforeEach(() => {
    calls = [];
    listing = [{ ...agents[0], services: [github()] }];
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      const path = String(input);
      const method = options?.method ?? "GET";
      calls.push({
        method,
        path,
        body: options?.body ? JSON.parse(String(options.body)) : undefined,
      });
      if (path === "/api/connections/egress") return json({ agents: listing });
      if (path === PRESETS) return json(egressPresets);
      if (path.startsWith(SERVICES)) {
        if (method === "GET") return json(storedLimit("a/b"));
        return new Response(null, { status: 204 });
      }
      throw new Error(`Unexpected request: ${method} ${path}`);
    });
  });
  const writes = () => calls.filter((call) => call.method !== "GET");

  it("opens a limit with the name github-limited, the repositories, and no key", async () => {
    await renderPage();
    fireEvent.click(await rowAction("Limit to repositories for GitHub"));
    const form = await screen.findByRole("form", {
      name: "Limit to repositories",
    });
    expect(within(form).getByLabelText("Name")).toHaveValue("github-limited");
    expect(within(form).getByLabelText("GitHub repositories")).toBeVisible();
    // It only limits paths: nothing to pick a preset, send, or key.
    for (const label of ["Preset", "Website", "API key", "Send the key as"])
      expect(within(form).queryByLabelText(label)).toBeNull();
    expect(
      within(form).queryByRole("button", { name: "More options" }),
    ).toBeNull();
    expect(
      within(form).getByText(
        "This also limits services from your administrator on these hosts, for this agent only.",
      ),
    ).toBeVisible();
    // The editor is open, so a second one is not started.
    expect(await rowAction("Limit to repositories for GitHub")).toHaveAttribute(
      "aria-disabled",
      "true",
    );
  });

  it("saves the limit as a restrict-only service and closes", async () => {
    await renderPage();
    fireEvent.click(await rowAction("Limit to repositories for GitHub"));
    fireEvent.change(await screen.findByLabelText("GitHub repositories"), {
      target: { value: "octocat/Hello-World" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save limit" }));

    await waitFor(() =>
      expect(
        screen.queryByRole("form", { name: "Limit to repositories" }),
      ).toBeNull(),
    );
    expect(writes()).toEqual([
      {
        method: "PUT",
        path: `${SERVICES}/github-limited`,
        body: {
          display_name: "GitHub (octocat/Hello-World)",
          description: "Limited to octocat/Hello-World",
          rules: limitRules("octocat/Hello-World"),
          restrict_to_rules: true,
          restrict_only: true,
        },
      },
    ]);
  });

  it("asks for a repository instead of saving a limit without one", async () => {
    await renderPage();
    fireEvent.click(await rowAction("Limit to repositories for GitHub"));
    fireEvent.click(await screen.findByRole("button", { name: "Save limit" }));
    expect(
      await screen.findByText(
        "Enter at least one repository, such as owner/repo",
      ),
    ).toBeVisible();
    expect(screen.getByLabelText("GitHub repositories")).toHaveFocus();
    expect(writes()).toEqual([]);
  });

  it("takes the next free name when github-limited is already there", async () => {
    // An earlier limit that was a service of its own with a key, so the row still offers one.
    listing[0].services.push({
      ...limited("github-limited", "a/b"),
      restrict_only: false,
    });
    await renderPage();
    fireEvent.click(await rowAction("Limit to repositories for GitHub"));
    expect(await screen.findByLabelText("Name")).toHaveValue(
      "github-limited-2",
    );
  });

  it("offers it only to someone who can manage the agent", async () => {
    listing[0] = {
      ...listing[0],
      can_manage: false,
      services: [{ ...github(), can_manage: false }],
    };
    await renderPage();
    await screen.findByRole("region", { name: "Personal Mind" });
    await expectNoAction(/Limit to repositories/);
  });

  it("shows the administrator's row as limited, with Change limit and Remove limit", async () => {
    listing[0].services.push(limited("github-limited", "basnijholt/agent-cli"));
    await renderPage();
    const row = await githubRow();
    expect(
      within(row).getByText("Limited to basnijholt/agent-cli"),
    ).toBeVisible();
    expect(await rowAction("Change limit for GitHub", row)).toBeVisible();
    expect(await rowAction("Remove limit for GitHub", row)).toBeVisible();
    // The limit replaces the offer to add another.
    await expectNoAction("Limit to repositories for GitHub", row);
  });

  // The broker lets a request past the user's limit when any of the user's
  // rules matches it, and the page compares hosts only, not paths or ports.
  const OVERLAP =
    "My GitHub also has rules on api.github.com and github.com. A request is allowed when any of this agent's own services allows it.";

  it.each<[string, EgressCredentialService["rules"]]>([
    ["every path", githubRules],
    [
      "only the limit's repository",
      ruleSummaries([
        { host: "api.github.com", path_prefix: "/repos/basnijholt/agent-cli" },
        { host: "github.com", path_prefix: "/basnijholt/agent-cli" },
      ]),
    ],
  ])(
    "notes another service of yours with rules on the limit's hosts on %s, without saying what the limit does",
    async (_case, rules) => {
      listing[0].services.push(
        limited("github-limited", "basnijholt/agent-cli"),
        {
          ...mine(),
          rules,
        },
      );
      await renderPage();
      const row = await githubRow();
      expect(
        within(row).getByText(`Limited to basnijholt/agent-cli. ${OVERLAP}`),
      ).toBeVisible();
      expect(within(row).queryByText(/has no effect/)).toBeNull();
    },
  );

  it("notes it in the limit's form too, after what the limit refuses", async () => {
    listing[0].services.push(mine());
    await renderPage();
    fireEvent.click(await rowAction("Limit to repositories for GitHub"));
    const form = await screen.findByRole("form", {
      name: "Limit to repositories",
    });
    expect(
      within(form).getByText(
        new RegExp(
          `are refused, and so are other API paths, such as /user or search\\. ${OVERLAP.replace(/\./g, "\\.")} Your key or connected account stays the same\\.`,
        ),
      ),
    ).toBeVisible();
    expect(within(form).queryByText(/has no effect/)).toBeNull();
  });

  it("lists the limit itself under what the user added, with its own Change and Remove", async () => {
    listing[0].services.push(limited("github-limited", "basnijholt/agent-cli"));
    await renderPage();
    const added = await screen.findByRole("rowgroup", { name: "Added by you" });
    const row = within(added).getByLabelText("GitHub (basnijholt/agent-cli)");
    expect(within(row).getByText("Limit only")).toBeVisible();
    expect(
      within(row).getByText(/^api\.github\.com, github\.com/),
    ).toBeVisible();
    // It has no key, account, or status to set.
    expect(within(row).queryByText("Not set")).toBeNull();
    await expectNoAction(/key/i, row);
    expect(
      await rowAction("Change limit for GitHub (basnijholt/agent-cli)", row),
    ).toBeVisible();
  });

  it("opens the limit in the editor with its repositories when Change limit is pressed", async () => {
    listing[0].services.push(limited("github-limited", "a/b"));
    await renderPage();
    fireEvent.click(
      await rowAction("Change limit for GitHub", await githubRow()),
    );
    const form = await screen.findByRole("form", { name: "Change limit" });
    expect(
      calls.some(
        (call) =>
          call.method === "GET" && call.path === `${SERVICES}/github-limited`,
      ),
    ).toBe(true);
    expect(within(form).getByLabelText("Name")).toHaveValue("github-limited");
    expect(within(form).getByLabelText("Name")).toBeDisabled();
    expect(within(form).getByLabelText("GitHub repositories")).toHaveValue(
      "a/b",
    );

    fireEvent.change(within(form).getByLabelText("GitHub repositories"), {
      target: { value: "a/b\nc/d" },
    });
    fireEvent.click(within(form).getByRole("button", { name: "Save limit" }));
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0]).toMatchObject({
      method: "PUT",
      path: `${SERVICES}/github-limited`,
      body: {
        // The labels the editor wrote follow the list.
        display_name: "GitHub (a/b, c/d)",
        description: "Limited to a/b, c/d",
        rules: limitRules("a/b\nc/d"),
        restrict_to_rules: true,
        restrict_only: true,
      },
    });
  });

  it("disables a limit without changing the administrator's service", async () => {
    listing[0].services.push(limited("github-limited", "a/b"));
    await renderPage();
    fireEvent.click(await rowAction("Disable service for GitHub (a/b)"));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("path limits");
    expect(dialog).toHaveTextContent("Personal Mind");
    listing[0].services = [github()];
    listing[0].inactive_services = [
      { name: "github-limited", reason: "disabled" },
    ];
    await pressInDialog("Disable service");
    await screen.findByRole("button", {
      name: "Enable service github-limited",
    });
    fireEvent.click(await rowAction("Limit to repositories for GitHub"));
    expect(await screen.findByLabelText("Name")).toHaveValue(
      "github-limited-2",
    );
    expect(writes()).toEqual([
      {
        method: "PUT",
        path: `${SERVICES}/github-limited/enabled`,
        body: { enabled: false },
      },
    ]);
  });

  it("removes the limit after asking, and nothing else", async () => {
    listing[0].services.push(limited("github-limited", "a/b"));
    await renderPage();
    fireEvent.click(
      await rowAction("Remove limit for GitHub", await githubRow()),
    );
    const dialog = await screen.findByRole("dialog", {
      name: "Remove the limit on GitHub?",
    });
    expect(
      within(dialog).getByText(
        "This removes the limit. Your Personal Mind can then reach every repository the key or connected account allows.",
      ),
    ).toBeVisible();
    expect(writes()).toEqual([]);
    listing[0].services = [github()];
    fireEvent.click(
      within(dialog).getByRole("button", { name: "Remove limit" }),
    );

    await waitFor(() =>
      expect(writes()).toEqual([
        {
          method: "DELETE",
          path: `${SERVICES}/github-limited`,
          body: undefined,
        },
      ]),
    );
    expect(await rowAction("Limit to repositories for GitHub")).toBeVisible();
    expect(screen.queryByText(/Limited to a\/b/)).toBeNull();
  });

  it("shows why a limit could not be removed and keeps it", async () => {
    listing[0].services.push(limited("github-limited", "a/b"));
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      const path = String(input);
      if (path === "/api/connections/egress") return json({ agents: listing });
      if (options?.method === "DELETE")
        return json({ detail: "Not allowed" }, 403);
      throw new Error(`Unexpected request: ${path}`);
    });
    await renderPage();
    fireEvent.click(
      await rowAction("Remove limit for GitHub", await githubRow()),
    );
    await pressInDialog("Remove limit");
    // The server says why, as it does for every change to a service.
    expect(await screen.findByRole("alert")).toHaveTextContent("Not allowed");
    expect(within(await githubRow()).getByText("Limited to a/b")).toBeVisible();
  });

  it("says a limit that allows GraphQL reaches every repository through it", async () => {
    const withGraphql = limited("github-limited", "a/b");
    withGraphql.rules = [
      ...(withGraphql.rules ?? []),
      { host: "api.github.com", port: null, path_prefix: "/graphql" },
    ];
    listing[0].services.push(withGraphql);
    await renderPage();
    const caveat =
      "Limited to a/b (plus GraphQL, which reaches every repository the key can reach)";
    expect(within(await githubRow()).getByText(caveat)).toBeVisible();
  });

  it("turns every Change and Remove for a limit off while it is being removed, in both rows that show it", async () => {
    listing[0].services.push(limited("github-limited", "a/b"));
    let release: () => void = () => undefined;
    const base = vi.mocked(fetch).getMockImplementation()!;
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      if (options?.method === "DELETE")
        await new Promise<void>((resolve) => {
          release = resolve;
        });
      return base(input, options);
    });
    await renderPage();
    fireEvent.click(
      await rowAction("Remove limit for GitHub", await githubRow()),
    );
    await pressInDialog("Remove limit");
    // The row it was removed from says so, and the limit's own row turns its actions off.
    expect(within(await githubRow()).getByRole("status")).toHaveTextContent(
      "Removing…",
    );
    for (const name of [
      "Change limit for GitHub (a/b)",
      "Remove limit for GitHub (a/b)",
    ])
      expect(await rowAction(name)).toHaveAttribute("aria-disabled", "true");
    release();
    await waitFor(() => expect(writes()).toHaveLength(1));
  });
});

describe("who uses a personal agent's keys", () => {
  const show = async (changes: Partial<EgressCredentialAgent>) => {
    vi.mocked(fetch).mockImplementation(async () => {
      return json({ agents: [{ ...agents[0], ...changes }] });
    });
    await renderPage();
    return screen.findByRole("region", { name: "Personal Mind" });
  };

  it("says that only you use the keys of a user_agent agent, always", async () => {
    const card = await show({ scope: "user_agent" });
    expect(
      within(card).getByText("Only you use this agent's keys."),
    ).toBeVisible();
  });

  it("says the keys of a user agent are shared by all your agents in your workspace", async () => {
    const card = await show({
      scope: "user",
      scope_agents: ["Personal Mind", "Notes"],
    });
    expect(
      within(card).getByText(
        "Shared by all your agents in your personal workspace.",
      ),
    ).toBeVisible();
    expect(within(card).queryByText(/Only you use/)).toBeNull();
  });

  it("names the managers of a shared agent instead", async () => {
    const card = await show({
      scope: "shared",
      shared: true,
      can_manage: false,
      managers: ["@alice:example.org"],
    });
    expect(
      within(card).getByText(
        "Only @alice:example.org can change keys for this shared agent.",
      ),
    ).toBeVisible();
    expect(within(card).queryByText(/Only you use/)).toBeNull();
    expect(within(card).queryByText(/Shared by all your agents/)).toBeNull();
  });
});

describe("adding another account", () => {
  // The administrator's Gmail, signed in with the account the agent's tools use.
  const gmail: EgressCredentialService = {
    ...service,
    name: "google_gmail",
    display_name: "Gmail",
    description: "Gmail API",
    rules: [
      { host: "gmail.googleapis.com", port: null, path_prefix: "/" },
      { host: "www.googleapis.com", port: null, path_prefix: "/gmail/" },
    ],
    read_only_supported: true,
    configured: true,
    active_source: "oauth",
    oauth: {
      ...account,
      provider: "google_gmail",
      display_name: "Gmail",
      connected: true,
      account_label: "alex@example.com",
      reuse_access: "read",
    },
  };
  const github = { ...service, oauth: account };
  // The new service as the listing sends it once saved, before its account is connected.
  const ownGmail: EgressCredentialService = {
    ...gmail,
    name: "google_gmail-2",
    source: "user",
    separate_account: true,
    configured: false,
    active_source: null,
    oauth: {
      ...gmail.oauth!,
      connected: false,
      account_label: null,
      reuse_enabled: false,
      reuse_access: null,
    },
  };
  const OWN = `${SERVICES}/google_gmail-2`;
  const OWN_ACCOUNT = `${KEYS}/google_gmail-2`;
  let listing: EgressCredentialAgent[];
  let calls: { method: string; path: string; body: unknown }[];
  let savePut: (
    path: string,
    headers?: HeadersInit,
    signal?: AbortSignal | null,
  ) => Response | Promise<Response>;

  const writes = () => calls.filter((call) => call.method !== "GET");
  // The new service has no display name, so its row is Gmail too; only the administrator's has the link.
  const link = async () => {
    const [only, ...others] = await screen.findAllByRole("button", {
      name: "Add another Gmail account for Gmail",
    });
    expect(others).toEqual([]);
    expect(only).toHaveTextContent(/^Add another Gmail account$/);
    return only;
  };

  beforeEach(() => {
    calls = [];
    listing = [{ ...agents[0], services: [gmail, github] }];
    // The new row is not the last one of its group.
    savePut = () => {
      listing = [
        {
          ...agents[0],
          services: [gmail, ownGmail, { ...userService, name: "zz" }, github],
        },
      ];
      return new Response(null, { status: 204 });
    };
    vi.spyOn(window, "open").mockReturnValue({
      closed: false,
      close: vi.fn(),
      location: { href: "about:blank" },
      document: document.implementation.createHTMLDocument(),
    } as unknown as Window);
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      const path = String(input);
      const method = options?.method ?? "GET";
      calls.push({
        method,
        path,
        body: options?.body ? JSON.parse(String(options.body)) : undefined,
      });
      if (path === "/api/connections/egress") return json({ agents: listing });
      if (path === PRESETS) return json(egressPresets);
      if (method === "PUT" && path.startsWith(`${SERVICES}/`))
        return savePut(path, options?.headers, options?.signal);
      if (method === "PUT" && path === `${OWN_ACCOUNT}/oauth-reuse`)
        return new Response(null, { status: 204 });
      if (method === "POST" && path === `${OWN_ACCOUNT}/connect`)
        return json({
          provider: "google_gmail",
          auth_url: "https://accounts.example.com/authorize",
          completion_origin: "https://portal.example.com",
        });
      if (method === "PUT" && path === `${KEYS}/github`)
        return new Response(null, { status: 204 });
      throw new Error(`Unexpected request: ${method} ${path}`);
    });
  });

  /** The open allow dialog of the new row, starting on Read only; Continue allows the account to read and signs in. */
  async function expectSignInDialog() {
    const dialog = await screen.findByRole("dialog");
    // The new service's own account, not the tools' one.
    expect(dialog).toHaveAccessibleName("Sign in to another Gmail account?");
    expect(
      within(dialog).getByRole("radio", { name: "Read only" }),
    ).toBeChecked();
    await pressInDialog("Continue");
    await waitFor(() =>
      expect(writes().slice(1)).toEqual([
        {
          method: "PUT",
          path: `${OWN_ACCOUNT}/oauth-reuse`,
          body: { acknowledge_approval_bypass: true, access: "read" },
        },
        { method: "POST", path: `${OWN_ACCOUNT}/connect`, body: {} },
      ]),
    );
  }

  it("the row link adds the account and opens its dialog", async () => {
    await renderPage();
    await expectNoAction("Add another account for Gmail");
    fireEvent.click(await link());
    await expectSignInDialog();
    expect(writes()[0]).toEqual({
      method: "PUT",
      path: OWN,
      body: { preset: "google_gmail", oauth_separate_account: true },
    });
    expect(screen.queryByRole("form", { name: "Add service" })).toBeNull();
  });

  it("reports a stale name collision and uses a fresh name on retry", async () => {
    const replace = savePut;
    savePut = (path, headers) => {
      if (new Headers(headers).get("If-None-Match") !== "*")
        return replace(path, headers);
      if (path === OWN)
        return json(
          { detail: "You already have a service with this name" },
          412,
        );
      listing[0].services.push({ ...ownGmail, name: "google_gmail-3" });
      return new Response(null, { status: 204 });
    };
    await renderPage();
    const addAccount = await link();
    listing[0].services.push({ ...userService, name: ownGmail.name });
    await act(async () => fireEvent.click(addAccount));

    expect(screen.queryByRole("alert")).toHaveTextContent(
      "You already have a service with this name",
    );
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(writes().map(({ path }) => path)).toEqual([OWN]);

    await act(async () => fireEvent.click(await link()));
    expect(writes().map(({ path }) => path)).toEqual([
      OWN,
      `${SERVICES}/google_gmail-3`,
    ]);
    expect(await screen.findByRole("dialog")).toHaveAccessibleName(
      "Sign in to another Gmail account?",
    );
  });

  it("Save and sign in opens the new row's allow dialog", async () => {
    await renderPage();
    fireEvent.click(
      await screen.findByRole("button", {
        name: "Add service for Personal Mind",
      }),
    );
    const form = await screen.findByRole("form", { name: "Add service" });
    await presetsReady();
    fireEvent.change(within(form).getByLabelText("Preset"), {
      target: { value: "google_gmail" },
    });
    expect(within(form).getByLabelText("Another Gmail account")).toBeChecked();
    fireEvent.click(
      within(form).getByRole("button", { name: "Save and sign in" }),
    );
    await expectSignInDialog();
    expect(writes()[0]).toEqual({
      method: "PUT",
      path: OWN,
      body: { preset: "google_gmail", oauth_separate_account: true },
    });
    expect(screen.queryByRole("form", { name: "Add service" })).toBeNull();
  });

  it("signs in after Save and sign in even when the page could not load the presets", async () => {
    // The page's own presets request fails; the editor's, made when it opens, succeeds.
    const answer = vi.mocked(fetch).getMockImplementation()!;
    let presetRequests = 0;
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      if (String(input) !== PRESETS) return answer(input, options);
      presetRequests += 1;
      return presetRequests === 1
        ? json({ detail: "Unavailable" }, 503)
        : json(egressPresets);
    });
    await renderPage();
    await waitFor(() => expect(presetRequests).toBe(1));
    fireEvent.click(
      await screen.findByRole("button", {
        name: "Add service for Personal Mind",
      }),
    );
    const form = await screen.findByRole("form", { name: "Add service" });
    await presetsReady();
    fireEvent.change(within(form).getByLabelText("Preset"), {
      target: { value: "google_gmail" },
    });
    fireEvent.click(
      within(form).getByRole("button", { name: "Save and sign in" }),
    );
    expect(await screen.findByRole("dialog")).toHaveAccessibleName(
      "Sign in to another Gmail account?",
    );
  });

  it("the dialog opens once", async () => {
    await renderPage();
    fireEvent.click(await link());
    await screen.findByRole("dialog");
    await pressInDialog("Cancel");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    // Another change reloads the listing; the new row keeps its Connect button and asks nothing.
    fireEvent.click(await rowAction("Use an API key instead for GitHub"));
    fireEvent.change(screen.getByLabelText("GitHub API key"), {
      target: { value: "ghp_x" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() =>
      expect(
        calls.filter((call) => call.path === "/api/connections/egress"),
      ).toHaveLength(3),
    );
    expect(
      await screen.findByRole("button", {
        name: "Connect Gmail for Agent Keys for Gmail",
      }),
    ).toBeVisible();
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("a new row that cannot connect asks nothing", async () => {
    savePut = () => {
      listing = [
        {
          ...agents[0],
          services: [
            gmail,
            {
              ...ownGmail,
              oauth: { ...ownGmail.oauth!, reset_required: true },
            },
          ],
        },
      ];
      return new Response(null, { status: 204 });
    };
    await renderPage();
    fireEvent.click(await link());
    expect(
      await screen.findByRole("button", {
        name: "Reset connection for Gmail",
      }),
    ).toBeVisible();
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("names each row's link after its row", async () => {
    listing = [
      {
        ...agents[0],
        services: [
          gmail,
          {
            ...gmail,
            name: "my_gmail",
            display_name: "My Gmail",
            source: "user",
          },
        ],
      },
    ];
    await renderPage();
    for (const name of ["Gmail", "My Gmail"])
      expect(
        within(await screen.findByRole("row", { name })).getByRole("button", {
          name: `Add another Gmail account for ${name}`,
        }),
      ).toBeVisible();
  });

  it("shows the link only on a row with a connected account", async () => {
    listing = [
      {
        ...agents[0],
        services: [{ ...gmail, oauth: { ...gmail.oauth!, connected: false } }],
      },
    ];
    await renderPage();
    await screen.findByRole("row", { name: "Gmail" });
    expect(screen.queryByRole("button", { name: /^Add another / })).toBeNull();
  });

  it("signs in after an own account moves to another login, once the listing shows the new one", async () => {
    // The own Gmail account is connected; the edit moves the service to Calendar, which has none yet.
    const connectedOwn: EgressCredentialService = {
      ...ownGmail,
      configured: true,
      active_source: "oauth",
      oauth: {
        ...ownGmail.oauth!,
        connected: true,
        account_label: "team@example.com",
        reuse_enabled: true,
        reuse_access: "read",
      },
    };
    const ownCalendar: EgressCredentialService = {
      ...ownGmail,
      display_name: "Google Calendar",
      rules: [
        { host: "www.googleapis.com", port: null, path_prefix: "/calendar/" },
      ],
      oauth: {
        ...ownGmail.oauth!,
        provider: "google_calendar",
        display_name: "Google Calendar",
      },
    };
    listing = [{ ...agents[0], services: [gmail, connectedOwn] }];
    let release = () => {};
    let held = false;
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      const path = String(input);
      const method = options?.method ?? "GET";
      calls.push({
        method,
        path,
        body: options?.body ? JSON.parse(String(options.body)) : undefined,
      });
      if (path === PRESETS) return json(egressPresets);
      if (path === "/api/connections/egress") {
        // The reload after the save comes late, so the old row shows meanwhile.
        if (held)
          await new Promise<void>((resolve) => {
            release = resolve;
          });
        return json({ agents: listing });
      }
      if (method === "GET" && path === OWN)
        return json({ preset: "google_gmail", oauth_separate_account: true });
      if (method === "PUT" && path === OWN) {
        listing = [{ ...agents[0], services: [gmail, ownCalendar] }];
        held = true;
        return new Response(null, { status: 204 });
      }
      throw new Error(`Unexpected request: ${method} ${path}`);
    });
    await renderPage();
    const own = (await screen.findAllByRole("row", { name: "Gmail" }))[1];
    fireEvent.click(await rowAction("Edit service for Gmail", own));
    const form = await screen.findByRole("form", {
      name: "Edit google_gmail-2",
    });
    await presetsReady();
    fireEvent.change(within(form).getByLabelText("Preset"), {
      target: { value: "google_calendar" },
    });
    fireEvent.click(
      within(form).getByRole("button", { name: "Save and sign in" }),
    );
    await waitFor(() =>
      expect(
        screen.queryByRole("form", { name: "Edit google_gmail-2" }),
      ).toBeNull(),
    );
    // The old row, still connected to the Gmail account, asks nothing.
    expect(screen.queryByRole("dialog")).toBeNull();
    release();
    expect(await screen.findByRole("dialog")).toHaveAccessibleName(
      "Sign in to another Google Calendar account?",
    );
    expect(screen.getAllByRole("dialog")).toHaveLength(1);
    expect(writes()).toEqual([
      {
        method: "PUT",
        path: OWN,
        body: { preset: "google_calendar", oauth_separate_account: true },
      },
    ]);
  });

  it("own-account rows show no link", async () => {
    listing = [{ ...agents[0], services: [gmail, ownGmail] }];
    await renderPage();
    const [administrators, own] = screen.getAllByRole("row", { name: "Gmail" });
    expect(
      within(administrators).getByRole("button", {
        name: "Add another Gmail account for Gmail",
      }),
    ).toBeVisible();
    expect(
      within(own).queryByRole("button", { name: /^Add another / }),
    ).toBeNull();
    await expectNoAction(/^Add another account for /);
    // A row whose own account is not connected yet asks nothing on its own.
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("the link is disabled while a write runs", async () => {
    let finish = () => {};
    savePut = () =>
      new Promise<Response>((resolve) => {
        finish = () => resolve(new Response(null, { status: 204 }));
      });
    await renderPage();
    const button = await link();
    fireEvent.click(button);
    fireEvent.click(button);
    expect(button).toBeDisabled();
    expect(writes()).toHaveLength(1);
    finish();
    await waitFor(() => expect(button).toBeEnabled());
  });

  it("does not reload Agent Keys after leaving during an account add", async () => {
    let writeSignal: AbortSignal | null | undefined;
    savePut = (_path, _headers, signal) => {
      writeSignal = signal;
      return new Promise<Response>((_, reject) => {
        signal?.addEventListener("abort", () => reject(signal.reason), {
          once: true,
        });
      });
    };
    await renderPage();
    fireEvent.click(await link());
    expect(writes()).toHaveLength(1);

    await act(async () => cleanup());
    expect(writeSignal?.aborted).toBe(true);
    expect(
      calls.filter(({ path }) => path === "/api/connections/egress"),
    ).toHaveLength(1);
  });

  it("a failed save shows the error and opens nothing", async () => {
    savePut = () => json({ detail: "Too many services for this agent." }, 422);
    await renderPage();
    fireEvent.click(await link());
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Too many services for this agent.",
    );
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(writes()).toHaveLength(1);
  });

  it("picks the next free name", async () => {
    listing = [
      {
        ...agents[0],
        services: [gmail, ownGmail, { ...ownGmail, name: "google_gmail-3" }],
        inactive_services: [{ name: "google_gmail-4", reason: "invalid" }],
      },
    ];
    savePut = () => new Response(null, { status: 204 });
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      const path = String(input);
      const method = options?.method ?? "GET";
      calls.push({ method, path, body: undefined });
      if (path === "/api/connections/egress") return json({ agents: listing });
      if (path === PRESETS) return json(egressPresets);
      return new Response(null, { status: 204 });
    });
    await renderPage();
    fireEvent.click(await link());
    await waitFor(() =>
      expect(writes()).toEqual([
        { method: "PUT", path: `${SERVICES}/google_gmail-5`, body: undefined },
      ]),
    );
  });

  it("is offered only where a service of one's own can have its own account", async () => {
    await renderPage();
    await link();
    // GitHub accounts belong to each user, not to one agent.
    expect(
      screen.queryByRole("button", { name: "Add another GitHub account" }),
    ).toBeNull();
    cleanup();
    listing = [
      {
        ...agents[1],
        can_manage: true,
        services: [{ ...gmail, is_shared: true }],
      },
    ];
    await renderPage();
    await screen.findByRole("region", { name: "Shared Dev" });
    expect(screen.queryByRole("button", { name: /^Add another / })).toBeNull();
  });

  it("is not offered where a shared service account serves the provider", async () => {
    const drive: EgressCredentialService = {
      ...gmail,
      name: "google_drive",
      display_name: "Google Drive",
      rules: [
        { host: "www.googleapis.com", port: null, path_prefix: "/drive/v3/" },
      ],
      oauth: {
        ...gmail.oauth!,
        provider: "google_drive",
        display_name: "Google Drive",
        can_connect: false,
        account_label: null,
        service_account: true,
      },
    };
    listing = [{ ...agents[0], services: [gmail, drive] }];
    await renderPage();
    await link();
    expect(
      screen.queryByRole("button", {
        name: "Add another Google Drive account",
      }),
    ).toBeNull();
  });

  it("is not offered when the presets cannot be loaded, and the rows still show", async () => {
    const answer = vi.mocked(fetch).getMockImplementation()!;
    let failed = false;
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      if (String(input) !== PRESETS) return answer(input, options);
      failed = true;
      return json({ detail: "Unavailable" }, 503);
    });
    await renderPage();
    await waitFor(() => expect(failed).toBe(true));
    for (const name of ["Gmail", "GitHub"])
      expect(await screen.findByRole("row", { name })).toBeVisible();
    expect(screen.queryByRole("button", { name: /^Add another / })).toBeNull();
  });
});

describe("using the connected account", () => {
  const login = {
    provider: "github",
    display_name: "GitHub",
    connected: true,
    account_label: "example-user",
  };
  const githubPreset = egressPresets.presets.find(
    (preset) => preset.id === "github",
  )!;
  // The GitHub service once saved, as the listing sends it: the account serves only the tools.
  const added = (oauth: Partial<EgressCredentialService["oauth"]>) =>
    credentialService({
      source: "user",
      rules: githubPreset.rules,
      oauth: oauthStatus({
        connected: true,
        account_label: "example-user",
        reuse_enabled: false,
        reuse_access: null,
        ...oauth,
      }),
    });
  const BARE = "/api/connections/egress/agents/bare";
  const ADDED = `${BARE}/services/github`;
  const KEY = `${BARE}/github`;
  const REUSE = `${KEY}/oauth-reuse`;
  let listing: EgressCredentialAgent[];
  let calls: { method: string; path: string; body: unknown }[];
  let answers: Record<string, () => Response>;

  const writes = () => calls.filter((call) => call.method !== "GET");
  const ok = () => new Response(null, { status: 204 });

  beforeEach(() => {
    calls = [];
    // Personal Mind already lets commands use the account for its own `github`.
    listing = [
      {
        ...agents[0],
        services: [added({ reuse_enabled: true, reuse_access: "read_write" })],
        oauth_logins: [login],
      },
      { ...agents[2], oauth_logins: [login] },
    ];
    answers = {
      [`PUT ${ADDED}`]: () => {
        listing = [listing[0], { ...listing[1], services: [added({})] }];
        return ok();
      },
      [`PUT ${REUSE}`]: ok,
      [`PUT ${KEY}`]: ok,
    };
    vi.mocked(fetch).mockImplementation(async (input, options) => {
      const path = String(input);
      const method = options?.method ?? "GET";
      calls.push({
        method,
        path,
        body: options?.body ? JSON.parse(String(options.body)) : undefined,
      });
      if (path === "/api/connections/egress") return json({ agents: listing });
      if (path === PRESETS) return json(egressPresets);
      const answer = answers[`${method} ${path}`];
      if (answer) return answer();
      throw new Error(`Unexpected request: ${method} ${path}`);
    });
  });

  async function openGithubForm() {
    await renderPage();
    fireEvent.click(
      await screen.findByRole("button", { name: "Add service for Bare Agent" }),
    );
    const form = await screen.findByRole("form", { name: "Add service" });
    await presetsReady();
    fireEvent.change(within(form).getByLabelText("Preset"), {
      target: { value: "github" },
    });
    return form;
  }

  /** The question, asked before anything is written; Continue adds the service and allows the account. */
  async function allowFirst(
    written: { method: string; path: string; body: unknown }[],
  ) {
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveAccessibleName(
      "Use your GitHub account for Agent Keys?",
    );
    expect(dialog).toHaveTextContent("example-user");
    expect(writes()).toEqual(written);
    await pressInDialog("Let commands use it");
    await waitFor(() =>
      expect(writes()).toEqual([
        ...written,
        { method: "PUT", path: ADDED, body: { preset: "github" } },
        {
          method: "PUT",
          path: REUSE,
          body: { acknowledge_approval_bypass: true },
        },
      ]),
    );
  }

  /** The question, cancelled: nothing is written. */
  async function cancelFirst() {
    expect(await screen.findByRole("dialog")).toHaveAccessibleName(
      "Use your GitHub account for Agent Keys?",
    );
    await pressInDialog("Cancel");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(writes()).toEqual([]);
  }

  it("the form starts on the connected account and asks before saving", async () => {
    const form = await openGithubForm();
    expect(
      within(form).getByRole("radio", {
        name: "Use your connected GitHub account (example-user)",
      }),
    ).toBeChecked();
    expect(within(form).queryByLabelText("API key")).toBeNull();
    fireEvent.click(within(form).getByRole("button", { name: "Save service" }));
    await allowFirst([]);
    await waitFor(() =>
      expect(screen.queryByRole("form", { name: "Add service" })).toBeNull(),
    );
  });

  it("cancelling the form's question writes nothing and keeps the form", async () => {
    const form = await openGithubForm();
    fireEvent.click(within(form).getByRole("button", { name: "Save service" }));
    await cancelFirst();
    expect(
      within(form).getByRole("button", { name: "Save service" }),
    ).toBeEnabled();
  });

  it("Paste a token instead keeps the key field and asks nothing", async () => {
    const form = await openGithubForm();
    fireEvent.click(
      within(form).getByRole("radio", { name: "Paste a token instead" }),
    );
    fireEvent.change(within(form).getByLabelText("API key"), {
      target: { value: "example-token" },
    });
    fireEvent.click(within(form).getByRole("button", { name: "Save service" }));
    await waitFor(() =>
      expect(writes().map((call) => [call.path, call.body])).toEqual([
        [ADDED, { preset: "github" }],
        [KEY, { secret: "example-token" }],
      ]),
    );
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("after a key that failed, picking the account asks and writes only the allowance", async () => {
    answers[`PUT ${KEY}`] = () => json({ detail: "Key refused" }, 422);
    const form = await openGithubForm();
    fireEvent.click(
      within(form).getByRole("radio", { name: "Paste a token instead" }),
    );
    fireEvent.change(within(form).getByLabelText("API key"), {
      target: { value: "example-token" },
    });
    fireEvent.click(within(form).getByRole("button", { name: "Save service" }));
    expect(
      await within(form).findByText(/its key was not: Key refused/),
    ).toBeVisible();
    const before = writes();
    fireEvent.click(
      within(form).getByRole("radio", {
        name: "Use your connected GitHub account (example-user)",
      }),
    );
    fireEvent.click(within(form).getByRole("button", { name: "Save service" }));
    expect(await screen.findByRole("dialog")).toBeVisible();
    expect(writes()).toEqual(before);
    await pressInDialog("Let commands use it");
    await waitFor(() =>
      expect(writes()).toEqual([
        ...before,
        {
          method: "PUT",
          path: REUSE,
          body: { acknowledge_approval_bypass: true },
        },
      ]),
    );
  });

  it("a login not connected yet leaves the form as it was", async () => {
    listing = [
      { ...agents[2], oauth_logins: [{ ...login, connected: false }] },
    ];
    const form = await openGithubForm();
    expect(within(form).queryByRole("radiogroup")).toBeNull();
    expect(within(form).getByLabelText("API key")).toBeVisible();
  });

  it("Use it asks before anything is written, then adds and allows the account", async () => {
    await renderPage();
    expect(
      await screen.findByText(
        "Your GitHub account example-user is connected for MindRoom's tools. Let this agent's commands use it too.",
      ),
    ).toBeVisible();
    fireEvent.click(
      screen.getByRole("button", {
        name: "Use your GitHub account for Bare Agent",
      }),
    );
    await allowFirst([]);
    await waitFor(() =>
      expect(
        screen.queryByRole("button", {
          name: "Use your GitHub account for Bare Agent",
        }),
      ).toBeNull(),
    );
  });

  it("cancelling Use it writes nothing, though another agent already allows the account", async () => {
    await renderPage();
    fireEvent.click(
      await screen.findByRole("button", {
        name: "Use your GitHub account for Bare Agent",
      }),
    );
    await cancelFirst();
  });

  it("an allowance that fails after the service was added is shown", async () => {
    answers[`PUT ${REUSE}`] = () => json({ detail: "Not allowed now" }, 409);
    await renderPage();
    fireEvent.click(
      await screen.findByRole("button", {
        name: "Use your GitHub account for Bare Agent",
      }),
    );
    await pressInDialog("Let commands use it");
    expect(await screen.findByText("Not allowed now")).toBeVisible();
    expect(
      await screen.findByRole("button", { name: "Let commands use GitHub" }),
    ).toBeVisible();
  });

  it("a confirmed Use it clears the error of the last try", async () => {
    let refused = true;
    answers[`PUT ${ADDED}`] = () => {
      if (refused) return json({ detail: "Try later" }, 409);
      return ok();
    };
    await renderPage();
    const useIt = await screen.findByRole("button", {
      name: "Use your GitHub account for Bare Agent",
    });
    fireEvent.click(useIt);
    await pressInDialog("Let commands use it");
    expect(await screen.findByText("Try later")).toBeVisible();
    refused = false;
    fireEvent.click(useIt);
    await pressInDialog("Let commands use it");
    await waitFor(() =>
      expect(writes().map((call) => call.path)).toEqual([ADDED, ADDED, REUSE]),
    );
    expect(screen.queryByText("Try later")).toBeNull();
  });

  it.each<[string, Partial<EgressCredentialAgent>]>([
    ["has a GitHub service", { services: [added({})] }],
    [
      "has an administrator's GitHub key and a repository limit",
      {
        services: [
          credentialService({
            source: "config",
            rules: [{ host: "api.github.com", port: null, path_prefix: "/" }],
            key_configured: true,
            configured: true,
            active_source: "key",
          }),
          credentialService({
            name: "github-limited",
            display_name: "GitHub limit",
            source: "user",
            restrict_only: true,
            rules: [
              { host: "api.github.com", port: null, path_prefix: "/repos/x/" },
            ],
          }),
        ],
      },
    ],
    [
      "has a service on any single GitHub subdomain",
      {
        services: [
          credentialService({
            name: "gh_wild",
            source: "user",
            rules: [{ host: "*.github.com", port: null, path_prefix: "/" }],
          }),
        ],
      },
    ],
    [
      "has an ignored GitHub service of another name",
      {
        inactive_services: [
          { name: "work", reason: "invalid", oauth_provider: "github" },
        ],
      },
    ],
    [
      "has only a Google login, which has its own account choice",
      {
        oauth_logins: [
          {
            provider: "google_drive",
            display_name: "Google Drive",
            connected: true,
            account_label: "user@example.org",
          },
        ],
      },
    ],
    ["is shared", { shared: true, scope: "shared" }],
    [
      "has the login only ready to connect",
      { oauth_logins: [{ ...login, connected: false }] },
    ],
    ["is from an older server", { oauth_logins: undefined }],
  ])("no suggestion when the agent %s", async (_case, changes) => {
    // Personal Mind, with no GitHub service, still gets the suggestion.
    const control = { ...agents[0], services: [], oauth_logins: [login] };
    listing = [control, { ...listing[1], ...changes }];
    await renderPage();
    expect(
      await screen.findByRole("button", {
        name: "Use your GitHub account for Personal Mind",
      }),
    ).toBeVisible();
    expect(
      screen.queryByRole("button", { name: /^Use your .* for Bare Agent$/ }),
    ).toBeNull();
  });
});
