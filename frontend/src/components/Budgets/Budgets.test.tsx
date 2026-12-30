import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Budgets } from "./Budgets";
import { useConfigStore } from "@/store/configStore";
import type { Config } from "@/types/config";

const { mockToast } = vi.hoisted(() => ({ mockToast: vi.fn() }));

vi.mock("@/store/configStore");
vi.mock("@/components/ui/use-toast", () => ({
  useToast: () => ({ toast: mockToast }),
}));

const mockUpdateConfigValue = vi.fn();
const mockSaveConfig = vi.fn();

const namedCodex = {
  provider: "codex",
  id: "gpt-5.6-sol",
  extra_kwargs: { auth_scope: "user", connection: "work" },
};
const unnamedCodex = {
  provider: " OpenAI-Codex ",
  id: " openai-codex/gpt-5.6 ",
};

const status = {
  enabled: true,
  period_start: "2026-10-01",
  period_end: "2026-11-01",
  generated_at: "2026-10-09T12:00:00+00:00",
  default_limit_usd: 20,
  fallback_model: "luna",
  users: [
    {
      user_id: "@alice:example.org",
      spend_usd: 25.5,
      limit_usd: 20,
      over_budget: true,
      override_usd: null,
      updated_at: null,
      updated_by: null,
    },
    {
      user_id: "@bob:example.org",
      spend_usd: 3.25,
      limit_usd: 100,
      over_budget: false,
      override_usd: 100,
      updated_at: "2026-10-09T12:00:00+00:00",
      updated_by: "budget-service",
    },
  ],
  unpriced_models: [
    { provider: "Ollama", model: "qwen3.8:27b", total_tokens: 12345 },
  ],
  coverage: { scanned_sources: 3, unavailable_sources: 0 },
};

function budgetConfig(overrides: Partial<Config> = {}): Config {
  return {
    models: {
      astra: {
        provider: "openai",
        id: "gpt-6-astra",
        pricing: { input: 5, output: 30 },
      },
      luna: {
        provider: "openai",
        id: "gpt-6-luna",
        pricing: { input: 0.2, output: 1.25 },
      },
      local: { provider: "ollama", id: "qwen3.8:27b" },
    },
    budgets: {
      monthly_limit_usd: 20,
      fallback_model: "luna",
    },
    ...overrides,
  } as Config;
}

function setStore(config: Config | null, isDirty = true) {
  vi.mocked(useConfigStore).mockReturnValue({
    config,
    isDirty,
    isLoading: false,
    saveConfig: mockSaveConfig,
    updateConfigValue: mockUpdateConfigValue,
  } as unknown as ReturnType<typeof useConfigStore>);
}

function respond(payload: unknown, statusCode = 200) {
  return new Response(JSON.stringify(payload), {
    status: statusCode,
    headers: { "Content-Type": "application/json" },
  });
}

/** Answer status reads with ``statusPayload`` and cap writes with ``write()``. */
function routeFetch(
  statusPayload: unknown = status,
  write: () => Response = () => respond({}),
) {
  vi.mocked(fetch).mockImplementation(async (_input, init) =>
    init?.method === "PUT" || init?.method === "DELETE"
      ? write()
      : respond(statusPayload),
  );
}

function writes() {
  return vi
    .mocked(fetch)
    .mock.calls.filter(
      ([, init]) => init?.method === "PUT" || init?.method === "DELETE",
    )
    .map(([input, init]) => [String(input), init?.method, init?.body]);
}

function renderBudgets() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const page = () => (
    <QueryClientProvider client={client}>
      <Budgets />
    </QueryClientProvider>
  );
  const result = render(page());
  // The mocked store is not reactive; rerender to show a draft edit.
  return { ...result, client, rerenderPage: () => result.rerender(page()) };
}

beforeEach(() => {
  vi.mocked(fetch).mockReset();
  mockUpdateConfigValue.mockReset();
  mockSaveConfig.mockReset();
  mockToast.mockReset();
  setStore(budgetConfig());
});
afterEach(() => cleanup());

describe("Budgets", () => {
  it("shows each user's month-to-date spend against their cap", async () => {
    vi.mocked(fetch).mockResolvedValue(respond(status));

    renderBudgets();

    const alice = await screen.findByRole("row", {
      name: /@alice:example.org/,
    });
    expect(within(alice).getByText("$25.50")).toBeInTheDocument();
    expect(
      within(alice).getByText("Over budget, using luna"),
    ).toBeInTheDocument();
    const bob = screen.getByRole("row", { name: /@bob:example.org/ });
    expect(within(bob).getByText("$3.25")).toBeInTheDocument();
    expect(within(bob).getByText("Within budget")).toBeInTheDocument();
    expect(
      within(bob).getByRole("textbox", {
        name: "Monthly cap for @bob:example.org",
      }),
    ).toHaveValue("100");
    expect(within(bob).getByText("Set by budget-service")).toBeInTheDocument();
    expect(within(alice).queryByText(/Set by/)).not.toBeInTheDocument();
    expect(fetch).toHaveBeenCalledWith(
      expect.stringContaining("/api/budgets"),
      expect.objectContaining({ cache: "no-store" }),
    );
  });

  it("shows the caps the runtime applies, not unsaved default edits", async () => {
    setStore(
      budgetConfig({
        budgets: { monthly_limit_usd: 100, fallback_model: "astra" },
      }),
    );
    vi.mocked(fetch).mockResolvedValue(respond(status));
    renderBudgets();

    const alice = await screen.findByRole("row", {
      name: /@alice:example.org/,
    });
    expect(
      within(alice).getByText("Over budget, using luna"),
    ).toBeInTheDocument();
    expect(
      within(alice).getByRole("textbox", {
        name: "Monthly cap for @alice:example.org",
      }),
    ).toHaveAttribute("placeholder", "Default ($20.00)");
  });

  it("keeps cents of a cent visible for small spend and caps", async () => {
    setStore(
      budgetConfig({
        budgets: { monthly_limit_usd: 0.005, fallback_model: "luna" },
      }),
    );
    vi.mocked(fetch).mockResolvedValue(
      respond({
        ...status,
        default_limit_usd: 0.005,
        users: [
          {
            user_id: "@alice:example.org",
            spend_usd: 0.011,
            limit_usd: 0.005,
            over_budget: true,
            override_usd: null,
            updated_at: null,
            updated_by: null,
          },
        ],
      }),
    );

    renderBudgets();

    const alice = await screen.findByRole("row", {
      name: /@alice:example.org/,
    });
    expect(within(alice).getByText("$0.011")).toBeInTheDocument();
    expect(
      within(alice).getByRole("textbox", {
        name: "Monthly cap for @alice:example.org",
      }),
    ).toHaveAttribute("placeholder", "Default ($0.005)");
  });

  it("marks cache prices that fall back to the input price", async () => {
    vi.mocked(fetch).mockResolvedValue(respond(status));
    renderBudgets();

    expect(
      await screen.findByRole("textbox", { name: "astra cache read price" }),
    ).toHaveAttribute("placeholder", "= input");
  });

  it("locks only the cache rate missing from a tier and preserves tiers on compatible edits", async () => {
    const pricing = {
      input: 5,
      output: 30,
      tiers: [
        {
          above_input_tokens: 100000,
          input: 10,
          output: 60,
          cache_read: 0,
          cache_write: 10,
        },
        { above_input_tokens: 200000, input: 15, output: 90, cache_write: 15 },
      ],
    };
    const config = budgetConfig();
    config.models.astra.pricing = pricing;
    setStore(config);
    routeFetch();
    renderBudgets();

    const cacheRead = await screen.findByRole("textbox", {
      name: "astra cache read price",
    });
    expect(cacheRead).toBeDisabled();
    expect(cacheRead).toHaveAccessibleDescription(
      /set.*rate.*every tier.*yaml/i,
    );
    expect(
      screen.getByRole("textbox", { name: "astra input price" }),
    ).toBeEnabled();

    const cacheWrite = screen.getByRole("textbox", {
      name: "astra cache write price",
    });
    expect(cacheWrite).toBeEnabled();
    fireEvent.change(cacheWrite, { target: { value: "5" } });
    expect(mockUpdateConfigValue).toHaveBeenCalledWith(
      ["models", "astra", "pricing"],
      { ...pricing, cache_write: 5 },
    );
  });

  it("flags a model priced without both required prices", async () => {
    setStore(
      budgetConfig({
        models: {
          luna: {
            provider: "openai",
            id: "gpt-6-luna",
            pricing: { input: 0.2 },
          },
        } as Config["models"],
      }),
    );
    vi.mocked(fetch).mockResolvedValue(respond(status));
    renderBudgets();

    const luna = await screen.findByRole("row", {
      name: /openai \/ gpt-6-luna/,
    });
    expect(
      within(luna).getByText("Set both input and output prices."),
    ).toBeInTheDocument();
  });

  it("saves a user's cap when the field is left and clears it back to the default", async () => {
    routeFetch();
    renderBudgets();
    const aliceCap = await screen.findByRole("textbox", {
      name: "Monthly cap for @alice:example.org",
    });

    fireEvent.change(aliceCap, { target: { value: "50" } });
    expect(writes()).toEqual([]);
    fireEvent.blur(aliceCap);

    const bobCap = screen.getByRole("textbox", {
      name: "Monthly cap for @bob:example.org",
    });
    fireEvent.change(bobCap, { target: { value: "" } });
    fireEvent.keyDown(bobCap, { key: "Enter" });

    await waitFor(() =>
      expect(writes()).toEqual([
        [
          "/api/budgets/users/%40alice%3Aexample.org",
          "PUT",
          JSON.stringify({ limit_usd: 50 }),
        ],
        ["/api/budgets/users/%40bob%3Aexample.org", "DELETE", undefined],
      ]),
    );
    expect(mockUpdateConfigValue).not.toHaveBeenCalled();
  });

  it("leaves an unchanged cap alone when the field is left", async () => {
    routeFetch();
    renderBudgets();

    fireEvent.blur(
      await screen.findByRole("textbox", {
        name: "Monthly cap for @bob:example.org",
      }),
    );

    expect(writes()).toEqual([]);
  });

  it("adds a cap for a user who has not spent anything yet", async () => {
    routeFetch();
    renderBudgets();
    await screen.findByRole("row", { name: /@alice:example.org/ });

    fireEvent.change(screen.getByPlaceholderText("@user:example.com"), {
      target: { value: "@carol:example.org" },
    });
    fireEvent.change(screen.getByRole("textbox", { name: "New user cap" }), {
      target: { value: "5" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Add user" }));

    await waitFor(() =>
      expect(writes()).toEqual([
        [
          "/api/budgets/users/%40carol%3Aexample.org",
          "PUT",
          JSON.stringify({ limit_usd: 5 }),
        ],
      ]),
    );
    await waitFor(() =>
      expect(
        vi
          .mocked(fetch)
          .mock.calls.filter(([, init]) => init?.method === undefined),
      ).toHaveLength(2),
    );
  });

  it("keeps a cap being typed when a refresh brings a newer saved cap", async () => {
    let current: unknown = status;
    vi.mocked(fetch).mockImplementation(async (_input, init) =>
      init?.method === "PUT" ? respond({}) : respond(current),
    );
    const { client } = renderBudgets();
    const bobCap = await screen.findByRole("textbox", {
      name: "Monthly cap for @bob:example.org",
    });

    fireEvent.focus(bobCap);
    fireEvent.change(bobCap, { target: { value: "2" } });
    current = {
      ...status,
      users: [status.users[0], { ...status.users[1], override_usd: 50 }],
    };
    await act(async () => {
      await client.invalidateQueries({ queryKey: ["budgets"] });
      // React Query notifies observers on a later tick.
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(bobCap).toHaveValue("2");
    fireEvent.change(bobCap, { target: { value: "25" } });
    fireEvent.blur(bobCap);

    await waitFor(() =>
      expect(writes()).toEqual([
        [
          "/api/budgets/users/%40bob%3Aexample.org",
          "PUT",
          JSON.stringify({ limit_usd: 25 }),
        ],
      ]),
    );
  });

  it("leaves an untouched cap alone when a refresh brings a newer saved cap", async () => {
    let current: unknown = status;
    vi.mocked(fetch).mockImplementation(async (_input, init) =>
      init?.method === "PUT" ? respond({}) : respond(current),
    );
    const { client } = renderBudgets();
    const bobCap = await screen.findByRole("textbox", {
      name: "Monthly cap for @bob:example.org",
    });

    fireEvent.focus(bobCap);
    current = {
      ...status,
      users: [status.users[0], { ...status.users[1], override_usd: 50 }],
    };
    await act(async () => {
      await client.invalidateQueries({ queryKey: ["budgets"] });
      // React Query notifies observers on a later tick.
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    fireEvent.blur(bobCap);

    expect(bobCap).toHaveValue("50");
    expect(writes()).toEqual([]);
  });

  it("keeps the add form read-only until the new cap is saved", async () => {
    let finishPut: (response: Response) => void = () => {};
    vi.mocked(fetch).mockImplementation(async (_input, init) =>
      init?.method === "PUT"
        ? new Promise<Response>((resolve) => {
            finishPut = resolve;
          })
        : respond(status),
    );
    renderBudgets();
    await screen.findByRole("row", { name: /@alice:example.org/ });
    const userId = screen.getByPlaceholderText("@user:example.com");
    const cap = screen.getByRole("textbox", { name: "New user cap" });
    const add = screen.getByRole("button", { name: "Add user" });

    fireEvent.change(userId, { target: { value: "@carol:example.org" } });
    fireEvent.change(cap, { target: { value: "5" } });
    fireEvent.click(add);

    await waitFor(() => expect(add).toBeDisabled());
    expect(userId).toHaveAttribute("readonly");
    expect(cap).toHaveAttribute("readonly");
    finishPut(respond({}));
    await waitFor(() => expect(add).toBeEnabled());
    expect(userId).toHaveValue("");
    expect(userId).not.toHaveAttribute("readonly");
  });

  it("shows why a cap could not be saved", async () => {
    routeFetch(status, () =>
      respond({ detail: "Caps apply only to people, not agents or bots" }, 422),
    );
    renderBudgets();
    const aliceCap = await screen.findByRole("textbox", {
      name: "Monthly cap for @alice:example.org",
    });

    fireEvent.change(aliceCap, { target: { value: "50" } });
    fireEvent.blur(aliceCap);

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({
          description: "Caps apply only to people, not agents or bots",
          variant: "destructive",
        }),
      ),
    );
  });

  it("edits the default cap and the fallback model", async () => {
    vi.mocked(fetch).mockResolvedValue(respond(status));
    renderBudgets();

    fireEvent.change(
      await screen.findByRole("textbox", { name: "Default monthly cap" }),
      {
        target: { value: "" },
      },
    );
    expect(mockUpdateConfigValue).toHaveBeenLastCalledWith(
      ["budgets", "monthly_limit_usd"],
      undefined,
    );

    fireEvent.change(screen.getByRole("combobox", { name: "Fallback model" }), {
      target: { value: "local" },
    });
    expect(mockUpdateConfigValue).toHaveBeenLastCalledWith(
      ["budgets", "fallback_model"],
      "local",
    );
  });

  it("flags an invalid amount and shows the saved amount once the field is left", async () => {
    vi.mocked(fetch).mockResolvedValue(respond(status));
    renderBudgets();

    const cap = await screen.findByRole("textbox", {
      name: "Default monthly cap",
    });
    fireEvent.change(cap, { target: { value: "-1" } });

    expect(cap).toHaveAttribute("aria-invalid", "true");
    expect(mockUpdateConfigValue).not.toHaveBeenCalled();

    fireEvent.blur(cap);

    expect(cap).toHaveValue("20");
    expect(cap).toHaveAttribute("aria-invalid", "false");
  });

  it("shows spend as unknown until budgets report it", async () => {
    vi.mocked(fetch).mockResolvedValue(
      respond({ ...status, generated_at: null, users: [status.users[1]] }),
    );
    renderBudgets();

    const bob = (
      await screen.findByRole("textbox", {
        name: "Monthly cap for @bob:example.org",
      })
    ).closest("tr")!;
    expect(within(bob).getByText("—")).toBeInTheDocument();
    expect(within(bob).getByText("Waiting for spend")).toBeInTheDocument();
  });

  it("ignores edits to a cap while it is saving", async () => {
    let finishPut: (response: Response) => void = () => {};
    vi.mocked(fetch).mockImplementation(async (_input, init) =>
      init?.method === "PUT"
        ? new Promise<Response>((resolve) => {
            finishPut = resolve;
          })
        : respond(status),
    );
    renderBudgets();
    const bobCap = await screen.findByRole("textbox", {
      name: "Monthly cap for @bob:example.org",
    });

    fireEvent.change(bobCap, { target: { value: "50" } });
    fireEvent.keyDown(bobCap, { key: "Enter" });
    await waitFor(() => expect(bobCap).toHaveAttribute("readonly"));
    fireEvent.blur(bobCap);

    expect(writes()).toEqual([
      [
        "/api/budgets/users/%40bob%3Aexample.org",
        "PUT",
        JSON.stringify({ limit_usd: 50 }),
      ],
    ]);
    finishPut(respond({}));
    await waitFor(() => expect(bobCap).not.toHaveAttribute("readonly"));
  });

  it("waits for the runtime to turn saved budgets on before listing caps", async () => {
    setStore(budgetConfig(), false);
    let current: unknown = { enabled: false };
    vi.mocked(fetch).mockImplementation(async () => respond(current));
    renderBudgets();

    expect(await screen.findByText("Turning on budgets…")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Add user" }),
    ).not.toBeInTheDocument();
    current = status;

    expect(
      await screen.findByRole("button", { name: "Add user" }),
    ).toBeInTheDocument();
  });

  it("asks to save budgets before per-user caps can be set", async () => {
    vi.mocked(fetch).mockResolvedValue(respond({ enabled: false }));
    renderBudgets();

    expect(
      await screen.findByText(
        "Save to turn on budgets, then set per-user caps here.",
      ),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Add user" }),
    ).not.toBeInTheDocument();
  });

  it("turns budgets on with the cheapest priced model as fallback", async () => {
    setStore(budgetConfig({ budgets: undefined }));
    vi.mocked(fetch).mockResolvedValue(respond({ enabled: false }));
    renderBudgets();

    fireEvent.click(
      await screen.findByRole("button", { name: "Turn on budgets" }),
    );

    expect(mockUpdateConfigValue).toHaveBeenLastCalledWith(["budgets"], {
      fallback_model: "luna",
    });
    expect(
      screen.queryByRole("textbox", { name: "Default monthly cap" }),
    ).not.toBeInTheDocument();
  });

  it.each(["none", "named", "alias"])(
    "offers safe fallbacks with Codex pricing on: %s",
    async (priced) => {
      const pricing = { input: 0, output: 0 };
      const api = { provider: "openai", id: "gpt-6-luna" };
      const config = budgetConfig({
        budgets: undefined,
        models: {
          a_named: {
            ...namedCodex,
            pricing: priced === "named" ? pricing : undefined,
            fallbacks: ["hop"],
          },
          b_chain: { ...api, fallbacks: ["hop"] },
          hop: { ...api, fallbacks: ["login"] },
          login: {
            ...unnamedCodex,
            pricing: priced === "alias" ? pricing : undefined,
          },
          c_api: { ...api, pricing, fallbacks: ["local", "to_named"] },
          to_named: { ...api, fallbacks: ["a_named"] },
          local: {
            provider: "ollama",
            id: "qwen3.8:27b",
            pricing: { input: 1, output: 1 },
          },
          safe: { ...api, fallbacks: ["local"] },
        },
      });
      setStore(config);
      routeFetch({ enabled: false });
      const { rerenderPage } = renderBudgets();

      fireEvent.click(
        await screen.findByRole("button", { name: "Turn on budgets" }),
      );
      const fallback_model = "local";
      expect(mockUpdateConfigValue).toHaveBeenLastCalledWith(["budgets"], {
        fallback_model,
      });
      setStore({ ...config, budgets: { fallback_model } });
      rerenderPage();

      const picker = screen.getByRole("combobox", { name: "Fallback model" });
      expect(picker).toHaveValue(fallback_model);
      expect(
        within(picker)
          .getAllByRole("option")
          .map((option) => option.textContent),
      ).toEqual(
        priced === "none"
          ? ["b_chain", "hop", "local", "login", "safe"]
          : ["local", "safe"],
      );
      fireEvent.change(picker, { target: { value: "safe" } });
      expect(mockUpdateConfigValue).toHaveBeenLastCalledWith(
        ["budgets", "fallback_model"],
        "safe",
      );
    },
  );

  it("turns on budgets with a priced shared Codex model on a different upstream model", async () => {
    setStore(
      budgetConfig({
        budgets: undefined,
        models: {
          work: { ...namedCodex, id: "gpt-6.2-sol" },
          shared: {
            provider: "codex",
            id: "gpt-6.3-astra",
            pricing: { input: 1, output: 1 },
          },
        },
      }),
    );
    routeFetch({ enabled: false });
    renderBudgets();

    fireEvent.click(
      await screen.findByRole("button", { name: "Turn on budgets" }),
    );
    expect(mockUpdateConfigValue).toHaveBeenLastCalledWith(["budgets"], {
      fallback_model: "shared",
    });
  });

  it("explains when no fallback can be picked", async () => {
    setStore(
      budgetConfig({
        budgets: undefined,
        models: {
          work: namedCodex,
          api: { provider: "openai", id: "gpt-6-luna", fallbacks: ["work"] },
        },
      }),
    );
    routeFetch({ enabled: false });
    renderBudgets();

    expect(
      await screen.findByRole("button", { name: "Turn on budgets" }),
    ).toBeDisabled();
    expect(screen.getByText(/no eligible fallback models/i)).toBeVisible();
  });

  it("keeps an authored fallback after pricing its named Codex alias", async () => {
    const config = budgetConfig({
      budgets: { fallback_model: "login" },
      models: { work: namedCodex, login: unnamedCodex },
    });
    setStore(config);
    routeFetch();
    const { rerenderPage } = renderBudgets();
    const picker = await screen.findByRole("combobox", {
      name: "Fallback model",
    });
    expect(picker).toHaveValue("login");

    setStore({
      ...config,
      models: {
        ...config.models,
        work: { ...namedCodex, pricing: { input: 1, output: 1 } },
      },
    });
    rerenderPage();

    expect(picker).toHaveValue("login");
    expect(picker).toBeDisabled();
    expect(within(picker).getByRole("option")).toBeDisabled();
    expect(screen.getByText(/edit an unlisted fallback.*yaml/i)).toBeVisible();
    expect(mockUpdateConfigValue).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Save" })).toBeEnabled();
  });

  it("turns budgets off", async () => {
    vi.mocked(fetch).mockResolvedValue(respond(status));
    renderBudgets();

    fireEvent.click(
      await screen.findByRole("button", { name: "Turn off budgets" }),
    );

    expect(mockUpdateConfigValue).toHaveBeenLastCalledWith(
      ["budgets"],
      undefined,
    );
  });

  it("edits model prices and removes them when every price is cleared", async () => {
    vi.mocked(fetch).mockResolvedValue(respond(status));
    renderBudgets();

    fireEvent.change(
      await screen.findByRole("textbox", {
        name: "local input price",
      }),
      { target: { value: "0.5" } },
    );
    expect(mockUpdateConfigValue).toHaveBeenLastCalledWith(
      ["models", "local", "pricing"],
      {
        input: 0.5,
      },
    );

    fireEvent.change(
      screen.getByRole("textbox", { name: "astra cache read price" }),
      {
        target: { value: "0.5" },
      },
    );
    expect(mockUpdateConfigValue).toHaveBeenLastCalledWith(
      ["models", "astra", "pricing"],
      {
        input: 5,
        output: 30,
        cache_read: 0.5,
      },
    );

    fireEvent.change(
      screen.getByRole("textbox", { name: "luna input price" }),
      {
        target: { value: "" },
      },
    );
    expect(mockUpdateConfigValue).toHaveBeenLastCalledWith(
      ["models", "luna", "pricing"],
      {
        output: 1.25,
      },
    );
  });

  it.each([
    { tiers: [] },
    { tiers: [{ above_input_tokens: 100000, input: 1, output: 5 }] },
  ])("removes empty pricing only without tiers: $tiers", async ({ tiers }) => {
    setStore(
      budgetConfig({
        models: {
          luna: {
            provider: "openai",
            id: "gpt-6-luna",
            pricing: { input: 0.2, tiers },
          },
        } as Config["models"],
      }),
    );
    vi.mocked(fetch).mockResolvedValue(respond(status));
    renderBudgets();

    fireEvent.change(
      await screen.findByRole("textbox", { name: "luna input price" }),
      {
        target: { value: "" },
      },
    );

    expect(mockUpdateConfigValue).toHaveBeenLastCalledWith(
      ["models", "luna", "pricing"],
      tiers.length ? { tiers } : undefined,
    );
  });

  it("warns about models with usage but no prices", async () => {
    vi.mocked(fetch).mockResolvedValue(respond(status));
    renderBudgets();

    expect(await screen.findByText(/Ollama qwen3\.8:27b/)).toBeInTheDocument();
    expect(screen.getByText(/12,345 tokens/)).toBeInTheDocument();
  });

  it("keeps settings editable when the runtime cannot report spend", async () => {
    vi.mocked(fetch).mockResolvedValue(
      respond({ detail: "Budget monitor unavailable" }, 503),
    );
    renderBudgets();

    expect(await screen.findByText(/Spend is unavailable/)).toBeInTheDocument();
    expect(
      screen.getByRole("textbox", { name: "Default monthly cap" }),
    ).toHaveValue("20");
  });

  it("saves the draft config", async () => {
    mockSaveConfig.mockResolvedValue({ status: "saved" });
    vi.mocked(fetch).mockResolvedValue(respond(status));
    renderBudgets();

    fireEvent.click(await screen.findByRole("button", { name: "Save" }));

    expect(mockSaveConfig).toHaveBeenCalledTimes(1);
  });
});
