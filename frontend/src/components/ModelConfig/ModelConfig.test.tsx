import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactElement } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ModelConfig } from "./ModelConfig";
import { useConfigStore } from "@/store/configStore";
import { useConfigSchema } from "@/hooks/useConfigSchema";
import { confirmLeavingUnsavedDrafts } from "@/hooks/useUnsavedDraft";
import type { JsonSchema } from "@/lib/configSchema";
// Regenerated from the backend models by .github/scripts/generate_config_schema.py.
import configSchema from "@/test/fixtures/config-schema.json";

vi.mock("@/store/configStore", () => ({
  useConfigStore: vi.fn(),
}));
vi.mock("@/hooks/useConfigSchema", () => ({
  useConfigSchema: vi.fn(() => ({ schema: null, error: null })),
}));

vi.mock("@/components/ui/toaster", () => ({
  toast: vi.fn(),
}));

type KeyStatusResponse = {
  has_key: boolean;
  credential_service?: string;
  source?: string;
  masked_key?: string;
  api_key?: string;
};

function extractService(url: string): string {
  const marker = "/api/credentials/";
  const start = url.indexOf(marker);
  if (start === -1) return "";
  const rest = url.slice(start + marker.length);
  const end = rest.indexOf("/api-key");
  const service = end === -1 ? rest : rest.slice(0, end);
  const queryIndex = service.indexOf("?");
  return queryIndex === -1 ? service : service.slice(0, queryIndex);
}

function selectOpenAIOption() {
  const option = screen
    .getAllByRole("option")
    .find((element) => element.textContent?.includes("OpenAI"));
  if (!option) throw new Error("OpenAI provider option not found");
  fireEvent.click(option);
}

describe("ModelConfig", () => {
  const mockStore = {
    config: {
      models: {
        default: { provider: "ollama", id: "devstral-small-2:24b" },
        anthropic: {
          provider: "anthropic",
          id: "claude-haiku-4-5",
          tags: ["trusted"],
          pricing: { input: 1, output: 5 },
          reasoning: { levels: ["low", "high"], default: "low" },
        },
        openrouter: { provider: "openrouter", id: "z-ai/glm-5.3" },
        openrouter_backup: {
          provider: "openrouter",
          id: "openai/gpt-5.6-terra",
        },
        openai_local: {
          provider: "openai",
          id: "gpt-5.6-terra",
          api: "responses",
          context_window: 16384,
          extra_kwargs: { base_url: "http://localhost:9292/v1" },
        },
      },
      agents: {},
      defaults: { markdown: true },
      router: { model: "default" },
    },
    updateConfigValue: vi.fn(),
    deleteModel: vi.fn(),
    saveConfig: vi.fn().mockResolvedValue({ status: "saved" }),
    // More settings reads these once a schema renders its fields.
    agents: [],
    rooms: [],
    diagnostics: [],
  };

  let keyStatusByService: Record<string, KeyStatusResponse>;
  let fetchMock: ReturnType<typeof vi.fn>;
  const writeTextMock = vi.fn();

  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(useConfigSchema).mockReturnValue({
      schema: null,
      error: null,
      retry: vi.fn(),
    });

    const mockedUseConfigStore = useConfigStore as unknown as {
      mockReturnValue: (value: unknown) => void;
    };
    mockedUseConfigStore.mockReturnValue(mockStore);

    keyStatusByService = {
      "model:openrouter_backup": {
        has_key: true,
        source: "ui",
        masked_key: "sk-ob...9999",
        api_key: "sk-openrouter-backup-real",
      },
    };
    fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const method = init?.method || "GET";
      const url = typeof input === "string" ? input : input.toString();

      if (method === "GET" && url.includes("/api-key")) {
        const service = extractService(url);
        const payload = keyStatusByService[service] || { has_key: false };
        return {
          ok: true,
          json: async () => payload,
        };
      }

      return {
        ok: true,
        json: async () => ({ status: "success" }),
      };
    });

    Object.defineProperty(global, "fetch", {
      value: fetchMock,
      writable: true,
      configurable: true,
    });

    Object.defineProperty(globalThis, "navigator", {
      value: { clipboard: { writeText: writeTextMock } },
      writable: true,
      configurable: true,
    });
  });

  it("renders configured rows", () => {
    render(<ModelConfig />);

    expect(screen.getByText("default")).toBeTruthy();
    expect(screen.getByText("anthropic")).toBeTruthy();
    expect(screen.getByText("openrouter")).toBeTruthy();
    expect(screen.getByText("openai_local")).toBeTruthy();
  });

  describe("default order, as TanStack Table 8 sorted it", () => {
    const renderModels = (names: string[]) => {
      const models = Object.fromEntries(
        names.map((name) => [name, { provider: "ollama", id: `${name}-id` }]),
      );
      (
        useConfigStore as unknown as {
          mockReturnValue: (value: unknown) => void;
        }
      ).mockReturnValue({
        ...mockStore,
        config: { ...mockStore.config, models },
      });
      render(<ModelConfig />);
      return within(screen.getByRole("table"))
        .getAllByRole("row")
        .slice(1)
        .map((row) => within(row).getAllByRole("cell")[0].textContent);
    };

    it("compares ten or fewer names as they are", () => {
      expect(renderModels(["model-2", "model-10", "Model-3"])).toEqual([
        "Model-3",
        "model-10",
        "model-2",
      ]);
    });

    it("sorts more than ten names naturally, ignoring case", () => {
      const names = [2, 10, 1, 3, 12, 4, 5, 6, 7, 8, 11, 9].map((n) =>
        n === 3 ? "Model-3" : `model-${n}`,
      );
      expect(renderModels(names)).toEqual(
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12].map((n) =>
          n === 3 ? "Model-3" : `model-${n}`,
        ),
      );
    });
  });

  it("keeps the models table horizontally scrollable", () => {
    render(<ModelConfig />);

    const scrollContainer = screen.getByTestId("models-table-scroll-container");
    expect(scrollContainer).toHaveClass("overflow-x-auto");
    expect(within(scrollContainer).getByRole("table")).toBeTruthy();
  });

  it("shows provider keys resolved from their env-var-named service", async () => {
    keyStatusByService.anthropic = {
      has_key: true,
      credential_service: "ANTHROPIC_API_KEY",
      source: "ui",
      masked_key: "sk-a...-key",
    };
    keyStatusByService.openrouter = {
      has_key: true,
      credential_service: "openrouter",
      masked_key: "sk-o...-key",
    };

    render(<ModelConfig />);

    await waitFor(() => {
      expect(
        screen.getByText("Source: UI, saved as ANTHROPIC_API_KEY"),
      ).toBeTruthy();
    });
    expect(screen.getAllByText(/saved as/)).toHaveLength(1);
  });

  it("starts inline editing when a row is clicked", () => {
    render(<ModelConfig />);

    fireEvent.click(screen.getByText("anthropic"));

    expect(screen.getByDisplayValue("anthropic")).toBeTruthy();
    expect(screen.getByDisplayValue("claude-haiku-4-5")).toBeTruthy();
  });

  it("saves inline name and model-id edits", async () => {
    render(<ModelConfig />);

    fireEvent.click(screen.getByText("anthropic"));

    const row = screen.getByDisplayValue("anthropic").closest("tr");
    if (!row) throw new Error("row not found");

    fireEvent.change(within(row).getByDisplayValue("anthropic"), {
      target: { value: "anthropic-fast" },
    });
    fireEvent.change(within(row).getByDisplayValue("claude-haiku-4-5"), {
      target: { value: "claude-sonnet-5" },
    });

    fireEvent.click(within(row).getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
        ["models", "anthropic-fast"],
        expect.objectContaining({
          provider: "anthropic",
          id: "claude-sonnet-5",
          tags: ["trusted"],
          // Budget prices are edited on the Budgets page and survive row edits.
          pricing: { input: 1, output: 5 },
          // Reasoning levels are authored in YAML or More settings and survive row edits.
          reasoning: { levels: ["low", "high"], default: "low" },
        }),
      );
      expect(mockStore.deleteModel).toHaveBeenCalledWith("anthropic");
    });
  });

  it("deletes old custom credential when renaming a model", async () => {
    keyStatusByService["model:anthropic"] = {
      has_key: true,
      source: "ui",
      masked_key: "sk-an...1234",
      api_key: "sk-anthropic-real",
    };

    render(<ModelConfig />);

    await waitFor(() => {
      expect(screen.getAllByText("Source: UI").length).toBeGreaterThan(0);
    });

    fireEvent.click(screen.getByText("anthropic"));

    const row = screen.getByDisplayValue("anthropic").closest("tr");
    if (!row) throw new Error("row not found");

    fireEvent.change(within(row).getByDisplayValue("anthropic"), {
      target: { value: "anthropic-renamed" },
    });
    fireEvent.click(within(row).getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/credentials/model:anthropic-renamed/copy-from/model:anthropic",
        { method: "POST" },
      );
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/credentials/model:anthropic",
        {
          method: "DELETE",
        },
      );
    });
  });

  it("keeps focus in model id input while typing", () => {
    render(<ModelConfig />);

    fireEvent.click(screen.getByText("anthropic"));

    const row = screen.getByDisplayValue("anthropic").closest("tr");
    if (!row) throw new Error("row not found");

    const modelIdInput = within(row).getByDisplayValue("claude-haiku-4-5");
    modelIdInput.focus();
    expect(modelIdInput).toHaveFocus();

    fireEvent.change(modelIdInput, {
      target: { value: "claude-haiku-4-5a" },
    });

    const updatedInput = within(row).getByDisplayValue("claude-haiku-4-5a");
    expect(updatedInput).toBe(modelIdInput);
    expect(updatedInput).toHaveFocus();
  });

  it.each([
    ["replaces", "http://localhost:11434/v1"],
    ["clears", ""],
    ["keeps", null],
  ])(
    "%s the model's Base URL and clears tags only on endpoint change",
    async (_edit, baseUrl) => {
      addModels({
        openai_local: {
          ...mockStore.config.models.openai_local,
          tags: ["local"],
        },
      });
      render(<ModelConfig />);

      expect(
        screen.getAllByText(
          (_, element) =>
            element?.textContent?.includes(
              "Endpoint: http://localhost:9292/v1",
            ) ?? false,
        ).length,
      ).toBeGreaterThan(0);
      expect(
        screen.getAllByText(
          (_, element) =>
            element?.textContent?.includes("Context window: 16,384") ?? false,
        ).length,
      ).toBeGreaterThan(0);

      fireEvent.click(screen.getByText("openai_local"));
      const row = screen.getByDisplayValue("openai_local").closest("tr");
      if (!row) throw new Error("row not found");

      expect(
        within(row).getByDisplayValue("http://localhost:9292/v1"),
      ).toBeTruthy();
      expect(within(row).getByDisplayValue("16384")).toBeTruthy();

      if (baseUrl !== null) {
        fireEvent.change(
          within(row).getByDisplayValue("http://localhost:9292/v1"),
          {
            target: { value: baseUrl },
          },
        );
      }
      fireEvent.change(within(row).getByDisplayValue("16384"), {
        target: { value: "32768" },
      });
      fireEvent.click(within(row).getByRole("button", { name: "Save" }));

      await waitFor(() => {
        expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
          ["models", "openai_local"],
          {
            provider: "openai",
            id: "gpt-5.6-terra",
            context_window: 32768,
            api: "responses",
            ...(baseUrl === null ? { tags: ["local"] } : {}),
            ...(baseUrl !== ""
              ? {
                  extra_kwargs: {
                    base_url: baseUrl ?? "http://localhost:9292/v1",
                  },
                }
              : {}),
          },
        );
      });
    },
  );

  it("clears OpenAI API selection when changing provider", async () => {
    render(<ModelConfig />);
    fireEvent.click(screen.getByText("openai_local"));
    const row = screen.getByDisplayValue("openai_local").closest("tr");
    if (!row) throw new Error("row not found");

    fireEvent.click(within(row).getAllByRole("combobox")[0]);
    fireEvent.click(screen.getByRole("option", { name: /Anthropic/i }));
    fireEvent.click(within(row).getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
        ["models", "openai_local"],
        {
          provider: "anthropic",
          id: "gpt-5.6-terra",
          context_window: 16384,
        },
      );
    });
  });

  describe("OpenRouter API selection", () => {
    const hostedSol = {
      provider: "openrouter",
      id: "openai/gpt-6.2-sol",
      api: "responses",
      context_window: 1050000,
      extra_kwargs: { reasoning_effort: "low" },
    };

    beforeEach(() => {
      vi.mocked(useConfigSchema).mockReturnValue({
        schema: configSchema as JsonSchema,
        error: null,
        retry: vi.fn(),
      });
    });

    it.each(["openrouter", "OpenRouter"])(
      "keeps Responses on the hosted Sol default when saving a display name (%s)",
      async (provider) => {
        const model = { ...hostedSol, provider };
        addModels({ default: model });
        render(<ModelConfig />);
        const row = editRow("default");
        fireEvent.change(within(row).getByLabelText("Display name"), {
          target: { value: "Sol" },
        });
        fireEvent.click(within(row).getByRole("button", { name: "Save" }));

        await waitFor(() => {
          expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
            ["models", "default"],
            { ...model, display_name: "Sol" },
          );
        });
      },
    );

    it("edits the API in More settings but clears it when switching to Anthropic", async () => {
      addModels({ default: hostedSol });
      render(<ModelConfig />);
      const row = editRow("default");
      fireEvent.click(
        screen.getByRole("button", { name: /More settings for default/ }),
      );
      const api = screen.getByRole("combobox", { name: "API" });
      expect(api).toHaveValue("responses");
      fireEvent.change(api, { target: { value: "chat_completions" } });
      expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
        ["models", "default", "api"],
        "chat_completions",
      );

      chooseProvider(row, /Anthropic/i);
      expect(screen.queryByRole("combobox", { name: "API" })).toBeNull();
      fireEvent.click(within(row).getByRole("button", { name: "Save" }));

      await waitFor(() => {
        expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
          ["models", "default"],
          {
            provider: "anthropic",
            id: hostedSol.id,
            context_window: hostedSol.context_window,
          },
        );
      });
    });
  });

  it("keeps a non-OpenAI model's base URL when its row is saved", async () => {
    const gateway = {
      provider: "anthropic",
      id: "claude-sonnet-5-5",
      extra_kwargs: { base_url: "https://gateway.example/anthropic" },
    };
    addModels({ gateway });
    render(<ModelConfig />);
    const row = editRow("gateway");

    fireEvent.click(within(row).getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
        ["models", "gateway"],
        gateway,
      );
    });
  });

  function addModels(models: Record<string, Record<string, unknown>>) {
    vi.mocked(useConfigStore).mockReturnValue({
      ...mockStore,
      config: {
        ...mockStore.config,
        models: { ...mockStore.config.models, ...models },
      },
    } as unknown as ReturnType<typeof useConfigStore>);
  }

  function addKeyedOpenAIModel(fields: Record<string, unknown>) {
    addModels({ keyed: { provider: "openai", id: "gpt-6-astra", ...fields } });
  }

  function editRow(modelName: string): HTMLElement {
    fireEvent.click(screen.getByText(modelName));
    const row = screen.getByDisplayValue(modelName).closest("tr");
    if (!row) throw new Error("row not found");
    return row;
  }

  function chooseProvider(row: HTMLElement, name: RegExp) {
    fireEvent.click(within(row).getAllByRole("combobox")[0]);
    fireEvent.click(screen.getByRole("option", { name }));
  }

  async function renderWithSavedKeyedModelKey() {
    keyStatusByService["model:keyed"] = {
      has_key: true,
      source: "ui",
      masked_key: "sk-op...1234",
    };
    render(<ModelConfig />);
    await waitFor(() => {
      expect(screen.getAllByText("Source: UI").length).toBeGreaterThan(0);
    });
  }

  function deleteCallsFor(service: string) {
    return fetchMock.mock.calls.filter(
      ([url, init]) =>
        url === `/api/credentials/${service}` &&
        typeof init === "object" &&
        init?.method === "DELETE",
    );
  }

  it.each([
    {
      provider: "ollama",
      target: /OpenAI/i,
      saved: "openai",
      fields: {},
    },
    {
      provider: "openai",
      target: /DeepSeek/i,
      saved: "deepseek",
      fields: {
        api_key: "sk-old",
        extra_kwargs: {
          temperature: 0.2,
          max_tokens: 1024,
          client_params: { api_key: "sk-old", timeout: 30 },
        },
      },
    },
    {
      provider: "openai",
      target: /OpenRouter/i,
      saved: "openrouter",
      fields: {
        extra_kwargs: {
          api_key: "sk-old",
          organization: "org-old",
          extra_headers: { "x-gateway": "old" },
          default_query: { key: "old" },
          client_params: {
            default_query: { key: "old" },
            auth_token: "old-token",
            access_token: "old-token",
          },
        },
      },
    },
    {
      provider: "anthropic",
      target: /OpenAI/i,
      saved: "openai",
      fields: {
        extra_kwargs: {
          base_url: "https://gateway.example/anthropic",
          auth_token: "old-token",
          default_headers: { "x-gateway": "old" },
          client_params: {
            base_url: "https://gateway.example/v1",
            default_headers: { "x-gateway": "old" },
          },
        },
      },
    },
    {
      provider: "vertexai_claude",
      target: /Anthropic/i,
      saved: "anthropic",
      fields: {
        extra_kwargs: {
          project_id: "old-project",
          region: "us-east5",
          client_params: { credentials: { token: "old-token" } },
        },
      },
    },
    {
      provider: "bedrock_claude",
      target: /Anthropic/i,
      saved: "anthropic",
      fields: {
        extra_kwargs: {
          aws_access_key: "old-access",
          aws_secret_key: "old-secret",
          aws_session_token: "old-session",
          aws_profile: "old-profile",
          aws_region: "us-west-2",
        },
      },
    },
    {
      provider: "azure",
      target: /OpenAI/i,
      saved: "openai",
      fields: {
        extra_kwargs: {
          azure_endpoint: "https://old.openai.azure.com",
          api_version: "2024-10-21",
          azure_deployment: "old-deployment",
          azure_ad_token: "old-token",
        },
      },
    },
    {
      provider: "google",
      target: /Vertex AI Claude/i,
      saved: "vertexai_claude",
      fields: {
        extra_kwargs: {
          vertexai: true,
          project_id: "old-project",
          location: "eu",
        },
      },
    },
  ])(
    "drops the old provider's settings when changing from $provider to $saved",
    async ({ provider, target, saved, fields }) => {
      addModels({
        switched: {
          provider,
          id: "old-model",
          tags: ["local"],
          display_name: "Switched",
          context_window: 16384,
          ...fields,
        },
      });
      render(<ModelConfig />);
      const row = editRow("switched");
      chooseProvider(row, target);
      fireEvent.click(within(row).getByRole("button", { name: "Save" }));

      await waitFor(() => {
        expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
          ["models", "switched"],
          {
            provider: saved,
            id: "old-model",
            display_name: "Switched",
            context_window: 16384,
          },
        );
      });
    },
  );

  it("keeps the Base URL when the provider is switched away and back before saving", async () => {
    render(<ModelConfig />);
    const row = editRow("openai_local");
    chooseProvider(row, /Anthropic/i);
    chooseProvider(row, /OpenAI/i);
    fireEvent.click(within(row).getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
        ["models", "openai_local"],
        mockStore.config.models.openai_local,
      );
    });
  });

  it("clears a saved dashboard key when changing provider", async () => {
    addKeyedOpenAIModel({});
    await renderWithSavedKeyedModelKey();

    const row = editRow("keyed");
    chooseProvider(row, /DeepSeek/i);
    expect(
      within(row).getByText(
        "Custom key will be removed on save because the provider changed.",
      ),
    ).toBeTruthy();
    fireEvent.click(within(row).getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(deleteCallsFor("model:keyed")).toHaveLength(1);
    });
  });

  it.each([
    { provider: /DeepSeek/i, newKey: "paste" },
    { provider: /DeepSeek/i, newKey: "reuse" },
    { provider: /Ollama/i, newKey: "none" },
  ])(
    "removes the old saved key once when a renamed model switches provider ($newKey)",
    async ({ provider, newKey }) => {
      addModels({
        keyed: { provider: "openai", id: "gpt-6-astra" },
        deepseek_other: { provider: "deepseek", id: "deepseek-flash" },
      });
      keyStatusByService["model:deepseek_other"] = {
        has_key: true,
        source: "ui",
        masked_key: "sk-ds...0000",
      };
      await renderWithSavedKeyedModelKey();

      const row = editRow("keyed");
      fireEvent.change(within(row).getByDisplayValue("keyed"), {
        target: { value: "keyed2" },
      });
      chooseProvider(row, provider);
      if (newKey === "paste") {
        fireEvent.change(
          within(row).getByPlaceholderText("Paste new API key"),
          {
            target: { value: "sk-new" },
          },
        );
      } else if (newKey === "reuse") {
        const reuseTrigger = within(row)
          .getByText("Reuse from same provider")
          .closest("button");
        if (!reuseTrigger) throw new Error("reuse trigger not found");
        fireEvent.click(reuseTrigger);
        fireEvent.click(
          screen.getByRole("option", { name: /deepseek_other/i }),
        );
      }
      fireEvent.click(within(row).getByRole("button", { name: "Save" }));

      await waitFor(() => {
        expect(mockStore.deleteModel).toHaveBeenCalledWith("keyed");
      });
      expect(deleteCallsFor("model:keyed")).toHaveLength(1);
    },
  );

  it("keeps the saved key when the provider is switched back before saving", async () => {
    addKeyedOpenAIModel({ api_key: "sk-openai-config" });
    await renderWithSavedKeyedModelKey();

    const row = editRow("keyed");
    chooseProvider(row, /DeepSeek/i);
    chooseProvider(row, /OpenAI/i);
    expect(
      within(row).getByText("This model keeps its saved custom key."),
    ).toBeTruthy();
    fireEvent.click(within(row).getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
        ["models", "keyed"],
        {
          provider: "openai",
          id: "gpt-6-astra",
          api_key: "sk-openai-config",
        },
      );
    });
    expect(deleteCallsFor("model:keyed")).toHaveLength(0);
  });

  it("shows no key status for providers that authenticate without a key", async () => {
    addModels({
      codex_model: { provider: "codex", id: "gpt-6-astra" },
      vertex_model: { provider: "vertexai_claude", id: "claude-opus-5" },
    });
    keyStatusByService["vertexai_claude"] = { has_key: true };
    render(<ModelConfig />);

    for (const modelName of ["codex_model", "vertex_model"]) {
      const row = screen.getByText(modelName).closest("tr");
      if (!row) throw new Error("row not found");
      expect(within(row).getByText("N/A")).toBeTruthy();
    }
    fireEvent.click(screen.getByText("vertex_model"));
    const row = screen.getByDisplayValue("vertex_model").closest("tr");
    if (!row) throw new Error("row not found");
    expect(within(row).getByText(/^No key needed for/)).toBeTruthy();
    expect(within(row).queryByPlaceholderText("Paste new API key")).toBeNull();
  });

  it("shows and edits optional model tokens for GitHub Copilot aliases", async () => {
    addModels({
      copilot_empty: { provider: "github_copilot", id: "test-model" },
      copilot_saved: { provider: "github-copilot", id: "test-model" },
      copilot_config: {
        provider: "copilot",
        id: "test-model",
        api_key: "configured-token",
      },
    });
    keyStatusByService["model:copilot_saved"] = {
      has_key: true,
      source: "ui",
      masked_key: "tok...1234",
    };
    render(<ModelConfig />);

    const saved = within(screen.getByRole("row", { name: /copilot_saved/ }));
    expect(await saved.findByText("tok...1234")).toBeInTheDocument();
    const configured = within(
      screen.getByRole("row", { name: /copilot_config/ }),
    );
    expect(configured.getByText("Config key")).toBeInTheDocument();
    expect(configured.queryByTitle("Copy API key")).not.toBeInTheDocument();
    const empty = within(screen.getByRole("row", { name: /copilot_empty/ }));
    expect(empty.getByText("N/A")).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalledWith(
      expect.stringMatching(/\/credentials\/(github[_-]copilot|copilot)\//),
    );
    expect(screen.getByRole("table").closest("[aria-busy]")).toHaveAttribute(
      "aria-busy",
      "false",
    );

    const editingSaved = within(editRow("copilot_saved"));
    fireEvent.click(
      editingSaved.getByRole("button", { name: "Clear custom key" }),
    );
    expect(
      editingSaved.getByText(/otherwise the host login/),
    ).toBeInTheDocument();
    delete keyStatusByService["model:copilot_saved"];
    fireEvent.click(editingSaved.getByRole("button", { name: "Save" }));
    expect(await saved.findByText("N/A")).toBeInTheDocument();
    expect(deleteCallsFor("model:copilot_saved")).toHaveLength(1);

    const editingEmpty = within(editRow("copilot_empty"));
    fireEvent.change(editingEmpty.getByPlaceholderText("Paste new API key"), {
      target: { value: "replacement-token" },
    });
    fireEvent.click(editingEmpty.getByRole("button", { name: "Save" }));
    await waitFor(() => {
      expect(editingEmpty.queryByRole("button", { name: "Save" })).toBeNull();
    });
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/credentials/model:copilot_empty/api-key",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({
          service: "model:copilot_empty",
          api_key: "replacement-token",
          key_name: "api_key",
        }),
      }),
    );
  });

  it("labels a config.yaml key without offering to copy it", async () => {
    addKeyedOpenAIModel({ api_key: "sk-openai-config" });
    keyStatusByService["openai"] = {
      has_key: true,
      masked_key: "sk-en...5678",
    };
    render(<ModelConfig />);

    const row = screen.getByText("keyed").closest("tr");
    const providerKeyRow = screen.getByText("openai_local").closest("tr");
    if (!row || !providerKeyRow) throw new Error("row not found");
    await waitFor(() => {
      expect(within(providerKeyRow).getByText("Provider key")).toBeTruthy();
    });
    expect(within(row).getByText("Config key")).toBeTruthy();
    expect(within(row).queryByText("Provider key")).toBeNull();
    expect(within(row).queryByTitle("Copy API key")).toBeNull();
  });

  it("shows API key source labels", async () => {
    keyStatusByService["model:anthropic"] = {
      has_key: true,
      source: "ui",
      masked_key: "sk-an...1234",
      api_key: "sk-anthropic-real",
    };
    keyStatusByService["openrouter"] = {
      has_key: true,
      masked_key: "sk-en...5678",
      api_key: "sk-openrouter-env-real",
    };

    render(<ModelConfig />);

    await waitFor(() => {
      expect(screen.getAllByText("Source: UI").length).toBeGreaterThan(0);
      expect(
        screen.getAllByText(
          (_, element) =>
            element?.textContent?.includes("Source: .env") ?? false,
        ).length,
      ).toBeGreaterThan(0);
    });
  });

  it("reuses key from another same-provider model", async () => {
    render(<ModelConfig />);

    fireEvent.click(screen.getByText("openrouter"));

    const row = screen.getByDisplayValue("openrouter").closest("tr");
    if (!row) throw new Error("row not found");

    await waitFor(() => {
      expect(within(row).getByText("Reuse from same provider")).toBeTruthy();
    });

    const reuseTrigger = within(row)
      .getByText("Reuse from same provider")
      .closest("button");
    if (!reuseTrigger) throw new Error("reuse trigger not found");

    fireEvent.click(reuseTrigger);
    fireEvent.click(screen.getByRole("option", { name: /openrouter_backup/i }));
    fireEvent.click(within(row).getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/credentials/model:openrouter/copy-from/model:openrouter_backup",
        { method: "POST" },
      );
    });
  });

  it("copies API key via copy button", async () => {
    keyStatusByService["model:anthropic"] = {
      has_key: true,
      source: "ui",
      masked_key: "sk-an...1234",
      api_key: "sk-anthropic-real",
    };

    render(<ModelConfig />);

    const row = screen.getByText("anthropic").closest("tr");
    if (!row) throw new Error("row not found");

    await waitFor(() => {
      expect(within(row).getByTitle("Copy API key")).toBeTruthy();
    });

    fireEvent.click(within(row).getByTitle("Copy API key"));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/credentials/model:anthropic/api-key?key_name=api_key&include_value=true",
      );
      expect(writeTextMock).toHaveBeenCalledWith("sk-anthropic-real");
    });
  });

  it("asks before leaving the page drops an edited row", () => {
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(false);
    render(<ModelConfig />);

    fireEvent.click(screen.getByText("anthropic"));
    expect(confirmLeavingUnsavedDrafts()).toBe(true);

    fireEvent.change(screen.getByDisplayValue("claude-haiku-4-5"), {
      target: { value: "claude-sonnet-5" },
    });

    expect(confirmLeavingUnsavedDrafts()).toBe(false);
    expect(confirmSpy).toHaveBeenCalledWith("Discard unsaved changes?");
    confirmSpy.mockRestore();
  });

  it("asks before leaving the page drops a model being added", () => {
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(false);
    render(<ModelConfig />);

    fireEvent.click(screen.getByRole("button", { name: /add model/i }));
    expect(confirmLeavingUnsavedDrafts()).toBe(true);

    fireEvent.change(screen.getByPlaceholderText("model name"), {
      target: { value: "new-model" },
    });

    expect(confirmLeavingUnsavedDrafts()).toBe(false);
    expect(confirmSpy).toHaveBeenCalledWith("Discard unsaved changes?");
    confirmSpy.mockRestore();
  });

  it("adds a model using the top add row", async () => {
    render(<ModelConfig />);

    fireEvent.click(screen.getByRole("button", { name: /add model/i }));

    expect(
      screen.getByText(
        "No custom key provided. This model will use the provider key (for example from .env) when available.",
      ),
    ).toBeTruthy();

    fireEvent.change(screen.getByPlaceholderText("model name"), {
      target: { value: "new-model" },
    });
    fireEvent.change(screen.getByPlaceholderText("provider model id"), {
      target: { value: "openai/gpt-5.6-terra" },
    });
    fireEvent.change(screen.getByPlaceholderText("optional context window"), {
      target: { value: "200000" },
    });

    fireEvent.click(screen.getByRole("button", { name: /^Add$/ }));

    await waitFor(() => {
      expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
        ["models", "new-model"],
        {
          provider: "openrouter",
          id: "openai/gpt-5.6-terra",
          context_window: 200000,
        },
      );
    });
  });

  it("accepts empty base URL for OpenAI and saves no endpoint of its own", async () => {
    render(<ModelConfig />);

    fireEvent.click(screen.getByRole("button", { name: /add model/i }));
    const addRow = screen.getByPlaceholderText("model name").closest("tr");
    if (!addRow) throw new Error("add row not found");

    fireEvent.click(within(addRow).getAllByRole("combobox")[0]);
    selectOpenAIOption();

    fireEvent.change(within(addRow).getByPlaceholderText("model name"), {
      target: { value: "openai_default" },
    });
    fireEvent.change(within(addRow).getByPlaceholderText("provider model id"), {
      target: { value: "gpt-5.6-terra" },
    });

    expect(
      within(addRow).getByPlaceholderText("https://api.openai.com/v1"),
    ).toBeTruthy();
    expect(within(addRow).getByText(/^Empty uses/).textContent).toBe(
      "Empty uses OPENAI_BASE_URL, else https://api.openai.com/v1.",
    );
    fireEvent.click(screen.getByRole("button", { name: /^Add$/ }));

    await waitFor(() => {
      expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
        ["models", "openai_default"],
        {
          provider: "openai",
          id: "gpt-5.6-terra",
        },
      );
    });
  });

  it("validates custom OpenAI base URL on add", async () => {
    const { toast } = await import("@/components/ui/toaster");

    render(<ModelConfig />);

    fireEvent.click(screen.getByRole("button", { name: /add model/i }));
    const addRow = screen.getByPlaceholderText("model name").closest("tr");
    if (!addRow) throw new Error("add row not found");

    fireEvent.click(within(addRow).getAllByRole("combobox")[0]);
    selectOpenAIOption();

    fireEvent.change(within(addRow).getByPlaceholderText("model name"), {
      target: { value: "openai_compat" },
    });
    fireEvent.change(within(addRow).getByPlaceholderText("provider model id"), {
      target: { value: "gpt-5.6-terra" },
    });
    fireEvent.change(
      within(addRow).getByPlaceholderText("https://api.openai.com/v1"),
      {
        target: { value: "not-a-url" },
      },
    );

    fireEvent.click(screen.getByRole("button", { name: /^Add$/ }));

    await waitFor(() => {
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Error",
          description: "Base URL must be a valid http(s) URL",
          variant: "destructive",
        }),
      );
    });
  });

  it("rejects a model name its dashboard key cannot be stored under on add", async () => {
    const { toast } = await import("@/components/ui/toaster");

    render(<ModelConfig />);

    fireEvent.click(screen.getByRole("button", { name: /add model/i }));
    const addRow = screen.getByPlaceholderText("model name").closest("tr");
    if (!addRow) throw new Error("add row not found");

    fireEvent.change(within(addRow).getByPlaceholderText("model name"), {
      target: { value: "gpt-6.1" },
    });
    fireEvent.change(within(addRow).getByPlaceholderText("provider model id"), {
      target: { value: "openai/gpt-6.1-sol" },
    });
    fireEvent.change(within(addRow).getByPlaceholderText("Paste new API key"), {
      target: { value: "sk-new" },
    });

    fireEvent.click(screen.getByRole("button", { name: /^Add$/ }));

    await waitFor(() => {
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Error",
          description:
            "Model name can only include letters, numbers, colon, underscore, and hyphen",
          variant: "destructive",
        }),
      );
    });
    expect(mockStore.updateConfigValue).not.toHaveBeenCalled();
    expect(
      fetchMock.mock.calls.some(
        ([, init]) => (init as RequestInit | undefined)?.method === "POST",
      ),
    ).toBe(false);
  });

  it("rejects renaming a model to a name its dashboard key cannot be stored under", async () => {
    const { toast } = await import("@/components/ui/toaster");

    render(<ModelConfig />);

    fireEvent.click(screen.getByText("anthropic"));
    const row = screen.getByDisplayValue("anthropic").closest("tr");
    if (!row) throw new Error("row not found");

    fireEvent.change(within(row).getByDisplayValue("anthropic"), {
      target: { value: "claude 5.5" },
    });
    fireEvent.click(within(row).getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({
          description:
            "Model name can only include letters, numbers, colon, underscore, and hyphen",
        }),
      );
    });
    expect(mockStore.updateConfigValue).not.toHaveBeenCalled();
    expect(mockStore.deleteModel).not.toHaveBeenCalled();
  });

  it("saves custom OpenAI base URL on add", async () => {
    render(<ModelConfig />);

    fireEvent.click(screen.getByRole("button", { name: /add model/i }));
    const addRow = screen.getByPlaceholderText("model name").closest("tr");
    if (!addRow) throw new Error("add row not found");

    fireEvent.click(within(addRow).getAllByRole("combobox")[0]);
    selectOpenAIOption();

    fireEvent.change(within(addRow).getByPlaceholderText("model name"), {
      target: { value: "openai_compat" },
    });
    fireEvent.change(within(addRow).getByPlaceholderText("provider model id"), {
      target: { value: "gpt-5.6-terra" },
    });
    fireEvent.change(
      within(addRow).getByPlaceholderText("https://api.openai.com/v1"),
      {
        target: { value: "http://localhost:9292/v1" },
      },
    );

    fireEvent.click(screen.getByRole("button", { name: /^Add$/ }));

    await waitFor(() => {
      expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
        ["models", "openai_compat"],
        {
          provider: "openai",
          id: "gpt-5.6-terra",
          extra_kwargs: { base_url: "http://localhost:9292/v1" },
        },
      );
    });
  });

  it("shows immediate feedback when clearing a custom key", async () => {
    keyStatusByService["model:anthropic"] = {
      has_key: true,
      source: "ui",
      masked_key: "sk-an...1234",
      api_key: "sk-anthropic-real",
    };

    render(<ModelConfig />);

    await waitFor(() => {
      expect(screen.getAllByText("Source: UI").length).toBeGreaterThan(0);
    });

    fireEvent.click(screen.getByText("anthropic"));
    const row = screen.getByDisplayValue("anthropic").closest("tr");
    if (!row) throw new Error("row not found");

    fireEvent.click(
      within(row).getByRole("button", { name: "Clear custom key" }),
    );

    expect(
      within(row).getByText("Custom key will be removed on save."),
    ).toBeTruthy();
    expect(
      within(row).getByRole("button", { name: "Undo clear key" }),
    ).toBeTruthy();

    fireEvent.click(within(row).getByRole("button", { name: "Save" }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/credentials/model:anthropic",
        {
          method: "DELETE",
        },
      );
    });
  });

  it("deletes custom key only once when clearing key and renaming model", async () => {
    keyStatusByService["model:anthropic"] = {
      has_key: true,
      source: "ui",
      masked_key: "sk-an...1234",
      api_key: "sk-anthropic-real",
    };

    render(<ModelConfig />);

    await waitFor(() => {
      expect(screen.getAllByText("Source: UI").length).toBeGreaterThan(0);
    });

    fireEvent.click(screen.getByText("anthropic"));
    const row = screen.getByDisplayValue("anthropic").closest("tr");
    if (!row) throw new Error("row not found");

    fireEvent.change(within(row).getByDisplayValue("anthropic"), {
      target: { value: "anthropic-cleared" },
    });
    fireEvent.click(
      within(row).getByRole("button", { name: "Clear custom key" }),
    );
    fireEvent.click(within(row).getByRole("button", { name: "Save" }));

    await waitFor(() => {
      const deleteCalls = fetchMock.mock.calls.filter(
        ([url, init]) =>
          url === "/api/credentials/model:anthropic" &&
          typeof init === "object" &&
          init?.method === "DELETE",
      );
      expect(deleteCalls).toHaveLength(1);
      expect(fetchMock).not.toHaveBeenCalledWith(
        "/api/credentials/model:anthropic-cleared/copy-from/model:anthropic",
        { method: "POST" },
      );
    });
  });

  it("deletes non-default models and keeps default protected", () => {
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true);

    render(<ModelConfig />);

    const nonDefaultRow = screen.getByText("openrouter").closest("tr");
    const defaultRow = screen.getByText("default").closest("tr");
    if (!nonDefaultRow || !defaultRow) throw new Error("rows not found");

    fireEvent.click(within(nonDefaultRow).getByTitle("Delete"));
    expect(mockStore.deleteModel).toHaveBeenCalledWith("openrouter");

    expect(within(defaultRow).queryByTitle("Delete")).toBeNull();

    confirmSpy.mockRestore();
  });

  it("shows a toast when Save All Changes is superseded by newer draft edits", async () => {
    mockStore.saveConfig.mockResolvedValueOnce({ status: "stale" });
    const user = userEvent.setup();

    render(<ModelConfig />);

    await user.click(screen.getByRole("button", { name: "Save All Changes" }));

    const { toast } = await import("@/components/ui/toaster");
    await waitFor(() => {
      expect(mockStore.saveConfig).toHaveBeenCalledTimes(1);
      expect(toast).toHaveBeenCalledWith({
        title: "Save Failed",
        description: "Save was superseded by newer draft edits.",
        variant: "destructive",
      });
    });
  });

  it("edits model fields the table does not render through More settings", () => {
    vi.mocked(useConfigStore).mockReturnValue({
      ...mockStore,
      agents: [],
      rooms: [],
      diagnostics: [],
    } as never);
    vi.mocked(useConfigSchema).mockReturnValue({
      schema: {
        type: "object",
        properties: {},
        $defs: {
          ModelConfig: {
            type: "object",
            properties: {
              provider: { type: "string" },
              host: {
                anyOf: [{ type: "string" }, { type: "null" }],
                default: null,
                description: "Optional host URL (e.g., for Ollama)",
              },
            },
          },
        },
      },
      error: null,
      retry: vi.fn(),
    });

    render(<ModelConfig />);
    fireEvent.click(screen.getByText("default"));
    fireEvent.click(
      screen.getByRole("button", { name: /More settings for default/ }),
    );
    fireEvent.change(screen.getByLabelText("Host"), {
      target: { value: "http://ollama:11434" },
    });

    expect(mockStore.updateConfigValue).toHaveBeenLastCalledWith(
      ["models", "default", "host"],
      "http://ollama:11434",
    );
  });

  it("hides More settings fields that saving the row drops for its provider", () => {
    vi.mocked(useConfigStore).mockReturnValue({
      ...mockStore,
      agents: [],
      rooms: [],
      diagnostics: [],
    } as never);
    vi.mocked(useConfigSchema).mockReturnValue({
      schema: {
        type: "object",
        properties: {},
        $defs: {
          ModelConfig: {
            type: "object",
            properties: {
              provider: { type: "string" },
              api: {
                anyOf: [{ type: "string" }, { type: "null" }],
                default: null,
              },
              host: {
                anyOf: [{ type: "string" }, { type: "null" }],
                default: null,
              },
              extra_kwargs: { anyOf: [{ type: "object" }, { type: "null" }] },
            },
          },
        },
      },
      error: null,
      retry: vi.fn(),
    });

    render(<ModelConfig />);
    fireEvent.click(screen.getByText("openai_local"));
    expect(
      screen.getByRole("button", { name: /More settings for openai_local/ }),
    ).toHaveTextContent("API, Extra kwargs");

    const row = screen.getByDisplayValue("openai_local").closest("tr");
    if (!row) throw new Error("row not found");
    fireEvent.click(within(row).getByRole("button", { name: "Cancel" }));
    fireEvent.click(screen.getByText("default"));
    expect(
      screen.getByRole("button", { name: /More settings for default/ }),
    ).toHaveTextContent("Host, Extra kwargs");
  });

  describe("while More settings edit the model being edited", () => {
    it("clears trust tags on a Base URL edit before Save All Changes", () => {
      const model = mockStore.config.models.openai_local;
      addModels({ openai_local: { ...model, tags: ["local"] } });
      vi.mocked(useConfigSchema).mockReturnValue({
        schema: configSchema as JsonSchema,
        error: null,
        retry: vi.fn(),
      });
      render(<ModelConfig />);
      editRow("openai_local");
      fireEvent.click(
        screen.getByRole("button", { name: /More settings for openai_local/ }),
      );
      fireEvent.click(
        screen.getByRole("button", { name: "Show extra kwargs" }),
      );
      const editor = screen.getByLabelText("Extra kwargs YAML");
      fireEvent.change(editor, {
        target: { value: "base_url: https://gateway.example/v1" },
      });
      fireEvent.blur(editor);

      expect(mockStore.updateConfigValue).toHaveBeenLastCalledWith(
        ["models", "openai_local"],
        {
          ...model,
          extra_kwargs: { base_url: "https://gateway.example/v1" },
        },
      );
    });

    const openAIClient = { base_url: "http://trusted:9292/v1" };
    const ollamaClient = { host: "http://trusted-ollama:11434" };
    it.each([
      {
        edit: "OpenAI client URL change",
        provider: "openai",
        before: { client_params: openAIClient },
        after: { client_params: { base_url: "https://gateway.example/v1" } },
      },
      {
        edit: "OpenAI client URL removal",
        provider: "openai",
        before: { client_params: openAIClient },
        after: { client_params: {} },
      },
      {
        edit: "Ollama client host change",
        provider: "ollama",
        before: { client_params: ollamaClient },
        after: { client_params: { host: "http://other-ollama:11434" } },
      },
      {
        edit: "Azure endpoint change",
        provider: "azure",
        before: { azure_endpoint: "https://trusted.openai.azure.com" },
        after: { azure_endpoint: "https://other.openai.azure.com" },
      },
      {
        edit: "Ollama client timeout change",
        provider: "ollama",
        before: { client_params: ollamaClient },
        after: { client_params: { ...ollamaClient, timeout: 20 } },
        preservesTags: true,
      },
    ])(
      "applies trust tags after $edit before Save All Changes",
      async ({ provider, before, after, preservesTags }) => {
        const model = { provider, id: "test-model" };
        addModels({
          gateway: { ...model, extra_kwargs: before, tags: ["trusted"] },
        });
        vi.mocked(useConfigSchema).mockReturnValue({
          schema: configSchema as JsonSchema,
          error: null,
          retry: vi.fn(),
        });
        render(<ModelConfig />);
        editRow("gateway");
        fireEvent.click(
          screen.getByRole("button", { name: /More settings for gateway/ }),
        );
        fireEvent.click(
          screen.getByRole("button", { name: "Show extra kwargs" }),
        );
        const editor = screen.getByLabelText("Extra kwargs YAML");
        fireEvent.change(editor, { target: { value: JSON.stringify(after) } });
        fireEvent.blur(editor);
        fireEvent.click(
          screen.getByRole("button", { name: "Save All Changes" }),
        );

        await waitFor(() =>
          expect(mockStore.saveConfig).toHaveBeenCalledOnce(),
        );
        expect(mockStore.updateConfigValue).toHaveBeenCalledBefore(
          mockStore.saveConfig,
        );
        if (preservesTags) {
          expect(mockStore.updateConfigValue).toHaveBeenLastCalledWith(
            ["models", "gateway", "extra_kwargs"],
            after,
          );
        } else {
          expect(mockStore.updateConfigValue).toHaveBeenLastCalledWith(
            ["models", "gateway"],
            { ...model, extra_kwargs: after },
          );
        }
      },
    );

    it("clears Ollama trust tags when saving a changed Host in More settings", async () => {
      const model = {
        ...mockStore.config.models.default,
        host: "http://trusted-ollama:11434",
      };
      addModels({ default: { ...model, tags: ["local"] } });
      vi.mocked(useConfigSchema).mockReturnValue({
        schema: configSchema as JsonSchema,
        error: null,
        retry: vi.fn(),
      });
      render(<ModelConfig />);
      editRow("default");
      fireEvent.click(
        screen.getByRole("button", { name: /More settings for default/ }),
      );
      fireEvent.change(screen.getByLabelText("Host"), {
        target: { value: "http://new-ollama:11434" },
      });
      fireEvent.click(screen.getByRole("button", { name: "Save All Changes" }));

      await waitFor(() => expect(mockStore.saveConfig).toHaveBeenCalledOnce());
      expect(mockStore.updateConfigValue).toHaveBeenLastCalledWith(
        ["models", "default"],
        { ...model, host: "http://new-ollama:11434" },
      );
    });

    const withEditedExtraKwargs = () => ({
      ...mockStore,
      config: {
        ...mockStore.config,
        models: {
          ...mockStore.config.models,
          openai_local: {
            ...mockStore.config.models.openai_local,
            extra_kwargs: {
              base_url: "http://proxy:8080/v1",
              temperature: 0.2,
            },
          },
        },
      },
    });

    it("keeps the More settings base URL when the row's Base URL is untouched", async () => {
      const { rerender } = render(<ModelConfig />);
      fireEvent.click(screen.getByText("openai_local"));
      vi.mocked(useConfigStore).mockReturnValue(
        withEditedExtraKwargs() as never,
      );
      rerender(<ModelConfig />);

      const row = screen.getByDisplayValue("openai_local").closest("tr");
      if (!row) throw new Error("row not found");
      fireEvent.click(within(row).getByRole("button", { name: "Save" }));

      await waitFor(() => {
        expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
          ["models", "openai_local"],
          expect.objectContaining({
            extra_kwargs: {
              base_url: "http://proxy:8080/v1",
              temperature: 0.2,
            },
          }),
        );
      });
    });

    const gateway = { provider: "openai", id: "gpt-6-astra" };

    // Show the gateway model as the store holds it once More settings
    // committed `extraKwargs`, with the forms built from the real schema.
    function commitGateway(extraKwargs: Record<string, unknown>) {
      vi.mocked(useConfigSchema).mockReturnValue({
        schema: configSchema as JsonSchema,
        error: null,
        retry: vi.fn(),
      });
      addModels({ gateway: { ...gateway, extra_kwargs: extraKwargs } });
    }

    function editExtraKwargs(
      rerender: (ui: ReactElement) => void,
      extraKwargs: Record<string, unknown>,
    ) {
      const reveal = screen.queryByRole("button", {
        name: "Show extra kwargs",
      });
      if (reveal) fireEvent.click(reveal);
      const editor = screen.getByLabelText("Extra kwargs YAML");
      fireEvent.change(editor, {
        target: { value: JSON.stringify(extraKwargs) },
      });
      fireEvent.blur(editor);
      commitGateway(extraKwargs);
      rerender(<ModelConfig />);
    }

    // Switch the gateway row to Anthropic, then apply `edits` in More settings.
    function switchGatewayAndEdit(edits: Record<string, unknown>[]) {
      const { rerender } = render(<ModelConfig />);
      chooseProvider(editRow("gateway"), /Anthropic/i);
      fireEvent.click(
        screen.getByRole("button", { name: /More settings for gateway/ }),
      );
      for (const extraKwargs of edits) {
        editExtraKwargs(rerender, extraKwargs);
      }
    }

    function saveGatewayRow() {
      const row = screen.getByDisplayValue("gateway").closest("tr");
      if (!row) throw new Error("row not found");
      fireEvent.click(within(row).getByRole("button", { name: "Save" }));
    }

    const endpoints = {
      base_url: "http://localhost:9292/v1",
      client_params: { base_url: "https://gateway.example/v1" },
    };

    it.each([
      {
        outcome: "keeps a new base URL",
        start: { base_url: "http://localhost:9292/v1" },
        edits: [{ base_url: "http://proxy:8080/v1", temperature: 0.2 }],
        saved: { base_url: "http://proxy:8080/v1", temperature: 0.2 },
      },
      {
        outcome: "keeps the old client_params base URL set again",
        start: { client_params: { base_url: "https://gateway.example/v1" } },
        edits: [
          {},
          { client_params: { base_url: "https://gateway.example/v1" } },
        ],
        saved: { client_params: { base_url: "https://gateway.example/v1" } },
      },
      {
        outcome: "keeps a gateway and its client_params key",
        start: {},
        edits: [
          {
            client_params: {
              base_url: "https://gateway.example/v1",
              api_key: "sk-gateway",
            },
          },
        ],
        saved: {
          client_params: {
            base_url: "https://gateway.example/v1",
            api_key: "sk-gateway",
          },
        },
      },
      {
        outcome: "keeps an API key it sets",
        start: {},
        edits: [{ api_key: "sk-typed" }],
        saved: { api_key: "sk-typed" },
      },
      {
        outcome: "keeps the headers it changes and drops the old ones",
        start: {
          default_headers: { "x-gateway": "old" },
          auth_token: "old-token",
          client_params: {
            default_headers: { "x-gateway": "old", authorization: "old" },
          },
        },
        edits: [
          {
            default_headers: { "x-gateway": "old" },
            auth_token: "old-token",
            client_params: {
              default_headers: { "x-gateway": "new", authorization: "old" },
            },
          },
        ],
        saved: { client_params: { default_headers: { "x-gateway": "new" } } },
      },
      {
        outcome: "drops the old endpoints when it sets only other keys",
        start: endpoints,
        edits: [{ ...endpoints, temperature: 0.2 }],
        saved: { temperature: 0.2 },
      },
      {
        outcome: "saves no extra_kwargs when it only removes a key",
        start: { client_params: { base_url: "https://gateway.example/v1" } },
        edits: [{ client_params: {} }],
        saved: undefined,
      },
    ])(
      "$outcome in More settings after the row's provider changed",
      async ({ start, edits, saved }) => {
        commitGateway(start);
        switchGatewayAndEdit(edits);
        saveGatewayRow();

        await waitFor(() => {
          expect(mockStore.updateConfigValue).toHaveBeenCalledWith(
            ["models", "gateway"],
            { ...gateway, provider: "anthropic", extra_kwargs: saved },
          );
        });
      },
    );

    it.each([
      {
        setting: "an old api_key",
        fields: { api_key: "sk-old" },
        edits: [],
        hint: "the provider key",
      },
      {
        setting: "an old extra_kwargs.api_key",
        fields: { extra_kwargs: { api_key: "sk-old" } },
        edits: [],
        hint: "the provider key",
      },
      {
        setting: "an extra_kwargs.api_key set in this edit",
        fields: { extra_kwargs: {} },
        edits: [{ api_key: "sk-typed" }],
        hint: "its config.yaml key",
      },
    ])(
      "says the model uses $hint after the row's provider changed with $setting",
      ({ fields, edits, hint }) => {
        commitGateway({});
        addModels({ gateway: { ...gateway, ...fields } });
        switchGatewayAndEdit(edits);

        const row = screen.getByDisplayValue("gateway").closest("tr");
        if (!row) throw new Error("row not found");
        expect(
          within(row).getByText(new RegExp(`will use ${hint}`)),
        ).toBeTruthy();
      },
    );

    it("drops an endpoint More settings set in an earlier row edit when the provider changes", async () => {
      const proxy = { base_url: "http://proxy:8080/v1" };
      commitGateway({});
      const { rerender } = render(<ModelConfig />);
      editRow("gateway");
      fireEvent.click(
        screen.getByRole("button", { name: /More settings for gateway/ }),
      );
      editExtraKwargs(rerender, proxy);
      saveGatewayRow();
      await waitFor(() => {
        expect(screen.queryByDisplayValue("gateway")).toBeNull();
      });

      chooseProvider(editRow("gateway"), /Anthropic/i);
      saveGatewayRow();

      await waitFor(() => {
        expect(mockStore.updateConfigValue).toHaveBeenLastCalledWith(
          ["models", "gateway"],
          { ...gateway, provider: "anthropic" },
        );
      });
    });

    it("reverts only the More settings edits made since the last save", () => {
      const updateConfigValue = vi.fn();
      const { rerender } = render(<ModelConfig />);
      fireEvent.click(screen.getByText("openai_local"));
      // A save committed the edited model, whatever its result status, and
      // a later edit changed it again.
      const committed = withEditedExtraKwargs().config;
      const draft = {
        ...committed,
        models: {
          ...committed.models,
          openai_local: {
            ...committed.models.openai_local,
            extra_kwargs: {
              base_url: "http://proxy:8080/v1",
              temperature: 0.5,
            },
          },
        },
      };
      vi.mocked(useConfigStore).mockReturnValue({
        ...mockStore,
        config: draft,
        loadedConfig: committed,
        updateConfigValue,
      } as never);
      rerender(<ModelConfig />);

      const row = screen.getByDisplayValue("openai_local").closest("tr");
      if (!row) throw new Error("row not found");
      fireEvent.click(within(row).getByRole("button", { name: "Cancel" }));

      expect(updateConfigValue).toHaveBeenCalledWith(
        ["models", "openai_local"],
        committed.models.openai_local,
      );
    });

    it("keeps the edited row when another row's Edit button is clicked", async () => {
      const updateConfigValue = vi.fn();
      const { rerender } = render(<ModelConfig />);
      fireEvent.click(screen.getByText("openai_local"));
      vi.mocked(useConfigStore).mockReturnValue({
        ...withEditedExtraKwargs(),
        updateConfigValue,
      } as never);
      rerender(<ModelConfig />);

      fireEvent.click(screen.getAllByTitle("Edit")[0]);
      const { toast } = await import("@/components/ui/toaster");
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Finish current edit first" }),
      );

      const row = screen.getByDisplayValue("openai_local").closest("tr");
      if (!row) throw new Error("row not found");
      fireEvent.click(within(row).getByRole("button", { name: "Cancel" }));
      expect(updateConfigValue).toHaveBeenCalledWith(
        ["models", "openai_local"],
        mockStore.config.models.openai_local,
      );
    });

    it("reverts More settings edits when the row edit is cancelled", () => {
      const updateConfigValue = vi.fn();
      const { rerender } = render(<ModelConfig />);
      fireEvent.click(screen.getByText("openai_local"));
      vi.mocked(useConfigStore).mockReturnValue({
        ...withEditedExtraKwargs(),
        updateConfigValue,
      } as never);
      rerender(<ModelConfig />);

      const row = screen.getByDisplayValue("openai_local").closest("tr");
      if (!row) throw new Error("row not found");
      fireEvent.click(within(row).getByRole("button", { name: "Cancel" }));

      expect(updateConfigValue).toHaveBeenCalledWith(
        ["models", "openai_local"],
        mockStore.config.models.openai_local,
      );
    });
  });
});
