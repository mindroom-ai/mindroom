import { describe, it, expect, beforeEach, vi } from "vitest";
import {
  act,
  render,
  screen,
  fireEvent,
  waitFor,
} from "@testing-library/react";
import { MemoryConfig } from "./MemoryConfig";
import { useConfigStore } from "@/store/configStore";
import { useConfigSchema } from "@/hooks/useConfigSchema";
import { Config } from "@/types/config";

// Mock the store
vi.mock("@/store/configStore");
vi.mock("@/hooks/useConfigSchema", () => ({
  useConfigSchema: vi.fn(() => ({ schema: null, error: null, retry: vi.fn() })),
}));

describe("MemoryConfig", () => {
  const mockConfig: Partial<Config> = {
    memory: {
      embedder: {
        provider: "openai",
        config: {
          model: "text-embedding-3-small",
        },
      },
    },
  };

  const mockUpdateMemoryConfig = vi.fn();
  const mockUpdateConfigValue = vi.fn();
  const mockSaveConfig = vi.fn();

  const mockStore = (
    config: Partial<Config>,
    extra: Record<string, unknown> = {},
  ) => {
    (useConfigStore as any).mockReturnValue({
      config,
      updateMemoryConfig: mockUpdateMemoryConfig,
      saveConfig: mockSaveConfig,
      isDirty: false,
      ...extra,
    });
  };

  beforeEach(() => {
    vi.clearAllMocks();
    mockStore(mockConfig);
  });

  it("renders memory configuration", () => {
    render(<MemoryConfig />);

    expect(screen.getByText("Memory Configuration")).toBeInTheDocument();
    expect(
      screen.getByText(/Choose where agents write memories/),
    ).toBeInTheDocument();
  });

  it("displays current configuration", () => {
    render(<MemoryConfig />);

    expect(screen.getByText("Current Configuration")).toBeInTheDocument();
    expect(
      screen.getByText("openai", { selector: ".font-mono" }),
    ).toBeInTheDocument();
    expect(
      screen.getByText("text-embedding-3-small", { selector: ".font-mono" }),
    ).toBeInTheDocument();
  });

  it("shows correct provider in select", () => {
    render(<MemoryConfig />);

    const providerSelect = document.getElementById("provider");
    expect(providerSelect).toBeInTheDocument();
    expect(providerSelect).toHaveTextContent("OpenAI");
  });

  it("shows model as free-text input", () => {
    render(<MemoryConfig />);

    const modelInput = document.getElementById("model") as HTMLInputElement;
    expect(modelInput).toBeInTheDocument();
    expect(modelInput).toHaveValue("text-embedding-3-small");
    expect(modelInput).toHaveAttribute(
      "placeholder",
      "e.g. text-embedding-3-small",
    );
    expect(modelInput.tagName).toBe("INPUT");
  });

  it("suggests no model for an embedder provider it has no default for", () => {
    mockStore({
      memory: {
        embedder: { provider: "custom_embedder", config: { model: "" } },
      },
    });
    render(<MemoryConfig />);

    expect(document.getElementById("model")).toHaveAttribute(
      "placeholder",
      "Model name",
    );
  });

  it("shows host input for openai provider", () => {
    render(<MemoryConfig />);

    const hostInput = document.getElementById("host") as HTMLInputElement;
    expect(hostInput).toBeInTheDocument();
  });

  it("clears tags when the OpenAI embedder changes credential service", () => {
    mockStore({
      memory: {
        embedder: {
          provider: "openai",
          tags: ["local"],
          config: {
            model: "text-embedding-3-small",
            credentials_service: "embedding-local",
          },
        },
      },
    });
    render(<MemoryConfig />);

    fireEvent.change(screen.getByLabelText("Credential Service"), {
      target: { value: "embedding-production" },
    });

    expect(mockUpdateMemoryConfig).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({
        embedder: {
          provider: "openai",
          config: {
            model: "text-embedding-3-small",
            host: "",
            credentials_service: "embedding-production",
          },
        },
      }),
    );
  });

  it("removes a cleared credential service from saved config", async () => {
    const configWithCredentialService: Partial<Config> = {
      memory: {
        embedder: {
          provider: "openai",
          config: {
            model: "text-embedding-3-small",
            credentials_service: "embedding-production",
          },
        },
      },
    };
    mockStore(configWithCredentialService);
    render(<MemoryConfig />);

    const credentialsServiceInput = document.getElementById(
      "credentials-service",
    ) as HTMLInputElement;
    fireEvent.change(credentialsServiceInput, { target: { value: "" } });

    await waitFor(() => {
      const calls = mockUpdateMemoryConfig.mock.calls;
      const nextConfig = calls[calls.length - 1]?.[0];
      expect(nextConfig.embedder.config).not.toHaveProperty(
        "credentials_service",
      );
    });
  });

  it("preserves a plugin on save and edits only its selector", async () => {
    const { useConfigStore: store } = await vi.importActual<
      typeof import("@/store/configStore")
    >("@/store/configStore");
    const plugins = [{ path: "./notes", settings: { collection: "work" } }];
    const config = {
      agents: {},
      models: {},
      router: { model: "default" },
      plugins,
      memory: { ...mockConfig.memory!, backend: "plugin:notes" as const },
    };
    store.setState({
      ...store.getInitialState(),
      config,
      committedGeneration: 1,
    });
    (useConfigStore as any).mockImplementation(() => store());
    render(<MemoryConfig />);

    const input = screen.getByLabelText("Memory plugin name");
    expect(input).toHaveValue("notes");
    expect(screen.queryByLabelText("Auto Flush")).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/Embedding Model/), {
      target: { value: "custom" },
    });
    const save = async () => {
      vi.mocked(fetch).mockResolvedValueOnce(new Response());
      fireEvent.click(screen.getByRole("button", { name: /Save/i }));
      await waitFor(() => expect(store.getState().isDirty).toBe(false));
      return store.getState().loadedConfig!;
    };
    expect((await save()).memory.backend).toBe("plugin:notes");

    const saveButton = screen.getByRole("button", { name: /Save/i });
    fireEvent.change(input, { target: { value: "other" } });
    expect(saveButton).toBeEnabled();
    fireEvent.change(input, { target: { value: "other!" } });
    expect(store.getState().config?.memory.backend).toBe("plugin:other");
    expect(saveButton).toBeDisabled();
    fireEvent.change(input, { target: { value: "other-notes_2" } });
    expect(saveButton).toBeEnabled();
    expect(await save()).toMatchObject({
      plugins,
      memory: {
        backend: "plugin:other-notes_2",
        embedder: { config: { model: "custom" } },
      },
    });
    fireEvent.click(screen.getByLabelText(/Memory Writer/));
    fireEvent.click(screen.getByRole("option", { name: "File (markdown)" }));
    expect(input).not.toBeInTheDocument();
    expect(screen.getByLabelText("Auto Flush")).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText(/Memory Writer/));
    fireEvent.click(screen.getByRole("option", { name: "Plugin" }));
    const draft = screen.getByLabelText("Memory plugin name");
    expect(draft).toHaveValue("");
    expect(store.getState().config?.memory.backend).toBe("file");
    fireEvent.change(draft, { target: { value: "notes" } });
    expect(store.getState().config?.memory.backend).toBe("plugin:notes");
    expect(screen.queryByLabelText("Auto Flush")).not.toBeInTheDocument();
  });

  it("saves and reopens File + Graph, then keeps Graph when disabling the writer", async () => {
    const { useConfigStore: store } = await vi.importActual<
      typeof import("@/store/configStore")
    >("@/store/configStore");
    const agents = {
      researcher: {
        display_name: "Researcher",
        role: "Research",
        knowledge_graph: true,
      },
    };
    const config = {
      agents,
      models: {},
      router: { model: "default" },
      memory: { ...mockConfig.memory!, backend: "file" as const },
    };
    store.setState({
      ...store.getInitialState(),
      config,
      committedGeneration: 1,
    });
    (useConfigStore as any).mockImplementation(() => store());
    const editor = render(<MemoryConfig />);
    fireEvent.click(screen.getByLabelText("Automatic Recall"));
    fireEvent.click(
      screen.getByRole("option", { name: "Include Knowledge Graph" }),
    );
    vi.mocked(fetch).mockResolvedValueOnce(new Response());
    fireEvent.click(screen.getByRole("button", { name: /Save/i }));
    await waitFor(() => expect(store.getState().isDirty).toBe(false));
    const saved = store.getState().loadedConfig!;
    expect(saved).toMatchObject({
      agents,
      memory: { backend: "file", recall: ["file", "knowledge_graph"] },
    });
    editor.unmount();
    store.setState({ config: saved });
    render(<MemoryConfig />);
    expect(screen.getByLabelText(/Memory Writer/)).toHaveTextContent("File");
    expect(screen.getByLabelText("Automatic Recall")).toHaveTextContent(
      "Include Knowledge Graph",
    );
    fireEvent.click(screen.getByLabelText(/Memory Writer/));
    fireEvent.click(screen.getByRole("option", { name: "No writer" }));
    expect(store.getState().config?.memory).toMatchObject({
      backend: "none",
      recall: ["knowledge_graph"],
    });
    expect(screen.getByText("Sources: Knowledge Graph")).toBeVisible();
    expect(
      screen.getByText(/Knowledge Graph.*even without a memory writer/),
    ).toBeVisible();
    expect(screen.getByLabelText(/Embedding Model/)).toHaveValue(
      mockConfig.memory!.embedder.config.model,
    );
  });

  it("keeps incomplete and invalid names local until corrected or replaced", () => {
    mockStore({ memory: { ...mockConfig.memory!, backend: "none" } });
    const { rerender } = render(<MemoryConfig />);
    fireEvent.click(screen.getByLabelText(/Memory Writer/));
    fireEvent.click(screen.getByRole("option", { name: "Plugin" }));
    const input = screen.getByLabelText("Memory plugin name");
    for (const value of ["", "Notes", " notes", "notes.py", "__headless__"]) {
      fireEvent.change(input, { target: { value } });
      fireEvent.blur(input);
      expect(input).toHaveValue(value);
      expect(input).toBeInvalid();
      expect(input).toHaveAccessibleDescription(/Name not applied/);
    }
    expect(mockUpdateMemoryConfig).not.toHaveBeenCalled();
    mockStore({ memory: { ...mockConfig.memory!, backend: "plugin:other" } });
    rerender(<MemoryConfig />);
    expect(input).toHaveValue("other");
    fireEvent.change(input, { target: { value: "local-hooks" } });
    expect(mockUpdateMemoryConfig).toHaveBeenCalledExactlyOnceWith({
      ...mockConfig.memory,
      backend: "plugin:local-hooks",
    });
  });

  it("updates backend to disabled memory when none is selected", async () => {
    render(<MemoryConfig />);

    const backendSelect = document.getElementById("memory-backend");
    expect(backendSelect).toBeInTheDocument();
    fireEvent.click(backendSelect!);

    const disabledOption = await screen.findByText("No writer");
    fireEvent.click(disabledOption);

    await waitFor(() => {
      expect(mockUpdateMemoryConfig).toHaveBeenCalledWith(
        expect.objectContaining({
          backend: "none",
        }),
      );
    });
  });

  it("shows host input for ollama provider", () => {
    const ollamaConfig: Partial<Config> = {
      memory: {
        embedder: {
          provider: "ollama",
          config: {
            model: "nomic-embed-text",
            host: "http://localhost:11434",
          },
        },
      },
    };

    mockStore(ollamaConfig);

    render(<MemoryConfig />);

    const hostInput = document.getElementById("host") as HTMLInputElement;
    expect(hostInput).toBeInTheDocument();
    expect(hostInput).toHaveValue("http://localhost:11434");
    expect(
      screen.getByText("Local embeddings using Ollama"),
    ).toBeInTheDocument();
  });

  it("leaves an unset Ollama host empty, so a save keeps OLLAMA_HOST in charge", async () => {
    mockStore({
      memory: {
        embedder: {
          provider: "ollama",
          config: { model: "nomic-embed-text" },
        },
      },
    });

    render(<MemoryConfig />);

    const hostInput = document.getElementById("host") as HTMLInputElement;
    expect(hostInput).toHaveValue("");
    expect(hostInput).toHaveAttribute("placeholder", "http://localhost:11434");
    expect(screen.getByText("Ollama Host URL")).not.toHaveTextContent("*");
    expect(screen.getByText(/Empty uses OLLAMA_HOST/)).toBeInTheDocument();

    fireEvent.change(document.getElementById("model") as HTMLInputElement, {
      target: { value: "mxbai-embed-large" },
    });

    await waitFor(() => {
      const calls = mockUpdateMemoryConfig.mock.calls;
      expect(calls[calls.length - 1]?.[0]?.embedder).toEqual({
        provider: "ollama",
        config: { model: "mxbai-embed-large", host: "" },
      });
    });
  });

  it("hides host input for sentence-transformers provider", () => {
    const localConfig: Partial<Config> = {
      memory: {
        embedder: {
          provider: "sentence_transformers",
          config: {
            model: "sentence-transformers/all-MiniLM-L6-v2",
          },
        },
      },
    };

    mockStore(localConfig);

    render(<MemoryConfig />);

    expect(document.getElementById("host")).not.toBeInTheDocument();
    expect(
      screen.getByText(
        "Fully local embeddings using the sentence-transformers Python runtime",
      ),
    ).toBeInTheDocument();
  });

  it("changes provider and resets model to default", async () => {
    render(<MemoryConfig />);

    const providerSelect = document.getElementById("provider");
    expect(providerSelect).toBeInTheDocument();
    fireEvent.click(providerSelect!);

    const ollamaOption = await screen.findByText("Ollama");
    fireEvent.click(ollamaOption);

    await waitFor(() => {
      expect(mockUpdateMemoryConfig).toHaveBeenCalledWith(
        expect.objectContaining({
          embedder: expect.objectContaining({
            provider: "ollama",
            config: expect.objectContaining({
              model: "nomic-embed-text",
              host: "",
            }),
          }),
        }),
      );
    });
  });

  it("does not transfer local AI policy tags to a different embedder provider", async () => {
    mockStore({
      memory: {
        embedder: {
          provider: "ollama",
          tags: ["local"],
          config: { model: "nomic-embed-text" },
        },
      },
    });
    render(<MemoryConfig />);

    fireEvent.click(document.getElementById("provider")!);
    fireEvent.click(await screen.findByText("OpenAI"));

    expect(mockUpdateMemoryConfig).toHaveBeenCalledOnce();
    expect(mockUpdateMemoryConfig.mock.calls[0][0].embedder).toEqual({
      provider: "openai",
      config: { model: "text-embedding-3-small", host: "" },
    });
  });

  it("changes provider to sentence-transformers and clears host", async () => {
    const configWithHost: Partial<Config> = {
      memory: {
        embedder: {
          provider: "openai",
          config: {
            model: "text-embedding-3-small",
            host: "http://localhost:9292/v1",
            dimensions: 1536,
          },
        },
      },
    };

    mockStore(configWithHost);

    render(<MemoryConfig />);

    const providerSelect = document.getElementById("provider");
    expect(providerSelect).toBeInTheDocument();
    fireEvent.click(providerSelect!);

    const sentenceTransformersOption = await screen.findByText(
      "Sentence Transformers",
    );
    fireEvent.click(sentenceTransformersOption);

    await waitFor(() => {
      const calls = mockUpdateMemoryConfig.mock.calls;
      const nextConfig = calls[calls.length - 1]?.[0];
      expect(nextConfig?.embedder).toEqual({
        provider: "sentence_transformers",
        config: {
          model: "sentence-transformers/all-MiniLM-L6-v2",
          host: "",
        },
      });
    });
  });

  it("offers credential binding without assuming OPENAI_API_KEY", () => {
    render(<MemoryConfig />);

    expect(document.getElementById("credentials-service")).toBeInTheDocument();
    expect(screen.queryByText(/OPENAI_API_KEY/)).not.toBeInTheDocument();
  });

  it("keeps credential binding available for a custom base URL", () => {
    const configWithHost: Partial<Config> = {
      memory: {
        embedder: {
          provider: "openai",
          config: {
            model: "text-embedding-3-small",
            host: "http://localhost:9292/v1",
          },
        },
      },
    };

    mockStore(configWithHost);

    render(<MemoryConfig />);

    expect(document.getElementById("credentials-service")).toBeInTheDocument();
  });

  it("allows typing custom model name", async () => {
    render(<MemoryConfig />);

    const modelInput = document.getElementById("model") as HTMLInputElement;
    fireEvent.change(modelInput, {
      target: { value: "my-custom-embedding-model" },
    });

    await waitFor(() => {
      expect(mockUpdateMemoryConfig).toHaveBeenCalledWith(
        expect.objectContaining({
          embedder: expect.objectContaining({
            provider: "openai",
            config: expect.objectContaining({
              model: "my-custom-embedding-model",
              host: "",
            }),
          }),
        }),
      );
    });
  });

  it.each(["http://localhost:9292/v1", ""])(
    "updates the base URL to %j and clears the old endpoint's trust tags",
    (host) => {
      mockStore({
        memory: {
          embedder: {
            provider: "openai",
            tags: ["local"],
            config: {
              model: "text-embedding-3-small",
              host: "http://localhost:8080/v1",
            },
          },
        },
      });
      render(<MemoryConfig />);
      fireEvent.change(document.getElementById("host")!, {
        target: { value: host },
      });

      expect(mockUpdateMemoryConfig.mock.calls[0][0].embedder).toEqual({
        provider: "openai",
        config: { model: "text-embedding-3-small", host },
      });
    },
  );

  it("falls back to the default when a numeric field is cleared", () => {
    mockStore({
      memory: {
        backend: "file",
        embedder: mockConfig.memory!.embedder,
        auto_flush: { flush_interval_seconds: 120 },
      },
    });
    render(<MemoryConfig />);

    fireEvent.change(document.getElementById("flush-interval-seconds")!, {
      target: { value: "" },
    });

    expect(mockUpdateMemoryConfig).toHaveBeenLastCalledWith(
      expect.objectContaining({
        auto_flush: expect.objectContaining({ flush_interval_seconds: 300 }),
      }),
    );
  });

  it("lets a numeric field be cleared and retyped", async () => {
    const actual = await vi.importActual<typeof import("@/store/configStore")>(
      "@/store/configStore",
    );
    actual.useConfigStore.setState({
      config: {
        ...mockConfig,
        memory: {
          ...mockConfig.memory!,
          backend: "file",
          auto_flush: { flush_interval_seconds: 120 },
        },
      } as Config,
    });
    (useConfigStore as any).mockImplementation(() => actual.useConfigStore());
    render(<MemoryConfig />);

    const input = document.getElementById(
      "flush-interval-seconds",
    ) as HTMLInputElement;
    for (const value of ["", "5", "50"]) {
      fireEvent.change(input, { target: { value } });
      expect(input).toHaveDisplayValue(value);
    }
    expect(
      actual.useConfigStore.getState().config?.memory.auto_flush
        ?.flush_interval_seconds,
    ).toBe(50);

    fireEvent.change(input, { target: { value: "" } });
    fireEvent.blur(input);
    expect(input).toHaveDisplayValue("300");
  });

  it.each([
    { recall: undefined },
    { recall: ["file", "knowledge_graph"] as const },
  ])(
    "enables auto flush and entrypoint search for the File writer with recall %j",
    async ({ recall }) => {
      mockStore({
        memory: {
          backend: "file",
          recall: recall && [...recall],
          embedder: mockConfig.memory!.embedder,
        },
      });
      render(<MemoryConfig />);

      fireEvent.click(document.getElementById("auto-flush-enabled")!);
      fireEvent.click(await screen.findByRole("option", { name: "Enabled" }));
      expect(mockUpdateMemoryConfig).toHaveBeenLastCalledWith(
        expect.objectContaining({
          auto_flush: expect.objectContaining({ enabled: true }),
        }),
      );

      fireEvent.click(document.getElementById("memory-search-entrypoint")!);
      fireEvent.click(await screen.findByRole("option", { name: "Enabled" }));
      expect(mockUpdateMemoryConfig).toHaveBeenLastCalledWith(
        expect.objectContaining({
          search: expect.objectContaining({ include_entrypoint: true }),
        }),
      );
    },
  );

  it("updates search include patterns without touching other search settings", async () => {
    mockStore({
      memory: {
        backend: "file",
        embedder: mockConfig.memory!.embedder,
        search: {
          mode: "semantic",
          include: ["memory/**/*.md"],
          include_entrypoint: true,
        },
      },
    });
    render(<MemoryConfig />);

    fireEvent.change(document.getElementById("memory-search-include")!, {
      target: { value: "notes/*.md, memory/*.md" },
    });

    await waitFor(() => {
      expect(mockUpdateMemoryConfig).toHaveBeenCalledWith(
        expect.objectContaining({
          search: {
            mode: "semantic",
            include: ["notes/*.md", "memory/*.md"],
            include_entrypoint: true,
          },
        }),
      );
    });
  });

  it("keeps a trailing comma typed into the include patterns", async () => {
    const actual = await vi.importActual<typeof import("@/store/configStore")>(
      "@/store/configStore",
    );
    actual.useConfigStore.setState({
      config: {
        ...mockConfig,
        memory: { ...mockConfig.memory!, backend: "file" },
      } as Config,
    });
    (useConfigStore as any).mockImplementation(() => actual.useConfigStore());
    render(<MemoryConfig />);

    const input = document.getElementById(
      "memory-search-include",
    ) as HTMLInputElement;
    for (const value of ["a", "a,", "a, ", "a, b"]) {
      fireEvent.change(input, { target: { value } });
      expect(input).toHaveValue(value);
    }
    expect(
      actual.useConfigStore.getState().config?.memory.search?.include,
    ).toEqual(["a", "b"]);

    act(() => {
      actual.useConfigStore.getState().updateMemoryConfig({
        ...actual.useConfigStore.getState().config!.memory,
        search: { include: ["z/*.md"] },
      });
    });
    expect(input).toHaveValue("z/*.md");
  });

  it("calls saveConfig when save button is clicked", async () => {
    // Re-mock with isDirty: true so the button is enabled
    mockStore(mockConfig, { isDirty: true });

    render(<MemoryConfig />);

    const saveButton = screen.getByRole("button", { name: /Save/i });
    expect(saveButton).not.toBeDisabled();
    fireEvent.click(saveButton);

    await waitFor(() => {
      expect(mockSaveConfig).toHaveBeenCalled();
    });
  });

  it("disables save button when not dirty", () => {
    render(<MemoryConfig />);

    const saveButton = screen.getByRole("button", { name: /Save/i });
    expect(saveButton).toBeDisabled();
  });

  it("shows auto-flush settings without the retired memory settings", () => {
    mockStore({ memory: { ...mockConfig.memory!, backend: "file" } });

    render(<MemoryConfig />);

    expect(screen.getByLabelText("Flush Interval (seconds)")).toHaveValue(300);
    expect(screen.getByLabelText("Stale TTL (seconds)")).toHaveValue(86400);
    expect(
      screen.queryByLabelText("Max Dirty Age (seconds)"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByLabelText("Cross-Session Reprioritize"),
    ).not.toBeInTheDocument();
    expect(
      document.getElementById("team-reads-member-memory"),
    ).not.toBeInTheDocument();
    expect(document.getElementById("file-memory-path")).not.toBeInTheDocument();
    expect(
      document.getElementById("entrypoint-max-lines"),
    ).not.toBeInTheDocument();
    expect(
      document.getElementById("entrypoint-max-tokens"),
    ).not.toBeInTheDocument();
    expect(screen.queryByText("Team Reads Members:")).not.toBeInTheDocument();
  });

  it("shows provider description for openai", () => {
    render(<MemoryConfig />);

    expect(
      screen.getByText(
        "OpenAI or any OpenAI-compatible API (set Base URL below)",
      ),
    ).toBeInTheDocument();
  });

  it("shows base URL in config display when set", () => {
    const configWithHost: Partial<Config> = {
      memory: {
        embedder: {
          provider: "openai",
          config: {
            model: "text-embedding-3-small",
            host: "http://localhost:9292/v1",
          },
        },
      },
    };

    mockStore(configWithHost);

    render(<MemoryConfig />);

    expect(screen.getByText("Base URL:")).toBeInTheDocument();
    expect(
      screen.getByText("http://localhost:9292/v1", { selector: ".font-mono" }),
    ).toBeInTheDocument();
  });

  it("handles missing memory config gracefully", () => {
    mockStore({});

    render(<MemoryConfig />);

    // Should show default values
    const providerSelect = document.getElementById("provider");
    expect(providerSelect).toHaveTextContent("OpenAI");
    const modelInput = document.getElementById("model") as HTMLInputElement;
    expect(modelInput).toHaveValue("text-embedding-3-small");
  });

  it("edits memory settings the page does not render through More settings", () => {
    mockStore(mockConfig, {
      agents: [],
      rooms: [],
      diagnostics: [],
      updateConfigValue: mockUpdateConfigValue,
    });
    vi.mocked(useConfigSchema).mockReturnValue({
      schema: {
        type: "object",
        properties: {},
        $defs: {
          MemoryConfig: {
            type: "object",
            properties: {
              backend: { type: "string" },
              llm: {
                anyOf: [{ $ref: "#/$defs/_MemoryLLMConfig" }, { type: "null" }],
                default: null,
                description: "LLM used by Mem0 for memory extraction",
              },
            },
          },
          _MemoryLLMConfig: {
            type: "object",
            properties: {
              provider: { type: "string", default: "ollama" },
            },
          },
          EmbedderConfig: {
            type: "object",
            properties: { model: { type: "string" } },
          },
        },
      },
      error: null,
      retry: vi.fn(),
    });

    render(<MemoryConfig />);
    fireEvent.click(screen.getByRole("button", { name: /^More settings/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Configure LLM" }));

    // Only the edited key is written; untouched memory defaults stay unset.
    expect(mockUpdateConfigValue).toHaveBeenLastCalledWith(
      ["memory", "llm"],
      {},
    );
    expect(mockUpdateMemoryConfig).not.toHaveBeenCalled();
  });

  function renderMoreEmbedderSettings(config = mockConfig) {
    mockStore(config, {
      agents: [],
      rooms: [],
      diagnostics: [],
      updateConfigValue: mockUpdateConfigValue,
    });
    vi.mocked(useConfigSchema).mockReturnValue({
      schema: {
        type: "object",
        properties: {},
        $defs: {
          MemoryConfig: { type: "object", properties: {} },
          EmbedderConfig: {
            type: "object",
            properties: {
              model: { type: "string" },
              dimensions: {
                anyOf: [{ type: "integer", minimum: 1 }, { type: "null" }],
                default: null,
              },
              api_key: {
                anyOf: [{ type: "string" }, { type: "null" }],
                default: null,
                "x-mindroom": { secret: true },
              },
            },
          },
        },
      },
      error: null,
      retry: vi.fn(),
    });

    render(<MemoryConfig />);
    fireEvent.click(
      screen.getByRole("button", { name: /More embedder settings/ }),
    );
  }

  it("edits embedder options the page does not render through More embedder settings", () => {
    renderMoreEmbedderSettings();
    fireEvent.change(screen.getByRole("spinbutton", { name: "Dimensions" }), {
      target: { value: "768" },
    });

    expect(mockUpdateConfigValue).toHaveBeenLastCalledWith(
      ["memory", "embedder", "config", "dimensions"],
      768,
    );
  });

  it("clears tags when More embedder settings changes the explicit API key", () => {
    const previous = mockConfig.memory!.embedder;
    const embedder = {
      ...previous,
      tags: ["local"],
      config: { ...previous.config, api_key: "old-key" },
    };
    renderMoreEmbedderSettings({ memory: { embedder } });

    fireEvent.change(screen.getByLabelText("API key"), {
      target: { value: "new-key" },
    });

    expect(mockUpdateConfigValue).toHaveBeenCalledExactlyOnceWith(
      ["memory", "embedder"],
      {
        provider: "openai",
        config: { model: "text-embedding-3-small", api_key: "new-key" },
      },
    );
  });
});
