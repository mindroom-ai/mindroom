import { useState } from "react";
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Settings } from "@/components/Settings/Settings";
import { VoiceConfig } from "@/components/VoiceConfig/VoiceConfig";
import { resolveSettingsSections } from "@/components/Settings/settingsSections";
import { useConfigSchema } from "@/hooks/useConfigSchema";
import { useTools } from "@/hooks/useTools";
import {
  getPathValue,
  setObjectKey,
  setPathValue,
  type JsonSchema,
} from "@/lib/configSchema";
import { useConfigStore } from "@/store/configStore";
// Regenerated from the backend models by .github/scripts/generate_config_schema.py.
import configSchema from "@/test/fixtures/config-schema.json";

import { SchemaField, SchemaFields } from "./SchemaField";
import { SchemaSection } from "./SchemaSection";

vi.mock("@/hooks/useConfigSchema", () => ({ useConfigSchema: vi.fn() }));
vi.mock("@/hooks/useTools", () => ({ useTools: vi.fn() }));

const ROOT = configSchema as JsonSchema;

// Definitions the hand-built editors render in More settings sections.
const EDITOR_DEFINITIONS = [
  "AgentConfig",
  "AgentPrivateKnowledgeConfig",
  "TeamConfig",
  "CompactionOverrideConfig",
  "RoomConfig",
  "MemoryConfig",
  "EmbedderConfig",
  "KnowledgeBaseConfig",
  "VoiceSTTConfig",
  "CallsConfig",
  "ModelConfig",
];

/** Open every collapsed block and enable every optional one, a few levels deep. */
function expandEverything() {
  for (let depth = 0; depth < 4; depth += 1) {
    screen
      .queryAllByRole("button", { expanded: false })
      .forEach((button) => fireEvent.click(button));
    screen
      .queryAllByRole("checkbox", { name: /^Configure / })
      .filter((checkbox) => checkbox.getAttribute("aria-checked") !== "true")
      .forEach((checkbox) => fireEvent.click(checkbox));
    screen
      .queryAllByRole("combobox")
      .filter(
        (select): select is HTMLSelectElement =>
          select instanceof HTMLSelectElement &&
          [...select.options].some((option) => option.value === "custom") &&
          select.value !== "custom",
      )
      .forEach((select) =>
        fireEvent.change(select, { target: { value: "custom" } }),
      );
  }
}

function judgmentChoices() {
  return screen
    .getAllByRole<HTMLSelectElement>("combobox", { name: "Judgment" })
    .map((select) => Array.from(select.options, (option) => option.text));
}

function StatefulSection({ definition }: { definition: string }) {
  const [value, setValue] = useState<Record<string, unknown>>({});
  return (
    <SchemaSection
      title="More settings"
      definition={definition}
      value={value}
      path={["probe"]}
      onFieldChange={(key, next) =>
        setValue((current) => setObjectKey(current, key, next))
      }
    />
  );
}

// Rendering and expanding the whole configuration schema takes seconds on a CI runner.
vi.setConfig({ testTimeout: 15_000 });

describe("forms rendered from the real configuration schema", () => {
  let consoleError: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    vi.mocked(useConfigSchema).mockReturnValue({
      schema: ROOT,
      error: null,
      retry: vi.fn(),
    });
    vi.mocked(useTools).mockReturnValue({
      tools: [],
      loading: false,
      error: null,
    } as never);
    useConfigStore.setState({
      config: {
        models: { default: { provider: "openai", id: "gpt-6-astra" } },
        memory: {
          embedder: {
            provider: "openai",
            config: { model: "text-embedding-3-small" },
          },
        },
        agents: {},
        judgments: { fast: { provider: "llm", model: "default" } },
        defaults: { markdown: true, tools: ["scheduler"] },
        router: { model: "default" },
      },
      agents: [],
      rooms: [],
      diagnostics: [],
    });
    consoleError = vi.spyOn(console, "error");
  });

  afterEach(() => {
    consoleError.mockRestore();
  });

  it("renders and expands every Settings section", () => {
    const sections = resolveSettingsSections(ROOT);
    render(<Settings />);

    for (const section of sections) {
      fireEvent.click(screen.getByRole("button", { name: section.title }));
      expandEverything();
      if (section.id === "router") {
        expect(judgmentChoices()).toEqual([["Not set", "fast", "disabled"]]);
        expect(
          screen.getByRole("spinbutton", { name: "Threshold" }),
        ).toHaveAttribute("placeholder", "Default: 0.65");
      }
    }
    expect(consoleError).not.toHaveBeenCalled();
  });

  it("edits the judgment registry and shows its new aliases in the defaults", () => {
    render(<Settings />);
    fireEvent.click(screen.getByRole("button", { name: "Judgments" }));
    expandEverything();
    fireEvent.change(
      screen.getByRole("textbox", { name: "New judgments key" }),
      {
        target: { value: "default" },
      },
    );
    fireEvent.click(screen.getByRole("button", { name: "Add judgments key" }));

    const type = screen.getByRole("combobox", { name: "default type" });
    const savedDefault = () =>
      useConfigStore.getState().config?.judgments?.default;
    expect(type).toHaveDisplayValue("LLM");
    expect(savedDefault()).toEqual({ provider: "llm", model: "default" });
    for (const [label, provider] of [
      ["TypeSafe", "typesafe"],
      ["OpenAI decisions", "openai_decisions"],
    ]) {
      const option = within(type).getByRole<HTMLOptionElement>("option", {
        name: label,
      });
      fireEvent.change(type, { target: { value: option.value } });
      expect(savedDefault()).toEqual({ provider });
    }
    expect(judgmentChoices()).toEqual([
      ["Not set", "None", "default", "fast", "disabled"], // participation
      ["Not set", "None", "default", "fast"], // mid_turn
      ["Not set", "None", "default", "fast", "disabled"], // cold_cache
    ]);
    expect(
      screen.getByRole("combobox", { name: "Cheap model" }),
    ).toBeInTheDocument();
    expect(
      screen.getAllByRole("spinbutton", { name: "Threshold" }),
    ).toHaveLength(3);
  });

  it.each([
    ["participation", "ParticipationConfig"],
    ["mid_turn", "MidTurnConfig"],
    ["cold_cache", "ColdCacheConfig"],
  ] as const)(
    "shows configured defaults for an agent's %s",
    (feature, definition) => {
      const config = useConfigStore.getState().config!;
      useConfigStore.setState({
        config: {
          ...setPathValue(config, ["defaults", feature], {
            enabled: false,
            judgment: "careful",
            threshold: 0.9,
          }),
          judgments: {
            careful: { provider: "typesafe" },
            default: { provider: "llm", model: "default" },
          },
        },
      });
      const onFieldChange = vi.fn();
      const fields = (value: unknown) => (
        <SchemaFields
          schema={ROOT.$defs![definition]}
          root={ROOT}
          value={value}
          path={["agents", "helper", feature]}
          onFieldChange={onFieldChange}
        />
      );
      const override =
        feature === "cold_cache" ? {} : { instructions: "Only when needed" };
      const { rerender } = render(fields(override));
      const judgment = screen.getByRole("combobox", { name: "Judgment" });
      const threshold = screen.getByRole("spinbutton", { name: "Threshold" });
      const inheritThreshold = `Inherit defaults.${feature} (0.9)`;
      expect(judgment).toHaveDisplayValue(
        `Inherit defaults.${feature} (careful)`,
      );
      expect(threshold).toHaveValue(null);
      expect(threshold).toHaveAttribute("placeholder", inheritThreshold);
      expect(
        screen.getByText((text) => text.endsWith(inheritThreshold)),
      ).toBeInTheDocument();
      const enabled = screen.getByRole("checkbox", { name: "Enabled" });
      expect(enabled).toBeChecked();
      expect(onFieldChange).not.toHaveBeenCalled();

      const none = within(judgment).getByRole<HTMLOptionElement>("option", {
        name: "None (use judgments.default)",
      });
      fireEvent.change(judgment, { target: { value: none.value } });
      expect(onFieldChange).toHaveBeenLastCalledWith("judgment", null);
      rerender(fields({ ...override, judgment: null }));
      expect(judgment).toHaveDisplayValue("None (use judgments.default)");
      fireEvent.click(screen.getByRole("button", { name: "Reset Judgment" }));
      expect(onFieldChange).toHaveBeenLastCalledWith("judgment", undefined);

      rerender(fields({ ...override, enabled: false }));
      expect(enabled).not.toBeChecked();
    },
  );

  it("shows configured defaults for a personal agent template", () => {
    const defaults = {
      markdown: true,
      participation: {
        enabled: true,
        judgment: "fast",
        instructions: "Guidance",
        threshold: 0.9,
      },
    };
    const config = useConfigStore.getState().config!;
    useConfigStore.setState({
      config: {
        ...config,
        defaults,
        judgments: { ...config.judgments, default: { provider: "typesafe" } },
      },
    });
    render(
      <SchemaFields
        schema={ROOT.$defs!.ParticipationConfig}
        root={ROOT}
        value={{}}
        path={["personal_agents", "helper", "agent", "participation"]}
        onFieldChange={vi.fn()}
      />,
    );
    const judgment = screen.getByRole("combobox", { name: "Judgment" });
    expect(judgment).toHaveDisplayValue(
      "Inherit defaults.participation (fast)",
    );
    expect(
      screen.getByRole("textbox", { name: "Instructions" }),
    ).toHaveAttribute(
      "placeholder",
      "Inherit defaults.participation (Guidance)",
    );
    expect(
      screen.getByRole("spinbutton", { name: "Threshold" }),
    ).toHaveAttribute("placeholder", "Inherit defaults.participation (0.9)");

    act(() =>
      useConfigStore.setState((state) => ({
        config: setPathValue(
          state.config,
          ["defaults", "participation", "judgment"],
          undefined,
        ),
      })),
    );
    expect(judgment).toHaveDisplayValue("Default (judgments.default)");
  });

  it("starts AI policy allowlists empty and explicitly labels unrestricted access", () => {
    render(<Settings />);
    fireEvent.click(screen.getByRole("button", { name: "Other" }));
    fireEvent.click(
      screen.getByRole("checkbox", { name: /^Configure AI policy$/i }),
    );
    fireEvent.change(
      screen.getByRole("textbox", { name: "New purposes key" }),
      {
        target: { value: "embedding" },
      },
    );
    fireEvent.click(screen.getByRole("button", { name: "Add purposes key" }));

    const policy = () =>
      getPathValue(useConfigStore.getState().config, ["ai_policy"]);
    expect(policy()).toEqual({ default: [], purposes: { embedding: [] } });

    const defaultMode = screen.getByRole("combobox", { name: "Default mode" });
    const purposeMode = screen.getByRole("combobox", {
      name: "embedding mode",
    });
    for (const mode of [defaultMode, purposeMode]) {
      const labels = within(mode)
        .getAllByRole("option")
        .map((option) => option.textContent);
      expect(labels).toEqual(["Any (unrestricted)", "List"]);
      expect(mode).toHaveDisplayValue("List");
    }

    const unrestricted = within(purposeMode).getByRole<HTMLOptionElement>(
      "option",
      { name: "Any (unrestricted)" },
    );
    fireEvent.change(purposeMode, { target: { value: unrestricted.value } });
    expect(purposeMode).toHaveDisplayValue("Any (unrestricted)");
    expect(policy()).toEqual({ default: [], purposes: { embedding: "any" } });
  });

  it("leaves Agent Keys settings out, so nothing of the broker shows while it is off", () => {
    const roots = resolveSettingsSections(ROOT).flatMap((section) =>
      section.entries.map((entry) => entry.root),
    );
    expect(roots).not.toContain("egress_broker");
  });

  it("shows the reranker under Search with its provider choice and errors", () => {
    useConfigStore.setState({
      // Config types only the roots hand-built pages edit.
      config: { reranker: { provider: "vertex_ai" } } as never,
      diagnostics: [
        {
          kind: "validation",
          issue: {
            loc: ["reranker", "vertex_ai", "model"],
            msg: "Field required",
            type: "missing",
          },
        },
      ],
    });
    render(<Settings />);
    fireEvent.click(screen.getByRole("button", { name: /^Search/ }));

    expect(
      screen.getByDisplayValue("Cohere, Sentence Transformers or Vertex AI"),
    ).toBeInTheDocument();
    expect(screen.getByText("Field required")).toBeInTheDocument();
  });

  it.each([
    {
      field: "provider",
      start: { provider: "sentence_transformers", model: "local-ranker" },
      input: "sentence_transformers",
      next: "cohere",
      result: "cohere",
    },
    {
      field: "url",
      start: {
        provider: "cohere",
        model: "ranker",
        url: "https://trusted.example/rerank",
      },
      input: "https://trusted.example/rerank",
      next: "https://other.example/rerank",
      result: "https://other.example/rerank",
    },
    {
      field: "threshold",
      start: { provider: "cohere", model: "ranker", threshold: 0.3 },
      input: "0.3",
      next: "0.7",
      result: 0.7,
      preservesTags: true,
    },
  ])(
    "keeps reranker tags scoped when editing $field",
    ({ field, start, input, next, result, preservesTags }) => {
      useConfigStore.setState((state) => ({
        config: setPathValue(state.config, ["reranker"], {
          ...start,
          tags: ["trusted"],
        }),
      }));
      render(<Settings />);
      fireEvent.click(screen.getByRole("button", { name: /^Search/ }));
      expect(
        screen.getByDisplayValue("Cohere, Sentence Transformers or Vertex AI"),
      ).toBeInTheDocument();

      fireEvent.change(screen.getByDisplayValue(input), {
        target: { value: next },
      });

      expect(
        getPathValue(useConfigStore.getState().config, ["reranker"]),
      ).toEqual({
        ...start,
        [field]: result,
        ...(preservesTags ? { tags: ["trusted"] } : {}),
      });
    },
  );

  it.each([
    ["stt", "host", "http://stt.local/v1", "https://other.example/stt", false],
    ["tts", "host", "http://tts.local/v1", "https://other.example/tts", false],
    ["tts", "provider", "openai", "openai_compatible", false],
    ["tts", "model", "voice-model", "other-voice", true],
  ] as const)(
    "keeps cascaded call tags scoped when editing %s.%s",
    (service, field, input, next, preservesTags) => {
      const profile = {
        backend: "cascaded",
        stt: {
          provider: "openai_compatible",
          model: "transcriber",
          host: "http://stt.local/v1",
          tags: ["trusted-stt"],
        },
        tts: {
          provider: "openai",
          model: "voice-model",
          host: "http://tts.local/v1",
          tags: ["trusted-tts"],
        },
      };
      const path = ["calls", "profiles", "local"] as const;
      useConfigStore.setState((state) => ({
        config: setPathValue(state.config, path, profile),
      }));
      render(<VoiceConfig />);
      const { tags, ...original } = profile[service];

      fireEvent.change(screen.getByDisplayValue(input), {
        target: { value: next },
      });

      expect(getPathValue(useConfigStore.getState().config, path)).toEqual({
        ...profile,
        [service]: {
          ...original,
          [field]: next,
          ...(preservesTags ? { tags } : {}),
        },
      });
    },
  );

  it("preserves judgment tags on field edits but not on a provider switch", () => {
    useConfigStore.setState((state) => ({
      config: setPathValue(state.config, ["judgments", "default"], {
        provider: "typesafe",
        tags: ["trusted"],
        timeout_seconds: 3,
      }),
    }));
    render(<Settings />);
    fireEvent.click(screen.getByRole("button", { name: "Judgments" }));
    const saved = () => useConfigStore.getState().config?.judgments?.default;
    const timeout = screen.getByDisplayValue("3");
    fireEvent.change(timeout, { target: { value: "4" } });
    expect(saved()).toEqual({
      provider: "typesafe",
      timeout_seconds: 4,
      tags: ["trusted"],
    });

    const type = screen.getByRole("combobox", { name: "default type" });
    const option = within(type).getByRole<HTMLOptionElement>("option", {
      name: "OpenAI decisions",
    });
    fireEvent.change(type, { target: { value: option.value } });
    expect(saved()).toEqual({
      provider: "openai_decisions",
      timeout_seconds: 4,
    });
  });

  it("shows a plugin automation entry with its name and keeps it through an edit", () => {
    const changes: unknown[] = [];
    const entry = {
      name: "weekly_digest",
      cron: "0 9 * * 1",
      options: { target: "digest.md" },
    };
    render(
      <SchemaSection
        title="More settings"
        definition="AgentConfig"
        value={{ automations: [entry] }}
        path={["probe"]}
        onFieldChange={(key, next) => changes.push({ [key]: next })}
      />,
    );
    expandEverything();

    expect(screen.getByDisplayValue("Plugin automation")).toBeInTheDocument();
    const name = screen.getByDisplayValue("weekly_digest");
    fireEvent.change(name, { target: { value: "daily_digest" } });

    expect(changes[changes.length - 1]).toEqual({
      automations: [{ ...entry, name: "daily_digest" }],
    });
    expect(consoleError).not.toHaveBeenCalled();
  });

  it("edits an agent's tools by name and keeps each listed tool's entry", () => {
    const changes: unknown[] = [];
    const fileEntry = { file: { max_file_lines: 5 } };
    render(
      <SchemaSection
        title="More settings"
        definition="AgentConfig"
        value={{ tools: ["shell", fileEntry] }}
        path={["probe"]}
        onFieldChange={(key, next) => changes.push({ [key]: next })}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /^More settings/ }));

    expect(
      screen.getByRole("button", { name: "Remove shell" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Remove file" }),
    ).toBeInTheDocument();
    fireEvent.change(
      screen.getByRole("combobox", { name: "New tools entry" }),
      {
        target: { value: "calculator" },
      },
    );
    fireEvent.click(screen.getByRole("button", { name: "Add tools entry" }));

    expect(changes[changes.length - 1]).toEqual({
      tools: ["shell", fileEntry, "calculator"],
    });
    expect(consoleError).not.toHaveBeenCalled();
  });

  it.each(["ParticipationConfig", "MidTurnConfig"] as const)(
    "clears %s instructions explicitly and resets them to inheritance",
    (definition) => {
      const onChange = vi.fn();
      const field = (value: string) => (
        <SchemaField
          name="instructions"
          schema={configSchema.$defs[definition].properties.instructions}
          root={ROOT}
          value={value}
          path={["probe", "instructions"]}
          onChange={onChange}
        />
      );
      const { rerender } = render(field("Agent guidance"));

      fireEvent.change(screen.getByRole("textbox", { name: "Instructions" }), {
        target: { value: "" },
      });
      expect(onChange).toHaveBeenLastCalledWith("");

      rerender(field(""));
      fireEvent.click(
        screen.getByRole("button", { name: "Reset Instructions" }),
      );
      expect(onChange).toHaveBeenLastCalledWith(undefined);
    },
  );

  it.each(EDITOR_DEFINITIONS)("renders and expands %s", (definition) => {
    render(<StatefulSection definition={definition} />);
    expandEverything();
    if (definition === "AgentConfig") {
      expect(
        screen.getByRole("spinbutton", { name: "Debounce seconds" }),
      ).toBeInTheDocument();
      const reaction = screen.getByRole("textbox", {
        name: "Decline reaction",
      });
      const none = screen.getByLabelText("Set to none", {
        selector: `[id="${reaction.id}-none"]`,
      });
      fireEvent.click(none);
      expect(reaction).toBeDisabled();
      fireEvent.click(
        screen.getByRole("button", { name: "Reset Decline reaction" }),
      );
      expect(reaction).toBeEnabled();
      expect(judgmentChoices()).toEqual([
        ["Not set", "None", "fast", "disabled"], // participation
        ["Not set", "fast", "disabled"], // contacts
        ["Not set", "None", "fast"], // mid_turn
        ["Not set", "None", "fast", "disabled"], // cold_cache
      ]);
      expect(
        screen.getAllByRole("spinbutton", { name: "Threshold" }),
      ).toHaveLength(4);
    }
    expect(consoleError).not.toHaveBeenCalled();
  });
});
