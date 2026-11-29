import { useState } from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Settings } from "@/components/Settings/Settings";
import { resolveSettingsSections } from "@/components/Settings/settingsSections";
import { useConfigSchema } from "@/hooks/useConfigSchema";
import { useTools } from "@/hooks/useTools";
import { setObjectKey, type JsonSchema } from "@/lib/configSchema";
import { useConfigStore } from "@/store/configStore";
// Regenerated from the backend models by .github/scripts/generate_config_schema.py.
import configSchema from "@/test/fixtures/config-schema.json";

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
        // The optional judgment block starts on the LLM variant.
        const judgmentType = screen.getByRole("combobox", {
          name: "Judgment type",
        });
        expect(judgmentType).toHaveDisplayValue("LLM");
        expect(
          screen.getByRole("spinbutton", { name: "Timeout seconds" }),
        ).toBeInTheDocument();

        const typesafe = within(judgmentType).getByRole<HTMLOptionElement>(
          "option",
          { name: "TypeSafe" },
        );
        fireEvent.change(judgmentType, { target: { value: typesafe.value } });
        expect(
          screen.getByRole("spinbutton", { name: "Threshold" }),
        ).toBeInTheDocument();
      }
    }
    expect(consoleError).not.toHaveBeenCalled();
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

  it.each(EDITOR_DEFINITIONS)("renders and expands %s", (definition) => {
    render(<StatefulSection definition={definition} />);
    expandEverything();
    if (definition === "AgentConfig") {
      // Reached through participation and its optional judgment union.
      expect(
        screen.getByRole("spinbutton", { name: "Debounce seconds" }),
      ).toBeInTheDocument();
      expect(
        screen.getAllByRole("combobox", { name: "Judgment type" }).length,
      ).toBeGreaterThan(0);
    }
    expect(consoleError).not.toHaveBeenCalled();
  });
});
