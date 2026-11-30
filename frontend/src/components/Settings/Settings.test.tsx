import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { useConfigSchema } from "@/hooks/useConfigSchema";
import { useTools } from "@/hooks/useTools";
import type { JsonSchema } from "@/lib/configSchema";
import { useConfigStore } from "@/store/configStore";

import { Settings } from "./Settings";

vi.mock("@/store/configStore", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/store/configStore")>()),
  useConfigStore: vi.fn(),
}));
vi.mock("@/hooks/useConfigSchema", () => ({ useConfigSchema: vi.fn() }));
vi.mock("@/hooks/useTools", () => ({ useTools: vi.fn() }));
const { mockToast } = vi.hoisted(() => ({ mockToast: vi.fn() }));
vi.mock("@/components/ui/use-toast", () => ({
  useToast: () => ({ toast: mockToast }),
}));

const ROOT: JsonSchema = {
  type: "object",
  properties: {
    defaults: { $ref: "#/$defs/DefaultsConfig" },
    router: { $ref: "#/$defs/RouterConfig" },
    personal_rooms: {
      anyOf: [{ $ref: "#/$defs/PersonalRoomsConfig" }, { type: "null" }],
      default: null,
      description: "Optional native personal agent rooms",
    },
  },
  $defs: {
    DefaultsConfig: {
      type: "object",
      properties: {
        markdown: { type: "boolean", default: true },
        tools: {
          type: "array",
          items: { type: "string" },
          default: ["scheduler"],
          "x-mindroom": { reference: "tool" },
        },
      },
    },
    RouterConfig: {
      type: "object",
      properties: {
        model: {
          type: "string",
          default: "default",
          description: "Model to use for routing decisions",
          "x-mindroom": { reference: "model" },
        },
        judgment: {
          anyOf: [{ type: "string" }, { type: "null" }],
          default: null,
          "x-mindroom": { reference: "judgment_or_disabled" },
        },
      },
    },
    PersonalRoomsConfig: {
      type: "object",
      properties: {
        agent: {
          type: "string",
          "x-mindroom": { reference: "personal_room_agent" },
        },
      },
      required: ["agent"],
    },
  },
};

describe("Settings", () => {
  const updateConfigValue = vi.fn();
  const saveConfig = vi.fn();

  beforeEach(() => {
    vi.clearAllMocks();
    saveConfig.mockResolvedValue({ status: "saved" });
    vi.mocked(useConfigStore).mockReturnValue({
      config: {
        models: { default: {}, fast: {} },
        defaults: { markdown: true },
        judgments: { fast: { provider: "llm", model: "fast" } },
        router: { model: "default" },
      },
      agents: [{ id: "helper" }],
      rooms: [],
      diagnostics: [],
      isDirty: true,
      isLoading: false,
      saveConfig,
      updateConfigValue,
    } as never);
    vi.mocked(useConfigSchema).mockReturnValue({
      schema: ROOT,
      error: null,
      retry: vi.fn(),
    });
    vi.mocked(useTools).mockReturnValue({ tools: [] } as never);
  });

  it("edits a settings root through updateConfigValue", () => {
    render(<Settings />);
    fireEvent.click(screen.getByRole("button", { name: "Router" }));
    fireEvent.change(screen.getByRole("combobox", { name: "Model" }), {
      target: { value: "fast" },
    });
    expect(updateConfigValue).toHaveBeenCalledWith(["router", "model"], "fast");
  });

  it("writes router judgments as alias strings, including disabled", () => {
    render(<Settings />);
    fireEvent.click(screen.getByRole("button", { name: "Router" }));
    const judgment = screen.getByRole("combobox", { name: "Judgment" });
    for (const value of ["fast", "disabled"]) {
      fireEvent.change(judgment, { target: { value } });
      expect(updateConfigValue).toHaveBeenLastCalledWith(
        ["router", "judgment"],
        value,
      );
    }
  });

  it("enables optional roots with their required fields", () => {
    render(<Settings />);
    fireEvent.click(screen.getByRole("button", { name: "Personal rooms" }));
    fireEvent.click(
      screen.getByRole("checkbox", { name: "Configure personal rooms" }),
    );
    expect(updateConfigValue).toHaveBeenCalledWith(["personal_rooms"], {
      agent: "helper",
    });
  });

  it("offers personal agent templates as the personal-room agent", () => {
    vi.mocked(useConfigStore).mockReturnValue({
      ...vi.mocked(useConfigStore)(),
      config: {
        ...vi.mocked(useConfigStore)().config,
        personal_agents: { mind: { agent: { display_name: "Mind" } } },
        personal_rooms: { agent: "helper" },
      },
    } as never);
    render(<Settings />);
    fireEvent.click(screen.getByRole("button", { name: "Personal rooms" }));
    const agent = screen.getByRole("combobox", { name: "Agent" });
    expect(
      Array.from((agent as HTMLSelectElement).options).map(
        (option) => option.value,
      ),
    ).toEqual(expect.arrayContaining(["helper", "mind"]));
    fireEvent.change(agent, { target: { value: "mind" } });
    expect(updateConfigValue).toHaveBeenCalledWith(["personal_rooms"], {
      agent: "mind",
    });
  });

  it("flags sections that contain validation errors", () => {
    vi.mocked(useConfigStore).mockReturnValue({
      ...vi.mocked(useConfigStore)(),
      diagnostics: [
        {
          kind: "validation",
          issue: {
            loc: ["router", "model"],
            msg: "Unknown model",
            type: "value_error",
          },
        },
      ],
    } as never);
    render(<Settings />);
    expect(
      screen.getByRole("button", { name: "Router Needs attention" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("option", { name: "Router (needs attention)" }),
    ).toBeInTheDocument();
  });

  it("saves the draft", async () => {
    render(<Settings />);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(saveConfig).toHaveBeenCalled());
    expect(mockToast).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Settings Saved" }),
    );
  });

  it("reports an unavailable schema and retries on request", () => {
    const retry = vi.fn();
    vi.mocked(useConfigSchema).mockReturnValue({
      schema: null,
      error: "API call failed: 500",
      retry,
    });
    render(<Settings />);
    expect(
      screen.getByText("Settings are unavailable: API call failed: 500"),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(retry).toHaveBeenCalled();
    expect(screen.queryByText("Loading settings...")).not.toBeInTheDocument();
  });

  it("shows a loading message until the schema arrives", () => {
    vi.mocked(useConfigSchema).mockReturnValue({
      schema: null,
      error: null,
      retry: vi.fn(),
    });
    render(<Settings />);
    expect(screen.getByText("Loading settings...")).toBeInTheDocument();
  });
});
