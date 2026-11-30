import { createContext, useContext, useMemo, type ReactNode } from "react";

import type { ReferenceKind, ReferenceOptions } from "@/lib/configSchema";
import { useConfigStore } from "@/store/configStore";

const ExtraReferenceOptions = createContext<Partial<ReferenceOptions>>({});

/** Add entity names the draft config does not list, such as the tool catalog. */
export function ReferenceOptionsProvider({
  options,
  children,
}: {
  options: Partial<ReferenceOptions>;
  children: ReactNode;
}) {
  return (
    <ExtraReferenceOptions.Provider value={options}>
      {children}
    </ExtraReferenceOptions.Provider>
  );
}

export function useReferenceOptions(): ReferenceOptions {
  // Agents and rooms come from the draft collections, which hold unsaved edits.
  const { config, agents, rooms } = useConfigStore();
  const extra = useContext(ExtraReferenceOptions);
  const models = config?.models;
  const judgments = config?.judgments;

  return useMemo(() => {
    const merge = (kind: ReferenceKind, names: string[]) =>
      [...new Set([...names, ...(extra[kind] ?? [])])].sort();
    const judgment = merge("judgment", Object.keys(judgments ?? {}));
    const judgmentOrDisabled = new Set([
      ...judgment,
      ...(extra.judgment_or_disabled ?? []),
    ]);
    judgmentOrDisabled.delete("disabled");
    judgmentOrDisabled.add("disabled");
    return {
      model: merge("model", Object.keys(models ?? {})),
      judgment,
      judgment_or_disabled: [...judgmentOrDisabled],
      agent: merge(
        "agent",
        agents.map((agent) => agent.id),
      ),
      // A personal room is answered by an agent or by each user's own agent from a template.
      personal_room_agent: merge("personal_room_agent", [
        ...agents.map((agent) => agent.id),
        ...Object.keys(config?.personal_agents ?? {}),
      ]),
      room: merge(
        "room",
        rooms.map((room) => room.id),
      ),
      tool: merge("tool", []),
    };
  }, [models, judgments, config?.personal_agents, agents, rooms, extra]);
}
