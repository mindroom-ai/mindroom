import type { MemoryBackend, MemoryReader } from "@/types/config";

export function builtInWriter(writer: MemoryBackend) {
  return writer === "file" || writer === "mem0" ? writer : undefined;
}

export function recallForWriter(
  recall: MemoryReader[] | null | undefined,
  writer: MemoryBackend,
): MemoryReader[] | null | undefined {
  if (recall == null) return recall;
  if (writer.startsWith("plugin:")) return undefined;
  const next = builtInWriter(writer);
  if (!recall.some((reader) => reader !== "knowledge_graph")) {
    return next ? [next, ...recall] : recall;
  }
  const updated = recall.flatMap((reader) =>
    reader === "knowledge_graph" ? [reader] : next ? [next] : [],
  );
  return updated.length === recall.length &&
    updated.every((reader, i) => reader === recall[i])
    ? recall
    : updated;
}
