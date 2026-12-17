import { useEffect, useState } from "react";
import { FieldGroup } from "@/components/shared/FieldGroup";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { MemoryBackend, MemoryReader } from "@/types/config";

type Props = {
  id: string;
  onValidationChange?: (invalid: boolean) => void;
} & (
  | {
      inheritFrom?: never;
      value: MemoryBackend;
      onChange: (backend: MemoryBackend) => void;
    }
  | {
      inheritFrom: MemoryBackend;
      value: MemoryBackend | undefined;
      onChange: (backend: MemoryBackend | undefined) => void;
    }
);

function pluginNameError(name: string) {
  if (name === "__headless__") return "This name is reserved for local hooks.";
  if (!/^[a-z0-9_-]+$/.test(name)) {
    return "Use only lowercase letters, digits, hyphens and underscores.";
  }
}

export function MemoryBackendSelect({
  id,
  value,
  inheritFrom,
  onChange,
  onValidationChange,
}: Props) {
  const [draft, setDraft] = useState<string>();
  useEffect(() => setDraft(undefined), [value]);
  const name =
    draft ??
    (value?.startsWith("plugin:") ? value.slice("plugin:".length) : undefined);
  const error = name === undefined ? undefined : pluginNameError(name);
  const invalid = Boolean(error);
  useEffect(() => {
    onValidationChange?.(invalid);
    return () => onValidationChange?.(false);
  }, [invalid, onValidationChange]);
  const pluginId = `${id}-plugin`;

  function select(next: string) {
    setDraft(next === "plugin" ? "" : undefined);
    if (next === "inherit" && inheritFrom !== undefined) onChange(undefined);
    if (next === "mem0" || next === "file" || next === "none") onChange(next);
  }

  return (
    <>
      <FieldGroup
        label="Memory Writer"
        htmlFor={id}
        required={!inheritFrom}
        helperText={
          inheritFrom
            ? `Inherit the global writer (${inheritFrom}) or override it for this agent.`
            : "Where memory tools and background writes store new memories."
        }
      >
        <Select
          value={name === undefined ? (value ?? "inherit") : "plugin"}
          onValueChange={select}
        >
          <SelectTrigger
            id={id}
            className="transition-colors hover:border-ring"
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {inheritFrom && (
              <SelectItem value="inherit">
                Inherit global ({inheritFrom})
              </SelectItem>
            )}
            <SelectItem value="mem0">
              {inheritFrom ? "Mem0 (vector memory)" : "Mem0 (vector)"}
            </SelectItem>
            <SelectItem value="file">
              {inheritFrom ? "File (markdown memory)" : "File (markdown)"}
            </SelectItem>
            <SelectItem value="none">No writer</SelectItem>
            <SelectItem value="plugin">Plugin</SelectItem>
          </SelectContent>
        </Select>
      </FieldGroup>
      {name !== undefined && (
        <FieldGroup label="Memory plugin name" htmlFor={pluginId}>
          <Input
            id={pluginId}
            required
            value={name}
            aria-invalid={invalid}
            aria-describedby={`${pluginId}-help`}
            onChange={(event) => {
              const next = event.target.value;
              if (pluginNameError(next)) {
                setDraft(next);
              } else {
                setDraft(undefined);
                onChange(`plugin:${next}`);
              }
            }}
          />
          <p
            id={`${pluginId}-help`}
            className={
              error
                ? "text-xs text-destructive"
                : "text-xs text-muted-foreground"
            }
          >
            {error
              ? `Name not applied. ${error}`
              : "Use the enabled plugin's manifest name without the plugin: prefix."}
          </p>
        </FieldGroup>
      )}
    </>
  );
}

function builtInWriter(writer: MemoryBackend) {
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
  return recall.flatMap((reader) =>
    reader === "knowledge_graph" ? [reader] : next ? [next] : [],
  );
}

export function describeRecall(
  writer: MemoryBackend,
  recall?: MemoryReader[] | null,
) {
  if (recall != null) {
    const labels = {
      file: "File",
      mem0: "Mem0",
      knowledge_graph: "Knowledge Graph",
    };
    return recall.map((reader) => labels[reader]).join(" + ") || "None";
  }
  return writer === "file"
    ? "File"
    : writer === "mem0"
      ? "Mem0"
      : writer === "none"
        ? "None"
        : "Writer plugin";
}

export function AutomaticRecallSelect({
  id,
  writer,
  value,
  inheritFrom,
  onChange,
}: {
  id: string;
  writer: MemoryBackend;
  value: MemoryReader[] | null | undefined;
  inheritFrom?: MemoryReader[] | null;
  onChange: (recall: MemoryReader[] | undefined) => void;
}) {
  const canInherit = inheritFrom !== undefined;
  const effective = value ?? inheritFrom;
  const writerOnly = builtInWriter(writer);
  const writerSources: MemoryReader[] = writerOnly ? [writerOnly] : [];
  const plugin = writer.startsWith("plugin:");
  const selected =
    value == null
      ? "default"
      : value.includes("knowledge_graph")
        ? "graph"
        : "writer";

  return (
    <FieldGroup
      label="Automatic Recall"
      htmlFor={id}
      helperText={
        plugin
          ? "The writer plugin manages its own recall."
          : "Graph recall requires Knowledge Graph to be enabled for the agent."
      }
    >
      <Select
        value={plugin ? "default" : selected}
        disabled={plugin}
        onValueChange={(next) =>
          onChange(
            next === "graph"
              ? [...writerSources, "knowledge_graph"]
              : next === "writer"
                ? writerSources
                : undefined,
          )
        }
      >
        <SelectTrigger id={id} className="transition-colors hover:border-ring">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="default">
            {canInherit
              ? `Inherit global (${describeRecall(writer, inheritFrom)})`
              : `Writer default (${describeRecall(writer)})`}
          </SelectItem>
          {(canInherit || selected === "writer") && (
            <SelectItem value="writer">
              {writerOnly ? "Writer only" : "No automatic recall"}
            </SelectItem>
          )}
          <SelectItem value="graph">Include Knowledge Graph</SelectItem>
        </SelectContent>
      </Select>
      <p className="text-xs text-muted-foreground">
        Sources: {describeRecall(writer, effective)}
      </p>
    </FieldGroup>
  );
}
