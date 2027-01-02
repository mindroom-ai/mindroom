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
import type { MemoryBackend } from "@/types/config";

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
  const selected = value === "mem0" ? "vector" : value;
  const inherited = inheritFrom === "mem0" ? "vector" : inheritFrom;
  const pluginId = `${id}-plugin`;

  function select(next: string) {
    setDraft(next === "plugin" ? "" : undefined);
    if (next === "inherit" && inheritFrom !== undefined) onChange(undefined);
    if (next === "vector" || next === "file" || next === "none") onChange(next);
  }

  return (
    <>
      <FieldGroup
        label="Memory Backend"
        htmlFor={id}
        required={!inheritFrom}
        helperText={
          inheritFrom
            ? `Inherit global backend (${inherited}) or override for this agent.`
            : "Choose vector memory, markdown files, a plugin, or disabled memory."
        }
      >
        <Select
          value={name === undefined ? (selected ?? "inherit") : "plugin"}
          onValueChange={select}
        >
          <SelectTrigger
            id={id}
            className="transition-colors hover:border-ring"
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {inherited && (
              <SelectItem value="inherit">
                Inherit global ({inherited})
              </SelectItem>
            )}
            <SelectItem value="vector">Vector memory</SelectItem>
            <SelectItem value="file">
              {inheritFrom ? "File (markdown memory)" : "File (markdown)"}
            </SelectItem>
            <SelectItem value="none">Disabled (stateless)</SelectItem>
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
